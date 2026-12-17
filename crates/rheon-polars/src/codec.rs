//! Where rheon's files are encoded and decoded: compiled in `rheon-codec`,
//! not here.
//!
//! Every function that writes or reads a state file, a checkpoint or the
//! bank's JSON export -- and every function on the way to one, from the
//! public `*_in` entry points down -- takes a type parameter `C: Codec`,
//! which none of them uses. Its one job is to say which crate compiles them.
//! serde's `Serialize` and `Deserialize` are generic over the encoder, so a
//! type's encoding is generated in the crate that calls it with a concrete
//! encoder, and a generic function is generated only in a crate that names
//! all of its type parameters. This crate has no `Codec` outside its tests,
//! so none of the files' encodings is generated in it: `rheon-codec` names
//! its own and generates them there (and `rheon-load` the decodings), and
//! its methods
//! (`rheon_codec::BankFiles` and the rest) are what the wheel, the command
//! line and `rheon-bank` call.
//!
//! Why: the encodings are most of the code a build of this crate generates,
//! and they are cold (a save, a load, an export), while the per-row paths
//! are here. Measured on the release wheel's build (aarch64-apple-darwin,
//! three jobs, thin LTO): this crate's optimized IR was 9.46M lines, 75% of
//! them serde, and its compile took 7.6 GB and the link's thin LTO 8.6 GB,
//! more than a 7 GB build machine has. Apart, this crate's per-row code is
//! optimized as a module of its own, and each of the three crates is a
//! quarter of the size; with `rheon-codec` and `rheon-load` at sixteen
//! codegen units, `rheon-polars` took 3.0 GB for its compile and 5.4 GB for
//! the link. The release build keeps one unit for every crate, as it did
//! before the split (the apple-silicon wheel is built on a runner with the
//! memory), so the split's effect on the build is a smaller IR for each.
//!
//! A new file format's save and load follow the same rule: the function
//! that calls `rmp_serde` or `serde_json` with the file's type takes
//! `C: Codec`, and so does each caller up to a public `*_in` method, which
//! `rheon-codec` wraps. The small encodings a per-row or per-chunk path
//! needs (the bytes a fresh group's state takes, `bank/total.rs`) stay
//! here.

/// The crate a file's encoding is compiled in (the module docs): a type
/// parameter of every function that encodes or decodes one, implemented by
/// `rheon_codec::Codec` and `rheon_load::Load` (and, for this crate's own
/// tests, by a type of theirs).
///
/// A bank's file is decoded where `load_bank` is compiled, which need not
/// be where the rest is: the runner, generic over `C`, opens its bank
/// through it, so the decoding is not compiled again beside the runner.
pub trait Codec: 'static {
    /// [`crate::Bank::load_bytes_with_total_in`], compiled in the crate
    /// that decodes.
    ///
    /// # Errors
    ///
    /// [`crate::Bank::load_bytes_with_total_in`]'s.
    fn load_bank(
        bytes: &[u8],
        expected_specs: Option<&[crate::Spec]>,
        max_total_bytes: Option<f64>,
    ) -> Result<crate::Bank, String>;
}

/// The codec of this crate's own unit tests: their encodings are compiled
/// into the test binary, as any test's are.
#[cfg(test)]
pub(crate) enum TestCodec {}

#[cfg(test)]
impl Codec for TestCodec {
    fn load_bank(
        bytes: &[u8],
        expected_specs: Option<&[crate::Spec]>,
        max_total_bytes: Option<f64>,
    ) -> Result<crate::Bank, String> {
        crate::Bank::load_bytes_with_total_in::<Self>(bytes, expected_specs, max_total_bytes)
    }
}

#[cfg(test)]
pub(crate) use test_names::run_config_on;

/// The encoding entry points under their plain names, for this crate's
/// unit tests: what `rheon_codec`'s traits give every other crate.
#[cfg(test)]
mod test_names {
    use std::path::Path;

    use polars::prelude::PolarsResult;

    use super::TestCodec;
    use polars::prelude::Schema;

    use crate::runner::{Input, RunConfig, RunStats};
    use crate::windows_frame::{WindowsConfig, WindowsRun};
    use crate::wrong_type::Refused;
    use crate::{Bank, Spec};

    impl Bank {
        pub fn save_bytes(&self) -> Result<Vec<u8>, String> {
            self.save_bytes_in::<TestCodec>()
        }
        pub fn save(&self, path: &Path) -> std::io::Result<()> {
            self.save_in::<TestCodec>(path)
        }
        pub fn save_json_string(&self, pretty: bool) -> Result<String, String> {
            self.save_json_string_in::<TestCodec>(pretty)
        }
        pub fn load_bytes(bytes: &[u8], expected_specs: Option<&[Spec]>) -> Result<Self, String> {
            Self::load_bytes_in::<TestCodec>(bytes, expected_specs)
        }
        pub fn load_bytes_with_total(
            bytes: &[u8],
            expected_specs: Option<&[Spec]>,
            max_total_bytes: Option<f64>,
        ) -> Result<Self, String> {
            Self::load_bytes_with_total_in::<TestCodec>(bytes, expected_specs, max_total_bytes)
        }
        pub fn load(path: &Path, expected_specs: Option<&[Spec]>) -> Result<Self, String> {
            Self::load_in::<TestCodec>(path, expected_specs)
        }
    }

    impl WindowsRun {
        pub fn save_bytes(&self) -> Result<Vec<u8>, String> {
            self.save_bytes_in::<TestCodec>()
        }
        pub fn save_bytes_with(
            &self,
            skip_on_resume: usize,
            input_ended: bool,
        ) -> Result<Vec<u8>, String> {
            self.save_bytes_with_in::<TestCodec>(skip_on_resume, input_ended)
        }
        pub fn load_bytes(
            bytes: &[u8],
            config: WindowsConfig,
            input: &Schema,
        ) -> Result<Self, Refused> {
            Self::load_bytes_in::<TestCodec>(bytes, config, input)
        }
    }

    impl RunConfig {
        pub fn open_bank(&self) -> PolarsResult<Bank> {
            self.open_bank_in::<TestCodec>()
        }
        pub fn dry_run(&self) -> PolarsResult<()> {
            self.dry_run_in::<TestCodec>()
        }
    }

    pub fn run_config_on(
        cfg: &RunConfig,
        input: Input<'_>,
        progress: impl FnMut(RunStats) -> PolarsResult<()>,
    ) -> PolarsResult<RunStats> {
        crate::run_config_on_in::<TestCodec>(cfg, input, progress)
    }
}
