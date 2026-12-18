//! A bank's state file and a window run's, decoded: `rheon-polars`' load
//! entry points, compiled here.
//!
//! The msgpack decoding of every type a state holds is generated where a
//! load names its codec (`rheon_polars`' `codec` module has the
//! mechanism), and it is most of that code: on the release wheel's build
//! (aarch64-apple-darwin, three jobs, thin LTO) it was 2.8M of `rheon-codec`'s
//! 9.4M lines of optimized IR, in one codegen unit however many the crate
//! is given, since every instance is filed under `rmp_serde`'s decoder.
//! Splitting a build's units to fit a small runner (this crate at
//! sixteen units and `opt-level = "s"`, the dependencies at sixteen)
//! kept the link to 5.4 GB, at a bank load 3% slower, the JSON export 2% and
//! the windowed `ewm_mean` 1.3%; the release build keeps one unit for every
//! crate and builds the apple-silicon wheel where the memory is, so this
//! crate is compiled for speed like the rest.
//!
//! `rheon_codec`'s traits call these; nothing else should need them.

use std::path::Path;

use polars::prelude::Schema;
use rheon_polars::{Bank, Refused, Spec, WindowsConfig, WindowsRun};

/// The codec whose instances decode: [`rheon_polars::Codec`]'s
/// `load_bank` is compiled here.
pub enum Load {}

impl rheon_polars::Codec for Load {
    fn load_bank(
        bytes: &[u8],
        expected_specs: Option<&[Spec]>,
        max_total_bytes: Option<f64>,
    ) -> Result<Bank, String> {
        Bank::load_bytes_with_total_in::<Self>(bytes, expected_specs, max_total_bytes)
    }
}

/// [`Bank::load_bytes_in`].
///
/// # Errors
///
/// [`Bank::load_bytes_in`]'s.
pub fn bank(bytes: &[u8], expected_specs: Option<&[Spec]>) -> Result<Bank, String> {
    Bank::load_bytes_in::<Load>(bytes, expected_specs)
}

/// [`Bank::load_bytes_with_total_in`].
///
/// # Errors
///
/// [`Bank::load_bytes_with_total_in`]'s.
pub fn bank_with_total(
    bytes: &[u8],
    expected_specs: Option<&[Spec]>,
    max_total_bytes: Option<f64>,
) -> Result<Bank, String> {
    <Load as rheon_polars::Codec>::load_bank(bytes, expected_specs, max_total_bytes)
}

/// [`Bank::load_in`].
///
/// # Errors
///
/// [`Bank::load_in`]'s.
pub fn bank_file(path: &Path, expected_specs: Option<&[Spec]>) -> Result<Bank, String> {
    Bank::load_in::<Load>(path, expected_specs)
}

/// [`WindowsRun::load_bytes_in`].
///
/// # Errors
///
/// [`WindowsRun::load_bytes_in`]'s.
pub fn windows(bytes: &[u8], config: WindowsConfig, input: &Schema) -> Result<WindowsRun, Refused> {
    WindowsRun::load_bytes_in::<Load>(bytes, config, input)
}
