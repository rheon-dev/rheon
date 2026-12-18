//! The bank's state files, its JSON export and the runner that saves and
//! loads them: `rheon-polars`' save, load and run entry points, compiled
//! here.
//!
//! `rheon-polars` writes each of these as a function generic over a type
//! parameter `C: rheon_polars::Codec` that it never names, so none of their
//! encodings is generated in that crate; [`Codec`] names it, and every
//! encoding is generated here, and every decoding in `rheon-load`, which
//! [`Codec`]'s loads call (`rheon_polars`' `codec` module has the
//! mechanism). The traits below give the entry points back their plain
//! names: with [`BankFiles`] in scope, `bank.save_bytes()` and
//! `Bank::load_bytes(..)` read as they did.
//!
//! Why a crate of its own: the encodings are most of the code a build of
//! `rheon-polars` would otherwise generate, and they run once a save or a
//! load, never a row. Apart, `rheon-polars`' optimized IR is 2.75M lines
//! where it was 9.46M, and a build of the release wheel peaks at 5.3 GB in
//! its link where it was 8.6 GB (aarch64-apple-darwin, three jobs), with the
//! codegen units of this crate and `rheon-load` split sixteen ways; the
//! release build keeps one unit for each, and `rheon-load`'s crate docs have
//! the account.
//!
//! ```
//! use rheon_codec::BankFiles;
//! use rheon_polars::{Bank, Spec};
//! use polars::prelude::*;
//!
//! let spec: Spec = serde_json::from_str(r#"{
//!     "name": "ridge", "model": {"type": "ewridge"},
//!     "targets": ["y"], "features": ["x"], "half_life": 20.0
//! }"#)?;
//! let df = df!("x" => [1.0, 2.0, 3.0], "y" => [3.0, 5.0, 7.0])?;
//! let mut bank = Bank::new(vec![spec])?;
//! bank.fit_predict(&df)?;
//! let bytes = bank.save_bytes()?;
//! let resumed = Bank::load_bytes(&bytes, Some(bank.specs()))?;
//! assert_eq!(resumed.save_bytes()?, bytes);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::path::Path;

use polars::prelude::PolarsResult;
use polars::prelude::Schema;
use rheon_polars::{Bank, Input, Refused, RunConfig, RunStats, Spec, WindowsConfig, WindowsRun};

/// The `rheon_polars::Codec` that makes the encodings this crate's (the
/// crate docs); its decodings are `rheon_load`'s, compiled for size there.
pub enum Codec {}

impl rheon_polars::Codec for Codec {
    fn load_bank(
        bytes: &[u8],
        expected_specs: Option<&[Spec]>,
        max_total_bytes: Option<f64>,
    ) -> Result<Bank, String> {
        rheon_load::bank_with_total(bytes, expected_specs, max_total_bytes)
    }
}

/// A bank's state file and JSON export, under their plain names.
pub trait BankFiles: Sized {
    /// The bank as versioned msgpack: [`Bank::save_bytes_in`].
    ///
    /// # Errors
    ///
    /// [`Bank::save_bytes_in`]'s.
    fn save_bytes(&self) -> Result<Vec<u8>, String>;

    /// The bank's state to `path`, atomically: [`Bank::save_in`].
    ///
    /// # Errors
    ///
    /// [`Bank::save_in`]'s.
    fn save(&self, path: &Path) -> std::io::Result<()>;

    /// The same state as JSON, an export: [`Bank::save_json_string_in`].
    ///
    /// # Errors
    ///
    /// [`Bank::save_json_string_in`]'s.
    fn save_json_string(&self, pretty: bool) -> Result<String, String>;

    /// A bank from its saved bytes: [`Bank::load_bytes_in`].
    ///
    /// # Errors
    ///
    /// [`Bank::load_bytes_in`]'s.
    fn load_bytes(bytes: &[u8], expected_specs: Option<&[Spec]>) -> Result<Self, String>;

    /// [`BankFiles::load_bytes`] under a total memory cap:
    /// [`Bank::load_bytes_with_total_in`].
    ///
    /// # Errors
    ///
    /// [`Bank::load_bytes_with_total_in`]'s.
    fn load_bytes_with_total(
        bytes: &[u8],
        expected_specs: Option<&[Spec]>,
        max_total_bytes: Option<f64>,
    ) -> Result<Self, String>;

    /// [`BankFiles::load_bytes`] over a file: [`Bank::load_in`].
    ///
    /// # Errors
    ///
    /// [`Bank::load_in`]'s.
    fn load(path: &Path, expected_specs: Option<&[Spec]>) -> Result<Self, String>;
}

impl BankFiles for Bank {
    fn save_bytes(&self) -> Result<Vec<u8>, String> {
        self.save_bytes_in::<Codec>()
    }

    fn save(&self, path: &Path) -> std::io::Result<()> {
        self.save_in::<Codec>(path)
    }

    fn save_json_string(&self, pretty: bool) -> Result<String, String> {
        self.save_json_string_in::<Codec>(pretty)
    }

    fn load_bytes(bytes: &[u8], expected_specs: Option<&[Spec]>) -> Result<Self, String> {
        rheon_load::bank(bytes, expected_specs)
    }

    fn load_bytes_with_total(
        bytes: &[u8],
        expected_specs: Option<&[Spec]>,
        max_total_bytes: Option<f64>,
    ) -> Result<Self, String> {
        rheon_load::bank_with_total(bytes, expected_specs, max_total_bytes)
    }

    fn load(path: &Path, expected_specs: Option<&[Spec]>) -> Result<Self, String> {
        rheon_load::bank_file(path, expected_specs)
    }
}

/// A window run's state file, under its plain names.
pub trait WindowsFiles: Sized {
    /// [`WindowsRun::save_bytes_in`].
    ///
    /// # Errors
    ///
    /// [`WindowsRun::save_bytes_in`]'s.
    fn save_bytes(&self) -> Result<Vec<u8>, String>;

    /// [`WindowsRun::save_bytes_with_in`].
    ///
    /// # Errors
    ///
    /// [`WindowsRun::save_bytes_with_in`]'s.
    fn save_bytes_with(&self, skip_on_resume: usize, input_ended: bool) -> Result<Vec<u8>, String>;

    /// [`WindowsRun::save_in`].
    ///
    /// # Errors
    ///
    /// [`WindowsRun::save_in`]'s.
    fn save(&self, path: &Path) -> std::io::Result<()>;

    /// [`WindowsRun::save_with_in`].
    ///
    /// # Errors
    ///
    /// [`WindowsRun::save_with_in`]'s.
    fn save_with(
        &self,
        path: &Path,
        skip_on_resume: usize,
        input_ended: bool,
    ) -> std::io::Result<()>;

    /// [`WindowsRun::load_bytes_in`].
    ///
    /// # Errors
    ///
    /// [`WindowsRun::load_bytes_in`]'s.
    fn load_bytes(bytes: &[u8], config: WindowsConfig, input: &Schema) -> Result<Self, Refused>;
}

impl WindowsFiles for WindowsRun {
    fn save_bytes(&self) -> Result<Vec<u8>, String> {
        self.save_bytes_in::<Codec>()
    }

    fn save_bytes_with(&self, skip_on_resume: usize, input_ended: bool) -> Result<Vec<u8>, String> {
        self.save_bytes_with_in::<Codec>(skip_on_resume, input_ended)
    }

    fn save(&self, path: &Path) -> std::io::Result<()> {
        self.save_in::<Codec>(path)
    }

    fn save_with(
        &self,
        path: &Path,
        skip_on_resume: usize,
        input_ended: bool,
    ) -> std::io::Result<()> {
        self.save_with_in::<Codec>(path, skip_on_resume, input_ended)
    }

    fn load_bytes(bytes: &[u8], config: WindowsConfig, input: &Schema) -> Result<Self, Refused> {
        rheon_load::windows(bytes, config, input)
    }
}

/// A run's bank, opened from its `load_state` or fresh, under the plain
/// names.
pub trait RunFiles {
    /// [`RunConfig::open_bank_in`].
    ///
    /// # Errors
    ///
    /// [`RunConfig::open_bank_in`]'s.
    fn open_bank(&self) -> PolarsResult<Bank>;

    /// [`RunConfig::dry_run_in`].
    ///
    /// # Errors
    ///
    /// [`RunConfig::dry_run_in`]'s.
    fn dry_run(&self) -> PolarsResult<()>;
}

impl RunFiles for RunConfig {
    fn open_bank(&self) -> PolarsResult<Bank> {
        self.open_bank_in::<Codec>()
    }

    fn dry_run(&self) -> PolarsResult<()> {
        self.dry_run_in::<Codec>()
    }
}

/// The configuration a spec resolves to, as JSON:
/// [`rheon_polars::resolved_defaults_in`].
///
/// # Errors
///
/// [`rheon_polars::resolved_defaults_in`]'s.
pub fn resolved_defaults(spec: &Spec) -> Result<serde_json::Value, String> {
    rheon_polars::resolved_defaults_in::<Codec>(spec)
}

/// A run from its config: [`rheon_polars::run_config_in`].
///
/// # Errors
///
/// [`rheon_polars::run_config_in`]'s.
pub fn run_config(
    cfg: &RunConfig,
    mut progress: impl FnMut(RunStats) -> PolarsResult<()>,
) -> PolarsResult<RunStats> {
    run_config_reported(cfg, &mut progress).map(|(stats, _)| stats)
}

/// [`run_config`], with the run's closing lines on readiness:
/// [`rheon_polars::run_config_reported_in`].
///
/// # Errors
///
/// [`rheon_polars::run_config_reported_in`]'s.
pub fn run_config_reported(
    cfg: &RunConfig,
    mut progress: impl FnMut(RunStats) -> PolarsResult<()>,
) -> PolarsResult<(RunStats, Vec<String>)> {
    reported(cfg, &mut progress)
}

/// [`run_config`] over a source of the caller's choosing:
/// [`rheon_polars::run_config_on_in`].
///
/// # Errors
///
/// [`rheon_polars::run_config_on_in`]'s.
pub fn run_config_on(
    cfg: &RunConfig,
    input: Input<'_>,
    mut progress: impl FnMut(RunStats) -> PolarsResult<()>,
) -> PolarsResult<RunStats> {
    run_config_on_reported(cfg, input, &mut progress).map(|(stats, _)| stats)
}

/// [`run_config_on`], with [`run_config_reported`]'s closing lines:
/// [`rheon_polars::run_config_on_reported_in`].
///
/// # Errors
///
/// [`rheon_polars::run_config_on_reported_in`]'s.
pub fn run_config_on_reported(
    cfg: &RunConfig,
    input: Input<'_>,
    mut progress: impl FnMut(RunStats) -> PolarsResult<()>,
) -> PolarsResult<(RunStats, Vec<String>)> {
    on_reported(cfg, input, &mut progress)
}

/// The progress callback behind a `dyn`, so the run and the bank's save
/// and load it reaches are generated here once, not again in each caller's
/// crate for its own closure's type.
type Progress<'a> = &'a mut dyn FnMut(RunStats) -> PolarsResult<()>;

fn reported(cfg: &RunConfig, progress: Progress<'_>) -> PolarsResult<(RunStats, Vec<String>)> {
    rheon_polars::run_config_reported_in::<Codec>(cfg, progress)
}

fn on_reported(
    cfg: &RunConfig,
    input: Input<'_>,
    progress: Progress<'_>,
) -> PolarsResult<(RunStats, Vec<String>)> {
    rheon_polars::run_config_on_reported_in::<Codec>(cfg, input, progress)
}
