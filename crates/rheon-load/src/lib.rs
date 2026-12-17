//! A bank's state file and a window run's, decoded: `rheon-polars`' load
//! entry points, compiled here, for size.
//!
//! The msgpack decoding of every type a state holds is generated where a
//! load names its codec (`rheon_polars`' `codec` module has the
//! mechanism), and it is most of that code: on the release wheel's build
//! (aarch64-apple-darwin, three jobs, thin LTO) it was 2.8M of `rheon-codec`'s
//! 9.4M lines of optimized IR, in one codegen unit however many the crate
//! is given, since every instance is filed under `rmp_serde`'s decoder. In
//! the wheel's link that unit was optimized beside `rheon-core`'s and
//! `rheon-polars`' own, and the three took the link to 6.7 GB. Compiled for
//! size here (the workspace manifest's `[profile.release.package]`), it
//! inlines less, and the link peaks at 5.4 GB; at `opt-level` 2 it was
//! still 6.7 GB. The saving's cost is a load's time: a bank of 5,000 group
//! states (23 MB) loaded 3% slower than with every crate at one unit and
//! full optimization, against 1% at full optimization here (the median of
//! 12 interleaved rounds, each the best of nine loads). The encoding, which
//! lost a third of a save's time at that setting, stays in `rheon-codec`,
//! compiled for speed.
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
