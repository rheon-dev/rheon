//! A pipeline checkpoint: the states of a run's chained stages in one
//! file, as the Python package's `rp.stream.save_checkpoint` writes it and
//! `load_checkpoint` reads it, so a Rust runner takes over a Python job's
//! checkpoint and the other way round. Each stage is its kind's state file,
//! byte for byte: a bank's stage loads with [`crate::Bank::load_bytes`].
//!
//! ```
//! use rheon_bank::{Bank, Spec, checkpoint};
//!
//! let spec = Spec::from_json(r#"{"name": "m", "model": {"type": "ewridge"},
//!     "targets": ["y"], "features": ["x"], "half_life": 50.0}"#).unwrap();
//! let bank = Bank::new(vec![spec]).unwrap();
//! let state = bank.save_bytes().unwrap();
//! let bytes = checkpoint::bytes(&[("bank", &state)]).unwrap();
//! let stages = checkpoint::load(&bytes).unwrap();
//! assert_eq!(stages[0].name, "bank");
//! let again = Bank::load_bytes(&stages[0].state, None).unwrap();
//! # let _ = again;
//! ```

use std::path::Path;

pub use rheon_polars::{Stage, StateKind};

use crate::{Error, ErrorKind};

/// The checkpoint's bytes from `stages`, each a name and a state file's
/// bytes, in the order to keep them.
///
/// # Errors
///
/// [`ErrorKind::State`]: no stage, a name empty or given twice, or a state
/// that is not one this build saves, is damaged, or is a checkpoint.
pub fn bytes(stages: &[(&str, &[u8])]) -> Result<Vec<u8>, Error> {
    rheon_polars::checkpoint_bytes(stages).map_err(|e| Error::new(ErrorKind::State, e))
}

/// The checkpoint of `stages` written to `path` whole or not at all, and
/// durably: on macOS and Linux the folder is synced after the rename, so
/// once this returns the new checkpoint survives a power loss.
///
/// # Errors
///
/// [`ErrorKind::State`]: as [`bytes`], the file untouched;
/// [`ErrorKind::Io`]: the filesystem's, naming the path.
pub fn save(path: &Path, stages: &[(&str, &[u8])]) -> Result<(), Error> {
    rheon_polars::save_checkpoint(path, stages).map_err(|e| {
        if e.kind() == std::io::ErrorKind::InvalidInput && e.raw_os_error().is_none() {
            Error::new(ErrorKind::State, e.to_string())
        } else {
            Error::new(ErrorKind::Io, format!("{}: {e}", path.display()))
        }
    })
}

/// The stages of a checkpoint's bytes: each one's name, kind and state.
///
/// # Errors
///
/// [`ErrorKind::State`]: not a checkpoint, a damaged one, or one a newer
/// build wrote.
pub fn load(bytes: &[u8]) -> Result<Vec<Stage>, Error> {
    rheon_polars::load_checkpoint(bytes).map_err(|e| Error::new(ErrorKind::State, e))
}
