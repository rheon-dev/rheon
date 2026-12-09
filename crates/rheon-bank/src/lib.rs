//! The rheon model bank for a Rust program: the Python package's
//! `ModelBank`, fed plain Rust columns, loading the spec JSON and the state
//! files the Python package writes.
//!
//! A [`Bank`] holds a set of [`Spec`]s, each a model with its targets,
//! features, clock and groups, and keeps a stream of state for each group.
//! Each call is fed a [`Batch`] of named columns and returns one [`Output`]
//! a spec. The bank is the one the Python package runs -- the same code,
//! reading each column the way it reads the same column of a Polars frame
//! -- so a stream fed here gives the Python package's numbers to the bit,
//! and the two read and write each other's state files byte for byte.
//!
//! ```
//! use rheon_bank::{Bank, Batch, Column, Spec};
//!
//! // The JSON of a spec dict, as `json.dumps(rheon.spec.ewridge(...))`
//! // writes it. No `clock` column means a row-count clock, so `half_life`
//! // is in rows.
//! let spec = Spec::from_json(r#"{
//!     "name": "ridge",
//!     "model": {"type": "ewridge", "ridge": 1e-6},
//!     "targets": ["y"],
//!     "features": ["x"],
//!     "half_life": 20.0,
//!     "min_weight": 3.0
//! }"#)?;
//! let mut bank = Bank::new(vec![spec])?;
//!
//! let x: Vec<f64> = (0..40).map(|i| (i % 5) as f64).collect();
//! let y: Vec<f64> = x.iter().map(|x| 1.0 + 2.0 * x).collect();
//! let first = Batch::new(&[Column::f64("x", &x[..20]), Column::f64("y", &y[..20])])?;
//!
//! // One output a spec, a field a quantity: `pred_y`, `resid_y`, ... A
//! // row's `pred` comes from the state before its own target is learned,
//! // and is missing until the spec's `min_weight` of rows is in.
//! let out = bank.fit_predict(&first)?;
//! let pred = out[0].field("pred_y").unwrap();
//! assert_eq!(pred.f64_at(0), None);
//! assert!((pred.f64_at(19).unwrap() - 9.0).abs() < 1e-4, "x = 4, so y = 9");
//!
//! // The state as bytes the Python `ModelBank.load` reads too: a loaded
//! // bank goes on where the saved one stopped, with the same output.
//! let bytes = bank.save_bytes()?;
//! let mut resumed = Bank::load_bytes(&bytes, None)?;
//! let rest = Batch::new(&[Column::f64("x", &x[20..]), Column::f64("y", &y[20..])])?;
//! assert_eq!(bank.fit_predict(&rest)?, resumed.fit_predict(&rest)?);
//!
//! // Scoring alone learns nothing, and needs no target.
//! let score = Batch::new(&[Column::f64("x", &[2.0])])?;
//! let pred = resumed.predict(&score)?;
//! assert!((pred[0].field("pred_y").unwrap().f64_at(0).unwrap() - 5.0).abs() < 1e-4);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Columns in, columns out
//!
//! A [`Column`] borrows a slice of `f64`, an integer type, `bool`, `&str`,
//! or the integers of a `Datetime`, `Date` or `Duration`; a mask marks its
//! missing values. Each type is read as the Polars type of the same name
//! would be, so a stream continued from a Python bank's state is given each
//! column in the type the Python bank was given it: an integer clock in its
//! own width, a `Datetime` clock in its unit and zone. A [`Batch`] copies
//! its columns in once and can be fed to any number of banks.
//!
//! An [`Output`] holds a [`Field`] per quantity, in the order
//! [`Spec::output_fields`] names them: its values in the widest Rust type of
//! their kind ([`Values`]), its type as Polars names it ([`DType`]), and
//! which rows have a value.
//!
//! # Calls
//!
//! - [`Bank::fit_predict`] predicts each row, then learns it.
//! - [`Bank::predict`] scores against the bank as it stands and learns
//!   nothing; the batch may leave out the targets.
//! - [`Bank::fit`] learns and keeps no prediction, as the Python
//!   `ModelBank.fit`.
//! - [`Bank::save_bytes`] and [`Bank::load_bytes`] write and read the
//!   state; [`Bank::groups`], [`Bank::drop_groups`] and [`Bank::rows_fed`]
//!   keep a long-running bank's groups in bounds; [`Bank::solve_failures`]
//!   says where a solve needed help; [`Bank::set_threads`] sizes its pool.
//!
//! # Transforms before the bank
//!
//! - [`Windows`] is the Python package's `rheon.polars.stream.with_windows`:
//!   window operators over the stream -- exponentially weighted statistics
//!   looking back or ahead, rolling extremes and quantiles, a seasonal
//!   profile (`ewm_profile`), statistics across groups at each stamp
//!   (`cross_mean` and its kin) -- read from the same JSON configuration,
//!   fed batch by batch, and saved and resumed as the Python call's state.
//! - [`ops::fourier`] and [`ops::calendar_fourier`] are the Python
//!   package's Fourier terms of a fixed period and of a calendar period.
//!
//! Each returns a [`Batch`], which a bank takes as it is and whose columns
//! [`Batch::field`] reads. Their values are the Python package's to the
//! bit, so a bank fed them holds the state a Python bank fed the Python
//! transforms holds, byte for byte.
//!
//! # Two interfaces, and what each is tied to
//!
//! The plain columns above name no Polars or Arrow type, so a program using
//! them does not move when rheon moves to a new Polars: it builds against
//! whatever Polars it uses itself, or none.
//!
//! The [`arrow`] module is the same bank over Arrow arrays, for a program
//! that holds its data in them already. Its types are `polars-arrow`'s at
//! the exact version rheon pins, and they move each time rheon takes a new
//! Polars; the module says what that asks of a program.
//!
//! # Depending on this crate
//!
//! The crate is not on crates.io. A program depends on it from the
//! repository, at a tag:
//!
//! ```toml
//! [dependencies]
//! rheon-bank = { git = "https://github.com/rheon-dev/rheon", tag = "<release tag>" }
//! ```
//!
//! or by `path` from a checkout. It needs a Rust compiler at least as new
//! as the workspace's `rust-version`.
//!
//! # Linking
//!
//! Use it as an ordinary Cargo dependency: Cargo builds it as a Rust
//! library (an rlib) and links it, with the Polars it pins, into the
//! program. It is not offered as a Rust `dylib`. A Rust dylib has no stable
//! ABI, so the program and the dylib must be built by the same compiler
//! with the same standard library and the program built with `-C
//! prefer-dynamic`; and a runner is one binary, with no second artifact to
//! share a copy with. A program that also uses Polars itself, at another
//! version, gets two copies, one each, which Cargo keeps apart as two
//! crates: the plain-column interface passes no Polars value between them.
//! At the same version, Cargo builds one copy for both; a `polars` version
//! requirement the pin cannot meet is refused when Cargo resolves the
//! build.

pub mod arrow;
mod bank;
pub mod checkpoint;
mod error;
mod input;
pub mod ops;
mod output;
mod spec;
mod windows;

pub use bank::{Bank, Clock, GroupInfo, GroupKey};
pub use error::{Error, ErrorKind};
pub use input::{Batch, Column, Data, TimeUnit};
pub use output::{DType, Field, Output, Values};
pub use spec::Spec;
pub use windows::Windows;
