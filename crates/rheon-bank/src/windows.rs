//! Window operators over a stream: the Python package's
//! `rheon.polars.stream.with_windows`, fed [`Batch`]es.

use crate::error::{Error, ErrorKind};
use crate::input::Batch;
use rheon_codec::WindowsFiles;

/// A run of window operators over one ordered stream: exponentially
/// weighted means, sums, rates, variances and quantiles looking back or
/// ahead, rolling extremes, ranks and quantiles, seasonal profiles
/// (`ewm_profile`), statistics across groups at each stamp of the clock
/// (`cross_mean`, `cross_std`, `cross_rank`, ...), and the row operators
/// (`increment`, `tick_sign`, `run_length`, the clock's lags). It is the
/// Python package's `rheon.polars.stream.with_windows`, the same code, so
/// a stream fed here gives the Python call's columns to the bit and the two
/// read each other's state.
///
/// Each call is fed the next [`Batch`] of the stream and returns the rows
/// it resolved, in order, each with the input's columns and one column a
/// formula beside them. A row whose formula looks ahead waits until the
/// rows that resolve it have come, so a batch can return fewer rows than it
/// was fed, and a later one more. The returned batch is fed on to a
/// [`crate::Bank`] as it is.
///
/// ```
/// use rheon_bank::{Batch, Column, Windows};
///
/// // The JSON `with_windows` is given: each formula named, as a compact
/// // tree -- an operator, its input and its keywords -- and the clock.
/// let config = r#"{
///     "formulas": [{"name": "m", "tree": ["ewm_mean", ["col", "x"], {"half_life": 2.0}]}],
///     "clock": "t",
///     "gap_cap": 10.0
/// }"#;
/// let t = [0.0, 1.0, 2.0, 3.0];
/// let x = [1.0, 3.0, 5.0, 7.0];
/// let batch = Batch::new(&[Column::f64("t", &t), Column::f64("x", &x)])?;
/// let mut windows = Windows::new(config, &batch)?;
/// // The last row waits: a row of the same stamp could still come.
/// let out = windows.feed(&batch)?;
/// assert_eq!(out.height(), 3);
/// assert_eq!(out.field("m")?.f64_at(0), Some(1.0));
/// // The end of the stream lets it out: Polars' `ewm_mean_by` of the rows.
/// let last = windows.finish()?.field("m")?.f64_at(0).unwrap();
/// assert!((last - 3.878_68).abs() < 1e-5);
/// # Ok::<(), rheon_bank::Error>(())
/// ```
///
/// # The configuration
///
/// The JSON object `with_windows` writes for its native run:
///
/// - `formulas`: a list of `{"name": ..., "tree": ...}`, the output
///   column's name and its formula. A formula is a compact list tree, the
///   form a spec's formula target and a saved state carry, and stable across
///   releases: `["col", "x"]` reads a column, `["lit", 1.5]` is a number
///   (`["lit"]` is null), an operator node is `[name, input, {keywords}]`
///   with the keywords the Python operator of that name takes, and `"+"`,
///   `"-"`, `"*"`, `"/"`, the comparisons and the element-wise functions
///   combine them, as `["-", ["col", "x"], ["ewm_mean", ["col", "x"],
///   {"half_life": "10m"}]]`. The Python package writes the tree of any
///   expression it is given; a Rust program writes it by hand or keeps the
///   Python call's.
/// - `clock`, `gap_cap`, `restart_after_step_back`, `on_step_back`,
///   `session`, `session_gap` and `group`: the clock and the stream's keys,
///   each as `with_windows` takes it. A span of the clock is a number of its
///   units, or on a temporal clock a duration's text such as `"5m"`.
///
/// A bare `Infinity`, as Python's `json.dumps` writes an infinite float, is
/// read as the string `"inf"`.
pub struct Windows {
    run: rheon_polars::WindowsRun,
}

impl std::fmt::Debug for Windows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Windows")
            .field("needed", &self.run.needed())
            .field("held", &self.run.held())
            .finish_non_exhaustive()
    }
}

fn refused(r: rheon_polars::Refused) -> Error {
    let kind = if r.is_wrong_type() {
        ErrorKind::WrongType
    } else {
        ErrorKind::Refused
    };
    Error::new(kind, r.into_string())
}

fn config_of(json: &str) -> Result<rheon_polars::WindowsConfig, Error> {
    crate::spec::parse_named(json, "windows", ErrorKind::Argument)
}

impl Windows {
    /// A run of `config` (the JSON above) over a stream whose columns, and
    /// their types, are `input`'s: its rows are not read, so the first
    /// batch of the stream, or one of no rows, serves.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Argument`]: the configuration's JSON does not parse.
    /// [`ErrorKind::Refused`]: a formula or a setting the run refuses, as
    /// the Python call raises `ValueError`. [`ErrorKind::WrongType`]: a
    /// column of a type its role cannot read.
    pub fn new(config: &str, input: &Batch) -> Result<Self, Error> {
        let config = config_of(config)?;
        let unread = config.refuse_unread_session_gap();
        let run = rheon_polars::WindowsRun::new(config, input.frame.schema()).map_err(refused)?;
        unread.map_err(refused)?;
        Ok(Self { run })
    }

    /// A run that goes on from the bytes [`Self::save_bytes`] wrote, or the
    /// Python call's `save_state` wrote, for the same `config`.
    ///
    /// # Errors
    ///
    /// As [`Self::new`]'s; [`ErrorKind::Refused`] also for bytes that are
    /// not a window run's state, or a state saved by another call.
    pub fn load_bytes(state: &[u8], config: &str, input: &Batch) -> Result<Self, Error> {
        let config = config_of(config)?;
        let unread = config.refuse_unread_session_gap();
        let run = rheon_polars::WindowsRun::load_bytes(state, config, input.frame.schema())
            .map_err(refused)?;
        unread.map_err(refused)?;
        Ok(Self { run })
    }

    /// The run with what all its groups may hold together capped at `cap`
    /// bytes, as the Python call's `max_total_bytes`: `None` for the default
    /// of 1 GiB, infinity for no cap.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Argument`]: a cap that is not a number of bytes above 0.
    pub fn with_max_total_bytes(self, cap: Option<f64>) -> Result<Self, Error> {
        self.run
            .with_max_total_bytes(cap)
            .map(|run| Self { run })
            .map_err(|e| Error::new(ErrorKind::Argument, e))
    }

    /// The next batch of the stream: the rows it resolved, in order, with
    /// the input's columns and each formula's.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::ColumnNotFound`]: a column the formulas or the clock
    /// read is not in the batch. [`ErrorKind::Refused`]: a clock that steps
    /// back where the settings refuse it, a state past its cap, and the
    /// like.
    pub fn feed(&mut self, batch: &Batch) -> Result<Batch, Error> {
        self.run
            .feed(&batch.frame, None)
            .map(Batch::from_frame)
            .map_err(|e| Error::from_polars(&e))
    }

    /// The end of the stream: every row still waiting, each window looking
    /// ahead that is still open over it null. Call it once, after the last
    /// batch, where the run is not to be saved and resumed.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Refused`]: a resumed run whose input ended before the
    /// rows its state was to skip.
    pub fn finish(&mut self) -> Result<Batch, Error> {
        self.run
            .finish()
            .map(Batch::from_frame)
            .map_err(|e| Error::from_polars(&e))
    }

    /// The end of this part of the stream, before [`Self::save_bytes`]: the
    /// rows whose windows looking back waited on the last stamp, read as
    /// they stand, and every row after them whose windows looking ahead have
    /// closed. A run resumed from the state is refused an input that starts
    /// at that stamp, so no row can join those windows later, and two runs
    /// give what one run over the whole stream gives. The rows whose windows
    /// look ahead past the end stay in the state, and the resumed run returns
    /// them first.
    ///
    /// # Errors
    ///
    /// As [`Self::finish`]'s.
    pub fn settle(&mut self) -> Result<Batch, Error> {
        self.run
            .settle()
            .map(Batch::from_frame)
            .map_err(|e| Error::from_polars(&e))
    }

    /// The state as bytes: the windows' sums, and the rows still waiting,
    /// which a run loaded from them returns first. The bytes are the
    /// Python call's for the same stream, whichever wrote them.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::State`]: the rows held cannot be written.
    pub fn save_bytes(&self) -> Result<Vec<u8>, Error> {
        self.run
            .save_bytes()
            .map_err(|e| Error::new(ErrorKind::State, e))
    }

    /// The columns the formulas, the clock and the keys read: what a batch
    /// must hold.
    #[must_use]
    pub fn needed(&self) -> Vec<String> {
        self.run.needed()
    }

    /// The bytes the run holds now, as its total counts them.
    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        self.run.total_bytes()
    }

    /// The warning an operator raised once its state passed half of its
    /// `max_state_bytes`, once a run; taken by the call.
    pub fn take_warning(&mut self) -> Option<String> {
        self.run.take_warning()
    }

    /// The notices of the rows skipped under `on_step_back = "skip"`, taken
    /// by the call.
    pub fn take_notices(&mut self) -> Vec<String> {
        self.run.take_notices()
    }
}
