//! The bank: a set of specs, each holding a stream of state a group.

use rheon_codec::BankFiles;
use rheon_polars::InputRows;

use crate::error::{Error, ErrorKind};
use crate::input::Batch;
use crate::output::{Output, output};
use crate::spec::Spec;

/// A group's key: the text of its value in the spec's `group` column, as
/// the Python package shows it (an integer key `17` is `"17"`), or no text
/// for a null. A spec with no `group` has the one key `""`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GroupKey(Option<String>);

impl GroupKey {
    /// The key of the group whose value's text is `key`.
    #[must_use]
    pub fn new(key: impl Into<String>) -> Self {
        Self(Some(key.into()))
    }

    /// The key of the rows whose group value is null.
    #[must_use]
    pub fn null() -> Self {
        Self(None)
    }

    /// The text, `None` for the null key.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        self.0.as_deref()
    }

    fn of(k: rheon_polars::GroupKey) -> Self {
        Self(k.0)
    }

    fn inner(&self) -> rheon_polars::GroupKey {
        rheon_polars::GroupKey(self.0.clone())
    }
}

/// A clock value as a stream keeps it.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Clock {
    /// A number clock, in its own units.
    F64(f64),
    /// An integer clock, in its own units.
    I64(i64),
    /// A temporal clock (`Datetime`, `Date`, `Duration`), in nanoseconds:
    /// since 1970-01-01 UTC for an instant or a date.
    Nanos(i64),
}

/// A group a spec holds state for ([`Bank::groups`]).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct GroupInfo {
    pub key: GroupKey,
    /// The group's rows the stream took: every row routed to it but those
    /// its missing values made it skip.
    pub rows: u64,
    /// The clock value the next row is measured from; `None` before the
    /// first row and for a spec with no clock column.
    pub last_clock: Option<Clock>,
}

/// A bank of specs fed one batch at a time: the Python package's
/// `ModelBank`, with the same arithmetic, the same state files and the same
/// refusals.
///
/// Every call over a batch reads each spec's columns from it, by name; a
/// batch may hold columns no spec reads. A group's batches must arrive in
/// the group's stream order, and the output does not depend on how a
/// stream is cut into batches.
pub struct Bank {
    pub(crate) inner: rheon_polars::Bank,
}

impl std::fmt::Debug for Bank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names: Vec<&str> = self.inner.specs().iter().map(|s| s.name.as_str()).collect();
        f.debug_struct("Bank")
            .field("specs", &names)
            .field("rows_fed", &self.inner.rows_fed())
            .finish_non_exhaustive()
    }
}

fn refused(kind: ErrorKind) -> impl Fn(String) -> Error {
    move |e| Error::new(kind, e)
}

impl Bank {
    /// A bank of `specs`, each checked and its models built now, so a
    /// parameter the bank refuses is refused here and not at the first
    /// batch.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Spec`]: no specs, two of one name, or a spec the bank
    /// refuses.
    pub fn new(specs: Vec<Spec>) -> Result<Self, Error> {
        let specs = specs.into_iter().map(|s| s.0).collect();
        rheon_polars::Bank::new(specs)
            .map(|inner| Self { inner })
            .map_err(refused(ErrorKind::Spec))
    }

    /// A bank from the bytes [`Self::save_bytes`] wrote, or the Python
    /// `ModelBank.save` and `save_bytes` wrote, on any operating system: it
    /// goes on from the row after the last one the saved bank learned.
    ///
    /// The file carries its specs. Given `expected`, the load is refused
    /// unless they are the file's: how a job that resumes checks the state
    /// it found belongs to the bank it means to run.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::State`]: not a bank's state, a state a newer build
    /// wrote, or specs other than `expected`.
    pub fn load_bytes(bytes: &[u8], expected: Option<&[Spec]>) -> Result<Self, Error> {
        let expected: Option<Vec<rheon_polars::Spec>> =
            expected.map(|s| s.iter().map(|s| s.0.clone()).collect());
        rheon_polars::Bank::load_bytes(bytes, expected.as_deref())
            .map(|inner| Self { inner })
            .map_err(refused(ErrorKind::State))
    }

    /// The state written to `path` whole or not at all, as the Python
    /// `ModelBank.save` and the command line write it: a temporary beside
    /// it, synced and renamed over it, so a crash leaves the old file or the
    /// new one, never a part. `fs::write` truncates first, and a write cut
    /// short loses the previous state.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Io`]: the filesystem's, naming the path, the old file
    /// left as it was. [`ErrorKind::Refused`]: a refused batch left the bank
    /// unable to go on (see [`Self::fit_predict`]); the file is not touched.
    pub fn save(&self, path: &std::path::Path) -> Result<(), Error> {
        self.inner
            .refuse_if_broken()
            .map_err(|e| Error::new(ErrorKind::Refused, e.to_string()))?;
        self.inner
            .save(path)
            .map_err(|e| Error::new(ErrorKind::Io, format!("{}: {e}", path.display())))
    }

    /// A bank from the state file at `path`, as [`Self::load_bytes`] reads
    /// its bytes.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Io`]: the file cannot be read; [`ErrorKind::State`]: as
    /// [`Self::load_bytes`].
    pub fn load(path: &std::path::Path, expected: Option<&[Spec]>) -> Result<Self, Error> {
        let bytes = std::fs::read(path)
            .map_err(|e| Error::new(ErrorKind::Io, format!("{}: {e}", path.display())))?;
        Self::load_bytes(&bytes, expected)
    }

    /// The state as the bytes [`Self::load_bytes`] and the Python
    /// `ModelBank.load` read: the bytes the Python `ModelBank.save_bytes`
    /// writes for the same bank, byte for byte.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Refused`]: a refused batch left the bank unable to go on
    /// (see [`Self::fit_predict`]).
    pub fn save_bytes(&self) -> Result<Vec<u8>, Error> {
        self.inner.save_bytes().map_err(refused(ErrorKind::Refused))
    }

    /// The specs, with every field the bank fills in.
    #[must_use]
    pub fn specs(&self) -> Vec<Spec> {
        self.inner.specs().iter().cloned().map(Spec).collect()
    }

    /// Score `batch` against the bank as it stands, learning nothing: the
    /// output [`Self::fit_predict`] would give, less what only learning
    /// writes. A batch may leave out the targets. A group the bank has not
    /// seen scores as nulls.
    ///
    /// # Errors
    ///
    /// As [`Self::fit_predict`]'s, less a missing target.
    pub fn predict(&self, batch: &Batch) -> Result<Vec<Output>, Error> {
        // Before the batch is read: a broken bank refuses whatever the
        // batch holds, as the frame path does.
        self.inner
            .refuse_if_broken()
            .map_err(|e| Error::from_polars(&e))?;
        let chunk = self.chunk(batch)?;
        let arrays = self
            .inner
            .predict_arrow(&chunk)
            .map_err(|e| Error::from_polars(&e))?;
        self.outputs(&arrays)
    }

    /// Predict each row of `batch`, then learn it: one [`Output`] a spec, in
    /// spec order. A row's prediction comes from the state before its own
    /// target is learned, so it is out of sample.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::ColumnNotFound`] for a column a spec reads that the
    /// batch has not got; [`ErrorKind::WrongType`] for a column of a type
    /// its role cannot read; [`ErrorKind::Duplicate`] for a spec named like
    /// a column of the batch; [`ErrorKind::Refused`] for a clock that is
    /// null or not finite or runs backwards in a group, a negative weight, a
    /// label not among the declared classes, and the bank's other refusals,
    /// each naming the spec, the column and the row. A refused batch leaves
    /// the bank as it was, so the corrected batch can be fed, but for a
    /// window past its budget under `drift_action = "reset"`, found only as
    /// rows are learned: then every later call is refused, and the bank
    /// goes on from its last saved state.
    pub fn fit_predict(&mut self, batch: &Batch) -> Result<Vec<Output>, Error> {
        let arrays = self.learn(batch, false)?;
        self.outputs(&arrays)
    }

    /// Learn `batch` and keep no prediction: the Python `ModelBank.fit`.
    /// Unlike [`Self::fit_predict`] this runs a spec whose embargo is
    /// shorter than its formula targets' longest forward window, learning
    /// each row once its window closes.
    ///
    /// # Errors
    ///
    /// As [`Self::fit_predict`]'s, less that refusal.
    pub fn fit(&mut self, batch: &Batch) -> Result<(), Error> {
        self.learn(batch, true).map(drop)
    }

    /// Advance the bank's clock to `clock` without feeding a new row,
    /// releasing and learning every held row whose wait (`embargo` or
    /// `label_clock`) has matured, and learning nothing else.
    ///
    /// Returns the total number of held rows released across all specs and
    /// groups. Validation and state-cap checks run before any stream is
    /// mutated, so a refusal leaves the bank unchanged.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::WrongType`] if `clock` does not match a spec's clock
    /// type; [`ErrorKind::Refused`] if `clock` is non-finite, steps backward
    /// behind a stream's last clock, overflows clock arithmetic, exceeds a
    /// state cap or window budget, or if the bank is broken.
    pub fn drain_to(&mut self, clock: Clock) -> Result<u64, Error> {
        let cv = match clock {
            Clock::F64(x) => rheon_polars::rheon_core::ClockValue::F64(x),
            Clock::I64(v) => rheon_polars::rheon_core::ClockValue::I64(v),
            Clock::Nanos(ns) => rheon_polars::rheon_core::ClockValue::Ns(ns),
        };
        self.inner.drain_to(cv).map_err(|e| Error::from_polars(&e))
    }

    fn learn(
        &mut self,
        batch: &Batch,
        learn_only: bool,
    ) -> Result<Vec<polars_arrow::array::StructArray>, Error> {
        self.inner
            .refuse_if_broken()
            .map_err(|e| Error::from_polars(&e))?;
        let chunk = self.chunk(batch)?;
        self.inner
            .fit_predict_arrow_with(&chunk, learn_only)
            .map_err(|e| Error::from_polars(&e))
    }

    /// `batch` as the chunk the bank reads, every type decided as the
    /// frame path decides it: the same function builds it from the same
    /// frame.
    pub(crate) fn chunk(&self, batch: &Batch) -> Result<rheon_polars::ArrowChunk, Error> {
        rheon_polars::chunk_from_frame_rows(
            &batch.frame,
            self.inner.specs(),
            InputRows::from_base(batch.row_base),
        )
        .map_err(|e| Error::from_polars(&e))
    }

    pub(crate) fn outputs(
        &self,
        arrays: &[polars_arrow::array::StructArray],
    ) -> Result<Vec<Output>, Error> {
        self.inner
            .specs()
            .iter()
            .zip(arrays)
            .map(|(s, a)| output(&s.name, a))
            .collect()
    }

    /// Per spec, in spec order, each group's count of solves that needed a
    /// jitter or failed, as `(key, count)` in key order: a solve never
    /// returns `NaN` silently, so this is how degenerate inputs show.
    #[must_use]
    pub fn solve_failures(&self) -> Vec<Vec<(GroupKey, u64)>> {
        self.inner
            .solve_failures()
            .into_iter()
            .map(|v| v.into_iter().map(|(k, n)| (GroupKey::of(k), n)).collect())
            .collect()
    }

    /// Per spec, in spec order, the groups it holds state for, in key
    /// order. A group's state lives until [`Self::drop_groups`] removes it,
    /// so this is how a long-running bank finds the groups gone quiet.
    #[must_use]
    pub fn groups(&self) -> Vec<Vec<GroupInfo>> {
        self.inner
            .groups()
            .into_iter()
            .map(|v| {
                v.into_iter()
                    .map(|(key, rows, clock)| GroupInfo {
                        key: GroupKey::of(key),
                        rows,
                        last_clock: clock.map(|c| match c {
                            rheon_polars::rheon_core::ClockValue::F64(x) => Clock::F64(x),
                            rheon_polars::rheon_core::ClockValue::I64(x) => Clock::I64(x),
                            rheon_polars::rheon_core::ClockValue::Ns(x) => Clock::Nanos(x),
                        }),
                    })
                    .collect()
            })
            .collect()
    }

    /// The rows fed so far, over every batch and spec's groups: skipped
    /// rows and dropped groups included.
    #[must_use]
    pub fn rows_fed(&self) -> u64 {
        self.inner.rows_fed()
    }

    /// Whether a previous batch was refused after the bank had learned part of
    /// it.
    ///
    /// A broken bank refuses every further [`Self::fit`], [`Self::predict`],
    /// [`Self::fit_predict`], [`Self::save`], [`Self::save_bytes`] and
    /// [`Self::drop_groups`] call until the caller reloads a saved state or
    /// builds a new bank. A call stopped by a panic after the bank began to
    /// learn its batch leaves it broken too.
    #[must_use]
    pub fn is_broken(&self) -> bool {
        self.inner.is_broken()
    }

    /// Forget these groups -- in every spec, or in spec `spec` (an index in
    /// spec order) -- and return how many groups' states went. A group seen
    /// again after it is dropped starts cold, as a group never seen does.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Refused`]: a refused batch left the bank unable to go
    /// on (see [`Self::is_broken`]). [`ErrorKind::Argument`]: `spec` is not
    /// a spec's index.
    pub fn drop_groups(&mut self, keys: &[GroupKey], spec: Option<usize>) -> Result<usize, Error> {
        self.inner
            .refuse_if_broken()
            .map_err(|e| Error::new(ErrorKind::Refused, e.to_string()))?;
        let keys: Vec<rheon_polars::GroupKey> = keys.iter().map(GroupKey::inner).collect();
        self.inner
            .drop_groups(&keys, spec)
            .map_err(refused(ErrorKind::Argument))
    }

    /// Forget every group whose last clock is before `before` -- in every
    /// spec that reads a clock column, or in spec `spec` (an index in spec
    /// order) -- and return how many groups' states went: one call for a
    /// loop's sweep of the groups that have gone quiet, the same as
    /// [`Self::drop_groups`] with the keys [`Self::groups`] gives a
    /// `last_clock` before `before` for.
    ///
    /// The comparison is strict: a group whose last clock is `before` is
    /// kept. The last clock is the one the next row is measured from. A row
    /// of weight 0 moves it nowhere, so such a row does not keep a group
    /// alive; a row with a missing value that the null policy skipped does
    /// move it. A group with no last clock yet, every row it was routed
    /// having weighed 0, has nothing to be before `before` and is kept. A
    /// temporal clock is compared in its integer nanoseconds, exactly. With
    /// no `spec`, a spec with no clock column is left as it is.
    ///
    /// Every refusal is made before any group is dropped.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::WrongType`]: `before` is not of the type of a selected
    /// spec's clock column. [`ErrorKind::Argument`]: `spec` is not a spec's
    /// index. [`ErrorKind::Refused`]: a refused batch left the bank unable
    /// to go on (see [`Self::is_broken`]), `spec` has no clock column, no
    /// spec reads a clock column, or `before` is not finite.
    pub fn drop_groups_before(
        &mut self,
        before: Clock,
        spec: Option<usize>,
    ) -> Result<usize, Error> {
        let n = self.inner.specs().len();
        if let Some(si) = spec
            && si >= n
        {
            return Err(Error::new(
                ErrorKind::Argument,
                format!(
                    "spec: index {si} is out of range for a bank of {n} specs. Give an index \
                     below {n}."
                ),
            ));
        }
        let cv = match before {
            Clock::F64(x) => rheon_polars::rheon_core::ClockValue::F64(x),
            Clock::I64(v) => rheon_polars::rheon_core::ClockValue::I64(v),
            Clock::Nanos(ns) => rheon_polars::rheon_core::ClockValue::Ns(ns),
        };
        self.inner
            .drop_groups_before(cv, spec)
            .map_err(|e| Error::from_polars(&e))
    }

    /// Run on a pool of `threads` threads, or on the process's shared pool
    /// for `None`. The numbers and the state are the same at any count.
    ///
    /// `Some(1)` keeps the bank's work on one core: a call too small to
    /// gain from a pool -- under about 1,500 units of rows times each spec's
    /// `(features + 1)^2`, or any call under 4,096 rows of one ungrouped
    /// spec -- runs on the calling thread, and any other on the pool's one
    /// thread while the caller waits. The bank's pool is then that one
    /// thread, and the process's shared pool, sized to the machine, is not
    /// started for it.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Argument`]: `Some(0)`, or a count the system will not
    /// start threads for; the bank keeps its pool.
    pub fn set_threads(&mut self, threads: Option<usize>) -> Result<(), Error> {
        self.inner
            .set_threads(threads)
            .map_err(|e| Error::new(ErrorKind::Argument, e.to_string()))
    }

    /// `max_total_bytes`: what the bank may hold in all, every group of every
    /// spec, the closed rows waiting and the notices not yet taken; `inf`
    /// for no bound. `None`, the default, is 1 GiB, said in a notice at half
    /// of it and at it and never refused. Set, a chunk that would open groups
    /// past it, or that comes after a chunk that took the bank past it, is
    /// refused whole and the bank is left as it was. A setting of the run:
    /// the state does not carry it, and a loaded bank takes the caller's.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Argument`]: a cap that is not a number above 0.
    pub fn set_max_total_bytes(&mut self, cap: Option<f64>) -> Result<(), Error> {
        self.inner
            .set_max_total_bytes(cap)
            .map_err(|e| Error::new(ErrorKind::Argument, e))
    }

    /// The bytes the bank holds in all, as `max_total_bytes` counts them.
    pub fn total_bytes(&self) -> u64 {
        self.inner.total_bytes()
    }

    /// The readiness notices raised since the last call -- a spec whose
    /// diagnostic waits on a setting, a group whose fit is withheld for a
    /// reason worth saying once -- each naming its spec. The Python package
    /// issues them as warnings.
    pub fn take_notices(&mut self) -> Vec<String> {
        self.inner.take_notices()
    }
}
