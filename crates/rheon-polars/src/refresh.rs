//! Refresh-time sampling (docs/ENHANCEMENTS.md E58): a common grid for
//! series that tick at their own times.
//!
//! Barndorff-Nielsen, Hansen, Lunde & Shephard's rule, their Definition 1.
//! Given `m` series observed at their own irregular times, a grid point is
//! placed at the first instant by which **every** series has ticked at least
//! once since the previous point:
//!
//! ```text
//! tau_0     = max_i (first tick of series i)
//! tau_{j+1} = max_i (first tick of series i strictly after tau_j)
//! ```
//!
//! and each series contributes its last value at that instant. Two properties
//! make it the right sampler for a correlation over asynchronous data.
//! Nothing is interpolated -- every value in the output was observed -- and
//! the grid adapts: a quiet series slows the whole grid down rather than
//! being carried forward across a stale interval.
//!
//! What it costs is rows. The number of grid points is at most the tick count
//! of the slowest series, so a fast series' ticks are mostly dropped;
//! `retained_fraction` reports how many survived, which is the number to look
//! at before trusting a correlation computed on the result.
//!
//! **Ties are broken by row order.** "Strictly after `tau_j`" is read
//! against the row sequence, not the timestamp alone: a tick that carries
//! the same timestamp as the one that just closed a grid point, but arrives
//! later in the frame, belongs to the next interval. Tick data comes in
//! sequence and a timestamp is rarely finer than the sequence, so row order
//! is the tiebreak the stream actually has -- and it is what makes the
//! sampler chunk-invariant, since a point can be emitted the moment its last
//! series ticks rather than held back until a strictly greater timestamp
//! arrives. Sort the input by time *and* by the
//! order you want within a timestamp.
//!
//! **The staleness caveat** (their §2.1) is worth stating, because the output
//! looks synchronous and is not: a refresh vector is *treated* as observed at
//! `time_refresh`, but each series' value is up to one of its own inter-tick
//! intervals old. `n_obs_<s>` counts a series' ticks between two grid
//! points, of which the grid keeps the last, so a large count is ticks the
//! grid dropped. The series holding the grid up is the one whose tick
//! completes each point: its count is near 1, and its value is the freshest,
//! observed at `time_refresh` itself.
//!
//! # Why a Rust operator
//!
//! The recursion is a sequential scan: whether row `t` closes a grid point
//! depends on every row before it. No window expression writes that, and a
//! per-row Python loop over a tick stream is exactly the cost this library
//! exists to avoid. So the scan is here, per `by` key, `O(m)` a row (or
//! `O(m²)` with `pairs`), and `rheon.stream.refresh_time` wraps it as a
//! lazy source the way the bank is wrapped.

use rheon_core::FixedState;
use std::collections::HashMap;

use polars::prelude::*;
use serde::{Deserialize, Serialize};

use crate::bank::GroupKey;
use crate::stream::usable;

#[cfg(test)]
mod age_tests;
mod held;
#[cfg(test)]
mod held_tests;
pub(crate) use held::{Bin, Cell};
use held::{Held, HeldPoint};

/// One series' state within a group: its last value, whether it has ticked
/// since the last grid point, and how many times.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct SeriesState {
    last: f64,
    seen: bool,
    ticks: u64,
}

/// One group's (or one pair's) refresh state.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct GridState {
    series: Vec<SeriesState>,
    /// Series still to tick before the next grid point; `m` after a point.
    pending: usize,
    /// Under `age` alone (PLAN 556), one a series: the clock of the tick
    /// its last value came from, for each series seen since the last point.
    /// Empty without it, so a run without ages keeps its per-series state
    /// as it was and writes the bytes it did.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    ats: Vec<Option<Instant>>,
}

impl GridState {
    fn new(m: usize, age: bool) -> Self {
        Self {
            series: vec![SeriesState::default(); m],
            pending: m,
            ats: if age { vec![None; m] } else { Vec::new() },
        }
    }

    /// One tick, and under `age` its clock. Returns true when it completed
    /// the set, i.e. this row is a grid point.
    fn tick(&mut self, si: usize, value: f64, at: Option<Instant>) -> bool {
        if let Some(at) = at {
            self.ats[si] = Some(at);
        }
        let s = &mut self.series[si];
        s.last = value;
        // Saturating: a state file can carry a count at the top of its
        // range (task 160, PA5).
        s.ticks = s.ticks.saturating_add(1);
        if !s.seen {
            s.seen = true;
            self.pending -= 1;
        }
        self.pending == 0
    }

    /// Whether a grid read from a file is one this sampler could have left:
    /// `width` series, and `pending` the count of those still unseen, at
    /// least one -- a point closes the moment the last of them ticks. A
    /// narrower grid panicked at the next tick of a series past its width;
    /// a `pending` below the unseen count wrapped below zero, and one above
    /// it never reached zero, so the grid never completed again (task 160,
    /// PA5).
    ///
    /// Under `age` the grid holds a clock for every series seen since the
    /// last point and for no other (a point clears them); without it, none.
    fn fits(&self, width: usize, age: bool) -> bool {
        let unseen = self.series.iter().filter(|s| !s.seen).count();
        let stamped = if age {
            self.ats.len() == width
                && self
                    .ats
                    .iter()
                    .zip(&self.series)
                    .all(|(a, s)| a.is_some() == s.seen)
        } else {
            self.ats.is_empty()
        };
        self.series.len() == width && self.pending >= 1 && self.pending == unseen && stamped
    }

    /// The completed point appended to `out` (each series' last value, the
    /// counts it was made of, under `age` the clocks of its ticks), then
    /// [`Self::close`]'s reset: the three vectors a point were allocated one
    /// by one, and are now three runs of one buffer each.
    fn close_into(&mut self, m: usize, row: usize, pi: usize, out: &mut Points) {
        out.row.push(row);
        out.pi.push(pi);
        for s in self.series.iter_mut() {
            out.last.push(s.last);
            out.ticks.push(s.ticks);
            s.seen = false;
            s.ticks = 0;
        }
        out.ats.extend(self.ats.iter().flatten().copied());
        self.ats.fill(None);
        self.pending = m;
    }
}

/// The sampler: one [`GridState`] per `by` key (or per (key, pair)), fed
/// frames in stream order.
///
/// State lives across `feed` calls, so a stream can arrive in any chunking
/// and give the same grid -- a grid point is a property of the ticks up to
/// it, which is what makes that true.
#[derive(Debug)]
pub struct RefreshTime {
    /// Series names, in the order the output columns take.
    names: Vec<String>,
    /// The pairs to run independently, as index pairs into `names`; empty
    /// for the joint grid over every series.
    pairs: Vec<(usize, usize)>,
    /// Per group key, the joint state or one state per pair.
    states: HashMap<GroupKey, Vec<GridState>, FixedState>,
    /// The last `time` seen per group, so a backwards clock is refused.
    last_time: HashMap<GroupKey, Instant, FixedState>,
    /// Whether the input has a `group` column, once a chunk was fed; a
    /// state resumes only under the grouping it was saved with.
    grouped: Option<bool>,
    /// The kind of clock, once a row was fed; the other kind is refused on
    /// every row, not only where a group has a prior.
    kind: Option<ClockKind>,
    /// Rows fed before this chunk, so an error names the input's row, not
    /// the chunk's (task 120).
    rows_fed: usize,
    /// The points of one row past a limited feed's limit, which the next
    /// feed returns first.
    held: Option<Held>,
    /// Whether each point carries the age of each series' value: the
    /// completing tick's clock less the clock of the tick the value came
    /// from (PLAN 556).
    age: bool,
    /// Whether backward steps on a group's clock are dropped as stale
    /// (`on_step_back = "skip"`) rather than refused.
    skip_step_back: bool,
    /// Persisted stale-row counts per group under `on_step_back = "skip"`.
    skipped_step_back: HashMap<GroupKey, u64, FixedState>,
    /// Stale rows dropped in groups a monotone close has closed, so the
    /// count the state keeps stays a total (review 584, P4b-15).
    skipped_closed: u64,
    /// Transient run counters drained by [`Self::take_notices`]: the rows,
    /// the open groups that skipped one, and the groups closed since that
    /// had.
    skipped_step_back_run: u64,
    skipped_groups_run: std::collections::HashSet<GroupKey, FixedState>,
    skipped_closed_run: u64,
    /// What the groups may hold in all and hold (review 584, P4b-7). Not
    /// state.
    total: crate::totals::Totals,
    /// `group_close = "monotone"`: a greater key closes every group before
    /// it (review 584, P6-10), and the greatest key so far, which the state
    /// keeps; whether the key column is an integer one, which orders its
    /// keys as numbers.
    monotone: bool,
    high_water: Option<GroupKey>,
    integer_keys: bool,
}

/// Who a refusal of the sampler names.
const WHO: &str = "rp.stream.refresh_time";
/// A clock value as the order check compares it: a float as itself, an
/// integer as itself (docs/PLAN.md task 200), a temporal value in integer
/// nanoseconds since the epoch, exactly, whatever the column's unit. Read
/// as a double, a `Datetime` in nanoseconds resolves 256 ns at today's
/// dates, and a step back smaller than that was a tie (task 120); so did an
/// `Int64` column of epoch nanoseconds, cast to a double. In nanoseconds, a
/// state saved from one unit resumes on another (task 105); an integer and
/// a float are ordered exactly against each other, so a state saved from
/// one resumes on the other.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) enum Instant {
    Number(f64),
    Nanos(i64),
    Int(i64),
}

impl PartialOrd for Instant {
    /// Within a kind, the values' own order; an integer against a float,
    /// exactly ([`rheon_core::cmp_int_f64`]); none between a number and a
    /// temporal value, which the kind check refuses before.
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        use rheon_core::cmp_int_f64;
        match (*self, *other) {
            (Self::Number(a), Self::Number(b)) => a.partial_cmp(&b),
            (Self::Nanos(a), Self::Nanos(b)) | (Self::Int(a), Self::Int(b)) => a.partial_cmp(&b),
            (Self::Int(a), Self::Number(b)) => cmp_int_f64(i128::from(a), b),
            (Self::Number(a), Self::Int(b)) => {
                cmp_int_f64(i128::from(b), a).map(std::cmp::Ordering::reverse)
            }
            _ => None,
        }
    }
}

impl Instant {
    /// The value as the column shows it: a temporal one in its own kind.
    pub(crate) fn show(self, dtype: &DataType) -> String {
        const DAY: i64 = 86_400 * 1_000_000_000;
        match (self, dtype) {
            (Self::Number(v), _) => format!("{v}"),
            (Self::Int(v), _) => format!("{v}"),
            (Self::Nanos(v), DataType::Datetime(_, tz)) => {
                format!(
                    "{}",
                    AnyValue::Datetime(v, TimeUnit::Nanoseconds, tz.as_ref())
                )
            }
            (Self::Nanos(v), DataType::Date) => match i32::try_from(v.div_euclid(DAY)) {
                Ok(d) => format!("{}", AnyValue::Date(d)),
                Err(_) => format!("{v} ns"),
            },
            (Self::Nanos(v), DataType::Duration(_)) => {
                format!("{}", AnyValue::Duration(v, TimeUnit::Nanoseconds))
            }
            (Self::Nanos(v), _) => format!("{v} ns"),
        }
    }

    pub(crate) fn kind(self) -> ClockKind {
        match self {
            Self::Number(_) | Self::Int(_) => ClockKind::Numeric,
            Self::Nanos(_) => ClockKind::Temporal,
        }
    }
}

/// What [`RefreshTime::save_bytes`] writes: the sampler's state, and what
/// it was built from, which a load must match. In the envelope every state
/// file shares (`envelope.rs`), from version 3: the envelope's `magic`,
/// `kind` and `version` first, `checksum` last.
#[derive(Serialize, Deserialize)]
struct RefreshFile {
    magic: String,
    kind: String,
    version: u32,
    names: Vec<String>,
    pairs: bool,
    /// Whether the input had a `group` column: an ungrouped state holds the
    /// one key `""`, which a grouped input never checks against.
    grouped: bool,
    /// The kind of clock the state was fed, once a row was: the other kind
    /// cannot be ordered against it. `kind` before the envelope, whose own
    /// `kind` names the file's.
    clock_kind: Option<ClockKind>,
    /// Sorted by key, so one state is one file, byte for byte.
    states: Vec<(GroupKey, Vec<GridState>)>,
    last_time: Vec<(GroupKey, Instant)>,
    /// The points a limited feed held back: absent when there are none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    held: Option<Held>,
    /// Whether the run gave each value's age (PLAN 556): absent when it did
    /// not, so a state without ages is the bytes it was, and a load must
    /// match it, since a state without the clocks of its series' last ticks
    /// cannot give their ages.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    age: bool,
    /// True under `on_step_back = "skip"`; absent under `"error"` so existing
    /// state bytes are untouched.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    skip_step_back: bool,
    /// Per-group stale rows dropped under `on_step_back = "skip"`, sorted by
    /// group key; absent when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    skipped_step_back: Vec<(GroupKey, u64)>,
    /// Stale rows dropped in groups a monotone close has closed; absent
    /// when none.
    #[serde(default, skip_serializing_if = "is_zero")]
    skipped_closed: u64,
    /// Under `group_close = "monotone"`, the greatest key so far; absent
    /// otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    high_water: Option<GroupKey>,
    /// The xxh3-64 of every byte before it (`checksum.rs`), last; read from
    /// the file's last bytes, never by serde.
    #[serde(skip_deserializing, skip_serializing_if = "Option::is_none")]
    checksum: Option<crate::checksum::Trailer>,
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

/// A state of version 1 or 2, written before the envelope: the same body
/// with the clock's kind named `kind`, no envelope kind and no checksum.
/// Its loader reads it as [`RefreshFile`].
#[derive(Deserialize)]
struct LegacyRefreshFile {
    magic: String,
    version: u32,
    names: Vec<String>,
    pairs: bool,
    grouped: bool,
    kind: Option<ClockKind>,
    states: Vec<(GroupKey, Vec<GridState>)>,
    last_time: Vec<(GroupKey, Instant)>,
    /// Present in version 2 alone.
    #[serde(default)]
    held: Option<Held>,
}

/// Which kind of clock a sampler has been fed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum ClockKind {
    Numeric,
    Temporal,
}

impl ClockKind {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Numeric => "numeric",
            Self::Temporal => "temporal",
        }
    }
}

/// A bool as Python writes it, for a message that echoes a keyword.
fn py_bool(b: bool) -> &'static str {
    if b { "True" } else { "False" }
}

/// The magic a state began with before the envelope, versions 1 and 2.
const REFRESH_MAGIC: &str = "polars-online refresh_time";
/// Version 1, before the envelope: a state holding no point held back.
const REFRESH_VERSION_PLAIN: u32 = 1;
/// Version 2, before the envelope: a state holding points a limited feed
/// held back, so that a build that read only version 1 refused it rather
/// than dropping them.
const REFRESH_VERSION_HELD: u32 = 2;
/// Version 3 since PLAN 542: the state is written in the envelope every
/// state file shares (`envelope.rs`), held points or none, and ends with a
/// checksum of its bytes; the clock's kind is `clock_kind`.
const REFRESH_VERSION: u32 = 3;

/// One completed grid point, as the scan collects it: the group it belongs
/// to, which pair (0 for the joint grid), the row of the completing tick,
/// the ticks each series contributed since the previous point, each
/// series' last value, and, under `age`, the clock of the tick each value
/// came from (empty without it).
///
/// Held as runs of flat buffers, `w` a point (the series the grid holds, or
/// 2 for a pair): no vector a point, and no group key, which the output
/// never reads (it takes the group column from the input at `row`).
#[derive(Default)]
struct Points {
    w: usize,
    pi: Vec<usize>,
    row: Vec<usize>,
    ticks: Vec<u64>,
    last: Vec<f64>,
    /// `w` a point under `age`, none otherwise.
    ats: Vec<Instant>,
}

impl Points {
    fn len(&self) -> usize {
        self.row.len()
    }

    /// The points from `l` on, as a held row's points and their clocks.
    fn split_held(&mut self, l: usize, age: bool) -> (Vec<HeldPoint>, Vec<Vec<Instant>>) {
        let w = self.w;
        let mut ats = Vec::new();
        let mut rest = Vec::new();
        for i in l..self.len() {
            rest.push((
                self.pi[i],
                self.ticks[i * w..(i + 1) * w].to_vec(),
                self.last[i * w..(i + 1) * w].to_vec(),
            ));
            if age {
                ats.push(self.ats[i * w..(i + 1) * w].to_vec());
            }
        }
        (rest, ats)
    }
}

/// A group column as the text its keys are, as the bank keys a group
/// ([`crate::arrow::key_text`]: a zoned Datetime by its instant, task 160,
/// PA4). The text is the group's identity alone: the output carries the
/// input's own values.
fn key_text(col: &Column) -> PolarsResult<Column> {
    crate::arrow::key_text(col.as_materialized_series()).map(Series::into_column)
}

/// The columns [`RefreshTime::feed`] reads.
pub struct RefreshCols<'a> {
    pub series: &'a str,
    pub clock: &'a str,
    pub value: &'a str,
    pub group: Option<&'a str>,
    /// Columns carried through at their value on the completing tick.
    pub keep: &'a [String],
}

impl RefreshTime {
    /// `names` is the series, in output order; `pairs` runs one independent
    /// two-series grid per unordered pair instead of one joint grid.
    ///
    /// # Errors
    ///
    /// Fewer than two names, or a duplicate.
    pub fn new(names: Vec<String>, pairs: bool) -> Result<Self, String> {
        if names.len() < 2 {
            return Err(format!(
                "rp.stream.refresh_time: names must list at least two series, but it lists {}. \
                 List two or more series, since the refresh times of one series are its own \
                 rows.",
                names.len()
            ));
        }
        let mut seen = std::collections::HashSet::new();
        if let Some(dup) = names.iter().find(|n| !seen.insert(n.as_str())) {
            return Err(format!(
                "rp.stream.refresh_time: names lists {dup:?} more than once. List each series \
                 once."
            ));
        }
        let pairs = if pairs {
            (0..names.len())
                .flat_map(|i| ((i + 1)..names.len()).map(move |j| (i, j)))
                .collect()
        } else {
            Vec::new()
        };
        Ok(Self {
            names,
            pairs,
            states: HashMap::default(),
            last_time: HashMap::default(),
            grouped: None,
            kind: None,
            rows_fed: 0,
            held: None,
            age: false,
            skip_step_back: false,
            skipped_step_back: HashMap::default(),
            skipped_closed: 0,
            skipped_step_back_run: 0,
            skipped_groups_run: std::collections::HashSet::default(),
            skipped_closed_run: 0,
            total: crate::totals::Totals::new(WHO),
            monotone: false,
            high_water: None,
            integer_keys: false,
        })
    }

    /// `max_total_bytes`: what the groups may hold in all, `inf` for no
    /// bound; `None`, the default, is 1 GiB, said in a notice at half of it
    /// and at it and never refused. Set, the row that would open a group past
    /// it is refused, naming the group. A setting of the run: a state does
    /// not carry it, and one loaded past it is refused here.
    ///
    /// # Errors
    ///
    /// A cap not above 0, or the groups already past it.
    pub fn with_max_total_bytes(mut self, cap: Option<f64>) -> Result<Self, String> {
        let bytes = self
            .last_time
            .keys()
            .map(|k| self.group_bytes(k.as_str().map_or(0, str::len)))
            .fold(0, u64::saturating_add);
        let groups = self.last_time.len();
        self.total.set(cap, bytes, groups)?;
        Ok(self)
    }

    /// `group_close = "monotone"`: each group closes when a row of a
    /// greater key arrives, its grids and clock dropped and the points it
    /// had not completed with them, so a key that only grows, such as a
    /// day, holds one group at a time. The keys must arrive in ascending
    /// order (as numbers for an integer column) and none may be null.
    #[must_use]
    pub fn with_monotone_close(mut self, monotone: bool) -> Self {
        self.monotone = monotone;
        self
    }

    /// The bytes a group holds, `key_len` bytes of key text included: its
    /// grid states (one, or one a pair) and its last clock, each with its
    /// map entry. Fixed by the call: `48 + key + s·(G + n·S) + 48 + key + I`
    /// for `s` states of `n` series, `G` a grid state's bytes, `S` a series'.
    pub fn group_bytes(&self, key_len: usize) -> u64 {
        let (states, series) = if self.pairs.is_empty() {
            (1, self.names.len())
        } else {
            (self.pairs.len(), 2)
        };
        let ats = if self.age {
            series * std::mem::size_of::<Option<Instant>>()
        } else {
            0
        };
        let state =
            std::mem::size_of::<GridState>() + series * std::mem::size_of::<SeriesState>() + ats;
        // The grids and the last clock, each with its map entry, and the
        // count of stale rows a group skipped, which a group may keep
        // (review 584, P4b-15).
        (2 * (48 + key_len)
            + states * state
            + std::mem::size_of::<Instant>()
            + crate::totals::key_entry_bytes(key_len) as usize
            + std::mem::size_of::<u64>()) as u64
    }

    /// The bytes the groups hold in all, as `max_total_bytes` counts them.
    pub fn total_bytes(&self) -> u64 {
        self.total.bytes
    }

    /// The sampler, giving each point the age of each series' value: the
    /// completing tick's clock less the clock of the tick the value came
    /// from, a column `<s>_age` beside `<s>_value` (PLAN 556).
    #[must_use]
    pub fn with_age(mut self, age: bool) -> Self {
        self.age = age;
        self
    }

    /// Configure `on_step_back`: `true` drops stale rows whose clock steps
    /// strictly backward within a group; `false` (default) refuses them.
    #[must_use]
    pub fn with_skip_step_back(mut self, skip: bool) -> Self {
        self.skip_step_back = skip;
        self
    }

    /// Summary notices for stale rows dropped under `on_step_back = "skip"`,
    /// drained once per call.
    pub fn take_notices(&mut self) -> Vec<String> {
        let mut said = self.total.take_notices();
        let rows = std::mem::take(&mut self.skipped_step_back_run);
        let groups = std::mem::take(&mut self.skipped_groups_run).len() as u64
            + std::mem::take(&mut self.skipped_closed_run);
        if rows == 0 {
            return said;
        }
        let row_word = if rows == 1 { "row" } else { "rows" };
        let all = self.total_skipped_step_back();
        let msg = if self.grouped == Some(true) {
            let grp_word = if groups == 1 { "group" } else { "groups" };
            format!(
                "rp.stream.refresh_time: skipped {rows} stale {row_word} across {groups} \
                 {grp_word} under on_step_back=\"skip\" (clock stepped backward; stale rows \
                 dropped), {all} in all in the state."
            )
        } else {
            format!(
                "rp.stream.refresh_time: skipped {rows} stale {row_word} under \
                 on_step_back=\"skip\" (clock stepped backward; stale rows dropped), {all} in \
                 all in the state."
            )
        };
        said.push(msg);
        said
    }

    /// Under `group_close = "monotone"`, the row at input row `at` of
    /// group `key`: a key below the greatest so far is refused, and a
    /// greater one closes every group, each one's grids, clock and skip
    /// count dropped (the count kept in the state's total) and its bytes
    /// given back to the total.
    fn close_before(&mut self, key: &GroupKey, at: usize, group: &str) -> PolarsResult<()> {
        if key.as_str().is_none() {
            polars_bail!(ComputeError:
                "{WHO}: row {at} (counting from 0) has a null group key, but \
                 group_close=\"monotone\" closes groups in the order of their keys, and a null \
                 has no place in that order. Give every row a group key.");
        }
        match &self.high_water {
            Some(h) => match crate::bank::key_cmp(key, h, self.integer_keys) {
                std::cmp::Ordering::Less => polars_bail!(ComputeError:
                    "{WHO}: row {at} (counting from 0) has group {key} after group {h}, but \
                     group_close=\"monotone\" needs the keys in ascending order, as numbers for \
                     an integer column and as text otherwise. Sort the rows by {group:?}."),
                std::cmp::Ordering::Equal => return Ok(()),
                std::cmp::Ordering::Greater => {}
            },
            None => {
                self.high_water = Some(key.clone());
                return Ok(());
            }
        }
        let closed: Vec<GroupKey> = self.last_time.keys().cloned().collect();
        for k in closed {
            self.last_time.remove(&k);
            self.states.remove(&k);
            if let Some(n) = self.skipped_step_back.remove(&k) {
                self.skipped_closed = self.skipped_closed.saturating_add(n);
            }
            if self.skipped_groups_run.remove(&k) {
                self.skipped_closed_run = self.skipped_closed_run.saturating_add(1);
            }
            self.total
                .release(self.group_bytes(k.as_str().map_or(0, str::len)));
        }
        self.high_water = Some(key.clone());
        Ok(())
    }

    /// Total persisted stale rows dropped across all groups, closed ones
    /// included.
    pub fn total_skipped_step_back(&self) -> u64 {
        self.skipped_step_back
            .values()
            .fold(self.skipped_closed, |acc, &n| acc.saturating_add(n))
    }

    /// Persisted stale-row counts by group key.
    pub fn skipped_step_back_by_group(&self) -> Vec<(GroupKey, u64)> {
        let mut out: Vec<_> = self
            .skipped_step_back
            .iter()
            .filter(|&(_, &n)| n > 0)
            .map(|(k, &n)| (k.clone(), n))
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    /// The sampler's state as bytes: every group's grid, part-way through
    /// an interval or not, and its last clock, with the `names` and `pairs`
    /// it was built from, which a load must match. Versioned msgpack, one
    /// state one file (task 105: a stateful transform resumes).
    pub fn save_bytes(&self) -> Result<Vec<u8>, String> {
        let mut states: Vec<_> = self
            .states
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        states.sort_by(|a, b| a.0.cmp(&b.0));
        let mut last_time: Vec<_> = self
            .last_time
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect();
        last_time.sort_by(|a, b| a.0.cmp(&b.0));
        let mut skipped_step_back: Vec<_> = self
            .skipped_step_back
            .iter()
            .filter(|&(_, &n)| n > 0)
            .map(|(k, &n)| (k.clone(), n))
            .collect();
        skipped_step_back.sort_by(|a, b| a.0.cmp(&b.0));
        let file = RefreshFile {
            magic: crate::envelope::MAGIC.into(),
            kind: crate::envelope::Kind::RefreshTime.tag().into(),
            version: REFRESH_VERSION,
            names: self.names.clone(),
            pairs: !self.pairs.is_empty(),
            grouped: self.grouped.unwrap_or(false),
            clock_kind: self.kind,
            states,
            last_time,
            held: self.held.clone(),
            age: self.age,
            skip_step_back: self.skip_step_back,
            skipped_step_back,
            skipped_closed: self.skipped_closed,
            high_water: self.high_water.clone(),
            checksum: Some(crate::checksum::Trailer::Patched),
        };
        let mut out = rmp_serde::to_vec_named(&file).map_err(|e| e.to_string())?;
        crate::checksum::seal(&mut out);
        Ok(out)
    }

    /// [`Self::save_bytes`] to `path`, replacing it whole or not at all.
    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        let bytes = self.save_bytes().map_err(std::io::Error::other)?;
        crate::atomic::write(path, &bytes)
    }

    /// A sampler that goes on from a saved state. `names` and `pairs` must
    /// be the ones it was saved with: they decide the output's columns and
    /// what each grid holds. Rows are counted from the start of the new
    /// input.
    ///
    /// # Errors
    ///
    /// Bytes that are not a refresh_time state, a version this build does
    /// not read, other `names` or `pairs`, or a grid that does not fit them
    /// (a damaged state).
    pub fn load_bytes(
        bytes: &[u8],
        names: Vec<String>,
        pairs: bool,
        grouped: bool,
    ) -> Result<Self, String> {
        Self::load_bytes_with_age(bytes, names, pairs, grouped, false)
    }

    /// [`Self::load_bytes`] for a run that gives each value's age (PLAN
    /// 556): the state must have been saved by one that did too, since a
    /// state without the clock of each series' last tick cannot give it.
    ///
    /// # Errors
    ///
    /// What [`Self::load_bytes`] refuses, and a state saved with ages
    /// loaded without them, or the reverse.
    pub fn load_bytes_with_age(
        bytes: &[u8],
        names: Vec<String>,
        pairs: bool,
        grouped: bool,
        age: bool,
    ) -> Result<Self, String> {
        Self::load_bytes_with_options(bytes, names, pairs, grouped, age, false)
    }

    /// [`Self::load_bytes_with_options`] under `group_close` (`monotone`),
    /// refused where the state contradicts it. The file does not say whether
    /// the close was on, so it is read off the state: a monotone close
    /// keeps the greatest key once a row was read and holds one group, and
    /// a state without it keeps no greatest key. A state saved under the
    /// close and loaded without it would never close a group again and grow
    /// with every key, and one saved without it and loaded under it would
    /// hold several groups the close never closes (review 2026-12-05,
    /// IMP-23 (2)).
    ///
    /// # Errors
    ///
    /// As [`Self::load_bytes_with_options`], and a state whose close is not
    /// the call's.
    #[allow(clippy::too_many_arguments)]
    pub fn load_bytes_with_close(
        bytes: &[u8],
        names: Vec<String>,
        pairs: bool,
        grouped: bool,
        age: bool,
        skip_step_back: bool,
        monotone: bool,
    ) -> Result<Self, String> {
        let rt = Self::load_bytes_with_options(bytes, names, pairs, grouped, age, skip_step_back)?;
        if rt.high_water.is_some() && !monotone {
            return Err(
                "rp.stream.refresh_time: the state was saved with group_close=\"monotone\" (it \
                 keeps the greatest key read), but this call gives none, and without the close \
                 no group would close again. Give group_close=\"monotone\", as the state was \
                 saved, or leave out load_state to start over."
                    .to_string(),
            );
        }
        if monotone && rt.states.len() > 1 {
            return Err(format!(
                "rp.stream.refresh_time: the state holds {} groups, so it was saved without \
                 group_close=\"monotone\", which holds one, but this call gives it, and it would \
                 never close the groups already open. Leave out group_close, as the state was \
                 saved, or leave out load_state to start over.",
                rt.states.len()
            ));
        }
        Ok(rt.with_monotone_close(monotone))
    }

    /// [`Self::load_bytes_with_age`] with `on_step_back` (`skip_step_back`).
    pub fn load_bytes_with_options(
        bytes: &[u8],
        names: Vec<String>,
        pairs: bool,
        grouped: bool,
        age: bool,
        skip_step_back: bool,
    ) -> Result<Self, String> {
        const WHO: &str = "rp.stream.refresh_time";
        const START_OVER: &str = "Load an undamaged copy of the state file, or leave out \
                                  load_state to start over.";
        let unread = |e: rmp_serde::decode::Error| {
            format!(
                "{WHO}: the state cannot be read ({e}), so it is damaged or was not saved by \
                 refresh_time. Pass a state file a refresh_time run saved, or leave out \
                 load_state to start over."
            )
        };
        let wrong_version = |version: u32| {
            format!(
                "{WHO}: the state's version is {version}, but this version of rheon reads \
                 versions {REFRESH_VERSION_PLAIN} to {REFRESH_VERSION}. Load the state with the \
                 version of rheon that saved it, or leave out load_state to start over."
            )
        };
        // The checksum first, then the envelope's head, before a byte is
        // decoded.
        let opened =
            crate::envelope::open(bytes, crate::envelope::Kind::RefreshTime).map_err(|r| {
                use crate::envelope::{Kind, Refused};
                match r {
                    Refused::Damaged | Refused::Unsealed => {
                        format!("{WHO}: the state is {}. {START_OVER}", r.what())
                    }
                    Refused::OtherKind(Kind::Checkpoint) => format!(
                        "{WHO}: the state is a pipeline checkpoint, not a refresh_time run's \
                         state. Read its stages with rheon.polars.stream.load_checkpoint and \
                         pass the refresh_time run's stage as load_state."
                    ),
                    Refused::OtherKind(_) | Refused::UnknownKind(_) => format!(
                        "{WHO}: the state is {}, not a refresh_time run's. Pass a state file a \
                         refresh_time run saved, or leave out load_state to start over.",
                        r.what()
                    ),
                }
            })?;
        let file: RefreshFile = match opened {
            crate::envelope::Opened::Enveloped { version } => {
                if version != REFRESH_VERSION {
                    return Err(wrong_version(version));
                }
                rmp_serde::from_slice(bytes).map_err(unread)?
            }
            // The loader of versions 1 and 2, written before the envelope.
            crate::envelope::Opened::Legacy { .. } => {
                let old: LegacyRefreshFile = rmp_serde::from_slice(bytes).map_err(unread)?;
                if old.magic != REFRESH_MAGIC {
                    return Err(format!(
                        "{WHO}: the state was not saved by refresh_time. Pass a state file a \
                         refresh_time run saved, or leave out load_state to start over."
                    ));
                }
                if old.version != REFRESH_VERSION_PLAIN && old.version != REFRESH_VERSION_HELD {
                    return Err(wrong_version(old.version));
                }
                if (old.version == REFRESH_VERSION_HELD) != old.held.is_some() {
                    return Err(format!(
                        "{WHO}: the state is damaged: its contents do not match its version, \
                         {}. Load an undamaged copy of the state file, or leave out load_state \
                         to start over.",
                        old.version
                    ));
                }
                RefreshFile {
                    magic: old.magic,
                    kind: crate::envelope::Kind::RefreshTime.tag().into(),
                    version: old.version,
                    names: old.names,
                    pairs: old.pairs,
                    grouped: old.grouped,
                    clock_kind: old.kind,
                    states: old.states,
                    last_time: old.last_time,
                    held: old.held,
                    age: false,
                    skip_step_back: false,
                    skipped_step_back: Vec::new(),
                    skipped_closed: 0,
                    high_water: None,
                    checksum: None,
                }
            }
        };
        if file.names != names || file.pairs != pairs {
            return Err(format!(
                "rp.stream.refresh_time: the state was saved with names = {:?} and pairs = {}, \
                 but this call gives {:?} and {}. Give the names and pairs the state was saved \
                 with, or leave out load_state to start over.",
                file.names,
                py_bool(file.pairs),
                names,
                py_bool(pairs)
            ));
        }
        if file.grouped != grouped {
            return Err(format!(
                "rp.stream.refresh_time: the state was saved {} a group column, but this call \
                 has {}. {}, as the state was saved, or leave out load_state to start over.",
                if file.grouped { "with" } else { "without" },
                if grouped { "one" } else { "none" },
                if file.grouped {
                    "Give group"
                } else {
                    "Leave out group"
                }
            ));
        }
        if file.age && !age {
            return Err(
                "rp.stream.refresh_time: the state was saved with age = True, but this call \
                 gives age = False. Give age=True, as the state was saved, or leave out \
                 load_state to start over."
                    .to_string(),
            );
        }
        if !file.age && age {
            return Err(
                "rp.stream.refresh_time: the state was saved with age = False, but this call \
                 gives age = True, and the state does not hold the clock of each series' last \
                 tick, which an age is read from. Give age=False, as the state was saved, or \
                 leave out load_state to start over."
                    .to_string(),
            );
        }
        // The policy for a step back shapes nothing in the state but the
        // skip counts, so a state saved under either goes on under the
        // other, its counts kept (review 584, P4b-8): a day that failed on
        // a late row reruns from the day before's state under "skip".
        let mut rt = Self::new(names, pairs)?
            .with_age(age)
            .with_skip_step_back(skip_step_back);
        // One joint grid of every series per group, or one two-series grid
        // per pair, each in a state the scan could have left it in.
        let (n_grids, width) = if rt.pairs.is_empty() {
            (1, rt.names.len())
        } else {
            (rt.pairs.len(), 2)
        };
        if let Some((key, _)) = file
            .states
            .iter()
            .find(|(_, grids)| grids.len() != n_grids || !grids.iter().all(|g| g.fits(width, age)))
        {
            let holder = match key.as_str() {
                _ if !grouped => "the state".to_string(),
                Some(k) => format!("group {k:?}"),
                None => "the null group".to_string(),
            };
            return Err(format!(
                "rp.stream.refresh_time: the state is damaged: {holder} does not hold \
                 {n_grids} sets of {width} series. Load an undamaged copy of the state file, or \
                 leave out load_state to start over."
            ));
        }
        // Each group's last clock is a number or an instant of the kind the
        // state was saved on: a NaN read every later clock as not below it,
        // so no backward step was refused, and the other kind could not be
        // ordered against the input's (review 2026-11-23, REFRESH-2).
        if file.last_time.iter().any(|(_, t)| {
            matches!(t, Instant::Number(v) if !v.is_finite())
                || file.clock_kind.is_none_or(|k| k != t.kind())
        }) {
            return Err(
                "rp.stream.refresh_time: the state is damaged: a group's last clock is not a \
                 number, or not of the kind of clock the state was saved on. Load an undamaged \
                 copy of the state file, or leave out load_state to start over."
                    .to_string(),
            );
        }
        rt.states = file.states.into_iter().collect();
        rt.last_time = file.last_time.into_iter().collect();
        for (key, count) in file.skipped_step_back {
            if count == 0 || (!grouped && key.as_str() != Some("")) {
                return Err(
                    "rp.stream.refresh_time: the state is damaged: its skipped step-back counts \
                     do not match this call. Load an undamaged copy of the state file, or leave \
                     out load_state to start over."
                        .to_string(),
                );
            }
            if rt.skipped_step_back.insert(key, count).is_some() {
                return Err(
                    "rp.stream.refresh_time: the state is damaged: a group's skipped step-back \
                     count is held twice. Load an undamaged copy of the state file, or leave out \
                     load_state to start over."
                        .to_string(),
                );
            }
        }
        if file.high_water.is_some() && !grouped {
            return Err(
                "rp.stream.refresh_time: the state is damaged: it keeps a monotone close's \
                 greatest key, but no group. Load an undamaged copy of the state file, or leave \
                 out load_state to start over."
                    .to_string(),
            );
        }
        rt.skipped_closed = file.skipped_closed;
        rt.high_water = file.high_water;
        rt.grouped = Some(grouped);
        rt.kind = file.clock_kind;
        if let Some(h) = &file.held {
            // At least one point, each of a grid this sampler runs, with a
            // count and a value per series of that grid.
            // Under `age`, the clock of each value of each point too.
            let stamped = match &h.ats {
                None => !age,
                Some(ats) => {
                    age && ats.len() == h.points.len() && ats.iter().all(|a| a.len() == width)
                }
            };
            if !stamped
                || h.points.is_empty()
                || h.points
                    .iter()
                    .any(|(pi, t, l)| *pi >= n_grids || t.len() != width || l.len() != width)
            {
                return Err(format!(
                    "rp.stream.refresh_time: the state is damaged: the refresh times it holds \
                     are not of {n_grids} sets of {width} series. Load an undamaged copy of \
                     the state file, or leave out load_state to start over."
                ));
            }
        }
        rt.held = file.held;
        Ok(rt)
    }

    /// The output schema, which a lazy source has to declare before a row is
    /// read -- the reason `names` is required rather than discovered.
    pub fn schema(&self, cols: &RefreshCols<'_>, input: &Schema) -> Schema {
        let mut out = Schema::default();
        if let Some(by) = cols.group {
            out.insert(
                by.into(),
                input.get(by).cloned().unwrap_or(DataType::String),
            );
        }
        // The completing tick's clock, in the clock column's own dtype
        // (task 160, PA6).
        let time = input.get(cols.clock).cloned().unwrap_or(DataType::Float64);
        let age = if self.age {
            crate::age::dtype(&time).ok()
        } else {
            None
        };
        if self.pairs.is_empty() {
            out.insert("time_refresh".into(), time);
            for n in &self.names {
                out.insert(format!("{n}_value").into(), DataType::Float64);
            }
            if let Some(a) = &age {
                for n in &self.names {
                    out.insert(format!("{n}_age").into(), a.clone());
                }
            }
            for n in &self.names {
                out.insert(format!("n_obs_{n}").into(), DataType::Int64);
            }
            out.insert("retained_fraction".into(), DataType::Float64);
        } else {
            out.insert("pair".into(), DataType::String);
            out.insert("time_refresh".into(), time);
            out.insert("a_value".into(), DataType::Float64);
            out.insert("b_value".into(), DataType::Float64);
            if let Some(a) = &age {
                out.insert("a_age".into(), a.clone());
                out.insert("b_age".into(), a.clone());
            }
            out.insert("n_obs_a".into(), DataType::Int64);
            out.insert("n_obs_b".into(), DataType::Int64);
            out.insert("retained_fraction".into(), DataType::Float64);
        }
        for k in cols.keep {
            out.insert(
                k.as_str().into(),
                input.get(k.as_str()).cloned().unwrap_or(DataType::Null),
            );
        }
        out
    }

    /// One chunk of the long input, in `time` order within each `by` key.
    /// A `value` that is null, NaN, infinite or past the input bound is a
    /// tick that observed nothing: the series has not moved.
    ///
    /// # Errors
    ///
    /// `ColumnNotFound` for a column the frame has not got; `ComputeError`
    /// for a `value` column that is not numeric (a boolean and a column of
    /// nulls are), naming it, and for a `series` value not in `names` (a
    /// dropped row would hide a misspelling), a null or non-finite `time`,
    /// or a `time` below the previous row's within a group -- each naming
    /// the row.
    pub fn feed(&mut self, df: &DataFrame, cols: &RefreshCols<'_>) -> PolarsResult<DataFrame> {
        self.feed_limited(df, cols, None)
    }

    /// [`Self::feed`], stopping once `limit` grid points are out: the rows
    /// after the one that completed the last of them are not read, so the
    /// state is the state after that row, wherever the chunk ends. That is
    /// what a slice of the output saves (task 105): the state after the
    /// input behind the rows returned, the same whatever the chunk size.
    /// One row can complete several pairs' points at once: exactly `limit`
    /// are returned, and the rest of that row's are held, in the state too,
    /// and returned first by the next feed (task 321).
    pub fn feed_limited(
        &mut self,
        df: &DataFrame,
        cols: &RefreshCols<'_>,
        limit: Option<usize>,
    ) -> PolarsResult<DataFrame> {
        // The columns are checked before anything held is drained: the held
        // row is cast to this input's types, and a temporal clock resumed on
        // a number cast its instants to their raw count (and an integer one
        // to a 1970 date), with nothing said (review 2026-11-23, REFRESH-1).
        self.check_columns(df, cols)?;
        let Some(held) = &self.held else {
            return self.scan(df, cols, limit);
        };
        let take = limit.map_or(held.points.len(), |l| l.min(held.points.len()));
        let names = Self::carried(cols);
        let row = held.frame(df, &names)?;
        let mut points = Points {
            w: if self.pairs.is_empty() {
                self.names.len()
            } else {
                2
            },
            ..Points::default()
        };
        for (i, (pi, ticks, last)) in held.points[..take].iter().enumerate() {
            let ats = held.ats.as_ref().map(|a| &a[i][..]);
            if ticks.len() != points.w
                || last.len() != points.w
                || ats.is_some_and(|a| a.len() != points.w)
            {
                polars_bail!(ComputeError:
                    "rp.stream.refresh_time: the held points of the state do not fit its series. \
                     Start the run again, or resume it from a state this version saved.");
            }
            points.pi.push(*pi);
            points.row.push(0);
            points.ticks.extend_from_slice(ticks);
            points.last.extend_from_slice(last);
            points.ats.extend_from_slice(ats.unwrap_or(&[]));
        }
        let mut out = self.frame(&row, cols, points)?;
        let held = self.held.as_mut().expect("matched above");
        if take < held.points.len() {
            held.points.drain(..take);
            if let Some(ats) = held.ats.as_mut() {
                ats.drain(..take);
            }
            return Ok(out);
        }
        self.held = None;
        let rest = self.scan(df, cols, limit.map(|l| l - take))?;
        out.vstack_mut(&rest)?;
        Ok(out)
    }

    /// The input columns a point carries: the group, the clock and `keep`,
    /// each once.
    fn carried<'a>(cols: &RefreshCols<'a>) -> Vec<&'a str> {
        let mut names: Vec<&str> = cols.group.into_iter().collect();
        names.push(cols.clock);
        names.extend(cols.keep.iter().map(String::as_str));
        let mut seen = std::collections::HashSet::new();
        names.retain(|n| seen.insert(*n));
        names
    }

    /// The chunk's columns against the rule and the state, before a row is
    /// read: a number or temporal clock (and an integer one that fits 64
    /// bits), a number value, the grouping the chunks before it had, and the
    /// clock's kind the state was saved on, read from the column's type so
    /// that a chunk of no rows is held to it as well.
    fn check_columns(&mut self, df: &DataFrame, cols: &RefreshCols<'_>) -> PolarsResult<()> {
        let time_dtype = df.column(cols.clock)?.dtype().clone();
        // A number or a temporal column, as a spec's clock is: a boolean or a
        // column of nulls is a number (task 197, PC7's rule for `value`).
        // Cast without the check, text of digits was read as a clock.
        if !(time_dtype.is_numeric()
            || time_dtype.is_temporal()
            || matches!(time_dtype, DataType::Boolean | DataType::Null))
        {
            polars_bail!(InvalidOperation:
                "rp.stream.refresh_time: clock column {:?} must be a number or temporal, but it \
                 is {}. Cast it, such as with pl.col({:?}).cast(pl.Float64) or \
                 pl.col({:?}).str.to_datetime().",
                cols.clock, crate::arrow::dtype_name(&time_dtype), cols.clock, cols.clock
            );
        }
        let grouped = cols.group.is_some();
        match self.grouped {
            Some(g) if g != grouped => polars_bail!(ComputeError:
                "rp.stream.refresh_time: this chunk comes {} a group column, but the chunks \
                 before it came {} one. Give every chunk the same columns.",
                if grouped { "with" } else { "without" },
                if g { "with" } else { "without" }
            ),
            _ => self.grouped = Some(grouped),
        }
        if time_dtype.is_integer() && !crate::arrow::fits_64(&time_dtype) {
            polars_bail!(InvalidOperation: "{}",
                crate::arrow::wide_integer_clock("rp.stream.refresh_time", cols.clock, &time_dtype));
        }
        // The other kind of clock cannot be ordered against a saved one.
        let kind = if time_dtype.is_temporal() {
            ClockKind::Temporal
        } else {
            ClockKind::Numeric
        };
        if let Some(k) = self.kind
            && k != kind
        {
            polars_bail!(ComputeError:
                "rp.stream.refresh_time: clock column {:?} is {}, but the state it resumes \
                 was saved on a {} clock. Resume the state on a clock of the kind it was \
                 saved with.",
                cols.clock, kind.name(), k.name()
            );
        }
        // A number, as a spec's feature is: a boolean or a column of nulls
        // too, and nothing else (review round 4, PC7). Cast without the
        // check, text that is not a number came out all null -- an empty
        // grid, nothing said -- and a `Date` came out as its day count.
        let dtype = df.column(cols.value)?.dtype();
        if !(dtype.is_numeric() || matches!(dtype, DataType::Boolean | DataType::Null)) {
            polars_bail!(InvalidOperation:
                "rp.stream.refresh_time: value column {:?} must be a number, but it is {}. \
                 Cast it, such as with pl.col({:?}).cast(pl.Float64).",
                cols.value, crate::arrow::dtype_name(dtype), cols.value
            );
        }
        Ok(())
    }

    /// The scan of [`Self::feed_limited`], holding nothing on entry, its
    /// columns checked ([`Self::check_columns`]).
    fn scan(
        &mut self,
        df: &DataFrame,
        cols: &RefreshCols<'_>,
        limit: Option<usize>,
    ) -> PolarsResult<DataFrame> {
        let n = df.height();
        let series = df.column(cols.series)?.cast(&DataType::String)?;
        let series = series.str()?;
        let time_col = df.column(cols.clock)?;
        let time_dtype = time_col.dtype().clone();
        let base = self.rows_fed;
        let integer = time_dtype.is_integer() && crate::arrow::fits_64(&time_dtype);
        let (numbers, nanos) = if time_dtype.is_temporal() {
            let ns = crate::arrow::nanos_array(
                time_col.as_materialized_series(),
                &crate::arrow::InputRows::from_base(base),
                crate::arrow::NanosRole::Clock,
                "rp.stream.refresh_time",
            )?;
            (None, Some(ns))
        } else if integer {
            (None, None)
        } else {
            (Some(time_col.cast(&DataType::Float64)?), None)
        };
        // An integer clock as its integers (task 200): its order is the
        // integers', where two doubles near 1.8e18 tie at a step of 1. An
        // unsigned value past an `i64` is refused by row.
        let ints: Option<Int64Chunked> = if integer {
            let s = time_col.as_materialized_series();
            Some(if time_dtype == DataType::UInt64 {
                let v: Vec<Option<i64>> = s
                    .u64()?
                    .iter()
                    .enumerate()
                    .map(|(row, v)| {
                        v.map(|v| {
                            i64::try_from(v).map_err(|_| {
                                polars_err!(ComputeError:
                                    "rp.stream.refresh_time: clock column {:?} is {v} at row \
                                     {} (counting from 0), past {}, the largest value an \
                                     integer clock holds (an Int64's). Cast the clock to \
                                     Int64 after subtracting an origin from it.",
                                    cols.clock, base + row, i64::MAX)
                            })
                        })
                        .transpose()
                    })
                    .collect::<PolarsResult<_>>()?;
                Int64Chunked::from_iter_options("".into(), v.into_iter())
            } else {
                // An Int64 clock is read where it is; the others are cast
                // (one pass), where they were copied again after the cast.
                s.cast(&DataType::Int64)?.i64()?.clone()
            })
        } else {
            None
        };
        let numbers = numbers.as_ref().map(|c| c.f64()).transpose()?;
        let instant = |row: usize| -> Option<Instant> {
            match (numbers, nanos.as_ref(), ints.as_ref()) {
                (Some(n), _, _) => n
                    .get(row)
                    .filter(|t| rheon_core::usable_clock(*t))
                    .map(Instant::Number),
                (_, Some(p), _) => p.get(row).map(Instant::Nanos),
                (_, _, Some(v)) => v.get(row).map(Instant::Int),
                _ => None,
            }
        };
        let value = df.column(cols.value)?.cast(&DataType::Float64)?;
        let value = value.f64()?;
        let by = match cols.group {
            Some(b) => {
                self.integer_keys = df.column(b)?.dtype().is_integer();
                Some(key_text(df.column(b)?)?)
            }
            None if self.monotone => polars_bail!(ComputeError:
                "{WHO}: group_close=\"monotone\" closes each group when a greater key arrives, \
                 but no group is given. Give group, or leave out group_close."),
            None => None,
        };
        let by = by.as_ref().map(|s| s.str()).transpose()?;
        // The names apart from `self`, which a monotone close changes.
        let names = self.names.clone();
        // Read on every row, so under the fixed seed: with a random one a tag
        // two names shared by chance cost a compare a row, in one run and not
        // the next (`rheon_core::hasher`).
        let index: HashMap<&str, usize, FixedState> = names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.as_str(), i))
            .collect();

        let m = self.names.len();
        // Rows of the output, as (group, pair index, row index, ticks).
        let mut points = Points {
            w: if self.pairs.is_empty() { m } else { 2 },
            ..Points::default()
        };
        let mut consumed = n;
        // The last row's group key, kept while the rows stay in its group:
        // its text was a `String` a row (task 270, H-3).
        let mut key = GroupKey(Some(String::new()));
        for row in 0..n {
            if limit.is_some_and(|l| points.len() >= l) {
                consumed = row;
                break;
            }
            let at = base + row;
            let Some(name) = series.get(row) else {
                polars_bail!(ComputeError:
                    "rp.stream.refresh_time: series column {:?} is null at row {at} (counting \
                     from 0). Drop the rows that name no series.", cols.series);
            };
            let Some(&si) = index.get(name) else {
                polars_bail!(ComputeError:
                    "rp.stream.refresh_time: row {at} (counting from 0) names series \
                     {name:?}, which is not in names ({:?}). Add {name:?} to names, or drop \
                     its rows before the call.",
                    self.names
                );
            };
            let Some(t) = instant(row) else {
                polars_bail!(ComputeError:
                    "rp.stream.refresh_time: clock column {:?} is null, NaN, infinite or past 1e100 \
                     in magnitude at row {at} (counting from 0). Drop the rows whose clock has no value, or fill it in.",
                    cols.clock);
            };
            // The other kind of clock cannot be ordered against a saved one,
            // on any row, a new group's included.
            match self.kind {
                Some(k) if k != t.kind() => polars_bail!(ComputeError:
                    "rp.stream.refresh_time: clock column {:?} is {}, but the state it resumes \
                     was saved on a {} clock. Resume the state on a clock of the kind it was \
                     saved with.",
                    cols.clock, t.kind().name(), k.name()
                ),
                _ => self.kind = Some(t.kind()),
            }
            let text = by.map_or(Some(""), |b| b.get(row));
            if key.0.as_deref() != text {
                match (text, &mut key.0) {
                    (Some(t), Some(b)) => {
                        b.clear();
                        b.push_str(t);
                    }
                    (t, slot) => *slot = t.map(str::to_string),
                }
            }
            let key = &key;
            if self.monotone {
                self.close_before(key, at, cols.group.unwrap_or(""))?;
            }
            // Update the last-seen time in place; the key is cloned into the
            // map only the first time its group is seen, not on every row
            // (review 2026-09-18, minor).
            match self.last_time.get_mut(key) {
                Some(prev) => {
                    if t < *prev {
                        if self.skip_step_back {
                            let entry = self.skipped_step_back.entry(key.clone()).or_insert(0);
                            *entry = entry.saturating_add(1);
                            self.skipped_step_back_run =
                                self.skipped_step_back_run.saturating_add(1);
                            self.skipped_groups_run.insert(key.clone());
                            continue;
                        }
                        polars_bail!(ComputeError:
                            "rp.stream.refresh_time: clock column {:?} is {} at row {at} \
                             (counting from 0), below the previous row's {} in the same group. \
                             Sort the input by the clock.",
                            cols.clock,
                            t.show(&time_dtype),
                            prev.show(&time_dtype)
                        );
                    }
                    *prev = t;
                }
                None => {
                    // A group's first row: its bytes admitted against the
                    // groups' total before it is made (review 584, P4b-7).
                    let bytes = self.group_bytes(key.as_str().map_or(0, str::len));
                    let nth = self.last_time.len() + 1;
                    self.total
                        .admit(bytes, || {
                            format!(
                                "group {key} at row {at} (counting from 0) is group {nth} of \
                                 the stream"
                            )
                        })
                        .map_err(|e| polars_err!(ComputeError: "{e}"))?;
                    self.last_time.insert(key.clone(), t);
                }
            }
            // A null value is not an update: the tick happened, but nothing
            // was observed, so the series has not moved. Nor is a value the
            // bank reads as missing -- NaN, an infinity, a magnitude past
            // the input bound -- by the rule every spec column follows
            // (`usable`); they were values (review round 4, PC7).
            let Some(v) = value.get(row).filter(|v| usable(*v)) else {
                continue;
            };
            // The tick's clock, which its value's age is read from.
            let at = self.age.then_some(t);

            let n_states = if self.pairs.is_empty() {
                1
            } else {
                self.pairs.len()
            };
            // Likewise: build and insert only when the group is new, then take
            // it by reference, rather than cloning the key into `entry` every
            // row (review 2026-09-18, minor).
            if !self.states.contains_key(key) {
                let init: Vec<GridState> = (0..n_states)
                    .map(|_| GridState::new(if self.pairs.is_empty() { m } else { 2 }, self.age))
                    .collect();
                self.states.insert(key.clone(), init);
            }
            let states = self.states.get_mut(key).expect("inserted above");
            if self.pairs.is_empty() {
                if states[0].tick(si, v, at) {
                    states[0].close_into(m, row, 0, &mut points);
                }
            } else {
                // The pairs holding series `si`, in the order of the pair list
                // (a < b, by a then b): (a, si) for each a below it, then
                // (si, b) for each b above it. Found by index, not by a pass
                // over every pair: a row costs the series, not their pairs.
                let start = |a: usize| a * m - a * (a + 1) / 2;
                for a in 0..si {
                    let pi = start(a) + (si - a - 1);
                    if states[pi].tick(1, v, at) {
                        states[pi].close_into(2, row, pi, &mut points);
                    }
                }
                for b in (si + 1)..m {
                    let pi = start(si) + (b - si - 1);
                    if states[pi].tick(0, v, at) {
                        states[pi].close_into(2, row, pi, &mut points);
                    }
                }
            }
        }
        self.rows_fed += consumed;
        if let Some(l) = limit.filter(|l| points.len() > *l) {
            // Only the last row read can pass the limit: the scan stops
            // before a row once `limit` points are out.
            let at = points.row[l];
            debug_assert!(points.row[l..].iter().all(|r| *r == at));
            let (rest, ats) = points.split_held(l, self.age);
            let w = points.w;
            points.pi.truncate(l);
            points.row.truncate(l);
            points.ticks.truncate(l * w);
            points.last.truncate(l * w);
            if self.age {
                points.ats.truncate(l * w);
            }
            let mut held = Held::new(df, &Self::carried(cols), at, rest)?;
            held.ats = self.age.then_some(ats);
            self.held = Some(held);
        }
        self.frame(df, cols, points)
    }

    /// Clocks of `dtype` from instants: a temporal one's nanoseconds in the
    /// column's own unit (floored, for a state resumed on a coarser unit),
    /// a number as itself.
    fn clock_of(dtype: &DataType, ats: impl Iterator<Item = Instant>) -> PolarsResult<Series> {
        const DAY: i64 = 86_400 * 1_000_000_000;
        let per = match dtype {
            DataType::Datetime(u, _) | DataType::Duration(u) => match u {
                TimeUnit::Nanoseconds => Some(1),
                TimeUnit::Microseconds => Some(1_000),
                TimeUnit::Milliseconds => Some(1_000_000),
            },
            DataType::Date => Some(DAY),
            _ => None,
        };
        if per.is_none() && !dtype.is_integer() {
            // A float clock (or a Boolean, read as numbers): an integer
            // state's instant resumed on it is the same number.
            let v = ats
                .map(|a| match a {
                    Instant::Number(x) => Some(x),
                    Instant::Int(i) => Some(i as f64),
                    Instant::Nanos(_) => None,
                })
                .collect();
            return crate::age::clock_of_floats(dtype, v);
        }
        let v = ats
            .map(|a| match (a, per) {
                (Instant::Nanos(ns), Some(p)) => Some(ns.div_euclid(p)),
                (Instant::Int(i), None) => Some(i),
                // A float clock's state resumed on an integer clock.
                (Instant::Number(x), None) => Some(x as i64),
                _ => None,
            })
            .collect();
        crate::age::clock_of_physical(dtype, v)
    }

    /// The grid points as a frame, in the order they were completed.
    fn frame(
        &self,
        df: &DataFrame,
        cols: &RefreshCols<'_>,
        points: Points,
    ) -> PolarsResult<DataFrame> {
        let h = points.len();
        // The row of each point's completing tick, which every column taken
        // from the input is read at.
        let idx: Vec<IdxSize> = points.row.iter().map(|r| *r as IdxSize).collect();
        let w = points.w;
        let mut out: Vec<Column> = Vec::new();
        if let Some(b) = cols.group {
            // The keys are held as text, because that is what a group key
            // is here, but the column goes out as the input's own values at
            // the completing ticks, in the dtype they came in as, so the
            // result joins to the input it came from.
            // The text cast back made a Datetime(us), a Time or a
            // Struct key null, and failed for a Boolean or a zoned Datetime
            // (task 160, PA4).
            out.push(df.column(b)?.take_slice(&idx)?.with_name(b.into()));
        }
        if !self.pairs.is_empty() {
            // Each point's pair name, formatted into one buffer: no string
            // an allocation of its own to a point.
            let mut names = StringChunkedBuilder::new("pair".into(), h);
            let mut text = String::new();
            for &pi in &points.pi {
                let (a, b) = self.pairs[pi];
                text.clear();
                text.push_str(&self.names[a]);
                text.push('|');
                text.push_str(&self.names[b]);
                names.append_value(&text);
            }
            out.push(names.finish().into_column());
        }
        // The completing tick's clock as the input has it: a nanosecond clock
        // read as a Float64 lost its last digits, and a Datetime came out as
        // a bare number (task 160, PA6).
        let time = df
            .column(cols.clock)?
            .take_slice(&idx)?
            .with_name("time_refresh".into());
        out.push(time.clone());
        let value_names: Vec<String> = if self.pairs.is_empty() {
            self.names.iter().map(|n| format!("{n}_value")).collect()
        } else {
            vec!["a_value".into(), "b_value".into()]
        };
        for (si, name) in value_names.iter().enumerate() {
            out.push(Column::new(
                name.as_str().into(),
                (0..h).map(|p| points.last[p * w + si]).collect::<Vec<_>>(),
            ));
        }
        if self.age {
            // Each value's age: the completing tick's clock less the clock
            // of the tick the value came from, by Polars' subtraction.
            let now = time.as_materialized_series();
            for (si, name) in value_names.iter().enumerate() {
                let then = Self::clock_of(now.dtype(), (0..h).map(|p| points.ats[p * w + si]))?;
                let name = format!("{}_age", name.strip_suffix("_value").unwrap_or(name));
                out.push(crate::age::of(&name, now, &then)?.into_column());
            }
        }
        let tick_names: Vec<String> = if self.pairs.is_empty() {
            self.names.iter().map(|n| format!("n_obs_{n}")).collect()
        } else {
            vec!["n_obs_a".into(), "n_obs_b".into()]
        };
        for (si, name) in tick_names.iter().enumerate() {
            out.push(Column::new(
                name.as_str().into(),
                (0..h)
                    .map(|p| points.ticks[p * w + si] as i64)
                    .collect::<Vec<_>>(),
            ));
        }
        // `m / sum(ticks)`: one row of the grid was made from this many
        // ticks, and kept `m` of them.
        out.push(Column::new(
            "retained_fraction".into(),
            points
                .ticks
                .chunks(w.max(1))
                .map(|ticks| {
                    let total: u64 = ticks.iter().fold(0, |a, &t| a.saturating_add(t));
                    if total == 0 {
                        f64::NAN
                    } else {
                        ticks.len() as f64 / total as f64
                    }
                })
                .collect::<Vec<_>>(),
        ));
        for k in cols.keep {
            let taken = df.column(k.as_str())?.take_slice(&idx)?;
            out.push(taken.with_name(k.as_str().into()));
        }
        DataFrame::new(h, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn long(rows: &[(&str, f64, f64)]) -> DataFrame {
        df!(
            "series" => rows.iter().map(|r| r.0).collect::<Vec<_>>(),
            "t" => rows.iter().map(|r| r.1).collect::<Vec<_>>(),
            "v" => rows.iter().map(|r| r.2).collect::<Vec<_>>(),
        )
        .unwrap()
    }

    fn cols<'a>(keep: &'a [String]) -> RefreshCols<'a> {
        RefreshCols {
            series: "series",
            clock: "t",
            value: "v",
            group: None,
            keep,
        }
    }

    /// BNHLS's own picture: three series with 8, 9 and 10 ticks give seven
    /// refresh points and keep 21 of the 27 ticks. Their tick times are only
    /// a figure in the paper, so the stream here is constructed to those
    /// counts and the reduction is what is checked.
    #[test]
    fn the_three_series_example_gives_seven_points_and_21_of_27() {
        // Seven intervals, each closing on the tick that completes the set;
        // the repeats inside an interval are the ticks the grid drops.
        let intervals: [&[&str]; 7] = [
            &["c", "c", "c", "a", "b"],
            &["b", "b", "a", "c"],
            &["b", "b", "a", "c"],
            &["a", "a", "b", "c"],
            &["c", "c", "a", "b"],
            &["a", "b", "c"],
            &["a", "b", "c"],
        ];
        let mut rows: Vec<(&str, f64, f64)> = Vec::new();
        for iv in intervals {
            for s in iv {
                let t = rows.len() as f64 + 1.0;
                rows.push((s, t, t));
            }
        }
        let counts = ["a", "b", "c"].map(|s| rows.iter().filter(|r| r.0 == s).count());
        assert_eq!(counts, [8, 9, 10], "the paper's tick counts");
        assert_eq!(rows.len(), 27);

        let names = ["a", "b", "c"].map(str::to_string).to_vec();
        let mut rt = RefreshTime::new(names, false).unwrap();
        let out = rt.feed(&long(&rows), &cols(&[])).unwrap();
        assert_eq!(out.height(), 7, "N = 7");
        // 21 of the 27 ticks are on the grid: three per point.
        let total_ticks: i64 = ["a", "b", "c"]
            .iter()
            .map(|s| {
                out.column(&format!("n_obs_{s}"))
                    .unwrap()
                    .i64()
                    .unwrap()
                    .sum()
                    .unwrap()
            })
            .sum();
        assert_eq!(total_ticks, 27, "every tick is counted somewhere");
        assert_eq!(out.height() * 3, 21, "and three of each interval survive");
        // The per-point fraction is 3 over that interval's ticks.
        let want = [3.0 / 5.0, 0.75, 0.75, 0.75, 0.75, 1.0, 1.0];
        let got = out.column("retained_fraction").unwrap().f64().unwrap();
        for (i, w) in want.iter().enumerate() {
            assert!((got.get(i).unwrap() - w).abs() < 1e-12, "point {i}");
        }
        // Overall, which is the number the paper quotes: three values kept
        // per point out of every tick fed.
        let overall = (3 * out.height()) as f64 / total_ticks as f64;
        assert!((overall - 21.0 / 27.0).abs() < 1e-12, "{overall}");
    }

    #[test]
    fn a_synchronous_input_comes_back_unchanged() {
        let rows: Vec<(&str, f64, f64)> = (0..10)
            .flat_map(|i| [("a", i as f64, i as f64), ("b", i as f64, -(i as f64))])
            .collect();
        let names = ["a", "b"].map(str::to_string).to_vec();
        let mut rt = RefreshTime::new(names, false).unwrap();
        let out = rt.feed(&long(&rows), &cols(&[])).unwrap();
        assert_eq!(out.height(), 10);
        for s in ["a", "b"] {
            let ticks = out.column(&format!("n_obs_{s}")).unwrap().i64().unwrap();
            assert!(ticks.into_no_null_iter().all(|t| t == 1));
        }
        let r = out.column("retained_fraction").unwrap().f64().unwrap();
        assert!(r.into_no_null_iter().all(|v| v == 1.0));
    }

    #[test]
    fn the_grid_is_the_same_however_the_chunks_fall() {
        let rows: Vec<(&str, f64, f64)> = (0..60)
            .map(|i| {
                let s = ["a", "b", "c"][(i * 7 % 3) as usize];
                (s, i as f64, (i * i % 17) as f64)
            })
            .collect();
        let names = ["a", "b", "c"].map(str::to_string).to_vec();
        let whole = RefreshTime::new(names.clone(), false)
            .unwrap()
            .feed(&long(&rows), &cols(&[]))
            .unwrap();
        for size in [1usize, 2, 7, 59] {
            let mut rt = RefreshTime::new(names.clone(), false).unwrap();
            let df = long(&rows);
            let parts: Vec<DataFrame> = (0..df.height())
                .step_by(size)
                .map(|i| rt.feed(&df.slice(i as i64, size), &cols(&[])).unwrap())
                .collect();
            let joined = accumulate(parts);
            assert!(whole.equals(&joined), "chunk size {size}");
        }
    }

    fn accumulate(parts: Vec<DataFrame>) -> DataFrame {
        let mut it = parts.into_iter();
        let mut first = it.next().expect("at least one");
        for p in it {
            first.vstack_mut(&p).unwrap();
        }
        first.align_chunks_par();
        first
    }

    /// The scan finds the pairs of a series by index; the index is the
    /// pair's place in the list `new` builds, for every series count.
    #[test]
    fn a_pairs_index_is_its_place_in_the_list() {
        for m in 2..12 {
            let names: Vec<String> = (0..m).map(|i| format!("s{i}")).collect();
            let rt = RefreshTime::new(names, true).unwrap();
            let start = |a: usize| a * m - a * (a + 1) / 2;
            for (pi, &(a, b)) in rt.pairs.iter().enumerate() {
                assert_eq!(start(a) + (b - a - 1), pi, "m {m} pair ({a}, {b})");
            }
        }
    }

    #[test]
    fn pairs_run_independent_grids() {
        // a and b tick together; c is slow. The (a, b) pair keeps every
        // tick, while every pair with c is held to c's pace.
        let mut rows: Vec<(&str, f64, f64)> = Vec::new();
        for i in 0..12 {
            rows.push(("a", i as f64, i as f64));
            rows.push(("b", i as f64, i as f64));
            if i % 4 == 0 {
                rows.push(("c", i as f64, i as f64));
            }
        }
        let names = ["a", "b", "c"].map(str::to_string).to_vec();
        let mut rt = RefreshTime::new(names, true).unwrap();
        let out = rt.feed(&long(&rows), &cols(&[])).unwrap();
        let pairs = out.column("pair").unwrap().str().unwrap();
        let counts = |p: &str| pairs.iter().flatten().filter(|v| *v == p).count();
        assert_eq!(counts("a|b"), 12);
        assert_eq!(counts("a|c"), 3);
        assert_eq!(counts("b|c"), 3);
    }

    #[test]
    fn a_null_value_is_not_an_update() {
        let df = df!(
            "series" => ["a", "b", "a", "b"],
            "t" => [1.0, 2.0, 3.0, 4.0],
            "v" => [Some(1.0), None, Some(3.0), Some(4.0)],
        )
        .unwrap();
        let names = ["a", "b"].map(str::to_string).to_vec();
        let mut rt = RefreshTime::new(names, false).unwrap();
        let out = rt.feed(&df, &cols(&[])).unwrap();
        // b's first tick carried nothing, so the point waits for row 3.
        assert_eq!(out.height(), 1);
        assert_eq!(
            out.column("time_refresh").unwrap().f64().unwrap().get(0),
            Some(4.0)
        );
        assert_eq!(
            out.column("a_value").unwrap().f64().unwrap().get(0),
            Some(3.0)
        );
    }

    /// A value the bank reads as missing is a tick that observed nothing, as
    /// a null is (review round 4, PC7): NaN, an infinity and a magnitude past
    /// the input bound were folded in as values, so a point completed on
    /// such a tick reported it -- `b_value` NaN at `time_refresh` 2.
    #[test]
    fn a_value_that_is_not_usable_is_not_an_update() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e101, -1e101] {
            let df = df!(
                "series" => ["a", "b", "a", "b"],
                "t" => [1.0, 2.0, 3.0, 4.0],
                "v" => [1.0, bad, 3.0, 4.0],
            )
            .unwrap();
            let names = ["a", "b"].map(str::to_string).to_vec();
            let mut rt = RefreshTime::new(names, false).unwrap();
            let out = rt.feed(&df, &cols(&[])).unwrap();
            // b's first tick carried nothing, so the point waits for row 3.
            assert_eq!(out.height(), 1, "{bad}");
            let at = |c: &str| out.column(c).unwrap().f64().unwrap().get(0);
            assert_eq!(at("time_refresh"), Some(4.0), "{bad}");
            assert_eq!(at("a_value"), Some(3.0), "{bad}");
            assert_eq!(at("b_value"), Some(4.0), "{bad}");
        }
        // At the bound itself a value is a value.
        let df = df!(
            "series" => ["a", "b"],
            "t" => [1.0, 2.0],
            "v" => [1.0, -1e100],
        )
        .unwrap();
        let names = ["a", "b"].map(str::to_string).to_vec();
        let out = RefreshTime::new(names, false)
            .unwrap()
            .feed(&df, &cols(&[]))
            .unwrap();
        assert_eq!(
            out.column("b_value").unwrap().f64().unwrap().get(0),
            Some(-1e100)
        );
    }

    /// A value column that is not numeric is refused by name, as a spec's
    /// feature is (review round 4, PC7). It was read through a non-strict
    /// cast: text that is not a number came out all null, so the grid was
    /// empty and nothing said why, and a `Date` was read as its day count.
    /// The frame of no rows a plan is built from is refused too, so the plan
    /// says so before it runs. Integers, booleans and a column of nulls are
    /// numbers, as they are to a spec.
    #[test]
    fn a_value_column_that_is_not_numeric_is_refused_by_name() {
        let names = ["a", "b"].map(str::to_string).to_vec();
        let with_value = |v: Column| {
            let mut df = df!("series" => ["a", "b"], "t" => [1.0, 2.0]).unwrap();
            df.with_column(v.with_name("v".into())).unwrap();
            df
        };
        let date = Column::new("v".into(), [19_000i32, 19_001])
            .cast(&DataType::Date)
            .unwrap();
        for (what, v) in [
            ("text", Column::new("v".into(), ["abc", "def"])),
            ("numbers as text", Column::new("v".into(), ["1.5", "2.5"])),
            ("a date", date),
        ] {
            for df in [with_value(v.clone()), with_value(v.clone()).clear()] {
                let e = RefreshTime::new(names.clone(), false)
                    .unwrap()
                    .feed(&df, &cols(&[]))
                    .unwrap_err()
                    .to_string();
                assert!(
                    e.contains("value column \"v\"") && e.contains("must be a number"),
                    "{what}, {} rows: {e}",
                    df.height()
                );
            }
        }
        for (what, v) in [
            ("integers", Column::new("v".into(), [1i64, 2])),
            ("booleans", Column::new("v".into(), [true, false])),
            ("float32", Column::new("v".into(), [1.0f32, 2.0])),
            ("nulls", Column::full_null("v".into(), 2, &DataType::Null)),
        ] {
            RefreshTime::new(names.clone(), false)
                .unwrap()
                .feed(&with_value(v), &cols(&[]))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
        }
    }

    /// A clock that is neither a number nor temporal is refused by name, as
    /// the bank refuses one (task 197, task 187's rule for `value` applied
    /// to the clock). It went through a non-strict cast: text of digits was
    /// read as a clock, and other text as a null clock on its first row. The
    /// frame of no rows a plan is built from is refused too. Integers,
    /// booleans and temporal columns are clocks, as they are to a spec.
    #[test]
    fn a_clock_column_that_is_neither_numeric_nor_temporal_is_refused_by_name() {
        let names = ["a", "b"].map(str::to_string).to_vec();
        let with_clock = |t: Column| {
            let mut df = df!("series" => ["a", "b"], "v" => [1.0, 2.0]).unwrap();
            df.with_column(t.with_name("t".into())).unwrap();
            df
        };
        for (what, t) in [
            ("numbers as text", Column::new("t".into(), ["1.5", "2.5"])),
            ("text", Column::new("t".into(), ["abc", "def"])),
        ] {
            for df in [with_clock(t.clone()), with_clock(t.clone()).clear()] {
                let e = RefreshTime::new(names.clone(), false)
                    .unwrap()
                    .feed(&df, &cols(&[]))
                    .unwrap_err()
                    .to_string();
                assert!(
                    e.contains("clock column \"t\"") && e.contains("must be a number or temporal"),
                    "{what}, {} rows: {e}",
                    df.height()
                );
            }
        }
        let datetime = Column::new("t".into(), [1i64, 2])
            .cast(&DataType::Datetime(TimeUnit::Milliseconds, None))
            .unwrap();
        for (what, t) in [
            ("integers", Column::new("t".into(), [1i64, 2])),
            ("booleans", Column::new("t".into(), [false, true])),
            ("float32", Column::new("t".into(), [1.0f32, 2.0])),
            ("a datetime", datetime),
        ] {
            let out = RefreshTime::new(names.clone(), false)
                .unwrap()
                .feed(&with_clock(t), &cols(&[]))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(out.height(), 1, "{what}");
        }
    }

    #[test]
    fn keep_columns_take_their_value_on_the_completing_tick() {
        let mut df = long(&[
            ("a", 1.0, 1.0),
            ("b", 2.0, 2.0),
            ("a", 3.0, 3.0),
            ("b", 4.0, 4.0),
        ]);
        df.with_column(Column::new("tag".into(), ["p", "q", "r", "s"]))
            .unwrap();
        let names = ["a", "b"].map(str::to_string).to_vec();
        let keep = vec!["tag".to_string()];
        let mut rt = RefreshTime::new(names, false).unwrap();
        let out = rt.feed(&df, &cols(&keep)).unwrap();
        assert_eq!(
            out.column("tag")
                .unwrap()
                .str()
                .unwrap()
                .iter()
                .flatten()
                .collect::<Vec<_>>(),
            ["q", "s"]
        );
    }

    #[test]
    fn a_bad_input_is_refused_naming_the_row() {
        let names = ["a", "b"].map(str::to_string).to_vec();
        let mut rt = RefreshTime::new(names.clone(), false).unwrap();
        let e = rt
            .feed(&long(&[("a", 1.0, 1.0), ("z", 2.0, 2.0)]), &cols(&[]))
            .unwrap_err()
            .to_string();
        assert!(e.contains("row 1") && e.contains("\"z\""), "{e}");

        let mut rt = RefreshTime::new(names.clone(), false).unwrap();
        let e = rt
            .feed(&long(&[("a", 5.0, 1.0), ("b", 2.0, 2.0)]), &cols(&[]))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("row 1") && e.contains("Sort the input by the clock"),
            "{e}"
        );

        assert!(
            RefreshTime::new(vec!["a".into()], false)
                .unwrap_err()
                .contains("at least two series")
        );
        assert!(
            RefreshTime::new(vec!["a".into(), "a".into()], false)
                .unwrap_err()
                .contains("more than once")
        );
    }

    /// `group_close = "monotone"` (review 584, P6-10): a greater key
    /// closes every group before it, so the groups' bytes stay one group's
    /// whatever the count of keys, and the points of a group still open are
    /// those a run without the close gives; a key below the greatest is
    /// refused, as a null key is; the state keeps the greatest key and the
    /// stale rows of the closed groups in its total (P4b-15).
    #[test]
    fn a_monotone_close_holds_one_group_and_keeps_the_skips_total() {
        let names = ["a", "b"].map(str::to_string).to_vec();
        let gcols = RefreshCols {
            series: "series",
            clock: "t",
            value: "v",
            group: Some("g"),
            keep: &[],
        };
        let days = 50;
        let mut series = Vec::new();
        let mut t = Vec::new();
        let mut v = Vec::new();
        let mut g = Vec::new();
        for d in 0..days {
            for (i, (s, c)) in [("a", 1.0), ("b", 1.5), ("a", 0.5), ("a", 2.0), ("b", 2.5)]
                .into_iter()
                .enumerate()
            {
                series.push(s);
                t.push(c);
                v.push((d * 10 + i) as f64);
                g.push(d as i64);
            }
        }
        let df = df!("series" => series, "t" => t, "v" => v, "g" => g).unwrap();
        let mut open = RefreshTime::new(names.clone(), false)
            .unwrap()
            .with_skip_step_back(true);
        let want = open.feed(&df, &gcols).unwrap();
        let mut closing = RefreshTime::new(names.clone(), false)
            .unwrap()
            .with_skip_step_back(true)
            .with_monotone_close(true);
        let got = closing.feed(&df, &gcols).unwrap();
        assert_eq!(got, want, "the points are the same");
        let one = closing.group_bytes(2);
        assert!(closing.total_bytes() <= one, "{}", closing.total_bytes());
        assert!(open.total_bytes() >= 40 * one);
        // The stale row of each day is a skip, closed groups' included.
        assert_eq!(closing.total_skipped_step_back(), days as u64);
        assert_eq!(open.total_skipped_step_back(), days as u64);
        let notes = closing.take_notices();
        assert!(
            notes
                .iter()
                .any(|n| n.contains(&format!("across {days} groups"))
                    && n.contains(&format!("{days} in all in the state"))),
            "{notes:?}"
        );
        let bytes = closing.save_bytes().unwrap();
        let loaded =
            RefreshTime::load_bytes_with_options(&bytes, names.clone(), false, true, false, true)
                .unwrap()
                .with_monotone_close(true);
        assert_eq!(loaded.total_skipped_step_back(), days as u64);
        // A key below the greatest, and a null key, are refused.
        let mut loaded = loaded;
        let back = df!("series" => ["a"], "t" => [9.0], "v" => [1.0], "g" => [3i64]).unwrap();
        let e = loaded.feed(&back, &gcols).unwrap_err().to_string();
        assert!(e.contains("ascending order"), "{e}");
        let mut fresh = RefreshTime::new(names, false)
            .unwrap()
            .with_monotone_close(true);
        let null =
            df!("series" => ["a"], "t" => [9.0], "v" => [1.0], "g" => [None::<i64>]).unwrap();
        let e = fresh.feed(&null, &gcols).unwrap_err().to_string();
        assert!(e.contains("null group key"), "{e}");
        // A load under the close the state was not saved with is refused,
        // read off the state (review 2026-12-05, IMP-23 (2)): one saved
        // under it keeps the greatest key, one saved without it fifty
        // groups. Each loads under its own.
        let names2 = || ["a", "b"].map(str::to_string).to_vec();
        let load = |b: &[u8], monotone: bool| {
            RefreshTime::load_bytes_with_close(b, names2(), false, true, false, true, monotone)
        };
        let e = load(&bytes, false).err().unwrap();
        assert!(e.contains("saved with group_close"), "{e}");
        load(&bytes, true).unwrap();
        let plain = open.save_bytes().unwrap();
        let e = load(&plain, true).err().unwrap();
        assert!(e.contains(&format!("holds {days} groups")), "{e}");
        load(&plain, false).unwrap();
    }

    /// The groups' total (review 584, P4b-7): set, the row that would open
    /// a group past it is refused naming the group; left at its default it
    /// is said, not refused; a loaded state past a cap is refused.
    #[test]
    fn the_groups_total_refuses_past_a_cap_set_and_is_counted_on_load() {
        let df = df!(
            "series" => ["a", "b", "a", "b", "a", "b"],
            "t" => [1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
            "v" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "g" => ["x", "x", "y", "y", "z", "z"],
        )
        .unwrap();
        let names = ["a", "b"].map(str::to_string).to_vec();
        let gcols = RefreshCols {
            series: "series",
            clock: "t",
            value: "v",
            group: Some("g"),
            keep: &[],
        };
        let one = RefreshTime::new(names.clone(), false)
            .unwrap()
            .group_bytes(1);
        let capped = |cap: f64| {
            RefreshTime::new(names.clone(), false)
                .unwrap()
                .with_max_total_bytes(Some(cap))
                .unwrap()
        };
        let mut rt = capped(2.5 * one as f64);
        let e = rt.feed(&df, &gcols).unwrap_err().to_string();
        assert!(e.contains("group z at row 4"), "{e}");
        assert!(e.contains("past max_total_bytes"), "{e}");
        let mut rt = capped(3.0 * one as f64);
        rt.feed(&df, &gcols).unwrap();
        assert_eq!(rt.total_bytes(), 3 * one);
        // At the default a small stream says nothing; set, past half it does.
        let mut quiet = RefreshTime::new(names.clone(), false).unwrap();
        quiet.feed(&df, &gcols).unwrap();
        assert!(quiet.take_notices().is_empty());
        assert_eq!(rt.take_notices().len(), 1);
        let bytes = rt.save_bytes().unwrap();
        assert!(capped(1.0).with_max_total_bytes(Some(0.0)).is_err());
        let loaded =
            RefreshTime::load_bytes_with_options(&bytes, names, false, true, false, false).unwrap();
        assert!(loaded.with_max_total_bytes(Some(2.0 * one as f64)).is_err());
    }

    #[test]
    fn groups_keep_their_own_grids() {
        let df = df!(
            "series" => ["a", "a", "b", "b"],
            "t" => [1.0, 1.0, 2.0, 2.0],
            "v" => [1.0, 2.0, 3.0, 4.0],
            "g" => ["x", "y", "x", "y"],
        )
        .unwrap();
        let names = ["a", "b"].map(str::to_string).to_vec();
        let mut rt = RefreshTime::new(names, false).unwrap();
        let keep: Vec<String> = Vec::new();
        let out = rt
            .feed(
                &df,
                &RefreshCols {
                    series: "series",
                    clock: "t",
                    value: "v",
                    group: Some("g"),
                    keep: &keep,
                },
            )
            .unwrap();
        assert_eq!(out.height(), 2);
        assert_eq!(
            out.column("g")
                .unwrap()
                .str()
                .unwrap()
                .iter()
                .flatten()
                .collect::<Vec<_>>(),
            ["x", "y"]
        );
        assert_eq!(
            out.column("a_value")
                .unwrap()
                .f64()
                .unwrap()
                .into_no_null_iter()
                .collect::<Vec<_>>(),
            [1.0, 2.0]
        );
    }

    /// Task 105, rule 5: a stateful transform resumes. Saved at every split
    /// of a stream -- grids part-way through an interval included -- and
    /// loaded, the sampler gives the grid one uninterrupted run gives, and
    /// the bytes are the same whichever split they were taken at.
    #[test]
    fn a_saved_state_resumes_where_it_stopped() {
        let names: Vec<String> = ["a", "b", "c"].map(str::to_string).to_vec();
        let rows: Vec<(&str, f64, f64)> = (0..40)
            .map(|i| {
                let s = ["a", "b", "a", "c", "b", "a", "c"][i % 7];
                (s, i as f64, (i * i % 11) as f64)
            })
            .collect();
        let whole = RefreshTime::new(names.clone(), false)
            .unwrap()
            .feed(&long(&rows), &cols(&[]))
            .unwrap();
        for pairs in [false, true] {
            let one = RefreshTime::new(names.clone(), pairs)
                .unwrap()
                .feed(&long(&rows), &cols(&[]))
                .unwrap();
            if !pairs {
                assert!(one.equals(&whole));
            }
            for split in [1, 5, 17, 39] {
                let mut first = RefreshTime::new(names.clone(), pairs).unwrap();
                let a = first.feed(&long(&rows[..split]), &cols(&[])).unwrap();
                let bytes = first.save_bytes().unwrap();
                let mut resumed =
                    RefreshTime::load_bytes(&bytes, names.clone(), pairs, false).unwrap();
                assert_eq!(resumed.save_bytes().unwrap(), bytes, "split {split}");
                let b = resumed.feed(&long(&rows[split..]), &cols(&[])).unwrap();
                let mut both = a.clone();
                both.vstack_mut(&b).unwrap();
                assert!(both.equals(&one), "pairs {pairs}, split {split}");
            }
        }
    }

    #[test]
    fn a_state_loads_only_into_the_grid_it_holds() {
        let names: Vec<String> = ["a", "b"].map(str::to_string).to_vec();
        let mut rt = RefreshTime::new(names.clone(), false).unwrap();
        rt.feed(&long(&[("a", 1.0, 1.0)]), &cols(&[])).unwrap();
        let bytes = rt.save_bytes().unwrap();
        let other = vec!["a".to_string(), "c".to_string()];
        assert!(
            RefreshTime::load_bytes(&bytes, other, false, false)
                .unwrap_err()
                .contains("names")
        );
        assert!(
            RefreshTime::load_bytes(&bytes, names.clone(), true, false)
                .unwrap_err()
                .contains("pairs")
        );
        assert!(
            RefreshTime::load_bytes(b"nope", names.clone(), false, false)
                .unwrap_err()
                .contains("the state cannot be read")
        );
        // Resumed on the other kind of clock, or before its last clock.
        let mut resumed = RefreshTime::load_bytes(&bytes, names.clone(), false, false).unwrap();
        let temporal = df!(
            "series" => ["b"],
            "t" => Series::new("t".into(), [5i64]).cast(&DataType::Datetime(TimeUnit::Nanoseconds, None)).unwrap(),
            "v" => [1.0],
        )
        .unwrap();
        let e = resumed.feed(&temporal, &cols(&[])).unwrap_err().to_string();
        assert!(e.contains("temporal") && e.contains("numeric"), "{e}");
        let mut resumed = RefreshTime::load_bytes(&bytes, names, false, false).unwrap();
        let e = resumed
            .feed(&long(&[("b", 0.5, 1.0)]), &cols(&[]))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("row 0") && e.contains("Sort the input by the clock"),
            "{e}"
        );
    }

    /// Kept in nanoseconds, a temporal clock resumes on another unit: saved
    /// from microseconds, one nanosecond after the last instant is after it.
    #[test]
    fn a_temporal_state_resumes_on_another_unit() {
        let names: Vec<String> = ["a", "b"].map(str::to_string).to_vec();
        let frame = |ns: &[i64], unit: TimeUnit, series: &[&str]| {
            let per = match unit {
                TimeUnit::Nanoseconds => 1,
                TimeUnit::Microseconds => 1_000,
                TimeUnit::Milliseconds => 1_000_000,
            };
            let t: Vec<i64> = ns.iter().map(|v| v / per).collect();
            df!(
                "series" => series,
                "t" => Series::new("t".into(), t).cast(&DataType::Datetime(unit, None)).unwrap(),
                "v" => vec![1.0; ns.len()],
            )
            .unwrap()
        };
        let mut rt = RefreshTime::new(names.clone(), false).unwrap();
        rt.feed(
            &frame(&[1_000, 2_000], TimeUnit::Microseconds, &["a", "b"]),
            &cols(&[]),
        )
        .unwrap();
        let mut resumed =
            RefreshTime::load_bytes(&rt.save_bytes().unwrap(), names.clone(), false, false)
                .unwrap();
        resumed
            .feed(
                &frame(&[2_001, 2_002], TimeUnit::Nanoseconds, &["b", "a"]),
                &cols(&[]),
            )
            .unwrap();
        let mut resumed =
            RefreshTime::load_bytes(&rt.save_bytes().unwrap(), names, false, false).unwrap();
        let e = resumed
            .feed(&frame(&[1_999], TimeUnit::Nanoseconds, &["b"]), &cols(&[]))
            .unwrap_err()
            .to_string();
        assert!(e.contains("Sort the input by the clock"), "{e}");
    }

    /// Review 2026-09-28: the file records the grouping and the clock kind,
    /// and both are held on load and on every row, a new group's included.
    #[test]
    fn a_state_holds_its_grouping_and_its_clock_kind() {
        let names: Vec<String> = ["a", "b"].map(str::to_string).to_vec();
        let mut rt = RefreshTime::new(names.clone(), false).unwrap();
        rt.feed(&long(&[("a", 1.0, 1.0)]), &cols(&[])).unwrap();
        let bytes = rt.save_bytes().unwrap();
        let e = RefreshTime::load_bytes(&bytes, names.clone(), false, true).unwrap_err();
        assert!(
            e.contains("without a group column") && e.contains("this call has one"),
            "{e}"
        );
        // Fed a new group only, the other kind of clock is still refused.
        let grouped = df!("series" => ["a"], "t" => [1.0], "v" => [1.0], "g" => ["x"]).unwrap();
        let gcols = RefreshCols {
            series: "series",
            clock: "t",
            value: "v",
            group: Some("g"),
            keep: &[],
        };
        let mut rt = RefreshTime::new(names.clone(), false).unwrap();
        rt.feed(&grouped, &gcols).unwrap();
        let mut resumed =
            RefreshTime::load_bytes(&rt.save_bytes().unwrap(), names, false, true).unwrap();
        let other = df!(
            "series" => ["a"],
            "t" => Series::new("t".into(), [5i64]).cast(&DataType::Datetime(TimeUnit::Nanoseconds, None)).unwrap(),
            "v" => [1.0],
            "g" => ["y"],
        )
        .unwrap();
        let e = resumed.feed(&other, &gcols).unwrap_err().to_string();
        assert!(e.contains("temporal") && e.contains("numeric"), "{e}");
    }

    /// A limited feed stops after the row that completed its last point: the
    /// state is the state after exactly those rows, and the rows after it are
    /// neither read nor counted, a bad one included.
    #[test]
    fn a_limited_feed_stops_after_the_row_of_its_last_point() {
        let names: Vec<String> = ["a", "b"].map(str::to_string).to_vec();
        // Points complete at rows 1, 3 and 5; row 6 names an unknown series.
        let rows = [
            ("a", 1.0, 1.0),
            ("b", 2.0, 2.0),
            ("a", 3.0, 3.0),
            ("b", 4.0, 4.0),
            ("b", 5.0, 5.0),
            ("a", 6.0, 6.0),
            ("z", 7.0, 7.0),
        ];
        for (limit, through) in [(0, 0), (1, 2), (2, 4)] {
            let mut limited = RefreshTime::new(names.clone(), false).unwrap();
            let out = limited
                .feed_limited(&long(&rows), &cols(&[]), Some(limit))
                .unwrap();
            assert_eq!(out.height(), limit);
            let mut exact = RefreshTime::new(names.clone(), false).unwrap();
            exact.feed(&long(&rows[..through]), &cols(&[])).unwrap();
            assert_eq!(
                limited.save_bytes().unwrap(),
                exact.save_bytes().unwrap(),
                "{limit}"
            );
            assert_eq!(limited.rows_fed, through);
        }
        let mut unlimited = RefreshTime::new(names, false).unwrap();
        assert!(unlimited.feed(&long(&rows), &cols(&[])).is_err());
    }

    /// Task 160, PA4: a zoned Datetime group was refused, its cast to text
    /// failing -- this build formats no zone. It is keyed by its instant and
    /// comes back as the input had it, zone and all.
    #[test]
    fn a_zoned_datetime_group_comes_back_as_it_went_in() {
        let tz = TimeZone::opt_try_new(Some("Europe/Amsterdam")).unwrap();
        let g = Int64Chunked::new("g".into(), [0i64, 0, 0, 3_600_000, 3_600_000, 3_600_000])
            .into_datetime(TimeUnit::Milliseconds, tz)
            .into_series();
        let dtype = g.dtype().clone();
        assert!(
            matches!(dtype, DataType::Datetime(_, Some(_))),
            "a zoned column: {dtype}"
        );
        let df = df!(
            "series" => ["a", "b", "c", "a", "b", "c"],
            "t" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "v" => [1.0; 6],
            "g" => g.clone(),
        )
        .unwrap();
        let names: Vec<String> = ["a", "b", "c"].map(str::to_string).to_vec();
        let mut rt = RefreshTime::new(names, false).unwrap();
        let cols = RefreshCols {
            series: "series",
            clock: "t",
            value: "v",
            group: Some("g"),
            keep: &[],
        };
        let out = rt.feed(&df, &cols).unwrap();
        let got = out.column("g").unwrap();
        assert_eq!(got.dtype(), &dtype);
        let want = g.take_slice(&[2, 5]).unwrap();
        assert!(got.as_materialized_series().equals(&want), "{got:?}");
    }

    /// Task 160, PA5: a state whose grids do not fit its series is refused at
    /// load. A grid narrower than the series panicked at the next tick of a
    /// series past its width; a `pending` count other than the series still
    /// unseen wrapped below zero, or never reached it, so the grid never
    /// completed a point again.
    #[test]
    fn a_state_whose_grids_do_not_fit_its_series_is_refused() {
        type Case<'a> = (&'a str, &'a dyn Fn(&mut RefreshFile));
        let names: Vec<String> = ["a", "b", "c"].map(str::to_string).to_vec();
        let reencoded = |pairs: bool, edit: &dyn Fn(&mut RefreshFile)| {
            let mut rt = RefreshTime::new(names.clone(), pairs).unwrap();
            rt.feed(&long(&[("a", 1.0, 1.0), ("b", 2.0, 2.0)]), &cols(&[]))
                .unwrap();
            let mut file: RefreshFile = rmp_serde::from_slice(&rt.save_bytes().unwrap()).unwrap();
            edit(&mut file);
            crate::reseal(&rmp_serde::to_vec_named(&file).unwrap())
        };
        let joint: Vec<Case> = vec![
            ("a grid one series wide", &|f| {
                f.states[0].1[0].series.truncate(1)
            }),
            ("a grid four series wide", &|f| {
                f.states[0].1[0].series.push(SeriesState::default());
            }),
            ("pending 0, a series unseen", &|f| {
                f.states[0].1[0].pending = 0
            }),
            ("pending 7 of three series", &|f| {
                f.states[0].1[0].pending = 7
            }),
            ("a second joint grid", &|f| {
                let g = f.states[0].1[0].clone();
                f.states[0].1.push(g);
            }),
            ("no grid at all", &|f| f.states[0].1.clear()),
        ];
        for (what, edit) in joint {
            let bytes = reencoded(false, edit);
            match RefreshTime::load_bytes(&bytes, names.clone(), false, false) {
                Err(e) => assert!(e.contains("damaged"), "{what}: {e}"),
                Ok(_) => panic!("{what}: loaded"),
            }
        }
        // Under pairs, one two-series grid per pair.
        let paired: Vec<Case> = vec![
            ("a pair's grid three wide", &|f| {
                f.states[0].1[1].series.push(SeriesState::default());
            }),
            ("a pair short", &|f| {
                f.states[0].1.pop();
            }),
        ];
        for (what, edit) in paired {
            let bytes = reencoded(true, edit);
            match RefreshTime::load_bytes(&bytes, names.clone(), true, false) {
                Err(e) => assert!(e.contains("damaged"), "{what}: {e}"),
                Ok(_) => panic!("{what}: loaded"),
            }
        }
        // And the untouched states load.
        for pairs in [false, true] {
            let bytes = reencoded(pairs, &|_| {});
            assert!(RefreshTime::load_bytes(&bytes, names.clone(), pairs, false).is_ok());
        }
    }

    /// Each group's last clock is checked on load (review 2026-11-23,
    /// REFRESH-2): a NaN, which no later clock is below, so a backward step
    /// went unrefused; an instant of the other kind than the state's clock;
    /// and a clock with no kind of clock recorded.
    #[test]
    fn a_state_whose_last_clock_is_damaged_is_refused() {
        let names: Vec<String> = ["a", "b", "c"].map(str::to_string).to_vec();
        let reencoded = |edit: &dyn Fn(&mut RefreshFile)| {
            let mut rt = RefreshTime::new(names.clone(), false).unwrap();
            rt.feed(&long(&[("a", 1.0, 1.0), ("b", 2.0, 2.0)]), &cols(&[]))
                .unwrap();
            let mut file: RefreshFile = rmp_serde::from_slice(&rt.save_bytes().unwrap()).unwrap();
            edit(&mut file);
            crate::reseal(&rmp_serde::to_vec_named(&file).unwrap())
        };
        type Case<'a> = (&'a str, &'a dyn Fn(&mut RefreshFile));
        let cases: Vec<Case> = vec![
            ("a NaN", &|f| f.last_time[0].1 = Instant::Number(f64::NAN)),
            ("an infinity", &|f| {
                f.last_time[0].1 = Instant::Number(f64::INFINITY)
            }),
            ("an instant on a number clock", &|f| {
                f.last_time[0].1 = Instant::Nanos(5)
            }),
            ("no kind of clock", &|f| f.clock_kind = None),
        ];
        for (what, edit) in cases {
            match RefreshTime::load_bytes(&reencoded(edit), names.clone(), false, false) {
                Err(e) => assert!(e.contains("damaged"), "{what}: {e}"),
                Ok(_) => panic!("{what}: loaded"),
            }
        }
        let fine = reencoded(&|f| f.last_time[0].1 = Instant::Int(3));
        assert!(RefreshTime::load_bytes(&fine, names.clone(), false, false).is_ok());
    }

    fn ab() -> Vec<String> {
        ["a", "b"].map(str::to_string).to_vec()
    }

    /// Task 252: the schema a lazy source declares before a row is read is
    /// the one `feed` gives -- a joint grid and pairs, with a group and a
    /// kept column, on a temporal clock that comes back in its own dtype.
    #[test]
    fn the_declared_schema_is_the_one_feed_gives() {
        let t = Series::new("t".into(), [1i64, 2, 3, 4])
            .cast(&DataType::Datetime(TimeUnit::Microseconds, None))
            .unwrap();
        let df = df!(
            "series" => ["a", "b", "a", "b"],
            "t" => t,
            "v" => [1.0, 2.0, 3.0, 4.0],
            "g" => [7i32, 7, 7, 7],
            "tag" => ["p", "q", "r", "s"],
        )
        .unwrap();
        let keep = vec!["tag".to_string()];
        let cols = RefreshCols {
            series: "series",
            clock: "t",
            value: "v",
            group: Some("g"),
            keep: &keep,
        };
        for pairs in [false, true] {
            let mut rt = RefreshTime::new(ab(), pairs).unwrap();
            let declared = rt.schema(&cols, df.schema());
            let out = rt.feed(&df, &cols).unwrap();
            assert_eq!(out.height(), 2, "pairs {pairs}");
            assert_eq!(&declared, out.schema().as_ref(), "pairs {pairs}");
        }
        // Columns the input lacks take the dtypes the source would have to
        // guess: a group as text, the clock as a number, a kept column null.
        let rt = RefreshTime::new(ab(), false).unwrap();
        let declared = rt.schema(&cols, &Schema::default());
        assert_eq!(declared.get("g"), Some(&DataType::String));
        assert_eq!(declared.get("time_refresh"), Some(&DataType::Float64));
        assert_eq!(declared.get("tag"), Some(&DataType::Null));
        assert_eq!(
            declared
                .iter_names()
                .map(|n| n.as_str())
                .collect::<Vec<_>>(),
            [
                "g",
                "time_refresh",
                "a_value",
                "b_value",
                "n_obs_a",
                "n_obs_b",
                "retained_fraction",
                "tag"
            ]
        );
        // Without a group, the one `feed` gives too.
        let ungrouped = RefreshCols {
            group: None,
            keep: &[],
            ..cols
        };
        let mut rt = RefreshTime::new(ab(), false).unwrap();
        let declared = rt.schema(&ungrouped, df.schema());
        let out = rt.feed(&df, &ungrouped).unwrap();
        assert_eq!(&declared, out.schema().as_ref());
        assert!(declared.get("g").is_none());
    }

    /// Task 252: the input refusals no other test reached, each naming its
    /// row: a null series name, a null or non-finite clock, an unsigned
    /// clock past an `Int64`, an instant nanoseconds cannot hold, and a
    /// chunk fed without the group column the chunks before it had.
    #[test]
    fn each_bad_row_is_refused_by_name() {
        let refused = |df: DataFrame| {
            RefreshTime::new(ab(), false)
                .unwrap()
                .feed(&df, &cols(&[]))
                .unwrap_err()
                .to_string()
        };
        let e = refused(
            df!("series" => [Some("a"), None], "t" => [1.0, 2.0], "v" => [1.0, 2.0]).unwrap(),
        );
        assert!(
            e.contains("refresh_time: series column \"series\" is null at row 1"),
            "{e}"
        );
        for t in [
            Column::new("t".into(), [Some(1.0), None]),
            Column::new("t".into(), [Some(1.0), Some(f64::NAN)]),
            Column::new("t".into(), [Some(1.0), Some(f64::INFINITY)]),
            Column::new("t".into(), [Some(1i64), None]),
        ] {
            let df = DataFrame::new(
                2,
                vec![
                    Column::new("series".into(), ["a", "b"]),
                    t.clone(),
                    Column::new("v".into(), [1.0, 2.0]),
                ],
            )
            .unwrap();
            let e = refused(df);
            assert!(
                e.contains(
                    "refresh_time: clock column \"t\" is null, NaN, infinite or past 1e100 in \
                     magnitude at row 1"
                ),
                "{t:?}: {e}"
            );
        }
        let e = refused(
            df!("series" => ["a", "b"], "t" => [1u64, u64::MAX], "v" => [1.0, 2.0]).unwrap(),
        );
        assert!(
            e.contains(&format!(
                "refresh_time: clock column \"t\" is {} at row 1 (counting from 0), past \
                 9223372036854775807, the largest value an integer clock holds (an Int64's)",
                u64::MAX
            )),
            "{e}"
        );
        // An unsigned clock inside an `Int64` runs, as its integers.
        let mut rt = RefreshTime::new(ab(), false).unwrap();
        let out = rt
            .feed(
                &df!("series" => ["a", "b", "a", "b"], "t" => [1u64, 2, 3, 4], "v" => [1.0, 2.0, 3.0, 4.0])
                    .unwrap(),
                &cols(&[]),
            )
            .unwrap();
        assert_eq!(
            out.column("time_refresh")
                .unwrap()
                .u64()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            [Some(2), Some(4)]
        );
        // The year 3000 in milliseconds is past what nanoseconds hold.
        let far = Series::new("t".into(), [0i64, 32_503_680_000_000])
            .cast(&DataType::Datetime(TimeUnit::Milliseconds, None))
            .unwrap();
        let e = refused(df!("series" => ["a", "b"], "t" => far, "v" => [1.0, 2.0]).unwrap());
        assert!(
            e.contains(
                "column \"t\" holds an instant at row 1 (counting from 0) before 21 September 1677"
            ),
            "{e}"
        );
        // A group column on one chunk and none on the next, and the reverse.
        let df =
            df!("series" => ["a", "b"], "t" => [1.0, 2.0], "v" => [1.0, 2.0], "g" => ["x", "x"])
                .unwrap();
        let keep: Vec<String> = Vec::new();
        let grouped = RefreshCols {
            group: Some("g"),
            ..cols(&keep)
        };
        for (first, then, says) in [
            (
                &grouped,
                &cols(&keep),
                "this chunk comes without a group column, but the chunks before it came with \
                 one",
            ),
            (
                &cols(&keep),
                &grouped,
                "this chunk comes with a group column, but the chunks before it came without \
                 one",
            ),
        ] {
            let mut rt = RefreshTime::new(ab(), false).unwrap();
            rt.feed(&df, first).unwrap();
            let e = rt.feed(&df, then).unwrap_err().to_string();
            assert!(e.contains(&format!("refresh_time: {says}")), "{e}");
        }
    }

    /// Task 252: an integer clock and a float clock are one kind, ordered
    /// against each other exactly -- across chunks of one run as across a
    /// save -- so a step back from one to the other is refused, naming
    /// both values, and a step forward runs. On a `Date` and a `Duration`
    /// clock the refusal shows each value in the column's own kind.
    #[test]
    fn an_integer_and_a_float_clock_are_ordered_exactly() {
        let chunk = |t: Column| {
            DataFrame::new(
                2,
                vec![
                    Column::new("series".into(), ["a", "b"]),
                    t,
                    Column::new("v".into(), [1.0, 2.0]),
                ],
            )
            .unwrap()
        };
        // 2^53 + 2 as an integer, then 2^53 as a float: a double of the
        // integer would tie it, the integers do not.
        let big = (1i64 << 53) + 2;
        for (first, then, ok) in [
            (
                Column::new("t".into(), [1i64, big]),
                Column::new("t".into(), [9_007_199_254_740_992.0, 1e17]),
                false,
            ),
            (
                Column::new("t".into(), [1.0, 2.5]),
                Column::new("t".into(), [2i64, 3]),
                false,
            ),
            (
                Column::new("t".into(), [1.0, 2.5]),
                Column::new("t".into(), [3i64, 4]),
                true,
            ),
            (
                Column::new("t".into(), [1i64, 2]),
                Column::new("t".into(), [2.5, 3.0]),
                true,
            ),
        ] {
            for saved in [false, true] {
                let mut rt = RefreshTime::new(ab(), false).unwrap();
                rt.feed(&chunk(first.clone()), &cols(&[])).unwrap();
                if saved {
                    let bytes = rt.save_bytes().unwrap();
                    rt = RefreshTime::load_bytes(&bytes, ab(), false, false).unwrap();
                }
                let got = rt.feed(&chunk(then.clone()), &cols(&[]));
                match (ok, got) {
                    (true, Ok(out)) => assert_eq!(out.height(), 1),
                    (false, Err(e)) => {
                        let e = e.to_string();
                        assert!(
                            e.contains("refresh_time: clock column \"t\" is ")
                                && e.contains(" (counting from 0), below the previous row's ")
                                && e.contains("in the same group. Sort the input by the clock."),
                            "{first:?} then {then:?}: {e}"
                        );
                    }
                    (ok, got) => panic!("{first:?} then {then:?}, saved {saved}: {ok} {got:?}"),
                }
            }
        }
        // A `Date` and a `Duration` clock show their values as such.
        let date = Series::new("t".into(), [19_725i32, 19_723])
            .cast(&DataType::Date)
            .unwrap()
            .into_column();
        let e = RefreshTime::new(ab(), false)
            .unwrap()
            .feed(&chunk(date), &cols(&[]))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains(
                "clock column \"t\" is 2024-01-01 at row 1 (counting from 0), below the \
                 previous row's 2024-01-03"
            ),
            "{e}"
        );
        let span = Series::new("t".into(), [90_000i64, 30_000])
            .cast(&DataType::Duration(TimeUnit::Milliseconds))
            .unwrap()
            .into_column();
        let e = RefreshTime::new(ab(), false)
            .unwrap()
            .feed(&chunk(span), &cols(&[]))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains(
                "clock column \"t\" is 30s at row 1 (counting from 0), below the previous \
                 row's 1m 30s"
            ),
            "{e}"
        );
    }

    /// Task 252: bytes that decode as a state but carry another magic or
    /// another version are refused by what they are; a state written before
    /// the envelope (versions 1 and 2) loads through its loader and saves
    /// the enveloped state (PLAN 542).
    #[test]
    fn a_state_of_another_kind_or_version_is_refused() {
        #[derive(Serialize)]
        struct Legacy<'a> {
            magic: &'a str,
            version: u32,
            names: Vec<String>,
            pairs: bool,
            grouped: bool,
            kind: Option<ClockKind>,
            states: Vec<(GroupKey, Vec<GridState>)>,
            last_time: Vec<(GroupKey, Instant)>,
        }
        let file = |magic: &str, version: u32| {
            rmp_serde::to_vec_named(&Legacy {
                magic,
                version,
                names: ab(),
                pairs: false,
                grouped: false,
                kind: None,
                states: Vec::new(),
                last_time: Vec::new(),
            })
            .unwrap()
        };
        let load = |b: &[u8]| RefreshTime::load_bytes(b, ab(), false, false);
        assert_eq!(
            load(&file("polars-online windows", REFRESH_VERSION_PLAIN)).err(),
            Some(
                "rp.stream.refresh_time: the state was not saved by refresh_time. Pass a state \
                 file a refresh_time run saved, or leave out load_state to start over."
                    .to_string()
            )
        );
        let newer = format!(
            "rp.stream.refresh_time: the state's version is {}, but this version of \
             rheon reads versions 1 to 3. Load the state with the version of rheon that \
             saved it, or leave out load_state to start over.",
            REFRESH_VERSION_HELD + 1
        );
        assert_eq!(
            load(&file(REFRESH_MAGIC, REFRESH_VERSION_HELD + 1)).err(),
            Some(newer)
        );
        assert_eq!(
            load(&file(REFRESH_MAGIC, REFRESH_VERSION_HELD)).err(),
            Some(
                "rp.stream.refresh_time: the state is damaged: its contents do not match its \
                 version, 2. Load an undamaged copy of the state file, or leave out load_state \
                 to start over."
                    .to_string()
            )
        );
        let old = load(&file(REFRESH_MAGIC, REFRESH_VERSION_PLAIN)).unwrap();
        let now = RefreshTime::new(ab(), false).unwrap().save_bytes().unwrap();
        let mut fresh = RefreshTime::new(ab(), false).unwrap();
        fresh.grouped = Some(false);
        assert_eq!(old.save_bytes().unwrap(), fresh.save_bytes().unwrap());
        assert!(crate::envelope::head(&now).is_some());
        // The enveloped state of a newer version, and of another kind.
        let mut v: rmpv::Value = rmpv::decode::read_value(&mut &now[..]).unwrap();
        if let rmpv::Value::Map(m) = &mut v {
            m[2].1 = 4.into();
        }
        let mut b = Vec::new();
        rmpv::encode::write_value(&mut b, &v).unwrap();
        let err = load(&crate::reseal(&b)).unwrap_err();
        assert!(err.contains("the state's version is 4, but"), "{err}");
        if let rmpv::Value::Map(m) = &mut v {
            m[1].1 = "bank".into();
            m[2].1 = 3.into();
        }
        let mut b = Vec::new();
        rmpv::encode::write_value(&mut b, &v).unwrap();
        let err = load(&crate::reseal(&b)).unwrap_err();
        assert!(
            err.starts_with("rp.stream.refresh_time: the state is a model bank's state, not"),
            "{err}"
        );
        // Damage the checksum would see, and the checksum cut.
        let mut damaged = now.clone();
        damaged[30] ^= 1;
        assert!(
            load(&damaged)
                .unwrap_err()
                .contains("is damaged (its bytes do not match")
        );
        let mut cut = rmpv::decode::read_value(&mut &now[..]).unwrap();
        if let rmpv::Value::Map(m) = &mut cut {
            m.pop();
        }
        let mut b = Vec::new();
        rmpv::encode::write_value(&mut b, &cut).unwrap();
        assert!(
            load(&b)
                .unwrap_err()
                .contains("checksum it ends with is missing or cut")
        );
    }

    /// STATE-3: malformed `skipped_step_back` tables in a refresh_time
    /// state file are refused cleanly; review 584, P4b-8: a state loads
    /// under either `on_step_back`, its counts kept.
    #[test]
    fn damaged_step_back_state_is_refused_and_either_policy_loads() {
        let df = df!(
            "g" => ["g1", "g1", "g1", "g1"],
            "s" => ["a", "b", "a", "b"],
            "t" => [1.0, 2.0, 1.5, 3.0],
            "v" => [10.0, 20.0, 99.0, 30.0],
        )
        .unwrap();
        let cols = RefreshCols {
            series: "s",
            clock: "t",
            value: "v",
            group: Some("g"),
            keep: &[],
        };
        let mut rt = RefreshTime::new(ab(), false)
            .unwrap()
            .with_skip_step_back(true);
        let _ = rt.feed(&df, &cols).unwrap();
        assert_eq!(rt.total_skipped_step_back(), 1);
        let bytes = rt.save_bytes().unwrap();

        // Either policy loads, the counts kept.
        let r =
            RefreshTime::load_bytes_with_options(&bytes, ab(), false, true, false, false).unwrap();
        assert_eq!(r.total_skipped_step_back(), 1);
        let plain = RefreshTime::new(ab(), false).unwrap();
        let mut plain = plain;
        let _ = plain.feed(&df.slice(0, 2), &cols).unwrap();
        let saved = plain.save_bytes().unwrap();
        assert!(
            RefreshTime::load_bytes_with_options(&saved, ab(), false, true, false, true).is_ok()
        );

        let reseal = |mut f: RefreshFile, grouped: bool, skip: bool| -> String {
            f.checksum = Some(crate::checksum::Trailer::Patched);
            let mut raw = rmp_serde::to_vec_named(&f).unwrap();
            crate::checksum::seal(&mut raw);
            RefreshTime::load_bytes_with_options(&raw, ab(), false, grouped, false, skip)
                .err()
                .unwrap_or_default()
        };

        // 1) Zero count.
        let mut f: RefreshFile = rmp_serde::from_slice(&bytes).unwrap();
        f.skipped_step_back = vec![(GroupKey(Some("g1".into())), 0)];
        assert!(reseal(f, true, true).contains("the state is damaged"));

        // 2) Duplicate group key.
        let mut f: RefreshFile = rmp_serde::from_slice(&bytes).unwrap();
        f.skipped_step_back = vec![
            (GroupKey(Some("g1".into())), 1),
            (GroupKey(Some("g1".into())), 2),
        ];
        assert!(reseal(f, true, true).contains("the state is damaged"));

        // 3) Counts saved under "skip" load under "error" and are kept.
        let mut f: RefreshFile = rmp_serde::from_slice(&bytes).unwrap();
        f.skip_step_back = false;
        assert_eq!(reseal(f, true, false), "");

        // 4) Non-null group key in ungrouped state.
        let ungrouped = df!(
            "s" => ["a", "b", "a"],
            "t" => [1.0, 2.0, 1.5],
            "v" => [10.0, 20.0, 99.0],
        )
        .unwrap();
        let ucols = RefreshCols {
            series: "s",
            clock: "t",
            value: "v",
            group: None,
            keep: &[],
        };
        let mut rtu = RefreshTime::new(ab(), false)
            .unwrap()
            .with_skip_step_back(true);
        let _ = rtu.feed(&ungrouped, &ucols).unwrap();
        let mut f: RefreshFile = rmp_serde::from_slice(&rtu.save_bytes().unwrap()).unwrap();
        f.skipped_step_back = vec![(GroupKey(Some("g1".into())), 1)];
        assert!(reseal(f, false, true).contains("the state is damaged"));
    }
}
