//! An N-way merge of streams by their clock (docs/PLAN.md task 541).
//!
//! `rp.stream.merge` interleaves N inputs, each in clock order, into one
//! stream in clock order, every row kept, each tagged with the input it came
//! from. It is what a user with quotes, trades and news, each a stream of its
//! own, needs before one bank reads them all: Polars' `merge_sorted` takes
//! two frames at a time, so N streams need N - 1 chained merges, and a sort
//! of their concatenation holds every row at once.
//!
//! # The order
//!
//! A row's place is its key `(restarts, clock, input)`: the number of times
//! its input started again under `restart_after_step_back` (0 without one),
//! its clock, and its input's position in the call. Rows of one input keep
//! their own order, so a tie on the whole key is broken by it. That is
//! exactly the order of `pl.concat(inputs).sort([clock, input, row],
//! maintain_order=True)` and of `merge_sorted` chained from the first input
//! (whose left frame wins a tie).
//!
//! # Memory: one chunk per input
//!
//! Each input is in clock order, so its first unmerged row (its head) is the
//! least of its rows still to come, and the least head is the least row of
//! every input still to come: it can be emitted. The merge keeps a heap of
//! the heads, pops the least, and moves that input's head on. When an
//! input's chunk is used up the merge stops and asks for that input's next
//! chunk ([`Merge::pull`] returns its index), since its next row may be the
//! least. So it holds one chunk of each input, and, while a run that saves
//! its state reads on through a tie at the last clock, the rows of that tie
//! (held, and saved with the state): an input with a long run of one stamp
//! is held whole there. The output is a function of the rows alone, never of
//! where the chunks fall: chunk invariance by construction.
//!
//! # Disorder
//!
//! The heap's argument needs each input in clock order across all its rows:
//! an input that steps back puts a later row of its own ahead of rows of the
//! other inputs the merge has already emitted. So each input's clock is read
//! as a bank reads a group's: a step back is refused, naming the input and
//! its row, or, under `restart_after_step_back`, one larger than it starts
//! the input again -- its `restarts` count goes up, and its later rows sort
//! after every row of the earlier count, as a new day's rows after the last
//! day's. And the merged rows are read as a bank grouped by `group` will read
//! them (one group without `group`): a step back in a group's merged rows is
//! refused by the bank's rule too. Within one run of sorted inputs it never
//! fires; it catches a resumed run whose inputs were cut at different
//! clocks. A count of restarts is an ordinal of one input's own history,
//! compared across inputs: it is the day only where every input has rows on
//! every day. An input with no rows on a day restarts once where the others
//! restart twice, its later rows sort with the others' rows of the day
//! before, and no group's merged clock steps back, so nothing is refused
//! (`merge/tests.rs` pins it).
//!
//! # Resuming
//!
//! The state is each input's last row taken (its clock and restarts), the
//! merged rows' last clock in each group, and the rows held at a tie: a run
//! that saves its state at the end of its inputs cannot know whether the
//! next part of an earlier input brings rows at the last clock, which would
//! come first, so it holds the rows at that last clock and the next run
//! emits them in their place. Under a slice nothing is held: the state is
//! the state after the rows returned, and each input resumes after its rows
//! the slice returned.
//!
//! # Carrying a value forward (PLAN 556)
//!
//! With `carry`, each column named is filled forward over the merged rows,
//! as Polars' `forward_fill` fills it: a row where it is null takes its
//! last non-null value in the merged rows before it, within the row's `group`
//! group. Beside it a column `<c>_age` gives the age of that value on the
//! clock: the row's clock less the clock of the row the value came from, by
//! Polars' own subtraction of the clock's dtype (`age.rs`); 0 on a row with
//! a value of its own, and null with the value where the group has had none
//! yet. A value is carried only to rows at or after its own clock in the
//! same day: a row of an input that started again (its `restarts` count
//! moved on) or of a group whose merged rows started again finds nothing
//! carried, since a clock that started again is not comparable with the
//! one before. It is read off each pull's rows in their order, and the
//! state keeps, per group and column, the one last value with its clock and
//! restarts: so the output is chunk-invariant, and a resumed run carries
//! what the run before it left. One value a column a group, whatever the
//! stream's length.

#[cfg(test)]
mod carry_tests;
#[cfg(test)]
mod close_tests;
mod closes;
#[cfg(test)]
mod monotone_tests;
mod state;
#[cfg(test)]
mod tests;

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, VecDeque};

use polars::prelude::*;
use rheon_core::FixedState;

use crate::bank::CLOCK_ORDER_HOW_TO;
use crate::figures::{Round, three_figures};
use crate::refresh::Cell;

pub use closes::MergeClose;

pub(crate) const WHO: &str = "rp.stream.merge";

/// `restart_after_step_back` as an exact integer (nanoseconds on a temporal
/// clock, or ticks on an integer clock) or a float.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Restart {
    Int(i128),
    Float(f64),
}

/// The call's settings. A run that resumes a state is held to its clock,
/// group, carried columns and step-back policy (`restore` compares them);
/// `source` and `restart` may change between runs.
#[derive(Debug, Clone, PartialEq)]
pub struct MergeConfig {
    /// The clock column, in every input.
    pub clock: String,
    /// The column added to name each row's input.
    pub source: String,
    /// The column a bank downstream groups by: the merged rows of each of its
    /// groups are checked as that bank checks them.
    pub group: Option<String>,
    /// `restart_after_step_back` in the clock's units -- integer nanoseconds
    /// on a temporal clock -- or `None`, which refuses every step back.
    pub restart: Option<Restart>,
    /// `restart_after_step_back` as the caller wrote it, for the messages.
    pub restart_text: Option<String>,
    /// The columns filled forward, each with its age beside it (PLAN 556);
    /// empty, none.
    pub carry: Vec<String>,
    /// Whether backward steps that do not restart state are dropped as stale
    /// (`on_step_back = "skip"`) rather than refused.
    pub skip_step_back: bool,
    /// `group_close = "monotone"` (review 584, P6-10): the merged rows'
    /// `group` keys only grow, and a greater key closes every group below
    /// it, so a key such as a day holds one group's state at a time.
    pub monotone: bool,
    /// `group_close = ["idle"]` and `["flag"]` (PLAN 718): `group_idle`
    /// and `group_close_on`, `merge/closes.rs`.
    pub close: MergeClose,
}

/// How a clock column's values are ordered and stepped.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    /// An integer column, compared and stepped exactly.
    Int,
    /// A float column, its key the order-preserving bits of the value.
    Float,
    /// A temporal column in its physical integer; `unit_ns` nanoseconds a
    /// step, so a step back is measured in nanoseconds.
    Temporal { unit_ns: i64 },
}

impl Mode {
    fn of(dtype: &DataType) -> Option<Self> {
        Some(match dtype {
            DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64 => Self::Int,
            DataType::Float32 | DataType::Float64 => Self::Float,
            DataType::Datetime(u, _) | DataType::Duration(u) => Self::Temporal {
                unit_ns: match u {
                    TimeUnit::Nanoseconds => 1,
                    TimeUnit::Microseconds => 1_000,
                    TimeUnit::Milliseconds => 1_000_000,
                },
            },
            DataType::Date => Self::Temporal {
                unit_ns: 86_400 * 1_000_000_000,
            },
            _ => return None,
        })
    }
}

/// A float's key: its bits, with the magnitude's flipped below zero, so the
/// keys' integer order is the values' order. `-0.0` is `0.0` first, as the
/// two compare equal in a sort.
pub(crate) fn float_key(x: f64) -> i64 {
    let x = if x == 0.0 { 0.0 } else { x };
    let b = x.to_bits() as i64;
    b ^ ((((b >> 63) as u64) >> 1) as i64)
}

/// The value [`float_key`] keyed.
pub(crate) fn float_of(k: i64) -> f64 {
    f64::from_bits((k ^ ((((k >> 63) as u64) >> 1) as i64)) as u64)
}

/// A step back, measured: whether the rule refuses it, and its size as a
/// message prints it.
struct Back {
    refused: bool,
    text: String,
}

/// One chunk of an input (or the rows a state held), with each row's key.
struct Block {
    df: DataFrame,
    keys: Vec<i64>,
    /// Each row's group, under `group`; empty without it.
    gids: Vec<u32>,
    /// The rows that start the input again, ascending.
    bumps: Vec<usize>,
    /// The input's row number of row 0, or `None` for rows a state held.
    first_row: Option<u64>,
    /// Under `group_close = ["flag"]`, each row's flag; empty where the
    /// chunk holds none.
    flags: Vec<bool>,
    /// The next row to emit, its restarts, and the next bump at or past it.
    pos: usize,
    restarts: u64,
    next_bump: usize,
}

impl Block {
    fn len(&self) -> usize {
        self.keys.len()
    }

    fn head(&self) -> (u64, i64) {
        (self.restarts, self.keys[self.pos])
    }

    fn last(&self) -> (u64, i64) {
        let more = (self.bumps.len() - self.next_bump) as u64;
        (self.restarts + more, self.keys[self.len() - 1])
    }

    /// Past the head; `false` once the block is used up.
    fn advance(&mut self) -> bool {
        self.pos += 1;
        if self.bumps.get(self.next_bump) == Some(&self.pos) {
            self.restarts += 1;
            self.next_bump += 1;
        }
        self.pos < self.len()
    }
}

/// A carried column's last non-null value in one group: its clock key and
/// its input's restarts when it was read, and where the value is in its
/// column's `store`; [`PENDING`] while a pull's row holds it, stored as the
/// pull ends.
#[derive(Debug, Clone, Copy)]
struct Carried {
    restarts: u64,
    key: i64,
    at: IdxSize,
}

/// A value a pull's row holds, not yet in the store.
const PENDING: IdxSize = IdxSize::MAX;

/// A column `carry` fills forward.
struct CarryCol {
    name: String,
    dtype: DataType,
    /// Each group's last value, by group id.
    slots: Vec<Option<Carried>>,
    /// The values, in the column's dtype: each pull appends the values its
    /// groups end on, so a pull costs one gather and one append whatever
    /// the groups it touches, and the store is gathered down to the values
    /// in use once it holds twice the groups.
    store: Series,
}

impl CarryCol {
    /// The store gathered down to the values in use, once it holds more
    /// than twice the groups (and 1,024): so its size is bounded by the
    /// groups, and its upkeep is O(1) a value appended.
    fn compact(&mut self) -> PolarsResult<()> {
        if self.store.len() <= 2 * self.slots.len() + 1024 {
            return Ok(());
        }
        let mut idx = Vec::new();
        for c in self.slots.iter_mut().flatten() {
            idx.push(c.at);
            c.at = (idx.len() - 1) as IdxSize;
        }
        self.store = self.store.take(&IdxCa::from_vec(PlSmallStr::EMPTY, idx))?;
        self.store = self.store.rechunk();
        Ok(())
    }
}

/// One input stream.
struct Input {
    name: String,
    schema: Schema,
    queue: VecDeque<Block>,
    ended: bool,
    /// The last row read, for the order check of the next: key, restarts.
    read: Option<(i64, u64)>,
    /// The last row taken -- emitted, or held at the end -- which the state
    /// saves: key, restarts.
    taken: Option<(i64, u64)>,
    /// Rows of this run's input read so far, for the messages' row numbers.
    rows_read: u64,
}

impl Input {
    fn head(&self) -> Option<(u64, i64)> {
        self.queue.front().map(Block::head)
    }
}

/// A run of output rows from one block, as a pull collects them.
struct Part {
    input: usize,
    df: DataFrame,
    start: usize,
    end: usize,
}

/// The merge: fed chunks of each input, it gives the merged rows in order.
pub struct Merge {
    cfg: MergeConfig,
    mode: Mode,
    clock_dtype: DataType,
    inputs: Vec<Input>,
    out_schema: Schema,
    /// Group ids under `group`, by the key's text; the null key apart.
    gid_of: HashMap<String, u32, FixedState>,
    null_gid: Option<u32>,
    /// Each group's key, by id: the text, or `None` for the null key.
    group_keys: Vec<Option<String>>,
    /// The merged rows' last clock key in each group (one group without
    /// `group`).
    group_last: Vec<Option<i64>>,
    /// The heads of the inputs whose queue holds a row: (restarts, key,
    /// input), least first.
    heap: BinaryHeap<Reverse<(u64, i64, usize)>>,
    /// Set once every input ended and a run that saves its state holds the
    /// rows at the last clock: the state then holds every row still queued.
    held_end: bool,
    /// The greatest (restarts, key) read, of every input.
    max_read: Option<(u64, i64)>,
    /// The inputs' names, by index, for the `source` column.
    names: StringChunked,
    /// The columns filled forward (PLAN 556), in `carry`'s order.
    carry: Vec<CarryCol>,
    /// The columns the merge adds: `source` and each carried column's age.
    added: Vec<PlSmallStr>,
    /// A pull's scratch, by group id: the row of the pull's output (or of
    /// the values carried into it, past its rows) a group's carried value
    /// is read from; `IdxSize::MAX` for none.
    pos: Vec<IdxSize>,
    /// Persisted stale-row drop counts per group id under `on_step_back = "skip"`.
    skipped_step_back: Vec<u64>,
    /// Transient run counters drained by [`Self::take_notices`].
    skipped_step_back_run: u64,
    /// Per group id, whether it skipped a row this run, and how many did:
    /// a flag a group, not a list searched a skip (review 584, P4b-15).
    skipped_run: Vec<bool>,
    skipped_groups_run: u64,
    /// What the groups may hold in all and hold (review 584, P6-10). Not
    /// state.
    total: crate::totals::Totals,
    /// Under `group_close = "monotone"`: the greatest key of the merged
    /// rows so far, which the state keeps, and its group's id; the stale
    /// rows of the groups the close has closed, which the state keeps so
    /// its count stays a total; whether a pull has passed the greatest key
    /// and closes the groups below it as it ends; whether the key column is
    /// an integer one, which orders its keys as numbers.
    high_water: Option<String>,
    high_water_gid: Option<u32>,
    skipped_closed: u64,
    close_pending: bool,
    integer_keys: bool,
    /// Under `group_close = ["idle"]` or `["flag"]` (`merge/closes.rs`).
    closing: Option<Box<closes::Closing>>,
}

/// The id of a group the monotone close has closed, which rows still
/// queued may hold: each is below the greatest key, so it is refused as it
/// goes out ([`Merge::monotone_refusal`]).
const CLOSED: u32 = u32::MAX;

/// Two keys of a group column in the order `group_close = "monotone"` reads
/// them, as the bank orders its own: as numbers for an integer column and
/// as text (bytes) otherwise.
fn key_order(a: &str, b: &str, integer: bool) -> Ordering {
    if integer && let (Ok(x), Ok(y)) = (a.parse::<i128>(), b.parse::<i128>()) {
        return x.cmp(&y);
    }
    a.as_bytes().cmp(b.as_bytes())
}

/// `v` without the entries of the groups `remap` closes, in their order.
fn keep_vec<T>(v: &mut Vec<T>, remap: &[u32]) {
    let mut gid = 0;
    v.retain(|_| {
        gid += 1;
        remap[gid - 1] != CLOSED
    });
}

/// The text of row `row`'s key in `group`, as the merge keys its groups;
/// `None` for a null.
fn key_at(df: &DataFrame, group: Option<&str>, row: usize) -> Option<String> {
    let col = df.column(group?).ok()?.as_materialized_series();
    let text = crate::arrow::key_text(&col.slice(row as i64, 1)).ok()?;
    text.str().ok()?.get(0).map(str::to_owned)
}

/// A column a dtype refusal names, in Polars' words.
fn dtype_text(dtype: &DataType) -> String {
    crate::arrow::dtype_name(dtype)
}

impl Merge {
    /// A merge of inputs named `names`, of the columns `schemas` declare.
    ///
    /// # Errors
    ///
    /// No input or a name twice; an input without the clock or `group` column
    /// (`ColumnNotFound`); a clock that is neither numeric nor temporal, the
    /// inputs' clocks of different dtypes, or a column of one name with two
    /// dtypes (each a wrong type); `source` already an input's column.
    pub fn new(names: Vec<String>, schemas: Vec<Schema>, cfg: MergeConfig) -> PolarsResult<Self> {
        if names.is_empty() {
            polars_bail!(ComputeError:
                "{WHO}: no input is given. Pass the frames to merge, such as \
                 rp.stream.merge(quotes, trades, clock=\"ts\")."
            );
        }
        if names.len() != schemas.len() {
            polars_bail!(ComputeError:
                "{WHO}: {} names for {} inputs. Name each input once.",
                names.len(), schemas.len()
            );
        }
        let mut seen = std::collections::HashSet::new();
        if let Some(dup) = names.iter().find(|n| !seen.insert(n.as_str())) {
            polars_bail!(ComputeError:
                "{WHO}: the input name {dup:?} is given twice, and each input's rows carry its \
                 name in the {:?} column. Name each input once.",
                cfg.source
            );
        }
        if let Some(r) = cfg.restart {
            let bad = match r {
                Restart::Int(n) => n < 0,
                Restart::Float(x) => x.is_nan() || x < 0.0,
            };
            if bad {
                let shown = cfg.restart_text.clone().unwrap_or_else(|| match r {
                    Restart::Int(n) => n.to_string(),
                    Restart::Float(x) => x.to_string(),
                });
                polars_bail!(ComputeError:
                    "{WHO}: restart_after_step_back must be 0 or more, but it is {shown}. Set it \
                     to the smallest step back that starts an input again, or leave it out to \
                     refuse every step back."
                );
            }
        }
        for (name, schema) in names.iter().zip(&schemas) {
            for (role, col) in [("clock", Some(&cfg.clock)), ("group", cfg.group.as_ref())] {
                if let Some(col) = col
                    && schema.get(col).is_none()
                {
                    let have: Vec<&str> = schema.iter_names().map(|n| n.as_str()).collect();
                    return Err(PolarsError::ColumnNotFound(
                        format!(
                            "{WHO}: input {name:?} has no {role} column {col:?}, only {have:?}. \
                             Give every input the {role} column, renamed if need be."
                        )
                        .into(),
                    ));
                }
            }
            if schema.get(&cfg.source).is_some() {
                polars_bail!(Duplicate:
                    "{WHO}: input {name:?} already has a column named {:?}, the column the merge \
                     adds to name each row's input. Pass another source=, or rename that column.",
                    cfg.source
                );
            }
        }
        let clock_dtype = schemas[0].get(&cfg.clock).expect("checked above").clone();
        let Some(mode) = Mode::of(&clock_dtype) else {
            return Err(crate::wrong_type(format!(
                "{WHO}: clock column {:?} of input {:?} is {}, which is no clock: a clock is an \
                 integer, a float, a Datetime, a Date or a Duration. Cast it, such as with \
                 pl.col({:?}).cast(pl.Float64) or pl.col({:?}).str.to_datetime().",
                cfg.clock,
                names[0],
                dtype_text(&clock_dtype),
                cfg.clock,
                cfg.clock
            )));
        };
        for (name, schema) in names.iter().zip(&schemas).skip(1) {
            let d = schema.get(&cfg.clock).expect("checked above");
            if d != &clock_dtype {
                return Err(crate::wrong_type(format!(
                    "{WHO}: the clocks are not of one kind: input {:?}'s clock column {:?} is {} \
                     and input {name:?}'s is {}. Cast every input's clock to one dtype, with one \
                     unit and one time zone, so that their values compare.",
                    names[0],
                    cfg.clock,
                    dtype_text(&clock_dtype),
                    dtype_text(d)
                )));
            }
        }
        // The columns unified by name, in the order they first appear.
        let mut out_schema = Schema::default();
        let mut first_in: HashMap<String, usize> = HashMap::new();
        for (i, schema) in schemas.iter().enumerate() {
            for (col, dtype) in schema.iter() {
                match out_schema.get(col) {
                    None => {
                        out_schema.insert(col.clone(), dtype.clone());
                        first_in.insert(col.to_string(), i);
                    }
                    Some(have) if have != dtype => {
                        return Err(crate::wrong_type(format!(
                            "{WHO}: column {:?} is {} in input {:?} and {} in input {:?}, and a \
                             merged column holds one dtype. Cast it to one dtype in every input, \
                             or rename it in one.",
                            col.as_str(),
                            dtype_text(have),
                            names[first_in[col.as_str()]],
                            dtype_text(dtype),
                            names[i]
                        )));
                    }
                    Some(_) => {}
                }
            }
        }
        if cfg.monotone && cfg.group.is_none() {
            polars_bail!(ComputeError:
                "{WHO}: group_close=\"monotone\" closes each group when a greater key arrives, \
                 but no group is given. Give group, or leave out group_close."
            );
        }
        let integer_keys = cfg
            .group
            .as_ref()
            .and_then(|g| out_schema.get(g))
            .is_some_and(DataType::is_integer);
        if let Some(group) = &cfg.group {
            let dtype = out_schema.get(group).expect("checked above");
            let unreadable = matches!(
                dtype,
                DataType::Binary | DataType::List(_) | DataType::Array(..) | DataType::Struct(_)
            ) || crate::arrow::key_text(&Series::full_null(
                group.as_str().into(),
                1,
                dtype,
            ))
            .is_err();
            if unreadable {
                return Err(crate::wrong_type(format!(
                    "{WHO}: group column {group:?} is {}, which cannot be read as group keys. Give a \
                     column with one value per row, such as String or an integer; join a list's \
                     items into one, such as with \
                     pl.col({group:?}).cast(pl.List(pl.String)).list.join(\",\").",
                    dtype_text(dtype)
                )));
            }
        }
        let carry = Self::carry_cols(&cfg, &out_schema, &clock_dtype)?;
        out_schema.insert(cfg.source.as_str().into(), DataType::String);
        let mut added = vec![PlSmallStr::from(cfg.source.as_str())];
        if !carry.is_empty() {
            let age = crate::age::dtype(&clock_dtype)?;
            for c in &carry {
                let name = PlSmallStr::from(format!("{}_age", c.name));
                out_schema.insert(name.clone(), age.clone());
                added.push(name);
            }
        }
        let inputs: Vec<Input> = names
            .into_iter()
            .zip(schemas)
            .map(|(name, schema)| Input {
                name,
                schema,
                queue: VecDeque::new(),
                ended: false,
                read: None,
                taken: None,
                rows_read: 0,
            })
            .collect();
        let grouped = cfg.group.is_some();
        let names = StringChunked::from_iter_values(
            "".into(),
            inputs.iter().map(|i: &Input| i.name.as_str()),
        );
        Ok(Self {
            cfg,
            mode,
            clock_dtype,
            inputs,
            out_schema,
            gid_of: HashMap::default(),
            null_gid: None,
            group_keys: if grouped {
                Vec::new()
            } else {
                vec![Some(String::new())]
            },
            group_last: if grouped { Vec::new() } else { vec![None] },
            heap: BinaryHeap::new(),
            held_end: false,
            max_read: None,
            names,
            carry: carry
                .into_iter()
                .map(|mut c| {
                    if !grouped {
                        c.slots.push(None);
                    }
                    c
                })
                .collect(),
            added,
            pos: if grouped {
                Vec::new()
            } else {
                vec![IdxSize::MAX]
            },
            skipped_step_back: if grouped { Vec::new() } else { vec![0] },
            skipped_step_back_run: 0,
            skipped_run: if grouped { Vec::new() } else { vec![false] },
            skipped_groups_run: 0,
            total: crate::totals::Totals::new(WHO),
            high_water: None,
            high_water_gid: None,
            skipped_closed: 0,
            close_pending: false,
            integer_keys,
            closing: None,
        })
        .and_then(|mut m: Self| {
            m.check_closes()?;
            Ok(m)
        })
    }

    /// The columns `carry` names, checked against the inputs' columns.
    fn carry_cols(
        cfg: &MergeConfig,
        columns: &Schema,
        clock_dtype: &DataType,
    ) -> PolarsResult<Vec<CarryCol>> {
        let mut out: Vec<CarryCol> = Vec::with_capacity(cfg.carry.len());
        for c in &cfg.carry {
            let Some(dtype) = columns.get(c) else {
                let have: Vec<&str> = columns.iter_names().map(|n| n.as_str()).collect();
                return Err(PolarsError::ColumnNotFound(
                    format!(
                        "{WHO}: carry names column {c:?}, which no input has, only {have:?}. \
                         List only the inputs' columns in carry."
                    )
                    .into(),
                ));
            };
            let role = if *c == cfg.clock {
                Some("clock")
            } else if cfg.group.as_ref() == Some(c) {
                Some("group")
            } else {
                None
            };
            if let Some(role) = role {
                polars_bail!(ComputeError:
                    "{WHO}: carry names {c:?}, the {role} column, which every row has a value \
                     of, so there is nothing to carry. Leave it out of carry."
                );
            }
            if out.iter().any(|o| o.name == *c) {
                polars_bail!(ComputeError:
                    "{WHO}: carry names column {c:?} twice. Name each column once."
                );
            }
            let age = format!("{c}_age");
            if columns.get(&age).is_some() || age == cfg.source {
                polars_bail!(Duplicate:
                    "{WHO}: carry gives column {c:?} its age in a column named {age:?}, but \
                     {} already has that name. Rename that column, or leave {c:?} out of carry.",
                    if age == cfg.source { "the source column" } else { "an input's column" }
                );
            }
            out.push(CarryCol {
                name: c.clone(),
                dtype: dtype.clone(),
                slots: Vec::new(),
                store: Series::new_empty(c.as_str().into(), dtype),
            });
        }
        // A clock Polars cannot subtract has no age: none it takes, but said
        // here rather than on the first row.
        if !out.is_empty() {
            crate::age::dtype(clock_dtype)?;
        }
        Ok(out)
    }

    /// The merged rows' columns: every input's, unified by name in the order
    /// they first appear, then `source`.
    pub fn schema(&self) -> &Schema {
        &self.out_schema
    }

    /// How many inputs.
    pub fn len(&self) -> usize {
        self.inputs.len()
    }

    /// Whether there are no inputs (never: [`Self::new`] refuses none).
    pub fn is_empty(&self) -> bool {
        self.inputs.is_empty()
    }

    /// A step back from key `prev` to key `now`, measured and judged by
    /// `restart_after_step_back`'s rule: refused when no rule is set or the
    /// step is no larger than it, a restart past it.
    fn back(&self, prev: i64, now: i64) -> Back {
        let r = self.cfg.restart;
        let late_int = |back: i128| match r {
            None => true,
            Some(Restart::Int(limit)) => back <= limit,
            Some(Restart::Float(limit)) => matches!(
                rheon_core::cmp_int_f64(back, limit),
                Some(Ordering::Less | Ordering::Equal)
            ),
        };
        match self.mode {
            Mode::Int => {
                let back = i128::from(prev) - i128::from(now);
                Back {
                    refused: late_int(back),
                    text: back.to_string(),
                }
            }
            Mode::Temporal { unit_ns } => {
                let back = (i128::from(prev) - i128::from(now)) * i128::from(unit_ns);
                Back {
                    refused: late_int(back),
                    text: crate::span::format_duration(back),
                }
            }
            Mode::Float => {
                let back = float_of(prev) - float_of(now);
                let refused = match r {
                    None => true,
                    Some(Restart::Int(limit)) => matches!(
                        rheon_core::cmp_int_f64(limit, back),
                        Some(Ordering::Greater | Ordering::Equal)
                    ),
                    Some(Restart::Float(limit)) => back <= limit,
                };
                Back {
                    refused,
                    text: three_figures(back, Round::Down),
                }
            }
        }
    }

    /// The rule's half of a step-back message: why it was refused.
    fn why(&self) -> String {
        match &self.cfg.restart_text {
            None => "and restart_after_step_back is not set, so every step back is refused".into(),
            Some(r) => format!("no more than restart_after_step_back = {r}, so it is refused"),
        }
    }

    /// Summary notices for stale rows dropped under `on_step_back = "skip"`,
    /// drained once per call.
    pub fn take_notices(&mut self) -> Vec<String> {
        let mut said = self.total.take_notices();
        let rows = std::mem::take(&mut self.skipped_step_back_run);
        let groups = std::mem::take(&mut self.skipped_groups_run);
        if rows == 0 {
            return said;
        }
        self.skipped_run.fill(false);
        let all = self.total_skipped_step_back();
        let row_word = if rows == 1 { "row" } else { "rows" };
        let msg = if self.cfg.group.is_some() {
            let grp_word = if groups == 1 { "group" } else { "groups" };
            format!(
                "{WHO}: skipped {rows} stale {row_word} across {groups} {grp_word} under \
                 on_step_back=\"skip\" (clock stepped backward; stale rows dropped), {all} in \
                 all in the state."
            )
        } else {
            format!(
                "{WHO}: skipped {rows} stale {row_word} under on_step_back=\"skip\" (clock \
                 stepped backward; stale rows dropped), {all} in all in the state."
            )
        };
        said.push(msg);
        said
    }

    /// Total persisted stale rows dropped across all groups.
    pub fn total_skipped_step_back(&self) -> u64 {
        self.skipped_step_back
            .iter()
            .fold(self.skipped_closed, |acc, &n| acc.saturating_add(n))
    }

    /// Persisted stale-row counts by group key.
    pub fn skipped_step_back_by_group(&self) -> Vec<(Option<String>, u64)> {
        let mut out: Vec<(Option<String>, u64)> = self
            .group_keys
            .iter()
            .zip(&self.skipped_step_back)
            .filter(|&(_, &n)| n > 0)
            .map(|(k, &n)| (k.clone(), n))
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    fn record_skipped(&mut self, gid: usize) {
        self.skipped_step_back[gid] = self.skipped_step_back[gid].saturating_add(1);
        self.skipped_step_back_run = self.skipped_step_back_run.saturating_add(1);
        if !self.skipped_run[gid] {
            self.skipped_run[gid] = true;
            self.skipped_groups_run += 1;
        }
    }

    /// Parse each row's clock value of chunk `df` of input `i` into an
    /// order-preserving `i64` key, refusing null, NaN, infinite, or out-of-range
    /// clocks (a float past `1e100` in magnitude among them).
    fn raw_keys(&self, i: usize, df: &DataFrame) -> PolarsResult<Vec<i64>> {
        let col = df.column(&self.cfg.clock)?.as_materialized_series();
        let name = &self.inputs[i].name;
        let base = self.inputs[i].rows_read;
        let bad = |row: usize, what: &str| {
            polars_err!(ComputeError:
                "{WHO}: input {name:?}: clock column {:?} is {what} at row {} (counting from 0), \
                 which has no place in clock order. Drop the rows with no clock, or fill them.",
                self.cfg.clock, base + row as u64
            )
        };
        match self.mode {
            Mode::Float => {
                let c = col.cast(&DataType::Float64)?;
                c.f64()?
                    .iter()
                    .enumerate()
                    .map(|(row, v)| match v {
                        None => Err(bad(row, "null")),
                        Some(x) if x.is_nan() => Err(bad(row, "NaN")),
                        Some(x) if x.is_infinite() => Err(bad(row, "infinite")),
                        // A float clock is held within `1e100` in
                        // magnitude, as every stream holds one (task 657).
                        Some(x) if !rheon_core::usable_clock(x) => {
                            Err(bad(row, "past 1e100 in magnitude"))
                        }
                        Some(x) => Ok(float_key(x)),
                    })
                    .collect::<PolarsResult<_>>()
            }
            Mode::Int if col.dtype() == &DataType::UInt64 => col
                .u64()?
                .iter()
                .enumerate()
                .map(|(row, v)| match v {
                    None => Err(bad(row, "null")),
                    Some(x) => i64::try_from(x).map_err(|_| {
                        polars_err!(ComputeError:
                            "{WHO}: input {name:?}: clock column {:?} is {x} at row {} (counting \
                             from 0), past the largest Int64, {}, which an integer clock is held \
                             in. Cast the clock to Float64, or subtract an origin from it.",
                            self.cfg.clock, base + row as u64, i64::MAX
                        )
                    }),
                })
                .collect::<PolarsResult<_>>(),
            Mode::Int | Mode::Temporal { .. } => {
                let c = col.to_physical_repr().cast(&DataType::Int64)?;
                c.i64()?
                    .iter()
                    .enumerate()
                    .map(|(row, v)| v.ok_or_else(|| bad(row, "null")))
                    .collect::<PolarsResult<_>>()
            }
        }
    }

    /// The rows of chunk `df` of input `i`'s clock as keys, each checked
    /// against the row before it; with the rows that start the input again.
    fn keys(&self, i: usize, df: &DataFrame) -> PolarsResult<(Vec<i64>, Vec<usize>)> {
        let name = &self.inputs[i].name;
        let base = self.inputs[i].rows_read;
        let keys = self.raw_keys(i, df)?;
        let mut bumps = Vec::new();
        let mut prev = self.inputs[i].read.map(|(k, _)| k);
        for (row, &k) in keys.iter().enumerate() {
            if let Some(p) = prev
                && k < p
            {
                let back = self.back(p, k);
                if back.refused {
                    polars_bail!(ComputeError:
                        "{WHO}: input {name:?}: clock column {:?} steps back by {} at row {} \
                         (counting from 0), {}, and the merge holds one chunk of each input, so \
                         it needs each in clock order across all its rows, its groups included. \
                         Sort the input by the clock, or set restart_after_step_back below \
                         {} to start the input again at such a step back (0 starts it again at \
                         every one). See {CLOCK_ORDER_HOW_TO} for which to choose.",
                        self.cfg.clock, back.text, base + row as u64, self.why(), back.text
                    );
                }
                bumps.push(row);
            }
            prev = Some(k);
        }
        Ok((keys, bumps))
    }

    /// Each row's group id under `group`, new groups given the next ids.
    fn gids(&mut self, df: &DataFrame) -> PolarsResult<Vec<u32>> {
        let Some(group) = &self.cfg.group else {
            return Ok(Vec::new());
        };
        let text = crate::arrow::key_text(df.column(group)?.as_materialized_series())?;
        let text = text.str()?;
        let mut out = Vec::with_capacity(text.len());
        for (row, v) in text.iter().enumerate() {
            if v.map_or(self.null_gid.is_none(), |s| !self.gid_of.contains_key(s)) {
                self.admit_group(v, row)?;
            }
            let id = match v {
                Some(s) => match self.gid_of.get(s) {
                    Some(&id) => id,
                    None => {
                        let id = self.new_group(Some(s.to_owned()));
                        self.gid_of.insert(s.to_owned(), id);
                        id
                    }
                },
                None => match self.null_gid {
                    Some(id) => id,
                    None => {
                        let id = self.new_group(None);
                        self.null_gid = Some(id);
                        id
                    }
                },
            };
            out.push(id);
        }
        Ok(out)
    }

    /// The bytes a group holds, `key_len` bytes of key text included: its
    /// id's map entry, its key, its last clock, its skip count and flag,
    /// and each carried column's slot with its value, which the store keeps
    /// up to twice over between compactions. Fixed by the call.
    pub fn group_bytes(&self, key_len: usize) -> u64 {
        let carried = self.carry.len()
            * (std::mem::size_of::<Option<Carried>>() + 2 * 16 + std::mem::size_of::<IdxSize>());
        crate::totals::key_entry_bytes(key_len)
            + (std::mem::size_of::<Option<String>>()
                + key_len
                + std::mem::size_of::<Option<i64>>()
                + std::mem::size_of::<u64>()
                + 1
                + carried) as u64
    }

    /// The bytes the groups hold in all, as `max_total_bytes` counts them.
    pub fn total_bytes(&self) -> u64 {
        self.total.bytes
    }

    /// `max_total_bytes`: what the groups may hold in all, `inf` for no
    /// bound; `None`, the default, is 1 GiB, said in a notice at half of it
    /// and at it and never refused. Set, the chunk that would open a group
    /// past it is refused, naming the group. A setting of the run: a state
    /// does not carry it, and one loaded past it is refused here.
    ///
    /// # Errors
    ///
    /// A cap not above 0, or the groups already past it.
    pub fn with_max_total_bytes(mut self, cap: Option<f64>) -> Result<Self, String> {
        let bytes = self
            .group_keys
            .iter()
            .map(|k| self.group_bytes(k.as_deref().map_or(0, str::len)))
            .fold(0, u64::saturating_add);
        let groups = self.group_keys.len();
        self.total.set(cap, bytes, groups)?;
        Ok(self)
    }

    /// A new group of key `key`, at row `row` of the chunk being read,
    /// admitted against the groups' total before it is made.
    fn admit_group(&mut self, key: Option<&str>, row: usize) -> PolarsResult<()> {
        let bytes = self.group_bytes(key.map_or(0, str::len));
        let nth = self.group_keys.len() + 1;
        let name = key.map_or_else(|| "the null group".to_string(), |k| format!("group {k:?}"));
        self.total
            .admit(bytes, || {
                format!(
                    "{name} at the chunk's row {row} (counting from 0) is group {nth} of the stream"
                )
            })
            .map_err(|e| polars_err!(ComputeError: "{e}"))
    }

    fn new_group(&mut self, key: Option<String>) -> u32 {
        let id = u32::try_from(self.group_keys.len()).expect("fewer than 2^32 groups");
        self.group_keys.push(key);
        self.group_last.push(None);
        self.skipped_step_back.push(0);
        self.skipped_run.push(false);
        for c in &mut self.carry {
            c.slots.push(None);
        }
        if !self.carry.is_empty() {
            self.pos.push(IdxSize::MAX);
        }
        id
    }

    /// The next chunk of input `i`, in its order after the last.
    ///
    /// # Errors
    ///
    /// A chunk of other columns than the input's; a clock that is null, not
    /// finite, or steps back where the rule refuses it, naming the row.
    pub fn push(&mut self, i: usize, df: DataFrame) -> PolarsResult<()> {
        let input = &self.inputs[i];
        if input.ended {
            polars_bail!(ComputeError:
                "{WHO}: input {:?} was fed after its end. Give each input its chunks before its end.",
                input.name
            );
        }
        if df.schema().as_ref() != &input.schema {
            polars_bail!(SchemaMismatch:
                "{WHO}: a chunk of input {:?} has the columns {:?}, not the input's {:?}. Give \
                 each input chunks of its own columns.",
                input.name, df.schema(), input.schema
            );
        }
        if df.height() == 0 {
            return Ok(());
        }
        let orig_height = df.height();
        let (df, keys, gids, bumps) = if !self.cfg.skip_step_back {
            let (keys, bumps) = self.keys(i, &df)?;
            let gids = self.gids(&df)?;
            (df, keys, gids, bumps)
        } else {
            let raw = self.raw_keys(i, &df)?;
            let all_gids = self.gids(&df)?;
            // A stale row behind a flag of its group, in this chunk or one
            // before, is counted with the closed groups' (`group_close =
            // ["flag"]`), at any chunking: cut after the flag the group is
            // already closed, and in one chunk its flag is a row before.
            let row_flags = if self.closing.is_some() {
                self.flags(&df)?
            } else {
                Vec::new()
            };
            let mut flagged_here: Vec<usize> = Vec::new();
            // The closed groups a kept row of this chunk takes up again: a
            // stale row after it is the group's, as in one chunk.
            let mut taken_up: Vec<usize> = Vec::new();
            let mut keep = Vec::with_capacity(orig_height);
            let mut kept_keys = Vec::with_capacity(orig_height);
            let mut kept_gids = Vec::with_capacity(all_gids.len());
            let mut bumps = Vec::new();
            let mut prev = self.inputs[i].read.map(|(k, _)| k);
            let mut any_dropped = false;
            for (row, &k) in raw.iter().enumerate() {
                if let Some(p) = prev
                    && k < p
                {
                    let back = self.back(p, k);
                    if back.refused {
                        keep.push(false);
                        any_dropped = true;
                        let gid = all_gids.get(row).map_or(0, |&g| g as usize);
                        let after_flag = flagged_here.contains(&gid)
                            || (!taken_up.contains(&gid)
                                && self.closing.as_ref().is_some_and(|c| c.is_closed(gid)));
                        if after_flag {
                            self.skipped_closed = self.skipped_closed.saturating_add(1);
                            self.skipped_step_back_run =
                                self.skipped_step_back_run.saturating_add(1);
                        } else {
                            self.record_skipped(gid);
                        }
                        continue;
                    }
                    bumps.push(kept_keys.len());
                }
                // A kept row takes its group up again after a flag, and its
                // own flag closes it.
                if self.closing.is_some() {
                    let gid = all_gids.get(row).map_or(0, |&g| g as usize);
                    flagged_here.retain(|&g| g != gid);
                    if row_flags.get(row) == Some(&true) {
                        flagged_here.push(gid);
                    } else if !taken_up.contains(&gid)
                        && self.closing.as_ref().is_some_and(|c| c.is_closed(gid))
                    {
                        taken_up.push(gid);
                    }
                }
                keep.push(true);
                kept_keys.push(k);
                if !all_gids.is_empty() {
                    kept_gids.push(all_gids[row]);
                }
                prev = Some(k);
            }
            if kept_keys.is_empty() {
                self.inputs[i].rows_read += orig_height as u64;
                return Ok(());
            }
            let df = if any_dropped {
                let mask: BooleanChunked = keep.into_iter().map(Some).collect();
                df.filter(&mask)?
            } else {
                df
            };
            (df, kept_keys, kept_gids, bumps)
        };
        let flags = self.flags(&df)?;
        let input = &mut self.inputs[i];
        let restarts = input.read.map_or(0, |(_, r)| r);
        let n_bumps = bumps.len() as u64;
        if restarts.checked_add(n_bumps).is_none() {
            polars_bail!(ComputeError:
                "{WHO}: input {:?} has started again {} times and cannot count {} more starts \
                 without overflowing a 64-bit counter. Leave out load_state to begin from a fresh \
                 state.",
                input.name, restarts, n_bumps
            );
        }
        let first_bumps = usize::from(bumps.first() == Some(&0));
        let block = Block {
            first_row: Some(input.rows_read),
            flags,
            pos: 0,
            restarts: restarts + first_bumps as u64,
            next_bump: first_bumps,
            df,
            keys,
            gids,
            bumps,
        };
        let last = block.last();
        input.rows_read += orig_height as u64;
        input.read = Some((last.1, last.0));
        let was_empty = input.queue.is_empty();
        input.queue.push_back(block);
        self.max_read = self.max_read.max(Some(last));
        if was_empty {
            let (r, k) = input.head().expect("a block was pushed");
            self.heap.push(Reverse((r, k, i)));
        }
        Ok(())
    }

    /// Input `i` has no more rows in this run.
    pub fn end(&mut self, i: usize) {
        self.inputs[i].ended = true;
    }

    /// The first input whose rows are needed before any more can be merged:
    /// one not ended whose queue is empty.
    fn waiting(&self) -> Option<usize> {
        self.inputs
            .iter()
            .position(|inp| !inp.ended && inp.queue.is_empty())
    }

    /// The refusal of a step back in a group's merged rows, at row `row` of
    /// input `i` (`None` for a row a state held).
    #[cold]
    fn group_refusal(&self, i: usize, gid: usize, back: &Back, row: Option<u64>) -> PolarsError {
        let at = match row {
            Some(r) => format!(
                "input {:?}'s row {r} (counting from 0)",
                self.inputs[i].name
            ),
            None => format!("a row of input {:?} the state held", self.inputs[i].name),
        };
        let whose = match (&self.cfg.group, &self.group_keys[gid]) {
            (None, _) => "the merged rows step".to_string(),
            (Some(group), Some(k)) => format!("the merged rows of {group} = {k:?} step"),
            (Some(group), None) => format!("the merged rows of the null {group} step"),
        };
        polars_err!(ComputeError:
            "{WHO}: {whose} back by {} at {at}, {}, as a bank reading the merged rows would \
             refuse it: a run resumed on inputs cut at different clocks, or an input that did not \
             start again where the others did. Cut \
             every input at the same clock, start every input again at the same step back, or \
             set restart_after_step_back below {}. See {CLOCK_ORDER_HOW_TO} for which to \
             choose.",
            back.text, self.why(), back.text
        )
    }

    /// Merged rows: at most `limit`, stopping where an input's next chunk is
    /// needed, whose index comes back beside them. `None` beside fewer than
    /// `limit` rows means every input has ended and its rows are out -- but,
    /// with `hold`, the rows at the last clock, which a state saved then
    /// holds for the next run; beside `limit` rows, call again for more. A
    /// caller that takes a chunk's rows a pull holds one chunk of output
    /// beside one chunk of each input.
    ///
    /// # Errors
    ///
    /// A step back in a group's merged rows that the rule refuses.
    pub fn pull(
        &mut self,
        limit: Option<usize>,
        hold: bool,
    ) -> PolarsResult<(DataFrame, Option<usize>)> {
        let mut parts: Vec<Part> = Vec::new();
        // Each input's part for its front block in this pull.
        let mut open: Vec<Option<usize>> = vec![None; self.inputs.len()];
        // Each output row: its part and its row there.
        let mut picks: Vec<(u32, u32)> = Vec::new();
        // Under `carry`, each output row's group, restarts and clock key,
        // and whether its group's merged rows start again at it.
        let carrying = !self.carry.is_empty();
        let mut meta: Vec<(u32, u64, i64, bool)> = Vec::new();
        // An input with no row queued and more to come holds every other
        // back: its next row may be the least.
        let mut want = self.waiting();
        let all_ended = self.inputs.iter().all(|inp| inp.ended);
        // A run that saves its state at its inputs' end holds the rows at
        // the last clock read: the next part of an earlier input may bring
        // rows at that clock, which come first. So a row at the last clock
        // read so far waits until a later one is read, or every input ends.
        let hold_at = if hold { self.max_read } else { None };
        let budget = limit.unwrap_or(usize::MAX);
        'merge: while want.is_none() && picks.len() < budget {
            let Some(&Reverse((r, k, i))) = self.heap.peek() else {
                break;
            };
            if hold_at.is_some_and(|h| (r, k) >= h) {
                // Every row queued is at the last clock read: read on, from
                // the first input not ended (beside the chunk it holds), or
                // hold them.
                match self.inputs.iter().position(|inp| !inp.ended) {
                    Some(j) => want = Some(j),
                    None => self.held_end = true,
                }
                break;
            }
            self.heap.pop();
            // The least head of the other inputs, which stays put while input
            // `i`'s rows go out below it.
            let bound = self.heap.peek().map(|&Reverse(b)| b);
            // Whether the next row out starts its group again: the row a
            // step back past the setting was read at, which goes out on the
            // next turn of the loop below.
            let mut fresh = false;
            // Input `i`'s rows, block by block, while its head stays the least.
            loop {
                let input = &mut self.inputs[i];
                let block = input.queue.front_mut().expect("a head on the heap");
                let p = match open[i] {
                    Some(p) => p,
                    None => {
                        parts.push(Part {
                            input: i,
                            df: block.df.clone(),
                            start: block.pos,
                            end: block.pos,
                        });
                        open[i] = Some(parts.len() - 1);
                        parts.len() - 1
                    }
                };
                let start = parts[p].start;
                let mut last_out = (0, 0);
                let mut emitted_any = false;
                // A step back in a group's merged rows, for the rule to judge.
                let mut stepped: Option<(usize, i64, i64)> = None;
                // Whether the rows stopped inside the block, its head no
                // longer the least.
                let mut stopped = false;
                // Under `group_close = "monotone"`, a row whose key is below
                // the greatest so far, or null, with its key's text.
                let mut below: Option<Option<String>> = None;
                // Under `group_close = ["idle"]`, a row behind the newest
                // merged clock.
                let mut behind = false;
                loop {
                    let row = block.pos;
                    let key = block.keys[row];
                    // The merged rows' keys only grow: the first row of a
                    // greater key raises the mark, and the groups below it
                    // close as the pull ends; a lesser key is refused.
                    if self.cfg.monotone && Some(block.gids[row]) != self.high_water_gid {
                        let g = block.gids[row];
                        let text = if g == CLOSED {
                            key_at(&block.df, self.cfg.group.as_deref(), row)
                        } else {
                            self.group_keys[g as usize].clone()
                        };
                        let ord = match (&text, &self.high_water) {
                            (None, _) => Ordering::Less,
                            (Some(_), None) => Ordering::Greater,
                            (Some(k), Some(h)) => key_order(k, h, self.integer_keys),
                        };
                        if ord == Ordering::Less {
                            below = Some(text);
                            break;
                        }
                        self.close_pending |= ord == Ordering::Greater && self.high_water.is_some();
                        self.high_water = text;
                        self.high_water_gid = Some(g);
                    }
                    let gid = block.gids.get(row).map_or(0, |&g| g as usize);
                    // Under `group_close`, the groups idle at this row close
                    // first (`merge/closes.rs`).
                    let mut reopened = false;
                    if let Some(c) = self.closing.as_deref_mut() {
                        if c.behind(key) {
                            behind = true;
                            break;
                        }
                        c.before_row(key, self.mode, &mut self.group_last);
                    }
                    let last = &mut self.group_last[gid];
                    if let Some(l) = *last
                        && key < l
                    {
                        stepped = Some((gid, l, key));
                        break;
                    }
                    *last = Some(key);
                    if let Some(c) = self.closing.as_deref_mut() {
                        reopened = c.took(gid, key);
                        if block.flags.get(row) == Some(&true) {
                            c.flagged(gid, &mut self.group_last);
                        }
                    }
                    last_out = (key, block.restarts);
                    emitted_any = true;
                    picks.push((p as u32, (row - start) as u32));
                    if carrying {
                        meta.push((gid as u32, block.restarts, key, fresh || reopened));
                    }
                    fresh = false;
                    if !block.advance() {
                        break;
                    }
                    let head = block.head();
                    if picks.len() >= budget
                        || hold_at.is_some_and(|h| head >= h)
                        || bound.is_some_and(|b| (head.0, head.1, i) > b)
                    {
                        stopped = true;
                        break;
                    }
                }
                let mut used_up = !stopped && stepped.is_none();
                parts[p].end = block.pos;
                let row_number = block.first_row.map(|f| f + block.pos as u64);
                if block.first_row.is_some() && emitted_any {
                    input.taken = Some(last_out);
                }
                if let Some(text) = below {
                    return Err(self.monotone_refusal(i, text.as_deref(), row_number));
                }
                if behind {
                    return Err(self.behind_refusal(i, row_number));
                }
                if let Some((gid, l, key)) = stepped {
                    let back = self.back(l, key);
                    if back.refused {
                        if !self.cfg.skip_step_back {
                            return Err(self.group_refusal(i, gid, &back, row_number));
                        }
                        self.record_skipped(gid);
                        let more = self.inputs[i]
                            .queue
                            .front_mut()
                            .expect("block present")
                            .advance();
                        parts[p].end = self.inputs[i].queue.front().expect("block present").pos;
                        if more {
                            let head = self.inputs[i].queue.front().expect("block present").head();
                            if picks.len() >= budget
                                || hold_at.is_some_and(|h| head >= h)
                                || bound.is_some_and(|b| (head.0, head.1, i) > b)
                            {
                                self.heap.push(Reverse((head.0, head.1, i)));
                                if picks.len() >= budget {
                                    break 'merge;
                                }
                                break;
                            }
                            continue;
                        }
                        used_up = true;
                    } else {
                        // A step back past the setting: the group starts again,
                        // as a bank's would; the row goes out on the next turn.
                        self.group_last[gid] = Some(key);
                        fresh = true;
                        continue;
                    }
                }
                let input = &mut self.inputs[i];
                if used_up {
                    input.queue.pop_front();
                    open[i] = None;
                }
                let Some(head) = input.head() else {
                    // Used up: its next chunk is needed, unless it ended.
                    if !input.ended {
                        want = Some(i);
                        break 'merge;
                    }
                    break;
                };
                if stopped
                    || picks.len() >= budget
                    || hold_at.is_some_and(|h| head >= h)
                    || bound.is_some_and(|b| (head.0, head.1, i) > b)
                {
                    self.heap.push(Reverse((head.0, head.1, i)));
                    if picks.len() >= budget {
                        break 'merge;
                    }
                    break;
                }
            }
        }
        // Every input ended and every row out but the ones held: not a pull
        // that stopped at its limit with rows still to go.
        if want.is_none() && hold && all_ended && picks.len() < budget {
            self.held_end = true;
        }
        let mut out = self.assemble(parts, &picks)?;
        if carrying && out.height() > 0 {
            self.carry_forward(&mut out, &meta)?;
        }
        if std::mem::take(&mut self.close_pending) {
            self.close_below_high_water();
        }
        self.settle_closes();
        Ok((out, want))
    }

    /// The refusal of a row whose `group` key is below the greatest of the
    /// merged rows before it, or null, under `group_close = "monotone"`: at
    /// row `row` of input `i` (`None` for a row a state held).
    #[cold]
    fn monotone_refusal(&self, i: usize, key: Option<&str>, row: Option<u64>) -> PolarsError {
        let group = self.cfg.group.as_deref().unwrap_or_default();
        let at = match row {
            Some(r) => format!(
                "input {:?}'s row {r} (counting from 0)",
                self.inputs[i].name
            ),
            None => format!("a row of input {:?} the state held", self.inputs[i].name),
        };
        match (key, &self.high_water) {
            (None, _) => polars_err!(ComputeError:
                "{WHO}: {at} has a null {group:?}, but group_close=\"monotone\" closes groups \
                 in the order of their keys, and a null has no place in that order. Give every \
                 row a group key."
            ),
            (Some(k), Some(h)) => polars_err!(ComputeError:
                "{WHO}: {at} has {group} = {k:?} after {group} = {h:?} in the merged rows, but \
                 group_close=\"monotone\" needs the keys in ascending order, as numbers for an \
                 integer column and as text otherwise, in every stream and across them at each \
                 clock. Sort the streams' rows by {group:?} within the clock, or leave out \
                 group_close."
            ),
            (Some(k), None) => polars_err!(ComputeError:
                "{WHO}: {at} has {group} = {k:?}, which group_close=\"monotone\" could not \
                 place. Leave out group_close."
            ),
        }
    }

    /// The monotone close: every group whose key is below the greatest key
    /// of the merged rows is dropped -- its last clock, its carried values
    /// and its bytes, its stale-row count kept in the state's total -- and
    /// the groups left take the ids from 0, the rows still queued theirs,
    /// or [`CLOSED`] where theirs closed. So the state holds the groups of
    /// keys not yet passed, one in a stream whose keys come in order.
    fn close_below_high_water(&mut self) {
        let Some(h) = self.high_water.clone() else {
            return;
        };
        let n = self.group_keys.len();
        let mut remap = vec![CLOSED; n];
        let mut kept = 0u32;
        for (gid, key) in self.group_keys.iter().enumerate() {
            let open = key
                .as_deref()
                .is_some_and(|k| key_order(k, &h, self.integer_keys) != Ordering::Less);
            if open {
                remap[gid] = kept;
                kept += 1;
            }
        }
        if kept as usize == n {
            return;
        }
        for (gid, key) in self.group_keys.iter().enumerate() {
            if remap[gid] == CLOSED {
                self.skipped_closed = self
                    .skipped_closed
                    .saturating_add(self.skipped_step_back[gid]);
                self.total
                    .release(self.group_bytes(key.as_deref().map_or(0, str::len)));
            }
        }
        keep_vec(&mut self.group_keys, &remap);
        keep_vec(&mut self.group_last, &remap);
        keep_vec(&mut self.skipped_step_back, &remap);
        keep_vec(&mut self.skipped_run, &remap);
        if !self.carry.is_empty() {
            keep_vec(&mut self.pos, &remap);
        }
        for c in &mut self.carry {
            keep_vec(&mut c.slots, &remap);
        }
        self.gid_of.clear();
        self.null_gid = None;
        for (gid, key) in self.group_keys.iter().enumerate() {
            if let Some(k) = key {
                self.gid_of.insert(k.clone(), gid as u32);
            }
        }
        for input in &mut self.inputs {
            for block in &mut input.queue {
                for g in &mut block.gids {
                    if *g != CLOSED {
                        *g = remap[*g as usize];
                    }
                }
            }
        }
        self.high_water_gid = self.high_water_gid.map(|g| remap[g as usize]);
    }

    /// The clocks of `keys` as a column of the clock's dtype, null where
    /// `None`.
    fn clock_of(&self, keys: Vec<Option<i64>>) -> PolarsResult<Series> {
        match self.mode {
            Mode::Float => crate::age::clock_of_floats(
                &self.clock_dtype,
                keys.into_iter().map(|k| k.map(float_of)).collect(),
            ),
            Mode::Int | Mode::Temporal { .. } => {
                crate::age::clock_of_physical(&self.clock_dtype, keys)
            }
        }
    }

    /// Fill each carried column of a pull's rows forward, and add its age
    /// (PLAN 556). `meta` is each row's group, restarts and clock key, and
    /// whether the group's merged rows start again at the row.
    ///
    /// Per column, one pass over the rows: a row with a value is the
    /// group's value from there on; a row without one reads the group's
    /// value, from a row of this pull or carried into it from before, while
    /// that value is of the row's day (its restarts) and no later than its
    /// clock, and otherwise finds none, and the group's value is dropped.
    /// At a row where its group starts again the value is dropped whatever
    /// its day and clock: within one run a group steps back only where its
    /// day moved on, but a resumed run's inputs, cut at different clocks,
    /// can step it back within a day (review 2026-12-05, THY-21).
    /// The values carried in are only those of the groups that read one, so
    /// a pull costs its rows and the groups it touches, not every group.
    fn carry_forward(
        &mut self,
        out: &mut DataFrame,
        meta: &[(u32, u64, i64, bool)],
    ) -> PolarsResult<()> {
        let n = out.height();
        let clock = out
            .column(&self.cfg.clock)?
            .as_materialized_series()
            .clone();
        for ci in 0..self.carry.len() {
            let name = self.carry[ci].name.clone();
            let col = out.column(&name)?.as_materialized_series().clone();
            let has = col.is_not_null();
            let mut idx: Vec<Option<IdxSize>> = Vec::with_capacity(n);
            let mut from: Vec<Option<i64>> = Vec::with_capacity(n);
            // The store's rows of the values carried into this pull.
            let mut carried_in: Vec<IdxSize> = Vec::new();
            let mut touched: Vec<u32> = Vec::new();
            let slots = &mut self.carry[ci].slots;
            let pos = &mut self.pos;
            for (j, (&(g, r, k, fresh), ok)) in meta.iter().zip(has.iter()).enumerate() {
                let ok = ok == Some(true);
                let gi = g as usize;
                if fresh {
                    slots[gi] = None;
                }
                if ok {
                    if pos[gi] == IdxSize::MAX {
                        touched.push(g);
                    }
                    pos[gi] = j as IdxSize;
                    slots[gi] = Some(Carried {
                        restarts: r,
                        key: k,
                        at: PENDING,
                    });
                    idx.push(Some(j as IdxSize));
                    from.push(Some(k));
                    continue;
                }
                match slots[gi] {
                    // Of the row's day, and no later than its clock.
                    Some(c) if c.restarts == r && c.key <= k => {
                        if pos[gi] == IdxSize::MAX {
                            touched.push(g);
                            pos[gi] = (n + carried_in.len()) as IdxSize;
                            debug_assert_ne!(c.at, PENDING, "a value between pulls is stored");
                            carried_in.push(c.at);
                        }
                        idx.push(Some(pos[gi]));
                        from.push(Some(c.key));
                    }
                    _ => {
                        slots[gi] = None;
                        idx.push(None);
                        from.push(None);
                    }
                }
            }
            let cc = &mut self.carry[ci];
            let filled = if col.null_count() == 0 {
                col.clone()
            } else {
                let mut all = col.clone();
                if !carried_in.is_empty() {
                    all.append(
                        &cc.store
                            .take(&IdxCa::from_vec(PlSmallStr::EMPTY, carried_in))?,
                    )?;
                }
                all.take(&IdxCa::from_iter_options(
                    PlSmallStr::EMPTY,
                    idx.into_iter(),
                ))?
            };
            // Each group's value read in this pull, stored for the next: one
            // gather, its text copied out of the chunk's buffers.
            let mut rows: Vec<IdxSize> = Vec::new();
            let base = cc.store.len() as IdxSize;
            for g in touched {
                let gi = g as usize;
                let p = self.pos[gi];
                self.pos[gi] = IdxSize::MAX;
                if let Some(c) = cc.slots[gi].as_mut()
                    && c.at == PENDING
                {
                    c.at = base + rows.len() as IdxSize;
                    rows.push(p);
                }
            }
            if !rows.is_empty() {
                let mut kept = DataFrame::new(
                    rows.len(),
                    vec![
                        col.take(&IdxCa::from_vec(PlSmallStr::EMPTY, rows))?
                            .into_column(),
                    ],
                )?;
                crate::windows_frame::compact_views(&mut kept)?;
                cc.store
                    .append(kept.columns()[0].as_materialized_series())?;
                cc.compact()?;
            }
            out.with_column(filled.into_column())?;
            let then = self.clock_of(from)?;
            let age = crate::age::of(&format!("{name}_age"), &clock, &then)?;
            out.with_column(age.into_column())?;
        }
        Ok(())
    }

    /// The output frame of a pull: each part's rows aligned to the output's
    /// columns, then gathered in the order the picks took them.
    fn assemble(&self, parts: Vec<Part>, picks: &[(u32, u32)]) -> PolarsResult<DataFrame> {
        if picks.is_empty() {
            return Ok(DataFrame::empty_with_schema(&self.out_schema));
        }
        let source = PlSmallStr::from(self.cfg.source.as_str());
        let mut base = Vec::with_capacity(parts.len());
        let mut stacked: Option<DataFrame> = None;
        let mut total = 0usize;
        for part in &parts {
            let len = part.end - part.start;
            base.push(total as IdxSize);
            total += len;
            let cols: Vec<Column> = self
                .out_schema
                .iter()
                .filter(|(n, _)| !self.added.contains(n))
                .map(|(n, d)| match part.df.column(n) {
                    Ok(c) => c.slice(part.start as i64, len),
                    Err(_) => Column::full_null(n.clone(), len, d),
                })
                .collect();
            let df = DataFrame::new(len, cols)?;
            match &mut stacked {
                None => stacked = Some(df),
                Some(s) => {
                    s.vstack_mut(&df)?;
                }
            }
        }
        let stacked = stacked.expect("a pick has a part");
        // In order already when the parts follow one another whole: a pull
        // that took one input's rows alone, the common case of a burst. A
        // row `skip` dropped is in its part and in no pick, so a part that
        // ends on one is not whole (review 2026-12-05, IMP-09).
        let in_order = picks.len() == total
            && picks
                .iter()
                .enumerate()
                .all(|(n, &(p, r))| base[p as usize] + r == n as IdxSize);
        // One copy of the rows, the gather's: the parts are slices of the
        // inputs' chunks, stacked without a copy.
        let mut out = if in_order {
            stacked
        } else {
            let idx = IdxCa::from_vec(
                "".into(),
                picks.iter().map(|&(p, r)| base[p as usize] + r).collect(),
            );
            stacked.take(&idx)?
        };
        // Each row's input's name, gathered from the names, one each.
        let which = IdxCa::from_vec(
            "".into(),
            picks
                .iter()
                .map(|&(p, _)| parts[p as usize].input as IdxSize)
                .collect(),
        );
        let src = self.names.take(&which)?;
        out.with_column(src.with_name(source).into_column())?;
        Ok(out)
    }
}

/// Values a state carried, as one column of `dtype`.
pub(crate) fn cells_series(cells: &[Cell], name: &str, dtype: &DataType) -> PolarsResult<Series> {
    let mut out = Series::new_empty(name.into(), dtype);
    for c in cells {
        out.append(&cell_as(c, name, dtype)?)?;
    }
    Ok(out)
}

/// A carried value as a one-row column of `dtype`: a value is held as its
/// kind (an integer as 64 bits), and cast back to the column's dtype.
pub(crate) fn cell_as(c: &Cell, name: &str, dtype: &DataType) -> PolarsResult<Series> {
    let s = c.series(name)?;
    if s.dtype() == dtype {
        return Ok(s);
    }
    let cast = s.strict_cast(dtype)?;
    // A cast to a zoned `Datetime` came back naive while Polars was built
    // without its `timezones` feature, which the workspace now enables; the
    // zone is set again all the same, the column's, on the instant kept.
    Ok(match dtype {
        DataType::Datetime(u, tz) if cast.dtype() != dtype => cast.into_datetime(*u, tz.clone()),
        _ => cast,
    })
}
