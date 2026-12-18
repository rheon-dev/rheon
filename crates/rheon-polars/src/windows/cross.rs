//! Cross-group reductions: at each stamp, a statistic over every group's
//! row at that stamp, broadcast back to each of them.
//!
//! The window core reads one stream in clock order across its groups, so
//! the rows of one stamp are a run of consecutive rows, and a stamp is
//! closed by the first row of a later one, or by the end of the input.
//! Under `closed = "right"`, the default, a row reads its own stamp's
//! cross-section, every group's row at the stamp (its own included): the
//! row is held until the stamp closes, and every row of the stamp reads the
//! same value -- Polars' `pl.col(x).mean().over(clock)` on the whole frame.
//! Under `closed = "left"` a row reads the cross-section of the stamp before
//! its own, known as the row arrives, so nothing is held.
//!
//! **Weights.** A row's weight (1 without a `weight` input) scales what it
//! contributes; a row whose value or weight is missing, or whose weight is
//! not above 0, contributes nothing and counts in no stamp: it still reads
//! its stamp's value, and a stamp of such rows alone is no stamp, so under
//! `"left"` the row after it reads the stamp before it. A cross-section of
//! fewer than two weighted rows is withheld (null): one row is no spread
//! and no cross-section to place a row in.
//!
//! **Moments** (weighted, in input order within the stamp, Welford's form):
//!
//! ```text
//! V1' = V1 + w,   V2' = V2 + w^2,   d = x - m,   m' = m + (w / V1') d
//! M2' = M2 + w d (x - m')
//! mean = m,   var = M2 / V1 * V1^2 / (V1^2 - V2)   (bias: M2 / V1),   std = sqrt(var)
//! ```
//!
//! At unit weights the correction is `n / (n - 1)`, Polars' `std(ddof=1)`.
//!
//! **Clock events.** A step back refused by the stream's clock is refused
//! here too: the stream is in clock order. A reset discards the open stamp
//! (its rows read null) and the stamp before it. A gap past `gap_cap` or a
//! session change on the stream's clock closes the open stamp as any later
//! row does, and ends the previous stamp, so the first stamp after it reads
//! null under `"left"`, as a window does not span a clock break.
//!
//! **Carried cross-sections** (`carry`): a stamp's cross-section is every
//! group's latest row, not only the rows at the stamp ([`carry`]), its
//! moments exact ([`exact`]) and its order statistics on the order tree.

use rheon_core::ClockValue;
use serde::{Deserialize, Serialize};

use super::Meta;
use crate::stream::{usable, usable_weight};
use std::collections::VecDeque;

mod carry;
mod exact;
mod nb;
mod order;

/// Which stamp a cross operator reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CrossClosed {
    /// The row's own stamp: the row waits for the stamp to close.
    Right,
    /// The stamp before the row's own: known as the row arrives.
    Left,
}

impl CrossClosed {
    pub fn name(self) -> &'static str {
        match self {
            CrossClosed::Right => "right",
            CrossClosed::Left => "left",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "right" => Some(CrossClosed::Right),
            "left" => Some(CrossClosed::Left),
            _ => None,
        }
    }
}

/// A cross operator's statistic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CrossStat {
    Mean,
    Std,
    /// The row's own value's rank within the cross-section it reads.
    Rank,
    /// The quantile at the operator's level of the cross-section.
    Quantile,
    /// The value of the stamp's reference row, the one row its predicate
    /// picks: a read, not a reduction.
    Ref,
    /// The least value of the cross-section, in the total order (`-0.0`
    /// below `+0.0`).
    Min,
    /// The greatest value of the cross-section.
    Max,
}

impl CrossStat {
    /// Whether the statistic reads the stamp's values in order: then the
    /// operator keeps them, not only their moments.
    pub fn orders(self) -> bool {
        matches!(
            self,
            CrossStat::Rank | CrossStat::Quantile | CrossStat::Min | CrossStat::Max
        )
    }
}

/// How tied values rank: Polars' `rank(method=)` but `"random"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RankMethod {
    #[default]
    Average,
    Min,
    Max,
    Dense,
    Ordinal,
}

impl RankMethod {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "average" => Some(Self::Average),
            "min" => Some(Self::Min),
            "max" => Some(Self::Max),
            "dense" => Some(Self::Dense),
            "ordinal" => Some(Self::Ordinal),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Average => "average",
            Self::Min => "min",
            Self::Max => "max",
            Self::Dense => "dense",
            Self::Ordinal => "ordinal",
        }
    }
}

/// How a quantile between two values is read: Polars' `interpolation`.
/// `Equiprobable` is the inverted distribution function, the smallest value
/// whose cumulative share reaches the level, which alone has a weighted
/// form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Interp {
    #[default]
    Nearest,
    Higher,
    Lower,
    Midpoint,
    Linear,
    Equiprobable,
}

impl Interp {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "nearest" => Some(Self::Nearest),
            "higher" => Some(Self::Higher),
            "lower" => Some(Self::Lower),
            "midpoint" => Some(Self::Midpoint),
            "linear" => Some(Self::Linear),
            "equiprobable" => Some(Self::Equiprobable),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Nearest => "nearest",
            Self::Higher => "higher",
            Self::Lower => "lower",
            Self::Midpoint => "midpoint",
            Self::Linear => "linear",
            Self::Equiprobable => "equiprobable",
        }
    }
}

/// One cross operator: its statistic, which stamp it reads, its input and
/// its weight, each an index into a row's values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrossDef {
    pub stat: CrossStat,
    pub closed: CrossClosed,
    pub input: usize,
    /// `None` weighs every row 1.
    pub weight: Option<usize>,
    /// A standard deviation's: the weighted second moment about the mean as
    /// it is, uncorrected for the weights' count (Polars' `bias`).
    pub bias: bool,
    /// The most bytes the operator's state may hold for its open stamp.
    pub cap: u64,
    /// A rank's tie rule and direction.
    #[serde(default)]
    pub rank: RankMethod,
    #[serde(default)]
    pub descending: bool,
    /// A quantile's level, in `[0, 1]`, and its interpolation.
    #[serde(default)]
    pub quantile: f64,
    #[serde(default)]
    pub interpolation: Interp,
    /// The index into a row's lists of the operator's neighbor keys: the
    /// row reads the rows of those groups alone. `None` reads every group.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub neighbors: Option<usize>,
    /// A reference read's predicate, an index into a row's values: a row
    /// where it is a number other than 0 is the reference row.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pick: Option<usize>,
    /// Whether a stamp's cross-section is every group's latest row, carried
    /// from earlier stamps, rather than the rows at the stamp alone.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub carry: bool,
    /// A carried value's age at which it leaves, in clock units (seconds on
    /// a temporal clock), and in nanoseconds where it was given as a
    /// duration: `None` keeps a value until its group's cut at `gap_cap`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_age: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_age_ns: Option<i64>,
}

/// A cross operator's `max_state_bytes` where the call sets none: 256 KB.
pub const CROSS_STATE_BYTES: u64 = rheon_core::DEFAULT_STATE_BYTES;

/// The weighted moments of one stamp's rows for one operator.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
struct Acc {
    /// Rows of weight above 0 with a value.
    n: u64,
    v1: f64,
    v2: f64,
    m: f64,
    m2: f64,
}

impl Acc {
    fn add(&mut self, x: f64, w: f64) {
        self.n += 1;
        self.v1 += w;
        self.v2 += w * w;
        let d = x - self.m;
        self.m += (w / self.v1) * d;
        self.m2 += w * d * (x - self.m);
    }

    fn value(&self, def: &CrossDef) -> f64 {
        if self.n < 2 {
            return f64::NAN;
        }
        match def.stat {
            CrossStat::Rank
            | CrossStat::Quantile
            | CrossStat::Ref
            | CrossStat::Min
            | CrossStat::Max => {
                unreachable!("read from the values")
            }
            CrossStat::Mean => self.m,
            CrossStat::Std => {
                let var = if def.bias {
                    self.m2 / self.v1
                } else {
                    let v1 = self.v1 * self.v1;
                    let den = v1 - self.v2;
                    if den > 0.0 {
                        self.m2 / self.v1 * (v1 / den)
                    } else {
                        f64::NAN
                    }
                };
                // `max` would make a withheld NaN 0, a value.
                let var = if var < 0.0 { 0.0 } else { var };
                var.sqrt()
            }
        }
    }
}

/// The cross operators of one core and where their stamps stand.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cross {
    pub(super) defs: Vec<CrossDef>,
    /// The output index of the first cross operator: the window operators'
    /// count.
    pub(super) first_out: usize,
    /// The open stamp and its first row's `seq`; `None` before the first
    /// row and after a reset.
    open: Option<(Option<ClockValue>, u64)>,
    acc: Vec<Acc>,
    /// Per operator, the last closed stamp's value, for `"left"`; NaN where
    /// there is none since the last clock break.
    prev: Vec<f64>,
    /// Whether a row has taken an operator past half of its cap: said once a
    /// run, and kept with the state so a resumed run does not say it again.
    #[serde(default)]
    warned: bool,
    /// That warning, `(op, bytes, cap)`, not yet taken by the caller.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    warning: Option<(usize, u64, u64)>,
    /// Per operator that reads values in order: every row of the open stamp,
    /// its value and weight, in input order (NaN where it has none).
    #[serde(default)]
    open_rows: Vec<Vec<(f64, f64)>>,
    /// Per rank under `"left"`: the stamp before's members as a rank reads
    /// them, each distinct value ascending with the count at or below it.
    #[serde(default)]
    prev_rows: Vec<Vec<(f64, f64)>>,
    /// Per rank under `"left"` in a grouped stream: the group of each row of
    /// the open stamp, beside `open_rows`, so the stamp before keeps its
    /// members by group. Empty where the stream has no group, and in a stamp
    /// a state saved before the groups were kept was inside. Not written
    /// where every operator's is empty.
    #[serde(default, skip_serializing_if = "all_empty")]
    open_groups: Vec<Vec<usize>>,
    /// Per rank under `"left"` in a grouped stream: the stamp before's
    /// members by group, `(group, value)` sorted by group and then value
    /// ([`order::by_group`]), from which a row takes its group's place
    /// ([`order::rank_in_place`]). Empty where the stamp before kept no
    /// groups: its rank reads the row beside every member, as without a
    /// group. Not written where every operator's is empty.
    #[serde(default, skip_serializing_if = "all_empty")]
    prev_groups: Vec<Vec<(usize, f64)>>,
    /// Per operator over neighbors: the open stamp's rows, each with its
    /// group, value, weight and (under `"right"`) neighbor keys.
    #[serde(default)]
    nb_open: Vec<Vec<nb::NbRow>>,
    /// Their bytes, as [`Cross::check_row`] counts them.
    #[serde(default)]
    nb_bytes: Vec<u64>,
    /// Per operator over neighbors under `"left"`: the stamp before's
    /// members, by group and then input order.
    #[serde(default)]
    nb_prev: Vec<Vec<nb::Member>>,
    /// Per reference read: the open stamp's reference row, its `seq` and
    /// value (NaN where it has none).
    #[serde(default)]
    refs: Vec<Option<(u64, f64)>>,
    /// Per operator over carried cross-sections, its groups' latest rows;
    /// `None` for every other. Not written where no operator carries.
    #[serde(default, skip_serializing_if = "no_carry")]
    carry: Vec<Option<Box<carry::Carry>>>,
}

fn all_empty<T>(v: &[Vec<T>]) -> bool {
    v.iter().all(Vec::is_empty)
}

/// Under `"left"`, the rank of `x` of `group` against the stamp before:
/// in its group's place where the stamp before kept its members by group
/// (`by_group` not empty), else as though added to its members.
fn left_rank(
    prev: &[(f64, f64)],
    by_group: &[(usize, f64)],
    group: Option<usize>,
    x: f64,
    def: &CrossDef,
) -> f64 {
    if by_group.is_empty() {
        order::rank_of(prev, x, def)
    } else {
        let own = group.map_or(&[][..], |g| order::own_of(by_group, g));
        order::rank_in_place(prev, own, x, def)
    }
}

fn no_carry(c: &[Option<Box<carry::Carry>>]) -> bool {
    c.iter().all(Option::is_none)
}

/// What each operator would hold with a row ([`Cross::check_cap`]).
pub(super) struct HeldBytes(Vec<u64>);

/// The held rows a cross operator writes into.
pub(super) struct Rows<'a> {
    pub first: u64,
    pub n_outputs: usize,
    pub values: &'a mut VecDeque<f64>,
    pub meta: &'a mut VecDeque<Meta>,
    /// The group a key names, as text, where the core has one.
    pub find: &'a dyn Fn(&str) -> Option<usize>,
}

impl Rows<'_> {
    fn slot(&self, seq: u64, out: usize) -> usize {
        (seq - self.first) as usize * self.n_outputs + out
    }
}

/// Whether a reference read's predicate picks a row: a number other than 0.
fn picks(p: f64) -> bool {
    usable(p) && p != 0.0
}

impl Cross {
    pub fn new(defs: Vec<CrossDef>, first_out: usize) -> Self {
        let n = defs.len();
        let carry = if defs.iter().any(|d| d.carry) {
            defs.iter()
                .map(|d| d.carry.then(|| Box::new(carry::Carry::new(d))))
                .collect()
        } else {
            Vec::new()
        };
        Self {
            carry,
            defs,
            first_out,
            open: None,
            acc: vec![Acc::default(); n],
            prev: vec![f64::NAN; n],
            warned: false,
            warning: None,
            open_rows: vec![Vec::new(); n],
            prev_rows: vec![Vec::new(); n],
            open_groups: vec![Vec::new(); n],
            prev_groups: vec![Vec::new(); n],
            nb_open: vec![Vec::new(); n],
            nb_bytes: vec![0; n],
            nb_prev: vec![Vec::new(); n],
            refs: vec![None; n],
        }
    }

    /// The bytes each operator's state would hold with the row `seq` at
    /// `now`, `n_outputs` values a held row: under `"right"`, every row of
    /// the open stamp is held, its values and its count of open windows,
    /// until the stamp closes; under `"left"` nothing is held past the row.
    /// `Err` names the first operator the row would take past its cap.
    ///
    /// Also refused: a second reference row at one stamp.
    ///
    /// A rank under `"left"` in a `grouped` stream keeps each open row's
    /// group (8 bytes) and the stamp before's members by group (16 bytes a
    /// member) beside its values.
    pub(super) fn check_row(
        &self,
        row: &super::RowIn<'_>,
        seq: u64,
        n_outputs: usize,
        stale: &std::collections::VecDeque<u64>,
        zero_weight: &std::collections::VecDeque<u64>,
        grouped: bool,
    ) -> Result<HeldBytes, super::Refusal> {
        let now = row.clock;
        let open_first = match self.open {
            Some((stamp, first)) if now.is_some() && stamp == now => Some(first),
            _ => None,
        };
        let same = open_first.is_some();
        let rows = match open_first {
            None => 1,
            Some(first) => {
                if stale.is_empty() && zero_weight.is_empty() {
                    seq - first + 1
                } else {
                    let excluded = count_excluded(stale, zero_weight, first);
                    (seq - first).saturating_sub(excluded) + 1
                }
            }
        };
        let per_row = 8 * n_outputs as u64 + std::mem::size_of::<Meta>() as u64;
        let mut held = Vec::with_capacity(self.defs.len());
        for (op, def) in self.defs.iter().enumerate() {
            if let (Some(p), true, Some((first, _))) = (def.pick, same, self.refs[op])
                && picks(row.values[p])
            {
                return Err(super::Refusal::CrossRefTwice { seq, op, first });
            }
            let mut bytes = match def.closed {
                CrossClosed::Right => rows * per_row,
                CrossClosed::Left => 0,
            };
            if let Some(c) = self.carry.get(op).and_then(Option::as_deref) {
                // Each group carried, the open stamp's rows not yet taken
                // and this row, each at most one carried group, with its
                // value in the order tree for an ordering operator; the
                // exact sums for a moment; and the rows the stamp keeps.
                let groups = c.live() as u64 + c.pending.len() as u64 + 1;
                let tree = if def.stat.orders() {
                    super::exact_order::ORD_ROW_BYTES as u64
                } else {
                    0
                };
                bytes += groups * (carry::ENTRY_BYTES + tree) + carry::Carry::fixed_bytes(def);
                if def.closed == CrossClosed::Left || def.stat == CrossStat::Rank {
                    let kept = if same { c.pending.len() as u64 } else { 0 };
                    bytes += (kept + 1) * carry::PENDING_BYTES;
                }
            } else if let Some(l) = def.neighbors {
                // Each row of the open stamp, and under "right" its keys;
                // under "left" the stamp before's members.
                let keys = match def.closed {
                    CrossClosed::Right => nb::keys_bytes(row.lists[l]),
                    CrossClosed::Left => 0,
                };
                let open = if same { self.nb_bytes[op] } else { 0 };
                bytes += open + nb::ROW_BYTES + keys;
                if def.closed == CrossClosed::Left {
                    // At a new stamp, the open one becomes the stamp before
                    // where it has a member.
                    let members = self.nb_open[op].iter().filter(|r| r.member()).count();
                    let prev = if same || members == 0 {
                        self.nb_prev[op].len()
                    } else {
                        members
                    };
                    bytes += nb::MEMBER_BYTES * prev as u64;
                }
            } else if def.stat.orders() {
                // A rank or a quantile keeps the stamp's values and weights,
                // and under `"left"` the stamp before's too (a rank's
                // distinct values, at most its members).
                bytes += 16 * rows;
                if def.closed == CrossClosed::Left && def.stat == CrossStat::Rank {
                    let members = if same {
                        0
                    } else {
                        self.open_rows[op]
                            .iter()
                            .filter(|&&(x, w)| !x.is_nan() && w > 0.0)
                            .count()
                    };
                    let (prev, by_group) = if members == 0 {
                        (self.prev_rows[op].len(), self.prev_groups_of(op).len())
                    } else {
                        (members, if grouped { members } else { 0 })
                    };
                    bytes += 16 * prev as u64;
                    if grouped {
                        bytes += 8 * rows + 16 * by_group as u64;
                    }
                }
            }
            if bytes > def.cap {
                return Err(super::Refusal::StateCap {
                    seq,
                    of: super::StateOf::Cross,
                    op,
                    bytes,
                    cap: def.cap,
                });
            }
            held.push(bytes);
        }
        Ok(HeldBytes(held))
    }

    /// After a row is taken: the first to take an operator past half of its
    /// cap raises the warning, once.
    pub(super) fn note_held(&mut self, held: &HeldBytes) {
        if self.warned {
            return;
        }
        if let Some((op, (&bytes, def))) = held
            .0
            .iter()
            .zip(&self.defs)
            .enumerate()
            .find(|(_, (b, d))| **b > d.cap / 2)
        {
            self.warned = true;
            self.warning = Some((op, bytes, def.cap));
        }
    }

    pub(super) fn take_warning(&mut self) -> Option<(usize, u64, u64)> {
        self.warning.take()
    }

    pub fn defs(&self) -> &[CrossDef] {
        &self.defs
    }

    /// Operator `j`'s stamp before by group ([`Self::prev_groups`]): empty
    /// in a state saved before the groups were kept.
    fn prev_groups_of(&self, j: usize) -> &[(usize, f64)] {
        self.prev_groups.get(j).map_or(&[], Vec::as_slice)
    }

    /// That operator `j`'s groups are its rows': one a row of the open stamp
    /// or none, and the stamp before's members by group, where kept, the
    /// members its table counts, sorted, each of a group the state has.
    fn groups_kept(&self, j: usize, n_groups: usize) -> bool {
        let (open, by) = (self.open_groups_of(j), self.prev_groups_of(j));
        if !(open.is_empty() || open.len() == self.open_rows[j].len())
            || open
                .iter()
                .chain(by.iter().map(|e| &e.0))
                .any(|&g| g >= n_groups)
            || by.iter().any(|e| e.1.is_nan())
            || !by
                .windows(2)
                .all(|p| p[0].0 < p[1].0 || (p[0].0 == p[1].0 && p[0].1 <= p[1].1))
        {
            return false;
        }
        if by.is_empty() {
            return true;
        }
        let mut values: Vec<(f64, f64)> = by.iter().map(|e| (e.1, 1.0)).collect();
        values.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("no NaN among members"));
        order::table(&values) == self.prev_rows[j]
    }

    /// Operator `j`'s open rows' groups ([`Self::open_groups`]).
    fn open_groups_of(&self, j: usize) -> &[usize] {
        self.open_groups.get(j).map_or(&[], Vec::as_slice)
    }

    /// The groups' lists one an operator, as a state saved before they were
    /// kept lacks them.
    fn shape_groups(&mut self) {
        let n = self.defs.len();
        if self.open_groups.len() != n {
            self.open_groups.resize(n, Vec::new());
        }
        if self.prev_groups.len() != n {
            self.prev_groups.resize(n, Vec::new());
        }
    }

    /// Whether any operator reads its own stamp: then each row waits once.
    pub fn waits(&self) -> bool {
        self.defs.iter().any(|d| d.closed == CrossClosed::Right)
    }

    /// The first `seq` of the open stamp, for [`super::Windows::check`]:
    /// every row from it to the last is waiting on the stamp.
    pub(super) fn waiting_from(&self) -> Option<u64> {
        if self.waits() {
            self.open.map(|(_, s)| s)
        } else {
            None
        }
    }

    pub(super) fn has_shape(&self) -> bool {
        let n = self.defs.len();
        self.acc.len() == n
            && self.prev.len() == n
            && self.open_rows.len() == n
            && self.prev_rows.len() == n
            && (self.open_groups.is_empty() || self.open_groups.len() == n)
            && (self.prev_groups.is_empty() || self.prev_groups.len() == n)
            && self.nb_open.len() == n
            && self.nb_bytes.len() == n
            && self.nb_prev.len() == n
            && self.refs.len() == n
            && (self.carry.is_empty() || self.carry.len() == n)
            && self.defs.iter().enumerate().all(|(j, d)| {
                let carried = self.carry.get(j).is_some_and(Option::is_some);
                let ordered = d.stat.orders() && d.neighbors.is_none() && !d.carry;
                let left_rank =
                    ordered && d.closed == CrossClosed::Left && d.stat == CrossStat::Rank;
                (ordered || (self.open_rows[j].is_empty() && self.prev_rows[j].is_empty()))
                    && (left_rank
                        || (self.open_groups_of(j).is_empty() && self.prev_groups_of(j).is_empty()))
                    && (d.neighbors.is_some()
                        || (self.nb_open[j].is_empty() && self.nb_prev[j].is_empty()))
                    && (d.pick.is_some() == (d.stat == CrossStat::Ref))
                    && (d.stat == CrossStat::Ref || self.refs[j].is_none())
                    && carried == d.carry
                    && (!d.carry
                        || (d.neighbors.is_none()
                            && d.stat != CrossStat::Ref
                            && (!d.stat.orders() || d.weight.is_none())
                            && d.rank != RankMethod::Ordinal))
                    && d.max_age
                        .is_none_or(|a| d.carry && a.is_finite() && a > 0.0)
                    && (d.max_age_ns.is_none()
                        || d.max_age_ns.is_some_and(|ns| ns > 0) && d.max_age.is_some())
            })
    }

    /// That each ordering operator keeps a value and a weight for every row
    /// of the open stamp, `[first, next_seq)` excluding skipped stale rows
    /// and zero-weight rows under `like=spec`,
    /// and its stamp before as a table of distinct values ascending, each
    /// counting more rows than the last.
    ///
    /// Under `"left"` alone a stamp's rows go out as they come, and a stale
    /// row's mark goes out with its row: below `held_first` the marks are
    /// gone, so there a stamp keeps from none of its rows to all of them
    /// (review 2026-12-05, IMP-10, where a state saved so was refused). From
    /// `held_first` on the count is exact.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_rows(
        &self,
        next_seq: u64,
        held_first: u64,
        stale: &std::collections::VecDeque<u64>,
        zero_weight: &std::collections::VecDeque<u64>,
        gap_cap: f64,
        n_groups: usize,
    ) -> Result<(), String> {
        // A stale row (skipped) and a zero-weight row under `like=spec`
        // (resolved at once) are in no stamp.
        let is_excluded = |s: u64| {
            (!stale.is_empty() && stale.binary_search(&s).is_ok())
                || (!zero_weight.is_empty() && zero_weight.binary_search(&s).is_ok())
        };
        let first = self.open.map_or(next_seq, |(_, f)| f);
        // The rows from `seen` on are known; the `unsure` before them are
        // out, each a row of the stamp or a stale one.
        let seen = first.max(held_first).min(next_seq);
        let unsure = seen.saturating_sub(first) as usize;
        let tail: Vec<u64> = (seen..next_seq).filter(|&s| !is_excluded(s)).collect();
        for (j, def) in self.defs.iter().enumerate() {
            if let Some(c) = self.carry.get(j).and_then(Option::as_deref) {
                c.check(def, gap_cap, self.open, next_seq, n_groups, seen, &tail)
                    .map_err(|e| format!("its cross-group operator {j}: {e}"))?;
                continue;
            }
            let kept = if def.neighbors.is_some() {
                Some(self.nb_open[j].len())
            } else if def.stat.orders() {
                Some(self.open_rows[j].len())
            } else {
                None
            };
            if let Some(kept) = kept
                && (kept < tail.len() || kept - tail.len() > unsure)
            {
                let open = if unsure == 0 {
                    tail.len().to_string()
                } else {
                    format!("{} to {}", tail.len(), tail.len() + unsure)
                };
                return Err(format!(
                    "its cross-group operator {j} keeps {kept} rows of a stamp of {open}"
                ));
            }
            let t = &self.prev_rows[j];
            let nb = &self.nb_open[j];
            let lead = nb.len().saturating_sub(tail.len());
            let in_order = t.windows(2).all(|p| p[0].0 < p[1].0 && p[0].1 < p[1].1)
                && t.first().is_none_or(|f| f.1 >= 1.0)
                && nb[lead..].iter().zip(&tail).all(|(r, &s)| r.seq == s)
                && nb[..lead].iter().all(|r| r.seq >= first && r.seq < seen)
                && nb[..lead].windows(2).all(|p| p[0].seq < p[1].seq)
                && self.refs[j].is_none_or(|(s, _)| s >= first && s < next_seq && !is_excluded(s))
                && self.nb_prev[j]
                    .windows(2)
                    .all(|p| (p[0].0, p[0].1) < (p[1].0, p[1].1))
                && self.groups_kept(j, n_groups);
            if !in_order {
                return Err(format!(
                    "its cross-group operator {j}'s rows are not the stamps' rows in order"
                ));
            }
        }
        Ok(())
    }

    /// A row at `now`, before its slots are pushed: close the open stamp
    /// where `now` is a later one, or discard it on a reset; a clock break
    /// ends the stamp before.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn before_row(
        &mut self,
        now: Option<ClockValue>,
        reset: bool,
        broke: bool,
        rows: &mut Rows<'_>,
        seq: u64,
        stale: &std::collections::VecDeque<u64>,
        zero_weight: &std::collections::VecDeque<u64>,
        gap_cap: f64,
    ) {
        if reset {
            // The stamp before the restart is discarded and the restart row
            // opens its own: a return here left the row in no open stamp,
            // so it read null, shifted its stamp's ranks by one, held every
            // later row until the input ended, and saved a state its load
            // refused.
            self.end(rows, seq, false, stale, zero_weight);
            self.forget_prev();
            self.open = Some((now, seq));
            return;
        }
        let new_stamp = match self.open {
            Some((stamp, _)) => now.is_none() || stamp != now,
            None => true,
        };
        if new_stamp {
            self.end(rows, seq, true, stale, zero_weight);
            if broke {
                self.forget_prev();
            }
            self.open = Some((now, seq));
            // The carried values that have left by the new stamp.
            if let Some(t) = now {
                for (c, def) in self.carry.iter_mut().zip(&self.defs) {
                    if let Some(c) = c.as_deref_mut() {
                        c.ensure(def);
                        c.expire(def, gap_cap, t);
                        c.forget_left();
                    }
                }
            }
        }
    }

    /// The row `seq`, its slots pushed and its meta counting the wait: the
    /// `"left"` operators read the stamp before, and the row joins its own.
    /// In a `grouped` stream a `"left"` rank keeps the row's group, so the
    /// stamp's members are kept by group once it closes.
    pub(super) fn row(
        &mut self,
        row: &super::RowIn<'_>,
        seq: u64,
        rows: &mut Rows<'_>,
        grouped: bool,
    ) {
        self.shape_groups();
        let values = row.values;
        for (j, def) in self.defs.iter().enumerate() {
            let slot = rows.slot(seq, self.first_out + j);
            let x = values[def.input];
            let w = def.weight.map_or(1.0, |i| values[i]);
            let (x, w) = (
                if usable(x) { x } else { f64::NAN },
                if usable_weight(w) && w > 0.0 { w } else { 0.0 },
            );
            if let Some(c) = self.carry.get_mut(j).and_then(Option::as_deref_mut) {
                c.ensure(def);
                let pending = carry::Pending {
                    seq,
                    group: row.group,
                    x,
                    w,
                };
                match def.closed {
                    // The stamp before's values, the row's own joining them
                    // only once its stamp closes.
                    CrossClosed::Left => {
                        rows.values[slot] = if def.stat == CrossStat::Rank {
                            c.rank_in_place(def, x, row.group)
                        } else {
                            c.left_value(def)
                        };
                        c.pending.push(pending);
                    }
                    // The row takes its group's place now; the stamp's
                    // value is read as it closes.
                    CrossClosed::Right => {
                        if let Some(t) = row.clock {
                            c.put(seq, row.group, t, x, w);
                        }
                        if def.stat == CrossStat::Rank {
                            c.pending.push(pending);
                        }
                    }
                }
                continue;
            }
            if let Some(p) = def.pick {
                if def.closed == CrossClosed::Left {
                    rows.values[slot] = self.prev[j];
                }
                if picks(values[p]) {
                    self.refs[j] = Some((seq, x));
                }
                continue;
            }
            if let Some(l) = def.neighbors {
                let keys = nb::dedup(row.lists[l]);
                if def.closed == CrossClosed::Left {
                    let groups = nb::resolve(&keys, rows.find);
                    rows.values[slot] =
                        nb::value(&nb::gather(&self.nb_prev[j], &groups), x, None, def);
                }
                let r = nb::NbRow {
                    seq,
                    group: row.group,
                    x,
                    w,
                    keys: if def.closed == CrossClosed::Right {
                        keys
                    } else {
                        Vec::new()
                    },
                };
                self.nb_bytes[j] += nb::ROW_BYTES + nb::owned_keys_bytes(&r.keys);
                self.nb_open[j].push(r);
                continue;
            }
            if def.closed == CrossClosed::Left {
                rows.values[slot] = match def.stat {
                    CrossStat::Rank => left_rank(
                        &self.prev_rows[j],
                        &self.prev_groups[j],
                        Some(row.group),
                        x,
                        def,
                    ),
                    _ => self.prev[j],
                };
                // The row's group, where every row of the stamp has its own
                // (not in a stamp a state saved before they were kept was
                // inside).
                if grouped
                    && def.stat == CrossStat::Rank
                    && self.open_groups[j].len() == self.open_rows[j].len()
                {
                    self.open_groups[j].push(row.group);
                }
            }
            if def.stat.orders() {
                self.open_rows[j].push((x, w));
            } else if !x.is_nan() && w > 0.0 {
                self.acc[j].add(x, w);
            }
        }
    }

    /// A clock break or a reset: no stamp before the next.
    fn forget_prev(&mut self) {
        self.prev.fill(f64::NAN);
        for p in &mut self.prev_rows {
            p.clear();
        }
        for p in &mut self.prev_groups {
            p.clear();
        }
        for p in &mut self.nb_prev {
            p.clear();
        }
        for c in self.carry.iter_mut().flatten() {
            c.clear();
        }
    }

    /// Read-only query of every cross-group operator for a zero-weight row:
    /// reads the open or previous stamp at the row's clock without closing,
    /// opening, or mutating any stamp, accumulator, buffer, or warning.
    ///
    /// The row is read as it arrives and waits for no stamp to close: under
    /// `closed="right"` at the open stamp it reads the positive-weight rows
    /// of that stamp already in, so its value depends on where it sits in
    /// the stamp (the stamp's rows so far, `ties="prefix"`'s reading), where
    /// the stamp's own rows read the whole stamp, as Polars' `rolling_*_by`
    /// reads a stamp. Reading the closed stamp would hold the row until the
    /// stamp closes, as a positive row waits.
    #[inline(never)]
    ///
    /// A carried cross-section is read at the row's clock: the values
    /// carried, with the open stamp's rows so far under `"right"` (as the
    /// stamp's rows already in) and under `"left"` at a later stamp than
    /// the open one, each that has left by the row's clock dropped.
    ///
    /// A `"left"` rank reads the row in its group's place, `group` (`None`
    /// for a group the stream has not met, which holds no place), as a row
    /// of weight above 0 does.
    pub(super) fn query_zero_weight(
        &self,
        row: &super::ZeroRowIn<'_>,
        group: Option<usize>,
        broke: bool,
        find: &dyn Fn(&str) -> Option<usize>,
        out_slice: &mut [f64],
        gap_cap: f64,
    ) {
        let open_stamp = self.open.and_then(|o| o.0);
        for (j, def) in self.defs.iter().enumerate() {
            let Some(c) = self.carry.get(j).and_then(Option::as_deref) else {
                continue;
            };
            out_slice[self.first_out + j] = match row.clock {
                Some(now) if !broke => {
                    let x = row.values[def.input];
                    let x = if usable(x) { x } else { f64::NAN };
                    let at_open = open_stamp.is_some_and(|o| !super::is_after(now, o));
                    let with_pending = def.closed == CrossClosed::Left && !at_open;
                    c.peek(def, gap_cap, now, open_stamp, with_pending, x, group)
                }
                _ => f64::NAN,
            };
        }
        let carried = |j: usize| self.carry.get(j).is_some_and(Option::is_some);
        let Some((Some(open_t), _)) = self.open else {
            for j in (0..self.defs.len()).filter(|&j| !carried(j)) {
                out_slice[self.first_out + j] = f64::NAN;
            }
            return;
        };
        if broke {
            for j in (0..self.defs.len()).filter(|&j| !carried(j)) {
                out_slice[self.first_out + j] = f64::NAN;
            }
            return;
        }
        let after_open = row.clock.is_some_and(|now| super::is_after(now, open_t));
        for (j, def) in self.defs.iter().enumerate() {
            if carried(j) {
                continue;
            }
            let x = row.values[def.input];
            let x = if usable(x) { x } else { f64::NAN };
            let val = match (def.closed, after_open) {
                // At a strictly later stamp with no positive-weight rows,
                // closed="right" sees an empty stamp.
                (CrossClosed::Right, true) => f64::NAN,
                // At the open stamp (or stepped back behind it), closed="right"
                // reads the positive-weight rows currently in the open stamp.
                (CrossClosed::Right, false) => {
                    if def.pick.is_some() {
                        self.refs[j].map_or(f64::NAN, |r| r.1)
                    } else if let Some(l) = def.neighbors {
                        let keys = nb::dedup(row.lists[l]);
                        let groups = nb::resolve(&keys, find);
                        let members = nb::members_of(&self.nb_open[j]);
                        nb::value(&nb::gather(&members, &groups), x, None, def)
                    } else if def.stat.orders() {
                        let members = order::members(&self.open_rows[j]);
                        match def.stat {
                            CrossStat::Rank => order::rank_of(&order::table(&members), x, def),
                            _ => order::stat_of(&members, def),
                        }
                    } else {
                        self.acc[j].value(def)
                    }
                }
                // At a strictly later stamp, closed="left" reads the open stamp
                // if it had at least one weighted member, else falls back to prev.
                (CrossClosed::Left, true) => {
                    if def.pick.is_some() {
                        let open_v = self.refs[j].map_or(f64::NAN, |r| r.1);
                        if !open_v.is_nan() {
                            open_v
                        } else {
                            self.prev[j]
                        }
                    } else if let Some(l) = def.neighbors {
                        let keys = nb::dedup(row.lists[l]);
                        let groups = nb::resolve(&keys, find);
                        let open_m = nb::members_of(&self.nb_open[j]);
                        let members = if !open_m.is_empty() {
                            open_m.as_slice()
                        } else {
                            self.nb_prev[j].as_slice()
                        };
                        nb::value(&nb::gather(members, &groups), x, None, def)
                    } else if def.stat.orders() {
                        let open_m = order::members(&self.open_rows[j]);
                        match def.stat {
                            CrossStat::Rank => {
                                if !open_m.is_empty() {
                                    // The open stamp as the stamp before, by
                                    // group where every row kept its own.
                                    let groups = self.open_groups_of(j);
                                    let mut by = Vec::new();
                                    if groups.len() == self.open_rows[j].len() {
                                        order::by_group_into(&self.open_rows[j], groups, &mut by);
                                    }
                                    left_rank(&order::table(&open_m), &by, group, x, def)
                                } else {
                                    left_rank(
                                        &self.prev_rows[j],
                                        self.prev_groups_of(j),
                                        group,
                                        x,
                                        def,
                                    )
                                }
                            }
                            _ => {
                                if !open_m.is_empty() {
                                    order::stat_of(&open_m, def)
                                } else {
                                    self.prev[j]
                                }
                            }
                        }
                    } else if self.acc[j].n > 0 {
                        self.acc[j].value(def)
                    } else {
                        self.prev[j]
                    }
                }
                // At the open stamp (or stepped back behind it), closed="left"
                // reads the stamp before.
                (CrossClosed::Left, false) => {
                    if def.pick.is_some() {
                        self.prev[j]
                    } else if let Some(l) = def.neighbors {
                        let keys = nb::dedup(row.lists[l]);
                        let groups = nb::resolve(&keys, find);
                        nb::value(&nb::gather(&self.nb_prev[j], &groups), x, None, def)
                    } else if def.stat == CrossStat::Rank {
                        left_rank(&self.prev_rows[j], self.prev_groups_of(j), group, x, def)
                    } else {
                        self.prev[j]
                    }
                }
            };
            out_slice[self.first_out + j] = val;
        }
    }

    /// The end of the input: the open stamp closes.
    pub(super) fn finish(
        &mut self,
        rows: &mut Rows<'_>,
        next_seq: u64,
        stale: &std::collections::VecDeque<u64>,
        zero_weight: &std::collections::VecDeque<u64>,
    ) {
        self.end(rows, next_seq, true, stale, zero_weight);
    }

    /// End the open stamp, whose rows are `[first, until)` excluding skipped
    /// stale and zero-weight rows: with `close`, its values go to its rows
    /// under `"right"` and become the stamp before under `"left"` (where it
    /// had a weighted row); without, its rows read null. Either way its rows
    /// stop waiting.
    fn end(
        &mut self,
        rows: &mut Rows<'_>,
        until: u64,
        close: bool,
        stale: &std::collections::VecDeque<u64>,
        zero_weight: &std::collections::VecDeque<u64>,
    ) {
        let Some((stamp, first)) = self.open.take() else {
            return;
        };
        self.shape_groups();
        let no_excluded = stale.is_empty() && zero_weight.is_empty();
        let waits = self.waits();
        for (j, def) in self.defs.iter().enumerate() {
            let out = self.first_out + j;
            if let Some(c) = self.carry.get_mut(j).and_then(Option::as_deref_mut) {
                c.ensure(def);
                c.forget_left();
                if def.closed == CrossClosed::Left {
                    if close {
                        c.take_pending(stamp);
                    } else {
                        c.pending.clear();
                    }
                    continue;
                }
                let kept = std::mem::take(&mut c.pending);
                let value = if close && def.stat != CrossStat::Rank {
                    c.read(def, f64::NAN, false)
                } else {
                    f64::NAN
                };
                let stamp_rows: Vec<u64> = if no_excluded {
                    (first..until).collect()
                } else {
                    (first..until)
                        .filter(|&s| !seq_excluded(stale, zero_weight, s))
                        .collect()
                };
                for (k, seq) in stamp_rows.into_iter().enumerate() {
                    let v = match kept.get(k) {
                        Some(p) if close && def.stat == CrossStat::Rank => {
                            c.read(def, p.x, c.holds(p.group, p.seq))
                        }
                        _ => value,
                    };
                    let at = rows.slot(seq, out);
                    rows.values[at] = v;
                }
                continue;
            }
            if def.pick.is_some() {
                let read = self.refs[j].take().map_or(f64::NAN, |r| r.1);
                if def.closed == CrossClosed::Right {
                    let v = if close { read } else { f64::NAN };
                    if no_excluded {
                        for seq in first..until {
                            let at = rows.slot(seq, out);
                            rows.values[at] = v;
                        }
                    } else {
                        for seq in (first..until).filter(|&s| !seq_excluded(stale, zero_weight, s))
                        {
                            let at = rows.slot(seq, out);
                            rows.values[at] = v;
                        }
                    }
                } else if close && !read.is_nan() {
                    self.prev[j] = read;
                }
                continue;
            }
            if def.neighbors.is_some() {
                let stamp = std::mem::take(&mut self.nb_open[j]);
                self.nb_bytes[j] = 0;
                let members = nb::members_of(&stamp);
                if def.closed == CrossClosed::Right {
                    let read = if close {
                        nb::read(&stamp, &members, def, rows.find)
                    } else {
                        vec![f64::NAN; stamp.len()]
                    };
                    if no_excluded {
                        for (k, seq) in (first..until).enumerate() {
                            let at = rows.slot(seq, out);
                            rows.values[at] = read[k];
                        }
                    } else {
                        for (k, seq) in (first..until)
                            .filter(|&s| !seq_excluded(stale, zero_weight, s))
                            .enumerate()
                        {
                            let at = rows.slot(seq, out);
                            rows.values[at] = read[k];
                        }
                    }
                } else if close && !members.is_empty() {
                    self.nb_prev[j] = members;
                }
                continue;
            }
            if def.stat.orders() {
                let stamp = std::mem::take(&mut self.open_rows[j]);
                let mut groups = std::mem::take(&mut self.open_groups[j]);
                let members = order::members(&stamp);
                if def.closed == CrossClosed::Right {
                    let read = order::read(&stamp, &members, def);
                    if no_excluded {
                        for (k, seq) in (first..until).enumerate() {
                            let r = (seq - rows.first) as usize;
                            rows.values[r * rows.n_outputs + self.first_out + j] =
                                if close { read[k] } else { f64::NAN };
                        }
                    } else {
                        for (k, seq) in (first..until)
                            .filter(|&s| !seq_excluded(stale, zero_weight, s))
                            .enumerate()
                        {
                            let r = (seq - rows.first) as usize;
                            rows.values[r * rows.n_outputs + self.first_out + j] =
                                if close { read[k] } else { f64::NAN };
                        }
                    }
                } else if close && !members.is_empty() {
                    if def.stat == CrossStat::Rank {
                        self.prev_rows[j] = order::table(&members);
                        // By group where every row kept its own: else the
                        // stamp's rank reads a row beside its members.
                        let by = &mut self.prev_groups[j];
                        by.clear();
                        if groups.len() == stamp.len() {
                            order::by_group_into(&stamp, &groups, by);
                        }
                    } else {
                        self.prev[j] = order::stat_of(&members, def);
                    }
                }
                // Its allocation kept for the next stamp's groups.
                groups.clear();
                self.open_groups[j] = groups;
                continue;
            }
            let acc = self.acc[j];
            let v = if close { acc.value(def) } else { f64::NAN };
            if def.closed == CrossClosed::Right {
                if no_excluded {
                    for seq in first..until {
                        let r = (seq - rows.first) as usize;
                        rows.values[r * rows.n_outputs + self.first_out + j] = v;
                    }
                } else {
                    for seq in (first..until).filter(|&s| !seq_excluded(stale, zero_weight, s)) {
                        let r = (seq - rows.first) as usize;
                        rows.values[r * rows.n_outputs + self.first_out + j] = v;
                    }
                }
            } else if close && acc.n > 0 {
                self.prev[j] = v;
            }
        }
        if waits {
            if no_excluded {
                for seq in first..until {
                    rows.meta[(seq - rows.first) as usize].open -= 1;
                }
            } else {
                for seq in (first..until).filter(|&s| !seq_excluded(stale, zero_weight, s)) {
                    rows.meta[(seq - rows.first) as usize].open -= 1;
                }
            }
        }
        self.acc.fill(Acc::default());
    }
}

#[cold]
#[inline(never)]
fn count_excluded(
    stale: &std::collections::VecDeque<u64>,
    zero_weight: &std::collections::VecDeque<u64>,
    first: u64,
) -> u64 {
    let from = |d: &std::collections::VecDeque<u64>| -> u64 {
        if d.is_empty() {
            0
        } else {
            (d.len() - d.partition_point(|&s| s < first)) as u64
        }
    };
    from(stale) + from(zero_weight)
}

#[cold]
#[inline(never)]
fn seq_excluded(
    stale: &std::collections::VecDeque<u64>,
    zero_weight: &std::collections::VecDeque<u64>,
    seq: u64,
) -> bool {
    (!stale.is_empty() && stale.binary_search(&seq).is_ok())
        || (!zero_weight.is_empty() && zero_weight.binary_search(&seq).is_ok())
}

#[cfg(test)]
mod carry_tests;

#[cfg(test)]
mod tests {
    use super::super::Windows;
    use super::*;
    use rheon_core::ClockCfg;

    fn def(stat: CrossStat, bias: bool) -> CrossDef {
        CrossDef {
            stat,
            closed: CrossClosed::Right,
            input: 0,
            weight: Some(1),
            bias,
            cap: CROSS_STATE_BYTES,
            rank: RankMethod::Average,
            descending: false,
            quantile: 0.5,
            interpolation: Interp::Nearest,
            neighbors: None,
            pick: None,
            carry: false,
            max_age: None,
            max_age_ns: None,
        }
    }

    /// The weighted moments against the definition written out, on unequal
    /// weights: the mean `sum w x / sum w`, and the variance about it times
    /// `V1^2 / (V1^2 - V2)`, or not under `bias`.
    #[test]
    fn the_moments_are_the_weighted_definition() {
        let xs = [1.5, -2.0, 3.25, 0.5, 7.0];
        let ws = [0.5, 2.0, 1.0, 3.0, 0.25];
        let mut acc = Acc::default();
        for (x, w) in xs.iter().zip(&ws) {
            acc.add(*x, *w);
        }
        let v1: f64 = ws.iter().sum();
        let v2: f64 = ws.iter().map(|w| w * w).sum();
        let mean = xs.iter().zip(&ws).map(|(x, w)| x * w).sum::<f64>() / v1;
        let m2: f64 = xs
            .iter()
            .zip(&ws)
            .map(|(x, w)| w * (x - mean) * (x - mean))
            .sum();
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-14 * b.abs().max(1.0);
        assert!(close(acc.value(&def(CrossStat::Mean, false)), mean));
        let unbiased = (m2 / v1 * v1 * v1 / (v1 * v1 - v2)).sqrt();
        assert!(close(acc.value(&def(CrossStat::Std, false)), unbiased));
        assert!(close(
            acc.value(&def(CrossStat::Std, true)),
            (m2 / v1).sqrt()
        ));
    }

    /// Fewer than two weighted rows is no cross-section; two is one.
    #[test]
    fn one_weighted_row_is_withheld_and_two_are_not() {
        let mut acc = Acc::default();
        acc.add(3.0, 1.0);
        assert!(acc.value(&def(CrossStat::Mean, false)).is_nan());
        assert!(acc.value(&def(CrossStat::Std, false)).is_nan());
        acc.add(5.0, 1.0);
        assert_eq!(acc.value(&def(CrossStat::Mean, false)), 4.0);
        assert_eq!(acc.value(&def(CrossStat::Std, false)), 2f64.sqrt());
    }

    /// The core with two cross operators and nothing else, fed stamps of
    /// several groups in a shuffled order: every row's value is its stamp's
    /// (or the stamp before's) moments written out, the core's own check
    /// holds after every row and after a state round trip, and the rows
    /// leave in input order once their stamp closes.
    #[test]
    fn the_core_reads_each_stamp_and_checks_after_every_row() {
        let defs = vec![
            CrossDef {
                stat: CrossStat::Mean,
                closed: CrossClosed::Right,
                input: 0,
                weight: None,
                bias: false,
                cap: CROSS_STATE_BYTES,
                rank: RankMethod::Average,
                descending: false,
                quantile: 0.5,
                interpolation: Interp::Nearest,
                neighbors: None,
                pick: None,
                carry: false,
                max_age: None,
                max_age_ns: None,
            },
            CrossDef {
                stat: CrossStat::Std,
                closed: CrossClosed::Left,
                input: 0,
                weight: Some(1),
                bias: true,
                cap: CROSS_STATE_BYTES,
                rank: RankMethod::Average,
                descending: false,
                quantile: 0.5,
                interpolation: Interp::Nearest,
                neighbors: None,
                pick: None,
                carry: false,
                max_age: None,
                max_age_ns: None,
            },
            CrossDef {
                stat: CrossStat::Rank,
                closed: CrossClosed::Right,
                input: 0,
                weight: None,
                bias: false,
                cap: CROSS_STATE_BYTES,
                rank: RankMethod::Ordinal,
                descending: true,
                quantile: 0.5,
                interpolation: Interp::Nearest,
                neighbors: None,
                pick: None,
                carry: false,
                max_age: None,
                max_age_ns: None,
            },
            CrossDef {
                stat: CrossStat::Quantile,
                closed: CrossClosed::Left,
                input: 0,
                weight: Some(1),
                bias: false,
                cap: CROSS_STATE_BYTES,
                rank: RankMethod::Average,
                descending: false,
                quantile: 0.3,
                interpolation: Interp::Equiprobable,
                neighbors: None,
                pick: None,
                carry: false,
                max_age: None,
                max_age_ns: None,
            },
        ];
        let cfg = ClockCfg {
            gap_cap: 1e9,
            ..ClockCfg::default()
        };
        let mut core = Windows::with_cross(Vec::new(), Vec::new(), defs, cfg).unwrap();
        core.set_grouped(true);
        let mut s = 7u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut rows: Vec<(f64, f64, f64)> = Vec::new();
        let mut out: Vec<Vec<f64>> = vec![Vec::new(); 4];
        for t in 0..40 {
            for g in 0..(1 + (t % 5)) {
                let (x, w) = (next() * 10.0, if next() < 0.2 { 0.0 } else { next() + 0.5 });
                let gi = core.group(Some(&format!("g{g}")));
                core.push(&super::super::RowIn {
                    group: gi,
                    clock: Some(ClockValue::F64(f64::from(t))),
                    session: None,
                    values: &[x, w],
                    accept: true,
                    lists: &[],
                })
                .unwrap();
                rows.push((f64::from(t), x, w));
                core.check().unwrap();
                let bytes = rmp_serde::to_vec_named(&core).unwrap();
                let back: Windows = rmp_serde::from_slice(&bytes).unwrap();
                back.check().unwrap();
                assert_eq!(rmp_serde::to_vec_named(&back).unwrap(), bytes);
                let e = core.drain();
                for (o, col) in e.values.iter().enumerate() {
                    out[o].extend(col);
                }
            }
        }
        let e = core.finish();
        for (o, col) in e.values.iter().enumerate() {
            out[o].extend(col);
        }
        assert_eq!(out[0].len(), rows.len());
        let stamp = |t: f64| -> Vec<(f64, f64)> {
            rows.iter()
                .filter(|r| r.0 == t)
                .map(|r| (r.1, r.2))
                .collect()
        };
        let mean = |v: &[(f64, f64)]| {
            if v.len() < 2 {
                return f64::NAN;
            }
            v.iter().map(|p| p.0).sum::<f64>() / v.len() as f64
        };
        let wstd = |v: &[(f64, f64)]| {
            let v: Vec<_> = v.iter().filter(|p| p.1 > 0.0).collect();
            if v.len() < 2 {
                return f64::NAN;
            }
            let v1: f64 = v.iter().map(|p| p.1).sum();
            let m = v.iter().map(|p| p.0 * p.1).sum::<f64>() / v1;
            (v.iter().map(|p| p.1 * (p.0 - m) * (p.0 - m)).sum::<f64>() / v1).sqrt()
        };
        // The values are continuous, so no two tie: a descending ordinal
        // rank counts the larger values.
        let rank = |x: f64, v: &[(f64, f64)]| {
            if v.len() < 2 {
                return f64::NAN;
            }
            1.0 + v.iter().filter(|p| p.0 > x).count() as f64
        };
        let wq = |v: &[(f64, f64)]| {
            let mut v: Vec<_> = v.iter().copied().filter(|p| p.1 > 0.0).collect();
            if v.len() < 2 {
                return f64::NAN;
            }
            v.sort_by(|a, b| a.0.total_cmp(&b.0));
            let total: f64 = v.iter().map(|p| p.1).sum();
            let mut cum = 0.0;
            for p in &v {
                cum += p.1;
                if cum / total >= 0.3 {
                    return p.0;
                }
            }
            v[v.len() - 1].0
        };
        let same = |a: f64, b: f64| {
            (a.is_nan() && b.is_nan()) || (a - b).abs() <= 1e-12 * b.abs().max(1.0)
        };
        let mut prev_weighted: Option<f64> = None;
        let mut last_t = f64::NAN;
        let mut before = None;
        for (i, r) in rows.iter().enumerate() {
            if r.0 != last_t {
                before = prev_weighted;
                if stamp(r.0).iter().any(|p| p.1 > 0.0) {
                    prev_weighted = Some(r.0);
                }
                last_t = r.0;
            }
            assert!(same(out[0][i], mean(&stamp(r.0))), "row {i}");
            let want = before.map_or(f64::NAN, |t| wstd(&stamp(t)));
            assert!(
                same(out[1][i], want),
                "row {i}: {} against {want}",
                out[1][i]
            );
            assert_eq!(
                out[2][i].to_bits(),
                rank(r.1, &stamp(r.0)).to_bits(),
                "row {i}"
            );
            let want = before.map_or(f64::NAN, |t| wq(&stamp(t)));
            assert_eq!(out[3][i].to_bits(), want.to_bits(), "row {i}");
        }
    }

    /// A reference read and a mean over neighbors, under both closed
    /// forms: the core checks after every row, round-trips its state to the
    /// byte, and reads the definitions.
    #[test]
    fn the_relations_read_their_rows_and_check_after_every_row() {
        let base = CrossDef {
            weight: None,
            ..def(CrossStat::Mean, false)
        };
        let defs = vec![
            CrossDef {
                stat: CrossStat::Ref,
                pick: Some(1),
                ..base.clone()
            },
            CrossDef {
                stat: CrossStat::Ref,
                pick: Some(1),
                closed: CrossClosed::Left,
                ..base.clone()
            },
            CrossDef {
                neighbors: Some(0),
                ..base.clone()
            },
            CrossDef {
                neighbors: Some(0),
                closed: CrossClosed::Left,
                ..base
            },
        ];
        let cfg = ClockCfg {
            gap_cap: 1e9,
            ..ClockCfg::default()
        };
        let mut core = Windows::with_cross(Vec::new(), Vec::new(), defs, cfg).unwrap();
        core.set_grouped(true);
        let key = |g: usize| format!("g{g}");
        // Group g reads groups g + 1 and g + 2, of five.
        let lists: Vec<Vec<Option<String>>> = (0..5)
            .map(|g| vec![Some(key((g + 1) % 5)), Some(key((g + 2) % 5))])
            .collect();
        let mut rows: Vec<(u32, usize, f64)> = Vec::new();
        let mut out: Vec<Vec<f64>> = vec![Vec::new(); 4];
        for t in 0..30u32 {
            for g in (0..5).filter(|g| !(t as usize + g).is_multiple_of(4)) {
                let x = f64::from(t * 7 % 11) + g as f64;
                let gi = core.group(Some(&key(g)));
                let list = [Some(lists[g].as_slice())];
                core.push(&super::super::RowIn {
                    group: gi,
                    clock: Some(ClockValue::F64(f64::from(t))),
                    session: None,
                    values: &[x, if g == 0 { 1.0 } else { 0.0 }],
                    accept: true,
                    lists: &list,
                })
                .unwrap();
                rows.push((t, g, x));
                core.check().unwrap();
                let bytes = rmp_serde::to_vec_named(&core).unwrap();
                let back: Windows = rmp_serde::from_slice(&bytes).unwrap();
                back.check().unwrap();
                assert_eq!(rmp_serde::to_vec_named(&back).unwrap(), bytes);
                for (o, col) in core.drain().values.iter().enumerate() {
                    out[o].extend(col);
                }
            }
        }
        for (o, col) in core.finish().values.iter().enumerate() {
            out[o].extend(col);
        }
        let at = |t: u32, g: usize| rows.iter().find(|r| r.0 == t && r.1 == g).map(|r| r.2);
        let mean = |t: u32, g: usize| {
            let v: Vec<f64> = [(g + 1) % 5, (g + 2) % 5]
                .iter()
                .filter_map(|&h| at(t, h))
                .collect();
            if v.len() < 2 {
                f64::NAN
            } else {
                v.iter().sum::<f64>() / 2.0
            }
        };
        let same = |a: f64, b: f64| (a.is_nan() && b.is_nan()) || (a - b).abs() <= 1e-12;
        let mut leader_before = f64::NAN;
        let mut stamp_before: Option<u32> = None;
        let mut last_t = u32::MAX;
        for (i, &(t, g, _)) in rows.iter().enumerate() {
            if t != last_t {
                if last_t != u32::MAX {
                    stamp_before = Some(last_t);
                    if let Some(v) = at(last_t, 0) {
                        leader_before = v;
                    }
                }
                last_t = t;
            }
            assert!(
                same(out[0][i], at(t, 0).unwrap_or(f64::NAN)),
                "row {i}: {} at {t}",
                out[0][i]
            );
            assert!(same(out[1][i], leader_before), "row {i}");
            assert!(same(out[2][i], mean(t, g)), "row {i}");
            let want = stamp_before.map_or(f64::NAN, |b| mean(b, g));
            assert!(
                same(out[3][i], want),
                "row {i}: {} against {want}",
                out[3][i]
            );
        }
    }

    /// P1b-4: the unbiased deviation is withheld (NaN), not 0, where
    /// `V1^2 - V2` is not above 0, and read on the other side of it.
    #[test]
    fn a_deviation_with_no_spread_in_its_weights_is_withheld() {
        let d = def(CrossStat::Std, false);
        let mut a = Acc::default();
        a.add(1.0, 1.0);
        a.add(3.0, 1e-17);
        assert!(a.value(&d).is_nan(), "{}", a.value(&d));
        let mut a = Acc::default();
        a.add(1.0, 1.0);
        a.add(3.0, 1e-9);
        assert!(a.value(&d) > 0.0);
        let mut a = Acc::default();
        a.add(1.0, 1e300);
        a.add(3.0, 1e300);
        assert!(a.value(&d).is_nan(), "V2 overflows: {}", a.value(&d));
    }

    /// Review 2026-12-05, IMP-10: under `on_step_back = "skip"` and
    /// `"left"` alone, a stale row inside the open stamp goes out with the
    /// stamp's rows, and its mark with it; the core's check, which a load
    /// runs, then counted it as a row of the stamp and called the state
    /// damaged. With the stale row first, inside and last in its stamp, the
    /// check holds after every row and drain, and the state round-trips.
    #[test]
    fn a_stale_row_gone_out_of_an_open_left_stamp_checks() {
        let base = CrossDef {
            weight: None,
            closed: CrossClosed::Left,
            ..def(CrossStat::Rank, false)
        };
        let defs = vec![
            base.clone(),
            CrossDef {
                stat: CrossStat::Quantile,
                ..base.clone()
            },
            CrossDef {
                stat: CrossStat::Mean,
                neighbors: Some(0),
                ..base
            },
        ];
        let cfg = ClockCfg {
            gap_cap: 1e9,
            on_clock_reset: rheon_core::OnClockReset::Skip,
            ..ClockCfg::default()
        };
        let names = ["a", "b", "c", "d"];
        let list: Vec<Option<String>> = names.iter().map(|n| Some((*n).to_string())).collect();
        for at in 1..=3 {
            let mut core = Windows::with_cross(Vec::new(), Vec::new(), defs.clone(), cfg).unwrap();
            core.set_grouped(true);
            for t in [10.0, 20.0] {
                let mut stamp: Vec<(f64, &str)> = vec![(t, "a"), (t, "b"), (t, "c")];
                stamp.insert(at, (t - 5.0, "d"));
                for (i, (clock, g)) in stamp.into_iter().enumerate() {
                    let gi = core.group(Some(g));
                    let lists = [Some(list.as_slice())];
                    core.push(&super::super::RowIn {
                        group: gi,
                        clock: Some(ClockValue::F64(clock)),
                        session: None,
                        values: &[i as f64, 1.0],
                        accept: true,
                        lists: &lists,
                    })
                    .unwrap();
                    let _ = core.drain();
                    core.check().unwrap_or_else(|e| panic!("{at} {t} {i}: {e}"));
                    let bytes = rmp_serde::to_vec_named(&core).unwrap();
                    let back: Windows = rmp_serde::from_slice(&bytes).unwrap();
                    back.check().unwrap();
                    assert_eq!(rmp_serde::to_vec_named(&back).unwrap(), bytes);
                }
            }
            assert_eq!(core.total_skipped_step_back(), 2, "{at}");
            // a stamp keeping more rows than it has is still refused
            let mut bad = core.clone();
            // (all four of the open stamp's rows are out, the stale one with
            // them: it keeps from none to four)
            if let Some(c) = bad.cross.as_mut() {
                let extra = c.open_rows[0][0];
                c.open_rows[0].push(extra);
                c.open_rows[0].push(extra);
            }
            let e = bad.check().unwrap_err();
            assert!(e.contains("keeps 5 rows of a stamp of 0 to 4"), "{at}: {e}");
        }
    }
    /// The core with a `"left"` mean over neighbors and rank, and a
    /// `"right"` mean over neighbors and rank, fed `n` rows of one stamp
    /// (`t = 10`) from four groups, drained after each, and the stamp
    /// before it (`t = 5`), which its `"left"` operators read.
    fn open_stamp_core(n: usize, stale_inside: bool, with_right: bool) -> Windows {
        let base = CrossDef {
            weight: None,
            ..def(CrossStat::Rank, false)
        };
        let left = |d: CrossDef| CrossDef {
            closed: CrossClosed::Left,
            ..d
        };
        let nbr = |d: CrossDef| CrossDef {
            stat: CrossStat::Mean,
            neighbors: Some(0),
            ..d
        };
        let mut defs = vec![left(base.clone()), left(nbr(base.clone()))];
        if with_right {
            defs.extend([base.clone(), nbr(base)]);
        }
        let cfg = ClockCfg {
            gap_cap: 1e9,
            on_clock_reset: rheon_core::OnClockReset::Skip,
            ..ClockCfg::default()
        };
        let names = ["a", "b", "c", "d", "e", "f"];
        let list: Vec<Option<String>> = names.iter().map(|n| Some((*n).to_string())).collect();
        let mut core = Windows::with_cross(Vec::new(), Vec::new(), defs, cfg).unwrap();
        core.set_grouped(true);
        let mut rows: Vec<(f64, &str)> = vec![(5.0, "a"), (5.0, "b")];
        rows.extend((0..n).map(|i| (10.0, names[i % names.len()])));
        if stale_inside {
            rows.insert(rows.len() - 1, (7.0, "f"));
        }
        for (i, (clock, g)) in rows.into_iter().enumerate() {
            let gi = core.group(Some(g));
            let lists = [Some(list.as_slice())];
            core.push(&super::super::RowIn {
                group: gi,
                clock: Some(ClockValue::F64(clock)),
                session: None,
                values: &[(i * 3 % 5) as f64, 1.0],
                accept: true,
                lists: &lists,
            })
            .unwrap();
            let _ = core.drain();
            core.check().unwrap_or_else(|e| panic!("row {i}: {e}"));
        }
        core
    }

    /// A state that is not the open stamp's rows in order is refused at its
    /// check, each part of it by itself: the rows a neighbor operator keeps
    /// from the stamp's own rows still waiting and from the ones already out,
    /// in order, inside the stamp; the rank table before the stamp, with the
    /// counts from 1 and each above the last. A stale row inside the stamp
    /// is not one of its rows.
    #[test]
    fn a_state_that_is_not_the_open_stamps_rows_in_order_is_refused() {
        let core = open_stamp_core(4, false, true);
        let c = core.cross.as_ref().unwrap();
        // The "right" operator's rows wait (a tail).
        assert_eq!(c.nb_open[1].len(), 4);
        assert_eq!(c.nb_open[3].len(), 4);
        let refused = |mutate: &dyn Fn(&mut Cross), what: &str| {
            let mut bad = core.clone();
            mutate(bad.cross.as_mut().unwrap());
            let e = bad.check().expect_err(what);
            assert!(e.contains("not the stamps' rows in order"), "{what}: {e}");
        };
        // The stamp before's table of the rank: counts from 1 and rising.
        assert!(!c.prev_rows[0].is_empty());
        refused(&|c| c.prev_rows[0][0].1 = 0.5, "a first count under 1");
        // A right operator's tail: the waiting rows' own `seq`.
        refused(&|c| c.nb_open[3][3].seq += 1, "a tail row of another");
        refused(
            &|c| c.nb_open[3][0].seq += 1,
            "a tail row of another, first",
        );
    }

    /// With only `"left"` operators the stamp's rows go out as they come, so
    /// all of its neighbor rows are a lead, which must lie inside `[first,
    /// seen)`, `seen` the rows known, and rise strictly.
    #[test]
    fn a_lead_of_rows_already_out_is_inside_the_stamp_and_rising() {
        let core = open_stamp_core(4, false, false);
        let c = core.cross.as_ref().unwrap();
        let first = c.open.unwrap().1;
        let seen = first.max(core.held_first).min(core.next_seq);
        assert_eq!(c.nb_open[1].len(), 4);
        assert_eq!(seen, first + 4, "every row of the stamp is out");
        let refused = |mutate: &dyn Fn(&mut Cross), what: &str| {
            let mut bad = core.clone();
            mutate(bad.cross.as_mut().unwrap());
            let e = bad.check().expect_err(what);
            assert!(e.contains("not the stamps' rows in order"), "{what}: {e}");
        };
        refused(&|c| c.nb_open[1][0].seq = first - 1, "before the stamp");
        refused(&|c| c.nb_open[1][3].seq = seen, "at the rows known");
        refused(&|c| c.nb_open[1][3].seq = seen + 40, "past the rows known");
        refused(&|c| c.nb_open[1][1].seq = first, "no rise");
        refused(&|c| c.nb_open[1][2].seq = first + 1, "no rise, the middle");
        refused(&|c| c.nb_open[1][2].seq = first + 3, "a fall at the end");
    }

    /// The same under a stale row inside the stamp (`on_step_back = "skip"`):
    /// not counted among the stamp's rows, so a `"right"` operator, whose
    /// rows still wait, and the open stamp's rank rows agree, and the state
    /// checks at every row.
    #[test]
    fn a_stale_row_inside_a_right_stamp_is_not_one_of_its_rows() {
        let core = open_stamp_core(4, true, true);
        assert_eq!(core.total_skipped_step_back(), 1);
        let c = core.cross.as_ref().unwrap();
        assert_eq!(c.nb_open[3].len(), 4);
        core.check().unwrap();
    }

    /// A weight that is not above 0, or not a finite number, is a weight of
    /// 0: the row is no part of the weighted mean.
    #[test]
    fn a_weight_that_is_not_a_positive_number_weighs_nothing() {
        let d = CrossDef {
            weight: Some(1),
            ..def(CrossStat::Mean, false)
        };
        let cfg = ClockCfg {
            gap_cap: 1e9,
            ..ClockCfg::default()
        };
        let mut core = Windows::with_cross(Vec::new(), Vec::new(), vec![d], cfg).unwrap();
        let rows = [
            (1.0, 2.0),
            (10.0, -1.0),
            (100.0, f64::INFINITY),
            (1000.0, f64::NAN),
            (10_000.0, 0.0),
            (5.0, 3.0),
            (7.0, -1e-300),
        ];
        let gi = core.group(None);
        for (x, w) in rows {
            core.push(&super::super::RowIn {
                group: gi,
                clock: Some(ClockValue::F64(1.0)),
                session: None,
                values: &[x, w],
                accept: true,
                lists: &[],
            })
            .unwrap();
        }
        let out = core.finish().values;
        let want = (1.0 * 2.0 + 5.0 * 3.0) / (2.0 + 3.0);
        for (i, v) in out[0].iter().enumerate() {
            assert!((v - want).abs() <= 1e-12, "row {i}: {v} {want}");
        }
    }

    /// A grouped `"left"` rank keeps the stamp before by group, and a state
    /// whose lists are not its rows' is refused at its check: a group the
    /// state has not met, a member its table does not count, members out of
    /// order, an open row's group missing. Without its lists, as a state
    /// saved before they were kept, it loads, and its next stamp reads the
    /// row beside every member of the stamp before, the one after in the
    /// group's place.
    #[test]
    fn a_left_ranks_groups_are_its_rows_and_a_state_without_them_loads() {
        let d = CrossDef {
            closed: CrossClosed::Left,
            weight: None,
            ..def(CrossStat::Rank, false)
        };
        let cfg = ClockCfg {
            gap_cap: 1e9,
            ..ClockCfg::default()
        };
        let mut core = Windows::with_cross(Vec::new(), Vec::new(), vec![d], cfg).unwrap();
        core.set_grouped(true);
        let feed = |core: &mut Windows, t: f64| {
            for (g, x) in [("a", 1.0), ("b", 2.0), ("c", 3.0)] {
                let gi = core.group(Some(g));
                core.push(&super::super::RowIn {
                    group: gi,
                    clock: Some(ClockValue::F64(t)),
                    session: None,
                    values: &[x + t / 100.0, 1.0],
                    accept: true,
                    lists: &[],
                })
                .unwrap();
            }
            core.check().unwrap();
            core.drain().values[0].clone()
        };
        feed(&mut core, 0.0);
        feed(&mut core, 1.0);
        let c = core.cross.as_ref().unwrap();
        assert_eq!(c.prev_groups[0], [(0, 1.0), (1, 2.0), (2, 3.0)]);
        assert_eq!(c.open_groups[0], [0, 1, 2]);
        let refused = |damage: &dyn Fn(&mut Cross), why: &str| {
            let mut bad = core.clone();
            damage(bad.cross.as_mut().unwrap());
            assert!(bad.check().is_err(), "{why}");
        };
        refused(&|c| c.prev_groups[0][2].0 = 3, "a group not met");
        refused(&|c| c.prev_groups[0][2].1 = 4.0, "a member not counted");
        refused(&|c| c.prev_groups[0].swap(0, 1), "members out of order");
        refused(&|c| c.prev_groups[0][1].1 = f64::NAN, "a missing member");
        refused(
            &|c| {
                c.open_groups[0].pop();
            },
            "an open row's group missing",
        );
        refused(
            &|c| c.open_groups[0][0] = 5,
            "an open row of a group not met",
        );
        // A state without the lists: the stamp open at its save closes
        // without them.
        let mut old = core.clone();
        {
            let c = old.cross.as_mut().unwrap();
            c.open_groups = Vec::new();
            c.prev_groups = Vec::new();
        }
        let bytes = rmp_serde::to_vec_named(&old).unwrap();
        let mut old: Windows = rmp_serde::from_slice(&bytes).unwrap();
        old.check().unwrap();
        // Beside every member of the stamp before, 1.01, 2.01 and 3.01.
        assert_eq!(feed(&mut old, 2.0), [2.0, 3.0, 4.0]);
        // In the group's place, as the current state reads at once.
        assert_eq!(feed(&mut old, 3.0), [1.0, 2.0, 3.0]);
        assert_eq!(feed(&mut core, 2.0), [1.0, 2.0, 3.0]);
    }
}
