//! A hard cutoff on an exponentially weighted accumulator (docs/PLAN.md §13).
//!
//! An EW mean never forgets: a half-life of `h` still leaves 12.5% of the
//! weight on data older than `3h`. Some questions need the other thing —
//! *nothing* from before a point, as a guarantee. The identity that makes it
//! cheap is that an EW sum contains its own past:
//!
//! ```text
//! A(t) = lam^(t-u) * A(u)  +  (everything after u)
//! ```
//!
//! so the part to discard is the accumulator's own earlier value, decayed
//! forward, and truncation is a subtraction rather than a recomputation.
//! What a model has to keep is therefore not the rows but a ring of past
//! *snapshots*, which is what this module holds.
//!
//! **The snapshots are spaced on the clock, as the window is**
//! ([`Cadence`]; docs/PLAN.md task 162): one once `spacing` clock units
//! have passed since the newest, or once `every` rows have, whichever comes
//! first -- the schedule `solve_every` and `max_rows_between_solves` give a
//! regression's solves. Every row is a row cap of one. Spaced in rows
//! alone, the boundary's slack (below) varied in time with the arrival rate,
//! and a burst of rows filled the ring; spaced on the clock, a burst inside
//! one spacing takes no snapshot of its own, and a ring on the clock alone
//! holds at most `window / spacing + 2` whatever the rate.
//!
//! **The boundary is chosen conservatively, and the direction matters.** A
//! snapshot taken before the row at `t_j` carries everything strictly older
//! than `t_j`; subtracting it retains rows at `t_j` and after. Honouring
//! "nothing older than `window`" therefore needs `t_j > t - window` under the
//! default `closed = "right"` -- a row exactly `window` old has left, as in
//! Polars' `rolling_*_by` -- or `t_j >= t - window` under `"both"`
//! ([`WindowClosed`]; docs/PLAN.md task 196), so the
//! boundary is the *oldest snapshot still inside the window* and a coarse
//! cadence discards slightly more than asked, never less: under a clock
//! spacing every row at most `window - spacing` old is kept, and none older
//! than `window`. Rounding the other way would keep rows the window promised
//! to exclude, which is the one failure this design refuses to have.
//!
//! That needs a snapshot inside the window. With a coarse cadence there was
//! none after a clock gap longer than the window, or wherever the rows
//! between two snapshots span more clock than it: the newest snapshot was
//! older than the window, it stayed the boundary, and rows the window
//! excludes stayed in the fit. So a row that finds the newest snapshot
//! outside the window is snapshotted whatever the cadence (review
//! 2026-09-12, S6).
//!
//! **The edge is decided on each row's stamp, the decayed clock held
//! exactly** ([`crate::Stamp`]; docs/PLAN.md task 175). A snapshot is keyed
//! by two clocks of the row it precedes ([`At`]). The model's own clock is
//! summed from the steps it decays by; the stamp decides everything a comparison with `window` or
//! `spacing` decides: which snapshots are trimmed, and when one is due. The
//! summed clock drifted: a thousand steps of 1 ms came to
//! 1.0000000000000007 s, and a row exactly one window old was dropped on
//! some rows and kept on others (review CB1). On a temporal clock a stamp is
//! integer nanoseconds; on a number clock, two rows without a capped gap
//! between them differ by one subtraction of their raw values, as the window
//! operators decide their edge.
//!
//! **A snapshot is decayed forward by the factors the moments took**
//! ([`Product`]; docs/PLAN.md task 275). The live moments decay row by row,
//! by `factor(d_i)` on each row; the snapshot to subtract was decayed by one
//! `factor(Σ d_i)` of the summed clock. Equal in exact arithmetic, the two
//! part in doubles by the per-row factor's rounding times the rows: a factor
//! `e` ulps off, as another platform's `exp2(−1/h)` may be, `d·e` ulps over
//! `d` rows, which the subtraction's guards cannot tell from spread (a target
//! held over a window of 199 rows read a variance of 1.4e-15). The ring keeps
//! the running product of the factors the model hands each learned row, and
//! each snapshot the product it was taken at; their ratio is the factor
//! ([`Snapshots::cut`]), the same factors the moments went through, so only
//! the roundings of the products themselves are left, about `√d·ε` and of
//! either sign.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use crate::{EwCov, EwCovDiag, Stamp};

mod flat;
mod stacks;

use flat::Ring;
#[cfg(test)]
pub(crate) use flat::words_of;
pub use flat::{Offer, Pack, Packer, Unpacker};
pub use stacks::{Aggregate, Closed, Late, Live, Stacks};

/// Where a snapshot sits: the two clocks of the row it precedes
/// (docs/PLAN.md task 175). `clock` is the model's own, summed from the
/// steps it decays by; a snapshot from a state saved before the running
/// products (task 275) is decayed forward by the difference of two of
/// these, as it always was. `stamp` is the row's decayed clock
/// held exactly, and it alone places the snapshot against the window's edge
/// and the cadence's spacing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct At {
    pub clock: f64,
    pub stamp: Stamp,
}

impl From<f64> for At {
    /// A clock that is its own stamp: what every window was keyed by before
    /// task 175, and a row's whose caller hands no stamp.
    fn from(clock: f64) -> Self {
        At {
            clock,
            stamp: Stamp::from(clock),
        }
    }
}

/// What a window does when its snapshots pass a memory budget, and the
/// budget in MiB (review 2026-09-12, P4; the user's decision of
/// 2026-09-15). Past it the ring either thins -- every other snapshot
/// dropped and the [`Cadence`] in force doubled, as often as it takes, so
/// the boundary grows coarser and never keeps an older row -- or stops: the
/// snapshot that would cross is not kept, none is made after it, and the
/// overrun is recorded for the caller to refuse the run on, naming the size
/// and the cadence.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowBudget {
    Thin(f64),
    Refuse(f64),
}

impl WindowBudget {
    /// Refuse past 256 MiB: the figure `gram_block_rows` refuses at, and
    /// what a spec that names no budget gets.
    pub const DEFAULT: WindowBudget = WindowBudget::Refuse(256.0);

    /// The budget in MiB.
    pub fn mib(&self) -> f64 {
        match *self {
            WindowBudget::Thin(m) | WindowBudget::Refuse(m) => m,
        }
    }

    fn bytes(&self) -> f64 {
        self.mib() * 1024.0 * 1024.0
    }
}

/// When a ring takes its next snapshot (docs/PLAN.md task 162): once
/// `spacing` clock units have passed since its newest, or once `rows` rows
/// have, whichever comes first -- as `solve_every` and
/// `max_rows_between_solves` schedule a regression's solve. A row whose
/// newest snapshot has left the window is snapshotted whatever the cadence
/// (the module docs).
///
/// Every row is a row cap of one and no spacing, so a thinning budget
/// always has a spacing in force to double ([`WindowBudget`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cadence {
    /// Clock units between snapshots; `f64::INFINITY` for none.
    pub spacing: f64,
    /// Rows between snapshots at most, counted on every row the model is
    /// stepped with, rows of weight zero included (review 2026-09-26, C7);
    /// `usize::MAX` for none, `1` for every row.
    pub rows: usize,
}

impl Cadence {
    /// A snapshot on every row: a row cap of one, no clock spacing.
    pub const EVERY_ROW: Cadence = Cadence {
        spacing: f64::INFINITY,
        rows: 1,
    };

    /// A windowed model's `window_every` -- clock units, `0` every row --
    /// and `max_rows_between_snapshots` -- `1` every row, `0` refused
    /// ([`check_cadence`], [`Snapshots::with_cadence`]; docs/PLAN.md task
    /// 196, U7) -- as the cadence its ring runs by: whichever comes first,
    /// and every row with neither.
    pub fn of(every: Option<f64>, max_rows: Option<usize>) -> Cadence {
        if every == Some(0.0) || max_rows == Some(1) {
            return Cadence::EVERY_ROW;
        }
        match (every, max_rows) {
            (None, None) => Cadence::EVERY_ROW,
            (every, rows) => Cadence {
                spacing: every.unwrap_or(f64::INFINITY),
                rows: rows.unwrap_or(usize::MAX),
            },
        }
    }

    /// The clock spacing in force, if any.
    pub fn clock(&self) -> Option<f64> {
        self.spacing.is_finite().then_some(self.spacing)
    }

    /// The row cap in force, if any: `1` is every row.
    pub fn row_cap(&self) -> Option<usize> {
        (self.rows != usize::MAX).then_some(self.rows)
    }
}

/// The checks every windowed model makes of its configuration's cadence
/// (docs/PLAN.md task 162): `window_every` is a finite number of clock
/// units, `0` for every row, and it and `max_rows_between_snapshots` each
/// need a window to space.
pub(crate) fn check_cadence(
    model: &str,
    window: Option<f64>,
    every: Option<f64>,
    max_rows: Option<usize>,
) -> Result<(), String> {
    if window.is_none() {
        if every.is_some() {
            return Err(format!(
                "{model}: snapshot_every is set, but window_size is not, and snapshot_every \
                 spaces the snapshots of a hard window. Set window_size, or leave out \
                 snapshot_every."
            ));
        }
        if max_rows.is_some() {
            return Err(format!(
                "{model}: max_rows_between_snapshots is set, but window_size is not, and \
                 max_rows_between_snapshots spaces the snapshots of a hard window. Set \
                 window_size, or leave out max_rows_between_snapshots."
            ));
        }
    }
    if let Some(e) = every
        && !(e.is_finite() && e >= 0.0)
    {
        return Err(format!(
            "{model}: snapshot_every must be finite and at least 0 clock units, but it is {e}. \
             Set snapshot_every to a finite number of clock units, or to 0 for a snapshot on \
             every row."
        ));
    }
    // A cap of no rows is no schedule; the clock form's `0` is every row
    // (docs/PLAN.md task 196, U7).
    if max_rows == Some(0) {
        return Err(format!(
            "{model}: max_rows_between_snapshots must be at least 1, but it is 0. Set \
             max_rows_between_snapshots to 1 or more, or set snapshot_every to 0 for a snapshot \
             on every row."
        ));
    }
    Ok(())
}

/// Which edge of a window holds the row exactly `window` old, in Polars'
/// words (`rolling_*_by(closed=)`; docs/PLAN.md task 196, N17). The window
/// always holds the row it ends at -- a model reads its fit after it has
/// learned that row -- so of Polars' four values only the two that keep it
/// apply: `Right`, the default, keeps the rows less than `window` old, so a
/// row exactly `window` old has left, as it has in the window operators and
/// in `rolling_*_by`; `Both` keeps it too.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WindowClosed {
    #[default]
    Right,
    Both,
}

impl WindowClosed {
    /// Whether a row at `stamp` has left a `window` at `now`, by the stamps'
    /// exact difference ([`Stamp::cmp_span`]): older than `window`, or
    /// exactly that old under `Right`.
    pub fn has_left(self, now: Stamp, stamp: Stamp, window: f64) -> bool {
        matches!(
            (self, now.cmp_span(stamp, window)),
            (_, Ordering::Greater) | (WindowClosed::Right, Ordering::Equal)
        )
    }
}

/// The heap a snapshot holds, in bytes: what a window's budget counts.
pub trait Footprint {
    fn footprint(&self) -> usize;
}

/// A snapshot reduced to its bytes: what a ring's shadow holds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bytes(pub usize);

impl Footprint for Bytes {
    fn footprint(&self) -> usize {
        self.0
    }
}

impl Pack for Bytes {
    /// No numbers: the bytes are the snapshot's structure.
    fn pack(&self, out: &mut Packer) {
        out.dim(self.0);
    }

    fn unpack(from: &mut Unpacker<'_>) -> Self {
        Bytes(from.dim())
    }

    /// The same bytes: they are the shape.
    fn refill(&mut self, _: &mut Unpacker<'_>) {}
}

/// A window's ring without its snapshots: each one's bytes where the ring
/// holds the snapshot, the model's clock, and the bytes the model's next
/// snapshot would hold. [`Self::learn`] is what a learned row does to the
/// ring -- the ring's own [`Snapshots::offer`] and [`Snapshots::trim`], run on
/// the shadow -- so a caller can find, before it runs a chunk's rows, whether
/// they would take the ring past a refusing budget, and refuse the chunk
/// with nothing learned (docs/PLAN.md task 115 (d)). A snapshot is taken at
/// the size the model's would be now. A model whose snapshots can grow says
/// how far ([`crate::OnlineModel::window_could_outgrow`]), and
/// [`Self::grown`] is the ring at that size: where that one refuses, the
/// caller runs the rows on a copy of the model to know.
#[derive(Debug, Clone)]
pub struct WindowShadow {
    clock: f64,
    ring: Snapshots<Bytes>,
    snapshot: usize,
    /// Whether a read brings the ring to its stamp ([`Self::read`]).
    settles: bool,
}

impl WindowShadow {
    /// The shadow of `ring`, whose model's clock is `clock` and whose next
    /// snapshot is `snapshot` bytes, by the model as it stands: the newest
    /// one held was taken before the last row, which may have grown it.
    pub fn new<S: Pack + Footprint + Clone>(
        clock: f64,
        ring: &Snapshots<S>,
        snapshot: usize,
    ) -> Self {
        let mut places = Ring::new();
        for (clock, stamp, bytes) in ring.ring.places() {
            places.push_back(Entry {
                clock,
                stamp,
                snap: Bytes(bytes),
                decay: Products::default(),
            });
        }
        Self {
            clock,
            ring: Snapshots {
                window: ring.window,
                every: ring.every,
                spacing: ring.spacing,
                closed: ring.closed,
                since: ring.since,
                ring: places,
                decay: Products::default(),
                limit: ring.limit.clone(),
                next: None,
                emptied: ring.emptied,
                newest_learned: ring.newest_learned,
            },
            snapshot,
            settles: true,
        }
    }

    /// The shadow of a ring no read moves: only its learned rows trim it,
    /// each after its own snapshot is taken.
    pub fn unsettled(mut self) -> Self {
        self.settles = false;
        self
    }

    /// A row scored at `stamp` and learned later or never: the model's read
    /// drops what has left the window there ([`Snapshots::settle`]).
    pub fn read(&mut self, stamp: Stamp) {
        if self.settles {
            let snapshot = self.snapshot;
            self.ring.settle(stamp, self.clock, || Bytes(snapshot));
        }
    }

    /// A learned row `d_clock` after the last, at `stamp` (the summed clock
    /// for `None`): the ring's offer and trim, as the model's step makes
    /// them ([`Snapshots::learn`]).
    pub fn learn(&mut self, d_clock: f64, stamp: Option<Stamp>) {
        if let Some(stamp) = stamp {
            self.ring.stamp_next(stamp);
        }
        let snapshot = self.snapshot;
        // The step reads the window at its own stamp first, which drops
        // what has left before the row's snapshot is offered (PLAN 688).
        let now = self.ring.next_at(self.clock, d_clock).stamp;
        self.read(now);
        // A row older than one learned before it joins the snapshots after
        // it, as the model's ring takes it (PLAN 670).
        if self.ring.next_is_late() {
            self.ring.absorb_late(&[], |_, _| {});
            return;
        }
        self.ring
            .learn(&mut self.clock, d_clock, || Bytes(snapshot));
    }

    /// The shadow with every snapshot, held and to come, `most` bytes: the
    /// most the ring can hold on the same rows.
    pub fn grown(mut self, most: usize) -> Self {
        self.snapshot = most;
        let mut places = Ring::new();
        for (clock, stamp, _) in self.ring.ring.places() {
            places.push_back(Entry {
                clock,
                stamp,
                snap: Bytes(most),
                decay: Products::default(),
            });
        }
        self.ring.ring = places;
        self.ring.set_budget(self.ring.limit.budget);
        self
    }

    /// What the ring would report: [`Snapshots::over_budget`].
    pub fn over_budget(&self) -> Option<(usize, Cadence)> {
        self.ring.over_budget()
    }

    /// The bytes the ring's budget has counted, row by row, which are
    /// [`Self::bytes`] after every row.
    #[doc(hidden)]
    pub fn counted(&self) -> usize {
        self.ring.limit.held
    }

    /// The bytes a budget counts of the ring's snapshots
    /// ([`Snapshots::bytes`]).
    pub fn bytes(&self) -> usize {
        self.ring.bytes()
    }

    /// The snapshots the ring holds.
    pub fn snapshots(&self) -> usize {
        self.ring.len()
    }

    /// Whether `rows` learned rows could take the ring past a refusing
    /// budget at all: a row adds at most one snapshot, so a ring that fits
    /// that many more needs no replay.
    pub fn could_refuse(&self, rows: usize) -> bool {
        self.ring.limit.could_refuse(rows, self.snapshot)
    }
}

/// Bytes in a slice of floats, for a [`Footprint`].
pub(crate) fn floats(v: &[f64]) -> usize {
    std::mem::size_of_val(v)
}

/// The bytes the budget counts of a co-moment matrix: its whole `k²`
/// entries, as it always has, though only the lower triangle is kept.
pub(crate) fn matrix(c: &crate::LowerTriangle) -> usize {
    c.len() * std::mem::size_of::<f64>()
}

/// Every value under a key named `key`, anywhere in a state's JSON, handed
/// to `edit`: for a test that plays a state written by another build.
#[cfg(test)]
pub(crate) fn json_edit(
    v: &mut serde_json::Value,
    key: &str,
    edit: &mut dyn FnMut(&mut serde_json::Value),
) {
    match v {
        serde_json::Value::Object(o) => {
            for (k, x) in o.iter_mut() {
                if k == key {
                    edit(x);
                } else {
                    json_edit(x, key, edit);
                }
            }
        }
        serde_json::Value::Array(a) => a.iter_mut().for_each(|x| json_edit(x, key, edit)),
        _ => {}
    }
}

/// Holds a snapshot type's footprint to what it holds, from two snapshots
/// of it, `small` and `large`, of the same shape with every vector longer
/// in `large`. The footprint must count at least the vectors, and at most
/// the vectors and the numbers held outside any; and what it counts beyond
/// the vectors must be the same in both, so a vector it leaves out shows as
/// a difference that grows with the vectors, however many scalars it
/// happens to count. The two are walked in step, and a vector that does not
/// grow is refused: from one snapshot, or from two that differ only in some
/// vectors, a left-out vector can hide behind the scalars (docs/PLAN.md task
/// 130; review 2026-09-26, B4).
#[cfg(test)]
pub(crate) fn assert_footprint_counts_every_vector<S: Footprint + Serialize>(
    small: &S,
    large: &S,
    what: &str,
) {
    use serde_json::Value;
    fn numeric(a: &[Value]) -> bool {
        a.iter().all(|x| x.is_number() || x.is_null())
    }
    /// The vector bytes of a part the smaller snapshot lacks, which must
    /// hold vectors and nothing else.
    fn vectors_only(v: &Value, at: &str, vl: &mut usize) {
        match v {
            Value::Array(a) if numeric(a) => *vl += a.len() * std::mem::size_of::<f64>(),
            Value::Array(a) => {
                for (i, x) in a.iter().enumerate() {
                    vectors_only(x, &format!("{at}[{i}]"), vl);
                }
            }
            Value::Object(o) => {
                for (k, x) in o {
                    vectors_only(x, &format!("{at}.{k}"), vl);
                }
            }
            _ => panic!("{at}: a number outside any vector in a part the smaller lacks"),
        }
    }
    /// The vector bytes of each and the scalars, walking both in step.
    fn walk(s: &Value, l: &Value, at: &str, vs: &mut usize, vl: &mut usize, scalars: &mut usize) {
        match (s, l) {
            (Value::Array(a), Value::Array(b)) if numeric(a) && numeric(b) => {
                assert!(
                    b.len() > a.len() || (a.is_empty() && b.is_empty()),
                    "{at}: a vector of {} does not grow ({} in the larger)",
                    a.len(),
                    b.len()
                );
                *vs += a.len() * std::mem::size_of::<f64>();
                *vl += b.len() * std::mem::size_of::<f64>();
            }
            (Value::Array(a), Value::Array(b)) => {
                // A list of parts may gain parts in the larger (one vector
                // per target, say); the parts both have are walked in step,
                // and the extra ones must be vectors alone, since a number
                // among them would move what the footprint counts beyond
                // the vectors.
                assert!(b.len() >= a.len(), "{at}: fewer parts in the larger");
                for (i, (x, y)) in a.iter().zip(b).enumerate() {
                    walk(x, y, &format!("{at}[{i}]"), vs, vl, scalars);
                }
                for (i, y) in b.iter().enumerate().skip(a.len()) {
                    vectors_only(y, &format!("{at}[{i}]"), vl);
                }
            }
            (Value::Object(o), Value::Object(q)) => {
                let (ko, kq): (Vec<_>, Vec<_>) = (o.keys().collect(), q.keys().collect());
                assert_eq!(ko, kq, "{at}: the same fields in both");
                for (k, x) in o {
                    walk(x, &q[k], &format!("{at}.{k}"), vs, vl, scalars);
                }
            }
            (Value::Number(_) | Value::Null, Value::Number(_) | Value::Null) => *scalars += 1,
            (Value::Bool(_), Value::Bool(_)) | (Value::String(_), Value::String(_)) => {}
            _ => panic!("{at}: the two snapshots differ in shape"),
        }
    }
    let (mut vs, mut vl, mut scalars) = (0, 0, 0);
    walk(
        &serde_json::to_value(small).unwrap(),
        &serde_json::to_value(large).unwrap(),
        what,
        &mut vs,
        &mut vl,
        &mut scalars,
    );
    assert!(
        vl > vs && vs > 0,
        "{what}: the vectors must grow ({vs} to {vl} bytes)"
    );
    let (fs, fl) = (small.footprint(), large.footprint());
    for (f, v) in [(fs, vs), (fl, vl)] {
        assert!(
            f >= v && f <= v + scalars * std::mem::size_of::<f64>(),
            "{what}: the footprint counts {f} bytes; the vectors hold {v}, and {scalars} numbers \
             besides"
        );
    }
    assert_eq!(
        fs as i64 - vs as i64,
        fl as i64 - vl as i64,
        "{what}: what the footprint counts beyond the vectors moved with them: a vector is \
         left out"
    );
}

/// A running product of decay factors, `m · 2^(−512·k)`, with `m` kept in
/// `(2⁻⁵¹², 1]` by exact scalings by `2⁵¹²`, so a product over any stream
/// never underflows (docs/PLAN.md task 275). A factor of 0, or one below
/// about `2⁻¹⁰²⁴`, forgets everything before it: the product starts again
/// at 1 four scalings on, past which every older snapshot's ratio is 0.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Product(f64, i64);

impl Product {
    pub const ONE: Product = Product(1.0, 0);
    /// `2⁵¹²`, and its inverse, exact.
    const UP: f64 = f64::from_bits((1023 + 512) << 52);
    const DOWN: f64 = f64::from_bits((1023 - 512) << 52);

    /// The product times `lam`, a decay factor in `[0, 1]`. A factor of 1, a
    /// step of 0, leaves the bits as they are.
    #[inline]
    pub fn take(&mut self, lam: f64) {
        let m = self.0 * lam;
        if m >= Self::DOWN {
            self.0 = m;
            return;
        }
        // Scaled first, exactly (`m` is at most 1), so the product is
        // rounded once, in the normal range.
        let m = (self.0 * Self::UP) * lam;
        if m >= Self::DOWN {
            self.0 = m;
            self.1 += 1;
        } else if lam >= f64::MIN_POSITIVE {
            // A normal factor below `2⁻⁵¹²` on a product near `2⁻⁵¹²`: scaled
            // twice, each scaling exact, the product rounded once and at
            // least `2⁻⁵¹⁰` (review 2026-11-23, CWIN-1: it forgot, so a
            // window's snapshot read a factor of 0 for one of `2⁻⁵¹³`).
            self.0 = (self.0 * Self::UP) * (lam * Self::UP);
            self.1 += 2;
        } else {
            // A factor below about `2⁻¹⁰²⁴` on one row: what came before
            // it is gone, as `factor` over a span holding it underflows.
            self.0 = 1.0;
            self.1 += 4;
        }
    }

    /// The product of the factors taken since `then`, an earlier value of
    /// this one: their ratio, rounded once, then scaled down exactly by
    /// `2⁵¹²` for each scaling between them. 1 where none was taken.
    #[inline]
    pub fn since(self, then: Product) -> f64 {
        let mut f = self.0 / then.0;
        let mut k = self.1 - then.1;
        while k > 0 && f > 0.0 {
            f *= Self::DOWN;
            k -= 1;
        }
        f
    }
}

/// The running products of a ring, one per decay its model reads the
/// window with: one, or two for `lasso` (its selection's beside its
/// moments'). Held inline, so a snapshot's copy allocates nothing; written
/// as the list of its products.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Products {
    n: u8,
    p: [Product; 2],
}

impl Products {
    /// The factors that bring sums whose products were `then` to these, and
    /// how many there are.
    #[inline]
    pub(super) fn factors(self, then: Products) -> ([f64; 2], usize) {
        let mut f = [1.0; 2];
        for (i, fi) in f.iter_mut().enumerate().take(self.len()) {
            if let (Some(a), Some(b)) = (self.get(i), then.get(i)) {
                *fi = a.since(b);
            }
        }
        (f, self.len())
    }
}

impl Default for Product {
    fn default() -> Self {
        Product::ONE
    }
}

impl Products {
    /// `n` products, each 1.
    fn ones(n: usize) -> Self {
        assert!(n <= 2, "a window is read with at most two decays, not {n}");
        Products {
            n: n as u8,
            p: [Product::ONE; 2],
        }
    }

    fn len(&self) -> usize {
        usize::from(self.n)
    }

    fn get(&self, i: usize) -> Option<Product> {
        (i < self.len()).then(|| self.p[i])
    }

    /// Each product takes its factor.
    #[inline]
    fn take(&mut self, lams: &[f64]) {
        for (p, &lam) in self.p.iter_mut().zip(lams) {
            p.take(lam);
        }
    }
}

impl Serialize for Products {
    fn serialize<Z: serde::Serializer>(&self, z: Z) -> Result<Z::Ok, Z::Error> {
        z.collect_seq(&self.p[..self.len()])
    }
}

impl<'de> Deserialize<'de> for Products {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let v = Vec::<Product>::deserialize(d)?;
        if v.len() > 2 {
            return Err(serde::de::Error::invalid_length(
                v.len(),
                &"at most two products",
            ));
        }
        let mut out = Products::ones(v.len());
        out.p[..v.len()].copy_from_slice(&v);
        Ok(out)
    }
}

/// One snapshot in a ring, with where it sits and the running products it
/// was taken at ([`Snapshots::cut`]). Written as the tuple `(clock, stamp,
/// snapshot, products)`; a ring saved before the products (docs/PLAN.md
/// task 275) wrote `(clock, stamp, snapshot)`, which reads with none, an
/// empty list.
#[derive(Debug, PartialEq)]
struct Entry<S> {
    clock: f64,
    stamp: Stamp,
    snap: S,
    decay: Products,
}

crate::clone_fields!(Entry<S> { clock, stamp, snap, decay });

impl<S: Serialize> Serialize for Entry<S> {
    fn serialize<Z: serde::Serializer>(&self, z: Z) -> Result<Z::Ok, Z::Error> {
        use serde::ser::SerializeTuple;
        let mut t = z.serialize_tuple(4)?;
        t.serialize_element(&self.clock)?;
        t.serialize_element(&self.stamp)?;
        t.serialize_element(&self.snap)?;
        t.serialize_element(&self.decay)?;
        t.end()
    }
}

impl<'de, S: Deserialize<'de>> Deserialize<'de> for Entry<S> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Visit<S>(std::marker::PhantomData<S>);
        impl<'de, S: Deserialize<'de>> serde::de::Visitor<'de> for Visit<S> {
            type Value = Entry<S>;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a snapshot as (clock, stamp, snapshot[, products])")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut a: A,
            ) -> Result<Entry<S>, A::Error> {
                use serde::de::Error;
                let clock = a
                    .next_element()?
                    .ok_or_else(|| A::Error::invalid_length(0, &self))?;
                let stamp = a
                    .next_element()?
                    .ok_or_else(|| A::Error::invalid_length(1, &self))?;
                let snap = a
                    .next_element()?
                    .ok_or_else(|| A::Error::invalid_length(2, &self))?;
                let decay = a.next_element::<Products>()?.unwrap_or_default();
                Ok(Entry {
                    clock,
                    stamp,
                    snap,
                    decay,
                })
            }
        }
        d.deserialize_tuple(4, Visit(std::marker::PhantomData))
    }
}

/// Where a windowed fit stands against the rows it was solved from (PLAN
/// 688; TIME-RULES rule 4). A window is cut at the row about to be
/// predicted, whose stamp is known only when that row arrives, so a solve the
/// cadence brings due on a learned row waits for that read: the row's due
/// decision is taken on the learned row as it always was, and only the
/// arithmetic waits. A model keeps this beside its fit, `None` for the third
/// state, *behind*: a row has been learned since the fit was solved and the
/// cadence did not ask for another, the staleness a cadence permits, which a
/// read serves as it is. Absent from a model without a window, whose solve
/// runs on the learned row, and from a state saved before schema 73, whose
/// build ran its solve: such a fit is behind, which is true of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitAge {
    /// A learned row brought a solve due, and no read has run it yet.
    Due,
    /// The fit was solved at the last read, at its cut, and no row has been
    /// learned since: a read whose cut has moved solves again.
    Current,
}

/// Which snapshot of a ring a read cuts its window at
/// ([`Snapshots::cut_key_at`]): `at`, its place oldest first, 0 where the
/// boundary is still inside the window and `u64::MAX` where no snapshot
/// is; with the stamp read at and the stamps either side of the cut, which
/// let a later read of the same ring know in two comparisons that it cuts
/// at the same place ([`Snapshots::cut_holds`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CutKey {
    at: u64,
    then: Option<Stamp>,
    last_out: Option<Stamp>,
    first_in: Option<Stamp>,
    lam_bits: u64,
}

impl CutKey {
    /// The read of a ring whose boundary is still inside the window.
    pub const UNMOVED: CutKey = CutKey {
        at: 0,
        then: None,
        last_out: None,
        first_in: None,
        lam_bits: 0,
    };

    /// The read of a ring a read has emptied.
    const EMPTIED: CutKey = CutKey {
        at: u64::MAX,
        then: None,
        last_out: None,
        first_in: None,
        lam_bits: 0,
    };

    /// Attach the read-time decay factor (for a non-decaying prior under
    /// finite decay) so a cached read copy is reused only at the same factor.
    pub fn with_lam(mut self, lam: f64) -> Self {
        self.lam_bits = lam.to_bits();
        self
    }

    /// Whether this key carries the same read-time decay factor as `lam`.
    pub fn same_lam(&self, lam: f64) -> bool {
        self.lam_bits == lam.to_bits()
    }

    /// Whether two keys of one ring, with nothing learned between them,
    /// are of the same cut.
    pub fn same(&self, other: &CutKey) -> bool {
        self.at == other.at && self.lam_bits == other.lam_bits
    }

    /// Whether the read found no snapshot inside the window: a window read
    /// empty, which has no fit to share.
    pub fn is_empty(&self) -> bool {
        self.at == u64::MAX
    }
}

/// Snapshots of an accumulator, oldest first, spanning at most one window.
/// The oldest, the boundary, is held as the struct a model reads, and every
/// later one written flat as its numbers ([`Pack`]; the `flat` module's docs),
/// so a snapshot holds about what [`Footprint`] counts of it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Snapshots<S: Pack + Footprint + Clone> {
    /// Clock units of history the window keeps.
    window: f64,
    /// A snapshot at most every `every` rows; `1` snapshots them all and
    /// makes the boundary as tight as the data allows, `usize::MAX` leaves
    /// the cadence to `spacing`. A row whose newest snapshot has left the
    /// window is snapshotted whatever the count.
    every: usize,
    /// A snapshot once the clock is this many units past the newest's, if
    /// `every` rows have not come first ([`Cadence`]; docs/PLAN.md task
    /// 162); `inf` for none. The clock it is measured from is the newest
    /// snapshot's, which the ring holds, so a resumed ring goes on where it
    /// stopped. A state saved before task 162 has none, and keeps its rows.
    /// Written as `"inf"` in a human-readable encoding, whose `null` would
    /// not read back (`crate::humanfloat`; the bank's JSON export checks).
    #[serde(default = "no_spacing", with = "crate::humanfloat::f64_or_tag")]
    spacing: f64,
    /// Which edge holds a row exactly `window` old ([`WindowClosed`];
    /// docs/PLAN.md task 196): state, since what the ring has trimmed
    /// follows it.
    closed: WindowClosed,
    /// Rows since the last snapshot, so the cadence is counted in the
    /// *stream* and never in the chunk (hard rule 3).
    since: usize,
    /// `(clock of the row the snapshot precedes, its stamp, snapshot, the
    /// running products at it)`: the model's summed clock, the row's
    /// decayed clock held exactly, which places it against the window's
    /// edge and the spacing ([`At`]; docs/PLAN.md task 175), and the
    /// products [`Self::decay`] held when the snapshot was taken, which
    /// decay it forward ([`Entry`]; docs/PLAN.md task 275). Written as the
    /// sequence of those tuples, as when the ring held its snapshots as
    /// structs.
    ring: Ring<S>,
    /// The running product of the per-row factors the model's moments have
    /// decayed by, one per decay the model reads its window with
    /// ([`Product`]; docs/PLAN.md task 275): a snapshot is decayed forward by
    /// the ratio of this to the product it was taken at, the same factors
    /// the live moments went through, rather than by one `factor` of the
    /// summed clock, which a per-row factor `e` ulps off parts from them
    /// by about `d·e` ulps over `d` rows. Empty before the first learned
    /// row, and in a state saved before it, whose snapshots carry none and
    /// are decayed forward by the summed clock as they were.
    #[serde(default)]
    decay: Products,
    /// The budget, and a refusing budget's overrun: configuration the caller
    /// sets after building or restoring the model, so not part of the
    /// state, and two rings that differ only here are equal.
    #[serde(skip)]
    limit: Limit,
    /// The next learned row's stamp, which the caller hands before it steps
    /// the model ([`Self::stamp_next`]) and the step takes. Not state: the
    /// handed stamp is for one step, and a saved ring holds none.
    #[serde(skip)]
    next: Option<Stamp>,
    /// Whether a read found no snapshot inside the window
    /// ([`Self::settle`]; PLAN 671 and 688): the ring then holds one
    /// snapshot of the sums as they stand, so the window's view is empty,
    /// and the next learned row drops it and is snapshotted whatever the
    /// cadence. Schema 73; absent (`false`) in every ring a read has not
    /// emptied, so an older state reads as it was written.
    #[serde(default)]
    emptied: bool,
    /// The newest learned row's stamp, where it is newer than the newest
    /// snapshot's (PLAN 670's follow-up, the user, 2026-12-10): under
    /// `label_clock` a row can come after rows younger than it that a
    /// coarse cadence gave no snapshot, and a snapshot keyed by its stamp
    /// would hold them, so a cut there would drop them before they are a
    /// window old. Such a row is late ([`Self::next_is_late`]) and takes no
    /// snapshot. Absent where the newest snapshot is keyed by the newest
    /// learned row, as on every row of an every-row cadence and of a
    /// stream learned in its own order that took a snapshot on its last
    /// row: a stamp, about 30 bytes written. Schema 73; absent in an older
    /// state, which learned none of its rows late.
    #[serde(default)]
    newest_learned: Option<Stamp>,
}

/// How [`Snapshots`] is written: its fields in order, `emptied` only where
/// it is set or `newest_learned` follows it, and `newest_learned` only where
/// it is held. Where a later field is written so is every one before it, so
/// the positional encoding, which has no names, never reads one in
/// another's place (as `Kalman`'s rule; `ewcov`'s
/// `a_window_saved_mid_spacing_resumes_to_the_bit` reads both encodings).
impl<S: Pack + Footprint + Clone> Serialize for Snapshots<S>
where
    Ring<S>: Serialize,
{
    fn serialize<Z: serde::Serializer>(&self, z: Z) -> Result<Z::Ok, Z::Error> {
        use serde::ser::SerializeStruct;
        struct Spacing(f64);
        impl Serialize for Spacing {
            fn serialize<Z: serde::Serializer>(&self, z: Z) -> Result<Z::Ok, Z::Error> {
                crate::humanfloat::f64_or_tag::serialize(&self.0, z)
            }
        }
        let learned = self.newest_learned.is_some();
        let emptied = self.emptied || learned;
        let n = 7 + usize::from(emptied) + usize::from(learned);
        let mut st = z.serialize_struct("Snapshots", n)?;
        st.serialize_field("window", &self.window)?;
        st.serialize_field("every", &self.every)?;
        st.serialize_field("spacing", &Spacing(self.spacing))?;
        st.serialize_field("closed", &self.closed)?;
        st.serialize_field("since", &self.since)?;
        st.serialize_field("ring", &self.ring)?;
        st.serialize_field("decay", &self.decay)?;
        if emptied {
            st.serialize_field("emptied", &self.emptied)?;
        } else {
            st.skip_field("emptied")?;
        }
        if learned {
            st.serialize_field("newest_learned", &self.newest_learned)?;
        } else {
            st.skip_field("newest_learned")?;
        }
        st.end()
    }
}

#[cfg(test)]
thread_local! {
    /// The late rows of this thread whose snapshots were copied first, to be
    /// put back if the row is refused.
    pub(crate) static KEPT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[derive(Debug, Clone, Default)]
struct Limit {
    budget: Option<WindowBudget>,
    over: Option<usize>,
    /// The bytes the ring holds, kept as snapshots come and go so a push
    /// costs no walk of the ring; counted afresh whenever a budget is set.
    held: usize,
}

impl Limit {
    /// Whether `rows` more snapshots of `snapshot` bytes each could take
    /// the ring past a refusing budget ([`WindowShadow::could_refuse`]).
    fn could_refuse(&self, rows: usize, snapshot: usize) -> bool {
        match self.budget {
            Some(b @ WindowBudget::Refuse(_)) => {
                self.over.is_some()
                    || (self.held + rows.saturating_mul(snapshot)) as f64 > b.bytes()
            }
            _ => false,
        }
    }
}

impl PartialEq for Limit {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// A ring's snapshots decoded for rewriting ([`Snapshots::edit`]), written
/// back into the ring when dropped.
pub struct Edit<'a, S: Pack + Footprint + Clone> {
    ring: &'a mut Ring<S>,
    entries: Vec<Entry<S>>,
}

impl<S: Pack + Footprint + Clone> Edit<'_, S> {
    /// The snapshots, oldest first.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut S> {
        self.entries.iter_mut().map(|e| &mut e.snap)
    }
}

impl<S: Pack + Footprint + Clone> Drop for Edit<'_, S> {
    fn drop(&mut self) {
        let mut ring = Ring::new();
        for e in self.entries.drain(..) {
            ring.push_back(e);
        }
        *self.ring = ring;
    }
}

/// No clock spacing: what a ring saved before task 162 read its cadence
/// as, its rows alone.
fn no_spacing() -> f64 {
    f64::INFINITY
}

impl<S: Pack + Footprint + Clone> Snapshots<S> {
    /// `window` in clock units, a snapshot every `every` rows and on no
    /// clock spacing.
    pub fn new(window: f64, every: usize) -> Result<Self, String> {
        Self::with_cadence(
            window,
            Cadence {
                spacing: f64::INFINITY,
                rows: every,
            },
        )
    }

    /// `window` in clock units, a snapshot on `cadence`: `spacing` clock
    /// units past the newest or `rows` rows, whichever comes first
    /// (docs/PLAN.md task 162). A spacing must be a positive number of
    /// clock units or none, and a cap at least one row; [`Cadence::of`]
    /// gives every row as a cap of one.
    pub fn with_cadence(window: f64, cadence: Cadence) -> Result<Self, String> {
        if !window.is_finite() || window <= 0.0 {
            // "Finite" said: "> 0 (got inf)" is untrue of infinity (review
            // 2026-10-06, YA4).
            return Err(format!(
                "window_size must be finite and above 0, but it is {window}. Set window_size to \
                 a finite positive number of clock units."
            ));
        }
        if cadence.rows == 0 {
            return Err(
                "max_rows_between_snapshots must be at least 1, but it is 0. Set \
                        max_rows_between_snapshots to 1 or more."
                    .into(),
            );
        }
        if cadence.spacing.is_nan() || cadence.spacing <= 0.0 {
            return Err(format!(
                "snapshot_every must be above 0 clock units, but it is {}. Set snapshot_every \
                 to a positive number of clock units, or leave it out.",
                cadence.spacing
            ));
        }
        Ok(Self {
            window,
            every: cadence.rows,
            spacing: cadence.spacing,
            closed: WindowClosed::default(),
            since: usize::MAX, // the first row always snapshots
            ring: Ring::new(),
            decay: Products::default(),
            limit: Limit::default(),
            next: None,
            emptied: false,
            newest_learned: None,
        })
    }

    pub fn window(&self) -> f64 {
        self.window
    }

    /// The ring with its edge set ([`WindowClosed`]): for a ring being
    /// built, before its first row.
    pub fn closed(mut self, closed: WindowClosed) -> Self {
        self.closed = closed;
        self
    }

    /// Set the edge, as a model's `set_window_closed` does after building
    /// (docs/PLAN.md task 196). Before the first row: what the ring has
    /// already trimmed does not come back.
    pub fn set_closed(&mut self, closed: WindowClosed) {
        self.closed = closed;
    }

    /// Which edge holds a row exactly one window old.
    pub fn edge(&self) -> WindowClosed {
        self.closed
    }

    /// The cadence the ring takes its snapshots on: the one it was given,
    /// doubled by any thinning ([`WindowBudget`]).
    pub fn cadence(&self) -> Cadence {
        Cadence {
            spacing: self.spacing,
            rows: self.every,
        }
    }

    /// Whether a row at `now`, `since` rows after the newest snapshot, takes
    /// one: its stamp `spacing` past the newest's or the rows at `every`,
    /// whichever comes first, and whatever the cadence when the newest has
    /// left the window or there is none (the module docs), by the ring's
    /// edge ([`WindowClosed`]). Both comparisons are the stamps' exact
    /// difference ([`Stamp::cmp_span`]).
    fn due(&self, since: usize, now: Stamp) -> bool {
        self.emptied
            || self.newest().is_none_or(|at| {
                since >= self.every
                    || now.cmp_span(at.stamp, self.spacing) != Ordering::Less
                    || self.closed.has_left(now, at.stamp, self.window)
            })
    }

    /// The snapshots, oldest first, each decoded: for a check or a
    /// conversion of the whole ring, not for a row.
    pub fn iter(&self) -> impl Iterator<Item = S> + '_ {
        self.ring.entries().map(|e| e.snap)
    }

    /// Every snapshot held, decoded, for a caller that must rewrite them in
    /// place -- a state converted as it is read -- and written back when the
    /// edit is dropped ([`Edit`]).
    pub fn edit(&mut self) -> Edit<'_, S> {
        let entries = self.ring.entries().collect();
        Edit {
            ring: &mut self.ring,
            entries,
        }
    }

    /// The boundary's stamp: where the last read cut the window.
    pub fn boundary_stamp(&self) -> Option<Stamp> {
        self.ring.front().map(|e| e.stamp)
    }

    /// The snapshot to subtract, and the model's clock it is referenced at,
    /// which decays it forward.
    pub fn boundary(&self) -> Option<(f64, &S)> {
        self.ring.front().map(|e| (e.clock, &e.snap))
    }

    /// The snapshot to subtract, and the factor that decays it forward to
    /// the model's `clock`, by the model's `which`-th decay: the ratio of the
    /// running product to the one the snapshot was taken at, the product of
    /// the very factors the live moments decayed by since (docs/PLAN.md task
    /// 275). A snapshot from a state saved before the products, which holds
    /// none, is decayed by `decay` over the summed clock, as it always was,
    /// so the state's first read after loading is the one it saved.
    pub fn cut(&self, clock: f64, decay: crate::Decay, which: usize) -> Option<(f64, &S)> {
        self.ring.front().map(|e| {
            let f = match (e.decay.get(which), self.decay.get(which)) {
                (Some(then), Some(now)) => now.since(then),
                _ => decay.factor(clock - e.clock),
            };
            (f, &e.snap)
        })
    }

    /// Whether the row [`Self::learn_decayed`] last placed was taken as a
    /// snapshot: what an owner keeping a record beside each snapshot
    /// ([`FirstRows`]) reads after it.
    pub(crate) fn took_last(&self) -> bool {
        self.since == 0 && self.limit.over.is_none()
    }

    /// The running product of the `which`-th decay as of the last learned
    /// row, `None` before the first or in a state saved before the products
    /// ([`Self::cut`]).
    pub(crate) fn product(&self, which: usize) -> Option<Product> {
        self.decay.get(which)
    }

    /// The newest snapshot's place, which the spacing is measured from.
    pub(crate) fn newest(&self) -> Option<At> {
        self.ring
            .back_place()
            .map(|(clock, stamp)| At { clock, stamp })
    }

    /// The next learned row's stamp, its decayed clock held exactly
    /// (docs/PLAN.md task 175), for the step that learns it to key its
    /// snapshot by and trim at ([`Self::learn`]). A step with none handed
    /// takes the model's summed clock as its stamp.
    pub fn stamp_next(&mut self, stamp: Stamp) {
        self.next = Some(stamp);
    }

    /// The place of the next learned row, `d_clock` past the model's
    /// `clock`: that clock moved on by `d_clock`, and the stamp
    /// [`Self::stamp_next`] handed, or the moved clock where none was.
    pub fn next_at(&self, clock: f64, d_clock: f64) -> At {
        let clock = clock + d_clock;
        At {
            clock,
            stamp: self.next.unwrap_or(Stamp::from(clock)),
        }
    }

    pub fn len(&self) -> usize {
        self.ring.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ring.is_empty()
    }
}

impl<S: Pack + Footprint + Clone> Snapshots<S> {
    /// Drop what can never be the boundary again: everything that has left
    /// the window at `now`, by the stamps' exact difference
    /// ([`Stamp::cmp_span`]) -- strictly older than `window`, and exactly
    /// that old under the default `closed = "right"`, where `"both"` keeps a
    /// snapshot exactly one window old ([`WindowClosed`]; docs/PLAN.md task
    /// 196). What is left at the front is the oldest snapshot inside the window,
    /// which is the boundary; [`Self::offer`] at `now` has seen to it that
    /// there is one. (A stale front did not "subtract the whole
    /// accumulator", as the comment here said: it subtracts the state before
    /// the row it precedes, which keeps that row -- review 2026-09-12, S6.)
    pub fn trim(&mut self, now: impl Into<Stamp>) {
        let now = now.into();
        while self.ring.len() > 1
            && self
                .ring
                .front()
                .is_some_and(|e| self.closed.has_left(now, e.stamp, self.window))
        {
            if let Some(bytes) = self.ring.pop_front() {
                self.limit.held = self.limit.held.saturating_sub(bytes);
            }
        }
    }

    /// Whether a read at `now` cuts the window elsewhere than at the ring's
    /// boundary: the boundary has left the window at `now`, by the ring's
    /// edge (PLAN 688). A ring a read has emptied stays empty until a row
    /// is learned, and one before its first row has nothing to cut.
    #[inline]
    pub fn moves_at(&self, now: Stamp) -> bool {
        !self.emptied
            && self
                .ring
                .front()
                .is_some_and(|e| self.closed.has_left(now, e.stamp, self.window))
    }

    /// Which snapshot a read at `now` cuts at ([`CutKey`]): the same for
    /// two reads exactly when they read the same window of the same ring.
    pub fn cut_key_at(&self, now: Stamp) -> CutKey {
        if self.emptied {
            return CutKey::EMPTIED;
        }
        if !self.moves_at(now) {
            return CutKey::UNMOVED;
        }
        let mut last_out = None;
        for (i, (_, stamp, _)) in self.ring.places().enumerate() {
            if !self.closed.has_left(now, stamp, self.window) {
                return CutKey {
                    at: i as u64,
                    then: Some(now),
                    last_out,
                    first_in: Some(stamp),
                    lam_bits: 0,
                };
            }
            last_out = Some(stamp);
        }
        CutKey {
            at: u64::MAX,
            then: Some(now),
            last_out,
            first_in: None,
            lam_bits: 0,
        }
    }

    /// Whether a read at `now` cuts where `key` says, `key` being
    /// [`Self::cut_key_at`]'s for an earlier read of this same ring, with
    /// nothing learned since: [`Self::cut_key_at`]`(now)` the same as
    /// `key`, without its walk over the snapshots. A snapshot that has left
    /// the window at a read has left it at every later one, so at a read
    /// no earlier than `key`'s the snapshots before the cut are still out,
    /// and only the two either side of it are checked. A read earlier than
    /// `key`'s is given `false`, and its caller walks the ring.
    pub fn cut_holds(&self, now: Stamp, key: &CutKey) -> bool {
        if self.emptied {
            return key.at == u64::MAX;
        }
        if !self.moves_at(now) {
            return key.at == 0;
        }
        let Some(then) = key.then else {
            return false;
        };
        let left = |s: Stamp| self.closed.has_left(now, s, self.window);
        key.at != 0
            && now.cmp_span(then, 0.0) != std::cmp::Ordering::Less
            && key.last_out.is_some_and(left)
            && key.first_in.is_none_or(|s| !left(s))
    }

    /// Whether the last read found no snapshot inside the window
    /// ([`Self::settle`]): the view is then empty, and the read withheld.
    #[inline]
    pub fn is_emptied(&self) -> bool {
        self.emptied
    }

    /// Bring the ring to a read at `now`, the stamp of the row about to be
    /// predicted (PLAN 688; TIME-RULES rule 4): drop every snapshot that has
    /// left the window there, so the boundary is the oldest snapshot inside
    /// it. Where none is inside -- every row learned has left, or a coarse
    /// cadence left no snapshot between the newest row and the edge -- the
    /// window is read as empty (PLAN 671): the ring holds one snapshot of
    /// the sums as they stand, `make`'s, which the view subtracts whole at a
    /// factor of 1, and the next learned row is snapshotted whatever the
    /// cadence ([`Self::offer`]). A coarse cadence may so read as empty a
    /// window a few rows are inside: the module's conservative direction,
    /// never a row kept past the edge. `clock` is the model's clock, where
    /// the sums stand. Whether the boundary moved, which a fit solved at the
    /// old one reads to know it is out of date.
    pub fn settle<V: Offer<S>>(
        &mut self,
        now: Stamp,
        clock: f64,
        make: impl FnOnce() -> V,
    ) -> bool {
        if !self.moves_at(now) {
            return false;
        }
        self.trim(now);
        if self.moves_at(now) {
            self.empty_with(now, clock, make);
        }
        true
    }

    /// Hold only the snapshot `make` forms of the sums as they stand, at the
    /// model's `clock`, and mark the ring emptied ([`Self::settle`]).
    fn empty_with<V: Offer<S>>(&mut self, now: Stamp, clock: f64, make: impl FnOnce() -> V) {
        while let Some(bytes) = self.ring.pop_front() {
            self.limit.held = self.limit.held.saturating_sub(bytes);
        }
        let snap = make();
        self.limit.held += snap.bytes();
        self.ring.push_offer(clock, now, self.decay, snap);
        self.emptied = true;
    }

    /// The ring a read at `now` reads, as one snapshot, for a copy of the
    /// model that a read without the step is answered from (PLAN 688): the
    /// oldest snapshot inside the window at `now`, or, where none is, the
    /// emptied ring [`Self::settle`] leaves. Equal to the ring `settle`
    /// leaves in everything a read of it reads: its boundary, its running
    /// products, its edge. No budget: a copy is read and dropped.
    pub fn cut_copy_at<V: Offer<S>>(
        &self,
        now: Stamp,
        clock: f64,
        make: impl FnOnce() -> V,
    ) -> Self {
        let mut copy = Self {
            window: self.window,
            every: self.every,
            spacing: self.spacing,
            closed: self.closed,
            since: self.since,
            ring: Ring::new(),
            decay: self.decay,
            limit: Limit::default(),
            next: None,
            emptied: self.emptied,
            newest_learned: self.newest_learned,
        };
        match self.inside_at(now).and_then(|i| self.ring.nth_entry(i)) {
            Some(e) => copy.ring.push_back(e),
            None => copy.empty_with(now, clock, make),
        }
        copy
    }

    /// The place of the snapshot a read at `now` cuts at, oldest first:
    /// the boundary where it is still inside, `None` where none is.
    fn inside_at(&self, now: Stamp) -> Option<usize> {
        if self.moves_at(now) {
            self.ring
                .places()
                .position(|(_, stamp, _)| !self.closed.has_left(now, stamp, self.window))
        } else {
            Some(0)
        }
    }

    /// [`Self::cut_copy_at`] into `into`, an earlier copy: equal to the copy
    /// `cut_copy_at` makes, the boundary cloned over the one `into` holds,
    /// so a run of copies keeps its allocations (PLAN 688's cost).
    pub fn cut_copy_into<V: Offer<S>>(
        &self,
        now: Stamp,
        clock: f64,
        make: impl FnOnce() -> V,
        into: &mut Self,
    ) {
        let Self {
            window,
            every,
            spacing,
            closed,
            since,
            ring: _,
            decay,
            limit,
            next,
            emptied,
            newest_learned,
        } = into;
        *window = self.window;
        *every = self.every;
        *spacing = self.spacing;
        *closed = self.closed;
        *since = self.since;
        *decay = self.decay;
        *limit = Limit::default();
        *next = None;
        *emptied = self.emptied;
        *newest_learned = self.newest_learned;
        match self.inside_at(now) {
            Some(0) if self.ring.front().is_some() => {
                if let Some(front) = self.ring.front() {
                    into.ring.hold_only(front);
                }
            }
            inside => {
                into.ring = Ring::new();
                match inside.and_then(|i| self.ring.nth_entry(i)) {
                    Some(e) => into.ring.push_back(e),
                    None => into.empty_with(now, clock, make),
                }
            }
        }
    }

    /// Whether [`Self::offer`] at `now` would form a snapshot: for a caller
    /// that holds work back and must finish it before the snapshot copies
    /// the state (`Marginal::step_sharded`). A refusing budget may then keep
    /// none of what it formed, and the work finished early was harmless.
    pub fn takes(&self, now: impl Into<Stamp>) -> bool {
        self.limit.over.is_none() && self.due(self.since.saturating_add(1), now.into())
    }

    /// Whether [`Self::learn`] `d_clock` past the model's `clock` would form
    /// a snapshot ([`Self::takes`] at [`Self::next_at`]).
    pub fn takes_next(&self, clock: f64, d_clock: f64) -> bool {
        self.takes(self.next_at(clock, d_clock).stamp)
    }

    /// Offer a snapshot of the state *as it stands before* the row at `at`,
    /// already decayed to that row. Taken when the cadence is due -- the
    /// row's stamp `spacing` past the newest snapshot's, or `every` rows
    /// since it, whichever comes first -- and whatever the cadence when the
    /// newest snapshot is older than the window, so the boundary is always
    /// inside it (the module docs); `make` is not called otherwise. Past a
    /// thinning budget the ring then thins; a refusing one keeps no snapshot
    /// that would cross it, and makes none after ([`WindowBudget`]).
    pub fn offer<V: Offer<S>>(&mut self, at: impl Into<At>, make: impl FnOnce() -> V) {
        let at = at.into();
        if self.emptied {
            // The snapshot a read emptied the window with holds every row
            // learned before this one, all of them outside the window at
            // that read: this row is snapshotted whatever the cadence, so
            // the boundary is the state before it (`Self::settle`).
            self.emptied = false;
            while let Some(bytes) = self.ring.pop_front() {
                self.limit.held = self.limit.held.saturating_sub(bytes);
            }
        }
        self.since = self.since.saturating_add(1);
        if self.limit.over.is_some() {
            return;
        }
        if self.due(self.since, at.stamp) {
            self.since = 0;
            let snap = make();
            let held = self.limit.held + snap.bytes();
            // The ring stops short of a refusing budget: the caller refuses
            // the run, and until it looks, the memory stays bounded.
            let refuse = matches!(
                self.limit.budget,
                Some(b @ WindowBudget::Refuse(_)) if held as f64 > b.bytes()
            );
            if refuse {
                self.limit.over = Some(held);
                return;
            }
            self.limit.held = held;
            self.ring.push_offer(at.clock, at.stamp, self.decay, snap);
            self.enforce();
        }
    }

    /// What a learned row does to the ring, `d_clock` past the model's
    /// `clock`: offer the snapshot `make` forms at the row's place
    /// ([`Self::next_at`]), move `clock` to the row, and trim at its stamp.
    /// Every windowed model's step does exactly this, before it learns the
    /// row.
    pub fn learn<V: Offer<S>>(&mut self, clock: &mut f64, d_clock: f64, make: impl FnOnce() -> V) {
        self.learn_decayed(clock, d_clock, &[], make);
    }

    /// [`Self::learn`] for a model whose moments decay by `lams` on this row,
    /// one factor per decay it reads its window with ([`Self::cut`]'s
    /// `which`): each running product takes its factor before the snapshot
    /// is offered, since the snapshot holds the state already decayed to the
    /// row. Every learned row, whatever its weight or its targets, decays
    /// the moments, and so moves the products (hard rule 9).
    pub fn learn_decayed<V: Offer<S>>(
        &mut self,
        clock: &mut f64,
        d_clock: f64,
        lams: &[f64],
        make: impl FnOnce() -> V,
    ) {
        if self.decay.len() != lams.len() {
            // The first learned row, or the first since a state saved before
            // the products: from 1. A snapshot held from before keeps none and
            // reads the summed clock (`Self::cut`).
            self.decay = Products::ones(lams.len());
        }
        self.decay.take(lams);
        let at = self.next_at(*clock, d_clock);
        self.next = None;
        self.offer(at, make);
        self.note_learned(at.stamp);
        *clock = at.clock;
        self.trim(at.stamp);
    }

    /// Keep [`Self::newest_learned`] after a row stamped `stamp` is learned
    /// in its place: the newer of it and the one before, where the newest
    /// snapshot is older than that.
    fn note_learned(&mut self, stamp: Stamp) {
        let newest = match self.newest_learned {
            Some(n) if n.cmp_span(stamp, 0.0) == Ordering::Greater => n,
            _ => stamp,
        };
        self.newest_learned = self
            .ring
            .back_place()
            .is_none_or(|(_, back)| back.cmp_span(newest, 0.0) == Ordering::Less)
            .then_some(newest);
    }

    /// Whether the row about to be learned is late (PLAN 670): the stamp
    /// handed for it ([`Self::stamp_next`]) is older than the newest
    /// snapshot's, or than the newest learned row's, as a row learned when
    /// a slow label arrives is under `label_clock`. Older than the newest
    /// learned row alone, it overtakes no snapshot: a snapshot keyed by it
    /// would hold the younger rows learned before it, and a cut there drop
    /// them early ([`Self::newest_learned`]), so it takes none, and leaves
    /// with the next snapshot's boundary. Such a row is learned by [`Self::absorb_late`], not
    /// [`Self::learn_decayed`]: a snapshot holds every row strictly older
    /// than its stamp, so the row belongs in every snapshot after it.
    /// Never in a ring a read emptied, whose next row is snapshotted
    /// whatever its stamp.
    #[inline]
    pub fn next_is_late(&self) -> bool {
        let Some(t) = self.next.filter(|_| !self.emptied) else {
            return false;
        };
        let older = |s: Stamp| t.cmp_span(s, 0.0) == Ordering::Less;
        self.ring
            .back_place()
            .is_some_and(|(_, newest)| older(newest))
            || self.newest_learned.is_some_and(older)
    }

    /// Learn a late row ([`Self::next_is_late`]) into the snapshots (PLAN
    /// 670): it takes no step, so the running products take `lams`, the
    /// factors of no step, and the sums the model keeps take the row as
    /// usual. `absorb` adds the row to each snapshot whose stamp is past
    /// the row's, handed per decay the factor the snapshot is decayed
    /// forward by ([`Self::cut`]): the row's weight in the snapshot's own
    /// frame is its weight now over that factor. So every cut holds the
    /// row exactly when the row is younger than the cut, as if it had been
    /// learned in its place, to the rounding of the order the sums took it
    /// in. On a ring that snapshots every row the row also gets a snapshot
    /// of its own, the next one's before it took the row: it holds every
    /// row older than the late one, in the next one's frame, so a cut
    /// between the two keeps it. A coarser cadence takes none, and the row
    /// leaves with the next snapshot's boundary, early by under one
    /// spacing: the direction the ring promises.
    ///
    /// A snapshot can grow as it takes the row: where one target is null and
    /// another is not, a snapshot whose targets shared a Gram takes a second.
    /// The budget counts that growth on this row, beside the row's own
    /// snapshot. A thinning ring thins on it. A refusing one it would take
    /// past its budget keeps every snapshot as it was, records the overrun
    /// and takes no row after, as [`Self::offer`] does.
    pub fn absorb_late(&mut self, lams: &[f64], mut absorb: impl FnMut(&mut S, &[f64])) -> bool {
        let Some(t) = self.next.take() else {
            return false;
        };
        if self.decay.len() != lams.len() {
            self.decay = Products::ones(lams.len());
        }
        self.decay.take(lams);
        self.since = self.since.saturating_add(1);
        if self.limit.over.is_some() {
            return false;
        }
        let stamps: Vec<Stamp> = self.ring.places().map(|(_, st, _)| st).collect();
        let keep = stamps.partition_point(|st| st.cmp_span(t, 0.0) != Ordering::Greater);
        let tie = keep > 0 && stamps[keep - 1].cmp_span(t, 0.0) == Ordering::Equal;
        let mut tail: Vec<Entry<S>> = Vec::with_capacity(stamps.len() - keep);
        for _ in keep..stamps.len() {
            tail.extend(self.ring.pop_back());
        }
        tail.reverse();
        let own = (self.every == 1 && !tie)
            .then(|| tail.first().cloned())
            .flatten()
            .map(|mut e| {
                e.stamp = t;
                e
            });
        let bytes = |tail: &[Entry<S>]| tail.iter().map(|e| e.snap.footprint()).sum::<usize>();
        let before = bytes(&tail);
        let own_bytes = own.as_ref().map_or(0, |e| e.snap.footprint());
        let refuses = |held: usize| matches!(self.limit.budget, Some(b @ WindowBudget::Refuse(_)) if held as f64 > b.bytes());
        // The snapshots as they were, kept only where the row could cross a
        // refusing budget: it at most doubles a snapshot, each Gram split in
        // two at the most.
        let kept = refuses(self.limit.held + before + own_bytes).then(|| tail.clone());
        #[cfg(test)]
        if kept.is_some() {
            KEPT.set(KEPT.get() + 1);
        }
        let mut fs = vec![1.0; lams.len()];
        for e in &mut tail {
            for (i, f) in fs.iter_mut().enumerate() {
                *f = match (e.decay.get(i), self.decay.get(i)) {
                    (Some(then), Some(now)) => now.since(then),
                    _ => 1.0,
                };
            }
            absorb(&mut e.snap, &fs);
        }
        let after = bytes(&tail);
        debug_assert!(
            after <= 2 * before,
            "a row more than doubled the snapshots after it: {before} to {after} bytes"
        );
        let held = (self.limit.held + after + own_bytes).saturating_sub(before);
        if let Some(tail) = kept.filter(|_| refuses(held)) {
            self.limit.over = Some(held);
            for e in tail {
                self.ring.push_back(e);
            }
            return false;
        }
        self.limit.held = held;
        let took = own.is_some();
        for e in own.into_iter().chain(tail) {
            self.ring.push_back(e);
        }
        self.enforce();
        took
    }

    /// Bound the ring ([`WindowBudget`]), `None` for no bound. A ring already
    /// past the new budget thins, or records its overrun, at once.
    pub fn set_budget(&mut self, budget: Option<WindowBudget>) {
        self.limit = Limit {
            budget,
            over: None,
            held: self.bytes(),
        };
        self.enforce();
    }

    /// [`WindowShadow::could_refuse`] of this ring's shadow, without forming
    /// it: whether `rows` learned rows could take the ring past a refusing
    /// budget, each snapshot to come `snapshot` bytes, the model's own as it
    /// stands.
    pub fn could_refuse(&self, rows: usize, snapshot: usize) -> bool {
        self.limit.could_refuse(rows, snapshot)
    }

    /// `most`, the most bytes a snapshot of the model can reach on the rows
    /// asked about, where some snapshot is or would be formed smaller (`now`
    /// bytes) and `rows` learned rows at that size could take the ring past
    /// a refusing budget ([`crate::OnlineModel::window_could_outgrow`]).
    pub fn could_outgrow(&self, rows: usize, now: usize, most: usize) -> Option<usize> {
        let grown = self.ring.len().saturating_mul(most);
        if now >= most && self.limit.held >= grown {
            return None;
        }
        let limit = Limit {
            held: grown,
            ..self.limit.clone()
        };
        limit.could_refuse(rows, most).then_some(most)
    }

    /// A refusing budget's overrun: the bytes the ring reached, and the
    /// cadence it reached them at (`window_every` and
    /// `max_rows_between_snapshots`, doubled by any thinning), which the
    /// caller's refusal names.
    pub fn over_budget(&self) -> Option<(usize, Cadence)> {
        self.limit.over.map(|bytes| (bytes, self.cadence()))
    }

    /// The bytes the ring's snapshots hold.
    pub fn bytes(&self) -> usize {
        self.ring.footprint()
    }

    fn enforce(&mut self) {
        let Some(budget) = self.limit.budget else {
            return;
        };
        let limit = budget.bytes();
        if self.limit.held as f64 <= limit {
            return;
        }
        match budget {
            // Only a ring given a budget it is already past gets here: a
            // snapshot that would cross one is turned away in `offer`.
            WindowBudget::Refuse(_) => self.limit.over = Some(self.limit.held),
            WindowBudget::Thin(_) => {
                // Keep the newest and every second one before it, and take
                // them half as often, until the ring fits: whichever of the
                // clock spacing and the row cap is in force doubles, both
                // where both are (none stays none, and every row is a cap
                // of one). The front snapshot is the boundary, so losing it
                // moves the boundary later: the window drops more rows, and
                // never keeps an older one. The newest stays, and the clock
                // spacing is measured from it.
                while self.limit.held as f64 > limit && self.ring.len() > 1 {
                    self.ring.keep_alternate();
                    self.every = self.every.saturating_mul(2);
                    self.spacing *= 2.0;
                    self.limit.held = self.bytes();
                }
            }
        }
    }
}

/// The smallest remainder, relative to the weight it was subtracted from, that
/// is still something. The window's weight is `W - f·W_u`, a difference of two
/// positives that are equal in exact arithmetic when every row of the history
/// has aged out -- and in `f64` then comes out at about `±W·1e-16`, not 0. A
/// positive crumb that size would pass as "a window with rows in it" and turn
/// every mean divided by it into noise, so anything below this fraction is an
/// empty window (review 2026-09-12, C2: "clamp the truncated weight at 0
/// before the test"). A genuine window never gets near it: its newest row
/// alone carries weight 1 against a history of at most `1/(1 - lam^d)` for
/// rows `d` apart, about `1.44 · half_life / d`, which reaches `1e12` only
/// with a trillion unit rows to a half-life.
pub const EMPTY_FRACTION: f64 = 1e-12;

/// An [`EwCov`]'s data, decayed to the clock of the row it precedes. Means and
/// centred co-moments do not move under decay; only the two weight sums do,
/// which is why a snapshot is this and not a whole accumulator.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct Moments {
    pub w: f64,
    pub m: Vec<f64>,
    /// The co-moments, as the accumulator keeps them: their lower triangle,
    /// written whole, mirrored ([`crate::LowerTriangle`]).
    pub c: crate::LowerTriangle,
    /// The accumulator's count of learned rows when the snapshot was taken:
    /// the first learned row inside the window is the next one, which a
    /// held slot's run must have started at or before (`crate::Runs`).
    /// `None` in a snapshot written before it, which then holds nothing.
    #[serde(default)]
    pub rows: Option<u64>,
    /// The Kish sum, where the accumulator keeps one; skipped when absent
    /// (no model writes one today: `EwCov::new` starts `q_sum` at
    /// `Some(0)`). A state is read by name, so where it sits does not matter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub q: Option<f64>,
    /// What the Kish sum's adds left out ([`EwCov::q_lo`]), where the
    /// accumulator keeps it and the snapshot is not decayed: with it a
    /// window without decay reads its own sum exactly
    /// ([`crate::sqsum::window_q`]). `None`, and not written, otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ql: Option<f64>,
    /// The first row's share of the weight, which a precision prior is
    /// scaled by ([`EwCov::precision_scale`]), in the sums of a window kept
    /// as [`Stacks`] over an accumulator with one. `None`, and not written,
    /// otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prior: Option<f64>,
}

crate::clone_fields!(Moments {
    w,
    m,
    c,
    rows,
    q,
    ql,
    prior
});

impl Moments {
    /// The accumulator as it stands, decayed by `lam` -- what the snapshot
    /// before the row at `t` must hold for `t` to be retained when it is
    /// subtracted.
    pub fn of(cov: &EwCov, lam: f64) -> Self {
        Self {
            w: cov.n_eff() * lam,
            q: cov.q_sum().map(|q| q * lam * lam),
            ql: if lam == 1.0 { cov.q_lo() } else { None },
            m: cov.means().to_vec(),
            c: cov.comoments().clone(),
            rows: Some(cov.rows_learned()),
            prior: None,
        }
    }

    /// Take a row learned late into this snapshot (PLAN 670;
    /// [`Snapshots::absorb_late`]): `x` at weight `w` in the snapshot's own
    /// frame, with no step of decay, as [`EwCov::update`] takes a row --
    /// the co-moments `C' = a C + a b d dᵀ` from the deviation `d = x - m`
    /// against the old mean, the mean `m' = m + b d`, with `a = W/(W + w)`,
    /// `b = w/(W + w)` -- and the row counted, and its weight squared in
    /// the Kish sum. A row of weight 0 changes nothing.
    pub fn absorb(&mut self, x: &[f64], w: f64) {
        if w <= 0.0 || w.is_nan() || x.len() != self.m.len() {
            return;
        }
        self.fill();
        let w_new = self.w + w;
        let (a, b) = (self.w / w_new, w / w_new);
        // The row is not the first unless it is the only one.
        self.prior = self.prior.map(|s| if a > 0.0 { a * s } else { 1.0 });
        let d: Vec<f64> = x.iter().zip(&self.m).map(|(xi, mi)| xi - mi).collect();
        absorb_rank_one(self.c.packed_mut(), &d, a, b);
        for (mi, di) in self.m.iter_mut().zip(&d) {
            *mi += b * di;
        }
        self.w = w_new;
        self.rows = self.rows.map(|r| r + 1);
        absorb_square(&mut self.q, &mut self.ql, w);
    }

    /// Whether `cov` has learned a row of positive weight since this
    /// snapshot of it: what a window from here holds, counted exactly where
    /// the weights' difference is a remainder of rounding (docs/PLAN.md task
    /// 217). A snapshot with no count, from before it, reads as holding
    /// rows, and the weights decide as they did.
    pub fn holds_rows(&self, cov: &EwCov) -> bool {
        self.rows.is_none_or(|r| cov.rows_learned() > r)
    }

    /// Whether a snapshot is of an accumulator over `k` slots, with a weight
    /// a subtraction can read: what a restored window must hold before
    /// [`truncated`] indexes `m[i]` and `c[i * k + j]` (review 2026-10-06,
    /// CB2).
    pub fn has_shape(&self, k: usize) -> bool {
        self.m.len() == k
            && k.checked_mul(k) == Some(self.c.len())
            && self.w.is_finite()
            && self.w >= 0.0
            && self.ql.is_none_or(f64::is_finite)
    }

    /// Whether the snapshot's low part of its Kish sum is one the live
    /// accumulator's can be read against (PLAN 778): none, or one beside a
    /// live sum that keeps its own. A low part is kept from the row the live
    /// sum starts one, so a snapshot that holds one beside a live sum that
    /// holds none was not written by a stream.
    pub fn low_part_follows(&self, live: Option<f64>) -> bool {
        self.ql.is_none() || live.is_some()
    }
}

crate::pack_fields!(Moments {
    w,
    m,
    c,
    rows,
    q,
    ql,
    prior
});

/// The bytes a snapshot's low part of its Kish sum takes, where it keeps
/// one.
#[inline]
pub(crate) fn lo_bytes(kept: bool) -> usize {
    if kept { std::mem::size_of::<f64>() } else { 0 }
}

/// A late row's square taken into a snapshot's Kish sum, with its low part
/// where the snapshot keeps one ([`Moments::ql`]).
fn absorb_square(q: &mut Option<f64>, ql: &mut Option<f64>, w: f64) {
    match (q.as_mut(), ql.as_mut()) {
        (Some(q), Some(lo)) => crate::sqsum::add_pair_plain(q, lo, 1.0, w),
        (Some(q), None) => *q += w * w,
        (None, _) => {}
    }
}

/// [`Moments::of`] as a view: the words it writes, written straight from the
/// accumulator, so a window's ring copies its co-moments once
/// ([`Offer`]).
#[derive(Clone, Copy)]
pub struct MomentsOf<'a> {
    pub cov: &'a EwCov,
    pub lam: f64,
}

impl Offer<Moments> for MomentsOf<'_> {
    fn bytes(&self) -> usize {
        3 * std::mem::size_of::<f64>()
            + floats(self.cov.means())
            + matrix(self.cov.comoments())
            + lo_bytes(self.lam == 1.0 && self.cov.q_lo().is_some())
    }

    fn write(&self, out: &mut Packer) {
        let (cov, lam) = (self.cov, self.lam);
        // `Moments`' fields in their order: `w`, `m`, `c`, `rows`, `q`.
        (cov.n_eff() * lam).pack(out);
        out.dim(cov.means().len());
        out.f64s(cov.means());
        cov.comoments().pack(out);
        Some(cov.rows_learned()).pack(out);
        cov.q_sum().map(|q| q * lam * lam).pack(out);
        (if lam == 1.0 { cov.q_lo() } else { None }).pack(out);
        None::<f64>.pack(out);
    }

    fn into_snapshot(self) -> Moments {
        Moments::of(self.cov, self.lam)
    }
}

impl Footprint for Moments {
    fn footprint(&self) -> usize {
        // The weight, the row count and the second weight sum, and the two
        // vectors.
        // A row alone, kept without the co-moments that are all 0, counts
        // as the sums it becomes ([`Stacks`]).
        let k = self.m.len();
        (3 + k + k * k) * std::mem::size_of::<f64>()
            + lo_bytes(self.ql.is_some())
            + lo_bytes(self.prior.is_some())
    }
}

/// `cov` with everything before the row the snapshot precedes removed:
/// `A(t) - f·A(u)`, in the mean form the accumulator stores. That row, at
/// the snapshot's clock `u`, and every row after it are kept (the module
/// docs say why the boundary is drawn there).
///
/// `None` when the window holds no weight: a boundary that is the whole
/// accumulator, every row since it of weight 0, as rows of weight 0 after a
/// clock gap longer than the window are. A gap alone does not empty it: the
/// row after a gap reads the window before its own decay (hard rule 8), as
/// the previous row left it, and is inside the window from then on. The
/// caller reports nothing rather than dividing by zero (hard rule 9).
///
/// **Centred, never through raw moments.** With `W` the live weight, `W_u` the
/// snapshot's weight decayed forward and `W_R = W - W_u` what the window
/// keeps, the pooling identity for two sets of weighted moments,
///
/// ```text
/// W·C = W_R·C_R + W_u·C_u + (W_u·W / W_R)·(m_u - m)(m_u - m)ᵀ
/// ```
///
/// solved for the remainder gives `C_R`, and `m_R = m - (W_u/W_R)·(m_u - m)`.
/// Every term is a centred moment or a difference of two means, so nothing is
/// ever the size of `m²`: the window keeps its precision at any offset. The
/// earlier form went back through `E[x x'] = C + m m'`, subtracted, and
/// re-centred, which at a level of `1e8` and unit variance left the windowed
/// variance with a resolution of about 2 -- nothing (review 2026-09-12, C17;
/// `tests/test_second_opinion.py` holds it to `numpy.cov` at that offset).
///
/// What precision remains to lose is the fraction discarded: the result is a
/// difference of positives of size `C`, so it is negligible at `window =
/// 3·half-life`, where the correction is an eighth, and worse as the window
/// shortens toward the half-life.
///
/// **A variance no larger than the subtraction's rounding is no spread**
/// (review 2026-09-27, G5; docs/PLAN.md task 217). It carries no digit of
/// the window's spread, so it is read as 0, and its co-moments with it. The
/// rounding has two parts:
///
/// ```text
/// 64 ε (g·C + ratio·C_u)                  the terms' own
/// 64 ε ratio·g·|d|·(|m| + |m_u|)          the level's
/// ```
///
/// The terms' own is `ε` of what is subtracted. Rows far outside the window
/// that dominate the live accumulator, such as a feature at `1e100` before
/// the window or a row of weight `1e100` inside it, leave a remainder of
/// `1e84` against a spread of `1e-99`. The level's comes from `d = m_u − m`,
/// a difference of two means each rounded at the level: the snapshot keeps
/// no low parts. So `d` is off by about `ε·(|m| + |m_u|)`, and `ratio·g·d²`
/// by twice `ratio·g·|d|` times that. This grows with the level times the
/// means' difference, not with the level squared. A bound on the raw
/// second moments, `ε·(m² + C)`, the rounding of `E[x²] − m²`, is that
/// earlier form's and not this one's: it read a window of unit variance at
/// `1e8` as none (`a_window_keeps_its_precision_at_a_large_offset`, 0
/// against 0.349), and moved 48 of 120 ordinary windowed fits by up to 3.8
/// times their spread. Measured where a row of weight `1e100` left a window
/// of 7 at a level of 1,000 (docs/PLAN.md task 209's stream), the
/// remainders were 6.8e-15 and 1.0e-14 against spreads near 1e-106. The
/// terms' bound was 6.7e-17 and 9.1e-16 and the level's 2.5e-12 and
/// 9.2e-12; at `1e8`, 1.3e-9 against a level's bound of 9.2e-7. Read as
/// spread, they set a windowed `ewridge`'s slope at -6.6e41 and drove a
/// windowed `lasso` to `inf`. Read as none, every level reads what level 0
/// does, to the bit, and the 120 ordinary fits do not move.
pub fn truncated(cov: &EwCov, old: &Moments, f: f64) -> Option<EwCov> {
    let mut work = TruncWork::default();
    let (w, q) = truncated_parts(cov, old, f, &mut work)?;
    let mut out = cov.clone();
    out.set_moments_packed(&work.mean, &work.cen, w, q);
    out.drop_square_lo();
    out.scale_prior_to_window_of(cov, Some(f));
    Some(out)
}

/// The buffers [`truncated_into`] and [`truncated_diag_into`] form a
/// window's moments in, kept by their owner between rows: the means'
/// difference, the window's means and co-moments, and which variances the
/// subtraction cannot resolve. Scratch, not state: each is written in full
/// before it is read.
#[derive(Debug, Clone, Default)]
pub struct TruncWork {
    d: Vec<f64>,
    mean: Vec<f64>,
    cen: Vec<f64>,
    unresolved: Vec<bool>,
}

impl PartialEq for TruncWork {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// `buf` holding `n` numbers, whatever they are: its length set only where
/// it differs, so a buffer kept at its length is not written.
fn sized<T: Copy + Default>(buf: &mut Vec<T>, n: usize) -> &mut [T] {
    if buf.len() != n {
        buf.clear();
        buf.resize(n, T::default());
    }
    buf
}

/// [`truncated`] into `out`, with nothing allocated once `out` and `work`
/// have their sizes: `out` is left as `cov.clone()` with the window's
/// moments set, to the bit and field for field, and `true` returned; or,
/// where `truncated` is `None`, `out` is not touched and `false` returned.
/// What a model that reads its window on every row keeps its view in: the
/// clone and the four vectors made and dropped a row were 11 allocations of
/// a windowed `ew_cov`'s 11, and 22 of a windowed two-class `ew_class`'s 23,
/// at four features.
pub fn truncated_into(
    cov: &EwCov,
    old: &Moments,
    f: f64,
    out: &mut EwCov,
    work: &mut TruncWork,
) -> bool {
    match truncated_parts(cov, old, f, work) {
        Some((w, q)) => {
            out.set_window_of(cov, &work.mean, &work.cen, w, q, Some(f));
            true
        }
        None => false,
    }
}

/// A model's scratch kept between rows or solves, such as a window's view
/// it writes over each time, boxed and made on first use: a model that
/// never reads one holds a null pointer, and taking it out to lend it while
/// the model is borrowed moves the pointer, not the scratch (moved whole,
/// an `ew_cov` row copied the view in and out of the model: 18% more
/// instructions a row at four features on arm64, with no window to read).
/// Not state, so it is never
/// serialized (`#[serde(skip)]` beside it), a copy is empty, any two
/// compare equal, and it shows nothing of itself in `Debug`.
pub(crate) struct Kept<T>(Option<Box<T>>);

impl<T> Default for Kept<T> {
    fn default() -> Self {
        Self(None)
    }
}

impl<T: Default> Kept<T> {
    /// The scratch, made the first time.
    pub(crate) fn get(&mut self) -> &mut T {
        self.0.get_or_insert_with(Box::default)
    }

    /// The scratch taken out, leaving none, to be handed back by
    /// [`Self::put`]: empty before its first use.
    pub(crate) fn take(&mut self) -> Kept<T> {
        Kept(self.0.take())
    }

    /// Hand back what [`Self::take`] took.
    pub(crate) fn put(&mut self, kept: Kept<T>) {
        self.0 = kept.0;
    }
}

impl<T> Clone for Kept<T> {
    fn clone(&self) -> Self {
        Self(None)
    }

    /// Scratch, not state: the destination keeps its own to write over.
    fn clone_from(&mut self, _: &Self) {}
}

impl<T> PartialEq for Kept<T> {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl<T> std::fmt::Debug for Kept<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Kept")
    }
}

/// `out` as `cov` holding nothing -- no weight, zero means and co-moments,
/// `q` the Kish sum -- with nothing allocated once `out` has its size: what
/// a reader whose window holds no row reads, `cov.clone()` with
/// `set_moments` of zeros, field for field. `work` lends its buffers to the
/// zeros.
pub fn emptied_into(cov: &EwCov, q: Option<f64>, out: &mut EwCov, work: &mut TruncWork) {
    let k = cov.k();
    sized(&mut work.mean, k).fill(0.0);
    sized(&mut work.cen, crate::ewcov::row_at(k)).fill(0.0);
    out.set_window_of(cov, &work.mean, &work.cen, 0.0, q, None);
}

/// [`truncated`]'s arithmetic into `work.mean` and `work.cen` (the window's
/// means and packed co-moments), returning its weight and Kish sum; `None`
/// where the window holds no weight.
fn truncated_parts(
    cov: &EwCov,
    old: &Moments,
    f: f64,
    work: &mut TruncWork,
) -> Option<(f64, Option<f64>)> {
    let k = cov.k();
    let w_now = cov.n_eff();
    let w_old = f * old.w;
    let w = w_now - w_old;
    if w <= EMPTY_FRACTION * w_now || !w.is_finite() || !old.holds_rows(cov) {
        return None;
    }
    // `ratio = W_u / W_R` and `g = W / W_R`, so `C_R = g·C - ratio·C_u -
    // ratio·g·d dᵀ` with `d = m_u - m`.
    let (ratio, g) = (w_old / w, w_now / w);
    let TruncWork {
        d,
        mean,
        cen,
        unresolved,
    } = work;
    let d = sized(d, k);
    for (i, di) in d.iter_mut().enumerate() {
        *di = old.m[i] - cov.mean(i);
    }
    let mean = sized(mean, k);
    for (i, mi) in mean.iter_mut().enumerate() {
        *mi = cov.mean(i) - ratio * d[i];
    }
    // The lower triangles alone: both matrices keep no other
    // ([`crate::LowerTriangle`]), and `set_moments` reads no other. Every
    // entry of `cen` is written below.
    let (c_now, c_old) = (cov.comoments().packed(), old.c.packed());
    let cen = sized(cen, c_now.len());
    let unresolved = sized(unresolved, k);
    for i in 0..k {
        let at = crate::ewcov::row_at(i);
        for j in 0..=i {
            let ij = at + j;
            cen[ij] = g * c_now[ij] - ratio * c_old[ij] - ratio * g * d[i] * d[j];
        }
        // What is left to lose is a difference of positives; a variance it
        // takes a hair below zero is zero (review V3), and one that is not a
        // number stays one: `max(0.0)` read a NaN as no spread (review
        // round 4, CB7; task 182's rule).
        let ii = at + i;
        cen[ii] = crate::solve::clamp_rounding(cen[ii]);
        // And a variance no larger than the subtraction's rounding carries
        // no digit of the window's spread (the doc comment has the bound and
        // the measurements): read as no spread, as a held feature is below.
        // On a window over ordinary rows the variance is many orders above
        // it. The third term's own rounding, `ε·ratio·g·d²`, needs no place:
        // the variance kept is `g·C − ratio·C_u − ratio·g·d² ≥ 0`, so that
        // term is at most `g·C`, and leaving it out moves the bound by a
        // factor of two at most, inside the 64 (and a bound no test could
        // hold that term to, the mutants of 2026-09-27 showed). Its
        // rounding through `d`, the means' at the level, does (task 217).
        let terms = g * c_now[ii] + ratio * c_old[ii];
        let level = ratio * g * d[i].abs() * (cov.mean(i).abs() + old.m[i].abs());
        unresolved[i] = cen[ii] <= rounding_floor(terms + level);
    }
    for i in (0..k).filter(|&i| unresolved[i]) {
        no_spread(cen, k, i);
    }
    // A feature that held one value over every row inside the window has no
    // spread there, and the subtraction cannot say so: it leaves a remainder
    // that grows with the level and with the rows since the boundary, up to
    // half the terms that cancelled (docs/PLAN.md task 94). Its run can,
    // when it started at or before the first learned row inside the window,
    // the one after the snapshot's count. (The run's decayed weight against
    // the window's, equal in exact arithmetic, drifted past a tolerance of
    // 1e-12 under a long window and a long half-life: review 2026-09-25.)
    if let Some(rows) = old.rows {
        for (i, m) in mean.iter_mut().enumerate() {
            if let Some(value) = cov.held_from(i, rows + 1) {
                *m = value;
                no_spread(cen, k, i);
            }
        }
    }
    // Kish's sum inside the window, `Q − f²·Q_u`, a remainder that keeps no
    // digit once the window's squared weights are within a rounding of the
    // history's -- a window of light rows, or a row far heavier than the
    // window's gone from it. It read 10.75 against 11 with the window's rows
    // at 1e-6 (review 2026-10-05, CE6b; CE6's rule in `marginal`). There the
    // view carries the sum whose Kish size is the window's count of rows,
    // which the weight's subtraction keeps its digits for, and 0 (no size)
    // in a snapshot with no count (`crate::sqsum::window_sum`; PLAN 778).
    let q = match (cov.q_sum(), old.q) {
        (Some(q_now), Some(q_then)) => {
            let rows = old.rows.map(|r| cov.rows_learned().saturating_sub(r));
            Some(crate::sqsum::window_sum(
                w,
                crate::sqsum::window_q(q_now, cov.q_lo(), q_then, old.ql, f, rows),
                cov.rows_learned(),
                old.rows,
            ))
        }
        _ => None,
    };
    Some((w, q))
}

#[cfg(test)]
thread_local! {
    /// How often [`stamp_slot`] searched, rather than answer "the back".
    static SLOT_SEARCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Where a row stamped `key` goes among a window's rows kept oldest first
/// by `stamps`: after every row not younger than it. The back, but for a
/// row learned after rows younger than it (PLAN 670), which the window
/// keeps and lets go by its own time.
pub(crate) fn stamp_slot(stamps: &std::collections::VecDeque<Stamp>, key: Stamp) -> usize {
    match stamps.back() {
        Some(&last) if key.cmp_span(last, 0.0) == Ordering::Less => {
            #[cfg(test)]
            SLOT_SEARCHES.with(|c| c.set(c.get() + 1));
            stamps.partition_point(|&s| s.cmp_span(key, 0.0) != Ordering::Greater)
        }
        _ => stamps.len(),
    }
}

/// `vals` into `dq` from position `at` on, in order: a pushed run at the
/// back, an inserted one elsewhere ([`stamp_slot`]).
pub(crate) fn insert_run<T>(
    dq: &mut std::collections::VecDeque<T>,
    at: usize,
    vals: impl IntoIterator<Item = T>,
) {
    if at >= dq.len() {
        dq.extend(vals);
    } else {
        for (i, v) in vals.into_iter().enumerate() {
            dq.insert(at + i, v);
        }
    }
}

/// `C' = a C + a b d dᵀ` on a packed lower triangle over `d.len()`
/// features: a late row's step into a snapshot ([`Moments::absorb`]).
pub(crate) fn absorb_rank_one(c: &mut [f64], d: &[f64], a: f64, b: f64) {
    let ab = a * b;
    let mut at = 0;
    for (i, &di) in d.iter().enumerate() {
        for &dj in &d[..=i] {
            if let Some(cij) = c.get_mut(at) {
                *cij = a * *cij + ab * di * dj;
            }
            at += 1;
        }
    }
}

/// Feature `i`'s row and column of the packed lower triangle `c`, over `k`
/// features, set to 0: no spread, and no co-moment with any other.
fn no_spread(c: &mut [f64], k: usize, i: usize) {
    for j in 0..k {
        c[crate::ewcov::row_at(i.max(j)) + i.min(j)] = 0.0;
    }
}

/// One accumulator's first learned row after each snapshot of its window
/// that the ring holds: the snapshot's count of the accumulator's learned
/// rows, that row's weight, and the window's running decay product at it.
/// A window's precision prior is that row's weight decayed to now, as a
/// fresh accumulator fed the window's rows starts its prior at its own first
/// row's weight ([`FirstRows::prior`]); a unit row read the prior at a
/// stream's scale, so a weight column times a constant moved the window's
/// ridge against its moments (review 584, M11-1). One record per distinct
/// count, so at most one per snapshot: bounded by the ring.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FirstRows(std::collections::VecDeque<FirstRow>);

/// [`FirstRows`]' record: `w` 0 until the row is learned.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FirstRow {
    rows: u64,
    w: f64,
    at: Product,
}

impl FirstRows {
    /// A snapshot was taken while the accumulator had learned `rows` rows.
    pub(crate) fn snapshot(&mut self, rows: u64) {
        if self.0.back().is_none_or(|e| e.rows != rows) {
            self.0.push_back(FirstRow {
                rows,
                w: 0.0,
                at: Product::ONE,
            });
        }
    }

    /// The accumulator learned its `rows`-th row, of weight `w`, the
    /// window's decay product at it `at`.
    pub(crate) fn learned(&mut self, rows: u64, w: f64, at: Product) {
        if let Some(e) = self.0.back_mut()
            && e.rows + 1 == rows
            && e.w == 0.0
        {
            e.w = w;
            e.at = at;
        }
    }

    /// A late row taken into every snapshot whose count was `from` or more
    /// (PLAN 670; [`Snapshots::absorb_late`]): those counts move up by one,
    /// so each record still names its snapshot, and where the ring gave the
    /// row a snapshot of its own, counted `from`, that snapshot's first row
    /// is the late row, of weight `w` at the decay product `at`.
    pub(crate) fn absorb_late(&mut self, from: Option<u64>, own: Option<(f64, Product)>) {
        let Some(from) = from else {
            return;
        };
        let mut at = self.0.len();
        while at > 0 && self.0[at - 1].rows >= from {
            at -= 1;
            self.0[at].rows += 1;
        }
        if let Some((w, p)) = own
            && (at == 0 || self.0[at - 1].rows != from)
        {
            self.0.insert(
                at,
                FirstRow {
                    rows: from,
                    w,
                    at: p,
                },
            );
        }
    }

    /// The records before the window's boundary, a snapshot whose count was
    /// `rows`, forgotten.
    pub(crate) fn trim(&mut self, rows: u64) {
        while self.0.front().is_some_and(|e| e.rows < rows) {
            self.0.pop_front();
        }
    }

    /// The precision prior's weight in sum form for a window whose boundary
    /// is the snapshot whose count was `rows`: the first learned row's weight
    /// after it, decayed to the product `now`. `None` where no record is
    /// kept for it or its row is not yet learned.
    pub(crate) fn prior(&self, rows: u64, now: Product) -> Option<f64> {
        let e = self.0.iter().find(|e| e.rows == rows)?;
        let v = e.w * now.since(e.at);
        (e.w > 0.0 && v.is_finite()).then_some(v)
    }

    /// The records held.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }
}

impl Footprint for FirstRows {
    fn footprint(&self) -> usize {
        self.0.len() * std::mem::size_of::<FirstRow>()
    }
}

/// An [`EwCovDiag`]'s data, decayed to the clock of the row it precedes: a
/// [`Moments`] whose co-moments are their diagonal alone, for an owner that
/// keeps no other ([`EwCovDiag`]'s module says which).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagMoments {
    pub w: f64,
    pub m: Vec<f64>,
    /// The centred second moments, `C_ii`, length `k`.
    pub v: Vec<f64>,
    /// The accumulator's count of learned rows, as [`Moments::rows`].
    pub rows: Option<u64>,
    /// The Kish sum, where the accumulator keeps one.
    pub q: Option<f64>,
    /// Its low part, as [`Moments::ql`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ql: Option<f64>,
}

impl DiagMoments {
    /// [`Moments::of`], for a diagonal accumulator.
    pub fn of(cov: &EwCovDiag, lam: f64) -> Self {
        Self {
            w: cov.n_eff() * lam,
            q: cov.q_sum().map(|q| q * lam * lam),
            ql: if lam == 1.0 { cov.q_lo() } else { None },
            m: cov.means().to_vec(),
            v: cov.comoments().to_vec(),
            rows: Some(cov.rows_learned()),
        }
    }

    /// [`Moments::absorb`] on the diagonal alone (PLAN 670).
    pub fn absorb(&mut self, x: &[f64], w: f64) {
        if w <= 0.0 || w.is_nan() || x.len() != self.m.len() {
            return;
        }
        let w_new = self.w + w;
        let (a, b) = (self.w / w_new, w / w_new);
        for ((mi, vi), &xi) in self.m.iter_mut().zip(self.v.iter_mut()).zip(x) {
            let d = xi - *mi;
            *vi = a * *vi + a * b * d * d;
            *mi += b * d;
        }
        self.w = w_new;
        self.rows = self.rows.map(|r| r + 1);
        absorb_square(&mut self.q, &mut self.ql, w);
    }

    /// `old`'s diagonal: a snapshot taken when a diagonal owner kept whole
    /// matrices, as it loads.
    pub fn of_full(old: &Moments) -> Self {
        let k = old.m.len();
        Self {
            w: old.w,
            m: old.m.clone(),
            v: (0..k).map(|i| old.c.get(k, i, i)).collect(),
            rows: old.rows,
            q: old.q,
            ql: old.ql,
        }
    }

    /// [`Moments::holds_rows`].
    pub fn holds_rows(&self, cov: &EwCovDiag) -> bool {
        self.rows.is_none_or(|r| cov.rows_learned() > r)
    }

    /// [`Moments::has_shape`].
    pub fn has_shape(&self, k: usize) -> bool {
        self.m.len() == k
            && self.v.len() == k
            && self.w.is_finite()
            && self.w >= 0.0
            && self.ql.is_none_or(f64::is_finite)
    }

    /// [`Moments::low_part_follows`].
    pub fn low_part_follows(&self, live: Option<f64>) -> bool {
        self.ql.is_none() || live.is_some()
    }
}

crate::pack_fields!(DiagMoments {
    w,
    m,
    v,
    rows,
    q,
    ql
});

/// [`DiagMoments::of`] as a view ([`Offer`]), as [`MomentsOf`] is
/// [`Moments::of`]'s.
#[derive(Clone, Copy)]
pub struct DiagMomentsOf<'a> {
    pub cov: &'a EwCovDiag,
    pub lam: f64,
}

impl Offer<DiagMoments> for DiagMomentsOf<'_> {
    fn bytes(&self) -> usize {
        3 * std::mem::size_of::<f64>()
            + floats(self.cov.means())
            + floats(self.cov.comoments())
            + lo_bytes(self.lam == 1.0 && self.cov.q_lo().is_some())
    }

    fn write(&self, out: &mut Packer) {
        let (cov, lam) = (self.cov, self.lam);
        // `DiagMoments`' fields in their order: `w`, `m`, `v`, `rows`, `q`.
        (cov.n_eff() * lam).pack(out);
        out.dim(cov.means().len());
        out.f64s(cov.means());
        out.dim(cov.comoments().len());
        out.f64s(cov.comoments());
        Some(cov.rows_learned()).pack(out);
        cov.q_sum().map(|q| q * lam * lam).pack(out);
        (if lam == 1.0 { cov.q_lo() } else { None }).pack(out);
    }

    fn into_snapshot(self) -> DiagMoments {
        DiagMoments::of(self.cov, self.lam)
    }
}

impl Footprint for DiagMoments {
    fn footprint(&self) -> usize {
        3 * std::mem::size_of::<f64>()
            + floats(&self.m)
            + floats(&self.v)
            + lo_bytes(self.ql.is_some())
    }
}

/// [`truncated`] for a diagonal accumulator: its arithmetic, entry for
/// entry, on the `C_ii` alone. Each of `truncated`'s diagonal entries reads
/// no other -- `g·C_ii − ratio·C_u,ii − ratio·g·dᵢ·dᵢ`, clamped, read as no
/// spread below the subtraction's rounding or where the feature held one
/// value -- so this is that function's diagonal to the bit
/// (`window::tests`' `the_diagonal_window_is_the_full_ones_diagonal`).
pub fn truncated_diag(cov: &EwCovDiag, old: &DiagMoments, f: f64) -> Option<EwCovDiag> {
    let mut work = TruncWork::default();
    let (w, q) = truncated_diag_parts(cov, old, f, &mut work)?;
    let mut out = cov.clone();
    out.set_moments(&work.mean, &work.cen, w, q);
    out.drop_square_lo();
    out.scale_prior_to_window_of(cov, Some(f));
    Some(out)
}

/// [`truncated_diag`] into `out`, as [`truncated_into`] is [`truncated`]'s.
pub fn truncated_diag_into(
    cov: &EwCovDiag,
    old: &DiagMoments,
    f: f64,
    out: &mut EwCovDiag,
    work: &mut TruncWork,
) -> bool {
    match truncated_diag_parts(cov, old, f, work) {
        Some((w, q)) => {
            out.set_window_of(cov, &work.mean, &work.cen, w, q, Some(f));
            true
        }
        None => false,
    }
}

/// [`emptied_into`] for a diagonal accumulator.
pub fn emptied_diag_into(
    cov: &EwCovDiag,
    q: Option<f64>,
    out: &mut EwCovDiag,
    work: &mut TruncWork,
) {
    let k = cov.k();
    sized(&mut work.mean, k).fill(0.0);
    sized(&mut work.cen, k).fill(0.0);
    out.set_window_of(cov, &work.mean, &work.cen, 0.0, q, None);
}

/// [`truncated_diag`]'s arithmetic into `work.mean` and `work.cen` (the
/// window's means and variances), as [`truncated_parts`].
fn truncated_diag_parts(
    cov: &EwCovDiag,
    old: &DiagMoments,
    f: f64,
    work: &mut TruncWork,
) -> Option<(f64, Option<f64>)> {
    let k = cov.k();
    let w_now = cov.n_eff();
    let w_old = f * old.w;
    let w = w_now - w_old;
    if w <= EMPTY_FRACTION * w_now || !w.is_finite() || !old.holds_rows(cov) {
        return None;
    }
    let (ratio, g) = (w_old / w, w_now / w);
    let TruncWork { d, mean, cen, .. } = work;
    let d = sized(d, k);
    for (i, di) in d.iter_mut().enumerate() {
        *di = old.m[i] - cov.mean(i);
    }
    let mean = sized(mean, k);
    for (i, mi) in mean.iter_mut().enumerate() {
        *mi = cov.mean(i) - ratio * d[i];
    }
    let (c_now, c_old) = (cov.comoments(), &old.v);
    // Every entry is written below.
    let cen = sized(cen, k);
    for i in 0..k {
        let c = g * c_now[i] - ratio * c_old[i] - ratio * g * d[i] * d[i];
        let c = crate::solve::clamp_rounding(c);
        let terms = g * c_now[i] + ratio * c_old[i];
        let level = ratio * g * d[i].abs() * (cov.mean(i).abs() + old.m[i].abs());
        cen[i] = if c <= rounding_floor(terms + level) {
            0.0
        } else {
            c
        };
    }
    if let Some(rows) = old.rows {
        for i in 0..k {
            if let Some(value) = cov.held_from(i, rows + 1) {
                mean[i] = value;
                cen[i] = 0.0;
            }
        }
    }
    // As [`truncated_parts`]' Kish sum.
    let q = match (cov.q_sum(), old.q) {
        (Some(q_now), Some(q_then)) => {
            let rows = old.rows.map(|r| cov.rows_learned().saturating_sub(r));
            Some(crate::sqsum::window_sum(
                w,
                crate::sqsum::window_q(q_now, cov.q_lo(), q_then, old.ql, f, rows),
                cov.rows_learned(),
                old.rows,
            ))
        }
        _ => None,
    };
    Some((w, q))
}

/// The rounding a window's subtraction leaves in a variance formed from
/// `terms` of that size: 64 times `ε·terms`, or 64 times `2⁻¹⁰⁷⁴` where that
/// is larger (docs/PLAN.md task 273). A double below the normal range holds
/// a fixed step of `2⁻¹⁰⁷⁴` rather than `ε` of itself, so there each
/// rounding of the subtraction is that step, and `64 ε·terms` underflows to
/// 0: a held target whose history had sunk to 5.6e-317 read a variance of
/// 5e-324, one step. From `terms = 2⁻¹⁰²²` up, `ε·terms ≥ 2⁻¹⁰⁷⁴`, and the
/// floor is `64 ε·terms` to the bit, as it was.
pub(crate) fn rounding_floor(terms: f64) -> f64 {
    64.0 * (f64::EPSILON * terms).max(f64::from_bits(1))
}

/// One column of a window's covariance, as [`covariance_resolved`] reads it.
#[derive(Clone, Copy)]
pub(crate) struct Side {
    /// Its live mean, and its mean in the snapshot.
    pub mean: f64,
    pub then: f64,
    /// Its live variance.
    pub live: f64,
    /// Its variance over the window, as the subtraction leaves it.
    pub left: f64,
}

/// Whether a window's covariance `cov` of the columns `a` and `b` is above
/// the rounding its subtraction can hold, asked where a column's *variance*
/// is not (docs/PLAN.md task 981). An unresolved variance says no digit of
/// it is left, not that it is 0: a value `δ` leaves `ε δ²` in its own
/// column's variance once its row is out of the window, and only `ε δ` times
/// the other column's spread in the covariance. Read as 0, the variance took
/// the covariance with it (Cauchy-Schwarz), and a windowed regression whose
/// target had once been `1e8` spreads off predicted its mean from then on.
///
/// With `g = W/W_R` the live weight over the window's, `d = m_u − m` and
/// `C_R = g C − r C_u − r g d_a d_b`, `r = g − 1`, the subtraction undoes the
/// pooling of the snapshot with the window's rows exactly, whatever rounding
/// the snapshot holds. What is left is the rounding since the snapshot and
/// the subtraction's own, and the bound is the sum of:
///
/// ```text
/// 5 ε · rows · M     M = g·√(C_aa C_bb). In sum form a row's step
///                    S' = λS + w a d_a d_b leaves at most 4.5 ε of
///                    √(W C_aa · W C_bb), which bounds both its terms
///                    (Cauchy-Schwarz; the scatters only grow with rows),
///                    and the decay since the snapshot, a product of
///                    `rows` factors, 0.5 ε of S_u a row
/// 5 ε · rows · g · (g|d_a|)(g|d_b|)
///                    W_R = W − f W_u is itself a subtraction: each row
///                    rounds W and f by ε at most, so W_R is good to
///                    θ = ε·rows·g of itself. Both g and r carry it, and
///                    the terms no longer cancel: θ·r·g·d_a·d_b is left
/// 64 ε · 2 M         the subtraction's first two terms ([`rounding_floor`])
/// 64 ε · g² (|d_a| L_b + |d_b| L_a)
///                    L = |m| + |m_u| is the level d is rounded at: r·g of
///                    it in the third term, and g of it in the rows' own
///                    deviations, whose mean over the window is at most
///                    g·|d| from the running one
/// 64 ε · (s_a L_b + s_b L_a)
///                    the rows' deviations about the window's mean, each
///                    rounded at the other column's level; s is the
///                    window's spread, no less than what the subtraction
///                    can resolve
/// ```
///
/// Each `|d|` is read as `|d| + ε L`: a snapshot keeps the high part of a
/// mean alone, so a shift can sit wholly in the low parts, `d` then reads 0
/// and `r g d_a d_b` is off by `g² ε² L_a L_b`, which is more than every
/// other term once `g` is `1e8`.
///
/// `rows` counts every learned row since the snapshot, the bound's count of
/// additions and not a threshold on the data. A row learned late, behind the
/// snapshot, is added to both sides and so is not in it: at most 4.5 ε of
/// `M` each, against the 128 ε of slack above. The 64 is this module's slack
/// on terms whose own constants are 3 at most, where a larger bound only
/// reads a covariance as 0, as before.
///
/// A column held at one value over the window has a covariance of 0, so what
/// is left of it is inside the bound and this is `false`; so it is for a
/// NaN.
pub(crate) fn covariance_resolved(cov: f64, g: f64, a: Side, b: Side, rows: u64) -> bool {
    let of = |s: Side| {
        let live = g * s.live;
        let level = s.mean.abs() + s.then.abs();
        let shift = g * ((s.then - s.mean).abs() + f64::EPSILON * level);
        let spread = s.left.max(rounding_floor(2.0 * live)).sqrt();
        (live.sqrt(), shift, g * shift + spread, level)
    };
    let ((sa, shift_a, off_a, level_a), (sb, shift_b, off_b, level_b)) = (of(a), of(b));
    let most = sa * sb;
    let floor = rounding_floor(2.0 * most + off_a * level_b + off_b * level_a);
    let steps = 5.0 * f64::EPSILON * rows as f64 * (most + g * shift_a * shift_b);
    cov.abs() > floor + steps
}

/// One mean-form accumulator's worth of subtraction: `(w, mean)` truncated
/// against a snapshot, for the per-target sums that sit beside a Gram.
/// `None` when nothing is left inside the window.
pub fn truncated_mean(
    w_now: f64,
    mean: &[f64],
    w_old: f64,
    mean_old: &[f64],
    f: f64,
) -> Option<(f64, Vec<f64>)> {
    let w = w_now - f * w_old;
    if w <= EMPTY_FRACTION * w_now || !w.is_finite() {
        return None;
    }
    // Centred: `m + (f·w_old / w)(m − m_old)` loses the digits of the
    // spread, where `(w_now·m − f·w_old·m_old) / w` lost those of the level
    // (review 2026-11-23, CWIN-3).
    let r = f * w_old / w;
    let out = mean
        .iter()
        .zip(mean_old)
        .map(|(m, m0)| m + r * (m - m0))
        .collect();
    Some((w, out))
}

/// [`truncated_mean`] for one scalar accumulator, with nothing allocated:
/// what a per-slot spread reads on every row (review 2026-09-12, S1).
pub fn truncated_scalar(
    w_now: f64,
    mean: f64,
    w_old: f64,
    mean_old: f64,
    f: f64,
) -> Option<(f64, f64)> {
    let w = w_now - f * w_old;
    if w <= EMPTY_FRACTION * w_now || !w.is_finite() {
        return None;
    }
    Some((w, mean + (f * w_old / w) * (mean - mean_old)))
}

/// Whether [`truncated_scalar`]'s mean of a quantity no less than 0, a mean
/// square, is above the rounding its subtraction can hold, from `rows` values
/// since the snapshot: the terms' own ([`rounding_floor`]), the rows', and
/// the window's weight's ([`covariance_resolved`], whose sums these are with
/// one column). `false` where nothing is left inside.
pub fn truncated_scalar_resolved(
    (w_now, mean): (f64, f64),
    (w_old, mean_old): (f64, f64),
    f: f64,
    rows: u64,
) -> bool {
    let Some((w, left)) = truncated_scalar(w_now, mean, w_old, mean_old, f) else {
        return false;
    };
    let (g, r) = (w_now / w, f * w_old / w);
    let terms = g * mean + r * mean_old;
    let steps = 5.0 * f64::EPSILON * rows as f64;
    left > rounding_floor(terms) + steps * (terms + g * r * (mean - mean_old).abs())
}

#[cfg(test)]
mod late_growth_tests;
#[cfg(test)]
#[path = "window/mutant_tests.rs"]
mod mutant_tests;
#[cfg(test)]
mod resolved_tests;
#[cfg(test)]
#[path = "window/shadow_tests.rs"]
mod shadow_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Decay;

    /// A model's kept scratch is lent out whole and handed back the same:
    /// taking it leaves none behind and hands over what it held, made once;
    /// putting it back keeps it for the next row, where a row that found
    /// none would make it again. A copy holds none, and `Debug` shows its
    /// name alone.
    #[test]
    fn kept_scratch_is_lent_and_handed_back_the_same() {
        let mut kept: Kept<Vec<f64>> = Kept::default();
        assert!(kept.0.is_none(), "made on first use");
        kept.get().push(1.0);
        let made: *const Vec<f64> = kept.get();
        let mut lent = kept.take();
        assert!(kept.0.is_none(), "taking it leaves none behind");
        assert_eq!(lent.get(), &[1.0], "what was kept is lent");
        assert!(std::ptr::eq(lent.get(), made), "lent, not made again");
        lent.get().push(2.0);
        kept.put(lent);
        assert_eq!(kept.0.as_deref(), Some(&vec![1.0, 2.0]), "handed back");
        assert!(std::ptr::eq(kept.get(), made), "the same scratch");
        assert!(kept.clone().0.is_none(), "a copy holds none");
        assert!(kept == Kept::default(), "any two compare equal");
        assert_eq!(format!("{kept:?}"), "Kept");
    }

    /// The window's buffers are scratch: two compare equal whatever they
    /// hold, so a model that keeps them compares by its state alone.
    #[test]
    fn trunc_work_compares_equal_whatever_it_holds() {
        let mut work = TruncWork::default();
        assert_eq!(work, TruncWork::default());
        let cov = EwCov::new(2);
        emptied_into(&cov, None, &mut cov.clone(), &mut work);
        work.d.push(3.0);
        work.unresolved.push(true);
        assert_eq!(work, TruncWork::default());
        assert_eq!(work.clone(), work);
    }

    /// Eight bytes a snapshot, for rings of counters.
    impl Footprint for usize {
        fn footprint(&self) -> usize {
            8
        }
    }

    /// A target's moments and weight before a row, decayed to it: a ring
    /// snapshot for the tests of the running products.
    #[derive(Debug, Clone, PartialEq)]
    struct Held(f64, crate::TargetMoments);

    impl Footprint for Held {
        fn footprint(&self) -> usize {
            8
        }
    }

    impl Pack for Held {
        fn pack(&self, out: &mut Packer) {
            self.0.pack(out);
            self.1.pack(out);
        }

        fn unpack(from: &mut Unpacker<'_>) -> Self {
            Held(f64::unpack(from), crate::TargetMoments::unpack(from))
        }

        fn refill(&mut self, from: &mut Unpacker<'_>) {
            self.0.refill(from);
            self.1.refill(from);
        }
    }

    /// The window `d` rows long reads a target held over it as no spread
    /// when the moments decay by a per-row factor 1 ulp off the one its
    /// decay names, as another platform's `exp2(−1/h)` may round it
    /// (docs/PLAN.md task 275). Read through the summed clock, the
    /// snapshot was decayed by `lam^d` from `powf` against moments that went
    /// through `lam'^d`, `d` ulps apart, and the subtraction left a
    /// variance where there is none: 6.2e-17 at a window of 500 rows 1 ulp
    /// off, 2.2e-15 at 199 and 1.2e-16 at 500 2 ulps off (and in `gaps`'
    /// held-target cases, 140 of 490 with Apple's `exp2` moved by 1 ulp).
    /// Through the running products the snapshot decays by the very factors
    /// the moments did.
    #[test]
    fn a_window_decays_its_snapshot_by_the_factors_the_moments_took() {
        let lam: f64 = 0.990_15;
        let shapes = [(199.0, 300, 230), (500.0, 300, 600), (30.0, 100, 40)];
        let offsets = [-2i64, -1, 1, 2];
        for (k, (window, moving, held)) in offsets.iter().flat_map(|&k| shapes.map(|s| (k, s))) {
            let off = f64::from_bits(lam.to_bits().wrapping_add_signed(k));
            let mut ring = Snapshots::new(window, 1)
                .unwrap()
                .closed(WindowClosed::Both);
            let (mut tm, mut w, mut clock) = (crate::TargetMoments::new(1), 0.0f64, 0.0);
            let mut s = 7u64;
            for i in 0..moving + held {
                let y = if i >= moving { 0.87 } else { 0.5 + lcg(&mut s) };
                let (d, l) = if i == 0 { (0.0, 1.0) } else { (1.0, off) };
                ring.learn_decayed(&mut clock, d, &[l], || Held(w * l, tm.decayed(l)));
                let wn = l * w + 1.0;
                tm.learn(0, y, l * w / wn, 1.0 / wn, l, 1.0);
                w = wn;
            }
            let case = format!("window {window}, {held} rows held, {k} ulps");
            let (f, Held(w_then, old)) = ring.cut(clock, Decay::Lam(lam), 0).unwrap();
            let w_old = f * w_then;
            let rest = w - w_old;
            let out = tm.truncated(old, f, &[Some((w_old / rest, w / rest))]);
            assert_eq!(out.vars()[0], 0.0, "{case}: the held target");
            assert!(
                (out.means()[0] - 0.87).abs() < 1e-12,
                "{case}: {}",
                out.means()[0]
            );
            // The factor is the product of the `d` factors since the
            // boundary, to a rounding or two of each.
            let (u, _) = ring.boundary().unwrap();
            let want = off.powi((clock - u) as i32);
            assert!((f - want).abs() <= 1e-13 * want, "{case}: {f} vs {want}");
        }
    }

    /// The running product keeps its value across its scalings, which are
    /// exact, never underflows, and forgets everything before a factor of
    /// 0 (docs/PLAN.md task 275).
    #[test]
    fn a_running_product_scales_exactly_and_forgets_at_zero() {
        let lam = 0.5f64.powi(7);
        let mut p = Product::ONE;
        let then = p;
        let mut marks = Vec::new();
        for i in 1..=300 {
            p.take(lam);
            if i % 50 == 0 {
                marks.push((i, p));
            }
        }
        // 2100 halvings: four scalings, every value a power of two, exact.
        assert_eq!(p.1, 4);
        for &(i, m) in &marks {
            let want = 0.5f64.powi(7 * (300 - i));
            assert_eq!(p.since(m), want, "since row {i}");
        }
        assert_eq!(p.since(then), 0.0, "2^-2100 underflows");
        assert_eq!(p.since(p), 1.0);
        // A factor of 1 leaves the bits; one of 0 forgets.
        let before = p;
        p.take(1.0);
        assert_eq!(p, before);
        p.take(0.0);
        assert_eq!(p.since(before), 0.0);
        let after = p;
        p.take(0.75);
        assert_eq!(p.since(after), 0.75);
        // A factor below `2^-1024` on one row forgets too, and a subnormal
        // one as well.
        for tiny in [f64::from_bits(1), 1e-310, 2f64.powi(-1030)] {
            let mut q = Product(0.75, 3);
            let before = q;
            q.take(tiny);
            assert_eq!(q.since(before), 0.0, "{tiny:e}");
            assert!(q.0 >= Product::DOWN && q.0 <= 1.0);
        }
    }

    /// CWIN-1 (the 2026-11-23 review, PLAN 578d): a normal factor taken by a
    /// product just above `2⁻⁵¹²` is kept. One scaling by `2⁵¹²` leaves the
    /// product below `2⁻⁵¹²` when the factor is below `2⁻⁵¹²` too, and the
    /// product forgot: `since` read 0 where the factor, `2⁻⁵¹³` here, is a
    /// weight a window subtracts (a snapshot's history then stayed in the
    /// window). Every value a power of two times 3, so the products are
    /// exact.
    #[test]
    fn a_normal_factor_below_the_scaling_is_kept() {
        for lam in [
            2f64.powi(-513),
            2f64.powi(-700),
            2f64.powi(-1000),
            f64::MIN_POSITIVE,
        ] {
            let mut p = Product::ONE;
            p.take(0.75 * 2f64.powi(-511));
            let then = p;
            p.take(lam);
            assert_eq!(p.since(then), lam, "{lam:e}");
            assert!(p.0 >= Product::DOWN && p.0 <= 1.0, "{p:?}");
            // And it goes on: a further factor is the product of both.
            let mid = p;
            p.take(0.5);
            assert_eq!(p.since(mid), 0.5);
            assert_eq!(p.since(then), lam * 0.5, "{lam:e}");
        }
    }

    /// CWIN-3 (the 2026-11-23 review, PLAN 578d): the window's mean as
    /// `(w_now·m − f·w_old·m_old) / w` loses the digits of the level, not of
    /// the spread: its rounding is `ε (w_now |m| + f w_old |m_old|) / w`. At
    /// a level of `1e8`, a window holding 1% of the weight reads
    /// `100000001.30000068` where the expression of these doubles is
    /// `100000001.30000053`, 1.5e-7 off. The centred `m + r (m − m_old)`,
    /// `r = f w_old / w`, rounds `r (m − m_old)`, the window's distance from
    /// the running mean, and then the sum: within `3 ε r |m − m_old|` and one
    /// ulp of the value, which each case here is held to.
    ///
    /// Each `want` is the expression of the case's doubles in exact
    /// rationals (Python's `fractions`), rounded to the nearest double. The
    /// uncentred form reads the four cases 1.5e-7, 3.9e-18, 3.6e-4 and
    /// 1.1e-13 off; the centred reads them 1.0e-14, 5.9e-17, 2.9e-6 and
    /// 2.1e-15 off. Over 180,000 draws at levels from 0 to `1e12`, spreads
    /// from `1e-6` to `1e3` and windows holding a half to a millionth of
    /// the weight, the centred form's largest and median error were at or
    /// under the uncentred form's in each of the 90 cells, by the factor
    /// `(w_now / w) |level| / |m − m_old|` where there is a level.
    ///
    /// Settled by that. The centred form moves the bank fixture's
    /// `spread_window.sigma_y` by one ulp on the first row after a load, in
    /// the current set and in `v71/bank`'s frozen frame, which is compared
    /// at a tolerance for that field (rule 5's thirty-fourth exception, the
    /// user's, 2026-11-24).
    #[test]
    fn a_truncated_mean_keeps_the_spreads_digits_at_a_level() {
        let cases = [
            (
                (1.0, 1e8 + 0.31, 1.1, 1e8 + 0.3, 0.9),
                100_000_001.300_000_53,
            ),
            ((3.3, 0.1, 1.7, 0.7, 0.9), -0.418_644_067_796_610_2),
            (
                (7.0, 1e12 + 3.0, 6.0, 1e12 + 1.0, 0.999),
                1_000_000_000_014.916_5,
            ),
            ((1.0, 2.5e-3, 1.0, 2.4e-3, 0.999_999), 100.002_399_997_124_7),
        ];
        for ((w_now, mean, w_old, mean_old, f), want) in cases {
            let (w, m) = truncated_scalar(w_now, mean, w_old, mean_old, f).unwrap();
            assert!(w > 0.0);
            let r = f * w_old / w;
            let ulp = f64::EPSILON * f64::abs(want);
            let bound = 3.0 * f64::EPSILON * r * (mean - mean_old).abs() + ulp;
            assert!(
                (m - want).abs() <= bound,
                "{m} is {:e} off the window's mean {want}, past {bound:e}",
                m - want
            );
            // The slice form is the scalar's, element by element.
            let (ws, ms) =
                truncated_mean(w_now, &[mean, mean_old], w_old, &[mean_old, mean], f).unwrap();
            assert_eq!((ws.to_bits(), ms[0].to_bits()), (w.to_bits(), m.to_bits()));
            let (_, other) = truncated_scalar(w_now, mean_old, w_old, mean, f).unwrap();
            assert_eq!(ms[1].to_bits(), other.to_bits());
        }
    }

    /// CWIN-3, the centred form's exact cases: with nothing to subtract
    /// (`f = 0`) the window's mean is the running mean, and a window whose
    /// mean is the snapshot's reads it, whatever the weights; and a level
    /// near the largest double does not overflow on the way (`w_now·m` does
    /// at `1e305` with a weight of `1e5`, and reads NaN).
    #[test]
    fn a_truncated_mean_of_equal_means_is_that_mean() {
        for (w_now, w_old, f) in [(3.3, 1.7, 0.9), (1e5, 0.9e5, 0.9), (7.0, 6.0, 0.999)] {
            for m in [0.1, -3.7e-9, 1e8 + 0.31, 1e305] {
                let (_, got) = truncated_scalar(w_now, m, w_old, m, f).unwrap();
                assert!(
                    got.to_bits() == m.to_bits(),
                    "the window's mean of equal means {m:e} read {got:e}"
                );
                let (w, got) = truncated_scalar(w_now, m, w_old, 0.7, 0.0).unwrap();
                assert!(
                    w == w_now && got.to_bits() == m.to_bits(),
                    "with nothing to subtract the mean {m:e} read {got:e}"
                );
            }
        }
    }

    /// A factor that forgets, taken by a product that has never scaled,
    /// moves it four scalings on, so what came before reads 0; and a
    /// product any number of scalings on reads 0 at once rather than by
    /// walking each scaling (task 275 (b): the survivors `+= 4` → `*= 4`,
    /// whose product from no scaling stayed at none, and `f > 0` → `f >= 0`,
    /// which walked them all).
    #[test]
    fn a_forgetting_factor_from_no_scaling_and_a_far_product_read_zero() {
        let mut p = Product::ONE;
        p.take(0.0);
        assert_eq!(p.1, 4);
        assert_eq!(p.since(Product::ONE), 0.0);
        let mut q = Product::ONE;
        q.take(1e-310);
        assert_eq!(q.since(Product::ONE), 0.0);
        let far = Product(0.5, i64::MAX / 2);
        assert_eq!(far.since(Product::ONE), 0.0);
        assert_eq!(far.since(far), 1.0);
    }

    /// An entry that is not a snapshot's tuple is refused with what one is
    /// (task 275 (b): the survivor that emptied `expecting`).
    #[test]
    fn a_malformed_ring_entry_says_what_an_entry_is() {
        let e = serde_json::from_str::<Entry<usize>>("\"x\"").unwrap_err();
        assert!(
            e.to_string()
                .contains("a snapshot as (clock, stamp, snapshot[, products])"),
            "{e}"
        );
        let e = serde_json::from_str::<Entry<usize>>("[1.0]").unwrap_err();
        assert!(e.to_string().contains("a snapshot as"), "{e}");
    }

    /// A ring saved before the running products, `(clock, stamp, snapshot)`
    /// per snapshot, loads with none: its snapshots decay by the summed
    /// clock, as they did, the first read after loading is the one the state
    /// saved, and the snapshots taken after the load carry products
    /// (docs/PLAN.md task 275).
    #[test]
    fn a_ring_saved_before_the_products_reads_the_summed_clock() {
        let decay = Decay::Halflife(5.0);
        let mut ring = Snapshots::new(4.0, 1).unwrap();
        let mut clock = 0.0;
        for i in 0..10usize {
            let d = if i == 0 { 0.0 } else { 1.0 };
            ring.learn_decayed(&mut clock, d, &[decay.factor(d)], || i);
        }
        let (f_new, _) = ring.cut(clock, decay, 0).unwrap();
        // The same ring as a build before the products wrote it.
        let named = rmp_serde::to_vec_named(&ring).unwrap();
        let legacy = rmpv::Value::Map(
            match rmpv::decode::read_value(&mut named.as_slice()).unwrap() {
                rmpv::Value::Map(m) => m,
                v => panic!("a ring is written as a map: {v}"),
            }
            .into_iter()
            .filter(|(k, _)| k.as_str() != Some("decay"))
            .map(|(k, v)| {
                if k.as_str() == Some("ring") {
                    let entries = v
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|e| rmpv::Value::Array(e.as_array().unwrap()[..3].to_vec()))
                        .collect();
                    (k, rmpv::Value::Array(entries))
                } else {
                    (k, v)
                }
            })
            .collect(),
        );
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &legacy).unwrap();
        let mut old: Snapshots<usize> = rmp_serde::from_slice(&bytes).unwrap();
        let (f_old, &snap) = old.cut(clock, decay, 0).unwrap();
        let (u, _) = old.boundary().unwrap();
        assert_eq!(f_old.to_bits(), decay.factor(clock - u).to_bits());
        assert_eq!(snap, *ring.boundary().unwrap().1);
        assert!((f_old - f_new).abs() <= 1e-15, "{f_old} vs {f_new}");
        // Rows after the load: the new snapshots carry products, the old
        // ones still read the summed clock until they leave.
        for i in 10..20usize {
            old.learn_decayed(&mut clock, 1.0, &[decay.factor(1.0)], || i);
        }
        assert!(old.ring.entries().all(|e| e.decay.len() == 1));
    }

    /// The scalar truncation is the slice one's arithmetic, to the bit, and
    /// empties where it does.
    #[test]
    fn the_scalar_truncation_is_the_slice_one() {
        for (w_now, m, w_old, m_old, f) in [
            (10.0, 2.5, 4.0, 1.5, 0.9),
            (1.0, 0.1, 0.999_999_999_999_9, 0.1, 1.0),
            (5.0, 3.0, 0.0, 0.0, 0.5),
            (3.0, 1e8 + 0.25, 2.0, 1e8, 0.75),
        ] {
            let slice = truncated_mean(w_now, &[m], w_old, &[m_old], f).map(|(w, v)| (w, v[0]));
            assert_eq!(truncated_scalar(w_now, m, w_old, m_old, f), slice);
        }
    }

    /// Past a thinning budget the ring keeps every other snapshot and
    /// doubles its spacing until it fits, and its boundary stays inside the
    /// window: it drops rows, never keeps an older one (review 2026-09-12,
    /// P4).
    #[test]
    fn past_a_thinning_budget_the_ring_fits_and_its_boundary_stays_inside() {
        let window = 100.0;
        let mut snaps = Snapshots::new(window, 1).unwrap();
        // Ten snapshots' worth.
        snaps.set_budget(Some(WindowBudget::Thin(80.0 / (1024.0 * 1024.0))));
        for i in 0..1000u32 {
            let t = f64::from(i);
            snaps.offer(t, || i as usize);
            snaps.trim(t);
            assert!(snaps.bytes() <= 80, "row {i}: {} bytes", snaps.bytes());
            assert_eq!(snaps.limit.held, snaps.bytes(), "row {i}: the count");
            let (b, _) = snaps.boundary().unwrap();
            assert!(b >= t - window, "row {i}: bounded at {b}");
        }
        assert!(snaps.every > 1, "and it takes its snapshots less often");
        assert_eq!(
            snaps.over_budget(),
            None,
            "a thinning budget refuses nothing"
        );
    }

    /// Past a refusing budget the ring records the overrun, with its
    /// spacing, for the caller to refuse the run on -- and stops there: the
    /// snapshot that crossed is not kept and none is made after it, so the
    /// memory the refusal bounds stays bounded until the caller checks.
    #[test]
    fn past_a_refusing_budget_the_ring_records_the_overrun() {
        let mut snaps = Snapshots::new(100.0, 1).unwrap();
        snaps.set_budget(Some(WindowBudget::Refuse(80.0 / (1024.0 * 1024.0))));
        for i in 0..10u32 {
            snaps.offer(f64::from(i), || i as usize);
            assert_eq!(snaps.over_budget(), None, "row {i}: ten fit");
        }
        snaps.offer(10.0, || 10);
        assert_eq!(snaps.over_budget(), Some((88, Cadence::EVERY_ROW)));
        assert_eq!(snaps.bytes(), 80, "the snapshot that crossed is not kept");
        let mut made = 0;
        for i in 11..1000u32 {
            snaps.offer(f64::from(i), || {
                made += 1;
                i as usize
            });
            snaps.trim(f64::from(i));
            assert!(snaps.bytes() <= 80, "row {i}: {} bytes", snaps.bytes());
            assert_eq!(snaps.limit.held, snaps.bytes(), "row {i}: the count");
        }
        assert_eq!(made, 0, "no snapshot is made past a refusal");
        assert_eq!(
            snaps.over_budget(),
            Some((88, Cadence::EVERY_ROW)),
            "the first overrun"
        );
    }

    /// The module doc's boundary, which `trim`'s comment had the other way
    /// round (review 2026-09-12, S6): a snapshot is the state before the
    /// row it precedes, so subtracting it keeps that row. Across a gap of
    /// twice the window the one snapshot left is the one taken before the
    /// row after the gap, and what the subtraction leaves is that row.
    #[test]
    fn the_boundary_keeps_the_row_it_precedes() {
        let (window, lam) = (5.0, 0.9f64);
        let mut cov = EwCov::new(1);
        let mut snaps = Snapshots::new(window, 1).unwrap();
        let mut t = 0.0;
        for (i, d) in [0.0, 1.0, 1.0, 1.0, 2.0 * window].into_iter().enumerate() {
            t += d;
            let l = lam.powf(d);
            snaps.offer(t, || Moments::of(&cov, l));
            snaps.trim(t);
            cov.update(&[i as f64], l, 1.0);
        }
        assert_eq!(
            snaps.len(),
            1,
            "one snapshot is left after a gap of twice the window"
        );
        let (clock, old) = snaps.boundary().unwrap();
        assert_eq!(clock, t);
        let kept = truncated(&cov, old, 1.0).expect("the row after the gap is in the window");
        assert!(
            (kept.n_eff() - 1.0).abs() < 1e-12,
            "exactly that row's weight: {}",
            kept.n_eff()
        );
        assert!(
            (kept.mean(0) - 4.0).abs() < 1e-12,
            "and its value: {}",
            kept.mean(0)
        );
    }

    /// A row learned late (PLAN 670) is taken into every snapshot younger
    /// than it, at its weight in each one's frame, and gets one of its own:
    /// every snapshot of the ring, its stamp, weight, mean, co-moments, row
    /// count and Kish sum, is the one a ring fed the same rows in their own
    /// order holds, to the rounding of the order the sums took them in. The
    /// window's moments at the end are the in-order ring's too. Under a
    /// coarser cadence no snapshot of its own is taken. The rows at 3 and 7
    /// come two rows late, after their clock has passed; the decay is the
    /// one between their own time and the time they are learned at.
    #[test]
    fn a_late_row_is_taken_into_every_snapshot_younger_than_it() {
        let (window, lam) = (6.0, 0.8f64);
        let xs: Vec<[f64; 2]> = (0..12)
            .map(|i| {
                let v = f64::from(i);
                [v.sin() * 3.0 + 10.0, (v * 0.7).cos() - 2.0]
            })
            .collect();
        let feed = |order: &[usize]| {
            let mut cov = EwCov::new(2);
            let mut snaps = Snapshots::new(window, 1).unwrap();
            let mut clock = 0.0;
            let mut newest = 0usize;
            let mut owns = 0;
            for &i in order {
                let st = Stamp::from(i as f64);
                snaps.stamp_next(st);
                if i < newest {
                    assert!(snaps.next_is_late(), "row {i} is late");
                    let w = lam.powf((newest - i) as f64);
                    let x = xs[i];
                    owns += usize::from(
                        snaps.absorb_late(&[1.0], |m: &mut Moments, f| m.absorb(&x, w / f[0])),
                    );
                    cov.update(&x, 1.0, w);
                } else {
                    assert!(!snaps.next_is_late(), "row {i} is in order");
                    let d = (i - newest) as f64;
                    let l = lam.powf(d);
                    snaps.learn_decayed(&mut clock, d, &[l], || MomentsOf { cov: &cov, lam: l });
                    cov.update(&xs[i], l, 1.0);
                    newest = i;
                }
            }
            (cov, snaps, owns)
        };
        let (live, ordered, _) = feed(&(0..12).collect::<Vec<_>>());
        let (late, absorbed, owns) = feed(&[0, 1, 2, 4, 5, 3, 6, 8, 9, 7, 10, 11]);
        assert_eq!(owns, 2, "a snapshot of its own for each late row");
        let stamps = |s: &Snapshots<Moments>| -> Vec<u64> {
            s.ring
                .places()
                .map(|(_, st, _)| st.since(Stamp::from(0.0)).to_bits())
                .collect()
        };
        assert_eq!(stamps(&absorbed), stamps(&ordered), "the same snapshots");
        let near = |a: f64, b: f64| (a - b).abs() <= 1e-12 * (1.0 + b.abs());
        // Each snapshot's weights as they stand now: a snapshot of its own
        // is in the frame of the one it was copied from.
        let now = |s: &Snapshots<Moments>| -> Vec<(Moments, f64)> {
            let at = s.product(0).unwrap();
            s.ring
                .entries()
                .map(|e| {
                    let f = e.decay.get(0).map_or(1.0, |then| at.since(then));
                    (e.snap.clone(), f)
                })
                .collect()
        };
        for (i, ((a, fa), (b, fb))) in now(&absorbed).into_iter().zip(now(&ordered)).enumerate() {
            assert!(
                near(a.w * fa, b.w * fb),
                "snapshot {i}: weight {} {}",
                a.w * fa,
                b.w * fb
            );
            assert_eq!(a.rows, b.rows, "snapshot {i}: rows");
            let (qa, qb) = (a.q.unwrap() * fa * fa, b.q.unwrap() * fb * fb);
            assert!(near(qa, qb), "snapshot {i}: Kish sum");
            for k in 0..2 {
                assert!(near(a.m[k], b.m[k]), "snapshot {i}: mean {k}");
            }
            for (ca, cb) in a.c.packed().iter().zip(b.c.packed()) {
                assert!(near(*ca, *cb), "snapshot {i}: co-moment {ca} {cb}");
            }
        }
        let (_, old_a) = absorbed.boundary().unwrap();
        let (_, old_b) = ordered.boundary().unwrap();
        let f = lam.powf(11.0 - absorbed.boundary_stamp().unwrap().since(Stamp::from(0.0)));
        let (a, b) = (
            truncated(&late, old_a, f).unwrap(),
            truncated(&live, old_b, f).unwrap(),
        );
        assert!(near(a.n_eff(), b.n_eff()));
        for k in 0..2 {
            assert!(near(a.mean(k), b.mean(k)), "the window's mean {k}");
        }

        // Every other row: a late row overtakes snapshots but gets none.
        let mut snaps: Snapshots<usize> = Snapshots::new(window, 2).unwrap();
        let mut clock = 0.0;
        for i in [0u32, 1, 2, 3, 4] {
            snaps.stamp_next(Stamp::from(f64::from(i)));
            snaps.learn_decayed(&mut clock, 1.0, &[], || i as usize);
        }
        let before = snaps.len();
        snaps.stamp_next(Stamp::from(1.5));
        assert!(snaps.next_is_late());
        let mut amended = Vec::new();
        assert!(!snaps.absorb_late(&[], |n, _| amended.push(*n)));
        assert_eq!(snaps.len(), before, "no snapshot of its own");
        assert_eq!(amended, [2, 4], "the snapshots after it, oldest first");
    }

    /// A row learned late under a coarse cadence, after younger rows the
    /// cadence gave no snapshot (PLAN 670's follow-up): every snapshot
    /// still holds exactly the rows strictly older than its stamp, so no
    /// cut drops a row its boundary is older than. Snapshots every 4 clock
    /// units or 3 rows; the rows at 14 and 15 are learned before the one at
    /// 13, whose row count makes a snapshot due. Keyed at 13, that snapshot
    /// held 14 and 15, and the read at 22, whose boundary it was, dropped
    /// them at ages 8 and 7 of a window of 10. Now 13 is late, takes no
    /// snapshot, and the ring keeps the newest learned row's stamp to know
    /// it.
    #[test]
    fn a_late_row_never_keys_a_snapshot_holding_younger_rows() {
        let window = 10.0;
        let cadence = Cadence {
            spacing: 4.0,
            rows: 3,
        };
        let mut snaps: Snapshots<usize> = Snapshots::with_cadence(window, cadence).unwrap();
        let mut clock = 0.0;
        let mut learned: Vec<f64> = Vec::new();
        let order: Vec<f64> = (0..=12)
            .chain([14, 15, 13])
            .chain(16..=30)
            .map(f64::from)
            .collect();
        let mut late_seen = 0;
        for &t in &order {
            let st = Stamp::from(t);
            snaps.stamp_next(st);
            if snaps.next_is_late() {
                late_seen += 1;
                snaps.absorb_late(&[], |n, _| *n += 1);
            } else {
                let d = t - learned.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let n = learned.len();
                snaps.learn_decayed(&mut clock, d.max(0.0), &[], || n);
            }
            learned.push(t);
            // Each snapshot holds the rows strictly older than its stamp.
            for (_, key, _) in snaps.ring.places().collect::<Vec<_>>() {
                let at = key.since(Stamp::from(0.0));
                let held = snaps
                    .ring
                    .entries()
                    .find(|e| e.stamp.cmp_span(key, 0.0) == Ordering::Equal)
                    .map(|e| e.snap)
                    .unwrap();
                let older = learned.iter().filter(|&&r| r < at).count();
                assert_eq!(held, older, "after {t}: the snapshot at {at}");
            }
            if t == 15.0 {
                assert_eq!(
                    snaps.newest_learned,
                    Some(Stamp::from(15.0)),
                    "15 learned past the newest snapshot"
                );
            }
        }
        assert_eq!(late_seen, 1, "13 is late");
        // At 22 the window holds every learned row younger than its
        // boundary, 14 and 15 among them where the boundary is older.
        snaps.settle(Stamp::from(22.0), clock, || learned.len());
        let key = snaps.boundary_stamp().unwrap().since(Stamp::from(0.0));
        let (_, &held) = snaps.boundary().unwrap();
        let kept = learned.len() - held;
        assert_eq!(kept, learned.iter().filter(|&&r| r >= key).count());
        assert!(key > 12.0 && key <= 22.0, "the boundary at {key}");
    }

    /// **`truncated`'s bound held at its edge** (docs/PLAN.md task 217; the
    /// mutants of 2026-10-08 changed `ratio·g` to `ratio/g` and `|m| + |m_u|`
    /// to their difference, and no test told): a variance left exactly at
    /// `64 ε (terms + level)` is no spread, and ones 2% either side of it are
    /// none and one. Every term is in play and binary, so the arithmetic is
    /// exact: a weight of 6 and a snapshot of 2 (`ratio = 0.5`, `g = 1.5`),
    /// the means 3 and 4 (`d = 1`), the co-moments `C = 1.5 + m·2^-50` and
    /// `C_u = 3 − 3m·2^-50`, which move the remainder, `3m·2^-50`, and leave
    /// `terms` at 3.75; `level = 0.75·7 = 5.25`, so the bound is `9·2^-46 =
    /// 144·2^-50`, met at `m = 48`. Either change moves it by a third or
    /// more.
    #[test]
    fn the_truncation_bound_holds_at_its_edge() {
        let unit = 2f64.powi(-50);
        for (m, kept) in [(47.0, false), (48.0, false), (49.0, true)] {
            let mut cov = EwCov::new(1);
            cov.set_moments(&[3.0], &[1.5 + m * unit], 6.0, None);
            let old = Moments {
                w: 2.0,
                m: vec![4.0],
                c: vec![3.0 - 3.0 * m * unit].into(),
                rows: None,
                q: None,
                ql: None,
                prior: None,
            };
            let cut = truncated(&cov, &old, 1.0).expect("a window");
            diag_agrees(&cov, &old, 1.0);
            assert_eq!(cut.n_eff(), 4.0);
            let bound = 64.0 * f64::EPSILON * 9.0;
            assert_eq!(bound, 144.0 * unit, "the bound is exact");
            let want = if kept { 3.0 * m * unit } else { 0.0 };
            assert_eq!(
                cut.cov(0, 0).to_bits(),
                want.to_bits(),
                "a remainder of {} times the bound",
                3.0 * m * unit / bound
            );
        }
    }

    /// **A window that holds no row of positive weight is empty** (docs/PLAN.md
    /// task 217), by the accumulator's count of the rows it learned against
    /// the snapshot's. Sixty rows at `1e-300`, then 300 of weight 0, at
    /// `lam = 0.75` (a literal, so no libm): the weight ages into the
    /// subnormal range and sticks a few steps above 0, and the window of the
    /// last four rows read a remainder of `5e-324` as weight. With one row of
    /// weight `1e-310` among them, a row of a subnormal weight, it holds that
    /// row.
    #[test]
    fn a_window_of_rows_of_weight_zero_is_empty() {
        let lam = 0.75;
        for tiny in [false, true] {
            let mut cov = EwCov::new(1);
            let mut old = None;
            for t in 0..360usize {
                let step = if t == 0 { 1.0 } else { lam };
                if t == 356 {
                    old = Some(Moments::of(&cov, step));
                }
                let w = match t {
                    0..60 => 1e-300,
                    358 if tiny => 1e-310,
                    _ => 0.0,
                };
                cov.update(&[t as f64], step, w);
            }
            assert!(cov.n_eff() > 0.0, "the fixture: a stuck weight");
            let cut = truncated(&cov, &old.unwrap(), lam * lam * lam);
            if tiny {
                let cut = cut.expect("a row of weight 1e-310 inside");
                assert!(
                    cut.n_eff() > 0.0 && (cut.mean(0) - 358.0).abs() < 1e-6,
                    "{cut:?}"
                );
            } else {
                assert!(cut.is_none(), "{cut:?}");
            }
        }
    }

    /// **An ordinary window keeps its spread at any level** (docs/PLAN.md
    /// task 217). The level's part of [`truncated`]'s bound must zero no
    /// variance the terms' own part keeps, on windows with no dominant row:
    /// at levels from 0 to ±1e8 and spreads 1 and 1e-3, a window of 7 and of
    /// 40 rows. Each truncation is held to a replica of the bound before the
    /// level's part, computed from the same inputs: where that kept a
    /// variance, `truncated` keeps the same bits. A bound on the raw second
    /// moments, `ε·(m² + C)`, failed this from a level of 1,000 at a spread
    /// of 1e-3 (and the models' fits moved by up to 3.8 times the spread, in
    /// 48 of 120 such configurations). The smallest kept variance stood 13.6
    /// times above the new bound, at a spread of 1e-3 and a level of 1e8.
    #[test]
    fn an_ordinary_window_keeps_its_spread_at_any_level() {
        // About a half-life of 20 rows; a literal, so no libm.
        let lam = 0.965_936_328_924_846_f64;
        let mut least = (f64::INFINITY, 0.0, 0.0, 0);
        for level in [0.0, 1e3, -1e3, 1e6, 1e8, -1e8] {
            for spread in [1.0, 1e-3] {
                for window in [7usize, 40] {
                    let mut cov = EwCov::new(2);
                    let mut snaps: Vec<Moments> = Vec::new();
                    let mut s = 217u64;
                    for t in 0..300usize {
                        let step = if t == 0 { 1.0 } else { lam };
                        snaps.push(Moments::of(&cov, step));
                        let u = lcg(&mut s);
                        let x = [level + spread * u, level + spread * (0.5 * u + lcg(&mut s))];
                        cov.update(&x, step, 0.5 + 0.5 * lcg(&mut s).abs());
                        if t + 1 < window {
                            continue;
                        }
                        // The window keeps rows `first..=t`.
                        let first = t + 1 - window;
                        let old = &snaps[first];
                        let f = (first..t).fold(1.0, |f, _| f * lam);
                        let out = truncated(&cov, old, f).expect("rows inside");
                        diag_agrees(&cov, old, f);
                        // The bound without the level's part.
                        let (w_now, w_old) = (cov.n_eff(), f * old.w);
                        let w = w_now - w_old;
                        let (ratio, g) = (w_old / w, w_now / w);
                        let (c, c_old) = (cov.comoments().packed(), old.c.packed());
                        for (i, &m_old) in old.m.iter().enumerate().take(2) {
                            let ii = crate::ewcov::row_at(i) + i;
                            let d = m_old - cov.mean(i);
                            let cen = crate::solve::clamp_rounding(
                                g * c[ii] - ratio * c_old[ii] - ratio * g * d * d,
                            );
                            let terms = g * c[ii] + ratio * c_old[ii];
                            let level_part =
                                ratio * g * d.abs() * (cov.mean(i).abs() + m_old.abs());
                            if cen > 64.0 * f64::EPSILON * terms {
                                assert_eq!(
                                    out.cov(i, i).to_bits(),
                                    cen.to_bits(),
                                    "level {level}, spread {spread}, window {window}, row {t}, \
                                     slot {i}: {} where the bound before kept {cen}",
                                    out.cov(i, i)
                                );
                                let over = cen / (64.0 * f64::EPSILON * (terms + level_part));
                                if over < least.0 {
                                    least = (over, level, spread, window);
                                }
                            }
                        }
                    }
                }
            }
        }
        println!("the smallest kept variance over its bound, and where: {least:?}");
        assert!(least.0 > 1.0, "{least:?}");
    }

    /// [`truncated_diag`] over `cov`'s and `old`'s diagonals is
    /// [`truncated`]'s diagonal, to the bit: the cases that hold the full
    /// form's bound at its edge, its level's part and its Kish floor hold
    /// the diagonal form's too.
    fn diag_agrees(cov: &EwCov, old: &Moments, f: f64) {
        let full = truncated(cov, old, f).map(|c| EwCovDiag::of(&c));
        let part = truncated_diag(&EwCovDiag::of(cov), &DiagMoments::of_full(old), f);
        assert_eq!(
            part, full,
            "the diagonal form against the full one's diagonal"
        );
    }

    fn lcg(s: &mut u64) -> f64 {
        *s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*s >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    }

    /// One row of [`windowed`]'s stream: what the accumulator is given.
    #[derive(Clone, Copy, PartialEq)]
    enum Row {
        /// Learned at this weight.
        Learn(f64),
        /// Not learned: aged over, as a Gram ages over a row none of its
        /// targets has (`EwCov::skip`).
        Skip,
        /// Not learned: aged by `EwCov::decay`.
        Decay,
    }

    /// PLAN task 94's stream, one row per clock unit, snapshotted every row:
    /// features 0 and 2 move on every row, feature 1 moves until row `from`
    /// and holds `c` from there on, except where `jumps` gives it another
    /// value.
    /// The accumulator truncated to the last `window` clock units, `c`, and
    /// feature 1's values and weights on the rows inside the window.
    #[allow(clippy::too_many_arguments)]
    fn windowed(
        n: usize,
        window: f64,
        h: f64,
        level: f64,
        scale: f64,
        from: usize,
        rows: &dyn Fn(usize) -> Row,
        jumps: &[(usize, f64)],
        seed: u64,
    ) -> (EwCov, f64, Vec<(f64, f64)>) {
        let mut s = 0x9e37_79b9_7f4a_7c15 ^ seed.wrapping_mul(7919);
        let lam = if h.is_infinite() {
            1.0
        } else {
            (-(1.0 / h)).exp2()
        };
        let mut cov = EwCov::new(3);
        // The inclusive edge, which these cases' boundary rows are placed by
        // (`from = n - 1 - window`): what they test is the run, on either.
        let mut snaps = Snapshots::new(window, 1)
            .unwrap()
            .closed(WindowClosed::Both);
        let c = level + scale * lcg(&mut s);
        let mut inside = Vec::new();
        for i in 0..n {
            let t = i as f64;
            let l = if i == 0 { 1.0 } else { lam };
            snaps.offer(t, || Moments::of(&cov, l));
            snaps.trim(t);
            let moving = level + scale * lcg(&mut s);
            let mut x1 = if i >= from { c } else { moving };
            if let Some(&(_, v)) = jumps.iter().find(|&&(j, _)| j == i) {
                x1 = v;
            }
            let x = [scale * lcg(&mut s), x1, level - scale * lcg(&mut s)];
            let w = match rows(i) {
                Row::Learn(w) => {
                    cov.update(&x, l, w);
                    w
                }
                Row::Skip => {
                    cov.skip(&x, l);
                    0.0
                }
                Row::Decay => {
                    cov.decay(l);
                    0.0
                }
            };
            if t >= (n - 1) as f64 - window {
                inside.push((x1, w * lam.powi((n - 1 - i) as i32)));
            }
        }
        let t = (n - 1) as f64;
        let (u, old) = snaps.boundary().unwrap();
        let f = Decay::Halflife(h).factor(t - u);
        let out = truncated(&cov, old, f).expect("the window holds rows");
        (out, c, inside)
    }

    /// Feature rows fed through an accumulator and its snapshot ring, one row
    /// per clock unit, and the accumulator truncated to the last `window`
    /// units, beside the longhand variance of each feature over the rows
    /// inside, each weighted by its decay: what the guard in [`truncated`] is
    /// held to (review 2026-09-27, G5).
    fn truncated_beside_longhand<const K: usize>(
        rows: &[[f64; K]],
        window: f64,
        h: f64,
    ) -> (EwCov, [f64; K]) {
        let lam = (-(1.0 / h)).exp2();
        let mut cov = EwCov::new(K);
        let mut snaps = Snapshots::new(window, 1)
            .unwrap()
            .closed(WindowClosed::Both);
        for (i, x) in rows.iter().enumerate() {
            let (t, l) = (i as f64, if i == 0 { 1.0 } else { lam });
            snaps.offer(t, || Moments::of(&cov, l));
            snaps.trim(t);
            cov.update(x, l, 1.0);
        }
        let now = (rows.len() - 1) as f64;
        let (u, old) = snaps.boundary().unwrap();
        let out = truncated(&cov, old, lam.powf(now - u)).expect("rows inside");
        let inside: Vec<(f64, [f64; K])> = rows
            .iter()
            .enumerate()
            .filter(|&(i, _)| now - i as f64 <= window)
            .map(|(i, x)| (lam.powf(now - i as f64), *x))
            .collect();
        let w: f64 = inside.iter().map(|(w, _)| w).sum();
        let mut var = [0.0; K];
        for (j, v) in var.iter_mut().enumerate() {
            let m = inside.iter().map(|(w, x)| w * x[j]).sum::<f64>() / w;
            *v = inside
                .iter()
                .map(|(w, x)| w * (x[j] - m).powi(2))
                .sum::<f64>()
                / w;
        }
        (out, var)
    }

    /// A window over ordinary rows at a tiny scale keeps its spread: the
    /// guard reads a variance as no spread only where it is below the
    /// rounding of the terms it is formed from, and a variance of 1e-18 over
    /// rows of 1e-9 is many orders above theirs (G5). A guard that added an
    /// O(1) term to that rounding bound read it as nothing.
    #[test]
    fn a_window_at_a_tiny_scale_keeps_its_spread() {
        let mut s = 31u64;
        let rows: Vec<[f64; 2]> = (0..120)
            .map(|_| [1e-9 * lcg(&mut s), 1e-9 * lcg(&mut s)])
            .collect();
        let (out, want) = truncated_beside_longhand(&rows, 30.0, 10.0);
        for (j, want) in want.iter().enumerate() {
            let got = out.var(j);
            assert!(got > 0.0, "feature {j}: read as no spread");
            assert!(
                (got - want).abs() <= 1e-8 * want,
                "feature {j}: {got:e} against {want:e}"
            );
        }
    }

    /// One feature the live state cannot resolve inside the window -- rows
    /// far past the window's own before it, ordinary ones inside -- beside
    /// two it can: the first reads as no spread, its covariance with each
    /// other feature is nothing in both halves of the matrix, and the others
    /// keep the spread they have (G5). At `1e100` and at `1e-40` against
    /// `1e-60`: the guard is a ratio, and holds at any scale.
    #[test]
    fn an_unresolved_feature_beside_resolved_ones() {
        for (far, near) in [(1e100, 1.0), (1e-40, 1e-60)] {
            let mut s = 37u64;
            let rows: Vec<[f64; 3]> = (0..120)
                .map(|i| {
                    let x2 = if i < 60 { far } else { near } * lcg(&mut s);
                    [near * lcg(&mut s), near * lcg(&mut s), x2]
                })
                .collect();
            let (out, want) = truncated_beside_longhand(&rows, 30.0, 10.0);
            assert_eq!(out.var(2), 0.0, "{far:e}: the unresolved feature");
            for (j, &w) in want.iter().enumerate().take(2) {
                assert_eq!(out.cov(j, 2), 0.0, "{far:e}: its column, row {j}");
                assert_eq!(out.cov(2, j), 0.0, "{far:e}: its row, column {j}");
                let got = out.var(j);
                assert!(
                    (got - w).abs() <= 1e-9 * w,
                    "{far:e}, feature {j}: {got:e} against {w:e}"
                );
            }
        }
    }

    /// A window the snapshot cannot be told apart from: the rows before it
    /// carry nearly all the spread the live state holds, so its co-moment
    /// and the snapshot's cancel to their rounding, and the window's own
    /// spread is below it. The difference of the two terms is not a bound
    /// on that rounding; their sum is (G5).
    #[test]
    fn a_window_cancelling_to_its_rounding_reads_as_no_spread() {
        let mut s = 41u64;
        // A long half-life keeps the old rows' share of the live state near
        // one, so `g·C` and `ratio·C_u` are nearly equal.
        let rows: Vec<[f64; 3]> = (0..400)
            .map(|i| {
                let x2 = if i < 370 { 1e60 } else { 1.0 } * lcg(&mut s);
                [lcg(&mut s), lcg(&mut s), x2]
            })
            .collect();
        let (out, _) = truncated_beside_longhand(&rows, 20.0, 5e3);
        assert_eq!(out.var(2), 0.0);
        assert!(out.var(0) > 0.0 && out.var(1) > 0.0);
    }

    /// Weights that move, as a bank's `weight` column does.
    fn weights(i: usize) -> Row {
        Row::Learn(0.5 + ((i * 7919) % 101) as f64 / 100.0)
    }

    /// PLAN task 94. A feature that holds one value over every row inside a
    /// window has no spread there, and the window's Gram says so exactly:
    /// zero variance, zero covariance with every other feature, and that
    /// value as its mean. It used to come back as whatever the subtraction
    /// left, measured up to 4.6e-1 of the terms that cancelled at a level of
    /// 1e8 and a spread of 1e-3, so the feature was kept and standardized by
    /// noise: a windowed lasso at a zero penalty predicted 2.8e55 where the
    /// fit is -1.0. No threshold separates that from a real spread, since the
    /// leftover grows with the level and with the rows since the boundary;
    /// the accumulator knows instead which features have held their value,
    /// and on what weight. The run starts at the boundary row or before it,
    /// across the levels, spreads, half-lives and window lengths measured,
    /// the last a window of a thousand half-lives, where the history's
    /// spread has decayed to its last ulp.
    /// The run's weight and the window's are equal in exact arithmetic;
    /// in doubles the window's is `w_now − f·old.w` with `f` one `exp2` over
    /// the window's clock and the run's a product of per-row factors, and
    /// the two drift apart by about the rows in the window times a rounding
    /// step, scaled by the history's weight. A long window under a long
    /// half-life -- a regime dummy held over a day of second bars under a
    /// month's half-life -- is where that drift is largest (review
    /// 2026-09-25, tasks 94-97, finding 1): fifty thousand rows of history,
    /// a window of as many, half-lives up to 1e7, unit and random weights.
    #[test]
    fn a_long_window_under_a_long_halflife_still_reads_a_held_feature() {
        for (h, window, seed) in [
            (1e6, 49_999.0, 0),
            (1e6, 49_999.0, 1),
            (3e5, 99_999.0, 2),
            (1e7, 199_999.0, 3),
        ] {
            let n = 50_000 + window as usize + 1;
            let from = n - 1 - window as usize;
            let ones = |_: usize| Row::Learn(1.0);
            for rows in [&ones as &dyn Fn(usize) -> Row, &weights] {
                let (w, c, _) = windowed(n, window, h, 0.0, 1.0, from, rows, &[], seed);
                let case = format!("h {h}, window {window}, seed {seed}");
                assert_eq!(w.var(1), 0.0, "{case}: variance");
                assert_eq!(w.cov(0, 1), 0.0, "{case}: covariance");
                assert_eq!(w.mean(1), c, "{case}: the value held is the mean");
            }
        }
    }

    #[test]
    fn a_feature_constant_inside_the_window_has_no_spread_there() {
        let shapes = [
            (0.0, 1.0),
            (0.0, 1e-3),
            (1e3, 1.0),
            (1e6, 1.0),
            (1e6, 1e-3),
            (-1e8, 1.0),
            (-1e8, 1e-3),
        ];
        // Half a clock unit is the last row alone.
        let windows = [
            (0.5, 1.0),
            (0.5, 40.0),
            (1.0, 3.0),
            (9.0, 10.0),
            (9.0, 30.0),
            (199.0, 70.0),
            (1999.0, 2.0),
        ];
        for &(level, scale) in &shapes {
            for &(window, h) in &windows {
                for before in [0usize, 3] {
                    for seed in 0..3 {
                        let n = 400 + window as usize;
                        let from = n - 1 - window as usize - before;
                        let (w, c, _) =
                            windowed(n, window, h, level, scale, from, &weights, &[], seed);
                        let case = format!(
                            "level {level}, scale {scale}, window {window}, h {h}, from {before} before, seed {seed}"
                        );
                        assert_eq!(w.var(1), 0.0, "{case}: variance");
                        for j in [0, 2] {
                            assert_eq!(w.cov(j, 1), 0.0, "{case}: covariance with {j}");
                            assert_eq!(w.cov(1, j), 0.0, "{case}: covariance with {j}, transposed");
                        }
                        assert_eq!(w.mean(1), c, "{case}: the value held is the mean");
                        if window >= 1.0 {
                            assert!(
                                w.var(0) > 0.0,
                                "{case}: the feature that moves keeps its spread"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The other side of the run: a feature whose value changes once inside
    /// the window, or whose boundary row has another value, keeps its
    /// spread, the variance of the rows inside it. Rows the accumulator does
    /// not learn age the run as they age everything else, so a run that
    /// skipped rows is not credited with weight it no longer carries.
    #[test]
    fn a_feature_that_moves_inside_the_window_keeps_its_spread() {
        let learn_or_skip = |i: usize| match i % 5 {
            1 => Row::Skip,
            3 => Row::Decay,
            _ => weights(i),
        };
        for (window, h, rows) in [
            (9.0, 10.0, &weights as &dyn Fn(usize) -> Row),
            (30.0, 8.0, &learn_or_skip),
            (7.0, 2.0, &learn_or_skip),
        ] {
            let n = 300;
            let boundary = n - 1 - window as usize;
            assert!(
                matches!(rows(boundary), Row::Learn(_)),
                "the boundary row must be learned"
            );
            // The run starts one row after the boundary, whose row carries
            // another value; then a run from the boundary with one jump.
            for (from, jumps) in [
                (boundary + 1, vec![(boundary, 5.0)]),
                (boundary, vec![(n - 3, 7.0)]),
            ] {
                let (w, _, inside) = windowed(n, window, h, 0.0, 1.0, from, rows, &jumps, 1);
                let total: f64 = inside.iter().map(|&(_, w)| w).sum();
                let mean = inside.iter().map(|&(x, w)| w * x).sum::<f64>() / total;
                let exact = inside
                    .iter()
                    .map(|&(x, w)| w * (x - mean).powi(2))
                    .sum::<f64>()
                    / total;
                assert!(exact > 1e-6, "window {window}: the case needs a spread");
                let got = w.var(1);
                assert!(
                    (got - exact).abs() <= 1e-9 * exact,
                    "window {window}, h {h}, from {from}: {got} against {exact}"
                );
            }
        }
    }

    /// A row of weight 0 is legal and learns nothing (CLAUDE.md hard rule
    /// 9), so its value is none of the window's spread: a zero-weight row
    /// carrying another value inside the window does not end the run.
    #[test]
    fn a_row_of_no_weight_does_not_end_a_run() {
        let (window, n) = (9.0, 300);
        let odd = n - 4;
        let rows = |i: usize| {
            if i == odd {
                Row::Learn(0.0)
            } else {
                weights(i)
            }
        };
        let (w, c, _) = windowed(n, window, 10.0, 1e3, 1.0, n - 20, &rows, &[(odd, -5.0)], 2);
        assert_eq!(w.var(1), 0.0);
        assert_eq!(w.mean(1), c);
        // A row of any other weight is a learned row, however light: the
        // window alone says what is nothing, by its own weight (review
        // 2026-10-05, CE3). The boundary row, at a weight far below
        // `EMPTY_FRACTION` of the live weight, carrying another value before
        // the run begins, ends the run, and the window reads the spread it
        // brings: the variance of the rows inside, at their decayed weights.
        let boundary = n - 1 - window as usize;
        let rows = |i: usize| {
            if i == boundary {
                Row::Learn(1e-12)
            } else {
                weights(i)
            }
        };
        let (w, _, inside) = windowed(
            n,
            window,
            10.0,
            1e3,
            1.0,
            boundary + 1,
            &rows,
            &[(boundary, -5.0)],
            3,
        );
        let total: f64 = inside.iter().map(|&(_, w)| w).sum();
        let mean = inside.iter().map(|&(x, w)| w * x).sum::<f64>() / total;
        let exact = inside
            .iter()
            .map(|&(x, w)| w * (x - mean).powi(2))
            .sum::<f64>()
            / total;
        assert!(exact > 1e-9, "the case needs a spread: {exact:e}");
        let got = w.var(1);
        assert!(
            (got - exact).abs() <= 1e-4 * exact,
            "a boundary row of little weight: {got:e} against {exact:e}"
        );
    }

    /// The module doc's promise -- a coarse `every` discards more than
    /// asked, never less -- held only while a snapshot stayed inside the
    /// window. After a clock gap longer than the window, or where `every`
    /// rows span more than the window, the newest snapshot was older than
    /// the window, `trim` kept it as the boundary, and rows the window
    /// excludes stayed in the fit (found testing review 2026-09-12, S6).
    #[test]
    fn the_boundary_is_never_older_than_the_window() {
        let ramp = |n: u32| (0..n).map(f64::from).collect::<Vec<_>>();
        let gap = |mut v: Vec<f64>| {
            let end = v[v.len() - 1];
            v.extend([end + 100.0, end + 101.0, end + 102.0]);
            v
        };
        for (every, window, clocks) in [
            // A gap longer than the window.
            (5, 20.0, gap(ramp(101))),
            // No gap: five rows between snapshots span more than the window.
            (5, 2.5, ramp(30)),
            // The control: every row is snapshotted.
            (1, 20.0, gap(ramp(101))),
        ] {
            let mut snaps = Snapshots::new(window, every).unwrap();
            for (i, &t) in clocks.iter().enumerate() {
                snaps.offer(t, || i);
                snaps.trim(t);
                let (b, _) = snaps.boundary().unwrap();
                assert!(
                    b >= t - window,
                    "every {every}, window {window}: the row at {t} is bounded at {b}, \
                     outside the window"
                );
            }
        }
    }

    /// A toy snapshot whose footprint leaves out a vector that is as long
    /// in both shapes: the check must still see it (review 2026-09-26, B4).
    #[test]
    #[should_panic(expected = "does not grow")]
    fn the_footprint_check_sees_a_vector_that_does_not_grow() {
        #[derive(Serialize)]
        struct Toy {
            a: Vec<f64>,
            b: Vec<f64>,
            w: f64,
            q: f64,
            r: f64,
        }
        impl Footprint for Toy {
            fn footprint(&self) -> usize {
                3 * std::mem::size_of::<f64>() + floats(&self.a)
            }
        }
        let toy = |n: usize| Toy {
            a: vec![1.0; n],
            b: vec![1.0; 2],
            w: 0.0,
            q: 0.0,
            r: 0.0,
        };
        assert_footprint_counts_every_vector(&toy(2), &toy(6), "toy");
    }

    /// `takes` says exactly when `offer` forms a snapshot: under every
    /// cadence, across clock gaps, with a thinning budget and a refusing
    /// one, before and after each trips (review 2026-09-26, B missing 4).
    #[test]
    fn takes_says_when_offer_forms_a_snapshot() {
        /// A snapshot of one MiB, so a budget of a few MiB trips in a few rows.
        #[derive(Clone)]
        struct Big;
        impl Footprint for Big {
            fn footprint(&self) -> usize {
                1 << 20
            }
        }
        impl Pack for Big {
            fn pack(&self, _: &mut Packer) {}
            fn unpack(_: &mut Unpacker<'_>) -> Self {
                Big
            }
            fn refill(&mut self, _: &mut Unpacker<'_>) {}
        }
        let mut seed = 5u64;
        let mut lcg = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut tripped = 0;
        for every in [1usize, 2, 3, 5] {
            for budget in [
                None,
                Some(WindowBudget::Thin(4.0)),
                Some(WindowBudget::Refuse(3.0)),
            ] {
                let mut s: Snapshots<Big> = Snapshots::new(6.0, every).unwrap();
                s.set_budget(budget);
                let (mut clock, mut formed, mut refused) = (0.0, 0, false);
                for _ in 0..200 {
                    clock += if lcg() > 0.6 { 4.0 } else { 0.5 };
                    let said = s.takes(clock);
                    let mut made = false;
                    s.offer(clock, || {
                        made = true;
                        Big
                    });
                    assert_eq!(said, made, "every {every}, {budget:?}, at {clock}");
                    formed += usize::from(made);
                    refused |= s.over_budget().is_some();
                    s.trim(clock);
                }
                // A refusing budget that trips forms nothing from then on:
                // at least the budget's worth first (how many more depends
                // on what the clock's gaps trimmed meanwhile), and no more;
                // one that never trips forms as the cadence says, like the
                // others.
                if refused {
                    assert!(matches!(budget, Some(WindowBudget::Refuse(_))));
                    assert!(formed >= 3, "every {every}: {formed} then refused");
                    tripped += 1;
                } else {
                    assert!(formed > 10, "every {every}, {budget:?}: {formed} snapshots");
                }
            }
        }
        assert!(
            tripped >= 1,
            "the refusing budget tripped at the shortest cadence"
        );
    }

    /// Ten of the test rings' eight-byte snapshots, in MiB.
    const TEN: f64 = 80.0 / (1024.0 * 1024.0);

    /// A ring of `n` snapshots a clock unit apart, then given `budget`.
    fn ring_of(n: usize, window: f64, budget: Option<WindowBudget>) -> Snapshots<usize> {
        let mut r = Snapshots::new(window, 1).unwrap();
        for i in 0..n {
            r.offer(i as f64, || i);
            r.trim(i as f64);
        }
        r.set_budget(budget);
        r
    }

    /// A ring's shadow, learning the rows the ring takes, reports the
    /// overrun the ring reaches, when it reaches it, and none where the ring
    /// stays inside its budget: a window of three clock units holds four
    /// snapshots at most, one of thirty reaches ten at the eleventh row --
    /// from a first row at clock 10, and at clock 0 (docs/PLAN.md task 115
    /// (d)). It holds as many snapshots as its ring, counted at the same
    /// bytes.
    /// PLAN 688's cost: a later read of the same ring knows in two
    /// comparisons whether it cuts where an earlier read did
    /// (`cut_holds`), and the answer is the walk's (`cut_key_at`) at every
    /// read no earlier than the key's, on rings with tied stamps, under
    /// both edges, before a read empties the ring and after; an earlier
    /// read is sent to the walk.
    #[test]
    fn a_cut_holds_exactly_where_the_walk_finds_the_same_cut() {
        // Ties, and a stamp behind the one before it, which a ring handed
        // stamps out of order holds: there the snapshots before the cut are
        // out at a later read only because they were out at the key's.
        let orders = [
            [0.0, 1.0, 0.0, 2.5, 1.0, 1.0, 0.0, 3.0, 0.5, 4.0, 1.0],
            [0.0, 4.0, -3.0, 2.5, 1.0, -1.5, 0.0, 3.0, 0.5, 4.0, 1.0],
        ];
        let mut checked = [0usize; 2];
        for (closed, steps) in [WindowClosed::Right, WindowClosed::Both]
            .into_iter()
            .flat_map(|c| orders.iter().map(move |o| (c, o)))
        {
            for emptied in [false, true] {
                let mut ring: Snapshots<usize> = Snapshots::new(6.0, 1).unwrap().closed(closed);
                let mut clock = 0.0;
                for (i, d) in steps.iter().enumerate() {
                    clock += d;
                    ring.offer(clock, || i);
                }
                if emptied {
                    ring.settle(Stamp::from(clock + 20.0), clock, || 99);
                    assert!(ring.is_emptied());
                }
                let reads: Vec<f64> = (0..=60).map(|j| 0.5 * j as f64).collect();
                for &then in &reads {
                    let key = ring.cut_key_at(Stamp::from(then));
                    for &now in &reads {
                        let walk = ring.cut_key_at(Stamp::from(now)).same(&key);
                        let holds = ring.cut_holds(Stamp::from(now), &key);
                        if now >= then {
                            assert_eq!(holds, walk, "{closed:?}, read {now} against {then}");
                            checked[usize::from(holds)] += 1;
                        } else {
                            assert!(!holds || walk, "{closed:?}, read {now} against {then}");
                        }
                    }
                }
            }
        }
        assert!(
            checked[0] > 100 && checked[1] > 100,
            "both answers: {checked:?}"
        );
    }

    #[test]
    fn a_shadow_reports_the_overrun_its_ring_reaches() {
        for (window, start, trips_at) in [
            (3.0, 10.0, None),
            (3.0, 0.0, None),
            (30.0, 10.0, Some(10)),
            (30.0, 0.0, Some(10)),
        ] {
            let mut ring: Snapshots<usize> = Snapshots::new(window, 1).unwrap();
            ring.set_budget(Some(WindowBudget::Refuse(TEN)));
            ring.offer(start, || 0);
            ring.trim(start);
            let mut shadow = WindowShadow::new(start, &ring, 8);
            let mut clock = start;
            let mut tripped = None;
            for i in 1..40 {
                // A model's step: the read at the row's stamp first (PLAN
                // 688), then the row's snapshot.
                ring.settle(Stamp::from(clock + 1.0), clock, || i);
                clock += 1.0;
                ring.offer(clock, || i);
                ring.trim(clock);
                shadow.learn(1.0, None);
                let case = format!("window {window}, from {start}, row {i}");
                assert_eq!(shadow.over_budget(), ring.over_budget(), "{case}");
                assert_eq!(shadow.snapshots(), ring.len(), "{case}: held");
                assert_eq!(shadow.bytes(), ring.bytes(), "{case}: counted");
                if tripped.is_none() && ring.over_budget().is_some() {
                    tripped = Some(i);
                }
            }
            assert_eq!(tripped, trips_at, "window {window}, from {start}");
            if trips_at.is_some() {
                assert_eq!(
                    shadow.over_budget(),
                    Some((88, Cadence::EVERY_ROW)),
                    "eleven snapshots"
                );
            }
        }
    }

    /// `could_refuse` says whether that many rows could take the ring past a
    /// refusing budget, a snapshot a row at most: a budget reached exactly
    /// still fits, one row more does not, a ring already past it could
    /// refuse with no row at all, and a thinning budget or none refuses
    /// nothing.
    #[test]
    fn could_refuse_says_whether_rows_could_cross_a_refusing_budget() {
        let refuse = Some(WindowBudget::Refuse(TEN));
        // Four snapshots of eight bytes held, room for six more.
        let shadow = WindowShadow::new(3.0, &ring_of(4, 1e9, refuse), 8);
        assert!(!shadow.could_refuse(0));
        assert!(!shadow.could_refuse(6), "eighty bytes: the budget exactly");
        assert!(shadow.could_refuse(7), "eighty-eight");
        for budget in [None, Some(WindowBudget::Thin(TEN))] {
            let shadow = WindowShadow::new(3.0, &ring_of(4, 1e9, budget), 8);
            assert!(!shadow.could_refuse(1000), "{budget:?}");
        }
        let over = ring_of(12, 1e9, refuse);
        assert_eq!(
            over.over_budget(),
            Some((96, Cadence::EVERY_ROW)),
            "the fixture"
        );
        assert!(WindowShadow::new(11.0, &over, 8).could_refuse(0));
    }

    /// The accessors: the window as given, the snapshots oldest first, and
    /// whether there are any.
    #[test]
    fn a_ring_reports_its_window_and_its_snapshots_oldest_first() {
        let mut r: Snapshots<usize> = Snapshots::new(7.5, 1).unwrap();
        assert_eq!(r.window(), 7.5);
        assert!(r.is_empty());
        assert_eq!(r.iter().count(), 0);
        for i in 0..4 {
            r.offer(i as f64, || 10 + i);
            r.trim(i as f64);
        }
        assert!(!r.is_empty());
        assert_eq!(r.iter().collect::<Vec<_>>(), vec![10, 11, 12, 13]);
    }

    /// A ring stopped by a refusing budget makes no snapshot, so the
    /// clock can leave its newest behind: `trim` keeps that one, the
    /// boundary, however old it is.
    #[test]
    fn trim_keeps_the_newest_snapshot_however_old() {
        let mut r: Snapshots<usize> = Snapshots::new(5.0, 1).unwrap();
        r.set_budget(Some(WindowBudget::Refuse(8.0 / (1024.0 * 1024.0))));
        r.offer(0.0, || 0);
        r.trim(0.0);
        r.offer(100.0, || 1);
        assert_eq!(
            r.over_budget(),
            Some((16, Cadence::EVERY_ROW)),
            "the second is refused"
        );
        r.trim(100.0);
        assert_eq!(r.len(), 1);
        assert_eq!(r.boundary().map(|b| b.0), Some(0.0));
    }

    /// Under `closed = "both"` a snapshot exactly a window old is inside
    /// the window (the module docs: `t_j >= t - window`), so it does not
    /// force one off the cadence, and a hair older does. Under `"right"`,
    /// the default, it has left: it forces one, and the trim drops it
    /// (docs/PLAN.md task 196, N17).
    #[test]
    fn a_snapshot_at_the_window_edge_is_inside_it_under_both_and_out_under_right() {
        let mut r: Snapshots<usize> = Snapshots::new(5.0, 10).unwrap().closed(WindowClosed::Both);
        r.offer(0.0, || 0);
        assert!(!r.takes(5.0), "exactly a window old");
        r.offer(5.0, || 1);
        assert_eq!(r.len(), 1, "and the cadence is not due");
        r.trim(5.0);
        assert_eq!(r.len(), 1, "and kept");
        assert!(r.takes(5.5));
        r.offer(5.5, || 2);
        assert_eq!(r.len(), 2);

        let mut r: Snapshots<usize> = Snapshots::new(5.0, 10).unwrap();
        assert_eq!(r.edge(), WindowClosed::Right, "the default");
        r.offer(0.0, || 0);
        assert!(!r.takes(4.999), "a hair younger is inside");
        assert!(r.takes(5.0), "exactly a window old has left");
        r.offer(5.0, || 1);
        assert_eq!(r.len(), 2);
        r.trim(5.0);
        assert_eq!(r.iter().collect::<Vec<_>>(), vec![1], "and is trimmed");
    }

    /// The edge rule itself, on stamps of both kinds: older than the window
    /// has left under either edge, exactly the window old under `Right`
    /// only, and younger under neither.
    #[test]
    fn has_left_is_older_or_exactly_the_window_under_right() {
        let w = 1.0;
        for (now, then) in [
            (Stamp::from(3.0), Stamp::from(2.0)),
            (Stamp::Ns(3_000_000_000), Stamp::Ns(2_000_000_000)),
        ] {
            assert!(WindowClosed::Right.has_left(now, then, w));
            assert!(!WindowClosed::Both.has_left(now, then, w));
        }
        for closed in [WindowClosed::Right, WindowClosed::Both] {
            assert!(closed.has_left(Stamp::from(3.5), Stamp::from(2.0), w));
            assert!(!closed.has_left(Stamp::from(2.5), Stamp::from(2.0), w));
            assert!(closed.has_left(Stamp::Ns(3_000_000_001), Stamp::Ns(2_000_000_000), w));
            assert!(!closed.has_left(Stamp::Ns(2_999_999_999), Stamp::Ns(2_000_000_000), w));
        }
    }

    /// Thinning keeps the newest snapshot and every second one before it,
    /// and stops as soon as the ring fits: six snapshots under a budget of
    /// three keep the second, fourth and sixth, at twice the spacing.
    #[test]
    fn thinning_keeps_the_newest_and_every_second_before_it() {
        let r = ring_of(6, 100.0, Some(WindowBudget::Thin(24.0 / (1024.0 * 1024.0))));
        assert_eq!(r.iter().collect::<Vec<_>>(), vec![1, 3, 5]);
        assert_eq!(r.every, 2);
        assert_eq!(r.bytes(), 24, "the budget exactly, which fits");
    }

    /// One snapshot larger than a thinning budget is kept: there is nothing
    /// to thin, and thinning a ring of one would never end.
    #[test]
    fn a_ring_of_one_snapshot_past_a_thinning_budget_keeps_it() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut r: Snapshots<usize> = Snapshots::new(100.0, 1).unwrap();
            r.set_budget(Some(WindowBudget::Thin(4.0 / (1024.0 * 1024.0))));
            r.offer(0.0, || 7);
            let _ = tx.send(r.iter().collect::<Vec<_>>());
        });
        let kept = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("thinning a ring of one snapshot did not end");
        assert_eq!(kept, vec![7]);
    }

    /// The cadence rule written out (docs/PLAN.md task 162), over a stream's
    /// clocks: the first row; then a row whose clock is `spacing` past the
    /// newest snapshot's, or `rows` rows past it, whichever comes first; and,
    /// whatever the cadence, a row whose newest snapshot has left the window
    /// (the module docs): older than it, or exactly as old under the default
    /// `closed = "right"`, at most as old under `"both"`. The rows it
    /// picks, oldest first.
    fn rule_at(
        clocks: &[f64],
        window: f64,
        spacing: f64,
        rows: usize,
        closed: WindowClosed,
    ) -> Vec<usize> {
        let mut picked: Vec<usize> = Vec::new();
        for (i, &c) in clocks.iter().enumerate() {
            let due = match picked.last() {
                None => true,
                Some(&j) => {
                    let age = c - clocks[j];
                    let left = match closed {
                        WindowClosed::Right => age >= window,
                        WindowClosed::Both => age > window,
                    };
                    age >= spacing || i - j >= rows || left
                }
            };
            if due {
                picked.push(i);
            }
        }
        picked
    }

    /// Clocks from irregular steps: a stretch too close together for the
    /// spacing, rows at one stamp, steps longer than a window of 6, and a
    /// burst of rows a hundredth apart.
    fn irregular_clocks() -> Vec<f64> {
        let mut steps = vec![
            0.0, 1.0, 0.5, 2.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 3.0, 0.2, 1.4, 1.0, 0.0, 0.0,
            2.6, 0.3, 0.3, 9.0, 0.4, 7.5, 1.1, 2.4, 2.5, 0.6,
        ];
        steps.extend([0.01; 40]);
        steps.extend([1.7, 0.9, 13.0, 0.2, 2.5, 2.5, 2.5, 0.0, 4.0]);
        steps
            .iter()
            .scan(0.0, |t, d| {
                *t += d;
                Some(*t)
            })
            .collect()
    }

    /// The clocks of a ring's snapshots, oldest first.
    fn clocks_of<S: Pack + Footprint + Clone>(r: &Snapshots<S>) -> Vec<f64> {
        r.ring.places().map(|(clock, _, _)| clock).collect()
    }

    /// A ring fed `clocks`, a snapshot offered and the ring trimmed at each
    /// as a model's step does, and the rows a snapshot was formed at.
    fn snapshot_rows(ring: &mut Snapshots<usize>, clocks: &[f64]) -> Vec<usize> {
        let mut formed = Vec::new();
        for (i, &t) in clocks.iter().enumerate() {
            let said = ring.takes(t);
            let mut made = false;
            ring.offer(t, || {
                made = true;
                i
            });
            assert_eq!(said, made, "row {i}: `takes` and `offer` disagree");
            ring.trim(t);
            if made {
                formed.push(i);
            }
        }
        formed
    }

    /// Snapshots are taken exactly where the rule written out picks them:
    /// on the clock, on the rows, on both whichever comes first, on every
    /// row, and on the stale rule wherever a cadence leaves the newest
    /// snapshot outside the window (docs/PLAN.md task 162).
    #[test]
    fn snapshots_follow_the_clock_the_rows_or_both_whichever_comes_first() {
        // And rows exactly one window apart, on integers, so the edge decides.
        let mut clocks = irregular_clocks();
        assert!(clocks[clocks.len() - 1] < 1000.0);
        clocks.extend([1000.0, 1006.0, 1012.0, 1013.0, 1019.0, 1025.0]);
        let window = 6.0;
        let mut stale = 0;
        let mut edges_differ = 0;
        for (spacing, rows) in [
            (2.5, usize::MAX),
            (f64::INFINITY, 4),
            (2.5, 4),
            (0.7, 3),
            (f64::INFINITY, 1),
            (8.0, usize::MAX),
            (12.0, usize::MAX),
        ] {
            for closed in [WindowClosed::Right, WindowClosed::Both] {
                let mut ring = Snapshots::with_cadence(window, Cadence { spacing, rows })
                    .unwrap()
                    .closed(closed);
                let got = snapshot_rows(&mut ring, &clocks);
                let want = rule_at(&clocks, window, spacing, rows, closed);
                assert_eq!(got, want, "{closed:?}, spacing {spacing}, rows {rows}");
                // The stale rule is what picked a row the cadence alone
                // would not.
                let alone = rule_at(&clocks, f64::INFINITY, spacing, rows, closed);
                stale += usize::from(alone != want);
                assert!(
                    want.len() >= 6,
                    "{closed:?}, spacing {spacing}, rows {rows}: {want:?}"
                );
            }
            edges_differ += usize::from(
                rule_at(&clocks, window, spacing, rows, WindowClosed::Right)
                    != rule_at(&clocks, window, spacing, rows, WindowClosed::Both),
            );
        }
        assert!(stale >= 4, "the stale rule must decide a case");
        assert!(
            edges_differ >= 1,
            "a snapshot exactly one window old must decide a case"
        );
    }

    /// A burst of rows inside one spacing takes no snapshot of its own, so
    /// a ring on the clock holds at most `window / spacing + 2` snapshots
    /// whatever the row rate -- one more than the window's span can fit
    /// spaced apart, and one more between an `offer` and its `trim`. A ring
    /// that takes every row grows with the burst.
    #[test]
    fn a_burst_inside_a_spacing_takes_no_snapshot_of_its_own() {
        let (window, spacing) = (30.0, 2.0);
        let cadence = Cadence {
            spacing,
            rows: usize::MAX,
        };
        let mut on_clock: Snapshots<usize> = Snapshots::with_cadence(window, cadence).unwrap();
        let mut every_row: Snapshots<usize> = Snapshots::new(window, 1).unwrap();
        let bound = (window / spacing) as usize + 2;
        let mut t = 0.0;
        // Rows three units apart, each a snapshot; one apart, every second;
        // a thousand to a unit, two or three in five units; half a unit
        // apart, every fourth; and three thousand at one stamp, none.
        for (rows, step, at_least, at_most) in [
            (50, 3.0, 50, 50),
            (100, 1.0, 50, 50),
            (5000, 0.001, 2, 3),
            (200, 0.5, 49, 51),
            (3000, 0.0, 0, 0),
        ] {
            let mut made = 0;
            for _ in 0..rows {
                t += step;
                on_clock.offer(t, || {
                    made += 1;
                    0
                });
                assert!(on_clock.len() <= bound, "{} snapshots", on_clock.len());
                on_clock.trim(t);
                every_row.offer(t, || 0);
                every_row.trim(t);
            }
            assert!(
                (at_least..=at_most).contains(&made),
                "{rows} rows {step} apart took {made} snapshots"
            );
        }
        assert!(
            every_row.len() > 10 * bound,
            "the every-row ring grew with the burst: {}",
            every_row.len()
        );
    }

    /// Past a thinning budget the ring doubles whichever spacing is in
    /// force -- the clock's, the rows', or both -- as often as it thins;
    /// every row is a row cap of one, which doubles, and a spacing of none
    /// stays none. The boundary stays inside the window throughout.
    #[test]
    fn thinning_doubles_the_cadence_in_force() {
        for (spacing, rows) in [(1.0, usize::MAX), (1.0, 3), (f64::INFINITY, 1)] {
            let mut r: Snapshots<usize> =
                Snapshots::with_cadence(100.0, Cadence { spacing, rows }).unwrap();
            r.set_budget(Some(WindowBudget::Thin(TEN)));
            for i in 0..400u32 {
                let t = f64::from(i) * 0.5;
                r.offer(t, || i as usize);
                r.trim(t);
                assert!(r.bytes() <= 80, "row {i}: {} bytes", r.bytes());
                let (b, _) = r.boundary().unwrap();
                assert!(b >= t - 100.0, "row {i}: bounded at {b}");
            }
            let now = r.cadence();
            let times = if rows == usize::MAX {
                now.spacing / spacing
            } else {
                (now.rows / rows) as f64
            };
            assert!(
                times >= 2.0 && times.log2().fract() == 0.0,
                "{spacing}, {rows}: {now:?}"
            );
            if spacing.is_finite() {
                assert_eq!(now.spacing, spacing * times, "{rows}: the clock doubled");
            } else {
                assert_eq!(now.spacing, f64::INFINITY, "none stays none");
            }
            if rows == usize::MAX {
                assert_eq!(now.rows, usize::MAX, "{spacing}: no cap stays none");
            } else {
                assert_eq!(
                    now.rows,
                    rows * times as usize,
                    "{spacing}: the rows doubled"
                );
            }
        }
    }

    /// A shadow on the clock takes its snapshots where its ring does, row
    /// by row over irregular steps, and reports the overrun the ring
    /// reaches when it reaches it: it carries the spacing (docs/PLAN.md
    /// task 162).
    #[test]
    fn a_shadow_on_the_clock_agrees_with_its_ring() {
        let clocks = irregular_clocks();
        for (spacing, rows) in [(2.5, usize::MAX), (f64::INFINITY, 4), (2.5, 4)] {
            let cadence = Cadence { spacing, rows };
            for budget in [WindowBudget::Refuse(TEN), WindowBudget::Refuse(1e3)] {
                let mut ring: Snapshots<usize> = Snapshots::with_cadence(12.0, cadence).unwrap();
                ring.set_budget(Some(budget));
                ring.offer(clocks[0], || 0);
                ring.trim(clocks[0]);
                let mut shadow = WindowShadow::new(clocks[0], &ring, 8);
                for (i, w) in clocks.windows(2).enumerate() {
                    ring.settle(Stamp::from(w[1]), w[0], || i + 1);
                    ring.offer(w[1], || i + 1);
                    ring.trim(w[1]);
                    shadow.learn(w[1] - w[0], None);
                    let case = format!("{cadence:?}, {budget:?}, row {}", i + 1);
                    assert_eq!(clocks_of(&shadow.ring), clocks_of(&ring), "{case}");
                    assert_eq!(shadow.over_budget(), ring.over_budget(), "{case}");
                }
            }
        }
    }

    /// A ring saved part of a spacing after its newest snapshot, through
    /// either msgpack encoding, takes its next snapshots where the unbroken
    /// one does and ends equal to it: the spacing is in the state, and so
    /// is the clock it is measured from, the newest snapshot's (docs/PLAN.md
    /// task 162).
    #[test]
    fn a_ring_saved_mid_spacing_resumes_identically() {
        let cadence = Cadence {
            spacing: 2.5,
            rows: 7,
        };
        let clocks = irregular_clocks();
        let mut whole: Snapshots<usize> = Snapshots::with_cadence(6.0, cadence).unwrap();
        let want = snapshot_rows(&mut whole, &clocks);
        let mid = |r: &Snapshots<usize>, t: f64| {
            r.ring
                .back_place()
                .is_some_and(|(clock, _)| t - clock > 0.0 && t - clock < cadence.spacing)
        };
        // Cuts where the last row learned is part of a spacing past the
        // newest snapshot, and the next row takes none.
        let newest = |c: usize| *want.iter().rev().find(|&&j| j < c).unwrap();
        let cuts: Vec<usize> = [3, 14, 30, 60]
            .iter()
            .map(|&from| {
                (from..clocks.len())
                    .find(|&c| {
                        let d = clocks[c - 1] - clocks[newest(c)];
                        d > 0.0 && d < cadence.spacing && !want.contains(&c)
                    })
                    .expect("a cut between snapshots")
            })
            .collect();
        type Codec = (fn(&Snapshots<usize>) -> Vec<u8>, &'static str);
        let codecs: [Codec; 2] = [
            (|r| rmp_serde::to_vec(r).unwrap(), "compact"),
            (|r| rmp_serde::to_vec_named(r).unwrap(), "named"),
        ];
        for cut in cuts {
            for (encode, how) in codecs {
                let mut ring: Snapshots<usize> = Snapshots::with_cadence(6.0, cadence).unwrap();
                let mut got = snapshot_rows(&mut ring, &clocks[..cut]);
                assert!(
                    mid(&ring, clocks[cut - 1]),
                    "cut {cut}: not between snapshots"
                );
                ring = rmp_serde::from_slice(&encode(&ring)).unwrap();
                let rest = snapshot_rows(&mut ring, &clocks[cut..]);
                got.extend(rest.iter().map(|i| i + cut));
                assert_eq!(got, want, "cut {cut}, {how}");
                assert_eq!(
                    clocks_of(&ring),
                    clocks_of(&whole),
                    "cut {cut}, {how}: the ring"
                );
                assert_eq!(ring.cadence(), whole.cadence(), "cut {cut}, {how}");
            }
        }
    }

    /// A model configuration's `window_every` and
    /// `max_rows_between_snapshots`, as the cadence a ring runs by: the
    /// clock, the rows, both, and every row -- with neither, at a spacing of
    /// 0, and at a cap of 1 -- as a cap of one and no spacing. A cap of 0 is
    /// no schedule: it stays a cap of 0, which the ring refuses
    /// (docs/PLAN.md task 196, U7), as `check_cadence` refuses it by name.
    #[test]
    fn a_cadence_is_the_clock_the_rows_both_or_every_row() {
        let every_row = Cadence {
            spacing: f64::INFINITY,
            rows: 1,
        };
        for (every, rows, want) in [
            (Some(2.5), None, (2.5, usize::MAX)),
            (None, Some(7), (f64::INFINITY, 7)),
            (Some(2.5), Some(7), (2.5, 7)),
            (None, None, (f64::INFINITY, 1)),
            (Some(0.0), None, (f64::INFINITY, 1)),
            (Some(0.0), Some(7), (f64::INFINITY, 1)),
            (None, Some(0), (f64::INFINITY, 0)),
            (Some(2.5), Some(1), (f64::INFINITY, 1)),
        ] {
            let got = Cadence::of(every, rows);
            assert_eq!((got.spacing, got.rows), want, "{every:?}, {rows:?}");
        }
        assert_eq!(Cadence::of(None, None), every_row);
        assert_eq!(Cadence::of(Some(2.5), None).clock(), Some(2.5));
        assert_eq!(Cadence::of(None, Some(7)).clock(), None);
        assert_eq!(Cadence::of(None, Some(7)).row_cap(), Some(7));
        assert_eq!(Cadence::of(Some(2.5), None).row_cap(), None);
        // A ring takes no spacing that is not a positive number of clock
        // units or none, and no cap of no rows.
        for bad in [0.0, -1.0, f64::NAN] {
            let c = Cadence {
                spacing: bad,
                rows: usize::MAX,
            };
            assert!(Snapshots::<usize>::with_cadence(5.0, c).is_err(), "{bad}");
        }
        let none = Cadence {
            spacing: f64::INFINITY,
            rows: 0,
        };
        assert!(Snapshots::<usize>::with_cadence(5.0, none).is_err());
        assert!(Snapshots::<usize>::with_cadence(5.0, Cadence::of(None, Some(0))).is_err());
        let refused = check_cadence("m", Some(5.0), None, Some(0)).unwrap_err();
        assert!(
            refused.contains("max_rows_between_snapshots must be at least 1"),
            "{refused}"
        );
        assert!(check_cadence("m", Some(5.0), None, Some(1)).is_ok());
    }

    /// A window is a finite, positive number of clock units, and the
    /// refusal says so with the value: it said "must be > 0 (got inf)",
    /// untrue of infinity, for `lasso` and `marginal` (review 2026-10-06,
    /// YA4).
    #[test]
    fn a_window_that_is_not_a_finite_positive_number_is_refused_as_such() {
        for w in [f64::INFINITY, f64::NAN, 0.0, -1.0] {
            let e = Snapshots::<usize>::new(w, 1).unwrap_err();
            assert_eq!(
                e,
                format!(
                    "window_size must be finite and above 0, but it is {w}. Set window_size to \
                     a finite positive number of clock units."
                )
            );
        }
    }

    /// What a `Moments` snapshot counts toward a budget: eight bytes for
    /// every number it holds, with every field present.
    #[test]
    fn a_moments_snapshot_counts_eight_bytes_for_every_number_it_holds() {
        fn numbers(v: &serde_json::Value) -> usize {
            match v {
                serde_json::Value::Number(_) => 1,
                serde_json::Value::Array(a) => a.iter().map(numbers).sum(),
                serde_json::Value::Object(o) => o.values().map(numbers).sum(),
                _ => 0,
            }
        }
        let snap = Moments {
            w: 3.0,
            m: vec![1.0, -2.0],
            c: vec![4.0, 0.5, 0.5, 9.0].into(),
            rows: Some(7),
            q: Some(2.5),
            ql: None,
            prior: None,
        };
        let held = numbers(&serde_json::to_value(&snap).unwrap());
        assert_eq!(held, 9, "the fixture");
        assert_eq!(snap.footprint(), 8 * held);
    }

    /// A window holding less than `EMPTY_FRACTION` of the live weight is
    /// empty, at a live weight of a million and of a millionth: the
    /// fraction is relative, so a remainder ten times it is a window at
    /// either scale, and one a tenth of it is none. So is a remainder of
    /// nothing at all.
    #[test]
    fn a_window_is_empty_below_a_fraction_of_the_live_weight_at_any_scale() {
        for w_now in [1e6, 1e-6] {
            let mut cov = EwCov::new(1);
            cov.update(&[2.0], 1.0, w_now);
            assert_eq!(cov.n_eff(), w_now, "the fixture");
            for (rest, empty) in [
                (0.0, true),
                (0.1 * EMPTY_FRACTION * w_now, true),
                (10.0 * EMPTY_FRACTION * w_now, false),
            ] {
                let w_old = w_now - rest;
                let case = format!("live {w_now:e}, remainder {rest:e}");
                assert_eq!(
                    truncated_scalar(w_now, 2.0, w_old, 2.0, 1.0).is_none(),
                    empty,
                    "{case}: scalar"
                );
                assert_eq!(
                    truncated_mean(w_now, &[2.0], w_old, &[2.0], 1.0).is_none(),
                    empty,
                    "{case}: mean"
                );
                let mut old = Moments::of(&cov, 1.0);
                old.w = w_old;
                // The snapshot precedes the row: the window holds it.
                old.rows = Some(0);
                assert_eq!(
                    truncated(&cov, &old, 1.0).is_none(),
                    empty,
                    "{case}: moments"
                );
            }
        }
    }

    /// A co-moment that is not a number stays one through the truncation:
    /// the window's variance is NaN, where the floor `max(0.0)` read it as 0,
    /// a feature with no spread inside the window, and every comparison the
    /// floors after it make is false for a NaN (review round 4, CB7; task
    /// 182's rule, `crate::solve::clamp_rounding`). A NaN reaches a live or
    /// a snapshot's co-moment only from a state file; the other feature's
    /// variance is a number either way.
    #[test]
    fn a_comoment_that_is_not_a_number_stays_one_in_the_window() {
        let rows = [[1.0, 2.0], [3.0, -1.0], [0.5, 4.0], [2.0, 2.5]];
        for broken in ["live", "snapshot"] {
            let mut cov = EwCov::new(2);
            let mut first = EwCov::new(2);
            for (i, x) in rows.iter().enumerate() {
                cov.update(x, 1.0, 1.0);
                if i == 0 {
                    first.update(x, 1.0, 1.0);
                }
            }
            let mut old = Moments::of(&first, 1.0);
            if broken == "live" {
                let (m, mut c) = (cov.means().to_vec(), cov.comoments().to_full());
                c[0] = f64::NAN;
                let (w, q) = (cov.n_eff(), cov.q_sum());
                cov.set_moments(&m, &c, w, q);
            } else {
                old.c.packed_mut()[0] = f64::NAN;
            }
            let cut = truncated(&cov, &old, 1.0).expect("the window holds weight");
            assert!(cut.var(0).is_nan(), "{broken}: {}", cut.var(0));
            assert!(cut.var(1) > 0.0, "{broken}: {}", cut.var(1));
        }
    }

    /// The windowed Kish sum's floor is `64 eps` of the live sum, and
    /// exclusive, as `TargetMoments::truncated`'s is: a remainder of exactly
    /// that keeps no digit and is the sum whose Kish size is the window's
    /// count of rows, `W_R² / n = 1` for its one unit row (PLAN 778), or 0
    /// in a snapshot with no count; one of twice that is kept. Two unit
    /// rows put the live sum at 2 and the floor at `2^-45`; the snapshot's
    /// sum is set by hand, so both subtractions are exact.
    #[test]
    fn the_windowed_kish_floor_is_sixty_four_epsilons_of_the_live_sum() {
        let mut cov = EwCov::new(1);
        cov.update(&[1.0], 1.0, 1.0);
        cov.update(&[3.0], 1.0, 1.0);
        assert_eq!(cov.q_sum(), Some(2.0), "the fixture");
        for (left, kept, rows) in [
            (2f64.powi(-45), false, Some(1)),
            (2f64.powi(-45), false, None),
            (2f64.powi(-44), true, Some(1)),
        ] {
            let mut old = Moments::of(&cov, 1.0);
            old.w = 1.0;
            old.q = Some(2.0 - left);
            // The snapshot precedes the second row, which the window holds.
            old.rows = rows;
            let cut = truncated(&cov, &old, 1.0).expect("the window holds weight");
            diag_agrees(&cov, &old, 1.0);
            let want = match (kept, rows) {
                (true, _) => left,
                (false, Some(_)) => 1.0,
                (false, None) => 0.0,
            };
            assert_eq!(
                cut.q_sum().map(f64::to_bits),
                Some(want.to_bits()),
                "{left:e}"
            );
        }
    }

    /// A model's cadence is checked where its window is: `window_every` and
    /// `max_rows_between_snapshots` need `window_size`, and `window_every` is
    /// a finite number of clock units, at least 0 (0 snapshots every row).
    #[test]
    fn a_cadence_needs_a_window_and_a_finite_spacing() {
        for (window, every, rows) in [
            (None, None, None),
            (Some(10.0), Some(0.0), None),
            (Some(10.0), Some(2.5), Some(4)),
            (Some(10.0), None, Some(1)),
        ] {
            let got = check_cadence("m", window, every, rows);
            assert!(got.is_ok(), "{window:?} {every:?} {rows:?}: {got:?}");
        }
        for (window, every, rows, want) in [
            (
                None,
                Some(1.0),
                None,
                "m: snapshot_every is set, but window_size is not",
            ),
            (
                None,
                None,
                Some(3),
                "m: max_rows_between_snapshots is set, but window_size is not",
            ),
            (
                Some(10.0),
                Some(-1.0),
                None,
                "snapshot_every must be finite and at least 0",
            ),
            (
                Some(10.0),
                Some(f64::INFINITY),
                None,
                "snapshot_every must be finite",
            ),
            (
                Some(10.0),
                Some(f64::NAN),
                None,
                "snapshot_every must be finite",
            ),
        ] {
            match check_cadence("m", window, every, rows) {
                Err(e) => assert!(e.contains(want), "{every:?}: {e}"),
                Ok(()) => panic!("{window:?} {every:?} {rows:?} is accepted"),
            }
        }
    }

    /// A ring written without a clock spacing -- a JSON from before task 162
    /// -- reads as one spaced by its rows alone (`no_spacing`), so it goes on
    /// taking the snapshots it took.
    #[test]
    fn a_ring_written_without_a_spacing_is_spaced_by_its_rows() {
        let mut ring: Snapshots<usize> = Snapshots::new(10.0, 3).unwrap();
        for i in 0..7 {
            ring.offer(i as f64, || i);
            ring.trim(i as f64);
        }
        let mut v = serde_json::to_value(&ring).unwrap();
        let fields = v.as_object_mut().unwrap();
        assert!(fields.remove("spacing").is_some(), "written");
        let read: Snapshots<usize> = serde_json::from_value(v).unwrap();
        assert_eq!(read, ring);
    }

    /// Task 175 (review CB1): a ring keyed by stamps decides the snapshot
    /// exactly one window old by its edge, on every row. Rows 1 ms apart
    /// under a window of a second, a snapshot every row: from the 1001st row
    /// on, under `closed = "both"` the boundary is the snapshot before the
    /// row exactly a second older than the newest, every row, where the same
    /// ring keyed by the summed clock dropped it once the sum had drifted;
    /// under `"right"`, the default, that one has left, and the boundary is
    /// the next, every row (task 196, N17). Decay still reads the summed
    /// clock: a boundary's clock is the sum's.
    #[test]
    fn a_stamped_ring_decides_a_snapshot_exactly_one_window_old_by_its_edge() {
        let step = crate::seconds_of_ns(1_000_000);
        for (closed, back) in [(WindowClosed::Both, 1000), (WindowClosed::Right, 999)] {
            let mut stamped: Snapshots<usize> = Snapshots::new(1.0, 1).unwrap().closed(closed);
            let mut summed: Snapshots<usize> = Snapshots::new(1.0, 1).unwrap().closed(closed);
            let (mut at_stamped, mut at_summed) = (0.0, 0.0);
            let mut clocks = Vec::new();
            let mut dropped = 0;
            for i in 0..1400usize {
                let d = if i == 0 { 0.0 } else { step };
                stamped.stamp_next(Stamp::Ns(i as i128 * 1_000_000));
                stamped.learn(&mut at_stamped, d, || i);
                summed.learn(&mut at_summed, d, || i);
                assert_eq!(at_stamped, at_summed, "row {i}: one summed clock");
                clocks.push(at_stamped);
                if i >= 1000 {
                    let (u, &row) = stamped.boundary().unwrap();
                    assert_eq!(row, i - back, "{closed:?}, row {i}: the boundary");
                    assert_eq!(u, clocks[row], "row {i}: decayed from the summed clock");
                    dropped += usize::from(*summed.boundary().unwrap().1 != i - back);
                }
            }
            if closed == WindowClosed::Both {
                assert!(dropped > 0, "the summed clock never dropped it");
            }
        }
    }

    /// Thinning keeps the boundary inside the window on the stamps too: rows
    /// 1 ms apart under a window of a second and a thinning budget of a
    /// hundred snapshots, every row's boundary is at most a second behind
    /// the row by the integer nanoseconds, and the ring fits (task 175).
    #[test]
    fn a_thinned_ring_keeps_its_boundary_inside_the_window_on_the_stamps() {
        let mut ring: Snapshots<usize> = Snapshots::new(1.0, 1).unwrap();
        ring.set_budget(Some(WindowBudget::Thin(800.0 / (1024.0 * 1024.0))));
        let step = crate::seconds_of_ns(1_000_000);
        let mut clock = 0.0;
        for i in 0..3_000usize {
            let now = i as i128 * 1_000_000;
            ring.stamp_next(Stamp::Ns(now));
            ring.learn(&mut clock, if i == 0 { 0.0 } else { step }, || i);
            let &row = ring.boundary().unwrap().1;
            assert!(
                now - row as i128 * 1_000_000 <= 1_000_000_000,
                "row {i}: bounded at row {row}"
            );
            assert!(ring.bytes() <= 800, "row {i}: {} bytes", ring.bytes());
        }
        assert!(ring.cadence().rows > 1, "the ring thinned");
    }

    /// The spacing is decided on the stamps too: rows 1 ms apart under a
    /// spacing of 300 ms take a snapshot every 300 rows exactly, where the
    /// summed clock took the fifth a row late (1201) and drifted on.
    #[test]
    fn a_ring_spaces_its_snapshots_on_the_stamps() {
        let cadence = Cadence {
            spacing: crate::seconds_of_ns(300_000_000),
            rows: usize::MAX,
        };
        let step = crate::seconds_of_ns(1_000_000);
        let want: Vec<usize> = (0..3_000).step_by(300).collect();
        for stamp in [true, false] {
            let mut ring: Snapshots<usize> = Snapshots::with_cadence(100.0, cadence).unwrap();
            let mut clock = 0.0;
            let mut taken = Vec::new();
            for i in 0..3_000usize {
                if stamp {
                    ring.stamp_next(Stamp::Ns(i as i128 * 1_000_000));
                }
                let before = ring.len();
                ring.learn(&mut clock, if i == 0 { 0.0 } else { step }, || i);
                if ring.len() > before {
                    taken.push(i);
                }
            }
            if stamp {
                assert_eq!(taken, want, "the stamps' spacing");
            } else {
                assert_eq!(taken[4], 1_201, "the summed clock's spacing drifts");
            }
        }
    }

    /// The diagonal window is the full one's diagonal to the bit: over a
    /// stream with a feature at a large offset, one held throughout, uneven
    /// and zero weights, each snapshot subtracted at boundaries from the
    /// first row to the last -- where the window empties -- by the factor
    /// its age gives, the means, the variances (an unresolved one read as
    /// none, a held one as none at its value), the weight and Kish's sum
    /// agree with [`truncated`]'s; and a snapshot of whole matrices reads
    /// as its diagonal ([`DiagMoments::of_full`]).
    #[test]
    fn the_diagonal_window_is_the_full_ones_diagonal() {
        let k = 4;
        let mut cov = EwCov::with_precision_prior(k, 0.5).unwrap();
        let mut diag = EwCovDiag::with_precision_prior(k, 0.5).unwrap();
        let mut snaps: Vec<(Moments, DiagMoments)> = Vec::new();
        let mut st = 11u64;
        let mut next = || {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (st >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut checked = (0, 0);
        for row in 0..120 {
            let lam = if row % 9 == 0 { 0.6 } else { 0.95 };
            snaps.push((Moments::of(&cov, lam), DiagMoments::of(&diag, lam)));
            let x = [1e9 + next(), 3.25, next() - 0.5, 4.0 * next()];
            let w = match row % 5 {
                0 => 0.0,
                1 => 1e-7,
                _ => next() + 0.1,
            };
            cov.update(&x, lam, w);
            diag.update(&x, lam, w);
            for (age, (full, part)) in snaps.iter().enumerate() {
                assert_eq!(&DiagMoments::of_full(full), part, "row {row}");
                let f = 0.95f64.powi((snaps.len() - age) as i32);
                let a = truncated(&cov, full, f);
                let b = truncated_diag(&diag, part, f);
                assert_eq!(a.is_some(), b.is_some(), "row {row}, snapshot {age}");
                let (Some(a), Some(b)) = (a, b) else {
                    checked.1 += 1;
                    continue;
                };
                checked.0 += 1;
                assert_eq!(b, EwCovDiag::of(&a), "row {row}, snapshot {age}");
            }
        }
        assert!(checked.0 > 1000 && checked.1 > 0, "{checked:?}");
    }

    /// A window written over a kept accumulator ([`truncated_into`],
    /// [`emptied_into`], their diagonal twins) is the one made afresh
    /// ([`truncated`], or the clone emptied by `set_moments`), compared
    /// whole and by its bytes, row after row and snapshot after snapshot,
    /// the kept one never made again: with runs and without, with a prior
    /// and without, blocked and not, through windows that hold nothing
    /// (rows of weight 0 after a long gap) and a held feature, and from a
    /// kept one of another shape, which is made afresh.
    #[test]
    fn a_window_written_in_place_is_the_one_made_afresh() {
        let k = 4;
        let bytes = |v: &EwCov| rmp_serde::to_vec_named(v).unwrap();
        let dbytes = |v: &EwCovDiag| rmp_serde::to_vec_named(v).unwrap();
        for (prior, runs, block) in [
            (true, true, 0),
            (false, true, 0),
            (true, false, 0),
            (true, true, 3),
        ] {
            let cov = if prior {
                EwCov::with_precision_prior(k, 0.5).unwrap()
            } else {
                EwCov::new(k)
            };
            let mut cov = if runs { cov } else { cov.without_runs() };
            cov.set_block_rows(block);
            let mut diag = EwCovDiag::with_precision_prior(k, 0.5).unwrap();
            let mut snaps: Vec<(Moments, DiagMoments)> = Vec::new();
            let mut st = 7u64;
            let mut next = || {
                st = st
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (st >> 11) as f64 / (1u64 << 53) as f64
            };
            // Kept from row to row; the first is of another shape.
            let mut kept = EwCov::new(k + 1);
            let mut kept_diag = EwCovDiag::with_precision_prior(k + 1, 0.5).unwrap();
            let mut work = TruncWork::default();
            let mut seen = (0, 0);
            for row in 0..150 {
                let lam = match row % 40 {
                    39 => 1e-30,
                    r if r % 9 == 0 => 0.6,
                    _ => 0.95,
                };
                snaps.push((Moments::of(&cov, lam), DiagMoments::of(&diag, lam)));
                if snaps.len() > 12 {
                    snaps.remove(0);
                }
                let x = [1e9 + next(), 3.25, next() - 0.5, 4.0 * next()];
                let w = match row % 40 {
                    39 | 0..=3 => 0.0,
                    r if r % 5 == 1 => 1e-7,
                    _ => next() + 0.1,
                };
                cov.update(&x, lam, w);
                diag.update(&x, lam, w);
                // A blocked accumulator is read flushed, as `ewridge`
                // flushes before a solve reads its window; its block size
                // is a field the view keeps.
                cov.flush();
                for (age, (full, part)) in snaps.iter().enumerate() {
                    let f = 0.95f64.powi((snaps.len() - age) as i32);
                    let what = format!(
                        "prior {prior}, runs {runs}, block {block}, row {row}, snapshot {age}"
                    );
                    let fresh = truncated(&cov, full, f).unwrap_or_else(|| {
                        let mut e = cov.clone();
                        e.set_moments(&[0.0; 4], &[0.0; 16], 0.0, full.q.map(|_| 0.0));
                        e
                    });
                    if !truncated_into(&cov, full, f, &mut kept, &mut work) {
                        seen.1 += 1;
                        emptied_into(&cov, full.q.map(|_| 0.0), &mut kept, &mut work);
                    }
                    seen.0 += 1;
                    assert_eq!(kept, fresh, "{what}");
                    assert_eq!(bytes(&kept), bytes(&fresh), "{what}");
                    let fresh = truncated_diag(&diag, part, f).unwrap_or_else(|| {
                        let mut e = diag.clone();
                        e.set_moments(&[0.0; 4], &[0.0; 4], 0.0, None);
                        e
                    });
                    if !truncated_diag_into(&diag, part, f, &mut kept_diag, &mut work) {
                        emptied_diag_into(&diag, None, &mut kept_diag, &mut work);
                    }
                    assert_eq!(kept_diag, fresh, "{what}");
                    assert_eq!(dbytes(&kept_diag), dbytes(&fresh), "{what}");
                }
            }
            assert!(seen.0 > 1500 && seen.1 > 20, "{seen:?}");
        }
    }

    /// A read's key carries the decay factor it was taken at, and says
    /// whether it found the ring emptied.
    #[test]
    fn a_cut_key_carries_its_factor_and_whether_it_is_empty() {
        let key = CutKey::UNMOVED.with_lam(0.5);
        assert!(key.same_lam(0.5));
        assert!(!key.same_lam(0.25));
        assert!(!key.is_empty());
        assert!(!CutKey::UNMOVED.is_empty());
        assert!(CutKey::EMPTIED.is_empty());
    }

    /// The edge set after building is the edge the ring reads by.
    #[test]
    fn a_rings_edge_is_set_after_building() {
        let mut r: Snapshots<usize> = Snapshots::new(5.0, 1).unwrap();
        for closed in [WindowClosed::Both, WindowClosed::Right] {
            r.set_closed(closed);
            assert_eq!(r.edge(), closed);
        }
    }

    /// A ring is written as the fields it holds, in the positional form as
    /// in the named one: with and without a read having emptied it, and with
    /// and without a newest learned stamp apart from the newest snapshot's,
    /// each reads back as it was and is written again byte for byte.
    #[test]
    fn a_ring_is_written_with_the_fields_it_holds() {
        let mut r: Snapshots<usize> = Snapshots::new(6.0, 1).unwrap();
        r.offer(0.0, || 1);
        for emptied in [false, true] {
            for learned in [None, Some(Stamp::from(3.0))] {
                r.emptied = emptied;
                r.newest_learned = learned;
                let case = format!("emptied {emptied}, learned {learned:?}");
                for named in [false, true] {
                    let write = |r: &Snapshots<usize>| {
                        if named {
                            rmp_serde::to_vec_named(r).unwrap()
                        } else {
                            rmp_serde::to_vec(r).unwrap()
                        }
                    };
                    let bytes = write(&r);
                    let back: Snapshots<usize> =
                        rmp_serde::from_slice(&bytes).unwrap_or_else(|e| panic!("{case}: {e}"));
                    assert_eq!(
                        (back.emptied, back.newest_learned),
                        (emptied, learned),
                        "{case}"
                    );
                    assert_eq!(write(&back), bytes, "{case}");
                }
            }
        }
    }

    /// A row is reported as taken for a snapshot exactly on the rows the
    /// ring keeps one for: every third row here, and none once a refusing
    /// budget stops the ring, on a row that was due.
    #[test]
    fn a_ring_says_whether_the_last_row_took_a_snapshot() {
        let mut r: Snapshots<usize> = Snapshots::new(1e9, 3).unwrap();
        r.set_budget(Some(WindowBudget::Refuse(TEN)));
        let mut clock = 0.0;
        let mut taken = Vec::new();
        for i in 0..40 {
            let before = r.len();
            r.learn(&mut clock, 1.0, || i);
            assert_eq!(r.took_last(), r.len() > before, "row {i}");
            taken.push(r.took_last());
        }
        assert_eq!(taken[..7], [true, false, false, true, false, false, true]);
        // Ten snapshots of eight bytes fit; the eleventh, on row 30, does
        // not.
        assert!(r.over_budget().is_some());
        assert_eq!(taken.iter().filter(|t| **t).count(), 10);
    }

    /// The running product is none before the first learned row, and the
    /// product of its factors after.
    #[test]
    fn a_ring_has_no_running_product_before_its_first_row() {
        let mut r: Snapshots<usize> = Snapshots::new(5.0, 1).unwrap();
        assert_eq!(r.product(0), None);
        let mut clock = 0.0;
        r.learn_decayed(&mut clock, 1.0, &[0.5], || 0);
        assert!(r.product(0).is_some());
        assert_eq!(r.product(1), None, "one decay, one product");
    }

    /// A copy of the ring at a read's time holds the oldest snapshot still
    /// inside the window, the boundary itself where it is inside and an
    /// empty one where none is, whether made new or written over an earlier
    /// copy.
    #[test]
    fn a_copy_cuts_at_the_oldest_snapshot_inside_the_window() {
        let mut ring: Snapshots<usize> = Snapshots::new(10.0, 1).unwrap();
        let mut old: Snapshots<usize> = Snapshots::new(10.0, 1).unwrap();
        old.offer(100.0, || 7);
        let empty: Snapshots<usize> = Snapshots::new(10.0, 1).unwrap();
        for i in 0..5 {
            ring.offer(f64::from(i), || 10 + i as usize);
        }
        // At 12.5 the snapshots at 0, 1 and 2 are a window old.
        for (source, now, want) in [
            (&ring, 1.0, 10),
            (&ring, 12.5, 13),
            (&ring, 50.0, 99),
            (&empty, 50.0, 99),
        ] {
            let case = format!("now {now}, {} held", source.len());
            let at = Stamp::from(now);
            let copy = source.cut_copy_at(at, now, || 99);
            assert_eq!(copy.iter().collect::<Vec<_>>(), [want], "{case}");
            let mut into = old.clone();
            source.cut_copy_into(at, now, || 99, &mut into);
            assert_eq!(into, copy, "{case}: written over an earlier copy");
        }
    }

    /// Whether a learned row would take a snapshot is what learning it does:
    /// on a spacing of 5 clock units, the row 5 past the newest snapshot
    /// does and the row 4 past it does not.
    #[test]
    fn a_ring_says_whether_the_next_row_would_take_a_snapshot() {
        let cadence = Cadence {
            spacing: 5.0,
            rows: usize::MAX,
        };
        let mut r: Snapshots<usize> = Snapshots::with_cadence(100.0, cadence).unwrap();
        let mut clock = 0.0;
        r.learn(&mut clock, 1.0, || 0);
        for d in [1.0, 4.0, 5.0, 6.0] {
            let would = r.takes_next(clock, d);
            assert_eq!(would, d >= 5.0, "{d}");
            let (mut ring, mut at) = (r.clone(), clock);
            let before = ring.len();
            ring.learn(&mut at, d, || 1);
            assert_eq!(would, ring.len() > before, "{d}");
        }
    }

    /// The newest learned row's stamp is kept as the newest of the rows
    /// learned, also when a row learned after a read emptied the window is
    /// older than it: a row between the two is then late.
    #[test]
    fn a_ring_keeps_the_newest_learned_stamp_through_an_older_row() {
        let cadence = Cadence {
            spacing: f64::INFINITY,
            rows: usize::MAX,
        };
        let mut r: Snapshots<usize> = Snapshots::with_cadence(10.0, cadence).unwrap();
        let mut clock = 0.0;
        for i in 0..4 {
            r.stamp_next(Stamp::from(f64::from(i)));
            r.learn(&mut clock, 1.0, || 0);
        }
        assert!(r.settle(Stamp::from(100.0), clock, || 1));
        assert!(r.is_emptied());
        r.stamp_next(Stamp::from(2.5));
        assert!(!r.next_is_late(), "an emptied ring takes the row");
        r.learn(&mut clock, 1.0, || 2);
        r.stamp_next(Stamp::from(2.7));
        assert!(r.next_is_late(), "older than the row at 3");
    }

    /// A late row older than every snapshot gets one of its own before
    /// them; one stamped as a snapshot is gets none, since that snapshot
    /// already holds the rows older than it.
    #[test]
    fn a_late_row_before_or_on_a_snapshot_is_placed_once() {
        let ring = || {
            let mut r: Snapshots<usize> = Snapshots::new(100.0, 1).unwrap();
            let mut clock = 0.0;
            for i in 5..9 {
                r.stamp_next(Stamp::from(f64::from(i)));
                r.learn(&mut clock, 1.0, || i as usize);
            }
            r
        };
        let mut r = ring();
        r.stamp_next(Stamp::from(3.0));
        assert!(r.next_is_late());
        assert!(r.absorb_late(&[], |n, _| *n += 100));
        assert_eq!(r.iter().collect::<Vec<_>>(), [5, 105, 106, 107, 108]);
        let mut r = ring();
        r.stamp_next(Stamp::from(6.0));
        assert!(r.next_is_late());
        assert!(!r.absorb_late(&[], |n, _| *n += 100));
        assert_eq!(r.iter().collect::<Vec<_>>(), [5, 6, 107, 108]);
    }

    /// A snapshot of an accumulator that keeps its sum's low part, taken
    /// undecayed and decayed by half, after a few rows.
    fn snapshot_cov() -> EwCov {
        let mut cov = EwCov::new(2);
        cov.keep_square_lo();
        for i in 0..5 {
            let v = f64::from(i);
            cov.update(&[v, v * v], 1.0, 0.5 + v);
        }
        cov
    }

    /// The low part of the sum of squared weights is exact only at the live
    /// sum's scale: a snapshot taken as the sums stand keeps it, a decayed
    /// one none.
    #[test]
    fn a_snapshot_keeps_the_sums_low_part_only_undecayed() {
        let cov = snapshot_cov();
        assert!(cov.q_lo().is_some());
        assert_eq!(Moments::of(&cov, 1.0).ql, cov.q_lo());
        assert_eq!(Moments::of(&cov, 0.5).ql, None);
    }

    /// A late row of no weight (0, negative, not a number) or of another
    /// shape leaves a snapshot as it was.
    #[test]
    fn a_snapshot_takes_no_row_of_no_weight_or_another_shape() {
        let cov = snapshot_cov();
        let before = Moments::of(&cov, 1.0);
        for (x, w) in [
            (&[1.0, 2.0][..], 0.0),
            (&[1.0, 2.0], -1.0),
            (&[1.0, 2.0], f64::NAN),
            (&[1.0], 1.0),
            (&[1.0, 2.0, 3.0], 1.0),
        ] {
            let mut after = before.clone();
            after.absorb(x, w);
            assert_eq!(after, before, "{x:?} at {w}");
        }
        let mut after = before.clone();
        after.absorb(&[1.0, 2.0], 1.0);
        assert_ne!(after, before);
    }

    /// A restored snapshot is read only whole: `k` means, `k²` co-moments, a
    /// weight that is a finite number of at least 0, and a low part that is
    /// none or finite; a low part is read only beside a live sum that keeps
    /// one.
    #[test]
    fn a_snapshot_is_read_only_whole() {
        let good = Moments::of(&snapshot_cov(), 1.0);
        assert!(good.has_shape(2));
        assert!(!good.has_shape(3));
        let with = |edit: &dyn Fn(&mut Moments)| {
            let mut m = good.clone();
            edit(&mut m);
            m
        };
        assert!(with(&|m| m.w = 0.0).has_shape(2));
        assert!(with(&|m| m.ql = None).has_shape(2));
        for (what, bad) in [
            ("means", with(&|m| m.m.push(0.0))),
            (
                "co-moments",
                with(&|m| m.c = crate::LowerTriangle::default()),
            ),
            ("an infinite weight", with(&|m| m.w = f64::INFINITY)),
            ("a negative weight", with(&|m| m.w = -1.0)),
            ("a low part", with(&|m| m.ql = Some(f64::NAN))),
        ] {
            assert!(!bad.has_shape(2), "{what}");
        }
        let kept = |ql| with(&move |m| m.ql = ql);
        assert!(kept(None).low_part_follows(None));
        assert!(kept(None).low_part_follows(Some(1.0)));
        assert!(kept(Some(1.0)).low_part_follows(Some(1.0)));
        assert!(!kept(Some(1.0)).low_part_follows(None));
    }

    /// The bytes a ring counts for a snapshot it has not formed yet are the
    /// ones the formed snapshot holds, with and without the low part.
    #[test]
    fn a_view_of_an_accumulator_counts_the_bytes_of_its_snapshot() {
        let mut plain = snapshot_cov();
        plain.drop_square_lo();
        assert_eq!((lo_bytes(true), lo_bytes(false)), (8, 0));
        for cov in [snapshot_cov(), plain] {
            for lam in [1.0, 0.5] {
                let view = MomentsOf { cov: &cov, lam };
                let case = format!("lam {lam}, low part {}", cov.q_lo().is_some());
                assert_eq!(view.bytes(), view.into_snapshot().footprint(), "{case}");
            }
        }
    }

    /// A stamp goes after every row not younger than it: the back, found
    /// without a search, for a row no older than the newest.
    #[test]
    fn a_late_stamp_is_placed_after_every_row_not_younger() {
        let at = |t: f64| Stamp::Raw(t, 0.0);
        let held: std::collections::VecDeque<Stamp> =
            [1.0, 3.0, 3.0, 5.0].map(at).into_iter().collect();
        SLOT_SEARCHES.with(|c| c.set(0));
        for (key, slot) in [(6.0, 4), (5.0, 4)] {
            assert_eq!(stamp_slot(&held, at(key)), slot, "{key}");
        }
        assert_eq!(stamp_slot(&std::collections::VecDeque::new(), at(2.0)), 0);
        assert_eq!(SLOT_SEARCHES.with(std::cell::Cell::get), 0, "no search");
        for (key, slot) in [(4.0, 3), (3.0, 3), (2.0, 1), (1.0, 1), (0.0, 0)] {
            assert_eq!(stamp_slot(&held, at(key)), slot, "{key}");
        }
        assert_eq!(SLOT_SEARCHES.with(std::cell::Cell::get), 5, "searches");
    }

    /// A run goes in whole, in order, at the place given: between two rows,
    /// at the front, or at the back.
    #[test]
    fn a_run_is_inserted_in_order_at_its_place() {
        for (at, want) in [
            (0, [8, 9, 1, 2, 5]),
            (1, [1, 8, 9, 2, 5]),
            (2, [1, 2, 8, 9, 5]),
            (3, [1, 2, 5, 8, 9]),
        ] {
            let mut held = std::collections::VecDeque::from([1, 2, 5]);
            insert_run(&mut held, at, [8, 9]);
            assert_eq!(held, want, "at {at}");
        }
    }

    /// The product of the decay factors `lams`, in turn.
    fn product(lams: &[f64]) -> Product {
        let mut p = Product::ONE;
        for &lam in lams {
            p.take(lam);
        }
        p
    }

    /// One record per count a snapshot was taken at; it takes the weight of
    /// the next learned row alone, and reads it decayed from that row on.
    #[test]
    fn a_first_row_is_the_first_learned_after_its_snapshot() {
        let now = product(&[0.5, 0.25]);
        let at = product(&[0.5]);
        let mut firsts = FirstRows::default();
        firsts.snapshot(3);
        firsts.snapshot(3);
        assert_eq!(firsts.len(), 1);
        assert_eq!(firsts.prior(3, now), None, "not yet learned");
        firsts.learned(3, 7.0, at);
        firsts.learned(5, 7.0, at);
        assert_eq!(firsts.prior(3, now), None, "not the next row");
        firsts.learned(4, 2.0, at);
        firsts.learned(4, 7.0, Product::ONE);
        assert_eq!(firsts.prior(3, now), Some(0.5), "2 decayed by 0.25");
        assert_eq!(firsts.prior(3, at), Some(2.0));
        assert_eq!(firsts.prior(4, now), None, "no record");
        firsts.snapshot(5);
        assert_eq!(firsts.len(), 2);
        assert_eq!(firsts.footprint(), 2 * std::mem::size_of::<FirstRow>());
        firsts.trim(3);
        assert_eq!(firsts.len(), 2, "the boundary's own is kept");
        firsts.trim(5);
        assert_eq!(firsts.len(), 1);
        assert_eq!(firsts.prior(3, now), None);
    }

    /// A late row moves up the count of every snapshot taken after its place,
    /// so each record still names its snapshot; where the ring gave it a
    /// snapshot of its own, that one's first row is the late row.
    #[test]
    fn a_late_row_moves_the_later_counts_up_and_keeps_its_own() {
        let taken = |counts: &[u64]| {
            let mut firsts = FirstRows::default();
            for &n in counts {
                firsts.snapshot(n);
                firsts.learned(n + 1, n as f64 + 1.0, Product::ONE);
            }
            firsts
        };
        let held = |firsts: &FirstRows| -> Vec<(u64, f64)> {
            firsts.0.iter().map(|e| (e.rows, e.w)).collect()
        };
        let own = Some((9.0, Product::ONE));
        let start = taken(&[0, 2, 5]);
        assert_eq!(held(&start), [(0, 1.0), (2, 3.0), (5, 6.0)]);
        for (from, own, want) in [
            (None, own, vec![(0, 1.0), (2, 3.0), (5, 6.0)]),
            (Some(2), None, vec![(0, 1.0), (3, 3.0), (6, 6.0)]),
            (Some(2), own, vec![(0, 1.0), (2, 9.0), (3, 3.0), (6, 6.0)]),
            (Some(4), own, vec![(0, 1.0), (2, 3.0), (4, 9.0), (6, 6.0)]),
            (Some(7), own, vec![(0, 1.0), (2, 3.0), (5, 6.0), (7, 9.0)]),
            (Some(0), own, vec![(0, 9.0), (1, 1.0), (3, 3.0), (6, 6.0)]),
        ] {
            let mut firsts = start.clone();
            firsts.absorb_late(from, own);
            assert_eq!(held(&firsts), want, "from {from:?}, own {own:?}");
        }
    }

    /// The moments of rows `(x, w)` by their definition: the weight, the
    /// weighted means, the centred second moment of each slot and the sum of
    /// squared weights.
    fn of_rows(rows: &[([f64; 2], f64)]) -> (f64, [f64; 2], [f64; 2], f64) {
        let w: f64 = rows.iter().map(|r| r.1).sum();
        let m = [0, 1].map(|i| rows.iter().map(|r| r.1 * r.0[i]).sum::<f64>() / w);
        let v = [0, 1].map(|i| {
            rows.iter()
                .map(|r| r.1 * (r.0[i] - m[i]).powi(2))
                .sum::<f64>()
                / w
        });
        (w, m, v, rows.iter().map(|r| r.1 * r.1).sum())
    }

    /// A diagonal snapshot is its accumulator's moments, decayed by the
    /// row's factor, and a late row taken into it gives the moments of all
    /// the rows with that one in.
    #[test]
    fn a_diagonal_snapshot_takes_a_late_row_as_its_definition_does() {
        let rows = [([1.0, -2.0], 1.0), ([4.0, 0.5], 3.0), ([-1.0, 7.0], 2.0)];
        let mut cov = EwCovDiag::with_precision_prior(2, 0.5).unwrap();
        cov.keep_square_lo();
        for (x, w) in rows {
            cov.update(&x, 1.0, w);
        }
        let halved = DiagMoments::of(&cov, 0.5);
        assert_eq!((halved.w, halved.q, halved.ql), (3.0, Some(3.5), None));
        let snap = DiagMoments::of(&cov, 1.0);
        assert_eq!(snap.ql, cov.q_lo());
        assert!(snap.ql.is_some());

        for (x, w) in [
            (&[2.0, 2.0][..], 0.0),
            (&[2.0, 2.0], -1.0),
            (&[2.0, 2.0], f64::NAN),
            (&[2.0], 1.0),
            (&[2.0, 2.0, 2.0], 1.0),
        ] {
            let mut after = snap.clone();
            after.absorb(x, w);
            assert_eq!(after, snap, "{x:?} at {w}");
        }

        let late = ([2.5, -3.0], 1.5);
        let mut after = snap.clone();
        after.absorb(&late.0, late.1);
        let (w, m, v, q) = of_rows(&[rows[0], rows[1], rows[2], late]);
        let close = |a: f64, b: f64| assert!((a - b).abs() <= 1e-12 * b.abs(), "{a} {b}");
        close(after.w, w);
        close(after.q.unwrap() + after.ql.unwrap(), q);
        for i in 0..2 {
            close(after.m[i], m[i]);
            close(after.v[i], v[i]);
        }
        assert_eq!(after.rows, Some(4));
    }

    /// A diagonal accumulator that keeps its sum's low part, after a few rows.
    fn snapshot_diag() -> EwCovDiag {
        let mut cov = EwCovDiag::with_precision_prior(2, 0.5).unwrap();
        cov.keep_square_lo();
        for i in 0..5 {
            let v = f64::from(i);
            cov.update(&[v, v * v], 1.0, 0.5 + v);
        }
        cov
    }

    /// [`a_snapshot_is_read_only_whole`], for the diagonal snapshot: `k`
    /// means and `k` second moments.
    #[test]
    fn a_diagonal_snapshot_is_read_only_whole() {
        let good = DiagMoments::of(&snapshot_diag(), 1.0);
        assert!(good.has_shape(2));
        assert!(!good.has_shape(3));
        let with = |edit: &dyn Fn(&mut DiagMoments)| {
            let mut m = good.clone();
            edit(&mut m);
            m
        };
        assert!(with(&|m| m.w = 0.0).has_shape(2));
        assert!(with(&|m| m.ql = None).has_shape(2));
        for (what, bad) in [
            ("means", with(&|m| m.m.push(0.0))),
            ("second moments", with(&|m| m.v.push(0.0))),
            ("an infinite weight", with(&|m| m.w = f64::INFINITY)),
            ("a negative weight", with(&|m| m.w = -1.0)),
            ("a low part", with(&|m| m.ql = Some(f64::NAN))),
        ] {
            assert!(!bad.has_shape(2), "{what}");
        }
        let kept = |ql| with(&move |m| m.ql = ql);
        assert!(kept(None).low_part_follows(None));
        assert!(kept(None).low_part_follows(Some(1.0)));
        assert!(kept(Some(1.0)).low_part_follows(Some(1.0)));
        assert!(!kept(Some(1.0)).low_part_follows(None));
    }

    /// What a window keeps of a sum beside a Gram: the mean of the rows after
    /// its snapshot, from the running mean and the snapshot's, the snapshot's
    /// weight decayed by `f`; nothing once no weight is left.
    #[test]
    fn a_truncated_mean_is_the_mean_of_the_rows_left() {
        let mean = |rows: &[(f64, f64)]| {
            let w: f64 = rows.iter().map(|r| r.1).sum();
            (w, rows.iter().map(|r| r.0 * r.1).sum::<f64>() / w)
        };
        let rows = [(3.0, 2.0), (-1.0, 4.0), (10.0, 1.0), (6.0, 3.0)];
        let f = 0.5;
        let (w_old, m_old) = mean(&rows[..2]);
        let now = [(3.0, 2.0 * f), (-1.0, 4.0 * f), (10.0, 1.0), (6.0, 3.0)];
        let (w_now, m_now) = mean(&now);
        let (w, m) = mean(&rows[2..]);
        let close = |a: f64, b: f64| assert!((a - b).abs() <= 1e-12 * b.abs(), "{a} {b}");

        let (got_w, got) = truncated_scalar(w_now, m_now, w_old, m_old, f).unwrap();
        close(got_w, w);
        close(got, m);
        let (got_w, got) =
            truncated_mean(w_now, &[m_now, -m_now], w_old, &[m_old, -m_old], f).unwrap();
        close(got_w, w);
        close(got[0], m);
        close(got[1], -m);

        for (now, then) in [(w_old * f, w_old), (f64::INFINITY, w_old)] {
            assert_eq!(truncated_scalar(now, m_now, then, m_old, f), None, "{now}");
            assert_eq!(
                truncated_mean(now, &[m_now], then, &[m_old], f),
                None,
                "{now}"
            );
        }
    }
}
