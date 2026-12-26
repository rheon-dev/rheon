//! The sketches behind `ewm_quantile` (docs/PLAN.md task 272 (d)): the
//! exponentially weighted quantile of a window, on `EwQuantile`'s buckets.
//!
//! **What it computes.** Each row with a value counts once, at its own time,
//! with the decayed weight `λ^|t_j − τ|` an `ewm_sum` gives it, and the
//! quantile at `p` is the smallest `x` with `W(≤ x) ≥ p W`: numpy's
//! `inverted_cdf` over the window's values and weights. The values are
//! bucketed as `rheon_core::EwQuantile` buckets them, `⌊64 (e + m − 1)⌋` of
//! `|x| = m · 2^e`, below zero by the magnitude's bucket, so the answer is
//! the representative of the bucket the exact quantile is in: within
//! `EW_QUANTILE_ALPHA = tanh(1/128)`, 0.78%, of it, relatively. A magnitude
//! below the smallest normal float counts as 0.
//!
//! **Three sketches serve the three shapes of a queue.** A backward queue
//! with no window keeps one running sketch (`back`): each value adds `1/s` to
//! its bucket, `s` the decay since the sketch's last fold, kept as one
//! factor beside the buckets and folded into them every 64 halvings, when an
//! end octave holding at most `1e-12` of the weight is dropped, as
//! `EwQuantile` does. A windowed queue is the two-stack queue of
//! `windows.rs`: its `back` stack's rows are a running sketch of the same
//! kind, and its `front` stack's rows, built once when `back` turns over
//! into it, a sketch of their own whose rows leave one at a time, oldest
//! first. A row leaving must take its weight out of its bucket without a
//! subtraction, which would leave a rounding behind in a bucket that should
//! be empty and let it build up row after row. So each `front` row keeps
//! the weight its bucket, its octave and the sketch's total held over the
//! rows newer than it, when `front` was built newest first, and a row
//! leaving puts those three back: the sketch is then exactly the one built
//! from the rows that are left. That is three doubles a row held, against a
//! sketch a row (a prefix merge per row, `2 · 64 · octaves` doubles) for the
//! textbook two-stack queue of mergeable sketches.
//!
//! **A read** walks the buckets of the sketches it reads, `front` and `back`
//! each weighed by its decay to the read and, looking ahead, the open row,
//! in value order, an octave at a time and then the octave's buckets: about
//! as many steps as the window's values span octaves, plus 64. A quantile
//! at or under one half is walked up from the smallest value, one above it
//! down from the largest.

use rheon_core::EwQuantile;
use serde::{Deserialize, Serialize};

use crate::windows::{Direction, KernelDef, QuantileCenter};

/// Buckets per octave, as `EwQuantile`'s.
const BINS: i32 = 64;
/// The octaves of buckets an emptied arm keeps its buffers for.
const RETAIN_OCTAVES: usize = 4;
/// The decay a running sketch takes before it is folded into its buckets,
/// `2^-64`, as `EwQuantile`'s.
const RENORM: f64 = 5.421_010_862_427_522e-20;
/// An end octave at or under this share of the weight is dropped when an
/// unbounded sketch is folded, as `EwQuantile` drops an end bucket.
const PRUNE: f64 = 1e-12;

/// A value's place in a sketch's order: below zero by its magnitude's
/// bucket, zero, above zero by its bucket.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Key {
    Neg(i32),
    Zero,
    Pos(i32),
}

impl Key {
    /// The key of a finite value.
    pub(crate) fn of(v: f64) -> Key {
        let a = v.abs();
        if a < f64::MIN_POSITIVE {
            Key::Zero
        } else if v > 0.0 {
            Key::Pos(EwQuantile::bucket_of(a))
        } else {
            Key::Neg(EwQuantile::bucket_of(a))
        }
    }

    /// The value a sketch reports for this key.
    pub(crate) fn value(self) -> f64 {
        match self {
            Key::Neg(k) => -EwQuantile::bucket_value(k),
            Key::Zero => 0.0,
            Key::Pos(k) => EwQuantile::bucket_value(k),
        }
    }
}

/// An octave with no weight.
static NO_BUCKETS: [f64; BINS as usize] = [0.0; BINS as usize];

/// The octave a bucket is in.
#[inline]
fn octave(k: i32) -> i32 {
    k.div_euclid(BINS)
}

/// One sign's buckets: whole octaves from `lo`, a multiple of 64, each
/// octave's sum beside its buckets.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Arm {
    lo: i32,
    w: Vec<f64>,
    oct: Vec<f64>,
}

impl Arm {
    /// Whether bucket `k` is one the arm holds, which [`Arm::restore`]
    /// indexes without growing it.
    fn covers(&self, k: i32) -> bool {
        let i = i64::from(k) - i64::from(self.lo);
        !self.oct.is_empty() && i >= 0 && i < self.w.len() as i64
    }

    /// The first and last octave held; `None` when empty.
    fn octaves(&self) -> Option<(i32, i32)> {
        (!self.oct.is_empty()).then(|| {
            let first = octave(self.lo);
            (first, first + self.oct.len() as i32 - 1)
        })
    }

    /// The slot of bucket `k`, the octaves grown to hold it.
    fn slot(&mut self, k: i32) -> usize {
        let o = octave(k);
        match self.octaves() {
            None => {
                // An arm that emptied kept its buffers (`prune`): refill them
                // rather than allocate, which is most of what a short window
                // spends on a sparse sign.
                self.lo = o * BINS;
                self.w.clear();
                self.w.resize(BINS as usize, 0.0);
                self.oct.clear();
                self.oct.push(0.0);
            }
            Some((first, _)) if o < first => {
                let grow = (first - o) as usize;
                self.w
                    .splice(0..0, std::iter::repeat_n(0.0, grow * BINS as usize));
                self.oct.splice(0..0, std::iter::repeat_n(0.0, grow));
                self.lo = o * BINS;
            }
            Some((_, last)) if o > last => {
                let grow = (o - last) as usize;
                self.w.resize(self.w.len() + grow * BINS as usize, 0.0);
                self.oct.resize(self.oct.len() + grow, 0.0);
            }
            _ => {}
        }
        (k - self.lo) as usize
    }

    /// Add `x` to bucket `k`; the bucket's and its octave's weight before.
    fn add(&mut self, k: i32, x: f64) -> [f64; 2] {
        let i = self.slot(k);
        let o = i / BINS as usize;
        let prev = [self.w[i], self.oct[o]];
        self.w[i] += x;
        self.oct[o] += x;
        prev
    }

    /// Put back the bucket's and its octave's weight [`Arm::add`] returned.
    fn restore(&mut self, k: i32, prev: [f64; 2]) {
        let i = (k - self.lo) as usize;
        self.w[i] = prev[0];
        self.oct[i / BINS as usize] = prev[1];
    }

    #[inline]
    fn bucket(&self, k: i32) -> f64 {
        let i = i64::from(k) - i64::from(self.lo);
        if i < 0 {
            return 0.0;
        }
        self.w.get(i as usize).copied().unwrap_or(0.0)
    }

    #[inline]
    fn octave_weight(&self, o: i32) -> f64 {
        let i = i64::from(o) - i64::from(octave(self.lo));
        if i < 0 {
            return 0.0;
        }
        self.oct.get(i as usize).copied().unwrap_or(0.0)
    }

    /// The 64 buckets of octave `o`, all 0 where the arm holds none of it:
    /// [`Arm::bucket`] for each of them at once.
    #[inline]
    fn octave_buckets(&self, o: i32) -> &[f64; BINS as usize] {
        let i = i64::from(o) - i64::from(octave(self.lo));
        usize::try_from(i)
            .ok()
            .and_then(|i| self.w.get(i * BINS as usize..))
            .and_then(|w| w.first_chunk())
            .unwrap_or(&NO_BUCKETS)
    }

    fn scale(&mut self, f: f64) {
        self.w.iter_mut().for_each(|x| *x *= f);
        self.oct.iter_mut().for_each(|x| *x *= f);
    }

    fn sum(&self) -> f64 {
        self.oct.iter().sum()
    }

    /// Drop the end octaves holding at most `floor`.
    fn prune(&mut self, floor: f64) {
        let Some(first) = self.oct.iter().position(|&x| x > floor) else {
            // Empty: the same state as `Arm::default()`, and the buffers stay
            // for the arm's next value unless they have grown past a few
            // octaves, which a quiet group should not hold on to.
            if self.w.capacity() > RETAIN_OCTAVES * BINS as usize {
                *self = Arm::default();
            } else {
                self.clear();
            }
            return;
        };
        let last = self.oct.iter().rposition(|&x| x > floor).unwrap_or(first);
        self.oct.truncate(last + 1);
        self.w.truncate((last + 1) * BINS as usize);
        self.oct.drain(..first);
        self.w.drain(..first * BINS as usize);
        self.lo += first as i32 * BINS;
    }

    fn clear(&mut self) {
        self.w.clear();
        self.oct.clear();
        self.lo = 0;
    }

    /// Whole octaves inside the buckets a value can have, every weight
    /// finite and at least 0: what the reads index by.
    fn has_shape(&self) -> bool {
        let indices = i64::from(EwQuantile::bucket_of(f64::MIN_POSITIVE))
            ..=i64::from(EwQuantile::bucket_of(f64::MAX));
        let ok = |x: &f64| x.is_finite() && *x >= 0.0;
        if self.oct.is_empty() {
            return self.w.is_empty();
        }
        let first = i64::from(self.lo);
        let last = first + self.w.len() as i64 - 1;
        self.lo.rem_euclid(BINS) == 0
            && Some(self.w.len()) == self.oct.len().checked_mul(BINS as usize)
            && indices.contains(&(first + i64::from(BINS) - 1))
            && indices.contains(&(last - i64::from(BINS) + 1))
            && self.w.iter().all(ok)
            && self.oct.iter().all(ok)
    }
}

/// Bucket weights of both signs and zero, each over `scale`, anchored at
/// `anchor` (NaN before the first value): a stored weight times `scale` is
/// the weight seen from `anchor`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Sketch {
    neg: Arm,
    zero: f64,
    pos: Arm,
    total: f64,
    anchor: f64,
    scale: f64,
}

impl Default for Sketch {
    fn default() -> Self {
        Sketch {
            neg: Arm::default(),
            zero: 0.0,
            pos: Arm::default(),
            total: 0.0,
            anchor: f64::NAN,
            scale: 1.0,
        }
    }
}

impl Sketch {
    fn clear(&mut self) {
        self.neg.clear();
        self.pos.clear();
        self.zero = 0.0;
        self.total = 0.0;
        self.anchor = f64::NAN;
        self.scale = 1.0;
    }

    /// Add stored weight `x` at `key`; the bucket's, its octave's and the
    /// total's stored weight before.
    fn add(&mut self, key: Key, x: f64) -> [f64; 3] {
        let total = self.total;
        self.total += x;
        match key {
            Key::Zero => {
                let z = self.zero;
                self.zero += x;
                [z, 0.0, total]
            }
            Key::Neg(k) => {
                let [b, o] = self.neg.add(k, x);
                [b, o, total]
            }
            Key::Pos(k) => {
                let [b, o] = self.pos.add(k, x);
                [b, o, total]
            }
        }
    }

    fn restore(&mut self, key: Key, prev: [f64; 3]) {
        match key {
            Key::Zero => self.zero = prev[0],
            Key::Neg(k) => self.neg.restore(k, [prev[0], prev[1]]),
            Key::Pos(k) => self.pos.restore(k, [prev[0], prev[1]]),
        }
        self.total = prev[2];
    }

    /// A value at `tau`, at or after every value before it, seen from the
    /// newest: the decay since the anchor kept in `scale` and folded into
    /// the buckets every 64 halvings, the end octaves of negligible weight
    /// dropped then where `prune`.
    fn add_newest(&mut self, k: &KernelDef, key: Key, tau: f64, prune: bool, w: f64) {
        if self.anchor.is_nan() {
            self.scale = 1.0;
        } else {
            self.scale *= k.discount(tau - self.anchor);
            if self.scale < RENORM {
                self.fold(prune);
            }
        }
        self.anchor = tau;
        self.add(key, w / self.scale);
    }

    /// A value at `tau`, at or after the anchor, seen from the anchor: a
    /// forward window's rows, weighed from the oldest.
    fn add_from_anchor(&mut self, k: &KernelDef, key: Key, tau: f64, w: f64) {
        if self.anchor.is_nan() {
            self.anchor = tau;
        }
        self.add(key, w * k.discount(tau - self.anchor));
    }

    /// Fold `scale` into the buckets.
    fn fold(&mut self, prune: bool) {
        let s = self.scale;
        self.neg.scale(s);
        self.pos.scale(s);
        self.zero *= s;
        self.scale = 1.0;
        self.total = self.zero + self.neg.sum() + self.pos.sum();
        if prune {
            let floor = PRUNE * self.total;
            self.neg.prune(floor);
            self.pos.prune(floor);
            if self.zero <= floor {
                self.zero = 0.0;
            }
            self.total = self.zero + self.neg.sum() + self.pos.sum();
        }
    }

    fn has_weight(&self) -> bool {
        !self.anchor.is_nan() && self.total > 0.0
    }

    fn has_shape(&self) -> bool {
        let ok = |x: f64| x.is_finite() && x >= 0.0;
        self.neg.has_shape()
            && self.pos.has_shape()
            && ok(self.zero)
            && ok(self.total)
            && !self.anchor.is_infinite()
            // A weight is seen from its anchor: a total with none was
            // counted and never read (WIN-7). A total of 0 may keep one.
            && !(self.total > 0.0 && self.anchor.is_nan())
            && self.scale > 0.0
            && self.scale <= 1.0
    }

    /// The buckets held: what the sketch costs.
    fn buckets(&self) -> usize {
        self.neg.w.len() + self.pos.w.len() + 1
    }
}

/// Shift `x` by anchor `c`, clamping to the finite range so extreme direct
/// unit inputs never produce an out-of-range bucket key.
#[inline]
fn shift(x: f64, c: f64) -> f64 {
    let d = x - c;
    if d.is_finite() {
        d
    } else {
        f64::MAX.copysign(d)
    }
}

/// One quantile operator's sketches in a queue ([module docs](self)).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct QSide {
    /// A windowed queue's `front` rows, from the anchor: the newest looking
    /// back, the oldest looking ahead.
    front: Sketch,
    /// Per `front` row, in its order, three: the stored weight of its
    /// bucket, its octave and the total over the rows newer than it; NaN for
    /// a row with no value.
    prev: Vec<f64>,
    /// A windowed queue's `back` rows, or every row of an unbounded one.
    back: Sketch,
    /// Value-scale anchor captured from the stretch's first finite
    /// positive-weight value under `QuantileCenter::First`; `None` before
    /// that value and always `None` under `QuantileCenter::Fixed(_)`, so a
    /// state of the default writes nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    origin: Option<f64>,
}

impl QSide {
    /// An empty side pre-seeded with an existing stretch anchor, for read-only
    /// zero-weight queries over a surviving suffix of a queue.
    pub(crate) fn with_origin(origin: Option<f64>) -> Self {
        Self {
            origin,
            ..Self::default()
        }
    }

    /// The captured `"first"` anchor, if any.
    #[inline]
    pub(crate) fn origin(&self) -> Option<f64> {
        self.origin
    }

    /// Effective value-scale anchor for bucketing and unshifting.
    #[inline]
    fn anchor_for(&self, center: QuantileCenter) -> f64 {
        match center {
            QuantileCenter::Fixed(c) => c,
            QuantileCenter::First => self.origin.unwrap_or(0.0),
        }
    }

    /// Capture `x` as the stretch's anchor under `QuantileCenter::First` if
    /// no valid positive-weight value has anchored this stretch yet.
    #[inline]
    pub(crate) fn seed_origin(&mut self, center: QuantileCenter, x: f64) {
        if matches!(center, QuantileCenter::First) && self.origin.is_none() && x.is_finite() {
            self.origin = Some(if x == 0.0 { 0.0 } else { x });
        }
    }

    /// Bucket key of `x` under anchor `c`, skipping arithmetic when `c == 0.0`.
    #[inline]
    fn key_at(c: f64, x: f64) -> Key {
        if c == 0.0 {
            Key::of(x)
        } else {
            Key::of(shift(x, c))
        }
    }

    /// A row's value `x` (not NaN) at `tau` joins the queue.
    pub(crate) fn push(&mut self, k: &KernelDef, center: QuantileCenter, tau: f64, x: f64) {
        self.push_weighted(k, center, tau, x, 1.0);
    }

    /// [`QSide::push`] for a row of weight `w`, above 0 (`ewm_profile`).
    pub(crate) fn push_weighted(
        &mut self,
        k: &KernelDef,
        center: QuantileCenter,
        tau: f64,
        x: f64,
        w: f64,
    ) {
        if !x.is_finite() {
            return;
        }
        self.seed_origin(center, x);
        let key = Self::key_at(self.anchor_for(center), x);
        match (k.window_size, k.direction) {
            (None, _) => self.back.add_newest(k, key, tau, true, w),
            (Some(_), Direction::Backward) => self.back.add_newest(k, key, tau, false, w),
            (Some(_), Direction::Forward) => self.back.add_from_anchor(k, key, tau, w),
        }
    }

    /// The buckets a row of value `x` would add to `back` were it pushed
    /// now: what it would cost before it is taken.
    pub(crate) fn growth(&self, center: QuantileCenter, x: f64) -> usize {
        let c = match center {
            QuantileCenter::Fixed(c) => c,
            QuantileCenter::First => self.origin.unwrap_or(x),
        };
        let grow = |arm: &Arm, k: i32| match arm.octaves() {
            None => BINS as usize,
            Some((first, last)) => {
                let o = octave(k);
                (first - o).max(o - last).max(0) as usize * BINS as usize
            }
        };
        match Self::key_at(c, x) {
            Key::Zero => 0,
            Key::Neg(k) => grow(&self.back.neg, k),
            Key::Pos(k) => grow(&self.back.pos, k),
        }
    }

    /// Whether either sketch holds stored weight, whatever its decay.
    pub(crate) fn holds_weight(&self) -> bool {
        self.front.has_weight() || self.back.has_weight()
    }

    /// `back`'s rows, their times `tau` and values `x(i)` (NaN for none),
    /// oldest first, turn over into `front`, which is empty: `front` is built
    /// newest first, as the queue pushes them, each row keeping what its
    /// bucket, octave and the total held before it.
    pub(crate) fn turn_over(
        &mut self,
        k: &KernelDef,
        center: QuantileCenter,
        tau: &[f64],
        x: impl Fn(usize) -> f64,
    ) {
        self.turn_over_weighted(k, center, tau, x, |_| 1.0);
    }

    /// [`QSide::turn_over`] for rows of weights `w(i)` (`ewm_profile`).
    pub(crate) fn turn_over_weighted(
        &mut self,
        k: &KernelDef,
        center: QuantileCenter,
        tau: &[f64],
        x: impl Fn(usize) -> f64,
        weight: impl Fn(usize) -> f64,
    ) {
        self.front.clear();
        self.prev.clear();
        let c = self.anchor_for(center);
        if let (Some(&first), Some(&last)) = (tau.first(), tau.last()) {
            // Anchored at the row nearest the window's that holds a value:
            // the newest looking back, the oldest looking ahead. A null row
            // there anchored the weights more than 1074 half-lives from the
            // rows that hold one, and they underflowed to 0 (review
            // 2026-11-23, WIN-2). With no value the anchor is the end row.
            let valued = |i: &usize| !x(*i).is_nan();
            let anchor = match k.direction {
                Direction::Backward => (0..tau.len()).rev().find(valued).map_or(last, |i| tau[i]),
                Direction::Forward => (0..tau.len()).find(valued).map_or(first, |i| tau[i]),
            };
            self.front.anchor = anchor;
            for i in (0..tau.len()).rev() {
                let v = x(i);
                if v.is_nan() {
                    self.prev.extend([f64::NAN; 3]);
                    continue;
                }
                let w = weight(i)
                    * match k.direction {
                        Direction::Backward => k.discount(anchor - tau[i]),
                        Direction::Forward => k.discount(tau[i] - anchor),
                    };
                let prev = self.front.add(Self::key_at(c, v), w);
                self.prev.extend(prev);
            }
        }
        self.back.clear();
    }

    /// Whether a forward `front`, its anchor row gone, holds less than
    /// `2^-64` of the anchor's weight: its rows are seen from a time so far
    /// back that their weights lose their digits, and past 1074 half-lives
    /// all of them (review 2026-11-23, WIN-2). [`QSide::rebuild_front`]
    /// anchors them afresh.
    pub(crate) fn faded(&self) -> bool {
        !self.prev.is_empty() && self.front.total < RENORM
    }

    /// `front` made again from its rows, `tau` and `x(i)` oldest first as
    /// [`QSide::turn_over`] takes them, `back` kept as it is.
    pub(crate) fn rebuild_front(
        &mut self,
        k: &KernelDef,
        center: QuantileCenter,
        tau: &[f64],
        x: impl Fn(usize) -> f64,
    ) {
        let back = std::mem::take(&mut self.back);
        self.turn_over(k, center, tau, x);
        self.back = back;
    }

    /// `front`'s oldest row, at index `top` with value `x`, leaves: its
    /// bucket, octave and the total are what they were before it.
    pub(crate) fn pop(&mut self, center: QuantileCenter, top: usize, x: f64) {
        if !x.is_nan() {
            let c = self.anchor_for(center);
            let p = &self.prev[3 * top..3 * top + 3];
            self.front.restore(Self::key_at(c, x), [p[0], p[1], p[2]]);
        }
        self.prev.truncate(3 * top);
        if top == 0 {
            self.front.clear();
        }
    }

    pub(crate) fn clear(&mut self) {
        self.front.clear();
        self.prev.clear();
        self.back.clear();
        self.origin = None;
    }

    /// Whether the sketches can be read and added to, `front` holding a row
    /// of `prev` for each of its rows, whose values are `front`, and the
    /// bucket of each that [`QSide::pop`] puts back: a damaged state file
    /// whose row lay outside the arm decoded, passed the shape check and
    /// panicked indexing past the arm at the pop (review P7).
    pub(crate) fn has_shape(
        &self,
        center: QuantileCenter,
        front: impl ExactSizeIterator<Item = f64>,
    ) -> bool {
        let origin_ok = match center {
            QuantileCenter::Fixed(c) => c.is_finite() && self.origin.is_none(),
            QuantileCenter::First => {
                self.origin.is_none_or(f64::is_finite)
                    && (!(self.front.has_weight() || self.back.has_weight())
                        || self.origin.is_some())
            }
        };
        origin_ok
            && Some(self.prev.len()) == front.len().checked_mul(3)
            && self.front.has_shape()
            && self.back.has_shape()
            && self.holds(center, front)
    }

    /// Whether `front` holds the bucket of each of `values`, and what a pop
    /// puts back for each: three stored weights, finite and at least 0, for
    /// a row with a value, and NaN for one without (review 2026-11-23,
    /// WIN-7: a damaged weight there was restored into the sketch).
    fn holds(&self, center: QuantileCenter, values: impl Iterator<Item = f64>) -> bool {
        let c = self.anchor_for(center);
        values.zip(self.prev.as_chunks::<3>().0).all(|(x, p)| {
            if x.is_nan() {
                return p.iter().all(|v| v.is_nan());
            }
            p.iter().all(|v| v.is_finite() && *v >= 0.0)
                && match Self::key_at(c, x) {
                    Key::Zero => true,
                    Key::Neg(k) => self.front.neg.covers(k),
                    Key::Pos(k) => self.front.pos.covers(k),
                }
        })
    }

    /// The buckets the sketches hold.
    pub(crate) fn buckets(&self) -> usize {
        self.front.buckets() + self.back.buckets()
    }

    /// The quantile at `p` of the window the sketches hold, with `open`, a
    /// forward window's open row as its time and value, counted too; `None`
    /// with no weight.
    pub(crate) fn read(
        &self,
        k: &KernelDef,
        center: QuantileCenter,
        p: f64,
        open: Option<(f64, f64)>,
    ) -> Option<f64> {
        let held = [&self.front, &self.back].map(|s| s.has_weight().then_some(s));
        let anchors = held
            .iter()
            .flatten()
            .map(|s| s.anchor)
            .chain(open.map(|o| o.0));
        // Each part seen from the anchor nearest the window's row: the newest
        // looking back, the oldest looking ahead, so no factor is above 1.
        let forward = k.direction == Direction::Forward;
        let reference = if forward {
            anchors.fold(f64::INFINITY, f64::min)
        } else {
            anchors.fold(f64::NEG_INFINITY, f64::max)
        };
        let seen = |a: f64| {
            if forward {
                k.discount(a - reference)
            } else {
                k.discount(reference - a)
            }
        };
        let mut parts = [(&self.front, 0.0); 2];
        let mut n = 0;
        for s in held.into_iter().flatten() {
            parts[n] = (s, s.scale * seen(s.anchor));
            n += 1;
        }
        let c = match center {
            QuantileCenter::Fixed(c) => c,
            QuantileCenter::First => self.origin.unwrap_or_else(|| open.map_or(0.0, |(_, v)| v)),
        };
        let extra = open.map(|(t, v)| (Self::key_at(c, v), seen(t)));
        let q = quantile(&parts[..n], extra, p)?;
        Some(if c == 0.0 { q } else { q + c })
    }
}

/// The quantile at `p` of the sketches `parts`, each weighed by its factor,
/// and `extra`, one value at its weight: the representative of the first
/// bucket, in value order, at which the weight reaches `p` of the total.
/// `None` with no weight.
pub(crate) fn quantile(parts: &[(&Sketch, f64)], extra: Option<(Key, f64)>, p: f64) -> Option<f64> {
    let extra_w = extra.map_or(0.0, |(_, w)| w);
    let total: f64 = parts.iter().map(|(s, c)| c * s.total).sum::<f64>() + extra_w;
    if total.is_nan() || total <= 0.0 {
        return None;
    }
    let up = p <= 0.5;
    let mut walk = Walk {
        parts,
        extra,
        target: if up { p * total } else { (1.0 - p) * total },
        up,
        cum: 0.0,
        last: None,
    };
    // In value order: the negative arm from its largest magnitude, zero, the
    // positive arm from its smallest; or the reverse, from the top.
    let found = if up {
        walk.arm(true, true)
            .or_else(|| walk.zero())
            .or_else(|| walk.arm(false, false))
    } else {
        walk.arm(false, true)
            .or_else(|| walk.zero())
            .or_else(|| walk.arm(true, false))
    };
    // A rounding can leave the sums a hair short of the target at the far
    // end: the last bucket with weight is then the one.
    found.or_else(|| walk.last()).map(Key::value)
}

/// Where a walk last saw weight: a key, or an octave it passed whole.
#[derive(Clone, Copy)]
enum Last {
    Key(Key),
    Octave { neg: bool, o: i32, down: bool },
}

/// A walk over the buckets of several sketches in one order.
struct Walk<'a> {
    parts: &'a [(&'a Sketch, f64)],
    extra: Option<(Key, f64)>,
    target: f64,
    /// Up from the smallest value, reaching the target (`W(≤ x) ≥ p W`);
    /// else down from the largest, passing it (`W(≥ x) > (1 − p) W`).
    up: bool,
    cum: f64,
    last: Option<Last>,
}

impl Walk<'_> {
    fn reached(&self, cum: f64) -> bool {
        if self.up {
            cum >= self.target
        } else {
            cum > self.target
        }
    }

    fn zero(&mut self) -> Option<Key> {
        let w: f64 = self.parts.iter().map(|(s, c)| c * s.zero).sum::<f64>()
            + self
                .extra
                .filter(|(k, _)| *k == Key::Zero)
                .map_or(0.0, |(_, w)| w);
        if w > 0.0 {
            self.cum += w;
            self.last = Some(Last::Key(Key::Zero));
            if self.reached(self.cum) {
                return Some(Key::Zero);
            }
        }
        None
    }

    fn side(neg: bool, s: &Sketch) -> &Arm {
        if neg { &s.neg } else { &s.pos }
    }

    /// The extra value's bucket, where it is on this arm.
    fn extra_on(&self, neg: bool) -> Option<(i32, f64)> {
        self.extra.and_then(|(k, w)| match (k, neg) {
            (Key::Neg(b), true) | (Key::Pos(b), false) => Some((b, w)),
            _ => None,
        })
    }

    /// The octaves the parts and the extra value hold on one arm.
    fn octaves(&self, neg: bool) -> Option<(i32, i32)> {
        let held = self
            .parts
            .iter()
            .filter_map(|(s, _)| Self::side(neg, s).octaves());
        let ex = self.extra_on(neg).map(|(b, _)| (octave(b), octave(b)));
        held.chain(ex).reduce(|(a, b), (c, d)| (a.min(c), b.max(d)))
    }

    fn octave_weight(&self, neg: bool, o: i32) -> f64 {
        self.parts
            .iter()
            .map(|(s, c)| c * Self::side(neg, s).octave_weight(o))
            .sum::<f64>()
            + self
                .extra_on(neg)
                .filter(|(b, _)| octave(*b) == o)
                .map_or(0.0, |(_, w)| w)
    }

    /// Each part's factor and its buckets of octave `o` on one arm; a second
    /// part there is none of is a factor 0 over no weight, which adds
    /// nothing to a sum.
    fn rows<'p>(
        parts: &[(&'p Sketch, f64)],
        neg: bool,
        o: i32,
    ) -> [(f64, &'p [f64; BINS as usize]); 2] {
        debug_assert!(parts.len() <= 2);
        let mut rows = [(0.0, &NO_BUCKETS); 2];
        for (row, (s, c)) in rows.iter_mut().zip(parts) {
            *row = (*c, Self::side(neg, s).octave_buckets(o));
        }
        rows
    }

    fn bucket(&self, neg: bool, b: i32) -> f64 {
        self.parts
            .iter()
            .map(|(s, c)| c * Self::side(neg, s).bucket(b))
            .sum::<f64>()
            + self
                .extra_on(neg)
                .filter(|(e, _)| *e == b)
                .map_or(0.0, |(_, w)| w)
    }

    /// The `i`-th bucket of octave `o` in walk order.
    fn nth(o: i32, i: i32, down: bool) -> i32 {
        if down {
            o * BINS + BINS - 1 - i
        } else {
            o * BINS + i
        }
    }

    /// One arm, the negative where `neg`, its magnitudes from the largest
    /// down where `down`: the negative arm walks its magnitudes down going up
    /// in value, the positive arm going down.
    fn arm(&mut self, neg: bool, down: bool) -> Option<Key> {
        let (lo, hi) = self.octaves(neg)?;
        let key = |b: i32| if neg { Key::Neg(b) } else { Key::Pos(b) };
        for i in 0..=(hi - lo) {
            let o = if down { hi - i } else { lo + i };
            let ow = self.octave_weight(neg, o);
            if ow.is_nan() || ow <= 0.0 {
                continue;
            }
            if !self.reached(self.cum + ow) {
                self.cum += ow;
                self.last = Some(Last::Octave { neg, o, down });
                continue;
            }
            // The target is in this octave: its buckets, in order. Each
            // part's buckets are read as a row, and a bucket no part holds
            // weight in, which cannot reach the target, is passed over
            // before its sum is taken: a few at a time, where a window
            // holds a few rows, and so few buckets of the 64 have weight.
            let rows = Self::rows(self.parts, neg, o);
            let (extra_at, extra_w) = self
                .extra_on(neg)
                .filter(|(b, _)| octave(*b) == o)
                .map_or((usize::MAX, 0.0), |(b, w)| ((b - o * BINS) as usize, w));
            const STEP: usize = 8;
            let mut last = None;
            for c in 0..BINS as usize / STEP {
                let base = (if down {
                    BINS as usize / STEP - 1 - c
                } else {
                    c
                }) * STEP;
                let held = rows.iter().any(|&(_, r)| {
                    r[base..base + STEP].iter().fold(0, |a, x| a | x.to_bits()) != 0
                });
                if !held && !(base..base + STEP).contains(&extra_at) {
                    continue;
                }
                for s in 0..STEP {
                    let at = base + if down { STEP - 1 - s } else { s };
                    let ex = if at == extra_at { extra_w } else { 0.0 };
                    let w = rows.iter().map(|&(c, r)| c * r[at]).sum::<f64>() + ex;
                    if w > 0.0 {
                        let b = o * BINS + at as i32;
                        self.cum += w;
                        last = Some(b);
                        if self.reached(self.cum) {
                            return Some(key(b));
                        }
                    }
                }
            }
            // The octave's sum reached it and its buckets' a rounding short.
            if let Some(b) = last {
                return Some(key(b));
            }
        }
        None
    }

    /// The last bucket the walk saw weight in.
    fn last(&self) -> Option<Key> {
        match self.last? {
            Last::Key(k) => Some(k),
            Last::Octave { neg, o, down } => (0..BINS)
                .rev()
                .map(|j| Self::nth(o, j, down))
                .find(|&b| self.bucket(neg, b) > 0.0)
                .map(|b| if neg { Key::Neg(b) } else { Key::Pos(b) }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::windows::Closed;

    fn kernel(direction: Direction, half_life: f64, window: Option<f64>) -> KernelDef {
        KernelDef {
            ties: crate::windows::Ties::Instant,
            direction,
            half_life,
            window_size: window,
            window_ns: None,
            closed: Closed::Right,
            since: None,
        }
    }

    /// Review P7: a damaged state's `front` row whose bucket the sketch
    /// does not hold passed the shape check and panicked at its pop,
    /// indexing past the arm. `holds` finds it; every row a real turn-over
    /// put there it holds, and a missing value is no bucket.
    #[test]
    fn the_front_holds_the_bucket_of_each_of_its_rows() {
        let k = kernel(Direction::Backward, 2.0, Some(6.0));
        let tau = [0.0, 1.0, 2.0, 3.0];
        let x = [0.5, -3.0, f64::NAN, 1e-320];
        let mut side = QSide::default();
        let c = QuantileCenter::default();
        side.turn_over(&k, c, &tau, |i| x[i]);
        // `front` is newest first, its row `j` the `tau` row `3 − j`.
        let x = [1e-320, f64::NAN, -3.0, 0.5];
        assert!(side.has_shape(c, x.iter().copied()));
        assert!(side.holds(c, x.iter().copied()));
        for far in [1e300, -1e300, 4.0e-300] {
            assert!(
                !side.holds(c, [1e-320, f64::NAN, far, 0.5].into_iter()),
                "{far:e}"
            );
        }
        // Each row a real turn-over put there pops without a panic.
        for top in (0..tau.len()).rev() {
            side.pop(c, top, x[top]);
        }
    }

    /// The exact quantile at `p` of values and weights: the smallest `x`
    /// with `W(≤ x) ≥ p W`, numpy's `inverted_cdf`.
    fn exact(mut vw: Vec<(f64, f64)>, p: f64) -> f64 {
        vw.sort_by(|a, b| a.0.total_cmp(&b.0));
        let total: f64 = vw.iter().map(|x| x.1).sum();
        let mut cum = 0.0;
        for (v, w) in &vw {
            cum += w;
            if cum >= p * total {
                return *v;
            }
        }
        vw.last().unwrap().0
    }

    fn within(got: f64, want: f64) -> bool {
        (got - want).abs() <= rheon_core::EW_QUANTILE_ALPHA * want.abs() * (1.0 + 1e-12)
            || want.abs() < f64::MIN_POSITIVE && got == 0.0
    }

    /// A seeded stream of signed values over ten decades, with zeros.
    fn values(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = (s >> 11) as f64 / (1u64 << 53) as f64;
                let e = ((s >> 3) % 11) as i32 - 5;
                match s % 13 {
                    0 => 0.0,
                    1..=5 => -u * 10f64.powi(e),
                    _ => u * 10f64.powi(e),
                }
            })
            .collect()
    }

    /// An unbounded backward sketch reads within the sketch's accuracy of
    /// the exact decayed quantile at every level, after every row, on
    /// irregular steps across many folds.
    #[test]
    fn a_running_sketch_is_within_its_accuracy_of_the_exact_quantile() {
        let k = kernel(Direction::Backward, 3.0, None);
        let xs = values(3000, 1);
        let mut q = QSide::default();
        let c = QuantileCenter::default();
        let mut taus = Vec::new();
        let mut t = 0.0;
        for (i, &x) in xs.iter().enumerate() {
            t += [0.0, 0.5, 1.0, 2.5][i % 4];
            taus.push(t);
            q.push(&k, c, t, x);
            if i % 37 != 0 {
                continue;
            }
            for p in [0.01, 0.25, 0.5, 0.75, 0.99] {
                let vw: Vec<(f64, f64)> = xs[..=i]
                    .iter()
                    .zip(&taus)
                    .map(|(&v, &s)| (v, (-(t - s) / 3.0).exp2()))
                    .filter(|&(_, w)| w > 1e-11)
                    .collect();
                let want = exact(vw, p);
                let got = q.read(&k, c, p, None).unwrap();
                assert!(within(got, want), "row {i} p {p}: {got} against {want}");
            }
        }
        // Folded many times: 7,500 units at a half-life of 3.
        assert!(q.back.anchor > 2000.0 && q.back.scale > RENORM);
    }

    impl Walk<'_> {
        /// [`Walk::arm`] as it was before it read an octave's buckets a row
        /// at a time: each bucket's weight summed over the parts by
        /// [`Walk::bucket`], every one of the 64 looked at in turn.
        fn arm_by_buckets(&mut self, neg: bool, down: bool) -> Option<Key> {
            let (lo, hi) = self.octaves(neg)?;
            let key = |b: i32| if neg { Key::Neg(b) } else { Key::Pos(b) };
            for i in 0..=(hi - lo) {
                let o = if down { hi - i } else { lo + i };
                let ow = self.octave_weight(neg, o);
                if ow.is_nan() || ow <= 0.0 {
                    continue;
                }
                if !self.reached(self.cum + ow) {
                    self.cum += ow;
                    self.last = Some(Last::Octave { neg, o, down });
                    continue;
                }
                let mut last = None;
                for j in 0..BINS {
                    let b = Walk::nth(o, j, down);
                    let w = self.bucket(neg, b);
                    if w > 0.0 {
                        self.cum += w;
                        last = Some(b);
                        if self.reached(self.cum) {
                            return Some(key(b));
                        }
                    }
                }
                if let Some(b) = last {
                    return Some(key(b));
                }
            }
            None
        }
    }

    /// [`quantile`] over [`Walk::arm_by_buckets`].
    fn quantile_by_buckets(
        parts: &[(&Sketch, f64)],
        extra: Option<(Key, f64)>,
        p: f64,
    ) -> Option<f64> {
        let extra_w = extra.map_or(0.0, |(_, w)| w);
        let total: f64 = parts.iter().map(|(s, c)| c * s.total).sum::<f64>() + extra_w;
        if total.is_nan() || total <= 0.0 {
            return None;
        }
        let up = p <= 0.5;
        let mut walk = Walk {
            parts,
            extra,
            target: if up { p * total } else { (1.0 - p) * total },
            up,
            cum: 0.0,
            last: None,
        };
        let found = if up {
            walk.arm_by_buckets(true, true)
                .or_else(|| walk.zero())
                .or_else(|| walk.arm_by_buckets(false, false))
        } else {
            walk.arm_by_buckets(false, true)
                .or_else(|| walk.zero())
                .or_else(|| walk.arm_by_buckets(true, false))
        };
        found.or_else(|| walk.last()).map(Key::value)
    }

    /// A walk that takes an octave's buckets a row at a time, and passes
    /// over a run of them no part holds weight in, ends where the walk
    /// that sums every bucket does, to the bit: over one part and two, with
    /// and without an extra value, signs mixed, zeros, spans of one octave
    /// and of many, at every level.
    #[test]
    fn a_walk_passing_empty_buckets_ends_where_the_bucket_by_bucket_walk_does() {
        let k = kernel(Direction::Backward, 3.0, None);
        let mut seed = 7u64;
        let mut draw = |n: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        let levels = [0.0, 0.01, 0.25, 0.5, 0.5001, 0.75, 0.99, 1.0];
        let mut reads = 0;
        for case in 0..400u64 {
            let sketch = |draw: &mut dyn FnMut(u64) -> u64| {
                let mut s = Sketch::default();
                let n = 1 + draw(6) as usize;
                let xs = values(n, draw(1 << 20));
                let mut tau = 0.0;
                for x in xs {
                    tau += draw(4) as f64 * 0.5;
                    // A narrow span of values on some cases: one octave.
                    let x = if case % 3 == 0 {
                        1.0 + x.abs() % 0.5
                    } else {
                        x
                    };
                    s.add_newest(&k, Key::of(x), tau, false, 1.0);
                }
                s
            };
            let (a, b) = (sketch(&mut draw), sketch(&mut draw));
            let parts = [(&a, 1.0), (&b, 0.1 + draw(9) as f64 / 10.0)];
            let extra = match draw(3) {
                0 => None,
                _ => {
                    let x = values(1, draw(1 << 20))[0];
                    Some((Key::of(if case % 3 == 0 { 1.2 } else { x }), 0.5))
                }
            };
            for n in [1, 2] {
                for p in levels {
                    let got = quantile(&parts[..n], extra, p);
                    let want = quantile_by_buckets(&parts[..n], extra, p);
                    assert_eq!(
                        got.map(f64::to_bits),
                        want.map(f64::to_bits),
                        "case {case} parts {n} p {p}"
                    );
                    reads += usize::from(got.is_some());
                }
            }
        }
        assert!(reads > 5000, "{reads} reads with a value");
    }

    /// A row leaving `front` puts back its bucket's, octave's and the
    /// total's weight to the bit: the sketch after any number of rows leave
    /// is the one built from the rows that are left.
    #[test]
    fn a_row_leaving_front_leaves_the_sketch_of_the_rest_to_the_bit() {
        let k = kernel(Direction::Backward, 5.0, Some(100.0));
        let xs = values(200, 2);
        let tau: Vec<f64> = (0..xs.len()).map(|i| i as f64 * 0.5).collect();
        let mut a = QSide::default();
        let c = QuantileCenter::default();
        a.turn_over(&k, c, &tau, |i| if i % 9 == 4 { f64::NAN } else { xs[i] });
        for top in (0..xs.len()).rev() {
            // `front` holds rows 0..=top in reverse: front index `f` is row
            // `len - 1 - f`, the oldest on top.
            let rest = xs.len() - top;
            let mut b = QSide::default();
            b.turn_over(&k, c, &tau[rest - 1..], |i| {
                let r = rest - 1 + i;
                if r % 9 == 4 { f64::NAN } else { xs[r] }
            });
            assert_eq!(a.front.total.to_bits(), b.front.total.to_bits(), "{top}");
            for p in [0.1, 0.5, 0.9] {
                assert_eq!(a.read(&k, c, p, None), b.read(&k, c, p, None), "{top} {p}");
            }
            let r = xs.len() - 1 - top;
            a.pop(c, top, if r % 9 == 4 { f64::NAN } else { xs[r] });
        }
        assert!(a.prev.is_empty() && !a.front.has_weight());
    }

    /// One value at a time: the representative of its bucket, its sign kept;
    /// a subnormal magnitude reads 0.
    #[test]
    fn one_value_reads_its_buckets_representative() {
        let k = kernel(Direction::Backward, 2.0, None);
        let c = QuantileCenter::default();
        for x in [1.0, -1.0, 3.7e-200, -6.1e250, 1e-310, -0.0, 0.0] {
            let mut q = QSide::default();
            q.push(&k, c, 0.0, x);
            let got = q.read(&k, c, 0.5, None).unwrap();
            assert!(
                within(got, if x.abs() < f64::MIN_POSITIVE { 0.0 } else { x }),
                "{x}: {got}"
            );
            assert_eq!(
                got.is_sign_negative() && got != 0.0,
                x < 0.0 && x.abs() >= f64::MIN_POSITIVE
            );
        }
    }

    /// An outlier far past the rest is dropped when the sketch folds, once
    /// its weight is negligible: the buckets go back to the rest's span.
    #[test]
    fn an_unbounded_sketch_drops_an_outlier_once_it_is_negligible() {
        let k = kernel(Direction::Backward, 1.0, None);
        let c = QuantileCenter::default();
        let mut q = QSide::default();
        q.push(&k, c, 0.0, 1e200);
        for i in 1..200 {
            q.push(&k, c, f64::from(i), 1.0 + f64::from(i % 7) / 10.0);
        }
        assert!(q.buckets() < 200, "{} buckets", q.buckets());
    }

    /// An arm that empties is the state of a new one, and its next value
    /// lands where it would in a new one; its buffers stay for that value
    /// unless they grew past a few octaves.
    #[test]
    fn an_emptied_arm_is_a_new_arm_and_keeps_small_buffers() {
        let fresh = |k: i32| {
            let mut a = Arm::default();
            a.add(k, 2.0);
            a
        };
        let mut a = Arm::default();
        a.add(70, 1.0);
        a.add(75, 1.0);
        a.prune(10.0);
        assert_eq!(a, Arm::default());
        assert!(a.w.capacity() >= BINS as usize);
        // A different octave than before: the same state a new arm gets.
        a.add(-200, 2.0);
        assert_eq!(a, fresh(-200));
        // Grown over many octaves, an emptied arm lets its buffers go.
        a.add(5000, 1.0);
        assert!(a.w.capacity() > RETAIN_OCTAVES * BINS as usize);
        a.prune(10.0);
        assert_eq!(a, Arm::default());
        assert_eq!(a.w.capacity(), 0);
        a.add(5, 2.0);
        assert_eq!(a, fresh(5));
    }

    #[test]
    fn a_damaged_sketch_has_no_shape() {
        let k = kernel(Direction::Backward, 2.0, None);
        let c = QuantileCenter::default();
        let mut q = QSide::default();
        for (i, x) in values(50, 3).into_iter().enumerate() {
            q.push(&k, c, i as f64, x);
        }
        assert!(q.has_shape(c, std::iter::empty()));
        assert!(!q.has_shape(c, std::iter::once(1.0)));
        let mut bad = q.clone();
        bad.back.pos.lo += 1;
        assert!(!bad.has_shape(c, std::iter::empty()));
        let mut bad = q.clone();
        bad.back.neg.oct.pop();
        assert!(!bad.has_shape(c, std::iter::empty()));
        let mut bad = q.clone();
        bad.back.scale = 0.0;
        assert!(!bad.has_shape(c, std::iter::empty()));
        let mut bad = q;
        bad.back.total = f64::NAN;
        assert!(!bad.has_shape(c, std::iter::empty()));
    }

    /// WIN-7 (the 2026-11-23 review, PLAN 578d): what a pop puts back is a
    /// stored weight, finite and at least 0, for a row with a value and NaN
    /// for one without; and a sketch with weight has an anchor. A damaged
    /// `prev`, or a weight with no anchor, passed the shape check: the pop
    /// then restored a NaN or a negative weight, and a sketch with a total
    /// and no anchor read no weight while it counted it. Every state a run
    /// makes passes: a turn-over over nulls only, which keeps its anchor
    /// with a total of 0, and a pop to an empty `front`.
    #[test]
    fn what_a_pop_puts_back_and_a_weights_anchor_are_in_the_shape() {
        let k = kernel(Direction::Backward, 2.0, Some(6.0));
        let c = QuantileCenter::default();
        let tau = [0.0, 1.0, 2.0];
        let x = [0.5, f64::NAN, 3.0];
        let mut side = QSide::default();
        side.turn_over(&k, c, &tau, |i| x[i]);
        // `front` is newest first: its row `j` is the `tau` row `2 − j`.
        let x = [3.0, f64::NAN, 0.5];
        assert!(side.has_shape(c, x.iter().copied()));
        for (at, v) in [
            (0, f64::NAN),
            (1, -1.0),
            (2, f64::INFINITY),
            (3, 0.0),
            (6, f64::NAN),
        ] {
            let mut bad = side.clone();
            bad.prev[at] = v;
            // Row 1 holds no value: its three are NaN, and 0 there is damage.
            assert!(!bad.has_shape(c, x.iter().copied()), "prev[{at}] = {v}");
        }
        let mut bad = side.clone();
        bad.front.anchor = f64::NAN;
        assert!(
            !bad.has_shape(c, x.iter().copied()),
            "a total with no anchor"
        );
        // Popped to empty, oldest first as a window lets its rows go.
        let mut empty = side.clone();
        for top in (0..tau.len()).rev() {
            empty.pop(c, top, x[top]);
        }
        assert!(empty.has_shape(c, std::iter::empty()));
        let mut nulls = QSide::default();
        nulls.turn_over(&k, c, &tau, |_| f64::NAN);
        assert!(nulls.has_shape(c, [f64::NAN; 3].into_iter()));
        assert!(nulls.front.total == 0.0 && !nulls.front.anchor.is_nan());
    }

    #[test]
    fn centered_fixed_and_first_bound_error_by_deviation_from_anchor() {
        let k = kernel(Direction::Backward, 100.0, None);
        let mut s: u64 = 0x517cc1b727220a95;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let n = 400;
        let mut xs = Vec::with_capacity(n);
        for _ in 0..n {
            let u1 = next().max(1e-12);
            let u2 = next();
            let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
            xs.push(100.0 + 0.05 * z);
        }
        let mut q0 = QSide::default();
        let mut q100 = QSide::default();
        let mut qfirst = QSide::default();
        let c0 = QuantileCenter::Fixed(0.0);
        let c100 = QuantileCenter::Fixed(100.0);
        let cf = QuantileCenter::First;
        for (i, &x) in xs.iter().enumerate() {
            let t = i as f64;
            q0.push(&k, c0, t, x);
            q100.push(&k, c100, t, x);
            qfirst.push(&k, cf, t, x);
        }
        // Compute exact exponentially weighted median on the last row.
        let half_life = 100.0_f64;
        let t_last = (n - 1) as f64;
        let mut weighted: Vec<(f64, f64)> = xs
            .iter()
            .enumerate()
            .map(|(i, &x)| (x, (-((t_last - i as f64) / half_life)).exp2()))
            .collect();
        weighted.sort_by(|a, b| a.0.total_cmp(&b.0));
        let total: f64 = weighted.iter().map(|(_, w)| *w).sum();
        let mut acc = 0.0;
        let mut exact = weighted[0].0;
        for (x, w) in weighted {
            acc += w;
            if acc >= 0.5 * total {
                exact = x;
                break;
            }
        }
        let e0 = (q0.read(&k, c0, 0.5, None).unwrap() - exact).abs() / 0.05;
        let e100 = (q100.read(&k, c100, 0.5, None).unwrap() - exact).abs() / 0.05;
        let ef = (qfirst.read(&k, cf, 0.5, None).unwrap() - exact).abs() / 0.05;
        assert!(e0 > 4.0, "uncentered error should exceed 4 sd, got {e0}");
        assert!(e100 <= 0.01, "fixed center=100 error too large: {e100} sd");
        assert!(ef <= 0.02, "center=first error too large: {ef} sd");
        assert_eq!(q0.origin(), None);
        assert_eq!(q100.origin(), None);
        assert_eq!(qfirst.origin(), Some(xs[0]));
    }

    #[test]
    fn first_center_locks_zero_first_value_and_reanchors_after_clear() {
        let k = kernel(Direction::Backward, 5.0, None);
        let cf = QuantileCenter::First;
        let mut q = QSide::default();
        // Leading NaN does not anchor.
        q.push(&k, cf, 0.0, f64::NAN);
        assert_eq!(q.origin(), None);
        // Positive-weight -0.0 anchors at canonical 0.0 and stays locked.
        q.push(&k, cf, 1.0, -0.0);
        assert_eq!(q.origin().map(f64::to_bits), Some(0.0_f64.to_bits()));
        q.push(&k, cf, 2.0, 50.0);
        assert_eq!(q.origin(), Some(0.0));
        // Reset clears the anchor so the next stretch re-anchors.
        q.clear();
        assert_eq!(q.origin(), None);
        q.push(&k, cf, 10.0, 200.0);
        assert_eq!(q.origin(), Some(200.0));
        let got = q.read(&k, cf, 0.5, None).unwrap();
        assert_eq!(got, 200.0);
    }

    #[test]
    fn turn_over_and_pop_preserve_exact_bits_with_centered_anchor() {
        let k = kernel(Direction::Backward, 5.0, Some(100.0));
        let xs: Vec<f64> = (0..60)
            .map(|i| 100.0 + 0.05 * ((i as f64 * 1.7).sin()))
            .collect();
        let tau: Vec<f64> = (0..xs.len()).map(|i| i as f64 * 0.5).collect();
        for c in [QuantileCenter::Fixed(100.0), QuantileCenter::First] {
            let mut a = QSide::default();
            if matches!(c, QuantileCenter::First) {
                a.seed_origin(c, xs[0]);
            }
            a.turn_over(&k, c, &tau, |i| if i % 7 == 3 { f64::NAN } else { xs[i] });
            for top in (0..xs.len()).rev() {
                let rest = xs.len() - top;
                let mut b = QSide::with_origin(a.origin());
                b.turn_over(&k, c, &tau[rest - 1..], |i| {
                    let r = rest - 1 + i;
                    if r % 7 == 3 { f64::NAN } else { xs[r] }
                });
                assert_eq!(a.front.total.to_bits(), b.front.total.to_bits(), "{top}");
                for p in [0.1, 0.5, 0.9] {
                    assert_eq!(
                        a.read(&k, c, p, None).map(f64::to_bits),
                        b.read(&k, c, p, None).map(f64::to_bits),
                        "{top} {p}"
                    );
                }
                let r = xs.len() - 1 - top;
                a.pop(c, top, if r % 7 == 3 { f64::NAN } else { xs[r] });
            }
            assert!(a.prev.is_empty() && !a.front.has_weight());
        }
    }

    #[test]
    fn has_shape_rejects_corrupted_origin_state() {
        let k = kernel(Direction::Backward, 5.0, None);
        let cf = QuantileCenter::First;
        let c100 = QuantileCenter::Fixed(100.0);
        let mut q = QSide::default();
        q.push(&k, cf, 0.0, 100.0);
        q.push(&k, cf, 1.0, 100.05);
        assert!(q.has_shape(cf, std::iter::empty()));
        // Origin populated under Fixed center is rejected.
        assert!(!q.has_shape(c100, std::iter::empty()));
        // Missing origin with weight under First center is rejected.
        let mut missing = q.clone();
        missing.origin = None;
        assert!(!missing.has_shape(cf, std::iter::empty()));
        // Non-finite origin is rejected.
        for bad_origin in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bad = q.clone();
            bad.origin = Some(bad_origin);
            assert!(!bad.has_shape(cf, std::iter::empty()));
        }
        // Seeded empty QSide (forward open row) is valid under First, invalid under Fixed.
        let mut open_only = QSide::default();
        open_only.seed_origin(cf, 100.0);
        assert!(open_only.has_shape(cf, std::iter::empty()));
        assert!(!open_only.has_shape(c100, std::iter::empty()));
    }
}
