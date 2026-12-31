//! The store a quantile fit's served level is read from
//! ([`crate::robust`]'s `quantile_level`): a sketch of signed values read
//! about a point `c`, which is the fit as it stands.
//!
//! The buckets are [`SignedEwQuantile`](super::SignedEwQuantile)'s, 32 an
//! octave of the magnitude and the same band a sign half, without the tracked
//! median and MAD window, which nothing reads here.

use std::cell::Cell;

use serde::{Deserialize, Serialize};

use super::{
    BINS32, IQR_BAND_OCTAVES, PRUNE, RENORM, Side32, index32, one_side_buckets, value_at32,
};

/// Weighted signed values in buckets, decayed alike.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct LevelSketch {
    neg: Side32,
    pos: Side32,
    zero: f64,
    /// The decay since the buckets were last rescaled: a stored weight times
    /// `scale` is the weight.
    scale: f64,
    /// The weight held nearer 0 than its values are, on each side.
    #[serde(default)]
    under: Past,
    #[serde(default)]
    over: Past,
}

/// Weight of values further out than a half's band reached, which its last
/// bucket holds: all that is known of them is that they are `at` or past it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
struct Past {
    at: f64,
    /// As a bucket's weight.
    w: f64,
}

impl Past {
    fn has_shape(&self) -> bool {
        self.at.is_finite() && self.w >= 0.0 && self.w.is_finite()
    }
}

thread_local! {
    /// The buckets a sketch's are moved into, and copied back from
    /// ([`LevelSketch::shift`]).
    static SPARE: Cell<Option<Box<[Vec<f64>; 2]>>> = const { Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// The buckets and points offered to the windows of reads on this thread
    /// ([`Window::take`]).
    static TAKEN: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
pub(crate) mod switches {
    thread_local! {
        /// The buckets summed to place a point ([`super::Side32::place`]).
        pub static SUMMED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        /// The buckets asked what share of them is under a point
        /// ([`super::Side32::part`]).
        pub static SHARED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }
}

/// `Σ w`, four lanes at a time.
fn sum(w: &[f64]) -> f64 {
    let (four, rest) = w.as_chunks::<4>();
    let mut s = [0.0; 4];
    for f in four {
        for (a, b) in s.iter_mut().zip(f) {
            *a += b;
        }
    }
    (s[0] + s[2]) + (s[1] + s[3]) + rest.iter().sum::<f64>()
}

/// The lower edge of bucket `k`.
fn edge(k: i32) -> f64 {
    value_at32(f64::from(k) / BINS32)
}

/// How much of `[lo, hi]` is under `at`.
fn part_under(lo: f64, hi: f64, at: f64) -> f64 {
    ((at - lo) / (hi - lo)).clamp(0.0, 1.0)
}

/// The buckets [`Window::pass`] takes at once.
const RUN: usize = 8;

/// The mean of the weighted quantile over the ranks from `bottom` to `top`,
/// counted from one end of the values, as they are walked toward that end, or
/// from it where `BACK`.
struct Window<const BACK: bool> {
    /// The weight from the end to where the walk stands.
    rest: f64,
    top: f64,
    bottom: f64,
    seen: f64,
    sum: f64,
}

impl<const BACK: bool> Window<BACK> {
    /// Over the ranks `[bottom, top]`, the walk standing at `rest`.
    fn new(rest: f64, (bottom, top): (f64, f64)) -> Self {
        Self {
            rest,
            top,
            bottom,
            seen: 0.0,
            sum: 0.0,
        }
    }

    /// The weight `w` spread evenly over the distances `[near, far]` that
    /// `ends` gives, asked only where the window has some of it. False once
    /// the window is behind.
    #[inline]
    fn take(&mut self, w: f64, ends: impl FnOnce() -> (f64, f64)) -> bool {
        #[cfg(test)]
        TAKEN.with(|c| c.set(c.get() + 1));
        if w > 0.0 {
            // The weight from the end to the bucket's nearer edge and to its
            // farther one.
            let (from, to) = if BACK {
                (self.rest + w, self.rest)
            } else {
                (self.rest, self.rest - w)
            };
            let (top, bottom) = (from.min(self.top), to.max(self.bottom));
            if top > bottom {
                let (near, far) = ends();
                let middle = (from - 0.5 * (top + bottom)) / w;
                self.sum += (top - bottom) * (near + (far - near) * middle);
                self.seen += top - bottom;
            }
            self.rest = if BACK { from } else { to };
        }
        self.goes_on()
    }

    #[inline]
    fn goes_on(&self) -> bool {
        if BACK {
            self.rest < self.top
        } else {
            self.rest > self.bottom
        }
    }

    /// Passes a run of whole buckets, last first where `DOWN`, if it ends before
    /// the window begins: their weights are added in the order
    /// [`Self::take`] would, to the same bits.
    #[inline]
    fn pass<const DOWN: bool>(&mut self, run: &[f64; RUN]) -> bool {
        let mut to = self.rest;
        for k in 0..RUN {
            let w = run[if DOWN { RUN - 1 - k } else { k }];
            to = if BACK { to + w } else { to - w };
        }
        let before = if BACK {
            to <= self.bottom
        } else {
            to >= self.top
        };
        if before {
            self.rest = to;
        }
        before
    }

    /// `take` of each of the whole buckets of the weights `w`, last first where
    /// `DOWN`, of the edges `ends` gives, for as long as it goes on.
    #[inline]
    fn each<const DOWN: bool>(&mut self, w: &[f64], ends: impl Fn(usize) -> (f64, f64)) -> bool {
        if DOWN {
            let runs = w.as_rchunks().1.iter().rev();
            let n = w.len() - RUN * runs.take_while(|r| self.pass::<DOWN>(r)).count();
            (0..n).rev().all(|j| self.take(w[j], || ends(j)))
        } else {
            let runs = w.as_chunks().0.iter();
            let n = RUN * runs.take_while(|r| self.pass::<DOWN>(r)).count();
            (n..w.len()).all(|j| self.take(w[j], || ends(j)))
        }
    }
}

/// The buckets between the point at the magnitude `far` and the end of the
/// values on one side of it.
struct Way<'a> {
    /// The half the point is in, and the other.
    own: &'a Side32,
    other: &'a Side32,
    /// The point's bucket, `None` where it is 0.
    at: Option<usize>,
    /// The weight at 0.
    zero: f64,
    far: f64,
    /// Whether the end is the point's own half's.
    out: bool,
}

impl Way<'_> {
    /// The mean distance from the point over `window`, 0 where it has no
    /// weight. What is at 0 is half on either side of a point there.
    fn mean<const BACK: bool>(&self, mut window: Window<BACK>) -> f64 {
        let (at, far) = (self.at, self.far);
        let w = &mut window;
        if self.out {
            let zero = if at.is_none() { 0.5 * self.zero } else { 0.0 };
            let at_0 = |w: &mut Window<BACK>| w.take(zero, || (0.0, 0.0));
            let rest = |w: &mut Window<BACK>| self.own.outward(w, at.unwrap_or(0), far);
            if BACK {
                if rest(w) {
                    at_0(w);
                }
            } else if at_0(w) {
                rest(w);
            }
        } else {
            let zero = if at.is_none() { 0.5 } else { 1.0 } * self.zero;
            let own = |w: &mut Window<BACK>| at.is_none_or(|i| self.own.inward(w, i, far));
            let at_0 = |w: &mut Window<BACK>| w.take(zero, || (far, far));
            let other = |w: &mut Window<BACK>| self.other.across(w, far);
            let _ = if BACK {
                other(w) && at_0(w) && own(w)
            } else {
                own(w) && at_0(w) && other(w)
            };
        }
        if window.seen > 0.0 {
            window.sum / window.seen
        } else {
            0.0
        }
    }
}

/// A point among the values of a [`LevelSketch`] ([`LevelSketch::about`]).
pub(crate) struct About<'a> {
    /// The half the point is in, and the other.
    own: &'a Side32,
    other: &'a Side32,
    /// The point's bucket, `None` where it is 0.
    at: Option<usize>,
    /// The weight at 0.
    zero: f64,
    c: f64,
    total: f64,
    /// The weight under the point and over it.
    under: f64,
    over: f64,
}

impl About<'_> {
    /// [`LevelSketch::off`] at this point.
    pub(crate) fn off(&self, tau: f64, per_row: f64, kept: impl Fn(f64) -> f64) -> f64 {
        let (total, under, over) = (self.total, self.under, self.over);
        let d = ((1.0 - tau) * under - tau * over) / total;
        let share = kept(d);
        if share <= 0.0 {
            return 0.0;
        }
        let (rest, p) = if d > 0.0 {
            (under, tau)
        } else {
            (over, 1.0 - tau)
        };
        let h = (0.5 * per_row).min(p).min(1.0 - p);
        let ranks = ((p - h) * total, (p + h) * total);
        let way = Way {
            own: self.own,
            other: self.other,
            at: self.at,
            zero: self.zero,
            far: self.c.abs(),
            out: (d > 0.0) == (self.c < 0.0),
        };
        // From the end the ranks are counted from where that passes less
        // weight than the way from `c` does, as at a tail.
        let mean = if 2.0 * p * total < rest {
            way.mean(Window::<true>::new(0.0, ranks))
        } else {
            way.mean(Window::<false>::new(rest, ranks))
        };
        let off = share * mean;
        if d > 0.0 { -off } else { off }
    }
}

impl Side32 {
    /// Each bucket of weight: its edges' magnitudes and its weight.
    fn spans(&self) -> impl Iterator<Item = (f64, f64, f64)> + '_ {
        let filled = |(_, w): &(i32, &f64)| **w > 0.0;
        (self.lo..).zip(&self.buckets).filter(filled).map(|(k, w)| {
            let at = |k| self.out_anchor_units(edge(k)).min(f64::MAX);
            (at(k), at(k + 1), *w)
        })
    }

    /// The edges of the bucket at `i`.
    fn edges(&self, i: usize) -> (f64, f64) {
        let k = self.lo + i as i32;
        let at = |k| self.out_anchor_units(edge(k)).min(f64::MAX);
        (at(k), at(k + 1))
    }

    /// The bucket the magnitude `far` is in, the first or last where it is
    /// under or past them all, and the weight of the magnitudes under it.
    /// `None` at 0. Of the buckets either side the shorter run is summed.
    fn place(&self, far: f64) -> Option<(usize, f64)> {
        let mag = self.in_anchor_units(far);
        let n = self.buckets.len();
        if mag < f64::MIN_POSITIVE {
            return None;
        }
        let i = i64::from(index32(mag)) - i64::from(self.lo);
        if i < 0 || n == 0 {
            return Some((0, 0.0));
        }
        let i = i as usize;
        if i >= n {
            return Some((n, self.total));
        }
        let before = if 2 * i <= n {
            #[cfg(test)]
            {
                switches::SUMMED.with(|c| c.set(c.get() + i));
            }
            sum(&self.buckets[..i])
        } else {
            #[cfg(test)]
            {
                switches::SUMMED.with(|c| c.set(c.get() + (n - i)));
            }
            self.total - sum(&self.buckets[i..])
        };
        let (lo, hi) = self.edges(i);
        Some((i, before + self.buckets[i] * part_under(lo, hi, far)))
    }

    /// What of the bucket at `i` is under the magnitude `far` in it, a share.
    fn part(&self, i: usize, far: f64) -> f64 {
        #[cfg(test)]
        {
            switches::SHARED.with(|c| c.set(c.get() + 1));
        }
        let (lo, hi) = self.edges(i);
        part_under(lo, hi, far)
    }

    /// `window` over the buckets from the magnitude `far`, in the one at `i`,
    /// away from 0. Whether it goes on.
    fn outward<const BACK: bool>(&self, window: &mut Window<BACK>, i: usize, far: f64) -> bool {
        let ends = |j| {
            let (lo, hi) = self.edges(j);
            ((lo - far).max(0.0), hi - far)
        };
        let part = |window: &mut Window<BACK>| {
            self.buckets.get(i).is_none_or(|&w| {
                let share = if w > 0.0 {
                    1.0 - self.part(i, far)
                } else {
                    1.0
                };
                window.take(w * share, || ends(i))
            })
        };
        let rest = self.buckets.get(i + 1..).unwrap_or_default();
        let ends = |j| ends(i + 1 + j);
        if BACK {
            window.each::<true>(rest, ends) && part(window)
        } else {
            part(window) && window.each::<false>(rest, ends)
        }
    }

    /// The same toward 0.
    fn inward<const BACK: bool>(&self, window: &mut Window<BACK>, i: usize, far: f64) -> bool {
        let ends = |j| {
            let (lo, hi) = self.edges(j);
            ((far - hi).max(0.0), far - lo)
        };
        let part = |window: &mut Window<BACK>| {
            self.buckets.get(i).is_none_or(|&w| {
                let share = if w > 0.0 { self.part(i, far) } else { 1.0 };
                window.take(w * share, || ends(i))
            })
        };
        let rest = &self.buckets[..i.min(self.buckets.len())];
        if BACK {
            window.each::<false>(rest, ends) && part(window)
        } else {
            part(window) && window.each::<true>(rest, ends)
        }
    }

    /// The same over all of them, `far` past 0 on the other side.
    fn across<const BACK: bool>(&self, window: &mut Window<BACK>, far: f64) -> bool {
        let ends = |j| {
            let (lo, hi) = self.edges(j);
            (far + lo, far + hi)
        };
        if BACK {
            window.each::<true>(&self.buckets, ends)
        } else {
            window.each::<false>(&self.buckets, ends)
        }
    }

    /// The weight `w` spread evenly over the magnitudes `[from, to]`. What
    /// lies more than a band's octaves under `to` goes to the bucket there: no
    /// half holds a bucket that far under another. Returns the weight of
    /// magnitudes too small to be anything but 0.
    fn spread(&mut self, from: f64, to: f64, w: f64) -> f64 {
        let (x0, x1) = (self.in_anchor_units(from), self.in_anchor_units(to));
        if x1 < f64::MIN_POSITIVE {
            return w;
        }
        let under = 0.5f64.powi(2 * IQR_BAND_OCTAVES as i32);
        let least = (x1 * under).max(f64::MIN_POSITIVE);
        let (first, last) = (index32(x0.max(least)), index32(x1));
        self.reach(first, last);
        if first == last {
            self.buckets[(first - self.lo) as usize] += w;
            return 0.0;
        }
        let mut a = x0;
        for k in first..=last {
            let b = edge(k + 1).min(x1);
            self.buckets[(k - self.lo) as usize] += w * ((b - a) / (x1 - x0));
            a = b;
        }
        0.0
    }

    /// The weight that [`Side32::add_scaled`] is to hold in a last bucket it is
    /// past, as it puts `s` in the bucket `k`, goes to `past`.
    #[cold]
    fn lets_go(&self, k: i32, s: f64, past: &mut Past, sign: f64) {
        if !self.buckets.is_empty() {
            let (_, hi) = self.kept(self.lo.min(k), self.end().max(k), IQR_BAND_OCTAVES);
            self.held_at(hi, if k > hi { s } else { 0.0 }, past, sign);
        }
    }

    /// `past` where the buckets over `hi` are to be put in it, and the weight
    /// `new` of a value past it.
    fn held_at(&self, hi: i32, new: f64, past: &mut Past, sign: f64) {
        if new <= 0.0 && self.end() <= hi {
            return;
        }
        let from = |k: i32| (k - self.lo).clamp(0, self.buckets.len() as i32) as usize;
        let at = sign * self.edges((hi - self.lo) as usize).0;
        let at = if past.w > 0.0 && sign * past.at < sign * at {
            past.at
        } else {
            at
        };
        // What was put there before may be moved again, and is there once.
        let moved = sum(&self.buckets[from(hi + 1)..]);
        let least = self.in_anchor_units((sign * at).max(0.0));
        let k = if least < f64::MIN_POSITIVE {
            self.lo
        } else {
            index32(least)
        };
        *past = Past {
            at,
            w: (past.w + moved).min(sum(&self.buckets[from(k)..])) + new,
        };
    }

    /// Room for the bucket `k`: where there is none, for half as many again as
    /// are held, and no more than a half can hold. The nearest value to the
    /// origin so far may lie octaves under the last, at any row.
    #[inline]
    fn room_for(&mut self, k: i32) {
        let len = self.buckets.len();
        let to = (i64::from(k.max(self.end())) - i64::from(k.min(self.lo))) as usize + 1;
        if len > 0 && to > self.buckets.capacity() {
            let most = one_side_buckets(IQR_BAND_OCTAVES);
            let to = to.max(len + len / 2).min(most);
            self.buckets.reserve_exact(to.saturating_sub(len));
        }
    }

    /// Buckets from `first` to `last` at least.
    fn reach(&mut self, first: i32, last: i32) {
        if self.buckets.is_empty() {
            self.lo = first;
        }
        if first < self.lo {
            let more = (self.lo - first) as usize;
            self.buckets.splice(0..0, std::iter::repeat_n(0.0, more));
            self.lo = first;
        }
        let len = (last - self.lo + 1).max(0) as usize;
        if len > self.buckets.len() {
            self.buckets.resize(len, 0.0);
        }
    }
}

impl LevelSketch {
    /// Two buckets' width, of a value's magnitude: `2^(2/32) − 1`.
    pub(crate) const TWO_BUCKETS: f64 = 0.044_273_782_427_413_755;

    /// No value held, each half bucketing its magnitudes in units of its own
    /// anchor: 1 where the caller has no typical magnitude to give.
    pub(crate) fn new(neg_anchor: f64, pos_anchor: f64) -> Self {
        let side = |a: f64| {
            let mut s = Side32::new(true);
            s.anchor_at(a);
            s
        };
        Self {
            neg: side(neg_anchor),
            pos: side(pos_anchor),
            zero: 0.0,
            scale: 1.0,
            under: Past::default(),
            over: Past::default(),
        }
    }

    /// The halves first, so that the mirrored values give the same bits.
    fn total(&self) -> f64 {
        (self.neg.total + self.pos.total) + self.zero
    }

    /// Room for the values `r`, so that putting them in makes none.
    pub(crate) fn reserve_for(&mut self, r: &[f64]) {
        for (side, sign) in [(&mut self.neg, -1.0), (&mut self.pos, 1.0)] {
            let mags = r.iter().map(|r| side.in_anchor_units(sign * r));
            let (lo, hi) = mags
                .filter(|m| *m >= f64::MIN_POSITIVE)
                .map(index32)
                .fold((i32::MAX, i32::MIN), |(lo, hi), k| (lo.min(k), hi.max(k)));
            if lo <= hi {
                let len = (hi - lo) as usize + 1;
                let most = one_side_buckets(IQR_BAND_OCTAVES);
                side.buckets.reserve_exact(len.min(most));
            }
        }
    }

    /// The weight held, decayed to now.
    pub(crate) fn weight(&self) -> f64 {
        self.total() * self.scale
    }

    pub(crate) fn age(&mut self, lam: f64) {
        self.scale *= lam;
        if self.scale < RENORM {
            self.rescale();
        }
    }

    /// The buckets at their weights to now, those of a share under [`PRUNE`]
    /// let go.
    fn rescale(&mut self) {
        let s = self.scale;
        self.zero *= s;
        self.neg.buckets.iter_mut().for_each(|b| *b *= s);
        self.pos.buckets.iter_mut().for_each(|b| *b *= s);
        self.under.w *= s;
        self.over.w *= s;
        self.scale = 1.0;
        let total = (sum(&self.neg.buckets) + sum(&self.pos.buckets)) + self.zero;
        let floor = PRUNE * total;
        self.neg.prune_and_rebuild(floor);
        self.pos.prune_and_rebuild(floor);
        if self.zero <= floor {
            self.zero = 0.0;
        }
    }

    /// A finite value `v` at a finite weight `w` above 0; any other is not
    /// held.
    pub(crate) fn add(&mut self, v: f64, w: f64) {
        if !(v.is_finite() && w > 0.0 && w.is_finite()) {
            return;
        }
        let q = w / self.scale;
        if q.is_finite() {
            self.put(v, q);
        } else {
            self.rescale();
            self.put(v, w);
        }
    }

    /// `v` at the stored weight `s`.
    fn put(&mut self, v: f64, s: f64) {
        let (side, past, sign) = if v < 0.0 {
            (&mut self.neg, &mut self.under, -1.0)
        } else {
            (&mut self.pos, &mut self.over, 1.0)
        };
        let mag = side.in_anchor_units(v.abs());
        if mag < f64::MIN_POSITIVE {
            self.zero += s;
        } else {
            let k = index32(mag);
            if k < side.lo || k > side.end() {
                side.lets_go(k, s, past, sign);
            }
            side.room_for(k);
            side.add_scaled(mag, s, IQR_BAND_OCTAVES);
        }
    }

    /// Every value moved by `by`. A bucket says no more of its values than
    /// that they lie between its edges, so its weight is spread evenly over
    /// them, moved, and shared among the buckets it then covers by the length
    /// in each. (Put at one value, the buckets a fit's jump filled, each 1/32
    /// of the jump wide, would stay points that far apart where the residuals
    /// are now read closely, for as long as their rows are remembered.)
    ///
    /// The half that `by` points to goes first, so the mirrored values moved
    /// the other way are put in the same order.
    pub(crate) fn shift(&mut self, by: f64) {
        crate::scratch::lend(&SPARE, |spare| {
            let to = self.moved_into(by, std::mem::take(spare));
            for (own, to) in [(&mut self.neg, &to.neg), (&mut self.pos, &to.pos)] {
                let mut kept = std::mem::take(&mut own.buckets);
                kept.clone_from(&to.buckets);
                *own = Side32 {
                    buckets: kept,
                    ..*to
                };
            }
            (self.zero, self.scale) = (to.zero, to.scale);
            (self.under, self.over) = (to.under, to.over);
            *spare = [to.neg.buckets, to.pos.buckets];
        });
    }

    fn moved_into(&self, by: f64, [neg, pos]: [Vec<f64>; 2]) -> Self {
        let anchor = |s: &Side32| s.anchor.unwrap_or(1.0);
        let mut to = Self::new(anchor(&self.neg), anchor(&self.pos));
        for (side, mut kept) in [(&mut to.neg, neg), (&mut to.pos, pos)] {
            kept.clear();
            side.buckets = kept;
        }
        to.scale = self.scale;
        for (to, own) in [(&mut to.under, self.under), (&mut to.over, self.over)] {
            if own.w > 0.0 {
                *to = Past {
                    at: own.at + by,
                    ..own
                };
            }
        }
        let neg = |to: &mut Self| {
            for (lo, hi, w) in self.neg.spans() {
                to.spread(by - hi, by - lo, w);
            }
        };
        let pos = |to: &mut Self| {
            for (lo, hi, w) in self.pos.spans() {
                to.spread(lo + by, hi + by, w);
            }
        };
        if by < 0.0 {
            neg(&mut to);
            to.spread(by, by, self.zero);
            pos(&mut to);
        } else {
            pos(&mut to);
            to.spread(by, by, self.zero);
            neg(&mut to);
        }
        let floor = PRUNE * ((sum(&to.neg.buckets) + sum(&to.pos.buckets)) + to.zero);
        for (side, past, sign) in [
            (&mut to.neg, &mut to.under, -1.0),
            (&mut to.pos, &mut to.over, 1.0),
        ] {
            side.prune_and_rebuild(floor);
            if !side.buckets.is_empty() {
                let (lo, hi) = side.kept(side.lo, side.end(), IQR_BAND_OCTAVES);
                side.held_at(hi, 0.0, past, sign);
                side.fold_to(lo, hi);
                side.prune_and_rebuild(0.0);
            }
        }
        to
    }

    /// The stored weight `w` spread evenly over `[a, b]`, or at `a` where they
    /// are one number, the halves' totals and tracked places left for the
    /// caller to build.
    fn spread(&mut self, a: f64, b: f64, w: f64) {
        if w <= 0.0 {
            return;
        }
        if a < 0.0 && b > 0.0 {
            self.zero += self.neg.spread(0.0, -a, w * (-a / (b - a)));
            self.zero += self.pos.spread(0.0, b, w * (b / (b - a)));
        } else if a < 0.0 {
            self.zero += self.neg.spread(-b, -a, w);
        } else {
            self.zero += self.pos.spread(a, b, w);
        }
    }

    /// `kept(d) (Q − c)`, `d = F(c) − τ`: `F(c)` the share of the weight
    /// under `c` and `Q` the mean of the weighted quantile over the ranks
    /// `[τ − h, τ + h]`, `h = min(per_row/2, τ, 1 − τ)`, one row of
    /// `1/per_row` wide. A bucket's weight lies evenly between its edges in
    /// both, and what is held as 0 is half under 0. 0 while nothing is held.
    ///
    /// `kept` must be 0 up to `|d| = h`, where the window may hold `c`:
    /// past it the window is then all on the side of `c` that
    /// `d` says, and is walked to from there or from that side's end, every
    /// length a distance from `c`. So the mirrored values at `1 − τ` give the
    /// negated bits.
    pub(crate) fn off(&self, c: f64, tau: f64, per_row: f64, kept: impl Fn(f64) -> f64) -> f64 {
        self.about(c).map_or(0.0, |at| at.off(tau, per_row, kept))
    }

    /// Where `c` is among the values: what every [`About::off`] of one point
    /// shares, and most of what one costs. `None` while nothing is held.
    pub(crate) fn about(&self, c: f64) -> Option<About<'_>> {
        let total = self.total();
        if !(total > 0.0 && total.is_finite() && c.is_finite()) {
            return None;
        }
        let place = |s: &Side32| s.place(c.abs());
        let at = if c < 0.0 {
            place(&self.neg)
        } else {
            place(&self.pos)
        };
        // Nearer 0 than a half's least bucket could be, `c` is 0.
        let c = if at.is_some() { c } else { 0.0 };
        let (own, other) = if c < 0.0 {
            (&self.neg, &self.pos)
        } else {
            (&self.pos, &self.neg)
        };
        // The weight on the side of `c` that 0 is on, and past `c`.
        let (inner, outer) = match at {
            None => (other.total + 0.5 * self.zero, own.total + 0.5 * self.zero),
            Some((_, near)) => ((other.total + self.zero) + near, own.total - near),
        };
        let (under, over) = if c < 0.0 {
            (outer, inner)
        } else {
            (inner, outer)
        };
        Some(About {
            own,
            other,
            at: at.map(|(i, _)| i),
            zero: self.zero,
            c,
            total,
            under,
            over,
        })
    }

    /// Whether the sketch can say that its `tau`-quantile is at `v`, as read:
    /// not where that is weight of values further out than the bands reached,
    /// and more of it than the share of the values under a quantile of
    /// `1/per_row` rows is uncertain by.
    pub(crate) fn places(&self, v: f64, tau: f64, per_row: f64) -> bool {
        let se = (tau * (1.0 - tau) * per_row).sqrt() * self.total();
        !((self.over.w > se && v >= self.over.at) || (self.under.w > se && v <= self.under.at))
    }

    /// What a sketch saved before it was kept may hold of values past its
    /// bands: the last bucket of a half that spans one.
    pub(crate) fn past_unknown(&mut self) {
        for (side, past, sign) in [
            (&self.neg, &mut self.under, -1.0),
            (&self.pos, &mut self.over, 1.0),
        ] {
            let n = side.buckets.len();
            if n >= one_side_buckets(IQR_BAND_OCTAVES) {
                *past = Past {
                    at: sign * side.edges(n - 1).0,
                    w: side.buckets[n - 1],
                };
            }
        }
    }

    /// Whether a restored sketch is one this build writes.
    pub(crate) fn has_shape(&self) -> bool {
        let side = |s: &Side32| {
            s.has_shape()
                && s.anchor.is_some()
                && s.buckets.len() <= one_side_buckets(IQR_BAND_OCTAVES)
        };
        side(&self.neg)
            && side(&self.pos)
            && self.under.has_shape()
            && self.over.has_shape()
            && self.zero.is_finite()
            && self.zero >= 0.0
            && self.scale > 0.0
            && self.scale <= 1.0
    }

    pub(crate) fn held_bytes(&self) -> u64 {
        (std::mem::size_of::<Self>()
            + (self.neg.buckets.len() + self.pos.buckets.len()) * std::mem::size_of::<f64>())
            as u64
    }
}

#[cfg(test)]
mod cost_tests;
#[cfg(test)]
mod past_tests;
#[cfg(test)]
mod store_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod walk_tests;
