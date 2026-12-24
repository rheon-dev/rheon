//! Signed exponentially weighted quantile sketch for centered MAD residual scale.
//!
//! Splits signed values into negative magnitudes (`neg`), zero (`zero`), and
//! positive magnitudes (`pos`), each sign half a bounded 32-bins/octave
//! DDSketch (`6`-octave band around that half's median, at most
//! `2 * 32 * 6 + 1 = 385` buckets per side). Tracks exact `O(1)` amortized
//! pointers for the signed median `m = Q_0.5(r)` and the centered MAD window
//! `[mad_lo, mad_hi]` (`Q_0.5(|r - m|)`), giving shift-invariant, 50%-breakdown
//! residual scale in `O(1)` amortized time with no `libm` calls in state.

use serde::{Deserialize, Serialize};

use super::{MAX_BAND_OCTAVES, PRUNE, RENORM};

#[cfg(test)]
mod cost_tests;

#[cfg(test)]
thread_local! {
    /// The MAD windows built over again on this thread
    /// ([`SignedEwQuantile::rebuild_mad`]).
    static MAD_REBUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Buckets per octave of [`SignedEwQuantile`]: 32 bins/octave (`alpha = tanh(1/64) ≈ 1.56%`).
const BINS32: f64 = 32.0;

/// Default band half-width in octaves on each sign half of [`SignedEwQuantile`]:
/// `2 * 32 * 6 + 1 = 385` buckets per side (`~6.3 KiB` worst-case combined).
pub const IQR_BAND_OCTAVES: u32 = 6;

/// Per-place representative over the octave's power of two for 32 bins/octave:
/// `lo * 2 / (1 + lo / hi)` with `lo = 1 + r / 32`, `hi = 1 + (r + 1) / 32`.
const REPRESENTATIVE32: [f64; 32] = {
    let mut t = [0.0; 32];
    let mut r = 0;
    while r < 32 {
        let lo = 1.0 + r as f64 / BINS32;
        let hi = 1.0 + (r + 1) as f64 / BINS32;
        t[r] = lo * (2.0 / (1.0 + lo / hi));
        r += 1;
    }
    t
};

/// Bucket index of a positive normal float at 32 bins/octave:
/// 11 exponent bits and top 5 mantissa bits read as one integer, less `32 * 1023`.
#[inline]
fn index32(v: f64) -> i32 {
    ((v.to_bits() >> 47) & 0xffff) as i32 - 32 * 1023
}

/// `2^y` interpolated as [`index32`] reads it.
fn value_at32(y: f64) -> f64 {
    let e = y.floor();
    let m = 1.0 + (y - e);
    let biased = e as i64 + 1023;
    if biased >= 2047 {
        return f64::INFINITY;
    }
    m * f64::from_bits((biased as u64) << 52)
}

/// Representative value of 32-bin bucket `k`.
#[inline]
fn representative32(k: i32) -> f64 {
    let e = k >> 5;
    if (-1022..=1023).contains(&e) {
        REPRESENTATIVE32[(k & 31) as usize] * f64::from_bits(((e + 1023) as u64) << 52)
    } else {
        let (y0, y1) = (f64::from(k) / BINS32, f64::from(k + 1) / BINS32);
        let lo = value_at32(y0);
        let hi = value_at32(y1);
        let r = if hi.is_finite() {
            lo / hi
        } else {
            value_at32(y0 - 1.0) / value_at32(y1 - 1.0)
        };
        lo * (2.0 / (1.0 + r))
    }
}

/// Maximum buckets held on one sign side for a band of `octaves`.
#[inline]
const fn one_side_buckets(octaves: u32) -> usize {
    2 * BINS32 as usize * octaves as usize + 1
}

/// Position of a tracked quartile pointer in the signed bucket order:
/// `Neg(high_mag) < ... < Neg(low_mag) < Zero < Pos(low_mag) < ... < Pos(high_mag)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum SignedPos {
    Neg(i32),
    Zero,
    Pos(i32),
}

impl SignedPos {
    /// Strict total order key matching real-line order.
    #[inline]
    fn rank(self) -> i64 {
        const SHIFT: i64 = 1i64 << 33;
        match self {
            Self::Neg(k) => -i64::from(k) - SHIFT,
            Self::Zero => 0,
            Self::Pos(k) => i64::from(k) + SHIFT,
        }
    }
}

/// One sign half (positive or negative magnitudes) of a [`SignedEwQuantile`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Side32 {
    buckets: Vec<f64>,
    lo: i32,
    total: f64,
    /// Median (`0.5`) bucket on this side, used solely as the fold anchor.
    at: Option<i32>,
    /// The weight below `at`, a running sum: rounding leaves it some ulps of
    /// `total` from the buckets' own sum, on either side of 0 where `at` is
    /// the lowest bucket and that sum is 0.
    below: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    anchor: Option<f64>,
}

impl Side32 {
    fn new(anchored: bool) -> Self {
        Self {
            buckets: Vec::new(),
            lo: 0,
            total: 0.0,
            at: None,
            below: 0.0,
            anchor: anchored.then_some(1.0),
        }
    }

    fn cleared(&self) -> Self {
        Self::new(self.anchor.is_some())
    }

    fn anchor_at(&mut self, a: f64) {
        if self.anchor.is_some()
            && self.buckets.is_empty()
            && a.is_finite()
            && a >= f64::MIN_POSITIVE
        {
            self.anchor = Some(a);
        }
    }

    #[inline]
    fn in_anchor_units(&self, v: f64) -> f64 {
        match self.anchor {
            Some(a) if a > 0.0 && v >= f64::MIN_POSITIVE => (v / a).min(f64::MAX),
            _ => v,
        }
    }

    #[inline]
    fn out_anchor_units(&self, q: f64) -> f64 {
        match self.anchor {
            Some(a) if a > 0.0 => q * a,
            _ => q,
        }
    }

    #[inline]
    fn end(&self) -> i32 {
        self.lo + self.buckets.len() as i32 - 1
    }

    fn has_shape(&self) -> bool {
        let lo = i64::from(self.lo);
        let end = lo + self.buckets.len() as i64;
        let indices = i64::from(index32(f64::MIN_POSITIVE))..=i64::from(index32(f64::MAX));
        let weight = |w: &f64| w.is_finite() && *w >= 0.0;
        let at_ok = match self.at {
            None => self.buckets.is_empty(),
            Some(k) => !self.buckets.is_empty() && (lo..end).contains(&i64::from(k)),
        };
        (self.buckets.is_empty() || (indices.contains(&lo) && indices.contains(&(end - 1))))
            && at_ok
            && self.buckets.iter().all(weight)
            && weight(&self.total)
            && self.below.is_finite()
            && self
                .anchor
                .is_none_or(|a| a.is_finite() && a >= f64::MIN_POSITIVE)
    }

    fn kept(&self, lo: i32, hi: i32, band: u32) -> (i32, i32) {
        let half = i64::from(band) * BINS32 as i64;
        let center = i64::from(self.at.unwrap_or(lo));
        let below = (center - i64::from(lo)).max(0);
        let above = (i64::from(hi) - center).max(0);
        let (below, above) = if below + above <= 2 * half {
            (below, above)
        } else if above <= half {
            (2 * half - above, above)
        } else if below <= half {
            (below, 2 * half - below)
        } else {
            (half, half)
        };
        let clamp = |k: i64| k.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        (clamp(center - below), clamp(center + above))
    }

    fn fold_to(&mut self, lo: i32, hi: i32) {
        if self.lo < lo {
            let cut = (lo - self.lo) as usize;
            let moved: f64 = self.buckets.drain(..cut).sum();
            self.buckets[0] += moved;
            self.lo = lo;
        }
        if hi < self.lo {
            let moved: f64 = self.buckets.drain(..).sum();
            self.buckets.push(moved);
            self.lo = hi;
        } else if self.end() > hi {
            let keep = (hi - self.lo + 1) as usize;
            let moved: f64 = self.buckets.drain(keep..).sum();
            self.buckets[keep - 1] += moved;
        }
    }

    fn settle(&mut self) {
        let Some(mut k) = self.at else {
            return;
        };
        let target = 0.5 * self.total;
        let end = self.lo + self.buckets.len() as i32;
        loop {
            let w = self.buckets[(k - self.lo) as usize];
            if self.below + w < target && k + 1 < end {
                self.below += w;
                k += 1;
                continue;
            }
            if self.below >= target && k > self.lo {
                k -= 1;
                self.below -= self.buckets[(k - self.lo) as usize];
                continue;
            }
            break;
        }
        self.at = Some(k);
    }

    fn prune_and_rebuild(&mut self, floor: f64) {
        match self.buckets.iter().position(|b| *b > floor) {
            None => {
                self.buckets.clear();
                self.lo = 0;
                self.total = 0.0;
                self.at = None;
                self.below = 0.0;
            }
            Some(first) => {
                let last = self
                    .buckets
                    .iter()
                    .rposition(|b| *b > floor)
                    .unwrap_or(first);
                self.buckets.truncate(last + 1);
                self.buckets.drain(..first);
                self.lo += first as i32;
                self.total = self.buckets.iter().sum();
                self.at = Some(self.lo);
                self.below = 0.0;
                self.settle();
            }
        }
    }

    /// Add positive normal magnitude `v` (in anchor units) with scaled weight `s`.
    /// Returns `(bucket_index, did_fold)`.
    fn add_scaled(&mut self, v: f64, s: f64, band: u32) -> (i32, bool) {
        let mut k = index32(v);
        let mut folded = false;
        if !self.buckets.is_empty()
            && (k < self.lo || k > self.end() || self.buckets.len() > one_side_buckets(band))
        {
            let (lo, hi) = self.kept(self.lo.min(k), self.end().max(k), band);
            if lo > self.lo || hi < self.end() {
                self.fold_to(lo, hi);
                folded = true;
            }
            k = k.clamp(lo, hi);
        }
        if self.buckets.is_empty() {
            self.lo = k;
            self.buckets.push(0.0);
        } else if k < self.lo {
            let grow = (self.lo - k) as usize;
            self.buckets.reserve_exact(grow);
            self.buckets.splice(0..0, std::iter::repeat_n(0.0, grow));
            self.lo = k;
        } else if k >= self.lo + self.buckets.len() as i32 {
            let len = (k - self.lo + 1) as usize;
            self.buckets.reserve_exact(len - self.buckets.len());
            self.buckets.resize(len, 0.0);
        }
        self.buckets[(k - self.lo) as usize] += s;
        self.total += s;
        match self.at {
            Some(at_k) => {
                if k < at_k {
                    self.below += s;
                }
                self.settle();
            }
            None => {
                self.at = Some(k);
                self.below = 0.0;
            }
        }
        (k, folded)
    }
}

/// Bounded signed exponentially weighted quantile sketch (`32` bins/octave,
/// `6`-octave band per sign half) for centered MAD residual scale
/// `Q_0.5(|r - Q_0.5(r)|) / Phi^-1(3/4)` (50% breakdown point).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignedEwQuantile {
    neg: Side32,
    pos: Side32,
    zero: f64,
    scale: f64,
    band: u32,
    /// Tracked position of the signed median `Q_0.5(r)`.
    at: SignedPos,
    /// Stored weights strictly below `at`.
    below: f64,
    /// Tracked lower endpoint of the centered MAD interval `[mad_lo, mad_hi]`.
    mad_lo: SignedPos,
    /// Tracked upper endpoint of the centered MAD interval `[mad_lo, mad_hi]`.
    mad_hi: SignedPos,
    /// Total stored weight inside `[mad_lo, mad_hi]`.
    mad_in: f64,
}

impl SignedEwQuantile {
    /// A bounded signed sketch with `octaves` octaves either side of each
    /// half's median, unanchored (`anchor = None`).
    pub fn bounded(octaves: u32) -> Result<Self, String> {
        if !(1..=MAX_BAND_OCTAVES).contains(&octaves) {
            return Err(format!(
                "SignedEwQuantile: a band must be from 1 to {MAX_BAND_OCTAVES} octaves, \
                 but it is {octaves}. Pass a band of 1 to {MAX_BAND_OCTAVES} octaves."
            ));
        }
        Ok(Self {
            neg: Side32::new(false),
            pos: Side32::new(false),
            zero: 0.0,
            scale: 1.0,
            band: octaves,
            at: SignedPos::Zero,
            below: 0.0,
            mad_lo: SignedPos::Zero,
            mad_hi: SignedPos::Zero,
            mad_in: 0.0,
        })
    }

    /// A bounded anchored signed sketch, initially on the grid fixed at `1.0`
    /// on both halves until [`Self::anchor_sides`] sets per-side anchors.
    pub fn anchored(octaves: u32) -> Result<Self, String> {
        let mut q = Self::bounded(octaves)?;
        q.neg.anchor = Some(1.0);
        q.pos.anchor = Some(1.0);
        Ok(q)
    }

    /// Whether this sketch is anchored.
    pub fn is_anchored(&self) -> bool {
        self.neg.anchor.is_some() && self.pos.anchor.is_some()
    }

    /// The per-side anchors `(neg, pos)`.
    pub fn anchors(&self) -> (Option<f64>, Option<f64>) {
        (self.neg.anchor, self.pos.anchor)
    }

    /// Band half-width in octaves on each sign half.
    pub fn band(&self) -> u32 {
        self.band
    }

    /// Whether no weight has been added to any bucket.
    pub fn is_empty(&self) -> bool {
        self.neg.buckets.is_empty() && self.pos.buckets.is_empty() && self.zero == 0.0
    }

    /// Anchor an empty anchored sketch at per-side scales `(neg_anchor, pos_anchor)`.
    pub(crate) fn anchor_sides(&mut self, neg_anchor: f64, pos_anchor: f64) {
        if self.is_empty() {
            self.neg.anchor_at(neg_anchor);
            self.pos.anchor_at(pos_anchor);
        }
    }

    /// An empty sketch with the same band and anchoring mode.
    pub(crate) fn cleared(&self) -> Self {
        Self {
            neg: self.neg.cleared(),
            pos: self.pos.cleared(),
            zero: 0.0,
            scale: 1.0,
            band: self.band,
            at: SignedPos::Zero,
            below: 0.0,
            mad_lo: SignedPos::Zero,
            mad_hi: SignedPos::Zero,
            mad_in: 0.0,
        }
    }

    /// Validate all structural invariants of a restored sketch.
    pub fn has_shape(&self) -> bool {
        if !(1..=MAX_BAND_OCTAVES).contains(&self.band)
            || !(self.scale > 0.0 && self.scale <= 1.0)
            || !(self.zero.is_finite() && self.zero >= 0.0)
            || !self.neg.has_shape()
            || !self.pos.has_shape()
            || self.neg.anchor.is_some() != self.pos.anchor.is_some()
        {
            return false;
        }
        let neg_lo = i64::from(self.neg.lo);
        let neg_end = neg_lo + self.neg.buckets.len() as i64;
        let pos_lo = i64::from(self.pos.lo);
        let pos_end = pos_lo + self.pos.buckets.len() as i64;
        let pos_ok = |p: SignedPos| match p {
            SignedPos::Zero => true,
            SignedPos::Neg(k) => (neg_lo..neg_end).contains(&i64::from(k)),
            SignedPos::Pos(k) => (pos_lo..pos_end).contains(&i64::from(k)),
        };
        pos_ok(self.at)
            && pos_ok(self.mad_lo)
            && pos_ok(self.mad_hi)
            && self.mad_lo.rank() <= self.at.rank()
            && self.at.rank() <= self.mad_hi.rank()
            && self.below.is_finite()
            && self.mad_in.is_finite()
            && self.mad_in >= 0.0
    }

    #[inline]
    fn total(&self) -> f64 {
        self.neg.total + self.zero + self.pos.total
    }

    #[inline]
    fn weight_at(&self, pos: SignedPos) -> f64 {
        match pos {
            SignedPos::Neg(k) => self.neg.buckets[(k - self.neg.lo) as usize],
            SignedPos::Zero => self.zero,
            SignedPos::Pos(k) => self.pos.buckets[(k - self.pos.lo) as usize],
        }
    }

    #[inline]
    fn value_at(&self, pos: SignedPos) -> f64 {
        match pos {
            SignedPos::Neg(k) => -self.neg.out_anchor_units(representative32(k)),
            SignedPos::Zero => 0.0,
            SignedPos::Pos(k) => self.pos.out_anchor_units(representative32(k)),
        }
    }

    #[inline]
    fn next(&self, pos: SignedPos) -> Option<SignedPos> {
        match pos {
            SignedPos::Neg(k) if k > self.neg.lo => Some(SignedPos::Neg(k - 1)),
            SignedPos::Neg(_) => Some(SignedPos::Zero),
            SignedPos::Zero if !self.pos.buckets.is_empty() => Some(SignedPos::Pos(self.pos.lo)),
            SignedPos::Zero => None,
            SignedPos::Pos(k) if k + 1 < self.pos.lo + self.pos.buckets.len() as i32 => {
                Some(SignedPos::Pos(k + 1))
            }
            SignedPos::Pos(_) => None,
        }
    }

    #[inline]
    fn prev(&self, pos: SignedPos) -> Option<SignedPos> {
        match pos {
            SignedPos::Neg(k) if k + 1 < self.neg.lo + self.neg.buckets.len() as i32 => {
                Some(SignedPos::Neg(k + 1))
            }
            SignedPos::Neg(_) => None,
            SignedPos::Zero if !self.neg.buckets.is_empty() => Some(SignedPos::Neg(self.neg.lo)),
            SignedPos::Zero => None,
            SignedPos::Pos(k) if k > self.pos.lo => Some(SignedPos::Pos(k - 1)),
            SignedPos::Pos(_) => Some(SignedPos::Zero),
        }
    }

    #[inline]
    fn next_nz(&self, mut pos: SignedPos) -> Option<SignedPos> {
        while let Some(n) = self.next(pos) {
            if self.weight_at(n) > 0.0 {
                return Some(n);
            }
            pos = n;
        }
        None
    }

    #[inline]
    fn prev_nz(&self, mut pos: SignedPos) -> Option<SignedPos> {
        while let Some(p) = self.prev(pos) {
            if self.weight_at(p) > 0.0 {
                return Some(p);
            }
            pos = p;
        }
        None
    }

    fn settle_median(&mut self, total: f64) {
        let target = 0.5 * total;
        loop {
            let at = self.at;
            let w = self.weight_at(at);
            if self.below + w < target {
                if let Some(n) = self.next(at) {
                    self.below += w;
                    self.at = n;
                    continue;
                }
            } else if self.below >= target
                && let Some(p) = self.prev(at)
            {
                self.at = p;
                self.below -= self.weight_at(p);
                continue;
            }
            break;
        }
    }

    fn expand_mad(&mut self, total: f64) {
        let half = 0.5 * total;
        let m = self.value_at(self.at);
        while self.mad_in < half {
            match (self.prev_nz(self.mad_lo), self.next_nz(self.mad_hi)) {
                (Some(p), Some(n)) => {
                    let dp = (m - self.value_at(p)).abs();
                    let dn = (self.value_at(n) - m).abs();
                    if dp <= dn {
                        self.mad_lo = p;
                        self.mad_in += self.weight_at(p);
                    } else {
                        self.mad_hi = n;
                        self.mad_in += self.weight_at(n);
                    }
                }
                (Some(p), None) => {
                    self.mad_lo = p;
                    self.mad_in += self.weight_at(p);
                }
                (None, Some(n)) => {
                    self.mad_hi = n;
                    self.mad_in += self.weight_at(n);
                }
                (None, None) => break,
            }
        }
    }

    fn shrink_mad(&mut self, total: f64) {
        let half = 0.5 * total;
        let m = self.value_at(self.at);
        loop {
            let can_lo = self.mad_lo != self.at;
            let can_hi = self.mad_hi != self.at;
            if !can_lo && !can_hi {
                break;
            }
            let drop_hi = match (can_lo, can_hi) {
                (true, true) => {
                    let dl = (m - self.value_at(self.mad_lo)).abs();
                    let dh = (self.value_at(self.mad_hi) - m).abs();
                    dh >= dl
                }
                (false, true) => true,
                (true, false) => false,
                (false, false) => unreachable!(),
            };
            if drop_hi {
                let w = self.weight_at(self.mad_hi);
                if self.mad_in - w >= half {
                    self.mad_in -= w;
                    self.mad_hi = self.prev_nz(self.mad_hi).unwrap_or(self.at);
                    continue;
                }
            } else {
                let w = self.weight_at(self.mad_lo);
                if self.mad_in - w >= half {
                    self.mad_in -= w;
                    self.mad_lo = self.next_nz(self.mad_lo).unwrap_or(self.at);
                    continue;
                }
            }
            break;
        }
    }

    /// Move the tracked window to a median that moved from the one it was
    /// built about, `O(buckets the median crossed)` rather than the whole
    /// window again: a residual's median sits near 0, where a bucket holds
    /// little weight, so it moves on most rows, and by a small part of the
    /// window's width.
    ///
    /// The window is the nearest buckets to the median that reach half the
    /// weight, the lower of two equally near first. Taking in every bucket
    /// nearer the new median than the window's farther end leaves the
    /// nearest buckets again; [`Self::shrink_mad`] and [`Self::expand_mad`]
    /// then bring them to half, dropping and adding in that same order.
    fn recentre_mad(&mut self, total: f64) {
        let at = self.at.rank();
        if at < self.mad_lo.rank() || at > self.mad_hi.rank() {
            self.rebuild_mad(total);
            return;
        }
        let m = self.value_at(self.at);
        let near = |q: &Self, p: Option<SignedPos>| p.map(|p| (p, (m - q.value_at(p)).abs()));
        let mut d_lo = (m - self.value_at(self.mad_lo)).abs();
        let mut d_hi = (self.value_at(self.mad_hi) - m).abs();
        let mut below = near(self, self.prev_nz(self.mad_lo));
        let mut above = near(self, self.next_nz(self.mad_hi));
        loop {
            if let Some((p, d)) = below
                && d <= d_hi
            {
                self.mad_lo = p;
                self.mad_in += self.weight_at(p);
                d_lo = d;
                below = near(self, self.prev_nz(p));
            } else if let Some((n, d)) = above
                && d < d_lo
            {
                self.mad_hi = n;
                self.mad_in += self.weight_at(n);
                d_hi = d;
                above = near(self, self.next_nz(n));
            } else {
                break;
            }
        }
        self.shrink_mad(total);
        self.expand_mad(total);
    }

    fn rebuild_mad(&mut self, total: f64) {
        #[cfg(test)]
        MAD_REBUILDS.with(|c| c.set(c.get() + 1));
        self.mad_lo = self.at;
        self.mad_hi = self.at;
        self.mad_in = self.weight_at(self.at);
        if total > 0.0 && total.is_finite() {
            self.expand_mad(total);
        }
    }

    fn rebuild_tracked(&mut self) {
        let total = self.total();
        let start = if !self.neg.buckets.is_empty() {
            SignedPos::Neg(self.neg.end())
        } else {
            SignedPos::Zero
        };
        self.at = start;
        self.below = 0.0;
        if total > 0.0 && total.is_finite() {
            self.settle_median(total);
        }
        self.rebuild_mad(total);
    }

    /// Decay all buckets by `lam` in `O(1)`, rescaling when `scale < RENORM`.
    pub fn age(&mut self, lam: f64) {
        self.scale *= lam;
        if self.scale < RENORM {
            self.rescale();
        }
    }

    fn rescale(&mut self) {
        let s = self.scale;
        self.zero *= s;
        self.neg.buckets.iter_mut().for_each(|b| *b *= s);
        self.pos.buckets.iter_mut().for_each(|b| *b *= s);
        self.scale = 1.0;
        let total =
            self.zero + self.neg.buckets.iter().sum::<f64>() + self.pos.buckets.iter().sum::<f64>();
        let floor = PRUNE * total;
        self.neg.prune_and_rebuild(floor);
        self.pos.prune_and_rebuild(floor);
        if self.zero <= floor {
            self.zero = 0.0;
        }
        self.rebuild_tracked();
    }

    /// Add one signed finite value `r` at finite positive weight `w`.
    pub fn add(&mut self, r: f64, w: f64) {
        if !(r.is_finite() && w > 0.0 && w.is_finite()) {
            return;
        }
        let s = {
            let q = w / self.scale;
            if q.is_finite() {
                q
            } else {
                self.rescale();
                w
            }
        };
        let was_empty = self.total() == 0.0;
        let (inserted, folded) = if r > 0.0 {
            let v = self.pos.in_anchor_units(r);
            if v < f64::MIN_POSITIVE {
                self.zero += s;
                (SignedPos::Zero, false)
            } else {
                let (k, f) = self.pos.add_scaled(v, s, self.band);
                (SignedPos::Pos(k), f)
            }
        } else if r < 0.0 {
            let v = self.neg.in_anchor_units(-r);
            if v < f64::MIN_POSITIVE {
                self.zero += s;
                (SignedPos::Zero, false)
            } else {
                let (k, f) = self.neg.add_scaled(v, s, self.band);
                (SignedPos::Neg(k), f)
            }
        } else {
            self.zero += s;
            (SignedPos::Zero, false)
        };
        if folded || was_empty {
            self.rebuild_tracked();
        } else {
            let total = self.total();
            let prev_at = self.at;
            let ins_rank = inserted.rank();
            if ins_rank < self.at.rank() {
                self.below += s;
            }
            self.settle_median(total);
            let inside = ins_rank >= self.mad_lo.rank() && ins_rank <= self.mad_hi.rank();
            if inside {
                self.mad_in += s;
            }
            if self.at != prev_at {
                self.recentre_mad(total);
            } else if inside {
                self.shrink_mad(total);
            } else {
                let m = self.value_at(self.at);
                let d_ins = (self.value_at(inserted) - m).abs();
                let d_lo = (m - self.value_at(self.mad_lo)).abs();
                let d_hi = (self.value_at(self.mad_hi) - m).abs();
                let d_max = d_lo.max(d_hi);
                let lower = ins_rank < self.mad_lo.rank();
                if d_ins < d_max || (d_ins == d_max && lower) {
                    if lower {
                        self.mad_lo = inserted;
                    } else {
                        self.mad_hi = inserted;
                    }
                    self.mad_in += s;
                    self.shrink_mad(total);
                } else {
                    self.expand_mad(total);
                }
            }
            if !self.mad_in.is_finite() || self.mad_in < 0.0 || self.mad_in > total * (1.0 + 1e-12)
            {
                self.rebuild_mad(total);
            }
        }
    }

    /// The weight held, decayed to now.
    pub(crate) fn weight(&self) -> f64 {
        self.total() * self.scale
    }

    /// Whether [`Self::centered_mad_scale`] has a scale to give, without
    /// forming it: the buckets nearest the median that hold half the weight
    /// are more than one.
    #[inline]
    pub(crate) fn has_scale(&self) -> bool {
        let total = self.total();
        total > 0.0 && total.is_finite() && self.mad_lo != self.mad_hi
    }

    /// The weighted `p`-quantile with each bucket at the midpoint of its own
    /// weight, linear between two and the end bucket's value past either end
    /// ([`super::between_midpoints`]), or `None` while empty. The walk starts
    /// at the tracked median for a `p` of the middle half and at the nearer
    /// end otherwise, so it costs the buckets from there to the quantile.
    pub(crate) fn midpoint_quantile(&self, p: f64) -> Option<f64> {
        let total = self.total();
        if !(total > 0.0 && total.is_finite()) {
            return None;
        }
        if (0.25..=0.75).contains(&p) {
            return self.walk_from_median(p * total);
        }
        let neg = self.neg.buckets.iter().enumerate().rev();
        let pos = self.pos.buckets.iter().enumerate();
        let rows = neg
            .map(|(i, &w)| (SignedPos::Neg(self.neg.lo + i as i32), w))
            .chain(std::iter::once((SignedPos::Zero, self.zero)))
            .chain(pos.map(|(i, &w)| (SignedPos::Pos(self.pos.lo + i as i32), w)));
        if p < 0.5 {
            self.walk_midpoints(rows, p * total)
        } else {
            self.walk_midpoints(rows.rev(), (1.0 - p) * total)
        }
    }

    /// [`Self::midpoint_quantile`]'s walk out from the tracked median, the
    /// way `target` lies. The weight under the median is a running sum, off
    /// the buckets' own by a rounding, which moves the read by one.
    fn walk_from_median(&self, target: f64) -> Option<f64> {
        let w = self.weight_at(self.at);
        let mut from = (self.at, self.below + 0.5 * w);
        let up = from.1 < target;
        // The weight under the bucket walked to next, or under and in it.
        let mut cum = if up { self.below + w } else { self.below };
        loop {
            let to = if up {
                self.next_nz(from.0)
            } else {
                self.prev_nz(from.0)
            };
            let Some(to) = to else {
                return Some(self.value_at(from.0));
            };
            let w = self.weight_at(to);
            let mid = if up { cum + 0.5 * w } else { cum - 0.5 * w };
            if (mid >= target) == up {
                let (a, b) = ((self.value_at(from.0), from.1), (self.value_at(to), mid));
                let (under, over) = if up { (a, b) } else { (b, a) };
                return super::between_midpoints(Some(under), Some(over), target);
            }
            cum += if up { w } else { -w };
            from = (to, mid);
        }
    }

    /// [`Self::midpoint_quantile`]'s walk: the buckets in the order given, up
    /// to the first whose midpoint reaches `target`.
    fn walk_midpoints(
        &self,
        rows: impl Iterator<Item = (SignedPos, f64)>,
        target: f64,
    ) -> Option<f64> {
        let (mut under, mut cum) = (None, 0.0);
        for (at, w) in rows {
            if w > 0.0 {
                let mid = cum + 0.5 * w;
                if mid >= target {
                    let under = under.map(|(at, mid)| (self.value_at(at), mid));
                    return super::between_midpoints(under, Some((self.value_at(at), mid)), target);
                }
                under = Some((at, mid));
                cum += w;
            }
        }
        under.map(|(at, _)| self.value_at(at))
    }

    /// The tracked signed median `Q_0.5(r)`, or `None` while empty.
    pub fn median(&self) -> Option<f64> {
        let total = self.total();
        if !(total > 0.0 && total.is_finite()) {
            return None;
        }
        Some(self.value_at(self.at))
    }

    /// Centered MAD scale `Q_0.5(|r - Q_0.5(r)|) / Phi^-1(3/4)`, or `None`
    /// while empty or collapsed to zero spread.
    pub fn centered_mad_scale(&self) -> Option<f64> {
        let total = self.total();
        if !(total > 0.0 && total.is_finite()) {
            return None;
        }
        let m = self.value_at(self.at);
        let dl = (m - self.value_at(self.mad_lo)).abs();
        let dh = (self.value_at(self.mad_hi) - m).abs();
        let s = dl.max(dh) / crate::robust::NORMAL_Q3;
        (s > 0.0 && s.is_finite()).then_some(s)
    }

    /// Held bytes (struct size plus bucket lengths), for memory accounting.
    pub(crate) fn held_bytes(&self) -> u64 {
        (std::mem::size_of::<Self>()
            + (self.neg.buckets.len() + self.pos.buckets.len()) * std::mem::size_of::<f64>())
            as u64
    }

    /// Reset to empty with the same band and anchoring mode.
    pub fn reset(&mut self) {
        *self = self.cleared();
    }

    #[cfg(test)]
    pub(crate) fn side_bucket_counts(&self) -> (usize, usize) {
        (self.neg.buckets.len(), self.pos.buckets.len())
    }

    #[cfg(test)]
    pub(crate) fn allocated_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + (self.neg.buckets.capacity() + self.pos.buckets.capacity())
                * std::mem::size_of::<f64>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn walk_quantile(q: &SignedEwQuantile, p: f64) -> Option<f64> {
        let total = q.total();
        if !(total > 0.0 && total.is_finite()) {
            return None;
        }
        let target = p * total;
        let mut cum = 0.0;
        for off in (0..q.neg.buckets.len()).rev() {
            cum += q.neg.buckets[off];
            if cum >= target {
                return Some(q.value_at(SignedPos::Neg(q.neg.lo + off as i32)));
            }
        }
        cum += q.zero;
        if cum >= target {
            return Some(0.0);
        }
        for (off, &w) in q.pos.buckets.iter().enumerate() {
            cum += w;
            if cum >= target {
                return Some(q.value_at(SignedPos::Pos(q.pos.lo + off as i32)));
            }
        }
        if !q.pos.buckets.is_empty() {
            Some(q.value_at(SignedPos::Pos(q.pos.end())))
        } else {
            Some(0.0)
        }
    }

    #[test]
    fn signed_sketch_bounded_size_is_under_6400_bytes() {
        let mut q = SignedEwQuantile::anchored(IQR_BAND_OCTAVES).unwrap();
        let mut s: u64 = 0x1234_5678_9abc_def0;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        for i in 0..5000 {
            let sign = if rnd() < 0.9 { -1.0 } else { 1.0 };
            let mag = if i % 200 == 0 {
                1e6 * (rnd() + 0.1)
            } else if i % 200 == 1 {
                1e-6 * (rnd() + 0.1)
            } else {
                0.01 + 10.0 * rnd()
            };
            q.age(0.999);
            q.add(sign * mag, 0.5 + 2.0 * rnd());
            assert!(q.has_shape());
            let (n_neg, n_pos) = q.side_bucket_counts();
            assert!(n_neg <= one_side_buckets(IQR_BAND_OCTAVES));
            assert!(n_pos <= one_side_buckets(IQR_BAND_OCTAVES));
        }
        assert!(
            q.allocated_bytes() <= 6_400,
            "allocated {} B",
            q.allocated_bytes()
        );
        assert!(q.held_bytes() <= 6_400, "held {} B", q.held_bytes());
    }

    fn walk_centered_mad_scale(q: &SignedEwQuantile) -> Option<f64> {
        let total = q.total();
        if !(total > 0.0 && total.is_finite()) {
            return None;
        }
        let m = walk_quantile(q, 0.5)?;
        let mut items: Vec<(f64, f64)> = Vec::new();
        for (off, &w) in q.neg.buckets.iter().enumerate() {
            if w > 0.0 {
                let v = q.value_at(SignedPos::Neg(q.neg.lo + off as i32));
                items.push(((v - m).abs(), w));
            }
        }
        if q.zero > 0.0 {
            items.push((m.abs(), q.zero));
        }
        for (off, &w) in q.pos.buckets.iter().enumerate() {
            if w > 0.0 {
                let v = q.value_at(SignedPos::Pos(q.pos.lo + off as i32));
                items.push(((v - m).abs(), w));
            }
        }
        items.sort_by(|a, b| a.0.total_cmp(&b.0));
        let half = 0.5 * total;
        let mut cum = 0.0;
        for (d, w) in items {
            cum += w;
            if cum >= half {
                let s = d / crate::robust::NORMAL_Q3;
                return (s > 0.0 && s.is_finite()).then_some(s);
            }
        }
        None
    }

    #[test]
    fn signed_sketch_tracked_mad_matches_walk_and_survives_30pct_onesided_outliers() {
        let mut q = SignedEwQuantile::anchored(IQR_BAND_OCTAVES).unwrap();
        let mut s: u64 = 0xdead_beef_cafe_babe;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut vals = Vec::new();
        for i in 0..2000 {
            let z: f64 = (0..12).map(|_| rnd()).sum::<f64>() - 6.0;
            let r = if i % 100 == 0 {
                0.0
            } else if i % 250 == 1 {
                500.0
            } else if i % 250 == 2 {
                -500.0
            } else {
                z - 1.8
            };
            q.add(r, 1.0);
            vals.push(r);
            if i >= 20 && i % 25 == 0 {
                let got_m = q.median().unwrap();
                let want_m = walk_quantile(&q, 0.5).unwrap();
                assert_eq!(got_m, want_m, "median mismatch at i={i}");
                let got_s = q.centered_mad_scale();
                let want_s = walk_centered_mad_scale(&q);
                assert_eq!(got_s, want_s, "centered MAD mismatch at i={i}");
            }
        }
        vals.sort_by(f64::total_cmp);
        let med = vals[vals.len() / 2];
        let mut dev: Vec<f64> = vals.iter().map(|v| (v - med).abs()).collect();
        dev.sort_by(f64::total_cmp);
        let exact_s = dev[dev.len() / 2] / crate::robust::NORMAL_Q3;
        let est_s = q.centered_mad_scale().unwrap();
        let rel = (est_s - exact_s).abs() / exact_s;
        assert!(rel < 0.03, "est={est_s} exact={exact_s} rel={rel}");

        // 30% one-sided +50 outliers (past IQR's 25% breakdown point): centered MAD stays O(1).
        let mut q_out = SignedEwQuantile::anchored(IQR_BAND_OCTAVES).unwrap();
        for i in 0..1000 {
            let z: f64 = (0..12).map(|_| rnd()).sum::<f64>() - 6.0;
            let r = if i % 10 < 3 { 50.0 } else { z - 1.5 };
            q_out.add(r, 1.0);
            if i >= 20 && i % 50 == 0 {
                assert_eq!(q_out.centered_mad_scale(), walk_centered_mad_scale(&q_out));
            }
        }
        let s_out = q_out.centered_mad_scale().unwrap();
        assert!(s_out < 3.0, "30% one-sided outliers broke scale: {s_out}");
    }

    /// The tracked median and window are the walk's on every row while the
    /// median moves: residuals about 0, where buckets are light and it moves
    /// on most rows, then about a centre that jumps from side to side, under
    /// a decay and unequal weights.
    #[test]
    fn a_median_that_moves_keeps_the_nearest_half() {
        for (seed, lam, jump) in [(7u64, 1.0, 0.0), (8, 0.998, 0.0), (9, 0.99, 3.0)] {
            let mut q = SignedEwQuantile::anchored(IQR_BAND_OCTAVES).unwrap();
            let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let mut rnd = || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 11) as f64 / (1u64 << 53) as f64
            };
            let mut moved = 0;
            for i in 0..3000 {
                let z: f64 = (0..12).map(|_| rnd()).sum::<f64>() - 6.0;
                let centre = if (i / 500) % 2 == 0 { -jump } else { jump };
                let w = if lam == 1.0 { 1.0 } else { 0.5 + rnd() };
                let was = q.at;
                q.age(lam);
                q.add(z + centre, w);
                moved += usize::from(q.at != was);
                assert_eq!(q.median(), walk_quantile(&q, 0.5), "seed {seed} row {i}");
                assert_eq!(
                    q.centered_mad_scale(),
                    walk_centered_mad_scale(&q),
                    "seed {seed} row {i}"
                );
                assert!(q.has_shape());
            }
            assert!(moved > 300, "seed {seed}: the median moved {moved} times");
        }
    }

    /// An ulp on every decay, another platform's `exp2`, moves the weights
    /// below the pointers by ulps of their totals and no read: the pointers,
    /// the median, the scale and each half's fold centre are the same on
    /// every row. Gaps of up to two half-lives make single rows heavy, so
    /// that a half's median comes to its lowest bucket, where the weight
    /// below is 0 and what is kept is the rounding alone.
    #[test]
    fn a_last_bit_of_the_decay_moves_no_read() {
        let mut s = 0x9e37_79b9_7f4a_7c15_u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut a = SignedEwQuantile::anchored(IQR_BAND_OCTAVES).unwrap();
        let mut b = a.clone();
        let (mut parted, mut under, mut worst) = (0, 0, 0.0_f64);
        for i in 0..60_000 {
            let lam = (-2.0 * rnd() * rnd()).exp2();
            let moved = match (rnd() * 3.0) as u8 {
                0 => lam.next_up(),
                1 => lam.next_down(),
                _ => lam,
            };
            let z = (0..12).map(|_| rnd()).sum::<f64>() - 6.0;
            let w = 1.0 + (3.0 * rnd()).floor();
            a.age(lam);
            b.age(moved.min(1.0));
            a.add(z, w);
            b.add(z, w);
            assert_eq!(
                (a.at, a.mad_lo, a.mad_hi, a.neg.at, a.pos.at),
                (b.at, b.mad_lo, b.mad_hi, b.neg.at, b.pos.at),
                "row {i}"
            );
            assert_eq!(a.median(), b.median(), "row {i}");
            assert_eq!(a.centered_mad_scale(), b.centered_mad_scale(), "row {i}");
            for (x, y) in [(&a.neg, &b.neg), (&a.pos, &b.pos)] {
                if x.at == Some(x.lo) {
                    let ulp = x.total.next_up() - x.total;
                    worst = worst.max(x.below.abs() / ulp).max(y.below.abs() / ulp);
                    under += usize::from(x.below < 0.0);
                    parted += usize::from(x.below != y.below);
                }
            }
        }
        assert!(parted > 100, "{parted} rows with another remainder");
        assert!(under > 100, "{under} rows with one below 0");
        assert!(worst <= 8.0, "{worst} ulps of the half's total");
    }

    #[test]
    fn signed_sketch_anchors_are_scale_equivariant_and_shift_invariant() {
        let vals = [-3.2, -2.5, -1.9, -1.1, -0.4, 0.0, 0.2, 0.8, 1.5];
        let mut base = SignedEwQuantile::anchored(IQR_BAND_OCTAVES).unwrap();
        base.anchor_sides(1.9, 0.8);
        let mut scaled = SignedEwQuantile::anchored(IQR_BAND_OCTAVES).unwrap();
        let c = 3.7;
        scaled.anchor_sides(1.9 * c, 0.8 * c);
        for &r in &vals {
            base.add(r, 1.0);
            scaled.add(r * c, 1.0);
        }
        let s_base = base.centered_mad_scale().unwrap();
        let s_scaled = scaled.centered_mad_scale().unwrap();
        assert!((s_scaled - c * s_base).abs() <= 1e-12 * s_scaled);

        // Power-of-two scale is bit-exact.
        let mut pow2 = SignedEwQuantile::anchored(IQR_BAND_OCTAVES).unwrap();
        pow2.anchor_sides(1.9 * 8.0, 0.8 * 8.0);
        for &r in &vals {
            pow2.add(r * 8.0, 1.0);
        }
        assert_eq!(
            pow2.centered_mad_scale().unwrap().to_bits(),
            (8.0 * s_base).to_bits()
        );
    }

    #[test]
    fn signed_sketch_handles_zero_decay_and_huge_weight_rescale() {
        let mut q = SignedEwQuantile::anchored(IQR_BAND_OCTAVES).unwrap();
        q.add(-1.0, 1.0);
        q.add(0.0, 1.0);
        q.add(1.0, 1.0);
        assert!(q.centered_mad_scale().is_some());
        q.age(0.0);
        assert!(q.centered_mad_scale().is_none());
        assert!(q.has_shape());
        q.add(-2.0, 1e300);
        q.age(1e-10);
        q.add(0.0, 1e290);
        q.add(2.0, 1e290);
        assert!(q.has_shape());
        assert!(q.centered_mad_scale().is_some());
    }

    /// The midpoint quantile by its definition, from every bucket at once.
    fn midpoint_definition(q: &SignedEwQuantile, p: f64) -> Option<f64> {
        let mut rows: Vec<(f64, f64)> = vec![(0.0, q.zero)];
        for (i, &w) in q.neg.buckets.iter().enumerate() {
            rows.push((q.value_at(SignedPos::Neg(q.neg.lo + i as i32)), w));
        }
        for (i, &w) in q.pos.buckets.iter().enumerate() {
            rows.push((q.value_at(SignedPos::Pos(q.pos.lo + i as i32)), w));
        }
        rows.retain(|r| r.1 > 0.0);
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        let target = p * rows.iter().map(|r| r.1).sum::<f64>();
        let mut before: Option<(f64, f64)> = None;
        let mut cum = 0.0;
        for &(e, w) in &rows {
            let mid = cum + w / 2.0;
            if mid >= target {
                return Some(match before {
                    Some((a, at)) => a + (e - a) * (target - at) / (mid - at),
                    None => e,
                });
            }
            before = Some((e, mid));
            cum += w;
        }
        before.map(|b| b.0)
    }

    /// The midpoint read is the definition's over the buckets at every level,
    /// from either end and with the zero's bucket on either side of it, and
    /// the read of `-r` at `1 - p` its negative.
    #[test]
    fn the_midpoint_quantile_is_the_definitions_and_mirrors() {
        let mut inside = 0;
        for seed in 1..9u64 {
            let mut s = seed * 7_368_787;
            let mut rnd = || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 11) as f64 / (1u64 << 53) as f64
            };
            let mut q = SignedEwQuantile::anchored(IQR_BAND_OCTAVES).unwrap();
            let mut m = q.clone();
            assert_eq!(q.midpoint_quantile(0.3), None, "empty");
            for i in 0..300 {
                let r = match (rnd() * 10.0) as u32 {
                    0 => 0.0,
                    _ => rnd() - 0.1 * seed as f64,
                };
                let (lam, w) = (0.9 + 0.1 * rnd(), 0.2 + rnd());
                for (q, r) in [(&mut q, r), (&mut m, -r)] {
                    q.age(lam);
                    q.add(r, w);
                }
                for p in [
                    0.001, 0.1, 0.249, 0.25, 0.37, 0.5, 0.500001, 0.75, 0.751, 0.95, 0.9999,
                ] {
                    let got = q.midpoint_quantile(p).unwrap();
                    let want = midpoint_definition(&q, p).unwrap();
                    let what = format!("seed {seed} row {i} p {p}");
                    assert!((got - want).abs() <= 1e-10, "{what}: {got} for {want}");
                    let back = m.midpoint_quantile(1.0 - p).unwrap();
                    assert!((got + back).abs() <= 1e-10, "{what}: {got} and {back}");
                    let at = [
                        SignedPos::Zero,
                        SignedPos::Neg(q.neg.lo),
                        SignedPos::Pos(q.pos.lo),
                    ];
                    inside += usize::from(at.iter().all(|&a| q.value_at(a) != got));
                }
            }
        }
        assert!(inside > 10_000, "{inside}");
    }

    /// [`SignedEwQuantile::has_scale`] says what the scale does: on streams
    /// that tie at one value for more than half their weight and then do not,
    /// and once everything has decayed away.
    #[test]
    fn a_scale_is_there_where_the_window_spans_two_buckets() {
        let mut q = SignedEwQuantile::anchored(IQR_BAND_OCTAVES).unwrap();
        assert!(!q.has_scale());
        let (mut with, mut without) = (0, 0);
        for i in 0..600 {
            q.age(0.97);
            // Ties of 2 in 3, then of 1 in 3, in turn.
            let ties = if (i / 150) % 2 == 0 {
                i % 3 != 0
            } else {
                i % 3 == 0
            };
            let r = if ties {
                -0.5
            } else {
                (i as f64 * 0.7).sin() * 3.0
            };
            q.add(r, 1.0);
            assert_eq!(q.has_scale(), q.centered_mad_scale().is_some(), "row {i}");
            *(if q.has_scale() {
                &mut with
            } else {
                &mut without
            }) += 1;
        }
        assert!(with > 100 && without > 100, "{with} {without}");
        q.age(0.0);
        assert!(!q.has_scale());
    }

    /// A sketch's weight is its rows' decayed weights, across a rescale.
    #[test]
    fn the_weight_held_is_the_rows_decayed() {
        let mut q = SignedEwQuantile::anchored(IQR_BAND_OCTAVES).unwrap();
        let mut want = 0.0;
        for i in 0..3000 {
            q.age(0.5);
            want *= 0.5;
            q.add(i as f64 - 1500.0, 2.0);
            want += 2.0;
            assert!((q.weight() - want).abs() <= 1e-12 * want, "row {i}");
        }
    }
}
