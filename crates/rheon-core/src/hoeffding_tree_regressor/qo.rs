//! Bounded Quantization Observer (QO) and Chan parallel variance statistics
//! for [`super::HoeffdingTreeRegressor`].
//!
//! Follows Mastelini and de Carvalho (2021) with a hard per-feature slot cap
//! `max_slots` (a new slot once full merges into the nearest existing slot by
//! `(|j - i|, j)`). Fixes the two bugs in `river`'s `QOSplitter`:
//!
//! 1. At the midpoint threshold between slots `i - 1` and `i`, the partition
//!    scored is `{slots <= i - 1} | {slots >= i}`, matching which side the
//!    threshold routes observations to.
//! 2. The left child receives a copy of `{slots <= i - 1}`'s statistics rather
//!    than an aliased reference to the full-leaf accumulator.

use serde::{Deserialize, Serialize};

/// Packed byte size of one QO slot: `idx: i64` (8) + `x_mean: f64` (8) +
/// `TargetVar { n, mean, s }` (24) + `w2: f64` (8) = 48 bytes.
pub(crate) const QO_SLOT_BYTES: u64 = 48;

/// Packed header bytes per feature observer under fixed radius (slot count `u16`).
pub(crate) const QO_HEADER_BYTES: u64 = 2;

/// Extra packed header bytes per feature observer under adaptive radius
/// (`radius: f64` 8 B + `provisional: bool` 1 B).
pub(crate) const QO_ADAPTIVE_HEADER_BYTES: u64 = 9;

/// Default adaptive observer span in feature standard deviations (`±4 sd`),
/// giving bucket width `radius_f = pow2_nearest((8 / max_slots) * scale_f)`
/// (`0.25 * scale_f` at `max_slots = 32`, where `scale_f = (q84 - q16) / 2`
/// equals `sd` for a Gaussian, matching the former fixed `0.25` at unit spread).
pub(crate) const DEFAULT_RADIUS_SPAN_SD: f64 = 8.0;

/// Lower and upper Gaussian 1-sigma quantiles `Phi(-1)` and `Phi(+1)` used for
/// robust bucket-scale estimation `(q84 - q16) / 2` (15.87% breakdown point,
/// equal to `sd` for a Gaussian, avoiding exact integer weight ties).
const QUANTILE_LO: f64 = 0.158_655_253_931_457_07;
const QUANTILE_HI: f64 = 1.0 - QUANTILE_LO;

/// Relative slack on Kish split-schedule comparisons (`1 - 1e-9`) so
/// non-dyadic constant row weights (such as `0.1`) never slip by a row at an
/// exact integer grace-period tie while unit-weight streams stay bit-identical.
pub(crate) const KISH_SCHEDULE_SLACK: f64 = 1.0 - 1.0e-9;

/// Whether rows of total weight `w` and total squared weight `w2` are at least
/// `least` rows by Kish's count, a tie included.
///
/// `k` rows of one weight `c`, which is also what a resampler's `k` copies of
/// a row are, count exactly `k`, and a default floor is a whole number. The
/// sums of `c` and `c^2` round, so `W^2 / W2` falls on either side of `k` as
/// `c` changes, unless `c` is a power of two: the tie is read within
/// [`KISH_SCHEDULE_SLACK`], as the split schedule's is, so that no factor on
/// every weight moves it. At unit weights the count is exact, and a whole
/// floor is met by the same rows as without the slack.
#[inline]
pub(crate) fn holds_rows(w: f64, w2: f64, least: f64) -> bool {
    kish_n(w, w2) >= least * KISH_SCHEDULE_SLACK
}

/// Predicate for `#[serde(skip_serializing_if)]` on optional zero-initialized
/// `f64` fields (omits positive `+0.0` so states before the field was populated
/// stay compact and backwards-compatible).
#[inline]
#[allow(clippy::trivially_copy_pass_by_ref)]
pub(crate) fn is_zero(v: &f64) -> bool {
    *v == 0.0 && v.is_sign_positive()
}

/// Largest power of two `<= v` for finite `v > 0.0`.
///
/// Exact to the bit under power-of-two scaling: `pow2_floor(2^p * v) ==
/// 2^p * pow2_floor(v)` for every normal `v` and `2^p * v`.
#[inline]
pub(crate) fn pow2_floor(v: f64) -> f64 {
    debug_assert!(v.is_finite() && v > 0.0);
    if v < f64::MIN_POSITIVE {
        let norm = v * ((1u64 << 54) as f64);
        let exp = (norm.to_bits() >> 52) & 0x7ff;
        return f64::from_bits(exp << 52) * (1.0 / ((1u64 << 54) as f64));
    }
    let exp = (v.to_bits() >> 52) & 0x7ff;
    f64::from_bits(exp << 52)
}

/// Smallest power of two `>= v` for finite `v > 0.0` (clamped at `2^1023`).
///
/// Exact to the bit under power-of-two scaling of normal `v`.
#[inline]
pub(crate) fn pow2_ceil(v: f64) -> f64 {
    debug_assert!(v.is_finite() && v > 0.0);
    if v < f64::MIN_POSITIVE {
        let norm = v * ((1u64 << 54) as f64);
        let bits = norm.to_bits();
        let exp = (bits >> 52) & 0x7ff;
        let frac = bits & ((1u64 << 52) - 1);
        let target = if frac == 0 { exp } else { exp + 1 };
        return f64::from_bits(target << 52) * (1.0 / ((1u64 << 54) as f64));
    }
    let bits = v.to_bits();
    let exp = (bits >> 52) & 0x7ff;
    let frac = bits & ((1u64 << 52) - 1);
    let target = if frac == 0 { exp } else { (exp + 1).min(2046) };
    f64::from_bits(target << 52)
}

/// Nearest power of two to `v` in log space (geometric midpoint `sqrt(2)`):
/// returns `2^e` when `v / 2^e < sqrt(2)`, else `2^(e + 1)` (clamped at
/// `2^1023`). Exact to the bit under power-of-two scaling of normal `v`.
#[inline]
pub(crate) fn pow2_nearest(v: f64) -> f64 {
    debug_assert!(v.is_finite() && v > 0.0);
    const SQRT2_FRAC: u64 = std::f64::consts::SQRT_2.to_bits() & ((1u64 << 52) - 1);
    if v < f64::MIN_POSITIVE {
        let norm = v * ((1u64 << 54) as f64);
        let bits = norm.to_bits();
        let exp = (bits >> 52) & 0x7ff;
        let frac = bits & ((1u64 << 52) - 1);
        let target = if frac >= SQRT2_FRAC { exp + 1 } else { exp };
        return f64::from_bits(target << 52) * (1.0 / ((1u64 << 54) as f64));
    }
    let bits = v.to_bits();
    let exp = (bits >> 52) & 0x7ff;
    let frac = bits & ((1u64 << 52) - 1);
    let target = if frac >= SQRT2_FRAC {
        (exp + 1).min(2046)
    } else {
        exp
    };
    f64::from_bits(target << 52)
}

/// Scale-equivariant floor on an adaptive radius so `|x| / r <= 2^61` never
/// saturates `i64` bucket indices and `r` never underflows to zero or
/// subnormal.
#[inline]
pub(crate) fn safe_radius_floor(max_abs: f64) -> f64 {
    // 2^-61 is exact in IEEE-754.
    const SCALE_DOWN: f64 = f64::from_bits((1023u64 - 61) << 52);
    let scaled = max_abs * SCALE_DOWN;
    if scaled.is_finite() && scaled > f64::MIN_POSITIVE {
        pow2_ceil(scaled)
    } else {
        f64::MIN_POSITIVE
    }
}

/// Positive finite distance `|b - a|` without intermediate overflow.
#[inline]
pub(crate) fn abs_diff_finite(a: f64, b: f64) -> f64 {
    let d = (b - a).abs();
    if d.is_finite() {
        d
    } else {
        let half = (b * 0.5 - a * 0.5).abs();
        let full = half * 2.0;
        if full.is_finite() { full } else { half }
    }
}

/// Weighted running target statistics (`n`, `mean`, `s` = sum of squared
/// deviations; variance `s / (n - 1)` when `n > 1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct TargetVar {
    /// Accumulated positive weight.
    pub n: f64,
    /// Weighted mean of target values.
    pub mean: f64,
    /// Weighted sum of squared deviations about `mean`.
    pub s: f64,
}

impl TargetVar {
    /// Update with one observation `(y, w)` of positive normal weight `w`.
    #[inline]
    pub fn update(&mut self, y: f64, w: f64) {
        let n = self.n + w;
        let ratio = w / n;
        self.update_with(y, w, n, ratio);
    }

    /// Update with precomputed `n = self.n + w` and `ratio = w / n` so callers
    /// that share the weight update (like [`QoSlot::update`]) perform one
    /// division instead of two.
    #[inline]
    pub fn update_with(&mut self, y: f64, w: f64, n: f64, ratio: f64) {
        let m_old = self.mean;
        self.n = n;
        let dy = y - m_old;
        let upd = m_old + ratio * dy;
        self.mean = if upd.is_finite() {
            upd
        } else {
            m_old * (1.0 - ratio) + y * ratio
        };
        let c = w * dy * (y - self.mean);
        if c.is_finite() {
            if c > 0.0 {
                let ns = self.s + c;
                self.s = if ns.is_finite() { ns } else { f64::MAX };
            }
        } else if y != m_old {
            self.s = f64::MAX;
        }
    }

    /// Sample variance `s / (n - 1)` for `n > 1`, else `0.0`.
    #[inline]
    pub fn var(&self) -> f64 {
        if self.n > 1.0 {
            let v = self.s / (self.n - 1.0);
            if v.is_finite() && v > 0.0 { v } else { 0.0 }
        } else {
            0.0
        }
    }

    /// Combine two disjoint sets via Chan et al.'s parallel variance formula.
    #[inline]
    pub fn add(self, b: Self) -> Self {
        if b.n <= 0.0 {
            return self;
        }
        if self.n <= 0.0 {
            return b;
        }
        let n = self.n + b.n;
        let d = self.mean - b.mean;
        let d2 = d * d;
        let raw_cross = d2 * self.n * b.n / n;
        let cross = if raw_cross.is_finite() {
            raw_cross
        } else {
            let safe = d2 * ((self.n / n) * b.n);
            if safe.is_finite() { safe } else { f64::MAX }
        };
        let raw_mean = (self.n * self.mean + b.n * b.mean) / n;
        let mean = if raw_mean.is_finite() {
            raw_mean
        } else {
            (self.n / n) * self.mean + (b.n / n) * b.mean
        };
        let raw_s = self.s + b.s + cross;
        let s = if raw_s.is_finite() { raw_s } else { f64::MAX };
        Self { n, mean, s }
    }

    /// Structural validity check for `STATE-3` restore.
    pub fn is_valid(&self) -> bool {
        self.n.is_finite()
            && self.n >= 0.0
            && self.mean.is_finite()
            && self.s.is_finite()
            && self.s >= 0.0
    }
}

/// Kish's effective sample size `W^2 / W2` of rows of total weight `w` and
/// total squared weight `w2`, formed as `W (W / W2)` so that unit weights,
/// where `W2 = W`, give `W` to the bit; `0.0` without positive weight.
#[inline]
pub(crate) fn kish_n(w: f64, w2: f64) -> f64 {
    if w > 0.0 && w2 > 0.0 {
        let n = w * (w / w2);
        if n.is_finite() { n } else { 0.0 }
    } else {
        0.0
    }
}

/// Incremental Kish effective sample size `(W - W_at)^2 / (W2 - W2_at)` of
/// observations arrived since a previous split attempt recorded `(w_at, w2_at)`.
///
/// Under unit weights both differences equal the exact integer row count since
/// the last attempt, giving that integer to the bit. Under constant rescaling
/// of all weights it is invariant; under growing weights it restarts from zero
/// after each attempt instead of saturating at `2 * tau`.
#[inline]
pub(crate) fn incremental_kish_n(w: f64, w2: f64, w_at: f64, w2_at: f64) -> f64 {
    kish_n(w - w_at, w2 - w2_at)
}

/// The reliability-weights variance `S / (W - W2 / W)`, unbiased for rows
/// whose weights are importances rather than counts (it is numpy's
/// `cov(aweights=...)`), or `0.0` unless `W^2 > W2` (Kish's `n > 1`). At
/// unit weights `W2 / W` is exactly 1, so it is `S / (W - 1)` to the bit;
/// `w2 = W` gives that frequency-weight form at any weight.
#[inline]
pub(crate) fn reliability_var(tv: &TargetVar, w2: f64) -> f64 {
    if tv.n > 0.0 && w2 > 0.0 {
        let d = tv.n - w2 / tv.n;
        if d > 0.0 {
            let v = tv.s / d;
            if v.is_finite() && v > 0.0 {
                return v;
            }
        }
    }
    0.0
}

/// [`variance_reduction`] for rows whose weights are importances: each
/// side's variance is [`reliability_var`] and `min_child_weight` holds each
/// side's Kish `n` ([`holds_rows`]). At unit weights it is
/// [`variance_reduction`] to the bit.
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn variance_reduction_kish(
    pre: (TargetVar, f64),
    left: (TargetVar, f64),
    right: (TargetVar, f64),
    min_child_weight: f64,
) -> f64 {
    let ((p, pw2), (l, lw2), (r, rw2)) = (pre, left, right);
    if holds_rows(l.n, lw2, min_child_weight) && holds_rows(r.n, rw2, min_child_weight) && p.n > 0.0
    {
        let mut vr = reliability_var(&p, pw2);
        vr -= (l.n / p.n) * reliability_var(&l, lw2);
        vr -= (r.n / p.n) * reliability_var(&r, rw2);
        if vr.is_finite() { vr } else { 0.0 }
    } else {
        0.0
    }
}

/// Variance reduction merit of splitting `pre` into `(left, right)`:
/// `var(pre) - (W_l / W) var(left) - (W_r / W) var(right)`, or `0.0` when
/// either side holds less than `min_child_weight` weight.
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn variance_reduction(
    pre: TargetVar,
    left: TargetVar,
    right: TargetVar,
    min_child_weight: f64,
) -> f64 {
    if left.n >= min_child_weight && right.n >= min_child_weight && pre.n > 0.0 {
        let mut vr = pre.var();
        vr -= (left.n / pre.n) * left.var();
        vr -= (right.n / pre.n) * right.var();
        if vr.is_finite() { vr } else { 0.0 }
    } else {
        0.0
    }
}

/// One quantization bucket for a single feature.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) struct QoSlot {
    /// Bucket index `floor(x / radius)`, saturated to `i64`.
    pub idx: i64,
    /// Weighted mean of the feature values assigned to this bucket.
    pub x_mean: f64,
    /// Target statistics of the observations assigned to this bucket (`y_var.n`
    /// is also the weight of `x_mean`).
    pub y_var: TargetVar,
    /// Sum of the squared weights of those observations (Kish's `W2`; a
    /// state saved before it loads with `w2 = y_var.n`, exact at unit weights).
    #[serde(default)]
    pub w2: f64,
}

impl QoSlot {
    #[inline]
    fn update(&mut self, x: f64, y: f64, w: f64, w2_row: f64) {
        let n = self.y_var.n + w;
        let ratio = w / n;
        let upd = self.x_mean + ratio * (x - self.x_mean);
        self.x_mean = if upd.is_finite() {
            upd
        } else {
            self.x_mean * (1.0 - ratio) + x * ratio
        };
        self.y_var.update_with(y, w, n, ratio);
        let w2 = self.w2 + w2_row;
        self.w2 = if w2.is_finite() { w2 } else { f64::MAX };
    }

    /// Merge two adjacent quantization slots assigned to the same bucket index.
    #[inline]
    fn merge(self, b: Self) -> Self {
        let n_a = self.y_var.n;
        let n_b = b.y_var.n;
        let n = n_a + n_b;
        let x_mean = if n > 0.0 {
            let raw = (n_a * self.x_mean + n_b * b.x_mean) / n;
            if raw.is_finite() {
                raw
            } else {
                (n_a / n) * self.x_mean + (n_b / n) * b.x_mean
            }
        } else {
            self.x_mean
        };
        let y_var = self.y_var.add(b.y_var);
        let raw_w2 = self.w2 + b.w2;
        let w2 = if raw_w2.is_finite() { raw_w2 } else { f64::MAX };
        Self {
            idx: self.idx,
            x_mean,
            y_var,
            w2,
        }
    }
}

/// Robust weighted quantile half-range `(q84 - q16) / 2` across sorted
/// buckets (`None` when fewer than 2 buckets exist, weights are non-positive,
/// or the two quantiles coincide).
///
/// Equals the standard deviation for a Gaussian feature while holding a
/// ~16% breakdown point against gross outliers, remaining bit-exact under
/// power-of-two scaling of bucket means and invariant under positive constant
/// rescaling of row weights.
pub(crate) fn weighted_quantile_scale<T>(
    slots: &[T],
    x_of: impl Fn(&T) -> f64,
    w_of: impl Fn(&T) -> f64,
) -> Option<f64> {
    if slots.len() < 2 {
        return None;
    }
    let mut total_w = 0.0;
    for s in slots {
        let w = w_of(s);
        if w > 0.0 && w.is_finite() {
            total_w += w;
        }
    }
    let weight_scale = if total_w > 0.0 && total_w.is_finite() {
        1.0
    } else {
        // Extreme weight magnitude overflowed the sum; rescale by `1 / max_w`,
        // leaving every weighted quantile mathematically identical.
        #[cfg(test)]
        {
            switches::RESCALES.with(|c| c.set(c.get() + 1));
        }
        let max_w = slots
            .iter()
            .map(&w_of)
            .filter(|w| w.is_finite() && *w > 0.0)
            .fold(0.0_f64, f64::max);
        if !(max_w > 0.0 && max_w.is_finite()) {
            return None;
        }
        let inv = 1.0 / max_w;
        total_w = 0.0;
        for s in slots {
            let w = w_of(s);
            if w > 0.0 && w.is_finite() {
                total_w += w * inv;
            }
        }
        if !(total_w > 0.0 && total_w.is_finite()) {
            return None;
        }
        inv
    };
    let target_lo = QUANTILE_LO * total_w;
    let target_hi = QUANTILE_HI * total_w;
    let mut acc = 0.0;
    let mut prev: Option<(f64, f64)> = None;
    let mut q_lo: Option<f64> = None;
    let mut q_hi: Option<f64> = None;
    let mut last_x = 0.0;
    let interp = |target: f64, p: Option<(f64, f64)>, mid: f64, x: f64| -> f64 {
        match p {
            Some((pm, px)) if mid > pm => {
                let t = ((target - pm) / (mid - pm)).clamp(0.0, 1.0);
                let dx = x - px;
                if dx.is_finite() {
                    px + t * dx
                } else {
                    px * (1.0 - t) + x * t
                }
            }
            _ => x,
        }
    };
    for s in slots {
        let w = w_of(s);
        if !(w > 0.0 && w.is_finite()) {
            continue;
        }
        let ws = w * weight_scale;
        let mid = acc + 0.5 * ws;
        acc += ws;
        let x = x_of(s);
        last_x = x;
        if q_lo.is_none() && mid >= target_lo {
            q_lo = Some(interp(target_lo, prev, mid, x));
        }
        if q_hi.is_none() && mid >= target_hi {
            q_hi = Some(interp(target_hi, prev, mid, x));
            break;
        }
        prev = Some((mid, x));
    }
    let q_lo = q_lo?;
    let q_hi = q_hi.unwrap_or(last_x);
    if !(q_lo.is_finite() && q_hi.is_finite() && q_hi > q_lo) {
        return None;
    }
    let diff = q_hi - q_lo;
    let half = if diff.is_finite() {
        0.5 * diff
    } else {
        0.5 * q_hi - 0.5 * q_lo
    };
    (half > 0.0 && half.is_finite()).then_some(half)
}

/// Robust weighted quantile scale `(q84 - q16) / 2` of bucket feature means
/// `x_mean` across sorted [`QoSlot`]s (`None` when fewer than 2 slots exist or
/// the two quantiles coincide).
pub(crate) fn slots_x_scale(slots: &[QoSlot]) -> Option<f64> {
    weighted_quantile_scale(slots, |s| s.x_mean, |s| s.y_var.n)
}

/// Best candidate binary split returned by a single feature's [`QoObserver`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct QoSplitCandidate {
    pub merit: f64,
    pub threshold: f64,
    pub left: TargetVar,
    pub right: TargetVar,
    /// The sides' squared-weight sums (Kish's `W2`).
    pub left_w2: f64,
    pub right_w2: f64,
    /// Slot partition boundary (`slots[..split_pos]` left, `slots[split_pos..]` right).
    pub split_pos: usize,
}

/// Adaptive per-feature quantization state held on [`QoObserver`] when
/// `cfg.radius == None`. Bundled into a single trailing `Option` on
/// [`QoObserver`] so both named and positional msgpack keep fixed-radius
/// states byte-identical to schema 72/73 with no middle-field skips.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) struct QoAdaptive {
    /// Per-feature quantization radius (`0.0` while in the exact-points phase
    /// before variation; positive power of two on the provisional dyadic grid;
    /// positive frozen radius after the leaf's first split attempt or when
    /// inherited from a parent split).
    pub radius: f64,
    /// `true` while awaiting the leaf's first split attempt (`radius == 0.0`:
    /// exact-points phase; `radius > 0.0`: dyadic provisional grid). `false`
    /// once frozen or seeded from a parent split.
    pub provisional: bool,
}

/// Bounded quantization observer for one feature at an active regression leaf.
///
/// Kept in strictly increasing `idx` order (or strictly increasing `x_mean`
/// order while `provisional && radius == 0.0`, before `max_slots` distinct
/// values have arrived) so lookups, nearest-slot folding, dyadic coarsening,
/// and split-candidate walks are all deterministic, cache-friendly and
/// allocation-free in the steady state.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct QoObserver {
    pub slots: Vec<QoSlot>,
    /// Per-feature adaptive state (`None` under explicit fixed `cfg.radius`,
    /// omitted in serialized state).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adaptive: Option<QoAdaptive>,
}

#[cold]
#[inline(never)]
fn slot_index_large(q: f64) -> i64 {
    let q = q.floor();
    #[cfg(test)]
    {
        switches::SLOW_INDEX.with(|c| c.set(c.get() + 1));
    }
    // `i64::MAX as f64` rounds up to 2^63; guard with `<` against it so
    // `q as i64` is exact across the full `i64` range.
    const MAX_F: f64 = 9_223_372_036_854_775_808.0; // 2^63
    const MIN_F: f64 = -9_223_372_036_854_775_808.0; // -2^63
    if !q.is_finite() {
        if q.is_sign_positive() {
            i64::MAX
        } else {
            i64::MIN
        }
    } else if q >= MAX_F {
        i64::MAX
    } else if q <= MIN_F {
        i64::MIN
    } else {
        q as i64
    }
}

/// Map `x` to bucket `floor(x / radius)`, saturating cleanly to `i64` bounds.
///
/// For `|x / radius| < 2^52`, every value is finite and its floor fits exactly
/// in `f64` and `i64`, avoiding `libm::floor` calls on baseline x86-64 (no
/// SSE4.1) while keeping arm64's single-instruction `frintm`.
#[inline(always)]
pub(crate) fn slot_index(x: f64, radius: f64) -> i64 {
    const EXACT_INT_BOUND: f64 = 4_503_599_627_370_496.0; // 2^52
    let q = x / radius;
    if q.abs() < EXACT_INT_BOUND {
        #[cfg(target_arch = "aarch64")]
        {
            q.floor() as i64
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let t = q as i64;
            t - i64::from((t as f64) > q)
        }
    } else {
        slot_index_large(q)
    }
}

/// Merge adjacent sorted slots sharing the same `idx` in place.
fn merge_adjacent_equal_idx(slots: &mut Vec<QoSlot>) {
    if slots.len() < 2 {
        return;
    }
    let mut write = 0usize;
    for read in 1..slots.len() {
        let cur = slots[read];
        if cur.idx == slots[write].idx {
            slots[write] = slots[write].merge(cur);
        } else {
            write += 1;
            slots[write] = cur;
        }
    }
    slots.truncate(write + 1);
}

#[inline]
fn new_slot(idx: i64, x: f64, y: f64, w: f64, w2_row: f64) -> QoSlot {
    QoSlot {
        idx,
        x_mean: x,
        y_var: TargetVar {
            n: w,
            mean: y,
            s: 0.0,
        },
        w2: if w2_row.is_finite() { w2_row } else { f64::MAX },
    }
}

impl QoObserver {
    /// New adaptive observer starting in its provisional exact-points phase
    /// (`radius == 0.0`, `provisional == true`).
    pub fn new_adaptive_provisional() -> Self {
        Self {
            slots: Vec::new(),
            adaptive: Some(QoAdaptive {
                radius: 0.0,
                provisional: true,
            }),
        }
    }

    /// New adaptive observer seeded with `radius` inherited from a parent
    /// split (`provisional == false` when `radius > 0.0` and finite, else
    /// provisional).
    pub fn new_adaptive_seeded(radius: f64) -> Self {
        if radius.is_finite() && radius > 0.0 {
            Self {
                slots: Vec::new(),
                adaptive: Some(QoAdaptive {
                    radius,
                    provisional: false,
                }),
            }
        } else {
            Self::new_adaptive_provisional()
        }
    }

    /// Whether this observer is still awaiting its first split attempt (or
    /// waiting for the feature to vary).
    #[inline]
    pub fn is_provisional(&self) -> bool {
        self.adaptive.is_some_and(|a| a.provisional)
    }

    #[inline]
    fn adaptive_mut(&mut self) -> &mut QoAdaptive {
        self.adaptive.get_or_insert(QoAdaptive {
            radius: 0.0,
            provisional: true,
        })
    }

    /// Insert one observation `(x, y, w)` of positive normal weight `w`.
    #[cfg(test)]
    pub fn update(&mut self, x: f64, y: f64, w: f64, radius: f64, max_slots: usize) {
        self.update_w2(x, y, w, w * w, radius, max_slots);
    }

    #[inline]
    fn merge_nearest(&mut self, pos: usize, idx: i64, x: f64, y: f64, w: f64, w2_row: f64) {
        // Merge into the nearest existing slot by `(|j - idx|, j)`.
        let target = match (pos.checked_sub(1), (pos < self.slots.len()).then_some(pos)) {
            (Some(lo), Some(hi)) => {
                let d_lo = self.slots[lo].idx.abs_diff(idx);
                let d_hi = self.slots[hi].idx.abs_diff(idx);
                if d_lo <= d_hi { lo } else { hi }
            }
            (Some(lo), None) => lo,
            (None, Some(hi)) => hi,
            (None, None) => return,
        };
        self.slots[target].update(x, y, w, w2_row);
    }

    #[cold]
    #[inline(never)]
    fn insert_slot(&mut self, pos: usize, idx: i64, x: f64, y: f64, w: f64, w2_row: f64) {
        self.slots.insert(pos, new_slot(idx, x, y, w, w2_row));
    }

    #[inline(never)]
    fn update_w2_search(
        &mut self,
        idx: i64,
        x: f64,
        y: f64,
        w: f64,
        w2_row: f64,
        max_slots: usize,
    ) {
        let pos = self.slots.partition_point(|s| s.idx < idx);
        if let Some(slot) = self.slots.get_mut(pos)
            && slot.idx == idx
        {
            slot.update(x, y, w, w2_row);
            return;
        }
        if self.slots.len() >= max_slots {
            self.merge_nearest(pos, idx, x, y, w, w2_row);
            return;
        }
        self.insert_slot(pos, idx, x, y, w, w2_row);
    }

    /// [`Self::update`] for a row whose squared-weight sum is `w2_row`: `w^2`
    /// for one row, `k u^2` for `k` copies of a row at weight `u` (`w = k u`).
    #[inline]
    pub fn update_w2(
        &mut self,
        x: f64,
        y: f64,
        w: f64,
        w2_row: f64,
        radius: f64,
        max_slots: usize,
    ) {
        let idx = slot_index(x, radius);
        let slots = self.slots.as_mut_slice();
        let len = slots.len();
        // O(1) probe from `slots[len >> 1]`: dense buckets have consecutive indices; gaps
        // and tails fall back to `partition_point` with identical results.
        if len > 0 {
            let mid = len >> 1;
            let probe = (mid as i64).wrapping_add(idx.wrapping_sub(slots[mid].idx));
            if (probe as u64) < (len as u64) {
                let slot = &mut slots[probe as usize];
                if slot.idx == idx {
                    slot.update(x, y, w, w2_row);
                    return;
                }
            }
        }
        #[cfg(test)]
        {
            switches::SEARCHES.with(|c| c.set(c.get() + 1));
        }
        self.update_w2_search(idx, x, y, w, w2_row, max_slots);
    }

    /// Insert one observation into an adaptive observer (`cfg.radius == None`).
    ///
    /// Returns `true` iff a provisional grid transition or coarsening occurred
    /// (signaling the caller to disarm any cached Kish step guard on `obs[0]`).
    #[inline]
    pub fn update_adaptive(
        &mut self,
        x: f64,
        y: f64,
        w: f64,
        w2_row: f64,
        max_slots: usize,
    ) -> bool {
        if let Some(a) = self.adaptive
            && !a.provisional
        {
            self.update_w2(x, y, w, w2_row, a.radius, max_slots);
            return false;
        }
        self.update_provisional(x, y, w, w2_row, max_slots)
    }

    #[cold]
    #[inline(never)]
    fn update_provisional(
        &mut self,
        x: f64,
        y: f64,
        w: f64,
        w2_row: f64,
        max_slots: usize,
    ) -> bool {
        let cur_r = self.adaptive_mut().radius;
        if cur_r == 0.0 {
            // Exact-points phase: keep at most `max_slots` distinct values in
            // strictly increasing `x_mean` order (`idx == 0`).
            let pos = self.slots.partition_point(|s| s.x_mean < x);
            if let Some(slot) = self.slots.get_mut(pos)
                && slot.x_mean == x
            {
                slot.update(x, y, w, w2_row);
                return false;
            }
            if self.slots.len() < max_slots {
                self.slots.insert(pos, new_slot(0, x, y, w, w2_row));
                return false;
            }
            self.promote_exact_to_dyadic(pos, x, y, w, w2_row, max_slots);
            return true;
        }
        // Dyadic provisional grid (`cur_r` is an exact power of two).
        let mut coarsened = false;
        let r_need = safe_radius_floor(x.abs());
        if r_need > cur_r {
            self.coarsen_dyadic_to(r_need);
            coarsened = true;
        }
        let radius = self.adaptive_mut().radius;
        let idx = slot_index(x, radius);
        let pos = self.slots.partition_point(|s| s.idx < idx);
        if let Some(slot) = self.slots.get_mut(pos)
            && slot.idx == idx
        {
            slot.update(x, y, w, w2_row);
            return coarsened;
        }
        if self.slots.len() < max_slots {
            self.slots.insert(pos, new_slot(idx, x, y, w, w2_row));
            return coarsened;
        }
        self.coarsen_dyadic_and_insert(x, y, w, w2_row, max_slots);
        true
    }

    #[cold]
    #[inline(never)]
    fn promote_exact_to_dyadic(
        &mut self,
        pos: usize,
        x: f64,
        y: f64,
        w: f64,
        w2_row: f64,
        max_slots: usize,
    ) {
        let mut all = Vec::with_capacity(self.slots.len() + 1);
        all.extend_from_slice(&self.slots[..pos]);
        all.push(new_slot(0, x, y, w, w2_row));
        all.extend_from_slice(&self.slots[pos..]);

        let mut min_gap = f64::INFINITY;
        for pair in all.windows(2) {
            let g = abs_diff_finite(pair[0].x_mean, pair[1].x_mean);
            if g > 0.0 && g < min_gap {
                min_gap = g;
            }
        }
        let max_abs = all
            .first()
            .unwrap()
            .x_mean
            .abs()
            .max(all.last().unwrap().x_mean.abs());
        let r_floor = safe_radius_floor(max_abs);
        let mut r = if min_gap.is_finite() && min_gap > 0.0 {
            pow2_floor(min_gap).max(r_floor)
        } else {
            r_floor
        };

        for s in &mut all {
            s.idx = slot_index(s.x_mean, r);
        }
        merge_adjacent_equal_idx(&mut all);

        while all.len() > max_slots {
            let next_r = r * 2.0;
            if !next_r.is_finite() {
                // Fallback: merge the closest adjacent pair.
                let mut best_i = 0usize;
                let mut best_d = u64::MAX;
                for i in 0..all.len() - 1 {
                    let d = all[i + 1].idx.abs_diff(all[i].idx);
                    if d < best_d {
                        best_d = d;
                        best_i = i;
                    }
                }
                let merged = all[best_i].merge(all[best_i + 1]);
                all[best_i] = merged;
                all.remove(best_i + 1);
                continue;
            }
            r = next_r;
            for s in &mut all {
                s.idx >>= 1;
            }
            merge_adjacent_equal_idx(&mut all);
        }
        self.slots = all;
        self.adaptive_mut().radius = r;
    }

    #[cold]
    #[inline(never)]
    fn coarsen_dyadic_to(&mut self, target_pow2: f64) {
        let mut r = self.adaptive_mut().radius;
        while r < target_pow2 {
            let next_r = r * 2.0;
            if !next_r.is_finite() {
                break;
            }
            r = next_r;
            for s in &mut self.slots {
                s.idx >>= 1;
            }
            merge_adjacent_equal_idx(&mut self.slots);
        }
        self.adaptive_mut().radius = r;
    }

    #[cold]
    #[inline(never)]
    fn coarsen_dyadic_and_insert(&mut self, x: f64, y: f64, w: f64, w2_row: f64, max_slots: usize) {
        let mut r = self.adaptive_mut().radius;
        loop {
            let next_r = r * 2.0;
            if !next_r.is_finite() {
                self.adaptive_mut().radius = r;
                let idx = slot_index(x, r);
                let pos = self.slots.partition_point(|s| s.idx < idx);
                self.merge_nearest(pos, idx, x, y, w, w2_row);
                return;
            }
            r = next_r;
            for s in &mut self.slots {
                s.idx >>= 1;
            }
            merge_adjacent_equal_idx(&mut self.slots);
            let idx = slot_index(x, r);
            let pos = self.slots.partition_point(|s| s.idx < idx);
            if let Some(slot) = self.slots.get_mut(pos)
                && slot.idx == idx
            {
                slot.update(x, y, w, w2_row);
                self.adaptive_mut().radius = r;
                return;
            }
            if self.slots.len() < max_slots {
                self.slots.insert(pos, new_slot(idx, x, y, w, w2_row));
                self.adaptive_mut().radius = r;
                return;
            }
        }
    }

    /// Freeze a provisional adaptive observer at the leaf's first split
    /// attempt: sets `radius_f = pow2_nearest(c * scale_f)` (`c = 8 / max_slots`,
    /// `scale_f = (q84 - q16) / 2`), coarsening cleanly on the nested dyadic
    /// grid when already quantized or bucketing the exact points directly when
    /// `radius == 0.0`.
    ///
    /// A feature that has not varied (`slots.len() < 2`) keeps `radius == 0.0`
    /// and stays provisional so it is never scored and never divides by zero.
    /// Returns `true` iff any slots were re-indexed or merged.
    pub fn freeze_if_provisional(&mut self, max_slots: usize) -> bool {
        let Some(a) = self.adaptive else {
            return false;
        };
        if !a.provisional || self.slots.len() < 2 {
            return false;
        }
        let c = DEFAULT_RADIUS_SPAN_SD / (max_slots as f64);
        if a.radius == 0.0 {
            let first_x = self.slots.first().unwrap().x_mean;
            let last_x = self.slots.last().unwrap().x_mean;
            let r_floor = safe_radius_floor(first_x.abs().max(last_x.abs()));
            let mut min_gap = f64::INFINITY;
            for pair in self.slots.windows(2) {
                let g = abs_diff_finite(pair[0].x_mean, pair[1].x_mean);
                if g > 0.0 && g < min_gap {
                    min_gap = g;
                }
            }
            let r_scale = match slots_x_scale(&self.slots) {
                Some(scale) => {
                    let raw = c * scale;
                    if raw.is_finite() && raw > 0.0 {
                        raw.max(r_floor)
                    } else {
                        (abs_diff_finite(first_x, last_x) / (max_slots as f64)).max(r_floor)
                    }
                }
                None => (abs_diff_finite(first_x, last_x) / (max_slots as f64)).max(r_floor),
            };
            // SPL-05: when all observed values already fit as exact distinct
            // points (`slots.len() <= max_slots`), cap the frozen radius at
            // `pow2_floor(min_gap)` so adjacent ordinal/discrete levels do not
            // merge at the freeze while staying power-of-two scale equivariant.
            let mut r = if min_gap.is_finite() && min_gap > 0.0 {
                r_scale.min(pow2_floor(min_gap)).max(r_floor)
            } else {
                r_scale
            };
            while r > r_floor && slot_index(first_x, r) == slot_index(last_x, r) {
                let half = r * 0.5;
                if !(half >= r_floor && half < r) {
                    break;
                }
                r = half;
            }
            for s in &mut self.slots {
                s.idx = slot_index(s.x_mean, r);
            }
            merge_adjacent_equal_idx(&mut self.slots);
            self.adaptive = Some(QoAdaptive {
                radius: r,
                provisional: false,
            });
            return true;
        }
        // Dyadic provisional grid: coarsen up to `pow2_nearest(c * scale)` while
        // keeping at least two distinct buckets.
        let mut r = a.radius;
        let mut changed = false;
        if let Some(scale) = slots_x_scale(&self.slots) {
            let target = c * scale;
            if target.is_finite() && target > 0.0 {
                let r_want = pow2_nearest(target);
                while r < r_want {
                    let next_r = r * 2.0;
                    if !next_r.is_finite() {
                        break;
                    }
                    if (self.slots.first().unwrap().idx >> 1)
                        == (self.slots.last().unwrap().idx >> 1)
                    {
                        break;
                    }
                    r = next_r;
                    for s in &mut self.slots {
                        s.idx >>= 1;
                    }
                    merge_adjacent_equal_idx(&mut self.slots);
                    changed = true;
                }
            }
        }
        self.adaptive = Some(QoAdaptive {
            radius: r,
            provisional: false,
        });
        changed
    }

    /// Adaptive child radius `c * scale` computed from weighted quantiles
    /// `(q84 - q16) / 2` of a slice of parent buckets (`0.0` when fewer than
    /// 2 buckets exist or the quantiles coincide, so the child starts
    /// provisional on that feature).
    pub fn child_radius_from_slice(slots: &[QoSlot], max_slots: usize) -> f64 {
        let Some(scale) = slots_x_scale(slots) else {
            return 0.0;
        };
        let c = DEFAULT_RADIUS_SPAN_SD / (max_slots as f64);
        let first_x = slots.first().unwrap().x_mean;
        let last_x = slots.last().unwrap().x_mean;
        let r_floor = safe_radius_floor(first_x.abs().max(last_x.abs()));
        let raw = c * scale;
        if !(raw.is_finite() && raw > 0.0) {
            return 0.0;
        }
        let mut r = raw.max(r_floor);
        while r > r_floor && slot_index(first_x, r) == slot_index(last_x, r) {
            let half = r * 0.5;
            if !(half >= r_floor && half < r) {
                break;
            }
            r = half;
        }
        r
    }

    /// Adaptive child radius for a non-split feature from this parent observer.
    #[inline]
    pub fn child_radius(&self, max_slots: usize) -> f64 {
        Self::child_radius_from_slice(&self.slots, max_slots)
    }

    /// Adaptive child radii `(left, right)` for the split feature from the two
    /// sides of `split_pos`.
    #[inline]
    pub fn child_radii_split(&self, split_pos: usize, max_slots: usize) -> (f64, f64) {
        (
            Self::child_radius_from_slice(&self.slots[..split_pos], max_slots),
            Self::child_radius_from_slice(&self.slots[split_pos..], max_slots),
        )
    }

    /// Total accumulated weight and squared-weight sum across all slots.
    #[inline]
    pub fn total_w_w2(&self) -> (f64, f64) {
        let mut w = 0.0;
        let mut w2 = 0.0;
        for s in &self.slots {
            w += s.y_var.n;
            w2 += s.w2;
        }
        (w, w2)
    }
}

/// Transient O(1) guard avoiding per-row [`QoObserver::total_w_w2`] scans on
/// the hot path while remaining bit-identical to scanning on every row.
///
/// Skipped on serialization (`Default` starts disarmed with `safe_steps = 0`,
/// forcing one exact scan after restore) and ignored by [`PartialEq`] so state
/// equality depends solely on persisted fields.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ObsKishGuard {
    /// Lower bound on single-row weight `w` for safe skipping (`>= 1e-145`).
    w_lo: f64,
    /// Upper bound on single-row weight `w` for safe skipping (`<= 1e140`).
    w_hi: f64,
    /// Remaining single rows guaranteed neither to drop `n_obs` below
    /// `last_split_attempt` nor to reach `last_split_attempt + grace_period`.
    safe_steps: u32,
}

impl PartialEq for ObsKishGuard {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl ObsKishGuard {
    /// Minimum safe single-row weight (`w^2 >= 1e-290 > f64::MIN_POSITIVE`,
    /// ruling out subnormal underflow in `w2`).
    const MIN_SAFE_W: f64 = 1.0e-145;
    /// Maximum safe single-row weight (`4096 * w^2 <= 4.1e283 << f64::MAX`,
    /// ruling out saturation/overflow in `w2`).
    const MAX_SAFE_W: f64 = 1.0e140;
    /// Maximum safe accumulated `W` at arming time.
    const MAX_SAFE_W_OBS: f64 = 1.0e140;
    /// Maximum safe accumulated `W2` at arming time.
    const MAX_SAFE_W2_OBS: f64 = 1.0e280;
    /// Minimum safe accumulated `W` at arming time.
    const MIN_SAFE_W_OBS: f64 = 1.0e-140;
    /// Minimum safe accumulated `W2` at arming time.
    const MIN_SAFE_W2_OBS: f64 = 1.0e-280;
    /// Maximum fast-path rows between exact syncs, bounding Higham summation
    /// relative error across `<= 4096` rows and `<= 65536` slots to
    /// `< 5e-11 << 1e-8`.
    const MAX_SAFE_STEPS: u32 = 4096;
    /// Maximum observer slot count for which the `1e-8` rounding headroom
    /// holds with >200x margin.
    const MAX_SAFE_SLOTS: usize = 65_536;

    /// Disarm the guard (called whenever observers are cleared or dropped).
    #[inline]
    pub fn reset(&mut self) {
        self.safe_steps = 0;
    }

    /// Consume one safe fast-path step for a single row `(w, w2_row)`.
    ///
    /// Returns `true` iff it is mathematically guaranteed (including worst-case
    /// IEEE-754 summation rounding across slots) that
    /// `incremental_kish_n(w_obs, w2_obs, w_at, w2_at) < grace_period * KISH_SCHEDULE_SLACK`
    /// still holds on this row.
    #[inline]
    pub fn consume_safe(&mut self, w: f64, w2_row: f64) -> bool {
        if self.safe_steps > 0 && w2_row == w * w && w >= self.w_lo && w <= self.w_hi {
            self.safe_steps -= 1;
            true
        } else {
            false
        }
    }

    /// Arm the guard from an exact `(w_obs, w2_obs)` scan where
    /// `incremental_kish_n(w_obs, w2_obs, w_at, w2_at) < grace_period * KISH_SCHEDULE_SLACK`.
    pub fn arm(
        &mut self,
        w_obs: f64,
        w2_obs: f64,
        w_at: f64,
        w2_at: f64,
        grace_period: f64,
        n_slots: usize,
    ) {
        self.safe_steps = 0;
        if n_slots > Self::MAX_SAFE_SLOTS
            || !(w_obs.is_finite()
                && w2_obs.is_finite()
                && w_at.is_finite()
                && w2_at.is_finite()
                && grace_period.is_finite())
            || (w_obs > 0.0 && (w_obs < Self::MIN_SAFE_W_OBS || w2_obs < Self::MIN_SAFE_W2_OBS))
            || w_obs > Self::MAX_SAFE_W_OBS
            || w2_obs > Self::MAX_SAFE_W2_OBS
            || w_at < 0.0
            || w2_at < 0.0
            || w_obs < w_at
            || w2_obs < w2_at
        {
            return;
        }
        let dw0 = w_obs - w_at;
        let dw2_0 = w2_obs - w2_at;
        let n_inc = kish_n(dw0, dw2_0);
        // Upper bound via Titu's lemma on incremental sums `(dw, dw2)`: adding
        // `k` single rows (`w2 = w^2`) increases exact incremental Kish `n` by
        // at most `k`. Keeping `(n_inc + k) <= grace_period * (1 - 1e-5)`
        // leaves >100x headroom above worst-case subtraction rounding.
        let safe_limit = grace_period * (1.0 - 1.0e-5) - n_inc;
        if !safe_limit.is_finite() || safe_limit < 1.0 {
            return;
        }
        let steps = if safe_limit >= Self::MAX_SAFE_STEPS as f64 {
            Self::MAX_SAFE_STEPS
        } else {
            safe_limit as u32
        };

        let w_lo = if w_at == 0.0 && w2_at == 0.0 {
            Self::MIN_SAFE_W
        } else {
            let eps_sum = (n_slots as f64 + Self::MAX_SAFE_STEPS as f64) * f64::EPSILON;
            let min_dw = 1.0e7 * eps_sum * w_obs;
            let min_dw2 = 1.0e7 * eps_sum * w2_obs;
            // `dw2_0` may be 0 for rows whose squares were lost in rounding,
            // and `n_inc` then reads 0 for a count that is not.
            if dw0 > 0.0 && (dw0 < min_dw || dw2_0 < min_dw2) {
                return;
            }
            let lo = min_dw.max(min_dw2.sqrt()).max(Self::MIN_SAFE_W);
            if !lo.is_finite() || lo > Self::MAX_SAFE_W {
                return;
            }
            lo
        };

        self.w_lo = w_lo;
        self.w_hi = Self::MAX_SAFE_W;
        self.safe_steps = steps;
    }
}

impl QoObserver {
    /// Evaluate every midpoint threshold between consecutive sorted slots and
    /// return the highest-merit split candidate, or `None` if fewer than 2
    /// slots exist.
    ///
    /// Computes exact prefix and suffix merges over the observer's own slots
    /// so `{slots <= i - 1} | {slots >= i}` is a symmetric partition with no
    /// subtraction and no inherited pre-split weight leaking onto one side.
    ///
    /// `kish` scores the cuts by [`variance_reduction_kish`] (weights as
    /// importances); without it by [`variance_reduction`] (weights as
    /// counts). Each side's `W2` is the sum of its slots' (a side is a union
    /// of slots), which the candidate carries either way.
    pub fn best_split(&self, min_child_weight: f64, kish: bool) -> Option<QoSplitCandidate> {
        let m = self.slots.len();
        if m < 2 {
            return None;
        }
        let mut suffix_stack = [(TargetVar::default(), 0.0); 64];
        let mut suffix_heap = Vec::new();
        let suffix: &mut [(TargetVar, f64)] = if m <= suffix_stack.len() {
            &mut suffix_stack[..m]
        } else {
            suffix_heap.resize(m, (TargetVar::default(), 0.0));
            &mut suffix_heap
        };
        let mut acc = TargetVar::default();
        let mut acc_w2 = 0.0;
        for i in (0..m).rev() {
            acc = self.slots[i].y_var.add(acc);
            acc_w2 += self.slots[i].w2;
            suffix[i] = (acc, acc_w2);
        }
        let (pre_obs, pre_w2) = suffix[0];
        let pre_pos = pre_obs.n > 0.0;
        let pre_var = if pre_pos {
            if kish {
                reliability_var(&pre_obs, pre_w2)
            } else {
                pre_obs.var()
            }
        } else {
            0.0
        };
        let mut best: Option<QoSplitCandidate> = None;
        let mut left = self.slots[0].y_var;
        let mut left_w2 = self.slots[0].w2;
        let mut prev_x = self.slots[0].x_mean;
        for (k, (&slot, &(right, right_w2))) in self.slots[1..].iter().zip(&suffix[1..]).enumerate()
        {
            let x = slot.x_mean;
            let raw_t = (prev_x + x) / 2.0;
            let threshold = if raw_t.is_finite() {
                raw_t
            } else {
                prev_x * 0.5 + x * 0.5
            };
            if threshold.is_finite() {
                let merit = if !pre_pos {
                    0.0
                } else if kish {
                    if holds_rows(left.n, left_w2, min_child_weight)
                        && holds_rows(right.n, right_w2, min_child_weight)
                    {
                        let mut vr = pre_var;
                        vr -= (left.n / pre_obs.n) * reliability_var(&left, left_w2);
                        vr -= (right.n / pre_obs.n) * reliability_var(&right, right_w2);
                        if vr.is_finite() { vr } else { 0.0 }
                    } else {
                        0.0
                    }
                } else if left.n >= min_child_weight && right.n >= min_child_weight {
                    let mut vr = pre_var;
                    vr -= (left.n / pre_obs.n) * left.var();
                    vr -= (right.n / pre_obs.n) * right.var();
                    if vr.is_finite() { vr } else { 0.0 }
                } else {
                    0.0
                };
                if best.is_none_or(|b| merit > b.merit) {
                    best = Some(QoSplitCandidate {
                        merit,
                        threshold,
                        left,
                        right,
                        left_w2,
                        right_w2,
                        split_pos: k + 1,
                    });
                }
            }
            left = left.add(slot.y_var);
            left_w2 += slot.w2;
            prev_x = x;
        }
        best
    }

    /// A state saved before the slots kept `w2` (schema 72) loads with
    /// `w2 = W`: every row's weight taken as one count, exact at unit weights.
    pub fn seed_w2(&mut self) {
        for s in &mut self.slots {
            s.w2 = s.y_var.n;
        }
    }

    /// Exact packed byte size of this observer (`2 + 48 * len`, plus 9 bytes
    /// when `adaptive` is true for `radius` and `provisional`).
    #[inline]
    pub fn bytes_for(&self, adaptive: bool) -> u64 {
        let hdr = QO_HEADER_BYTES
            + if adaptive {
                QO_ADAPTIVE_HEADER_BYTES
            } else {
                0
            };
        hdr + QO_SLOT_BYTES * self.slots.len() as u64
    }

    /// Structural validity check for `STATE-3` restore.
    pub fn is_valid_mode(&self, max_slots: usize, adaptive: bool) -> bool {
        if self.slots.len() > max_slots {
            return false;
        }
        let exact_points = match (adaptive, self.adaptive) {
            (false, None) => false,
            (false, Some(_)) | (true, None) => return false,
            (true, Some(a)) => {
                if a.provisional {
                    if a.radius != 0.0
                        && !(a.radius.is_finite()
                            && a.radius > 0.0
                            && pow2_floor(a.radius) == a.radius)
                    {
                        return false;
                    }
                    a.radius == 0.0
                } else {
                    if !(a.radius.is_finite() && a.radius > 0.0) {
                        return false;
                    }
                    false
                }
            }
        };
        let mut prev_idx: Option<i64> = None;
        let mut prev_x: Option<f64> = None;
        for s in &self.slots {
            if !s.x_mean.is_finite()
                || !s.y_var.is_valid()
                || s.y_var.n <= 0.0
                || !(s.w2.is_finite() && s.w2 > 0.0)
            {
                return false;
            }
            if exact_points {
                if s.idx != 0 {
                    return false;
                }
                if let Some(px) = prev_x
                    && s.x_mean <= px
                {
                    return false;
                }
                prev_x = Some(s.x_mean);
            } else {
                if let Some(p) = prev_idx
                    && s.idx <= p
                {
                    return false;
                }
                prev_idx = Some(s.idx);
            }
        }
        true
    }
}

#[cfg(test)]
mod guard_tests {
    use super::*;

    /// The rows the guard lets past without a scan, armed at these sums.
    fn let_past(w: f64, w2: f64, w_at: f64, w2_at: f64, n_slots: usize) -> u32 {
        let mut g = ObsKishGuard::default();
        g.arm(w, w2, w_at, w2_at, 200.0, n_slots);
        let mut n = 0;
        while g.consume_safe(1.0, 1.0) {
            n += 1;
        }
        n
    }

    /// From ten rows' sums at a grace period of 200, the guard lets 189 rows
    /// past, up to its limit of slots, and none past it.
    #[test]
    fn the_guard_counts_the_rows_left_below_the_grace_period() {
        assert_eq!(let_past(10.0, 10.0, 0.0, 0.0, 3), 189);
        assert_eq!(let_past(10.0, 10.0, 0.0, 0.0, 65_536), 189);
        assert_eq!(let_past(10.0, 10.0, 0.0, 0.0, 65_537), 0);
    }

    /// A sum that is not finite, or past the range the bound on rounding
    /// holds over, leaves the guard unarmed, each on its own.
    #[test]
    fn a_sum_out_of_range_leaves_the_guard_unarmed() {
        assert_eq!(let_past(10.0, 10.0, f64::NAN, 0.0, 3), 0);
        assert_eq!(let_past(2e140, 4e279, 0.0, 0.0, 3), 0);
        assert_eq!(let_past(1e140, 2e280, 0.0, 0.0, 3), 0);
    }
}

#[cfg(test)]
#[path = "qo_mutant_tests.rs"]
mod counted_tests;

/// Counts the arms that give the same answers as the fast ones beside them,
/// so that a test can tell they were not taken: the rescaling of
/// [`weighted_quantile_scale`], the saturating bucket index, and the search
/// behind the centre probe.
#[cfg(test)]
pub(crate) mod switches {
    thread_local! {
        pub static RESCALES: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        /// Rows [`super::QoObserver::update_w2`] searched for rather than probed.
        pub static SEARCHES: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        /// Rows [`super::slot_index`] sent past its fast arm.
        pub static SLOW_INDEX: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
}

#[cfg(test)]
mod mutant_tests;
