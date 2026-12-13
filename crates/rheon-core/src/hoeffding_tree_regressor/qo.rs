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

/// Packed header bytes per feature observer (slot count `u16`).
pub(crate) const QO_HEADER_BYTES: u64 = 2;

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
        let m_old = self.mean;
        let n = self.n + w;
        self.n = n;
        let ratio = w / n;
        let upd = m_old + ratio * (y - m_old);
        self.mean = if upd.is_finite() {
            upd
        } else {
            m_old * (1.0 - ratio) + y * ratio
        };
        let c = w * (y - m_old) * (y - self.mean);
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
/// side's Kish `n` ([`kish_n`]). At unit weights it is
/// [`variance_reduction`] to the bit.
#[inline]
pub(crate) fn variance_reduction_kish(
    pre: (TargetVar, f64),
    left: (TargetVar, f64),
    right: (TargetVar, f64),
    min_child_weight: f64,
) -> f64 {
    let ((p, pw2), (l, lw2), (r, rw2)) = (pre, left, right);
    if kish_n(l.n, lw2) >= min_child_weight && kish_n(r.n, rw2) >= min_child_weight && p.n > 0.0 {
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
        self.y_var.update(y, w);
        let w2 = self.w2 + w2_row;
        self.w2 = if w2.is_finite() { w2 } else { f64::MAX };
    }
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
}

/// Bounded quantization observer for one feature at an active regression leaf.
///
/// Kept in strictly increasing `idx` order so lookups, nearest-slot folding
/// and split-candidate walks are all deterministic, cache-friendly and
/// allocation-free.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct QoObserver {
    pub slots: Vec<QoSlot>,
}

/// Map `x` to bucket `floor(x / radius)`, saturating cleanly to `i64` bounds.
#[inline]
fn slot_index(x: f64, radius: f64) -> i64 {
    let q = (x / radius).floor();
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

impl QoObserver {
    /// Insert one observation `(x, y, w)` of positive normal weight `w`.
    #[cfg(test)]
    pub fn update(&mut self, x: f64, y: f64, w: f64, radius: f64, max_slots: usize) {
        self.update_w2(x, y, w, w * w, radius, max_slots);
    }

    /// [`Self::update`] for a row whose squared-weight sum is `w2_row`: `w^2`
    /// for one row, `k u^2` for `k` copies of a row at weight `u` (`w = k u`).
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
        let pos = self.slots.partition_point(|s| s.idx < idx);
        if let Some(slot) = self.slots.get_mut(pos)
            && slot.idx == idx
        {
            slot.update(x, y, w, w2_row);
            return;
        }
        if self.slots.len() >= max_slots {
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
            return;
        }
        self.slots.insert(
            pos,
            QoSlot {
                idx,
                x_mean: x,
                y_var: TargetVar {
                    n: w,
                    mean: y,
                    s: 0.0,
                },
                w2: if w2_row.is_finite() { w2_row } else { f64::MAX },
            },
        );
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
    /// IEEE-754 summation rounding across slots) that neither
    /// `n_obs < last_split_attempt` nor
    /// `(n_obs - last_split_attempt) >= grace_period` can hold on this row.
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
    /// `n_obs = kish_n(w_obs, w2_obs) >= last_split_attempt` and
    /// `(n_obs - last_split_attempt) < grace_period`.
    pub fn arm(
        &mut self,
        w_obs: f64,
        w2_obs: f64,
        n_obs: f64,
        last_split_attempt: f64,
        grace_period: f64,
        n_slots: usize,
    ) {
        self.safe_steps = 0;
        if n_slots > Self::MAX_SAFE_SLOTS
            || !(w_obs.is_finite()
                && w2_obs.is_finite()
                && n_obs.is_finite()
                && last_split_attempt.is_finite()
                && grace_period.is_finite())
            || w_obs < Self::MIN_SAFE_W_OBS
            || w2_obs < Self::MIN_SAFE_W2_OBS
            || w_obs > Self::MAX_SAFE_W_OBS
            || w2_obs > Self::MAX_SAFE_W2_OBS
        {
            return;
        }
        // Upper bound via Titu's lemma: adding `k` single rows (`w2 = w^2`)
        // increases exact Kish `n` by at most `k`. Keeping `(n_obs + k)` below
        // `(last + grace_period) * (1 - 1e-8)` leaves >200x margin above
        // worst-case Higham summation error (`< 5e-11`).
        let target = last_split_attempt + grace_period;
        if !target.is_finite() {
            return;
        }
        let safe_limit = target * (1.0 - 1.0e-8) - n_obs;
        if !safe_limit.is_finite() || safe_limit < 1.0 {
            return;
        }
        let steps = if safe_limit >= Self::MAX_SAFE_STEPS as f64 {
            Self::MAX_SAFE_STEPS
        } else {
            safe_limit as u32
        };

        // Lower bound preventing `n_obs_new < last_split_attempt`:
        // - At `last_split_attempt == 0.0`, `kish_n >= 0.0` always holds.
        // - At `last_split_attempt > 0.0`, keeping every row in
        //   `[1e-6 * W0, 1.5 * (W2_0 / W0)]` implies `u = sum(w) / W0 >= 1e-6`
        //   and `sum(w^2) <= 1.5 * u * W2_0`, so exact
        //   `N_new >= N0 * (1 + (0.5u + u^2) / (1 + 1.5u)) > N0 * (1 + 4.99e-7)`,
        //   exceeding worst-case IEEE-754 rounding (`< 5e-11`) by >10,000x.
        let (w_lo, w_hi) = if last_split_attempt == 0.0 {
            (Self::MIN_SAFE_W, Self::MAX_SAFE_W)
        } else {
            let lo = (1.0e-6 * w_obs).max(Self::MIN_SAFE_W);
            let hi = (1.5 * (w2_obs / w_obs)).min(Self::MAX_SAFE_W);
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                return;
            }
            (lo, hi)
        };

        self.w_lo = w_lo;
        self.w_hi = w_hi;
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
        let mut suffix = vec![(TargetVar::default(), 0.0); m];
        let mut acc = TargetVar::default();
        let mut acc_w2 = 0.0;
        for i in (0..m).rev() {
            acc = self.slots[i].y_var.add(acc);
            acc_w2 += self.slots[i].w2;
            suffix[i] = (acc, acc_w2);
        }
        let (pre_obs, pre_w2) = suffix[0];
        let mut best: Option<QoSplitCandidate> = None;
        let mut left = self.slots[0].y_var;
        let mut left_w2 = self.slots[0].w2;
        let mut prev_x = self.slots[0].x_mean;
        for (&slot, &(right, right_w2)) in self.slots[1..].iter().zip(&suffix[1..]) {
            let x = slot.x_mean;
            let raw_t = (prev_x + x) / 2.0;
            let threshold = if raw_t.is_finite() {
                raw_t
            } else {
                prev_x * 0.5 + x * 0.5
            };
            if threshold.is_finite() {
                let merit = if kish {
                    variance_reduction_kish(
                        (pre_obs, pre_w2),
                        (left, left_w2),
                        (right, right_w2),
                        min_child_weight,
                    )
                } else {
                    variance_reduction(pre_obs, left, right, min_child_weight)
                };
                if best.is_none_or(|b| merit > b.merit) {
                    best = Some(QoSplitCandidate {
                        merit,
                        threshold,
                        left,
                        right,
                        left_w2,
                        right_w2,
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

    /// Exact packed byte size of this observer (`2 + 48 * len`).
    #[inline]
    pub fn bytes(&self) -> u64 {
        QO_HEADER_BYTES + QO_SLOT_BYTES * self.slots.len() as u64
    }

    /// Structural validity check for `STATE-3` restore.
    pub fn is_valid(&self, max_slots: usize) -> bool {
        if self.slots.len() > max_slots {
            return false;
        }
        let mut prev_idx: Option<i64> = None;
        for s in &self.slots {
            if let Some(p) = prev_idx
                && s.idx <= p
            {
                return false;
            }
            prev_idx = Some(s.idx);
            if !s.x_mean.is_finite()
                || !s.y_var.is_valid()
                || s.y_var.n <= 0.0
                || !(s.w2.is_finite() && s.w2 > 0.0)
            {
                return false;
            }
        }
        true
    }
}
