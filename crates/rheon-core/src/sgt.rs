//! Stochastic Gradient Trees (`SgtClassifier` and `SgtRegressor`, Gouk,
//! Pfahringer and Frank 2019; Mastelini and de Carvalho 2021): incremental
//! second-order gradient trees that directly minimize a twice-differentiable
//! loss via Newton leaf updates, bounded dynamic quantization observers, exact
//! Chan-Pébay prefix/suffix variance-covariance evaluation, one-sided
//! `F(1, W - 1)` split tests, and strict per-group packed byte caps.
//!
//! ## Second-order split and update equations
//!
//! At a leaf holding raw score `f_hat`, each arriving observation yields exact
//! first and second loss derivatives `(g, h)`:
//! - Squared error (`SgtRegressor`): `g = f_hat - y`, `h = 1`.
//! - Binary log-loss (`SgtClassifier`, `C = 2`): `p = sigmoid(f_hat)`,
//!   `g = p - y`, `h = p (1 - p)`.
//! - Softmax cross-entropy (`SgtClassifier`, `C > 2`): `C` per-class logit
//!   trees with `p_c = softmax(f)_c`, `g_c = p_c - 1[c = y]`,
//!   `h_c = p_c (1 - p_c)`.
//!
//! For any candidate partition with weighted gradient/Hessian moments
//! `(W, mean_g, mean_h, S_g, S_h, C_gh)`, the regularized Newton step is
//! `delta = -mean_g / (mean_h + lambda)`. The expected per-row second-order
//! loss change and its sum of squared deviations are:
//! ```text
//! mu_dL = delta * mean_g + 0.5 * delta^2 * mean_h
//! S_dL  = max(0, delta^2 * S_g + 0.25 * delta^4 * S_h + delta^3 * C_gh)
//! ```
//! Candidate binary splits merge left and right `(W, mu_dL, S_dL)` via Chan's
//! parallel variance formula without subtraction, add the split penalty
//! `2 * gamma / W` consistently before ranking, and test `mu_pen < 0` with the
//! exact one-sided `F_{1, W - 1}` survival probability `f_sf(W * mu^2 / var, 1,
//! W - 1) < delta`. Null splits update `f_hat <- f_hat + delta_0` and reset
//! both leaf statistics and `last_split_attempt_at`.

use serde::{Deserialize, Serialize};

use crate::clock_span::check_max_state_bytes;
use crate::hoeffding_tree_regressor::qo::{
    DEFAULT_RADIUS_SPAN_SD, TargetVar, abs_diff_finite, pow2_floor, pow2_nearest,
    safe_radius_floor, slot_index,
};
use crate::model::check_min_weight;
use crate::special::f_sf;

pub mod classifier;
pub mod regressor;

pub use classifier::{SgtClassifier, SgtClassifierCfg};
pub use regressor::{SgtRegressor, SgtRegressorCfg};

/// Packed tree header bytes (`labeled_weight`, `n_splits`, `n_node_updates`,
/// `root`).
pub(crate) const SGT_TREE_HEADER_BYTES: u64 = 32;
/// Packed branch bytes (`feature: u32`, `threshold: f64`, `left: i32`, `right: i32`).
pub(crate) const SGT_BRANCH_BYTES: u64 = 20;
/// Packed fixed leaf bytes (`prediction`, `last_split_attempt_at`,
/// `GradHessStats` 48 B, `depth: u16`, `active: bool` -> 67 B).
pub(crate) const SGT_LEAF_FIXED_BYTES: u64 = 67;
/// Packed header bytes per feature dynamic QO observer (`radius: f64` +
/// `TargetVar` 24 B + `len: u16` -> 34 B).
pub(crate) const SGT_OBS_HEADER_BYTES: u64 = 34;
/// Packed bytes per dynamic QO bin (`idx: i64` 8 + `x_mean: f64` 8 +
/// `GradHessStats` 48 = 64 B).
pub(crate) const SGT_SLOT_BYTES: u64 = 64;
/// Default effective depth ceiling when `max_depth` is `None`.
pub(crate) const DEFAULT_MAX_DEPTH: usize = u16::MAX as usize;
/// Lower floor on adapted child quantization radii under explicit fixed `radius`
/// to avoid `x / radius` saturating on near-constant features.
const MIN_ADAPTED_RADIUS: f64 = 1e-12;

#[inline]
fn is_false(b: &bool) -> bool {
    !*b
}

/// Packed structural bytes of one SGT tree (excluding active feature
/// observers, including per-leaf `radii` vector of length `k`).
pub fn sgt_tree_struct_bytes(n_features: usize, n_leaves: usize, n_branches: usize) -> u64 {
    let leaf_b = SGT_LEAF_FIXED_BYTES.saturating_add(8u64.saturating_mul(n_features as u64));
    SGT_TREE_HEADER_BYTES
        .saturating_add(SGT_BRANCH_BYTES.saturating_mul(n_branches as u64))
        .saturating_add(leaf_b.saturating_mul(n_leaves as u64))
}

/// Packed worst-case observer byte reserve for one active SGT leaf across
/// `n_features` features and `max_bins` bins per feature.
pub fn sgt_obs_reserve(n_features: usize, max_bins: usize) -> u64 {
    let per_feat =
        SGT_OBS_HEADER_BYTES.saturating_add(SGT_SLOT_BYTES.saturating_mul(max_bins as u64));
    per_feat.saturating_mul(n_features as u64)
}

/// Exact online weighted first and second gradient/Hessian moments
/// `(W, mean_g, S_g, mean_h, S_h, C_gh)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct GradHessStats {
    /// Accumulated positive weight `W`.
    pub n: f64,
    /// Weighted mean gradient.
    pub g_mean: f64,
    /// Weighted sum of squared gradient deviations.
    pub g_s: f64,
    /// Weighted mean Hessian.
    pub h_mean: f64,
    /// Weighted sum of squared Hessian deviations.
    pub h_s: f64,
    /// Weighted sum of cross deviations `(g - g_mean)(h - h_mean)`.
    pub gh_c: f64,
}

impl GradHessStats {
    /// Update with one observation `(g, h, w)` of positive finite weight `w`.
    #[inline]
    pub fn update(&mut self, g: f64, h: f64, w: f64) {
        if !(g.is_finite() && h.is_finite() && w.is_finite() && w >= f64::MIN_POSITIVE) {
            return;
        }
        let n_new = self.n + w;
        if !n_new.is_finite() || n_new <= 0.0 {
            return;
        }
        if self.n == 0.0 {
            self.n = w;
            self.g_mean = g;
            self.h_mean = h;
            self.g_s = 0.0;
            self.h_s = 0.0;
            self.gh_c = 0.0;
            return;
        }
        let ratio = w / n_new;
        let dg_old = g - self.g_mean;
        let dh_old = h - self.h_mean;
        let g_upd = self.g_mean + ratio * dg_old;
        let h_upd = self.h_mean + ratio * dh_old;
        self.g_mean = if g_upd.is_finite() {
            g_upd
        } else {
            self.g_mean * (1.0 - ratio) + g * ratio
        };
        self.h_mean = if h_upd.is_finite() {
            h_upd
        } else {
            self.h_mean * (1.0 - ratio) + h * ratio
        };
        let dg_new = g - self.g_mean;
        let dh_new = h - self.h_mean;

        let inc_g = w * dg_old * dg_new;
        if inc_g.is_finite() && inc_g > 0.0 {
            let ns = self.g_s + inc_g;
            self.g_s = if ns.is_finite() { ns } else { f64::MAX };
        }
        let inc_h = w * dh_old * dh_new;
        if inc_h.is_finite() && inc_h > 0.0 {
            let ns = self.h_s + inc_h;
            self.h_s = if ns.is_finite() { ns } else { f64::MAX };
        }
        let inc_c = w * dg_old * dh_new;
        if inc_c.is_finite() {
            let nc = self.gh_c + inc_c;
            if nc.is_finite() {
                self.gh_c = nc;
            }
        }
        self.n = n_new;
    }

    /// Combine two disjoint gradient/Hessian summaries via Chan-Pébay parallel
    /// merge with zero subtraction.
    #[inline]
    pub fn merge(self, b: Self) -> Self {
        if b.n <= 0.0 {
            return self;
        }
        if self.n <= 0.0 {
            return b;
        }
        let n = self.n + b.n;
        if !n.is_finite() {
            return self;
        }
        let dg = b.g_mean - self.g_mean;
        let dh = b.h_mean - self.h_mean;
        let raw_fac = (self.n * b.n) / n;
        let fac = if raw_fac.is_finite() {
            raw_fac
        } else {
            (self.n / n) * b.n
        };
        let g_mean = {
            let raw = (self.n * self.g_mean + b.n * b.g_mean) / n;
            if raw.is_finite() {
                raw
            } else {
                (self.n / n) * self.g_mean + (b.n / n) * b.g_mean
            }
        };
        let h_mean = {
            let raw = (self.n * self.h_mean + b.n * b.h_mean) / n;
            if raw.is_finite() {
                raw
            } else {
                (self.n / n) * self.h_mean + (b.n / n) * b.h_mean
            }
        };
        let cg = fac * dg * dg;
        let g_s = {
            let raw = self.g_s + b.g_s + if cg.is_finite() { cg } else { f64::MAX };
            if raw.is_finite() { raw } else { f64::MAX }
        };
        let ch = fac * dh * dh;
        let h_s = {
            let raw = self.h_s + b.h_s + if ch.is_finite() { ch } else { f64::MAX };
            if raw.is_finite() { raw } else { f64::MAX }
        };
        let cc = fac * dg * dh;
        let gh_c = {
            let raw = self.gh_c + b.gh_c + if cc.is_finite() { cc } else { 0.0 };
            if raw.is_finite() { raw } else { 0.0 }
        };
        Self {
            n,
            g_mean,
            g_s,
            h_mean,
            h_s,
            gh_c,
        }
    }

    /// Optimal regularized Newton shift `-mean_g / (mean_h + lambda)`.
    #[inline]
    pub fn delta_pred(&self, lambda: f64) -> f64 {
        let denom = self.h_mean.max(0.0) + lambda + f64::MIN_POSITIVE;
        let d = -self.g_mean / denom;
        if d.is_finite() { d } else { 0.0 }
    }

    /// Expected per-row second-order loss change `(W, mu_dL, S_dL)` for shift
    /// `delta`, returned as a [`TargetVar`] so disjoint children merge cleanly
    /// via Chan's parallel variance formula.
    #[inline]
    pub(crate) fn delta_loss_var(&self, delta: f64) -> TargetVar {
        if self.n <= 0.0 || !delta.is_finite() {
            return TargetVar::default();
        }
        let d2 = delta * delta;
        let mean = delta * self.g_mean + 0.5 * d2 * self.h_mean;
        if !mean.is_finite() {
            return TargetVar::default();
        }
        let s_raw = d2 * self.g_s + 0.25 * (d2 * d2) * self.h_s + (d2 * delta) * self.gh_c;
        let s = if s_raw.is_finite() && s_raw > 0.0 {
            s_raw
        } else {
            0.0
        };
        TargetVar { n: self.n, mean, s }
    }

    /// Expected per-row second-order loss change `(mean, sample_variance)` for
    /// shift `delta`.
    #[inline]
    pub fn delta_loss_mean_var(&self, delta: f64) -> (f64, f64) {
        let tv = self.delta_loss_var(delta);
        (tv.mean, tv.var())
    }

    #[inline]
    pub fn is_valid(&self) -> bool {
        self.n.is_finite()
            && self.n >= 0.0
            && self.g_mean.is_finite()
            && self.g_s.is_finite()
            && self.g_s >= 0.0
            && self.h_mean.is_finite()
            && self.h_s.is_finite()
            && self.h_s >= 0.0
            && self.gh_c.is_finite()
    }
}

/// One quantization bucket for a single feature inside an active SGT leaf.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct SgtQoSlot {
    idx: i64,
    x_mean: f64,
    gh: GradHessStats,
}

impl SgtQoSlot {
    #[inline]
    fn update(&mut self, x: f64, g: f64, h: f64, w: f64) {
        let n_new = self.gh.n + w;
        if n_new.is_finite() && n_new > 0.0 {
            let ratio = w / n_new;
            let upd = self.x_mean + ratio * (x - self.x_mean);
            self.x_mean = if upd.is_finite() {
                upd
            } else {
                self.x_mean * (1.0 - ratio) + x * ratio
            };
        }
        self.gh.update(g, h, w);
    }

    #[inline]
    fn merge(self, b: Self) -> Self {
        let n_a = self.gh.n;
        let n_b = b.gh.n;
        let n = n_a + n_b;
        let x_mean = if n > 0.0 && n.is_finite() {
            let raw = (n_a * self.x_mean + n_b * b.x_mean) / n;
            if raw.is_finite() {
                raw
            } else {
                (n_a / n) * self.x_mean + (n_b / n) * b.x_mean
            }
        } else {
            self.x_mean
        };
        Self {
            idx: self.idx,
            x_mean,
            gh: self.gh.merge(b.gh),
        }
    }
}

fn merge_adjacent_sgt_slots(slots: &mut Vec<SgtQoSlot>) {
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

fn sgt_slots_x_sd(slots: &[SgtQoSlot]) -> Option<f64> {
    if slots.len() < 2 {
        return None;
    }
    let max_abs = slots.iter().map(|s| s.x_mean.abs()).fold(0.0_f64, f64::max);
    if !(max_abs.is_finite() && max_abs > 0.0) {
        return None;
    }
    let scale = pow2_floor(max_abs);
    let mut tv = TargetVar::default();
    for s in slots {
        tv.update(s.x_mean / scale, s.gh.n);
    }
    let v = tv.var();
    let sd = (v > 0.0 && v.is_finite()).then(|| v.sqrt() * scale)?;
    (sd > 0.0 && sd.is_finite()).then_some(sd)
}

#[inline]
fn sgt_new_slot(idx: i64, x: f64, g: f64, h: f64, w: f64) -> SgtQoSlot {
    let mut gh = GradHessStats::default();
    gh.update(g, h, w);
    SgtQoSlot { idx, x_mean: x, gh }
}

/// Best candidate binary split evaluated by one feature's [`SgtQoObserver`].
#[derive(Debug, Clone, Copy)]
struct SgtSplitCandidate {
    /// Penalized expected loss change `mu_raw + 2 * gamma / W` (lower is better).
    loss_mean: f64,
    /// Variance of per-row loss change across the partition.
    loss_var: f64,
    /// Threshold `x_f <= threshold` (left) vs `x_f > threshold` (right).
    threshold: f64,
    /// Regularized Newton update for the left child.
    left_delta: f64,
    /// Regularized Newton update for the right child.
    right_delta: f64,
    /// Slot partition index (`slots[..split_pos]` left, `slots[split_pos..]` right).
    split_pos: usize,
}

/// Bounded dynamic quantization observer for one feature inside an SGT leaf.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct SgtQoObserver {
    radius: f64,
    feat_stats: TargetVar,
    slots: Vec<SgtQoSlot>,
    /// `true` while awaiting the leaf's first split/update attempt under
    /// adaptive root sizing (`radius == 0.0`: exact-points phase; `radius > 0`:
    /// dyadic provisional grid).
    #[serde(default, skip_serializing_if = "is_false")]
    provisional: bool,
}

impl SgtQoObserver {
    fn new(radius: f64) -> Self {
        if radius.is_finite() && radius > 0.0 {
            Self {
                radius,
                feat_stats: TargetVar::default(),
                slots: Vec::new(),
                provisional: false,
            }
        } else {
            Self {
                radius: 0.0,
                feat_stats: TargetVar::default(),
                slots: Vec::new(),
                provisional: true,
            }
        }
    }

    #[inline]
    fn merge_nearest(&mut self, pos: usize, idx: i64, x: f64, g: f64, h: f64, w: f64) {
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
        self.slots[target].update(x, g, h, w);
    }

    fn update(&mut self, x: f64, g: f64, h: f64, w: f64, max_bins: usize) {
        self.feat_stats.update(x, w);
        if self.provisional {
            self.update_provisional(x, g, h, w, max_bins);
            return;
        }
        let idx = slot_index(x, self.radius);
        let pos = self.slots.partition_point(|s| s.idx < idx);
        if let Some(slot) = self.slots.get_mut(pos)
            && slot.idx == idx
        {
            slot.update(x, g, h, w);
            return;
        }
        if self.slots.len() >= max_bins {
            self.merge_nearest(pos, idx, x, g, h, w);
            return;
        }
        self.slots.insert(pos, sgt_new_slot(idx, x, g, h, w));
    }

    fn update_provisional(&mut self, x: f64, g: f64, h: f64, w: f64, max_bins: usize) {
        if self.radius == 0.0 {
            let pos = self.slots.partition_point(|s| s.x_mean < x);
            if let Some(slot) = self.slots.get_mut(pos)
                && slot.x_mean == x
            {
                slot.update(x, g, h, w);
                return;
            }
            if self.slots.len() < max_bins {
                self.slots.insert(pos, sgt_new_slot(0, x, g, h, w));
                return;
            }
            self.promote_exact_to_dyadic(pos, x, g, h, w, max_bins);
            return;
        }
        let r_need = safe_radius_floor(x.abs());
        if r_need > self.radius {
            self.coarsen_dyadic_to(r_need);
        }
        let idx = slot_index(x, self.radius);
        let pos = self.slots.partition_point(|s| s.idx < idx);
        if let Some(slot) = self.slots.get_mut(pos)
            && slot.idx == idx
        {
            slot.update(x, g, h, w);
            return;
        }
        if self.slots.len() < max_bins {
            self.slots.insert(pos, sgt_new_slot(idx, x, g, h, w));
            return;
        }
        self.coarsen_dyadic_and_insert(x, g, h, w, max_bins);
    }

    #[cold]
    #[inline(never)]
    fn promote_exact_to_dyadic(
        &mut self,
        pos: usize,
        x: f64,
        g: f64,
        h: f64,
        w: f64,
        max_bins: usize,
    ) {
        let mut all = Vec::with_capacity(self.slots.len() + 1);
        all.extend_from_slice(&self.slots[..pos]);
        all.push(sgt_new_slot(0, x, g, h, w));
        all.extend_from_slice(&self.slots[pos..]);

        let mut min_gap = f64::INFINITY;
        for pair in all.windows(2) {
            let d = abs_diff_finite(pair[0].x_mean, pair[1].x_mean);
            if d > 0.0 && d < min_gap {
                min_gap = d;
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
        merge_adjacent_sgt_slots(&mut all);

        while all.len() > max_bins {
            let next_r = r * 2.0;
            if !next_r.is_finite() {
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
            merge_adjacent_sgt_slots(&mut all);
        }
        self.slots = all;
        self.radius = r;
    }

    #[cold]
    #[inline(never)]
    fn coarsen_dyadic_to(&mut self, target_pow2: f64) {
        while self.radius < target_pow2 {
            let next_r = self.radius * 2.0;
            if !next_r.is_finite() {
                break;
            }
            self.radius = next_r;
            for s in &mut self.slots {
                s.idx >>= 1;
            }
            merge_adjacent_sgt_slots(&mut self.slots);
        }
    }

    #[cold]
    #[inline(never)]
    fn coarsen_dyadic_and_insert(&mut self, x: f64, g: f64, h: f64, w: f64, max_bins: usize) {
        loop {
            let next_r = self.radius * 2.0;
            if !next_r.is_finite() {
                let idx = slot_index(x, self.radius);
                let pos = self.slots.partition_point(|s| s.idx < idx);
                self.merge_nearest(pos, idx, x, g, h, w);
                return;
            }
            self.radius = next_r;
            for s in &mut self.slots {
                s.idx >>= 1;
            }
            merge_adjacent_sgt_slots(&mut self.slots);
            let idx = slot_index(x, self.radius);
            let pos = self.slots.partition_point(|s| s.idx < idx);
            if let Some(slot) = self.slots.get_mut(pos)
                && slot.idx == idx
            {
                slot.update(x, g, h, w);
                return;
            }
            if self.slots.len() < max_bins {
                self.slots.insert(pos, sgt_new_slot(idx, x, g, h, w));
                return;
            }
        }
    }

    fn freeze_if_provisional(&mut self, max_bins: usize, c: f64) {
        if !self.provisional || self.slots.len() < 2 {
            return;
        }
        if self.radius == 0.0 {
            let first_x = self.slots.first().unwrap().x_mean;
            let last_x = self.slots.last().unwrap().x_mean;
            let r_floor = safe_radius_floor(first_x.abs().max(last_x.abs()));
            let mut r = match sgt_slots_x_sd(&self.slots) {
                Some(sd) => {
                    let raw = c * sd;
                    if raw.is_finite() && raw > 0.0 {
                        raw.max(r_floor)
                    } else {
                        (abs_diff_finite(first_x, last_x) / (max_bins as f64)).max(r_floor)
                    }
                }
                None => (abs_diff_finite(first_x, last_x) / (max_bins as f64)).max(r_floor),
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
            merge_adjacent_sgt_slots(&mut self.slots);
            self.radius = r;
            self.provisional = false;
            return;
        }
        if let Some(sd) = sgt_slots_x_sd(&self.slots) {
            let target = c * sd;
            if target.is_finite() && target > 0.0 {
                let r_want = pow2_nearest(target);
                while self.radius < r_want {
                    let next_r = self.radius * 2.0;
                    if !next_r.is_finite() {
                        break;
                    }
                    if (self.slots.first().unwrap().idx >> 1)
                        == (self.slots.last().unwrap().idx >> 1)
                    {
                        break;
                    }
                    self.radius = next_r;
                    for s in &mut self.slots {
                        s.idx >>= 1;
                    }
                    merge_adjacent_sgt_slots(&mut self.slots);
                }
            }
        }
        self.provisional = false;
    }

    /// Adaptive child radius `c * sd` computed from a slice of parent bins
    /// (`0.0` when fewer than 2 bins exist or spread is zero, so the child
    /// starts provisional).
    fn child_radius_from_slice(slots: &[SgtQoSlot], c: f64) -> f64 {
        let Some(sd) = sgt_slots_x_sd(slots) else {
            return 0.0;
        };
        let first_x = slots.first().unwrap().x_mean;
        let last_x = slots.last().unwrap().x_mean;
        let r_floor = safe_radius_floor(first_x.abs().max(last_x.abs()));
        let raw = c * sd;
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

    /// Adapted quantization radius for child leaves under explicit fixed
    /// `radius` (`std_prop * std(x)` when positive and finite, otherwise keeps
    /// current `radius`).
    #[inline]
    fn child_radius_fixed(&self, std_prop: f64) -> f64 {
        if std_prop > 0.0 {
            let v = self.feat_stats.var();
            if v > 0.0 && v.is_finite() {
                let r = std_prop * v.sqrt();
                if r.is_finite() && r >= MIN_ADAPTED_RADIUS {
                    return r;
                }
            }
        }
        self.radius
    }

    /// Evaluate every midpoint threshold between consecutive sorted bins using
    /// exact prefix/suffix Chan-Pébay merges (no subtraction).
    fn best_split(&self, lambda: f64, gamma: f64) -> Option<SgtSplitCandidate> {
        let m = self.slots.len();
        if m < 2 {
            return None;
        }
        let mut suffix = vec![GradHessStats::default(); m];
        let mut acc = GradHessStats::default();
        for i in (0..m).rev() {
            acc = self.slots[i].gh.merge(acc);
            suffix[i] = acc;
        }
        let total_w = suffix[0].n;
        if !(total_w.is_finite() && total_w > 1.0) {
            return None;
        }
        let penalty = 2.0 * gamma / total_w;
        let mut best: Option<SgtSplitCandidate> = None;
        let mut left = self.slots[0].gh;
        let mut prev_idx = self.slots[0].idx;
        let mut prev_x = self.slots[0].x_mean;

        for (k, (slot, &right)) in self.slots[1..].iter().zip(&suffix[1..]).enumerate() {
            let x = slot.x_mean;
            // Use the exact DynamicQuantizer upper bin boundary `radius * (prev_idx + 1)`
            // whenever the two consecutive slot means lie cleanly on opposite sides of it
            // (matching Mastelini & de Carvalho 2021 without finite-sample mean jitter),
            // falling back to the mean midpoint if `max_bins` merging crossed the edge.
            let edge = self.radius * ((prev_idx as f64) + 1.0);
            let threshold = if edge.is_finite() && prev_x <= edge && edge < x {
                edge
            } else {
                let raw_t = (prev_x + x) * 0.5;
                if raw_t.is_finite() {
                    raw_t
                } else {
                    prev_x * 0.5 + x * 0.5
                }
            };
            if threshold.is_finite() && left.n > 0.0 && right.n > 0.0 {
                let l_delta = left.delta_pred(lambda);
                let r_delta = right.delta_pred(lambda);
                let l_dl = left.delta_loss_var(l_delta);
                let r_dl = right.delta_loss_var(r_delta);
                let all_dl = l_dl.add(r_dl);
                let penalized_mean = all_dl.mean + penalty;
                let loss_var = all_dl.var();
                if penalized_mean.is_finite()
                    && loss_var.is_finite()
                    && best.is_none_or(|b| penalized_mean < b.loss_mean)
                {
                    best = Some(SgtSplitCandidate {
                        loss_mean: penalized_mean,
                        loss_var,
                        threshold,
                        left_delta: l_delta,
                        right_delta: r_delta,
                        split_pos: k + 1,
                    });
                }
            }
            left = left.merge(slot.gh);
            prev_idx = slot.idx;
            prev_x = x;
        }
        best
    }

    #[inline]
    fn bytes(&self) -> u64 {
        SGT_OBS_HEADER_BYTES.saturating_add(SGT_SLOT_BYTES.saturating_mul(self.slots.len() as u64))
    }

    fn is_valid_mode(&self, max_bins: usize, adaptive: bool) -> bool {
        if !self.feat_stats.is_valid() || self.slots.len() > max_bins {
            return false;
        }
        if !adaptive {
            if self.provisional || !(self.radius.is_finite() && self.radius > 0.0) {
                return false;
            }
        } else if self.provisional {
            if self.radius != 0.0
                && !(self.radius.is_finite()
                    && self.radius > 0.0
                    && pow2_floor(self.radius) == self.radius)
            {
                return false;
            }
        } else if !(self.radius.is_finite() && self.radius > 0.0) {
            return false;
        }
        let exact_points = adaptive && self.provisional && self.radius == 0.0;
        let mut prev_idx: Option<i64> = None;
        let mut prev_x: Option<f64> = None;
        for s in &self.slots {
            if !(s.x_mean.is_finite() && s.gh.is_valid() && s.gh.n > 0.0) {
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

/// Parameters controlling a single [`SgtTree`]'s splitting and quantization.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SgtTreeParams {
    pub n_features: usize,
    pub delta: f64,
    pub grace_period: f64,
    pub init_pred: f64,
    pub max_depth: usize,
    pub lambda: f64,
    pub gamma: f64,
    pub radius: Option<f64>,
    pub std_prop: f64,
    pub max_bins: usize,
}

impl SgtTreeParams {
    #[inline]
    fn adaptive_c(self) -> f64 {
        if self.std_prop > 0.0 {
            self.std_prop
        } else {
            DEFAULT_RADIUS_SPAN_SD / (self.max_bins as f64)
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct SgtBranch {
    feature: u32,
    threshold: f64,
    left: i32,
    right: i32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct SgtLeaf {
    prediction: f64,
    last_split_attempt_at: f64,
    stats: GradHessStats,
    radii: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    observers: Vec<SgtQoObserver>,
    depth: u16,
    active: bool,
}

impl SgtLeaf {
    fn new(prediction: f64, depth: u16, radii: Vec<f64>, active: bool) -> Self {
        let observers = if active {
            radii.iter().map(|&r| SgtQoObserver::new(r)).collect()
        } else {
            Vec::new()
        };
        Self {
            prediction,
            last_split_attempt_at: 0.0,
            stats: GradHessStats::default(),
            radii,
            observers,
            depth,
            active,
        }
    }

    fn reset_after_update(&mut self, p: SgtTreeParams) {
        if self.active {
            if p.radius.is_none() {
                let c = p.adaptive_c();
                for (r, obs) in self.radii.iter_mut().zip(&self.observers) {
                    let next_r = SgtQoObserver::child_radius_from_slice(&obs.slots, c);
                    *r = if next_r > 0.0 { next_r } else { obs.radius };
                }
            } else {
                for (r, obs) in self.radii.iter_mut().zip(&self.observers) {
                    *r = obs.child_radius_fixed(p.std_prop);
                }
            }
            self.observers = self.radii.iter().map(|&r| SgtQoObserver::new(r)).collect();
        }
        self.stats = GradHessStats::default();
        self.last_split_attempt_at = 0.0;
    }

    fn deactivate(&mut self) {
        self.active = false;
        self.observers.clear();
        self.observers.shrink_to_fit();
    }

    /// Promise score for cap-enforcement ranking: higher gradient scatter means
    /// higher potential loss reduction from splitting.
    #[inline]
    fn promise(&self) -> f64 {
        self.stats.g_s
    }

    fn obs_bytes(&self) -> u64 {
        self.observers
            .iter()
            .fold(0u64, |acc, o| acc.saturating_add(o.bytes()))
    }
}

/// Single incremental Stochastic Gradient Tree (arena of branches and leaves).
///
/// Negative child indices encode leaves (`-(idx + 1)`); non-negative indices
/// encode internal branches (`idx`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct SgtTree {
    root: i32,
    branches: Vec<SgtBranch>,
    leaves: Vec<SgtLeaf>,
    n_splits: u64,
    n_node_updates: u64,
}

impl SgtTree {
    pub fn new(p: SgtTreeParams) -> Self {
        let init_r = p.radius.unwrap_or(0.0);
        let radii = vec![init_r; p.n_features];
        Self {
            root: -1,
            branches: Vec::new(),
            leaves: vec![SgtLeaf::new(p.init_pred, 0, radii, true)],
            n_splits: 0,
            n_node_updates: 0,
        }
    }

    #[inline]
    pub fn n_leaves(&self) -> usize {
        self.leaves.len()
    }

    #[inline]
    pub fn n_branches(&self) -> usize {
        self.branches.len()
    }

    #[inline]
    pub fn n_splits(&self) -> u64 {
        self.n_splits
    }

    #[inline]
    pub fn n_node_updates(&self) -> u64 {
        self.n_node_updates
    }

    #[inline]
    pub fn active_leaves(&self) -> usize {
        self.leaves.iter().filter(|l| l.active).count()
    }

    /// Traverse from root to the matching leaf, returning `(leaf_idx, parent_branch, went_left)`.
    #[inline]
    fn route(&self, x: &[f64]) -> (usize, Option<(usize, bool)>) {
        let mut cur = self.root;
        let mut parent = None;
        while cur >= 0 {
            let bi = cur as usize;
            let b = &self.branches[bi];
            let left = x[b.feature as usize] <= b.threshold;
            parent = Some((bi, left));
            cur = if left { b.left } else { b.right };
        }
        ((-cur - 1) as usize, parent)
    }

    /// Raw score predicted at the leaf covering `x`.
    #[inline]
    pub fn predict_raw(&self, x: &[f64]) -> f64 {
        let (li, _) = self.route(x);
        self.leaves[li].prediction
    }

    /// Update the leaf covering `x` with prequential derivatives `(g, h, w)`
    /// and attempt a Newton update or binary split once `grace_period` weight
    /// has accumulated.
    pub fn update_with_grad_hess(
        &mut self,
        x: &[f64],
        g: f64,
        h: f64,
        w: f64,
        p: SgtTreeParams,
        budget: u64,
    ) {
        let (li, parent) = self.route(x);
        {
            let leaf = &mut self.leaves[li];
            leaf.stats.update(g, h, w);
            if leaf.active {
                for (obs, &xj) in leaf.observers.iter_mut().zip(x) {
                    obs.update(xj, g, h, w, p.max_bins);
                }
            }
            if leaf.stats.n - leaf.last_split_attempt_at < p.grace_period {
                return;
            }
            leaf.last_split_attempt_at = leaf.stats.n;
        }

        // 1. Evaluate null split (in-place Newton prediction update).
        let (total_w, null_delta, null_mean, null_var, can_split_struct) = {
            let leaf = &self.leaves[li];
            let tw = leaf.stats.n;
            let nd = leaf.stats.delta_pred(p.lambda);
            let dl = leaf.stats.delta_loss_var(nd);
            let next_struct =
                sgt_tree_struct_bytes(p.n_features, self.leaves.len() + 1, self.branches.len() + 1);
            let can_struct = leaf.active
                && (leaf.depth as usize) < p.max_depth
                && next_struct <= budget
                && self.leaves.len() < (i32::MAX as usize) - 1
                && self.branches.len() < (i32::MAX as usize) - 1;
            (tw, nd, dl.mean, dl.var(), can_struct)
        };

        if !(total_w.is_finite() && total_w > 1.0) {
            return;
        }

        // 2. Freeze provisional adaptive root observers, then evaluate binary
        //    feature splits if active and under depth & memory cap.
        let adaptive = p.radius.is_none();
        if adaptive && self.leaves[li].active {
            let c = p.adaptive_c();
            let leaf = &mut self.leaves[li];
            for (r, obs) in leaf.radii.iter_mut().zip(&mut leaf.observers) {
                obs.freeze_if_provisional(p.max_bins, c);
                *r = obs.radius;
            }
        }
        let mut best_feature_split: Option<(usize, SgtSplitCandidate)> = None;
        if can_split_struct {
            let leaf = &self.leaves[li];
            for (fi, obs) in leaf.observers.iter().enumerate() {
                if adaptive && obs.provisional {
                    continue;
                }
                if let Some(cand) = obs.best_split(p.lambda, p.gamma)
                    && best_feature_split.is_none_or(|(_, b)| cand.loss_mean < b.loss_mean)
                {
                    best_feature_split = Some((fi, cand));
                }
            }
        }

        // 3. Pick whichever option achieves strictly lower penalized expected loss.
        let (chosen_split, loss_mean, loss_var) = match best_feature_split {
            Some((fi, cand)) if cand.loss_mean < null_mean => {
                (Some((fi, cand)), cand.loss_mean, cand.loss_var)
            }
            _ => (None, null_mean, null_var),
        };

        // 4. One-sided F_{1, W - 1} significance test for H_1: E[delta L] < 0.
        if !(loss_mean.is_finite() && loss_mean < 0.0) {
            return;
        }
        let p_val = if loss_var > 0.0 && loss_var.is_finite() {
            let f_stat = total_w * (loss_mean * loss_mean) / loss_var;
            if f_stat.is_finite() {
                f_sf(f_stat, 1.0, total_w - 1.0)
            } else {
                0.0
            }
        } else {
            // Zero variance with strictly negative expected loss change on W > 1 rows.
            0.0
        };
        if !(p_val.is_finite() && p_val < p.delta) {
            return;
        }

        // 5. Apply null split (in-place Newton update) or binary split.
        let Some((feat, cand)) = chosen_split else {
            let leaf = &mut self.leaves[li];
            let new_pred = leaf.prediction + null_delta;
            if new_pred.is_finite() {
                leaf.prediction = new_pred;
            }
            leaf.reset_after_update(p);
            self.n_node_updates += 1;
            return;
        };

        let (parent_pred, child_depth, left_radii, right_radii) = {
            let leaf = &self.leaves[li];
            if adaptive {
                let c = p.adaptive_c();
                let mut lr = Vec::with_capacity(p.n_features);
                let mut rr = Vec::with_capacity(p.n_features);
                for (fi, o) in leaf.observers.iter().enumerate() {
                    if fi == feat {
                        lr.push(SgtQoObserver::child_radius_from_slice(
                            &o.slots[..cand.split_pos],
                            c,
                        ));
                        rr.push(SgtQoObserver::child_radius_from_slice(
                            &o.slots[cand.split_pos..],
                            c,
                        ));
                    } else {
                        let rc = SgtQoObserver::child_radius_from_slice(&o.slots, c);
                        lr.push(rc);
                        rr.push(rc);
                    }
                }
                (leaf.prediction, leaf.depth.saturating_add(1), lr, rr)
            } else {
                let radii: Vec<f64> = leaf
                    .observers
                    .iter()
                    .map(|o| o.child_radius_fixed(p.std_prop))
                    .collect();
                (
                    leaf.prediction,
                    leaf.depth.saturating_add(1),
                    radii.clone(),
                    radii,
                )
            }
        };
        let left_pred = {
            let v = parent_pred + cand.left_delta;
            if v.is_finite() { v } else { parent_pred }
        };
        let right_pred = {
            let v = parent_pred + cand.right_delta;
            if v.is_finite() { v } else { parent_pred }
        };

        let obs_res = sgt_obs_reserve(p.n_features, p.max_bins);
        let child_active = (child_depth as usize) < p.max_depth
            && sgt_tree_struct_bytes(p.n_features, self.leaves.len() + 1, self.branches.len() + 1)
                .saturating_add(obs_res)
                <= budget;

        let right_idx = self.leaves.len();
        self.leaves[li] = SgtLeaf::new(left_pred, child_depth, left_radii, child_active);
        self.leaves.push(SgtLeaf::new(
            right_pred,
            child_depth,
            right_radii,
            child_active,
        ));

        let bi = self.branches.len();
        self.branches.push(SgtBranch {
            feature: feat as u32,
            threshold: cand.threshold,
            left: -((li as i32) + 1),
            right: -((right_idx as i32) + 1),
        });
        match parent {
            None => self.root = bi as i32,
            Some((pbi, true)) => self.branches[pbi].left = bi as i32,
            Some((pbi, false)) => self.branches[pbi].right = bi as i32,
        }
        self.n_splits += 1;
        self.enforce_cap(p.n_features, p.max_bins, budget);
    }

    /// Deactivate the lowest-promise active leaves until `reserved_bytes <= budget`.
    pub fn enforce_cap(&mut self, n_features: usize, max_bins: usize, budget: u64) {
        let sb = sgt_tree_struct_bytes(n_features, self.leaves.len(), self.branches.len());
        let obs_res = sgt_obs_reserve(n_features, max_bins);
        let max_active = if sb >= budget || obs_res == 0 {
            0usize
        } else {
            ((budget - sb) / obs_res) as usize
        };
        let cur_active = self.active_leaves();
        if cur_active <= max_active {
            return;
        }
        let mut to_drop = cur_active - max_active;
        while to_drop > 0 {
            let worst = self
                .leaves
                .iter()
                .enumerate()
                .filter(|(_, l)| l.active)
                .min_by(|(ia, a), (ib, b)| {
                    a.promise().total_cmp(&b.promise()).then_with(|| ia.cmp(ib))
                })
                .map(|(i, _)| i);
            match worst {
                Some(idx) => {
                    self.leaves[idx].deactivate();
                    to_drop -= 1;
                }
                None => break,
            }
        }
    }

    pub fn state_bytes(&self, n_features: usize) -> u64 {
        let sb = sgt_tree_struct_bytes(n_features, self.leaves.len(), self.branches.len());
        let ob = self
            .leaves
            .iter()
            .fold(0u64, |acc, l| acc.saturating_add(l.obs_bytes()));
        sb.saturating_add(ob)
    }

    pub fn reserved_bytes(&self, n_features: usize, max_bins: usize) -> u64 {
        let sb = sgt_tree_struct_bytes(n_features, self.leaves.len(), self.branches.len());
        let obs = sgt_obs_reserve(n_features, max_bins).saturating_mul(self.active_leaves() as u64);
        sb.saturating_add(obs)
    }

    pub fn has_shape(&self, p: SgtTreeParams) -> bool {
        let nb = self.branches.len();
        let nl = self.leaves.len();
        if nl == 0 || nl != nb + 1 {
            return false;
        }
        let mut seen_b = vec![false; nb];
        let mut seen_l = vec![false; nl];
        let mut stack = vec![(self.root, 0usize)];
        let mut vis_b = 0usize;
        let mut vis_l = 0usize;

        while let Some((node, depth)) = stack.pop() {
            if depth > p.max_depth {
                return false;
            }
            if node >= 0 {
                let bi = node as usize;
                if bi >= nb || seen_b[bi] {
                    return false;
                }
                seen_b[bi] = true;
                vis_b += 1;
                let b = &self.branches[bi];
                if (b.feature as usize) >= p.n_features || !b.threshold.is_finite() {
                    return false;
                }
                stack.push((b.left, depth + 1));
                stack.push((b.right, depth + 1));
            } else {
                let li = (-node - 1) as usize;
                if li >= nl || seen_l[li] {
                    return false;
                }
                seen_l[li] = true;
                vis_l += 1;
                let adaptive = p.radius.is_none();
                let leaf = &self.leaves[li];
                if leaf.depth as usize != depth
                    || !leaf.prediction.is_finite()
                    || !(leaf.last_split_attempt_at.is_finite()
                        && leaf.last_split_attempt_at >= 0.0)
                    || !leaf.stats.is_valid()
                    || leaf.radii.len() != p.n_features
                    || !leaf
                        .radii
                        .iter()
                        .all(|&r| r.is_finite() && if adaptive { r >= 0.0 } else { r > 0.0 })
                {
                    return false;
                }
                if leaf.active {
                    if leaf.observers.len() != p.n_features
                        || !leaf
                            .observers
                            .iter()
                            .all(|o| o.is_valid_mode(p.max_bins, adaptive))
                    {
                        return false;
                    }
                } else if !leaf.observers.is_empty() {
                    return false;
                }
            }
        }
        vis_b == nb && vis_l == nl
    }
}

/// Shared configuration validator for [`SgtClassifierCfg`] and
/// [`SgtRegressorCfg`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_sgt_common(
    k_name: &str,
    n_features: usize,
    delta: f64,
    grace_period: f64,
    init_pred: f64,
    max_depth: Option<usize>,
    lambda: f64,
    gamma: f64,
    radius: Option<f64>,
    std_prop: f64,
    max_bins: usize,
    min_weight: f64,
    max_state_bytes: Option<u64>,
    min_state_bytes: u64,
    cap: u64,
    no: &mut crate::Refusals,
) {
    if n_features == 0 {
        no.refuse(format!(
            "{k_name}: the model needs at least one feature, but it has none. Name at least one \
             column in features."
        ));
    }
    if !(delta.is_finite() && delta > 0.0 && delta < 1.0) {
        no.refuse(format!(
            "{k_name}: delta must be finite, above 0 and below 1, but it is {delta}. Set delta \
             to the split-test significance level, such as 1e-7."
        ));
    }
    if !(grace_period.is_finite() && grace_period > 0.0) {
        no.refuse(format!(
            "{k_name}: grace_period must be finite and above 0, but it is {grace_period}. Set \
             grace_period to the positive weight a leaf gathers between split attempts."
        ));
    }
    if !init_pred.is_finite() {
        no.refuse(format!(
            "{k_name}: init_pred must be finite, but it is {init_pred}. Set init_pred to a \
             finite initial score such as 0.0."
        ));
    }
    if let Some(d) = max_depth
        && d > DEFAULT_MAX_DEPTH
    {
        no.refuse(format!(
            "{k_name}: max_depth may be at most {DEFAULT_MAX_DEPTH}, but it is {d}. Lower \
             max_depth or leave it out."
        ));
    }
    if !(lambda.is_finite() && lambda >= 0.0) {
        no.refuse(format!(
            "{k_name}: lambda must be finite and at least 0, but it is {lambda}. Set lambda to \
             a non-negative step penalty such as 0.1."
        ));
    }
    if !(gamma.is_finite() && gamma >= 0.0) {
        no.refuse(format!(
            "{k_name}: gamma must be finite and at least 0, but it is {gamma}. Set gamma to a \
             non-negative split penalty such as 1.0."
        ));
    }
    if let Some(r) = radius
        && !(r.is_finite() && r > 0.0)
    {
        no.refuse(format!(
            "{k_name}: radius must be finite and above 0, but it is {r}. Set radius to a positive \
             initial bin width such as 0.5, or leave it out to size each feature's bins \
             automatically."
        ));
    }
    if !(std_prop.is_finite() && std_prop >= 0.0) {
        no.refuse(format!(
            "{k_name}: std_prop must be finite and at least 0, but it is {std_prop}. Set \
             std_prop to a non-negative share of feature standard deviation such as 0.25."
        ));
    }
    if max_bins < 2 {
        no.refuse(format!(
            "{k_name}: max_bins must be at least 2, but it is {max_bins}. Raise max_bins to at \
             least 2."
        ));
    }
    no.take(check_min_weight(k_name, min_weight));
    no.take(check_max_state_bytes(k_name, max_state_bytes));
    if n_features > 0 && max_bins >= 2 && min_state_bytes > cap {
        no.refuse(format!(
            "{k_name}: max_state_bytes ({cap} B) is below the {min_state_bytes} B minimum needed \
             for one active root leaf. Raise max_state_bytes to at least {min_state_bytes} or \
             reduce max_bins."
        ));
    }
}
