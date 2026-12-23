//! The noise gate's bound on `kalman`: a start gate ([`crate::start_gate`]),
//! which holds the filter back until the rows since its start have pinned
//! its coefficients.
//!
//! **What the gate reads.** Per covariance, `ewridge`'s bound
//! ([`crate::InflationForm::Bound`]) at the rows counted since the start,
//!
//! ```text
//! error_inflation = sqrt(1 + e / (N - e - 1)),    N = Σ min(1, w / w̄)
//! ```
//!
//! with `e` the coefficients the rows have determined, at most `k_total`
//! (below), and `w̄` the weight scale a readout reads the noise at
//! (`Kalman::readout_weight`). It is judged after each row of weight above
//! 0, so before the next row is predicted, and the default gate at `√2`
//! opens at `N > 2 e + 1` and stays open until the covariance is sized
//! again.
//!
//! **The prior is credited.** A prior is information, and precisions add:
//! with `V_prior` the prior's own predictive variance at an average row over
//! that row's noise and `V_rows = k / (n_kish - k - 1)` the rows', a fresh
//! row's estimation variance obeys `1/V >= 1/V_prior + 1/V_rows` (the trace
//! of a parallel sum is at most the parallel sum of the traces, Anderson and
//! Duffin 1969, and Jensen takes the mean over the design inside). With `m =
//! k / V_prior`, the prior's worth in Kish rows, `V <= k / (m + n_kish - k -
//! 1)`, and the same formula read at `e = k n / (n + m)` is at or above that
//! at every `n` and `m`: the rows' share of the information, coefficient by
//! coefficient. Standardized, the rows' information on slope `i` is `s₁`
//! and its share `s₁ / A_ii <= s₁ (A⁻¹)_ii = s₁ P_ii`, `s₁ = Σ w` over the
//! rows since the start, so
//!
//! ```text
//! e = Σ_i min(1, s₁ P_ii)
//! ```
//!
//! with `P_ii` slope `i`'s variance in the current standardized coordinates
//! and in units of the noise (`a_i² P_ii` of the anchor's; over `obs_var`
//! where `P` is absolute). The intercept counts 1, its prior diffuse (under
//! `obs_var`, where it has one, it is counted whole, which errs toward
//! withholding), and so does a slot not yet sized. Without `standardize` the
//! features' scales are not in the state, and `e = k_total`, as it is for a
//! filter whose noise is not calibrated ([`super::KalmanCfg::calibrated_noise`],
//! which every spec's is), whose `w̄` is read as 1. At unit weights
//! with no drift a slope reads `n / (n + 1 / p0)`: a prior is `1 / p0` rows
//! a slope, and `p0`'s default of 1 moves the gate by under a row. Both `s₁`
//! and `P` are scale-free together (the prior is `p0 / w̄` in units of the
//! noise). `s₁` is not aged while a discount widens `P`, nor cut to `N`'s
//! rows where one is heavy, so there `s₁ P_ii` overstates the share, toward
//! withholding. `e` never
//! exceeds `k_total`; it is read, `O(k)`, only on the rows of the start. It
//! takes the prior at its word, as `ewridge`'s ridge does, and does not see
//! a prior that is wrong. One formula serves from a learned row: a prior
//! strong enough alone still waits for four rows, the diffuse intercept's
//! first among them.
//!
//! **Why not at the filter's own memory.** Aged by the filter's retention,
//! the sums' Kish size tops out at `(1 + λ)/(1 − λ)`, `λ = 2^(−1/h)` a row
//! under `coef_half_life = h`: 14.5 at `h = 5`, against a need of 23 at ten
//! features. The bound there is a constant of the spec that no row cures,
//! and it is not the error either: it claims infinite or 4.6 noise
//! variances where filters of 10 and 20 features and half-lives of 2 to 14
//! settle at 0.6 to 1.4 on a truth that does not move, and on one that
//! walks the short memory is what tracks it. What the gate is for is the
//! start: without it the rows from `k + 2` to `2 k + 3` are served at 1.6
//! to 5 noise variances, and with it the first ten served read 0.7 to 1.7
//! (300 streams a cell).
//!
//! **Why not the filter's own per-row variance.** Under `coef_half_life`
//! `z' P⁻ z / R` is the variance of a model whose coefficients walk, the
//! estimate's sampling variance plus the walk's, about twice `rls`'s
//! leverage on the same fit once settled. The walk's half is a constant of
//! the spec too: a gate on the sum withheld for good the high-leverage rows
//! of a settled filter, 9.5% of rows at five features and `coef_half_life =
//! 10`, 57% at ten, whose realized error on a still truth was 0.5 to 0.64
//! times the noise variance. It stays the field `emit_error_inflation`
//! writes, and its mean over the design is the statistic the summary
//! reports once the gate has opened.
//!
//! **State.** Two numbers a covariance, `N` ([`crate::start_gate::StartGate`])
//! and `s₁`, while its gate is closed, and a mark and a 0 once it is open;
//! written only under the bound (schema 76). A state saved before it reads
//! the per-row form and goes on as it was fitted.

use serde::{Deserialize, Serialize};

use super::Kalman;
use crate::start_gate::StartGate;

/// The gate a covariance: empty, and not written, while the gate reads the
/// per-row form.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub(super) struct Gate {
    /// The rows counted since the start, or open.
    pub(super) start: StartGate,
    /// `s₁`, those rows' weights whole and unaged; 0 once open.
    weight: Vec<f64>,
}

impl Gate {
    /// Whether the gate reads the bound.
    #[inline]
    pub(super) fn is_on(&self) -> bool {
        !self.start.is_off()
    }

    fn set_on(&mut self, on: bool, n_p: usize) {
        if on != self.is_on() {
            self.start.set_on(on, n_p);
            self.weight = vec![0.0; if on { n_p } else { 0 }];
        }
    }

    /// Whether a loaded gate is whole: none kept, or one for each of `n_p`
    /// covariances, each number at least 0.
    pub(super) fn fits(&self, n_p: usize) -> bool {
        let n = if self.is_on() { n_p } else { 0 };
        self.start.fits(n)
            && self.weight.len() == n
            && self.weight.iter().all(|w| w.is_finite() && *w >= 0.0)
    }

    fn open(&mut self, pi: usize) {
        self.start.open(pi);
        self.weight[pi] = 0.0;
    }

    /// Close covariance `pi`'s gate and count from 0.
    pub(super) fn restart(&mut self, pi: usize) {
        if self.is_on() {
            self.start.restart(pi);
            self.weight[pi] = 0.0;
        }
    }
}

impl Kalman {
    /// The noise gate's statistic per target under the bound, the same for
    /// every row: `false`, and `out` untouched, where the gate reads each
    /// row's own variance. A closed gate's ratio ([`Self::start_ratio`]);
    /// 1, under any limit, once it is open.
    pub fn bound_gate_into(&self, out: &mut Vec<f64>) -> bool {
        if !self.gate.is_on() {
            return false;
        }
        out.clear();
        if self.cfg.share_p {
            out.resize(self.cfg.n_targets, self.start_ratio(0).unwrap_or(1.0));
        } else {
            out.extend((0..self.cfg.n_targets).map(|j| self.start_ratio(j).unwrap_or(1.0)));
        }
        true
    }

    /// `sqrt(1 + e / (N - e - 1))` of covariance `pi` while its gate is
    /// closed (the module doc), `None` once it is open or where there is
    /// none. `O(k)`.
    pub(super) fn start_ratio(&self, pi: usize) -> Option<f64> {
        let n = self.gate.start.closed(pi)?;
        Some(crate::bound_ratio(self.gate_count(pi), n))
    }

    /// Count a row covariance `pi` took at `weight`, its targets' weights
    /// already with the row in them.
    #[inline]
    pub(super) fn count_start(&mut self, pi: usize, weight: f64) {
        if self.gate.start.closed(pi).is_some() {
            let mean = self.readout_weight(pi, None);
            self.gate.start.count(pi, weight, mean);
            self.gate.weight[pi] += weight;
        }
    }

    /// Open each closed gate whose rows now pin its fit: read after a row,
    /// the moments and any covariance sized again with it.
    pub(super) fn open_starts(&mut self) {
        for pi in 0..self.p.len() {
            if self.gate.start.closed(pi).is_some()
                && self.gate.start.opens(pi, self.gate_count(pi))
            {
                self.gate.open(pi);
            }
        }
    }

    /// `e`, the coefficients covariance `pi`'s rows have determined: `Σ_i
    /// min(1, s₁ P_ii)` in the current standardized coordinates and in units
    /// of the noise, the intercept and a slot not yet sized
    /// counting 1, and `k_total` where the scales or the noise are not in
    /// the state (the module doc). At most `k_total`, and `O(k)`.
    pub(super) fn gate_count(&self, pi: usize) -> f64 {
        let k = self.cfg.k_total();
        if !self.cfg.standardize || !self.calibrated() {
            return k as f64;
        }
        // `P` in units of the noise, or absolute over a given noise.
        let unit = self.cfg.obs_var.map_or(1.0, |r| 1.0 / r);
        let s1 = self.gate.weight[pi];
        let off = usize::from(self.cfg.fit_intercept);
        let factor = self.factor();
        let p = &self.p[pi];
        let mut e = off as f64;
        for i in off..k {
            // `P_ii` held, or on the factor `L = Cᵀ` the squares of its
            // column `i` from row `i`.
            let pii = if factor {
                (i..k).map(|r| p[r * k + i] * p[r * k + i]).sum::<f64>()
            } else {
                p[i * k + i]
            };
            let (scale, usable) = self.current_scale(i);
            let a = scale / self.anchor_scale[i];
            let share = s1 * (a * a * pii) * unit;
            // Unsized (`P_ii` 0), a scale not usable now, or a share that is
            // not a number above 0: the slot counts whole.
            e += if usable && share > 0.0 {
                share.min(1.0)
            } else {
                1.0
            };
        }
        e
    }

    /// Have the gate read the bound, closed for a filter that has learned
    /// nothing, as a spec builds it; or the per-row form.
    pub(super) fn set_gate_bound(&mut self, on: bool) {
        let on = on && self.cfg.obs.is_gaussian_identity();
        self.gate.set_on(on, self.p.len());
    }
}
