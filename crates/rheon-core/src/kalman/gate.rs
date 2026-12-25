//! The noise gate's bound on `kalman`: a start gate ([`crate::start_gate`]),
//! which holds the filter back until the rows since its start have pinned
//! its coefficients.
//!
//! **What the gate reads.** Per target, `ewridge`'s bound
//! ([`crate::InflationForm::Bound`]) at the rows counted since the start,
//!
//! ```text
//! error_inflation = sqrt(1 + e / (N - e - 1)),    N = Σ min(1, w / w̄)
//! ```
//!
//! with `e` the coefficients the rows have determined, at most `k_total`
//! (below), and `w̄` the target's own decayed mean weight a row, `wj / wr`,
//! at most `Σ min(w, w̄)` over that mean now, or, where that is larger,
//! Kish's size of the rows the target's fit holds ([`crate::start_gate`];
//! "The filter's memory" below). It is
//! judged after each row of weight above
//! 0, so before the next row is predicted, and the default gate at `√2`
//! opens at `N > 2 e + 1` and stays open until the covariance is sized
//! again.
//!
//! **A target counts its own rows under `share_p` too.** One covariance is
//! then every target's, and it narrows on each row any of them observes,
//! but a target's coefficients move only on its own: beside a target seen on
//! every row, one seen on 40% of them had 14 rows of its own for 11
//! coefficients where the covariance had 34, and read 10.8 noise variances
//! over the first ten served. `e` is the covariance's, `s₁` with it.
//! The count is of rows and does not see the gain: narrowed on the rows the
//! target missed, `P` takes smaller steps than its own rows would, so part
//! of the start is left when the gate opens. The same target opens on 24
//! rows of its own at 5.0 to 9.2 noise variances (7.0 to 12.2 with pinned
//! coefficients; two draws of 200 streams), where a covariance of its own
//! reads 0.96.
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
//! **The filter's memory.** The rows a target's fit holds are aged by the
//! filter's own retention, not the spec's `half_life` (the standardizer's
//! and the noise estimate's memory):
//!
//! ```text
//! ρ   = tr(P before the row's ageing) / tr(P⁻ after it)
//! h₁ <- ρ h₁ + w,    h₂ <- ρ² h₂ + w²,    n_held = h₁² / h₂
//! ```
//!
//! with `w` added on each row the target takes. `ρ` is `λ^d` under a scalar
//! `coef_half_life`, 1 under an infinite one, more than `λ^d` where the
//! prior's cap binds, a trace-weighted mean under per-coefficient
//! half-lives, and defined under an explicit `q`. The ageing is taken row by
//! row, so between two observations the ratios multiply to the traces' ratio
//! across the whole span, however rows of no observation or of weight 0
//! split it. The sums are a target's own under `share_p` too, for the reason
//! its count is.
//!
//! **State.** While a target's gate is closed, two numbers
//! ([`crate::start_gate::StartGate`]) and its `h₁` and `h₂` (with a power of
//! two); a mark for each pair once it is open; and `s₁`, one a
//! covariance, 0 once every gate that reads it is open; written only under the bound (schema 76). A state saved before it reads
//! the per-row form and goes on as it was fitted.

use serde::{Deserialize, Serialize};

use super::Kalman;
use crate::start_gate::StartGate;

/// Kish's sums of the rows one target's fit holds, aged by the filter's
/// retention (the module doc).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub(super) struct Held(
    /// `Σ w`, each row's weight aged by the `ρ` of every step since.
    f64,
    /// `Σ w²`, each aged by its square, at a power of two of its own
    /// ([`crate::sqsum`]): `q` and `s` of `q · 4^s`.
    f64,
    i32,
);

impl Held {
    fn age(&mut self, rho: f64) {
        self.0 *= rho;
        crate::sqsum::add(&mut self.1, &mut self.2, rho, 0.0);
    }

    fn take(&mut self, w: f64) {
        self.0 += w;
        crate::sqsum::add(&mut self.1, &mut self.2, 1.0, w);
    }

    fn rows(&self) -> f64 {
        crate::sqsum::count(self.0, self.1, self.2).unwrap_or(0.0)
    }

    fn fits(&self) -> bool {
        [self.0, self.1].iter().all(|v| v.is_finite() && *v >= 0.0)
            && crate::sqsum::scale_fits(self.2)
    }
}

/// `tr(P)` before a step over `tr(P)` after it, where both are numbers
/// above 0, and at most 1: an ageing that shrinks `P` (a reverting slot's
/// pull toward 0) learns nothing, so it keeps every row's weight rather
/// than adding to it. 1 otherwise.
#[inline]
pub(super) fn retention(before: f64, after: f64) -> f64 {
    let rho = before / after;
    if before > 0.0 && after > 0.0 && rho.is_finite() {
        rho.min(1.0)
    } else {
        1.0
    }
}

/// The gates: empty, and not written, while the gate reads the
/// per-row form.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub(super) struct Gate {
    /// A target's rows counted since the start, or open.
    pub(super) start: StartGate,
    /// `s₁` a covariance, the weights it took since the start, whole and
    /// unaged; 0 once every gate on it is open.
    pub(super) weight: Vec<f64>,
    /// The rows a target's fit holds, while its gate is closed; `None`
    /// once open.
    pub(super) held: Vec<Option<Held>>,
}

impl Gate {
    /// Whether the gate reads the bound.
    #[inline]
    pub(super) fn is_on(&self) -> bool {
        !self.start.is_off()
    }

    fn set_on(&mut self, on: bool, n_targets: usize, n_p: usize) {
        if on != self.is_on() {
            self.start.set_on(on, n_targets);
            self.weight = vec![0.0; if on { n_p } else { 0 }];
            self.held = vec![Some(Held::default()); if on { n_targets } else { 0 }];
        }
    }

    /// Whether a loaded set is whole: none kept, or a gate for each target,
    /// its rows held beside it while it is closed, and a weight for each of
    /// `n_p` covariances, each number at least 0.
    pub(super) fn fits(&self, n_targets: usize, n_p: usize) -> bool {
        let (n, p) = if self.is_on() {
            (n_targets, n_p)
        } else {
            (0, 0)
        };
        self.start.fits(n)
            && self.weight.len() == p
            && self.weight.iter().all(|w| w.is_finite() && *w >= 0.0)
            && self.held.len() == n
            && self
                .held
                .iter()
                .enumerate()
                .all(|(j, h)| h.is_some() == self.start.is_closed(j) && h.is_none_or(|h| h.fits()))
    }

    /// Close the gates of `targets`, all of covariance `pi`'s, and count
    /// from 0.
    pub(super) fn restart(&mut self, pi: usize, targets: std::ops::Range<usize>) {
        if self.is_on() {
            for j in targets {
                self.start.restart(j);
                self.held[j] = Some(Held::default());
            }
            self.weight[pi] = 0.0;
        }
    }

    fn open(&mut self, j: usize) {
        self.start.open(j);
        self.held[j] = None;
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
        out.extend((0..self.cfg.n_targets).map(|j| self.start_ratio(j).unwrap_or(1.0)));
        true
    }

    /// The covariance target `j` reads.
    #[inline]
    fn covariance_of(&self, j: usize) -> usize {
        if self.cfg.share_p { 0 } else { j }
    }

    /// Target `j`'s own decayed mean weight a row, `wj / wr`; 1 where the
    /// noise is not calibrated, whose rows are not counted. The mean is a
    /// ratio, which a gap with no row leaves where it was however far it
    /// takes the two sums; once either has left the normal doubles its
    /// digits are gone and so is the ratio, and it is not a number, as it is
    /// before the first row. The size then stands on the rows as they were
    /// counted, each at its share of the mean at its own row
    /// ([`StartGate::counted`]), which has no unit. Any number put in the
    /// mean's place would be a weight, and the size would turn on theirs.
    #[inline]
    pub(super) fn own_mean_weight(&self, j: usize) -> f64 {
        match self.wr.get(j) {
            Some(n) if self.calibrated() => {
                if self.wj[j].is_normal() && n.is_normal() {
                    self.wj[j] / n
                } else {
                    f64::NAN
                }
            }
            _ => 1.0,
        }
    }

    /// The size target `j`'s gate reads while it is closed, of its own rows
    /// alone: the larger of those since the start and those its fit holds.
    pub(super) fn gate_size(&self, j: usize) -> Option<f64> {
        self.gate
            .start
            .size(j, self.own_mean_weight(j), self.held_rows(j))
    }

    /// Kish's size of the rows target `j`'s fit holds; 0 before it has one.
    pub(super) fn held_rows(&self, j: usize) -> f64 {
        self.gate
            .held
            .get(j)
            .copied()
            .flatten()
            .map_or(0.0, |h| h.rows())
    }

    /// `sqrt(1 + e / (n - e - 1))` of target `j` at the size of its own rows
    /// while its gate is closed (the module doc), `None` once it is open or
    /// where there is none. `O(k)`.
    ///
    /// With the mean weight lost ([`Self::own_mean_weight`]) the size is the
    /// rows as they were counted, which can pass what the mean allowed: light
    /// rows ahead of heavy ones count whole and are worth nothing beside
    /// them. Only a gap with no row loses the mean, and no row is no reason
    /// to open, so the ratio is then no less than the limit it was shut at.
    pub(super) fn start_ratio(&self, j: usize) -> Option<f64> {
        let n = self.gate_size(j)?;
        let ratio = crate::bound_ratio(self.gate_count(self.covariance_of(j)), n);
        Some(if self.own_mean_weight(j).is_nan() {
            ratio.max(self.gate.start.limit())
        } else {
            ratio
        })
    }

    /// Count a row of `weight` target `j` learned, its own weight already
    /// with the row in it.
    #[inline]
    pub(super) fn count_start(&mut self, j: usize, weight: f64) {
        if self.gate.start.is_closed(j) {
            let mean = self.own_mean_weight(j);
            self.gate.start.count(j, weight, mean);
            if let Some(h) = &mut self.gate.held[j] {
                h.take(weight);
            }
        }
    }

    /// Age the rows held by each closed gate on covariance `pi` by `rho`,
    /// its retention across a step.
    pub(super) fn age_start(&mut self, pi: usize, rho: f64) {
        if rho != 1.0 {
            for j in self.targets_of(pi) {
                if let Some(h) = &mut self.gate.held[j] {
                    h.age(rho);
                }
            }
        }
    }

    /// Whether a closed gate reads covariance `pi`.
    #[inline]
    pub(super) fn any_start_on(&self, pi: usize) -> bool {
        self.targets_of(pi).any(|j| self.gate.start.is_closed(j))
    }

    /// Add a row covariance `pi` took at `weight` to its `s₁`, while a
    /// closed gate reads it.
    #[inline]
    pub(super) fn weigh_start(&mut self, pi: usize, weight: f64) {
        if self.any_start_on(pi) {
            self.gate.weight[pi] += weight;
        }
    }

    /// Open each closed gate whose rows now pin its fit: read after a row,
    /// the moments and any covariance sized again with it.
    pub(super) fn open_starts(&mut self) {
        for pi in 0..self.p.len() {
            if !self.any_start_on(pi) {
                continue;
            }
            let e = self.gate_count(pi);
            for j in self.targets_of(pi) {
                let (mean, held) = (self.own_mean_weight(j), self.held_rows(j));
                // Not by a gap that lost the mean ([`Self::start_ratio`]).
                if !mean.is_nan() && self.gate.start.opens(j, e, mean, held) {
                    self.gate.open(j);
                }
            }
            if !self.any_start_on(pi) {
                self.gate.weight[pi] = 0.0;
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
        self.gate.set_on(on, self.cfg.n_targets, self.p.len());
    }
}
