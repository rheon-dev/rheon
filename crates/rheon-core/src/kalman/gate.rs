//! The noise gate's bound on `kalman`: Kish's size of the rows the filter
//! has learned, at the weights its own memory gives them.
//!
//! **What the gate reads.** A spec's filter reads `ewridge`'s bound
//! ([`crate::InflationForm::Bound`]),
//!
//! ```text
//! error_inflation = sqrt(1 + k_total / (n_kish - k_total - 1))
//! ```
//!
//! infinite while `n_kish <= k_total + 1`, so the default gate at `√2`
//! withholds while `n_kish <= 2 k_total + 1`. `k_total` counts every
//! coefficient, the intercept's included: the prior's share of the fit is
//! not taken off, which errs toward withholding.
//!
//! **Why not the filter's own per-row variance.** Under `coef_half_life`
//! the filter is the discount form, `P⁻ = P / λ^d` (capped at the prior),
//! which in information form is `A <- λ^d A + w z z'`: exponentially
//! weighted least squares, the recursion `rls` runs, so `P⁻ = A⁻¹`. The
//! filter's `z' P⁻ z w` is then `rls`'s row leverage `z' A⁻¹ z s₂ / s₁`
//! times `s₁ / s₂`: the variance of a model whose coefficients walk, the
//! estimate's sampling variance plus the walk's. While the memory fills
//! every weight is near 1 and the two agree; once it has filled
//! `s₂ / s₁ = λ / (1 + λ)`, so the filter's reads about twice `rls`'s on
//! the same fit (measured over 20 streams of 3,000 rows: 2.01 to 2.14
//! times, against `(1 + λ) / λ` = 2.01 to 2.15, at five and ten features
//! and memories of 5 to 50 rows, while the two models' realized error
//! against the true mean agreed to three digits). The walk's half is a
//! constant of the spec that no row cures: a gate on the sum withheld for
//! good the high-leverage rows of a settled filter, 9.5% of rows at five
//! features and `coef_half_life = 10`, 57% at ten, whose realized error on a
//! still truth was 0.5 to 0.64 times the noise variance. The bound reads
//! the sampling part alone, as `ewridge`, `ar`, `vector_ar` and `rls` do.
//! The per-row value stays the field `emit_error_inflation` writes.
//!
//! **The filter's memory.** The sums are aged by the filter's own
//! retention, not the spec's `half_life` (the standardizer's and the noise
//! estimate's memory):
//!
//! ```text
//! ρ   = tr(P before the row's ageing) / tr(P⁻ after it)
//! s₁ <- ρ s₁ + w,    s₂ <- ρ² s₂ + w²,    n_kish = s₁² / s₂
//! ```
//!
//! with `w` added on each row the covariance takes. `ρ` is `λ^d` under a
//! scalar `coef_half_life`, 1 under an infinite one, more than `λ^d` where
//! the prior's cap binds, a trace-weighted mean under per-coefficient
//! half-lives, and defined under an explicit `q`. The ageing is taken row
//! by row, so between two observations the ratios multiply to the traces'
//! ratio across the whole span, however rows of no observation or of
//! weight 0 split it (hard rule 9). A covariance sized again after losing
//! its definiteness starts its sums afresh, as it starts its `P`.
//!
//! Measured against the true mean (400 simulated streams of 150 rows, unit
//! weights), the first three rows served read an estimation error of 0.63
//! to 0.89 times the noise variance, where the floor of `k_total` rows
//! served them at 2.5 to 5; every filter whose memory's Kish ceiling
//! `(1 + λ)/(1 − λ)` clears `2 k_total + 1` withheld no row after its
//! warm-up, and every one at or under it, whose settled error was 0.91 to
//! 1.42 times the noise, withheld every row. Under an explicit `q` the
//! bound read on these sums tracked the realized error (0.056 against
//! 0.056 at `k = 10`, `q = 1e-4`; 0.611 against 0.537 at `1e-2`), where the
//! filter's own claim read twice to eight times it.
//!
//! **State.** Two numbers a covariance, the sum of weights and the sum of
//! their squares (at a power of two of its own, [`crate::sqsum`]), kept and
//! written only under the bound (schema 76): a state saved before it reads
//! the per-row form and goes on as it was fitted.

use serde::{Deserialize, Serialize};

use super::Kalman;
use super::forms::trace_of;
use crate::sqsum::Squares;

/// The gate's sums, one pair a covariance: empty, and not written, while
/// the gate reads the per-row form.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub(super) struct GateSums {
    /// `s₁`, the learned rows' weights aged by `ρ`.
    s1: Vec<f64>,
    /// `s₂`, their squares aged by `ρ²`.
    s2: Squares,
}

impl GateSums {
    /// Whether the gate reads the bound.
    #[inline]
    pub(super) fn is_on(&self) -> bool {
        !self.s1.is_empty()
    }

    /// Sums for `n_p` covariances that have learned nothing, or none.
    pub(super) fn set_on(&mut self, on: bool, n_p: usize) {
        if !on {
            *self = Self::default();
        } else if !self.is_on() {
            let none = vec![0.0; n_p];
            *self = Self {
                s1: none.clone(),
                s2: Squares::as_counts(&none),
            };
        }
    }

    /// Whether a loaded set is whole: none kept, or a pair for each of
    /// `n_p` covariances, each a number of at least 0.
    pub(super) fn fits(&self, n_p: usize) -> bool {
        if !self.is_on() {
            return self.s2.fits(0) && !self.s2.is_on();
        }
        self.s1.len() == n_p
            && self.s2.fits(n_p)
            && self.s2.is_on()
            && self.s1.iter().all(|w| *w >= 0.0 && w.is_finite())
    }

    /// Age covariance `pi`'s sums by `rho`, its retention across a step.
    #[inline]
    pub(super) fn age(&mut self, pi: usize, rho: f64) {
        if rho != 1.0 {
            self.s1[pi] *= rho;
            self.s2.decay(pi, rho);
        }
    }

    /// Add a row of weight `w` that covariance `pi` took.
    #[inline]
    pub(super) fn take(&mut self, pi: usize, w: f64) {
        self.s1[pi] += w;
        self.s2.add_to(pi, 1.0, w);
    }

    /// Start covariance `pi`'s sums afresh.
    pub(super) fn restart(&mut self, pi: usize) {
        self.s1[pi] = 0.0;
        self.s2.add_to(pi, 0.0, 0.0);
    }

    /// Kish's size of covariance `pi`'s rows, `s₁² / s₂`: 0 before it has
    /// learned one.
    #[inline]
    pub(super) fn kish(&self, pi: usize) -> f64 {
        self.s2.count(pi, self.s1[pi])
    }
}

/// `tr(P)` before a step over `tr(P)` after it, where both are numbers
/// above 0, and at most 1: an ageing that shrinks `P` (a reverting slot's
/// pull toward 0) learns nothing, so it keeps every row's weight rather
/// than adding to it. 1 otherwise (a covariance unsized, or one that took
/// no step).
#[inline]
pub(super) fn retention(before: f64, after: f64) -> f64 {
    let rho = before / after;
    if before > 0.0 && after > 0.0 && rho.is_finite() {
        rho.min(1.0)
    } else {
        1.0
    }
}

impl Kalman {
    /// Covariance `pi`'s trace before the row's ageing, where the gate
    /// reads the bound.
    #[inline]
    pub(super) fn gate_trace<const FACTOR: bool>(&self, pi: usize) -> Option<f64> {
        self.gate
            .is_on()
            .then(|| trace_of::<FACTOR>(&self.p[pi], self.cfg.k_total()))
    }

    /// Age covariance `pi`'s gate sums by its retention across the row's
    /// step, from its trace `before` it ([`Self::gate_trace`]).
    #[inline]
    pub(super) fn age_gate<const FACTOR: bool>(&mut self, pi: usize, before: Option<f64>) {
        if let Some(b) = before {
            let after = trace_of::<FACTOR>(&self.p[pi], self.cfg.k_total());
            self.gate.age(pi, retention(b, after));
        }
    }

    /// The noise gate's statistic per target under the bound, the same for
    /// every row ([`Kalman::error_inflation_into`]'s field): `false`, and
    /// `out` untouched, where the gate reads each row's own variance.
    pub fn bound_gate_into(&self, out: &mut Vec<f64>) -> bool {
        self.gate_bound_into(out)
    }

    /// The gate's statistic per target under the bound (the module doc),
    /// into `out`: `false`, and `out` untouched, under the per-row form.
    pub(super) fn gate_bound_into(&self, out: &mut Vec<f64>) -> bool {
        if !self.gate.is_on() {
            return false;
        }
        let k = self.cfg.k_total() as f64;
        out.clear();
        out.extend((0..self.cfg.n_targets).map(|j| {
            let pi = if self.cfg.share_p { 0 } else { j };
            crate::bound_ratio(k, self.gate.kish(pi))
        }));
        true
    }

    /// Have the gate read the bound, or the per-row form: the sums started
    /// for a filter that has learned nothing, as a spec builds it.
    pub(super) fn set_gate_bound(&mut self, on: bool) {
        let on = on && self.cfg.obs.is_gaussian_identity();
        self.gate.set_on(on, self.p.len());
    }
}
