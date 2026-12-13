//! Where the noise gate's notice reads the stream, and its projections to
//! steady state: whether the gate stays shut there ([`Unmet::stays_shut`])
//! and the half-life that would open it ([`half_life_need`]), under either
//! of its statistics. Split from `stream.rs` to keep it under the
//! repository's file-size cap.

use rheon_core::Decay;

use super::{half_life_of, settled_weight};
use crate::spec::Spec;

/// Where the noise gate's notice reads the stream: the gate's largest ratio,
/// its limit, the fraction the learned rows have settled -- the rows held
/// under an embargo left out, as the weight has them (review round 5, C1)
/// -- the weight before the row and the row's own (docs/PLAN.md task 198,
/// D8); and, under the bound statistic, the coefficients the fit has.
pub(super) struct Unmet {
    pub worst: f64,
    pub max: f64,
    pub settled: f64,
    pub weight: f64,
    pub row_weight: f64,
    /// The decay steps `weight` has been carried through, at most
    /// ([`settled_weight`]).
    pub steps: f64,
    /// Under the bound statistic (`error_inflation_form = "bound"`), the
    /// model's coefficients `p`; `None` under the in-sample one.
    pub bound: Option<f64>,
    /// On a row clock (no clock column), the decay a row, `λ`: the rows'
    /// spacing is then one row, read exactly rather than from the weights.
    pub row_lam: Option<f64>,
}

impl Unmet {
    /// Whether the gate stays shut at steady state at the rows' spacing so
    /// far, which the notice says.
    ///
    /// In-sample, `r² = 1 + edf/n`: the ratio's projection there -- `1 +
    /// (worst² − 1)·s/(2 − s)`, Kish's size growing from `s/(2 − s)` of its
    /// ceiling to all of it -- at or above the limit, or, where the model
    /// has not solved, its weight's ceiling below the floor it needs. The
    /// notice said so of the ratio read at 95% settled, which is still
    /// falling there: a gate a little above the limit then opened later,
    /// after a notice that it never would (docs/PLAN.md task 198, found by
    /// its half-life figure's test).
    ///
    /// Bound, `r² = 1 + edf/(n − edf − 1)`: the ratio does not scale with
    /// `1/n`, so the projection reads Kish's size itself. On a regular
    /// stream -- rows `d` apart, each of one weight -- the ceiling is
    /// `n∞ = (1 + λ)/(1 − λ)` with `λ = 1 − w/C`, `C` the weight's ceiling
    /// ([`settled_weight`]), and the size now `n∞·s/(2 − s)`. From `worst`
    /// at that size, `edf = a(n − 1)/(1 + a)` with `a = worst² − 1`, and
    /// the gate opens at steady state where `n∞ > edf + 1 + edf/(max² − 1)`.
    /// Where the ratio is infinite the edf is at most `p`, which the
    /// projection takes: the notice says the gate stays shut only where no
    /// fit of `p` coefficients opens it.
    pub fn stays_shut(&self, spec: &Spec) -> bool {
        let s = self.settled;
        if let Some(p) = self.bound {
            let Some(ceiling) = self.kish_ceiling() else {
                return false;
            };
            let edf = if self.worst.is_finite() {
                let a = self.worst * self.worst - 1.0;
                a * (ceiling * s / (2.0 - s) - 1.0) / (1.0 + a)
            } else {
                p
            };
            return ceiling <= kish_needed(edf, self.max);
        }
        if self.worst.is_finite() {
            1.0 + (self.worst * self.worst - 1.0) * s / (2.0 - s) >= self.max * self.max
        } else {
            settled_weight(self.weight, self.row_weight, self.settled, self.steps)
                < solve_floor(spec)
        }
    }

    /// Kish's size at steady state on a regular stream at the rows' spacing
    /// and weight so far: `(1 + λ)/(1 − λ) = 2C/w − 1`, `λ` a row's decay,
    /// on a row clock read from the decay itself, which no weight moves.
    /// `None` where the weight's ceiling is not read.
    pub(super) fn kish_ceiling(&self) -> Option<f64> {
        let n = match self.row_lam {
            Some(lam) => (1.0 + lam) / (1.0 - lam),
            None => {
                let c = settled_weight(self.weight, self.row_weight, self.settled, self.steps);
                2.0 * c / self.row_weight - 1.0
            }
        };
        (n.is_finite() && n > 0.0 && self.row_weight > 0.0).then_some(n)
    }
}

/// Kish's size the bound statistic opens above at `edf`:
/// `edf + 1 + edf/(max² − 1)`.
pub(super) fn kish_needed(edf: f64, max: f64) -> f64 {
    edf + 1.0 + edf / (max * max - 1.0)
}

/// The weight a model with a noise gate needs before it solves at all: a
/// row per coefficient, or the spec's own `min_weight` (`build_bare`). Below
/// it the ratio is infinite.
pub(super) fn solve_floor(spec: &Spec) -> f64 {
    match spec.min_weight {
        Some(_) => spec.min_periods_or_default(),
        None => (spec.k() + usize::from(spec.fit_intercept)) as f64,
    }
}

/// What the noise gate's warning asks of the decay, in clock units: the
/// half-life above which the gate opens at steady state on a regular stream (docs/PLAN.md task
/// 198, D8; WARMUP-AND-CONVERGENCE §7).
///
/// In-sample, the gate reads `sqrt(1 + edf/n)`, `n` Kish's effective sample
/// size, and opens below `max`. Where it reads `worst`, finite, `n` must grow
/// by `r = (worst² − 1)/(max² − 1)`. At steady state `n` is `(1 + λ)/(1 −
/// λ)`, in proportion to the half-life where it is many rows, and at a
/// settled fraction `s` it is `s/(2 − s)` of that -- `(1 − λᵐ)/(1 + λᵐ)` of
/// the ceiling with `λᵐ = 1 − s` -- so the half-life must pass `h·r·s/(2 −
/// s)`.
///
/// Where the ratio is infinite the model never solved: its weight tops out
/// at `C = w/(1 − 2^(−d/h))` ([`settled_weight`]) below its floor `N`
/// ([`solve_floor`]). From `C` the spacing is `d/h = −log2(1 − w/C)`, and
/// the half-life must pass both `d/−log2(1 − w/N)`, for the weight to reach
/// `N`, and `d/−log2((n − 1)/(n + 1))` with `n = k/(max² − 1)`, for Kish's
/// size to carry `k` degrees of freedom, the most a ridge leaves.
///
/// Bound, the half-life must take Kish's ceiling past
/// `edf + 1 + edf/(max² − 1)` ([`Unmet::stays_shut`]), `edf` read from
/// `worst` or, where it is infinite, `p`: `d/−log2((n − 1)/(n + 1))` at
/// that `n`. The first solve's floor is Kish's size too, `p`, which that
/// passes.
///
/// "Above", since the gate withholds at equality; `unmet_floor::decay_above`
/// puts it in the spec's own terms.
///
/// NaN or not positive where none opens the gate on the rows so far.
pub(super) fn half_life_need(spec: &Spec, decay: Decay, at: &Unmet) -> f64 {
    let h = half_life_of(decay);
    let (max, s, w) = (at.max, at.settled, at.row_weight);
    let d = || match at.row_lam {
        // A row clock's spacing is a row, which the weights do not say.
        Some(_) if at.bound.is_some() => 1.0,
        _ => h * -(1.0 - w / settled_weight(at.weight, w, s, at.steps)).log2(),
    };
    let to_size = |d: f64, n: f64| d / -((n - 1.0) / (n + 1.0)).log2();
    if let Some(p) = at.bound {
        let edf = match (at.worst.is_finite(), at.kish_ceiling()) {
            (true, Some(ceiling)) => {
                let a = at.worst * at.worst - 1.0;
                a * (ceiling * s / (2.0 - s) - 1.0) / (1.0 + a)
            }
            (true, None) => return f64::NAN,
            (false, _) => p,
        };
        return to_size(d(), kish_needed(edf, max));
    }
    if at.worst.is_finite() {
        h * (at.worst * at.worst - 1.0) / (max * max - 1.0) * s / (2.0 - s)
    } else {
        let d = d();
        let k = (spec.k() + usize::from(spec.fit_intercept)) as f64;
        let n = k / (max * max - 1.0);
        let floor = d / -(1.0 - w / solve_floor(spec)).log2();
        let kish = to_size(d, n);
        // A bound that cannot bind -- a floor of one row, a Kish size of
        // one -- is NaN, and `max` takes the other.
        floor.max(kish)
    }
}
