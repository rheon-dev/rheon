//! A system too near singular to solve as given: what the fit is solved
//! from, and when none is served.
//!
//! The solves take a Cholesky factor whose every pivot is at least
//! [`super::PIVOT_FLOOR`] of its diagonal. A system the floor refused went
//! unsolved and the fit before stood, for as long as the features stayed
//! dependent: a pair that became one column kept the coefficients of the last
//! row on which it was two, whatever the target did after, and a pair that was
//! one from the start had no fit. And the floor is one number at every order,
//! where the condition past which a solve keeps no digit falls with it, to
//! `1.1e12` at 30 features: there a pair `1e-6` apart passed the floor and was
//! served at two to three times the residual. Both are now judged as
//! [`crate::EwRidge`]'s systems are ([`FactorWork::factor_judged`]): solved as
//! given where the condition leaves the solve a digit, and else with `ε a_ii`
//! on each diagonal entry, for the first `ε` that brings it inside.
//!
//! What an ordinary row pays is a product of its pivots
//! ([`pivots_hold`]): where that puts the system inside the condition, its
//! solve is the one it was. Elsewhere, as for many correlated features, the
//! condition is estimated.
//!
//! What a raise costs is read by the refinement step ([`Certificate`]). A
//! refit holds its rows and so their sum of squares, and withholds a fit by
//! `ewridge`'s own comparison, the loss against the standard error. The one
//! pass holds neither the target's second moment nor a residual scale, so it
//! cannot say how large a loss is, only whether the sums show one: a raised
//! fit is served where the step leaves the normal equations inside the
//! rounding of the sums, which an exact dependence does, and withheld
//! otherwise. Along a near dependence the target's noise alone leaves more
//! than that, so the one pass serves no raised fit there, needed or not.
//!
//! A refit's passes weigh its rows by their sides, and at a level near 0 or 1
//! those weights can starve a system whose features are independent. Such a
//! pass fails, as it did, and the refit keeps the best fit it had: only rows
//! whose own least-squares system is refused are solved raised.
//!
//! A one-pass fit goes on from the one before, whose sides weigh its rows, so
//! a system of too few rows must not replace it: after a gap that forgot all
//! but the last rows, a raised solve passes through them. The newest row's
//! leverage `h` says so. A fit without the row would miss it by `h / (1 − h)`
//! of its noise in variance, so past `h = 1/2` the other rows say less of it
//! than it does itself, and the fit before stands.
//!
//! A withheld one-pass fit goes on weighing its rows, which are otherwise
//! learned as least-squares ones and the fit pulled to the mean: it is held as
//! coefficients of a target that has no fit, and a window's, which weighs
//! nothing, as NaN. Neither was in a state before.

use super::{Expectile, Fit, at};
use crate::SpdFactor;
use crate::ewridge::certified::Certificate;
use crate::krls::digits::carries_no_digit;
use crate::solve::{FactorWork, pivots_hold};

/// Whether the system packed in `a`, of the packed factor `l`, is inside the
/// condition past which a solve keeps no digit (the module docs).
#[inline]
pub(super) fn holds_a_digit(a: &[f64], l: &[f64], k: usize) -> bool {
    pivots_hold((0..k).map(|i| (l[at(i, i)], a[at(i, i)])), k) || holds_long(a, l, k)
}

/// [`holds_a_digit`] the long way.
#[cold]
#[inline(never)]
fn holds_long(a: &[f64], l: &[f64], k: usize) -> bool {
    let diag: Vec<f64> = (0..k).map(|i| a[at(i, i)]).collect();
    !carries_no_digit(l, &diag, &mut vec![0.0; 3 * k])
}

/// A system solved past the pivot floor.
struct Past {
    x: Vec<f64>,
    factor: SpdFactor,
    /// The systems refused first.
    refused: u32,
    /// What the raise cost, if there was one.
    cost: Option<Certificate>,
}

/// Solve `A x = b`, `A`'s lower triangle packed in `a`, judged.
fn solve_judged(a: &[f64], b: &[f64], k: usize) -> Option<Past> {
    let mut full = vec![0.0; k * k];
    for i in 0..k {
        full[i * k..=i * k + i].copy_from_slice(&a[at(i, 0)..=at(i, i)]);
    }
    let judged = FactorWork::default().factor_judged(&full, k, None, &mut Vec::new());
    let factor = judged.factor?;
    let x = factor.solve(b, k, 1);
    if !x.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut cost = Vec::new();
    if judged.raise > 0.0 {
        Certificate::of_into(&factor, (&full, b, &x), (k, 1), judged.raise, &mut cost);
    }
    Some(Past {
        x,
        factor,
        refused: judged.refused,
        cost: cost.pop(),
    })
}

impl Fit {
    /// The rows' own system was refused, where this pass is of it.
    pub(super) fn found_dependent(&mut self, sides_at: Option<&[f64]>) {
        if sides_at.is_none() {
            self.dependent = Some(true);
        }
    }

    /// Whether the rows' features are dependent, by a least-squares pass if
    /// none has said.
    pub(super) fn rows_dependent(&mut self, p: usize, tau: f64) -> bool {
        if self.dependent.is_none() {
            let kept = [&mut self.g, &mut self.c, &mut self.l].map(std::mem::take);
            self.wls(None, p, tau, &mut Vec::new());
            [self.g, self.c, self.l] = kept;
            self.ill = false;
        }
        self.dependent == Some(true)
    }

    /// A pass whose system in the working space passed the pivot floor, into
    /// `out`, and is past the limit. Beside an intercept the rows about their
    /// means may be well inside it: a level far from 0 costs only the raw
    /// system.
    #[cold]
    #[inline(never)]
    pub(super) fn past_limit(
        &mut self,
        sides_at: Option<&[f64]>,
        p: usize,
        tau: f64,
        out: &mut Vec<f64>,
    ) -> bool {
        let mut x = Vec::new();
        let done = if !self.icpt {
            (sides_at.is_none() || self.rows_dependent(p, tau))
                && self.origin_past_floor(sides_at, p, tau, &mut x)
        } else {
            // Never an intercept alone, whose one pivot is its diagonal.
            self.centred_wls(sides_at, p, tau, &mut x)
        };
        if done {
            *out = x;
        }
        // As solved, where only the sides' weights starve the system.
        done || (!self.ill && sides_at.is_some() && !self.rows_dependent(p, tau))
    }

    /// The weighted system `A x = b` a refit's pivot floor refused, judged,
    /// into `x`: `false` where it has no solution, or one withheld, which
    /// [`Fit::ill`] then says. `square` is `Σ c y²` in the system's own
    /// centring, `size` Kish's size of the weights `c`, and `p` the
    /// coefficients fitted.
    #[cold]
    #[inline(never)]
    pub(super) fn past_floor(
        &mut self,
        (a, b): (&[f64], &[f64]),
        (square, size, p): (f64, f64, usize),
        x: &mut Vec<f64>,
    ) -> bool {
        if self.dependent != Some(true) {
            return false;
        }
        let Some(past) = solve_judged(a, b, b.len()) else {
            return false;
        };
        if past
            .cost
            .is_some_and(|c| c.shows_a_loss(c.of_square(square), size, p as f64, None))
        {
            self.ill = true;
            return false;
        }
        *x = past.x;
        true
    }
}

impl Expectile {
    /// Target `j`'s one-pass solve where the pivot floor refused the system
    /// in the working space, of the slopes about the means with an intercept.
    #[cold]
    #[inline(never)]
    pub(super) fn solve_past_floor(&mut self, j: usize) {
        let off = usize::from(self.cfg.fit_intercept);
        let k = self.work.b.len();
        let Some(past) = solve_judged(&self.work.a, &self.work.b, k) else {
            self.solve_failures += u64::from(self.fitted[j]);
            return;
        };
        let g = &self.gram[j];
        let mean = |i: usize| if off == 1 { g[at(i + 1, 0)] } else { 0.0 };
        // The newest row's leverage: its share of the weight, and its
        // distance from the means.
        let d: Vec<f64> = (self.work.x[off..].iter().enumerate())
            .map(|(i, x)| x - mean(i))
            .collect();
        let from: f64 = (past.factor.solve(&d, k, 1).iter().zip(&d))
            .map(|(a, b)| a * b)
            .sum();
        let share = self.work.newest.get(j).map_or(1.0, |c| c / self.s[j]);
        let leverage = share * (off as f64 + from);
        let level = self.cross[j][0] - (0..k).map(|i| mean(i) * past.x[i]).sum::<f64>();
        if leverage.is_nan() || leverage > 0.5 || !level.is_finite() {
            // Nothing was lost where there was nothing.
            self.solve_failures += u64::from(self.fitted[j]);
            return;
        }
        let ill = past.cost.is_some_and(|c| {
            let rows = self.rows[j] as f64;
            !c.inside_rounding(c.explained, rows, None)
        });
        self.solve_failures += u64::from(past.refused) + u64::from(ill);
        let beta = &mut self.beta[j];
        if off == 1 {
            beta[0] = level;
        }
        beta[off..].copy_from_slice(&past.x);
        self.fitted[j] = !ill;
    }

    /// Whether target `j`'s fit is withheld for its condition (the module
    /// docs).
    #[inline]
    pub(super) fn withheld_fit(&self, j: usize) -> bool {
        !self.fitted[j]
            && match self.window {
                Some(_) => self.beta[j].iter().any(|b| b.is_nan()),
                None => self.beta[j].iter().any(|&b| b != 0.0),
            }
    }
}
