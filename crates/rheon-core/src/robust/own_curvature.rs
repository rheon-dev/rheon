//! The curvature a row outside a quantile fit's band brings it, and when it
//! enters the band by it (the module docs of [`super`]; docs/PLAN.md task 1129).

use super::BandSystem;
use super::{Robust, RobustLoss};

impl Robust {
    /// Whether the row in `zbuf`, entering at the weight `w` a Gram that holds
    /// `aged` of it, gives a feature of target `j` its first spread there: one
    /// whose variance in the band is 0 (through the origin, whose mean square
    /// is), which the row's deviation from its mean, past a rounding
    /// ([`crate::comp::resolved`]), brings above 0 in the doubles (or, through
    /// the origin, whose updated mean's square becomes positive). So a row
    /// that could not is none, and no row does it twice.
    ///
    /// Such a feature has no slope: its column is left out of the solve, or
    /// held by the ridge alone. A row outside the band that moves one had no
    /// curvature to step against. It stepped as if the feature had not moved,
    /// or not at all, and where it stepped the feature's cross-moment grew with
    /// nothing beside it until a row fell inside the band and gave it a sliver
    /// of variance: an indicator of effect 5 that turned on for good got a
    /// slope of 209 (task 1129). So the row brings its own curvature, the check
    /// loss's secant: it enters as a least-squares row at its own target and
    /// the weight
    ///
    /// ```text
    /// v = w s |psi(r)| / |r|
    /// ```
    ///
    /// whose score at the fit it was scored with, `v r z`, is the nudge's, and
    /// whose least is at the row's own target, so that the row's fit moves
    /// toward its target and never past it. It is the loss's secant at that fit
    /// and not a bound on the loss: off the median the parabola of a row on the
    /// lighter side lies under the loss beyond the target. `|r| >= h`, so `v`
    /// is under twice a band row's weight. The target is then solved on that
    /// row, since every row until the next solve would be scored without the
    /// feature; from there on the feature has spread and the rules in place
    /// hold.
    pub(super) fn gives_first_spread(&self, j: usize, aged: f64, w: f64) -> bool {
        let cov = &self.cov[j];
        let total = aged + w;
        // The Gram's own step, as `EwCov::update` rounds it.
        let (a, b) = (aged / total, w / total);
        let ab = a * b;
        let intercept = self.cfg.fit_intercept;
        (usize::from(intercept)..self.cfg.k_total()).any(|i| {
            if !self.still(j, i) {
                return false;
            }
            let x = self.zbuf[i];
            let raw_d = cov.deviation(i, x);
            let d = crate::comp::resolved(raw_d, x, cov.mean(i));
            (ab * d) * d > 0.0
                || (!intercept && b > 0.0 && {
                    let (mut m1, mut lo1) = (cov.mean(i), cov.means_lo()[i]);
                    crate::comp::step_toward(&mut m1, &mut lo1, x, raw_d, a, b);
                    m1 * m1 > 0.0
                })
        })
    }

    /// Whether a column of target `j`'s kept system may have no spread, as
    /// [`Self::nudge_movement`] found it: one it left out, or one kept that
    /// makes the movement unbounded.
    pub(super) fn may_lack_spread(&self, j: usize, movement: f64) -> bool {
        let whole = |sys: &BandSystem| sys.keep.len() == self.cfg.n_features;
        movement == f64::INFINITY || !self.systems.0[j].as_ref().is_some_and(whole)
    }

    /// Whether any feature of a fitted quantile target `j` has no spread in
    /// the band: what a row inside the band asks before checking whether it
    /// gives one its first spread. Reading the Gram's diagonal directly avoids
    /// assuming a still feature has a zero slope (which fails under an absolute
    /// ridge after a refit, after a failed solve, or when variance underflows
    /// between solves).
    pub(super) fn may_have_stood_still(&self, j: usize) -> bool {
        matches!(self.cfg.loss, RobustLoss::Quantile { .. })
            && self.fitted(j)
            && (usize::from(self.cfg.fit_intercept)..self.cfg.k_total()).any(|i| self.still(j, i))
    }

    /// Whether slot `i` of target `j`'s Gram has no spread at all
    /// ([`Self::gives_first_spread`]).
    #[inline]
    pub(super) fn still(&self, j: usize, i: usize) -> bool {
        let cov = &self.cov[j];
        let spread = if self.cfg.fit_intercept {
            cov.cov(i, i)
        } else {
            cov.raw(i, i)
        };
        spread == 0.0
    }

    /// The cross-moments of the features target `j`'s band has no spread in
    /// set to 0, which is what rows inside it leave there. All else came from
    /// rows outside, with no curvature beside it: in a state saved before they
    /// entered the Gram ([`Self::gives_first_spread`]), or from the refit's
    /// last pass, which sums the nudges of every row it holds.
    pub(super) fn clear_still_features(&mut self, j: usize) {
        for i in usize::from(self.cfg.fit_intercept)..self.cfg.k_total() {
            if self.still(j, i) {
                self.cross[j][i] = 0.0;
                self.guard_clear_still_feature(j, i);
            }
        }
    }

    /// What the rows since the last solve have left of `resid`, a nudged
    /// row's residual at the fit it was scored with, for its own step.
    ///
    /// Those rows were all scored at that one fit, and each step was held to
    /// its own row's residual there. After a lasting shift of a feature they
    /// are the same row over again, every step the whole of the same
    /// residual, and the solve takes their sum: `m` rows bring the fit's
    /// error `e` to `(1 - m) e`, which grows without end from three rows a
    /// solve up. So the step is held to the residual at the fit the sums, as
    /// they stand, solve to,
    ///
    /// ```text
    /// y - (y_mean + u' A^-1 c)    (y - u' A^-1 (c + m y_mean) through the origin)
    /// ```
    ///
    /// `c` the scaled cross-moment, and to nothing where that fit is past the
    /// target already. A step so held is at most the projection, in `A`'s
    /// norm, of the fit as it stands onto the fits that meet the row's target:
    /// it brings its row to its target at most, however many rows the solve
    /// takes together. The caller reads it only where copies of the row's own
    /// step over the weight since the solve would pass the target. A row of a
    /// smaller step is one term of the score as before, though rows of greater
    /// leverage may have passed its target already
    /// (`copies_that_only_reach_the_target_leave_the_step_its_own`).
    ///
    /// `A^-1 u` is what [`Self::nudge_movement`] has just solved for.
    pub(super) fn left_of_residual(&self, j: usize, y: f64, resid: f64) -> f64 {
        let Some(sys) = self.systems.0[j].as_ref() else {
            return resid.abs();
        };
        let (cov, cross) = (&self.cov[j], &self.cross[j]);
        let ybar = self.ybar[j];
        let solved = sys.keep.iter().zip(self.nudge.work.solution());
        let left = if self.cfg.fit_intercept {
            let slopes: f64 = solved.map(|(&i, &v)| v * (cross[i + 1] / sys.s[i])).sum();
            crate::comp::dev(y, ybar, self.ybar_lo[j]) - slopes
        } else {
            let fit: f64 = solved
                .map(|(&i, &v)| v * ((cross[i] + cov.mean(i) * ybar) / sys.s[i]))
                .sum();
            y - fit
        };
        let toward = if resid.is_sign_negative() {
            -left
        } else {
            left
        };
        // One that is not a number is a fit that cannot be read: no step.
        toward.max(0.0).min(resid.abs())
    }
}
