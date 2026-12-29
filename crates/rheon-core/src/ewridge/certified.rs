//! Whether a fit solved from a raised system is still a least-squares fit.
//!
//! A system `A β = b` past the condition at which a solve keeps a digit is
//! solved with `R = diag(r_i)` on its diagonal
//! ([`crate::solve::FactorWork::factor_judged`]). Along an exact dependence
//! between columns that costs nothing: the direction explains none of the
//! target. Along one that is only nearly dependent the raise drops what the
//! target has there, and the held sums can show part of the loss.
//!
//! The solution `β` of `(A + R) β = b` leaves `b − A β = R β`. One step of
//! refinement, `d = (A + R)⁻¹ R β`, leaves `R d`, and lowers the residual sum
//! of squares (the penalties of a ridge or a prior among it)
//!
//! ```text
//! RSS(β) = s_yy − b·β − Σ r_i β_i²
//! rise   = RSS(β) − RSS(β + d) = Σ r_i d_i (β_i + d_i) = d'(A + 2R) d ≥ 0
//! ```
//!
//! Least squares is lower still, so `rise` is a lower bound on what the raise
//! cost. In units of the squared standard error of a fitted value, averaged
//! over the rows (`σ² p / n`, `σ² = n RSS / ν`, `ν = n − p`, all in the
//! mean-form sums), it is `rise ν / (p RSS)`. A target for which that is
//! above [`SE_SHARE`] squared is withheld.
//!
//! The bound is no more than the sums hold: of two columns closer than their
//! rounding resolves, the difference is in no sum, and they are fitted as
//! one whatever the target does along it.

use super::{Cross, EwRidge, GramKish, Parts, Solved, TargetGaps, TargetMoments, prior};
use crate::EwCov;
use crate::solve::{SpdFactor, raises};

/// The standard errors of a fitted value, root mean square over the rows, by
/// which the sums must show a raised fit to miss least squares for it to be
/// withheld: the size at which a bias counts as an error in the fit, whatever
/// it bought.
pub(super) const SE_SHARE: f64 = 0.1;

/// What the sums show of one raised solution, in the system's units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Certificate {
    /// The drop in the residual sum of squares of the refinement step.
    pub(super) rise: f64,
    /// `b·β + Σ r_i β_i²`: `s_yy` less the residual sum of squares.
    pub(super) explained: f64,
    /// The largest residual the step leaves in the normal equations, `r_i
    /// |d_i|`, over its column's scale `s_i`, the root of its diagonal.
    pub(super) left: f64,
    /// `Σ s_i |β_i + d_i|`: beside the target's own scale, what the rounding
    /// of the sums is multiplied by in those equations.
    pub(super) reach: f64,
}

impl Certificate {
    /// Of the solutions `sol` (`m` of them, `k` entries each) that `f`, the
    /// factor of `a` raised to rung `eps`, gave for the right-hand sides `b`.
    #[cold]
    #[inline(never)]
    pub(super) fn of_into(
        f: &SpdFactor,
        (a, b, sol): (&[f64], &[f64], &[f64]),
        (k, m): (usize, usize),
        eps: f64,
        out: &mut Vec<Self>,
    ) {
        let r: Vec<f64> = raises(k, |i| a[i * k + i], eps).collect();
        let left_by: Vec<f64> = sol
            .chunks_exact(k)
            .flat_map(|beta| beta.iter().zip(&r).map(|(b, r)| r * b))
            .collect();
        let step = f.solve(&left_by, k, m);
        out.clear();
        for ((beta, d), b) in sol
            .chunks_exact(k)
            .zip(step.chunks_exact(k))
            .zip(b.chunks_exact(k))
        {
            let mut c = Self {
                rise: 0.0,
                explained: 0.0,
                left: 0.0,
                reach: 0.0,
            };
            for i in 0..k {
                let scale = (r[i] / eps).sqrt();
                let next = beta[i] + d[i];
                c.rise += r[i] * d[i] * next;
                c.explained += (b[i] + r[i] * beta[i]) * beta[i];
                c.left = c.left.max(r[i] * d[i].abs() / scale);
                c.reach += scale * next.abs();
            }
            out.push(c);
        }
    }

    /// Whether the sums show the solution to be more than [`SE_SHARE`]
    /// standard errors from least squares: `square` the target's second
    /// moment in the system's units, `n` Kish's size of its rows and `p` the
    /// unknowns solved for.
    ///
    /// With no degree of freedom left there is no standard error to measure
    /// by, and the gates on a fit of too few rows judge it. And where the
    /// step's residual is inside the rounding of the sums, about `√n u` of
    /// the products they add, the solution is a least-squares one as far as
    /// they can say: a target with no noise has a residual sum of squares of
    /// rounding alone, and a ratio to that says nothing.
    pub(super) fn shows_a_loss(&self, square: f64, n: f64, p: f64) -> bool {
        let nu = n - p;
        if nu.is_nan() || nu <= 0.0 {
            return false;
        }
        let rounding = (2.0 * n + 5.0).sqrt() * (0.5 * f64::EPSILON);
        if self.left <= rounding * (square.max(0.0).sqrt() + self.reach) {
            return false;
        }
        let rss = (square - self.explained).max(0.0);
        self.rise * nu > SE_SHARE * SE_SHARE * p * rss
    }
}

#[cfg(test)]
thread_local! {
    /// The residual sum of squares, the size and the unknowns the last target
    /// was judged by on this thread.
    pub(super) static LAST_JUDGED: std::cell::Cell<(f64, f64, f64)> =
        const { std::cell::Cell::new((0.0, 0.0, 0.0)) };
}

/// The accumulators a solve read: the live ones, or a window's.
#[derive(Clone, Copy)]
pub(super) struct Held<'a> {
    pub(super) cov: &'a EwCov,
    pub(super) cross: &'a Cross,
    pub(super) tm: Option<&'a TargetMoments>,
    pub(super) wj: &'a [f64],
}

impl EwRidge {
    /// Judge the solutions of a raised system for the targets `readers`, from
    /// the certificates the solve left in `parts`: `parts.withheld` says which
    /// are withheld, and the return whether any is. Read before the raise is
    /// taken into the solve's penalties ([`Solved::take_raise`]).
    ///
    /// A target whose second moment is not held for the solve is served, and
    /// so is one whose rows are not the Gram's (`target_gaps = "pairwise"`,
    /// absent on some): its normal equations are not those of a least-squares
    /// problem, so neither side of the comparison is what it stands for.
    #[cold]
    #[inline(never)]
    pub(super) fn judge_raised(
        &self,
        solved: &Solved,
        readers: &[usize],
        zidx: &[usize],
        held: Held<'_>,
        parts: &mut Parts,
    ) -> bool {
        let sizes: GramKish<'_> = self.gram_kish();
        let p = (solved.keep.len() + usize::from(solved.centred)) as f64;
        let pairwise = self.cfg.target_gaps == TargetGaps::Pairwise;
        let mut withheld = std::mem::take(&mut parts.withheld);
        withheld.clear();
        withheld.extend(
            readers
                .iter()
                .zip(&parts.raised.certificates)
                .map(|(&j, c)| {
                    let (Some(tm), Some(n)) = (held.tm, sizes.of(self.acc.grams.of[j])) else {
                        return false;
                    };
                    if pairwise && held.wj[j] != held.cov.n_eff() {
                        return false;
                    }
                    let mean = tm.means()[j];
                    let about = if solved.centred { 0.0 } else { mean * mean };
                    let square = solved.scale * (tm.vars()[j] + about)
                        + self.penalty_at_its_centres(solved, j, zidx, held.cross, parts);
                    #[cfg(test)]
                    LAST_JUDGED.set((square - c.explained, n, p));
                    c.shows_a_loss(square, n, p)
                }),
        );
        let any = withheld.contains(&true);
        parts.withheld = withheld;
        any
    }

    /// The part of a solve's objective that no coefficient moves, beside the
    /// target's own square: a ridge toward `coef_prior`, `Σ ρ_i s_i² c_i²`,
    /// and a parent's prior, `Σ τ s_i² b_i²`, with `α (ȳ − b_0)²` where the
    /// intercept it pools was eliminated into the slopes' system.
    fn penalty_at_its_centres(
        &self,
        solved: &Solved,
        j: usize,
        zidx: &[usize],
        cross: &Cross,
        parts: &Parts,
    ) -> f64 {
        let c0 = self.cfg.coef_prior.as_ref().map(|c| &c[j]);
        let parent = self.dynamic_prior.as_deref().map(|f| f.0.as_slice());
        let bp = prior::valid_prior_of(parent, j, self.cfg.k_total());
        let tau = bp.and_then(|_| self.prior_tau(j)).unwrap_or(0.0);
        if c0.is_none() && tau == 0.0 {
            return 0.0;
        }
        let scaled = self.cfg.standardize || self.ridge_relative;
        let mut sum = 0.0;
        for (pos, &at) in solved.keep.iter().enumerate() {
            let z = zidx[at];
            // The centred solve hands its scales back only with its system.
            let s = match solved.s.get(pos) {
                Some(&s) => s,
                None if scaled => parts.scale[at - 1],
                None => 1.0,
            };
            let (shift, tau) = match solved.lam_intercept {
                Some(own) if pos == 0 => (own, 0.0),
                _ => (*solved.shift_diag.get(pos).unwrap_or(&solved.shift), tau),
            };
            let square = |c: f64| (s * c) * (s * c);
            sum += (shift - tau) * c0.map_or(0.0, |c| square(c[z]))
                + tau * bp.map_or(0.0, |b| square(b[z]));
        }
        if let (Some(share), Some(bp), false) = (solved.intercept_weight, bp, self.cfg.standardize)
        {
            let off = cross.my[j] - bp[0];
            sum += share * tau * off * off;
        }
        sum
    }
}
