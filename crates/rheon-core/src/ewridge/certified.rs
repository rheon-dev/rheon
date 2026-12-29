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
//! one whatever the target does along it. A window's sums, a difference of
//! two, hold the rounding of the whole stream's ([`Summed`]), so a short
//! window late in a long stream, or after the columns' level has moved far,
//! resolves less than the same rows fed alone.

use super::{Cross, EwRidge, Parts, Solved, TargetGaps, TargetMoments, prior};
use crate::EwCov;
use crate::solve::{SpdFactor, raises};

/// The standard errors of a fitted value, root mean square over the rows, by
/// which the sums must show a raised fit to miss least squares for it to be
/// withheld: the size at which a bias counts as an error in the fit, whatever
/// it bought.
pub(super) const SE_SHARE: f64 = 0.1;

/// What the sums show of one raised solution, in the system's units.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Certificate {
    /// The drop in the residual sum of squares of the refinement step.
    pub(super) rise: f64,
    /// `b·β + Σ r_i β_i²`: `s_yy` less the residual sum of squares.
    pub(super) explained: f64,
    /// The step, a column at a time.
    pub(super) step: Vec<StepAt>,
}

/// Column `i` of the refinement step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct StepAt {
    /// `r_i |d_i|`, the residual the step leaves in the normal equations.
    pub(super) left: f64,
    /// `|β_i + d_i|`.
    pub(super) next: f64,
    /// `s_i`, the root of the system's diagonal.
    pub(super) scale: f64,
}

/// The sums whose rounding a solve's hold: Kish's size of their rows, the
/// target's second moment and the root of each column's.
#[derive(Debug, Clone, Copy)]
pub(super) struct Summed<'a> {
    pub(super) n: f64,
    pub(super) square: f64,
    /// `None` for the system's own ([`StepAt::scale`]).
    pub(super) scales: Option<&'a [f64]>,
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
                step: Vec::with_capacity(k),
            };
            for i in 0..k {
                let next = beta[i] + d[i];
                c.rise += r[i] * d[i] * next;
                c.explained += (b[i] + r[i] * beta[i]) * beta[i];
                c.step.push(StepAt {
                    left: r[i] * d[i].abs(),
                    next: next.abs(),
                    scale: (r[i] / eps).sqrt(),
                });
            }
            out.push(c);
        }
    }

    /// Whether the sums show the solution to be more than [`SE_SHARE`]
    /// standard errors from least squares: `square` the target's second
    /// moment in the system's units, `n` Kish's size of its rows, `p` the
    /// unknowns solved for and `summed` what the sums were formed from.
    ///
    /// With no degree of freedom left there is no standard error to measure
    /// by, and the gates on a fit of too few rows judge it. And where the
    /// step's residual is inside the rounding of the sums the solution is a
    /// least-squares one as far as they can say: a target with no noise has
    /// a residual sum of squares of rounding alone, and a ratio to that says
    /// nothing.
    pub(super) fn shows_a_loss(&self, square: f64, n: f64, p: f64, summed: Summed<'_>) -> bool {
        let nu = n - p;
        if nu.is_nan() || nu <= 0.0 || self.inside_rounding(summed) {
            return false;
        }
        let rss = (square - self.explained).max(0.0);
        self.rise * nu > SE_SHARE * SE_SHARE * p * rss
    }

    /// Whether the residual the step leaves is one the rounding of the sums
    /// makes. A co-moment of columns `i` and `j` summed over `n` rows in the
    /// mean form is off by about `√n u s_i s_j`, so equation `i` by `√n u
    /// s_i (s_y + Σ_j s_j |β_j + d_j|)`.
    ///
    /// The step takes that rounding through `ε (H + ε I)⁻¹`, `H` the system
    /// scaled to a unit diagonal, which lengthens no vector but spreads one
    /// equation's part over the others. So the residual is read in the
    /// system's own scales, against the most any equation can bring in them:
    /// where the sums subtracted from were wider in one column than in
    /// another (its level has moved), that column's rounding is in the
    /// equations of the columns it depends on.
    fn inside_rounding(&self, summed: Summed<'_>) -> bool {
        let (mut left, mut wider, mut reach) = (0.0f64, 1.0f64, 0.0);
        for (i, at) in self.step.iter().enumerate() {
            let scale = summed.scales.map_or(at.scale, |s| s[i].max(at.scale));
            left = left.max(at.left / at.scale);
            wider = wider.max(scale / at.scale);
            reach += scale * at.next;
        }
        let rounding = (2.0 * summed.n + 5.0).sqrt() * (0.5 * f64::EPSILON);
        left <= rounding * (wider * (summed.square.max(0.0).sqrt() + reach))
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
        let Some(&first) = readers.first() else {
            return false;
        };
        let g = self.acc.grams.of[first];
        let live = &self.acc.grams.grams[g];
        // A window's sums are the live ones less those at its edge, `C_R = (W
        // C − W_u C_u) / W_R`, and hold the rounding of what was subtracted:
        // the live sums' own, over the live rows, times `W / W_R`. Read with
        // `√(W/W_R · C_ii)` for `s_i`, and the target's likewise, the live
        // sums' rounding has that factor.
        let by =
            (!std::ptr::eq(live, held.cov)).then(|| solved.scale * live.n_eff() / held.cov.n_eff());
        let scales: Option<Vec<f64>> = by.map(|by| {
            let square = |z: usize| {
                if solved.centred {
                    live.cov(z, z)
                } else {
                    live.raw(z, z)
                }
            };
            let of = |(pos, &at): (usize, &usize)| {
                (by * square(zidx[at])).sqrt() / self.unit_of(solved, pos, at, parts)
            };
            solved.keep.iter().enumerate().map(of).collect()
        });
        let second_moment = |tm: &TargetMoments, j: usize| {
            let mean = tm.means()[j];
            let about = if solved.centred { 0.0 } else { mean * mean };
            tm.vars()[j] + about
        };
        let (size, live_size) = (self.gram_kish().of(g), live.n_kish());
        let p = (solved.keep.len() + usize::from(solved.centred)) as f64;
        let pairwise = self.cfg.target_gaps == TargetGaps::Pairwise;
        let mut withheld = std::mem::take(&mut parts.withheld);
        withheld.clear();
        withheld.extend(
            readers
                .iter()
                .zip(&parts.raised.certificates)
                .map(|(&j, c)| {
                    let (Some(tm), Some(n), Some(live_n)) = (held.tm, size, live_size) else {
                        return false;
                    };
                    if pairwise && held.wj[j] != held.cov.n_eff() {
                        return false;
                    }
                    let square = solved.scale * second_moment(tm, j)
                        + self.penalty_at_its_centres(solved, j, zidx, held.cross, parts);
                    let summed = Summed {
                        n: live_n,
                        square: by
                            .map_or(square, |by| square.max(by * second_moment(&self.acc.tm, j))),
                        scales: scales.as_deref(),
                    };
                    #[cfg(test)]
                    LAST_JUDGED.set((square - c.explained, n, p));
                    c.shows_a_loss(square, n, p, summed)
                }),
        );
        let any = withheld.contains(&true);
        parts.withheld = withheld;
        any
    }

    /// What the system divided its column `pos`, position `at` of the
    /// combo's, by. The centred solve hands its scales back only with its
    /// system.
    fn unit_of(&self, solved: &Solved, pos: usize, at: usize, parts: &Parts) -> f64 {
        match solved.s.get(pos) {
            Some(&s) => s,
            None if self.cfg.standardize || self.ridge_relative => parts.scale[at - 1],
            None => 1.0,
        }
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
        let mut sum = 0.0;
        for (pos, &at) in solved.keep.iter().enumerate() {
            let z = zidx[at];
            let s = self.unit_of(solved, pos, at, parts);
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
