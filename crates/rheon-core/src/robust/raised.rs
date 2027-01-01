//! A singular system: what the fit is solved from, and when it is withheld.
//!
//! Each solve of [`Robust`] is a least-squares system `A β = b`: Huber's of
//! the rows at their weights, the quantile's of the band's rows and the
//! nudges, one Newton step of the smoothed loss. Where the features are
//! dependent, or nearly, `A` is singular to within its rounding, and a factor
//! of it, where the rounding leaves one, solves to coefficients that are
//! rounding too. So it is judged as [`crate::EwRidge`]'s is
//! ([`FactorWork::factor_judged`](crate::solve::FactorWork::factor_judged)):
//! past the condition at which a solve keeps a digit, `ε a_ii` is added to
//! each of its diagonal entries for the first `ε` that brings it inside.
//!
//! Along an exact dependence the raise costs nothing. Along a near one it
//! drops what the target has there, and the refinement step `d` of
//! [`Certificate`] shows part of it: `rise = d'(A + 2R) d`, `R` the raise, a
//! lower bound on how far the raised fit's objective stands above the
//! system's own least. It is measured in the fit's sampling error. `ewridge`'s
//! is read from the target's sum of squares; an M-estimator's comes from its
//! own sandwich,
//!
//! ```text
//! Cov(β) = (V / n) A⁻¹,    V = E[ψ²] / E[ψ']²
//! ```
//!
//! with `n` Kish's size of the rows and `A` in the mean form, so that a fitted
//! value's squared standard error, averaged over the rows, is `V p / n`, and
//! `V` takes the place of the mean squared residual:
//!
//! - **Huber**: `V = s²`, `s` the residual scale. The cut's own factor lies
//!   between 1 and π/2 at normal errors for any `δ`, and the threshold is no
//!   finer than that.
//! - **Quantile**: a band row enters at `ω / (2 h/s)`, so the band's weight
//!   over the rows', `f̂ = W_J / W`, is the errors' density at the quantile in
//!   units of `1/s`, and `V = s² τ(1 − τ) / f̂²`. The rows of the warm-up
//!   are least-squares ones, for which `V` is the errors' variance: the
//!   larger of the two is taken, with `s²` for it. A median's `s²` is under
//!   the variance at heavy tails, so there a near pair the target does not
//!   need is withheld more often than its noise asks, until the refit or the
//!   decay lets those rows go. The running mean of the squared residuals is
//!   no better: it is taken about the predicted quantile, before each row, so
//!   it also holds the quantile's distance from the mean and what the first
//!   fits miss by, and in the place of `s²` it served rows wrong whose target
//!   needs the difference.
//!
//! The scale is of the rows' out-of-sample residuals, so it holds the loss the
//! raise makes: what is withheld is a loss that shows beside itself, as
//! `ewridge`'s is.
//!
//! **A withheld fit is learned from.** Both losses read the row through the
//! prediction the fit makes of it (its weight, its side, the scale), so a fit
//! that is withheld goes on predicting for the model, as one short of
//! `min_weight` does, and only the output is null. The slot keeps its
//! coefficients and has no data shares, which no served fit is without: the
//! mark a saved state carries.

use std::sync::OnceLock;

use super::{PendingShares, Robust, RobustLoss, SolveScratch};
use crate::SpdFactor;
use crate::ewridge::certified::Certificate;
use crate::solve::{Judged, OverMoments, raises};

/// What a slot's solve leaves beside the coefficients it writes, with the
/// coefficient slots its data shares go to in [`SolveScratch`]'s `to`; `None`
/// where no column was kept.
pub(super) type Solved = Option<SolvedSystem>;

/// The system a slot's solve solved.
pub(super) struct SolvedSystem {
    pub(super) factor: SpdFactor,
    /// The ridge on its diagonal.
    pub(super) lam: f64,
    /// What it was raised by besides ([`PendingShares::raised`]).
    pub(super) raised: Vec<f64>,
    /// Whether the raise cost the fit more than its own noise
    /// ([`Robust::judge_raised`]): the slot is then withheld.
    pub(super) ill: bool,
}

impl SolvedSystem {
    /// A system solved as given, `lam` the ridge on its diagonal.
    pub(super) fn as_given(factor: SpdFactor, lam: f64) -> Self {
        Self {
            factor,
            lam,
            raised: Vec::new(),
            ill: false,
        }
    }
}

impl Robust {
    /// Slot `slot`'s data shares, to be taken when something reads them
    /// ([`PendingShares`]): of the system `sys`, and the
    /// coefficient slot each kept column's share goes to in `sc.to`. Written
    /// into the slot's pending shares where it holds some, whose factor goes
    /// back to `sc` as a spare: the same shares as new ones, without their
    /// lists.
    pub(super) fn keep_shares(
        &mut self,
        sc: &mut SolveScratch,
        slot: usize,
        sys: SolvedSystem,
        k: usize,
        c: usize,
    ) {
        let SolvedSystem {
            factor: f,
            lam,
            raised,
            ill: _,
        } = sys;
        let refined = self.ridge_by_curvature && raised.is_empty();
        let set = self.cfg.set_of(c);
        let intercept = self.cfg.fit_intercept;
        match &mut self.support.pending[slot] {
            Some(p) => {
                sc.give(std::mem::replace(&mut p.factor, f));
                p.lam = lam;
                p.refined = refined;
                p.raised = raised;
                p.to.clone_from(&sc.to);
                p.k = k;
                p.intercept = intercept;
                match (set, &mut p.set) {
                    (Some(set), Some(held)) => {
                        held.clear();
                        held.extend_from_slice(set);
                    }
                    (set, held) => *held = set.map(<[usize]>::to_vec),
                }
                p.shares = OnceLock::new();
            }
            empty => {
                *empty = Some(PendingShares {
                    factor: f,
                    lam,
                    refined,
                    raised,
                    to: sc.to.clone(),
                    k,
                    intercept,
                    set: set.map(<[usize]>::to_vec),
                    shares: OnceLock::new(),
                });
            }
        }
    }

    /// Factorize the band system in `sc` ([`Robust::band_system_into`]),
    /// judged. Centred, it is a ridge over a Gram that its rows built one by
    /// one, whose rounding their count bounds ([`OverMoments`]); through the
    /// origin the means' product is added back, and it goes the long way.
    pub(super) fn factor_band(&self, j: usize, sc: &mut SolveScratch) -> Judged {
        let over = self
            .cfg
            .fit_intercept
            .then(|| OverMoments::live(self.cfg.ridge, self.cov[j].rows_learned()));
        let k = sc.keep.len();
        sc.work.factor_judged(&sc.a, k, over, &mut sc.raised)
    }

    /// Take the raise `eps`, reached after `refused` systems, into the system
    /// solved for target `j`, and judge what it cost: `a` the system as given,
    /// `b` its right-hand side and `sol` its solution, `unit` times the mean
    /// form's.
    #[cold]
    #[inline(never)]
    pub(super) fn judge_raised(
        &self,
        j: usize,
        sys: &mut SolvedSystem,
        refused: u32,
        eps: f64,
        (a, b, sol): (&[f64], &[f64], &[f64]),
        unit: f64,
    ) {
        let k = sol.len();
        sys.raised = raises(k, |i| a[i * k + i], eps).collect();
        let mut of = Vec::new();
        Certificate::of_into(&sys.factor, (a, b, sol), (k, 1), eps, &mut of);
        sys.factor.mark_raised(refused, eps);
        // A state saved before the fit learned from its own prediction learns
        // from the output's, and goes on as it was saved.
        if self.cfg.min_weight_holds_learning {
            return;
        }
        // With no scale there is no error to measure by.
        let (Some(v), Some(c)) = (self.unit_variance(j), of.first()) else {
            return;
        };
        let centred = self.cfg.fit_intercept && !self.cfg.ridge_scale;
        let p = (k + usize::from(centred)) as f64;
        let rss = unit * v;
        let sums = (c.explained + rss, rss);
        sys.ill = c.shows_a_loss(sums, self.target_kish_obs(j), p, None);
    }

    /// `V` of the module docs: `n` times the variance of a fitted value, over
    /// its leverage in the mean form. `None` without a residual scale.
    pub(super) fn unit_variance(&self, j: usize) -> Option<f64> {
        let s = self.residual_scale(j)?;
        let score = match self.cfg.loss {
            RobustLoss::Huber { .. } => 1.0,
            RobustLoss::Quantile { tau } => {
                let per_density = self.wobs[j] / self.wj[j];
                (tau * (1.0 - tau) * per_density * per_density).max(1.0)
            }
        };
        Some(s * s * score)
    }

    /// Whether slot `slot`'s fit is withheld for its condition
    /// ([`Self::judge_raised`]): it has coefficients and no data shares. That
    /// it has coefficients is the caller's to know.
    #[inline]
    pub(super) fn slot_ill(&self, slot: usize) -> bool {
        self.support.none_of(slot)
    }

    /// Null the predictions of the slots withheld for their condition,
    /// returning whether any was.
    #[inline]
    pub(super) fn mask_ill(&self, pred: &mut [f64]) -> bool {
        let mut any = false;
        for (slot, p) in pred.iter_mut().enumerate() {
            if self.slot_ill(slot) && !p.is_nan() {
                *p = f64::NAN;
                any = true;
            }
        }
        any
    }
}
