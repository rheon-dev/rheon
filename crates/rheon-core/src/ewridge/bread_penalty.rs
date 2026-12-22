//! The penalty an [`EwRidge`] fit adds to the matrix it inverts, in the
//! units of a sum over rows: what a robust sandwich adds to its bread so
//! that its covariance is this fit's ([`crate::OnlineModel::bread_penalty_into`]).
//!
//! The mean-form fit solves `(S + λ D) β = r` over weighted means, `D` the
//! identity on the slopes and, under `standardize`, the features' variances
//! (their mean squares through the origin): times the weight `w` of the
//! rows a sandwich reads, its bread's units, that is `λ w D`. The sum-form
//! fit (`ridge_scale = "sum"`) adds `p λ` to every coefficient, the
//! intercept too, `p` the product of the decays its prior has aged by. A
//! dynamic prior of strength `τ` (`prior_weight` rows of the target's mean
//! weight, [`EwRidge::prior_tau`]) adds `τ` on the
//! coefficients it pools, as the fit adds it, scaled as the ridge is under
//! `standardize`.

use super::{EwRidge, SystemKept};

impl EwRidge {
    /// Slot `slot`'s penalty at a weight sum `w`, written over `out` in
    /// `coefficients`' layout: `false` for a slot the model does not have,
    /// or whose system cannot be read (a held block not yet merged).
    pub(super) fn bread_penalty(&self, slot: usize, w: f64, out: &mut Vec<f64>) -> bool {
        let (nc, k) = (self.cfg.n_combos(), self.cfg.k_total());
        let nr = self.cfg.ridge.len();
        if nc == 0 || nr == 0 || slot >= self.cfg.n_targets * nc {
            return false;
        }
        let (j, c) = (slot / nc, slot % nc);
        let (fs, r) = (c / nr, c % nr);
        let ridge = self.cfg.ridge[r];
        let icpt = self.cfg.fit_intercept;
        let off = usize::from(icpt);
        let tau = self.prior_tau(j).filter(|_| {
            super::prior::valid_prior_of(
                self.dynamic_prior.as_deref().map(|f| f.0.as_slice()),
                j,
                k,
            )
            .is_some()
        });
        // The intercept's prior, where the prior pools it
        // (`prior_include_intercept`); the slopes' is `tau` itself.
        let tau0 = tau.filter(|_| self.cfg.prior_include_intercept);
        // The combo's features, as coefficient positions.
        let all = 0..self.cfg.n_features;
        let set: &[usize] = self.cfg.feature_sets.get(fs).map_or(&[], |f| &f.1);
        let features = |f: &mut dyn FnMut(usize)| {
            if self.cfg.feature_sets.is_empty() {
                all.clone().for_each(|i| f(i + off));
            } else {
                set.iter().for_each(|&i| f(i + off));
            }
        };
        out.clear();
        out.resize(k, 0.0);
        let mut kept = SystemKept::default();
        let need = self.cfg.ridge_scale || self.cfg.standardize || self.ridge_relative;
        let sys = if need {
            match self.system(j, &mut kept) {
                Some(sys) => Some(sys),
                None => return false,
            }
        } else {
            None
        };
        if let Some(sys) = sys.as_ref().filter(|_| self.cfg.ridge_scale) {
            let ps = sys.cov.prior_scale() * self.sum_unit(j);
            if icpt {
                out[0] = ps * ridge + tau0.unwrap_or(0.0);
            }
            features(&mut |i| out[i] = ps * ridge + tau.unwrap_or(0.0));
            return true;
        }
        if icpt {
            // The mean form leaves the intercept free; a pooled prior on it
            // is `τ`, unscaled.
            out[0] = tau0.unwrap_or(0.0);
        }
        let r_w = ridge * w;
        let t = tau.unwrap_or(0.0);
        let scale_ridge = self.cfg.standardize || self.ridge_relative;
        let scale_prior = self.cfg.standardize;
        features(&mut |i| {
            // Under `standardize` or variance-relative default ridge, the
            // fit's scale of the feature: its variance, or its mean square
            // through the origin. `prior_weight` scales only under
            // `standardize`.
            let d2 = sys.as_ref().map_or(1.0, |sys| {
                if icpt {
                    sys.cov.cov(i, i).max(0.0)
                } else {
                    sys.cov.raw(i, i).max(0.0)
                }
            });
            out[i] =
                r_w * if scale_ridge { d2 } else { 1.0 } + t * if scale_prior { d2 } else { 1.0 };
        });
        true
    }
}
