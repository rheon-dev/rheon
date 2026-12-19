//! The penalty a [`Robust`] fit adds to the matrix it inverts, in the units
//! of a sum over rows ([`crate::OnlineModel::bread_penalty_into`]): as
//! [`crate::EwRidge`]'s. On the means, `λ w` on each slope of the set, times
//! the feature's squared scale under `standardize` or variance-relative ridge
//! (the scale the solve standardizes by); on the sums (`ridge_scale`, Huber
//! only), `p λ m` on every coefficient of the set, the intercept too, `p` the
//! product of the decays the target's sums have aged by and `m` its rows'
//! mean weight ([`Robust::sum_unit`]). The sandwich it is
//! added to keeps its own bread beside it: Huber's weighs a row by its
//! score's slope, and a quantile fit's keeps the Gram `B` directly and scales
//! its covariance by `1 / f²`, where `f` is the residual density at the
//! quantile.
//!
//! Because a quantile fit places `λ D²` directly on the mean-form band Gram
//! (so its Hessian is `f (B + λ w D²)`), the bread penalty enters as `λ w D²`
//! directly in Gram units with neither band width nor density dividing it;
//! the `1 / f²` factor on the covariance then preserves exact target-scale
//! equivariance while matching the fit's own shrinkage `1 / (1 + λ)`.

use super::Robust;

impl Robust {
    /// Slot `slot`'s penalty at a weight sum `w`, written over `out` in
    /// `coefficients`' layout: `false` for a slot the model does not have.
    pub(super) fn bread_penalty(&self, slot: usize, w: f64, out: &mut Vec<f64>) -> bool {
        let nc = self.cfg.n_sets();
        if slot >= self.cfg.n_targets * nc {
            return false;
        }
        let (j, c) = (slot / nc, slot % nc);
        let Some(cov) = self.cov.get(j) else {
            return false;
        };
        let off = usize::from(self.cfg.fit_intercept);
        let set = self.cfg.set_of(c);
        let ridge = self.cfg.ridge;
        out.clear();
        out.resize(self.cfg.k_total(), 0.0);
        let in_set = |f: usize| set.is_none_or(|set| set.contains(&f));
        if self.cfg.ridge_scale {
            let p = cov.prior_scale() * ridge * self.sum_unit(j);
            if off == 1 {
                out[0] = p;
            }
            for f in (0..self.cfg.n_features).filter(|&f| in_set(f)) {
                out[f + off] = p;
            }
            return true;
        }
        let scaled = self.scales_relative();
        let (mut s, mut keep) = (Vec::new(), Vec::new());
        if scaled {
            self.band_scales_into(j, &mut s, &mut keep);
        }
        for f in (0..self.cfg.n_features).filter(|&f| in_set(f)) {
            let d2 = if !scaled {
                1.0
            } else if keep.contains(&f) {
                s.get(f).map_or(0.0, |v| v * v)
            } else {
                0.0
            };
            out[f + off] = ridge * w * d2;
        }
        true
    }
}
