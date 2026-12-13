//! The penalty a [`Robust`] fit adds to the matrix it inverts, in the units
//! of a sum over rows ([`crate::OnlineModel::bread_penalty_into`]): as
//! [`crate::EwRidge`]'s. On the means, `λ w` on each slope of the set, times
//! the feature's squared scale under `standardize` (the scale the solve
//! standardizes by); on the sums (`ridge_scale`, Huber only), `p λ` on
//! every coefficient of the set, the intercept too, `p` the product of the
//! decays the target's sums have aged by. The sandwich it is added to keeps
//! its own bread beside it: Huber's weighs a row by its score's slope, and
//! a quantile fit's reads the penalty over its errors' density.
//!
//! A quantile fit solves the check loss smoothed over its band of
//! half-width `h` times `2h`: a band row is a least-squares row, whose
//! Hessian in the loss is `1/(2h)` of its Gram's. Its ridge sits beside
//! that Gram, so in the loss's own units the penalty is `λ w D / (2h)`, and
//! that is what it returns, at the band the next row is drawn in. In the
//! Gram's units, `λ w D`, it was off by the band's width, so its standard
//! errors did not scale with the target. While the target has no scale
//! there is no band, the fit takes least-squares rows, and the sandwich
//! reads no penalty.

use super::{Robust, RobustLoss};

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
            let p = cov.prior_scale() * ridge;
            if off == 1 {
                out[0] = p;
            }
            for f in (0..self.cfg.n_features).filter(|&f| in_set(f)) {
                out[f + off] = p;
            }
            return true;
        }
        // The band's width in the loss, `2h`, a quantile fit's (above).
        let band = match self.cfg.loss {
            RobustLoss::Huber { .. } => 1.0,
            RobustLoss::Quantile { .. } => {
                let Some(scale) = self.residual_scale(j) else {
                    return false;
                };
                let k = self.cfg.k_total() as f64;
                let rows = self.nobs.get(j).copied().unwrap_or(0.0);
                let floor = (k / rows).powf(0.4);
                2.0 * scale * self.cfg.quantile_eps.max(floor)
            }
        };
        if !(band.is_finite() && band > 0.0) {
            return false;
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
            out[f + off] = ridge * w * d2 / band;
        }
        true
    }
}
