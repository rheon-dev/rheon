//! `multinomial`'s serving gate: each class contrast's standard error at the
//! row, read from the factor the last step formed (the module docs,
//! *Serving*).

use super::*;

impl Multinomial {
    /// `glm`'s gate at the row (the module docs, *Serving*): every class
    /// contrast `z_a − z_b`'s standard error at `x`, read from the fit's
    /// information `H = G + P` (`P` at [`Multinomial::step_at`], the matrix
    /// the last step factored) as `glm` reads its index's,
    ///
    /// ```text
    /// s_ab² = u (r q_ab + (1 − r) b_ab'P b_ab),   b_ab = H⁻¹v_ab,  q_ab = v_ab'b_ab,  v_ab = (e_a − e_b) ⊗ x̃
    /// ```
    ///
    /// with `r = d/W` and `u = Σw²/d` (`d` the learned weights with their
    /// decay squared), is at most `max_se`; and `x` does not depart from a
    /// feature of no spread over the learned rows, whose slope has no
    /// scale (its ridge `R m s_i` is 0 in the limit, so such a row reads
    /// `∞`).
    pub(super) fn gate_passes(&self, xf: &[f64], w: &mut Work) -> bool {
        let cut = self.cfg.max_se;
        if cut == f64::INFINITY {
            return true;
        }
        let k = self.cfg.n_features;
        if self
            .spread
            .iter()
            .zip(&self.mean[..k])
            .zip(xf)
            .any(|((s, mu), x)| *s == 0.0 && x != mu)
        {
            return false;
        }
        let total: f64 = self.class_w.iter().sum();
        let (d, sq) = (self.w_d2, self.class_w2);
        if !(total > 0.0 && d > 0.0 && sq > 0.0) {
            return false;
        }
        let rho = (d / total).min(1.0);
        let u = sq / d;
        if !w.read_ok && !self.form_factor(w) {
            return false;
        }
        let (kt, nc, f) = (self.cfg.kt(), self.cfg.n_classes, self.cfg.n_frame());
        let icpt = self.cfg.fit_intercept;
        augment(icpt, xf, &mut w.xt);
        w.gu.resize(nc - 1, Vec::new());
        // `L⁻¹ v_a`, `v_a = e_a ⊗ x̃` (zero before its block).
        for (a, ua) in w.gu.iter_mut().enumerate() {
            ua.clear();
            ua.resize(f, 0.0);
            ua[a * kt..(a + 1) * kt].copy_from_slice(&w.xt);
            fit::forward_from(&w.l, ua, a * kt);
        }
        if rho < 1.0 {
            // `b_a = H⁻¹v_a` and `P b_a`, for `b'Pb` over the pairs.
            let unit = self.unit();
            Self::ridge_into(&self.cfg, unit, &self.mean[..k], &self.spread, &mut w.ridge);
            let (mean, off) = self.mean_parts();
            let prior = Prior {
                weight: Self::prior_rows(&self.cfg, unit),
                kappa: &[],
                age: 1.0,
                mean,
                off,
                ridge: &w.ridge,
            };
            w.gb.resize(nc - 1, Vec::new());
            w.gpb.resize(nc - 1, Vec::new());
            for a in 0..nc - 1 {
                w.gb[a].clone_from(&w.gu[a]);
                fit::backward(&w.l, &mut w.gb[a]);
                prior.frame_mul(icpt, &self.step_at, kt, &w.gb[a], &mut w.s, &mut w.gpb[a]);
            }
        }
        let need = cut * cut;
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        // Pairs `(a, b)`, `a < b`, class 0 at `u_0 = b_0 = 0`.
        for b in 1..nc {
            for a in 0..b {
                let ub = &w.gu[b - 1];
                let q = if a == 0 {
                    dot(ub, ub)
                } else {
                    let ua = &w.gu[a - 1];
                    ua.iter().zip(ub).map(|(x, y)| (x - y) * (x - y)).sum()
                };
                let s2 = if rho >= 1.0 {
                    q
                } else {
                    let tbb = dot(&w.gb[b - 1], &w.gpb[b - 1]);
                    let bpb = if a == 0 {
                        tbb
                    } else {
                        let taa = dot(&w.gb[a - 1], &w.gpb[a - 1]);
                        let tab = dot(&w.gb[a - 1], &w.gpb[b - 1]);
                        taa + tbb - 2.0 * tab
                    };
                    rho * q + (1.0 - rho) * bpb.max(0.0)
                };
                let read = u * s2;
                if read.is_nan() || read > need {
                    return false;
                }
            }
        }
        true
    }

    /// The factor of `H = G + P` at [`Multinomial::step_at`] from the
    /// state into `work.l` ([`Multinomial::gate_passes`]): the matrix the
    /// last step factored, to the bit, while no row has aged the state
    /// since; `false` where it has no factor.
    pub(super) fn form_factor(&self, w: &mut Work) -> bool {
        if self.step_at.is_empty() {
            return false;
        }
        let (kt, f) = (self.cfg.kt(), self.cfg.n_frame());
        let unit = self.unit();
        let k = self.cfg.n_features;
        Self::ridge_into(&self.cfg, unit, &self.mean[..k], &self.spread, &mut w.ridge);
        let (mean, off) = self.mean_parts();
        let prior = Prior {
            weight: Self::prior_rows(&self.cfg, unit),
            kappa: &[],
            age: 1.0,
            mean,
            off,
            ridge: &w.ridge,
        };
        w.l.clone_from(&self.info);
        prior.full_info_into(
            self.cfg.fit_intercept,
            &self.step_at,
            kt,
            &mut w.s,
            &mut w.l,
        );
        w.read_ok = fit::factor_in_place(&mut w.l, f);
        w.read_ok
    }
}
