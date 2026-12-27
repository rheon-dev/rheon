//! `multinomial`'s serving gate: the row's expected excess log loss, from
//! every class contrast's variance at the row, read from the factor the last
//! step formed (the module docs, *Serving*).

use super::*;
use crate::class_risk::{Class, ClassRisk, Variance, may_cap, shares_into};

#[cfg(test)]
thread_local! {
    pub(super) static FACTOR_FORMED_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl Multinomial {
    /// Whether the row's probabilities are served (the module docs,
    /// *Serving*), read where [`fit::softmax`] left the row's scores and
    /// probabilities in `w.z` and `w.p` and its augmented features in
    /// `w.xt`. Every class contrast `z_a − z_b`'s variance at `x` is read
    /// from the fit's information `H = G + P` (`P` at
    /// [`Multinomial::step_at`], the matrix the last step factored) as
    /// `glm` reads its index's,
    ///
    /// ```text
    /// s_ab² = u (r q_ab + (1 − r) b_ab'P b_ab),   b_ab = H⁻¹v_ab,  q_ab = v_ab'b_ab,  v_ab = (e_a − e_b) ⊗ x̃
    /// ```
    ///
    /// with `r = d/W` and `u = Σw²/d` (`d` the learned weights with their
    /// decay squared), and [`ClassRisk`] holds what they cost the row's
    /// probabilities to `max_se² / 8`. A row that departs from a feature of
    /// no spread over the learned rows is withheld: that slope has no scale
    /// (its ridge `R m s_i` is 0 in the limit, so such a row reads `∞`).
    ///
    /// `cached` is a dense Cholesky factor borrowed immutably when available
    /// (used by [`OnlineModel::predict`] when `self.work.read_ok` holds,
    /// avoiding both allocating an `f × f` matrix and re-factoring `H`).
    pub(super) fn gate_passes(
        &self,
        xf: &[f64],
        cached: Option<faer::MatRef<'_, f64>>,
        use_predict_cache: bool,
        w: &mut Work,
    ) -> bool {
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
        let l = match cached {
            Some(l) => l,
            None if use_predict_cache => {
                let Some(mat) = self
                    .work
                    .predict_ld
                    .get_or_init(|| {
                        let mut tmp = Work::default();
                        self.form_factor(&mut tmp).then_some(tmp.ld)
                    })
                    .as_ref()
                else {
                    return false;
                };
                mat.as_ref()
            }
            None => {
                if !w.read_ok && !self.form_factor(w) {
                    return false;
                }
                w.ld.as_ref()
            }
        };
        let (kt, nc, f) = (self.cfg.kt(), self.cfg.n_classes, self.cfg.n_frame());
        let ncols = nc - 1;
        let icpt = self.cfg.fit_intercept;
        // Batched `L⁻¹ V`, column `a` holding `v_a = e_a ⊗ x̃` (zero outside block `a`),
        // stripped to stay inside `nano_gemm` (zero allocations) up to `f = 128`.
        if w.rhs.nrows() != f || w.rhs.ncols() != ncols {
            w.rhs = faer::Mat::zeros(f, ncols);
        } else {
            w.rhs.fill(0.0);
        }
        for a in 0..ncols {
            w.rhs.col_as_slice_mut(a)[a * kt..(a + 1) * kt].copy_from_slice(&w.xt);
        }
        let strip = fit::tri_strip(f, ncols);
        let mut c0 = 0;
        while c0 < ncols {
            let width = strip.min(ncols - c0);
            faer::linalg::triangular_solve::solve_lower_triangular_in_place(
                l,
                w.rhs.as_mut().subcols_mut(c0, width),
                faer::Par::Seq,
            );
            c0 += width;
        }
        if rho < 1.0 {
            // Batched `B = L⁻ᵀ U = H⁻¹ V` and `P B`, with diagonal `b_a' P b_a` hoisted.
            if w.gb.nrows() != f || w.gb.ncols() != ncols {
                w.gb = faer::Mat::zeros(f, ncols);
            }
            w.gb.copy_from(&w.rhs);
            let mut c0 = 0;
            while c0 < ncols {
                let width = strip.min(ncols - c0);
                faer::linalg::triangular_solve::solve_upper_triangular_in_place(
                    l.transpose(),
                    w.gb.as_mut().subcols_mut(c0, width),
                    faer::Par::Seq,
                );
                c0 += width;
            }
            if w.gpb.nrows() != f || w.gpb.ncols() != ncols {
                w.gpb = faer::Mat::zeros(f, ncols);
            }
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
            prior.at_mean(icpt, &self.step_at, kt, &mut w.s);
            w.diag_pb.clear();
            for a in 0..ncols {
                let ba = w.gb.col_as_slice(a);
                let pba = w.gpb.col_as_slice_mut(a);
                prior.frame_mul_at(icpt, kt, ba, &mut w.s, pba);
                w.diag_pb
                    .push(ba.iter().zip(pba.iter()).map(|(x, y)| x * y).sum());
            }
        }
        let floor = Self::prior_rows(&self.cfg, self.unit()) / nc as f64;
        shares_into(&self.class_w, floor, &mut w.shares);
        let levels = may_cap(&w.p, &w.shares) && self.levels(w);
        let mut risk = ClassRisk::new(cut, self.cfg.se_gate);
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        // Pairs `(a, b)`, `a < b`, class 0 at `u_0 = b_0 = 0`.
        for b in 1..nc {
            let ub = w.rhs.col_as_slice(b - 1);
            let tbb = if rho < 1.0 { w.diag_pb[b - 1] } else { 0.0 };
            let pbb = if rho < 1.0 {
                w.gpb.col_as_slice(b - 1)
            } else {
                &[]
            };
            for a in 0..b {
                let q = if a == 0 {
                    dot(ub, ub)
                } else {
                    let ua = w.rhs.col_as_slice(a - 1);
                    ua.iter().zip(ub).map(|(x, y)| (x - y) * (x - y)).sum()
                };
                let s2 = if rho >= 1.0 {
                    q
                } else {
                    let bpb = if a == 0 {
                        tbb
                    } else {
                        let taa = w.diag_pb[a - 1];
                        let tab = dot(w.gb.col_as_slice(a - 1), pbb);
                        taa + tbb - 2.0 * tab
                    };
                    rho * q + (1.0 - rho) * bpb.max(0.0)
                };
                let class = |c: usize| Class {
                    p: w.p[c],
                    share: w.shares[c],
                };
                let row = u * s2;
                let level = || {
                    if levels {
                        u * self.level_variance(a, b, rho, w)
                    } else {
                        0.0
                    }
                };
                let var = Variance { row, share: row };
                let gap = (w.z[a] - w.z[b]).abs();
                if !risk.add(class(a), class(b), gap, var, level) {
                    return false;
                }
            }
        }
        true
    }

    /// The inverse of the information's intercepts, `(G + P)_αα⁻¹` in the
    /// first class's frame, into `w.level` (`(C − 1)²`), and the classes'
    /// probabilities at the prior's mean row into `w.s.p`: `false` where the
    /// classes have no level (no intercept) or it has no factor.
    fn levels(&self, w: &mut Work) -> bool {
        if !self.cfg.fit_intercept {
            return false;
        }
        let (kt, q) = (self.cfg.kt(), self.cfg.n_classes - 1);
        let (mean, off) = self.mean_parts();
        let prior = Prior {
            weight: Self::prior_rows(&self.cfg, self.unit()),
            kappa: &[],
            age: 1.0,
            mean,
            off,
            ridge: &[],
        };
        prior.at_mean(true, &self.step_at, kt, &mut w.s);
        w.level_l.clear();
        for a in 0..q {
            for b in 0..=a {
                let pb = w.s.p[b + 1];
                let own = if a == b { 1.0 - pb } else { -pb };
                w.level_l
                    .push(self.info[at(a * kt, b * kt)] + prior.weight * w.s.p[a + 1] * own);
            }
        }
        if !fit::factor_in_place(&mut w.level_l, q) {
            return false;
        }
        w.level.clear();
        w.level.resize(q * q, 0.0);
        for (a, col) in w.level.chunks_exact_mut(q).enumerate() {
            col[a] = 1.0;
            fit::solve(&w.level_l, col);
        }
        true
    }

    /// The variance `z_a − z_b` has through the two classes' levels alone,
    /// the slopes known, over `u`: [`Multinomial::gate_passes`]'s `r q + (1 −
    /// r) b'P b` of the intercepts' own information ([`Multinomial::levels`]).
    fn level_variance(&self, a: usize, b: usize, rho: f64, w: &Work) -> f64 {
        let q = self.cfg.n_classes - 1;
        let inv = |i: usize, c: usize| {
            if c == 0 {
                0.0
            } else {
                w.level[(c - 1) * q + i]
            }
        };
        let d = |i: usize| inv(i, a) - inv(i, b);
        let at = |c: usize| if c == 0 { 0.0 } else { d(c - 1) };
        let own = at(a) - at(b);
        if rho >= 1.0 {
            return own;
        }
        let (mut s1, mut s2) = (0.0, 0.0);
        for i in 0..q {
            let (di, p) = (d(i), w.s.p[i + 1]);
            s1 += p * di;
            s2 += p * di * di;
        }
        let bias = Self::prior_rows(&self.cfg, self.unit()) * (s2 - s1 * s1);
        rho * own + (1.0 - rho) * bias.max(0.0)
    }

    /// The dense lower Cholesky factor of `H = G + P` at [`Multinomial::step_at`]
    /// from the state into `work.ld` ([`Multinomial::gate_passes`]): the matrix
    /// the last step factored, to the bit, while no row has aged the state
    /// since; `false` where it has no factor.
    pub(super) fn form_factor(&self, w: &mut Work) -> bool {
        #[cfg(test)]
        FACTOR_FORMED_CALLS.with(|c| c.set(c.get() + 1));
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
        w.read_ok = fit::factor_dense(
            &self.info,
            &prior,
            self.cfg.fit_intercept,
            &self.step_at,
            kt,
            f,
            &mut w.s,
            &mut w.ld,
            &mut w.diag,
            &mut w.chol_work,
        );
        w.read_ok
    }
}
