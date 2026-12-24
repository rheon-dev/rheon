//! The classes' posterior predictive densities, which `ew_class` scores a
//! row by (the parent module's docs state them).
//!
//! A class's Gaussian at its running moments takes them for the truth. While
//! the class holds few rows its matrix has next to no spread in some
//! direction, and the density is confident to tens of nats in either sense.
//! The predictive density is the Gaussian averaged over the means and
//! covariances the class's rows leave open: a multivariate Student t, wide
//! while they are few and the Gaussian once they are many, with nothing that
//! switches between.
//!
//! The prior it is averaged under is on the class's precision matrix: a
//! Wishart of `h = k + 2` degrees of freedom whose mean is the inverse of the
//! pooled matrix `P`; and on the mean, one row at the grand mean `g` of the
//! classes seen. `k + 2` is the fewest whole
//! degrees at which the prior alone predicts a finite variance (`ν = 3`). `P`
//! is itself read under the same prior about its own diagonal, so the early
//! rows of the whole stream are read as features with no covariance shown
//! yet, in whatever units they come. A declared class no row has carried is the
//! same density at no rows: `g`, `P` and `ν = 3`. The conjugate posterior and its
//! predictive are those of Murphy (2007), *Conjugate Bayesian analysis of the
//! Gaussian distribution*, sections 8 and 9, but for the term the joint prior
//! adds to a class's scatter, `n/(n + 1) (μ_c − g)(μ_c − g)ᵀ`: it reads the
//! distance between the classes as spread within one, and left out the loss is
//! lower wherever the classes lie apart.

use super::*;

/// The Wishart prior's degrees of freedom less the features it is over.
const PRIOR_DF_OVER_K: f64 = 2.0;

/// The rows at the grand mean the prior on a class's mean is worth.
const PRIOR_MEAN_ROWS: f64 = 1.0;

/// The predictive's degrees of freedom at `n` rows, `n + h − k + 1`: free of
/// `k`.
fn dof(n: f64) -> f64 {
    n + PRIOR_DF_OVER_K + 1.0
}

/// What the `k`-variate t of `nu` degrees of freedom has in its log density
/// over the Gaussian's: `ln Γ((ν+k)/2) − ln Γ(ν/2) − (k/2) ln(ν/2)`, 0 as
/// `ν → ∞`. Taken as the ratio of the two gammas, a product of `k/2` factors
/// near 1 (and half a step for an odd `k`), since their difference keeps no
/// digit where `ν` is large.
pub(super) fn t_constant(nu: f64, k: usize) -> f64 {
    let z = 0.5 * nu;
    let (mut sum, odd) = if k % 2 == 1 {
        let half = 0.5 * (std::f64::consts::PI.ln() - z.ln());
        (half - crate::special::ln_beta(z, 0.5), 1.0)
    } else {
        (0.0, 0.0)
    };
    let mut product = 1.0;
    for j in 0..k / 2 {
        product *= 1.0 + (2.0 * j as f64 + odd) / nu;
        if product > 1e200 {
            sum += product.ln();
            product = 1.0;
        }
    }
    sum + product.ln()
}

/// The log density, less the Gaussian's `−(k/2) ln 2π`, of a `k`-variate t of
/// `nu` degrees of freedom and scale matrix `s A`, where `ln det A` is
/// `log_det` and the row's quadratic form in `A⁻¹` is `q`; `constant` is
/// [`t_constant`].
fn t_log_density(q: f64, log_det: f64, s: f64, nu: f64, k: usize, constant: f64) -> f64 {
    let k = k as f64;
    constant - 0.5 * (log_det + k * s.ln()) - 0.5 * (nu + k) * (q / (s * nu)).ln_1p()
}

/// Each class's rows as Kish counts them, and all of them together: sizes,
/// not weights, so a factor on every weight moves none.
struct Sizes {
    /// The labelled rows' size `(Σ W_c)² / Σ Q_c`.
    all: f64,
    of: Vec<f64>,
}

impl EwClass {
    /// Whether a row is scored by the predictive densities: always, but
    /// under a discrete likelihood, and under `reg_param` or `var_smoothing`,
    /// which are scikit-learn's estimators and so its Gaussians.
    pub(super) fn is_predictive(&self) -> bool {
        self.opts.as_ref().is_none_or(|o| {
            o.naive_bayes.is_none() && o.reg_param.is_none() && o.var_smoothing.is_none()
        })
    }

    /// The sizes of the classes a row is scored on. A class whose moments
    /// keep no sum of squares counts its weight as rows, one at the least.
    fn sizes(classes: &[EwCov], diag: &[EwCovDiag], weights: &[f64], total: f64) -> Sizes {
        // One row's size rounds to either side of 1.
        let size = |w: f64, kish: Option<f64>| match kish {
            _ if w <= 0.0 => 0.0,
            Some(n) if n.is_finite() => n.max(1.0),
            _ => w.max(1.0),
        };
        let mut of: Vec<f64> = (classes.iter())
            .map(|c| size(c.n_eff(), c.n_kish()))
            .collect();
        of.extend(diag.iter().map(|c| {
            let w = c.n_eff();
            // A sum of squares below the doubles counts as one row.
            let kish = |q| crate::sqsum::count(w, q, 0).unwrap_or(1.0);
            size(w, c.q_sum().map(kish))
        }));
        // `1/N = Σ π_c² / n_c`: the squares over the squared total.
        let inverse: f64 = (weights.iter().zip(&of))
            .filter(|(w, _)| **w > 0.0)
            .map(|(w, n)| (w / total) * (w / total) / n)
            .sum();
        Sizes {
            all: 1.0 / inverse,
            of,
        }
    }

    /// Each class's log score of `x` into `ell`: its log share and its log
    /// predictive density. `false` where a matrix cannot be factorized.
    pub(super) fn predictive_scores(
        &self,
        x: &[f64],
        (classes, diag): (&[EwCov], &[EwCovDiag]),
        weights: &[f64],
        total: f64,
        (shared, delta, shrunk, quad): (
            &mut SharedWork,
            &mut Vec<f64>,
            &mut Vec<f64>,
            &mut QuadWork,
        ),
        ell: &mut [f64],
    ) -> bool {
        let k = self.cfg.n_features;
        let sizes = Self::sizes(classes, diag, weights, total);
        let n_all = sizes.all;
        let priors = self.opts.as_ref().and_then(|o| o.priors.as_deref());
        // One row's weight is spread over the classes before any comes.
        let each = 1.0 / weights.len() as f64;
        for (c, l) in ell.iter_mut().enumerate() {
            *l = match priors {
                Some(ps) => ps[c].ln(),
                None => ((n_all * (weights[c] / total) + each) / (n_all + 1.0)).ln(),
            };
        }
        let SharedWork {
            m,
            seen,
            deltas: pooled,
            forms: from_grand,
            factor,
        } = shared;
        seen.clear();
        seen.extend((0..weights.len()).filter(|&c| weights[c] > 0.0));
        // The row's deviation from the grand mean of the classes seen.
        from_grand.clear();
        from_grand.resize(k, 0.0);
        for &c in seen.iter() {
            let pi = weights[c] / total;
            for (i, g) in from_grand.iter_mut().enumerate() {
                *g += pi
                    * match classes.get(c) {
                        Some(cov) => cov.deviation(i, x[i]),
                        None => diag[c].deviation(i, x[i]),
                    };
            }
        }
        // Its deviation from a class's mean, drawn toward the grand one.
        let deviation = |n: f64, own: &dyn Fn(usize) -> f64, out: &mut Vec<f64>| {
            let rows = n + PRIOR_MEAN_ROWS;
            out.clear();
            out.extend((from_grand.iter().enumerate()).map(|(i, g)| {
                let own = if n > 0.0 { n * own(i) } else { 0.0 };
                (own + PRIOR_MEAN_ROWS * g) / rows
            }));
        };
        // The scale's part from the mean's own error.
        let widened = |n: f64| 1.0 + 1.0 / (n + PRIOR_MEAN_ROWS);

        if self.cfg.covariance == Covariance::Diagonal {
            let h = 1.0 + PRIOR_DF_OVER_K;
            let ridge = |c: usize| self.cfg.precision_prior * diag[c].precision_scale();
            pooled.clear();
            pooled.resize(k, 0.0);
            for &c in seen.iter() {
                let (pi, r) = (weights[c] / total, ridge(c));
                for (i, p) in pooled.iter_mut().enumerate() {
                    *p += pi * (diag[c].var(i) + r);
                }
            }
            for (c, l) in ell.iter_mut().enumerate() {
                let n = sizes.of[c];
                let (own, prior, r) = (n / (n + h), h / (n + h), ridge(c));
                deviation(n, &|i| diag[c].deviation(i, x[i]), delta);
                let var = |i: usize| match n > 0.0 {
                    true => own * (diag[c].var(i) + r) + prior * pooled[i],
                    false => pooled[i],
                };
                // `(n + h) / ν` is 1 over one feature.
                match features_log_density(delta, &var, widened(n), dof(n)) {
                    Some(density) => *l += density,
                    None => return false,
                }
            }
            return true;
        }

        // The pooled matrix `Σ π_c (C_c + r_c I)`, its lower triangle.
        let h = k as f64 + PRIOR_DF_OVER_K;
        pooled.clear();
        pooled.resize(k * k, 0.0);
        for &c in seen.iter() {
            let pi = weights[c] / total;
            let ridge = self.class_ridge(&classes[c]);
            let cl = classes[c].comoments().packed();
            for i in 0..k {
                let at = crate::ewcov::row_at(i);
                let run = i * k..i * k + i + 1;
                for (p, v) in pooled[run].iter_mut().zip(&cl[at..=at + i]) {
                    *p += pi * v;
                }
                pooled[i * k + i] += pi * ridge;
            }
        }
        let tied = self.cfg.covariance == Covariance::Shared;
        if tied && self.cfg.shrinkage.is_some() {
            self.shrink_pooled(pooled, seen, weights, total, classes, shrunk);
        }
        // Toward its own diagonal, `h` rows of prior: the diagonal stays.
        let keep = n_all / (n_all + h);
        for i in 0..k {
            for p in &mut pooled[i * k..i * k + i] {
                *p *= keep;
            }
        }

        if tied {
            let Some(f) = factor.factor(pooled, k) else {
                return false;
            };
            let nu = dof(n_all);
            let (constant, log_det) = (t_constant(nu, k), f.log_det());
            for (c, l) in ell.iter_mut().enumerate() {
                let n = sizes.of[c];
                deviation(n, &|i| classes[c].deviation(i, x[i]), delta);
                let s = (n_all + h) / nu * widened(n);
                *l += t_log_density(f.quad_form(delta, quad), log_det, s, nu, k, constant);
            }
            factor.give(f);
            return true;
        }
        for (c, l) in ell.iter_mut().enumerate() {
            // The class's rows and the prior's, `(n_c M_c + h P)` over
            // `n_c + h`; at no rows, `P`.
            let n = sizes.of[c];
            m.clear();
            if n > 0.0 {
                m.resize(k * k, 0.0);
                let (own, prior) = (n / (n + h), h / (n + h));
                let cl = if self.shrunk_class(c, &classes[c], shrunk) {
                    shrunk.as_slice()
                } else {
                    classes[c].comoments().packed()
                };
                let ridge = own * self.class_ridge(&classes[c]);
                for i in 0..k {
                    let at = crate::ewcov::row_at(i);
                    let run = i * k..i * k + i + 1;
                    let rows = cl[at..=at + i].iter().zip(&pooled[run.clone()]);
                    for (a, (v, p)) in m[run].iter_mut().zip(rows) {
                        *a = own * v + prior * p;
                    }
                    m[i * k + i] += ridge;
                }
            } else {
                m.extend_from_slice(pooled);
            }
            deviation(n, &|i| classes[c].deviation(i, x[i]), delta);
            let Some(f) = factor.factor(m, k) else {
                return false;
            };
            let nu = dof(n);
            let s = (n + h) / nu * widened(n);
            let q = f.quad_form(delta, quad);
            *l += t_log_density(q, f.log_det(), s, nu, k, t_constant(nu, k));
            factor.give(f);
        }
        true
    }
}

/// The log density, less the Gaussian's constant, of independent features,
/// each a univariate t of `nu` degrees of freedom at `delta` from its centre
/// and of scale `s` times its variance; `None` where the variances are all 0.
fn features_log_density(delta: &[f64], var: &dyn Fn(usize) -> f64, s: f64, nu: f64) -> Option<f64> {
    let k = delta.len();
    let jitter = if (0..k).all(|i| var(i) > 0.0) {
        0.0
    } else {
        crate::solve::diagonal_jitter(k, var)?
    };
    let (mut log_det, mut tail) = (0.0, 0.0);
    for (i, d) in delta.iter().enumerate() {
        let v = var(i) + jitter;
        log_det += v.ln();
        tail += (d * d / (v * s * nu)).ln_1p();
    }
    let each = t_constant(nu, 1) - 0.5 * s.ln();
    Some(k as f64 * each - 0.5 * log_det - 0.5 * (nu + 1.0) * tail)
}
