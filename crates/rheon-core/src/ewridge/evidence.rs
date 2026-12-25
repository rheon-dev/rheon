//! Empirical-Bayes (MacKay / Tipping) evidence maximization at solve time for
//! [`super::EwRidge`], with exact posterior predictive standard deviation
//! `pred_std` (matching scikit-learn's `BayesianRidge`).
//!
//! At each solve, for each `(Gram, feature_set)`:
//!
//! 1. Build the normalized Gram `C` (`kk × kk`) once and eigendecompose
//!    `C = V diag(e_norm) Vᵀ` using [`crate::solve::self_adjoint_eigen`].
//! 2. For each reader target `j` with Kish effective sample size `n > 0`:
//!    - Scale eigenvalues `e_m = max(n · e_norm[m], 0)`, cross-vector
//!      `X'y = n · c_xy` (or raw `n · r_xy` through the origin), and
//!      `y'y = n · var(y)` (or `n · (var(y) + mean(y)²)` through the origin).
//!    - Project `vtx = Vᵀ X'y`.
//!    - Cold-start `alpha = 1 / (var(y) + eps)`, `lambda = 1` and run MacKay's
//!      fixed-point iteration in the eigenbasis:
//!      - `c_m = vtx_m / (e_m + lambda / alpha)`
//!      - `coef = V c`
//!      - `sse = max(y'y - sum_m c_m (2 vtx_m - e_m c_m), 0)`
//!      - `gamma = sum_m (alpha e_m) / (lambda + alpha e_m)`
//!      - `lambda = (gamma + 2 lambda_1) / (||c||² + 2 lambda_2)`
//!      - `alpha = (n - c - gamma + 2 alpha_1) / (sse + 2 alpha_2)`, `c` 1 for a
//!        centred fit (its intercept's degree of freedom) and 0 through the
//!        origin
//!
//!      stopping when `sum_i |coef_i - coef_old_i| < tol` (after iteration 0).
//!    - Recompute final `c`, `coef`, and posterior covariance
//!      `Sigma = V diag(1 / (alpha e_m + lambda)) Vᵀ`.
//! 3. At prediction time, for a feature row `x`, form `u_i = (z_i - mean_i) / s_i`
//!    and report `pred_std = sqrt((1 / alpha) (1 + 1/n) + uᵀ Sigma u)` for a
//!    centred fit, `1/(alpha n)` its intercept's own variance (the level is
//!    estimated from the rows, not known), and `sqrt(1 / alpha + uᵀ Sigma u)`
//!    through the origin.
//!
//! scikit-learn's `BayesianRidge` treats the centring means as known: it
//! counts no degree of freedom for the intercept and leaves its variance out
//! of `pred_std`. The model's other readers of the same fit
//! (`error_inflation`, `se_coef`) count it, so the two would disagree on one
//! variance; and the 90% interval from scikit-learn's form covered 0.72 of
//! next rows at 8 rows and 0.85 at 20 (3,000 streams, 4 features) where the
//! counted form covers 0.78 and 0.88 (review 584, M9-5).

use faer::Mat;
use serde::{Deserialize, Serialize};

use crate::gaps::Cross;
use crate::{EwCov, LowerTriangle, TargetMoments};

/// Maximum MacKay fixed-point iterations per solve.
const MAX_EVIDENCE_ITER: usize = 500;

/// The fixed point's stop: the coefficients' L1 move between passes at most
/// this share of their L1 size. `BayesianRidge(tol=1e-12)` reads the move
/// alone, a number in the target's units over the features': the same rows
/// stopped after 3 passes at a target scale of 1e-6 and 6 at 1, so the
/// small-scale fit was the less converged one.
const EVIDENCE_TOL: f64 = 1e-12;

/// Default Gamma hyperprior parameter: 0, pure maximum marginal likelihood.
/// scikit-learn's `BayesianRidge` defaults to `1e-6`, which `alpha_2` and
/// `lambda_2` add to a sum of squared residuals and to `‖coef‖²`, numbers
/// in the target's squared units: on a target in returns (a noise spread
/// of 5e-5) at a Kish size of 200 it made the noise spread 2.25 times the
/// true one. At 0 the fit is the same in every unit of the target.
pub const DEFAULT_EVIDENCE_PRIOR: f64 = 0.0;

/// Gamma hyperpriors `(alpha_1, alpha_2, lambda_1, lambda_2)` for empirical-Bayes
/// evidence maximization on [`super::EwRidge`].
///
/// Defaults to 0 for all four, pure ML-II evidence maximization, the same
/// fit in every unit of the target. `1e-6` for all four is
/// `sklearn.linear_model.BayesianRidge`'s default; a positive rate is in
/// the target's squared units.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EvidenceCfg {
    pub alpha_1: f64,
    pub alpha_2: f64,
    pub lambda_1: f64,
    pub lambda_2: f64,
}

impl Default for EvidenceCfg {
    fn default() -> Self {
        Self::uniform(DEFAULT_EVIDENCE_PRIOR)
    }
}

impl EvidenceCfg {
    /// Set all four Gamma hyperprior parameters to the same non-negative value `p`.
    pub const fn uniform(p: f64) -> Self {
        Self {
            alpha_1: p,
            alpha_2: p,
            lambda_1: p,
            lambda_2: p,
        }
    }

    /// Pure ML-II evidence maximization (all four Gamma hyperpriors set to `0.0`).
    pub const fn ml2() -> Self {
        Self::uniform(0.0)
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        for (name, val) in [
            ("alpha_1", self.alpha_1),
            ("alpha_2", self.alpha_2),
            ("lambda_1", self.lambda_1),
            ("lambda_2", self.lambda_2),
        ] {
            if !(val.is_finite() && val >= 0.0) {
                no.refuse(format!(
                    "ewridge: evidence_prior {name} must be finite and at least 0, but it is \
                     {val}. Set each entry of evidence_prior to 0 for pure ML-II evidence \
                     maximization, or to a finite non-negative Gamma hyperprior such as 1e-6."
                ));
            }
        }
        no.finish()
    }
}

/// Posterior summary kept per output slot from the last evidence solve so
/// `pred_std`, `coef_variance`, and `row_error_inflation` are bit-identical
/// across save/load and between periodic solves.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct EvidenceSlot {
    /// Noise precision `alpha` (`1 / alpha` is the posterior noise variance);
    /// NaN where the rows left the noise no degree of freedom.
    pub(super) alpha: f64,
    /// Weight precision `lambda` (effective ridge penalty `lambda / alpha`).
    pub(super) lambda: f64,
    /// Posterior covariance `Sigma = (alpha G + lambda I)⁻¹` in the kept
    /// system's coordinates (`kk × kk`, symmetric, stored as lower triangle).
    pub(super) sigma: LowerTriangle,
    /// Accumulator indices (`z` slots) of kept columns.
    pub(super) z: Vec<usize>,
    /// Per-kept-column scale (`1.0` when unstandardized).
    pub(super) s: Vec<f64>,
    /// Per-kept-column centering mean (`0.0` when uncentred).
    pub(super) mean: Vec<f64>,
    /// Whether the intercept was eliminated by centering.
    pub(super) centred: bool,
    /// The Kish size the fit was solved at: a centred fit's level carries a
    /// variance of `1/(alpha n)` (review 584, M9-5).
    pub(super) n: f64,
}

impl EvidenceSlot {
    pub(super) fn has_shape(&self, k_total: usize) -> bool {
        let kk = self.z.len();
        // NaN where the rows left the noise no degree of freedom.
        (self.alpha.is_nan() || (self.alpha.is_finite() && self.alpha > 0.0))
            && self.lambda.is_finite()
            && self.lambda >= 0.0
            && self.sigma.len() == kk * kk
            && self.s.len() == kk
            && self.mean.len() == kk
            && self.z.iter().all(|&zi| zi < k_total)
            && self.s.iter().all(|&s| s.is_finite() && s > 0.0)
            && self.mean.iter().all(|m| m.is_finite())
            && self.n.is_finite()
            && self.n > 0.0
    }

    /// Quadratic form `uᵀ Sigma u` where `u_i = (x_at(z_i) - mean_i) / s_i`.
    pub(super) fn quad_form(&self, x_at: impl Fn(usize) -> f64) -> f64 {
        let kk = self.z.len();
        if kk == 0 {
            return 0.0;
        }
        let mut u = Vec::with_capacity(kk);
        for ((&zi, &s), &mu) in self.z.iter().zip(&self.s).zip(&self.mean) {
            u.push((x_at(zi) - mu) / s);
        }
        self.quad_vec(&u)
    }

    /// Quadratic form `uᵀ Sigma u` for a precomputed coordinate vector `u`.
    pub(super) fn quad_vec(&self, u: &[f64]) -> f64 {
        let kk = self.z.len();
        debug_assert_eq!(u.len(), kk);
        let packed = self.sigma.packed();
        let mut q = 0.0;
        let mut at = 0;
        for i in 0..kk {
            let row = &packed[at..at + i + 1];
            let mut off = 0.0;
            for j in 0..i {
                off += row[j] * u[j];
            }
            q += u[i] * (2.0 * off + row[i] * u[i]);
            at += i + 1;
        }
        if q.is_finite() { q.max(0.0) } else { q }
    }

    /// Posterior predictive standard deviation, `sqrt((1/alpha)(1 + 1/n) +
    /// uᵀ Sigma u)` for a centred fit and `sqrt(1/alpha + uᵀ Sigma u)`
    /// through the origin.
    pub(super) fn pred_std(&self, x_at: impl Fn(usize) -> f64) -> f64 {
        if !(self.alpha.is_finite() && self.alpha > 0.0) {
            return f64::NAN;
        }
        let q = self.quad_form(x_at);
        if !q.is_finite() {
            return f64::NAN;
        }
        let level = if self.centred { 1.0 / self.n } else { 0.0 };
        ((1.0 + level) / self.alpha + q).sqrt()
    }
}

/// Per-slot evidence state carried by [`super::EwRidge`] when
/// `cfg.evidence.is_some()`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct EvidenceState {
    pub(super) slots: Vec<Option<EvidenceSlot>>,
}

/// Output of solving one `(Gram, feature_set)` for one target under evidence
/// maximization.
pub(super) struct EvidenceSolvedTarget {
    /// Whether the fixed point stopped by its rule rather than at its pass
    /// cap, [`MAX_EVIDENCE_ITER`]: one that ran to the cap stands, and the
    /// model counts it in `solve_failures`.
    pub(super) converged: bool,
    pub(super) beta: Vec<f64>,
    pub(super) edf: f64,
    pub(super) support: Vec<f64>,
    pub(super) slot: EvidenceSlot,
}

/// Result of MacKay's fixed-point evidence maximization in the eigenbasis.
struct MacKayResult {
    alpha: f64,
    lambda: f64,
    coef: Vec<f64>,
    gamma: f64,
    converged: bool,
}

/// Run MacKay's fixed-point evidence maximization in the eigenbasis for one
/// target. Returns `(alpha, lambda, coef, gamma)` where `coef = V c`.
#[allow(clippy::too_many_arguments)]
fn mackay_fixed_point(
    e: &[f64],
    v: &Mat<f64>,
    vtx: &[f64],
    yy: f64,
    cyy: f64,
    n: f64,
    level_dof: f64,
    ev_cfg: EvidenceCfg,
) -> Option<MacKayResult> {
    let kk = e.len();
    let mut alpha = 1.0 / (cyy.max(0.0) + f64::EPSILON);
    let mut lambda = 1.0;
    if !alpha.is_finite() || alpha <= 0.0 {
        return None;
    }

    let mut c = vec![0.0; kk];
    let mut coef = vec![0.0; kk];
    let mut old_coef = vec![0.0; kk];
    let mut converged = false;

    for it in 0..MAX_EVIDENCE_ITER {
        let ratio = lambda / alpha;
        if !ratio.is_finite() || ratio < 0.0 {
            return None;
        }
        for m in 0..kk {
            let denom = e[m] + ratio;
            c[m] = if denom > 0.0 { vtx[m] / denom } else { 0.0 };
        }
        for a in 0..kk {
            let mut sum = 0.0;
            for m in 0..kk {
                sum += v[(a, m)] * c[m];
            }
            coef[a] = sum;
        }
        let coef_norm2: f64 = c.iter().map(|ci| ci * ci).sum();
        let quad: f64 = (0..kk).map(|m| c[m] * (2.0 * vtx[m] - e[m] * c[m])).sum();
        let sse = (yy - quad).max(0.0);
        let gamma: f64 = e
            .iter()
            .map(|&em| {
                let num = alpha * em;
                let den = lambda + num;
                if den > 0.0 { num / den } else { 0.0 }
            })
            .sum();

        let lam_num = gamma + 2.0 * ev_cfg.lambda_1;
        let lam_den = coef_norm2 + 2.0 * ev_cfg.lambda_2;
        let next_lambda = if lam_den > 0.0 && lam_num.is_finite() && lam_num >= 0.0 {
            lam_num / lam_den
        } else if lam_num == 0.0 {
            lambda
        } else {
            // Pure ML-II (`lambda_2 = 0`) with zero coefficients: infinite
            // weight precision shrinks slopes to zero; cap safely.
            1e12_f64.max(lambda)
        };

        let alp_num = (n - level_dof - gamma) + 2.0 * ev_cfg.alpha_1;
        let alp_den = sse + 2.0 * ev_cfg.alpha_2;
        let next_alpha = if alp_num > 0.0 && alp_den > 0.0 {
            alp_num / alp_den
        } else if alp_num <= 0.0 {
            // Under pairwise gaps or n <= gamma with alpha_1 == 0, keep
            // alpha positive and stop cleanly.
            alpha
        } else {
            // Exact noiseless fit with alpha_2 == 0: cap noise precision
            // finitely so 1/alpha stays finite and near zero.
            (alp_num / (f64::EPSILON * (1.0 + yy))).min(1e30)
        };

        if !next_alpha.is_finite()
            || next_alpha <= 0.0
            || !next_lambda.is_finite()
            || next_lambda < 0.0
        {
            break;
        }
        alpha = next_alpha;
        lambda = next_lambda;

        if it != 0 {
            let diff: f64 = coef.iter().zip(&old_coef).map(|(a, b)| (a - b).abs()).sum();
            let size: f64 = coef.iter().map(|a| a.abs()).sum();
            if diff <= EVIDENCE_TOL * size {
                converged = true;
                break;
            }
        }
        old_coef.copy_from_slice(&coef);
    }

    // Recompute final `c`, `coef`, and `gamma` at the converged `(alpha, lambda)`
    // so coefficients, covariance, and degrees of freedom are mutually exact.
    let ratio = lambda / alpha;
    if !ratio.is_finite() || ratio < 0.0 {
        return None;
    }
    for m in 0..kk {
        let denom = e[m] + ratio;
        c[m] = if denom > 0.0 { vtx[m] / denom } else { 0.0 };
    }
    for a in 0..kk {
        let mut sum = 0.0;
        for m in 0..kk {
            sum += v[(a, m)] * c[m];
        }
        coef[a] = sum;
    }
    let gamma: f64 = e
        .iter()
        .map(|&em| {
            let num = alpha * em;
            let den = lambda + num;
            if den > 0.0 { num / den } else { 0.0 }
        })
        .sum();
    if coef.iter().any(|x| !x.is_finite()) {
        return None;
    }
    Some(MacKayResult {
        alpha,
        lambda,
        coef,
        gamma,
        converged,
    })
}

/// Solve one `(Gram, feature_set)` for every reader target `j` using MacKay
/// evidence maximization. Returns one `Option<EvidenceSolvedTarget>` per reader
/// in `readers`.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_evidence_combo(
    cov: &EwCov,
    cross: &Cross,
    tm: Option<&TargetMoments>,
    wj: &[f64],
    readers: &[usize],
    zidx: &[usize],
    fit_intercept: bool,
    standardize: bool,
    pairwise: bool,
    ev_cfg: EvidenceCfg,
    k_total: usize,
) -> Vec<Option<EvidenceSolvedTarget>> {
    let mr = readers.len();
    let mut results: Vec<Option<EvidenceSolvedTarget>> = (0..mr).map(|_| None).collect();
    if cov.n_eff() <= 0.0 {
        return results;
    }

    // Identify kept feature columns and their scales.
    let mut kept_z = Vec::new();
    let mut kept_s = Vec::new();
    if fit_intercept {
        for &zi in &zidx[1..] {
            if standardize {
                let v = cov.var(zi);
                if crate::variance_is_usable(v, cov.raw(zi, zi)) {
                    kept_z.push(zi);
                    kept_s.push(v.sqrt());
                }
            } else {
                kept_z.push(zi);
                kept_s.push(1.0);
            }
        }
    } else {
        for &zi in zidx {
            if standardize {
                let r = cov.raw(zi, zi);
                if r > 0.0 && r.is_finite() {
                    kept_z.push(zi);
                    kept_s.push(r.sqrt());
                }
            } else {
                kept_z.push(zi);
                kept_s.push(1.0);
            }
        }
    }
    let kk = kept_z.len();

    // Eigendecompose the normalized Gram once for all readers sharing this Gram.
    let eigen = if kk > 0 {
        let mut mat = Mat::<f64>::zeros(kk, kk);
        for a in 0..kk {
            let za = kept_z[a];
            let sa = kept_s[a];
            for b in 0..=a {
                let zb = kept_z[b];
                let sb = kept_s[b];
                let val = if fit_intercept {
                    cov.cov(za, zb) / (sa * sb)
                } else {
                    cov.raw(za, zb) / (sa * sb)
                };
                if !val.is_finite() {
                    return results;
                }
                mat[(a, b)] = val;
            }
        }
        let Some((e_norm, v)) = crate::solve::self_adjoint_eigen(mat.as_ref()) else {
            return results;
        };
        Some((e_norm, v))
    } else {
        None
    };

    let own_kish = if pairwise {
        tm.map(|t| t.n_kish(wj))
    } else {
        None
    };

    let mut e_scaled = vec![0.0; kk];
    let mut xy = vec![0.0; kk];
    let mut vtx = vec![0.0; kk];
    // A centred fit estimates its level from the rows: one degree of
    // freedom the noise does not have (review 584, M9-5).
    let level_dof = if fit_intercept { 1.0 } else { 0.0 };

    for (jj, &j) in readers.iter().enumerate() {
        let n = if pairwise {
            own_kish.as_ref().and_then(|v| v[j])
        } else {
            cov.n_kish()
        };
        let Some(n) = n.filter(|&n| n.is_finite() && n > 0.0) else {
            continue;
        };
        let cyy = tm.map_or(0.0, |t| t.vars()[j].max(0.0));
        let my = cross.my[j];
        let yy = if fit_intercept {
            n * cyy
        } else {
            n * (cyy + my * my)
        };
        if !yy.is_finite() {
            continue;
        }

        let mut beta = vec![0.0; k_total];
        let mut support = vec![f64::NAN; k_total];
        let slope_zidx = if fit_intercept { &zidx[1..] } else { zidx };
        for &zi in slope_zidx {
            support[zi] = 0.0;
        }

        if kk == 0 {
            let alp_num = n - level_dof + 2.0 * ev_cfg.alpha_1;
            let alp_den = yy + 2.0 * ev_cfg.alpha_2;
            let alpha = if alp_den > 0.0 {
                alp_num / alp_den
            } else {
                (alp_num / (f64::EPSILON * (1.0 + yy))).min(1e30)
            };
            if !(alpha.is_finite() && alpha > 0.0) {
                continue;
            }
            if fit_intercept {
                beta[0] = my;
            }
            let edf = if fit_intercept { 1.0 } else { 0.0 };
            results[jj] = Some(EvidenceSolvedTarget {
                converged: true,
                beta,
                edf,
                support,
                slot: EvidenceSlot {
                    alpha,
                    lambda: 1.0,
                    sigma: LowerTriangle::zeros(0),
                    z: Vec::new(),
                    s: Vec::new(),
                    mean: Vec::new(),
                    centred: fit_intercept,
                    n,
                },
            });
            continue;
        }

        let (e_norm, v) = eigen.as_ref().expect("kk > 0");
        for m in 0..kk {
            e_scaled[m] = (n * e_norm[m]).max(0.0);
        }
        let mut xy_ok = true;
        for a in 0..kk {
            let za = kept_z[a];
            let sa = kept_s[a];
            let c_xy = if fit_intercept {
                cross.c[j][za]
            } else {
                cross.c[j][za] + cross.mj[j][za] * my
            };
            let val = n * c_xy / sa;
            if !val.is_finite() {
                xy_ok = false;
                break;
            }
            xy[a] = val;
        }
        if !xy_ok {
            continue;
        }
        for m in 0..kk {
            let mut sum = 0.0;
            for a in 0..kk {
                sum += v[(a, m)] * xy[a];
            }
            vtx[m] = sum;
        }

        let Some(MacKayResult {
            alpha,
            lambda,
            coef,
            gamma,
            converged,
        }) = mackay_fixed_point(&e_scaled, v, &vtx, yy, cyy, n, level_dof, ev_cfg)
        else {
            continue;
        };
        // Where the rows leave the noise no degree of freedom, `n − γ +
        // 2α₁ ≤ 0`, the fixed point kept its start for `α`, `1/var(y)`,
        // which is no estimate of the noise: the fit stands, and the noise's
        // precision is withheld (NaN), so `pred_std`, the row's inflation
        // and the coefficients' variances read none.
        let noise_alpha = if n - level_dof - gamma + 2.0 * ev_cfg.alpha_1 > 0.0 {
            alpha
        } else {
            f64::NAN
        };

        // Unscale slopes and recover intercept.
        for a in 0..kk {
            let za = kept_z[a];
            beta[za] = if standardize {
                coef[a] / kept_s[a]
            } else {
                coef[a]
            };
        }
        let mut kept_means = Vec::with_capacity(kk);
        if fit_intercept {
            let mut b0 = my;
            for &za in kept_z.iter().take(kk) {
                let mj = if pairwise {
                    cross.mj[j][za]
                } else {
                    cov.mean(za)
                };
                kept_means.push(mj);
                b0 -= mj * beta[za];
            }
            beta[0] = b0;
        } else {
            kept_means.resize(kk, 0.0);
        }
        if beta.iter().any(|x| !x.is_finite()) {
            continue;
        }

        // Build posterior covariance `Sigma = V diag(1 / (alpha * e_m + lambda)) Vᵀ`.
        let mut inv_d = vec![0.0; kk];
        let mut shrink_d = vec![0.0; kk];
        for m in 0..kk {
            let den = alpha * e_scaled[m] + lambda;
            inv_d[m] = if den > 0.0 { 1.0 / den } else { 0.0 };
            shrink_d[m] = if den > 0.0 {
                (alpha * e_scaled[m]) / den
            } else {
                0.0
            };
        }
        let mut sigma = LowerTriangle::zeros(kk);
        let packed = sigma.packed_mut();
        let mut at = 0;
        for a in 0..kk {
            for b in 0..=a {
                let mut sum = 0.0;
                for m in 0..kk {
                    sum += v[(a, m)] * v[(b, m)] * inv_d[m];
                }
                packed[at + b] = sum;
            }
            at += a + 1;
        }
        if packed.iter().any(|x| !x.is_finite()) {
            continue;
        }

        // Per-coefficient data shares `diag(V diag(alpha*e / (alpha*e + lambda)) Vᵀ)`.
        for a in 0..kk {
            let mut share = 0.0;
            for m in 0..kk {
                let vam = v[(a, m)];
                share += vam * vam * shrink_d[m];
            }
            support[kept_z[a]] = share.clamp(0.0, 1.0);
        }
        let edf = gamma + if fit_intercept { 1.0 } else { 0.0 };

        results[jj] = Some(EvidenceSolvedTarget {
            converged,
            beta,
            edf,
            support,
            slot: EvidenceSlot {
                alpha: noise_alpha,
                lambda,
                sigma,
                z: kept_z.clone(),
                s: kept_s.clone(),
                mean: kept_means,
                centred: fit_intercept,
                n,
            },
        });
    }

    results
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A design's eigenbasis and `V'X'y` from rows `x` (row-major, `k` a row)
    /// and targets `y`, by the oracle's eigensolver: the fixed point's inputs.
    fn inputs(x: &[f64], y: &[f64], k: usize) -> (Vec<f64>, Mat<f64>, Vec<f64>, f64) {
        let n = y.len();
        let g = Mat::<f64>::from_fn(k, k, |a, b| {
            (0..n).map(|i| x[i * k + a] * x[i * k + b]).sum()
        });
        let (e, v) = crate::solve::self_adjoint_eigen(g.as_ref()).unwrap();
        let xy: Vec<f64> = (0..k)
            .map(|a| (0..n).map(|i| x[i * k + a] * y[i]).sum())
            .collect();
        let vtx = (0..k)
            .map(|m| (0..k).map(|a| v[(a, m)] * xy[a]).sum())
            .collect();
        let yy = y.iter().map(|t| t * t).sum();
        (e.iter().map(|v| v.max(0.0)).collect(), v, vtx, yy)
    }

    fn rows(n: usize, k: usize, scale: f64) -> (Vec<f64>, Vec<f64>) {
        let mut s = 3u64;
        let mut u = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64 - 0.5
        };
        let x: Vec<f64> = (0..n * k).map(|_| u()).collect();
        let y = (0..n)
            .map(|i| {
                scale * ((0..k).map(|a| (a as f64 - 1.0) * x[i * k + a]).sum::<f64>() + 0.3 * u())
            })
            .collect();
        (x, y)
    }

    /// PLAN 584 (M9-14): **the fixed point solves its own equations** at the
    /// `(α, λ)` it returns, `λ = (γ + 2λ₁)/(|c|² + 2λ₂)` and `α = (n − c −
    /// γ + 2α₁)/(SSE + 2α₂)` to rounding (`c` the level's degree of
    /// freedom, 1 for a centred fit and 0 through the origin; M9-5), under
    /// the default priors and under scikit-learn's, and it stops by its
    /// rule, not at its cap.
    #[test]
    fn the_fixed_point_solves_its_equations() {
        let (x, y) = rows(80, 3, 1.0);
        let (e, v, vtx, yy) = inputs(&x, &y, 3);
        for (cfg, dof) in [
            (EvidenceCfg::default(), 0.0),
            (EvidenceCfg::default(), 1.0),
            (EvidenceCfg::uniform(1e-6), 0.0),
            (EvidenceCfg::uniform(1e-6), 1.0),
        ] {
            let r = mackay_fixed_point(&e, &v, &vtx, yy, yy / 80.0, 80.0, dof, cfg).unwrap();
            assert!(r.converged);
            let ratio = r.lambda / r.alpha;
            let c: Vec<f64> = (0..3).map(|m| vtx[m] / (e[m] + ratio)).collect();
            let norm2: f64 = c.iter().map(|t| t * t).sum();
            let quad: f64 = (0..3).map(|m| c[m] * (2.0 * vtx[m] - e[m] * c[m])).sum();
            let sse = yy - quad;
            let lam = (r.gamma + 2.0 * cfg.lambda_1) / (norm2 + 2.0 * cfg.lambda_2);
            let alp = (80.0 - dof - r.gamma + 2.0 * cfg.alpha_1) / (sse + 2.0 * cfg.alpha_2);
            assert!(
                (lam - r.lambda).abs() <= 1e-9 * r.lambda,
                "{lam} vs {}",
                r.lambda
            );
            assert!(
                (alp - r.alpha).abs() <= 1e-9 * r.alpha,
                "{alp} vs {}",
                r.alpha
            );
        }
    }

    /// PLAN 584 (M9-2, M9-8): **under the default priors the fit is the same
    /// in every unit of the target**: the target times 1e-4 gives the noise
    /// precision times 1e8 and the coefficients times 1e-4, to rounding,
    /// with the same number of passes' worth of convergence; under
    /// scikit-learn's `1e-6` the precision at a target of spread 1e-4 is
    /// far from that (the prior's rate is in the target's squared units).
    #[test]
    fn the_default_fit_is_the_same_in_every_unit_of_the_target() {
        let (x, y) = rows(200, 3, 1.0);
        let small: Vec<f64> = y.iter().map(|t| t * 1e-4).collect();
        let (e, v, vtx, yy) = inputs(&x, &y, 3);
        let (_, _, vtx_s, yy_s) = inputs(&x, &small, 3);
        let run = |vtx: &[f64], yy: f64, cfg| {
            mackay_fixed_point(&e, &v, vtx, yy, yy / 200.0, 200.0, 1.0, cfg).unwrap()
        };
        let (a, b) = (
            run(&vtx, yy, EvidenceCfg::default()),
            run(&vtx_s, yy_s, EvidenceCfg::default()),
        );
        assert!(b.converged && a.converged);
        assert!((b.alpha * 1e-8 - a.alpha).abs() <= 1e-8 * a.alpha);
        for (p, q) in a.coef.iter().zip(&b.coef) {
            assert!(
                (q * 1e4 - p).abs() <= 1e-8 * p.abs().max(1e-3),
                "{p} vs {q}"
            );
        }
        let skl = run(&vtx_s, yy_s, EvidenceCfg::uniform(1e-6));
        assert!((skl.alpha * 1e-8 - a.alpha).abs() > 0.5 * a.alpha);
    }

    /// PLAN 584 (M9-14): **each guard of the fixed point, both sides.**
    /// Coefficients of 0 under `λ₂ = 0` (no cross-moment with the target):
    /// `λ` takes the cap of `1e12` rather than `γ/0`, and a target that
    /// moves with the features does not. A fit with no noise under `α₂ =
    /// 0`: `α` is finite and at most `1e30` rather than `(n − γ)/0`, and a
    /// noisy fit's is below `1e8`. Rows that leave the noise no degree of
    /// freedom (`n − c − γ ≤ 0`): `α` keeps its start, `1/var(y)`, and the
    /// caller reads that as no estimate; with one row more it moves.
    #[test]
    fn each_guard_of_the_fixed_point_holds_on_both_sides() {
        let (x, y) = rows(80, 3, 1.0);
        let (e, v, vtx, yy) = inputs(&x, &y, 3);
        let ml2 = EvidenceCfg::default();
        let zero = vec![0.0; 3];
        let flat = mackay_fixed_point(&e, &v, &zero, yy, yy / 80.0, 80.0, 1.0, ml2).unwrap();
        assert!(flat.lambda >= 1e12, "{}", flat.lambda);
        let moving = mackay_fixed_point(&e, &v, &vtx, yy, yy / 80.0, 80.0, 1.0, ml2).unwrap();
        assert!(moving.lambda < 1e6, "{}", moving.lambda);
        // No noise: the target is the features' own combination.
        let exact: Vec<f64> = (0..80)
            .map(|i| (0..3).map(|a| (a as f64 - 1.0) * x[i * 3 + a]).sum())
            .collect();
        let (_, _, vtx_x, yy_x) = inputs(&x, &exact, 3);
        let still = mackay_fixed_point(&e, &v, &vtx_x, yy_x, yy_x / 80.0, 80.0, 1.0, ml2).unwrap();
        assert!(
            still.alpha.is_finite() && still.alpha <= 1e30 && still.alpha > 1e8,
            "{}",
            still.alpha
        );
        assert!(moving.alpha < 1e8, "{}", moving.alpha);
        // One row and a level: no degree of freedom left.
        let (x2, y2) = rows(1, 3, 1.0);
        let (e2, v2, vtx2, yy2) = inputs(&x2, &y2, 3);
        let start = 1.0 / (yy2 + f64::EPSILON);
        let few = mackay_fixed_point(&e2, &v2, &vtx2, yy2, yy2, 1.0, 1.0, ml2).unwrap();
        assert!(1.0 - 1.0 - few.gamma <= 0.0, "{}", few.gamma);
        assert_eq!(few.alpha, start);
        let (x9, y9) = rows(9, 3, 1.0);
        let (e9, v9, vtx9, yy9) = inputs(&x9, &y9, 3);
        let enough = mackay_fixed_point(&e9, &v9, &vtx9, yy9, yy9 / 9.0, 9.0, 1.0, ml2).unwrap();
        assert!(9.0 - 1.0 - enough.gamma > 0.0);
        assert_ne!(enough.alpha, 1.0 / (yy9 / 9.0 + f64::EPSILON));
    }
}

#[cfg(test)]
mod sweep_af_fixed_point_tests;

#[cfg(test)]
mod mutant_tests;
