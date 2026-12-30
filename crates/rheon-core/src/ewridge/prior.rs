//! Hierarchical dynamic-prior solve path for [`EwRidge`].
//!
//! Kept in its own submodule so `ewridge.rs` stays well below the repository
//! file-size cap and models without `prior_weight` pay zero extra code in
//! their hot solve loops.
//!
//! On the sum scale, a dynamic prior `beta_p` with strength
//! `tau = prior_weight * m_j` solves the system below. `m_j = Σ λ^a w / Σ λ^a`
//! is the mean weight of the rows the target's fit is read from, a window's
//! own under one ([`EwRidge::prior_unit`], PLAN 802), so `prior_weight` counts
//! rows and a factor on every weight moves no fit:
//!
//! ```text
//! (W_j S_j + ridge_eff D_ridge + tau D_prior) beta
//!     = W_j eta_j + ridge_eff D_ridge beta_0_static + tau D_prior beta_p
//! ```
//!
//! where `D_prior = I` when `prior_include_intercept` is true (or
//! `fit_intercept` is false) and `D_prior = diag(0, I_k)` when
//! `fit_intercept` is true and `prior_include_intercept` is false.
//!
//! Under `fit_intercept && !ridge_scale && !standardize && prior_include_intercept`,
//! the intercept is eliminated by exact Schur complement so feature levels `L`
//! never incur `L^2 * eps` cancellation while matching the full `(k+1)x(k+1)`
//! system to machine precision:
//!
//! ```text
//! alpha = W_j * tau / (W_j + tau),   q = (W_j / (W_j + tau)) * m_j
//! (W_j C + alpha m_j m_j^T + (W_j ridge + tau) I) beta_s
//!     = W_j c_j + alpha (ybar_j - beta_{p,0}) m_j + W_j ridge beta_{0,s} + tau beta_{p,s}
//! beta_0 = (W_j (ybar_j - m_j . beta_s) + tau beta_{p,0}) / (W_j + tau)
//! ```
//!
//! Under `standardize`, the prior enters in standardized centered coordinates
//! `z_tilde = [1, (x - m)/s]`, where the data Gram is block-diagonal
//! `diag(1, R)` and the prior preserves both shift and scale invariance.

use crate::constraint::{Constraint, Scratch as ProjScratch};
use crate::gaps::Cross;
use crate::lincon::{ConstraintProj, LinearConstraints};
use crate::qp::{Gram, QpStatus, QpWork, solve_qp};
use crate::solve::{FactorWork, SpdFactor};
use crate::{EwCov, TargetGaps};

use super::{EwRidge, Parts, Ran, Solved};

/// Scale a data weight or decayed `prior_scale` by `read_lam` (`1.0` leaves
/// the bits untouched).
#[inline]
pub(super) fn scale_w(w: f64, read_lam: f64) -> f64 {
    if read_lam < 1.0 { w * read_lam } else { w }
}

/// Whether `prior` has a finite `k_total`-length vector for target `j`.
pub(super) fn valid_prior_of(
    prior: Option<&[Vec<f64>]>,
    j: usize,
    k_total: usize,
) -> Option<&[f64]> {
    let v = prior?.get(j)?;
    (v.len() == k_total && v.iter().all(|x| x.is_finite())).then_some(v.as_slice())
}

/// Whether a flat `n_targets * k_total` slice has a finite slice for target `j`.
pub(super) fn valid_flat_prior_of(
    flat: Option<&[f64]>,
    j: usize,
    k_total: usize,
) -> Option<&[f64]> {
    let slice = flat?;
    let start = j.checked_mul(k_total)?;
    let end = start.checked_add(k_total)?;
    let v = slice.get(start..end)?;
    v.iter().all(|x| x.is_finite()).then_some(v)
}

impl EwRidge {
    /// Whether cold-start (`W_j == 0`) can predict directly from a parent prior.
    #[inline]
    pub(super) fn cold_start_identified(&self) -> bool {
        !self.cfg.fit_intercept || self.cfg.prior_include_intercept
    }

    /// Cold-start posterior at `W_j == 0`: `bp` itself, projected onto
    /// `constraints` or `constraint` if configured. Returns `false` if the
    /// intercept is unidentified or projection fails.
    pub(super) fn cold_start_beta(&self, bp: &[f64], out: &mut [f64]) -> bool {
        let kc = self.cfg.k_total();
        if !self.cold_start_identified()
            || bp.len() != kc
            || !bp.iter().all(|v| v.is_finite())
            || out.len() != kc
        {
            return false;
        }
        out.copy_from_slice(bp);
        let off = usize::from(self.cfg.fit_intercept);
        let kf = self.cfg.n_features;
        if let Some(lc) = &self.cfg.constraints {
            return project_slopes_linear(lc, kf, &mut out[off..]);
        }
        if let Some(con) = &self.cfg.constraint {
            let mut scratch = ProjScratch::default();
            con.project(&mut out[off..], None, &mut scratch);
        }
        true
    }

    /// Solve one group of targets sharing the same Gram, decayed weight `wj`,
    /// and feature means, all having valid finite dynamic priors. `has_data`
    /// is whether the target's un-decayed weight is positive (so extreme decay
    /// underflow to `wj == 0.0` still solves the documented limit rather than
    /// cold-start), and `read_lam` decays `cov.prior_scale()` under
    /// `ridge_scale = true`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn solve_with_prior(
        &self,
        cov: &EwCov,
        cross: &Cross,
        readers: &[usize],
        wj: f64,
        has_data: bool,
        read_lam: f64,
        r_raw: &[Vec<f64>],
        priors: &[Vec<f64>],
        failures: &mut u64,
        work: &mut FactorWork,
        parts: &mut Parts,
        zidx: &[usize],
        ridge: f64,
        centred: bool,
    ) -> Option<Solved> {
        let tau = self.prior_tau(*readers.first()?)?;
        let inc_int = self.cfg.prior_include_intercept;
        let kc = zidx.len();
        let mr = readers.len();
        debug_assert_eq!(kc, self.cfg.k_total());
        debug_assert!(!readers.is_empty());

        // Zero child weight under mean-scale ridge: exact limit `W_j -> 0+`
        // is `beta = bp` (projected onto constraints if present) when the
        // intercept is pooled (or absent); unidentified otherwise.
        if !self.cfg.ridge_scale && !has_data {
            if !self.cold_start_identified() {
                return None;
            }
            let mut sol = vec![0.0; kc * mr];
            let mut ill = false;
            for (jj, &j) in readers.iter().enumerate() {
                if !self.cold_start_beta(&priors[j], &mut sol[jj * kc..(jj + 1) * kc]) {
                    *failures += 1;
                    ill = true;
                    sol.fill(f64::NAN);
                    break;
                }
            }
            return Some(Solved {
                sol,
                factor: None,
                proj: None,
                a: Vec::new(),
                keep: Vec::new(),
                s: Vec::new(),
                mean: Vec::new(),
                centred,
                shift: tau,
                shift_diag: Vec::new(),
                raise: 0.0,
                scale: 0.0,
                ill,
                intercept_weight: (centred && inc_int).then_some(0.0),
                edf0: Some(0.0),
                lam_intercept: None,
                flat: Vec::new(),
            });
        }

        if centred {
            if self.cfg.standardize {
                self.solve_centred_std_prior(
                    cov, cross, readers, wj, priors, failures, work, parts, zidx, ridge, tau,
                    inc_int,
                )
            } else {
                self.solve_centred_unstd_prior(
                    cov, cross, readers, wj, priors, failures, work, parts, zidx, ridge, tau,
                    inc_int,
                )
            }
        } else if self.cfg.ridge_scale {
            self.solve_ridge_scale_prior(
                cov, readers, wj, read_lam, r_raw, priors, failures, work, parts, zidx, ridge, tau,
                inc_int,
            )
        } else if !self.cfg.standardize {
            self.solve_origin_unstd_prior(
                cov, readers, wj, r_raw, priors, failures, work, parts, zidx, ridge, tau,
            )
        } else {
            self.solve_origin_std_prior(
                cov, readers, wj, r_raw, priors, failures, work, parts, zidx, ridge, tau,
            )
        }
    }

    /// Centred unstandardized solve with dynamic prior (Schur complement when
    /// `prior_include_intercept` is true; plain centred slopes when false).
    #[allow(clippy::too_many_arguments)]
    fn solve_centred_unstd_prior(
        &self,
        cov: &EwCov,
        cross: &Cross,
        readers: &[usize],
        wj: f64,
        priors: &[Vec<f64>],
        failures: &mut u64,
        work: &mut FactorWork,
        parts: &mut Parts,
        zidx: &[usize],
        ridge: f64,
        tau: f64,
        inc_int: bool,
    ) -> Option<Solved> {
        let kc = zidx.len();
        let kf = kc - 1;
        let mr = readers.len();
        let pairwise = self.cfg.target_gaps == TargetGaps::Pairwise;
        let j0 = readers[0];
        let mut mj = Vec::with_capacity(kf);
        for i in 0..kf {
            let z = zidx[i + 1];
            mj.push(if pairwise {
                cross.mj[j0][z]
            } else {
                cov.mean(z)
            });
        }
        let d0 = wj + tau;
        let w_ratio = wj / d0;
        let alpha = if inc_int { w_ratio * tau } else { 0.0 };
        let rel = self.ridge_relative;
        let shift = wj * ridge + tau;
        let mut shift_diag = if rel {
            Vec::with_capacity(kf)
        } else {
            Vec::new()
        };

        let Parts {
            a: asub,
            b: bsub,
            sol,
            out,
            pos,
            kept_s,
            mean,
            quads,
            raised,
            ..
        } = &mut *parts;

        asub.clear();
        asub.resize(kf * kf, 0.0);
        for i in 0..kf {
            let zi = zidx[i + 1];
            for l in 0..=i {
                let mut v = wj * cov.cov(zi, zidx[l + 1]);
                if inc_int {
                    v += alpha * mj[i] * mj[l];
                }
                asub[i * kf + l] = v;
            }
            let s_i = if rel {
                let v = wj * ridge * cov.cov(zi, zi).max(0.0) + tau;
                shift_diag.push(v);
                v
            } else {
                shift
            };
            asub[i * kf + i] += s_i;
        }

        bsub.clear();
        bsub.resize(kf * mr, 0.0);
        for (jj, &j) in readers.iter().enumerate() {
            let bp = &priors[j];
            let bp0 = bp[0];
            for i in 0..kf {
                let z = zidx[i + 1];
                let mut v = wj * cross.c[j][z] + tau * bp[z];
                if inc_int {
                    v += alpha * (cross.my[j] - bp0) * mj[i];
                }
                if let Some(c0) = &self.cfg.coef_prior {
                    let r_i = if rel {
                        ridge * cov.cov(z, z).max(0.0)
                    } else {
                        ridge
                    };
                    v += wj * r_i * c0[j][z];
                }
                bsub[jj * kf + i] = v;
            }
        }

        let Ran { factor, raise } =
            Self::run_solve(failures, work, quads, asub, bsub, kf, mr, None, raised, sol)?;
        let mut ill = factor.is_none();
        let mut proj = None;
        if let (Some(f), Some(lc)) = (&factor, &self.cfg.constraints) {
            let q = lc.n_constraints();
            let mut c_mat = vec![0.0; q * kf];
            for (row_i, row) in lc.matrix.iter().enumerate() {
                c_mat[row_i * kf..(row_i + 1) * kf].copy_from_slice(row);
            }
            match ConstraintProj::from_spd_factor(f, c_mat, lc.rhs.clone(), kf, q) {
                Some(p) => {
                    for jj in 0..mr {
                        p.project_solution(&mut sol[jj * kf..(jj + 1) * kf]);
                    }
                    proj = Some(p);
                }
                None => {
                    *failures += 1;
                    ill = true;
                }
            }
        }

        out.clear();
        out.resize(kc * mr, if ill { f64::NAN } else { 0.0 });
        if !ill {
            for (jj, &j) in readers.iter().enumerate() {
                let mut dot_mb = 0.0;
                for i in 0..kf {
                    let b_i = sol[jj * kf + i];
                    out[jj * kc + i + 1] = b_i;
                    dot_mb += mj[i] * b_i;
                }
                out[jj * kc] = if inc_int {
                    (wj * (cross.my[j] - dot_mb) + tau * priors[j][0]) / d0
                } else {
                    cross.my[j] - dot_mb
                };
            }
        }

        mean.clear();
        if inc_int {
            mean.extend(mj.iter().map(|&m_i| w_ratio * m_i));
        } else {
            mean.extend_from_slice(&mj);
        }
        let edf0 = match &factor {
            Some(f) if !ill => {
                if inc_int {
                    let q_form = match &proj {
                        Some(p) => p.projected_quad_spd(f, mean),
                        None => f.quad_forms(mean, kf, 1)[0],
                    };
                    (w_ratio - tau * q_form).clamp(0.0, 1.0)
                } else {
                    1.0
                }
            }
            _ => f64::NAN,
        };

        kept_s.clear();
        kept_s.resize(kf, 1.0);
        pos.clear();
        pos.extend(1..=kf);

        Some(Solved {
            sol: std::mem::take(out),
            factor,
            proj,
            a: std::mem::take(asub),
            keep: std::mem::take(pos),
            s: std::mem::take(kept_s),
            mean: std::mem::take(mean),
            centred: true,
            shift,
            shift_diag,
            raise,
            scale: wj,
            ill,
            intercept_weight: inc_int.then_some(w_ratio),
            edf0: Some(edf0),
            lam_intercept: None,
            flat: Vec::new(),
        })
    }

    /// Centred standardized solve with dynamic prior in standardized centered
    /// coordinates `z_tilde = [1, (x - m)/s]`.
    #[allow(clippy::too_many_arguments)]
    fn solve_centred_std_prior(
        &self,
        cov: &EwCov,
        cross: &Cross,
        readers: &[usize],
        wj: f64,
        priors: &[Vec<f64>],
        failures: &mut u64,
        work: &mut FactorWork,
        parts: &mut Parts,
        zidx: &[usize],
        ridge: f64,
        tau: f64,
        inc_int: bool,
    ) -> Option<Solved> {
        let kc = zidx.len();
        let kf = kc - 1;
        let mr = readers.len();
        let pairwise = self.cfg.target_gaps == TargetGaps::Pairwise;
        let j0 = readers[0];
        let mut mj = Vec::with_capacity(kf);
        for i in 0..kf {
            let z = zidx[i + 1];
            mj.push(if pairwise {
                cross.mj[j0][z]
            } else {
                cov.mean(z)
            });
        }
        let d0 = wj + tau;
        let w_ratio = wj / d0;
        let shift = wj * ridge + tau;

        let Parts {
            scale: s,
            cols: keep,
            a: asub,
            b: bsub,
            sol,
            out,
            pos,
            kept_s,
            mean,
            quads,
            raised,
            ..
        } = &mut *parts;

        let var = |i: usize| cov.cov(zidx[i + 1], zidx[i + 1]);
        s.clear();
        s.extend((0..kf).map(|i| var(i).max(0.0).sqrt()));
        keep.clear();
        keep.extend(
            (0..kf)
                .filter(|&i| crate::variance_is_usable(var(i), cov.raw(zidx[i + 1], zidx[i + 1]))),
        );
        let kk = keep.len();
        let mut is_kept = vec![false; kf];
        for &i in keep.iter() {
            is_kept[i] = true;
        }

        out.clear();
        out.resize(kc * mr, 0.0);
        // Dropped (zero-variance) slopes inherit the parent prior directly.
        for (jj, &j) in readers.iter().enumerate() {
            let bp = &priors[j];
            for (i, &kept) in is_kept.iter().enumerate() {
                if !kept {
                    out[jj * kc + i + 1] = bp[zidx[i + 1]];
                }
            }
        }

        let mut factor = None;
        let mut raise = 0.0;
        let mut proj = None;
        let mut ill = false;

        if kk == 0 {
            if let Some(lc) = &self.cfg.constraints {
                for jj in 0..mr {
                    if !project_slopes_linear(lc, kf, &mut out[jj * kc + 1..(jj + 1) * kc]) {
                        *failures += 1;
                        ill = true;
                        out.fill(f64::NAN);
                        break;
                    }
                }
            }
        } else {
            asub.clear();
            asub.resize(kk * kk, 0.0);
            for (i2, &i) in keep.iter().enumerate() {
                let zi = zidx[i + 1];
                for (j2, &l) in keep[..=i2].iter().enumerate() {
                    asub[i2 * kk + j2] = wj * cov.cov(zi, zidx[l + 1]) / (s[i] * s[l]);
                }
            }
            for i2 in 0..kk {
                asub[i2 * kk + i2] += shift;
            }
            bsub.clear();
            bsub.resize(kk * mr, 0.0);
            for (jj, &j) in readers.iter().enumerate() {
                let bp = &priors[j];
                for (i2, &i) in keep.iter().enumerate() {
                    let z = zidx[i + 1];
                    let mut v = wj * cross.c[j][z] / s[i] + tau * bp[z] * s[i];
                    if let Some(c0) = &self.cfg.coef_prior {
                        v += wj * ridge * c0[j][z] * s[i];
                    }
                    bsub[jj * kk + i2] = v;
                }
            }
            let ran =
                Self::run_solve(failures, work, quads, asub, bsub, kk, mr, None, raised, sol)?;
            ill = ran.factor.is_none();
            raise = ran.raise;
            if let (Some(f), Some(lc)) = (&ran.factor, &self.cfg.constraints) {
                let q = lc.n_constraints();
                let mut c_mat = vec![0.0; q * kk];
                for (row_i, row) in lc.matrix.iter().enumerate() {
                    for (i2, &i) in keep.iter().enumerate() {
                        c_mat[row_i * kk + i2] = row[i] / s[i];
                    }
                }
                if kk == kf {
                    match ConstraintProj::from_spd_factor(f, c_mat, lc.rhs.clone(), kk, q) {
                        Some(p) => {
                            for jj in 0..mr {
                                p.project_solution(&mut sol[jj * kk..(jj + 1) * kk]);
                            }
                            proj = Some(p);
                        }
                        None => {
                            *failures += 1;
                            ill = true;
                            out.fill(f64::NAN);
                        }
                    }
                } else {
                    // Some columns were dropped: adjust RHS per reader for the
                    // fixed dropped slopes (`bp[d+1]`).
                    for (jj, &j) in readers.iter().enumerate() {
                        let bp = &priors[j];
                        let mut rhs_adj = lc.rhs.clone();
                        for (row_i, row) in lc.matrix.iter().enumerate() {
                            for (i, &kept) in is_kept.iter().enumerate() {
                                if !kept {
                                    rhs_adj[row_i] -= row[i] * bp[zidx[i + 1]];
                                }
                            }
                        }
                        match ConstraintProj::from_spd_factor(f, c_mat.clone(), rhs_adj, kk, q) {
                            Some(p) => {
                                p.project_solution(&mut sol[jj * kk..(jj + 1) * kk]);
                                if jj == 0 {
                                    proj = Some(p);
                                }
                            }
                            None => {
                                *failures += 1;
                                ill = true;
                                out.fill(f64::NAN);
                                break;
                            }
                        }
                    }
                }
            }
            if !ill {
                for jj in 0..mr {
                    for (i2, &i) in keep.iter().enumerate() {
                        out[jj * kc + i + 1] = sol[jj * kk + i2] / s[i];
                    }
                }
            }
            factor = ran.factor;
        }

        if !ill {
            for (jj, &j) in readers.iter().enumerate() {
                let bp = &priors[j];
                let mut dot_mb = 0.0;
                let mut dot_mbp = 0.0;
                for i in 0..kf {
                    dot_mb += mj[i] * out[jj * kc + i + 1];
                    dot_mbp += mj[i] * bp[zidx[i + 1]];
                }
                out[jj * kc] = if inc_int {
                    let b0_tilde = (wj * cross.my[j] + tau * (bp[0] + dot_mbp)) / d0;
                    b0_tilde - dot_mb
                } else {
                    cross.my[j] - dot_mb
                };
            }
        }

        let a = if kk > 0 {
            std::mem::take(asub)
        } else {
            Vec::new()
        };
        mean.clear();
        mean.extend(keep.iter().map(|&i| mj[i]));
        kept_s.clear();
        kept_s.extend(keep.iter().map(|&i| s[i]));
        pos.clear();
        pos.extend(keep.iter().map(|&i| i + 1));

        Some(Solved {
            sol: std::mem::take(out),
            factor,
            proj,
            a,
            keep: std::mem::take(pos),
            s: std::mem::take(kept_s),
            mean: std::mem::take(mean),
            centred: true,
            shift,
            shift_diag: Vec::new(),
            raise,
            scale: wj,
            ill,
            intercept_weight: inc_int.then_some(w_ratio),
            edf0: Some(if inc_int { w_ratio } else { 1.0 }),
            lam_intercept: None,
            flat: Vec::new(),
        })
    }

    /// Sum-scale (`ridge_scale = true`) solve with dynamic prior.
    #[allow(clippy::too_many_arguments)]
    fn solve_ridge_scale_prior(
        &self,
        cov: &EwCov,
        readers: &[usize],
        wj: f64,
        read_lam: f64,
        r_raw: &[Vec<f64>],
        priors: &[Vec<f64>],
        failures: &mut u64,
        work: &mut FactorWork,
        parts: &mut Parts,
        zidx: &[usize],
        ridge: f64,
        tau: f64,
        inc_int: bool,
    ) -> Option<Solved> {
        let kc = zidx.len();
        let mr = readers.len();
        let ps = scale_w(cov.prior_scale(), read_lam) * self.sum_unit_of(readers);
        let pool_slot = |ai: usize| !self.cfg.fit_intercept || inc_int || ai > 0;

        parts.a.clear();
        parts.a.resize(kc * kc, 0.0);
        for (ai, &zi) in zidx.iter().enumerate() {
            for (aj, &zj) in zidx.iter().enumerate() {
                parts.a[ai * kc + aj] = wj * cov.raw(zi, zj);
            }
            parts.a[ai * kc + ai] += ps * ridge + if pool_slot(ai) { tau } else { 0.0 };
        }
        parts.b.clear();
        parts.b.resize(kc * mr, 0.0);
        for (jj, &j) in readers.iter().enumerate() {
            let bp = &priors[j];
            for (ai, &zi) in zidx.iter().enumerate() {
                let mut v = wj * r_raw[jj][zi];
                if let Some(c0) = &self.cfg.coef_prior {
                    v += ps * ridge * c0[j][zi];
                }
                if pool_slot(ai) {
                    v += tau * bp[zi];
                }
                parts.b[jj * kc + ai] = v;
            }
        }
        let mut solved = Self::solve_raw(
            failures,
            work,
            parts,
            kc,
            mr,
            ps * ridge + tau,
            wj,
            self.cfg.constraints.as_ref(),
            self.cfg.fit_intercept,
        )?;
        solved.lam_intercept = (self.cfg.fit_intercept && !inc_int).then_some(ps * ridge);
        solved.edf0 = Some(0.0);
        Some(solved)
    }

    /// Through-the-origin unstandardized solve with dynamic prior.
    #[allow(clippy::too_many_arguments)]
    fn solve_origin_unstd_prior(
        &self,
        cov: &EwCov,
        readers: &[usize],
        wj: f64,
        r_raw: &[Vec<f64>],
        priors: &[Vec<f64>],
        failures: &mut u64,
        work: &mut FactorWork,
        parts: &mut Parts,
        zidx: &[usize],
        ridge: f64,
        tau: f64,
    ) -> Option<Solved> {
        let kc = zidx.len();
        let mr = readers.len();
        let rel = self.ridge_relative;
        let shift = wj * ridge + tau;
        let mut shift_diag = if rel {
            Vec::with_capacity(kc)
        } else {
            Vec::new()
        };
        parts.a.clear();
        parts.a.resize(kc * kc, 0.0);
        for (ai, &zi) in zidx.iter().enumerate() {
            for (aj, &zj) in zidx.iter().enumerate() {
                parts.a[ai * kc + aj] = wj * cov.raw(zi, zj);
            }
            let s_i = if rel {
                let v = wj * ridge * cov.raw(zi, zi).max(0.0) + tau;
                shift_diag.push(v);
                v
            } else {
                shift
            };
            parts.a[ai * kc + ai] += s_i;
        }
        parts.b.clear();
        parts.b.resize(kc * mr, 0.0);
        for (jj, &j) in readers.iter().enumerate() {
            let bp = &priors[j];
            for (ai, &zi) in zidx.iter().enumerate() {
                let mut v = wj * r_raw[jj][zi] + tau * bp[zi];
                if let Some(c0) = &self.cfg.coef_prior {
                    let r_i = if rel {
                        ridge * cov.raw(zi, zi).max(0.0)
                    } else {
                        ridge
                    };
                    v += wj * r_i * c0[j][zi];
                }
                parts.b[jj * kc + ai] = v;
            }
        }
        let mut solved = Self::solve_raw(
            failures,
            work,
            parts,
            kc,
            mr,
            shift,
            wj,
            self.cfg.constraints.as_ref(),
            false,
        )?;
        solved.shift_diag = shift_diag;
        solved.edf0 = Some(0.0);
        Some(solved)
    }

    /// Through-the-origin standardized solve with dynamic prior.
    #[allow(clippy::too_many_arguments)]
    fn solve_origin_std_prior(
        &self,
        cov: &EwCov,
        readers: &[usize],
        wj: f64,
        r_raw: &[Vec<f64>],
        priors: &[Vec<f64>],
        failures: &mut u64,
        work: &mut FactorWork,
        parts: &mut Parts,
        zidx: &[usize],
        ridge: f64,
        tau: f64,
    ) -> Option<Solved> {
        let kc = zidx.len();
        let mr = readers.len();
        let shift = wj * ridge + tau;
        let Parts {
            scale,
            cols,
            a,
            bs,
            sol,
            out,
            pos,
            kept_s,
            mean,
            quads,
            raised,
            ..
        } = &mut *parts;

        scale.clear();
        scale.extend((0..kc).map(|i| cov.raw(zidx[i], zidx[i]).max(0.0).sqrt()));
        cols.clear();
        cols.extend((0..kc).filter(|&i| scale[i] > 0.0));
        let kk = cols.len();
        let mut is_kept = vec![false; kc];
        for &i in cols.iter() {
            is_kept[i] = true;
        }

        out.clear();
        out.resize(kc * mr, 0.0);
        for (jj, &j) in readers.iter().enumerate() {
            let bp = &priors[j];
            for (i, &kept) in is_kept.iter().enumerate() {
                if !kept {
                    out[jj * kc + i] = bp[zidx[i]];
                }
            }
        }

        if kk == 0 {
            let mut ill = false;
            if let Some(lc) = &self.cfg.constraints {
                for jj in 0..mr {
                    if !project_slopes_linear(lc, kc, &mut out[jj * kc..(jj + 1) * kc]) {
                        *failures += 1;
                        ill = true;
                        out.fill(f64::NAN);
                        break;
                    }
                }
            }
            return Some(Solved {
                sol: std::mem::take(out),
                factor: None,
                proj: None,
                a: Vec::new(),
                keep: Vec::new(),
                s: Vec::new(),
                mean: Vec::new(),
                centred: false,
                shift,
                shift_diag: Vec::new(),
                raise: 0.0,
                scale: wj,
                ill,
                intercept_weight: None,
                edf0: Some(0.0),
                lam_intercept: None,
                flat: Vec::new(),
            });
        }

        a.clear();
        a.resize(kk * kk, 0.0);
        for (i2, &i) in cols.iter().enumerate() {
            for (j2, &l) in cols[..=i2].iter().enumerate() {
                a[i2 * kk + j2] = wj * cov.raw(zidx[i], zidx[l]) / (scale[i] * scale[l]);
            }
        }
        for i2 in 0..kk {
            a[i2 * kk + i2] += shift;
        }
        bs.clear();
        bs.resize(kk * mr, 0.0);
        for (jj, &j) in readers.iter().enumerate() {
            let bp = &priors[j];
            for (i2, &i) in cols.iter().enumerate() {
                let zi = zidx[i];
                let mut v = wj * r_raw[jj][zi] / scale[i] + tau * bp[zi] * scale[i];
                if let Some(c0) = &self.cfg.coef_prior {
                    v += wj * ridge * c0[j][zi] * scale[i];
                }
                bs[jj * kk + i2] = v;
            }
        }

        let Ran { factor, raise } =
            Self::run_solve(failures, work, quads, a, bs, kk, mr, None, raised, sol)?;
        let mut ill = factor.is_none();
        let mut proj = None;
        if let (Some(f), Some(lc)) = (&factor, &self.cfg.constraints) {
            let q = lc.n_constraints();
            let mut c_mat = vec![0.0; q * kk];
            for (row_i, row) in lc.matrix.iter().enumerate() {
                for (i2, &i) in cols.iter().enumerate() {
                    c_mat[row_i * kk + i2] = row[i] / scale[i];
                }
            }
            if kk == kc {
                match ConstraintProj::from_spd_factor(f, c_mat, lc.rhs.clone(), kk, q) {
                    Some(p) => {
                        for jj in 0..mr {
                            p.project_solution(&mut sol[jj * kk..(jj + 1) * kk]);
                        }
                        proj = Some(p);
                    }
                    None => {
                        *failures += 1;
                        ill = true;
                        out.fill(f64::NAN);
                    }
                }
            } else {
                for (jj, &j) in readers.iter().enumerate() {
                    let bp = &priors[j];
                    let mut rhs_adj = lc.rhs.clone();
                    for (row_i, row) in lc.matrix.iter().enumerate() {
                        for (i, &kept) in is_kept.iter().enumerate() {
                            if !kept {
                                rhs_adj[row_i] -= row[i] * bp[zidx[i]];
                            }
                        }
                    }
                    match ConstraintProj::from_spd_factor(f, c_mat.clone(), rhs_adj, kk, q) {
                        Some(p) => {
                            p.project_solution(&mut sol[jj * kk..(jj + 1) * kk]);
                            if jj == 0 {
                                proj = Some(p);
                            }
                        }
                        None => {
                            *failures += 1;
                            ill = true;
                            out.fill(f64::NAN);
                            break;
                        }
                    }
                }
            }
        }
        if !ill {
            for jj in 0..mr {
                for (i2, &i) in cols.iter().enumerate() {
                    out[jj * kc + i] = sol[jj * kk + i2] / scale[i];
                }
            }
        }
        kept_s.clear();
        kept_s.extend(cols.iter().map(|&i| scale[i]));
        mean.clear();
        mean.resize(kk, 0.0);
        pos.clear();
        pos.extend(cols.iter().copied());

        Some(Solved {
            sol: std::mem::take(out),
            factor,
            proj,
            a: std::mem::take(a),
            keep: std::mem::take(pos),
            s: std::mem::take(kept_s),
            mean: std::mem::take(mean),
            centred: false,
            shift,
            shift_diag: Vec::new(),
            raise,
            scale: wj,
            ill,
            intercept_weight: None,
            edf0: Some(0.0),
            lam_intercept: None,
            flat: Vec::new(),
        })
    }

    /// The bounded fits of one group of targets that share a prior system
    /// (`sub_jj`, positions in `readers`; `w` their weight before the
    /// read's decay), over the unbounded ones just recorded for them. The
    /// bounded fit is the unbounded one's projection onto the bounds in that
    /// system's norm, `min (β − β̂)' A (β − β̂)` over a convex set: no
    /// farther than `β̂` from any point within the bounds, and `β̂` itself
    /// where they are slack. So the readiness `β̂`'s solve recorded, its
    /// error inflation above all, is exact there and errs large elsewhere,
    /// and stays as it is.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn solve_bounded_group(
        &self,
        cov: &EwCov,
        cross: &Cross,
        sub_jj: &[usize],
        readers: &[usize],
        r: &[Vec<f64>],
        priors: &[Vec<f64>],
        w: f64,
        read_lam: f64,
        ci: usize,
        nc: usize,
        ridge: f64,
        con: &Constraint,
        centred: bool,
        failures: &mut u64,
        parts: &mut Parts,
        qp: &mut QpWork,
        beta: &mut [Vec<f64>],
    ) {
        for &jj in sub_jj {
            let j = readers[jj];
            let slot = j * nc + ci;
            self.solve_bounded_with_prior(
                cov,
                cross,
                j,
                scale_w(w, read_lam),
                w > 0.0,
                read_lam,
                if centred { &[] } else { &r[jj] },
                &priors[j],
                slot,
                ridge,
                con,
                centred,
                failures,
                parts,
                qp,
                &mut beta[slot],
            );
        }
    }

    /// Bounded / fixed-sum QP solve with dynamic prior for a single target `j`
    /// that has a valid finite `bp`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn solve_bounded_with_prior(
        &self,
        cov: &EwCov,
        cross: &Cross,
        j: usize,
        wj: f64,
        has_data: bool,
        read_lam: f64,
        r_raw_j: &[f64],
        bp: &[f64],
        slot: usize,
        ridge: f64,
        con: &Constraint,
        centred: bool,
        failures: &mut u64,
        parts: &mut Parts,
        qp: &mut QpWork,
        beta_slot: &mut [f64],
    ) {
        let tau = self.prior_tau(j).expect("prior_weight active");
        let inc_int = self.cfg.prior_include_intercept;
        let kf = self.cfg.n_features;
        let kc = self.cfg.k_total();
        let off = usize::from(self.cfg.fit_intercept);
        let prev: Option<&[f64]> = self
            .beta
            .as_deref()
            .and_then(|pb| pb.get(slot))
            .map(Vec::as_slice);

        // Zero child weight under mean-scale ridge -> Euclidean projection of bp.
        if !self.cfg.ridge_scale && !has_data {
            if !self.cold_start_beta(bp, beta_slot) {
                beta_slot.fill(f64::NAN);
            }
            return;
        }

        let mut proj_scratch = ProjScratch::default();
        let c0 = self.cfg.coef_prior.as_ref().map(|c0| c0[j].as_slice());
        let mut gram = Gram::new(self.win.is_none());
        let pull = |(ridge, prior): (f64, f64)| ridge + prior;

        if centred {
            let pairwise = self.cfg.target_gaps == TargetGaps::Pairwise;
            let mut mj = Vec::with_capacity(kf);
            for i in 0..kf {
                mj.push(if pairwise {
                    cross.mj[j][i + 1]
                } else {
                    cov.mean(i + 1)
                });
            }
            let d0 = wj + tau;
            let alpha = if inc_int { (wj * tau) / d0 } else { 0.0 };
            let shift = wj * ridge + tau;

            if !self.cfg.standardize {
                let rel = self.ridge_relative;
                parts.a.clear();
                parts.a.resize(kf * kf, 0.0);
                for i in 0..kf {
                    for l in 0..=i {
                        let mut v = wj * cov.cov(i + 1, l + 1);
                        if inc_int {
                            v += alpha * mj[i] * mj[l];
                        }
                        parts.a[i * kf + l] = v;
                    }
                    let s_i = if rel {
                        wj * ridge * cov.cov(i + 1, i + 1).max(0.0) + tau
                    } else {
                        shift
                    };
                    parts.a[i * kf + i] += s_i;
                }
                let mut rhs = vec![0.0; kf];
                for i in 0..kf {
                    let mut v = wj * cross.c[j][i + 1] + tau * bp[i + 1];
                    if inc_int {
                        v += alpha * (cross.my[j] - bp[0]) * mj[i];
                    }
                    if let Some(c0) = &self.cfg.coef_prior {
                        let r_i = if rel {
                            ridge * cov.cov(i + 1, i + 1).max(0.0)
                        } else {
                            ridge
                        };
                        v += wj * r_i * c0[j][i + 1];
                    }
                    rhs[i] = v;
                }
                let weights = |i| {
                    let rel_i = if rel { cov.cov(i, i).max(0.0) } else { 1.0 };
                    (wj * ridge * rel_i, tau)
                };
                let centre = penalty_centre(bp, c0, off..kc, weights);
                let mut init = start(
                    prev,
                    off,
                    centre,
                    &parts.a,
                    |i| pull(weights(i + off)),
                    &mut gram,
                    qp,
                );
                con.project(&mut init, None, &mut proj_scratch);
                let eq_a = vec![1.0; kf];
                let eq = con.sum.map(|s| (eq_a.as_slice(), s));
                let out = solve_qp(
                    &parts.a,
                    &rhs,
                    kf,
                    &con.lo,
                    &con.hi,
                    eq,
                    &init,
                    qp,
                    &mut beta_slot[1..=kf],
                );
                finish_centred_qp(
                    out.status,
                    prev,
                    beta_slot,
                    &mj,
                    cross.my[j],
                    wj,
                    tau,
                    bp[0],
                    inc_int,
                    failures,
                );
            } else {
                // Standardized centered QP: transform slopes via `tilde_i = d_i * beta_i`,
                // where `d_i = s_i` for usable-variance features and `d_i = 1.0` for
                // zero-variance features (prior-only term `tau * beta_i = tau * bp_i`).
                let mut d = vec![1.0; kf];
                let mut usable = vec![false; kf];
                for i in 0..kf {
                    let v = cov.cov(i + 1, i + 1);
                    if crate::variance_is_usable(v, cov.raw(i + 1, i + 1)) {
                        d[i] = v.max(0.0).sqrt();
                        usable[i] = true;
                    }
                }
                parts.a.clear();
                parts.a.resize(kf * kf, 0.0);
                let mut rhs = vec![0.0; kf];
                for i in 0..kf {
                    if usable[i] {
                        for l in 0..=i {
                            if usable[l] {
                                parts.a[i * kf + l] = wj * cov.cov(i + 1, l + 1) / (d[i] * d[l]);
                            }
                        }
                        parts.a[i * kf + i] += shift;
                        let mut v = wj * cross.c[j][i + 1] / d[i] + tau * bp[i + 1] * d[i];
                        if let Some(c0) = &self.cfg.coef_prior {
                            v += wj * ridge * c0[j][i + 1] * d[i];
                        }
                        rhs[i] = v;
                    } else {
                        parts.a[i * kf + i] = tau;
                        rhs[i] = tau * bp[i + 1];
                    }
                }
                let lo: Vec<f64> = con.lo.iter().zip(&d).map(|(&l, &di)| l * di).collect();
                let hi: Vec<f64> = con.hi.iter().zip(&d).map(|(&h, &di)| h * di).collect();
                let eq_a: Vec<f64> = d.iter().map(|&di| 1.0 / di).collect();
                let eq = con.sum.map(|s| (eq_a.as_slice(), s));
                let weights = |i| (if usable[i - off] { wj * ridge } else { 0.0 }, tau);
                let centre = penalty_centre(bp, c0, off..kc, weights);
                let mut init = start(
                    prev,
                    off,
                    centre,
                    &parts.a,
                    |i| pull(weights(i + off)),
                    &mut gram,
                    qp,
                );
                con.project(&mut init, None, &mut proj_scratch);
                for (v, &di) in init.iter_mut().zip(&d) {
                    *v *= di;
                }
                let mut sol_s = vec![0.0; kf];
                let out = solve_qp(&parts.a, &rhs, kf, &lo, &hi, eq, &init, qp, &mut sol_s);
                match out.status {
                    QpStatus::Converged | QpStatus::MaxIter => {
                        if out.status == QpStatus::MaxIter {
                            *failures += 1;
                        }
                        let mut dot_mb = 0.0;
                        let mut dot_mbp = 0.0;
                        for i in 0..kf {
                            let b_i = sol_s[i] / d[i];
                            beta_slot[i + 1] = b_i;
                            dot_mb += mj[i] * b_i;
                            dot_mbp += mj[i] * bp[i + 1];
                        }
                        beta_slot[0] = if inc_int {
                            let b0_tilde = (wj * cross.my[j] + tau * (bp[0] + dot_mbp)) / d0;
                            b0_tilde - dot_mb
                        } else {
                            cross.my[j] - dot_mb
                        };
                    }
                    QpStatus::Failed => {
                        *failures += 1;
                        fallback(prev, beta_slot);
                    }
                }
            }
            return;
        }

        if !self.cfg.ridge_scale {
            // Through the origin, unstandardized or standardized.
            let shift = wj * ridge + tau;
            if !self.cfg.standardize {
                let rel = self.ridge_relative;
                parts.a.clear();
                parts.a.resize(kf * kf, 0.0);
                for i in 0..kf {
                    for l in 0..=i {
                        parts.a[i * kf + l] = wj * cov.raw(i, l);
                    }
                    let s_i = if rel {
                        wj * ridge * cov.raw(i, i).max(0.0) + tau
                    } else {
                        shift
                    };
                    parts.a[i * kf + i] += s_i;
                }
                let mut rhs = vec![0.0; kf];
                for i in 0..kf {
                    let mut v = wj * r_raw_j[i] + tau * bp[i];
                    if let Some(c0) = &self.cfg.coef_prior {
                        let r_i = if rel {
                            ridge * cov.raw(i, i).max(0.0)
                        } else {
                            ridge
                        };
                        v += wj * r_i * c0[j][i];
                    }
                    rhs[i] = v;
                }
                let weights = |i| {
                    let rel_i = if rel { cov.raw(i, i).max(0.0) } else { 1.0 };
                    (wj * ridge * rel_i, tau)
                };
                let centre = penalty_centre(bp, c0, 0..kf, weights);
                let mut init = start(
                    prev,
                    0,
                    centre,
                    &parts.a,
                    |i| pull(weights(i)),
                    &mut gram,
                    qp,
                );
                con.project(&mut init, None, &mut proj_scratch);
                let eq_a = vec![1.0; kf];
                let eq = con.sum.map(|s| (eq_a.as_slice(), s));
                let out = solve_qp(
                    &parts.a, &rhs, kf, &con.lo, &con.hi, eq, &init, qp, beta_slot,
                );
                finish_origin_qp(out.status, prev, beta_slot, failures);
            } else {
                let mut d = vec![1.0; kf];
                let mut usable = vec![false; kf];
                for i in 0..kf {
                    let s = cov.raw(i, i).max(0.0).sqrt();
                    if s > 0.0 {
                        d[i] = s;
                        usable[i] = true;
                    }
                }
                parts.a.clear();
                parts.a.resize(kf * kf, 0.0);
                let mut rhs = vec![0.0; kf];
                for i in 0..kf {
                    if usable[i] {
                        for l in 0..=i {
                            if usable[l] {
                                parts.a[i * kf + l] = wj * cov.raw(i, l) / (d[i] * d[l]);
                            }
                        }
                        parts.a[i * kf + i] += shift;
                        let mut v = wj * r_raw_j[i] / d[i] + tau * bp[i] * d[i];
                        if let Some(c0) = &self.cfg.coef_prior {
                            v += wj * ridge * c0[j][i] * d[i];
                        }
                        rhs[i] = v;
                    } else {
                        parts.a[i * kf + i] = tau;
                        rhs[i] = tau * bp[i];
                    }
                }
                let lo: Vec<f64> = con.lo.iter().zip(&d).map(|(&l, &di)| l * di).collect();
                let hi: Vec<f64> = con.hi.iter().zip(&d).map(|(&h, &di)| h * di).collect();
                let eq_a: Vec<f64> = d.iter().map(|&di| 1.0 / di).collect();
                let eq = con.sum.map(|s| (eq_a.as_slice(), s));
                let weights = |i| (if usable[i] { wj * ridge } else { 0.0 }, tau);
                let centre = penalty_centre(bp, c0, 0..kf, weights);
                let mut init = start(
                    prev,
                    0,
                    centre,
                    &parts.a,
                    |i| pull(weights(i)),
                    &mut gram,
                    qp,
                );
                con.project(&mut init, None, &mut proj_scratch);
                for (v, &di) in init.iter_mut().zip(&d) {
                    *v *= di;
                }
                let mut sol_s = vec![0.0; kf];
                let out = solve_qp(&parts.a, &rhs, kf, &lo, &hi, eq, &init, qp, &mut sol_s);
                match out.status {
                    QpStatus::Converged | QpStatus::MaxIter => {
                        if out.status == QpStatus::MaxIter {
                            *failures += 1;
                        }
                        for i in 0..kf {
                            beta_slot[i] = sol_s[i] / d[i];
                        }
                    }
                    QpStatus::Failed => {
                        *failures += 1;
                        fallback(prev, beta_slot);
                    }
                }
            }
            return;
        }

        // `ridge_scale = true`: full `kc x kc` QP with dynamic prior.
        let ps = scale_w(cov.prior_scale(), read_lam) * self.sum_unit(j);
        let pool_slot = |i: usize| !self.cfg.fit_intercept || inc_int || i > 0;
        parts.a.clear();
        parts.a.resize(kc * kc, 0.0);
        for i in 0..kc {
            for l in 0..=i {
                parts.a[i * kc + l] = wj * cov.raw(i, l);
            }
            parts.a[i * kc + i] += ps * ridge + if pool_slot(i) { tau } else { 0.0 };
        }
        let mut lo = Vec::with_capacity(kc);
        let mut hi = Vec::with_capacity(kc);
        let mut eq_a = Vec::new();
        if self.cfg.fit_intercept {
            lo.push(f64::NEG_INFINITY);
            hi.push(f64::INFINITY);
        }
        lo.extend_from_slice(&con.lo);
        hi.extend_from_slice(&con.hi);
        if con.sum.is_some() {
            if self.cfg.fit_intercept {
                eq_a.push(0.0);
            }
            eq_a.resize(kc, 1.0);
        }
        let eq = con.sum.map(|s| (eq_a.as_slice(), s));
        let mut rhs = vec![0.0; kc];
        for i in 0..kc {
            let mut v = wj * r_raw_j[i];
            if let Some(c0) = &self.cfg.coef_prior {
                v += ps * ridge * c0[j][i];
            }
            if pool_slot(i) {
                v += tau * bp[i];
            }
            rhs[i] = v;
        }
        let weights = |i| (ps * ridge, if pool_slot(i) { tau } else { 0.0 });
        let centre = penalty_centre(bp, c0, 0..kc, weights);
        let mut init = start(
            prev,
            0,
            centre,
            &parts.a,
            |i| pull(weights(i)),
            &mut gram,
            qp,
        );
        con.project(&mut init[off..], None, &mut proj_scratch);
        let out = solve_qp(&parts.a, &rhs, kc, &lo, &hi, eq, &init, qp, beta_slot);
        finish_origin_qp(out.status, prev, beta_slot, failures);
    }
}

/// Euclidean projection of `slopes` (length `kf`) onto linear equality
/// constraints `R beta_s = r`.
fn project_slopes_linear(lc: &LinearConstraints, kf: usize, slopes: &mut [f64]) -> bool {
    let mut ident = vec![0.0; kf * kf];
    for i in 0..kf {
        ident[i * kf + i] = 1.0;
    }
    let Some(factor) = SpdFactor::of(&ident, kf) else {
        return false;
    };
    let q = lc.n_constraints();
    let mut c_mat = vec![0.0; q * kf];
    for (row_i, row) in lc.matrix.iter().enumerate() {
        c_mat[row_i * kf..(row_i + 1) * kf].copy_from_slice(row);
    }
    let Some(proj) = ConstraintProj::from_spd_factor(&factor, c_mat, lc.rhs.clone(), kf, q) else {
        return false;
    };
    proj.project_solution(slopes);
    slopes.iter().all(|v| v.is_finite())
}

/// The point the penalties of coefficients `slots` pull to, `weights(i)`
/// the ridge's toward `c0` (0 where there is none) and the prior's toward
/// `bp`: `(r c0 + t bp) / (r + t)`, and 0 where neither pulls.
fn penalty_centre(
    bp: &[f64],
    c0: Option<&[f64]>,
    slots: std::ops::Range<usize>,
    weights: impl Fn(usize) -> (f64, f64),
) -> Vec<f64> {
    slots
        .map(|i| {
            let (r, t) = weights(i);
            let to = r * c0.map_or(0.0, |c0| c0[i]) + t * bp[i];
            if r + t > 0.0 { to / (r + t) } else { 0.0 }
        })
        .collect()
}

/// Where the solve of the Hessian `a`, `shift(i)` of whose diagonal is the
/// penalties', starts: the fit before it, from its
/// coefficient `off` on, where the answer forgets it, and `centre` where it
/// would not, or where there is none ([`crate::qp`], "Where a solve
/// starts").
fn start(
    prev: Option<&[f64]>,
    off: usize,
    centre: Vec<f64>,
    a: &[f64],
    shift: impl Fn(usize) -> f64,
    gram: &mut Gram,
    qp: &mut QpWork,
) -> Vec<f64> {
    match prev.and_then(|p| p.get(off..off + centre.len())) {
        Some(p)
            if p.iter().all(|v| v.is_finite())
                && gram.shifted_forgets_its_start(a, centre.len(), qp, shift) =>
        {
            p.to_vec()
        }
        _ => centre,
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_centred_qp(
    status: QpStatus,
    prev: Option<&[f64]>,
    beta_slot: &mut [f64],
    mj: &[f64],
    my: f64,
    wj: f64,
    tau: f64,
    bp0: f64,
    inc_int: bool,
    failures: &mut u64,
) {
    match status {
        QpStatus::Converged | QpStatus::MaxIter => {
            if status == QpStatus::MaxIter {
                *failures += 1;
            }
            let dot_mb: f64 = mj
                .iter()
                .zip(beta_slot[1..].iter())
                .map(|(m, b)| m * b)
                .sum();
            beta_slot[0] = if inc_int {
                (wj * (my - dot_mb) + tau * bp0) / (wj + tau)
            } else {
                my - dot_mb
            };
        }
        QpStatus::Failed => {
            *failures += 1;
            fallback(prev, beta_slot);
        }
    }
}

fn finish_origin_qp(
    status: QpStatus,
    prev: Option<&[f64]>,
    beta_slot: &mut [f64],
    failures: &mut u64,
) {
    match status {
        QpStatus::Converged => {}
        QpStatus::MaxIter => *failures += 1,
        QpStatus::Failed => {
            *failures += 1;
            fallback(prev, beta_slot);
        }
    }
}

fn fallback(prev: Option<&[f64]>, dst: &mut [f64]) {
    if let Some(p) = prev {
        dst.copy_from_slice(p);
    } else {
        dst.fill(f64::NAN);
    }
}

/// One slot's row read against the decayed sum-scale system under a prior,
/// in the caller's coefficient layout: the row's leverage, and with the
/// vectors `G⁻¹ x` and `diag(G⁻¹)`.
pub(super) struct PriorRead {
    pub(super) h: f64,
    pub(super) vecs: Option<(Vec<f64>, Vec<f64>)>,
}

impl EwRidge {
    /// The prior's weight, at its size now ([`EwRidge::prior_tau`]), where
    /// target `j`'s fit was solved with one: the solve reads the persisted
    /// prior ([`EwRidge::set_dynamic_prior_flat`] commits the row's before
    /// its solve), and a target with no finite prior is solved plainly.
    pub(super) fn solved_prior_weight(&self, j: usize) -> Option<f64> {
        let tau = self.prior_tau(j)?;
        let priors = self.dynamic_prior.as_deref().map(|f| f.0.as_slice());
        valid_prior_of(priors, j, self.cfg.k_total()).map(|_| tau)
    }

    /// The row read against the system the next fit is solved from: the
    /// data decayed to `w_dec = λ W`, the prior's `τ` not. A kept system is
    /// `A = W_s·(data) + τ_s P (+ α_s m mᵀ)` on the sum scale, `W_s` the
    /// solve's weight (`sys.scale`), `τ_s` the prior's as the solve sized it
    /// (`sys.prior_tau`; `prior_weight` times the rows' mean weight then,
    /// where `τ` is times their mean weight now) and `P` the identity over
    /// the pooled columns, so with `r = w_dec / W_s`
    ///
    /// ```text
    /// G = r A + (τ − r τ_s) P + (α_d − r α_s) m mᵀ
    /// ```
    ///
    /// where the last term, `α = W τ / (W + τ)` at either size, is the
    /// intercept's Schur complement under a pooled intercept on raw
    /// features (the module docs), whose centre `W/(W + τ) m` and intercept
    /// term `1/(W + τ)` move with the weight too. Without a prior this is
    /// `λ A`, the plain path's. `O(k³)`: the system is factorized afresh.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prior_gram_read(
        &self,
        sys: &super::System,
        x: &[f64],
        own: Option<&Vec<f64>>,
        w_dec: f64,
        tau: f64,
        need_vec: bool,
    ) -> Option<PriorRead> {
        let w_s = sys.scale;
        if !(w_s > 0.0 && w_s.is_finite() && w_dec > 0.0 && w_dec.is_finite()) {
            return None;
        }
        let kk = sys.z.len();
        let k = self.cfg.k_total();
        let r = w_dec / w_s;
        // The pooled intercept's centre and Schur term on raw features.
        let shifted = sys.centred && sys.intercept_weight.is_some() && !self.cfg.standardize;
        let raw_mean: Vec<f64> = if shifted {
            let iw = sys.intercept_weight.unwrap_or(1.0);
            if iw.is_nan() || iw <= 0.0 {
                return None;
            }
            sys.mean.iter().map(|&m| m / iw).collect()
        } else {
            Vec::new()
        };
        let share_d = w_dec / (w_dec + tau);
        let int_d = if !sys.centred {
            0.0
        } else if sys.intercept_weight.is_some() {
            1.0 / (w_dec + tau)
        } else {
            1.0 / w_dec
        };
        let unpooled_intercept =
            self.cfg.ridge_scale && self.cfg.fit_intercept && !self.cfg.prior_include_intercept;
        let tau_s = sys.prior_tau.or(self.cfg.prior_weight).unwrap_or(tau);
        // One size, one product: the form at weights of 0 and 1, to the bit.
        let prior_left = if tau_s == tau {
            (1.0 - r) * tau
        } else {
            tau - r * tau_s
        };
        let mut g = sys.a.to_full();
        for v in &mut g {
            *v *= r;
        }
        for (i, &zi) in sys.z.iter().enumerate() {
            if !(unpooled_intercept && zi == 0) {
                g[i * kk + i] += prior_left;
            }
        }
        if shifted {
            let alpha_s = w_s * tau_s / (w_s + tau_s);
            let alpha_d = w_dec * tau / (w_dec + tau);
            let c = alpha_d - r * alpha_s;
            for i in 0..kk {
                for l in 0..kk {
                    g[i * kk + l] += c * raw_mean[i] * raw_mean[l];
                }
            }
        }
        // The row's coordinates and the intercept's centre in the system's.
        let mut v = Vec::new();
        let mut u = Vec::new();
        if shifted {
            v.extend(
                sys.z
                    .iter()
                    .zip(&raw_mean)
                    .map(|(&zi, &m)| self.z_at(x, zi) - share_d * m),
            );
            u.extend(raw_mean.iter().map(|&m| share_d * m));
        } else {
            self.row_coords(sys, x, own, &mut v);
            if sys.centred {
                u = self.centre_coords(sys, own);
            }
        }
        let (factor, proj) = if kk == 0 {
            (None, None)
        } else {
            let f = SpdFactor::of(&g, kk)?;
            let proj = match &self.cfg.constraints {
                Some(lc) => {
                    let off = usize::from(self.cfg.fit_intercept);
                    let c_mat = crate::lincon::system_constraint_matrix(lc, &sys.z, &sys.s, off)?;
                    Some(ConstraintProj::from_spd_factor(
                        &f,
                        c_mat,
                        lc.rhs.clone(),
                        kk,
                        lc.n_constraints(),
                    )?)
                }
                None => None,
            };
            (Some(f), proj)
        };
        let solve = |f: &SpdFactor, b: &[f64]| match &proj {
            Some(p) => p.projected_solve_spd(f, b),
            None => f.solve(b, kk, 1),
        };
        let qv = factor.as_ref().map(|f| solve(f, &v));
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(p, q)| p * q).sum::<f64>();
        let h = qv.as_ref().map_or(0.0, |qv| dot(&v, qv)) + int_d;
        if !need_vec {
            return Some(PriorRead { h, vecs: None });
        }
        let mut gx = vec![f64::NAN; k];
        let mut dg = vec![f64::NAN; k];
        if let (Some(f), Some(qv)) = (&factor, &qv) {
            let inv = match &proj {
                Some(p) => p.projected_inverse_diagonal_spd_fixed(f),
                None => f.inverse_diagonal(kk),
            };
            for (i, &zi) in sys.z.iter().enumerate() {
                gx[zi] = qv[i] / sys.s[i];
                dg[zi] = inv[i] / (sys.s[i] * sys.s[i]);
            }
        }
        if sys.centred {
            let qu = factor.as_ref().map(|f| solve(f, &u));
            gx[0] = int_d - qv.as_ref().map_or(0.0, |qv| dot(&u, qv));
            dg[0] = int_d + qu.as_ref().map_or(0.0, |qu| dot(&u, qu));
        }
        Some(PriorRead {
            h,
            vecs: Some((gx, dg)),
        })
    }

    /// The row read against the prior alone, at a target weight of 0: `G =
    /// τ P` in the prior's coordinates, the row `[1, x]` on raw features
    /// and its level alone standardized, where the target has no scale yet
    /// -- the row's error inflation's `sqrt(1 + z'z/τ)` at the same row.
    /// Under `constraints` the form is the projected one, as the cold
    /// start's coefficients are projected.
    pub(super) fn prior_cold_read(&self, x: &[f64], tau: f64, need_vec: bool) -> Option<PriorRead> {
        if !x.iter().all(|v| v.is_finite()) {
            return None;
        }
        let k = self.cfg.k_total();
        let off = usize::from(self.cfg.fit_intercept);
        if self.cfg.standardize {
            // The level alone: the slopes' prior is on a scale the target
            // has not shown.
            let h = if off == 1 { 1.0 / tau } else { 0.0 };
            let vecs = need_vec.then(|| {
                let mut gx = vec![f64::NAN; k];
                let mut dg = vec![f64::NAN; k];
                if off == 1 {
                    gx[0] = 1.0 / tau;
                    dg[0] = 1.0 / tau;
                }
                (gx, dg)
            });
            return Some(PriorRead { h, vecs });
        }
        let mut z = Vec::with_capacity(k);
        if off == 1 {
            z.push(1.0);
        }
        z.extend_from_slice(x);
        let Some(lc) = &self.cfg.constraints else {
            // As the row's error inflation forms it, to the bit.
            let h = (1.0 + x.iter().map(|v| v * v).sum::<f64>()) / tau;
            let h = if off == 1 {
                h
            } else {
                x.iter().map(|v| v * v).sum::<f64>() / tau
            };
            let vecs = need_vec.then(|| (z.iter().map(|v| v / tau).collect(), vec![1.0 / tau; k]));
            return Some(PriorRead { h, vecs });
        };
        let mut g = vec![0.0; k * k];
        for i in 0..k {
            g[i * k + i] = tau;
        }
        let f = SpdFactor::of(&g, k)?;
        let cols: Vec<usize> = (0..k).collect();
        let c_mat = crate::lincon::system_constraint_matrix(lc, &cols, &vec![1.0; k], off)?;
        let p = ConstraintProj::from_spd_factor(&f, c_mat, lc.rhs.clone(), k, lc.n_constraints())?;
        let qv = p.projected_solve_spd(&f, &z);
        let h = z.iter().zip(&qv).map(|(a, b)| a * b).sum::<f64>();
        let vecs = need_vec.then(|| (qv, p.projected_inverse_diagonal_spd_fixed(&f)));
        Some(PriorRead { h, vecs })
    }
}

#[cfg(test)]
mod sweep_af_finish_tests;

#[cfg(test)]
mod centre_tests;
