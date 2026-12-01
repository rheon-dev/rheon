//! `kalman`'s coefficient prior (`coef_prior`) and out-of-sample Gaussian
//! innovation diagnostics (`emit_loglik`, `emit_mahal`).
//!
//! Kept in a submodule because `kalman.rs` stands near the repository's
//! source-size cap (`tests/test_repo_hygiene.py`). Every transcendental in
//! this module (`libm::log`) calls the `libm` crate compiled from source,
//! never the platform's math library, so `loglik` stays bit-identical across
//! macOS, Linux and Windows.

use super::{Kalman, KalmanCfg, a_number_or_none};
use crate::model::{Extra, OnlineModel, Step};

/// `ln(2 * pi)` in IEEE-754 `f64` (`0x3ffd_67f1_c864_beb4`).
const LN_2_PI: f64 = 1.837_877_066_409_345_3;

impl KalmanCfg {
    /// Whether this filter emits at least one per-row innovation diagnostic
    /// (`emit_loglik` or `emit_mahal`).
    #[inline]
    pub fn emits_innovation(&self) -> bool {
        self.emit_loglik || self.emit_mahal
    }

    /// Number of per-row floats written into [`Extra::Kalman`]:
    /// `n_targets * (emit_loglik + emit_mahal)`.
    #[inline]
    pub fn extra_width(&self) -> usize {
        self.n_targets * (usize::from(self.emit_loglik) + usize::from(self.emit_mahal))
    }
}

/// Build the initial coefficient state `beta` (`n_targets x k_total`) for
/// [`Kalman::new`].
///
/// - Unstandardized (`standardize == false`): copies `coef_prior` directly,
///   except that under a diffuse intercept (`noise_units && obs_var.is_none()
///   && fit_intercept && obs.is_gaussian_identity()`) the intercept slot
///   starts at `0.0` so the diffuse first-observation step takes the level
///   with zero cancellation; without `coef_prior`, inverse/power links start
///   their intercept at `1.0` so `eta > 0`.
/// - Standardized (`standardize == true`): slopes wait until their feature's
///   scale is usable (seeded by [`Kalman::seed_standardized_slot_prior`]), so
///   raw feature levels never corrupt the anchor; a non-diffuse intercept
///   starts at `coef_prior[j][0]` (or `1.0` for inverse/power links without a
///   prior).
pub(super) fn initial_beta(cfg: &KalmanCfg) -> Vec<Vec<f64>> {
    let k = cfg.k_total();
    let m = cfg.n_targets;
    let diffuse = cfg.obs.is_gaussian_identity()
        && cfg.noise_units
        && cfg.obs_var.is_none()
        && cfg.fit_intercept;
    if let Some(prior) = &cfg.coef_prior {
        if !cfg.standardize {
            let mut beta = prior.clone();
            if diffuse {
                for b in &mut beta {
                    b[0] = 0.0;
                }
            }
            return beta;
        }
        let mut beta = vec![vec![0.0; k]; m];
        if cfg.fit_intercept && !diffuse {
            for (b, p) in beta.iter_mut().zip(prior) {
                b[0] = p[0];
            }
        }
        return beta;
    }
    let mut beta = vec![vec![0.0; k]; m];
    if !cfg.obs.link.defined_at_zero() && cfg.fit_intercept {
        for b in &mut beta {
            b[0] = 1.0;
        }
    }
    beta
}

/// Gaussian innovation log-likelihood and Mahalanobis distance for scalar
/// innovation `nu = y - z' b⁻` and innovation variance `s_abs = z' P⁻ z + R/w`
/// (in target `y`'s squared units).
///
/// Returns `(loglik, mahal)`, each `NaN` if `s_abs` is not positive/finite or
/// the result overflows.
#[inline]
pub(super) fn gaussian_innovation(nu: f64, s_abs: f64) -> (f64, f64) {
    if !(s_abs > 0.0 && s_abs.is_finite() && nu.is_finite()) {
        return (f64::NAN, f64::NAN);
    }
    let sd = s_abs.sqrt();
    let mahal = a_number_or_none(nu.abs() / sd);
    let nu2 = nu * nu;
    let quad = if nu2.is_finite() {
        nu2 / s_abs
    } else {
        let z = nu / sd;
        z * z
    };
    let ll = a_number_or_none(-0.5 * (LN_2_PI + libm::log(s_abs) + quad));
    (ll, mahal)
}

/// Prepare `out.extra` for [`Kalman`]: returns `Some(&mut [f64])` filled with
/// `NaN` when `extra_width > 0` (reusing an existing [`Extra::Kalman`] vector
/// with zero allocation), or sets `out.extra = None` and returns `None`.
#[inline]
pub(super) fn init_extra(extra: &mut Option<Extra>, width: usize) -> Option<&mut [f64]> {
    if width == 0 {
        *extra = None;
        return None;
    }
    if let Some(Extra::Kalman { values }) = extra {
        values.clear();
        values.resize(width, f64::NAN);
    } else {
        *extra = Some(Extra::Kalman {
            values: vec![f64::NAN; width],
        });
    }
    match extra {
        Some(Extra::Kalman { values }) => Some(values.as_mut_slice()),
        _ => None,
    }
}

impl Kalman {
    /// Seed slope slot `i` (`i >= off`) from `cfg.coef_prior` when it is
    /// first sized under `standardize = true`. Returns `true` if `beta` was
    /// updated.
    ///
    /// In anchor coordinates `c_i = b_i / s^a_i`, so `b_i = prior_i * s^a_i`
    /// places the slope at `prior_i` in the caller's original units. Where
    /// another target had already anchored slot `i` (`map_c[i] != 0`) and the
    /// intercept is not diffuse, shifting `b_0 -= map_c[i] * b_i` keeps the
    /// centered intercept anchored at the current feature mean.
    pub(super) fn seed_standardized_slot_prior(
        &mut self,
        pi: usize,
        i: usize,
        off: usize,
        open: bool,
    ) -> bool {
        let Some(prior) = &self.cfg.coef_prior else {
            return false;
        };
        if i < off {
            return false;
        }
        let scale = self.anchor_scale[i];
        let map_c = self.map_c[i];
        let targets = if self.cfg.share_p {
            0..self.cfg.n_targets
        } else {
            pi..pi + 1
        };
        let mut seeded = false;
        for j in targets {
            let b_i = prior[j][i] * scale;
            if b_i.is_finite() {
                self.beta[j][i] = b_i;
                seeded = true;
                if off == 1 && !open && map_c != 0.0 {
                    let shift = map_c * b_i;
                    if shift.is_finite() {
                        self.beta[j][0] -= shift;
                    }
                }
            }
        }
        seeded
    }

    /// Recompute `self.zb[j] = self.zs . self.beta[j]` for targets belonging
    /// to covariance `pi` after `seed_standardized_slot_prior` initializes
    /// newly-usable slope slots. `out.pred` already holds the pre-sizing
    /// prediction, so out-of-sample `predict` parity is preserved while the
    /// measurement update uses the prior-seeded mean.
    pub(super) fn refresh_zb_for_cov(&mut self, pi: usize) {
        let targets = if self.cfg.share_p {
            0..self.cfg.n_targets
        } else {
            pi..pi + 1
        };
        for j in targets {
            self.zb[j] = self.zs.iter().zip(&self.beta[j]).map(|(z, b)| z * b).sum();
        }
    }

    /// Target `j`'s absolute innovation variance `S_abs` (in target `y`'s
    /// squared units) from pre-row noise only — never from the row's own
    /// squared innovation `e^2` (CLAUDE.md hard rule 2). Returns `NaN` before
    /// target `j` has a positive finite noise variance.
    #[inline]
    pub(super) fn innovation_s_abs(
        &self,
        j: usize,
        zpz: f64,
        s_inn: f64,
        weight: f64,
        shared_s2: f64,
    ) -> f64 {
        if self.cfg.obs_var.is_some() {
            return s_inn;
        }
        let own = self.sig2[j];
        if !(own > 0.0 && own.is_finite()) {
            return f64::NAN;
        }
        if self.units() {
            own * s_inn
        } else if self.cfg.share_p {
            if shared_s2 > 0.0 && shared_s2.is_finite() {
                own * (zpz / shared_s2 + 1.0 / weight)
            } else {
                f64::NAN
            }
        } else {
            s_inn
        }
    }

    /// Record target `j`'s out-of-sample `loglik` and/or `mahal` into
    /// `extra_vals` (block layout: `loglik[0..m]`, then `mahal[0..m]`).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn record_innovation(
        &self,
        j: usize,
        zpz: f64,
        s_inn: f64,
        nu: f64,
        weight: f64,
        shared_s2: f64,
        extra_vals: &mut [f64],
    ) {
        let s_abs = self.innovation_s_abs(j, zpz, s_inn, weight, shared_s2);
        let (ll, mh) = gaussian_innovation(nu, s_abs);
        let m = self.cfg.n_targets;
        let mut off = 0;
        if self.cfg.emit_loglik {
            extra_vals[off + j] = ll;
            off += m;
        }
        if self.cfg.emit_mahal {
            extra_vals[off + j] = mh;
        }
    }

    /// Out-of-sample read at an explicit observation weight `weight`, filling
    /// `out` with `pred`, `n_eff`, and (when `emit_loglik || emit_mahal`)
    /// [`Extra::Kalman`] bit-identical to [`OnlineModel::step_into`], without
    /// mutating `self`.
    ///
    /// A zero-weight row (`weight <= 0.0`) or a row with missing targets
    /// produces `NaN` in `Extra::Kalman` while still scoring `pred`.
    pub fn predict_with_weight(
        &self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
    ) -> Step {
        let mut out = Step::default();
        self.predict_with_weight_into(x, y, d_clock, weight, &mut out);
        out
    }

    /// Buffer-reusing form of [`Self::predict_with_weight`].
    ///
    /// The diagnostics are the step's own, read off a copy of the state that
    /// the row then moves: one recursion, so they equal `step`'s to the bit
    /// by construction (review 584, M1-9). The copy costs what the state's
    /// `b` and `P` cost to copy, `O(k²)` a covariance, and is made only on a
    /// row scored with `emit_loglik` or `emit_mahal` set; the smoother, which
    /// the diagnostics never read, is left out of it.
    pub fn predict_with_weight_into(
        &self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        *out = OnlineModel::predict(self, x, d_clock);
        if !self.cfg.emits_innovation() || !crate::model::all_usable(x) {
            return;
        }
        if !(crate::model::usable(weight) && weight > 0.0) {
            return;
        }
        let any_y = (0..self.cfg.n_targets).any(|j| {
            y.get(j)
                .copied()
                .flatten()
                .is_some_and(crate::model::usable)
        });
        if !any_y {
            return;
        }
        let mut copy = self.scoring_copy();
        let mut stepped = Step::default();
        copy.step_into(x, y, d_clock, weight, &mut stepped);
        if let (Some(Extra::Kalman { values: from }), Some(Extra::Kalman { values: to })) =
            (stepped.extra.as_ref(), out.extra.as_mut())
            && from.len() == to.len()
        {
            to.copy_from_slice(from);
        }
    }

    /// The state a row's step reads, without the smoother or any scratch:
    /// what a load gives, which steps as the model does (chunk invariance).
    fn scoring_copy(&self) -> Self {
        Self {
            cfg: self.cfg.clone(),
            stats: self.stats.clone(),
            anchor_hi: self.anchor_hi.clone(),
            anchor_lo: self.anchor_lo.clone(),
            anchor_scale: self.anchor_scale.clone(),
            beta: self.beta.clone(),
            p: self.p.clone(),
            elapsed: self.elapsed.clone(),
            moments_gap: self.moments_gap,
            basis: self.basis.clone(),
            sig2: self.sig2.clone(),
            wsig: self.wsig.clone(),
            wj: self.wj.clone(),
            wn: self.wn.clone(),
            zbuf: vec![],
            zs: vec![],
            pz: vec![],
            gain: vec![],
            zb: vec![],
            phi: vec![],
            gbuf: vec![],
            qbuf: vec![],
            sumbuf: vec![],
            noise: vec![],
            live: vec![],
            map_a: vec![],
            map_c: vec![],
            map_fresh: false,
            ubuf: vec![],
            vbuf: vec![],
            gap_factors: super::GapFactors::default(),
            form: self.form,
            fbuf: vec![],
            xbuf: vec![],
            smoother: None,
            nl_work: None,
        }
    }
}

#[cfg(test)]
mod tests {
    /// Every transcendental in `kalman/innovation.rs` calls the `libm` crate,
    /// never the platform's math library, so `loglik` stays bit-identical
    /// across macOS, Linux and Windows.
    #[test]
    fn no_platform_math_library_is_called() {
        let src = include_str!("innovation.rs");
        let code: String = src
            .split("#[cfg(test)]")
            .next()
            .unwrap()
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        let platform = [
            ".ln(", ".ln_1p(", ".log(", ".log2(", ".log10(", ".exp(", ".exp2(", ".exp_m1(",
            ".powf(", ".powi(", ".sin(", ".cos(", ".tan(", ".sinh(", ".cosh(", ".tanh(", ".asin(",
            ".acos(", ".atan(", ".atan2(", ".cbrt(", ".hypot(", "f64::ln", "f64::exp", "f64::pow",
        ];
        for call in platform {
            assert!(
                !code.contains(call),
                "kalman/innovation.rs calls `{call}`: route it through `libm`"
            );
        }
    }
}
