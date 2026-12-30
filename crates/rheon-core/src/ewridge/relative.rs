//! Variance-relative default ridge for [`EwRidge`] (review 2026-12-11,
//! EWR-02; FABLE-A §F2): when `ridge` is left unset and `standardize` is
//! off, each feature `i` takes diagonal penalty `factor * c_ii`, where `c_ii`
//! is its centred variance at the solve (or raw second moment without an
//! intercept). Solving in correlation coordinates `(D⁻¹ C D⁻¹ + factor I)`
//! is algebraically identical, stays well-conditioned across arbitrary
//! mixed feature scales (`1e-5..1e4`), and routes zero-variance columns
//! (`c_ii == 0`) through the dropped-column rule (`coef = 0`, infinite
//! leverage off its constant value under the identification rule).

use super::*;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
struct FillRelativeFullLanes<'a> {
    packed: &'a [f64],
    inv_s: &'a [f64],
    asub: &'a mut [f64],
    kf: usize,
    diag: f64,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl pulp::WithSimd for FillRelativeFullLanes<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        let Self {
            packed,
            inv_s,
            asub,
            kf,
            diag,
        } = self;
        let mut base = 1usize; // row 1 starts at 1*(2)/2 = 1
        for i in 0..kf {
            let row = &packed[base + 1..base + i + 1];
            let dst = &mut asub[i * kf..i * kf + i];
            let inv_si = inv_s[i];
            let v_si = simd.splat_f64s(inv_si);
            let (cv, ct) = S::as_simd_f64s(row);
            let (sv, st) = S::as_simd_f64s(&inv_s[..i]);
            let (dv, dt) = S::as_mut_simd_f64s(dst);
            for ((d, &c), &s) in dv.iter_mut().zip(cv).zip(sv) {
                *d = simd.mul_f64s(simd.mul_f64s(c, v_si), s);
            }
            for ((d, &c), &s) in dt.iter_mut().zip(ct).zip(st) {
                *d = (c * inv_si) * s;
            }
            asub[i * kf + i] = diag;
            base += i + 2;
        }
    }
}

// The full assemblies that took the SIMD lanes, for the tests: the lanes and
// the scalar loop write the same bits, so only a count tells them apart.
#[cfg(test)]
thread_local! {
    static LANE_ASSEMBLIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl EwRidge {
    /// Whether `ridge` is scaled by each feature's diagonal variance `c_ii`
    /// (raw second moment without an intercept).
    #[inline]
    pub fn ridge_relative(&self) -> bool {
        self.ridge_relative
    }

    /// Turn variance-relative ridge scaling on or off: configuration that
    /// travels with the saved state (absent / `false` in states saved before
    /// schema 74, which go on under absolute `ridge` to the bit).
    pub fn set_ridge_relative(&mut self, on: bool) -> Result<(), String> {
        if on {
            self.validate_ridge_relative()?;
        }
        self.ridge_relative = on;
        Ok(())
    }

    /// Check that `ridge_relative` is valid for this model's configuration.
    pub(super) fn validate_ridge_relative(&self) -> Result<(), String> {
        if self.cfg.standardize {
            return Err(
                "ewridge: ridge_relative cannot be combined with standardize=True: under \
                 standardize=True, ridge is already relative to each feature's variance. Set \
                 ridge instead, or set standardize=False."
                    .into(),
            );
        }
        if self.cfg.ridge_scale {
            return Err(
                "ewridge: ridge_relative cannot be combined with ridge_scale=\"sum\": \
                 ridge_scale=\"sum\" applies a sum-scale penalty on unscaled features. Set \
                 ridge instead, or set ridge_scale=\"mean\"."
                    .into(),
            );
        }
        if self.cfg.evidence.is_some() {
            return Err(
                "ewridge: ridge_relative cannot be combined with evidence=True: evidence \
                 chooses the ridge automatically. Leave ridge_factor out, or set evidence=False."
                    .into(),
            );
        }
        if self.cfg.ridge.len() != 1 || !(self.cfg.ridge[0].is_finite() && self.cfg.ridge[0] > 0.0)
        {
            return Err(
                "ewridge: ridge_relative requires a single finite positive ridge_factor. Set \
                 ridge_factor to a finite positive number, or set ridge=0.0 for no shrinkage."
                    .into(),
            );
        }
        Ok(())
    }

    /// Fused diagonal scan for the common relative-ridge full-feature solve:
    /// reads each feature's centred variance once from the packed triangle,
    /// fills `s` (`sqrt(max(v, 0))`), `keep` (`variance_is_usable(v)`), and
    /// `inv_s` (`1 / s[i]` for kept columns).
    pub(super) fn prepare_relative_centred_full(
        cov: &EwCov,
        kf: usize,
        s: &mut Vec<f64>,
        keep: &mut Vec<usize>,
        inv_s: &mut Vec<f64>,
    ) {
        let packed = cov.comoments().packed();
        s.clear();
        s.reserve(kf);
        keep.clear();
        inv_s.clear();
        let mut diag_idx = 2usize; // row 1, col 1: (1 * 2 / 2) + 1 = 2
        for i in 0..kf {
            let v = packed[diag_idx];
            let sd = v.max(0.0).sqrt();
            s.push(sd);
            if v > 0.0 && v.is_finite() {
                keep.push(i);
                inv_s.push(1.0 / sd);
            }
            diag_idx += i + 3; // next row is (i + 2): diag offset advances by (i + 2) + 1
        }
    }

    /// Fast lower-triangle correlation assembly for the common relative-ridge
    /// case (`full_features && kk == kf`): reads sequentially from the packed
    /// co-moments triangle with precomputed `inv_s[i] = 1 / s[i]`, using
    /// unfused SIMD lanes (`(c * inv_si) * inv_sj`) when wide enough.
    pub(super) fn fill_relative_centred_full(
        cov: &EwCov,
        inv_s: &[f64],
        asub: &mut [f64],
        kf: usize,
        ridge: f64,
    ) {
        let packed = cov.comoments().packed();
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if kf >= 8 {
            #[cfg(test)]
            {
                LANE_ASSEMBLIES.with(|n| n.set(n.get() + 1));
            }
            let lanes = FillRelativeFullLanes {
                packed,
                inv_s: &inv_s[..kf],
                asub: &mut asub[..kf * kf],
                kf,
                diag: 1.0 + ridge,
            };
            #[cfg(target_arch = "x86_64")]
            if let Some(simd) = crate::sgd::x86_v3() {
                pulp::Simd::vectorize(simd, lanes);
                return;
            }
            #[cfg(target_arch = "aarch64")]
            if let Some(simd) = crate::shrink::aarch64_neon() {
                pulp::Simd::vectorize(simd, lanes);
                return;
            }
        }
        let diag = 1.0 + ridge;
        for i in 0..kf {
            let base = (i + 1) * (i + 2) / 2;
            let row = &packed[base + 1..base + i + 1];
            let dst = &mut asub[i * kf..i * kf + i];
            let inv_si = inv_s[i];
            for ((d, &c), &inv_sj) in dst.iter_mut().zip(row).zip(&inv_s[..i]) {
                *d = (c * inv_si) * inv_sj;
            }
            asub[i * kf + i] = diag;
        }
    }

    /// Lower-triangle correlation assembly for relative-ridge solves over a
    /// feature subset or with dropped columns: uses the exact same
    /// `(c * inv_si) * inv_sj` rounding order as [`Self::fill_relative_centred_full`]
    /// so `feature_sets` over all columns matches the plain spec bit for bit.
    pub(super) fn fill_relative_centred_subset(
        cov: &EwCov,
        zidx: &[usize],
        keep: &[usize],
        inv_s: &[f64],
        asub: &mut [f64],
        ridge: f64,
    ) {
        let kk = keep.len();
        for (i2, &i) in keep.iter().enumerate() {
            let zi = zidx[i + 1];
            let inv_si = inv_s[i2];
            for (j2, &j) in keep[..i2].iter().enumerate() {
                let c = cov.cov(zi, zidx[j + 1]);
                asub[i2 * kk + j2] = (c * inv_si) * inv_s[j2];
            }
            asub[i2 * kk + i2] = 1.0 + ridge;
        }
    }

    /// The standardized / variance-relative solve through the origin, on one
    /// combo's raw sub-block: scaled by the raw second-moment diagonals --
    /// there is no centering here, so no cancellation either -- solved and
    /// unscaled. `b` is the reader-major uncentred right-hand side, `readers`
    /// the targets it holds, and `zidx` maps the combo's slots to accumulator
    /// indices.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn solve_scaled_through_origin(
        cov: &EwCov,
        failures: &mut u64,
        work: &mut FactorWork,
        parts: &mut Parts,
        zidx: &[usize],
        readers: &[usize],
        coef_prior: Option<&[Vec<f64>]>,
        constraints: Option<&LinearConstraints>,
        ridge: f64,
    ) -> Option<Solved> {
        let kc = zidx.len();
        let m = readers.len();
        let Parts {
            scale,
            cols,
            a,
            b,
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
        let b = &*b;
        scale.clear();
        scale.extend((0..kc).map(|i| cov.raw(zidx[i], zidx[i]).max(0.0).sqrt()));
        cols.clear();
        cols.extend((0..kc).filter(|&i| scale[i] > 0.0));
        let kk = cols.len();
        if kk == 0 {
            let ill = constraints.is_some();
            if ill {
                *failures += 1;
            }
            out.clear();
            out.resize(kc * m, if ill { f64::NAN } else { 0.0 });
            return Some(Solved {
                sol: std::mem::take(out),
                factor: None,
                proj: None,
                a: Vec::new(),
                keep: Vec::new(),
                s: Vec::new(),
                mean: Vec::new(),
                centred: false,
                shift: ridge,
                shift_diag: Vec::new(),
                raise: 0.0,
                scale: 1.0,
                ill,
                intercept_weight: None,
                edf0: None,
                lam_intercept: None,
                flat: zidx.iter().map(|&z| (z, 0.0)).collect(),
            });
        }
        a.clear();
        a.resize(kk * kk, 0.0);
        for (i2, &i) in cols.iter().enumerate() {
            for (j2, &j) in cols[..=i2].iter().enumerate() {
                a[i2 * kk + j2] = cov.raw(zidx[i], zidx[j]) / (scale[i] * scale[j]);
            }
        }
        for i2 in 0..kk {
            a[i2 * kk + i2] += ridge;
        }
        bs.clear();
        bs.resize(kk * m, 0.0);
        for (jj, &j) in readers.iter().enumerate() {
            for (i2, &i) in cols.iter().enumerate() {
                bs[jj * kk + i2] = b[jj * kc + i] / scale[i];
                if let Some(c0) = coef_prior {
                    bs[jj * kk + i2] += ridge * c0[j][zidx[i]] * scale[i];
                }
            }
        }
        let Ran { factor, raise } =
            Self::run_solve(failures, work, quads, a, bs, kk, m, None, raised, sol)?;
        let mut ill = factor.is_none();
        let proj = if let (Some(f), Some(lc)) = (&factor, constraints) {
            Self::project_scaled_constraints(f, lc, cols, scale, kk, m, sol, failures, &mut ill)
        } else {
            None
        };
        out.clear();
        out.resize(kc * m, if ill { f64::NAN } else { 0.0 });
        if !ill {
            for j in 0..m {
                for (i2, &i) in cols.iter().enumerate() {
                    out[j * kc + i] = sol[j * kk + i2] / scale[i];
                }
            }
        }
        kept_s.clear();
        kept_s.extend(cols.iter().map(|&i| scale[i]));
        mean.clear();
        mean.resize(kk, 0.0);
        pos.clear();
        pos.extend(cols.iter().copied());
        let flat = if kk < kc {
            (0..kc)
                .filter(|&i| scale[i] <= 0.0)
                .map(|i| (zidx[i], 0.0))
                .collect()
        } else {
            Vec::new()
        };
        Some(Solved {
            sol: std::mem::take(out),
            factor,
            proj,
            a: std::mem::take(a),
            keep: std::mem::take(pos),
            s: std::mem::take(kept_s),
            mean: std::mem::take(mean),
            centred: false,
            shift: ridge,
            shift_diag: Vec::new(),
            raise,
            scale: 1.0,
            ill,
            intercept_weight: None,
            edf0: None,
            lam_intercept: None,
            flat,
        })
    }
}

#[cfg(test)]
mod lane_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(s: &mut u64) -> f64 {
        *s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    fn base_cfg(k: usize, fit_intercept: bool, ridge: f64) -> EwRidgeCfg {
        EwRidgeCfg {
            n_features: k,
            n_targets: 1,
            fit_intercept,
            decay: Decay::Halflife(50.0),
            ridge: vec![ridge],
            feature_sets: vec![],
            standardize: false,
            ridge_scale: false,
            coef_prior: None,
            session_shrink: None,
            long_half_life: None,
            min_weight: 0.0,
            solve_every: 0.0,
            max_rows_between_solves: 1,
            solve_share: None,
            gram_block_rows: 0,
            target_gaps: TargetGaps::OwnRows,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            constraints: None,
            evidence: None,
            constraint: None,
            prior_weight: None,
            prior_include_intercept: true,
        }
    }

    #[test]
    fn relative_ridge_matches_standardize_and_is_scale_equivariant() {
        let scales = [1e-5, 1.0, 1e4];
        for fit_intercept in [true, false] {
            for factor in [1e-6, 0.25] {
                let mut rel = EwRidge::new(base_cfg(3, fit_intercept, factor)).unwrap();
                rel.set_ridge_relative(true).unwrap();
                let mut std_cfg = base_cfg(3, fit_intercept, factor);
                std_cfg.standardize = true;
                let mut std_m = EwRidge::new(std_cfg).unwrap();
                let mut unit = EwRidge::new(base_cfg(3, fit_intercept, factor)).unwrap();
                unit.set_ridge_relative(true).unwrap();

                let mut s = 42u64;
                for i in 0..80 {
                    let x0 = [lcg(&mut s), lcg(&mut s) + 0.5, lcg(&mut s) - 0.3];
                    let xs = [x0[0] * scales[0], x0[1] * scales[1], x0[2] * scales[2]];
                    let y = (if fit_intercept { 2.0 } else { 0.0 }) + 1.5 * x0[0] - 0.7 * x0[1]
                        + 0.4 * x0[2]
                        + 0.05 * lcg(&mut s);
                    let d = if i == 0 { 0.0 } else { 1.0 };
                    let p_rel = rel.step(&xs, &[Some(y)], d, 1.0).pred[0];
                    let p_std = std_m.step(&xs, &[Some(y)], d, 1.0).pred[0];
                    let p_unit = unit.step(&x0, &[Some(y)], d, 1.0).pred[0];
                    if p_unit.is_finite() {
                        // Underdetermined early rows (`i < 6`) have cond ~ 1/factor = 1e6,
                        // so 1 ulp between `c / (si * sj)` and `(c * inv_si) * inv_sj`
                        // amplifies to ~1e-10; well-determined rows agree to 1e-11.
                        let tol = if i < 6 { 1e-9 } else { 1e-11 };
                        assert!(
                            (p_rel - p_std).abs() <= tol * (1.0 + p_std.abs()),
                            "intercept={fit_intercept} factor={factor} row {i}: {p_rel} vs {p_std}"
                        );
                        assert!(
                            (p_rel - p_unit).abs() <= tol * (1.0 + p_unit.abs()),
                            "intercept={fit_intercept} factor={factor} row {i}: {p_rel} vs {p_unit}"
                        );
                    }
                }
                let b_rel = &rel.coefficients().unwrap()[0];
                let b_std = &std_m.coefficients().unwrap()[0];
                let b_unit = &unit.coefficients().unwrap()[0];
                let off = usize::from(fit_intercept);
                for f in 0..3 {
                    assert!(
                        (b_rel[off + f] * scales[f] - b_unit[off + f]).abs() <= 1e-10,
                        "slope {f}: {} vs {}",
                        b_rel[off + f] * scales[f],
                        b_unit[off + f]
                    );
                    assert!(
                        (b_rel[off + f] - b_std[off + f]).abs()
                            <= 1e-10 * (1.0 + b_std[off + f].abs())
                    );
                }
                let (mut pen_rel, mut pen_std) = (Vec::new(), Vec::new());
                assert!(rel.bread_penalty_into(0, 50.0, &mut pen_rel));
                assert!(std_m.bread_penalty_into(0, 50.0, &mut pen_std));
                for (a, b) in pen_rel.iter().zip(&pen_std) {
                    assert!((a - b).abs() <= 1e-11 * (1.0 + b.abs()), "{a} vs {b}");
                }
            }
        }
    }

    #[test]
    fn relative_ridge_zero_variance_column_has_zero_coef_and_infinite_leverage() {
        let mut m = EwRidge::new(base_cfg(2, true, 1e-6)).unwrap();
        m.set_ridge_relative(true).unwrap();
        m.set_keep_factor(true);
        let mut s = 99u64;
        for i in 0..40 {
            let x0 = lcg(&mut s) * 1e-4;
            let y = 1.0 + 1e4 * x0 + 0.05 * lcg(&mut s);
            m.step(&[x0, 3.0], &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        assert_eq!(m.coefficients().unwrap()[0][2], 0.0);
        let mut inf_on = Vec::new();
        assert!(m.row_error_inflation_into(&[0.0, 3.0], 1.0, &mut inf_on));
        assert!(inf_on[0].is_finite(), "on constant value: {inf_on:?}");
        let mut inf_off = Vec::new();
        assert!(m.row_error_inflation_into(&[0.0, 4.0], 1.0, &mut inf_off));
        assert!(inf_off[0].is_infinite(), "off constant value: {inf_off:?}");
    }

    #[test]
    fn relative_ridge_prior_weight_scales_ridge_not_tau_and_roundtrips() {
        let mut cfg = base_cfg(2, true, 0.2);
        cfg.prior_weight = Some(5.0);
        let mut m = EwRidge::new(cfg).unwrap();
        m.set_ridge_relative(true).unwrap();
        m.set_dynamic_prior(Some(vec![vec![1.0, 2.0, -0.5]]))
            .unwrap();
        let mut s = 77u64;
        for i in 0..30 {
            let x = [lcg(&mut s) * 10.0, lcg(&mut s) * 0.1];
            let y = 1.0 + 2.0 * x[0] - 0.5 * x[1] + 0.1 * lcg(&mut s);
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        let sup = m.support_coef().expect("support");
        assert!(sup[0][1].is_finite() && sup[0][1] > 0.0 && sup[0][1] < 1.0);
        assert!(sup[0][2].is_finite() && sup[0][2] > 0.0 && sup[0][2] < 1.0);
        let mut pen = Vec::new();
        assert!(m.bread_penalty_into(0, 30.0, &mut pen));
        let cov = m.gram(0);
        // Intercept penalty is tau alone; slope penalty is ridge*W*c_ii + tau (tau unscaled).
        assert!((pen[0] - 5.0).abs() < 1e-12);
        for f in 0..2 {
            let want = 0.2 * 30.0 * cov.cov(f + 1, f + 1) + 5.0;
            assert!((pen[f + 1] - want).abs() <= 1e-10 * (1.0 + want));
        }

        // State round-trip preserves ridge_relative = true; false omits the field.
        let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
        let back = EwRidge::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
        assert!(back.ridge_relative());
        assert_eq!(back, m);

        // Refusals for invalid combinations.
        let mut std_c = base_cfg(2, true, 1e-6);
        std_c.standardize = true;
        assert!(
            EwRidge::new(std_c)
                .unwrap()
                .set_ridge_relative(true)
                .is_err()
        );
        let mut sum_c = base_cfg(2, true, 1e-6);
        sum_c.ridge_scale = true;
        assert!(
            EwRidge::new(sum_c)
                .unwrap()
                .set_ridge_relative(true)
                .is_err()
        );
        let zero_c = base_cfg(2, true, 0.0);
        assert!(
            EwRidge::new(zero_c)
                .unwrap()
                .set_ridge_relative(true)
                .is_err()
        );
    }
}
