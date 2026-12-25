use super::*;
use crate::krls::tests::batch_kernel_ridge;
use crate::krls::{KernelKind, Krls, KrlsCfg};
use crate::{Decay, OnlineModel, Reason, State, WindowClosed};

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 11) as f64) / ((1u64 << 53) as f64)
}

/// Box-Muller standard normal draw using deterministic LCG.
fn normal(s: &mut u64) -> f64 {
    let u1 = lcg(s).max(1e-15);
    let u2 = lcg(s);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn auto_cfg(kernel: KernelKind, k: usize, prec: f64) -> KrlsCfg {
    KrlsCfg {
        n_features: k,
        n_targets: 1,
        fit_intercept: true,
        kernel,
        gamma: None,
        scale_precision: Some(prec),
        scale_drift_factor: None,
        degree: if kernel == KernelKind::Poly {
            Some(2)
        } else {
            None
        },
        coef0: if kernel == KernelKind::Poly {
            Some(1.0)
        } else {
            None
        },
        ridge: 0.25,
        max_atoms: Some(40),
        ald_threshold: Some(1e-3),
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        emit_n_atoms: true,
        max_state_bytes: None,
    }
}

#[test]
fn mini_digest_quantiles_exact_and_invariant_across_scales_and_offsets() {
    let mut seed = 17u64;
    let raw: Vec<f64> = (0..12)
        .map(|_| normal(&mut seed) + 0.3 * normal(&mut seed).powi(2))
        .collect();
    let weights: Vec<f64> = (0..12).map(|_| 0.25 + 2.5 * lcg(&mut seed)).collect();

    // Reference exact weighted empirical quantiles (n = 12 <= MAX_BLOCK_CENTROIDS, no compression).
    let mut pairs: Vec<(f64, f64)> = raw.iter().copied().zip(weights.iter().copied()).collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let w_tot: f64 = weights.iter().sum();
    let lo = pairs[0].0;
    let hi = pairs[pairs.len() - 1].0;
    let q25_u = MiniDigest::quantile_of_sorted(&pairs, w_tot, lo, hi, 0.25);
    let q50_u = MiniDigest::quantile_of_sorted(&pairs, w_tot, lo, hi, 0.50);
    let q75_u = MiniDigest::quantile_of_sorted(&pairs, w_tot, lo, hi, 0.75);
    let iqr_u = q75_u - q25_u;

    for &(scale, offset, w_scale) in &[
        (1.0, 0.0, 1.0),
        (1e-3, 0.0, 1.0),
        (1e3, 0.0, 1.0),
        (1e-100, 0.0, 1e-80),
        (1e100, 0.0, 1e80),
        (1e-2, 1e6, 1.0),
    ] {
        let mut d = MiniDigest::new();
        for (&r, &w) in raw.iter().zip(&weights) {
            d.push(r * scale + offset, w * w_scale);
        }
        d.compress();
        let q25 = MiniDigest::quantile_of_sorted(&d.centroids, d.w_sum, d.lo, d.hi, 0.25);
        let q50 = MiniDigest::quantile_of_sorted(&d.centroids, d.w_sum, d.lo, d.hi, 0.50);
        let q75 = MiniDigest::quantile_of_sorted(&d.centroids, d.w_sum, d.lo, d.hi, 0.75);
        let iqr = (q75 - q25) / scale;
        let med = (q50 - offset) / scale;
        let tol = if offset != 0.0 { 1e-7 } else { 1e-12 };
        assert!(
            (iqr - iqr_u).abs() <= tol * iqr_u,
            "scale={scale:e} offset={offset:e} iqr={iqr} vs {iqr_u}"
        );
        assert!(
            (med - q50_u).abs() <= tol * (1.0 + q50_u.abs()),
            "scale={scale:e} offset={offset:e} med={med} vs {q50_u}"
        );
    }
}

#[test]
fn auto_scale_is_invariant_across_mixed_and_extreme_units() {
    let mut seed = 42u64;
    let n = 160;
    let base_x: Vec<[f64; 3]> = (0..n)
        .map(|_| [normal(&mut seed), normal(&mut seed), normal(&mut seed)])
        .collect();
    let ys: Vec<f64> = base_x
        .iter()
        .map(|x| x[0].sin() + 0.5 * x[1] * x[1] - 0.3 * (x[0] * x[2]).cos())
        .collect();

    for kernel in [KernelKind::Rbf, KernelKind::Laplacian, KernelKind::Poly] {
        let mut runs = Vec::new();
        for scales in [
            [1.0, 1.0, 1.0],
            [1e-3, 1e-3, 1e-3],
            [1e3, 1e3, 1e3],
            [1e-3, 1.0, 1e3],
            [1e-80, 1.0, 1e80],
        ] {
            let mut m = Krls::new(auto_cfg(kernel, 3, DEFAULT_SCALE_PRECISION)).unwrap();
            let mut preds = Vec::with_capacity(n);
            let mut first = None;
            for i in 0..n {
                let x = [
                    base_x[i][0] * scales[0],
                    base_x[i][1] * scales[1],
                    base_x[i][2] * scales[2],
                ];
                let step = m.step(&x, &[Some(ys[i])], 1.0, 1.0);
                if first.is_none() && step.pred[0].is_finite() {
                    first = Some(i);
                }
                preds.push(step.pred[0]);
            }
            assert!(m.scale_frozen());
            assert!(
                first.is_some_and(|f| f >= 28),
                "{kernel:?} {scales:?} {first:?}"
            );
            runs.push((first.unwrap(), m.n_atoms(), preds));
        }
        let (ref_first, ref_atoms, ref_preds) = &runs[0];
        for (idx, (first, atoms, preds)) in runs.iter().enumerate().skip(1) {
            assert_eq!(first, ref_first, "{kernel:?} run {idx}");
            assert_eq!(atoms, ref_atoms, "{kernel:?} run {idx}");
            for i in *ref_first..n {
                let diff = (preds[i] - ref_preds[i]).abs();
                assert!(
                    diff <= 1e-10 * (1.0 + ref_preds[i].abs()),
                    "{kernel:?} run {idx} row {i}: {} vs {}",
                    preds[i],
                    ref_preds[i]
                );
            }
        }
    }
}

#[test]
fn window_auto_scale_matches_lu_oracle_on_frozen_standardized_columns() {
    let mut seed = 99u64;
    let n = 100;
    let scales = [1e-3, 1.0, 1e3];
    let shifts = [5.0, -10.0, 2e4];
    let xs: Vec<Vec<f64>> = (0..n)
        .map(|_| {
            (0..3)
                .map(|j| normal(&mut seed) * scales[j] + shifts[j])
                .collect::<Vec<_>>()
        })
        .collect();
    let ys: Vec<Vec<f64>> = xs
        .iter()
        .map(|x| {
            vec![
                ((x[0] - shifts[0]) / scales[0]).sin()
                    + 0.4 * ((x[1] - shifts[1]) / scales[1]).powi(2),
            ]
        })
        .collect();
    let ws: Vec<f64> = (0..n).map(|_| 0.4 + 1.5 * lcg(&mut seed)).collect();

    for kernel in [KernelKind::Rbf, KernelKind::Laplacian, KernelKind::Poly] {
        let win = 14;
        let mut cfg = auto_cfg(kernel, 3, DEFAULT_SCALE_PRECISION);
        cfg.max_atoms = None;
        cfg.ald_threshold = None;
        cfg.window_rows = Some(win);
        let mut m = Krls::new(cfg.clone()).unwrap();
        let mut freeze_row = None;

        for i in 0..n {
            let was_frozen = m.scale_frozen();
            // The ridge is `ridge` rows of the mean weight the window's
            // factor was sized at (PLAN 788), as it stood for the prediction.
            let sized = m.ridge_unit();
            let step = m.step(&xs[i], &[Some(ys[i][0])], 1.0, ws[i]);
            if !was_frozen {
                assert!(step.pred[0].is_nan());
                assert_eq!(step.withheld, Reason::NotIdentified);
                if m.scale_frozen() {
                    freeze_row = Some(i);
                }
            } else {
                let fz = freeze_row.unwrap();
                let inv_sd = m.frozen_inv_scales().unwrap();
                let centers = m.frozen_centers().unwrap();
                let lo = fz.max(i.saturating_sub(win));
                let transform = |row: &[f64]| -> Vec<f64> {
                    if kernel == KernelKind::Poly {
                        row.iter()
                            .zip(centers)
                            .zip(inv_sd)
                            .map(|((v, c), s)| (v - c) * s)
                            .collect()
                    } else {
                        row.iter().zip(inv_sd).map(|(v, s)| v * s).collect()
                    }
                };
                let scaled_train: Vec<Vec<f64>> = (lo..i).map(|r| transform(&xs[r])).collect();
                let scaled_q = transform(&xs[i]);
                let kern = cfg.kernel_eval_with(None, None);
                let want = batch_kernel_ridge(
                    kern,
                    &scaled_train,
                    &ys[lo..i],
                    &ws[lo..i],
                    cfg.ridge * sized,
                    cfg.fit_intercept,
                    &scaled_q,
                )[0];
                let diff = (step.pred[0] - want).abs();
                assert!(
                    diff <= 1e-10 * (1.0 + want.abs()),
                    "{kernel:?} row {i}: got {} want {want}",
                    step.pred[0]
                );
            }
        }
        assert!(freeze_row.is_some());
    }
}

#[test]
fn zero_weight_and_save_restore_both_sides_of_freeze() {
    let mut seed = 777u64;
    let n = 120;
    let rows: Vec<(Vec<f64>, Vec<Option<f64>>, f64)> = (0..n)
        .map(|i| {
            let x = vec![normal(&mut seed) * 1e-2, normal(&mut seed) * 1e2];
            let y = vec![Some((x[0] * 1e2).sin() + 0.5 * (x[1] * 1e-2))];
            let w = if matches!(i, 0 | 5 | 20 | 31 | 32 | 55) {
                0.0
            } else {
                1.0
            };
            (x, y, w)
        })
        .collect();

    for windowed in [false, true] {
        let mut cfg = auto_cfg(KernelKind::Rbf, 2, DEFAULT_SCALE_PRECISION);
        if windowed {
            cfg.max_atoms = None;
            cfg.ald_threshold = None;
            cfg.window_rows = Some(12);
        }
        let mut whole = Krls::new(cfg.clone()).unwrap();
        let mut pos_only = Krls::new(cfg.clone()).unwrap();
        let mut split_warm = Krls::new(cfg.clone()).unwrap();
        let mut split_frozen = Krls::new(cfg.clone()).unwrap();

        let mut freeze_idx = None;
        for (i, (x, y, w)) in rows.iter().enumerate() {
            let s_whole = whole.step(x, y, 1.0, *w);
            if *w > 0.0 {
                let s_pos = pos_only.step(x, y, 1.0, *w);
                assert_eq!(
                    s_whole.pred[0].is_nan(),
                    s_pos.pred[0].is_nan(),
                    "windowed={windowed} row {i}"
                );
                if s_whole.pred[0].is_finite() {
                    assert_eq!(s_whole.pred[0].to_bits(), s_pos.pred[0].to_bits());
                }
            }
            if freeze_idx.is_none() && whole.scale_frozen() {
                freeze_idx = Some(i);
            }

            if i == 15 {
                assert!(!split_warm.scale_frozen());
                let bytes = rmp_serde::to_vec_named(&split_warm.state()).unwrap();
                let st: State = rmp_serde::from_slice(&bytes).unwrap();
                split_warm = Krls::restore(&st).unwrap();
            }
            let sw = split_warm.step(x, y, 1.0, *w);
            if s_whole.pred[0].is_finite() {
                assert_eq!(sw.pred[0].to_bits(), s_whole.pred[0].to_bits());
            } else {
                assert!(sw.pred[0].is_nan());
            }

            if i == 90 {
                assert!(split_frozen.scale_frozen());
                let bytes = rmp_serde::to_vec_named(&split_frozen.state()).unwrap();
                let st: State = rmp_serde::from_slice(&bytes).unwrap();
                split_frozen = Krls::restore(&st).unwrap();
            }
            let sf = split_frozen.step(x, y, 1.0, *w);
            if s_whole.pred[0].is_finite() {
                assert_eq!(sf.pred[0].to_bits(), s_whole.pred[0].to_bits());
            } else {
                assert!(sf.pred[0].is_nan());
            }
        }
        assert!(freeze_idx.is_some());
    }
}

#[test]
fn persistent_ar1_waits_and_freezes_near_stationary_scale() {
    for &phi in &[0.95_f64, 0.995_f64] {
        let innov = (1.0 - phi * phi).sqrt();
        let mut seed = 61u64;
        let mut m = Krls::new(auto_cfg(KernelKind::Rbf, 2, DEFAULT_SCALE_PRECISION)).unwrap();
        let mut x0 = normal(&mut seed);
        let mut x1 = normal(&mut seed);
        let mut freeze_row = None;
        for i in 0..8_000 {
            x0 = phi * x0 + innov * normal(&mut seed);
            x1 = phi * x1 + innov * normal(&mut seed);
            let y = x0.sin() + 0.5 * x1 * x1 + 0.1 * normal(&mut seed);
            m.step(&[x0, x1], &[Some(y)], 1.0, 1.0);
            // A warm-up holds at most 16 blocks, so it reloads at any row.
            // One that never merged them would be refused here, long before
            // the run below, which would take hours of it.
            if i == 40 {
                Krls::restore(&m.state()).expect("a warm-up state reloads");
            }
            if freeze_row.is_none() && m.scale_frozen() {
                freeze_row = Some(i);
                break;
            }
        }
        let fz = freeze_row.expect("persistent AR(1) should freeze within 8,000 rows");
        let min_wait = if phi > 0.99 { 400 } else { 80 };
        assert!(
            fz >= min_wait,
            "phi={phi} froze too early at row {fz} (< {min_wait})"
        );
        let inv = m.frozen_inv_scales().unwrap();
        for (j, &iv) in inv.iter().enumerate() {
            let sd = 1.0 / iv;
            assert!(
                (0.5..=2.0).contains(&sd),
                "phi={phi} feature {j} frozen sd={sd} too far from stationary 1.0 (froze at {fz})"
            );
        }
    }
}

#[test]
fn early_outlier_rare_indicator_and_constant_feature_do_not_stall_freeze() {
    // 1. Single gross early outlier (M = 100) at row 5 must not lock up warm-up.
    {
        let mut seed = 101u64;
        let mut m = Krls::new(auto_cfg(KernelKind::Rbf, 2, DEFAULT_SCALE_PRECISION)).unwrap();
        let mut freeze_row = None;
        for i in 0..120 {
            let x0 = if i == 5 { 100.0 } else { normal(&mut seed) };
            let x1 = normal(&mut seed);
            let y = x0.clamp(-5.0, 5.0).sin() + x1;
            m.step(&[x0, x1], &[Some(y)], 1.0, 1.0);
            if freeze_row.is_none() && m.scale_frozen() {
                freeze_row = Some(i);
            }
        }
        let fz = freeze_row.expect("early M=100 outlier must not stall freeze");
        assert!(fz <= 96, "outlier stalled freeze to row {fz}");
        let sd0 = 1.0 / m.frozen_inv_scales().unwrap()[0];
        assert!(
            (0.5..=2.0).contains(&sd0),
            "outlier corrupted frozen sd0={sd0}"
        );
    }

    // 2. Rare Bernoulli(0.01) indicator beside a Gaussian must not stall for ~16/p = 1600 rows.
    {
        let mut seed = 202u64;
        let mut m = Krls::new(auto_cfg(KernelKind::Rbf, 2, DEFAULT_SCALE_PRECISION)).unwrap();
        let mut freeze_row = None;
        for i in 0..200 {
            let x0 = if i == 17 { 1.0 } else { 0.0 };
            let x1 = normal(&mut seed);
            let y = 2.0 * x0 + x1.sin();
            m.step(&[x0, x1], &[Some(y)], 1.0, 1.0);
            assert!(
                m.take_scale_drift_notice().is_none(),
                "rare indicator must not trigger false contraction drift notice at row {i}"
            );
            if freeze_row.is_none() && m.scale_frozen() {
                freeze_row = Some(i);
            }
        }
        let fz = freeze_row.expect("rare indicator must not stall freeze");
        assert!(fz <= 96, "rare indicator stalled freeze to row {fz}");
        let inv = m.frozen_inv_scales().unwrap();
        assert!(inv[0].is_finite() && inv[0] > 0.0, "inv[0]={}", inv[0]);
        assert!(inv[1].is_finite() && inv[1] > 0.0, "inv[1]={}", inv[1]);
    }

    // 3. Constant feature beside varying feature freezes with inv_sd = 0.0 and predicts cleanly.
    {
        let mut seed = 303u64;
        let mut with_const =
            Krls::new(auto_cfg(KernelKind::Rbf, 2, DEFAULT_SCALE_PRECISION)).unwrap();
        let mut active_only =
            Krls::new(auto_cfg(KernelKind::Rbf, 1, DEFAULT_SCALE_PRECISION)).unwrap();
        for _ in 0..160 {
            let x1 = normal(&mut seed);
            let y = x1.sin() + 0.25 * x1 * x1;
            let s1 = with_const.step(&[5.0, x1], &[Some(y)], 1.0, 1.0);
            let s2 = active_only.step(&[x1], &[Some(y)], 1.0, 1.0);
            assert_eq!(s1.pred[0].is_finite(), s2.pred[0].is_finite());
        }
        assert!(with_const.scale_frozen());
        let inv = with_const.frozen_inv_scales().unwrap();
        assert_eq!(inv[0], 0.0, "constant feature should freeze with inv_sd=0");
        assert!(inv[1] > 0.0);
    }

    // 4. All-constant features remain not_identified forever.
    {
        let mut all_const =
            Krls::new(auto_cfg(KernelKind::Rbf, 2, DEFAULT_SCALE_PRECISION)).unwrap();
        for _ in 0..200 {
            let st = all_const.step(&[5.0, -2.0], &[Some(1.0)], 1.0, 1.0);
            assert!(st.pred[0].is_nan());
            assert_eq!(st.withheld, Reason::NotIdentified);
        }
        assert!(!all_const.scale_frozen());
    }
}

#[test]
fn poly_kernel_auto_scale_is_shift_equivariant() {
    let mut seed = 505u64;
    let n = 160;
    let xs: Vec<[f64; 2]> = (0..n)
        .map(|_| [normal(&mut seed), normal(&mut seed)])
        .collect();
    let ys: Vec<f64> = xs
        .iter()
        .map(|x| 0.5 * x[0] * x[0] - 0.8 * x[0] * x[1] + 0.3 * x[1])
        .collect();

    for degree in [2u32, 3] {
        let mut cfg = auto_cfg(KernelKind::Poly, 2, DEFAULT_SCALE_PRECISION);
        cfg.degree = Some(degree);
        let mut base = Krls::new(cfg.clone()).unwrap();
        let mut shifted = Krls::new(cfg).unwrap();
        let offsets = [1e6, -5e4];
        for i in 0..n {
            let sb = base.step(&xs[i], &[Some(ys[i])], 1.0, 1.0);
            let x_s = [xs[i][0] + offsets[0], xs[i][1] + offsets[1]];
            let ss = shifted.step(&x_s, &[Some(ys[i])], 1.0, 1.0);
            assert_eq!(sb.pred[0].is_finite(), ss.pred[0].is_finite(), "row {i}");
            if sb.pred[0].is_finite() {
                let diff = (sb.pred[0] - ss.pred[0]).abs();
                assert!(
                    diff <= 1e-7 * (1.0 + sb.pred[0].abs()),
                    "degree={degree} row {i}: {} vs {}",
                    sb.pred[0],
                    ss.pred[0]
                );
            }
        }
        assert!(base.scale_frozen() && shifted.scale_frozen());
        assert_eq!(base.n_atoms(), shifted.n_atoms());
    }
}

#[test]
fn post_freeze_scale_drift_warns_once_and_respects_disable_and_outlier_cap() {
    let mut seed = 808u64;
    let mut warm_rows = Vec::with_capacity(120);
    for _ in 0..120 {
        let x0 = normal(&mut seed);
        let x1 = normal(&mut seed);
        warm_rows.push(([x0, x1], x0.sin() + 0.3 * x1));
    }

    // 1. Sustained 5x variance expansion triggers exactly one notice; stays silenced across restore.
    {
        let mut m = Krls::new(auto_cfg(KernelKind::Rbf, 2, DEFAULT_SCALE_PRECISION)).unwrap();
        for &(x, y) in &warm_rows {
            m.step(&x, &[Some(y)], 1.0, 1.0);
            assert!(m.take_scale_drift_notice().is_none());
        }
        assert!(m.scale_frozen());
        let mut notices = Vec::new();
        for _ in 0..400 {
            let x = [normal(&mut seed) * 5.0_f64.sqrt(), normal(&mut seed)];
            m.step(&x, &[Some(x[0].sin())], 1.0, 1.0);
            if let Some(n) = m.take_scale_drift_notice() {
                notices.push(n);
            }
        }
        assert_eq!(notices.len(), 1, "expected exactly 1 drift notice");
        assert_eq!(notices[0].first_feature, 0);
        assert!(notices[0].max_ratio > DEFAULT_SCALE_DRIFT_FACTOR);

        // Save/restore preserves latch: no second notice under further drift.
        let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
        let st: State = rmp_serde::from_slice(&bytes).unwrap();
        let mut restored = Krls::restore(&st).unwrap();
        for _ in 0..200 {
            let x = [normal(&mut seed) * 10.0, normal(&mut seed)];
            restored.step(&x, &[Some(x[0].sin())], 1.0, 1.0);
            assert!(restored.take_scale_drift_notice().is_none());
        }
    }

    // 2. Sustained 5x variance contraction also triggers exactly one notice.
    {
        let mut m = Krls::new(auto_cfg(KernelKind::Rbf, 2, DEFAULT_SCALE_PRECISION)).unwrap();
        for &(x, y) in &warm_rows {
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        assert!(m.take_scale_drift_notice().is_none());
        let mut count = 0usize;
        let shrink = 1.0 / 6.0_f64.sqrt();
        for _ in 0..400 {
            let x = [normal(&mut seed), normal(&mut seed) * shrink];
            m.step(&x, &[Some(x[0].sin())], 1.0, 1.0);
            if let Some(n) = m.take_scale_drift_notice() {
                assert_eq!(n.first_feature, 1);
                assert!(n.max_ratio > DEFAULT_SCALE_DRIFT_FACTOR);
                count += 1;
            }
        }
        assert_eq!(count, 1, "contraction should emit exactly 1 notice");
    }

    // 3. Single post-freeze gross outlier must NOT false-alarm.
    {
        let mut m = Krls::new(auto_cfg(KernelKind::Rbf, 2, DEFAULT_SCALE_PRECISION)).unwrap();
        for &(x, y) in &warm_rows {
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        m.step(&[1e4, 0.0], &[Some(0.0)], 1.0, 1.0);
        assert!(m.take_scale_drift_notice().is_none());
        for _ in 0..100 {
            let x = [normal(&mut seed), normal(&mut seed)];
            m.step(&x, &[Some(x[0].sin())], 1.0, 1.0);
            assert!(m.take_scale_drift_notice().is_none());
        }
    }

    // 4. `scale_drift_factor = inf` silences the notice even under a 100x variance shift.
    {
        let mut cfg = auto_cfg(KernelKind::Rbf, 2, DEFAULT_SCALE_PRECISION);
        cfg.scale_drift_factor = Some(f64::INFINITY);
        let mut m = Krls::new(cfg).unwrap();
        for &(x, y) in &warm_rows {
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        for _ in 0..400 {
            let x = [normal(&mut seed) * 10.0, normal(&mut seed)];
            m.step(&x, &[Some(x[0].sin())], 1.0, 1.0);
            assert!(m.take_scale_drift_notice().is_none());
        }
    }
}

#[test]
fn scale_precision_and_drift_factor_validation_and_damaged_state_refusals() {
    for bad in [0.0, -0.1, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let cfg = auto_cfg(KernelKind::Rbf, 2, bad);
        let err = cfg.validate().unwrap_err();
        assert!(err.contains("scale_precision"), "{err}");
    }
    let mut both = auto_cfg(KernelKind::Rbf, 2, 0.25);
    both.gamma = Some(0.5);
    assert!(both.validate().unwrap_err().contains("scale_precision"));

    let mut lin = auto_cfg(KernelKind::Linear, 2, 0.25);
    lin.degree = None;
    lin.coef0 = None;
    assert!(lin.validate().unwrap_err().contains("scale_precision"));

    // scale_drift_factor validation
    for bad in [1.0, 0.5, 0.0, -2.0, f64::NEG_INFINITY, f64::NAN] {
        let mut cfg = auto_cfg(KernelKind::Rbf, 2, 0.25);
        cfg.scale_drift_factor = Some(bad);
        let err = cfg.validate().unwrap_err();
        assert!(err.contains("scale_drift_factor"), "bad={bad}: {err}");
    }
    let mut ok_inf = auto_cfg(KernelKind::Rbf, 2, 0.25);
    ok_inf.scale_drift_factor = Some(f64::INFINITY);
    assert!(ok_inf.validate().is_ok());
    let mut drift_with_gamma = auto_cfg(KernelKind::Rbf, 2, 0.25);
    drift_with_gamma.scale_precision = None;
    drift_with_gamma.gamma = Some(0.5);
    drift_with_gamma.scale_drift_factor = Some(4.0);
    assert!(
        drift_with_gamma
            .validate()
            .unwrap_err()
            .contains("scale_drift_factor")
    );
    let mut drift_on_linear = auto_cfg(KernelKind::Linear, 2, 0.25);
    drift_on_linear.scale_precision = None;
    drift_on_linear.degree = None;
    drift_on_linear.coef0 = None;
    drift_on_linear.scale_drift_factor = Some(4.0);
    assert!(
        drift_on_linear
            .validate()
            .unwrap_err()
            .contains("scale_drift_factor")
    );

    // Damaged state: scale_precision set, but scale state missing.
    let m = Krls::new(auto_cfg(KernelKind::Rbf, 2, 0.25)).unwrap();
    let mut broken = m.clone();
    broken.scale = None;
    assert!(Krls::restore(&broken.state()).is_err());

    // Damaged state: frozen scale with all-zero inv_sd or negative entry.
    let mut all_zero = m.clone();
    all_zero.scale = Some(Box::new(ScaleState::Frozen {
        inv_sd: vec![0.0, 0.0],
        center: vec![0.0, 0.0],
        drift_mean: vec![0.0, 0.0],
        drift_var: vec![1.0, 1.0],
        w_unit: 1.0,
        h_drift: 64.0,
        drift_warned: false,
        decay_cache: DriftStepCache::default(),
    }));
    assert!(Krls::restore(&all_zero.state()).is_err());

    let mut neg_inv = m.clone();
    neg_inv.scale = Some(Box::new(ScaleState::Frozen {
        inv_sd: vec![1.0, -0.5],
        center: vec![0.0, 0.0],
        drift_mean: vec![0.0, 0.0],
        drift_var: vec![1.0, 1.0],
        w_unit: 1.0,
        h_drift: 64.0,
        drift_warned: false,
        decay_cache: DriftStepCache::default(),
    }));
    assert!(Krls::restore(&neg_inv.state()).is_err());

    // Valid frozen state with one constant feature (`inv_sd = 0.0`) and one active feature.
    let mut one_const = m.clone();
    one_const.scale = Some(Box::new(ScaleState::Frozen {
        inv_sd: vec![1.0, 0.0],
        center: vec![0.0, 5.0],
        drift_mean: vec![0.0, 5.0],
        drift_var: vec![1.0, 0.0],
        w_unit: 1.0,
        h_drift: 64.0,
        drift_warned: false,
        decay_cache: DriftStepCache::default(),
    }));
    assert!(Krls::restore(&one_const.state()).is_ok());
}

/// The warm-up of `m`, which has not frozen.
fn warming(m: &mut Krls) -> &mut ScaleWarmup {
    match m.scale.as_deref_mut() {
        Some(ScaleState::Warming(w)) => w,
        _ => panic!("the scale is frozen"),
    }
}

fn through_bytes(m: &Krls) -> Result<Krls, crate::StateError> {
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    Krls::restore(&rmp_serde::from_slice::<State>(&bytes).unwrap())
}

/// Weights whose sum rounds up (`.3 + .2 + .1` against `.1 + .2 + .3`) and
/// then rows too light to move it. Release 2.2.0 left each of those rows a
/// centroid of its own, 16 of them in a closed block by row 128 and 57 by
/// row 5,000, and refused the state it had saved. Weights that halve every
/// 8 rows can do the same.
#[test]
fn rows_too_light_to_move_the_weight_leave_the_sketches_bounded() {
    let light = |i: usize| match i {
        0 => (2.0, 0.3),
        1 => (1.0, 0.2),
        2 => (0.0, 0.1),
        _ => (i as f64, 1e-20),
    };
    let mut seed = 7u64;
    let falling: Vec<(f64, f64)> = (0..2000)
        .map(|i| (normal(&mut seed), 0.7 * 0.5_f64.powf(i as f64 / 8.0)))
        .collect();
    let streams = [(0..5000).map(light).collect::<Vec<_>>(), falling];
    for (s, rows) in streams.iter().enumerate() {
        let mut m = Krls::new(auto_cfg(KernelKind::Rbf, 1, DEFAULT_SCALE_PRECISION)).unwrap();
        for (i, &(x, w)) in rows.iter().enumerate() {
            m.step(&[x], &[Some(x)], 1.0, w);
            let warm = warming(&mut m);
            let f = &warm.features[0];
            assert!(f.cur.centroids.len() <= OPEN_COMPRESS_AT, "{s} {i}");
            assert!(f.diffs.centroids.len() <= OPEN_COMPRESS_AT, "{s} {i}");
            for b in &warm.features[0].blocks {
                assert!(
                    b.centroids.len() <= MAX_BLOCK_CENTROIDS,
                    "stream {s} row {i}"
                );
                let kept: f64 = b.centroids.iter().map(|c| c.1).sum();
                assert!((kept - b.w_sum).abs() <= 1e-14 * b.w_sum, "{s} {i}");
            }
            assert!(warm.current_bytes() <= ScaleWarmup::max_bytes(1), "{s} {i}");
            if i % 16 == 15 {
                let back = through_bytes(&m).unwrap_or_else(|e| panic!("{s} {i}: {e}"));
                assert!(back.scale == m.scale, "stream {s} row {i}");
            }
        }
    }
}

/// Two rows of weight `1e-20`, three whose weights sum past their total, and
/// `k` more of `1e-20`: all but the first two stay apart, so `k + 4` are
/// left while there is room.
fn stalled(k: usize) -> MiniDigest {
    let mut centroids = vec![(-2.0, 1e-20), (-1.0, 1e-20), (0.0, 0.1), (1.0, 0.2)];
    centroids.push((2.0, 0.3));
    centroids.extend((0..k).map(|i| (3.0 + i as f64, 1e-20)));
    MiniDigest {
        hi: centroids[centroids.len() - 1].0,
        centroids,
        w_sum: 0.3 + 0.2 + 0.1,
        lo: -2.0,
    }
}

/// The bound takes a hand only where the merge would leave more than 13:
/// at 13 every light row is still apart, and past them the last place holds
/// the rest at their mean.
#[test]
fn a_digest_is_cut_at_thirteen_centroids_and_no_sooner() {
    let mut d = stalled(9);
    d.compress();
    assert_eq!(d.centroids.len(), 13);
    assert_eq!(d.centroids[11..], [(10.0, 1e-20), (11.0, 1e-20)]);

    let mut d = stalled(10);
    d.compress();
    assert_eq!(d.centroids.len(), 13);
    assert_eq!(d.centroids[11..], [(10.0, 1e-20), (11.5, 2e-20)]);

    // An open sketch keeps the 26 it may hold, as 2.2.0's did.
    let mut d = stalled(20);
    d.push(23.0, 1e-20);
    assert_eq!(d.centroids.len(), 25);
    d.push(24.0, 1e-20);
    d.push(25.0, 1e-20);
    assert_eq!(d.centroids.len(), 26);
    assert_eq!(d.centroids[24..], [(23.0, 1e-20), (24.5, 2e-20)]);
}

/// What 2.2.0 saved past the bounds loads, cut to them, and goes on; what a
/// load took before is kept as it is, and damage is refused at any length.
#[test]
fn a_saved_state_past_the_bounds_is_cut_as_it_loads() {
    let mut m = Krls::new(auto_cfg(KernelKind::Rbf, 1, DEFAULT_SCALE_PRECISION)).unwrap();
    for i in 0..41 {
        // One weight holds the scale back from freezing.
        m.step(
            &[i as f64],
            &[Some(1.0)],
            1.0,
            if i == 0 { 1e6 } else { 1.0 },
        );
    }
    assert!(warming(&mut m).cur_count > 0);
    let sketch = |m: &mut Krls, at: usize, d: MiniDigest| {
        let f = &mut warming(m).features[0];
        *[&mut f.blocks[2], &mut f.cur, &mut f.diffs][at] = d;
    };
    let held = |m: &mut Krls, at: usize| {
        let f = &warming(m).features[0];
        [&f.blocks[2], &f.cur, &f.diffs][at].clone()
    };
    for (at, loads, most) in [(0, 14, 13), (1, 26, 26), (2, 26, 26)] {
        let of = |n: usize| stalled(n - 5);
        let mut kept = m.clone();
        sketch(&mut kept, at, of(loads));
        assert!(through_bytes(&kept).unwrap().scale == kept.scale, "{at}");

        let mut long = m.clone();
        sketch(&mut long, at, of(loads + 1));
        let mut back = through_bytes(&long).unwrap();
        let mut cut = of(loads + 1);
        cut.compress_to(most);
        assert_eq!(cut.centroids.len(), most);
        assert_eq!(held(&mut back, at), cut);
        // What it saves loads as it stands.
        assert!(through_bytes(&back).unwrap().scale == back.scale, "{at}");
        back.step(&[0.5], &[Some(1.0)], 1.0, 1.0);
        assert!(through_bytes(&back).is_ok());

        // A merge would have hidden this weight.
        let mut bad = of(loads + 1);
        bad.centroids[1].1 = -1e-21;
        let mut damaged = m.clone();
        sketch(&mut damaged, at, bad);
        assert!(through_bytes(&damaged).is_err(), "{at}");
    }
}

/// `scale_precision` is the standard error the frozen `ln s` is to have, and
/// on independent rows it has it, by the larger of the jackknife's variance
/// and the lag-1 formula's. Their mean weighted by degrees of freedom, a
/// shrinkage, does not reach it: it froze at an error of 0.28 where 0.25 was
/// asked, on the blocks that happen to agree. Nor does it wait far longer
/// than the precision needs, which would end well under it.
///
/// The rows are Student's t at 3 degrees of freedom, whose interquartile
/// range over the normal's is `0.764892 / 0.674490`.
#[test]
fn a_frozen_scale_has_the_precision_asked() {
    let truth = (0.764_892_3_f64 / 0.674_489_75).ln();
    let mut seed = 2024u64;
    let (mut sum, n) = (0.0, 2000);
    for _ in 0..n {
        let mut scale = ScaleState::new(1);
        loop {
            let z = normal(&mut seed);
            let chi: f64 = (0..3).map(|_| normal(&mut seed).powi(2)).sum();
            if scale.observe_and_maybe_freeze(&[z / (chi / 3.0).sqrt()], 1.0, 0.25) {
                break;
            }
        }
        let e = -scale.inv_sd().unwrap()[0].ln() - truth;
        sum += e * e;
    }
    let rmse = (sum / f64::from(n)).sqrt();
    assert!(rmse < 0.25 && rmse > 0.2, "{rmse}");
}
