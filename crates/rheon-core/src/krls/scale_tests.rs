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
fn pebay_moments_exact_across_extreme_scales_and_offsets() {
    let mut seed = 17u64;
    let raw: Vec<f64> = (0..60)
        .map(|_| normal(&mut seed) + 0.3 * normal(&mut seed).powi(2))
        .collect();
    let weights: Vec<f64> = (0..60).map(|_| 0.25 + 2.5 * lcg(&mut seed)).collect();
    let w_total: f64 = weights.iter().sum();
    let mu_u: f64 = raw.iter().zip(&weights).map(|(x, w)| x * w).sum::<f64>() / w_total;
    let m2_u: f64 = raw
        .iter()
        .zip(&weights)
        .map(|(x, w)| w * (x - mu_u).powi(2))
        .sum::<f64>()
        / w_total;
    let m4_u: f64 = raw
        .iter()
        .zip(&weights)
        .map(|(x, w)| w * (x - mu_u).powi(4))
        .sum::<f64>()
        / w_total;
    let b2_u = m4_u / (m2_u * m2_u);
    let sd_u = m2_u.sqrt();

    for &(scale, offset, w_scale) in &[
        (1.0, 0.0, 1.0),
        (1e-3, 0.0, 1.0),
        (1e3, 0.0, 1.0),
        (1e-100, 0.0, 1e-80),
        (1e100, 0.0, 1e80),
        (1e-2, 1e6, 1.0),
    ] {
        let mut sm = ScaleMoments::new(1);
        for (&r, &w) in raw.iter().zip(&weights) {
            sm.update(&[r * scale + offset], w * w_scale);
        }
        let m2 = sm.m2[0];
        let m4 = sm.m4[0];
        let b2 = m4 / (m2 * m2);
        let sd_scaled = ldexp(m2.sqrt(), i64::from(sm.shift[0])) / scale;
        // At `1e-2 * r + 1e6`, the input float itself rounds `1e-2 * r` to `1e6 * eps ~ 2e-10`,
        // so allow `1e-8` there and `1e-12` everywhere else.
        let tol = if offset != 0.0 { 1e-8 } else { 1e-12 };
        assert!(
            (b2 - b2_u).abs() <= tol * b2_u,
            "scale={scale:e} offset={offset:e} b2={b2} vs {b2_u}"
        );
        assert!(
            (sd_scaled - sd_u).abs() <= tol * sd_u,
            "scale={scale:e} offset={offset:e} sd={sd_scaled} vs {sd_u}"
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
    let n = 80;
    let scales = [1e-3, 1.0, 1e3];
    let xs: Vec<Vec<f64>> = (0..n)
        .map(|_| {
            (0..3)
                .map(|j| normal(&mut seed) * scales[j])
                .collect::<Vec<_>>()
        })
        .collect();
    let ys: Vec<Vec<f64>> = xs
        .iter()
        .map(|x| vec![(x[0] / scales[0]).sin() + 0.4 * (x[1] / scales[1]).powi(2)])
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
                let lo = fz.max(i.saturating_sub(win));
                let scaled_train: Vec<Vec<f64>> = (lo..i)
                    .map(|r| xs[r].iter().zip(inv_sd).map(|(v, s)| v * s).collect())
                    .collect();
                let scaled_q: Vec<f64> = xs[i].iter().zip(inv_sd).map(|(v, s)| v * s).collect();
                let kern = cfg.kernel_eval_with(None);
                let want = batch_kernel_ridge(
                    kern,
                    &scaled_train,
                    &ys[lo..i],
                    &ws[lo..i],
                    cfg.ridge,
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
    let n = 90;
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

            if i == 60 {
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
fn scale_precision_validation_and_damaged_state_refusals() {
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

    // Damaged state: scale_precision set, but scale state missing.
    let m = Krls::new(auto_cfg(KernelKind::Rbf, 2, 0.25)).unwrap();
    let mut broken = m.clone();
    broken.scale = None;
    assert!(Krls::restore(&broken.state()).is_err());

    // Damaged state: frozen scale with non-positive entry.
    let mut bad_inv = m.clone();
    bad_inv.scale = Some(Box::new(ScaleState::Frozen {
        inv_sd: vec![1.0, 0.0],
    }));
    assert!(Krls::restore(&bad_inv.state()).is_err());
}
