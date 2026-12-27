//! Unit and stress tests for [`NudgeGuardCfg`] on online `quantile` regression.

use super::*;
use crate::OnlineModel;

fn q_cfg(k: usize, m: usize, tau: f64, half_life: f64, every: u32) -> RobustCfg {
    RobustCfg {
        n_features: k,
        n_targets: m,
        fit_intercept: true,
        decay: Decay::Halflife(half_life),
        loss: RobustLoss::Quantile { tau },
        ridge: 1e-3,
        standardize: true,
        min_weight: 0.0,
        solve_every: f64::INFINITY,
        max_rows_between_solves: every,
        solve_share: None,
        quantile_eps: 0.20,
        huber_scale: HuberScale::Mad,
        huber_scale_decay: None,
        feature_sets: Vec::new(),
        ridge_scale: false,
        emit_scale: false,
        refit_rows: 0,
        mad_anchor: true,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        norm: crate::HuberNorm::Huber,
    }
}

fn full_guard() -> NudgeGuardCfg {
    NudgeGuardCfg {
        nudge_leverage_cap: Some(6.0),
        nudge_budget_scale: Some(0.35),
        max_solve_step_scale: Some(0.50),
        band_collapse_floor: Some(0.15),
    }
}

struct Rng(u64);

impl Rng {
    fn u(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.u()).sum::<f64>() - 6.0
    }
}

#[test]
fn validation_refuses_invalid_values_and_huber() {
    let mut hub = Robust::new(RobustCfg {
        loss: RobustLoss::Huber { delta: 1.345 },
        ..q_cfg(2, 1, 0.5, 100.0, 1)
    })
    .unwrap();
    assert!(hub.set_nudge_guard(full_guard()).is_err());
    assert!(hub.set_nudge_guard(NudgeGuardCfg::default()).is_ok());
    assert_eq!(hub.nudge_guard(), None);

    let mut q = Robust::new(q_cfg(2, 1, 0.5, 100.0, 1)).unwrap();
    for bad in [
        NudgeGuardCfg {
            nudge_leverage_cap: Some(0.0),
            ..Default::default()
        },
        NudgeGuardCfg {
            nudge_leverage_cap: Some(-1.0),
            ..Default::default()
        },
        NudgeGuardCfg {
            nudge_leverage_cap: Some(f64::INFINITY),
            ..Default::default()
        },
        NudgeGuardCfg {
            nudge_leverage_cap: Some(f64::NAN),
            ..Default::default()
        },
        NudgeGuardCfg {
            nudge_budget_scale: Some(0.0),
            ..Default::default()
        },
        NudgeGuardCfg {
            nudge_budget_scale: Some(f64::INFINITY),
            ..Default::default()
        },
        NudgeGuardCfg {
            max_solve_step_scale: Some(-0.5),
            ..Default::default()
        },
        NudgeGuardCfg {
            max_solve_step_scale: Some(f64::NAN),
            ..Default::default()
        },
        NudgeGuardCfg {
            band_collapse_floor: Some(0.0),
            ..Default::default()
        },
        NudgeGuardCfg {
            band_collapse_floor: Some(1.0),
            ..Default::default()
        },
        NudgeGuardCfg {
            band_collapse_floor: Some(1.2),
            ..Default::default()
        },
        NudgeGuardCfg {
            band_collapse_floor: Some(f64::NAN),
            ..Default::default()
        },
    ] {
        assert!(q.set_nudge_guard(bad).is_err(), "should refuse {bad:?}");
    }
    assert!(q.set_nudge_guard(full_guard()).is_ok());
    assert_eq!(q.nudge_guard(), Some(full_guard()));
    assert!(q.set_nudge_guard(NudgeGuardCfg::default()).is_ok());
    assert_eq!(q.nudge_guard(), None);
}

#[test]
fn default_off_is_bit_identical_in_predictions_and_state() {
    let mut base = Robust::new(q_cfg(3, 2, 0.5, 200.0, 10)).unwrap();
    let mut off = Robust::new(q_cfg(3, 2, 0.5, 200.0, 10)).unwrap();
    off.set_nudge_guard(NudgeGuardCfg::default()).unwrap();

    let mut rng = Rng(7);
    for _ in 0..400 {
        let x = [rng.normal(), rng.normal(), rng.normal()];
        let y0 = 1.0 + 2.0 * x[0] - x[1] + 0.5 * x[2] + rng.normal();
        let y1 = -2.0 - 0.5 * x[0] + 1.5 * x[1] + rng.normal();
        let a = base.step(&x, &[Some(y0), Some(y1)], 1.0, 1.0);
        let b = off.step(&x, &[Some(y0), Some(y1)], 1.0, 1.0);
        assert_eq!(a.pred.len(), b.pred.len());
        for (pa, pb) in a.pred.iter().zip(&b.pred) {
            assert_eq!(pa.to_bits(), pb.to_bits());
        }
    }
    assert_eq!(
        rmp_serde::to_vec_named(&base.state()).unwrap(),
        rmp_serde::to_vec_named(&off.state()).unwrap()
    );
    assert_eq!(
        rmp_serde::to_vec(&base.state()).unwrap(),
        rmp_serde::to_vec(&off.state()).unwrap()
    );
}

#[test]
fn clean_stream_tracks_true_quantile_with_zero_tax() {
    for tau in [0.5, 0.9] {
        let z_tau = crate::special::ndtri(tau);
        let mut base = Robust::new(q_cfg(3, 1, tau, 1_000.0, 20)).unwrap();
        let mut guarded = Robust::new(q_cfg(3, 1, tau, 1_000.0, 20)).unwrap();
        guarded.set_nudge_guard(full_guard()).unwrap();

        let mut rng = Rng(101 + (tau * 100.0) as u64);
        let (mut err_base, mut err_guard) = (0.0, 0.0);
        let mut n_eval = 0usize;
        for i in 0..3_000 {
            let x = [rng.normal(), rng.normal(), rng.normal()];
            let truth = 2.0 + 1.5 * x[0] - 0.8 * x[1] + 0.4 * x[2] + 0.5 * z_tau;
            let y = 2.0 + 1.5 * x[0] - 0.8 * x[1] + 0.4 * x[2] + 0.5 * rng.normal();
            let pb = base.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            let pg = guarded.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            if i >= 1_000 {
                err_base += (pb - truth).abs();
                err_guard += (pg - truth).abs();
                n_eval += 1;
            }
        }
        let mae_b = err_base / n_eval as f64;
        let mae_g = err_guard / n_eval as f64;
        assert!(
            mae_g <= mae_b + 0.03,
            "tau={tau}: guarded clean MAE {mae_g:.4} regressed vs base {mae_b:.4}"
        );
        assert!(
            mae_g < 0.15,
            "tau={tau}: guarded clean MAE {mae_g:.4} too far from truth"
        );
    }
}

#[test]
fn high_leverage_feature_and_target_outliers_are_bounded() {
    // 2% unflagged 30x leverage + +8*sigma target poisoning during a burst under
    // deferred solves: Mallows outside-band leverage cap + trust-region solve clamp
    // keep post-burst slope/prediction error tightly bounded.
    let mut cfg = q_cfg(4, 1, 0.5, 400.0, 40);
    cfg.ridge = 1e-4;
    let mut base = Robust::new(cfg.clone()).unwrap();
    let mut guarded = Robust::new(cfg).unwrap();
    guarded.set_nudge_guard(full_guard()).unwrap();

    let mut rng = Rng(42);
    let (mut err_base, mut err_guard) = (0.0, 0.0);
    let mut n_eval = 0usize;
    for i in 0..2_400 {
        let mut x = [rng.normal(), rng.normal(), rng.normal(), rng.normal()];
        let truth = 1.0 + 2.0 * x[0] - 1.0 * x[1] + 0.5 * x[2] - 0.3 * x[3];
        let mut y = truth + 0.5 * rng.normal();
        let poisoned = (800..1_400).contains(&i) && (i % 50 == 0);
        if poisoned {
            x[0] += 30.0;
            x[1] -= 25.0;
            y = truth + 12.0;
        }
        let pb = base.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
        let pg = guarded.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
        if !poisoned && (850..1_800).contains(&i) {
            err_base += (pb - truth).abs();
            err_guard += (pg - truth).abs();
            n_eval += 1;
        }
    }
    let mae_b = err_base / n_eval as f64;
    let mae_g = err_guard / n_eval as f64;
    assert!(
        mae_g.is_finite() && mae_g < 0.35,
        "guarded MAE under leverage poison too high: {mae_g:.4} (base {mae_b:.4})"
    );
    assert!(
        mae_g <= mae_b,
        "guarded MAE ({mae_g:.4}) should not exceed base ({mae_b:.4}) under leverage poison"
    );
}

#[test]
fn freeze_y_burst_and_band_collapse_recover_cleanly() {
    // 8% unflagged +25*sigma target corruption burst followed by a sudden +8*sigma
    // regime shift (testing inter-solve nudge budget, solve trust region, and
    // band-collapse Huber-LS curvature recovery).
    let mut guarded = Robust::new(q_cfg(3, 1, 0.5, 300.0, 50)).unwrap();
    guarded.set_nudge_guard(full_guard()).unwrap();

    let mut rng = Rng(99);
    let mut post_shift_err = 0.0;
    let mut n_post = 0usize;
    for i in 0..3_000 {
        let x = [rng.normal(), rng.normal(), rng.normal()];
        let shift = if i >= 1_600 { 8.0 } else { 0.0 };
        let truth = 1.0 + shift + 1.5 * x[0] - 0.7 * x[1] + 0.3 * x[2];
        let mut y = truth + 0.5 * rng.normal();
        let freeze = (600..1_100).contains(&i) && (i % 12 == 0);
        if freeze {
            y += 25.0;
        }
        let p = guarded.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
        if i >= 200 {
            assert!(p.is_finite(), "non-finite prediction at row {i}");
        }
        if i >= 2_400 {
            post_shift_err += (p - truth).abs();
            n_post += 1;
        }
    }
    let mae_post = post_shift_err / n_post as f64;
    assert!(
        mae_post < 0.35,
        "post-collapse recovery MAE too high: {mae_post:.4}"
    );
}

#[test]
fn equivariance_in_target_weight_and_standardized_features() {
    let run = |y_scale: f64, x_scale: f64, x_shift: f64, w_scale: f64| -> Vec<f64> {
        let mut m = Robust::new(q_cfg(3, 1, 0.5, 200.0, 15)).unwrap();
        m.set_nudge_guard(full_guard()).unwrap();
        let mut rng = Rng(1234);
        let mut out = Vec::new();
        for i in 0..700 {
            let x0 = [rng.normal(), rng.normal(), rng.normal()];
            let mut x = [
                x0[0] * x_scale + x_shift,
                x0[1] * x_scale - x_shift,
                x0[2] * x_scale,
            ];
            let mut y = (1.5 + 2.0 * x0[0] - x0[1] + 0.5 * x0[2] + 0.5 * rng.normal()) * y_scale;
            if i == 300 || i == 420 {
                x[0] += 20.0 * x_scale;
                y += 15.0 * y_scale;
            }
            let p = m.step(&x, &[Some(y)], 1.0, w_scale).pred[0];
            if i >= 100 {
                out.push(p / y_scale);
            }
        }
        out
    };

    let base = run(1.0, 1.0, 0.0, 1.0);
    // Exact power-of-two target scaling (avoids MAD bucket boundary jitter)
    let y_scaled = run(8.0, 1.0, 0.0, 1.0);
    let w_scaled = run(1.0, 1.0, 0.0, 32.0);
    let x_scaled = run(1.0, 4.0, 5.0, 1.0);

    for (i, ((&a, &b), (&c, &d))) in base
        .iter()
        .zip(&y_scaled)
        .zip(w_scaled.iter().zip(&x_scaled))
        .enumerate()
    {
        assert!(
            (a - b).abs() <= 1e-11 * (1.0 + a.abs()),
            "target-scale equivariance drift at {i}: {a} vs {b}"
        );
        assert!(
            (a - c).abs() <= 1e-11 * (1.0 + a.abs()),
            "weight-scale invariance drift at {i}: {a} vs {c}"
        );
        assert!(
            (a - d).abs() <= 1e-10 * (1.0 + a.abs()),
            "feature-affine equivariance drift at {i}: {a} vs {d}"
        );
    }
}

#[test]
fn zero_weight_rows_and_through_origin_and_state_roundtrip() {
    for fit_intercept in [true, false] {
        let mut c = q_cfg(3, 2, 0.5, 150.0, 10);
        c.fit_intercept = fit_intercept;
        let mut m1 = Robust::new(c.clone()).unwrap();
        let mut m2 = Robust::new(c).unwrap();
        m1.set_nudge_guard(full_guard()).unwrap();
        m2.set_nudge_guard(full_guard()).unwrap();

        let mut rng = Rng(555);
        for i in 0..400 {
            let x = [rng.normal(), rng.normal(), rng.normal()];
            let y0 = 1.5 * x[0] - 0.7 * x[1] + 0.4 * x[2] + 0.5 * rng.normal();
            let y1 = -0.8 * x[0] + 1.2 * x[1] + 0.5 * rng.normal();
            if i % 7 == 3 {
                // Hard Rule 9: zero-weight row with d_clock = 0 changes nothing.
                let _ = m2.step(&[99.0, -99.0, 50.0], &[Some(1e4), Some(-1e4)], 0.0, 0.0);
            }
            let s1 = m1.step(&x, &[Some(y0), Some(y1)], 1.0, 1.0);
            let s2 = m2.step(&x, &[Some(y0), Some(y1)], 1.0, 1.0);
            for (a, b) in s1.pred.iter().zip(&s2.pred) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            if i == 250 {
                // Mid-stream save/restore must continue bit-identically across
                // named msgpack, compact msgpack, and JSON.
                let st = m1.state();
                let named_bytes = rmp_serde::to_vec_named(&st).unwrap();
                let compact_bytes = rmp_serde::to_vec(&st).unwrap();
                let json_str = serde_json::to_string(&st).unwrap();
                let named_st: State = rmp_serde::from_slice(&named_bytes).unwrap();
                let compact_st: State = rmp_serde::from_slice(&compact_bytes).unwrap();
                let json_st: State = serde_json::from_str(&json_str).unwrap();
                for back in [named_st, compact_st, json_st] {
                    let restored = Robust::restore(&back).unwrap();
                    assert_eq!(restored, m1);
                    assert_eq!(
                        rmp_serde::to_vec_named(&restored.state()).unwrap(),
                        named_bytes
                    );
                }
                m1 = Robust::restore(&rmp_serde::from_slice(&named_bytes).unwrap()).unwrap();
            }
        }
    }
}

#[test]
fn restore_rejects_damaged_nudge_guard_state() {
    let mut m = Robust::new(q_cfg(2, 1, 0.5, 100.0, 5)).unwrap();
    m.set_nudge_guard(full_guard()).unwrap();
    let mut rng = Rng(11);
    for _ in 0..60 {
        let x = [rng.normal(), rng.normal()];
        m.step(&x, &[Some(x[0] + rng.normal())], 1.0, 1.0);
    }
    let mut s = m.state();
    if let ModelState::Robust(ref mut r) = s.model {
        r.nudge_guard.as_deref_mut().unwrap().df_eff.push(1.0);
    }
    assert!(Robust::restore(&s).is_err());

    let mut s2 = m.state();
    if let ModelState::Robust(ref mut r) = s2.model {
        r.nudge_guard.as_deref_mut().unwrap().ib_ratio[0] = -0.1;
    }
    assert!(Robust::restore(&s2).is_err());
}
