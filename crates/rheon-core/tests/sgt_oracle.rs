//! Direct oracle, accuracy, mathematical parity, and bounded-memory
//! verification for [`SgtClassifier`] and [`SgtRegressor`], including 10-seed
//! streams compared against `river 0.26.1` (`SGTClassifier`, `SGTRegressor`)
//! and independent longhand Gouk et al. (2019) equations.

use proptest::prelude::*;
use rheon_core::{
    GradHessStats, OnlineModel, SgtClassifier, SgtClassifierCfg, SgtRegressor, SgtRegressorCfg,
    sgt_obs_reserve,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u01(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut t = self.0;
        t = (t ^ (t >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        t = (t ^ (t >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        t ^= t >> 31;
        ((t >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

#[test]
fn grad_hess_stats_and_chan_merge_match_exact_sample_moments() {
    // Tier 2 deterministic component parity: verify weighted Welford,
    // Chan-Pebay disjoint merge, and delta-loss mean/variance against direct
    // two-pass sample equations to < 1e-12.
    let mut rng = SplitMix64::new(619_001);
    let mut pts_a = Vec::new();
    let mut pts_b = Vec::new();
    let mut a = GradHessStats::default();
    let mut b = GradHessStats::default();
    let mut all = GradHessStats::default();

    for i in 0..80 {
        let g = rng.next_u01() * 4.0 - 2.0;
        let h = 0.05 + rng.next_u01() * 0.95;
        let w = 0.2 + rng.next_u01() * 2.5;
        all.update(g, h, w);
        if i < 35 {
            a.update(g, h, w);
            pts_a.push((g, h, w));
        } else {
            b.update(g, h, w);
            pts_b.push((g, h, w));
        }
    }
    let merged = a.merge(b);
    assert!((merged.n - all.n).abs() < 1e-12);
    assert!((merged.g_mean - all.g_mean).abs() < 1e-13);
    assert!((merged.h_mean - all.h_mean).abs() < 1e-13);
    for (m, o) in [
        (merged.g_mean2, all.g_mean2),
        (merged.h_mean2, all.h_mean2),
        (merged.g_var2, all.g_var2),
        (merged.h_var2, all.h_var2),
        (merged.gh_cov2, all.gh_cov2),
    ] {
        assert!((m - o).abs() < 1e-13, "{m} {o}");
    }

    assert!((merged.w2 - all.w2).abs() < 1e-11);

    // Direct two-pass sums over the rows, side by side: the leaf's Newton step
    // (Gouk et al. Eq. 5), the mean loss change of a change of step, and the
    // F statistic of its slope, whose variance is the rows' own w^2 (d - mean)^2.
    let g_bar = |p: &[(f64, f64, f64)]| {
        p.iter().map(|r| r.0 * r.2).sum::<f64>() / p.iter().map(|r| r.2).sum::<f64>()
    };
    let h_bar = |p: &[(f64, f64, f64)]| {
        p.iter().map(|r| r.1 * r.2).sum::<f64>() / p.iter().map(|r| r.2).sum::<f64>()
    };
    let pts: Vec<_> = pts_a.iter().chain(&pts_b).copied().collect();
    let v0 = -g_bar(&pts) / (h_bar(&pts) + 0.1);
    assert!((merged.delta_pred(0.1) - v0).abs() < 1e-14);
    let w_tot: f64 = pts.iter().map(|p| p.2).sum();
    let w2_tot: f64 = pts.iter().map(|p| p.2 * p.2).sum();
    let n = w_tot * w_tot / w2_tot;
    assert!((merged.kish_n() - n).abs() < 1e-10);

    for (sides, stats) in [
        (vec![&pts], vec![merged]),
        (vec![&pts_a, &pts_b], vec![a, b]),
    ] {
        let u = if sides.len() == 1 { 0.0 } else { v0 };
        let steps: Vec<f64> = sides.iter().map(|p| -g_bar(p) / (h_bar(p) + 0.1)).collect();
        for ((p, v), st) in sides.iter().zip(&steps).zip(&stats) {
            let w: f64 = p.iter().map(|r| r.2).sum();
            let want = p
                .iter()
                .map(|&(g, h, w)| w * ((v * g + 0.5 * v * v * h) - (u * g + 0.5 * u * u * h)))
                .sum::<f64>()
                / w;
            assert!((st.loss_change(*v, u, 0.1) - want).abs() < 1e-13);
        }
        // d = (v - u)(g + u h) on every row.
        let d: Vec<Vec<(f64, f64)>> = sides
            .iter()
            .zip(&steps)
            .map(|(p, v)| {
                p.iter()
                    .map(|&(g, h, w)| ((v - u) * (g + u * h), w))
                    .collect()
            })
            .collect();
        let mean = d.iter().flatten().map(|r| r.0 * r.1).sum::<f64>() / w_tot;
        // Each row's own squared weight on its own squared deviation.
        let var = d
            .iter()
            .flatten()
            .map(|r| (r.1 * (r.0 - mean)).powi(2))
            .sum::<f64>()
            / (w_tot * w_tot * (1.0 - 1.0 / n));
        let with_steps: Vec<_> = stats.iter().copied().zip(steps).collect();
        let (got_mean, got_f) = GradHessStats::slope_f(&with_steps, u).unwrap();
        assert!((got_mean - mean).abs() < 1e-14, "{got_mean} {mean}");
        let want_f = mean * mean / var;
        assert!((got_f - want_f).abs() < 1e-11 * want_f, "{got_f} {want_f}");
    }
}

#[test]
fn sgt_classifier_beats_bugged_river_and_learns_multiclass_softmax() {
    // S1: Binary tree-structured classification (10 seeds, 2000 rows, tail 500..2000,
    // 5% label noise).
    // river 0.26.1 SGTClassifier (with double-sigmoid + left_dlms += + quadratic
    // reset bugs): acc = 0.7418, ll = 0.9818.
    let mut s1_acc = 0.0;
    let mut s1_ll = 0.0;
    let mut s1_splits = 0u64;
    for seed in 0..10u64 {
        let mut rng = SplitMix64::new(1900 + seed);
        let mut m = SgtClassifier::new(SgtClassifierCfg {
            n_features: 4,
            n_classes: 2,
            delta: 0.01,
            grace_period: 50.0,
            lambda_value: 0.1,
            gamma: 1.0,
            radius: Some(0.25),
            std_prop: 0.25,
            ..Default::default()
        })
        .unwrap();
        let (mut c, mut l, mut n) = (0usize, 0.0, 0usize);
        for i in 0..2000 {
            let x = [
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
            ];
            let mut y = usize::from((x[0] > 0.0 && x[1] > -0.3) || (x[0] <= 0.0 && x[2] > 0.3));
            if rng.next_u01() < 0.05 {
                y = 1 - y;
            }
            let st = m.step(&x, &[Some(y as f64)], 1.0, 1.0);
            if i >= 500 {
                c += usize::from(st.pred[0] as usize == y);
                let py = st.pred[1 + y].clamp(1e-12, 1.0 - 1e-12);
                l += -py.ln();
                n += 1;
            }
        }
        s1_acc += c as f64 / n as f64;
        s1_ll += l / n as f64;
        s1_splits += m.n_splits();
    }
    s1_acc /= 10.0;
    s1_ll /= 10.0;
    eprintln!(
        "rheon-core SGT S1 binary clf: acc={s1_acc:.4}, ll={s1_ll:.4}, total_splits={s1_splits}"
    );
    assert!(
        s1_acc >= 0.890,
        "binary SGT acc {s1_acc:.4} should strongly beat bugged river (0.7418)"
    );
    assert!(
        s1_ll <= 0.330,
        "binary SGT ll {s1_ll:.4} should strongly beat bugged river (0.9818)"
    );
    assert!(s1_splits >= 20);

    // S2: 3-class softmax SGT (10 seeds, 2500 rows, tail 800..2500).
    let mut s2_acc = 0.0;
    let mut s2_ll = 0.0;
    for seed in 0..10u64 {
        let mut rng = SplitMix64::new(2900 + seed);
        let mut m = SgtClassifier::new(SgtClassifierCfg {
            n_features: 3,
            n_classes: 3,
            delta: 0.01,
            grace_period: 50.0,
            lambda_value: 0.1,
            gamma: 0.5,
            radius: Some(0.25),
            std_prop: 0.25,
            ..Default::default()
        })
        .unwrap();
        let (mut c, mut l, mut n) = (0usize, 0.0, 0usize);
        for i in 0..2500 {
            let x = [
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
            ];
            let y = if x[0] < -0.35 {
                0
            } else if x[1] < 0.0 {
                1
            } else {
                2
            };
            let st = m.step(&x, &[Some(y as f64)], 1.0, 1.0);
            if i >= 800 {
                let psum: f64 = st.pred[1..].iter().sum();
                assert!((psum - 1.0).abs() < 1e-12);
                c += usize::from(st.pred[0] as usize == y);
                let py = st.pred[1 + y].clamp(1e-12, 1.0 - 1e-12);
                l += -py.ln();
                n += 1;
            }
        }
        s2_acc += c as f64 / n as f64;
        s2_ll += l / n as f64;
    }
    s2_acc /= 10.0;
    s2_ll /= 10.0;
    eprintln!("rheon-core SGT S2 3-class softmax clf: acc={s2_acc:.4}, ll={s2_ll:.4}");
    assert!(s2_acc >= 0.900, "3-class SGT acc {s2_acc:.4} too low");
    assert!(s2_ll <= 0.320, "3-class SGT ll {s2_ll:.4} too high");
}

#[test]
fn sgt_regressor_matches_river_and_learns_multitarget_nonlinear() {
    // S3: Piecewise-constant 4-region regression (10 seeds, 2000 rows, tail 500..2000).
    // river 0.26.1 SGTRegressor reference: MAE = 0.0537 (Bayes noise floor = 0.050).
    let mut s3_mae = 0.0;
    let mut s3_splits = 0u64;
    for seed in 0..10u64 {
        let mut rng = SplitMix64::new(3900 + seed);
        let mut m = SgtRegressor::new(SgtRegressorCfg {
            n_features: 3,
            n_targets: 1,
            delta: 0.01,
            grace_period: 50.0,
            lambda_value: 0.1,
            gamma: 0.5,
            radius: Some(0.25),
            std_prop: 0.25,
            ..Default::default()
        })
        .unwrap();
        let (mut e, mut n) = (0.0, 0usize);
        for i in 0..2000 {
            let x = [
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
            ];
            let base = if x[0] > 0.0 {
                if x[1] > 0.0 { 3.0 } else { 1.0 }
            } else if x[2] > 0.0 {
                -1.0
            } else {
                -3.0
            };
            let y = base + 0.2 * (rng.next_u01() - 0.5);
            let p = m.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            if i >= 500 {
                e += (y - p).abs();
                n += 1;
            }
        }
        s3_mae += e / n as f64;
        s3_splits += m.n_splits();
    }
    s3_mae /= 10.0;
    eprintln!("rheon-core SGT S3 piecewise reg: MAE={s3_mae:.4}, total_splits={s3_splits}");
    assert!(
        s3_mae <= 0.075,
        "S3 piecewise SGT MAE {s3_mae:.4} above river band (0.0537)"
    );
    assert!(s3_splits >= 25);

    // S4: Multi-target smooth nonlinear regression (5 seeds, 2500 rows, tail 1000..2500).
    // river 0.26.1 reference: MAE0 = 0.0947, MAE1 = 0.1926.
    let (mut mae0, mut mae1) = (0.0, 0.0);
    for seed in 0..5u64 {
        let mut rng = SplitMix64::new(4900 + seed);
        let mut m = SgtRegressor::new(SgtRegressorCfg {
            n_features: 2,
            n_targets: 2,
            delta: 0.01,
            grace_period: 40.0,
            lambda_value: 0.1,
            gamma: 0.1,
            radius: Some(0.2),
            std_prop: 0.25,
            ..Default::default()
        })
        .unwrap();
        let (mut e0, mut e1, mut n) = (0.0, 0.0, 0usize);
        for i in 0..2500 {
            let x = [rng.next_u01() * 2.0 - 1.0, rng.next_u01() * 2.0 - 1.0];
            let y0 = (std::f64::consts::PI * x[0]).sin();
            let y1 = 1.5 * x[0] * x[0] - x[1] + 0.5 * x[0] * x[1];
            let st = m.step(&x, &[Some(y0), Some(y1)], 1.0, 1.0);
            if i >= 1000 {
                e0 += (y0 - st.pred[0]).abs();
                e1 += (y1 - st.pred[1]).abs();
                n += 1;
            }
        }
        mae0 += e0 / n as f64;
        mae1 += e1 / n as f64;
    }
    mae0 /= 5.0;
    mae1 /= 5.0;
    eprintln!("rheon-core SGT S4 multi-target nonlinear reg: MAE0={mae0:.4}, MAE1={mae1:.4}");
    assert!(
        mae0 <= 0.100,
        "S4 sin MAE {mae0:.4} above river band (0.0947)"
    );
    assert!(
        mae1 <= 0.200,
        "S4 nonlinear MAE {mae1:.4} above river band (0.1926)"
    );
}

#[test]
fn sgt_validation_and_tight_memory_cap_deactivation() {
    assert!(
        SgtClassifier::new(SgtClassifierCfg {
            n_features: 0,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        SgtClassifier::new(SgtClassifierCfg {
            n_classes: 1,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        SgtClassifier::new(SgtClassifierCfg {
            delta: 0.0,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        SgtClassifier::new(SgtClassifierCfg {
            grace_period: 0.0,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        SgtClassifier::new(SgtClassifierCfg {
            lambda_value: -0.1,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        SgtClassifier::new(SgtClassifierCfg {
            gamma: -1.0,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        SgtClassifier::new(SgtClassifierCfg {
            radius: Some(0.0),
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        SgtClassifier::new(SgtClassifierCfg {
            std_prop: -0.1,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        SgtClassifier::new(SgtClassifierCfg {
            max_bins: 1,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        SgtClassifier::new(SgtClassifierCfg {
            max_state_bytes: Some(100),
            ..Default::default()
        })
        .is_err()
    );

    assert!(
        SgtRegressor::new(SgtRegressorCfg {
            n_targets: 0,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        SgtRegressor::new(SgtRegressorCfg {
            init_pred: Some(f64::NAN),
            ..Default::default()
        })
        .is_err()
    );

    // Tight memory cap: allow room for ~2 active leaves; tree grows, deactivates
    // excess observers cleanly, never exceeds cap, and stays sound.
    let mut cfg = SgtRegressorCfg {
        n_features: 4,
        n_targets: 1,
        grace_period: 20.0,
        delta: 0.05,
        gamma: 0.05,
        radius: Some(0.25),
        max_bins: 16,
        ..Default::default()
    };
    let cap = cfg.min_state_bytes() + sgt_obs_reserve(4, 16, false) + 2048;
    cfg.max_state_bytes = Some(cap);
    let mut m = SgtRegressor::new(cfg).unwrap();
    let mut rng = SplitMix64::new(888);
    for _ in 0..1000 {
        let x = [
            rng.next_u01() * 2.0 - 1.0,
            rng.next_u01() * 2.0 - 1.0,
            rng.next_u01() * 2.0 - 1.0,
            rng.next_u01() * 2.0 - 1.0,
        ];
        let y = 3.0 * x[0] - 2.0 * x[1] + x[2];
        m.step(&x, &[Some(y)], 1.0, 1.0);
        assert!(m.state_bytes() <= m.reserved_bytes());
        assert!(
            m.reserved_bytes() <= cap,
            "reserved {} > cap {cap}",
            m.reserved_bytes()
        );
        assert!(m.sound());
    }
    assert!(m.n_splits() > 0);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn proptest_sgt_classifier_contracts(
        k in 1usize..=4,
        c in 2usize..=4,
        gp in 10.0f64..40.0,
        rows in prop::collection::vec((prop::collection::vec(-5.0f64..5.0, 4), 0usize..4, 0.0f64..3.0), 15..70),
    ) {
        let cfg = SgtClassifierCfg {
            n_features: k,
            n_classes: c,
            grace_period: gp,
            delta: 0.05,
            gamma: 0.2,
            max_bins: 16,
            ..Default::default()
        };
        let mut m = SgtClassifier::new(cfg).unwrap();
        for (xv, cls, w) in rows {
            let x = &xv[..k];
            let y = (cls % c) as f64;
            let p = m.predict(x, 1.0);
            let s = m.step(x, &[Some(y)], 1.0, w);
            prop_assert_eq!(p.n_eff.to_bits(), s.n_eff.to_bits());
            for (a, b) in p.pred.iter().zip(&s.pred) {
                prop_assert_eq!(a.to_bits(), b.to_bits());
            }
            if s.pred[0].is_finite() {
                let sum: f64 = s.pred[1..].iter().sum();
                prop_assert!((sum - 1.0).abs() < 1e-11);
                prop_assert!(s.pred[1..].iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));
            }
            prop_assert!(m.state_bytes() <= m.reserved_bytes());
            prop_assert!(m.reserved_bytes() <= m.cfg().cap());
        }
        prop_assert!(m.sound());
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let back = rmp_serde::from_slice::<SgtClassifier>(&bytes)
            .unwrap()
            .validate_restored()
            .unwrap();
        prop_assert_eq!(m, back);
    }

    #[test]
    fn proptest_sgt_regressor_contracts(
        k in 1usize..=4,
        t in 1usize..=3,
        gp in 10.0f64..40.0,
        rows in prop::collection::vec((prop::collection::vec(-5.0f64..5.0, 4), prop::collection::vec(-20.0f64..20.0, 3), 0.0f64..3.0), 15..70),
    ) {
        let cfg = SgtRegressorCfg {
            n_features: k,
            n_targets: t,
            grace_period: gp,
            delta: 0.05,
            gamma: 0.2,
            max_bins: 16,
            ..Default::default()
        };
        let mut m = SgtRegressor::new(cfg).unwrap();
        for (xv, yv, w) in rows {
            let x = &xv[..k];
            let y: Vec<Option<f64>> = yv[..t].iter().copied().map(Some).collect();
            let p = m.predict(x, 1.0);
            let s = m.step(x, &y, 1.0, w);
            prop_assert_eq!(p.n_eff.to_bits(), s.n_eff.to_bits());
            for (a, b) in p.pred.iter().zip(&s.pred) {
                prop_assert_eq!(a.to_bits(), b.to_bits());
            }
            prop_assert!(m.state_bytes() <= m.reserved_bytes());
            prop_assert!(m.reserved_bytes() <= m.cfg().cap());
        }
        prop_assert!(m.sound());
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let back = rmp_serde::from_slice::<SgtRegressor>(&bytes)
            .unwrap()
            .validate_restored()
            .unwrap();
        prop_assert_eq!(m, back);
    }
}
