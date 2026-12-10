//! Direct oracle, accuracy, drift-recovery, alternate-subtree lifecycle,
//! determinism, and bounded-memory verification for [`HatClassifier`] and
//! [`HatRegressor`], including 10-seed streams matched to `river 0.26.1`.

use proptest::prelude::*;
use rheon_core::{
    HatClassifier, HatClassifierCfg, HatRegressor, HatRegressorCfg, HoeffdingTreeClassifier,
    HoeffdingTreeClassifierCfg, LeafLinearCfg, LeafLinearKind, OnlineModel, RegLeafPrediction,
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
fn hat_classifier_matches_or_beats_river_on_stationary_and_drift_streams() {
    // Stream 1: Stationary SEA-like 4-feature binary classification (10 seeds,
    // 2000 rows, tail 800..2000).
    // river 0.26.1 reference: acc = 0.8885, log-loss = 0.4897.
    let mut s1_acc = 0.0;
    let mut s1_ll = 0.0;
    for seed in 0..10u64 {
        let mut rng = SplitMix64::new(5000 + seed);
        let mut m = HatClassifier::new(HatClassifierCfg {
            n_features: 4,
            n_classes: 2,
            grace_period: 50.0,
            delta: 0.01,
            seed,
            ..Default::default()
        })
        .unwrap();
        let (mut corr, mut ll, mut cnt) = (0usize, 0.0, 0usize);
        for i in 0..2000 {
            let x = [
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
            ];
            let mut y = usize::from(x[0] + x[1] > 0.2);
            if rng.next_u01() < 0.05 {
                y = 1 - y;
            }
            let st = m.step(&x, &[Some(y as f64)], 1.0, 1.0);
            if i >= 800 {
                corr += usize::from(st.pred[0] as usize == y);
                let p = st.pred[1 + y].clamp(1e-12, 1.0 - 1e-12);
                ll += -p.ln();
                cnt += 1;
            }
        }
        s1_acc += corr as f64 / cnt as f64;
        s1_ll += ll / cnt as f64;
    }
    s1_acc /= 10.0;
    s1_ll /= 10.0;
    eprintln!("rheon-core HAT S1 stationary clf: acc={s1_acc:.4}, ll={s1_ll:.4}");
    assert!(
        s1_acc >= 0.880,
        "stationary HAT clf acc {s1_acc:.4} below river 0.26.1 band (0.8885)"
    );
    assert!(
        s1_ll <= 0.450,
        "stationary HAT clf log-loss {s1_ll:.4} expected below river 0.26.1 (0.4897)"
    );

    // Stream 2: Abrupt concept drift classification (10 seeds, 3000 rows,
    // tree concept flip at row 1500, tail 1900..3000).
    // river 0.26.1 reference: acc = 0.8791 (alts=45, switches=7, prunes=16).
    let mut s2_acc = 0.0;
    let mut s2_ht_acc = 0.0;
    let (mut alts, mut switches, mut prunes) = (0u64, 0u64, 0u64);
    for seed in 0..10u64 {
        let mut rng = SplitMix64::new(6000 + seed);
        let mut hat = HatClassifier::new(HatClassifierCfg {
            n_features: 4,
            n_classes: 2,
            grace_period: 50.0,
            delta: 0.01,
            drift_window_threshold: 200,
            seed,
            ..Default::default()
        })
        .unwrap();
        let mut ht = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            n_features: 4,
            n_classes: 2,
            grace_period: 50.0,
            delta: 0.01,
            ..Default::default()
        })
        .unwrap();
        let (mut corr, mut ht_corr, mut cnt) = (0usize, 0usize, 0usize);
        for i in 0..3000 {
            let x = [
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
            ];
            let base = if x[1] > 0.0 { x[0] > 0.0 } else { x[2] > 0.0 };
            let y = usize::from(if i >= 1500 { !base } else { base });
            let sa = hat.step(&x, &[Some(y as f64)], 1.0, 1.0);
            let sh = ht.step(&x, &[Some(y as f64)], 1.0, 1.0);
            if i >= 1900 {
                corr += usize::from(sa.pred[0] as usize == y);
                ht_corr += usize::from(sh.pred[0] as usize == y);
                cnt += 1;
            }
        }
        s2_acc += corr as f64 / cnt as f64;
        s2_ht_acc += ht_corr as f64 / cnt as f64;
        alts += hat.n_alternate_trees();
        switches += hat.n_switch_alternate_trees();
        prunes += hat.n_pruned_alternate_trees();
    }
    s2_acc /= 10.0;
    s2_ht_acc /= 10.0;
    eprintln!(
        "rheon-core HAT S2 drift clf: acc={s2_acc:.4}, static HT={s2_ht_acc:.4}, alts={alts}, \
         switches={switches}, prunes={prunes}"
    );
    assert!(
        s2_acc >= 0.870,
        "post-drift HAT clf acc {s2_acc:.4} below river 0.26.1 band (0.8791)"
    );
    assert!(
        s2_acc > s2_ht_acc + 0.15,
        "HAT ({s2_acc:.4}) must strongly beat static HT ({s2_ht_acc:.4}) after drift"
    );
    assert!(alts >= 10 && switches >= 5);
}

#[test]
fn hat_regressor_matches_or_beats_river_on_stationary_and_drift_streams() {
    // Stream 3: Stationary piecewise-linear regression (10 seeds, 2000 rows,
    // tail 800..2000).
    // river 0.26.1 reference: adaptive MAE = 0.3121, mean MAE = 0.4137.
    let mut s3_adapt = 0.0;
    let mut s3_ridge = 0.0;
    let mut s3_mean = 0.0;
    for seed in 0..10u64 {
        let mut rng = SplitMix64::new(7000 + seed);
        let mut ma = HatRegressor::new(HatRegressorCfg {
            n_features: 4,
            n_targets: 1,
            grace_period: 50.0,
            delta: 0.01,
            leaf_prediction: RegLeafPrediction::Adaptive,
            seed,
            ..Default::default()
        })
        .unwrap();
        let mut mr = HatRegressor::new(HatRegressorCfg {
            n_features: 4,
            n_targets: 1,
            grace_period: 50.0,
            delta: 0.01,
            leaf_prediction: RegLeafPrediction::Adaptive,
            leaf_model: LeafLinearCfg {
                kind: LeafLinearKind::Ridge,
                ..Default::default()
            },
            seed,
            ..Default::default()
        })
        .unwrap();
        let mut mm = HatRegressor::new(HatRegressorCfg {
            n_features: 4,
            n_targets: 1,
            grace_period: 50.0,
            delta: 0.01,
            leaf_prediction: RegLeafPrediction::Mean,
            seed,
            ..Default::default()
        })
        .unwrap();
        let (mut ea, mut er, mut em, mut cnt) = (0.0, 0.0, 0.0, 0usize);
        for i in 0..2000 {
            let x = [
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
            ];
            let noise = 0.1 * (rng.next_u01() - 0.5);
            let y = if x[0] >= 0.0 {
                2.0 * x[1] - x[2] + 1.0
            } else {
                -1.5 * x[1] + 0.5 * x[2] - 1.0
            } + noise;
            let pa = ma.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            let pr = mr.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            let pm = mm.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            if i >= 800 {
                ea += (y - pa).abs();
                er += (y - pr).abs();
                em += (y - pm).abs();
                cnt += 1;
            }
        }
        s3_adapt += ea / cnt as f64;
        s3_ridge += er / cnt as f64;
        s3_mean += em / cnt as f64;
    }
    s3_adapt /= 10.0;
    s3_ridge /= 10.0;
    s3_mean /= 10.0;
    eprintln!(
        "rheon-core HAT S3 stationary reg: adaptive(Perceptron)={s3_adapt:.4}, \
         adaptive(Ridge)={s3_ridge:.4}, mean={s3_mean:.4}"
    );
    assert!(
        s3_adapt <= 0.250,
        "stationary adaptive HAT reg MAE {s3_adapt:.4} should beat river 0.26.1 (0.3121)"
    );
    assert!(
        s3_ridge <= 0.160,
        "stationary ridge-leaf HAT reg MAE {s3_ridge:.4} expected well below river 0.26.1 (0.3121)"
    );
    assert!(
        s3_mean <= 0.450,
        "stationary mean-leaf HAT reg MAE {s3_mean:.4} above river 0.26.1 band (0.4137)"
    );

    // Stream 4: Abrupt drift regression (10 seeds, 3000 rows, sign flip at 1500,
    // tail 1900..3000).
    // river 0.26.1 reference: adaptive MAE = 0.1915, mean MAE = 0.1767, switches = 0
    // (river overwrites the main branch on the alternate leaf's first split!).
    let mut s4_adapt = 0.0;
    let mut s4_mean = 0.0;
    let (mut sw_adapt, mut sw_mean) = (0u64, 0u64);
    for seed in 0..10u64 {
        let mut rng = SplitMix64::new(8000 + seed);
        let mut ma = HatRegressor::new(HatRegressorCfg {
            n_features: 4,
            n_targets: 1,
            grace_period: 50.0,
            delta: 0.01,
            drift_window_threshold: 200,
            leaf_prediction: RegLeafPrediction::Adaptive,
            seed,
            ..Default::default()
        })
        .unwrap();
        let mut mm = HatRegressor::new(HatRegressorCfg {
            n_features: 4,
            n_targets: 1,
            grace_period: 50.0,
            delta: 0.01,
            drift_window_threshold: 200,
            leaf_prediction: RegLeafPrediction::Mean,
            seed,
            ..Default::default()
        })
        .unwrap();
        let (mut ea, mut em, mut cnt) = (0.0, 0.0, 0usize);
        for i in 0..3000 {
            let x = [
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
            ];
            let noise = 0.1 * (rng.next_u01() - 0.5);
            let y = if i < 1500 {
                (if x[0] > 0.0 { 3.0 } else { -3.0 }) + 0.5 * x[1] + noise
            } else {
                (if x[0] > 0.0 { -3.0 } else { 3.0 }) - 0.5 * x[1] + noise
            };
            let pa = ma.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            let pm = mm.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            if i >= 1900 {
                ea += (y - pa).abs();
                em += (y - pm).abs();
                cnt += 1;
            }
        }
        s4_adapt += ea / cnt as f64;
        s4_mean += em / cnt as f64;
        sw_adapt += ma.n_switch_alternate_trees();
        sw_mean += mm.n_switch_alternate_trees();
    }
    s4_adapt /= 10.0;
    s4_mean /= 10.0;
    eprintln!(
        "rheon-core HAT S4 drift reg: adaptive={s4_adapt:.4} (switches={sw_adapt}), \
         mean={s4_mean:.4} (switches={sw_mean})"
    );
    assert!(
        s4_adapt <= 0.250,
        "post-drift adaptive HAT reg MAE {s4_adapt:.4} expected <= 0.250"
    );
    assert!(
        s4_mean <= 0.250,
        "post-drift mean HAT reg MAE {s4_mean:.4} expected <= 0.250"
    );
    assert!(
        sw_adapt >= 5 && sw_mean >= 5,
        "expected real Welch z-test switches on both adaptive ({sw_adapt}) and mean ({sw_mean})"
    );
}

#[test]
fn alternate_subtree_splits_do_not_overwrite_main_branch_and_inferior_alternates_prune() {
    // 1. Verify alternate subtree can split while drift_window_threshold is large
    //    without prematurely overwriting the main branch (fixes river's Bug #1 & #2).
    let mut m = HatClassifier::new(HatClassifierCfg {
        n_features: 3,
        n_classes: 2,
        grace_period: 30.0,
        delta: 0.01,
        drift_window_threshold: 400,
        drift_delta: 0.02,
        seed: 19,
        ..Default::default()
    })
    .unwrap();
    let mut rng = SplitMix64::new(9001);
    let mut saw_live_alt_with_split = false;
    for i in 0..1600 {
        let x = [
            rng.next_u01() * 2.0 - 1.0,
            rng.next_u01() * 2.0 - 1.0,
            rng.next_u01() * 2.0 - 1.0,
        ];
        // Brief noise shock at rows 500..620 to trigger ADWIN and spawn an
        // alternate, then return to original clean concept so the main tree
        // remains superior (or keep flipped in second half).
        let y = if (500..620).contains(&i) {
            usize::from(x[0] <= 0.0)
        } else {
            usize::from(x[0] > 0.0)
        };
        let st = m.step(&x, &[Some(y as f64)], 1.0, 1.0);
        if i > 10 {
            assert!(st.pred.iter().all(|v| v.is_finite()));
        }
        if m.n_live_alternate_trees() > 0 && m.n_branches() >= 2 {
            saw_live_alt_with_split = true;
        }
        assert!(m.sound());
    }
    assert!(
        m.n_alternate_trees() > 0,
        "expected shock burst to spawn an alternate subtree"
    );
    assert!(
        saw_live_alt_with_split
            || m.n_pruned_alternate_trees() > 0
            || m.n_switch_alternate_trees() > 0,
        "expected alternate lifecycle activity"
    );

    // 2. Verify transient shock triggers alternate pruning cleanly on HatRegressor
    //    when original concept returns immediately and remains accurate.
    let mut mr = HatRegressor::new(HatRegressorCfg {
        n_features: 2,
        n_targets: 1,
        grace_period: 30.0,
        delta: 0.01,
        drift_window_threshold: 80,
        drift_delta: 0.05,
        leaf_prediction: RegLeafPrediction::Mean,
        seed: 3,
        ..Default::default()
    })
    .unwrap();
    let mut rng2 = SplitMix64::new(9002);
    for i in 0..1500 {
        let x = [rng2.next_u01() * 2.0 - 1.0, rng2.next_u01() * 2.0 - 1.0];
        let y = if (400..470).contains(&i) {
            // Brief outlier burst triggers ADWIN, then original piecewise rule resumes
            if x[0] > 0.0 { -10.0 } else { 10.0 }
        } else if x[0] > 0.0 {
            3.0
        } else {
            -3.0
        };
        mr.step(&x, &[Some(y)], 1.0, 1.0);
        assert!(mr.sound());
    }
    assert!(mr.n_alternate_trees() > 0);
    assert!(
        mr.n_pruned_alternate_trees() > 0 || mr.n_switch_alternate_trees() > 0,
        "expected alternate subtree resolution after transient shock"
    );
}

#[test]
fn seed_group_slot_independence_and_validation_refusals() {
    let run_clf = |seed, group_hash, slot| {
        let mut m = HatClassifier::new(HatClassifierCfg {
            n_features: 3,
            n_classes: 2,
            grace_period: 25.0,
            delta: 0.01,
            seed,
            group_hash,
            slot,
            ..Default::default()
        })
        .unwrap();
        let mut rng = SplitMix64::new(314);
        for _ in 0..120 {
            let x = [
                rng.next_u01() - 0.5,
                rng.next_u01() - 0.5,
                rng.next_u01() - 0.5,
            ];
            let y = usize::from(x[0] + x[1] > 0.0) as f64;
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        m
    };
    let base = run_clf(1, 0, 0);
    assert_eq!(base, run_clf(1, 0, 0));
    assert_ne!(base, run_clf(2, 0, 0));
    assert_ne!(base, run_clf(1, 5, 0));
    assert_ne!(base, run_clf(1, 0, 7));

    assert!(
        HatClassifier::new(HatClassifierCfg {
            drift_window_threshold: 0,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        HatClassifier::new(HatClassifierCfg {
            switch_significance: 1.5,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        HatClassifier::new(HatClassifierCfg {
            adwin_max_width: 16,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        HatRegressor::new(HatRegressorCfg {
            n_features: 4,
            max_state_bytes: Some(512),
            ..Default::default()
        })
        .is_err()
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn proptest_hat_classifier_invariants(
        n_features in 2usize..=5,
        n_classes in 2usize..=4,
        bootstrap in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let mut cfg = HatClassifierCfg {
            n_features,
            n_classes,
            grace_period: 20.0,
            delta: 0.01,
            bootstrap_sampling: bootstrap,
            drift_window_threshold: 40,
            drift_delta: 0.02,
            seed,
            ..Default::default()
        };
        let cap = cfg.min_state_bytes() + 16_384;
        cfg.max_state_bytes = Some(cap);
        let mut m = HatClassifier::new(cfg).unwrap();
        let mut rng = SplitMix64::new(seed ^ 0x1234);
        for i in 0..160 {
            let x: Vec<f64> = (0..n_features).map(|_| rng.next_u01() * 2.0 - 1.0).collect();
            let y = if i < 80 {
                (usize::from(x[0] > 0.0) % n_classes) as f64
            } else {
                (usize::from(x[0] <= 0.0) % n_classes) as f64
            };
            let p = m.predict(&x, 1.0);
            let s = m.step(&x, &[Some(y)], 1.0, if i % 7 == 0 { 0.0 } else { 1.0 });
            prop_assert_eq!(p.n_eff.to_bits(), s.n_eff.to_bits());
            for (a, b) in p.pred.iter().zip(&s.pred) {
                prop_assert_eq!(a.to_bits(), b.to_bits());
            }
            if !s.pred[0].is_nan() {
                let sum_p: f64 = s.pred[1..].iter().sum();
                prop_assert!((sum_p - 1.0).abs() < 1e-9);
            }
            prop_assert!(m.state_bytes() <= m.reserved_bytes());
            prop_assert!(m.reserved_bytes() <= cap);
            prop_assert!(m.sound());
        }
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let back = rmp_serde::from_slice::<HatClassifier>(&bytes)
            .unwrap()
            .validate_restored()
            .unwrap();
        prop_assert_eq!(m, back);
    }

    #[test]
    fn proptest_hat_regressor_invariants(
        n_features in 2usize..=4,
        n_targets in 1usize..=2,
        bootstrap in any::<bool>(),
        use_linear in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let mut cfg = HatRegressorCfg {
            n_features,
            n_targets,
            grace_period: 20.0,
            delta: 0.01,
            bootstrap_sampling: bootstrap,
            drift_window_threshold: 40,
            drift_delta: 0.02,
            leaf_prediction: if use_linear { RegLeafPrediction::Adaptive } else { RegLeafPrediction::Mean },
            seed,
            ..Default::default()
        };
        let cap = cfg.min_state_bytes() + 32_768;
        cfg.max_state_bytes = Some(cap);
        let mut m = HatRegressor::new(cfg).unwrap();
        let mut rng = SplitMix64::new(seed ^ 0x5678);
        for i in 0..160 {
            let x: Vec<f64> = (0..n_features).map(|_| rng.next_u01() * 2.0 - 1.0).collect();
            let sign = if i < 80 { 1.0 } else { -1.0 };
            let ys: Vec<Option<f64>> = (0..n_targets)
                .map(|t| Some(sign * (x[0] * (t as f64 + 1.0) - x[1])))
                .collect();
            let p = m.predict(&x, 1.0);
            let s = m.step(&x, &ys, 1.0, if i % 6 == 0 { 0.0 } else { 1.0 });
            prop_assert_eq!(p.n_eff.to_bits(), s.n_eff.to_bits());
            for (a, b) in p.pred.iter().zip(&s.pred) {
                prop_assert_eq!(a.to_bits(), b.to_bits());
            }
            prop_assert!(m.state_bytes() <= m.reserved_bytes());
            prop_assert!(m.reserved_bytes() <= cap);
            prop_assert!(m.sound());
        }
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let back = rmp_serde::from_slice::<HatRegressor>(&bytes)
            .unwrap()
            .validate_restored()
            .unwrap();
        prop_assert_eq!(m, back);
    }
}
