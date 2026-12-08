//! Direct oracle, accuracy, drift-recovery, determinism, and bounded-memory
//! verification for [`ArfClassifier`] and [`ArfRegressor`], including 10-seed
//! streams matched to `river 0.26.1` (`ARFClassifier` and `ARFRegressor`).

use proptest::prelude::*;
use rheon_core::{
    ArfAggregation, ArfClassifier, ArfClassifierCfg, ArfMaxFeatures, ArfRegressor, ArfRegressorCfg,
    HoeffdingTreeClassifier, HoeffdingTreeClassifierCfg, LeafLinearCfg, LeafLinearKind,
    OnlineModel, RegLeafPrediction,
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
fn arf_classifier_matches_river_on_stationary_and_abrupt_drift_streams() {
    // Stream 1: Stationary SEA-like 4-feature binary classification (10 seeds,
    // 1500 rows, tail 500..1500).
    // river 0.26.1 reference: acc = 0.9039 (min 0.8910), log-loss = 0.3312.
    let mut s1_acc = 0.0;
    let mut s1_ll = 0.0;
    let mut s1_min = 1.0_f64;
    for seed in 0..10u64 {
        let mut rng = SplitMix64::new(1000 + seed);
        let cfg = ArfClassifierCfg {
            n_features: 4,
            n_classes: 2,
            n_models: 10,
            grace_period: 50.0,
            delta: 0.01,
            seed,
            ..Default::default()
        };
        let mut m = ArfClassifier::new(cfg).unwrap();
        let mut corr = 0usize;
        let mut ll = 0.0;
        let mut cnt = 0usize;
        for i in 0..1500 {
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
            if i >= 500 {
                let pred = st.pred[0] as usize;
                corr += usize::from(pred == y);
                let p = st.pred[1 + y].clamp(1e-12, 1.0 - 1e-12);
                ll += -p.ln();
                cnt += 1;
            }
        }
        let a = corr as f64 / cnt as f64;
        s1_min = s1_min.min(a);
        s1_acc += a;
        s1_ll += ll / cnt as f64;
    }
    s1_acc /= 10.0;
    s1_ll /= 10.0;
    eprintln!("rheon-core ARF S1 stationary clf: acc={s1_acc:.4} (min={s1_min:.4}), ll={s1_ll:.4}");
    // Match river 0.26.1 (acc=0.9039, ll=0.3312) within tight tolerance.
    assert!(
        s1_acc >= 0.890,
        "stationary ARF accuracy {s1_acc:.4} below river 0.26.1 band (0.9039)"
    );
    assert!(
        s1_ll <= 0.360,
        "stationary ARF log-loss {s1_ll:.4} above river 0.26.1 band (0.3312)"
    );

    // Stream 2: Abrupt concept drift classification (10 seeds, 2000 rows,
    // complete concept reversal at row 1000, tail 1200..2000).
    // river 0.26.1 reference: ARF acc = 0.9451 (min 0.9375), static HT = 0.6531.
    let mut s2_acc = 0.0;
    let mut s2_ht_acc = 0.0;
    let mut s2_min = 1.0_f64;
    let mut total_drifts = 0u64;
    let mut total_warnings = 0u64;
    for seed in 0..10u64 {
        let mut rng = SplitMix64::new(2000 + seed);
        let mut arf = ArfClassifier::new(ArfClassifierCfg {
            n_features: 4,
            n_classes: 2,
            n_models: 10,
            grace_period: 50.0,
            delta: 0.01,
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
        let mut corr = 0usize;
        let mut ht_corr = 0usize;
        let mut cnt = 0usize;
        for i in 0..2000 {
            let x = [
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
            ];
            let base = x[0] + x[1] > 0.0;
            let y = usize::from(if i >= 1000 { !base } else { base });
            let sa = arf.step(&x, &[Some(y as f64)], 1.0, 1.0);
            let sh = ht.step(&x, &[Some(y as f64)], 1.0, 1.0);
            if i >= 1200 {
                corr += usize::from(sa.pred[0] as usize == y);
                ht_corr += usize::from(sh.pred[0] as usize == y);
                cnt += 1;
            }
        }
        let a = corr as f64 / cnt as f64;
        s2_min = s2_min.min(a);
        s2_acc += a;
        s2_ht_acc += ht_corr as f64 / cnt as f64;
        total_drifts += arf.n_drifts_detected();
        total_warnings += arf.n_warnings_detected();
    }
    s2_acc /= 10.0;
    s2_ht_acc /= 10.0;
    eprintln!(
        "rheon-core ARF S2 drift clf: acc={s2_acc:.4} (min={s2_min:.4}), static HT={s2_ht_acc:.4}, \
         warnings={total_warnings}, drifts={total_drifts}"
    );
    assert!(
        s2_acc >= 0.920,
        "post-drift ARF accuracy {s2_acc:.4} below river 0.26.1 band (0.9451)"
    );
    assert!(
        s2_acc > s2_ht_acc + 0.15,
        "ARF ({s2_acc:.4}) must strongly beat static HT ({s2_ht_acc:.4}) after abrupt drift"
    );
    assert!(total_drifts >= 50 && total_warnings >= 50);
}

#[test]
fn arf_regressor_matches_or_beats_river_on_stationary_and_drift_streams() {
    // Stream 3: Stationary piecewise-linear regression (10 seeds, 1500 rows,
    // tail 500..1500).
    // river 0.26.1 reference: adaptive MAE = 0.2593, mean MAE = 0.3592.
    let mut s3_adapt = 0.0;
    let mut s3_ridge = 0.0;
    let mut s3_mean = 0.0;
    for seed in 0..10u64 {
        let mut rng = SplitMix64::new(3000 + seed);
        let mut ma = ArfRegressor::new(ArfRegressorCfg {
            n_features: 4,
            n_targets: 1,
            n_models: 10,
            aggregation: ArfAggregation::Median,
            leaf_prediction: RegLeafPrediction::Adaptive,
            grace_period: 50.0,
            delta: 0.01,
            seed,
            ..Default::default()
        })
        .unwrap();
        let mut mr = ArfRegressor::new(ArfRegressorCfg {
            n_features: 4,
            n_targets: 1,
            n_models: 10,
            aggregation: ArfAggregation::Median,
            leaf_prediction: RegLeafPrediction::Adaptive,
            leaf_model: LeafLinearCfg {
                kind: LeafLinearKind::Ridge,
                ..Default::default()
            },
            grace_period: 50.0,
            delta: 0.01,
            seed,
            ..Default::default()
        })
        .unwrap();
        let mut mm = ArfRegressor::new(ArfRegressorCfg {
            n_features: 4,
            n_targets: 1,
            n_models: 10,
            aggregation: ArfAggregation::Median,
            leaf_prediction: RegLeafPrediction::Mean,
            grace_period: 50.0,
            delta: 0.01,
            seed,
            ..Default::default()
        })
        .unwrap();
        let (mut ea, mut er, mut em, mut cnt) = (0.0, 0.0, 0.0, 0usize);
        for i in 0..1500 {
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
            if i >= 500 {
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
        "rheon-core ARF S3 stationary reg: adaptive(Perceptron)={s3_adapt:.4}, \
         adaptive(Ridge)={s3_ridge:.4}, mean={s3_mean:.4}"
    );
    // Match or beat river 0.26.1 (adaptive=0.2593, mean=0.3592).
    assert!(
        s3_adapt <= 0.280,
        "adaptive ARF MAE {s3_adapt:.4} above river 0.26.1 band (0.2593)"
    );
    assert!(
        s3_ridge <= 0.200,
        "ridge-leaf ARF MAE {s3_ridge:.4} expected well below river 0.26.1 (0.2593)"
    );
    assert!(
        s3_mean <= 0.420,
        "mean-leaf ARF MAE {s3_mean:.4} above river 0.26.1 band (0.3592)"
    );

    // Stream 4: Abrupt drift regression (10 seeds, 2000 rows, sign flip at 1000,
    // tail 1300..2000).
    // river 0.26.1 reference: adaptive MAE = 0.6120, mean MAE = 2.5112
    // (river's empirical-rule residual normalizer misses the zero-mean symmetric
    // sign flip on mean leaves, while scale-free Window ADWIN on |y - y_hat|
    // catches it immediately).
    let mut s4_adapt = 0.0;
    let mut s4_mean = 0.0;
    let mut s4_drifts_adapt = 0u64;
    let mut s4_drifts_mean = 0u64;
    for seed in 0..10u64 {
        let mut rng = SplitMix64::new(4000 + seed);
        let mut ma = ArfRegressor::new(ArfRegressorCfg {
            n_features: 4,
            n_targets: 1,
            n_models: 10,
            aggregation: ArfAggregation::Median,
            leaf_prediction: RegLeafPrediction::Adaptive,
            grace_period: 50.0,
            delta: 0.01,
            seed,
            ..Default::default()
        })
        .unwrap();
        let mut mm = ArfRegressor::new(ArfRegressorCfg {
            n_features: 4,
            n_targets: 1,
            n_models: 10,
            aggregation: ArfAggregation::Median,
            leaf_prediction: RegLeafPrediction::Mean,
            grace_period: 50.0,
            delta: 0.01,
            seed,
            ..Default::default()
        })
        .unwrap();
        let (mut ea, mut em, mut cnt) = (0.0, 0.0, 0usize);
        for i in 0..2000 {
            let x = [
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
            ];
            let noise = 0.1 * (rng.next_u01() - 0.5);
            let y = if i < 1000 {
                (if x[0] > 0.0 { 3.0 } else { -3.0 }) + 0.5 * x[1] + noise
            } else {
                (if x[0] > 0.0 { -3.0 } else { 3.0 }) - 0.5 * x[1] + noise
            };
            let pa = ma.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            let pm = mm.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            if i >= 1300 {
                ea += (y - pa).abs();
                em += (y - pm).abs();
                cnt += 1;
            }
        }
        s4_adapt += ea / cnt as f64;
        s4_mean += em / cnt as f64;
        s4_drifts_adapt += ma.n_drifts_detected();
        s4_drifts_mean += mm.n_drifts_detected();
    }
    s4_adapt /= 10.0;
    s4_mean /= 10.0;
    eprintln!(
        "rheon-core ARF S4 drift reg: adaptive={s4_adapt:.4} (drifts={s4_drifts_adapt}), \
         mean={s4_mean:.4} (drifts={s4_drifts_mean})"
    );
    assert!(
        s4_adapt <= 0.500,
        "post-drift adaptive ARF MAE {s4_adapt:.4} should beat river 0.26.1 (0.6120)"
    );
    assert!(
        s4_mean <= 0.650,
        "post-drift mean ARF MAE {s4_mean:.4} should strongly beat river 0.26.1 (2.5112)"
    );
    assert!(s4_drifts_adapt >= 50 && s4_drifts_mean >= 50);
}

#[test]
fn seed_group_slot_independence_and_validation_refusals() {
    let make_clf = |seed, group_hash, slot| {
        let mut m = ArfClassifier::new(ArfClassifierCfg {
            n_features: 5,
            n_classes: 2,
            n_models: 4,
            grace_period: 20.0,
            seed,
            group_hash,
            slot,
            ..Default::default()
        })
        .unwrap();
        let mut rng = SplitMix64::new(77);
        for _ in 0..80 {
            let x = [
                rng.next_u01() - 0.5,
                rng.next_u01() - 0.5,
                rng.next_u01() - 0.5,
                rng.next_u01() - 0.5,
                rng.next_u01() - 0.5,
            ];
            let y = usize::from(x[0] + x[1] > 0.0) as f64;
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        m
    };
    let base = make_clf(1, 0, 0);
    assert_eq!(
        base,
        make_clf(1, 0, 0),
        "same coordinates must match bit for bit"
    );
    assert_ne!(base, make_clf(2, 0, 0), "different seed must diverge");
    assert_ne!(base, make_clf(1, 9, 0), "different group_hash must diverge");
    assert_ne!(base, make_clf(1, 0, 3), "different slot must diverge");

    // Validation refusals.
    assert!(
        ArfClassifier::new(ArfClassifierCfg {
            n_models: 0,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        ArfClassifier::new(ArfClassifierCfg {
            drift_delta: Some(0.05),
            warning_delta: Some(0.01),
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        ArfClassifier::new(ArfClassifierCfg {
            adwin_max_width: 16,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        ArfClassifier::new(ArfClassifierCfg {
            n_features: 2,
            max_features: ArfMaxFeatures::Count(5),
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        ArfRegressor::new(ArfRegressorCfg {
            n_features: 4,
            n_models: 10,
            max_state_bytes: Some(1024),
            ..Default::default()
        })
        .is_err()
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn proptest_arf_classifier_invariants(
        n_features in 2usize..=6,
        n_classes in 2usize..=4,
        n_models in 2usize..=5,
        seed in any::<u64>(),
        weighted_vote in any::<bool>(),
        use_detectors in any::<bool>(),
    ) {
        let mut cfg = ArfClassifierCfg {
            n_features,
            n_classes,
            n_models,
            weighted_vote,
            drift_delta: use_detectors.then_some(0.005),
            warning_delta: use_detectors.then_some(0.02),
            grace_period: 15.0,
            seed,
            ..Default::default()
        };
        let cap = cfg.min_state_bytes() + 4096;
        cfg.max_state_bytes = Some(cap);
        let mut m = ArfClassifier::new(cfg).unwrap();
        let mut rng = SplitMix64::new(seed ^ 0x55AA);
        for i in 0..90 {
            let x: Vec<f64> = (0..n_features).map(|_| rng.next_u01() * 2.0 - 1.0).collect();
            let y = (i % n_classes) as f64;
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
        }
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let back = rmp_serde::from_slice::<ArfClassifier>(&bytes)
            .unwrap()
            .validate_restored()
            .unwrap();
        prop_assert_eq!(m, back);
    }

    #[test]
    fn proptest_arf_regressor_invariants(
        n_features in 2usize..=5,
        n_targets in 1usize..=2,
        n_models in 2usize..=4,
        seed in any::<u64>(),
        use_mean_agg in any::<bool>(),
        weighted_vote in any::<bool>(),
        use_linear in any::<bool>(),
    ) {
        let mut cfg = ArfRegressorCfg {
            n_features,
            n_targets,
            n_models,
            aggregation: if use_mean_agg { ArfAggregation::Mean } else { ArfAggregation::Median },
            weighted_vote,
            leaf_prediction: if use_linear { RegLeafPrediction::Adaptive } else { RegLeafPrediction::Mean },
            grace_period: 15.0,
            seed,
            ..Default::default()
        };
        let cap = cfg.min_state_bytes() + 8192;
        cfg.max_state_bytes = Some(cap);
        let mut m = ArfRegressor::new(cfg).unwrap();
        let mut rng = SplitMix64::new(seed ^ 0xAA55);
        for i in 0..90 {
            let x: Vec<f64> = (0..n_features).map(|_| rng.next_u01() * 2.0 - 1.0).collect();
            let ys: Vec<Option<f64>> = (0..n_targets)
                .map(|t| Some(x[0] * (t as f64 + 1.0) - x[1]))
                .collect();
            let p = m.predict(&x, 1.0);
            let s = m.step(&x, &ys, 1.0, if i % 6 == 0 { 0.0 } else { 1.0 });
            prop_assert_eq!(p.n_eff.to_bits(), s.n_eff.to_bits());
            for (a, b) in p.pred.iter().zip(&s.pred) {
                prop_assert_eq!(a.to_bits(), b.to_bits());
            }
            prop_assert!(m.state_bytes() <= m.reserved_bytes());
            prop_assert!(m.reserved_bytes() <= cap);
        }
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let back = rmp_serde::from_slice::<ArfRegressor>(&bytes)
            .unwrap()
            .validate_restored()
            .unwrap();
        prop_assert_eq!(m, back);
    }
}
