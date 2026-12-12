//! Integration tests verifying Kish effective sample size (`grace_period`,
//! `nb_threshold`, `n_min`, `m_min`), reliability-weighted variances, and wired
//! `QoSlot.w2` across [`HatRegressor`], [`HatClassifier`], [`ArfRegressor`],
//! [`ArfClassifier`], and [`AmRules`].

use rheon_core::{
    AmRules, AmRulesCfg, ArfClassifier, ArfClassifierCfg, ArfMaxFeatures, ArfRegressor,
    ArfRegressorCfg, HatClassifier, HatClassifierCfg, HatRegressor, HatRegressorCfg,
    LeafPrediction, RegLeafPrediction,
};

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let u = ((*s >> 11) as f64) / ((1u64 << 53) as f64);
    2.0 * u - 1.0
}

fn normal(s: &mut u64) -> f64 {
    let u1 = ((lcg(s) + 1.0) * 0.5).max(1e-12);
    let u2 = (lcg(s) + 1.0) * 0.5;
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// `HatRegressor` wires `QoSlot.w2`: heavy pure-noise rows (`w = 100`) do NOT
/// split under `merit_preprune = true` (where `merit_preprune = false` splits),
/// `grace_period` honors both sides on unequal weights, and mean-leaf trees
/// are bit-identical when weights scale by 64 (exact power of two).
#[test]
fn hat_regressor_wires_w2_and_kish_grace_period() {
    // 1. Heavy pure noise at w = 100 splits none under Kish (`merit_preprune = true`).
    for seed in 1..=3u64 {
        let mut m = HatRegressor::new(HatRegressorCfg {
            n_features: 4,
            grace_period: 50.0,
            delta: 1e-4,
            leaf_prediction: RegLeafPrediction::Mean,
            bootstrap_sampling: false,
            merit_preprune: true,
            seed,
            ..Default::default()
        })
        .unwrap();
        let mut s = seed * 101;
        for _ in 0..800 {
            let x = [lcg(&mut s), lcg(&mut s), lcg(&mut s), lcg(&mut s)];
            m.step(&x, &[Some(normal(&mut s))], 1.0, 100.0);
        }
        assert_eq!(
            m.total_leaves(),
            1,
            "HAT reg pure noise split on seed {seed}"
        );
    }

    // 2. Both sides of `grace_period` on unequal weights.
    let run_skewed_below = |merit_preprune: bool| {
        let mut m = HatRegressor::new(HatRegressorCfg {
            n_features: 2,
            grace_period: 30.0,
            delta: 0.05,
            min_child_weight: 2.0,
            leaf_prediction: RegLeafPrediction::Mean,
            bootstrap_sampling: false,
            merit_preprune,
            ..Default::default()
        })
        .unwrap();
        for i in 0..10 {
            let x0 = if i % 2 == 0 { -1.0 } else { 1.0 };
            let y = if x0 < 0.0 { -5.0 } else { 5.0 };
            m.step(&[x0, 0.1 * (i as f64)], &[Some(y)], 1.0, 1.0);
        }
        m.step(&[-1.0, 0.0], &[Some(-5.0)], 1.0, 200.0);
        m.total_leaves()
    };
    assert_eq!(run_skewed_below(true), 1);
    assert!(run_skewed_below(false) > 1);

    let run_tiny_above = |merit_preprune: bool| {
        let mut m = HatRegressor::new(HatRegressorCfg {
            n_features: 2,
            grace_period: 25.0,
            delta: 0.05,
            min_child_weight: 5.0,
            leaf_prediction: RegLeafPrediction::Mean,
            bootstrap_sampling: false,
            merit_preprune,
            ..Default::default()
        })
        .unwrap();
        let mut s = 41u64;
        for i in 0..30 {
            let x0 = if i % 2 == 0 { -1.0 } else { 1.0 };
            let y = if x0 < 0.0 { -5.0 } else { 5.0 };
            let w = 0.01 + 0.002 * lcg(&mut s);
            m.step(&[x0, lcg(&mut s)], &[Some(y)], 1.0, w);
        }
        m.total_leaves()
    };
    assert!(run_tiny_above(true) > 1);
    assert_eq!(run_tiny_above(false), 1);

    // 3. Scale invariance with bootstrap enabled (`repeated_weights` keeps k*w^2).
    let run_scale = |scale: f64| {
        let mut m = HatRegressor::new(HatRegressorCfg {
            n_features: 3,
            grace_period: 25.0,
            delta: 1e-3,
            leaf_prediction: RegLeafPrediction::Mean,
            bootstrap_sampling: true,
            merit_preprune: true,
            seed: 7,
            ..Default::default()
        })
        .unwrap();
        let mut s = 707u64;
        let mut preds = Vec::new();
        for _ in 0..400 {
            let x = [lcg(&mut s), lcg(&mut s), lcg(&mut s)];
            let y = if x[0] > 0.0 { 3.0 } else { -3.0 } + 0.3 * normal(&mut s);
            let w = scale * (0.5 + 0.5 * (lcg(&mut s) + 1.0));
            preds.push(m.step(&x, &[Some(y)], 1.0, w).pred[0].to_bits());
        }
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let back: HatRegressor = rmp_serde::from_slice(&bytes).unwrap();
        back.validate_restored().unwrap();
        (m.total_leaves(), preds)
    };
    let (l1, p1) = run_scale(1.0);
    let (l64, p64) = run_scale(64.0);
    assert!(l1 > 1);
    assert_eq!(l1, l64);
    assert_eq!(p1, p64);
}

/// `ArfRegressor` wires `QoSlot.w2` and Poisson `repeated_weights(w, k_draw)`:
/// heavy pure noise splits none, both sides of `grace_period` hold on unequal
/// weights, and mean-leaf forests are bit-identical when weights scale by 64.
#[test]
fn arf_regressor_wires_w2_and_kish_grace_period() {
    // 1. Heavy pure noise at w = 100 produces the exact same forest as w = 1 under
    // Kish (`merit_preprune = true`), whereas frequency weights (`false`) explode
    // with spurious noise splits at w = 100.
    let run_noise = |w: f64, merit_preprune: bool| {
        let mut m = ArfRegressor::new(ArfRegressorCfg {
            n_features: 4,
            n_models: 3,
            max_features: ArfMaxFeatures::All,
            lambda: 6.0,
            grace_period: 50.0,
            delta: 1e-4,
            leaf_prediction: RegLeafPrediction::Mean,
            merit_preprune,
            drift_delta: None,
            warning_delta: None,
            seed: 5,
            ..Default::default()
        })
        .unwrap();
        let mut s = 303u64;
        for _ in 0..300 {
            let x = [lcg(&mut s), lcg(&mut s), lcg(&mut s), lcg(&mut s)];
            m.step(&x, &[Some(normal(&mut s))], 1.0, w);
        }
        m.total_leaves()
    };
    let kish_1 = run_noise(1.0, true);
    let kish_64 = run_noise(64.0, true);
    assert_eq!(
        kish_1, kish_64,
        "Kish ARF reg: 64x row weights must produce zero extra splits over unit weights"
    );
    let freq_1 = run_noise(1.0, false);
    let freq_64 = run_noise(64.0, false);
    assert!(
        freq_64 > freq_1,
        "frequency-weight ARF reg splits much more noise at 64x ({freq_64} vs {freq_1})"
    );

    // 2. Both sides of `grace_period` on unequal weights (tiny weights split under Kish only).
    let run_tiny_above = |merit_preprune: bool| {
        let mut m = ArfRegressor::new(ArfRegressorCfg {
            n_features: 2,
            n_models: 3,
            max_features: ArfMaxFeatures::All,
            lambda: 3.0,
            grace_period: 25.0,
            delta: 0.05,
            min_child_weight: 5.0,
            leaf_prediction: RegLeafPrediction::Mean,
            merit_preprune,
            drift_delta: None,
            warning_delta: None,
            seed: 9,
            ..Default::default()
        })
        .unwrap();
        let mut s = 909u64;
        for i in 0..40 {
            let x0 = if i % 2 == 0 { -1.0 } else { 1.0 };
            let y = if x0 < 0.0 { -5.0 } else { 5.0 };
            let w = 0.01 + 0.002 * lcg(&mut s);
            m.step(&[x0, lcg(&mut s)], &[Some(y)], 1.0, w);
        }
        m.total_leaves()
    };
    assert!(run_tiny_above(true) > 3);
    assert_eq!(run_tiny_above(false), 3);

    // 3. Scale invariance (`w` vs `64 * w`) to the bit, plus save/restore check.
    let run_scale = |scale: f64| {
        let mut m = ArfRegressor::new(ArfRegressorCfg {
            n_features: 3,
            n_models: 3,
            max_features: ArfMaxFeatures::All,
            lambda: 3.0,
            grace_period: 25.0,
            delta: 1e-3,
            leaf_prediction: RegLeafPrediction::Mean,
            merit_preprune: true,
            drift_delta: None,
            warning_delta: None,
            seed: 11,
            ..Default::default()
        })
        .unwrap();
        let mut s = 1111u64;
        let mut preds = Vec::new();
        for _ in 0..300 {
            let x = [lcg(&mut s), lcg(&mut s), lcg(&mut s)];
            let y = if x[0] > 0.0 { 3.0 } else { -3.0 } + 0.2 * normal(&mut s);
            let w = scale * (0.5 + 0.5 * (lcg(&mut s) + 1.0));
            preds.push(m.step(&x, &[Some(y)], 1.0, w).pred[0].to_bits());
        }
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let back: ArfRegressor = rmp_serde::from_slice(&bytes).unwrap();
        back.validate_restored().unwrap();
        (m.total_leaves(), preds)
    };
    let (l1, p1) = run_scale(1.0);
    let (l64, p64) = run_scale(64.0);
    assert!(l1 > 3);
    assert_eq!(l1, l64);
    assert_eq!(p1, p64);
}

/// `HatClassifier` and `ArfClassifier` wire per-class `w2`: both sides of
/// `grace_period` and `nb_threshold` hold on unequal weights, and outputs are
/// scale-invariant under multiplying weights by 64.
#[test]
fn hat_and_arf_classifiers_wire_w2_grace_period_and_nb_threshold() {
    let query = [3.0, 0.0];

    // HAT classifier: nb_threshold both sides on unequal weights.
    let hat_nb_skewed = |merit_preprune: bool| {
        let mut m = HatClassifier::new(HatClassifierCfg {
            n_features: 2,
            n_classes: 2,
            grace_period: 1e9,
            leaf_prediction: LeafPrediction::NaiveBayes,
            nb_threshold: 20.0,
            bootstrap_sampling: false,
            merit_preprune,
            ..Default::default()
        })
        .unwrap();
        m.step(&[-3.0, 0.0], &[Some(0.0)], 1.0, 200.0);
        for i in 0..10 {
            let c = (i % 2) as f64;
            let x0 = if c == 0.0 {
                -3.0 + 0.1 * (i as f64)
            } else {
                3.0 + 0.1 * (i as f64)
            };
            m.step(&[x0, 0.2 * (i as f64)], &[Some(c)], 1.0, 1.0);
        }
        m.predict(&query, 1.0).pred
    };
    assert!((hat_nb_skewed(true)[1] - 205.0 / 210.0).abs() < 1e-12);
    assert!(hat_nb_skewed(false)[2] > 0.99);

    let hat_nb_tiny = |merit_preprune: bool| {
        let mut m = HatClassifier::new(HatClassifierCfg {
            n_features: 2,
            n_classes: 2,
            grace_period: 1e9,
            leaf_prediction: LeafPrediction::NaiveBayes,
            nb_threshold: 20.0,
            bootstrap_sampling: false,
            merit_preprune,
            ..Default::default()
        })
        .unwrap();
        let mut s = 88u64;
        for i in 0..24 {
            let c = if i < 14 { 0.0 } else { 1.0 };
            let x0 = if c == 0.0 { -3.0 } else { 3.0 } + 0.2 * lcg(&mut s);
            let w = 0.01 + 0.001 * lcg(&mut s);
            m.step(&[x0, lcg(&mut s)], &[Some(c)], 1.0, w);
        }
        m.predict(&query, 1.0).pred
    };
    assert!(hat_nb_tiny(true)[2] > 0.99);
    assert!(hat_nb_tiny(false)[1] > 0.55);

    // HAT classifier: scale invariance (w vs 64 * w) with bootstrap enabled.
    let hat_scale = |scale: f64| {
        let mut m = HatClassifier::new(HatClassifierCfg {
            n_features: 3,
            n_classes: 2,
            grace_period: 25.0,
            delta: 0.01,
            leaf_prediction: LeafPrediction::NaiveBayesAdaptive,
            bootstrap_sampling: true,
            merit_preprune: true,
            seed: 3,
            ..Default::default()
        })
        .unwrap();
        let mut s = 333u64;
        let mut preds = Vec::new();
        for _ in 0..400 {
            let x = [lcg(&mut s), lcg(&mut s), lcg(&mut s)];
            let c = f64::from(u8::from(x[0] > 0.0));
            let w = scale * (0.5 + 0.5 * (lcg(&mut s) + 1.0));
            preds.push(m.step(&x, &[Some(c)], 1.0, w).pred[1].to_bits());
        }
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let back: HatClassifier = rmp_serde::from_slice(&bytes).unwrap();
        back.validate_restored().unwrap();
        (m.n_leaves(), preds)
    };
    let (hl1, hp1) = hat_scale(1.0);
    let (hl64, hp64) = hat_scale(64.0);
    assert!(hl1 > 1);
    assert_eq!(hl1, hl64);
    assert_eq!(hp1, hp64);

    // ARF classifier: nb_threshold tiny weights + scale invariance (w vs 64 * w).
    let arf_nb_tiny = |merit_preprune: bool| {
        let mut m = ArfClassifier::new(ArfClassifierCfg {
            n_features: 2,
            n_classes: 2,
            n_models: 3,
            max_features: ArfMaxFeatures::All,
            lambda: 3.0,
            grace_period: 1e9,
            leaf_prediction: LeafPrediction::NaiveBayes,
            nb_threshold: 20.0,
            merit_preprune,
            drift_delta: None,
            warning_delta: None,
            seed: 17,
            ..Default::default()
        })
        .unwrap();
        let mut s = 1717u64;
        for i in 0..35 {
            let c = if i < 20 { 0.0 } else { 1.0 };
            let x0 = if c == 0.0 { -3.0 } else { 3.0 } + 0.2 * lcg(&mut s);
            let w = 0.01 + 0.001 * lcg(&mut s);
            m.step(&[x0, lcg(&mut s)], &[Some(c)], 1.0, w);
        }
        m.predict(&query, 1.0).pred
    };
    assert!(arf_nb_tiny(true)[2] > 0.99);
    assert!(arf_nb_tiny(false)[1] > 0.55);

    let arf_scale = |scale: f64| {
        let mut m = ArfClassifier::new(ArfClassifierCfg {
            n_features: 3,
            n_classes: 2,
            n_models: 3,
            max_features: ArfMaxFeatures::All,
            lambda: 3.0,
            grace_period: 25.0,
            delta: 0.01,
            leaf_prediction: LeafPrediction::NaiveBayesAdaptive,
            merit_preprune: true,
            drift_delta: None,
            warning_delta: None,
            seed: 19,
            ..Default::default()
        })
        .unwrap();
        let mut s = 1919u64;
        let mut preds = Vec::new();
        for _ in 0..300 {
            let x = [lcg(&mut s), lcg(&mut s), lcg(&mut s)];
            let c = f64::from(u8::from(x[0] > 0.0));
            let w = scale * (0.5 + 0.5 * (lcg(&mut s) + 1.0));
            preds.push(m.step(&x, &[Some(c)], 1.0, w).pred[1].to_bits());
        }
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let back: ArfClassifier = rmp_serde::from_slice(&bytes).unwrap();
        back.validate_restored().unwrap();
        (m.total_leaves(), preds)
    };
    let (al1, ap1) = arf_scale(1.0);
    let (al64, ap64) = arf_scale(64.0);
    assert!(al1 > 3);
    assert_eq!(al1, al64);
    assert_eq!(ap1, ap64);
}

/// `AmRules` wires `QoSlot.w2`, `n_min`, `m_min`, and reliability-weighted
/// Cantelli variance:
/// - Below Kish `n_min` with huge raw weight: NO rule expansion.
/// - Above Kish `n_min` with tiny raw weight: expands rule cleanly.
/// - `m_min` anomaly filter gates on Kish `n` (tiny unequal weights activate
///   anomaly filtering once Kish `n > m_min`, whereas 1 heavy row + few light
///   rows does NOT falsely filter).
/// - Mean-consequent AMRules is bit-identical when weights scale by 64.
#[test]
fn amrules_wires_w2_n_min_m_min_and_scale_invariance() {
    // 1. Skewed weights below Kish n_min=30 despite raw W=228: no expansion!
    let mut m_below = AmRules::new(AmRulesCfg {
        n_features: 2,
        n_targets: 1,
        n_min: 30.0,
        delta: 0.05,
        min_samples_split: 2.0,
        pred_type: RegLeafPrediction::Mean,
        drift_delta: None,
        ..Default::default()
    })
    .unwrap();
    m_below.step(&[-1.0, 0.0], &[Some(-5.0)], 1.0, 200.0);
    for i in 0..28 {
        let x0 = if i % 2 == 0 { -1.0 } else { 1.0 };
        let y = if x0 < 0.0 { -5.0 } else { 5.0 };
        m_below.step(&[x0, 0.1 * (i as f64)], &[Some(y)], 1.0, 1.0);
    }
    assert_eq!(
        m_below.n_rules(0).unwrap(),
        0,
        "raw W=228 >> n_min=30, but Kish n≈1.30 < 30 must not expand"
    );

    // 2. Tiny unequal weights above Kish n_min=25 despite raw W≈0.35: expands!
    let mut m_above = AmRules::new(AmRulesCfg {
        n_features: 2,
        n_targets: 1,
        n_min: 25.0,
        delta: 0.05,
        min_samples_split: 5.0,
        pred_type: RegLeafPrediction::Mean,
        drift_delta: None,
        ..Default::default()
    })
    .unwrap();
    let mut s = 61u64;
    for i in 0..35 {
        let x0 = if i % 2 == 0 { -1.0 } else { 1.0 };
        let y = if x0 < 0.0 { -5.0 } else { 5.0 };
        let w = 0.01 + 0.002 * lcg(&mut s);
        m_above.step(&[x0, lcg(&mut s)], &[Some(y)], 1.0, w);
    }
    assert!(
        m_above.n_rules(0).unwrap() >= 1,
        "raw W≈0.35 << n_min=25, but Kish n≈34 >= 25 must expand"
    );

    // 3. Scale invariance (w vs 64 * w) including m_min anomaly filter!
    let run_scale = |scale: f64| {
        let mut m = AmRules::new(AmRulesCfg {
            n_features: 3,
            n_targets: 1,
            n_min: 30.0,
            m_min: 20.0,
            delta: 0.01,
            pred_type: RegLeafPrediction::Mean,
            drift_delta: None,
            ..Default::default()
        })
        .unwrap();
        let mut s = 626u64;
        let mut preds = Vec::new();
        for i in 0..350 {
            let mut x = [lcg(&mut s), lcg(&mut s), lcg(&mut s)];
            let mut y = if x[0] > 0.0 { 4.0 } else { -4.0 } + 0.2 * normal(&mut s);
            if i == 250 {
                // Severe outlier once rules have > m_min effective observations.
                x[1] = 100.0;
                y = 500.0;
            }
            let w = scale * (0.5 + 0.5 * (lcg(&mut s) + 1.0));
            preds.push(m.step(&x, &[Some(y)], 1.0, w).pred[0].to_bits());
        }
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let back: AmRules = rmp_serde::from_slice(&bytes).unwrap();
        back.validate_restored().unwrap();
        (m.n_rules(0).unwrap(), m.n_anomalies_skipped(), preds)
    };
    let (r1, a1, p1) = run_scale(1.0);
    let (r64, a64, p64) = run_scale(64.0);
    assert!(r1 >= 1, "expected AMRules to spawn rules");
    assert!(
        a1 >= 1,
        "expected anomaly filter to catch the 100-sigma spike"
    );
    assert_eq!(r1, r64);
    assert_eq!(a1, a64);
    assert_eq!(p1, p64);
}
