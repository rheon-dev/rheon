//! Integration tests verifying Kish effective sample size (`grace_period`,
//! `nb_threshold`, `n_min`, `m_min`), reliability-weighted variances, and wired
//! `QoSlot.w2` across [`HatRegressor`], [`HatClassifier`], [`ArfRegressor`],
//! [`ArfClassifier`], and [`AmRules`].

use rheon_core::{
    AmRules, AmRulesCfg, ArfClassifier, ArfClassifierCfg, ArfMaxFeatures, ArfRegressor,
    ArfRegressorCfg, HatClassifier, HatClassifierCfg, HatRegressor, HatRegressorCfg,
    HoeffdingTreeClassifier, HoeffdingTreeClassifierCfg, HoeffdingTreeRegressor,
    HoeffdingTreeRegressorCfg, LeafPrediction, OnlineModel, RegLeafPrediction,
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
            lambda_value: 6.0,
            grace_period: 50.0,
            delta: 1e-4,
            leaf_prediction: RegLeafPrediction::Mean,
            merit_preprune,
            adwin_delta: None,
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
            lambda_value: 3.0,
            grace_period: 25.0,
            delta: 0.05,
            min_child_weight: 5.0,
            leaf_prediction: RegLeafPrediction::Mean,
            merit_preprune,
            adwin_delta: None,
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
            lambda_value: 3.0,
            grace_period: 25.0,
            delta: 1e-3,
            leaf_prediction: RegLeafPrediction::Mean,
            merit_preprune: true,
            adwin_delta: None,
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
            lambda_value: 3.0,
            grace_period: 1e9,
            leaf_prediction: LeafPrediction::NaiveBayes,
            nb_threshold: 20.0,
            merit_preprune,
            adwin_delta: None,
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
            lambda_value: 3.0,
            grace_period: 25.0,
            delta: 0.01,
            leaf_prediction: LeafPrediction::NaiveBayesAdaptive,
            merit_preprune: true,
            adwin_delta: None,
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
        adwin_delta: None,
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
        adwin_delta: None,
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
            adwin_delta: None,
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

/// KISH-01: under exponentially growing weights `w_t = exp(t / tau)` where
/// whole-leaf Kish size saturates at `2 * tau`, incremental Kish scheduling
/// `(W - W_at)^2 / (W2 - W2_at) >= grace_period` keeps releasing split
/// attempts after the signal turns on across all 7 tree/rule models.
#[test]
fn kish01_exponentially_growing_weights_keep_splitting_across_all_tree_models() {
    // Signal turns on at row 2,500 after whole-leaf Kish size has saturated at
    // 2 * tau = 600 (tau = 300, default grace_period = 200).
    let n = 8_000usize;
    let switch = 2_500usize;
    let tau = 300.0_f64;
    let mut s = 2026_1213u64;
    let rows: Vec<([f64; 3], f64, f64, f64)> = (0..n)
        .map(|i| {
            let x = [normal(&mut s), normal(&mut s), normal(&mut s)];
            let sig = if i < switch {
                0.0
            } else if x[0] > 0.0 {
                2.5
            } else {
                -2.5
            };
            let y = sig + 0.4 * normal(&mut s);
            let cls = if y > 0.0 { 1.0 } else { 0.0 };
            let w = (i as f64 / tau).exp();
            (x, y, cls, w)
        })
        .collect();

    // 1. HoeffdingTreeRegressor
    let mut htr = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
        n_features: 3,
        n_targets: 1,
        grace_period: 200.0,
        leaf_prediction: rheon_core::RegLeafPrediction::Mean,
        ..Default::default()
    })
    .unwrap();
    let mut tail_sq = 0.0;
    let mut tail_n = 0usize;
    for (i, &(x, y, _, w)) in rows.iter().enumerate() {
        let p = htr.step(&x, &[Some(y)], 1.0, w).pred[0];
        if i >= n - 2_000 && p.is_finite() {
            tail_sq += (y - p).powi(2);
            tail_n += 1;
        }
    }
    let rmse = (tail_sq / tail_n as f64).sqrt();
    assert!(
        htr.n_leaves(0) >= 2,
        "HTR froze under growing weights (leaves={})",
        htr.n_leaves(0)
    );
    assert!(rmse < 0.8, "HTR tail RMSE too high: {rmse:.4}");

    // 2. HoeffdingTreeClassifier
    let mut htc = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 3,
        n_classes: 2,
        grace_period: 200.0,
        ..Default::default()
    })
    .unwrap();
    for &(x, _, cls, w) in &rows {
        htc.step(&x, &[Some(cls)], 1.0, w);
    }
    assert!(
        htc.n_leaves() >= 2,
        "HTC froze under growing weights (leaves={})",
        htc.n_leaves()
    );

    // 3. HatRegressor
    let mut hat_r = HatRegressor::new(HatRegressorCfg {
        n_features: 3,
        n_targets: 1,
        grace_period: 200.0,
        seed: 7,
        ..Default::default()
    })
    .unwrap();
    for &(x, y, _, w) in &rows {
        hat_r.step(&x, &[Some(y)], 1.0, w);
    }
    assert!(
        hat_r.total_leaves() >= 2,
        "HatRegressor froze under growing weights (leaves={})",
        hat_r.total_leaves()
    );

    // 4. HatClassifier
    let mut hat_c = HatClassifier::new(HatClassifierCfg {
        n_features: 3,
        n_classes: 2,
        grace_period: 200.0,
        seed: 7,
        ..Default::default()
    })
    .unwrap();
    for &(x, _, cls, w) in &rows {
        hat_c.step(&x, &[Some(cls)], 1.0, w);
    }
    assert!(
        hat_c.n_leaves() >= 2,
        "HatClassifier froze under growing weights (leaves={})",
        hat_c.n_leaves()
    );

    // 5. ArfRegressor
    let mut arf_r = ArfRegressor::new(ArfRegressorCfg {
        n_features: 3,
        n_targets: 1,
        n_models: 3,
        max_features: ArfMaxFeatures::Count(3),
        grace_period: 200.0,
        seed: 11,
        ..Default::default()
    })
    .unwrap();
    for &(x, y, _, w) in &rows {
        arf_r.step(&x, &[Some(y)], 1.0, w);
    }
    assert!(
        arf_r.total_leaves() > 3,
        "ArfRegressor froze under growing weights (leaves={})",
        arf_r.total_leaves()
    );

    // 6. ArfClassifier
    let mut arf_c = ArfClassifier::new(ArfClassifierCfg {
        n_features: 3,
        n_classes: 2,
        n_models: 3,
        max_features: ArfMaxFeatures::Count(3),
        grace_period: 200.0,
        seed: 11,
        ..Default::default()
    })
    .unwrap();
    for &(x, _, cls, w) in &rows {
        arf_c.step(&x, &[Some(cls)], 1.0, w);
    }
    assert!(
        arf_c.total_leaves() > 3,
        "ArfClassifier froze under growing weights (leaves={})",
        arf_c.total_leaves()
    );

    // 7. AmRules
    let mut amr = AmRules::new(AmRulesCfg {
        n_features: 3,
        n_targets: 1,
        n_min: 200.0,
        adwin_delta: None,
        ..Default::default()
    })
    .unwrap();
    for &(x, y, _, w) in &rows {
        amr.step(&x, &[Some(y)], 1.0, w);
    }
    assert!(
        amr.n_rules(0).unwrap() >= 1,
        "AmRules froze under growing weights (rules={})",
        amr.n_rules(0).unwrap()
    );

    // Also verify faster growth w_t = exp(t / 50) with grace_period = 50 (< 2*tau = 100).
    let mut fast_htr = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
        n_features: 3,
        n_targets: 1,
        grace_period: 50.0,
        leaf_prediction: rheon_core::RegLeafPrediction::Mean,
        ..Default::default()
    })
    .unwrap();
    let mut s2 = 5050u64;
    for i in 0..2_000 {
        let x = [normal(&mut s2), normal(&mut s2), normal(&mut s2)];
        let sig = if i < 600 {
            0.0
        } else if x[0] > 0.0 {
            2.5
        } else {
            -2.5
        };
        let y = sig + 0.4 * normal(&mut s2);
        let w = (i as f64 / 50.0).exp();
        fast_htr.step(&x, &[Some(y)], 1.0, w);
    }
    assert!(
        fast_htr.n_leaves(0) >= 2,
        "HTR froze under exp(t/50) weights (leaves={})",
        fast_htr.n_leaves(0)
    );
}

/// KISH-03: non-dyadic constant weights (0.1, 0.3) keep the exact same split
/// schedule and tree topology as unit weights without slipping by a row.
#[test]
fn kish03_non_dyadic_constant_weights_match_unit_weights() {
    let mut s = 31415u64;
    let rows: Vec<([f64; 2], f64, f64)> = (0..4_000)
        .map(|_| {
            let x = [normal(&mut s), normal(&mut s)];
            let y = x[0].abs() + if x[1] > 0.3 { 1.5 } else { -0.5 } + 0.2 * normal(&mut s);
            let cls = if x[0] + 0.5 * x[1] > 0.0 { 1.0 } else { 0.0 };
            (x, y, cls)
        })
        .collect();

    let run_reg = |c: f64| -> (usize, Vec<f64>) {
        let mut m = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
            n_features: 2,
            n_targets: 1,
            grace_period: 200.0,
            leaf_prediction: rheon_core::RegLeafPrediction::Mean,
            ..Default::default()
        })
        .unwrap();
        let preds = rows
            .iter()
            .map(|&(x, y, _)| m.step(&x, &[Some(y)], 1.0, c).pred[0])
            .collect();
        (m.n_leaves(0), preds)
    };
    let (base_l, base_p) = run_reg(1.0);
    assert!(base_l >= 4);
    for c in [0.1, 0.3] {
        let (l, p) = run_reg(c);
        assert_eq!(l, base_l, "HTR leaf count moved at constant weight {c}");
        let max_diff = base_p
            .iter()
            .zip(&p)
            .filter(|(a, b)| a.is_finite() && b.is_finite())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_diff < 1e-12, "HTR pred diff {max_diff:e} at c={c}");
    }

    let run_clf = |c: f64| -> (usize, Vec<f64>) {
        let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            n_features: 2,
            n_classes: 2,
            grace_period: 200.0,
            ..Default::default()
        })
        .unwrap();
        let preds = rows
            .iter()
            .map(|&(x, _, cls)| m.step(&x, &[Some(cls)], 1.0, c).pred[1])
            .collect();
        (m.n_leaves(), preds)
    };
    let (base_cl, base_cp) = run_clf(1.0);
    assert!(base_cl >= 2);
    for c in [0.1, 0.3] {
        let (l, p) = run_clf(c);
        assert_eq!(l, base_cl, "HTC leaf count moved at constant weight {c}");
        let max_diff = base_cp
            .iter()
            .zip(&p)
            .filter(|(a, b)| a.is_finite() && b.is_finite())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_diff < 1e-12, "HTC prob diff {max_diff:e} at c={c}");
    }
}
