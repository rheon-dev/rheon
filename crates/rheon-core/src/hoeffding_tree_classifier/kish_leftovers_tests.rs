//! Tests for Kish effective sample size `grace_period`, `nb_threshold`, and
//! scale invariance (including zero-feature-variance Brier lean) on
//! [`HoeffdingTreeClassifier`].

use super::*;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let u = ((*s >> 11) as f64) / ((1u64 << 53) as f64);
    2.0 * u - 1.0
}

/// Both sides of `grace_period` on unequal weights for `HoeffdingTreeClassifier`:
/// - Raw weight `W >> grace_period` with Kish `n < grace_period`: NO split
///   under `merit_preprune = true`; splits under `merit_preprune = false`.
/// - Raw weight `W << grace_period` with Kish `n >= grace_period`: splits under
///   `merit_preprune = true`; does NOT split under `merit_preprune = false`.
#[test]
fn grace_period_both_sides_on_unequal_weights() {
    let run_skewed_below = |merit_preprune: bool| {
        let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            n_features: 2,
            n_classes: 2,
            grace_period: 30.0,
            delta: 0.05,
            leaf_prediction: LeafPrediction::MajorityClass,
            merit_preprune,
            ..Default::default()
        })
        .unwrap();
        // 10 light rows (w=1) + 2 heavy rows (w=100, one per class):
        // raw W = 210 >> 30 (50/50 classes, splits under frequency weights!),
        // yet Kish n = 210^2 / (20000 + 10) ≈ 2.20 << 30 (must not split under Kish!).
        let mut s = 37u64;
        for i in 0..10 {
            let c = (i % 2) as f64;
            let x0 = if c == 0.0 {
                -1.5 - 0.05 * (i as f64)
            } else {
                1.5 + 0.05 * (i as f64)
            };
            m.step(&[x0, lcg(&mut s)], &[Some(c)], 1.0, 1.0);
        }
        m.step(&[-1.5, 0.0], &[Some(0.0)], 1.0, 100.0);
        m.step(&[1.5, 0.0], &[Some(1.0)], 1.0, 100.0);
        m.n_leaves()
    };
    assert_eq!(
        run_skewed_below(true),
        1,
        "raw W=210 >> grace_period=30, but Kish n≈2.20 < 30 must not split"
    );
    assert!(
        run_skewed_below(false) > 1,
        "frequency weights split when raw W=210 >= grace_period=30"
    );

    let run_tiny_above = |merit_preprune: bool| {
        let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            n_features: 2,
            n_classes: 2,
            grace_period: 25.0,
            delta: 0.05,
            leaf_prediction: LeafPrediction::MajorityClass,
            merit_preprune,
            ..Default::default()
        })
        .unwrap();
        // 30 rows with tiny unequal weights in [0.008, 0.012]:
        // raw W ≈ 0.30 << 25, yet Kish n ≈ 29.4 >= 25!
        let mut s = 123u64;
        for i in 0..30 {
            let c = (i % 2) as f64;
            let x0 = if c == 0.0 { -1.5 } else { 1.5 } + 0.2 * lcg(&mut s);
            let w = 0.01 + 0.002 * lcg(&mut s);
            m.step(&[x0, lcg(&mut s)], &[Some(c)], 1.0, w);
        }
        m.n_leaves()
    };
    assert!(
        run_tiny_above(true) > 1,
        "raw W≈0.30 << grace_period=25, but Kish n≈29.4 >= 25 must split"
    );
    assert_eq!(
        run_tiny_above(false),
        1,
        "frequency weights cannot split when raw W≈0.30 < grace_period=25"
    );
}

/// Both sides of `nb_threshold` on unequal weights for `HoeffdingTreeClassifier`:
/// - Raw weight `W >> nb_threshold` with Kish `n < nb_threshold`: predicts
///   exact majority-class shares under `merit_preprune = true`, while frequency
///   weights (`merit_preprune = false`) activate Naive Bayes immediately.
/// - Raw weight `W << nb_threshold` with Kish `n >= nb_threshold`: activates
///   Gaussian Naive Bayes under `merit_preprune = true`, while frequency
///   weights stay on majority-class shares.
#[test]
fn nb_threshold_both_sides_on_unequal_weights() {
    let query = [3.0, 0.0]; // clearly class 1 under Gaussian NB, while class 0 dominates prior

    // Case 1: 1 heavy row of class 0 (w=200) + 10 light rows (5 of class 0, 5 of class 1, w=1).
    // Raw W = 210 >> nb_threshold = 20, yet Kish n = 210^2 / (40000 + 10) ≈ 1.10 << 20!
    let run_skewed_below = |merit_preprune: bool| {
        let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            n_features: 2,
            n_classes: 2,
            grace_period: 1e9,
            leaf_prediction: LeafPrediction::NaiveBayes,
            nb_threshold: 20.0,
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
    let p_kish_below = run_skewed_below(true);
    let p_freq_below = run_skewed_below(false);
    // Majority shares: class 0 has 205/210 ≈ 0.9762, class 1 has 5/210 ≈ 0.0238.
    assert!(
        (p_kish_below[1] - 205.0 / 210.0).abs() < 1e-12,
        "Kish n≈1.10 < nb_threshold=20 must serve majority shares, got {p_kish_below:?}"
    );
    assert!(
        p_freq_below[2] > 0.99,
        "frequency weights (raw W=210 >= 20) activate NB and pick class 1, got {p_freq_below:?}"
    );

    // Case 2: 24 rows (14 of class 0, 10 of class 1) with tiny unequal weights ~ 0.01.
    // Raw W ≈ 0.24 << nb_threshold = 20, yet Kish n ≈ 23.6 >= 20!
    let run_tiny_above = |merit_preprune: bool| {
        let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            n_features: 2,
            n_classes: 2,
            grace_period: 1e9,
            leaf_prediction: LeafPrediction::NaiveBayes,
            nb_threshold: 20.0,
            merit_preprune,
            ..Default::default()
        })
        .unwrap();
        let mut s = 55u64;
        for i in 0..24 {
            let c = if i < 14 { 0.0 } else { 1.0 };
            let x0 = if c == 0.0 { -3.0 } else { 3.0 } + 0.2 * lcg(&mut s);
            let w = 0.01 + 0.001 * lcg(&mut s);
            m.step(&[x0, lcg(&mut s)], &[Some(c)], 1.0, w);
        }
        m.predict(&query, 1.0).pred
    };
    let p_kish_above = run_tiny_above(true);
    let p_freq_above = run_tiny_above(false);
    assert!(
        p_kish_above[2] > 0.99,
        "Kish n≈23.6 >= nb_threshold=20 must activate NB and pick class 1, got {p_kish_above:?}"
    );
    assert!(
        p_freq_above[1] > 0.55 && p_freq_above[2] < 0.45,
        "frequency weights (raw W≈0.24 < 20) must serve majority shares, got {p_freq_above:?}"
    );
}

/// Non-power-of-two weight scaling (`w` vs `100 * w`) leaves adaptive and NB
/// classifier outputs invariant, including right after a second class arrives
/// with 1 row (zero scored features must not feed `exp(log(p))` roundoff into
/// the Brier lean `mix_cov / mix_var`).
#[test]
fn non_power_of_two_weight_scale_invariance_holds_across_brier_and_nb_threshold() {
    for (pred_mode, nb_thr) in [
        (LeafPrediction::NaiveBayesAdaptive, 0.0),
        (LeafPrediction::NaiveBayes, 15.0),
    ] {
        let run = |scale: f64| {
            let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
                n_features: 3,
                n_classes: 2,
                grace_period: 20.0,
                delta: 0.01,
                leaf_prediction: pred_mode,
                nb_threshold: nb_thr,
                merit_preprune: true,
                ..Default::default()
            })
            .unwrap();
            let mut s = 2026u64;
            let mut out = Vec::new();
            for i in 0..250 {
                let x = [lcg(&mut s), lcg(&mut s), lcg(&mut s)];
                let c = if i < 4 {
                    0.0
                } else {
                    f64::from(u8::from(x[0] + 0.3 * x[1] > 0.1))
                };
                let w = scale * (0.5 + 0.5 * (lcg(&mut s) + 1.0));
                let st = m.step(&x, &[Some(c)], 1.0, w);
                out.push(st.pred);
            }
            (m.n_leaves(), out)
        };
        let (l1, p1) = run(1.0);
        let (l100, p100) = run(100.0);
        assert!(l1 > 1, "expected splits for {pred_mode:?}");
        assert_eq!(l1, l100);
        for (row, (a, b)) in p1.iter().zip(&p100).enumerate() {
            for (j, (&va, &vb)) in a.iter().zip(b).enumerate() {
                if va.is_nan() {
                    assert!(vb.is_nan(), "row {row} col {j}");
                } else {
                    assert!(
                        (va - vb).abs() <= 1e-11,
                        "{pred_mode:?} row {row} col {j}: {va} vs {vb}"
                    );
                }
            }
        }
    }
}
