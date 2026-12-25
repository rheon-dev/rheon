//! Tests for Kish effective sample size `grace_period` and reliability-weighted
//! `predict_scales` / `LeafLinear::residual_scale` on [`HoeffdingTreeRegressor`].

use super::*;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let u = ((*s >> 11) as f64) / ((1u64 << 53) as f64);
    2.0 * u - 1.0
}

/// Reliability-weighted sample variance `sum w (y - mean)^2 / (W - W2 / W)`
/// computed longhand (identical to `numpy.cov(y, aweights=w)`).
fn reliability_var_longhand(ys: &[f64], ws: &[f64]) -> f64 {
    let w_sum: f64 = ws.iter().sum();
    let w2_sum: f64 = ws.iter().map(|w| w * w).sum();
    let d = w_sum - w2_sum / w_sum;
    if !(w_sum > 0.0 && w2_sum > 0.0 && d > 0.0) {
        return 0.0;
    }
    let mean: f64 = ys.iter().zip(ws).map(|(y, w)| y * w).sum::<f64>() / w_sum;
    let s: f64 = ys
        .iter()
        .zip(ws)
        .map(|(y, w)| w * (y - mean) * (y - mean))
        .sum();
    s / d
}

/// `predict_scales` matches exact reliability-weighted variance
/// `sqrt(S / (W - W2 / W))` on unequal weights (both fractional `w < 1` where
/// `S / (W - 1)` is NaN/zero and heavy skewed weights where `S / (W - 1)` is
/// badly biased), is bit-identical to `sqrt(S / (W - 1))` at unit weights,
/// handles degenerate single-row / zero-spread leaves cleanly as `NaN`, and is
/// invariant under multiplying weights by any constant `c > 0`.
#[test]
fn predict_scales_matches_reliability_variance_and_degenerate_edges() {
    // 1. Fractional unequal weights with total W < 1 (old `S / (W - 1)` returned NaN!).
    let ys_frac = [1.0, 4.0, -2.0, 3.5, 0.5];
    let ws_frac = [0.05, 0.12, 0.08, 0.20, 0.10]; // sum W = 0.55 < 1.0
    let mut m_frac = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
        n_features: 2,
        grace_period: 1e9,
        leaf_prediction: crate::RegLeafPrediction::Mean,
        ..Default::default()
    })
    .unwrap();
    // Before any row: NaN.
    assert!(m_frac.predict_scales(&[0.0, 0.0])[0].is_nan());
    // After 1 row (W == sqrt(W2), so W - W2 / W == 0): NaN.
    m_frac.step(&[0.1, 0.2], &[Some(ys_frac[0])], 1.0, ws_frac[0]);
    assert!(m_frac.predict_scales(&[0.0, 0.0])[0].is_nan());
    for (&y, &w) in ys_frac[1..].iter().zip(&ws_frac[1..]) {
        m_frac.step(&[0.1, 0.2], &[Some(y)], 1.0, w);
    }
    let got_frac = m_frac.predict_scales(&[0.0, 0.0])[0];
    let want_frac = reliability_var_longhand(&ys_frac, &ws_frac).sqrt();
    assert!(got_frac.is_finite() && got_frac > 0.0);
    assert!(
        (got_frac - want_frac).abs() <= 1e-13 * want_frac,
        "fractional weights: got {got_frac}, want {want_frac}"
    );

    // 2. Heavily skewed weights: 1 row of w=100 + 4 rows of w=1.
    // Old `S / (W - 1)` divides by 103 instead of `W - W2/W ≈ 7.81` (~3.6x off in sd).
    let ys_skew = [10.0, 0.0, 2.0, -1.0, 1.0];
    let ws_skew = [100.0, 1.0, 1.0, 1.0, 1.0];
    let mut m_skew = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
        n_features: 2,
        grace_period: 1e9,
        leaf_prediction: crate::RegLeafPrediction::Mean,
        ..Default::default()
    })
    .unwrap();
    for (&y, &w) in ys_skew.iter().zip(&ws_skew) {
        m_skew.step(&[0.0, 0.0], &[Some(y)], 1.0, w);
    }
    let got_skew = m_skew.predict_scales(&[0.0, 0.0])[0];
    let want_skew = reliability_var_longhand(&ys_skew, &ws_skew).sqrt();
    let old_freq_sd = m_skew.trees[0].leaves[0].stats.var().sqrt();
    assert!(
        (got_skew - want_skew).abs() <= 1e-13 * want_skew,
        "skewed weights: got {got_skew}, want {want_skew}"
    );
    assert!(
        (got_skew - old_freq_sd).abs() / want_skew > 0.5,
        "skewed weights should differ strongly from S/(W-1): got {got_skew}, freq {old_freq_sd}"
    );

    // 3. Scale invariance: multiplying weights by 10.0 and 64.0 leaves predict_scales unchanged.
    for scale in [10.0, 64.0, 0.01] {
        let mut m_sc = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
            n_features: 2,
            grace_period: 1e9,
            leaf_prediction: crate::RegLeafPrediction::Mean,
            ..Default::default()
        })
        .unwrap();
        for (&y, &w) in ys_skew.iter().zip(&ws_skew) {
            m_sc.step(&[0.0, 0.0], &[Some(y)], 1.0, w * scale);
        }
        let got_sc = m_sc.predict_scales(&[0.0, 0.0])[0];
        assert!(
            (got_sc - want_skew).abs() <= 1e-13 * want_skew,
            "scale {scale}: got {got_sc}, want {want_skew}"
        );
    }

    // 4. Unit weights: bit-identical to `S / (W - 1)`.
    let mut m_unit = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
        n_features: 2,
        grace_period: 1e9,
        leaf_prediction: crate::RegLeafPrediction::Mean,
        ..Default::default()
    })
    .unwrap();
    for &y in &ys_skew {
        m_unit.step(&[0.0, 0.0], &[Some(y)], 1.0, 1.0);
    }
    assert_eq!(
        m_unit.predict_scales(&[0.0, 0.0])[0].to_bits(),
        m_unit.trees[0].leaves[0].stats.var().sqrt().to_bits(),
    );

    // 5. Constant target (S == 0): NaN even with many unequal-weight rows.
    let mut m_const = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
        n_features: 2,
        grace_period: 1e9,
        leaf_prediction: crate::RegLeafPrediction::Mean,
        ..Default::default()
    })
    .unwrap();
    for &w in &ws_skew {
        m_const.step(&[0.0, 0.0], &[Some(7.0)], 1.0, w);
    }
    assert!(m_const.predict_scales(&[0.0, 0.0])[0].is_nan());
}

/// `LeafLinear::residual_scale` (used by `predict_scales` on `Model`/`Adaptive`
/// leaves) also uses reliability-weighted variance `S / (W - W2 / W)`, handles
/// fractional weights (`W < 1`) and single-row leaves cleanly, and matches
/// `S / (W - 1)` to the bit at unit weights.
#[test]
fn leaf_linear_residual_scale_uses_reliability_variance() {
    let cfg = HoeffdingTreeRegressorCfg {
        n_features: 2,
        grace_period: 1e9,
        leaf_prediction: RegLeafPrediction::Model,
        leaf_model: LeafLinearCfg {
            kind: crate::LeafLinearKind::Ridge,
            ridge: 1.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut m = HoeffdingTreeRegressor::new(cfg).unwrap();
    let xs = [
        [0.1, -0.2],
        [0.5, 0.3],
        [-0.4, 0.8],
        [0.9, -0.5],
        [-0.2, -0.7],
    ];
    let ys = [1.2, 2.7, -0.5, 3.1, -1.8];
    let ws = [0.05, 0.15, 0.08, 0.12, 0.10]; // W = 0.50 < 1.0
    let mut resids = Vec::new();
    let mut rws = Vec::new();
    for i in 0..xs.len() {
        let st = m.step(&xs[i], &[Some(ys[i])], 1.0, ws[i]);
        if i >= 1 {
            // `has_mean` is true from row 1 onward, so residual is recorded out-of-sample.
            resids.push(ys[i] - st.pred[0]);
            rws.push(ws[i]);
        }
        if i < 2 {
            // Row 0 has no residual; row 1 has only 1 residual (`W - W2/W == 0`),
            // so `residual_scale()` is `None` (falls back to leaf target scale on row 1).
            assert!(m.trees[0].leaf_models[0].residual_scale().is_none());
        }
    }
    let got = m.trees[0].leaf_models[0]
        .residual_scale()
        .expect("positive reliability residual scale with W < 1");
    let want = reliability_var_longhand(&resids, &rws).sqrt();
    assert!(
        (got - want).abs() <= 1e-12 * want,
        "LeafLinear residual_scale: got {got}, want {want}"
    );
    assert_eq!(m.predict_scales(&xs[0])[0].to_bits(), got.to_bits());
}

/// Both sides of `grace_period` on unequal weights for `HoeffdingTreeRegressor`:
/// - Below Kish `grace_period` with huge raw weight (`W >> grace_period`,
///   `n_kish < grace_period`): NO split occurs under `merit_preprune = true`,
///   while frequency weights (`merit_preprune = false`) split immediately.
/// - Above Kish `grace_period` with tiny raw weight (`W << grace_period`,
///   `n_kish >= grace_period`): splits cleanly under `merit_preprune = true`,
///   while frequency weights (`merit_preprune = false`) never even attempt a split.
#[test]
fn grace_period_both_sides_on_unequal_weights() {
    let run_skewed_below = |merit_preprune: bool| {
        let mut m = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
            n_features: 2,
            grace_period: 30.0,
            delta: 0.05,
            min_child_weight: 2.0,
            merit_preprune,
            leaf_prediction: crate::RegLeafPrediction::Mean,
            ..Default::default()
        })
        .unwrap();
        // 10 light rows (w=1) on both sides + 1 heavy row (w=200) on a clean step:
        // raw weight W = 210 >> 30 (splits under frequency weights on row 10!),
        // yet Kish n = 210^2 / (40000 + 10) ≈ 1.10 << 30 (must not split under Kish!).
        for i in 0..10 {
            let x0 = if i % 2 == 0 { -1.0 } else { 1.0 };
            let y = if x0 < 0.0 { -5.0 } else { 5.0 };
            m.step(&[x0, 0.1 * (i as f64)], &[Some(y)], 1.0, 1.0);
        }
        m.step(&[-1.0, 0.0], &[Some(-5.0)], 1.0, 200.0);
        m.n_leaves(0)
    };
    assert_eq!(
        run_skewed_below(true),
        1,
        "raw W=210 >> grace_period=30, but Kish n≈1.10 < 30 must not split"
    );
    assert!(
        run_skewed_below(false) > 1,
        "frequency weights split when raw W=210 >= grace_period=30"
    );

    let run_tiny_above = |merit_preprune: bool| {
        let mut m = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
            n_features: 2,
            grace_period: 25.0,
            delta: 0.05,
            min_child_weight: 5.0,
            merit_preprune,
            leaf_prediction: crate::RegLeafPrediction::Mean,
            ..Default::default()
        })
        .unwrap();
        // 30 rows with unequal tiny weights in [0.008, 0.012]:
        // raw weight W ≈ 0.30 << 25, yet Kish n ≈ 29.4 >= 25!
        let mut s = 91u64;
        for i in 0..30 {
            let x0 = if i % 2 == 0 { -1.0 } else { 1.0 };
            let y = if x0 < 0.0 { -5.0 } else { 5.0 };
            let w = 0.01 + 0.002 * lcg(&mut s);
            m.step(&[x0, lcg(&mut s)], &[Some(y)], 1.0, w);
        }
        m.n_leaves(0)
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

/// Child leaves inherit exact `stats_w2` across a split, and a heavy outlier
/// that drops `n_obs` below `last_split_attempt` clamps `last_split_attempt`
/// so a subsequent scale shift still triggers split attempts after `grace_period`
/// effective observations (never stalling).
#[test]
fn child_inherits_stats_w2_and_outlier_drop_does_not_stall_splits() {
    let mut m = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
        n_features: 2,
        grace_period: 20.0,
        delta: 0.05,
        min_child_weight: 5.0,
        leaf_prediction: crate::RegLeafPrediction::Mean,
        ..Default::default()
    })
    .unwrap();
    // 1. 40 pure-noise rows at w = 1 -> two failed split attempts (`last_split_attempt = 40`).
    let mut s = 77u64;
    for _ in 0..40 {
        m.step(&[lcg(&mut s), lcg(&mut s)], &[Some(0.0)], 1.0, 1.0);
    }
    assert_eq!(m.n_leaves(0), 1);
    assert!(m.trees[0].leaves[0].last_split_attempt >= 39.0);

    // 2. Regime shifts to weight 10_000 with clean step signal.
    // On row 1 of the new regime, `n_obs` drops from 40 to ~1.01, clamping
    // `last_split_attempt`. Within 25 rows of the new regime (Kish n ≈ 25),
    // it MUST split (without clamping it would wait until Kish n >= 60).
    for i in 0..25 {
        let x0 = if i % 2 == 0 { -1.0 } else { 1.0 };
        let y = if x0 < 0.0 { -4.0 } else { 4.0 } + 0.1 * lcg(&mut s);
        m.step(&[x0, lcg(&mut s)], &[Some(y)], 1.0, 10_000.0);
    }
    assert!(
        m.n_leaves(0) > 1,
        "outlier clamp must let new regime split within grace_period rows"
    );
    // Child leaves must have inherited positive `stats_w2` and valid `predict_scales`.
    for lf in &m.trees[0].leaves {
        assert!(lf.stats_w2 > 0.0 && lf.stats_w2.is_finite());
    }
    assert!(m.predict_scales(&[-1.0, 0.0])[0].is_finite());
    assert!(m.predict_scales(&[1.0, 0.0])[0].is_finite());
    // Save/restore roundtrip preserves `stats_w2` and `predict_scales` to the bit.
    let restored = HoeffdingTreeRegressor::restore(&m.state()).unwrap();
    assert_eq!(
        m.predict_scales(&[-1.0, 0.0])[0].to_bits(),
        restored.predict_scales(&[-1.0, 0.0])[0].to_bits()
    );
    // Missing `stats_w2` at the current schema is refused; schema 72, the
    // last released before it, seeds `stats_w2 = stats.n`.
    let mut damaged = m.clone();
    damaged.trees[0].leaves[0].stats_w2 = 0.0;
    let s74 = damaged.state();
    assert!(HoeffdingTreeRegressor::restore(&s74).is_err());
    let s72 = State {
        schema_version: 72,
        model: s74.model,
    };
    let seeded = HoeffdingTreeRegressor::restore(&s72).unwrap();
    assert_eq!(
        seeded.trees[0].leaves[0].stats_w2.to_bits(),
        seeded.trees[0].leaves[0].stats.n.to_bits()
    );
}

/// [`ObsKishGuard`] skips per-row `obs[0].total_w_w2()` scans while staying
/// bit-identical to scanning on every row across unit, scaled, varying,
/// outlier-drop, extreme-magnitude, fractional-grace, and save/restore streams.
#[test]
fn obs_kish_guard_matches_exact_scan_on_every_row_and_weight_regime() {
    let run_pair = |grace: f64, weights: &[f64], save_at: Option<usize>| {
        let cfg = HoeffdingTreeRegressorCfg {
            n_features: 4,
            grace_period: grace,
            delta: 0.05,
            min_child_weight: 5.0,
            max_slots: 16,
            leaf_prediction: crate::RegLeafPrediction::Mean,
            ..Default::default()
        };
        let mut fast = HoeffdingTreeRegressor::new(cfg.clone()).unwrap();
        let mut exact = HoeffdingTreeRegressor::new(cfg).unwrap();
        let mut s = 12345u64;
        for (i, &w) in weights.iter().enumerate() {
            let x = [lcg(&mut s), lcg(&mut s), lcg(&mut s), lcg(&mut s)];
            let y = if x[0] < 0.0 { -2.0 } else { 2.0 } + 0.5 * x[1] + 0.1 * lcg(&mut s);
            // Force exact `obs[0].total_w_w2()` scan on every row of `exact`.
            for lf in &mut exact.trees[0].leaves {
                lf.kish_guard.reset();
            }
            let sf = fast.step(&x, &[Some(y)], 1.0, w);
            let se = exact.step(&x, &[Some(y)], 1.0, w);
            assert_eq!(
                sf.pred[0].to_bits(),
                se.pred[0].to_bits(),
                "pred mismatch at row {i} (w={w}, grace={grace})"
            );
            if save_at == Some(i) {
                fast = HoeffdingTreeRegressor::restore(&fast.state()).unwrap();
                assert_eq!(fast, exact, "restored state diverged at row {i}");
            }
        }
        assert_eq!(fast.state().model, exact.state().model);
        assert_eq!(fast, exact);
    };

    // 1. Unit weights (multiple splits + failed attempts + mid-stream restore).
    let w_unit = vec![1.0; 700];
    run_pair(50.0, &w_unit, Some(173));

    // 2. Scaled constant weights (tiny and large).
    let w_tiny = vec![0.007; 500];
    run_pair(40.0, &w_tiny, Some(120));
    let w_big = vec![64.0; 500];
    run_pair(40.0, &w_big, Some(120));

    // 3. Random unequal weights + heavy outlier drops + tiny dips + extreme weights.
    let mut s = 999u64;
    let mut w_mix = Vec::with_capacity(600);
    for i in 0..600 {
        let w = match i {
            95 => 50_000.0,  // massive outlier dropping Kish n far below last_split_attempt
            150 => 1.0e-12,  // tiny dip right near boundary
            210 => 1.0e-160, // subnormal w^2 underflow -> must disarm safely
            260 => 1.0e150,  // huge w^2 overflow -> must disarm safely
            _ => 0.2 + 3.0 * (0.5 + 0.5 * lcg(&mut s)),
        };
        w_mix.push(w);
    }
    run_pair(35.5, &w_mix, Some(180));

    // 4. Fractional grace_period <= 1.0 (guard stays disarmed).
    let w_small = vec![1.0; 40];
    run_pair(0.5, &w_small, None);
}

/// Rows whose squared weights are lost in the sum of squares' rounding, but
/// not their weights in the sum of weights, leave the count since the last
/// attempt unread (`W - W_at > 0`, `W2 - W2_at = 0`). The guard stands down
/// there, so the attempt comes on the row a scan makes it on, and a save and
/// load before that row changes nothing. Armed on a count of 0, it skipped
/// that row and tried one row later.
#[test]
fn a_split_is_tried_on_time_where_the_squared_weights_are_lost_in_rounding() {
    // The rows since the attempt at W = 2 weigh 4e-3, their squares 4e-11 in
    // steps of 1e-16, each under half an ulp of 2; then 6e-3 takes their Kish
    // count, (1e-2)^2 / 3.6e-5 = 2.8, past the grace period of 2.
    let mut weights = vec![1.0, 1.0];
    weights.extend(std::iter::repeat_n(1e-8, 400_000));
    weights.extend([6e-3, 1e-8]);
    let due = weights.len() - 2;
    for radius in [None, Some(0.5)] {
        let cfg = HoeffdingTreeRegressorCfg {
            n_features: 1,
            grace_period: 2.0,
            min_child_weight: 1.0,
            leaf_prediction: crate::RegLeafPrediction::Mean,
            radius,
            ..Default::default()
        };
        let mut fast = HoeffdingTreeRegressor::new(cfg.clone()).unwrap();
        let mut exact = HoeffdingTreeRegressor::new(cfg).unwrap();
        for (i, &w) in weights.iter().enumerate() {
            if i == due {
                let loaded = HoeffdingTreeRegressor::restore(&fast.state()).unwrap();
                let at = |mut m: HoeffdingTreeRegressor| {
                    m.step(&[0.0], &[Some(1.0)], 1.0, w);
                    m.trees[0].leaves[0].last_split_attempt
                };
                assert_eq!(at(loaded), at(fast.clone()), "{radius:?}: loaded before it");
                assert!((fast.trees[0].leaves[0].last_split_attempt - 2.0).abs() < 1e-12);
            }
            exact.trees[0].leaves[0].kish_guard.reset();
            for m in [&mut fast, &mut exact] {
                m.step(&[0.0], &[Some(1.0)], 1.0, w);
            }
            if i >= due {
                let at = |m: &HoeffdingTreeRegressor| m.trees[0].leaves[0].last_split_attempt;
                assert!(
                    (at(&fast) - 2.01).abs() < 1e-9,
                    "{radius:?}: tried on row {i}"
                );
                assert_eq!(at(&fast), at(&exact), "{radius:?}, row {i}");
            }
        }
        assert_eq!(fast.state().model, exact.state().model);
    }
}

/// When the guard arms: where nothing has come since the attempt, and where
/// what has can be told from rounding in both sums; not where either sum's
/// part since the attempt is lost, or within the rounding of being so.
#[test]
fn the_guard_arms_only_on_sums_it_can_read() {
    let arms = |w: f64, w2: f64| {
        let mut g = ObsKishGuard::default();
        g.arm(w, w2, 2.0, 2.0, 200.0, 1);
        g.consume_safe(1.0, 1.0)
    };
    assert!(arms(2.0, 2.0), "nothing since the attempt");
    assert!(arms(3.0, 3.0), "a unit row since");
    assert!(
        arms(2.0, 2.0 + 1e-12),
        "no weight since: a count of 0 is right"
    );
    assert!(!arms(2.004, 2.0), "its squares lost");
    assert!(!arms(2.004, 2.0 + 1e-12), "its squares in the rounding");
    assert!(arms(2.004, 2.0 + 1e-4), "both read");
    assert!(!arms(2.0 + 1e-9, 2.0 + 1e-4), "its weight in the rounding");
}
