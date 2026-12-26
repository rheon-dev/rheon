//! Direct `river 0.26.1` oracle parity, 20-seed accuracy comparison, and
//! property tests for shared online linear leaves ([`LeafLinear`]) and
//! regressor prediction intervals ([`LeafQuantiles`], [`LocalConformalInterval`]).

use faer::linalg::solvers::Solve;
use faer::prelude::*;
use proptest::prelude::*;
use rheon_core::{
    HoeffdingTreeRegressor, HoeffdingTreeRegressorCfg, LeafLinear, LeafLinearCfg, LeafLinearKind,
    LeafQuantileCfg, LocalConformalInterval, OnlineModel, RegLeafPrediction, State,
};

/// Exact weighted centered batch Ridge oracle via `faer` partial-pivot LU
/// (shares no arithmetic with `LeafLinear`'s packed Cholesky).
#[test]
fn ridge_leaf_matches_exact_batch_ridge_lu_oracle() {
    let k = 4;
    let ridge = 2.5;
    let cfg = LeafLinearCfg {
        kind: LeafLinearKind::Ridge,
        ridge,
        standardize: false,
        ..Default::default()
    };
    let mut leaf = LeafLinear::new(k, &cfg);
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut ws = Vec::new();
    let mut s = 0x05EE_D621_u64;
    for i in 0..250 {
        let x = [
            lcg(&mut s) * 2.0,
            lcg(&mut s) * 5.0 + 3.0,
            lcg(&mut s) * 0.25 - 1.0,
            lcg(&mut s) * 3.0,
        ];
        let y = 1.5 + 2.0 * x[0] - 3.5 * x[1] + 0.75 * x[2] - 0.4 * x[3] + 0.1 * lcg(&mut s);
        let w = if i % 3 == 0 { 2.0 } else { 0.5 };
        leaf.update(&x, y, w, 0.0, i > 0, RegLeafPrediction::Model, &cfg);
        xs.push(x);
        ys.push(y);
        ws.push(w);
    }
    let w_tot: f64 = ws.iter().sum();
    let mut x_mean = [0.0; 4];
    let mut y_mean = 0.0;
    for ((x, &y), &w) in xs.iter().zip(&ys).zip(&ws) {
        for j in 0..k {
            x_mean[j] += w * x[j];
        }
        y_mean += w * y;
    }
    for m in &mut x_mean {
        *m /= w_tot;
    }
    y_mean /= w_tot;
    let mut a = Mat::<f64>::zeros(k, k);
    let mut b = Mat::<f64>::zeros(k, 1);
    for ((x, &y), &w) in xs.iter().zip(&ys).zip(&ws) {
        for i in 0..k {
            let dxi = x[i] - x_mean[i];
            b[(i, 0)] += w * dxi * (y - y_mean);
            for j in 0..k {
                a[(i, j)] += w * dxi * (x[j] - x_mean[j]);
            }
        }
    }
    let mean_w = w_tot / ws.len() as f64;
    for i in 0..k {
        a[(i, i)] += ridge * mean_w;
    }
    let beta = a.partial_piv_lu().solve(&b);
    let intercept = y_mean - (0..k).map(|j| beta[(j, 0)] * x_mean[j]).sum::<f64>();
    let x_test = [0.7, 5.2, -0.8, 1.3];
    let expected = intercept + (0..k).map(|j| beta[(j, 0)] * x_test[j]).sum::<f64>();
    let got = leaf.predict_model(&x_test).unwrap();
    assert!(
        (got - expected).abs() < 1e-11,
        "ridge leaf mismatch vs faer LU: got={got}, expected={expected}"
    );
    assert!(leaf.sound(k, &cfg));
}

/// The standardized ridge leaf's fit, written from its definition and solved
/// by `faer`'s partial-pivot LU: with `z_j = (x_j − m_j)/s_j` (`m`, `s` the
/// rows' weighted mean and population sd) and `W` the rows' weight,
///
/// ```text
/// (ZᵀΩZ/W + (ridge/W) I) b = ZᵀΩ(y − ȳ)/W + (ridge/W) (s ⊙ prior),   β = b / s
/// ```
///
/// the prior shrinking the slopes toward `prior` in standardized units.
/// Returns `(intercept, β)`.
fn standardized_ridge_oracle(
    xs: &[[f64; 4]],
    ys: &[f64],
    ws: &[f64],
    ridge: f64,
    prior: Option<&[f64]>,
) -> (f64, Vec<f64>) {
    let k = 4;
    let w_tot: f64 = ws.iter().sum();
    let mut m = [0.0; 4];
    let mut y_bar = 0.0;
    for ((x, &y), &w) in xs.iter().zip(ys).zip(ws) {
        for j in 0..k {
            m[j] += w * x[j] / w_tot;
        }
        y_bar += w * y / w_tot;
    }
    let mut s = [0.0; 4];
    for (x, &w) in xs.iter().zip(ws) {
        for j in 0..k {
            s[j] += w * (x[j] - m[j]) * (x[j] - m[j]) / w_tot;
        }
    }
    for v in &mut s {
        *v = v.sqrt();
    }
    let mean_w = w_tot / ws.len() as f64;
    let pen = ridge / (w_tot / mean_w);
    let mut a = Mat::<f64>::zeros(k, k);
    let mut b = Mat::<f64>::zeros(k, 1);
    for ((x, &y), &w) in xs.iter().zip(ys).zip(ws) {
        for i in 0..k {
            let zi = (x[i] - m[i]) / s[i];
            b[(i, 0)] += w * zi * (y - y_bar) / w_tot;
            for j in 0..k {
                a[(i, j)] += w * zi * (x[j] - m[j]) / s[j] / w_tot;
            }
        }
    }
    for i in 0..k {
        a[(i, i)] += pen;
        if let Some(p) = prior {
            b[(i, 0)] += pen * s[i] * p[i];
        }
    }
    let bz = a.partial_piv_lu().solve(&b);
    let beta: Vec<f64> = (0..k).map(|j| bz[(j, 0)] / s[j]).collect();
    let intercept = y_bar - (0..k).map(|j| beta[j] * m[j]).sum::<f64>();
    (intercept, beta)
}

/// The standardized ridge leaf (`standardize = true`, the default) against
/// [`standardized_ridge_oracle`], at the root and in a child that inherits
/// the parent's slopes as its prior across a split. Features on scales from
/// 0.25 to 5 and weights 0.5 and 2: the standardization is what the oracle
/// checks.
#[test]
fn standardized_ridge_leaf_and_its_inherited_prior_match_a_faer_oracle() {
    let ridge = 40.0;
    let cfg = LeafLinearCfg {
        kind: LeafLinearKind::Ridge,
        ridge,
        standardize: true,
        ..Default::default()
    };
    let mut s = 0x0516_7d2e_u64;
    let mut draw = |slope: [f64; 4], n: usize| {
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        let mut ws = Vec::new();
        for i in 0..n {
            let x = [
                lcg(&mut s) * 2.0,
                lcg(&mut s) * 5.0 + 3.0,
                lcg(&mut s) * 0.25 - 1.0,
                lcg(&mut s) * 3.0,
            ];
            let y = 1.5 + (0..4).map(|j| slope[j] * x[j]).sum::<f64>() + 0.3 * lcg(&mut s);
            xs.push(x);
            ys.push(y);
            ws.push(if i % 3 == 0 { 2.0 } else { 0.5 });
        }
        (xs, ys, ws)
    };
    let x_test = [0.7, 5.2, -0.8, 1.3];
    let predict = |(c, b): &(f64, Vec<f64>)| c + (0..4).map(|j| b[j] * x_test[j]).sum::<f64>();

    let (px, py, pw) = draw([2.0, -3.5, 0.75, -0.4], 200);
    let mut parent = LeafLinear::new(4, &cfg);
    for (i, ((x, &y), &w)) in px.iter().zip(&py).zip(&pw).enumerate() {
        parent.update(x, y, w, 0.0, i > 0, RegLeafPrediction::Model, &cfg);
    }
    let parent_fit = standardized_ridge_oracle(&px, &py, &pw, ridge, None);
    let got = parent.predict_model(&x_test).unwrap();
    let want = predict(&parent_fit);
    assert!(
        (got - want).abs() < 1e-10 * want.abs().max(1.0),
        "root: got {got}, faer {want}"
    );

    // The child's region has other slopes; the prior pulls toward the parent's.
    let mut child = parent.inherit();
    let (cx, cy, cw) = draw([1.0, -2.0, 3.0, 0.5], 60);
    for (i, ((x, &y), &w)) in cx.iter().zip(&cy).zip(&cw).enumerate() {
        child.update(x, y, w, 0.0, i > 0, RegLeafPrediction::Model, &cfg);
    }
    let child_fit = standardized_ridge_oracle(&cx, &cy, &cw, ridge, Some(&parent_fit.1));
    let got = child.predict_model(&x_test).unwrap();
    let want = predict(&child_fit);
    assert!(
        (got - want).abs() < 1e-10 * want.abs().max(1.0),
        "child: got {got}, faer {want}"
    );
    // And the prior is felt: without it the fit is another one.
    let free = predict(&standardized_ridge_oracle(&cx, &cy, &cw, ridge, None));
    assert!(
        (free - want).abs() > 1e-3,
        "the prior moved nothing: {free} vs {want}"
    );
}

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

/// Exact row-by-row parity between unstandardized `LeafLinear(Perceptron)` and
/// `river 0.26.1`'s `linear_model.LinearRegression(optimizer=SGD(0.01),
/// intercept_lr=0.01, l2=0.05)`.
#[test]
fn unstandardized_perceptron_matches_river_linear_regression_to_1e_12() {
    let cfg = LeafLinearCfg {
        kind: LeafLinearKind::Perceptron,
        learning_rate: 0.01,
        l2: 0.05,
        standardize: false,
        ..Default::default()
    };
    let mut leaf = LeafLinear::new(2, &cfg);
    let mut s = 0x621001_u64;
    // Reference outputs measured on river 0.26.1 LinearRegression(SGD(0.01), l2=0.05).
    let river_refs: [(usize, f64); 6] = [
        (1, -0.028_866_441_033_242_762),
        (5, 0.011_396_308_736_063_385),
        (20, 0.396_286_992_153_547_73),
        (50, 0.681_070_166_893_692_2),
        (100, 1.068_045_014_812_222_7),
        (199, 0.457_736_254_258_036_9),
    ];
    for i in 0..200 {
        let x0 = lcg(&mut s);
        let x1 = lcg(&mut s);
        let eps = lcg(&mut s);
        let x = [x0, x1];
        let y = 1.5 + 2.5 * x0 - 1.2 * x1 + 0.1 * eps;
        let pred = leaf.predict_model(&x).unwrap_or(0.0);
        if let Some(&(_, want)) = river_refs.iter().find(|&&(idx, _)| idx == i) {
            assert!(
                (pred - want).abs() < 1e-12,
                "step {i}: got {pred:.16}, river {want:.16}, diff={:e}",
                (pred - want).abs()
            );
        }
        leaf.update(&x, y, 1.0, 0.0, i > 0, RegLeafPrediction::Model, &cfg);
    }
    assert!(leaf.sound(2, &cfg));
}

/// 20-seed piecewise-linear benchmark against `river 0.26.1`'s
/// `HoeffdingTreeRegressor` (`mean = 0.5272`, `model = 0.3468`,
/// `adaptive = 0.3462` mean tail MAE over the identical 20 streams).
#[test]
fn twenty_seed_piecewise_linear_matches_or_beats_river_oracle() {
    let run_grid = |mode: RegLeafPrediction, lm: LeafLinearCfg| -> (f64, f64) {
        let mut sum = 0.0;
        let mut mx = 0.0_f64;
        for seed in 1..=20u64 {
            let mut m = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
                n_features: 3,
                n_targets: 1,
                grace_period: 40.0,
                delta: 1e-2,
                max_slots: 32,
                leaf_prediction: mode,
                leaf_model: lm.clone(),
                ..Default::default()
            })
            .unwrap();
            let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut err = 0.0;
            let mut n_eval = 0usize;
            for i in 0..2000 {
                let x = [lcg(&mut s), lcg(&mut s), lcg(&mut s)];
                let eps = lcg(&mut s);
                let y = if x[0] <= 0.0 {
                    2.0 + 3.0 * x[0] - 1.5 * x[1] + 0.8 * x[2] + 0.1 * eps
                } else {
                    -2.0 - 2.5 * x[0] + 2.0 * x[1] - 0.6 * x[2] + 0.1 * eps
                };
                let step = m.step(&x, &[Some(y)], 1.0, 1.0);
                if i >= 1000 && step.pred[0].is_finite() {
                    err += (y - step.pred[0]).abs();
                    n_eval += 1;
                }
            }
            let mae = err / n_eval as f64;
            sum += mae;
            mx = mx.max(mae);
        }
        (sum / 20.0, mx)
    };

    let (mae_mean, _) = run_grid(RegLeafPrediction::Mean, LeafLinearCfg::default());
    let (mae_raw_sgd, _) = run_grid(
        RegLeafPrediction::Adaptive,
        LeafLinearCfg {
            kind: LeafLinearKind::Perceptron,
            learning_rate: 0.01,
            standardize: false,
            ..Default::default()
        },
    );
    let (mae_std_perc, _) = run_grid(
        RegLeafPrediction::Adaptive,
        LeafLinearCfg {
            kind: LeafLinearKind::Perceptron,
            learning_rate: 0.05,
            standardize: true,
            ..Default::default()
        },
    );
    let (mae_ridge, max_ridge) = run_grid(
        RegLeafPrediction::Adaptive,
        LeafLinearCfg {
            kind: LeafLinearKind::Ridge,
            ridge: 0.1,
            standardize: true,
            ..Default::default()
        },
    );

    eprintln!(
        "20-seed HTR tail MAE: mean={mae_mean:.4}, adaptive_raw_sgd={mae_raw_sgd:.4}, \
         adaptive_std_perc={mae_std_perc:.4}, adaptive_ridge={mae_ridge:.4} (max={max_ridge:.4}) \
         [river 0.26.1: mean=0.5272, adaptive=0.3462]"
    );

    // Raw SGD matches river 0.26.1's 0.3462 closely; standardized perceptron
    // and online ridge beat river decisively (>2x lower tail MAE).
    assert!(
        mae_raw_sgd < mae_mean * 0.70 && mae_raw_sgd < 0.37,
        "adaptive raw SGD should match river (0.3462), got {mae_raw_sgd}"
    );
    assert!(
        mae_std_perc < 0.18,
        "standardized perceptron should beat river (<0.18 vs 0.3462), got {mae_std_perc}"
    );
    assert!(
        mae_ridge < 0.18,
        "online ridge adaptive leaves should beat river (<0.18 vs 0.3462), got {mae_ridge}"
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn linear_and_quantile_tree_keeps_prequential_cap_and_roundtrip_invariants(
        use_ridge in any::<bool>(),
        standardize in any::<bool>(),
        use_quantiles in any::<bool>(),
        split_at in 10usize..80,
        rows in prop::collection::vec(
            (
                prop::array::uniform2(-5.0_f64..5.0_f64),
                -20.0_f64..20.0_f64,
                prop_oneof![Just(0.0_f64), 0.25_f64..3.0_f64],
            ),
            90..110
        )
    ) {
        let cfg = HoeffdingTreeRegressorCfg {
            n_features: 2,
            n_targets: 1,
            grace_period: 15.0,
            delta: 0.05,
            max_slots: 8,
            leaf_prediction: RegLeafPrediction::Adaptive,
            leaf_model: LeafLinearCfg {
                kind: if use_ridge { LeafLinearKind::Ridge } else { LeafLinearKind::Perceptron },
                learning_rate: 0.02,
                ridge: 0.5,
                standardize,
                ..Default::default()
            },
            leaf_quantiles: use_quantiles.then_some(LeafQuantileCfg {
                relative_accuracy: 0.02,
                max_bins: 32,
            }),
            max_state_bytes: Some(12_000),
            ..Default::default()
        };
        let mut whole = HoeffdingTreeRegressor::new(cfg.clone()).unwrap();
        let mut parted = HoeffdingTreeRegressor::new(cfg.clone()).unwrap();
        let mut lc = LocalConformalInterval::new(1, &[0.8], 0.05, true).unwrap();

        for (i, &(x, y, w)) in rows.iter().enumerate() {
            if i == split_at {
                let bytes = rmp_serde::to_vec_named(&parted.state()).unwrap();
                let decoded: State = rheon_testkit::decode_state(&bytes).unwrap();
                parted = HoeffdingTreeRegressor::restore(&decoded).unwrap();
            }
            let pre = whole.predict(&x, 1.0);
            let sc = whole.predict_scales(&x)[0];
            let s_whole = whole.step(&x, &[Some(y)], 1.0, w);
            let s_part = parted.step(&x, &[Some(y)], 1.0, w);
            let _ = lc.step_target(0, s_whole.pred[0], sc, Some(y), w, 1.0);

            prop_assert_eq!(pre.pred[0].to_bits(), s_whole.pred[0].to_bits());
            prop_assert_eq!(pre.n_eff.to_bits(), s_whole.n_eff.to_bits());
            prop_assert_eq!(s_whole.pred[0].to_bits(), s_part.pred[0].to_bits());
            prop_assert!(whole.state_bytes() <= whole.reserved_bytes());
            prop_assert!(whole.reserved_bytes() <= cfg.cap());
            if use_quantiles {
                let iv = whole.predict_interval(&x, 0.8)[0];
                if iv.1.is_finite() && iv.2.is_finite() {
                    prop_assert!(iv.1 <= iv.2);
                }
            }
        }
        prop_assert!(lc.sound());
    }
}

/// End-to-end weight-scale invariance (`c = 1e-6` and `c = 1e6`) across tree
/// and rule learners backed by [`LeafLinear`]: `HoeffdingTreeRegressor` (both
/// ridge and perceptron leaves), `AmRules`, and `ArfRegressor`.
#[test]
fn leaf_linear_models_are_weight_scale_invariant_end_to_end() {
    use rheon_core::{AmRules, AmRulesCfg, ArfRegressor, ArfRegressorCfg};

    let mut s = 0x1234_ABCD_5678_u64;
    let rows: Vec<([f64; 3], f64, f64)> = (0..60)
        .map(|i| {
            let x = [lcg(&mut s) * 2.0, lcg(&mut s) * 2.0, lcg(&mut s) * 2.0];
            let y = 1.0 + 2.5 * x[0] - 1.5 * x[1] + 0.5 * x[2] + 0.05 * lcg(&mut s);
            let w = 0.5 + 0.5 * f64::from((i as u32) % 4);
            (x, y, w)
        })
        .collect();
    let probe = [0.6, -0.4, 0.3];

    // 1. HoeffdingTreeRegressor (Ridge & Perceptron, Model prediction)
    for kind in [LeafLinearKind::Ridge, LeafLinearKind::Perceptron] {
        let build = || {
            HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
                n_features: 3,
                n_targets: 1,
                grace_period: 1e9, // isolate leaf-learner invariance cleanly
                leaf_prediction: RegLeafPrediction::Model,
                leaf_model: LeafLinearCfg {
                    kind,
                    ridge: 2.0,
                    learning_rate: 0.05,
                    l2: 0.1,
                    standardize: true,
                    ..Default::default()
                },
                ..Default::default()
            })
            .unwrap()
        };
        let run = |scale: f64| {
            let mut m = build();
            for &(x, y, w) in &rows {
                m.step(&x, &[Some(y)], 1.0, w * scale);
            }
            m.predict(&probe, 1.0).pred[0]
        };
        let base = run(1.0);
        for scale in [1e-6, 1e6] {
            let got = run(scale);
            assert!(
                (got - base).abs() <= 1e-10 * (1.0 + base.abs()),
                "HTR {kind:?} scale={scale:e}: got={got}, base={base}"
            );
        }
    }

    // 2. AmRules (Ridge & Perceptron default rule)
    for kind in [LeafLinearKind::Ridge, LeafLinearKind::Perceptron] {
        let build = || {
            AmRules::new(AmRulesCfg {
                n_features: 3,
                n_targets: 1,
                n_min: 1e9,
                pred_type: RegLeafPrediction::Model,
                pred_model: LeafLinearCfg {
                    kind,
                    ridge: 2.0,
                    learning_rate: 0.05,
                    l2: 0.1,
                    standardize: true,
                    ..Default::default()
                },
                ..Default::default()
            })
            .unwrap()
        };
        let run = |scale: f64| {
            let mut m = build();
            for &(x, y, w) in &rows {
                m.step(&x, &[Some(y)], 1.0, w * scale);
            }
            m.predict(&probe, 1.0).pred[0]
        };
        let base = run(1.0);
        for scale in [1e-6, 1e6] {
            let got = run(scale);
            assert!(
                (got - base).abs() <= 1e-10 * (1.0 + base.abs()),
                "AmRules {kind:?} scale={scale:e}: got={got}, base={base}"
            );
        }
    }

    // 3. ArfRegressor (Ridge & Perceptron leaves)
    for kind in [LeafLinearKind::Ridge, LeafLinearKind::Perceptron] {
        let build = || {
            ArfRegressor::new(ArfRegressorCfg {
                n_features: 3,
                n_targets: 1,
                n_models: 3,
                grace_period: 1e9,
                leaf_prediction: RegLeafPrediction::Model,
                leaf_model: LeafLinearCfg {
                    kind,
                    ridge: 2.0,
                    learning_rate: 0.05,
                    l2: 0.1,
                    standardize: true,
                    ..Default::default()
                },
                ..Default::default()
            })
            .unwrap()
        };
        let run = |scale: f64| {
            let mut m = build();
            for &(x, y, w) in &rows {
                m.step(&x, &[Some(y)], 1.0, w * scale);
            }
            m.predict(&probe, 1.0).pred[0]
        };
        let base = run(1.0);
        for scale in [1e-6, 1e6] {
            let got = run(scale);
            assert!(
                (got - base).abs() <= 1e-10 * (1.0 + base.abs()),
                "ArfRegressor {kind:?} scale={scale:e}: got={got}, base={base}"
            );
        }
    }
}
