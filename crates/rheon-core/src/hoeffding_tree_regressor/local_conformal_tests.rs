//! Unit tests and Lei et al. (2018) §5.2 hand-computed oracles for locally
//! scaled normalized conformal intervals (`leaf_interval_kind = Conformal`) on
//! [`HoeffdingTreeRegressor`].

use std::collections::VecDeque;

use super::*;
use crate::leaf_linear::{LeafLinearCfg, LeafLinearKind, LeafQuantileCfg, RegLeafPrediction};
use crate::normalized_conformal::{
    DEFAULT_LEAF_CONFORMAL_WINDOW_ROWS, LeafIntervalKind, NormalizedConformal, NormalizedScore,
};

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (((*s >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
}

fn approx_normal(s: &mut u64) -> f64 {
    // Irwin-Hall sum of 12 U[-1, 1]/2 scaled to unit variance (mean 0, sd 1).
    let mut sum = 0.0;
    for _ in 0..12 {
        sum += 0.5 * (lcg(s) + 1.0);
    }
    sum - 6.0
}

/// Pure hand-computation oracle of Lei et al. (2018) §5.2 weighted finite-sample
/// conformal quantile over `(score, weight)` calibration entries.
fn hand_lei2018_quantile(entries: &[(f64, f64)], coverage: f64) -> Option<f64> {
    let n = entries.len();
    if n == 0 {
        return None;
    }
    let rank = coverage * ((n + 1) as f64);
    if rank > n as f64 {
        return None;
    }
    let mut sorted = entries.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let all_eq = sorted
        .iter()
        .all(|e| e.1.to_bits() == sorted[0].1.to_bits());
    if all_eq {
        let k = (rank.ceil() as usize).clamp(1, n);
        return Some(sorted[k - 1].0);
    }
    let total_w: f64 = sorted.iter().map(|e| e.1).sum();
    let w_bar = total_w / (n as f64);
    let target = coverage * (total_w + w_bar);
    let mut cum = 0.0;
    for &(sc, w) in &sorted {
        cum += w;
        if cum >= target - 1e-15 * total_w {
            return Some(sc);
        }
    }
    sorted.last().map(|e| e.0)
}

/// Hand-computed Lei et al. (2018) §5.2 oracle on a fixed 2-leaf partition:
/// verifies exact normalized scores `R_i = |y_i - pred_i| / s(leaf_i)`, exact
/// finite-sample quantile `q_hat = R_{ceil((n+1)(1-alpha))}`, exact sliding
/// window eviction, exact sample-size withholding (`n = 8` withheld vs `n = 9`
/// emitted at `0.9`), and exact emitted `[pred - q_hat * s, pred + q_hat * s]`
/// to `< 1e-12` on both unit weights and unequal weights.
#[test]
fn hand_computed_lei2018_fixed_partition_unit_and_weighted() {
    for &weighted in &[false, true] {
        let win = 25usize;
        let levels = vec![0.5, 0.9];
        let cfg = HoeffdingTreeRegressorCfg {
            n_features: 2,
            n_targets: 1,
            grace_period: 12.0,
            delta: 0.05,
            min_child_weight: 3.0,
            max_slots: 16,
            max_depth: Some(1), // At most one split -> fixed 2-leaf partition thereafter.
            leaf_prediction: RegLeafPrediction::Mean,
            leaf_interval: levels.clone(),
            leaf_interval_kind: LeafIntervalKind::Conformal,
            leaf_conformal_window_rows: Some(win),
            ..Default::default()
        };
        let mut m = HoeffdingTreeRegressor::new(cfg).unwrap();
        let mut s = if weighted { 0xBEEF_5201 } else { 0xCAFE_5200 };
        let mut window: VecDeque<(f64, f64)> = VecDeque::new();
        let mut saw_split = false;
        let mut checked_after_split = 0usize;
        let mut saw_50_only = false;
        let mut saw_both = false;

        for i in 0..160 {
            let right = (i & 1) == 1;
            let x0 = if right {
                1.0 + 0.1 * lcg(&mut s)
            } else {
                -1.0 + 0.1 * lcg(&mut s)
            };
            let x1 = lcg(&mut s);
            let x = [x0, x1];
            let sigma = if right { 2.0 } else { 0.2 };
            let y = if right { 6.0 } else { -6.0 } + sigma * approx_normal(&mut s);
            let w = if weighted {
                0.3 + 1.7 * 0.5 * (lcg(&mut s) + 1.0)
            } else {
                1.0
            };

            // Read pre-row prediction and leaf scale before learning.
            let pre_pred = m.predict(&x, 1.0).pred[0];
            let pre_scale = m.predict_scales(&x)[0];
            let iv50 = m.predict_interval(&x, 0.5)[0];
            let iv90 = m.predict_interval(&x, 0.9)[0];
            let st = m.step(&x, &[Some(y)], 1.0, w);

            if m.n_leaves(0) == 2 {
                saw_split = true;
            }

            let Some(crate::Extra::LeafInterval { values }) = &st.extra else {
                panic!("row {i}: missing Extra::LeafInterval");
            };
            assert_eq!(values.len(), 4);

            // Compare against exact hand-computed Lei et al. 2018 §5.2 oracle.
            let slice: Vec<(f64, f64)> = window.iter().copied().collect();
            for (li, &c) in levels.iter().enumerate() {
                let want_q = hand_lei2018_quantile(&slice, c);
                let got_q = m.leaf_conformal_quantile(0, c);
                let (lo_got, hi_got) = (values[2 * li], values[2 * li + 1]);
                let (p_iv, lo_iv, hi_iv) = if li == 0 { iv50 } else { iv90 };
                assert_eq!(p_iv.to_bits(), st.pred[0].to_bits());
                assert_eq!(lo_iv.to_bits(), lo_got.to_bits());
                assert_eq!(hi_iv.to_bits(), hi_got.to_bits());

                match (
                    want_q,
                    pre_pred.is_finite(),
                    pre_scale.is_finite() && pre_scale > 0.0,
                ) {
                    (Some(q_hat), true, true) => {
                        let got_q_pre = got_q;
                        let _ = got_q_pre; // post-step quantile updated below
                        let want_lo = pre_pred - q_hat * pre_scale;
                        let want_hi = pre_pred + q_hat * pre_scale;
                        assert!(
                            (lo_got - want_lo).abs() < 1e-12,
                            "weighted={weighted} row={i} c={c}: lo got={lo_got} want={want_lo}"
                        );
                        assert!(
                            (hi_got - want_hi).abs() < 1e-12,
                            "weighted={weighted} row={i} c={c}: hi got={hi_got} want={want_hi}"
                        );
                    }
                    _ => {
                        assert!(
                            lo_got.is_nan() && hi_got.is_nan(),
                            "weighted={weighted} row={i} c={c}: expected NaN, got ({lo_got}, {hi_got})"
                        );
                    }
                }
            }

            if values[0].is_finite() && values[2].is_nan() {
                saw_50_only = true;
            }
            if values[0].is_finite() && values[2].is_finite() {
                saw_both = true;
                // Non-crossing nesting: 50% interval sits inside 90% interval.
                assert!(values[2] <= values[0] && values[1] <= values[3]);
                if saw_split {
                    checked_after_split += 1;
                }
            }

            // Advance hand oracle window with exact normalized score R_i = |y - pred| / s(leaf).
            if pre_pred.is_finite() && pre_scale.is_finite() && pre_scale > 0.0 {
                let norm = (y - pre_pred).abs() / pre_scale;
                if window.len() == win {
                    window.pop_front();
                }
                window.push_back((norm, w));
            }
            // Verify post-step quantile matches hand oracle too.
            let post_slice: Vec<(f64, f64)> = window.iter().copied().collect();
            for &c in &levels {
                match (
                    hand_lei2018_quantile(&post_slice, c),
                    m.leaf_conformal_quantile(0, c),
                ) {
                    (Some(w_q), Some(g_q)) => {
                        assert!(
                            (g_q - w_q).abs() < 1e-12,
                            "post-step quantile mismatch weighted={weighted} row={i} c={c}: got={g_q} want={w_q}"
                        );
                    }
                    (None, None) => {}
                    (w_q, g_q) => panic!(
                        "post-step readiness mismatch weighted={weighted} row={i} c={c}: got={g_q:?} want={w_q:?}"
                    ),
                }
            }
        }
        assert!(saw_split, "tree should split into 2 fixed leaves");
        assert!(saw_50_only, "0.5 should identify before 0.9");
        assert!(saw_both, "both 0.5 and 0.9 must emit");
        assert!(checked_after_split > 100);
    }
}

/// Two-noise-level heteroscedastic stream (quiet left sigma = 0.05 vs noisy
/// right sigma = 0.50): locally scaled normalized conformal achieves
/// near-nominal 90% coverage on BOTH sides with much wider intervals on the
/// noisy side, across `Mean`, `Adaptive` (Perceptron), and `Adaptive` (Ridge).
#[test]
fn two_noise_level_stream_achieves_nominal_per_side_coverage() {
    for (label, pred_mode, model_kind) in [
        ("mean", RegLeafPrediction::Mean, LeafLinearKind::Perceptron),
        (
            "adaptive_perc",
            RegLeafPrediction::Adaptive,
            LeafLinearKind::Perceptron,
        ),
        (
            "adaptive_ridge",
            RegLeafPrediction::Adaptive,
            LeafLinearKind::Ridge,
        ),
    ] {
        let cfg = HoeffdingTreeRegressorCfg {
            n_features: 2,
            n_targets: 1,
            grace_period: 100.0,
            delta: 1e-5,
            leaf_prediction: pred_mode,
            leaf_model: LeafLinearCfg {
                kind: model_kind,
                ..Default::default()
            },
            leaf_interval: vec![0.9],
            leaf_interval_kind: LeafIntervalKind::Conformal,
            ..Default::default()
        };
        let mut m = HoeffdingTreeRegressor::new(cfg.clone()).unwrap();
        let mut s = 0x2026_0696_u64;
        let (mut hit_l, mut n_l, mut wid_l) = (0usize, 0usize, 0.0);
        let (mut hit_r, mut n_r, mut wid_r) = (0usize, 0usize, 0.0);

        for i in 0..6_000 {
            let x0 = lcg(&mut s);
            let x1 = lcg(&mut s);
            let right = x0 > 0.0;
            let noise = if right { 0.5 } else { 0.05 } * approx_normal(&mut s);
            let y = if right {
                2.0 - 3.0 * x1
            } else {
                -1.0 + 2.0 * x1
            } + noise;
            let st = m.step(&[x0, x1], &[Some(y)], 1.0, 1.0);
            assert!(m.state_bytes() <= m.reserved_bytes());
            assert!(m.reserved_bytes() <= cfg.cap());
            if i >= 4_000 {
                let Some(crate::Extra::LeafInterval { values }) = &st.extra else {
                    panic!("missing LeafInterval");
                };
                let (lo, hi) = (values[0], values[1]);
                assert!(lo.is_finite() && hi.is_finite() && lo <= hi);
                let hit = usize::from(y >= lo && y <= hi);
                if right {
                    hit_r += hit;
                    n_r += 1;
                    wid_r += hi - lo;
                } else {
                    hit_l += hit;
                    n_l += 1;
                    wid_l += hi - lo;
                }
            }
        }
        let cov_l = hit_l as f64 / n_l as f64;
        let cov_r = hit_r as f64 / n_r as f64;
        let mean_w_l = wid_l / n_l as f64;
        let mean_w_r = wid_r / n_r as f64;
        assert!(
            (0.85..=0.95).contains(&cov_l),
            "{label}: quiet left coverage {cov_l:.4} out of [0.85, 0.95] (width={mean_w_l:.4})"
        );
        assert!(
            (0.85..=0.95).contains(&cov_r),
            "{label}: noisy right coverage {cov_r:.4} out of [0.85, 0.95] (width={mean_w_r:.4})"
        );
        assert!(
            mean_w_r > 2.5 * mean_w_l,
            "{label}: noisy right width ({mean_w_r:.4}) should exceed 2.5x quiet left ({mean_w_l:.4})"
        );
    }
}

/// Edge cases: unready / zero leaf scale never divides by zero or pollutes
/// calibration; zero-weight rows touch zero state; weight rescaling leaves
/// mean-leaf normalized conformal bit-identical; save/load is bit-identical and
/// corrupt states are refused.
#[test]
fn edge_cases_degenerate_scales_zero_weights_scale_invariance_and_roundtrip() {
    // 1. Constant target (zero leaf variance -> scale = NaN): must withhold
    //    cleanly and record zero calibration scores, then calibrate cleanly
    //    once spread appears.
    let cfg = HoeffdingTreeRegressorCfg {
        n_features: 1,
        n_targets: 1,
        grace_period: 1e9,
        leaf_prediction: RegLeafPrediction::Mean,
        leaf_interval: vec![0.5, 0.9],
        leaf_interval_kind: LeafIntervalKind::Conformal,
        leaf_conformal_window_rows: Some(20),
        ..Default::default()
    };
    let mut m = HoeffdingTreeRegressor::new(cfg.clone()).unwrap();
    for _ in 0..15 {
        let st = m.step(&[1.0], &[Some(5.0)], 1.0, 1.0);
        let Some(crate::Extra::LeafInterval { values }) = &st.extra else {
            panic!("missing extra");
        };
        assert!(values.iter().all(|v| v.is_nan()));
    }
    assert_eq!(m.trees[0].leaf_conformal.as_ref().unwrap().len(), 0);
    // First non-constant row has pre-row scale NaN -> still 0 scores; next row has scale > 0 -> score enters!
    let _ = m.step(&[1.0], &[Some(6.0)], 1.0, 1.0);
    assert_eq!(m.trees[0].leaf_conformal.as_ref().unwrap().len(), 0);
    let _ = m.step(&[1.0], &[Some(4.0)], 1.0, 1.0);
    assert_eq!(m.trees[0].leaf_conformal.as_ref().unwrap().len(), 1);
    // At n = 1, 0.5 is identified (0.5 * 2 <= 1) while 0.9 is still withheld (0.9 * 2 > 1).
    let iv50 = m.predict_interval(&[1.0], 0.5)[0];
    let iv90 = m.predict_interval(&[1.0], 0.9)[0];
    assert!(iv50.1.is_finite() && iv50.2.is_finite());
    assert!(iv90.1.is_nan() && iv90.2.is_nan());

    // 2. Weight-scale invariance (w vs 0.1 * w vs 64.0 * w) + zero-weight invariance.
    let run = |scale_w: f64, insert_zero: bool| {
        let mut tree = HoeffdingTreeRegressor::new(cfg.clone()).unwrap();
        let mut rng = 0x1234_5678_u64;
        let mut out = Vec::new();
        for i in 0..60 {
            let x = [lcg(&mut rng)];
            let y = 2.0 + approx_normal(&mut rng);
            let w = scale_w;
            if insert_zero && i % 5 == 2 {
                let zst = tree.step(&[1e6], &[Some(1e9)], 1.0, 0.0);
                // Zero-weight row still gets a valid interval once ready.
                if i >= 15 {
                    let Some(crate::Extra::LeafInterval { values }) = &zst.extra else {
                        panic!("missing extra");
                    };
                    assert!(values.iter().all(|v| v.is_finite()));
                }
            }
            let st = tree.step(&x, &[Some(y)], 1.0, w);
            out.push((st.pred[0], st.extra));
        }
        (tree, out)
    };
    let (base_tree, base_out) = run(1.0, false);
    let (_, zero_out) = run(1.0, true);
    let (_, w01_out) = run(0.1, false);
    let (_, w64_out) = run(64.0, false);
    for i in 0..base_out.len() {
        assert_eq!(base_out[i].0.to_bits(), zero_out[i].0.to_bits());
        let (
            Some(crate::Extra::LeafInterval { values: a }),
            Some(crate::Extra::LeafInterval { values: b }),
            Some(crate::Extra::LeafInterval { values: c }),
            Some(crate::Extra::LeafInterval { values: d }),
        ) = (&base_out[i].1, &zero_out[i].1, &w01_out[i].1, &w64_out[i].1)
        else {
            panic!("missing extra");
        };
        for j in 0..4 {
            assert_eq!(
                a[j].to_bits(),
                b[j].to_bits(),
                "zero-weight row {i} slot {j}"
            );
            assert_eq!(a[j].to_bits(), d[j].to_bits(), "w=64 row {i} slot {j}");
            if a[j].is_finite() {
                assert!(
                    (a[j] - c[j]).abs() < 1e-12,
                    "w=0.1 row {i} slot {j}: {} vs {}",
                    a[j],
                    c[j]
                );
            } else {
                assert!(c[j].is_nan());
            }
        }
    }

    // 3. Save/load round-trip bit-identity + corruption refusal.
    let bytes = rmp_serde::to_vec_named(&base_tree.state()).unwrap();
    let decoded: State = rmp_serde::from_slice(&bytes).unwrap();
    let mut restored = HoeffdingTreeRegressor::restore(&decoded).unwrap();
    assert_eq!(base_tree, restored);
    let mut live = base_tree.clone();
    let mut rng = 0x9999_u64;
    for _ in 0..30 {
        let x = [lcg(&mut rng)];
        let y = 2.0 + approx_normal(&mut rng);
        let a = live.step(&x, &[Some(y)], 1.0, 1.0);
        let b = restored.step(&x, &[Some(y)], 1.0, 1.0);
        assert_eq!(a.pred[0].to_bits(), b.pred[0].to_bits());
        assert_eq!(a.extra, b.extra);
    }

    // Corrupt: missing leaf_conformal when enabled.
    let mut bad = base_tree.clone();
    bad.trees[0].leaf_conformal = None;
    assert!(HoeffdingTreeRegressor::restore(&bad.state()).is_err());

    // Corrupt: unexpected leaf_conformal when disabled.
    let mut plain = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg::default()).unwrap();
    plain.trees[0].leaf_conformal = Some(NormalizedConformal::new(10));
    assert!(HoeffdingTreeRegressor::restore(&plain.state()).is_err());

    // Corrupt: wrong window_rows in saved calibrator.
    let mut wrong_win = base_tree.clone();
    wrong_win.trees[0].leaf_conformal = Some(NormalizedConformal::new(15));
    assert!(HoeffdingTreeRegressor::restore(&wrong_win.state()).is_err());
}

/// `NormalizedConformal::push_decayed` matches exact hand-computed exponentially
/// weighted quantile under `half_life` decay and stays finite/sound over long
/// streams without underflow.
#[test]
fn normalized_conformal_exponential_decay_and_underflow_safety() {
    let lam = 0.5_f64.powf(1.0 / 5.0); // half_life = 5 rows
    let mut nc = NormalizedConformal::new(30);
    let mut hand: VecDeque<(f64, f64)> = VecDeque::new();
    let scores = [
        0.4, 2.1, 0.9, 1.5, 3.2, 0.2, 1.8, 0.7, 2.6, 1.1, 0.5, 1.3, 0.8, 2.4, 0.3,
    ];
    for (i, &sc) in scores.iter().enumerate() {
        let w = 1.0 + 0.25 * (i % 3) as f64;
        nc.push_decayed(sc, w, lam);
        for e in &mut hand {
            e.1 *= lam;
        }
        hand.push_back((sc, w));
        let slice: Vec<(f64, f64)> = hand.iter().copied().collect();
        for &c in &[0.5, 0.8, 0.9] {
            assert_eq!(
                nc.quantile(c).map(f64::to_bits),
                hand_lei2018_quantile(&slice, c).map(f64::to_bits),
                "step {i} c={c}"
            );
        }
    }
    // Rapid decay (half_life = 1) over 1,500 rows: old subnormal weights drop cleanly,
    // remaining entries stay strictly positive and `sound` holds.
    let mut fast = NormalizedConformal::new(200);
    for i in 0..1_500 {
        fast.push_decayed(0.1 + (i % 10) as f64 * 0.2, 1.0, 0.5);
    }
    assert!(fast.sound(200));
    assert!(fast.quantile(0.9).is_some_and(|q| q.is_finite() && q > 0.0));
    // Direct degenerate inputs to NormalizedConformal are ignored cleanly.
    let len_before = fast.len();
    for (bad_s, bad_w) in [
        (f64::NAN, 1.0),
        (f64::INFINITY, 1.0),
        (-0.1, 1.0),
        (1.0, 0.0),
        (1.0, -1.0),
        (1.0, f64::NAN),
    ] {
        fast.push(bad_s, bad_w);
    }
    assert_eq!(fast.len(), len_before);
    assert!(fast.interval(1.0, 0.0, 0.9).is_none());
    assert!(fast.interval(1.0, f64::NAN, 0.9).is_none());
    assert!(fast.interval(f64::NAN, 1.0, 0.9).is_none());
    let _ = NormalizedScore {
        score: 0.0,
        weight: 1.0,
    };
}

/// Config validation refusals and byte-cap accounting for `leaf_interval_kind = Conformal`.
#[test]
fn config_refusals_and_byte_cap_accounting() {
    let base = HoeffdingTreeRegressorCfg {
        n_features: 2,
        n_targets: 1,
        max_slots: 8,
        leaf_interval: vec![0.9],
        leaf_interval_kind: LeafIntervalKind::Conformal,
        leaf_conformal_window_rows: Some(20),
        leaf_prediction: crate::RegLeafPrediction::Mean,
        ..Default::default()
    };
    base.validate().unwrap();
    assert_eq!(
        base.tree_extra_bytes(),
        NormalizedConformal::reserve_bytes(20)
    );
    assert_eq!(
        HoeffdingTreeRegressorCfg {
            leaf_conformal_window_rows: None,
            leaf_prediction: crate::RegLeafPrediction::Mean,
            ..base.clone()
        }
        .effective_leaf_conformal_window_rows(),
        DEFAULT_LEAF_CONFORMAL_WINDOW_ROWS
    );

    // Exact cap boundary: min_state_bytes passes, min_state_bytes - 1 fails.
    let need = base.min_state_bytes();
    HoeffdingTreeRegressorCfg {
        max_state_bytes: Some(need),
        leaf_prediction: crate::RegLeafPrediction::Mean,
        ..base.clone()
    }
    .validate()
    .unwrap();
    let e = HoeffdingTreeRegressorCfg {
        max_state_bytes: Some(need - 1),
        leaf_prediction: crate::RegLeafPrediction::Mean,
        ..base.clone()
    }
    .validate()
    .unwrap_err();
    assert!(e.contains(&need.to_string()), "{e}");

    // Refusal cases:
    let cases: Vec<(HoeffdingTreeRegressorCfg, &str)> = vec![
        (
            HoeffdingTreeRegressorCfg {
                leaf_interval: vec![],
                leaf_interval_kind: LeafIntervalKind::Conformal,
                leaf_conformal_window_rows: None,
                leaf_prediction: crate::RegLeafPrediction::Mean,
                ..base.clone()
            },
            "leaf_interval is not set",
        ),
        (
            HoeffdingTreeRegressorCfg {
                leaf_interval: vec![],
                leaf_interval_kind: LeafIntervalKind::Quantile,
                leaf_conformal_window_rows: Some(20),
                leaf_prediction: crate::RegLeafPrediction::Mean,
                ..base.clone()
            },
            "leaf_interval is not set",
        ),
        (
            HoeffdingTreeRegressorCfg {
                leaf_interval: vec![0.9],
                leaf_interval_kind: LeafIntervalKind::Quantile,
                leaf_quantiles: Some(LeafQuantileCfg::default()),
                leaf_conformal_window_rows: Some(20),
                leaf_prediction: crate::RegLeafPrediction::Mean,
                ..base.clone()
            },
            "applies only when leaf_interval_kind is \"conformal\"",
        ),
        (
            HoeffdingTreeRegressorCfg {
                leaf_quantiles: Some(LeafQuantileCfg::default()),
                leaf_prediction: crate::RegLeafPrediction::Mean,
                ..base.clone()
            },
            "leaf_quantiles applies only when leaf_interval_kind is \"quantile\"",
        ),
        (
            HoeffdingTreeRegressorCfg {
                leaf_conformal_window_rows: Some(0),
                leaf_prediction: crate::RegLeafPrediction::Mean,
                ..base.clone()
            },
            "must be at least 1",
        ),
        (
            HoeffdingTreeRegressorCfg {
                leaf_interval: vec![0.9],
                leaf_conformal_window_rows: Some(8),
                leaf_prediction: crate::RegLeafPrediction::Mean,
                ..base.clone()
            },
            "too short to identify coverage 0.9",
        ),
        (
            HoeffdingTreeRegressorCfg {
                leaf_interval: vec![0.95],
                leaf_conformal_window_rows: Some(18),
                leaf_prediction: crate::RegLeafPrediction::Mean,
                ..base.clone()
            },
            "Raise leaf_conformal_window_rows to at least 19",
        ),
    ];
    for (c, needle) in cases {
        let err = c.validate().unwrap_err();
        assert!(err.contains(needle), "expected {needle:?} in {err:?}");
    }
    // Boundary pass: 9 for 0.9, 19 for 0.95.
    HoeffdingTreeRegressorCfg {
        leaf_interval: vec![0.9],
        leaf_conformal_window_rows: Some(9),
        ..base.clone()
    }
    .validate()
    .unwrap();
    HoeffdingTreeRegressorCfg {
        leaf_interval: vec![0.95],
        leaf_conformal_window_rows: Some(19),
        leaf_prediction: crate::RegLeafPrediction::Mean,
        ..base
    }
    .validate()
    .unwrap();
}
