use super::*;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

fn default_cfg(k: usize, m: usize) -> HoeffdingTreeRegressorCfg {
    HoeffdingTreeRegressorCfg {
        n_features: k,
        n_targets: m,
        leaf_prediction: crate::RegLeafPrediction::Mean,
        ..Default::default()
    }
}

/// Pure-Rust `libm` only: no platform `f64::{ln, log2, exp, ...}` calls in
/// the regressor's library code, so every split and state fixture is
/// bit-identical across macOS, Linux and Windows.
#[test]
fn no_platform_math_library_is_called() {
    let files = [
        (
            "hoeffding_tree_regressor.rs",
            include_str!("../hoeffding_tree_regressor.rs"),
        ),
        ("qo.rs", include_str!("qo.rs")),
        ("leaf_linear.rs", include_str!("../leaf_linear.rs")),
    ];
    let platform = [
        ".ln(", ".ln_1p(", ".log(", ".log2(", ".log10(", ".exp(", ".exp2(", ".exp_m1(", ".powf(",
        ".powi(", ".sin(", ".cos(", ".tan(", ".sinh(", ".cosh(", ".tanh(", ".asin(", ".acos(",
        ".atan(", ".atan2(", ".cbrt(", ".hypot(", "f64::ln", "f64::exp", "f64::pow",
    ];
    for (name, src) in files {
        let code = src.split("#[cfg(test)]").next().unwrap();
        for call in platform {
            assert!(
                !code.contains(call),
                "{name} calls `{call}`: route it through `libm`"
            );
        }
    }
}

#[test]
fn validation_refuses_bad_settings() {
    assert!(HoeffdingTreeRegressor::new(default_cfg(0, 1)).is_err());
    assert!(HoeffdingTreeRegressor::new(default_cfg(2, 0)).is_err());
    assert!(
        HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
            grace_period: 0.0,
            leaf_prediction: crate::RegLeafPrediction::Mean,
            ..default_cfg(2, 1)
        })
        .is_err()
    );
    assert!(
        HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
            delta: 0.0,
            leaf_prediction: crate::RegLeafPrediction::Mean,
            ..default_cfg(2, 1)
        })
        .is_err()
    );
    assert!(
        HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
            delta: 1.0,
            leaf_prediction: crate::RegLeafPrediction::Mean,
            ..default_cfg(2, 1)
        })
        .is_err()
    );
    assert!(
        HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
            tau: -0.1,
            leaf_prediction: crate::RegLeafPrediction::Mean,
            ..default_cfg(2, 1)
        })
        .is_err()
    );
    assert!(
        HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
            min_child_weight: 0.5,
            leaf_prediction: crate::RegLeafPrediction::Mean,
            ..default_cfg(2, 1)
        })
        .is_err()
    );
    assert!(
        HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
            radius: Some(0.0),
            leaf_prediction: crate::RegLeafPrediction::Mean,
            ..default_cfg(2, 1)
        })
        .is_err()
    );
    assert!(
        HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
            max_slots: 1,
            leaf_prediction: crate::RegLeafPrediction::Mean,
            ..default_cfg(2, 1)
        })
        .is_err()
    );
    assert!(
        HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
            max_state_bytes: Some(0),
            leaf_prediction: crate::RegLeafPrediction::Mean,
            ..default_cfg(2, 1)
        })
        .is_err()
    );
    assert!(
        HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
            max_state_bytes: Some((64 << 20) + 1),
            leaf_prediction: crate::RegLeafPrediction::Mean,
            ..default_cfg(2, 1)
        })
        .is_ok()
    );
    let min_b = default_cfg(4, 2).min_state_bytes();
    assert!(
        HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
            max_state_bytes: Some(min_b - 1),
            leaf_prediction: crate::RegLeafPrediction::Mean,
            ..default_cfg(4, 2)
        })
        .is_err()
    );
    assert!(
        HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
            max_state_bytes: Some(min_b),
            leaf_prediction: crate::RegLeafPrediction::Mean,
            ..default_cfg(4, 2)
        })
        .is_ok()
    );
}

#[test]
fn qo_fixes_partition_and_left_child_stats() {
    // Feed a clean step function y = -5 for x < 0 and y = +5 for x > 0.
    // After the first split, the left child must start with mean ~ -5 (not 0)
    // and weight equal to the observations sent left (not the full parent).
    let mut m = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
        n_features: 2,
        n_targets: 1,
        grace_period: 100.0,
        radius: Some(0.25),
        max_slots: 32,
        leaf_prediction: crate::RegLeafPrediction::Mean,
        ..Default::default()
    })
    .unwrap();
    let mut seed = 2026u64;
    let mut split_at = None;
    for i in 0..400 {
        let x0 = lcg(&mut seed);
        let x1 = lcg(&mut seed);
        let y = if x0 <= 0.0 { -5.0 } else { 5.0 };
        m.step(&[x0, x1], &[Some(y)], 1.0, 1.0);
        if m.n_leaves(0) > 1 {
            split_at = Some(i);
            break;
        }
    }
    assert!(
        split_at.is_some(),
        "tree should have split on step function"
    );
    let tree = &m.trees[0];
    let left_mean = tree.leaves[0].stats.mean;
    let right_mean = tree.leaves[1].stats.mean;
    let total_w = tree.leaves[0].stats.n + tree.leaves[1].stats.n;
    assert!(
        (total_w - tree.target_weight).abs() < 1e-9,
        "children weights must sum to parent weight: {total_w} vs {}",
        tree.target_weight
    );
    assert!(
        left_mean < -3.0,
        "left child mean should be near -5, got {left_mean}"
    );
    assert!(
        right_mean > 3.0,
        "right child mean should be near +5, got {right_mean}"
    );
}

#[test]
fn learns_multi_target_with_sparse_nulls() {
    let mut m = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
        n_features: 3,
        n_targets: 2,
        grace_period: 50.0,
        leaf_prediction: crate::RegLeafPrediction::Mean,
        ..Default::default()
    })
    .unwrap();
    let mut seed = 314u64;
    let mut mse0 = 0.0;
    let mut mse1 = 0.0;
    let mut n1 = 0usize;
    for i in 0..2500 {
        let x = [lcg(&mut seed), lcg(&mut seed), lcg(&mut seed)];
        let y0 = if x[0] > 0.0 { 2.0 } else { -2.0 } + 0.1 * lcg(&mut seed);
        let y1 = if x[1] > 0.0 { 3.0 } else { -3.0 } + 0.1 * lcg(&mut seed);
        let y1_opt = (i % 2 == 0).then_some(y1);
        let s = m.step(&x, &[Some(y0), y1_opt], 1.0, 1.0);
        if i >= 1500 {
            mse0 += (s.pred[0] - y0).powi(2);
            if y1_opt.is_some() {
                mse1 += (s.pred[1] - y1).powi(2);
                n1 += 1;
            }
        }
    }
    assert!(m.n_leaves(0) >= 2 && m.n_leaves(1) >= 2);
    assert!(mse0 / 1000.0 < 0.25, "mse0={}", mse0 / 1000.0);
    assert!(mse1 / (n1 as f64) < 0.35, "mse1={}", mse1 / (n1 as f64));
    let mut tw = Vec::new();
    assert!(m.target_n_eff_into(&mut tw));
    assert_eq!(tw, vec![2500.0, 1250.0]);
}

#[test]
fn zero_weight_rows_leave_state_identical_to_the_byte() {
    let cfg = HoeffdingTreeRegressorCfg {
        n_features: 4,
        n_targets: 2,
        grace_period: 40.0,
        leaf_prediction: crate::RegLeafPrediction::Mean,
        ..Default::default()
    };
    let mut plain = HoeffdingTreeRegressor::new(cfg.clone()).unwrap();
    let mut spliced = HoeffdingTreeRegressor::new(cfg).unwrap();
    let mut seed = 888u64;
    // Zero-weight first row with wild features/targets.
    let s0 = spliced.step(
        &[1e5, -1e5, 42.0, -42.0],
        &[Some(1e4), Some(-1e4)],
        0.0,
        0.0,
    );
    assert!(s0.pred.iter().all(|v| v.is_nan()));
    assert_eq!(s0.n_eff, 0.0);
    for i in 0..1000 {
        if i % 5 == 0 {
            let wild = [
                lcg(&mut seed) * 100.0,
                lcg(&mut seed) * 100.0,
                lcg(&mut seed) * 100.0,
                lcg(&mut seed) * 100.0,
            ];
            let p_before = spliced.predict(&wild, 1.0);
            let s_zero = spliced.step(&wild, &[Some(999.0), Some(-999.0)], 1.0, 0.0);
            assert_eq!(
                p_before
                    .pred
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                s_zero.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
        let x = [
            lcg(&mut seed),
            lcg(&mut seed),
            lcg(&mut seed),
            lcg(&mut seed),
        ];
        let y0 = 2.0 * x[0] - x[1];
        let y1 = x[2] * x[2] - x[3];
        let a = plain.step(&x, &[Some(y0), Some(y1)], 1.0, 1.0);
        let b = spliced.step(&x, &[Some(y0), Some(y1)], 1.0, 1.0);
        assert_eq!(
            a.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(a.n_eff.to_bits(), b.n_eff.to_bits());
    }
    assert_eq!(
        rmp_serde::to_vec(&plain.state()).unwrap(),
        rmp_serde::to_vec(&spliced.state()).unwrap()
    );
}

#[test]
fn memory_cap_never_exceeded_and_resumes_to_the_byte() {
    let cap = 8_000u64; // fits ~2 active leaves at k=4, max_slots=16
    let cfg = HoeffdingTreeRegressorCfg {
        n_features: 4,
        n_targets: 1,
        grace_period: 30.0,
        tau: 0.1,
        max_slots: 16,
        max_state_bytes: Some(cap),
        leaf_prediction: crate::RegLeafPrediction::Mean,
        ..Default::default()
    };
    let mut whole = HoeffdingTreeRegressor::new(cfg.clone()).unwrap();
    let mut resumed = HoeffdingTreeRegressor::new(cfg).unwrap();
    let mut seed = 1234u64;
    let mut saw_capped = false;
    for i in 0..3500 {
        let x: Vec<f64> = (0..4).map(|_| lcg(&mut seed) * 2.0).collect();
        let y = x[0] * x[0] + 2.0 * x[1] - x[2] * x[3];
        let a = whole.step(&x, &[Some(y)], 1.0, 1.0);
        let b = resumed.step(&x, &[Some(y)], 1.0, 1.0);
        assert_eq!(
            a.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert!(
            whole.state_bytes() <= cap && whole.reserved_bytes() <= cap,
            "row {i}: bytes={} reserved={} cap={cap}",
            whole.state_bytes(),
            whole.reserved_bytes()
        );
        if whole.trees[0].leaves.iter().any(|l| l.capped) {
            saw_capped = true;
        }
        if i % 333 == 0 {
            let bytes = rmp_serde::to_vec(&resumed.state()).unwrap();
            let decoded: State = rmp_serde::from_slice(&bytes).unwrap();
            resumed = HoeffdingTreeRegressor::restore(&decoded).unwrap();
        }
    }
    assert!(saw_capped, "cap should have deactivated some leaves");
    assert_eq!(
        rmp_serde::to_vec(&whole.state()).unwrap(),
        rmp_serde::to_vec(&resumed.state()).unwrap()
    );
}

#[test]
fn max_depth_drops_observers_at_cap_depth() {
    let mut m = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
        n_features: 3,
        n_targets: 1,
        grace_period: 25.0,
        tau: 0.1,
        max_depth: Some(2),
        leaf_prediction: crate::RegLeafPrediction::Mean,
        ..Default::default()
    })
    .unwrap();
    let mut seed = 77u64;
    for _ in 0..2500 {
        let x = [lcg(&mut seed), lcg(&mut seed), lcg(&mut seed)];
        let y = x[0] * 3.0 + x[1] * 2.0 - x[2];
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    assert!(m.n_leaves(0) >= 2);
    for lf in &m.trees[0].leaves {
        assert!(lf.depth <= 2);
        if lf.depth == 2 && lf.stats.n > 0.0 && !lf.active {
            assert!(lf.obs.is_none());
        }
    }
}

#[test]
fn a_state_of_the_wrong_shape_is_refused() {
    let mut m = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
        n_features: 3,
        n_targets: 1,
        grace_period: 25.0,
        max_slots: 8,
        leaf_prediction: crate::RegLeafPrediction::Mean,
        ..Default::default()
    })
    .unwrap();
    let mut seed = 19u64;
    for _ in 0..400 {
        let x = [lcg(&mut seed), lcg(&mut seed), lcg(&mut seed)];
        let y = 2.0 * x[0] - x[1];
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    assert!(m.n_leaves(0) >= 2);
    let check_refused = |bad: HoeffdingTreeRegressor| {
        let err = HoeffdingTreeRegressor::restore(&bad.state()).unwrap_err();
        assert!(matches!(err, StateError::Invalid(_)), "{err:?}");
    };

    // Wrong target tree count.
    let mut bad = m.clone();
    bad.trees.pop();
    check_refused(bad);

    // Out-of-bounds feature index.
    let mut bad = m.clone();
    bad.trees[0].branches[0].feature = 99;
    check_refused(bad);

    // Cycle in tree topology.
    let mut bad = m.clone();
    bad.trees[0].branches[0].right = NodeRef::Branch(0);
    check_refused(bad);

    // Unsorted QO slots.
    let mut bad = m.clone();
    if let Some(lf) = bad.trees[0].leaves.iter_mut().find(|l| l.obs.is_some()) {
        let slots = &mut lf.obs.as_mut().unwrap()[0].slots;
        if slots.len() >= 2 {
            slots.swap(0, 1);
            check_refused(bad);
        }
    }

    // Slot count exceeding max_slots.
    let mut bad = m.clone();
    if let Some(lf) = bad.trees[0].leaves.iter_mut().find(|l| l.obs.is_some()) {
        let slots = &mut lf.obs.as_mut().unwrap()[0].slots;
        let mut next_idx = slots.last().map_or(0, |s| s.idx) + 1;
        while slots.len() <= 8 {
            slots.push(qo::QoSlot {
                idx: next_idx,
                x_mean: 0.0,
                y_var: TargetVar {
                    n: 1.0,
                    mean: 0.0,
                    s: 0.0,
                },
                w2: 1.0,
            });
            next_idx += 1;
        }
        check_refused(bad);
    }

    // Active and capped simultaneously.
    let mut bad = m.clone();
    bad.trees[0].leaves[0].active = true;
    bad.trees[0].leaves[0].capped = true;
    check_refused(bad);

    // Negative weight.
    let mut bad = m.clone();
    bad.w_sum = -1.0;
    check_refused(bad);

    // Reserved bytes past cap.
    let mut bad = m.clone();
    bad.cfg.max_state_bytes = Some(bad.cfg.min_state_bytes());
    for lf in &mut bad.trees[0].leaves {
        lf.active = true;
        lf.capped = false;
    }
    check_refused(bad);
}

#[test]
fn adaptive_recheck_skips_when_uncapped_and_scales_when_capped() {
    let tight = HoeffdingTreeRegressorCfg {
        n_features: 2,
        n_targets: 1,
        grace_period: 15.2,
        delta: 0.05,
        max_slots: 8,
        max_state_bytes: Some(reg_struct_bytes(16, 15) + 2 * reg_obs_reserve(2, 8)),
        leaf_prediction: crate::RegLeafPrediction::Mean,
        ..Default::default()
    };
    let mut whole = HoeffdingTreeRegressor::new(tight.clone()).unwrap();
    let mut split_m = HoeffdingTreeRegressor::new(tight).unwrap();
    let mut saw_capped = false;
    for i in 0..800 {
        let f0 = ((i * 37) % 100) as f64 / 50.0 - 1.0;
        let f1 = ((i * 53) % 100) as f64 / 50.0 - 1.0;
        let y = 3.0 * f0 - 2.0 * f1 + (if f0 > 0.0 { 4.0 } else { -4.0 });
        whole.step(&[f0, f1], &[Some(y)], 1.0, 1.0);
        if i == 377 {
            let bytes = rmp_serde::to_vec_named(&split_m.state()).unwrap();
            let st: State = rmp_serde::from_slice(&bytes).unwrap();
            split_m = HoeffdingTreeRegressor::restore(&st).unwrap();
        }
        split_m.step(&[f0, f1], &[Some(y)], 1.0, 1.0);
        if whole.trees[0].leaves.iter().any(|l| l.capped) {
            saw_capped = true;
            let active = whole.trees[0]
                .leaves
                .iter()
                .filter(|l| l.active)
                .count()
                .max(1) as u64;
            assert_eq!(whole.trees[0].recheck_interval(&whole.cfg), 16 * active);
        }
    }
    assert!(saw_capped, "expected at least one capped leaf");
    assert_eq!(
        whole, split_m,
        "save/load across adaptive recheck must stay bit-identical"
    );
}

/// `ceil_rows` is `ceil(x).max(1)` as a row count, saturating, for every
/// kind of input: fractions, exact integers, the 2^53 and 4e18 edges, huge
/// values, infinities and a NaN.
#[test]
fn ceil_rows_is_the_float_ceil_as_a_row_count() {
    let reference = |x: f64| -> u64 {
        let g = x.ceil().max(1.0);
        if g >= u64::MAX as f64 {
            u64::MAX
        } else {
            g as u64
        }
    };
    let probes = [
        -f64::INFINITY,
        -1e300,
        -3.0,
        -0.5,
        -0.0,
        0.0,
        5e-324,
        0.1,
        0.999_999_999_999,
        1.0,
        1.000_000_000_000_1,
        1.5,
        199.5,
        200.0,
        200.000_000_1,
        1e9 + 0.5,
        4503599627370495.5,
        4503599627370496.0,
        9007199254740991.0,
        9007199254740992.0,
        9007199254740994.0,
        1e15 + 0.5,
        1e18,
        3.999_999_999_999_999_5e18,
        4e18 - 1024.0,
        4e18,
        4e18 + 1024.0,
        9.2e18,
        1.8e19,
        1.844_674_407_370_955_2e19,
        1e30,
        f64::MAX,
        f64::INFINITY,
        f64::NAN,
    ];
    for x in probes {
        assert_eq!(ceil_rows(x), reference(x), "ceil_rows({x:e})");
    }
    let mut s = 7u64;
    for _ in 0..20_000 {
        let scale = 10f64.powi((lcg(&mut s).abs() * 18.0) as i32);
        let x = lcg(&mut s) * scale;
        assert_eq!(ceil_rows(x), reference(x), "ceil_rows({x:e})");
    }
    assert_eq!(ceil_rows(f64::NAN), 1);
    assert_eq!(ceil_rows(0.25), 1);
    assert_eq!(ceil_rows(200.0), 200);
    assert_eq!(ceil_rows(200.5), 201);
}

fn grow_reg(
    cfg: HoeffdingTreeRegressorCfg,
    n: usize,
    signal: bool,
    seed: u64,
) -> HoeffdingTreeRegressor {
    let k = cfg.n_features;
    let mut m = HoeffdingTreeRegressor::new(cfg).unwrap();
    let mut s = seed;
    for _ in 0..n {
        let x: Vec<f64> = (0..k).map(|_| lcg(&mut s)).collect();
        let e = (0..3).map(|_| lcg(&mut s)).sum::<f64>();
        let y = if signal {
            2.0 * f64::from(u8::from(x[0] > 0.3)) + 0.3 * e
        } else {
            e
        };
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    m
}

/// Pure noise does not split under `merit_preprune`, which now tests
/// whether any split beats none (review 584 M20-5: the ratio alone split at
/// the first attempt and ended at 11 to 67 leaves); without it the ratio
/// test splits as before; a signal splits either way.
#[test]
fn noise_does_not_split_and_a_signal_does() {
    for k in [1, 2, 5] {
        for seed in 1..=3 {
            let m = grow_reg(default_cfg(k, 1), 20_000, false, seed);
            assert_eq!(m.n_leaves(0), 1, "k {k} seed {seed}");
        }
        let off = grow_reg(
            HoeffdingTreeRegressorCfg {
                merit_preprune: false,
                leaf_prediction: crate::RegLeafPrediction::Mean,
                ..default_cfg(k, 1)
            },
            20_000,
            false,
            1,
        );
        assert!(off.n_leaves(0) > 1, "k {k}: the ratio alone splits noise");
        let on = grow_reg(default_cfg(k, 1), 5_000, true, 1);
        assert!(on.n_leaves(0) > 1, "k {k}: a signal splits");
    }
}

/// An XOR target, `y = sign(x₀) sign(x₁)` plus noise: every single split
/// leaves both sides' means at 0, as pure noise does, so no test on a
/// split's own two sides can tell the first split of an XOR from a noise
/// split. Under `merit_preprune` the root never splits, exactly as it does
/// not on noise; without it, FIMT-DD's and river's rule, the tie-break
/// (`eps < tau`) starts a split on whichever feature leads, the children's
/// splits are then real, and the tree learns the target. Held both ways
/// (review 584 B3b: the pre-prune's cost, written in the docs).
#[test]
fn an_xor_target_starts_only_without_the_preprune() {
    let grow = |preprune: bool, seed: u64| {
        let mut m = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
            merit_preprune: preprune,
            leaf_prediction: crate::RegLeafPrediction::Mean,
            ..default_cfg(2, 1)
        })
        .unwrap();
        let mut s = seed;
        let mut sse = 0.0;
        for i in 0..40_000 {
            let x = [lcg(&mut s), lcg(&mut s)];
            let y = x[0].signum() * x[1].signum() + 0.3 * lcg(&mut s);
            let p = m.predict(&x, 1.0).pred[0];
            if i >= 30_000 {
                sse += (y - p) * (y - p);
            }
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        (m.n_leaves(0), sse / 10_000.0)
    };
    for seed in 1..=3 {
        let (leaves, mse) = grow(true, seed);
        assert_eq!(leaves, 1, "seed {seed}: the pre-prune holds the root");
        assert!(mse > 0.9, "seed {seed}: the root's mean, mse {mse}");
        let (leaves, mse) = grow(false, seed);
        assert!(leaves >= 4, "seed {seed}: {leaves} leaves");
        assert!(
            mse < 0.2,
            "seed {seed}: the tie-break learns the XOR, mse {mse}"
        );
    }
}

/// A leaf made at `max_depth` is inactive from its creation (review 584
/// M20-16), so it never holds an observer slot a shallower leaf needs.
#[test]
fn a_leaf_made_at_max_depth_is_inactive() {
    let m = grow_reg(
        HoeffdingTreeRegressorCfg {
            max_depth: Some(1),
            leaf_prediction: crate::RegLeafPrediction::Mean,
            ..default_cfg(1, 1)
        },
        5_000,
        true,
        2,
    );
    assert_eq!(m.n_leaves(0), 2);
    assert!(m.trees[0].leaves.iter().all(|l| !l.active));
}

/// The bytes the model's state holds now, as its own accountant counts them
/// ([`OnlineModel::grown_bytes`]): the whole of it, not none, and not a byte.
#[test]
fn grown_bytes_is_the_trees_reserve() {
    use crate::OnlineModel;
    let m = HoeffdingTreeRegressor::new(default_cfg(2, 1)).unwrap();
    let b = m.grown_bytes().expect("held");
    assert!(b > 1);
    assert_eq!(b, m.reserved_bytes());
}

#[test]
fn linear_leaves_beat_mean_leaves_and_keep_contracts() {
    use crate::leaf_linear::{LeafLinearCfg, LeafLinearKind, RegLeafPrediction};

    let run = |mode: RegLeafPrediction, lm: LeafLinearCfg| {
        let cfg = HoeffdingTreeRegressorCfg {
            n_features: 2,
            n_targets: 1,
            grace_period: 40.0,
            delta: 1e-2,
            max_slots: 16,
            leaf_prediction: mode,
            leaf_model: lm,
            ..Default::default()
        };
        let mut m = HoeffdingTreeRegressor::new(cfg.clone()).unwrap();
        let mut s = 0xDEAD_BEEF_u64;
        let mut mae = 0.0;
        let mut n_eval = 0usize;
        for i in 0..1600 {
            let x = [lcg(&mut s) * 2.0, lcg(&mut s) * 2.0];
            // Piecewise-linear target across x0 = 0.
            let y = if x[0] <= 0.0 {
                1.0 + 3.0 * x[0] - 1.5 * x[1]
            } else {
                -2.0 - 2.5 * x[0] + 2.0 * x[1]
            } + 0.05 * lcg(&mut s);
            // Prequential invariance: predict == step to the bit.
            let pre = m.predict(&x, 1.0);
            let st = m.step(&x, &[Some(y)], 1.0, 1.0);
            assert_eq!(pre.pred[0].to_bits(), st.pred[0].to_bits());
            assert_eq!(pre.n_eff.to_bits(), st.n_eff.to_bits());
            assert!(m.state_bytes() <= m.reserved_bytes());
            assert!(m.reserved_bytes() <= cfg.cap());
            if i >= 800 && st.pred[0].is_finite() {
                mae += (y - st.pred[0]).abs();
                n_eval += 1;
            }
        }
        (m, mae / n_eval as f64)
    };

    let (_, mae_mean) = run(RegLeafPrediction::Mean, LeafLinearCfg::default());
    let (m_perc, mae_perc) = run(
        RegLeafPrediction::Model,
        LeafLinearCfg {
            kind: LeafLinearKind::Perceptron,
            learning_rate: 0.05,
            standardize: true,
            ..Default::default()
        },
    );
    let (m_ridge, mae_ridge) = run(
        RegLeafPrediction::Model,
        LeafLinearCfg {
            kind: LeafLinearKind::Ridge,
            ridge: 0.1,
            standardize: true,
            ..Default::default()
        },
    );
    let (m_adap, mae_adap) = run(
        RegLeafPrediction::Adaptive,
        LeafLinearCfg {
            kind: LeafLinearKind::Ridge,
            ridge: 0.1,
            standardize: true,
            ..Default::default()
        },
    );
    assert!(
        mae_perc < mae_mean * 0.45,
        "perceptron should beat mean: perc={mae_perc}, mean={mae_mean}"
    );
    assert!(
        mae_ridge < mae_mean * 0.25,
        "ridge should beat mean decisively: ridge={mae_ridge}, mean={mae_mean}"
    );
    assert!(
        mae_adap < mae_mean * 0.25,
        "adaptive should select ridge and beat mean: adap={mae_adap}, mean={mae_mean}"
    );
    assert!(m_perc.n_leaves(0) >= 2);
    assert!(m_ridge.n_leaves(0) >= 2);
    assert!(m_adap.n_leaves(0) >= 2);

    // State save/restore bit-identity & corruption checks on linear-leaf tree.
    let bytes = rmp_serde::to_vec_named(&m_adap.state()).unwrap();
    let st: State = rmp_serde::from_slice(&bytes).unwrap();
    let mut restored = HoeffdingTreeRegressor::restore(&st).unwrap();
    assert_eq!(restored, m_adap);
    let mut orig = m_adap.clone();
    let x_next = [0.65, -0.4];
    assert_eq!(
        restored.step(&x_next, &[Some(-3.8)], 1.0, 1.0).pred[0].to_bits(),
        orig.step(&x_next, &[Some(-3.8)], 1.0, 1.0).pred[0].to_bits()
    );
    // Zero-weight row leaves state untouched.
    let before = restored.clone();
    let _ = restored.step(&[1e6, -1e6], &[Some(1e9)], 1.0, 0.0);
    assert_eq!(restored, before);

    // Corruption check: truncated leaf_models is refused on restore.
    let mut bad = m_adap.clone();
    bad.trees[0].leaf_models.pop();
    assert!(HoeffdingTreeRegressor::restore(&bad.state()).is_err());
}

#[test]
fn leaf_quantiles_and_heteroscedastic_local_conformal_intervals() {
    use crate::leaf_linear::{
        LeafLinearCfg, LeafLinearKind, LeafQuantileCfg, LocalConformalInterval, RegLeafPrediction,
    };

    let qcfg = LeafQuantileCfg {
        relative_accuracy: 0.01,
        max_bins: 64,
    };
    let cfg = HoeffdingTreeRegressorCfg {
        n_features: 2,
        n_targets: 1,
        grace_period: 40.0,
        delta: 1e-2,
        max_slots: 16,
        leaf_prediction: RegLeafPrediction::Adaptive,
        leaf_model: LeafLinearCfg {
            kind: LeafLinearKind::Ridge,
            ridge: 0.5,
            standardize: true,
            ..Default::default()
        },
        leaf_quantiles: Some(qcfg),
        max_state_bytes: Some(32_768),
        ..Default::default()
    };
    let mut m = HoeffdingTreeRegressor::new(cfg.clone()).unwrap();
    let mut lc = LocalConformalInterval::new(1, &[0.5, 0.9], 0.05, true).unwrap();
    let mut s = 0x6210_2026_u64;
    let mut q_cov = 0usize;
    let mut q_n = 0usize;
    let mut c_cov = 0usize;
    let mut c_n = 0usize;
    let mut w_low = 0.0;
    let mut n_low = 0usize;
    let mut w_high = 0.0;
    let mut n_high = 0usize;

    for i in 0..3500 {
        let high = lcg(&mut s) > 0.0;
        let mag = 0.35 + 0.8 * (lcg(&mut s) + 1.0);
        let x0 = if high { mag } else { -mag };
        let x1 = lcg(&mut s) * 2.0;
        let x = [x0, x1];
        let z = (lcg(&mut s) + lcg(&mut s) + lcg(&mut s)) * 0.577_350_269;
        let sigma = if high { 2.5 } else { 0.25 };
        // Different means + slopes + noise levels on the two halves.
        let y = if high {
            5.0 + 1.5 * x1 + sigma * z
        } else {
            -5.0 + 1.5 * x1 + sigma * z
        };
        let iv_q = m.predict_interval(&x, 0.90)[0];
        let sc = m.predict_scales(&x)[0];
        let st = m.step(&x, &[Some(y)], 1.0, 1.0);
        let iv_c = lc.step_target(0, st.pred[0], sc, Some(y), 1.0, 1.0);

        assert!(m.state_bytes() <= m.reserved_bytes());
        assert!(m.reserved_bytes() <= cfg.cap());

        if i >= 1200 {
            if iv_q.1.is_finite() && iv_q.2.is_finite() {
                q_n += 1;
                if y >= iv_q.1 && y <= iv_q.2 {
                    q_cov += 1;
                }
            }
            if iv_c[1].0.is_finite() && iv_c[1].1.is_finite() {
                assert!(iv_c[1].0 <= iv_c[0].0 && iv_c[0].1 <= iv_c[1].1);
                c_n += 1;
                if y >= iv_c[1].0 && y <= iv_c[1].1 {
                    c_cov += 1;
                }
                let width = iv_c[1].1 - iv_c[1].0;
                if high {
                    w_high += width;
                    n_high += 1;
                } else {
                    w_low += width;
                    n_low += 1;
                }
            }
        }
    }
    let emp_q = q_cov as f64 / q_n as f64;
    let emp_c = c_cov as f64 / c_n as f64;
    assert!(
        (emp_q - 0.90).abs() < 0.05,
        "leaf quantile 90% coverage out of band: {emp_q}"
    );
    assert!(
        (emp_c - 0.90).abs() < 0.04,
        "local conformal 90% coverage out of band: {emp_c}"
    );
    let width_ratio = (w_high / n_high as f64) / (w_low / n_low as f64);
    assert!(
        width_ratio > 5.0,
        "heteroscedastic local conformal should adapt width by >5x across 10x noise regimes, got {width_ratio}"
    );

    // Save/restore round-trip preserves quantile interval predictions to the bit.
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    let st: State = rmp_serde::from_slice(&bytes).unwrap();
    let back = HoeffdingTreeRegressor::restore(&st).unwrap();
    let probe = [0.8, -0.3];
    let a = m.predict_interval(&probe, 0.90)[0];
    let b = back.predict_interval(&probe, 0.90)[0];
    assert_eq!(a.0.to_bits(), b.0.to_bits());
    assert_eq!(a.1.to_bits(), b.1.to_bits());
    assert_eq!(a.2.to_bits(), b.2.to_bits());

    // Corruption check: truncated leaf_quantiles is refused on restore.
    let mut bad = m.clone();
    bad.trees[0].leaf_quantiles.pop();
    assert!(HoeffdingTreeRegressor::restore(&bad.state()).is_err());
}

/// `leaf_interval`: each row's extra is, per target and per coverage,
/// [`HoeffdingTreeRegressor::predict_interval`] read before the row, NaN
/// beside a withheld prediction; and `leaf_interval` needs `leaf_quantiles`
/// and ascending coverages in `(0, 1)` (PLAN 621).
#[test]
fn leaf_interval_extra_is_the_read_before_the_row() {
    use crate::leaf_linear::{LeafQuantileCfg, RegLeafPrediction};
    let cfg = HoeffdingTreeRegressorCfg {
        n_features: 2,
        n_targets: 2,
        grace_period: 30.0,
        delta: 1e-2,
        min_weight: 5.0,
        leaf_prediction: RegLeafPrediction::Adaptive,
        leaf_quantiles: Some(LeafQuantileCfg::default()),
        leaf_interval: vec![0.5, 0.9],
        ..Default::default()
    };
    let mut m = HoeffdingTreeRegressor::new(cfg.clone()).unwrap();
    let mut s = 0x0621_u64;
    let (mut shown, mut withheld) = (0, 0);
    for i in 0..600 {
        let x = [lcg(&mut s) * 2.0, lcg(&mut s)];
        let y0 = if x[0] > 0.0 { 3.0 + x[1] } else { -3.0 } + 0.3 * lcg(&mut s);
        let y1 = (i % 7 != 3).then(|| 2.0 * x[1] + lcg(&mut s));
        let want: Vec<Vec<(f64, f64, f64)>> = [0.5, 0.9]
            .iter()
            .map(|&c| m.predict_interval(&x, c))
            .collect();
        let st = m.step(
            &x,
            &[Some(y0), y1],
            1.0,
            if i % 11 == 5 { 0.0 } else { 1.0 },
        );
        let Some(crate::Extra::LeafInterval { values }) = &st.extra else {
            panic!("row {i}: no leaf interval: {:?}", st.extra);
        };
        assert_eq!(values.len(), 2 * 2 * 2);
        for t in 0..2 {
            for l in 0..2 {
                let (p, lo, hi) = want[l][t];
                let got = (values[(t * 2 + l) * 2], values[(t * 2 + l) * 2 + 1]);
                assert_eq!(p.to_bits(), st.pred[t].to_bits(), "row {i} target {t}");
                if st.pred[t].is_nan() {
                    assert!(got.0.is_nan() && got.1.is_nan(), "row {i}");
                    withheld += 1;
                } else {
                    assert_eq!(
                        got.0.to_bits(),
                        lo.to_bits(),
                        "row {i} target {t} level {l}"
                    );
                    assert_eq!(
                        got.1.to_bits(),
                        hi.to_bits(),
                        "row {i} target {t} level {l}"
                    );
                    if lo.is_finite() {
                        shown += 1;
                        assert!(lo <= got.1);
                    }
                }
            }
            // Nested: the 50% interval inside the 90%.
            let (a, b) = (values[t * 4], values[t * 4 + 1]);
            let (c, d) = (values[t * 4 + 2], values[t * 4 + 3]);
            if a.is_finite() && c.is_finite() {
                assert!(c <= a && b <= d, "row {i} target {t}");
            }
        }
    }
    assert!(shown > 1500 && withheld > 0, "{shown} {withheld}");

    let refused = |c: HoeffdingTreeRegressorCfg| c.validate().unwrap_err();
    let e = refused(HoeffdingTreeRegressorCfg {
        leaf_quantiles: None,
        leaf_prediction: crate::RegLeafPrediction::Mean,
        ..cfg.clone()
    });
    assert!(e.contains("leaf_interval reads each leaf's sketch"), "{e}");
    let e = refused(HoeffdingTreeRegressorCfg {
        leaf_interval: vec![0.9, 0.5],
        leaf_prediction: crate::RegLeafPrediction::Mean,
        ..cfg.clone()
    });
    assert!(e.contains("in ascending order"), "{e}");
    let e = refused(HoeffdingTreeRegressorCfg {
        leaf_interval: vec![1.0],
        leaf_prediction: crate::RegLeafPrediction::Mean,
        ..cfg.clone()
    });
    assert!(e.contains("above 0 and below 1, but one is 1"), "{e}");
    let e = refused(HoeffdingTreeRegressorCfg {
        leaf_quantiles: Some(LeafQuantileCfg {
            max_bins: 2,
            ..Default::default()
        }),
        leaf_prediction: crate::RegLeafPrediction::Mean,
        ..cfg
    });
    assert!(e.contains("leaf_max_bins must be at least 4"), "{e}");
}

// ---------------------------------------------------------------------------
// PLAN 606: Kish's effective sample size in the split.

/// A standard normal draw from two `lcg` draws (Box and Muller).
fn normal(s: &mut u64) -> f64 {
    let u1 = ((lcg(s) + 1.0) / 2.0).max(1e-300);
    let u2 = (lcg(s) + 1.0) / 2.0;
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// The definition, from the rows themselves: Kish's `n = (sum w)^2 / sum w^2`.
fn kish_def(w: &[f64]) -> f64 {
    let s: f64 = w.iter().sum();
    s * s / w.iter().map(|v| v * v).sum::<f64>()
}

/// The two-sample `t` of the record's definition (PLAN 606, the trial's
/// `w2_regressor.py`), from the rows: each side's weighted mean and
/// spread `sum w (y - m)^2 / sum w`, counted by its Kish `n`.
fn t2_def(yl: &[f64], wl: &[f64], yr: &[f64], wr: &[f64]) -> f64 {
    let mean = |y: &[f64], w: &[f64]| {
        y.iter().zip(w).map(|(a, b)| a * b).sum::<f64>() / w.iter().sum::<f64>()
    };
    let spread = |y: &[f64], w: &[f64], m: f64| {
        y.iter()
            .zip(w)
            .map(|(a, b)| b * (a - m) * (a - m))
            .sum::<f64>()
            / w.iter().sum::<f64>()
    };
    let (ml, mr) = (mean(yl, wl), mean(yr, wr));
    let (nl, nr) = (kish_def(wl), kish_def(wr));
    let pooled = (spread(yl, wl, ml) * nl + spread(yr, wr, mr) * nr) / (nl + nr - 2.0);
    (nl * nr / (nl + nr)) * (ml - mr) * (ml - mr) / pooled
}

/// The trial's two weightings where a weight moves with the feature (PLAN
/// 606, 2026-12-09): a decayed stream whose feature trends with time
/// (`w = 2^(-(n-1-t)/200)`, the weights of a half-life of 200 rows read at
/// the last row), and importance weights `w = exp(3x)`. A cut's side is a
/// union of slots, so its Kish `n` needs each slot's own `W2`: the
/// observer's is the rows' own, as is the Kish `t`, while the per-leaf
/// stand-in `W_l W2 / W` the slots would otherwise need is off by a factor
/// (the trial: left `n` 192 exact against 28.7, and 817 against 211).
#[test]
fn a_cuts_kish_n_and_t_are_its_rows_own_where_weights_move_with_x() {
    let n = 2000;
    for case in ["decay, x trends with time", "importance w = exp(3x)"] {
        let mut s = 606u64;
        let mut ob = QoObserver::default();
        let (mut yl, mut wl, mut yr, mut wr) = (vec![], vec![], vec![], vec![]);
        for t in 0..n {
            let (x, w) = if case.starts_with("decay") {
                let x = (t as f64 / n as f64 + 0.15 * normal(&mut s)).clamp(0.0, 0.999);
                (x, 2f64.powf(-((n - 1 - t) as f64) / 200.0))
            } else {
                let x = ((lcg(&mut s) + 1.0) / 2.0).min(0.999);
                (x, (3.0 * x).exp())
            };
            let y = 0.3 * f64::from(u8::from(x >= 0.5)) + normal(&mut s);
            // Radius 0.5: two slots, `x < 0.5` and `x >= 0.5`, one cut.
            ob.update(x, y, w, 0.5, 32);
            if x < 0.5 {
                yl.push(y);
                wl.push(w);
            } else {
                yr.push(y);
                wr.push(w);
            }
        }
        assert_eq!(ob.slots.len(), 2, "{case}");
        let c = ob.best_split(1.0, true).expect("one cut");
        let (nl, nr) = (
            qo::kish_n(c.left.n, c.left_w2),
            qo::kish_n(c.right.n, c.right_w2),
        );
        let rel = |a: f64, b: f64| (a - b).abs() / b.abs();
        assert!(
            rel(nl, kish_def(&wl)) < 1e-12,
            "{case}: n_l {nl} against {}",
            kish_def(&wl)
        );
        assert!(
            rel(nr, kish_def(&wr)) < 1e-12,
            "{case}: n_r {nr} against {}",
            kish_def(&wr)
        );
        let (t2, df) = kish_t2(&c.left, c.left_w2, &c.right, c.right_w2).unwrap();
        let want = t2_def(&yl, &wl, &yr, &wr);
        assert!(rel(t2, want) < 1e-9, "{case}: t^2 {t2} against {want}");
        assert!(rel(df, nl + nr - 2.0) < 1e-15, "{case}");
        // The per-leaf stand-in, `W_l (W2 / W)` for `W2_l`, is off by more
        // than twice here: the reason each slot keeps its own.
        let (w, w2) = (c.left.n + c.right.n, c.left_w2 + c.right_w2);
        let stand_in = c.left.n * c.left.n / (c.left.n * w2 / w);
        assert!(
            stand_in < nl / 2.0 || stand_in > 2.0 * nl,
            "{case}: the stand-in {stand_in} is near the exact {nl}"
        );
    }
}

/// At unit weights every Kish form is its frequency form to the bit: `W2 =
/// W`, so `n = W (W / W2) = W`, `S / (W - W2 / W) = S / (W - 1)`, and the
/// `t` test is the one at the sides' weights.
#[test]
fn kish_reads_unit_weights_as_counts_to_the_bit() {
    let mut s = 7u64;
    let mut ob = QoObserver::default();
    for _ in 0..3000 {
        let x = lcg(&mut s);
        let y = 0.2 * x + lcg(&mut s);
        ob.update(x, y, 1.0, 0.25, 32);
    }
    let pre = ob
        .slots
        .iter()
        .fold(TargetVar::default(), |a, sl| a.add(sl.y_var));
    let mut left = TargetVar::default();
    for cut in 1..ob.slots.len() {
        left = left.add(ob.slots[cut - 1].y_var);
        let right = ob.slots[cut..]
            .iter()
            .fold(TargetVar::default(), |a, sl| a.add(sl.y_var));
        let lw2: f64 = ob.slots[..cut].iter().map(|sl| sl.w2).sum();
        let rw2: f64 = ob.slots[cut..].iter().map(|sl| sl.w2).sum();
        assert_eq!(lw2, left.n);
        assert_eq!(qo::kish_n(left.n, lw2).to_bits(), left.n.to_bits());
        assert_eq!(
            qo::reliability_var(&left, lw2).to_bits(),
            left.var().to_bits()
        );
        assert_eq!(
            qo::variance_reduction_kish((pre, pre.n), (left, lw2), (right, rw2), 5.0).to_bits(),
            qo::variance_reduction(pre, left, right, 5.0).to_bits()
        );
        for delta in [1e-7, 0.05] {
            assert_eq!(
                means_differ(&left, lw2, &right, rw2, delta, 3),
                means_differ(&left, left.n, &right, right.n, delta, 3)
            );
        }
        assert_eq!(
            kish_t2(&left, lw2, &right, rw2),
            kish_t2(&left, left.n, &right, right.n)
        );
    }
    let a = ob.best_split(5.0, true).unwrap();
    let b = ob.best_split(5.0, false).unwrap();
    assert_eq!(a.merit.to_bits(), b.merit.to_bits());
    assert_eq!(a.threshold.to_bits(), b.threshold.to_bits());
}

/// A weight's scale is no evidence: every weight times 64 (a power of two,
/// so every sum scales exactly) with `grace_period` unchanged gives the same
/// tree, predictions, and `predict_scales` to the bit under `merit_preprune`,
/// where frequency weights (`false`) split differently. Rule 9 at the edge:
/// Kish's forms of rows without weight are 0, never a NaN.
#[test]
fn a_weights_scale_moves_no_split_under_kish() {
    let run = |scale: f64, preprune: bool| {
        let cfg = HoeffdingTreeRegressorCfg {
            n_features: 3,
            grace_period: if preprune { 50.0 } else { 50.0 * scale },
            delta: 1e-4,
            merit_preprune: preprune,
            leaf_prediction: crate::RegLeafPrediction::Mean,
            ..Default::default()
        };
        let mut m = HoeffdingTreeRegressor::new(cfg).unwrap();
        let mut s = 21u64;
        let mut preds = Vec::new();
        let mut scales = Vec::new();
        for i in 0..4000 {
            let x: Vec<f64> = (0..3).map(|_| lcg(&mut s)).collect();
            let w = scale * (0.25 + 1.75 * (lcg(&mut s) + 1.0) / 2.0);
            let y = if i < 2000 {
                normal(&mut s)
            } else {
                f64::from(u8::from(x[1] > 0.2)) + normal(&mut s)
            };
            scales.push(m.predict_scales(&x)[0].to_bits());
            preds.push(m.step(&x, &[Some(y)], 1.0, w).pred[0].to_bits());
        }
        (m.n_leaves(0), preds, scales)
    };
    let (l1, p1, s1) = run(1.0, true);
    let (l64, p64, s64) = run(64.0, true);
    assert!(l1 > 1, "the signal half splits");
    assert_eq!(l1, l64);
    assert_eq!(p1, p64, "predictions are means of y: they do not scale");
    assert_eq!(
        s1, s64,
        "predict_scales is reliability variance: scale-invariant to the bit"
    );
    // Frequency weights at the larger scale: 64 times the evidence.
    let (lf1, _, _) = run(1.0, false);
    let (lf64, _, _) = run(64.0, false);
    assert!(
        lf64 > lf1,
        "frequency weights: {lf64} leaves at 64x against {lf1}"
    );
    // Rule 9: no weight, no evidence, and no NaN.
    let zero = TargetVar::default();
    assert_eq!(qo::kish_n(0.0, 0.0), 0.0);
    assert_eq!(qo::reliability_var(&zero, 0.0), 0.0);
    assert!(kish_t2(&zero, 0.0, &zero, 0.0).is_none());
    // One row of weight 100: `n = 1`, and no variance from one row.
    let mut one = TargetVar::default();
    one.update(3.0, 100.0);
    assert_eq!(qo::kish_n(one.n, 1e4), 1.0);
    assert_eq!(qo::reliability_var(&one, 1e4), 0.0);
}

/// Pure noise at weight 100 (`grace_period` 50, so an attempt every row),
/// the record's case: frequency weights read each row as 100 and the
/// bound collapses; Kish's `n` does not split (river split 20 seeds of 20
/// there, Kish none).
#[test]
fn heavy_weights_split_no_noise_under_kish() {
    for seed in 1..=5 {
        let cfg = HoeffdingTreeRegressorCfg {
            n_features: 4,
            grace_period: 50.0,
            delta: 1e-4,
            leaf_prediction: crate::RegLeafPrediction::Mean,
            ..Default::default()
        };
        let mut m = HoeffdingTreeRegressor::new(cfg).unwrap();
        let mut s = seed;
        for _ in 0..1500 {
            let x: Vec<f64> = (0..4).map(|_| lcg(&mut s)).collect();
            m.step(&x, &[Some(normal(&mut s))], 1.0, 100.0);
        }
        assert_eq!(m.n_leaves(0), 1, "seed {seed}");
    }
}

/// A state of schema 72 keeps no squared weights in its slots: it loads with
/// `w2 = W` for each slot, and a state of 73 without them is refused.
#[test]
fn a_schema_72_state_loads_with_its_slots_w2_seeded() {
    let mut m = grow_reg(default_cfg(2, 1), 300, true, 3);
    // Weights other than 1, so `w2 = W` is a seed, not the truth.
    let mut s = 5u64;
    for _ in 0..50 {
        let x = [lcg(&mut s), lcg(&mut s)];
        m.step(&x, &[Some(lcg(&mut s))], 1.0, 2.5);
    }
    let mut old = m.clone();
    for lf in old.trees.iter_mut().flat_map(|t| t.leaves.iter_mut()) {
        for ob in lf.obs.iter_mut().flatten() {
            for sl in &mut ob.slots {
                sl.w2 = 0.0;
            }
        }
    }
    let as_73 = old.state();
    assert!(
        HoeffdingTreeRegressor::restore(&as_73).is_err(),
        "73 without w2"
    );
    let as_72 = State {
        schema_version: 72,
        model: as_73.model,
    };
    let back = HoeffdingTreeRegressor::restore(&as_72).unwrap();
    let mut seen = 0;
    for lf in back.trees.iter().flat_map(|t| t.leaves.iter()) {
        for ob in lf.obs.iter().flatten() {
            for sl in &ob.slots {
                assert_eq!(sl.w2.to_bits(), sl.y_var.n.to_bits());
                seen += 1;
            }
        }
    }
    assert!(seen > 0);
}

/// Each slot's `w2` is 8 bytes of the 48 the cap charges: a cap that held
/// a leaf's observers at 40 bytes a slot, and not at 48, holds none.
#[test]
fn the_cap_charges_each_slots_w2() {
    assert_eq!(qo::QO_SLOT_BYTES, 48);
    let (k, slots) = (2usize, 32usize);
    assert_eq!(reg_obs_reserve(k, slots), (k * (2 + 48 * slots)) as u64);
    let at_40 = reg_struct_bytes(1, 0) + (k * (2 + 40 * slots)) as u64;
    let cfg = HoeffdingTreeRegressorCfg {
        max_state_bytes: Some(at_40),
        leaf_prediction: crate::RegLeafPrediction::Mean,
        ..default_cfg(k, 1)
    };
    assert!(
        HoeffdingTreeRegressor::new(cfg).is_err(),
        "one active root's observers need 48 bytes a slot"
    );
}

/// The regressor's resampling count, as the classifier's: `k` copies of a
/// row add `k w^2` to its slots, the sum `k` single steps make.
#[test]
fn a_resampling_count_is_k_rows_to_kish() {
    let cfg = HoeffdingTreeRegressorCfg {
        grace_period: 1e12,
        leaf_prediction: crate::RegLeafPrediction::Mean,
        ..default_cfg(2, 1)
    };
    let (mut once, mut each) = (
        HoeffdingTreeRegressor::new(cfg.clone()).unwrap(),
        HoeffdingTreeRegressor::new(cfg).unwrap(),
    );
    let mut s = 1u64;
    let mut out = Step::default();
    for _ in 0..200 {
        let x = [lcg(&mut s), lcg(&mut s)];
        let y = [Some(lcg(&mut s))];
        once.step_repeated_into(&x, &y, 1.0, 1.0, 4, &mut out);
        for _ in 0..4 {
            each.step(&x, &y, 1.0, 1.0);
        }
    }
    let w2 = |m: &HoeffdingTreeRegressor| -> Vec<u64> {
        m.trees[0].leaves[0].obs.as_ref().unwrap()[0]
            .slots
            .iter()
            .map(|sl| sl.w2.to_bits())
            .collect()
    };
    assert_eq!(w2(&once), w2(&each));
    assert!(once.pending_w2.is_none());
}
