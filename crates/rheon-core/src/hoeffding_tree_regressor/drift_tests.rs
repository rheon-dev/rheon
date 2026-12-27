//! Regression tree under `alternates` (PLAN 784): adapts after a change of
//! concept, holds alternates within their share and the tree within its cap on
//! every row, keeps `target_weight` and `rows_learned` unaffected by
//! alternates, reorders `leaf_models` and `leaf_quantiles` on compaction,
//! continues bit-for-bit across save/load, ignores zero-weight rows, and emits
//! pre-row per-target `n_replaced` under `emit_n_replaced`.

use super::*;
use crate::cluster::SplitMix64;
use crate::leaf_linear::{LeafLinearCfg, LeafLinearKind, LeafQuantileCfg, RegLeafPrediction};
use crate::tree_drift::{DEFAULT_DRIFT_DELTA, Verdict};

/// Piecewise nonlinear stream that flips sign/rule at row `flip`.
fn shift_stream(seed: u64, n: usize, k: usize, flip: usize, noise: f64) -> Vec<(Vec<f64>, f64)> {
    let mut rng = SplitMix64::new(seed);
    (0..n)
        .map(|i| {
            let x: Vec<f64> = (0..k).map(|_| rng.uniform()).collect();
            let base = if i < flip {
                if x[0] > 0.5 {
                    8.0 + 4.0 * x[1]
                } else {
                    -6.0 - 3.0 * x[1]
                }
            } else if x[1] > 0.5 {
                -7.0 + 3.0 * x[0]
            } else {
                9.0 - 4.0 * x[0]
            };
            let u1 = rng.uniform().max(1e-12);
            let u2 = rng.uniform();
            let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
            (x, base + noise * z)
        })
        .collect()
}

fn cfg(k: usize, alternates: Option<AlternateCfg>) -> HoeffdingTreeRegressorCfg {
    HoeffdingTreeRegressorCfg {
        n_features: k,
        n_targets: 1,
        grace_period: 50.0,
        delta: 1e-4,
        alternates,
        ..Default::default()
    }
}

fn run_mae(m: &mut HoeffdingTreeRegressor, rows: &[(Vec<f64>, f64)], from: usize) -> f64 {
    let (mut err, mut n) = (0.0, 0usize);
    for (i, (x, y)) in rows.iter().enumerate() {
        let out = m.step(x, &[Some(*y)], 1.0, 1.0);
        if i >= from && out.pred[0].is_finite() {
            err += (*y - out.pred[0]).abs();
            n += 1;
        }
    }
    err / n.max(1) as f64
}

#[test]
fn alternates_recover_after_a_change_of_concept() {
    let modes = [
        (
            "mean",
            RegLeafPrediction::Mean,
            LeafLinearCfg::default(),
            0.6,
            1.5,
            4,
        ),
        (
            "ridge",
            RegLeafPrediction::Model,
            LeafLinearCfg {
                kind: LeafLinearKind::Ridge,
                ..Default::default()
            },
            0.5,
            1.5,
            4,
        ),
        (
            "adaptive_perceptron",
            RegLeafPrediction::Adaptive,
            LeafLinearCfg::default(),
            0.95,
            0.2,
            // The gain varies by 0.15 from stream to stream, about a mean of
            // 0.3 (over 24): four streams' mean can fall below 0.2.
            8,
        ),
    ];
    for (label, pred_mode, leaf_model, max_ratio, min_gain, seeds) in modes {
        let mut gains = Vec::new();
        for seed in 0..seeds {
            let rows = shift_stream(seed, 9_000, 3, 4_000, 0.5);
            let mut c_plain = cfg(3, None);
            c_plain.leaf_prediction = pred_mode;
            c_plain.leaf_model = leaf_model.clone();
            let mut c_adapt = cfg(3, Some(AlternateCfg::with_share(0.25)));
            c_adapt.leaf_prediction = pred_mode;
            c_adapt.leaf_model = leaf_model.clone();
            let mut plain = HoeffdingTreeRegressor::new(c_plain).unwrap();
            let mut adapt = HoeffdingTreeRegressor::new(c_adapt).unwrap();
            let mae_plain = run_mae(&mut plain, &rows, 5_500);
            let mae_adapt = run_mae(&mut adapt, &rows, 5_500);
            let (grown, swapped, _) = adapt.alternate_counts(0);
            assert!(
                grown >= 1 && swapped >= 1,
                "mode={label} seed={seed}: {:?}",
                adapt.alternate_counts(0)
            );
            assert!(
                mae_adapt < mae_plain * max_ratio,
                "mode={label} seed={seed}: adapt MAE {mae_adapt:.3} vs plain {mae_plain:.3}"
            );
            gains.push(mae_plain - mae_adapt);
        }
        let mean_gain = gains.iter().sum::<f64>() / gains.len() as f64;
        assert!(
            mean_gain > min_gain,
            "mode={label}: mean_gain {mean_gain:.3}: {gains:?}"
        );
    }
}

#[test]
fn a_stationary_stream_keeps_its_tree() {
    let mut swaps = 0;
    for seed in 0..4u64 {
        let rows = shift_stream(100 + seed, 5_000, 3, usize::MAX, 0.5);
        let mut plain = HoeffdingTreeRegressor::new(cfg(3, None)).unwrap();
        let mut adapt =
            HoeffdingTreeRegressor::new(cfg(3, Some(AlternateCfg::with_share(0.25)))).unwrap();
        let p = run_mae(&mut plain, &rows, 1_500);
        let a = run_mae(&mut adapt, &rows, 1_500);
        assert!(
            a <= p * 1.15 + 0.1,
            "seed {seed}: adapt {a:.3} vs plain {p:.3}"
        );
        swaps += adapt.alternate_counts(0).1;
    }
    assert!(swaps <= 1, "{swaps} swaps over four stationary streams");
}

#[test]
fn before_any_alternate_the_tree_is_the_plain_one() {
    let rows = shift_stream(9, 2_500, 4, usize::MAX, 0.5);
    let mut plain = HoeffdingTreeRegressor::new(cfg(4, None)).unwrap();
    let mut adapt =
        HoeffdingTreeRegressor::new(cfg(4, Some(AlternateCfg::with_share(0.25)))).unwrap();
    for (x, y) in &rows {
        let a = adapt.step(x, &[Some(*y)], 1.0, 1.0);
        let p = plain.step(x, &[Some(*y)], 1.0, 1.0);
        if adapt.alternate_counts(0).0 > 0 {
            break;
        }
        assert_eq!(a.pred[0].to_bits(), p.pred[0].to_bits());
        assert_eq!(adapt.trees[0].leaves, plain.trees[0].leaves);
        assert_eq!(adapt.trees[0].branches, plain.trees[0].branches);
    }
}

/// Tight caps, multi-target trees, linear leaves and leaf quantile sketches:
/// every row holds the alternates within their share, the tree within its cap,
/// `has_shape()`, and `target_weight`/`rows_learned` strictly equal to the
/// stream's own rows (never moved by alternates).
#[test]
fn cap_share_compaction_and_target_counts_hold_on_every_row() {
    let cap = 64_000u64;
    let share = 0.35;
    let mut c = cfg(
        3,
        Some(AlternateCfg {
            share,
            delta: 0.02,
            switch_significance: 0.1,
        }),
    );
    c.n_targets = 2;
    c.max_slots = 12;
    c.max_state_bytes = Some(cap);
    c.leaf_prediction = RegLeafPrediction::Adaptive;
    c.leaf_model = LeafLinearCfg::default();
    c.leaf_quantiles = Some(LeafQuantileCfg {
        relative_accuracy: 0.05,
        max_bins: 16,
    });
    c.leaf_interval = vec![0.8];
    c.emit_n_replaced = true;
    let tree_cap = c.per_tree_cap();
    let alt_budget = (share * tree_cap as f64) as u64;
    let mut m = HoeffdingTreeRegressor::new(c).unwrap();
    let mut rng = SplitMix64::new(42);
    let mut w_exp = [0.0_f64; 2];
    let mut r_exp = [0u64; 2];
    for i in 0..6_000usize {
        let x: Vec<f64> = (0..3).map(|_| rng.uniform()).collect();
        let phase = (i / 1_500) % 3;
        let y0 = match phase {
            0 => 5.0 * x[0] - 2.0,
            1 => -6.0 * x[1] + 4.0,
            _ => 8.0 * x[2] - 4.0,
        };
        let y1 = if i < 2_500 {
            if x[0] > 0.5 { 4.0 } else { -4.0 }
        } else if x[1] > 0.5 {
            -5.0
        } else {
            5.0
        };
        let y = [
            if i % 17 == 0 { None } else { Some(y0) },
            if i % 23 == 0 { None } else { Some(y1) },
        ];
        let w = 0.5 + rng.uniform();
        let prev_swaps = [m.alternate_counts(0).1, m.alternate_counts(1).1];
        let st = m.step(&x, &y, 1.0, w);
        let Some(crate::Extra::LeafIntervalAndCounts { values, counts }) = &st.extra else {
            panic!("row {i}: expected LeafIntervalAndCounts");
        };
        assert_eq!(values.len(), 4);
        assert_eq!(counts.len(), 2);
        assert_eq!(counts[0], prev_swaps[0] as f64);
        assert_eq!(counts[1], prev_swaps[1] as f64);
        for t in 0..2 {
            if y[t].is_some() {
                w_exp[t] += w;
                r_exp[t] += 1;
            }
            assert!((m.target_weight(t) - w_exp[t]).abs() <= 1e-9);
            assert_eq!(m.trees[t].rows_learned, r_exp[t]);
            assert!(
                m.alternate_bytes(t) <= alt_budget,
                "row {i} t={t}: alt {} > {alt_budget}",
                m.alternate_bytes(t)
            );
        }
        assert!(
            m.reserved_bytes() <= cap,
            "row {i}: reserved {} > {cap}",
            m.reserved_bytes()
        );
        assert!(m.has_shape(), "row {i}");
    }
    assert!(m.alternate_counts(0).1 >= 1, "{:?}", m.alternate_counts(0));
    assert!(m.alternate_counts(1).1 >= 1, "{:?}", m.alternate_counts(1));
}

#[test]
fn a_save_and_load_at_every_row_continues_to_the_bit() {
    let rows = shift_stream(4, 3_500, 3, 1_000, 0.3);
    let mut c = cfg(
        3,
        Some(AlternateCfg {
            share: 0.35,
            delta: 0.02,
            switch_significance: 0.1,
        }),
    );
    c.leaf_prediction = RegLeafPrediction::Adaptive;
    c.leaf_quantiles = Some(LeafQuantileCfg {
        relative_accuracy: 0.05,
        max_bins: 16,
    });
    c.leaf_interval = vec![0.9];
    c.emit_n_replaced = true;
    let mut whole = HoeffdingTreeRegressor::new(c).unwrap();
    let mut reloaded = whole.clone();
    for (i, (x, y)) in rows.iter().enumerate() {
        let a = whole.step(x, &[Some(*y)], 1.0, 1.0);
        if i % 25 == 0 || (990..=1_300).contains(&i) {
            let bytes = rmp_serde::to_vec_named(&reloaded.state()).unwrap();
            let back: State = rmp_serde::from_slice(&bytes).unwrap();
            reloaded = HoeffdingTreeRegressor::restore(&back).unwrap();
        }
        let b = reloaded.step(x, &[Some(*y)], 1.0, 1.0);
        assert_eq!(a.pred[0].to_bits(), b.pred[0].to_bits(), "row {i}");
        match (&a.extra, &b.extra) {
            (
                Some(crate::Extra::LeafIntervalAndCounts {
                    values: av,
                    counts: ac,
                }),
                Some(crate::Extra::LeafIntervalAndCounts {
                    values: bv,
                    counts: bc,
                }),
            ) => {
                assert_eq!(
                    av.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    bv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "row {i} values"
                );
                assert_eq!(ac, bc, "row {i} counts");
            }
            other => panic!("row {i}: unexpected extra {other:?}"),
        }
    }
    assert_eq!(whole, reloaded);
    assert!(
        whole.alternate_counts(0).1 >= 1,
        "{:?}",
        whole.alternate_counts(0)
    );
}

#[test]
fn a_zero_weight_row_teaches_the_alternates_nothing() {
    let rows = shift_stream(5, 3_500, 3, 1_000, 0.3);
    let mut m = HoeffdingTreeRegressor::new(cfg(
        3,
        Some(AlternateCfg {
            share: 0.3,
            delta: 0.02,
            switch_significance: 0.1,
        }),
    ))
    .unwrap();
    let mut seen_alt = false;
    for (x, y) in &rows {
        m.step(x, &[Some(*y)], 1.0, 1.0);
        seen_alt |= m.n_live_alternates(0) > 0;
        let before = m.clone();
        m.step(x, &[Some(*y + 100.0)], 1.0, 0.0);
        assert_eq!(m, before);
    }
    assert!(seen_alt);
}

#[test]
fn refusals_and_shrinking_cap_and_noiseless_drift() {
    // `emit_n_replaced` refused without `alternates`.
    let mut bad_emit = cfg(2, None);
    bad_emit.emit_n_replaced = true;
    let err = HoeffdingTreeRegressor::new(bad_emit).unwrap_err();
    assert!(err.contains("alternate_share"), "{err}");

    // `alternate_share` too small for one alternate leaf is refused.
    let mut tight = cfg(6, Some(AlternateCfg::with_share(0.01)));
    tight.max_state_bytes = Some(40_000);
    let err = HoeffdingTreeRegressor::new(tight).unwrap_err();
    assert!(err.contains("alternate_share"), "{err}");

    // Shrinking cap drops alternates cleanly.
    let rows = shift_stream(6, 3_000, 3, 900, 0.3);
    let mut m = HoeffdingTreeRegressor::new(cfg(
        3,
        Some(AlternateCfg {
            share: 0.3,
            delta: 0.02,
            switch_significance: 0.1,
        }),
    ))
    .unwrap();
    let mut shrunk = false;
    for (x, y) in &rows {
        m.step(x, &[Some(*y)], 1.0, 1.0);
        if m.n_live_alternates(0) > 0 {
            let cap = 2 * m.alternate_bytes(0);
            m.shrink_to_cap(Some(cap));
            assert_eq!(m.n_live_alternates(0), 0);
            assert_eq!(m.alternate_bytes(0), 0);
            assert!(m.has_shape() || m.reserved_bytes() > cap);
            shrunk = true;
            break;
        }
    }
    assert!(shrunk, "no alternate grew");

    // Noiseless constant stream shifting from y=1.0 to y=5.0 flags via
    // `scale = 0.0` and adapts cleanly.
    let mut c = cfg(1, Some(AlternateCfg::with_share(0.3)));
    c.leaf_prediction = RegLeafPrediction::Mean;
    let mut noiseless = HoeffdingTreeRegressor::new(c).unwrap();
    for i in 0..1_200usize {
        let y = if i < 400 { 1.0 } else { 5.0 };
        noiseless.step(&[0.5], &[Some(y)], 1.0, 1.0);
    }
    assert!(noiseless.alternate_counts(0).1 >= 1);
    let pred = noiseless.predict(&[0.5], 0.0).pred[0];
    assert!((pred - 5.0).abs() < 1e-9, "noiseless pred {pred}");
}

fn hand_tree(
    left_mean: f64,
    right_mean: f64,
    root_alt_mean: f64,
    left_alt_mean: f64,
    root_watch: RegWatch,
    left_watch: RegWatch,
) -> HoeffdingTreeRegressor {
    let mut c = cfg(1, Some(AlternateCfg::with_share(0.5)));
    c.leaf_prediction = RegLeafPrediction::Mean;
    let mut m = HoeffdingTreeRegressor::new(c).unwrap();
    let mk_leaf = |d: u16, mean: f64| {
        let mut lf = RegLeaf::new(
            d,
            TargetVar {
                n: 500.0,
                mean,
                s: 500.0,
            },
            500.0,
            usize::MAX,
            true,
            Vec::new(),
        );
        lf.active = true;
        lf
    };
    let t = &mut m.trees[0];
    t.leaves = vec![
        mk_leaf(1, left_mean),
        mk_leaf(1, right_mean),
        mk_leaf(0, root_alt_mean),
        mk_leaf(1, left_alt_mean),
    ];
    t.branches = vec![RegBranch {
        feature: 0,
        threshold: 0.5,
        left: NodeRef::Leaf(0),
        right: NodeRef::Leaf(1),
    }];
    t.root = NodeRef::Branch(0);
    t.target_weight = 1_000.0;
    m.w_sum = 1_000.0;
    t.watches = vec![RegWatch {
        alt: Some(RegAlt {
            root: NodeRef::Leaf(2),
            race: AltRace::default(),
        }),
        ..root_watch
    }];
    t.leaf_watches = vec![
        RegWatch {
            alt: Some(RegAlt {
                root: NodeRef::Leaf(3),
                race: AltRace::default(),
            }),
            ..left_watch
        },
        RegWatch::default(),
        RegWatch::default(),
        RegWatch::default(),
    ];
    assert!(m.has_shape());
    m
}

fn risen_watch(before: usize, after: usize) -> RegWatch {
    let ln = -libm::log(DEFAULT_DRIFT_DELTA);
    let mut w = RegWatch::default();
    for i in 0..before + after {
        let e = i >= before && (i - before) % 5 < 2;
        w.rise.add(f64::from(u8::from(e)), 1.0, 1.0, ln, 1_000);
    }
    assert!(w.rise.add(1.0, 1.0, 1.0, ln, 1_000));
    w
}

/// The read follows a race's leader without swapping anything in.
#[test]
fn the_read_follows_the_race_leader() {
    let mut m = hand_tree(
        0.0,
        10.0,
        0.0,
        10.0,
        risen_watch(2_000, 2_000),
        risen_watch(2_000, 2_000),
    );
    assert_eq!(m.predict(&[0.1], 0.0).pred[0], 0.0, "no race: main reads");
    let race = &mut m.trees[0].leaf_watches[0].alt.as_mut().unwrap().race;
    for _ in 0..2 {
        assert_eq!(race.add(true, 1.0, 1.0, 0.05), Verdict::Wait);
    }
    assert_eq!(m.predict(&[0.1], 0.0).pred[0], 10.0, "leading alt reads");
    assert_eq!(
        m.clone().step(&[0.1], &[Some(10.0)], 1.0, 1.0).pred[0],
        10.0
    );
    let race = &mut m.trees[0].leaf_watches[0].alt.as_mut().unwrap().race;
    for _ in 0..3 {
        assert_eq!(race.add(false, 1.0, 1.0, 0.05), Verdict::Wait);
    }
    assert_eq!(
        m.predict(&[0.1], 0.0).pred[0],
        0.0,
        "trailing alt falls back to main"
    );
    assert_eq!(m.alternate_counts(0), (0, 0, 0));
}

/// A leaf's alternate swapped in restarts the race of the alternate above it,
/// while the ancestor alternate keeps what it learned.
#[test]
fn a_swap_below_restarts_the_races_above_it() {
    let mut m = hand_tree(
        0.0,
        10.0,
        0.0,
        10.0,
        risen_watch(2_000, 2_000),
        risen_watch(2_000, 2_000),
    );
    // Right of the cut, y=0.0: right leaf predicts 10 (wrong) and root alt
    // predicts 0 (right), advancing root alt's race with 5 wins.
    for _ in 0..5 {
        m.step(&[0.9], &[Some(0.0)], 1.0, 1.0);
    }
    let root_alt = m.trees[0].watches[0].alt.expect("root alt lives");
    assert_ne!(root_alt.race, AltRace::default(), "root race ran");

    // Left of the cut, y=10.0: left leaf predicts 0 (wrong), left alt predicts
    // 10 (right), and root alt predicts 0 (wrong too). Left alt swaps in while
    // root alt survives and has its race restarted.
    let mut rows = 0;
    while m.alternate_counts(0).1 == 0 {
        m.step(&[0.1], &[Some(10.0)], 1.0, 1.0);
        rows += 1;
        assert!(rows < 500, "left alt never swapped in");
    }
    assert!(m.has_shape());
    assert_eq!(m.trees[0].branches.len(), 1, "swap was at the leaf");
    let root_alt = m.trees[0].watches[0].alt.expect("root alt still lives");
    assert_eq!(
        root_alt.race,
        AltRace::default(),
        "ancestor race restarted on swap"
    );
    let NodeRef::Leaf(l) = root_alt.root else {
        panic!("expected leaf root alt");
    };
    assert!(
        m.trees[0].leaves[l as usize].stats.n > 505.0,
        "root alt kept what it learned"
    );
}

/// A sign-test prune restarts the node's watch; a falling flag drops the
/// alternate while keeping the watch.
#[test]
fn a_prune_restarts_the_watch_and_a_falling_flag_drops_the_alternate() {
    // Sign-test prune: left leaf predicts 10, its alt predicts 0, y is 10 on
    // 3/5 rows and 0 on 2/5 rows so the main leaf wins and prunes its alt.
    let mut m = hand_tree(
        10.0,
        10.0,
        10.0,
        0.0,
        risen_watch(2_000, 2_000),
        risen_watch(2_000, 2_000),
    );
    let mut rows = 0;
    while m.alternate_counts(0).2 == 0 {
        let y = if rows % 5 < 2 { 0.0 } else { 10.0 };
        m.step(&[0.1], &[Some(y)], 1.0, 1.0);
        rows += 1;
        assert!(rows < 5_000, "leaf alt never pruned");
    }
    assert!(m.has_shape());
    let NodeRef::Leaf(l) = m.trees[0].branches[0].left else {
        panic!("expected leaf");
    };
    assert!(m.trees[0].leaf_watches[l as usize].alt.is_none());
    assert_eq!(
        m.trees[0].leaf_watches[l as usize].rise,
        ErrorRise::default()
    );
    assert_eq!(m.alternate_counts(0).0, 0);

    // Falling flag: main leaf and its alt both predict 10 (never discordant),
    // y=10 brings the error and the flag down, dropping the alt without
    // wiping the watch.
    let mut m2 = hand_tree(
        10.0,
        10.0,
        10.0,
        10.0,
        risen_watch(2_000, 2_000),
        risen_watch(2_000, 2_000),
    );
    let mut rows = 0;
    while m2.alternate_counts(0).2 == 0 {
        m2.step(&[0.1], &[Some(10.0)], 1.0, 1.0);
        rows += 1;
        assert!(rows < 5_000, "flag never fell");
    }
    assert!(m2.has_shape());
    let NodeRef::Leaf(l) = m2.trees[0].branches[0].left else {
        panic!("expected leaf");
    };
    assert!(m2.trees[0].leaf_watches[l as usize].alt.is_none());
    assert_ne!(
        m2.trees[0].leaf_watches[l as usize].rise,
        ErrorRise::default()
    );
}

/// A 1-row leaf (`n_kish == 1`) must never emit `Some(0.0)` when IEEE-754
/// `(w * w) / w` rounds 1 ulp below `w`, and uneven-weight streams must be
/// invariant to both dyadic (`×4`) and non-dyadic (`×1e-3`, `×1e3`) weight
/// rescaling (PLAN 784).
#[test]
fn single_row_leaf_never_triggers_watch_and_weights_are_scale_invariant() {
    let base_w = 3.644_275_789_659_627_f64;
    let witness_w = base_w * 1_000.0;
    assert!(
        witness_w - (witness_w * witness_w) / witness_w > 0.0,
        "witness weight must round 1 ulp below itself"
    );

    // 2-row check across scales for Mean leaves.
    for scale in [1e-3, 1.0, 1e3] {
        let mut c = cfg(1, Some(AlternateCfg::with_share(0.3)));
        c.leaf_prediction = RegLeafPrediction::Mean;
        let mut m = HoeffdingTreeRegressor::new(c).unwrap();
        m.step(&[0.1], &[Some(1.0)], 1.0, base_w * scale);
        assert_eq!(
            m.trees[0].watch_scale_at(0),
            None,
            "1-row leaf must return None at scale {scale}"
        );
        m.step(&[0.2], &[Some(2.0)], 1.0, 1.0 * scale);
        assert_eq!(
            m.trees[0].leaf_watches[0].rise,
            ErrorRise::default(),
            "2nd row after 1-row leaf must not feed watch at scale {scale}"
        );
        assert!(
            m.trees[0].watch_scale_at(0).is_some_and(|s| s > 0.0),
            "2-row leaf must expose positive scale at scale {scale}"
        );
    }

    // Noiseless 2-row leaf still yields `Some(0.0)` on row 2 while returning
    // `None` on row 1 at the rounding witness weight.
    let mut c = cfg(1, Some(AlternateCfg::with_share(0.3)));
    c.leaf_prediction = RegLeafPrediction::Mean;
    let mut noiseless = HoeffdingTreeRegressor::new(c).unwrap();
    noiseless.step(&[0.1], &[Some(1.0)], 1.0, witness_w);
    assert_eq!(noiseless.trees[0].watch_scale_at(0), None);
    noiseless.step(&[0.2], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(
        noiseless.trees[0].leaf_watches[0].rise,
        ErrorRise::default()
    );
    assert_eq!(noiseless.trees[0].watch_scale_at(0), Some(0.0));

    // Linear leaves (`residual_scale_or_zero`) also return `None` after 1
    // residual row at the rounding witness weight.
    for kind in [LeafLinearKind::Perceptron, LeafLinearKind::Ridge] {
        let mut c = cfg(1, Some(AlternateCfg::with_share(0.3)));
        c.leaf_prediction = RegLeafPrediction::Model;
        c.leaf_model = LeafLinearCfg {
            kind,
            ..Default::default()
        };
        let mut m = HoeffdingTreeRegressor::new(c).unwrap();
        m.step(&[0.1], &[Some(1.0)], 1.0, witness_w);
        assert_eq!(m.trees[0].watch_scale_at(0), None);
        assert_eq!(m.trees[0].leaf_models[0].residual_scale_or_zero(), None);
        // Row 1 logs the 1st residual with weight `witness_w`.
        m.step(&[0.2], &[Some(2.0)], 1.0, witness_w);
        assert_eq!(m.trees[0].leaf_watches[0].rise, ErrorRise::default());
        assert_eq!(
            m.trees[0].leaf_models[0].residual_scale_or_zero(),
            None,
            "{kind:?}: 1-row residual scale must be None at witness weight"
        );
        // Row 2 logs the 2nd residual -> scale is now available.
        m.step(&[0.3], &[Some(3.0)], 1.0, witness_w);
        assert!(
            m.trees[0].leaf_models[0].residual_scale_or_zero().is_some(),
            "{kind:?}: 2-row residual scale must be Some"
        );
    }

    // Uneven-weight shifting streams with small `min_child_weight` create
    // 1-row leaves frequently; predictions and replacement counts must stay
    // invariant under exact dyadic (`×4`) and non-dyadic (`×1e-3`, `×1e3`)
    // weight scaling.
    for seed in [20u64, 38u64] {
        let rows = shift_stream(seed, 600, 3, 250, 0.4);
        let mut wrng = SplitMix64::new(seed + 9_000);
        let weights: Vec<f64> = (0..rows.len())
            .map(|i| {
                if i == 0 {
                    base_w
                } else {
                    0.5 + 4.0 * wrng.uniform()
                }
            })
            .collect();
        let run = |scale: f64| -> (Vec<f64>, (u64, u64, u64)) {
            let mut c = cfg(3, Some(AlternateCfg::with_share(0.35)));
            c.grace_period = 15.0;
            c.min_child_weight = 1.0;
            c.leaf_prediction = RegLeafPrediction::Mean;
            let mut m = HoeffdingTreeRegressor::new(c).unwrap();
            let preds = rows
                .iter()
                .zip(&weights)
                .map(|((x, y), &w)| m.step(x, &[Some(*y)], 1.0, w * scale).pred[0])
                .collect();
            (preds, m.alternate_counts(0))
        };
        let (base_p, base_c) = run(1.0);
        let (p4, c4) = run(4.0);
        assert_eq!(c4, base_c, "seed {seed}: ×4 counts");
        for (i, (&a, &b)) in base_p.iter().zip(&p4).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "seed {seed} row {i}: ×4 bits");
        }
        for scale in [1e-3, 1e3] {
            let (ps, cs) = run(scale);
            assert_eq!(cs, base_c, "seed {seed} scale {scale}: counts");
            for (i, (&a, &b)) in base_p.iter().zip(&ps).enumerate() {
                if a.is_nan() {
                    assert!(
                        b.is_nan(),
                        "seed {seed} scale {scale} row {i}: NaN mismatch"
                    );
                } else {
                    assert!(
                        (a - b).abs() <= 1e-10 * (1.0 + a.abs()),
                        "seed {seed} scale {scale} row {i}: {a} vs {b}"
                    );
                }
            }
        }
    }
}

/// Rows of one weight, times a factor that is no power of two: the same
/// predictions to rounding, and the same alternates grown, swapped in and
/// dropped. A race of six rows, three of them won, led at a weight of 0.1 and
/// not at 1. On a target of -1, 0 and 1 two leaves can predict one value and
/// a residual can equal the spread, and a last bit there gave a race one look
/// more (`a_read_is_compared_within_its_margin` holds those sides).
#[test]
fn a_factor_on_every_weight_grows_and_swaps_the_same_alternates() {
    for (steps, linear) in [(false, true), (true, false), (true, true)] {
        for seed in 0..4u64 {
            let mut rows = Vec::new();
            for part in 0..3 {
                let flip = if part % 2 == 0 { usize::MAX } else { 0 };
                rows.extend(shift_stream(10 * seed + part, 1_000, 2, flip, 5.0));
            }
            if steps {
                for (_, y) in &mut rows {
                    *y = (*y / 6.0).round().clamp(-1.0, 1.0);
                }
            }
            let run = |c: f64| {
                let mut cfg = cfg(2, Some(AlternateCfg::with_share(0.3)));
                if linear {
                    cfg.leaf_prediction = RegLeafPrediction::Model;
                }
                let mut m = HoeffdingTreeRegressor::new(cfg).unwrap();
                let pred: Vec<f64> = rows
                    .iter()
                    .map(|(x, y)| m.step(x, &[Some(*y)], 1.0, c).pred[0])
                    .collect();
                (pred, m.alternate_counts(0))
            };
            let (base, counts) = run(1.0);
            assert!(counts.0 > 0, "no alternate grown: {steps}, seed {seed}");
            for c in [0.1, 3.0, 1e-3, 123.456] {
                let (got, n) = run(c);
                assert_eq!(n, counts, "{steps}, {linear}, seed {seed}, times {c}");
                for (i, (g, b)) in got.iter().zip(&base).enumerate() {
                    assert!(
                        (g - b).abs() < 1e-9 || (g.is_nan() && b.is_nan()),
                        "{steps}, {linear}, seed {seed}, times {c}, row {i}: {g} against {b}"
                    );
                }
            }
        }
    }
}
