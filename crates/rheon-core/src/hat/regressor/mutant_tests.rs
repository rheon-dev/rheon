//! Behaviour of `HatRegressor`'s settings, byte accounts, leaves, reported
//! counts, cap and restore check.

use super::*;
use crate::hat::hat_adwin_cfg;
use crate::leaf_linear::LeafLinearKind;

/// One damage to a restored tree: its name, and the edit that makes it.
type Damage = (&'static str, fn(&mut HatRegressor, usize, usize));

/// One damage to a restored model: its name, and the edit that makes it.
type ModelDamage = (&'static str, fn(&mut HatRegressor));

fn cfg() -> HatRegressorCfg {
    HatRegressorCfg {
        n_features: 2,
        ..Default::default()
    }
}

fn refusal(change: impl Fn(&mut HatRegressorCfg)) -> Option<String> {
    let mut c = cfg();
    change(&mut c);
    c.validate().err()
}

/// Each setting is refused just outside its range and taken just inside.
#[test]
fn each_setting_is_refused_outside_its_range() {
    type Change = fn(&mut HatRegressorCfg);
    let refused: Vec<(&str, Change)> = vec![
        ("feature", |c| c.n_features = 0),
        ("target", |c| c.n_targets = 0),
        ("grace_period", |c| c.grace_period = 0.0),
        ("grace_period", |c| c.grace_period = f64::INFINITY),
        ("grace_period", |c| c.grace_period = -1.0),
        ("delta must", |c| c.delta = 0.0),
        ("delta must", |c| c.delta = 1.0),
        ("delta must", |c| c.delta = -0.5),
        ("delta must", |c| c.delta = f64::INFINITY),
        ("tau", |c| c.tau = -1e-9),
        ("tau", |c| c.tau = f64::INFINITY),
        ("min_child_weight", |c| c.min_child_weight = 0.99),
        ("min_child_weight", |c| c.min_child_weight = f64::INFINITY),
        ("radius", |c| c.radius = Some(0.0)),
        ("radius", |c| c.radius = Some(-1.0)),
        ("radius", |c| c.radius = Some(f64::INFINITY)),
        ("max_slots", |c| c.max_slots = 1),
        ("learning_rate", |c| c.leaf_model.learning_rate = 0.0),
        ("max_depth", |c| c.max_depth = Some(65_536)),
        ("adwin_delta", |c| c.adwin_delta = 0.0),
        ("switch_significance", |c| c.switch_significance = 1.0),
        ("drift_window_threshold", |c| c.drift_window_threshold = 0),
        ("adwin_max_width", |c| c.adwin_max_width = 31),
        ("min_weight", |c| c.min_weight = -1.0),
        ("max_state_bytes", |c| c.max_state_bytes = Some(0)),
        ("stream must", |c| c.stream = crate::MAX_CHILD_STREAM + 1),
    ];
    for (i, (word, change)) in refused.iter().enumerate() {
        let got = refusal(change).unwrap_or_else(|| panic!("case {i}: {word} taken"));
        assert!(got.contains(word), "case {i}: {got}");
    }
    let taken: Vec<Change> = vec![
        |c| c.n_features = 1,
        |c| c.n_targets = 1,
        |c| c.grace_period = 1e-9,
        |c| c.delta = 0.5,
        |c| c.tau = 0.0,
        |c| c.min_child_weight = 1.0,
        |c| c.radius = Some(1e-9),
        |c| c.max_slots = 2,
        |c| c.max_depth = Some(65_535),
        |c| c.max_depth = Some(0),
        |c| c.stream = crate::MAX_CHILD_STREAM,
        // A mean leaf keeps no linear model to check.
        |c| {
            c.leaf_prediction = RegLeafPrediction::Mean;
            c.leaf_model.learning_rate = 0.0;
        },
    ];
    for (i, change) in taken.iter().enumerate() {
        assert_eq!(refusal(change), None, "case {i}");
    }
}

/// A cap must hold one leaf a target; the check is made only where the model
/// can be built, and a cap of 0 is its own refusal.
#[test]
fn a_cap_must_hold_a_leaf_a_target() {
    let need = cfg().min_state_bytes();
    let mut c = cfg();
    c.max_state_bytes = Some(need);
    assert_eq!(c.validate(), Ok(()));
    c.max_state_bytes = Some(need - 1);
    assert!(c.validate().unwrap_err().contains("bytes, past"));
    for change in [
        (|c: &mut HatRegressorCfg| c.n_features = 0) as fn(&mut HatRegressorCfg),
        |c| c.n_targets = 0,
        |c| c.max_slots = 1,
    ] {
        let got = refusal(|c| {
            change(c);
            c.max_state_bytes = Some(10);
        })
        .unwrap();
        assert!(!got.contains("bytes, past"), "{got}");
    }
    let got = refusal(|c| c.max_state_bytes = Some(0)).unwrap();
    assert!(!got.contains("bytes, past"), "{got}");
}

/// A tree is a 56-byte header, `56 + det` a branch, `75 + det + linear` a
/// leaf; an observed leaf keeps `2 + 48 S` a feature, 9 more at an adaptive
/// radius; the model adds 64.
#[test]
fn the_byte_accounts_are_their_formulas() {
    let det = hat_adwin_bytes(64, true);
    let model = LeafLinearCfg::default();
    for (pred, lin) in [
        (RegLeafPrediction::Mean, 0),
        (RegLeafPrediction::Model, model.most_leaf_bytes(3)),
        (RegLeafPrediction::Adaptive, model.most_leaf_bytes(3)),
    ] {
        for (l, b) in [(1u64, 0u64), (5, 4), (10, 3)] {
            let want = 56 + b * (56 + det) + l * (75 + det + lin);
            let got = hat_reg_struct_bytes(3, l as usize, b as usize, 64, pred, &model);
            assert_eq!(got, want, "{pred:?} {l} {b}");
        }
    }
    assert_eq!(hat_reg_obs_reserve(3, 16), 3 * (2 + 48 * 16));
    assert_eq!(hat_reg_obs_reserve_adaptive(3, 16), 3 * (11 + 48 * 16));
    let c = cfg();
    assert!(c.uses_adaptive_radius());
    assert_eq!(c.obs_reserve(), hat_reg_obs_reserve_adaptive(2, 32));
    let fixed = HatRegressorCfg {
        radius: Some(0.5),
        ..cfg()
    };
    assert!(!fixed.uses_adaptive_radius());
    assert_eq!(fixed.obs_reserve(), hat_reg_obs_reserve(2, 32));
    assert_eq!(c.cap(), DEFAULT_STATE_BYTES);
    let tree = hat_reg_struct_bytes(2, 1, 0, c.adwin_max_width, c.leaf_prediction, &c.leaf_model);
    assert_eq!(c.min_tree_bytes(), tree + c.obs_reserve());
    let flat = HatRegressorCfg {
        max_depth: Some(0),
        ..cfg()
    };
    assert_eq!(
        flat.min_tree_bytes(),
        tree,
        "a root that never splits observes nothing"
    );
    let two = HatRegressorCfg {
        n_targets: 3,
        ..cfg()
    };
    assert_eq!(two.min_state_bytes(), 64 + 3 * two.min_tree_bytes());
    assert_eq!(two.per_target_budget(), (DEFAULT_STATE_BYTES - 64) / 3);
    assert_eq!(c.effective_max_depth(), 65_535);
    assert_eq!(flat.effective_max_depth(), 0);
    let c = HatRegressorCfg {
        adwin_delta: 0.01,
        adwin_max_width: 64,
        ..cfg()
    };
    assert_eq!(c.adwin_cfg(), hat_adwin_cfg(0.01, 64, AdwinRange::Window));
}

/// A leaf predicts nothing before a row, then its mean, or its linear model
/// where the leaves are linear; its promise is its target's spread.
#[test]
fn a_leaf_predicts_and_promises_by_its_statistics() {
    let c = HatRegressorCfg {
        leaf_prediction: RegLeafPrediction::Mean,
        ..cfg()
    };
    let stats = |n: f64, mean: f64, s: f64| TargetVar { n, mean, s };
    let leaf = |st: TargetVar, pre: bool| {
        HatRegLeaf::new(1, st, 0.0, 10, None, c.new_adwin(), pre, Vec::new())
    };
    assert_eq!(
        leaf(stats(0.0, 3.0, 0.0), true).predict(&[0.0, 0.0], &c),
        None
    );
    assert_eq!(
        leaf(stats(2.0, 3.0, 8.0), true).predict(&[0.0, 0.0], &c),
        Some(3.0)
    );
    assert_eq!(leaf(stats(2.0, 3.0, 8.0), true).promise(), 8.0);
    assert_eq!(leaf(stats(2.0, 3.0, 8.0), true).last_split_attempt, 0.0);
    assert_eq!(leaf(stats(2.0, 3.0, 8.0), false).last_split_attempt, 2.0);
    let deep = HatRegLeaf::new(
        3,
        stats(1.0, 0.0, 0.0),
        1.0,
        3,
        None,
        c.new_adwin(),
        true,
        vec![0.1, 0.1],
    );
    assert!(!deep.active && deep.pending_radii.is_empty());
}

/// A stream whose rule flips every 600 rows: trees that split, spawn, swap
/// and prune.
fn drifted(emit: bool) -> HatRegressor {
    let mut m = HatRegressor::new(HatRegressorCfg {
        n_features: 3,
        n_targets: 2,
        grace_period: 30.0,
        delta: 0.01,
        drift_window_threshold: 100,
        adwin_delta: 0.01,
        seed: 11,
        max_state_bytes: Some(512 * 1024),
        emit_n_replaced: emit,
        leaf_model: LeafLinearCfg {
            kind: LeafLinearKind::Ridge,
            ..Default::default()
        },
        ..Default::default()
    })
    .unwrap();
    let mut s = 0x0bad_cafe_dead_beef_u64;
    let mut next_u = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((s >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    };
    for cycle in 0..6usize {
        let sign = if cycle.is_multiple_of(2) { 1.0 } else { -1.0 };
        for _ in 0..600 {
            let x = [next_u(), next_u(), next_u()];
            let y0 = sign * if x[0] > 0.0 { 3.0 } else { -3.0 } + 0.1 * next_u();
            let y1 = sign * if x[1] > 0.0 { 2.0 * x[2] } else { 1.0 } + 0.1 * next_u();
            m.step(&x, &[Some(y0), Some(y1)], 1.0, 1.0);
        }
    }
    m
}

#[test]
fn a_model_reports_its_trees_and_their_history() {
    let m = drifted(true);
    assert_eq!((m.n_features(), m.n_targets(), m.n_outputs()), (3, 2, 2));
    assert_eq!(m.n_eff(), m.w_sum);
    assert!(m.n_eff() > 3000.0);
    for t in 0..2 {
        assert_eq!(m.target_weight(t), m.trees[t].target_weight);
        assert!(m.target_weight(t) > 100.0);
    }
    let leaves: usize = m.trees.iter().map(|t| t.leaves.len()).sum();
    let branches: usize = m.trees.iter().map(|t| t.branches.len()).sum();
    assert_eq!((m.total_leaves(), m.total_branches()), (leaves, branches));
    assert!(leaves > 3 && branches > 1, "{leaves} {branches}");
    let sum = |f: fn(&HatRegTree) -> u64| m.trees.iter().map(f).sum::<u64>();
    assert_eq!(m.n_alternate_trees(), sum(|t| t.n_alternate_trees));
    assert!(m.n_alternate_trees() > 1);
    assert_eq!(
        m.n_switch_alternate_trees(),
        sum(|t| t.n_switch_alternate_trees)
    );
    assert!(m.n_switch_alternate_trees() > 1);
    assert_eq!(
        m.n_pruned_alternate_trees(),
        sum(|t| t.n_pruned_alternate_trees)
    );
    let live = m
        .trees
        .iter()
        .flat_map(|t| &t.branches)
        .filter(|b| b.alternate.is_some())
        .count();
    assert_eq!(m.n_live_alternate_trees(), live);
    assert_eq!(
        m.counts_extra(),
        Some(Extra::Counts {
            counts: m
                .trees
                .iter()
                .map(|t| t.n_switch_alternate_trees as f64)
                .collect()
        })
    );
    assert_eq!(drifted(false).counts_extra(), None);
    assert_eq!(m.cfg(), &m.cfg);
}

/// A tree's state is its structure and each observer's slots; its reserve is
/// a worst case per active leaf.
#[test]
fn a_models_bytes_are_its_trees() {
    let m = drifted(false);
    let mut state = 64;
    let mut reserved = 64;
    for t in &m.trees {
        let structure = hat_reg_struct_bytes(
            3,
            t.leaves.len(),
            t.branches.len(),
            m.cfg.adwin_max_width,
            m.cfg.leaf_prediction,
            &m.cfg.leaf_model,
        );
        let obs: u64 = t
            .leaves
            .iter()
            .flat_map(|l| l.obs.iter().flatten())
            .map(|o| o.bytes_for(true))
            .sum();
        let pending: u64 = t
            .leaves
            .iter()
            .filter(|l| l.obs.is_none())
            .map(|l| 8 * l.pending_radii.len() as u64)
            .sum();
        state += structure + obs + pending;
        reserved +=
            structure + m.cfg.obs_reserve() * t.leaves.iter().filter(|l| l.active).count() as u64;
    }
    assert_eq!(m.state_bytes(), state);
    assert_eq!(m.reserved_bytes(), reserved);
}

/// A new cap is taken down to the least the structure needs and no further,
/// and refused without a change below it.
#[test]
fn a_cap_is_taken_down_to_the_structures_least() {
    let m = drifted(false);
    let least = m.min_cap_now();
    assert!(least > 0 && least <= m.reserved_bytes(), "{least}");
    let mut a = m.clone();
    assert_eq!(a.try_set_state_cap(Some(least)), Ok(()));
    assert_eq!(a.cfg().max_state_bytes, Some(least));
    assert!(a.state_bytes() <= least && a.sound());
    let mut b = m.clone();
    assert!(b.try_set_state_cap(Some(least - 1)).is_err());
    assert_eq!(b, m);
    let mut c = m.clone();
    assert_eq!(c.try_set_state_cap(None), Ok(()));
    assert_eq!(c.cfg().max_state_bytes, None);
}

/// A restored model is refused where any one part of it is not as the model
/// writes it.
#[test]
fn a_damaged_model_is_refused() {
    let good = drifted(false);
    assert!(good.sound());
    assert!(good.clone().validate_restored().is_ok());
    let branch = (0..good.trees[0].branches.len())
        .find(|&i| good.trees[0].branches[i].alternate.is_some())
        .unwrap_or(0);
    let observed = (0..good.trees[0].leaves.len())
        .find(|&i| {
            let l = &good.trees[0].leaves[i];
            l.obs.is_some() && l.stats.n > 0.0
        })
        .unwrap();
    let damage: Vec<Damage> = vec![
        ("settings", |m, _, _| m.cfg.max_slots = 1),
        ("weight", |m, _, _| m.w_sum = f64::NAN),
        ("negative weight", |m, _, _| m.w_sum = -1.0),
        ("a tree short", |m, _, _| {
            m.trees.pop();
        }),
        ("target weight", |m, _, _| {
            m.trees[0].target_weight = f64::INFINITY
        }),
        ("negative target weight", |m, _, _| {
            m.trees[0].target_weight = -1.0
        }),
        ("no leaves", |m, _, _| m.trees[0].leaves.clear()),
        ("feature", |m, b, _| m.trees[0].branches[b].feature = 3),
        ("threshold", |m, b, _| {
            m.trees[0].branches[b].threshold = f64::NAN
        }),
        ("branch depth", |m, b, _| m.trees[0].branches[b].depth += 1),
        ("branch detector", |m, b, _| {
            m.trees[0].branches[b].drift_detector = other_detector();
        }),
        ("branch errors", |m, b, _| {
            m.trees[0].branches[b].err_stats.n = -1.0
        }),
        ("leaf depth", |m, _, l| m.trees[0].leaves[l].depth += 1),
        ("a link past the leaves", |m, b, _| {
            m.trees[0].branches[b].left = NodeRef::Leaf(10_000);
        }),
        ("a link past the branches", |m, b, _| {
            m.trees[0].branches[b].left = NodeRef::Branch(10_000);
        }),
        ("a leaf reached twice", |m, b, _| {
            m.trees[0].branches[b].left = m.trees[0].branches[b].right;
        }),
        ("a node no link reaches", |m, _, l| {
            let copy = m.trees[0].leaves[l].clone();
            m.trees[0].leaves.push(copy);
        }),
        ("statistics", |m, _, l| m.trees[0].leaves[l].stats.n = -1.0),
        ("squares not a number", |m, _, l| {
            m.trees[0].leaves[l].stats_w2 = f64::NAN;
        }),
        ("a weight without squares", |m, _, l| {
            m.trees[0].leaves[l].stats_w2 = 0.0;
        }),
        ("squares without a weight", |m, _, l| {
            let lf = &mut m.trees[0].leaves[l];
            lf.stats = TargetVar::default();
            lf.stats_w2 = 1.0;
        }),
        ("last split", |m, _, l| {
            m.trees[0].leaves[l].last_split_attempt = -1.0
        }),
        ("last split's squares", |m, _, l| {
            m.trees[0].leaves[l].last_split_attempt_w2 = f64::NAN;
        }),
        ("active and capped", |m, _, l| {
            m.trees[0].leaves[l].capped = true
        }),
        ("leaf detector", |m, _, l| {
            m.trees[0].leaves[l].drift_detector = other_detector();
        }),
        ("leaf errors", |m, _, l| {
            m.trees[0].leaves[l].err_stats.n = -1.0
        }),
        ("an inactive leaf observing", |m, _, l| {
            m.trees[0].leaves[l].active = false;
        }),
        ("radii beside observers", |m, _, l| {
            m.trees[0].leaves[l].pending_radii = vec![0.5; 3];
        }),
        ("too few radii", |m, _, l| {
            let lf = &mut m.trees[0].leaves[l];
            lf.obs = None;
            lf.pending_radii = vec![0.5; 2];
        }),
        ("a negative radius", |m, _, l| {
            let lf = &mut m.trees[0].leaves[l];
            lf.obs = None;
            lf.pending_radii = vec![0.5, -1.0, 0.5];
        }),
        ("observers short", |m, _, l| {
            m.trees[0].leaves[l].obs.as_mut().unwrap().pop();
        }),
        ("no linear model", |m, _, l| {
            m.trees[0].leaves[l].linear = None
        }),
        ("past the cap", |m, _, _| {
            m.cfg.max_state_bytes = Some(m.cfg.min_state_bytes());
        }),
    ];
    for (what, f) in damage {
        let mut m = good.clone();
        f(&mut m, branch, observed);
        assert!(!m.sound(), "{what}");
    }
}

/// A detector at other settings than the tree's.
fn other_detector() -> Adwin {
    Adwin::new(hat_adwin_cfg(0.5, 64, AdwinRange::Window))
}

/// Fixed-radius observers keep no pending radii.
#[test]
fn a_fixed_radius_leaf_with_radii_is_refused() {
    let mut m = HatRegressor::new(HatRegressorCfg {
        radius: Some(0.5),
        ..cfg()
    })
    .unwrap();
    assert!(m.sound());
    m.trees[0].leaves[0].pending_radii = vec![0.5, 0.5];
    assert!(!m.sound());
    let mut adaptive = HatRegressor::new(cfg()).unwrap();
    adaptive.trees[0].leaves[0].pending_radii = vec![0.5, 0.5];
    assert!(adaptive.sound(), "an adaptive leaf holds its radii");
}

/// A tree as deep as its cap is sound; a level deeper is not.
#[test]
fn a_tree_is_sound_down_to_its_depth_cap() {
    let good = drifted(false);
    let depth = good
        .trees
        .iter()
        .flat_map(|t| &t.leaves)
        .map(|l| l.depth as usize)
        .max()
        .unwrap();
    assert!(depth > 0);
    let mut m = good.clone();
    m.cfg.max_depth = Some(depth);
    assert!(m.sound());
    m.cfg.max_depth = Some(depth - 1);
    assert!(!m.sound());
}

/// Pruned and live alternates are counted over every target's tree.
#[test]
fn pruned_and_live_alternates_are_counted() {
    let mut m = drifted(false);
    let (pruned, live) = (m.n_pruned_alternate_trees(), m.n_live_alternate_trees());
    m.trees[0].n_pruned_alternate_trees += 3;
    m.trees[1].n_pruned_alternate_trees += 2;
    assert_eq!(m.n_pruned_alternate_trees(), pruned + 5);
    let leaf = NodeRef::Leaf(0);
    let added = m
        .trees
        .iter_mut()
        .flat_map(|t| t.branches.iter_mut())
        .filter(|b| b.alternate.is_none())
        .take(2)
        .map(|b| b.alternate = Some(leaf))
        .count();
    assert!(added == 2);
    assert_eq!(m.n_live_alternate_trees(), live + 2);
}

/// Each sum that must be finite and at least 0 is refused below 0 and at
/// infinity alike.
#[test]
fn a_leafs_sums_must_be_finite_and_at_least_0() {
    let good = drifted(false);
    let l = (0..good.trees[0].leaves.len())
        .find(|&i| good.trees[0].leaves[i].obs.is_some())
        .unwrap();
    type Set = fn(&mut HatRegLeaf, f64);
    let sums: [(&str, Set); 3] = [
        ("squares", |lf, v| lf.stats_w2 = v),
        ("last split", |lf, v| lf.last_split_attempt = v),
        ("last split's squares", |lf, v| lf.last_split_attempt_w2 = v),
    ];
    for (what, set) in sums {
        for v in [-1.0, f64::INFINITY] {
            let mut m = good.clone();
            set(&mut m.trees[0].leaves[l], v);
            assert!(!m.sound(), "{what} {v}");
        }
    }
}

/// A root leaf fed `n` rows of `y = ±1` on two features, never yet trying a
/// split.
fn fed(c: HatRegressorCfg, n: usize, second: impl Fn(f64) -> f64) -> HatRegressor {
    let mut m = HatRegressor::new(HatRegressorCfg {
        grace_period: 1e18,
        bootstrap_sampling: false,
        leaf_prediction: RegLeafPrediction::Mean,
        radius: Some(0.25),
        ..c
    })
    .unwrap();
    for i in 0..n {
        let x0 = (i % 2) as f64 + 0.01 * (i % 7) as f64;
        let y = if i % 2 == 0 { -1.0 } else { 1.0 } + 0.01 * (i % 5) as f64;
        m.step(&[x0, second(x0)], &[Some(y)], 1.0, 1.0);
    }
    assert_eq!(m.total_branches(), 0);
    m
}

/// Whether the root leaf splits when asked.
fn splits(mut m: HatRegressor) -> bool {
    let cfg = m.cfg.clone();
    let cap = cfg.per_target_budget();
    let took = m.trees[0].try_split(0, ParentLink::Root, &cfg, cap);
    assert_eq!(took, m.total_branches() == 1);
    took
}

/// Two features that split alike are tied: a split only once the bound
/// `√(ln(1/δ) / 2n)` is under `tau`. One feature that splits needs no bound.
#[test]
fn a_tie_splits_once_the_bound_is_under_tau() {
    for preprune in [true, false] {
        let eps = ((1.0 / 0.01f64).ln() / 200.0).sqrt();
        for (tau, want) in [(eps * 1.001, true), (eps * 0.999, false)] {
            let c = HatRegressorCfg {
                delta: 0.01,
                tau,
                merit_preprune: preprune,
                ..cfg()
            };
            assert_eq!(splits(fed(c, 100, |x| x)), want, "{preprune} {tau}");
        }
        let c = HatRegressorCfg {
            delta: 1e-90,
            tau: 0.0,
            merit_preprune: preprune,
            ..cfg()
        };
        assert!(splits(fed(c, 100, |_| 3.0)), "{preprune}");
    }
}

/// No split at the depth cap or without room for two more nodes.
#[test]
fn a_leaf_that_may_not_split_does_not() {
    let base = || HatRegressorCfg {
        delta: 0.01,
        ..cfg()
    };
    assert!(splits(fed(base(), 100, |_| 3.0)));
    let c = base();
    let need = hat_reg_struct_bytes(
        2,
        2,
        1,
        c.adwin_max_width,
        RegLeafPrediction::Mean,
        &c.leaf_model,
    );
    for (room, want) in [(need, true), (need - 1, false)] {
        let mut m = fed(base(), 100, |_| 3.0);
        let cfg = m.cfg.clone();
        assert_eq!(
            m.trees[0].try_split(0, ParentLink::Root, &cfg, room),
            want,
            "{room}"
        );
    }
}

/// A branch over two leaves and an alternate, with chosen absolute-error
/// statistics, stepped one row the main leaf misses by `miss`.
fn contest(cur: (f64, f64, f64), alt: (f64, f64, f64), miss: f64) -> HatRegressor {
    let mut m = HatRegressor::new(HatRegressorCfg {
        drift_window_threshold: 100,
        bootstrap_sampling: false,
        switch_significance: 0.05,
        grace_period: 1e18,
        leaf_prediction: RegLeafPrediction::Mean,
        ..cfg()
    })
    .unwrap();
    let cfg = m.cfg.clone();
    let stats = |(n, mean, s): (f64, f64, f64)| TargetVar { n, mean, s };
    let leaf = |depth: u16| {
        let mut l = HatRegLeaf::new(
            depth,
            TargetVar::default(),
            0.0,
            65_535,
            None,
            cfg.new_adwin(),
            true,
            Vec::new(),
        );
        l.stats = TargetVar {
            n: 10.0,
            mean: 0.0,
            s: 1.0,
        };
        l.stats_w2 = 10.0;
        l
    };
    let t = &mut m.trees[0];
    t.leaves = vec![leaf(1), leaf(1), leaf(0)];
    t.leaves[2].err_stats = stats(alt);
    t.branches = vec![HatRegBranch {
        feature: 0,
        threshold: 0.0,
        depth: 0,
        left: NodeRef::Leaf(0),
        right: NodeRef::Leaf(1),
        alternate: Some(NodeRef::Leaf(2)),
        drift_detector: cfg.new_adwin(),
        err_stats: stats(cur),
    }];
    t.root = NodeRef::Branch(0);
    let mut compact = false;
    t.learn_node(
        NodeRef::Branch(0),
        ParentLink::Root,
        &[-1.0, 0.0],
        miss,
        1.0,
        0,
        &cfg,
        1 << 30,
        &mut compact,
    );
    m
}

/// One more observation by Welford's recursion.
fn welford((n, mean, s): (f64, f64, f64), v: f64) -> (f64, f64, f64) {
    let m = mean + (v - mean) / (n + 1.0);
    (n + 1.0, m, s + (v - mean) * (v - m))
}

/// The alternate swaps in where its mean absolute error is below the
/// branch's with a two-sided Welch `z`-test at `switch_significance`, is
/// pruned where above, and stays otherwise; zero variance tests nothing but
/// whether the means differ; both need more than the threshold rows.
#[test]
fn the_alternate_swaps_or_is_pruned_by_welchs_test() {
    let (mut swaps, mut prunes, mut stays) = (0, 0, 0);
    for step in -60..=60 {
        let gap = f64::from(step) * 0.005;
        let cur = (400.0, 1.0, 400.0 * 0.25);
        let alt = (401.0, 1.0 + gap, 400.0 * 0.36);
        let m = contest(cur, alt, 1.0);
        let (n, mean, s) = welford(cur, 1.0);
        let se = ((s / (n - 1.0)) / n + (alt.2 / (alt.0 - 1.0)) / alt.0).sqrt();
        let p = libm::erfc((alt.1 - mean).abs() / se / std::f64::consts::SQRT_2);
        if (p - 0.05).abs() < 1e-6 {
            continue;
        }
        let (sw, pr) = (m.n_switch_alternate_trees(), m.n_pruned_alternate_trees());
        if p <= 0.05 && alt.1 < mean {
            assert_eq!((sw, pr), (1, 0), "{gap}");
            swaps += 1;
        } else if p <= 0.05 {
            assert_eq!((sw, pr), (0, 1), "{gap}");
            prunes += 1;
        } else {
            assert_eq!((sw, pr), (0, 0), "{gap}");
            stays += 1;
        }
    }
    assert!(
        swaps > 5 && prunes > 5 && stays > 5,
        "{swaps} {prunes} {stays}"
    );
    // No spread on either side: any difference is significant, none is not.
    for (alt_mean, want) in [(0.5, (1, 0)), (1.5, (0, 1)), (1.0, (0, 0))] {
        let m = contest((200.0, 1.0, 0.0), (200.0, alt_mean, 0.0), 1.0);
        let got = (m.n_switch_alternate_trees(), m.n_pruned_alternate_trees());
        assert_eq!(got, want, "{alt_mean}");
    }
    // Each side must be past the threshold of 100, strictly.
    for (cur_n, alt_n, tested) in [
        (100.0, 101.0, true),
        (100.0, 100.0, false),
        (99.0, 200.0, false),
    ] {
        let m = contest((cur_n, 1.0, 0.0), (alt_n, 0.0, 0.0), 1.0);
        assert_eq!(m.n_switch_alternate_trees() == 1, tested, "{cur_n} {alt_n}");
    }
}

/// A read refuses a row of the wrong shape, a value not usable or a time
/// running back, each alone, and takes a time of 0; a learning step also
/// refuses its target count and weight, and changes nothing when it does.
#[test]
fn a_bad_row_is_refused_whole() {
    let c = HatRegressorCfg {
        n_targets: 2,
        ..cfg()
    };
    let mut m = HatRegressor::new(c).unwrap();
    for i in 0..30 {
        let v = f64::from(i % 7);
        m.step(&[v, 1.0], &[Some(v), Some(2.0 * v)], 1.0, 1.0);
    }
    let read = |x: &[f64], d: f64| {
        let mut out = Step::default();
        m.predict_into(x, d, &mut out);
        assert_eq!(out.pred.len(), 2);
        !out.pred[0].is_nan()
    };
    assert!(read(&[1.0, 1.0], 0.0));
    assert!(!read(&[1.0], 1.0) && !read(&[1.0, 1.0, 0.0], 1.0));
    assert!(!read(&[f64::NAN, 1.0], 1.0));
    assert!(!read(&[1.0, 1.0], f64::NAN) && !read(&[1.0, 1.0], -1.0));
    type Row<'a> = (&'a [f64], &'a [Option<f64>], f64, f64);
    let y: &[Option<f64>] = &[Some(1.0), Some(2.0)];
    let x: &[f64] = &[1.0, 1.0];
    let bad: [Row; 9] = [
        (&[1.0], y, 1.0, 1.0),
        (x, &[Some(1.0)], 1.0, 1.0),
        (x, &[Some(1.0), Some(1.0), Some(1.0)], 1.0, 1.0),
        (&[f64::NAN, 1.0], y, 1.0, 1.0),
        (x, y, f64::NAN, 1.0),
        (x, y, -1.0, 1.0),
        (x, y, 1.0, f64::NAN),
        (x, y, 1.0, f64::INFINITY),
        (x, y, 1.0, -1.0),
    ];
    for (i, (x, y, d, w)) in bad.into_iter().enumerate() {
        let mut t = m.clone();
        let mut out = Step::default();
        t.learn_into(x, y, d, w, &mut out);
        assert!(out.pred.iter().all(|p| p.is_nan()), "row {i}");
        assert_eq!(t, m, "row {i}");
    }
    for (d, w) in [(0.0, 1.0), (1.0, 0.0)] {
        let mut t = m.clone();
        let mut out = Step::default();
        t.learn_into(x, y, d, w, &mut out);
        assert!(!out.pred[0].is_nan(), "{d} {w}");
        assert_eq!(t == m, w == 0.0, "{d} {w}");
    }
    // The least normal weight is learned.
    let mut t = HatRegressor::new(cfg()).unwrap();
    let mut out = Step::default();
    t.learn_into(x, &[Some(1.0)], 1.0, f64::MIN_POSITIVE, &mut out);
    assert_eq!(t.w_sum, f64::MIN_POSITIVE);
}

/// The trait's reports: the reason of a null, the floor a read is asked for,
/// each target's weight, and the cap with the bytes held to it.
#[test]
fn a_model_answers_the_models_reports() {
    for (n_eff, want) in [(0.0, Reason::WarmRows), (1.0, Reason::NotIdentified)] {
        let mut out = Step {
            pred: vec![f64::NAN],
            n_eff,
            ..Step::default()
        };
        HatRegressor::new(cfg()).unwrap().name_nulls(&mut out);
        assert_eq!(out.withheld, want);
    }
    let c = HatRegressorCfg {
        n_targets: 2,
        min_weight: 1e9,
        ..cfg()
    };
    let mut m = HatRegressor::new(c).unwrap();
    for i in 0..30 {
        let v = f64::from(i % 7);
        let second = (i < 12).then_some(2.0 * v);
        m.step(&[v, 1.0], &[Some(v), second], 1.0, 1.0);
    }
    let x = [1.0, 1.0];
    let y = [Some(1.0), Some(2.0)];
    let floored = m.predict_with_floor(&x, &y, 1.0, 0.0);
    assert_eq!(m.cfg.min_weight, 1e9);
    let mut open = m.clone();
    open.cfg.min_weight = 0.0;
    let want = OnlineModel::predict_with(&open, &x, &y, 1.0);
    assert!(!want.pred[0].is_nan());
    assert_eq!(floored.pred, want.pred);
    let mut weights = vec![7.0];
    assert!(m.target_n_eff_into(&mut weights));
    assert_eq!(weights, [30.0, 12.0]);
    let held = m.reserved_bytes();
    assert_eq!(m.held_state(), Some((held, m.cfg.cap())));
    assert_eq!(m.grown_bytes(), Some(held));
    let least = m.min_cap_now();
    m.set_state_cap(Some(least + 1));
    assert_eq!(m.cfg.cap(), least + 1);
}

/// The shape the bank reads: the targets, the features, and a slot a target.
#[test]
fn a_model_reports_its_shape() {
    let m = HatRegressor::new(HatRegressorCfg {
        n_features: 4,
        n_targets: 3,
        ..cfg()
    })
    .unwrap();
    assert_eq!(
        (
            OnlineModel::n_targets(&m),
            OnlineModel::n_features(&m),
            OnlineModel::n_outputs(&m)
        ),
        (3, 4, 3)
    );
}

#[test]
fn settings_alike_but_for_the_stream() {
    let model = |c| HatRegressor::new(c).unwrap();
    let a = model(cfg());
    assert!(a.same_settings_but_stream(&model(HatRegressorCfg { stream: 7, ..cfg() })));
    assert!(!a.same_settings_but_stream(&model(HatRegressorCfg { seed: 1, ..cfg() })));
}

/// A branch on feature 0 at 0 over leaves of means 1 and 2, with an alternate
/// leaf of mean 4.
fn three_leaves() -> HatRegressor {
    let mut m = contest((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0);
    m.trees[0].target_weight = 1.0;
    for (l, mean) in m.trees[0].leaves.iter_mut().zip([1.0, 2.0, 4.0]) {
        l.stats = TargetVar {
            n: 1.0,
            mean,
            s: 0.0,
        };
    }
    m
}

/// A read averages the leaf it reaches with those of the alternates on its
/// way, a value on a threshold going left, once the target's weight is at its
/// floor and above 0.
#[test]
fn a_read_averages_the_main_leaf_and_the_alternates() {
    let mut m = three_leaves();
    let read = |m: &HatRegressor, x0: f64| m.trees[0].predict(&[x0, 0.0], &m.cfg);
    assert_eq!(
        [read(&m, -1.0), read(&m, 0.0), read(&m, 1.0)],
        [2.5, 2.5, 3.0]
    );
    m.trees[0].target_weight = 5.0;
    m.cfg.min_weight = 5.0;
    assert_eq!(read(&m, 1.0), 3.0);
    m.cfg.min_weight = 6.0;
    assert!(read(&m, 1.0).is_nan());
    m.cfg.min_weight = 0.0;
    m.trees[0].target_weight = 0.0;
    assert!(read(&m, 1.0).is_nan());
}

/// A linear leaf answers with its model where the mode uses it, not with its
/// mean.
#[test]
fn a_linear_leaf_answers_with_its_model() {
    let mut m = HatRegressor::new(HatRegressorCfg {
        grace_period: 1e18,
        bootstrap_sampling: false,
        leaf_prediction: RegLeafPrediction::Model,
        leaf_model: LeafLinearCfg {
            kind: LeafLinearKind::Ridge,
            ..Default::default()
        },
        ..cfg()
    })
    .unwrap();
    for i in 0..200 {
        let x0 = f64::from(i % 10);
        m.step(&[x0, 0.0], &[Some(2.0 * x0)], 1.0, 1.0);
    }
    let x = [9.0, 0.0];
    let leaf = &m.trees[0].leaves[0];
    let got = leaf.predict(&x, &m.cfg).unwrap();
    assert!(
        (got - 18.0).abs() < 0.5 && (leaf.stats.mean - 9.0).abs() < 1e-9,
        "{got}"
    );
}

/// An alternate is spawned only where one more leaf fits the tree's share of
/// the cap.
#[test]
fn an_alternate_needs_room_for_its_leaf() {
    let c = HatRegressorCfg {
        leaf_prediction: RegLeafPrediction::Mean,
        ..cfg()
    };
    let m = HatRegressor::new(c.clone()).unwrap();
    let need = hat_reg_struct_bytes(2, 2, 0, c.adwin_max_width, c.leaf_prediction, &c.leaf_model);
    assert!(m.trees[0].may_spawn_alternate(&c, need));
    assert!(!m.trees[0].may_spawn_alternate(&c, need - 1));
}

/// A leaf still waiting for its observers holds 8 bytes a pending radius.
#[test]
fn pending_radii_are_counted_until_the_observers_exist() {
    let mut m = three_leaves();
    for l in &mut m.trees[0].leaves {
        l.obs = None;
    }
    let bare = m.trees[0].state_bytes(&m.cfg);
    m.trees[0].leaves[0].pending_radii = vec![1.0, 2.0];
    m.trees[0].leaves[1].pending_radii = vec![1.0, 2.0];
    assert_eq!(m.trees[0].state_bytes(&m.cfg), bare + 32);
}

/// A split is attempted on the row that makes up the grace period exactly,
/// and the attempt's marks are the weights the observers hold, coming down to
/// them where they stood higher.
#[test]
fn a_split_is_attempted_once_the_grace_period_is_full() {
    let c = HatRegressorCfg {
        grace_period: 10.0,
        bootstrap_sampling: false,
        leaf_prediction: RegLeafPrediction::Mean,
        ..cfg()
    };
    let mut m = HatRegressor::new(c).unwrap();
    let marks = |m: &HatRegressor| {
        let l = &m.trees[0].leaves[0];
        (l.last_split_attempt, l.last_split_attempt_w2)
    };
    for i in 0..10 {
        assert_eq!(marks(&m), (0.0, 0.0), "row {i}");
        m.step(&[f64::from(i), 0.0], &[Some(1.0)], 1.0, 1.0);
    }
    assert_eq!(marks(&m), (10.0, 10.0));
    let l = &mut m.trees[0].leaves[0];
    (l.last_split_attempt, l.last_split_attempt_w2) = (1e9, 1e9);
    l.kish_guard.reset();
    m.step(&[1.0, 0.0], &[Some(1.0)], 1.0, 2.0);
    assert_eq!(marks(&m), (12.0, 14.0));
}

/// A failed attempt freezes the observers' grid, and its marks are the
/// weights they hold after it, to the bit.
#[test]
fn a_failed_attempts_marks_are_the_frozen_observers_weights() {
    let c = HatRegressorCfg {
        grace_period: 100.0,
        max_slots: 8,
        bootstrap_sampling: false,
        leaf_prediction: RegLeafPrediction::Mean,
        ..cfg()
    };
    let mut m = HatRegressor::new(c).unwrap();
    let mut s = 1u64;
    for i in 0..200 {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let x0 = (s >> 11) as f64 / (1u64 << 53) as f64;
        m.step(
            &[x0, 0.0],
            &[Some(1.0)],
            1.0,
            0.1 + 0.001 * f64::from(i % 7),
        );
        if m.trees[0].leaves[0].last_split_attempt > 0.0 {
            break;
        }
    }
    let l = &m.trees[0].leaves[0];
    let obs = l.obs.as_deref().unwrap();
    assert!(!obs[0].is_provisional());
    assert_eq!(
        (l.last_split_attempt, l.last_split_attempt_w2),
        obs[0].total_w_w2()
    );
}

/// The difference of the two sides must be significant after allowing for
/// every cut tried: `p` times the cuts under `delta`.
#[test]
fn a_splits_significance_counts_the_cuts_tried() {
    let mut s = 7u64;
    let mut noise = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    let mut m = HatRegressor::new(HatRegressorCfg {
        grace_period: 1e18,
        bootstrap_sampling: false,
        leaf_prediction: RegLeafPrediction::Mean,
        radius: Some(0.25),
        ..cfg()
    })
    .unwrap();
    for i in 0..400 {
        let x0 = f64::from(i % 10);
        let y = if x0 > 4.5 { 0.15 } else { -0.15 } + noise();
        m.step(&[x0, 3.0], &[Some(y)], 1.0, 1.0);
    }
    let obs = &m.trees[0].leaves[0].obs.as_deref().unwrap()[0];
    let best = obs.best_split(m.cfg.min_child_weight, true).unwrap();
    let cuts = obs.slots.len() - 1;
    let (t2, df) = crate::hoeffding_tree_regressor::kish_t2(
        &best.left,
        best.left_w2,
        &best.right,
        best.right_w2,
    )
    .unwrap();
    let p = 2.0 * crate::special::student_t_sf(t2.sqrt(), df);
    assert!(cuts == 9 && p < 0.01, "{cuts} {p}");
    for (delta, took) in [(2.0 * p, false), (10.0 * p, true)] {
        let mut t = m.clone();
        t.cfg.delta = delta;
        assert_eq!(splits(t), took, "{delta}");
    }
}

/// A uniform draw in `[0, 1)` from a fixed stream.
fn uniform(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A root leaf that has seen `rows`, never yet attempting a split.
fn leaf_of(c: HatRegressorCfg, rows: &[([f64; 2], f64)]) -> HatRegressor {
    let mut m = HatRegressor::new(HatRegressorCfg {
        grace_period: 1e18,
        bootstrap_sampling: false,
        leaf_prediction: RegLeafPrediction::Mean,
        ..c
    })
    .unwrap();
    for (x, y) in rows {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    m
}

/// Forty rows of two features that each shift `y`, the first more.
fn two_effects(second: impl Fn(f64, f64) -> f64) -> Vec<([f64; 2], f64)> {
    (0..40)
        .map(|i| {
            let (x0, x1) = (f64::from(i % 2), f64::from(i / 2 % 2));
            ([x0, second(x0, x1)], 10.0 * x0 + 8.0 * x1)
        })
        .collect()
}

/// A split needs a gain above 0; with a runner-up, one under `1 - ε` of the
/// best's, or `ε` under the tie threshold. Both comparisons are strict.
#[test]
fn a_split_is_chosen_past_each_bound_strictly() {
    let c = |tau, delta| HatRegressorCfg {
        merit_preprune: false,
        radius: Some(0.25),
        tau,
        delta,
        ..cfg()
    };
    let constant = |second: fn(f64, f64) -> f64| -> Vec<([f64; 2], f64)> {
        two_effects(second)
            .into_iter()
            .map(|(x, _)| (x, 1.0))
            .collect()
    };
    assert!(!splits(leaf_of(c(10.0, 0.01), &constant(|_, _| 3.0))));
    assert!(!splits(leaf_of(c(10.0, 0.01), &constant(|_, x1| x1))));
    // A runner-up well under the best.
    let rows = two_effects(|_, x1| x1);
    let m = leaf_of(c(0.0, 0.01), &rows);
    let merit = |f: usize| {
        m.trees[0].leaves[0].obs.as_deref().unwrap()[f]
            .best_split(m.cfg.min_child_weight, false)
            .unwrap()
            .merit
    };
    let ratio = merit(1) / merit(0);
    assert!(merit(1) > 1.0 && ratio > 0.5 && ratio < 0.75, "{ratio}");
    let eps = |delta: f64| (libm::log(1.0 / delta) / 80.0).sqrt();
    assert!(ratio < 1.0 - eps(0.01));
    assert!(splits(leaf_of(c(0.0, 0.5), &rows)));
    // At `ratio == 1 - ε` to the bit the runner-up is too close.
    let near = libm::exp(-80.0 * (1.0 - ratio) * (1.0 - ratio));
    let at = (0..40_000u64)
        .map(|k| f64::from_bits(near.to_bits() - 20_000 + k))
        .find(|&d| 1.0 - eps(d) == ratio)
        .expect("a delta at the bound");
    assert!(!splits(leaf_of(c(0.0, at), &rows)));
    // Tied features split once `ε` is under the tie threshold.
    let twins = two_effects(|x0, _| x0);
    assert!(!splits(leaf_of(c(eps(0.01), 0.01), &twins)));
    assert!(splits(leaf_of(c(eps(0.01) * 1.01, 0.01), &twins)));
}

/// The children of an adaptive split are seeded with each side's radii: none
/// where no feature has spread on that side, and none past the depth cap.
#[test]
fn a_splits_children_are_seeded_with_radii_where_there_is_spread() {
    let seeded = |rows: &[([f64; 2], f64)], max_depth: Option<usize>| {
        let mut m = leaf_of(
            HatRegressorCfg {
                merit_preprune: false,
                max_depth: None,
                ..cfg()
            },
            rows,
        );
        m.cfg.max_depth = max_depth;
        let cfg = m.cfg.clone();
        let cap = cfg.per_target_budget();
        assert!(m.trees[0].try_split(0, ParentLink::Root, &cfg, cap));
        assert_eq!(m.trees[0].branches[0].feature, 0);
        let l = &m.trees[0].leaves;
        (l[0].pending_radii.clone(), l[1].pending_radii.clone())
    };
    let rows = |values: &[f64], second: fn(usize) -> f64| -> Vec<([f64; 2], f64)> {
        (0..60)
            .map(|i| {
                let x0 = values[i % values.len()];
                ([x0, second(i)], if x0 < 5.0 { 0.0 } else { 10.0 })
            })
            .collect()
    };
    let flat: fn(usize) -> f64 = |_| 3.0;
    let (l, r) = seeded(&rows(&[0.0, 1.0, 2.0, 3.0, 10.0], flat), None);
    assert!(
        l.len() == 2 && l[0] > 0.0 && l[1] == 0.0 && r.is_empty(),
        "{l:?} {r:?}"
    );
    let (l, r) = seeded(&rows(&[0.0, 10.0, 11.0, 12.0], flat), None);
    assert!(
        r.len() == 2 && r[0] > 0.0 && r[1] == 0.0 && l.is_empty(),
        "{l:?} {r:?}"
    );
    // Only the second feature has spread.
    let (l, r) = seeded(&rows(&[0.0, 10.0], |i| (i / 2 % 7) as f64), None);
    for side in [l, r] {
        assert!(
            side.len() == 2 && side[0] == 0.0 && side[1] > 0.0,
            "{side:?}"
        );
    }
    let (l, r) = seeded(&rows(&[0.0, 1.0, 2.0, 3.0, 10.0], flat), Some(1));
    assert!(l.is_empty() && r.is_empty());
}

/// A leaf keeps the moments of its absolute errors, restarted where its
/// detector finds the error fell.
#[test]
fn a_leafs_errors_restart_when_its_error_fell() {
    let mut m = leaf_of(cfg(), &[]);
    let mut det = m.cfg.new_adwin();
    let mut err = TargetVar::default();
    let mut u = uniform(3);
    let (mut fell, mut rose) = (0, 0);
    for i in 0..3000 {
        let y = (u() - 0.5) * if (600..1600).contains(&i) { 40.0 } else { 0.4 };
        let stats = m.trees[0].leaves[0].stats;
        if stats.n > 0.0 {
            let e = (y - stats.mean).abs();
            let before = det.estimation();
            let (changed, after) = det.update_estimated(e);
            err.update(e, 1.0);
            if changed && after < before {
                err = TargetVar::default();
                fell += 1;
            } else if changed {
                rose += 1;
            }
        }
        m.step(&[0.0, 0.0], &[Some(y)], 1.0, 1.0);
        assert_eq!(m.trees[0].leaves[0].err_stats, err, "row {i}");
    }
    assert!(fell > 0 && rose > 0, "{fell} {rose}");
}

/// Each target's tree draws its own resampling counts.
#[test]
fn each_target_resamples_by_its_own_draws() {
    let mut m = HatRegressor::new(HatRegressorCfg {
        n_targets: 2,
        grace_period: 1e18,
        leaf_prediction: RegLeafPrediction::Mean,
        ..cfg()
    })
    .unwrap();
    for _ in 0..50 {
        m.step(&[0.0, 0.0], &[Some(1.0), Some(1.0)], 1.0, 1.0);
    }
    assert_ne!(m.trees[0].leaves[0].stats.n, m.trees[1].leaves[0].stats.n);
}

/// A linear leaf is told the leaf's mean only once the leaf has one.
#[test]
fn a_linear_leaf_is_updated_with_the_mean_it_had() {
    let mut m = HatRegressor::new(HatRegressorCfg {
        grace_period: 1e18,
        bootstrap_sampling: false,
        leaf_prediction: RegLeafPrediction::Model,
        leaf_model: LeafLinearCfg {
            kind: LeafLinearKind::Ridge,
            ..Default::default()
        },
        ..cfg()
    })
    .unwrap();
    let cfg = m.cfg.clone();
    let mut want = LeafLinear::new(2, &cfg.leaf_model);
    let mut stats = TargetVar::default();
    for i in 0..30 {
        let x = [f64::from(i % 5), f64::from(i % 3)];
        let y = 3.0 + x[0] - x[1];
        want.update_w2(
            &x,
            y,
            1.0,
            1.0,
            stats.mean,
            i > 0,
            cfg.leaf_prediction,
            &cfg.leaf_model,
        );
        stats.update(y, 1.0);
        m.step(&x, &[Some(y)], 1.0, 1.0);
        assert_eq!(m.trees[0].leaves[0].linear.as_ref(), Some(&want), "row {i}");
    }
}

/// Without pre-pruning, a failed attempt marks the rows seen, so the next
/// waits another grace period.
#[test]
fn a_failed_attempt_without_prepruning_waits_a_grace_period() {
    let mut m = HatRegressor::new(HatRegressorCfg {
        grace_period: 10.0,
        merit_preprune: false,
        bootstrap_sampling: false,
        leaf_prediction: RegLeafPrediction::Mean,
        ..cfg()
    })
    .unwrap();
    for i in 0..25 {
        m.step(&[f64::from(i % 4), 0.0], &[Some(1.0)], 1.0, 1.0);
        assert_eq!(
            m.trees[0].leaves[0].last_split_attempt,
            f64::from((i + 1) / 10 * 10),
            "row {i}"
        );
        assert_eq!(m.trees[0].rows_learned, i as u64 + 1);
    }
}

/// A branch whose error rose under an alternate already there grows no
/// second one.
#[test]
fn a_branch_with_an_alternate_grows_no_other() {
    let mut m = contest((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0);
    let cfg = m.cfg.clone();
    let t = &mut m.trees[0];
    for l in &mut t.leaves {
        l.stats.n = 1e12;
    }
    t.branches[0].drift_detector = cfg.new_adwin();
    for _ in 0..600 {
        t.branches[0].drift_detector.update_estimated(0.0);
    }
    let held = (t.leaves.len(), t.n_alternate_trees);
    let mut restarted = false;
    for _ in 0..2000 {
        let n = t.branches[0].err_stats.n;
        t.learn_node(
            NodeRef::Branch(0),
            ParentLink::Root,
            &[-1.0, 0.0],
            10.0,
            1.0,
            0,
            &cfg,
            1 << 30,
            &mut false,
        );
        if t.branches[0].err_stats.n <= n {
            restarted = true;
            break;
        }
    }
    assert!(restarted);
    assert_eq!((t.leaves.len(), t.n_alternate_trees), held);
}

/// Restore takes a sound model and refuses one with damaged settings, a
/// shared weight not finite or below 0, a tree too many or too few, or more
/// bytes than its cap.
#[test]
fn a_model_is_sound_only_whole_and_within_its_cap() {
    let mut m = HatRegressor::new(HatRegressorCfg {
        n_targets: 2,
        ..cfg()
    })
    .unwrap();
    for i in 0..30 {
        let v = f64::from(i % 7);
        m.step(&[v, 1.0], &[Some(v), Some(2.0 * v)], 1.0, 1.0);
    }
    assert!(m.sound());
    assert_eq!(m.clone().validate_restored().unwrap(), m);
    let zero = HatRegressor::new(cfg()).unwrap();
    assert!(zero.sound() && zero.w_sum == 0.0);
    let damage: [ModelDamage; 6] = [
        ("settings", |m| m.cfg.grace_period = 0.0),
        ("negative weight", |m| m.w_sum = -1.0),
        ("infinite weight", |m| m.w_sum = f64::INFINITY),
        ("a tree short", |m| drop(m.trees.pop())),
        ("a tree's shape", |m| m.trees[1].leaves.clear()),
        ("past the cap", |m| {
            m.cfg.max_state_bytes = Some(m.reserved_bytes() - 1)
        }),
    ];
    for (what, edit) in damage {
        let mut bad = m.clone();
        edit(&mut bad);
        assert!(!bad.sound(), "{what}");
        assert!(bad.validate_restored().is_err(), "{what}");
    }
    let mut at = m.clone();
    at.cfg.max_state_bytes = Some(at.reserved_bytes());
    assert!(at.sound());
}

/// A read with no answer names the warm-up before any row, and after it a
/// target no row has reached.
#[test]
fn a_reads_null_is_the_warm_up_then_an_unreached_target() {
    let mut m = HatRegressor::new(HatRegressorCfg {
        n_targets: 2,
        ..cfg()
    })
    .unwrap();
    let why = |m: &HatRegressor| {
        let mut out = Step::default();
        m.predict_into(&[1.0, 1.0], 1.0, &mut out);
        assert!(out.pred[1].is_nan());
        out.withheld
    };
    assert_eq!(why(&m), Reason::WarmRows);
    m.step(&[1.0, 1.0], &[Some(1.0), None], 1.0, 1.0);
    assert_eq!(why(&m), Reason::NotIdentified);
}

/// A cap below the structure's least is set as it stands (a load under it is
/// refused), and rows learned after it park no leaf: only a change of the
/// structure does.
#[test]
fn rows_under_an_impossible_cap_park_no_leaf() {
    let mut m = HatRegressor::new(HatRegressorCfg {
        grace_period: 10.0,
        bootstrap_sampling: false,
        leaf_prediction: RegLeafPrediction::Mean,
        ..cfg()
    })
    .unwrap();
    m.set_state_cap(Some(1));
    for i in 0..20 {
        m.step(&[f64::from(i % 3), 0.0], &[Some(1.0)], 1.0, 1.0);
    }
    let l = &m.trees[0].leaves[0];
    assert_eq!((l.active, l.capped), (true, false));
}

/// Where the observers' grid coarsens on the row that fills the grace period,
/// the split is attempted on that row. One feature; 400,000 rows of weight
/// 1e-8 are lost against the weights before them.
#[test]
fn a_split_is_attempted_on_the_row_that_coarsens_the_grid() {
    let mut m = HatRegressor::new(HatRegressorCfg {
        n_features: 1,
        grace_period: 2.0,
        max_slots: 2,
        bootstrap_sampling: false,
        leaf_prediction: RegLeafPrediction::Mean,
        ..cfg()
    })
    .unwrap();
    let mut row = |x: f64, w: f64| {
        m.step(&[x], &[Some(1.0)], 1.0, w);
        let l = &m.trees[0].leaves[0];
        let held = l.obs.as_deref().unwrap()[0].total_w_w2();
        (l.last_split_attempt, held)
    };
    row(0.0, 1.0);
    row(0.0, 1.0);
    for _ in 0..400_000 {
        row(0.0, 1e-8);
    }
    row(1.0, 1e-8);
    let (mark, held) = row(2.0, 6e-3);
    assert_eq!(mark, held.0);
}

/// At this `adwin_delta` errors of 0 and 1 cut on their 64th, the mean left
/// at 2/7 before and after to the bit.
const TIE_DELTA: f64 = 0.6;
const TIE_ERRORS: &str = "0000011111110100011101001001001100000000000000100000000010000001";

/// A leaf of mean 0 and weight past moving, so a row's error is its target.
fn heavy(l: &mut HatRegLeaf) {
    l.stats = TargetVar {
        n: 1e300,
        mean: 0.0,
        s: 0.0,
    };
}

/// A change that leaves the error's mean where it was is not a fall: a leaf
/// keeps its errors.
#[test]
fn a_leaf_keeps_its_errors_on_a_change_that_moves_no_mean() {
    let c = HatRegressorCfg {
        adwin_delta: TIE_DELTA,
        ..cfg()
    };
    let mut m = leaf_of(c, &[]);
    heavy(&mut m.trees[0].leaves[0]);
    let mut det = m.cfg.new_adwin();
    for (i, b) in TIE_ERRORS.bytes().enumerate() {
        let e = f64::from(u8::from(b == b'1'));
        let before = det.estimation();
        let (changed, after) = det.update_estimated(e);
        assert_eq!(changed, i == 63, "row {i}");
        if changed {
            assert_eq!((before, after), (2.0 / 7.0, 2.0 / 7.0));
        }
        let y = m.trees[0].leaves[0].stats.mean + e;
        m.step(&[0.0, 0.0], &[Some(y)], 1.0, 1.0);
    }
    assert_eq!(m.trees[0].leaves[0].err_stats.n, 64.0);
}

/// Nor at a branch: the change counts as a rise, and an alternate grows.
#[test]
fn a_branch_grows_an_alternate_on_a_change_that_moves_no_mean() {
    let mut m = contest((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0);
    m.cfg.adwin_delta = TIE_DELTA;
    let cfg = m.cfg.clone();
    let t = &mut m.trees[0];
    t.branches[0].alternate = None;
    t.leaves.truncate(2);
    t.leaves.iter_mut().for_each(heavy);
    t.branches[0].drift_detector = cfg.new_adwin();
    t.branches[0].err_stats = TargetVar::default();
    let held = t.n_alternate_trees;
    for b in TIE_ERRORS.bytes() {
        assert_eq!(t.n_alternate_trees, held);
        let y = t.leaves[0].stats.mean + f64::from(u8::from(b == b'1'));
        t.learn_node(
            NodeRef::Branch(0),
            ParentLink::Root,
            &[-1.0, 0.0],
            y,
            1.0,
            0,
            &cfg,
            1 << 30,
            &mut false,
        );
    }
    assert_eq!(t.n_alternate_trees, held + 1);
}
