//! Behaviour of `HatClassifier`'s settings, byte accounts, node statistics,
//! reported counts, cap and restore check.

use super::*;
use crate::hat::{MIN_HAT_ADWIN_MAX_WIDTH, hat_adwin_cfg};

fn cfg() -> HatClassifierCfg {
    HatClassifierCfg {
        n_features: 2,
        ..Default::default()
    }
}

/// Whether the settings are refused, and with what.
fn refusal(change: impl Fn(&mut HatClassifierCfg)) -> Option<String> {
    let mut c = cfg();
    change(&mut c);
    c.validate().err()
}

/// Each setting is refused just outside its range and taken just inside.
#[test]
fn each_setting_is_refused_outside_its_range() {
    type Change = fn(&mut HatClassifierCfg);
    let refused: Vec<(&str, Change)> = vec![
        ("at least one feature", |c| c.n_features = 0),
        ("at least 2 classes", |c| c.n_classes = 1),
        ("hellinger", |c| {
            c.split_criterion = SplitCriterion::Hellinger;
            c.n_classes = 3;
        }),
        ("grace_period", |c| c.grace_period = 0.0),
        ("grace_period", |c| c.grace_period = -1.0),
        ("grace_period", |c| c.grace_period = f64::INFINITY),
        ("grace_period", |c| c.grace_period = f64::NAN),
        ("delta must", |c| c.delta = 0.0),
        ("delta must", |c| c.delta = 1.0),
        ("delta must", |c| c.delta = -0.5),
        ("delta must", |c| c.delta = f64::INFINITY),
        ("tau", |c| c.tau = -1e-9),
        ("tau", |c| c.tau = f64::INFINITY),
        ("nb_threshold", |c| c.nb_threshold = -1e-9),
        ("nb_threshold", |c| c.nb_threshold = f64::INFINITY),
        ("n_splits", |c| c.n_splits = 0),
        ("min_branch_fraction", |c| c.min_branch_fraction = -1e-9),
        ("min_branch_fraction", |c| c.min_branch_fraction = 0.5),
        ("min_branch_fraction", |c| c.min_branch_fraction = f64::NAN),
        ("max_share_to_split", |c| c.max_share_to_split = 0.0),
        ("max_share_to_split", |c| c.max_share_to_split = 1.0 + 1e-9),
        ("max_share_to_split", |c| {
            c.max_share_to_split = f64::INFINITY
        }),
        ("max_share_to_split", |c| c.max_share_to_split = -0.5),
        ("max_depth", |c| c.max_depth = Some(65_536)),
        ("adwin_delta", |c| c.adwin_delta = 0.0),
        ("adwin_delta", |c| c.adwin_delta = 1.0),
        ("adwin_delta", |c| c.adwin_delta = -0.5),
        ("adwin_delta", |c| c.adwin_delta = f64::INFINITY),
        ("switch_significance", |c| c.switch_significance = 0.0),
        ("switch_significance", |c| c.switch_significance = 1.0),
        ("switch_significance", |c| c.switch_significance = -0.5),
        ("switch_significance", |c| {
            c.switch_significance = f64::INFINITY
        }),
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
        |c| c.n_classes = 2,
        |c| c.split_criterion = SplitCriterion::Hellinger,
        |c| c.grace_period = 1e-9,
        |c| c.delta = 0.5,
        |c| c.tau = 0.0,
        |c| c.nb_threshold = 0.0,
        |c| c.n_splits = 1,
        |c| c.min_branch_fraction = 0.0,
        |c| c.min_branch_fraction = 0.49,
        |c| c.max_share_to_split = 1.0,
        |c| c.max_depth = Some(65_535),
        |c| c.max_depth = Some(0),
        |c| c.adwin_delta = 0.5,
        |c| c.switch_significance = 0.5,
        |c| c.drift_window_threshold = 1,
        |c| c.adwin_max_width = MIN_HAT_ADWIN_MAX_WIDTH,
        |c| c.stream = crate::MAX_CHILD_STREAM,
    ];
    for (i, change) in taken.iter().enumerate() {
        assert_eq!(refusal(change), None, "case {i}");
    }
}

/// A cap must hold one active leaf; the check is made only where the model
/// has features and classes, and a cap of 0 is its own refusal.
#[test]
fn a_cap_must_hold_one_active_leaf() {
    let need = cfg().min_state_bytes();
    let mut c = cfg();
    c.max_state_bytes = Some(need);
    assert_eq!(c.validate(), Ok(()));
    c.max_state_bytes = Some(need - 1);
    assert!(c.validate().unwrap_err().contains("one active leaf"));
    for change in [
        (|c: &mut HatClassifierCfg| c.n_features = 0) as fn(&mut HatClassifierCfg),
        |c| c.n_classes = 1,
    ] {
        let got = refusal(|c| {
            change(c);
            c.max_state_bytes = Some(100);
        })
        .unwrap();
        assert!(!got.contains("one active leaf"), "{got}");
    }
    let got = refusal(|c| c.max_state_bytes = Some(0)).unwrap();
    assert!(!got.contains("one active leaf"), "{got}");
}

/// The tree's structure is a 72-byte header, `48 + det` a branch and `51 +
/// 8C + det` a leaf, `det` one detector's reserve; a watched leaf adds `40 k C
/// + 8 C`.
#[test]
fn the_byte_accounts_are_their_formulas() {
    for (w, ext) in [(32u64, false), (2048, false), (64, true)] {
        let want = Adwin::state_bytes_with(w, 5, ext);
        assert!(want > 1);
        assert_eq!(hat_adwin_bytes(w, ext), want);
    }
    let det = hat_adwin_bytes(64, false);
    for (nc, l, b) in [(2u64, 1u64, 0u64), (3, 5, 4), (7, 10, 3)] {
        let want = 72 + b * (48 + det) + l * (51 + 8 * nc + det);
        assert_eq!(
            hat_clf_struct_bytes(nc as usize, l as usize, b as usize, 64),
            want
        );
    }
    assert_eq!(hat_clf_obs_reserve(3, 4), 40 * 3 * 4 + 8 * 4);
    let c = cfg();
    assert_eq!(c.cap(), DEFAULT_STATE_BYTES);
    assert_eq!(
        c.min_state_bytes(),
        hat_clf_struct_bytes(2, 1, 0, c.adwin_max_width) + hat_clf_obs_reserve(2, 2)
    );
    assert_eq!(c.effective_max_depth(), 65_535);
    assert_eq!(
        HatClassifierCfg {
            max_depth: Some(3),
            ..cfg()
        }
        .effective_max_depth(),
        3
    );
    // Each node's detector reads errors in [0, 1] at the settings' levels.
    let c = HatClassifierCfg {
        adwin_delta: 0.01,
        adwin_max_width: 64,
        ..cfg()
    };
    assert_eq!(
        c.adwin_cfg(),
        hat_adwin_cfg(0.01, 64, AdwinRange::Fixed(1.0))
    );
}

fn detector() -> Adwin {
    cfg().new_adwin()
}

/// A node's error is its errors' mean, held in `[0, 1]`, 0 before any; a
/// reset forgets them; a leaf votes at `1/e²`, `e` held at 0.01 or more, and
/// at 1 before any error.
#[test]
fn a_nodes_error_and_vote_are_their_definitions() {
    let mut b = HatClfBranch {
        feature: 0,
        threshold: 0.0,
        depth: 0,
        left: NodeRef::Leaf(0),
        right: NodeRef::Leaf(1),
        alternate: None,
        drift_detector: detector(),
        err_n: 0,
        err_sum: 0.0,
    };
    let mut l = HatClfLeaf::new(0, vec![0.0; 3], detector(), true);
    assert_eq!(
        (b.err_mean(), l.err_mean(), l.vote_weight()),
        (0.0, 0.0, 1.0)
    );
    for (n, sum, mean) in [(4, 1.0, 0.25), (2, 1.0, 0.5), (2, 3.0, 1.0)] {
        (b.err_n, b.err_sum, l.err_n, l.err_sum) = (n, sum, n, sum);
        assert_eq!((b.err_mean(), l.err_mean()), (mean, mean), "{n} {sum}");
    }
    for (n, sum, weight) in [(4, 1.0, 16.0), (4, 0.0, 1.0 / (1e-2 * 1e-2)), (1, 1.0, 1.0)] {
        (l.err_n, l.err_sum) = (n, sum);
        assert_eq!(l.vote_weight(), weight, "{n} {sum}");
    }
    (l.err_n, l.err_sum) = (5, 2.0);
    b.reset_error();
    l.reset_error();
    assert_eq!((b.err_n, b.err_sum, l.err_n, l.err_sum), (0, 0.0, 0, 0.0));
}

/// A leaf's total, majority, promise (the rows not of the majority) and the
/// Kish count of its observers' weights.
#[test]
fn a_leafs_counts_and_weights_are_their_definitions() {
    let mut l = HatClfLeaf::new(2, vec![1.0, 5.0, 2.0], detector(), true);
    assert_eq!((l.total(), l.max_count(), l.promise()), (8.0, 5.0, 3.0));
    l.counts = vec![4.0, 0.0, 1.0];
    assert_eq!((l.total(), l.max_count(), l.promise()), (5.0, 4.0, 1.0));
    assert_eq!(l.obs_w_w2(3), (0.0, 0.0));
    let obs = |n: f64| GaussianObs {
        n,
        mean: 0.0,
        s: 0.0,
        min: 0.0,
        max: 0.0,
    };
    // Two features by three classes: the first feature's counts.
    l.obs = Some(vec![
        obs(2.0),
        obs(3.0),
        obs(1.0),
        obs(9.0),
        obs(9.0),
        obs(9.0),
    ]);
    l.w2 = vec![4.0, 3.0, 2.0];
    assert_eq!(l.obs_w_w2(3), (6.0, 9.0));
    assert_eq!(l.obs_kish_n(3), 4.0);
    l.w2 = vec![4.0, 3.0];
    assert_eq!(l.obs_w_w2(3), (0.0, 0.0), "squares short of the classes");
    assert_eq!(l.w2_of(0, 7.0, false), 7.0);
    assert_eq!(l.w2_of(1, 7.0, true), 3.0);
    l.drop_obs();
    assert!(l.obs.is_none() && l.w2.is_empty());
}

/// A stream whose rule flips every 700 rows: a tree that splits, spawns,
/// swaps and prunes.
fn drifted(emit: bool) -> HatClassifier {
    let mut m = HatClassifier::new(HatClassifierCfg {
        n_features: 4,
        grace_period: 30.0,
        delta: 0.01,
        drift_window_threshold: 120,
        adwin_delta: 0.01,
        seed: 11,
        max_state_bytes: Some(64 * 1024),
        emit_n_replaced: emit,
        ..Default::default()
    })
    .unwrap();
    let mut s = 0xfeed_face_cafe_babe_u64;
    let mut next_u = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((s >> 11) as f64) / ((1u64 << 53) as f64)
    };
    for cycle in 0..6usize {
        let flip = !cycle.is_multiple_of(2);
        for _ in 0..700 {
            let x: Vec<f64> = (0..4).map(|_| next_u() * 2.0 - 1.0).collect();
            let y = usize::from((x[0] > 0.0) ^ flip) as f64;
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
    }
    m
}

/// The counts a tree reports are its nodes' and its history's.
#[test]
fn a_tree_reports_its_nodes_and_history() {
    let m = drifted(true);
    assert_eq!(m.n_features(), 4);
    assert_eq!(m.n_targets(), 1);
    assert_eq!(m.n_outputs(), 3);
    assert_eq!(m.n_eff(), m.w_sum);
    assert!(m.n_eff() > 4000.0);
    assert_eq!(
        (m.n_leaves(), m.n_branches()),
        (m.leaves.len(), m.branches.len())
    );
    assert!(m.n_leaves() > 1 && m.n_branches() > 1, "{}", m.n_leaves());
    let active = m.leaves.iter().filter(|l| l.active).count();
    assert_eq!(m.n_active_leaves(), active);
    assert!(active > 1);
    let alt = m.branches.iter().filter(|b| b.alternate.is_some()).count();
    assert_eq!(m.n_live_alternate_trees(), alt);
    assert_eq!(m.n_alternate_trees(), m.n_alternate_trees);
    assert!(m.n_alternate_trees() > 1, "{}", m.n_alternate_trees());
    assert_eq!(m.n_switch_alternate_trees(), m.n_switch_alternate_trees);
    assert!(
        m.n_switch_alternate_trees() > 1,
        "{}",
        m.n_switch_alternate_trees()
    );
    assert_eq!(m.n_pruned_alternate_trees(), m.n_pruned_alternate_trees);
    assert_eq!(
        m.counts_extra(),
        Some(Extra::Counts {
            counts: vec![m.n_switch_alternate_trees as f64]
        })
    );
    assert_eq!(drifted(false).counts_extra(), None);
    let held = m.leaves.iter().filter(|l| l.obs.is_some()).count() as u64;
    assert_eq!(
        m.state_bytes(),
        hat_clf_struct_bytes(2, m.n_leaves(), m.n_branches(), m.cfg.adwin_max_width)
            + held * hat_clf_obs_reserve(4, 2)
    );
    assert_eq!(m.cfg(), &m.cfg);
    assert_eq!(m.cfg().n_features, 4);
}

/// The members of a wrapper differ only in the stream they draw from.
#[test]
fn settings_alike_but_for_the_stream() {
    let a = HatClassifier::new(cfg()).unwrap();
    let b = HatClassifier::new(HatClassifierCfg { stream: 7, ..cfg() }).unwrap();
    assert!(a.same_settings_but_stream(&b));
    let c = HatClassifier::new(HatClassifierCfg { seed: 1, ..cfg() }).unwrap();
    assert!(!a.same_settings_but_stream(&c));
}

/// A new cap is taken down to the least the structure needs and no further,
/// and refused without a change below it.
#[test]
fn a_cap_is_taken_down_to_the_structures_least() {
    let m = drifted(false);
    let least = m.min_cap_now();
    assert!(least > 0 && least <= m.state_bytes(), "{least}");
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

/// A restored tree is refused where any one part of it is not as a tree
/// writes it.
#[test]
fn a_damaged_tree_is_refused() {
    let good = drifted(false);
    assert!(good.sound());
    assert!(good.clone().validate_restored().is_ok());
    let branch = (0..good.branches.len())
        .find(|&i| good.branches[i].alternate.is_some())
        .unwrap_or(0);
    let active = (0..good.leaves.len())
        .find(|&i| good.leaves[i].obs.is_some())
        .unwrap();
    type Damage = fn(&mut HatClassifier, usize, usize);
    let damage: Vec<(&str, Damage)> = vec![
        ("settings", |m, _, _| m.cfg.n_splits = 0),
        ("weight", |m, _, _| m.w_sum = f64::NAN),
        ("negative weight", |m, _, _| m.w_sum = -1.0),
        ("labeled weight", |m, _, _| m.labeled_weight = f64::INFINITY),
        ("negative labeled weight", |m, _, _| m.labeled_weight = -1.0),
        ("no leaves", |m, _, _| m.leaves.clear()),
        ("feature", |m, b, _| m.branches[b].feature = 4),
        ("threshold", |m, b, _| m.branches[b].threshold = f64::NAN),
        ("branch depth", |m, b, _| m.branches[b].depth += 1),
        ("branch detector", |m, b, _| {
            m.branches[b].drift_detector =
                Adwin::new(hat_adwin_cfg(0.5, 64, AdwinRange::Fixed(1.0)));
        }),
        ("branch errors", |m, b, _| m.branches[b].err_sum = -1.0),
        ("branch errors over its rows", |m, b, _| {
            m.branches[b].err_sum = m.branches[b].err_n as f64 + 1.0;
        }),
        ("leaf depth", |m, _, l| m.leaves[l].depth += 1),
        ("a link past the leaves", |m, b, _| {
            m.branches[b].left = NodeRef::Leaf(10_000);
        }),
        ("a link past the branches", |m, b, _| {
            m.branches[b].left = NodeRef::Branch(10_000);
        }),
        ("a leaf reached twice", |m, b, _| {
            m.branches[b].left = m.branches[b].right;
        }),
        ("a node no link reaches", |m, _, l| {
            let copy = m.leaves[l].clone();
            m.leaves.push(copy);
        }),
        ("counts", |m, _, l| m.leaves[l].counts.push(0.0)),
        ("a negative count", |m, _, l| m.leaves[l].counts[0] = -1.0),
        ("last split", |m, _, l| {
            m.leaves[l].last_split_attempt = -1.0
        }),
        ("last split's squares", |m, _, l| {
            m.leaves[l].last_split_attempt_w2 = f64::NAN;
        }),
        ("majority right", |m, _, l| m.leaves[l].mc_correct = -1.0),
        ("naive Bayes right", |m, _, l| {
            m.leaves[l].nb_correct = f64::NAN
        }),
        ("active and capped", |m, _, l| m.leaves[l].capped = true),
        ("leaf errors", |m, _, l| m.leaves[l].err_sum = -1.0),
        ("leaf errors over its rows", |m, _, l| {
            m.leaves[l].err_sum = m.leaves[l].err_n as f64 + 1.0;
        }),
        ("leaf detector", |m, _, l| {
            m.leaves[l].drift_detector = other_detector();
        }),
        ("an inactive leaf observing", |m, _, l| {
            m.leaves[l].active = false
        }),
        ("observers short", |m, _, l| {
            m.leaves[l].obs.as_mut().unwrap().pop();
        }),
        ("squares short", |m, _, l| {
            m.leaves[l].w2.pop();
        }),
        ("a weight without squares", |m, _, l| {
            let nc = m.cfg.n_classes;
            let c = (0..nc)
                .find(|&c| m.leaves[l].obs.as_ref().unwrap()[c].n > 0.0)
                .unwrap();
            m.leaves[l].w2[c] = 0.0;
        }),
        ("squares without a weight", |m, _, l| {
            let o = &mut m.leaves[l].obs.as_mut().unwrap()[0];
            (o.n, o.mean, o.s, o.min, o.max) = (0.0, 0.0, 0.0, 0.0, 0.0);
            m.leaves[l].w2[0] = 1.0;
        }),
        ("squares without observers", |m, _, l| {
            m.leaves[l].obs = None
        }),
        ("past the cap", |m, _, _| {
            m.cfg.max_state_bytes = Some(m.cfg.min_state_bytes());
        }),
    ];
    for (what, f) in damage {
        let mut m = good.clone();
        f(&mut m, branch, active);
        assert!(!m.sound(), "{what}");
    }
}

/// A detector at other settings than the tree's.
fn other_detector() -> Adwin {
    Adwin::new(hat_adwin_cfg(0.5, 64, AdwinRange::Fixed(1.0)))
}
