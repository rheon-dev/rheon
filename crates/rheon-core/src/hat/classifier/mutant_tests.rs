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

/// A root leaf that has seen `rows`, never yet attempting a split.
fn fed(c: HatClassifierCfg, rows: &[(Vec<f64>, usize)]) -> HatClassifier {
    let mut m = HatClassifier::new(HatClassifierCfg {
        grace_period: 1e18,
        bootstrap_sampling: false,
        leaf_prediction: LeafPrediction::MajorityClass,
        ..c
    })
    .unwrap();
    for (x, y) in rows {
        m.step(x, &[Some(*y as f64)], 1.0, 1.0);
    }
    assert!(m.branches.is_empty());
    m
}

/// `n` rows of two classes apart on feature 0 (class 0 in `[0, 1]`, class 1
/// in `[9, 10]`), feature 1 given by `second`.
fn apart(n: usize, second: impl Fn(usize, f64) -> f64) -> Vec<(Vec<f64>, usize)> {
    (0..n)
        .map(|i| {
            let y = i % 2;
            let x0 = 9.0 * y as f64 + (i / 2 % 2) as f64;
            (vec![x0, second(i, x0)], y)
        })
        .collect()
}

fn split(mut m: HatClassifier) -> HatClassifier {
    m.try_split(0, ParentLink::Root);
    m
}

/// The Hoeffding bound `√(R² ln(1/δ) / 2n)`.
fn hoeffding(range: f64, delta: f64, n: f64) -> f64 {
    (range * range * (1.0 / delta).ln() / (2.0 * n)).sqrt()
}

/// Two features that split alike are tied, and split only once the bound is
/// below `tau`; the bound's range is `log2` of the classes seen, 1 for Gini.
#[test]
fn a_tie_splits_once_the_bound_is_under_tau() {
    for (criterion, range) in [
        (SplitCriterion::InfoGain, 1.0),
        (SplitCriterion::Hellinger, 1.0),
        (SplitCriterion::Gini, 1.0),
    ] {
        for preprune in [true, false] {
            let eps = hoeffding(range, 0.01, 100.0);
            for (tau, splits) in [(eps * 1.001, true), (eps * 0.999, false)] {
                let c = HatClassifierCfg {
                    delta: 0.01,
                    tau,
                    split_criterion: criterion,
                    merit_preprune: preprune,
                    ..cfg()
                };
                let m = split(fed(c, &apart(100, |_, x| x)));
                assert_eq!(
                    !m.branches.is_empty(),
                    splits,
                    "{criterion:?} {preprune} {tau}"
                );
            }
        }
    }
    // Three classes seen: the range is log2 3.
    let rows: Vec<(Vec<f64>, usize)> = (0..99)
        .map(|i| {
            let x = 5.0 * (i % 3) as f64 + (i / 3 % 2) as f64;
            (vec![x, x], i % 3)
        })
        .collect();
    let eps = hoeffding(3f64.log2(), 0.01, 99.0);
    for (tau, splits) in [(eps * 1.001, true), (eps * 0.999, false)] {
        let c = HatClassifierCfg {
            delta: 0.01,
            tau,
            n_classes: 3,
            ..cfg()
        };
        assert_eq!(!split(fed(c, &rows)).branches.is_empty(), splits, "{tau}");
    }
}

/// With one feature that can split, its gain must clear the bound under
/// pre-pruning; without it, it is taken. Two features a gain apart split on
/// the better once the gain is past the bound.
#[test]
fn a_gain_must_clear_the_bound() {
    // Gain 1 bit on feature 0; feature 1 never varies.
    for (delta, preprune, splits) in [
        (0.01, true, true),
        (1e-90, true, false),
        (1e-90, false, true),
    ] {
        let c = HatClassifierCfg {
            delta,
            tau: 0.0,
            merit_preprune: preprune,
            ..cfg()
        };
        let m = split(fed(c, &apart(100, |_, _| 3.0)));
        assert_eq!(!m.branches.is_empty(), splits, "{delta} {preprune}");
    }
    // Feature 1 is noise of small gain: the gap is just under 1.
    let noise = |i: usize, _: f64| ((i * 7919) % 101) as f64;
    for (bound, splits) in [(0.9, true), (1.0, false)] {
        let delta = (-bound * bound * 200.0f64).exp();
        let c = HatClassifierCfg {
            delta,
            tau: 0.0,
            ..cfg()
        };
        let m = split(fed(c, &apart(100, noise)));
        assert_eq!(!m.branches.is_empty(), splits, "{bound}");
    }
}

/// A split puts the branch at the first of the `n_splits` equal steps that
/// parts the classes, and each child keeps its side's counts a level down.
#[test]
fn a_split_takes_the_first_best_threshold() {
    let c = HatClassifierCfg {
        delta: 0.01,
        ..cfg()
    };
    let m = split(fed(c, &apart(100, |_, _| 3.0)));
    let b = &m.branches[0];
    // Steps of 10/11 from 0: the first past class 0's largest value, 1.
    assert_eq!((b.feature, b.depth), (0, 0));
    assert_eq!(b.threshold, 10.0 / 11.0 * 2.0);
    let (NodeRef::Leaf(l), NodeRef::Leaf(r)) = (b.left, b.right) else {
        panic!("leaves")
    };
    let (l, r) = (&m.leaves[l as usize], &m.leaves[r as usize]);
    assert_eq!(
        (l.counts.clone(), r.counts.clone()),
        (vec![50.0, 0.0], vec![0.0, 50.0])
    );
    assert_eq!((l.depth, r.depth), (1, 1));
    assert_eq!(m.root, NodeRef::Branch(0));
    // Each side holds at least `min_branch_fraction`, strictly.
    let c = HatClassifierCfg {
        delta: 0.01,
        min_branch_fraction: 0.49,
        ..cfg()
    };
    assert_eq!(
        split(fed(c.clone(), &apart(100, |_, _| 3.0)))
            .branches
            .len(),
        1
    );
    let lopsided: Vec<(Vec<f64>, usize)> = apart(100, |_, _| 3.0)
        .into_iter()
        .enumerate()
        .filter(|(i, _)| i % 2 == 0 || *i < 80)
        .map(|(_, r)| r)
        .collect();
    assert!(split(fed(c, &lopsided)).branches.is_empty());
}

/// No split: one class seen, a share past `max_share_to_split`, the depth
/// cap reached, or no room for two more nodes.
#[test]
fn a_leaf_that_may_not_split_does_not() {
    let base = || HatClassifierCfg {
        delta: 0.01,
        ..cfg()
    };
    let rows = apart(100, |_, _| 3.0);
    assert_eq!(split(fed(base(), &rows)).branches.len(), 1);
    let one_class: Vec<(Vec<f64>, usize)> = rows.iter().map(|(x, _)| (x.clone(), 0)).collect();
    assert!(split(fed(base(), &one_class)).branches.is_empty());
    // The majority's share is exactly a half: not past 0.5.
    let at = HatClassifierCfg {
        max_share_to_split: 0.5,
        ..base()
    };
    assert_eq!(split(fed(at, &rows)).branches.len(), 1);
    let past = HatClassifierCfg {
        max_share_to_split: 0.49,
        ..base()
    };
    assert!(split(fed(past, &rows)).branches.is_empty());
    let flat = HatClassifierCfg {
        max_depth: Some(0),
        ..base()
    };
    assert!(split(fed(flat, &rows)).branches.is_empty());
    // Room for one branch and two leaves, exactly, then a byte short.
    let c = base();
    let need = hat_clf_struct_bytes(2, 2, 1, c.adwin_max_width);
    for (cap, splits) in [(need, true), (need - 1, false)] {
        let mut m = fed(base(), &rows);
        m.cfg.max_state_bytes = Some(cap);
        assert_eq!(!split(m).branches.is_empty(), splits, "{cap}");
    }
}

/// A branch over two leaves with an alternate leaf, each with chosen error
/// counts, stepped one row the main leaf gets right.
fn contest(cur: (u64, f64), alt: (u64, f64), threshold: u64) -> HatClassifier {
    let c = HatClassifierCfg {
        drift_window_threshold: threshold,
        bootstrap_sampling: false,
        switch_significance: 0.05,
        grace_period: 1e18,
        ..cfg()
    };
    let mut m = HatClassifier::new(c).unwrap();
    let leaf =
        |m: &HatClassifier, counts: Vec<f64>| HatClfLeaf::new(1, counts, m.cfg.new_adwin(), true);
    m.leaves = vec![
        leaf(&m, vec![5.0, 0.0]),
        leaf(&m, vec![5.0, 0.0]),
        leaf(&m, vec![5.0, 0.0]),
    ];
    m.leaves[2].depth = 0;
    (m.leaves[2].err_n, m.leaves[2].err_sum) = alt;
    m.branches = vec![HatClfBranch {
        feature: 0,
        threshold: 0.0,
        depth: 0,
        left: NodeRef::Leaf(0),
        right: NodeRef::Leaf(1),
        alternate: Some(NodeRef::Leaf(2)),
        drift_detector: m.cfg.new_adwin(),
        err_n: cur.0,
        err_sum: cur.1,
    }];
    m.root = NodeRef::Branch(0);
    let mut compact = false;
    let root = m.root;
    m.learn_node(root, ParentLink::Root, &[-1.0, 0.0], 0, 1.0, &mut compact);
    m
}

/// The alternate takes the branch's place where the branch's error is past
/// its by more than `√(2 p (1−p) ln(2/α) (1/n + 1/n′))` at the pooled `p`,
/// is dropped where its own is past by that much, and otherwise stays; both
/// only once each has seen more than `drift_window_threshold` rows.
#[test]
fn the_alternate_swaps_or_is_pruned_past_the_bound() {
    let (n_alt, n_cur) = (400.0f64, 401.0f64);
    let bound = |e_cur: f64, e_alt: f64| {
        let p = (e_cur * n_cur + e_alt * n_alt) / (n_cur + n_alt);
        (2.0 * p * (1.0 - p) * (2.0f64 / 0.05).ln() * (1.0 / n_alt + 1.0 / n_cur)).sqrt()
    };
    // The row adds one right answer to the branch's 400.
    let e_alt = 0.2;
    let mut swaps = 0;
    let mut stays = 0;
    for extra in 0..160u64 {
        let cur_sum = 80.0 + extra as f64;
        let e_cur = cur_sum / n_cur;
        let m = contest((400, cur_sum), (400, e_alt * 400.0), 300);
        let gap = e_cur - e_alt;
        if gap > bound(e_cur, e_alt) * 1.000001 {
            assert_eq!(m.n_switch_alternate_trees(), 1, "{extra}");
            assert_eq!(m.root, NodeRef::Leaf(2), "{extra}");
            swaps += 1;
        } else if gap < bound(e_cur, e_alt) * 0.999999 {
            assert_eq!(m.n_switch_alternate_trees(), 0, "{extra}");
            assert_eq!(
                m.branches[0].alternate.is_some(),
                -gap < bound(e_cur, e_alt),
                "{extra}"
            );
            stays += 1;
        }
    }
    assert!(swaps > 10 && stays > 10, "{swaps} {stays}");
    let (mut prunes, mut kept) = (0, 0);
    for extra in 0..160u64 {
        let alt_sum = 80.0 + extra as f64;
        let e_alt = alt_sum / n_alt;
        let cur_sum = 80.0;
        let e_cur = cur_sum / n_cur;
        let m = contest((400, cur_sum), (400, alt_sum), 300);
        let gap = e_alt - e_cur;
        if gap > bound(e_cur, e_alt) * 1.000001 {
            assert_eq!(m.n_pruned_alternate_trees(), 1, "{extra}");
            assert!(m.branches[0].alternate.is_none(), "{extra}");
            prunes += 1;
        } else if gap < bound(e_cur, e_alt) * 0.999999 {
            assert_eq!(m.n_pruned_alternate_trees(), 0, "{extra}");
            kept += 1;
        }
    }
    assert!(prunes > 10 && kept > 10, "{prunes} {kept}");
    // Both sides must be past the threshold, strictly.
    for (cur_n, alt_n, tested) in [(300, 301, true), (300, 300, false), (299, 400, false)] {
        let m = contest((cur_n, cur_n as f64), (alt_n, 0.0), 300);
        assert_eq!(m.n_switch_alternate_trees() == 1, tested, "{cur_n} {alt_n}");
    }
}

/// A pruned alternate and a live one are each counted.
#[test]
fn pruned_and_live_alternates_are_counted() {
    let pruned = contest((400, 80.0), (400, 360.0), 300);
    assert_eq!(
        (
            pruned.n_pruned_alternate_trees(),
            pruned.n_live_alternate_trees()
        ),
        (1, 0)
    );
    let live = contest((400, 80.0), (400, 80.0), 300);
    assert_eq!(
        (
            live.n_pruned_alternate_trees(),
            live.n_live_alternate_trees()
        ),
        (0, 1)
    );
}

/// A tree as deep as its cap is sound; a level deeper is not.
#[test]
fn a_tree_is_sound_down_to_its_depth_cap() {
    let good = drifted(false);
    let depth = good.leaves.iter().map(|l| l.depth as usize).max().unwrap();
    assert!(depth > 1);
    let mut m = good.clone();
    m.cfg.max_depth = Some(depth);
    assert!(m.sound());
    m.cfg.max_depth = Some(depth - 1);
    assert!(!m.sound());
}

/// Each sum that must be finite and at least 0 is refused below 0 and at
/// infinity alike.
#[test]
fn a_leafs_sums_must_be_finite_and_at_least_0() {
    let good = drifted(false);
    let l = (0..good.leaves.len())
        .find(|&i| good.leaves[i].obs.is_some())
        .unwrap();
    type Set = fn(&mut HatClfLeaf, f64);
    let sums: [(&str, Set); 4] = [
        ("last split", |lf, v| lf.last_split_attempt = v),
        ("last split's squares", |lf, v| lf.last_split_attempt_w2 = v),
        ("majority right", |lf, v| lf.mc_correct = v),
        ("naive Bayes right", |lf, v| lf.nb_correct = v),
    ];
    for (what, set) in sums {
        for v in [-1.0, f64::INFINITY] {
            let mut m = good.clone();
            set(&mut m.leaves[l], v);
            assert!(!m.sound(), "{what} {v}");
        }
    }
}

/// Weighted rows of three classes on two features, the third class unseen.
fn weighted_rows() -> Vec<([f64; 2], usize, f64)> {
    let mut s = 0x1234_u64;
    let mut u = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..60)
        .map(|i| {
            let c = i % 2;
            let x = [c as f64 * 2.0 + u(), u() - c as f64];
            (x, c, 0.5 + u())
        })
        .collect()
}

/// The naive Bayes score of class `c` at `x` from its rows: its share of the
/// weight times, per feature that `use_f` keeps, a normal density at its
/// weighted mean and its variance `Σw(x−μ)² / (W − Σw²/W)`, or over `W − 1`
/// where the leaf reads weights as counts (no pre-pruning).
fn nb_by_definition(
    rows: &[([f64; 2], usize, f64)],
    x: [f64; 2],
    c: usize,
    use_f: [bool; 2],
    preprune: bool,
) -> f64 {
    let total: f64 = rows.iter().map(|r| r.2).sum();
    let mine: Vec<_> = rows.iter().filter(|r| r.1 == c).collect();
    let w: f64 = mine.iter().map(|r| r.2).sum();
    let w2: f64 = mine.iter().map(|r| r.2 * r.2).sum();
    let mut v = (w / total).ln();
    for f in 0..2 {
        if !use_f[f] {
            continue;
        }
        let mu = mine.iter().map(|r| r.2 * r.0[f]).sum::<f64>() / w;
        let var = mine
            .iter()
            .map(|r| r.2 * (r.0[f] - mu).powi(2))
            .sum::<f64>()
            / if preprune { w - w2 / w } else { w - 1.0 };
        v += -0.5 * (x[f] - mu).powi(2) / var - 0.5 * (2.0 * std::f64::consts::PI * var).ln();
    }
    v
}

fn softmax(a: f64, b: f64) -> (f64, f64) {
    let mx = a.max(b);
    let (ea, eb) = ((a - mx).exp(), (b - mx).exp());
    (ea / (ea + eb), eb / (ea + eb))
}

fn nb_tree(mode: LeafPrediction, preprune: bool) -> (HatClassifier, Vec<([f64; 2], usize, f64)>) {
    let rows = weighted_rows();
    let mut m = HatClassifier::new(HatClassifierCfg {
        n_classes: 3,
        leaf_prediction: mode,
        grace_period: 1e18,
        bootstrap_sampling: false,
        merit_preprune: preprune,
        ..cfg()
    })
    .unwrap();
    for (x, c, w) in &rows {
        m.step(x, &[Some(*c as f64)], 1.0, *w);
    }
    (m, rows)
}

/// A naive Bayes leaf reads each seen class's share and densities; a class
/// never seen takes no probability.
#[test]
fn a_naive_bayes_leaf_reads_its_classes_densities() {
    for preprune in [true, false] {
        let (m, rows) = nb_tree(LeafPrediction::NaiveBayes, preprune);
        for x in [[0.5, 0.0], [1.5, -0.5], [2.4, -0.9], [-1.0, 0.7]] {
            let a = nb_by_definition(&rows, x, 0, [true, true], preprune);
            let b = nb_by_definition(&rows, x, 1, [true, true], preprune);
            let (pa, pb) = softmax(a, b);
            let out = m.predict(&x, 1.0);
            assert!((out.pred[1] - pa).abs() < 1e-9, "{preprune} {x:?} {out:?}");
            assert!((out.pred[2] - pb).abs() < 1e-9, "{preprune} {x:?}");
            assert_eq!(out.pred[3], 0.0);
            assert_eq!(out.pred[0], f64::from(u8::from(b > a)));
            assert_eq!(m.nb_class(&m.leaves[0], &x), Some(usize::from(b > a)));
        }
    }
}

/// Where every class's density on a feature is 0 -- a spread of 1e-130 read
/// 1e100 away -- the pre-pruned read takes the other features alone.
#[test]
fn a_feature_no_class_can_reach_is_left_out_of_every_class() {
    let rows: Vec<([f64; 2], usize, f64)> = weighted_rows()
        .into_iter()
        .map(|(x, c, w)| ([x[0] * 1e-130, x[1]], c, w))
        .collect();
    let mut m = HatClassifier::new(HatClassifierCfg {
        n_classes: 3,
        leaf_prediction: LeafPrediction::NaiveBayes,
        grace_period: 1e18,
        bootstrap_sampling: false,
        ..cfg()
    })
    .unwrap();
    for (x, c, w) in &rows {
        m.step(x, &[Some(*c as f64)], 1.0, *w);
    }
    let x = [1e100, -0.4];
    let a = nb_by_definition(&rows, x, 0, [false, true], true);
    let b = nb_by_definition(&rows, x, 1, [false, true], true);
    let (pa, _) = softmax(a, b);
    let out = m.predict(&x, 1.0);
    assert!((out.pred[1] - pa).abs() < 1e-9, "{out:?}");
    assert_eq!(out.pred[0], f64::from(u8::from(b > a)));
    assert_eq!(m.nb_class(&m.leaves[0], &x), Some(usize::from(b > a)));
}

/// Adaptive leaves use naive Bayes where it has been right at least as
/// often as the majority, and counts otherwise.
#[test]
fn an_adaptive_leaf_uses_the_one_right_more_often() {
    let (mut m, rows) = nb_tree(LeafPrediction::NaiveBayesAdaptive, true);
    let x = [2.4, -0.9];
    let counts = |c: usize| rows.iter().filter(|r| r.1 == c).map(|r| r.2).sum::<f64>();
    let total = counts(0) + counts(1);
    for (nb, mc, uses) in [(3.0, 3.0, true), (4.0, 3.0, true), (2.0, 3.0, false)] {
        (m.leaves[0].nb_correct, m.leaves[0].mc_correct) = (nb, mc);
        let out = m.predict(&x, 1.0);
        if uses {
            let a = nb_by_definition(&rows, x, 0, [true, true], true);
            let b = nb_by_definition(&rows, x, 1, [true, true], true);
            assert!((out.pred[1] - softmax(a, b).0).abs() < 1e-9, "{nb} {mc}");
        } else {
            assert!((out.pred[1] - counts(0) / total).abs() < 1e-12, "{nb} {mc}");
        }
    }
}

/// A read averages every leaf the row reaches, the alternates' too, by
/// `1/e²`; a row at the threshold goes left.
#[test]
fn a_read_averages_the_leaves_it_reaches() {
    let mut m = contest((10, 1.0), (10, 2.0), 300);
    m.cfg.leaf_prediction = LeafPrediction::MajorityClass;
    (m.leaves[0].counts, m.leaves[1].counts) = (vec![9.0, 1.0], vec![2.0, 8.0]);
    m.leaves[2].counts = vec![5.0, 5.0];
    (m.leaves[0].err_n, m.leaves[0].err_sum) = (10, 5.0);
    (m.leaves[1].err_n, m.leaves[1].err_sum) = (10, 2.0);
    (m.leaves[2].err_n, m.leaves[2].err_sum) = (10, 1.0);
    m.labeled_weight = 30.0;
    // Left (x at the threshold 0) with the alternate: weights 4 and 100.
    let out = m.predict(&[0.0, 0.0], 1.0);
    let want = (4.0 * 0.9 + 100.0 * 0.5) / 104.0;
    assert!((out.pred[1] - want).abs() < 1e-12, "{}", out.pred[1]);
    // Right: weights 25 and 100.
    let out = m.predict(&[0.5, 0.0], 1.0);
    let want = (25.0 * 0.2 + 100.0 * 0.5) / 125.0;
    assert!((out.pred[1] - want).abs() < 1e-12, "{}", out.pred[1]);
}

/// A class's score is its share's logarithm plus the densities, in the plain
/// read and in the read that leaves out what no class reaches.
#[test]
fn a_class_scores_its_log_share_and_densities() {
    let (m, rows) = nb_tree(LeafPrediction::NaiveBayes, true);
    let (leaf, x) = (&m.leaves[0], [1.5, -0.5]);
    for c in 0..2 {
        let want = nb_by_definition(&rows, x, c, [true, true], true);
        let got = m.nb_log_score(leaf, &x, c, leaf.total());
        assert!((got - want).abs() < 1e-9, "{c}: {got} {want}");
        let got = m.nb_log_score_finite_terms(leaf, &x, c, leaf.total());
        assert!((got - want).abs() < 1e-9, "{c}: {got} {want}");
    }
}

/// Two classes that score alike go to the first.
#[test]
fn classes_that_score_alike_go_to_the_first() {
    let mut m = HatClassifier::new(HatClassifierCfg {
        leaf_prediction: LeafPrediction::NaiveBayes,
        ..cfg()
    })
    .unwrap();
    m.leaves[0].counts = vec![3.0, 3.0];
    m.leaves[0].obs = Some(vec![GaussianObs::default(); 4]);
    m.leaves[0].w2 = vec![3.0, 3.0];
    assert_eq!(m.nb_class(&m.leaves[0], &[0.0, 0.0]), Some(0));
}

/// A two-class leaf of chosen observers: feature 0 with a spread of 1e-130
/// (no class reaches 1e100), feature 1 about `means`.
fn unreachable_leaf(preprune: bool, counts: [f64; 2], means: [f64; 2]) -> HatClassifier {
    let mut m = HatClassifier::new(HatClassifierCfg {
        leaf_prediction: LeafPrediction::NaiveBayes,
        merit_preprune: preprune,
        ..cfg()
    })
    .unwrap();
    let obs = |mean: f64, s: f64| GaussianObs {
        n: 3.0,
        mean,
        s,
        min: mean,
        max: mean,
    };
    m.leaves[0].counts = counts.to_vec();
    m.leaves[0].obs = Some(vec![
        obs(0.0, 1e-260),
        obs(0.0, 1e-260),
        obs(means[0], 3.0),
        obs(means[1], 3.0),
    ]);
    m.leaves[0].w2 = vec![3.0, 3.0];
    m
}

/// The class `leaf_proba_into` names and its probabilities.
fn read_leaf(m: &HatClassifier, x: &[f64]) -> (Option<usize>, Vec<f64>) {
    let mut probs = vec![0.0; 2];
    let best = m.leaf_proba_into(&m.leaves[0], x, &mut probs);
    (best, probs)
}

/// Read without the feature no class reaches, classes that tie go to the
/// first; without pre-pruning that feature is not left out, so naive Bayes
/// names none and the read is the counts'.
#[test]
fn without_pre_pruning_an_unreached_feature_leaves_the_counts() {
    let x = [1e100, 0.5];
    let tied = unreachable_leaf(true, [3.0, 3.0], [0.0, 0.0]);
    assert_eq!(read_leaf(&tied, &x), (Some(0), vec![0.5, 0.5]));
    assert_eq!(tied.nb_class(&tied.leaves[0], &x), Some(0));
    // Within reach, a tie goes to the first too.
    assert_eq!(read_leaf(&tied, &[0.0, 0.5]), (Some(0), vec![0.5, 0.5]));
    let plain = unreachable_leaf(false, [2.0, 4.0], [0.5, 2.0]);
    let (best, probs) = read_leaf(&plain, &x);
    assert_eq!(best, Some(1));
    assert_eq!(probs, vec![2.0 / 6.0, 4.0 / 6.0]);
    assert_eq!(plain.nb_class(&plain.leaves[0], &x), None);
}

/// Before `min_weight` of labelled weight a read is withheld: warming up
/// before any row, not identified once rows have come.
#[test]
fn a_read_waits_for_min_weight_of_labelled_rows() {
    let fresh = HatClassifier::new(cfg()).unwrap();
    let out = fresh.predict(&[0.0, 0.0], 1.0);
    assert_eq!(out.pred.len(), 3);
    assert!(out.pred.iter().all(|v| v.is_nan()));
    assert_eq!(out.withheld, Reason::WarmRows);
    // A row without a label counts toward the weight, not the labels.
    let mut m = fresh.clone();
    m.step(&[0.0, 0.0], &[None], 1.0, 1.0);
    let out = m.predict(&[0.0, 0.0], 1.0);
    assert_eq!(out.withheld, Reason::NotIdentified);
    let mut m = HatClassifier::new(HatClassifierCfg {
        min_weight: 3.0,
        ..cfg()
    })
    .unwrap();
    for (t, want) in [false, false, false, true, true].into_iter().enumerate() {
        let out = m.predict(&[0.0, 0.0], 1.0);
        assert_eq!(out.pred[1].is_finite(), want, "{t}");
        m.step(&[0.0, 0.0], &[Some(1.0)], 1.0, 1.0);
    }
    // Labelled weight but no leaf with a count reads nothing.
    let mut empty = HatClassifier::new(cfg()).unwrap();
    empty.labeled_weight = 2.0;
    let out = empty.predict(&[0.0, 0.0], 1.0);
    assert_eq!(out.pred.len(), 3);
    assert!(out.pred.iter().all(|v| v.is_nan()));
    assert_eq!(out.withheld, Reason::NotIdentified);
}

/// Equal votes, and equal counts, name the first class.
#[test]
fn equal_votes_name_the_first_class() {
    let mut m = HatClassifier::new(HatClassifierCfg {
        leaf_prediction: LeafPrediction::MajorityClass,
        ..cfg()
    })
    .unwrap();
    m.leaves[0].counts = vec![2.0, 2.0];
    m.labeled_weight = 4.0;
    let mut probs = vec![0.0; 2];
    assert_eq!(
        m.leaf_proba_into(&m.leaves[0], &[0.0, 0.0], &mut probs),
        Some(0)
    );
    assert_eq!(m.predict(&[0.0, 0.0], 1.0).pred, vec![0.0, 0.5, 0.5]);
}

/// A row the model refuses reads nothing but its weights and counts.
#[test]
fn a_refused_row_reads_nothing() {
    let mut m = HatClassifier::new(HatClassifierCfg {
        emit_n_replaced: true,
        ..cfg()
    })
    .unwrap();
    m.step(&[0.0, 0.0], &[Some(1.0)], 1.0, 2.0);
    m.step(&[0.0, 0.0], &[None], 1.0, 1.0);
    let mut out = Step::default();
    m.predict_into(&[0.0], 1.0, &mut out);
    assert_eq!(out.pred.len(), 3);
    assert!(out.pred.iter().all(|v| v.is_nan()));
    assert_eq!(out.n_eff, 3.0);
    assert_eq!(out.extra, m.counts_extra());
    assert_eq!(out.target_n_eff, vec![2.0]);
}

/// A label is a class's index; anything else is no label.
#[test]
fn a_label_is_a_classs_index() {
    let m = HatClassifier::new(HatClassifierCfg {
        n_classes: 3,
        ..cfg()
    })
    .unwrap();
    for (y, want) in [
        (0.0, Some(0)),
        (-0.0, Some(0)),
        (2.0, Some(2)),
        (3.0, None),
        (0.5, None),
        (-1.0, None),
        (f64::NAN, None),
        (f64::INFINITY, None),
    ] {
        assert_eq!(m.parse_label(&[Some(y)]), want, "{y}");
    }
    assert_eq!(m.parse_label(&[None]), None);
    assert_eq!(m.parse_label(&[]), None);
}

/// An alternate is spawned only where one more leaf fits the cap.
#[test]
fn an_alternate_needs_room_for_its_leaf() {
    let mut m = HatClassifier::new(cfg()).unwrap();
    let need = hat_clf_struct_bytes(2, 2, 0, m.cfg.adwin_max_width);
    m.cfg.max_state_bytes = Some(need);
    assert!(m.may_spawn_alternate());
    m.cfg.max_state_bytes = Some(need - 1);
    assert!(!m.may_spawn_alternate());
}

/// Under a cap with room for one active leaf, the less promising of two is
/// deactivated, and is activated again once the cap holds both.
#[test]
fn the_cap_parks_the_least_promising_leaf_and_revives_it() {
    let c = HatClassifierCfg {
        delta: 0.01,
        ..cfg()
    };
    let mut m = split(fed(c, &apart(100, |_, _| 3.0)));
    m.leaves[0].counts = vec![5.0, 1.0];
    m.leaves[1].counts = vec![5.0, 3.0];
    let used = hat_clf_struct_bytes(2, 2, 1, m.cfg.adwin_max_width);
    let reserve = hat_clf_obs_reserve(2, 2);
    m.cfg.max_state_bytes = Some(used + reserve);
    m.enforce_cap();
    let flags = |m: &HatClassifier| -> Vec<(bool, bool)> {
        m.leaves.iter().map(|l| (l.active, l.capped)).collect()
    };
    assert_eq!(flags(&m), vec![(false, true), (true, false)]);
    m.cfg.max_state_bytes = Some(used + 2 * reserve);
    m.enforce_cap();
    assert_eq!(flags(&m), vec![(true, false), (true, false)]);
}

/// The candidate thresholds step across the values the classes were seen at:
/// a class with no rows adds none of its own.
#[test]
fn an_unseen_class_does_not_widen_the_thresholds() {
    let c = HatClassifierCfg {
        delta: 0.01,
        n_classes: 3,
        ..cfg()
    };
    let rows: Vec<(Vec<f64>, usize)> = apart(100, |_, _| 3.0)
        .into_iter()
        .map(|(x, y)| (vec![x[0] + 100.0, x[1]], y))
        .collect();
    let m = split(fed(c, &rows));
    let step = 10.0 / 11.0;
    assert_eq!(m.branches[0].threshold, 100.0 + step * 2.0);
}

/// Where the span of the seen values is past the floats (no input reaches it,
/// a restored state can), the thresholds are still the equal steps across it.
#[test]
fn thresholds_step_across_a_span_past_the_floats() {
    let c = HatClassifierCfg {
        delta: 0.01,
        ..cfg()
    };
    let mut m = fed(c, &apart(100, |_, _| 3.0));
    let obs = m.leaves[0].obs.as_mut().unwrap();
    (obs[0].min, obs[0].max) = (-1e308, 0.05e308);
    (obs[1].min, obs[1].max) = (0.9e308, 1e308);
    let best = m.best_candidate_of(&m.leaves[0], 0, &[50.0, 50.0]).unwrap();
    // Steps of 2e308/11 from -1e308: the sixth is the first past 0.05e308.
    assert!((best.threshold / (1e308 / 11.0) - 1.0).abs() < 1e-12);
    assert_eq!((best.left, best.right), (vec![50.0, 0.0], vec![0.0, 50.0]));
}

/// A leaf that still holds its observers is not split once it is at the depth
/// cap, and one of a single class is not split even where nothing else stops
/// it.
#[test]
fn a_split_attempt_reads_the_depth_cap_and_the_classes_seen() {
    let rows = apart(100, |_, _| 3.0);
    let c = HatClassifierCfg {
        delta: 0.01,
        ..cfg()
    };
    let mut m = fed(c.clone(), &rows);
    m.cfg.max_depth = Some(0);
    assert!(split(m).branches.is_empty());
    let loose = HatClassifierCfg {
        merit_preprune: false,
        max_share_to_split: 1.0,
        ..c
    };
    let one_class: Vec<(Vec<f64>, usize)> = rows.iter().map(|(x, _)| (x.clone(), 0)).collect();
    assert!(split(fed(loose, &one_class)).branches.is_empty());
}

/// A `delta` whose `ln(1/δ)` is exactly 8, so that four rows of a two-class
/// split have a bound of exactly 1, the gain of a clean cut.
fn delta_of_bound_one() -> f64 {
    let d0 = libm::exp(-8.0);
    (0..200u64)
        .map(|k| f64::from_bits(d0.to_bits() - 100 + k))
        .find(|d| libm::log(1.0 / d) == 8.0)
        .expect("a delta of bound 1")
}

/// At the bound exactly a split waits: the gain must be past it, the tie
/// threshold above it, and a pre-pruned gain past the null split's.
#[test]
fn a_split_waits_at_the_bound_exactly() {
    let c = |merit_preprune, tau| HatClassifierCfg {
        delta: delta_of_bound_one(),
        merit_preprune,
        tau,
        ..cfg()
    };
    let constant = apart(4, |_, _| 3.0);
    let twin = apart(4, |_, x0| x0);
    // Feature 1 spreads alike in both classes: a gain of exactly 0.
    let noise = apart(4, |i, _| (i / 2) as f64);
    let splits = |c, rows: &[(Vec<f64>, usize)]| !split(fed(c, rows)).branches.is_empty();
    // A gain of 1 against the null split's bound.
    assert!(!splits(c(true, 0.0), &constant));
    // A lead of 1 over the second feature.
    assert!(!splits(c(false, 0.5), &noise));
    assert!(splits(c(false, 1.5), &noise));
    // Tied features and a tie threshold at the bound.
    assert!(!splits(c(false, 1.0), &twin));
    assert!(splits(c(false, 1.5), &twin));
    // A second gain of 0 is no runner-up under pre-pruning: the best is held
    // to the bound itself, whatever the tie threshold.
    assert!(!splits(c(true, 10.0), &noise));
    assert!(splits(c(false, 10.0), &noise));
}

/// A threshold on a class's least value still splits that class by its
/// density, and one under it sends the whole class right.
#[test]
fn a_threshold_at_a_classs_least_value_is_inside_its_range() {
    let c = HatClassifierCfg {
        delta: 0.01,
        n_splits: 1,
        ..cfg()
    };
    let mut m = fed(c, &apart(100, |_, _| 3.0));
    let right_of = |m: &HatClassifier| {
        let best = m.best_candidate_of(&m.leaves[0], 0, &[50.0, 50.0]).unwrap();
        assert_eq!(best.threshold, 5.0);
        (best.left[1], best.right[1])
    };
    let obs = m.leaves[0].obs.as_mut().unwrap();
    (obs[0].min, obs[0].max) = (0.0, 0.0);
    // Class 1: mean 7, variance 196 / 49 = 4, so `Φ(-1)` of it under 5.
    (obs[1].mean, obs[1].s, obs[1].min, obs[1].max) = (7.0, 196.0, 5.0, 10.0);
    let under = 50.0 * 0.5 * libm::erfc(1.0 / std::f64::consts::SQRT_2);
    let (left, right) = right_of(&m);
    assert!((left - under).abs() < 1e-9 && (right - 50.0 + under).abs() < 1e-9);
    m.leaves[0].obs.as_mut().unwrap()[1].min = 6.0;
    assert_eq!(right_of(&m), (0.0, 50.0));
}

/// A leaf's error count is of the rows it classed wrongly.
#[test]
fn a_leaf_counts_the_rows_it_got_wrong() {
    let rows: Vec<(Vec<f64>, usize)> = (0..5).map(|i| (vec![f64::from(i), 0.0], 0)).collect();
    let mut m = fed(cfg(), &rows);
    // The first row found the leaf with nothing to say.
    assert_eq!((m.leaves[0].err_n, m.leaves[0].err_sum), (4, 0.0));
    m.step(&[1.0, 0.0], &[Some(1.0)], 1.0, 1.0);
    assert_eq!((m.leaves[0].err_n, m.leaves[0].err_sum), (5, 1.0));
}

/// A leaf's error counts restart when its detector finds the error fell, and
/// only then: not when it rose, and not for a fall the detector let pass.
#[test]
fn a_leafs_error_counts_restart_when_its_error_fell() {
    let mut m = fed(cfg(), &[]);
    let mut det = m.cfg.new_adwin();
    let mut counts = [0.0_f64; 2];
    let (mut n, mut sum, mut fell, mut rose) = (0u64, 0.0, 0, 0);
    for i in 0..3000 {
        // Class 0, then class 1 until it is the majority.
        let c = usize::from(i >= 600);
        let pred = usize::from(counts[1] > counts[0]);
        if i > 0 {
            let wrong = if pred == c { 0.0 } else { 1.0 };
            let before = det.estimation();
            let (changed, after) = det.update_estimated(wrong);
            (n, sum) = (n + 1, sum + wrong);
            if changed && after < before {
                (n, sum, fell) = (0, 0.0, fell + 1);
            } else if changed {
                rose += 1;
            }
        }
        counts[c] += 1.0;
        m.step(&[0.0, 0.0], &[Some(c as f64)], 1.0, 1.0);
        assert_eq!(
            (m.leaves[0].err_n, m.leaves[0].err_sum),
            (n, sum),
            "row {i}"
        );
    }
    assert!(fell > 0 && rose > 0, "{fell} {rose}");
}

/// An adaptive leaf counts the weight of the rows each of its two answers got
/// right: the majority's (the first of the largest counts, and any answer
/// while nothing is counted) and naive Bayes'. Other leaves count neither.
#[test]
fn an_adaptive_leaf_scores_its_two_answers() {
    let tree = |leaf_prediction| {
        HatClassifier::new(HatClassifierCfg {
            n_classes: 3,
            grace_period: 1e18,
            bootstrap_sampling: false,
            leaf_prediction,
            ..cfg()
        })
        .unwrap()
    };
    let classes = [2usize, 0, 0, 1, 2, 2, 1, 0, 1, 2, 0, 0, 1, 1, 1, 2, 2, 0];
    let x = |i: usize, c: usize| [9.0 * c as f64 + (i % 4) as f64, (i % 3) as f64];
    let mut m = tree(LeafPrediction::NaiveBayesAdaptive);
    let mut counts = [0.0; 3];
    let (mut mc, mut nb) = (0.0, 0.0);
    for (i, &c) in classes.iter().cycle().take(60).enumerate() {
        let w = 1.0 + (i % 2) as f64;
        let maj = (0..3)
            .rev()
            .max_by(|&a, &b| f64::total_cmp(&counts[a], &counts[b]));
        if counts == [0.0; 3] || maj == Some(c) {
            mc += w;
        }
        if m.nb_class(&m.leaves[0], &x(i, c)) == Some(c) {
            nb += w;
        }
        counts[c] += w;
        m.step(&x(i, c), &[Some(c as f64)], 1.0, w);
        let l = &m.leaves[0];
        assert_eq!((l.mc_correct, l.nb_correct), (mc, nb), "row {i}");
    }
    assert!(nb > 0.0 && mc > 0.0 && mc != nb);
    for other in [LeafPrediction::MajorityClass, LeafPrediction::NaiveBayes] {
        let mut m = tree(other);
        for (i, &c) in classes.iter().enumerate() {
            m.step(&x(i, c), &[Some(c as f64)], 1.0, 1.0);
        }
        assert_eq!((m.leaves[0].mc_correct, m.leaves[0].nb_correct), (0.0, 0.0));
    }
}

/// A leaf's marks of its last split attempt never stay above the weight its
/// observers hold.
#[test]
fn an_attempts_marks_come_down_to_the_weight_held() {
    let mut m = fed(cfg(), &apart(10, |_, _| 3.0));
    m.leaves[0].last_split_attempt = 1e9;
    m.leaves[0].last_split_attempt_w2 = 1e9;
    m.step(&[0.0, 3.0], &[Some(0.0)], 1.0, 2.0);
    let l = &m.leaves[0];
    assert_eq!(
        (l.last_split_attempt, l.last_split_attempt_w2),
        (12.0, 14.0)
    );
}

/// A split is attempted on the row that makes up the grace period exactly.
#[test]
fn a_split_is_attempted_once_the_grace_period_is_full() {
    let mut m = HatClassifier::new(HatClassifierCfg {
        grace_period: 10.0,
        bootstrap_sampling: false,
        ..cfg()
    })
    .unwrap();
    for i in 0..10 {
        assert_eq!(m.leaves[0].last_split_attempt, 0.0, "row {i}");
        m.step(&[f64::from(i), 0.0], &[Some(0.0)], 1.0, 1.0);
    }
    assert_eq!(m.leaves[0].last_split_attempt, 10.0);
}

/// A branch over two leaves that answer class 0 whatever they learn here,
/// its detector having seen `rows` errors of `wrong`.
fn watched(wrong: f64, rows: usize) -> HatClassifier {
    let mut m = contest((0, 0.0), (0, 0.0), u64::MAX);
    for l in &mut m.leaves {
        l.counts = vec![1e9, 0.0];
    }
    m.branches[0].alternate = None;
    m.leaves.truncate(2);
    m.branches[0].drift_detector = m.cfg.new_adwin();
    for _ in 0..rows {
        m.branches[0].drift_detector.update_estimated(wrong);
    }
    (m.branches[0].err_n, m.branches[0].err_sum) = (rows as u64, wrong * rows as f64);
    m
}

/// Learns rows of class `c` until the branch's counts restart.
fn until_restart(m: &mut HatClassifier, c: usize) {
    for _ in 0..2000 {
        let n = m.branches[0].err_n;
        let root = m.root;
        m.learn_node(root, ParentLink::Root, &[-1.0, 0.0], c, 1.0, &mut false);
        if m.branches[0].err_n <= n {
            return;
        }
    }
    panic!("no change found");
}

/// A branch whose error rose restarts its counts and grows one alternate; a
/// fall restarts them and grows none, and nor does a rise under an alternate
/// already there.
#[test]
fn a_branch_grows_one_alternate_where_its_error_rose() {
    let mut m = watched(0.0, 600);
    until_restart(&mut m, 1);
    assert_eq!((m.n_alternate_trees, m.leaves.len()), (1, 3));
    assert_eq!(m.branches[0].alternate, Some(NodeRef::Leaf(2)));
    let mut m = watched(1.0, 600);
    until_restart(&mut m, 0);
    assert_eq!((m.n_alternate_trees, m.leaves.len()), (0, 2));
    assert_eq!(m.branches[0].alternate, None);
    let mut m = watched(0.0, 600);
    let held = m.leaves[0].clone();
    m.leaves.push(held);
    m.branches[0].alternate = Some(NodeRef::Leaf(2));
    until_restart(&mut m, 1);
    assert_eq!((m.n_alternate_trees, m.leaves.len()), (0, 3));
}

/// Two subtrees that have never erred differ by the bound exactly, 0: the
/// alternate is neither taken nor dropped.
#[test]
fn an_alternate_level_with_its_branch_stays() {
    let m = contest((100, 0.0), (100, 0.0), 10);
    assert_eq!(m.branches[0].alternate, Some(NodeRef::Leaf(2)));
    assert_eq!(
        (m.n_switch_alternate_trees, m.n_pruned_alternate_trees),
        (0, 0)
    );
}

/// A read refuses a row of the wrong shape, a value not usable or a time
/// running back, each alone, and takes a time of 0; a learning step also
/// refuses its target count and weight, and changes nothing when it does.
#[test]
fn a_bad_row_is_refused_whole() {
    let m = split(fed(cfg(), &apart(100, |_, _| 3.0)));
    let read = |x: &[f64], d: f64| {
        let mut out = Step::default();
        m.predict_into(x, d, &mut out);
        assert_eq!(out.pred.len(), 3);
        !out.pred[0].is_nan()
    };
    assert!(read(&[1.0, 3.0], 0.0));
    assert!(!read(&[1.0], 1.0) && !read(&[1.0, 3.0, 0.0], 1.0));
    assert!(!read(&[f64::NAN, 3.0], 1.0));
    assert!(!read(&[1.0, 3.0], f64::NAN) && !read(&[1.0, 3.0], -1.0));
    type Row<'a> = (&'a [f64], &'a [Option<f64>], f64, f64);
    let y: &[Option<f64>] = &[Some(1.0)];
    let x: &[f64] = &[1.0, 3.0];
    let bad: [Row; 9] = [
        (&[1.0], y, 1.0, 1.0),
        (x, &[], 1.0, 1.0),
        (x, &[Some(1.0), Some(1.0)], 1.0, 1.0),
        (&[f64::NAN, 3.0], y, 1.0, 1.0),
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
}

/// The least normal weight is learned, and each labelled row is counted.
#[test]
fn the_least_weight_is_learned_and_labelled_rows_counted() {
    let mut m = HatClassifier::new(cfg()).unwrap();
    let mut out = Step::default();
    m.learn_into(&[1.0, 3.0], &[Some(1.0)], 1.0, f64::MIN_POSITIVE, &mut out);
    assert_eq!(
        (m.w_sum, m.labeled_weight),
        (f64::MIN_POSITIVE, f64::MIN_POSITIVE)
    );
    for _ in 0..3 {
        m.step(&[1.0, 3.0], &[Some(1.0)], 1.0, 1.0);
        m.step(&[1.0, 3.0], &[None], 1.0, 1.0);
    }
    assert_eq!(m.rows_learned, 4);
}

/// The trait's reports: the reason of a null, the floor a read is asked for,
/// the labelled weight, and the cap with the bytes held to it.
#[test]
fn a_tree_answers_the_models_reports() {
    for (n_eff, want) in [(0.0, Reason::WarmRows), (1.0, Reason::NotIdentified)] {
        let mut out = Step {
            pred: vec![f64::NAN],
            n_eff,
            ..Step::default()
        };
        HatClassifier::new(cfg()).unwrap().name_nulls(&mut out);
        assert_eq!(out.withheld, want);
    }
    let c = HatClassifierCfg {
        min_weight: 1e9,
        ..cfg()
    };
    let mut m = split(fed(c, &apart(100, |_, _| 3.0)));
    let x = [1.0, 3.0];
    let floored = m.predict_with_floor(&x, &[Some(1.0)], 1.0, 0.0);
    assert_eq!(m.cfg.min_weight, 1e9);
    let mut open = m.clone();
    open.cfg.min_weight = 0.0;
    let want = OnlineModel::predict_with(&open, &x, &[Some(1.0)], 1.0);
    assert!(!want.pred[0].is_nan());
    assert_eq!(floored.pred, want.pred);
    let mut weights = vec![7.0];
    assert!(m.target_n_eff_into(&mut weights));
    assert_eq!(weights, [100.0]);
    let w = m.cfg.adwin_max_width;
    let held = hat_clf_struct_bytes(2, 2, 1, w) + 2 * hat_clf_obs_reserve(2, 2);
    assert_eq!(m.held_state(), Some((held, m.cfg.cap())));
    assert_eq!(m.grown_bytes(), Some(held));
    m.set_state_cap(Some(held));
    assert_eq!((m.cfg.max_state_bytes, m.cfg.cap()), (Some(held), held));
}

/// The shape the bank reads: one target, the features, and a slot for the
/// class with one for each class's probability.
#[test]
fn a_tree_reports_its_shape() {
    let m = HatClassifier::new(HatClassifierCfg {
        n_features: 4,
        n_classes: 3,
        ..cfg()
    })
    .unwrap();
    assert_eq!(
        (
            OnlineModel::n_targets(&m),
            OnlineModel::n_features(&m),
            OnlineModel::n_outputs(&m)
        ),
        (1, 4, 4)
    );
}

/// A cap below the structure's least is set as it stands (a load under it is
/// refused), and rows learned after it park no leaf: only a change of the
/// structure does.
#[test]
fn rows_under_an_impossible_cap_park_no_leaf() {
    let mut m = HatClassifier::new(HatClassifierCfg {
        grace_period: 10.0,
        bootstrap_sampling: false,
        ..cfg()
    })
    .unwrap();
    m.set_state_cap(Some(1));
    for i in 0..20 {
        m.step(&[f64::from(i % 3), 0.0], &[Some(0.0)], 1.0, 1.0);
    }
    assert_eq!((m.leaves[0].active, m.leaves[0].capped), (true, false));
}

/// At this `adwin_delta` the errors cut on their 64th, the mean left at 2/7
/// before and after to the bit.
const TIE_DELTA: f64 = 0.6;
const TIE_ERRORS: &str = "0000011111110100011101001001001100000000000000100000000010000001";

fn tie_bits() -> Vec<bool> {
    TIE_ERRORS.bytes().map(|b| b == b'1').collect()
}

/// A change that leaves the error's mean where it was is not a fall: a leaf
/// keeps its counts.
#[test]
fn a_leaf_keeps_its_counts_on_a_change_that_moves_no_mean() {
    let c = HatClassifierCfg {
        adwin_delta: TIE_DELTA,
        ..cfg()
    };
    let mut m = fed(c, &[]);
    let mut det = m.cfg.new_adwin();
    let mut counts = [0u32; 2];
    m.step(&[0.0, 0.0], &[Some(0.0)], 1.0, 1.0);
    counts[0] += 1;
    for (i, wrong) in tie_bits().into_iter().enumerate() {
        let pred = usize::from(counts[1] > counts[0]);
        let class = if wrong { 1 - pred } else { pred };
        counts[class] += 1;
        let before = det.estimation();
        let (changed, after) = det.update_estimated(f64::from(u8::from(wrong)));
        assert_eq!(changed, i == 63, "row {i}");
        if changed {
            assert_eq!((before, after), (2.0 / 7.0, 2.0 / 7.0));
        }
        m.step(&[0.0, 0.0], &[Some(class as f64)], 1.0, 1.0);
    }
    assert_eq!(m.leaves[0].err_n, 64);
}

/// Nor at a branch: the change counts as a rise, and an alternate grows.
#[test]
fn a_branch_grows_an_alternate_on_a_change_that_moves_no_mean() {
    let mut m = contest((0, 0.0), (0, 0.0), u64::MAX);
    for l in &mut m.leaves {
        l.counts = vec![1e9, 0.0];
    }
    m.branches[0].alternate = None;
    m.leaves.truncate(2);
    m.cfg.adwin_delta = TIE_DELTA;
    m.branches[0].drift_detector = m.cfg.new_adwin();
    (m.branches[0].err_n, m.branches[0].err_sum) = (0, 0.0);
    for wrong in tie_bits() {
        assert_eq!(m.n_alternate_trees, 0);
        let root = m.root;
        let class = usize::from(wrong);
        m.learn_node(root, ParentLink::Root, &[-1.0, 0.0], class, 1.0, &mut false);
    }
    assert_eq!(m.n_alternate_trees, 1);
}
