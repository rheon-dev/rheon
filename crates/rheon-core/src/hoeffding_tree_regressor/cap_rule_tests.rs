//! What the caps and settings of the tree are read against: the least bytes a
//! spec may be given, the refusals about alternates, what a tree's state
//! weighs, when a node may be added, what a leaf learns besides its mean, and
//! when a split is first tried.

use super::*;
use crate::leaf_linear::LeafQuantileCfg;
use crate::normalized_conformal::LeafIntervalKind;
use crate::tree_drift::AlternateCfg;

fn settings(share: f64) -> HoeffdingTreeRegressorCfg {
    HoeffdingTreeRegressorCfg {
        n_features: 2,
        n_targets: 2,
        alternates: Some(AlternateCfg::with_share(share)),
        leaf_prediction: RegLeafPrediction::Mean,
        ..Default::default()
    }
}

/// The least a spec may be given is, per target, a fresh tree and its root's
/// observers: that cap builds and one byte less does not.
#[test]
fn the_least_cap_is_a_fresh_tree_and_its_observers_per_target() {
    let mut cfg = settings(1.0 - 1e-9);
    let fresh = RegTree::new(&cfg).struct_bytes_with(&cfg, 0, 0, 0);
    let need = 2 * (fresh + cfg.obs_reserve());
    assert_eq!(cfg.min_state_bytes(), need);
    cfg.max_state_bytes = Some(need);
    assert_eq!(cfg.validate(), Ok(()));
    cfg.max_state_bytes = Some(need - 1);
    assert!(cfg.validate().is_err());
}

const FIRST_LEAF: &str = "alternate subtree's first leaf";

/// An alternate's first leaf is refused where it needs more than the
/// alternates' share of a tree's cap, and only there.
#[test]
fn an_alternates_first_leaf_must_fit_its_share() {
    let mut cfg = settings(0.5);
    cfg.n_targets = 1;
    let need = cfg.alt_leaf_bytes();
    cfg.max_state_bytes = Some(2 * need);
    let err = cfg.validate().err().unwrap_or_default();
    assert!(!err.contains(FIRST_LEAF), "{err}");
    cfg.max_state_bytes = Some(2 * need - 2);
    let err = cfg.validate().unwrap_err();
    assert!(err.contains(FIRST_LEAF), "{err}");
}

/// A share out of its range, or a setting that is itself refused, is refused
/// for that alone: nothing is said about the alternate's leaf.
#[test]
fn a_refused_setting_says_nothing_of_the_alternates_leaf() {
    let small = |share: f64| {
        let mut c = settings(share);
        c.n_targets = 1;
        c.max_state_bytes = Some(10);
        c
    };
    let slots = {
        let mut c = small(1e-6);
        c.max_slots = 1;
        c
    };
    for c in [small(0.0), small(1.0), slots] {
        let err = c.validate().unwrap_err();
        assert!(!err.contains(FIRST_LEAF), "{err}");
    }
}

/// A tree under alternates weighs its nodes, its counters, a watch a node and
/// each alternate's own fields.
#[test]
fn a_trees_bytes_count_its_watches_and_alternates() {
    let cfg = settings(0.5);
    let plain = HoeffdingTreeRegressorCfg {
        alternates: None,
        ..cfg.clone()
    };
    let mut t = RegTree::new(&cfg);
    assert_eq!(t.state_bytes(&plain), reg_struct_bytes(1, 0));
    assert_eq!(
        t.state_bytes(&cfg),
        reg_struct_bytes(1, 0) + COUNTER_BYTES + WATCH_BYTES
    );
    t.leaves.push(t.leaves[0].clone());
    t.leaves.push(t.leaves[0].clone());
    t.leaf_watches.resize(3, RegWatch::default());
    t.branches.push(RegBranch {
        feature: 0,
        threshold: 0.5,
        left: NodeRef::Leaf(0),
        right: NodeRef::Leaf(1),
    });
    t.watches.push(RegWatch::default());
    t.root = NodeRef::Branch(0);
    t.watches[0].alt = Some(RegAlt {
        root: NodeRef::Leaf(2),
        race: AltRace::default(),
    });
    assert_eq!(
        t.state_bytes(&cfg),
        reg_struct_bytes(3, 1) + COUNTER_BYTES + 4 * WATCH_BYTES + ALT_BYTES
    );
}

/// A tree may add a split exactly where the split tree and the alternates'
/// observers fit its cap.
#[test]
fn a_split_is_added_where_the_split_tree_fits() {
    let cfg = settings(0.5);
    let mut t = RegTree::new(&cfg);
    for alternate in [false, true] {
        let mut observers = 0;
        if alternate {
            t.leaves.push(t.leaves[0].clone());
            t.leaf_watches.resize(2, RegWatch::default());
            t.leaf_watches[0].alt = Some(RegAlt {
                root: NodeRef::Leaf(1),
                race: AltRace::default(),
            });
            observers = cfg.obs_reserve();
        }
        let need = t.struct_bytes_with(&cfg, 1, 1, 0) + observers;
        assert!(t.may_grow(&cfg, need), "alternate {alternate}");
        assert!(!t.may_grow(&cfg, need - 1), "alternate {alternate}");
    }
}

/// A leaf's residual sketch learns whether or not the leaf has a model or a
/// calibration to feed; the calibration learns only where it is asked to.
#[test]
fn a_leafs_sketch_and_calibration_learn_as_asked() {
    let mut cfg = settings(0.5);
    cfg.n_targets = 1;
    cfg.alternates = None;
    cfg.leaf_quantiles = Some(LeafQuantileCfg::default());
    let m = HoeffdingTreeRegressor::new(cfg.clone()).unwrap();
    let map = DdSketchMapping::new(0.02).unwrap();
    let q_map = Some(&map);
    let mut t = m.trees[0].clone();
    t.leaves[0].stats.update(1.0, 1.0);
    t.learn_leaf(
        0,
        Link::Root,
        false,
        false,
        &[0.0; 2],
        3.0,
        1.0,
        1.0,
        &cfg,
        q_map,
        u64::MAX,
    );
    assert_ne!(t.leaf_quantiles[0], LeafQuantiles::default());

    cfg.leaf_quantiles = None;
    cfg.leaf_interval = vec![0.9];
    cfg.leaf_interval_kind = LeafIntervalKind::Conformal;
    let m = HoeffdingTreeRegressor::new(cfg.clone()).unwrap();
    let mut t = m.trees[0].clone();
    t.leaves[0].stats.update(1.0, 1.0);
    t.leaves[0].stats.update(5.0, 1.0);
    t.leaves[0].stats_w2 = 2.0;
    let entries = |t: &RegTree| rmp_serde::to_vec_named(&t.leaf_conformal).unwrap();
    let before = entries(&t);
    t.update_leaf_extras(0, false, &[0.0; 2], 9.0, 1.0, 1.0, &cfg, q_map);
    assert_eq!(entries(&t), before);
    t.update_leaf_extras(0, true, &[0.0; 2], 9.0, 1.0, 1.0, &cfg, q_map);
    assert_ne!(entries(&t), before);
}

/// Without pre-pruning a split is first tried once a grace period of weight
/// has been learned, not before.
#[test]
fn a_split_is_not_tried_inside_the_grace_period() {
    let mut cfg = settings(0.5);
    cfg.n_targets = 1;
    cfg.alternates = None;
    cfg.merit_preprune = false;
    cfg.grace_period = 1000.0;
    let mut m = HoeffdingTreeRegressor::new(cfg).unwrap();
    for i in 0..300 {
        let x = f64::from(i % 10) / 10.0;
        let y = if x < 0.5 { -5.0 } else { 5.0 };
        m.step(&[x, 0.0], &[Some(y)], 1.0, 1.0);
    }
    let t = &m.trees[0];
    assert_eq!((t.branches.len(), t.leaves[0].last_split_attempt), (0, 0.0));
}
