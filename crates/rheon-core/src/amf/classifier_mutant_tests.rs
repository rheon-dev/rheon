//! The classifier's forest held to its definitions: the settings it refuses,
//! the Dirichlet-smoothed probabilities and their CTW average, the shape a
//! restored state must have, the notices its byte cap raises and the rows it
//! refuses.

use super::*;
use crate::model::Reason;
use crate::philox::{DrawStream, LANE_AMF_CUT};

struct Lcg(u64);

impl Lcg {
    fn next_u01(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

fn cfg(n_features: usize, n_classes: usize, n_estimators: usize) -> AmfClassifierCfg {
    AmfClassifierCfg {
        n_features,
        n_classes,
        n_estimators,
        seed: 11,
        ..Default::default()
    }
}

/// A forest that has learned `rows` rows of two features in `[0, 1]`, of
/// three classes by their sum.
fn learned(cfg: AmfClassifierCfg, rows: usize) -> AmfClassifier {
    let mut m = AmfClassifier::new(cfg).unwrap();
    let nc = m.cfg.n_classes;
    let k = m.cfg.n_features;
    let mut rng = Lcg(99);
    for _ in 0..rows {
        let x: Vec<f64> = (0..k).map(|_| rng.next_u01()).collect();
        let y = ((x.iter().sum::<f64>() / k as f64) * nc as f64).min(nc as f64 - 1.0);
        m.step(&x, &[Some(y.floor())], 1.0, 1.0);
    }
    m
}

/// The smoothed class probabilities of one node, from its own counts.
fn smoothed(node: &AmfClfNode, alpha: f64) -> Vec<f64> {
    let denom = node.w_sum + alpha * node.counts.len() as f64;
    node.counts.iter().map(|c| (c + alpha) / denom).collect()
}

fn leaf_of<'a>(tree: &'a AmfClfTree, x: &[f64]) -> &'a AmfClfNode {
    let mut cur = 0usize;
    while !tree.nodes[cur].is_leaf {
        let n = &tree.nodes[cur];
        cur = if x[n.feature as usize] <= n.threshold {
            n.left as usize
        } else {
            n.right as usize
        };
    }
    &tree.nodes[cur]
}

#[test]
fn a_model_without_a_feature_two_classes_or_a_tree_has_no_nodes() {
    assert!(cfg(1, 2, 1).effective_max_nodes() > 0);
    assert!(cfg(1, 3, 1).effective_max_nodes() > 0);
    assert_eq!(cfg(0, 2, 1).effective_max_nodes(), 0);
    assert_eq!(cfg(1, 1, 1).effective_max_nodes(), 0);
    assert_eq!(cfg(1, 2, 0).effective_max_nodes(), 0);
}

#[test]
fn settings_outside_their_ranges_are_refused() {
    assert!(cfg(2, 2, 1).validate().is_ok());
    assert!(cfg(2, 2, 0).validate().is_err());
    assert!(cfg(0, 2, 1).validate().is_err());
    for dirichlet in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let c = AmfClassifierCfg {
            dirichlet,
            ..cfg(2, 2, 1)
        };
        let e = c.validate().unwrap_err();
        assert!(e.contains("dirichlet must be"), "{dirichlet}: {e}");
    }
    assert!(
        AmfClassifierCfg {
            dirichlet: f64::MIN_POSITIVE,
            ..cfg(2, 2, 1)
        }
        .validate()
        .is_ok()
    );
}

/// The least a cap may be is one root a tree, and a cap one byte below it is
/// refused. A model already refused for its class count is not also told its
/// cap is too small.
#[test]
fn a_cap_below_one_root_a_tree_is_refused_for_a_model_that_could_have_one() {
    for n_classes in [2usize, 3] {
        let least = cfg(2, n_classes, 3).min_state_bytes();
        let at = |cap| AmfClassifierCfg {
            max_state_bytes: Some(cap),
            ..cfg(2, n_classes, 3)
        };
        assert!(at(least).validate().is_ok(), "{n_classes}");
        let e = at(least - 1).validate().unwrap_err();
        assert!(e.contains("is below"), "{n_classes}: {e}");
    }
    let e = AmfClassifierCfg {
        max_state_bytes: Some(1),
        ..cfg(2, 1, 3)
    }
    .validate()
    .unwrap_err();
    assert!(e.contains("at least 2 classes"), "{e}");
    assert!(!e.contains("is below"), "{e}");
}

/// Trees differ by the seed, group and slot their cuts are drawn under.
#[test]
fn the_seed_group_and_slot_each_move_the_cuts() {
    let base = cfg(2, 3, 3);
    let thresholds = |c: AmfClassifierCfg| -> Vec<u64> {
        learned(c, 60)
            .trees
            .iter()
            .flat_map(|t| t.nodes.iter().map(|n| n.threshold.to_bits()))
            .collect()
    };
    let t = thresholds(base.clone());
    assert_eq!(t, thresholds(base.clone()));
    for moved in [
        AmfClassifierCfg {
            seed: base.seed + 1,
            ..base.clone()
        },
        AmfClassifierCfg {
            group_hash: 1,
            ..base.clone()
        },
        AmfClassifierCfg {
            slot: 1,
            ..base.clone()
        },
    ] {
        assert_ne!(t, thresholds(moved));
    }
}

/// A node's log-weight falls by `step * w * -ln p` of the class before the
/// row is counted, so a step of 2.5 and a weight of 3 take 7.5 times it.
#[test]
fn a_log_weight_takes_the_step_and_the_weight_times_the_log_loss() {
    let c = AmfClassifierCfg {
        step: 2.5,
        ..cfg(1, 2, 1)
    };
    let mut m = AmfClassifier::new(c).unwrap();
    m.step(&[0.0], &[Some(0.0)], 1.0, 1.0);
    m.step(&[0.5], &[Some(0.0)], 1.0, 3.0);
    // Class 0 held 1 of a weight of 1: p = 1.5 / 2.
    let want = 2.5 * 3.0 * (1.5_f64 / 2.0).ln();
    let got = m.trees[0].nodes[0].log_weight;
    assert!((got - want).abs() < 1e-14, "{got} {want}");
}

/// An empty node has no box to stand outside, so `split_pure` cannot cut it:
/// the first row leaves a root alone.
#[test]
fn the_first_row_cuts_nothing_even_where_pure_nodes_may_split() {
    let c = AmfClassifierCfg {
        split_pure: true,
        ..cfg(1, 2, 1)
    };
    let mut m = AmfClassifier::new(c).unwrap();
    m.step(&[5.0], &[Some(0.0)], 1.0, 1.0);
    assert_eq!(m.trees[0].nodes.len(), 1);
}

/// A row inside the root's box draws nothing there, so the first draw of the
/// row's reader is the split time of the child it stands outside.
#[test]
fn a_row_inside_a_box_draws_nothing_at_that_node() {
    let c = AmfClassifierCfg {
        split_pure: true,
        ..cfg(1, 2, 1)
    };
    let mut m = AmfClassifier::new(c.clone()).unwrap();
    m.step(&[0.0], &[Some(0.0)], 1.0, 1.0);
    m.step(&[10.0], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(m.trees[0].nodes.len(), 3);
    let root = &m.trees[0].nodes[0];
    let (l, r) = (root.left as usize, root.right as usize);
    let (thr, child_time) = (root.threshold, m.trees[0].nodes[l].time);
    assert!((0.0..=10.0).contains(&thr));
    // Query a point inside [0, 10] but off both leaves' single points.
    let x = if thr < 5.0 { 7.0 } else { 3.0 };
    let routed = if x <= thr { l } else { r };
    let lo = m.trees[0].nodes[routed].box_min[0];
    let eta = (x - lo).abs();
    assert!(eta > 0.0);
    // The third row's reader, for the one tree.
    let mut reader = DrawStream::new(c.seed, c.group_hash, c.slot).reader(LANE_AMF_CUT, 2, 0);
    let want = child_time + reader.next_exponential(eta);
    m.step(&[x], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(m.trees[0].nodes.len(), 5);
    let new_branch = &m.trees[0].nodes[routed];
    assert!(!new_branch.is_leaf);
    let kids = m.trees[0].nodes[new_branch.left as usize].time;
    assert_eq!(kids.to_bits(), want.to_bits(), "{kids} {want}");
}

/// The cuts partition the space: every box under a node's left child lies at
/// or below its threshold on its feature, every one under its right child at
/// or above it.
#[test]
fn a_row_goes_down_to_the_side_of_the_threshold_it_is_on() {
    let m = learned(cfg(2, 3, 4), 200);
    let mut branches = 0;
    for tree in &m.trees {
        for n in tree.nodes.iter().filter(|n| !n.is_leaf) {
            branches += 1;
            let f = n.feature as usize;
            assert!(tree.nodes[n.left as usize].box_max[f] <= n.threshold);
            assert!(tree.nodes[n.right as usize].box_min[f] >= n.threshold);
        }
    }
    assert!(branches > 20, "{branches}");
}

/// Every node's subtree weight is `ln(½eʷ + ½e^(l + r))` of its own weight
/// and its children's subtrees', a leaf's its own.
#[test]
fn every_subtree_weight_is_the_mixture_of_its_node_and_its_children() {
    let m = learned(cfg(2, 3, 3), 120);
    for tree in &m.trees {
        for n in &tree.nodes {
            let want = if n.is_leaf {
                n.log_weight
            } else {
                let kids = tree.nodes[n.left as usize].log_weight_tree
                    + tree.nodes[n.right as usize].log_weight_tree;
                (0.5 * n.log_weight.exp() + 0.5 * kids.exp()).ln()
            };
            assert!(
                (n.log_weight_tree - want).abs() < 1e-9 * want.abs().max(1.0),
                "{} {want}",
                n.log_weight_tree
            );
        }
    }
}

#[test]
fn a_tree_that_has_learned_no_row_predicts_nothing() {
    let c = cfg(1, 2, 1);
    let tree = AmfClfTree::new(&c);
    let mut out = [f64::NAN; 2];
    assert!(!tree.predict_proba_into(&c, &[0.0], &mut out));
}

/// Without aggregation the probabilities are the smoothed counts of the leaf
/// the row reaches, `(n_c + α) / (w + αC)`.
#[test]
fn without_aggregation_the_leaf_the_row_reaches_gives_the_probabilities() {
    let c = AmfClassifierCfg {
        use_aggregation: false,
        dirichlet: 0.25,
        ..cfg(2, 3, 1)
    };
    let m = learned(c, 150);
    let tree = &m.trees[0];
    assert!(tree.nodes.len() > 10);
    let mut rng = Lcg(5);
    for _ in 0..40 {
        let x = [rng.next_u01(), rng.next_u01()];
        let want = smoothed(leaf_of(tree, &x), 0.25);
        let got = m.predict(&x, 1.0);
        for (p, w) in got.pred[1..].iter().zip(&want) {
            assert!((p - w).abs() < 1e-14, "{p} {w}");
        }
    }
}

/// A node's counts need not sum to its weight in a restored state; the
/// probabilities are a distribution over the classes either way.
#[test]
fn the_probabilities_sum_to_one_whatever_the_counts_sum_to() {
    let c = cfg(1, 2, 1);
    let mut tree = AmfClfTree::new(&c);
    tree.nodes[0].w_sum = 8.0;
    tree.nodes[0].counts = vec![3.0, 1.0];
    let mut out = [0.0; 2];
    assert!(tree.predict_proba_into(&c, &[0.0], &mut out));
    // (3.5, 1.5) / 9 over their sum of 5 / 9.
    assert!((out[0] - 0.7).abs() < 1e-14, "{}", out[0]);
    assert!((out[1] - 0.3).abs() < 1e-14, "{}", out[1]);
}

/// A smoothing so large that `αC` overflows leaves every term 0, and the
/// classes are then equally likely.
#[test]
fn a_smoothing_that_overflows_leaves_the_classes_equally_likely() {
    let c = AmfClassifierCfg {
        dirichlet: 1e308,
        ..cfg(1, 3, 1)
    };
    let mut m = AmfClassifier::new(c).unwrap();
    m.step(&[0.0], &[Some(2.0)], 1.0, 1.0);
    let p = m.predict(&[0.0], 1.0);
    for &v in &p.pred[1..] {
        assert_eq!(v, 1.0 / 3.0);
    }
}

/// Ties between classes go to the first of them.
#[test]
fn a_tie_between_classes_predicts_the_first_of_them() {
    let mut m = AmfClassifier::new(cfg(1, 3, 1)).unwrap();
    m.step(&[0.0], &[Some(1.0)], 1.0, 1.0);
    m.step(&[0.0], &[Some(2.0)], 1.0, 1.0);
    let p = m.predict(&[0.0], 1.0);
    assert_eq!(p.pred[2], p.pred[3]);
    assert!(p.pred[1] < p.pred[2]);
    assert_eq!(p.pred[0], 1.0);
}

fn three_node_forest() -> (AmfClassifier, AmfClassifierCfg) {
    let c = AmfClassifierCfg {
        split_pure: true,
        ..cfg(2, 2, 1)
    };
    let mut m = AmfClassifier::new(c.clone()).unwrap();
    m.step(&[0.0, 0.0], &[Some(0.0)], 1.0, 1.0);
    m.step(&[1.0, 1.0], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(m.trees[0].nodes.len(), 3);
    (m, c)
}

#[test]
fn a_shape_that_breaks_an_invariant_is_refused() {
    let (m, c) = three_node_forest();
    let tree = &m.trees[0];
    assert!(tree.has_shape(&c));

    type Break = (&'static str, fn(&mut AmfClfTree));
    let breaks: [Break; 21] = [
        ("root time", |t| t.nodes[0].time = 0.5),
        ("root parent", |t| t.nodes[0].parent = 1),
        ("negative root time", |t| t.nodes[0].time = -1.0),
        ("infinite child time", |t| {
            t.nodes[1].time = f64::INFINITY;
            t.nodes[2].time = f64::INFINITY;
        }),
        ("threshold", |t| t.nodes[1].threshold = f64::NAN),
        ("weight nan", |t| t.nodes[1].w_sum = f64::NAN),
        ("weight below 0", |t| t.nodes[1].w_sum = -1.0),
        ("log weight", |t| t.nodes[1].log_weight = f64::INFINITY),
        ("tree weight", |t| {
            t.nodes[1].log_weight_tree = f64::INFINITY
        }),
        ("box_min length", |t| t.nodes[1].box_min.push(0.0)),
        ("box_max length", |t| t.nodes[1].box_max.push(2.0)),
        ("counts length", |t| t.nodes[1].counts.push(0.0)),
        ("box_min nan", |t| t.nodes[1].box_min[0] = f64::NAN),
        ("inverted box", |t| {
            t.nodes[1].box_min[0] = 2.0;
            t.nodes[1].box_max[0] = 1.0;
        }),
        ("negative count", |t| t.nodes[1].counts[0] = -1.0),
        ("leaf with a child", |t| t.nodes[1].left = 2),
        ("right out of range", |t| t.nodes[0].right = 99),
        ("child's parent", |t| t.nodes[2].parent = 1),
        ("children's times differ", |t| t.nodes[2].time += 1.0),
        ("child below its parent", |t| {
            t.nodes[1].time = -0.5;
            t.nodes[2].time = -0.5;
        }),
        ("feature out of range", |t| t.nodes[0].feature = 9),
    ];
    for (name, make) in breaks {
        let mut bad = tree.clone();
        make(&mut bad);
        assert!(!bad.has_shape(&c), "{name}");
    }
}

#[test]
fn equal_split_times_and_an_empty_nodes_box_are_not_damage() {
    let (m, c) = three_node_forest();
    let mut flat = m.trees[0].clone();
    for n in &mut flat.nodes {
        n.time = 0.0;
    }
    assert!(flat.has_shape(&c));
    let mut empty = AmfClfTree::new(&c);
    empty.nodes[0].box_min = vec![1.0, 1.0];
    empty.nodes[0].box_max = vec![0.0, 0.0];
    assert!(empty.has_shape(&c));
    let limited = AmfClassifierCfg {
        max_nodes: Some(1),
        ..c
    };
    assert!(!m.trees[0].has_shape(&limited));
}

#[test]
fn a_forest_of_negative_or_non_finite_weight_is_not_sound() {
    let (m, _) = three_node_forest();
    assert!(m.sound());
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        let mut w = m.clone();
        w.w_sum = bad;
        assert!(!w.sound(), "w_sum {bad}");
        let mut w = m.clone();
        w.labeled_weight = bad;
        assert!(!w.sound(), "labeled_weight {bad}");
    }
}

#[test]
fn a_model_counts_its_features_trees_targets_and_outputs() {
    let m = AmfClassifier::new(cfg(3, 3, 4)).unwrap();
    assert_eq!(m.n_features(), 3);
    assert_eq!(m.n_estimators(), 4);
    assert_eq!(OnlineModel::n_features(&m), 3);
    assert_eq!(OnlineModel::n_targets(&m), 1);
    assert_eq!(OnlineModel::n_outputs(&m), 4);
    let mut w = vec![9.0, 9.0];
    assert!(m.target_n_eff_into(&mut w));
    assert_eq!(w, vec![0.0]);
    assert_eq!(m.grown_bytes(), Some(m.state_bytes()));
    assert!(m.state_bytes() > 1);
}

#[test]
fn a_label_that_is_not_a_class_index_is_learned_from_as_unlabeled() {
    let mut m = AmfClassifier::new(cfg(1, 2, 1)).unwrap();
    for y in [0.5, -1.0, 2.0, 5.0, f64::INFINITY] {
        let before = m.n_eff();
        m.step(&[0.0], &[Some(y)], 1.0, 1.0);
        assert_eq!(m.n_eff(), before + 1.0, "{y}");
        assert_eq!(m.labeled_weight, 0.0, "{y}");
    }
    m.step(&[0.0], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(m.labeled_weight, 1.0);
}

/// The first row is warm-up; once unlabeled rows have come, the classes are
/// not identified.
#[test]
fn a_null_names_warm_up_before_any_row_and_no_label_after() {
    let mut m = AmfClassifier::new(cfg(1, 2, 1)).unwrap();
    let p = m.step(&[0.0], &[None], 1.0, 1.0);
    assert_eq!(p.withheld, Reason::WarmRows);
    let p = m.step(&[0.0], &[None], 1.0, 1.0);
    assert_eq!(p.withheld, Reason::NotIdentified);
    let step = |n_eff: f64| Step {
        pred: vec![f64::NAN],
        n_eff,
        ..Default::default()
    };
    let mut s = step(0.0);
    m.name_nulls(&mut s);
    assert_eq!(s.withheld, Reason::WarmRows);
    let mut s = step(1.0);
    m.name_nulls(&mut s);
    assert_eq!(s.withheld, Reason::NotIdentified);
}

#[test]
fn the_floor_is_a_labeled_weight_reached_at_equality() {
    let c = AmfClassifierCfg {
        min_weight: 2.0,
        ..cfg(1, 3, 1)
    };
    let mut m = AmfClassifier::new(c).unwrap();
    m.step(&[0.0], &[Some(0.0)], 1.0, 1.0);
    let p = m.predict(&[0.0], 1.0);
    assert_eq!(p.pred.len(), 4);
    assert!(p.pred.iter().all(|v| v.is_nan()));
    m.step(&[1.0], &[Some(1.0)], 1.0, 1.0);
    assert!(m.predict(&[0.0], 1.0).pred.iter().all(|v| v.is_finite()));
}

/// Where no tree has learned, though the forest holds labeled weight, the
/// row has no prediction and says why.
#[test]
fn a_forest_of_empty_trees_predicts_nothing() {
    let mut m = AmfClassifier::new(cfg(1, 3, 2)).unwrap();
    m.w_sum = 1.0;
    m.labeled_weight = 1.0;
    let p = m.predict(&[0.0], 1.0);
    assert_eq!(p.pred.len(), 4);
    assert!(p.pred.iter().all(|v| v.is_nan()));
    assert_eq!(p.withheld, Reason::NotIdentified);
}

#[test]
fn a_floor_passed_at_the_read_stands_in_for_the_models_own() {
    let c = AmfClassifierCfg {
        min_weight: 100.0,
        ..cfg(1, 2, 1)
    };
    let mut m = AmfClassifier::new(c).unwrap();
    m.step(&[0.0], &[Some(0.0)], 1.0, 1.0);
    let free = m.predict_with_floor(&[0.0], &[Some(0.0)], 1.0, 0.0);
    assert_eq!(free.pred.len(), 3);
    assert!(free.pred.iter().all(|v| v.is_finite()), "{:?}", free.pred);
    assert_eq!(m.cfg.min_weight, 100.0);
}

/// Everything about a row that is not usable is refused: the answer is all
/// null, and the forest is untouched.
#[test]
fn a_row_the_model_cannot_use_is_refused_without_learning() {
    let m = learned(cfg(2, 2, 2), 20);
    let good: &[f64] = &[0.5, 0.5];
    let y: &[Option<f64>] = &[Some(1.0)];
    #[allow(clippy::type_complexity)]
    let bad: [(&str, &[f64], &[Option<f64>], f64, f64); 7] = [
        ("x short", &[0.5], y, 1.0, 1.0),
        ("x nan", &[f64::NAN, 0.5], y, 1.0, 1.0),
        ("y long", good, &[Some(1.0), Some(1.0)], 1.0, 1.0),
        ("clock nan", good, y, f64::NAN, 1.0),
        ("clock back", good, y, -1.0, 1.0),
        ("weight nan", good, y, 1.0, f64::NAN),
        ("weight below 0", good, y, 1.0, -1.0),
    ];
    for (name, x, y, d, w) in bad {
        let mut t = m.clone();
        let mut out = Step::default();
        t.learn_into(x, y, d, w, &mut out);
        assert!(
            out.pred.iter().all(|v| v.is_nan()),
            "{name}: {:?}",
            out.pred
        );
        assert_eq!(t, m, "{name}");
    }
    let mut out = Step::default();
    m.predict_into(good, 0.0, &mut out);
    assert!(out.pred.iter().all(|v| v.is_finite()));
    for (name, x, d) in [
        ("x short", &[0.5][..], 1.0),
        ("x nan", &[f64::NAN, 0.5][..], 1.0),
        ("clock nan", good, f64::NAN),
        ("clock back", good, -1.0),
    ] {
        m.predict_into(x, d, &mut out);
        assert!(
            out.pred.iter().all(|v| v.is_nan()),
            "{name}: {:?}",
            out.pred
        );
    }
}

/// A weight below the smallest normal double learns nothing, one of exactly
/// it learns.
#[test]
fn the_smallest_normal_weight_counts() {
    let mut m = AmfClassifier::new(cfg(1, 2, 1)).unwrap();
    m.step(&[0.0], &[Some(0.0)], 1.0, f64::MIN_POSITIVE / 2.0);
    assert_eq!(m.n_eff(), 0.0);
    m.step(&[0.0], &[Some(0.0)], 1.0, f64::MIN_POSITIVE);
    assert_eq!(m.n_eff(), f64::MIN_POSITIVE);
}

/// The state-cap rules, on a forest whose cap is `overhead` plus room for
/// `nodes` nodes in all.
fn capped(c: &AmfClassifierCfg, nodes: u64) -> AmfClassifierCfg {
    let node = amf_clf_node_bytes(c.n_features, c.n_classes);
    let overhead = AMF_FOREST_HEADER_BYTES + AMF_TREE_HEADER_BYTES * c.n_estimators as u64;
    AmfClassifierCfg {
        max_state_bytes: Some(overhead + node * nodes),
        ..c.clone()
    }
}

/// A forest is at its cap where a tree is within two nodes of its share or
/// the forest has no room for two more. A tree's share is its part of the
/// bytes after the headers.
#[test]
fn a_forest_is_at_its_cap_when_a_tree_or_the_whole_has_no_room_to_split() {
    let at = |nodes_per_tree: &[usize], cap_nodes: u64| {
        let c = capped(&cfg(1, 2, nodes_per_tree.len()), cap_nodes);
        let mut m = AmfClassifier::new(c.clone()).unwrap();
        for (t, &n) in m.trees.iter_mut().zip(nodes_per_tree) {
            t.nodes = vec![t.nodes[0].clone(); n];
        }
        m.any_tree_at_cap()
    };
    // Room for two more in all, exactly: not at the cap.
    assert!(!at(&[3], 5));
    assert!(at(&[3], 4));
    // A tree within two nodes of its share of 6, with room in the forest.
    assert!(!at(&[4, 1], 12));
    assert!(at(&[5, 1], 12));
}

/// The notice is raised where a tree reaches its share while the forest has
/// room, and not again; a cap set above the one held clears it only while
/// the forest has room under it.
#[test]
fn the_notice_is_raised_at_the_cap_and_cleared_only_by_a_larger_cap_with_room() {
    let c = capped(&cfg(2, 2, 3), 45);
    let mut m = AmfClassifier::new(c.clone()).unwrap();
    let share = m.cfg.effective_max_nodes();
    let node = amf_clf_node_bytes(2, 2);
    let mut rng = Lcg(3);
    let mut warned_at = None;
    let mut unbalanced_warning = false;
    for row in 0..400 {
        let x = [rng.next_u01(), rng.next_u01()];
        let y = f64::from(x[0] > x[1]);
        m.step(&x, &[Some(y)], 1.0, 1.0);
        let a_tree_is_full = m.trees.iter().any(|t| t.nodes.len() + 2 > share);
        let forest_is_full = m.state_bytes() + 2 * node > m.cfg.cap();
        assert_eq!(
            m.state_warned(),
            a_tree_is_full || forest_is_full,
            "row {row}"
        );
        if m.state_warned() && warned_at.is_none() {
            warned_at = Some(row);
            unbalanced_warning = !forest_is_full;
            assert_eq!(m.take_state_warning().map(|w| w.1), Some(m.cfg.cap()));
        }
    }
    assert!(warned_at.is_some());
    assert!(unbalanced_warning, "a tree filled before the forest did");
    assert!(m.take_state_warning().is_none(), "one notice");

    let held = m.cfg.max_state_bytes;
    let mut same = m.clone();
    same.set_state_cap(held);
    assert!(same.state_warned(), "a cap not raised leaves the notice");
    let mut roomy = m.clone();
    roomy.set_state_cap(Some(m.cfg.cap() * 100));
    assert!(!roomy.state_warned());
    let mut tight = m.clone();
    tight.set_state_cap(Some(m.cfg.cap() + 1));
    assert!(tight.state_warned(), "a larger cap with no room leaves it");
    let mut fresh = AmfClassifier::new(cfg(2, 2, 3)).unwrap();
    assert!(!fresh.state_warned());
    fresh.mark_state_warned();
    assert!(fresh.state_warned());
    let same_cap = fresh.cfg.max_state_bytes;
    fresh.set_state_cap(same_cap);
    assert!(fresh.state_warned(), "a cap not raised leaves the notice");
    fresh.set_state_cap(Some(1_000_000));
    assert!(fresh.state_warned(), "a smaller cap leaves the notice");
    assert!(fresh.take_state_warning().is_none());
}

#[test]
fn a_cap_is_taken_where_the_forest_fits_it_and_refused_below_one_root_a_tree() {
    let m = learned(cfg(2, 3, 3), 60);
    let least = m.cfg.min_state_bytes();
    assert!(m.total_nodes() > 3);
    assert_eq!(m.min_cap_now(), least);

    let mut ok = m.clone();
    ok.try_set_state_cap(Some(least)).unwrap();
    assert_eq!(ok.total_nodes(), 3);
    assert!(ok.sound());

    let mut no = m.clone();
    assert!(no.try_set_state_cap(Some(least - 1)).is_err());
    assert_eq!(no, m);
}

#[test]
fn applying_a_cap_clears_the_notice_only_where_there_is_room_under_it() {
    let mut m = learned(cfg(2, 2, 2), 60);
    m.mark_state_warned();
    let held = m.cfg.max_state_bytes;
    let mut roomy = m.clone();
    roomy.try_set_state_cap(held).unwrap();
    assert!(!roomy.state_warned(), "room under the cap clears it");
    let tight = m.cfg.min_state_bytes();
    let mut full = m.clone();
    full.try_set_state_cap(Some(tight)).unwrap();
    assert!(full.state_warned(), "no room under the cap keeps it");
}

/// A forest over its cap's room for a split grows no tree, however small: a
/// cap lowered under it does not prune, and the smaller tree waits.
#[test]
fn a_forest_with_no_room_for_a_split_grows_none() {
    let c = AmfClassifierCfg {
        split_pure: true,
        ..cfg(1, 2, 2)
    };
    let mut m = AmfClassifier::new(c).unwrap();
    let mut rng = Lcg(8);
    for _ in 0..3 {
        let x = rng.next_u01();
        m.step(&[x], &[Some(f64::from(x > 0.5))], 1.0, 1.0);
    }
    m.trees[1].nodes = vec![m.trees[1].nodes[0].clone()];
    m.trees[1].nodes[0].is_leaf = true;
    m.trees[1].nodes[0].left = NO_NODE;
    m.trees[1].nodes[0].right = NO_NODE;
    let big = m.trees[0].nodes.len() as u64;
    assert!(big >= 5, "{big}");
    let node = amf_clf_node_bytes(1, 2);
    // Room for one node past what is held and two bytes, not two nodes.
    let cap = m.state_bytes() + node + 2;
    m.set_state_cap(Some(cap));
    assert!(m.cfg.effective_max_nodes() >= 3);
    m.step(&[5.0], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(m.trees[1].nodes.len(), 1);
    assert!(m.state_bytes() <= cap);
}

/// Room for exactly two more nodes is room for a split: a forest of one root
/// under a cap of three nodes has given no notice, and one byte less has.
#[test]
fn room_for_exactly_one_more_split_is_not_at_the_cap() {
    let c = cfg(1, 2, 1);
    let three = capped(&c, 3);
    let mut m = AmfClassifier::new(three.clone()).unwrap();
    m.step(&[0.0], &[Some(0.0)], 1.0, 1.0);
    assert_eq!(m.total_nodes(), 1);
    assert!(!m.state_warned());
    let short = AmfClassifierCfg {
        max_state_bytes: three.max_state_bytes.map(|b| b - 1),
        ..three
    };
    let mut m = AmfClassifier::new(short).unwrap();
    m.step(&[0.0], &[Some(0.0)], 1.0, 1.0);
    assert!(m.state_warned());
}

/// A drawn time so small beside a node's that `time + E` rounds to `time`
/// ties the split with the children's: a split is made above a branch only
/// where it precedes them, so a tie leaves the branch and goes down. Here the
/// fifth row reaches a branch whose children share its time.
#[test]
fn a_split_time_that_only_ties_the_childrens_does_not_split_above() {
    let big = 1e17;
    for seed in [0u64, 1, 2, 3, 11, 99] {
        let mut m = AmfClassifier::new(AmfClassifierCfg {
            seed,
            ..cfg(3, 2, 1)
        })
        .unwrap();
        for (x, y) in [
            ([0.0, 0.0, 0.0], 0.0),
            ([big, 0.0, big], 0.0),
            ([0.0, 1.0, 0.0], 1.0),
            ([big, 1.0, 0.0], 0.0),
            ([0.0, 1.0, big], 0.0),
        ] {
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        let t = &m.trees[0].nodes;
        assert_eq!(t.len(), 7, "seed {seed}");
        assert_eq!((t[2].left, t[2].right), (3, 4), "seed {seed}");
        assert_eq!((t[3].left, t[3].right), (5, 6), "seed {seed}");
    }
}
