//! The regressor's forests held to their definitions: the settings refused,
//! the running means and spreads under overflow, the shape a restored state
//! must have, the notices its byte cap raises and the rows it refuses.

use super::*;
use crate::model::Reason;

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

fn cfg(n_features: usize, n_targets: usize, n_estimators: usize) -> AmfRegressorCfg {
    AmfRegressorCfg {
        n_features,
        n_targets,
        n_estimators,
        seed: 17,
        ..Default::default()
    }
}

fn learned(c: AmfRegressorCfg, rows: usize) -> AmfRegressor {
    let mut m = AmfRegressor::new(c).unwrap();
    let (k, t) = (m.cfg.n_features, m.cfg.n_targets);
    let mut rng = Lcg(42);
    for _ in 0..rows {
        let x: Vec<f64> = (0..k).map(|_| rng.next_u01()).collect();
        let y: Vec<Option<f64>> = (0..t)
            .map(|j| Some(x.iter().sum::<f64>() + j as f64 + rng.next_u01()))
            .collect();
        m.step(&x, &y, 1.0, 1.0);
    }
    m
}

#[test]
fn a_model_without_a_feature_target_or_tree_has_no_nodes() {
    assert!(cfg(1, 1, 1).effective_max_nodes() > 0);
    assert_eq!(cfg(0, 1, 1).effective_max_nodes(), 0);
    assert_eq!(cfg(1, 0, 1).effective_max_nodes(), 0);
    assert_eq!(cfg(1, 1, 0).effective_max_nodes(), 0);
}

/// A model already refused for having no target is not also told its cap is
/// too small for one, and a cap of one byte below one root a tree is
/// refused where there is a target to need it for.
#[test]
fn the_cap_is_measured_only_for_a_model_that_has_a_feature_target_and_tree() {
    let least = cfg(2, 2, 3).min_state_bytes();
    let at = |c: AmfRegressorCfg, cap| AmfRegressorCfg {
        max_state_bytes: Some(cap),
        ..c
    };
    assert!(at(cfg(2, 2, 3), least).validate().is_ok());
    let e = at(cfg(2, 2, 3), least - 1).validate().unwrap_err();
    assert!(e.contains("is below"), "{e}");
    let e = at(cfg(2, 0, 3), 1).validate().unwrap_err();
    assert!(e.contains("at least one target"), "{e}");
    assert!(!e.contains("is below"), "{e}");
}

/// The node mean is a running weighted mean; where the step between a mean
/// and a value overflows, it is the mixture of the two.
#[test]
fn a_node_mean_that_overflows_its_step_is_the_weighted_mixture() {
    let c = cfg(1, 1, 1);
    let m = f64::MAX;
    let mut node = AmfRegNode::new_leaf(NO_NODE, 0.0, 1);
    node.w_sum = 3.0;
    node.mean = -0.75 * m;
    node.update_downwards(&[0.0], m, 1.0, 0.0, &c);
    // -0.75 m over 3 and m over 1: (-2.25 + 1) m / 4.
    let want = -0.3125;
    assert!((node.mean / m - want).abs() < 1e-15, "{}", node.mean / m);
    assert_eq!(node.w_sum, 4.0);
}

/// The target's running mean is the same mixture, and a spread the step
/// overflows is held at the largest double.
#[test]
fn a_target_mean_that_overflows_its_step_is_the_weighted_mixture() {
    let m = f64::MAX;
    let mut t = AmfRegTarget::new(&cfg(1, 1, 1));
    t.labeled_weight = 4.0;
    t.y_mean = -0.75 * m;
    t.update_scale(m, 1.0);
    // ratio 1/4: -0.75 m over 3/4 and m over 1/4.
    let want = -0.3125;
    assert!((t.y_mean / m - want).abs() < 1e-15, "{}", t.y_mean / m);
    assert_eq!(t.y_ss, f64::MAX);
}

/// The spread is kept only for a positive finite weight.
#[test]
fn a_target_weight_that_is_not_positive_and_finite_moves_no_scale() {
    for bad in [0.0, f64::INFINITY] {
        let mut t = AmfRegTarget::new(&cfg(1, 1, 1));
        t.labeled_weight = bad;
        t.y_mean = 1.0;
        t.y_ss = 2.0;
        t.update_scale(5.0, 1.0);
        assert_eq!((t.y_mean, t.y_ss), (1.0, 2.0), "{bad}");
    }
}

fn three_node_forest() -> (AmfRegressor, AmfRegressorCfg) {
    let c = cfg(2, 1, 1);
    let mut m = AmfRegressor::new(c.clone()).unwrap();
    m.step(&[0.0, 0.0], &[Some(0.0)], 1.0, 1.0);
    m.step(&[1.0, 1.0], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(m.targets[0].trees[0].nodes.len(), 3);
    (m, c)
}

#[test]
fn a_shape_that_breaks_an_invariant_is_refused() {
    let (m, c) = three_node_forest();
    let tree = &m.targets[0].trees[0];
    assert!(tree.has_shape(&c));

    type Break = (&'static str, fn(&mut AmfRegTree));
    let breaks: [Break; 19] = [
        ("root time", |t| t.nodes[0].time = 0.5),
        ("root parent", |t| t.nodes[0].parent = 1),
        ("infinite child time", |t| {
            t.nodes[1].time = f64::INFINITY;
            t.nodes[2].time = f64::INFINITY;
        }),
        ("threshold", |t| t.nodes[1].threshold = f64::NAN),
        ("weight nan", |t| t.nodes[1].w_sum = f64::NAN),
        ("weight below 0", |t| t.nodes[1].w_sum = -1.0),
        ("mean", |t| t.nodes[1].mean = f64::NAN),
        ("log weight", |t| t.nodes[1].log_weight = f64::INFINITY),
        ("tree weight", |t| {
            t.nodes[1].log_weight_tree = f64::INFINITY
        }),
        ("box_min length", |t| t.nodes[1].box_min.push(0.0)),
        ("box_max length", |t| t.nodes[1].box_max.push(2.0)),
        ("box_min nan", |t| t.nodes[1].box_min[0] = f64::NAN),
        ("inverted box", |t| {
            t.nodes[1].box_min[0] = 2.0;
            t.nodes[1].box_max[0] = 1.0;
        }),
        ("leaf with a child", |t| t.nodes[1].left = 2),
        ("right out of range", |t| t.nodes[0].right = 99),
        ("left out of range", |t| t.nodes[0].left = 99),
        ("child's parent", |t| t.nodes[2].parent = 1),
        ("children's times differ", |t| t.nodes[2].time += 1.0),
        ("feature out of range", |t| t.nodes[0].feature = 9),
    ];
    for (name, make) in breaks {
        let mut bad = tree.clone();
        make(&mut bad);
        assert!(!bad.has_shape(&c), "{name}");
    }
    let mut bad = tree.clone();
    bad.nodes[1].time = -0.5;
    bad.nodes[2].time = -0.5;
    assert!(!bad.has_shape(&c), "a child below its parent");
}

#[test]
fn equal_split_times_and_an_empty_nodes_box_are_not_damage() {
    let (m, c) = three_node_forest();
    let mut flat = m.targets[0].trees[0].clone();
    for n in &mut flat.nodes {
        n.time = 0.0;
    }
    assert!(flat.has_shape(&c));
    let mut empty = AmfRegTree::new(&c);
    empty.nodes[0].box_min = vec![1.0, 1.0];
    empty.nodes[0].box_max = vec![0.0, 0.0];
    assert!(empty.has_shape(&c));
    let limited = AmfRegressorCfg {
        max_nodes: Some(1),
        ..c
    };
    assert!(!m.targets[0].trees[0].has_shape(&limited));
}

#[test]
fn a_forest_of_negative_or_non_finite_weight_is_not_sound() {
    let (m, _) = three_node_forest();
    assert!(m.sound());
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        let mut w = m.clone();
        w.w_sum = bad;
        assert!(!w.sound(), "{bad}");
    }
}

#[test]
fn a_model_counts_its_features_targets_trees_and_outputs() {
    let m = AmfRegressor::new(cfg(3, 2, 4)).unwrap();
    assert_eq!(m.n_features(), 3);
    assert_eq!(m.n_targets(), 2);
    assert_eq!(m.n_outputs(), 2);
    assert_eq!(m.n_estimators(), 4);
    assert_eq!(OnlineModel::n_features(&m), 3);
    assert_eq!(OnlineModel::n_targets(&m), 2);
    assert_eq!(OnlineModel::n_outputs(&m), 2);
    let mut w = vec![9.0];
    assert!(m.target_n_eff_into(&mut w));
    assert_eq!(w, vec![0.0, 0.0]);
    assert_eq!(m.grown_bytes(), Some(m.state_bytes()));
    assert!(m.state_bytes() > 1);
}

/// Where no tree has learned, though the target holds weight, the row has no
/// prediction and says why.
#[test]
fn a_forest_of_empty_trees_predicts_nothing() {
    let mut m = AmfRegressor::new(cfg(1, 1, 2)).unwrap();
    m.w_sum = 1.0;
    m.targets[0].labeled_weight = 1.0;
    let p = m.predict(&[0.0], 1.0);
    assert!(p.pred[0].is_nan());
    assert_eq!(p.withheld, Reason::NotIdentified);
}

/// The first row is warm-up; once rows with no target have come, the target
/// is not identified.
#[test]
fn a_null_names_warm_up_before_any_row_and_no_target_after() {
    let mut m = AmfRegressor::new(cfg(1, 1, 1)).unwrap();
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
fn the_floor_is_a_target_weight_reached_at_equality() {
    let c = AmfRegressorCfg {
        min_weight: 2.0,
        ..cfg(1, 1, 1)
    };
    let mut m = AmfRegressor::new(c).unwrap();
    m.step(&[0.0], &[Some(1.0)], 1.0, 1.0);
    assert!(m.predict(&[0.0], 1.0).pred[0].is_nan());
    m.step(&[1.0], &[Some(2.0)], 1.0, 1.0);
    assert!(m.predict(&[0.0], 1.0).pred[0].is_finite());
}

#[test]
fn a_floor_passed_at_the_read_stands_in_for_the_models_own() {
    let c = AmfRegressorCfg {
        min_weight: 100.0,
        ..cfg(1, 1, 1)
    };
    let mut m = AmfRegressor::new(c).unwrap();
    m.step(&[0.0], &[Some(3.0)], 1.0, 1.0);
    let free = m.predict_with_floor(&[0.0], &[Some(3.0)], 1.0, 0.0);
    assert_eq!(free.pred, vec![3.0]);
    assert_eq!(m.cfg.min_weight, 100.0);
}

/// Everything about a row that is not usable is refused: the answer is all
/// null, over what an earlier row left in the buffer, and the forest is
/// untouched.
#[test]
fn a_row_the_model_cannot_use_is_refused_without_learning() {
    let m = learned(cfg(2, 2, 2), 20);
    let good: &[f64] = &[0.5, 0.5];
    let y: &[Option<f64>] = &[Some(1.0), Some(2.0)];
    #[allow(clippy::type_complexity)]
    let bad: [(&str, &[f64], &[Option<f64>], f64, f64); 7] = [
        ("x short", &[0.5], y, 1.0, 1.0),
        ("x nan", &[f64::NAN, 0.5], y, 1.0, 1.0),
        ("y short", good, &[Some(1.0)], 1.0, 1.0),
        ("clock nan", good, y, f64::NAN, 1.0),
        ("clock back", good, y, -1.0, 1.0),
        ("weight nan", good, y, 1.0, f64::NAN),
        ("weight below 0", good, y, 1.0, -1.0),
    ];
    let stale = || Step {
        pred: vec![7.0, 7.0],
        n_eff: -3.0,
        ..Step::default()
    };
    for (name, x, y, d, w) in bad {
        let mut t = m.clone();
        let mut out = stale();
        t.learn_into(x, y, d, w, &mut out);
        assert_eq!(out.pred.len(), 2, "{name}");
        assert!(
            out.pred.iter().all(|v| v.is_nan()),
            "{name}: {:?}",
            out.pred
        );
        assert_eq!(out.n_eff, m.n_eff(), "{name}");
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
        let mut out = stale();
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
    let mut m = AmfRegressor::new(cfg(1, 1, 1)).unwrap();
    m.step(&[0.0], &[Some(0.0)], 1.0, f64::MIN_POSITIVE / 2.0);
    assert_eq!(m.n_eff(), 0.0);
    m.step(&[0.0], &[Some(0.0)], 1.0, f64::MIN_POSITIVE);
    assert_eq!(m.n_eff(), f64::MIN_POSITIVE);
}

fn capped(c: &AmfRegressorCfg, nodes: u64) -> AmfRegressorCfg {
    let overhead = AMF_FOREST_HEADER_BYTES
        + AMF_REG_TARGET_HEADER_BYTES * c.n_targets as u64
        + AMF_TREE_HEADER_BYTES * (c.n_targets * c.n_estimators) as u64;
    AmfRegressorCfg {
        max_state_bytes: Some(overhead + amf_reg_node_bytes(c.n_features) * nodes),
        ..c.clone()
    }
}

/// A forest is at its cap where a tree is within two nodes of its share or
/// the forest has no room for two more.
#[test]
fn a_forest_is_at_its_cap_when_a_tree_or_the_whole_has_no_room_to_split() {
    let at = |nodes_per_tree: &[usize], cap_nodes: u64| {
        let c = capped(&cfg(1, 1, nodes_per_tree.len()), cap_nodes);
        let mut m = AmfRegressor::new(c).unwrap();
        for (t, &n) in m.targets[0].trees.iter_mut().zip(nodes_per_tree) {
            t.nodes = vec![t.nodes[0].clone(); n];
        }
        m.any_tree_at_cap()
    };
    assert!(!at(&[3], 5));
    assert!(at(&[3], 4));
    assert!(!at(&[4, 1], 12));
    assert!(at(&[5, 1], 12));
}

/// The notice is raised where the forest is first at its cap, and not again;
/// a cap set above the one held clears it only while the forest has room
/// under it.
#[test]
fn the_notice_is_raised_at_the_cap_and_cleared_only_by_a_larger_cap_with_room() {
    let c = capped(&cfg(2, 1, 3), 45);
    let mut m = AmfRegressor::new(c).unwrap();
    let share = m.cfg.effective_max_nodes();
    let node = amf_reg_node_bytes(2);
    let mut rng = Lcg(3);
    let mut warned_at = None;
    for row in 0..400 {
        let x = [rng.next_u01(), rng.next_u01()];
        m.step(&x, &[Some(x[0] - x[1])], 1.0, 1.0);
        let a_tree_is_full = m.targets[0].trees.iter().any(|t| t.nodes.len() + 2 > share);
        let forest_is_full = m.state_bytes() + 2 * node > m.cfg.cap();
        assert_eq!(
            m.state_warned(),
            a_tree_is_full || forest_is_full,
            "row {row}"
        );
        if m.state_warned() && warned_at.is_none() {
            warned_at = Some(row);
            assert_eq!(m.take_state_warning().map(|w| w.1), Some(m.cfg.cap()));
        }
    }
    assert!(warned_at.is_some());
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

    let mut fresh = AmfRegressor::new(cfg(2, 1, 3)).unwrap();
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
    let m = learned(cfg(2, 2, 3), 60);
    let least = m.cfg.min_state_bytes();
    assert!(m.total_nodes() > 6);
    assert_eq!(m.min_cap_now(), least);

    let mut ok = m.clone();
    ok.try_set_state_cap(Some(least)).unwrap();
    assert_eq!(ok.total_nodes(), 6);
    assert!(ok.sound());

    let mut no = m.clone();
    assert!(no.try_set_state_cap(Some(least - 1)).is_err());
    assert_eq!(no, m);
}

#[test]
fn applying_a_cap_clears_the_notice_only_where_there_is_room_under_it() {
    let mut m = learned(cfg(2, 1, 2), 60);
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
    let mut m = AmfRegressor::new(cfg(1, 1, 2)).unwrap();
    let mut rng = Lcg(8);
    for _ in 0..3 {
        let x = rng.next_u01();
        m.step(&[x], &[Some(x)], 1.0, 1.0);
    }
    let one = &mut m.targets[0].trees[1].nodes;
    one.truncate(1);
    one[0].is_leaf = true;
    one[0].left = NO_NODE;
    one[0].right = NO_NODE;
    let big = m.targets[0].trees[0].nodes.len();
    assert!(big >= 5, "{big}");
    // Room for one node past what is held and two bytes, not two nodes.
    let cap = m.state_bytes() + amf_reg_node_bytes(1) + 2;
    m.set_state_cap(Some(cap));
    assert!(m.cfg.effective_max_nodes() >= 3);
    m.step(&[5.0], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(m.targets[0].trees[1].nodes.len(), 1);
    assert!(m.state_bytes() <= cap);
}

/// The residual's prediction is the one the row's read already formed: a row
/// forms the forest mean once a target, and a second time only where the
/// `min_weight` floor left the read without it.
#[test]
fn a_learned_row_forms_the_forest_mean_once_a_target() {
    let means = || FOREST_MEANS.with(std::cell::Cell::get);
    let mut m = learned(cfg(2, 2, 3), 20);
    assert_eq!(m.cfg.step_scale, AmfStepScale::Residual);
    let before = means();
    m.step(&[0.5, 0.5], &[Some(1.0), Some(2.0)], 1.0, 1.0);
    assert_eq!(means() - before, 2);
    m.cfg.min_weight = 1e6;
    let before = means();
    m.step(&[0.5, 0.5], &[Some(1.0), Some(2.0)], 1.0, 1.0);
    assert_eq!(means() - before, 2);
}

/// A drawn time so small beside a node's that `time + E` rounds to it ties
/// the split with the children's, which does not split above them: a split
/// is made above a branch only where it precedes its children.
#[test]
fn a_split_time_that_only_ties_the_childrens_does_not_split_above() {
    let big = 1e17;
    for seed in [0u64, 1, 2, 3, 11, 99] {
        let three = 64 + 48 + 16 + 3 * amf_reg_node_bytes(3);
        let mut m = AmfRegressor::new(AmfRegressorCfg {
            seed,
            max_state_bytes: Some(three),
            ..cfg(3, 1, 1)
        })
        .unwrap();
        for x in [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [big, 0.0, big]] {
            m.step(&x, &[Some(0.0)], 1.0, 1.0);
        }
        assert_eq!(m.total_nodes(), 3, "seed {seed}");
        m.set_state_cap(Some(1 << 20));
        for x in [[big, 1.0, 0.0], [0.0, 1.0, big]] {
            m.step(&x, &[Some(0.0)], 1.0, 1.0);
        }
        let t = &m.targets[0].trees[0].nodes;
        assert_eq!(t.len(), 7, "seed {seed}");
        assert_eq!((t[2].left, t[2].right), (3, 4), "seed {seed}");
        assert_eq!((t[3].left, t[3].right), (5, 6), "seed {seed}");
    }
}

/// A target with no value on a row grows nothing, so it is the trees that
/// learn the row that answer the cap's notice: here one tree of a single
/// node, with room in the whole for not quite two more.
#[test]
fn a_row_of_one_target_raises_the_notice_where_the_forest_has_no_room() {
    let mut m = AmfRegressor::new(cfg(1, 2, 1)).unwrap();
    for i in 0..11 {
        m.step(&[f64::from(i)], &[Some(f64::from(i)), None], 1.0, 1.0);
    }
    assert_eq!(m.targets[0].trees[0].nodes.len(), 21);
    assert_eq!(m.targets[1].trees[0].nodes.len(), 1);
    assert_eq!(m.take_state_warning(), None);
    let cap = m.state_bytes() + 2 * amf_reg_node_bytes(1) - 1;
    m.set_state_cap(Some(cap));
    m.step(&[0.5], &[None, Some(1.0)], 1.0, 1.0);
    assert!(m.take_state_warning().is_some());
}
