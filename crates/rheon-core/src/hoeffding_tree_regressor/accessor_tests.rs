//! What the model reports of itself, what a read withholds, what a step
//! moves, and what a load refuses.

use super::*;
use crate::{Extra, OnlineModel, Reason};

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*s >> 11) as f64 / (1u64 << 53) as f64
}

fn cfg() -> HoeffdingTreeRegressorCfg {
    HoeffdingTreeRegressorCfg {
        n_features: 2,
        n_targets: 2,
        grace_period: 50.0,
        leaf_prediction: RegLeafPrediction::Mean,
        ..Default::default()
    }
}

fn row(s: &mut u64) -> ([f64; 2], f64) {
    let x = [lcg(s), lcg(s)];
    let y = 10.0 * f64::from(u8::from(x[0] > 0.5)) + lcg(s);
    (x, y)
}

/// `n` rows of weight `w`, the second target present on every other one.
fn grown(c: HoeffdingTreeRegressorCfg, n: usize, w: f64) -> HoeffdingTreeRegressor {
    let mut m = HoeffdingTreeRegressor::new(c).unwrap();
    let mut s = 5u64;
    for i in 0..n {
        let (x, y) = row(&mut s);
        m.step(&x, &[Some(y), (i % 2 == 0).then_some(-y)], 1.0, w);
    }
    m
}

fn bytes(m: &HoeffdingTreeRegressor) -> Vec<u8> {
    rmp_serde::to_vec_named(&m.state()).unwrap()
}

#[test]
fn a_new_model_reports_its_configuration_and_two_roots() {
    let c = HoeffdingTreeRegressorCfg {
        n_features: 3,
        ..cfg()
    };
    let m = HoeffdingTreeRegressor::new(c.clone()).unwrap();
    assert_eq!(m.cfg(), &c);
    assert_eq!((m.n_features(), m.n_targets()), (3, 2));
    assert_eq!((m.n_nodes(), m.n_active_leaves(0), m.n_eff()), (2, 1, 0.0));
    // Two trees of one leaf each, which have seen no row: each 40 bytes of
    // header and 51 of the leaf.
    assert_eq!(m.state_bytes(), 182);
}

#[test]
fn a_grown_model_counts_every_node_and_every_active_leaf() {
    let m = grown(cfg(), 600, 1.0);
    let leaves = m.n_leaves(0) + m.n_leaves(1);
    assert!(leaves >= 4, "{leaves}");
    // A full binary tree of `l` leaves has `l - 1` branches.
    assert_eq!(m.n_nodes(), 2 * leaves - 2);
    assert_eq!(m.n_active_leaves(0), m.n_leaves(0));
    assert!(m.state_bytes() > reg_struct_bytes(leaves, leaves - 2));
    assert_eq!(m.n_eff(), 600.0);
    let mut weights = vec![-1.0];
    assert!(m.target_n_eff_into(&mut weights));
    assert_eq!(weights, [600.0, 300.0]);
}

/// The weight a row reports is the weight before it, on the step that learns
/// as it walks and on the step that reads first, and a row of weight 3 counts
/// `9` of squared weight.
#[test]
fn a_step_adds_the_rows_weight() {
    for levels in [vec![], vec![0.9]] {
        let c = HoeffdingTreeRegressorCfg {
            leaf_interval: levels.clone(),
            leaf_quantiles: (!levels.is_empty()).then(Default::default),
            ..cfg()
        };
        let mut m = HoeffdingTreeRegressor::new(c).unwrap();
        for i in 0..4 {
            let out = m.step(&[0.1, 0.2], &[Some(1.0), Some(2.0)], 1.0, 3.0);
            assert_eq!(out.n_eff, 3.0 * f64::from(i), "{levels:?}");
        }
        assert_eq!(m.n_eff(), 12.0, "{levels:?}");
        assert_eq!(m.trees[0].leaves[0].stats_w2, 36.0, "{levels:?}");
    }
}

/// A row of weight 0 moves no byte of the state, with intervals and without.
#[test]
fn a_zero_weight_row_leaves_the_state_alone() {
    for levels in [vec![], vec![0.9]] {
        let c = HoeffdingTreeRegressorCfg {
            leaf_interval: levels.clone(),
            leaf_quantiles: (!levels.is_empty()).then(Default::default),
            ..cfg()
        };
        let mut m = grown(c, 200, 1.0);
        let before = bytes(&m);
        let out = m.step(&[0.9, 0.2], &[Some(100.0), Some(100.0)], 1.0, 0.0);
        assert!(out.pred[0].is_finite(), "{levels:?}");
        assert_eq!(bytes(&m), before, "{levels:?}");
    }
}

/// A read is the step's prediction: `predict`, `predict_with_floor` and the
/// intervals' read alike.
#[test]
fn a_read_is_what_the_next_row_is_told() {
    for levels in [vec![], vec![0.5, 0.9]] {
        let c = HoeffdingTreeRegressorCfg {
            leaf_interval: levels.clone(),
            leaf_quantiles: (!levels.is_empty()).then(Default::default),
            ..cfg()
        };
        let mut m = grown(c, 600, 1.0);
        let x = [0.75, 0.5];
        let read = m.predict(&x, 1.0);
        assert!(read.pred[0] > 9.0 && read.pred[1] < -9.0, "{read:?}");
        assert_eq!(read.n_eff, 600.0);
        let floored = m.predict_with_floor(&x, &[None, None], 1.0, 0.0);
        assert_eq!(floored.pred, read.pred);
        // Target 1 has seen 300 rows.
        let floored = m.predict_with_floor(&x, &[None, None], 1.0, 400.0);
        assert!(floored.pred[0] == read.pred[0] && floored.pred[1].is_nan());
        assert_eq!(m.cfg().min_weight, 0.0);
        let step = m.step(&x, &[None, None], 1.0, 1.0);
        assert_eq!(step.pred, read.pred);
        assert_eq!(step.extra, read.extra);
    }
}

/// Below `min_weight` a target is withheld, and at it, it is not. Its
/// intervals are withheld with it.
#[test]
fn a_target_is_read_from_its_min_weight_on() {
    for (min_weight, ready) in [(300.0, true), (300.5, false)] {
        let c = HoeffdingTreeRegressorCfg {
            min_weight,
            leaf_interval: vec![0.5, 0.8, 0.9],
            leaf_quantiles: Some(Default::default()),
            ..cfg()
        };
        let m = grown(c, 600, 1.0);
        let x = [0.75, 0.5];
        let read = m.predict(&x, 1.0);
        assert!(read.pred[0].is_finite());
        assert_eq!(read.pred[1].is_finite(), ready, "{min_weight}");
        let Some(Extra::LeafInterval { values }) = read.extra else {
            panic!("intervals: {:?}", read.extra);
        };
        // Two targets, three coverages, two bounds each.
        assert_eq!(values.len(), 12);
        assert!(values[..6].iter().all(|v| v.is_finite()), "{values:?}");
        assert_eq!(values[6..].iter().all(|v| v.is_finite()), ready);
        assert_eq!(values[6..].iter().all(|v| v.is_nan()), !ready);
        assert_eq!(m.predict_scales(&x)[1].is_finite(), ready);
        let (pred, lo, hi) = m.predict_interval(&x, 0.9)[1];
        assert_eq!(pred.is_finite(), ready);
        assert_eq!(lo < hi, ready);
        // Without intervals: the other read, and the step that learns as
        // it walks.
        let c = HoeffdingTreeRegressorCfg {
            min_weight,
            ..cfg()
        };
        let mut plain = grown(c, 600, 1.0);
        let read = plain.predict(&x, 1.0);
        assert_eq!(read.pred[1].is_finite(), ready, "{min_weight}");
        let step = plain.step(&x, &[Some(1.0), Some(1.0)], 1.0, 1.0);
        assert!(step.pred[0].is_finite());
        assert_eq!(step.pred[1].is_finite(), ready, "{min_weight}");
    }
}

#[test]
fn a_read_of_an_unusable_row_or_coverage_is_nothing() {
    let c = HoeffdingTreeRegressorCfg {
        leaf_quantiles: Some(Default::default()),
        ..cfg()
    };
    let m = grown(c, 600, 1.0);
    let nothing = |v: &[(f64, f64, f64)]| {
        v.len() == 2
            && v.iter()
                .all(|t| t.0.is_nan() && t.1.is_nan() && t.2.is_nan())
    };
    let good = [0.75, 0.5];
    let (pred, lo, hi) = m.predict_interval(&good, 0.9)[0];
    assert!(lo < hi && pred.is_finite(), "{pred} {lo} {hi}");
    for coverage in [0.0, 1.0, -0.1, f64::NAN] {
        assert!(nothing(&m.predict_interval(&good, coverage)), "{coverage}");
    }
    for x in [&[0.75][..], &[0.75, f64::NAN]] {
        assert!(nothing(&m.predict_interval(x, 0.9)), "{x:?}");
        let scales = m.predict_scales(x);
        assert!(
            scales.len() == 2 && scales.iter().all(|s| s.is_nan()),
            "{x:?}"
        );
    }
    // A longer row is read by its first features.
    let long = [0.75, 0.5, 9.0];
    assert_eq!(
        m.predict_interval(&long, 0.9),
        m.predict_interval(&good, 0.9)
    );
    assert_eq!(m.predict_scales(&long), m.predict_scales(&good));
    assert!(m.predict_scales(&good).iter().all(|s| *s > 0.0));
}

/// A withheld prediction says why: no row yet, or no leaf that has rows.
#[test]
fn a_null_names_its_reason() {
    let mut m = HoeffdingTreeRegressor::new(cfg()).unwrap();
    let first = m.step(&[0.1, 0.2], &[Some(1.0), None], 1.0, 1.0);
    assert_eq!(first.withheld, Reason::WarmRows);
    let second = m.step(&[0.1, 0.2], &[Some(1.0), None], 1.0, 1.0);
    assert!(second.pred[0] == 1.0 && second.pred[1].is_nan());
    assert_eq!(second.withheld, Reason::NotIdentified);
}

#[test]
fn a_new_state_cap_is_the_configurations() {
    let mut m = grown(cfg(), 10, 1.0);
    m.set_state_cap(Some(123_456));
    assert_eq!(m.cfg().max_state_bytes, Some(123_456));
}

/// Each way a tree's shape can be wrong, one at a time, is refused.
#[test]
fn a_tree_of_the_wrong_shape_is_refused() {
    let c = HoeffdingTreeRegressorCfg {
        n_targets: 1,
        max_depth: Some(4),
        ..cfg()
    };
    let cap = c.per_tree_cap();
    let mut m = HoeffdingTreeRegressor::new(c.clone()).unwrap();
    let mut s = 5u64;
    // The first split, with the children's radii pending.
    while m.n_leaves(0) == 1 {
        let (x, y) = row(&mut s);
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    let tree = m.trees[0].clone();
    assert!(tree.has_shape(&c, cap));
    assert!(tree.leaves.iter().all(|l| l.pending_radii.len() == 2));
    let observed = {
        let mut seen = m.clone();
        for _ in 0..20 {
            let (x, y) = row(&mut s);
            seen.step(&x, &[Some(y)], 1.0, 1.0);
        }
        seen.trees[0].clone()
    };
    assert!(observed.has_shape(&c, cap));
    let obs = observed.leaves[0].obs.clone().expect("observers");

    type Break<'a> = &'a dyn Fn(&mut RegTree);
    let breaks: [(&str, Break); 14] = [
        ("a negative target weight", &|t| t.target_weight = -1.0),
        ("an infinite target weight", &|t| {
            t.target_weight = f64::INFINITY
        }),
        ("rows without squared weight", &|t| {
            t.leaves[0].stats_w2 = 0.0
        }),
        ("a negative schedule", &|t| {
            t.leaves[0].last_split_attempt = -1.0
        }),
        ("a negative squared schedule", &|t| {
            t.leaves[0].last_split_attempt_w2 = -1.0
        }),
        ("active and capped", &|t| t.leaves[0].capped = true),
        ("an inactive leaf with radii", &|t| {
            t.leaves[0].active = false
        }),
        ("an inactive leaf with observers", &|t| {
            t.leaves[0].active = false;
            t.leaves[0].pending_radii.clear();
            t.leaves[0].obs = Some(obs.clone());
        }),
        ("observers and pending radii", &|t| {
            t.leaves[0].obs = Some(obs.clone())
        }),
        ("one pending radius for two features", &|t| {
            t.leaves[0].pending_radii.truncate(1)
        }),
        ("a negative pending radius", &|t| {
            t.leaves[0].pending_radii[0] = -1.0
        }),
        ("observers of one feature", &|t| {
            t.leaves[0].pending_radii.clear();
            t.leaves[0].obs = Some(obs[..1].to_vec());
        }),
        ("observers that do not adapt", &|t| {
            t.leaves[0].pending_radii.clear();
            t.leaves[0].obs = Some(vec![QoObserver::default(); 2]);
        }),
        ("a leaf too many", &|t| t.leaves.push(t.leaves[0].clone())),
    ];
    for (what, broken) in breaks {
        let mut t = tree.clone();
        broken(&mut t);
        assert!(!t.has_shape(&c, cap), "{what}");
    }
    // A radius given: the observers do not adapt, and no radius is pending.
    let fixed = HoeffdingTreeRegressorCfg {
        radius: Some(0.1),
        ..c.clone()
    };
    let mut t = HoeffdingTreeRegressor::new(fixed.clone()).unwrap().trees[0].clone();
    assert!(t.has_shape(&fixed, cap));
    t.leaves[0].pending_radii = vec![0.5, 0.5];
    assert!(!t.has_shape(&fixed, cap), "radii under a fixed radius");
}

/// A load checks the model around its trees too, and `is_sound` the
/// configuration.
#[test]
fn a_load_of_a_damaged_model_is_refused() {
    let m = grown(cfg(), 100, 1.0);
    assert!(m.is_sound());
    assert!(HoeffdingTreeRegressor::restore(&m.state()).is_ok());
    type Break = fn(&mut HoeffdingTreeRegressor);
    let breaks: [(&str, Break); 4] = [
        ("a negative weight", |m| m.w_sum = -1.0),
        ("an infinite weight", |m| m.w_sum = f64::INFINITY),
        ("a tree too few", |m| {
            m.trees.pop();
        }),
        ("a broken tree", |m| m.trees[1].target_weight = -1.0),
    ];
    for (what, broken) in breaks {
        let mut bad = m.clone();
        broken(&mut bad);
        assert!(
            HoeffdingTreeRegressor::restore(&bad.state()).is_err(),
            "{what}"
        );
        assert!(!bad.is_sound(), "{what}");
    }
    let mut bad = m.clone();
    bad.cfg.delta = 2.0;
    assert!(!bad.is_sound(), "a setting out of range");
}

/// A state of the current schema keeps each leaf's squared weight as saved.
#[test]
fn a_current_state_loads_as_saved() {
    let m = grown(cfg(), 100, 3.0);
    let back = HoeffdingTreeRegressor::restore(&m.state()).unwrap();
    assert_eq!(bytes(&back), bytes(&m));
}

/// A state of schema 72 counted its schedule over a leaf's whole weight, the
/// parent's share included: it loads with the share the observers saw, and
/// each row of it one count.
#[test]
fn a_schema_72_schedule_moves_onto_the_observers_rows() {
    let mut m = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
        n_targets: 1,
        max_depth: Some(1),
        ..cfg()
    })
    .unwrap();
    let mut s = 5u64;
    while m.n_leaves(0) == 1 {
        let (x, y) = row(&mut s);
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    // A leaf of 30 rows from its parent and 8 of its own, the observers'.
    let mut obs = vec![QoObserver::default(); 2];
    for i in 0..8 {
        obs[0].update(f64::from(i), 1.0, 1.0, 1.0, 32);
    }
    let seen = m.trees[0].leaves[0].clone();
    for (at, obs, moved) in [
        (34.0, obs.clone(), 4.0),
        (34.0, vec![QoObserver::default(); 2], 0.0),
    ] {
        let mut old = m.clone();
        old.cfg.radius = Some(1.0);
        old.cfg.max_depth = None;
        let leaf = &mut old.trees[0].leaves[0];
        *leaf = seen.clone();
        leaf.stats = TargetVar {
            n: 38.0,
            mean: 1.0,
            s: 0.0,
        };
        leaf.stats_w2 = 38.0;
        leaf.active = true;
        leaf.pending_radii.clear();
        leaf.obs = Some(obs);
        leaf.last_split_attempt = at;
        leaf.last_split_attempt_w2 = 0.0;
        let state = State {
            schema_version: 72,
            model: old.state().model,
        };
        let back = HoeffdingTreeRegressor::restore(&state).unwrap();
        let leaf = &back.trees[0].leaves[0];
        assert_eq!(
            (leaf.last_split_attempt, leaf.last_split_attempt_w2),
            (moved, moved)
        );
    }
}

/// Both ways through a step cut at the same weight: the smallest one a row
/// learns with teaches the tree with intervals as without.
#[test]
fn the_smallest_learning_weight_is_learned_with_intervals_as_without() {
    for levels in [vec![], vec![0.9]] {
        let c = HoeffdingTreeRegressorCfg {
            leaf_interval: levels.clone(),
            leaf_quantiles: (!levels.is_empty()).then(Default::default),
            ..cfg()
        };
        let mut m = HoeffdingTreeRegressor::new(c).unwrap();
        m.step(&[0.1, 0.2], &[Some(1.0), Some(2.0)], 1.0, f64::MIN_POSITIVE);
        assert_eq!(m.n_eff(), f64::MIN_POSITIVE, "{levels:?}");
        assert_eq!(m.trees[0].leaves[0].stats.n, f64::MIN_POSITIVE);
    }
}
