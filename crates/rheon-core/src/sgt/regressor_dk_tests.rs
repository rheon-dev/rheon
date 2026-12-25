//! The regressor's refusals, caps, soundness, gates, counts, and what it
//! reports to the bank, each held to the rule it states.

use super::*;
use crate::model::{Extra, OnlineModel};

fn cfg(n_targets: usize) -> SgtRegressorCfg {
    SgtRegressorCfg {
        n_features: 2,
        n_targets,
        grace_period: 30.0,
        delta: 0.5,
        gamma: 0.0,
        ..Default::default()
    }
}

/// A two-target model that has split and learned a second target on fewer rows
/// than the first, so the labeled weights differ from `weight_sum`.
fn trained() -> SgtRegressor {
    let mut m = SgtRegressor::new(cfg(2)).unwrap();
    for i in 0..600 {
        let x = [(i as f64 * 0.7).sin(), (i as f64 * 0.3).cos()];
        let y = if x[0] > 0.0 { 5.0 } else { -5.0 };
        let y2 = (i % 3 != 0).then_some(if x[1] > 0.0 { 2.0 } else { -2.0 });
        m.step(&x, &[Some(y), y2], 1.0, 1.0);
    }
    assert!(m.n_splits() > 1);
    m
}

/// A refused row: its name, features, targets, clock step and weight.
type Case = (&'static str, Vec<f64>, Vec<Option<f64>>, f64, f64);

/// A `Step` holding what a refusal must overwrite.
fn junk() -> Step {
    Step {
        pred: vec![7.0; 9],
        n_eff: -3.0,
        extra: Some(Extra::Krls { n_atoms: 3.0 }),
        withheld: Reason::NotIdentified,
        target_n_eff: vec![-3.0],
        ..Default::default()
    }
}

/// A row refused reports a null a target, the model's weights before the row,
/// and no reason or extra of an earlier row.
fn assert_refused(out: &Step, m: &SgtRegressor, what: &str) {
    assert_eq!(out.pred.len(), m.cfg().n_targets, "{what}");
    assert!(
        out.pred.iter().all(|p| p.is_nan()),
        "{what}: {:?}",
        out.pred
    );
    assert_eq!(out.n_eff, m.n_eff(), "{what}");
    let held: Vec<f64> = m.targets.iter().map(|t| t.labeled_weight).collect();
    assert_eq!(out.target_n_eff, held, "{what}");
    assert_eq!(out.withheld, Reason::None, "{what}");
    assert!(out.extra.is_none(), "{what}");
}

/// Every way a row can be unusable on its own, as `(x, d_clock)`.
fn bad_reads() -> Vec<(&'static str, Vec<f64>, f64)> {
    vec![
        ("too many features", vec![0.1, 0.2, 0.3], 1.0),
        ("a NaN feature", vec![f64::NAN, 0.2], 1.0),
        ("a NaN clock step", vec![0.1, 0.2], f64::NAN),
        ("a negative clock step", vec![0.1, 0.2], -1.0),
    ]
}

#[test]
fn predict_into_refuses_each_unusable_row_alone_and_takes_a_zero_step() {
    let m = trained();
    for (what, x, d) in bad_reads() {
        let mut out = junk();
        m.predict_into(&x, d, &mut out);
        assert_refused(&out, &m, what);
    }
    let mut out = junk();
    m.predict_into(&[0.1, 0.2], 0.0, &mut out);
    assert!(out.pred.iter().all(|p| p.is_finite()), "{:?}", out.pred);
}

#[test]
fn learn_into_refuses_each_unusable_row_alone_and_leaves_the_model() {
    let m = trained();
    let y = vec![Some(1.0), Some(1.0)];
    let mut cases: Vec<Case> = bad_reads()
        .into_iter()
        .map(|(what, x, d)| (what, x, y.clone(), d, 1.0))
        .collect();
    let x = vec![0.1, 0.2];
    cases.push(("a target slot short", x.clone(), vec![Some(1.0)], 1.0, 1.0));
    cases.push((
        "a target slot more",
        x.clone(),
        vec![Some(1.0); 3],
        1.0,
        1.0,
    ));
    cases.push(("a NaN weight", x.clone(), y.clone(), 1.0, f64::NAN));
    cases.push(("a negative weight", x.clone(), y.clone(), 1.0, -1.0));
    for (what, x, y, d, w) in cases {
        let mut held = m.clone();
        let mut out = junk();
        held.learn_into(&x, &y, d, w, &mut out);
        assert_refused(&out, &m, what);
        assert_eq!(held, m, "{what}");
    }
    // A step of 0 is taken, and a row of weight 0 is predicted and teaches
    // nothing.
    let mut held = m.clone();
    let mut out = junk();
    held.learn_into(&x, &y, 1.0, 0.0, &mut out);
    assert!(out.pred.iter().all(|p| p.is_finite()), "{:?}", out.pred);
    assert_eq!(held, m);
    held.learn_into(&x, &y, 0.0, 1.0, &mut out);
    assert!(out.pred.iter().all(|p| p.is_finite()), "{:?}", out.pred);
    assert_eq!(held.n_eff(), m.n_eff() + 1.0);
}

/// A weight below the smallest normal double teaches nothing; that one does.
#[test]
fn the_smallest_weight_learned_is_the_smallest_normal_double() {
    let mut m = SgtRegressor::new(cfg(1)).unwrap();
    let mut out = Step::default();
    m.learn_into(
        &[0.0, 0.0],
        &[Some(1.0)],
        1.0,
        f64::MIN_POSITIVE / 2.0,
        &mut out,
    );
    assert_eq!((m.n_eff(), m.targets[0].labeled_weight), (0.0, 0.0));
    m.learn_into(&[0.0, 0.0], &[Some(1.0)], 1.0, f64::MIN_POSITIVE, &mut out);
    assert_eq!(m.n_eff(), f64::MIN_POSITIVE);
    assert_eq!(m.targets[0].labeled_weight, f64::MIN_POSITIVE);
}

#[test]
fn the_weights_of_the_rows_add_up() {
    let mut m = SgtRegressor::new(cfg(1)).unwrap();
    assert_eq!(m.n_eff(), 0.0);
    for w in [2.0, 3.0, 4.0] {
        m.step(&[0.0, 0.0], &[Some(1.0)], 1.0, w);
    }
    assert_eq!(m.n_eff(), 9.0);
}

/// A null on a target of no labeled row is named for the warm-up while no row
/// has come, and for want of identification once rows have.
#[test]
fn a_target_of_no_labeled_row_says_why_it_is_silent() {
    let mut m = SgtRegressor::new(cfg(2)).unwrap();
    let mut out = Step::default();
    m.predict_into(&[0.0, 0.0], 1.0, &mut out);
    assert_eq!((out.pred.len(), out.withheld), (2, Reason::WarmRows));
    m.learn_into(&[0.0, 0.0], &[Some(1.0), None], 1.0, 1.0, &mut out);
    m.predict_into(&[0.0, 0.0], 1.0, &mut out);
    assert_eq!(out.withheld, Reason::NotIdentified);
    assert!(out.pred[0].is_finite() && out.pred[1].is_nan());
}

#[test]
fn the_read_names_its_nulls_by_whether_rows_have_come() {
    let m = SgtRegressor::new(cfg(1)).unwrap();
    for (n_eff, reason) in [(0.0, Reason::WarmRows), (0.5, Reason::NotIdentified)] {
        let mut out = Step {
            pred: vec![f64::NAN],
            n_eff,
            ..Default::default()
        };
        m.name_nulls(&mut out);
        assert_eq!(out.withheld, reason, "{n_eff}");
    }
}

/// A target's `min_weight` is compared with its own labeled weight before the
/// row: below it the slot is null, at it the model predicts.
#[test]
fn a_target_predicts_from_its_min_weight_on() {
    let mut c = cfg(1);
    c.min_weight = 2.0;
    let mut m = SgtRegressor::new(c).unwrap();
    m.step(&[0.0, 0.0], &[Some(1.0)], 1.0, 1.0);
    assert!(m.predict(&[0.0, 0.0], 1.0).pred[0].is_nan());
    m.step(&[0.0, 0.0], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(m.predict(&[0.0, 0.0], 1.0).pred[0], 1.0);
}

#[test]
fn a_read_at_a_lower_floor_predicts_and_puts_the_floor_back() {
    let mut c = cfg(1);
    c.min_weight = 100.0;
    let mut m = SgtRegressor::new(c).unwrap();
    for _ in 0..3 {
        m.step(&[0.0, 0.0], &[Some(4.0)], 1.0, 1.0);
    }
    assert!(m.predict(&[0.0, 0.0], 1.0).pred[0].is_nan());
    let s = m.predict_with_floor(&[0.0, 0.0], &[None], 1.0, 0.0);
    assert_eq!(s.pred, [4.0]);
    assert_eq!(m.cfg().min_weight, 100.0);
}

#[test]
fn a_model_reports_its_config_shape_and_labeled_weights() {
    let mut c = cfg(3);
    c.n_features = 4;
    let mut m = SgtRegressor::new(c.clone()).unwrap();
    assert_eq!(*m.cfg(), c);
    assert_eq!((m.n_features(), m.n_targets(), m.n_outputs()), (4, 3, 3));
    assert_eq!(OnlineModel::n_features(&m), 4);
    assert_eq!(OnlineModel::n_targets(&m), 3);
    assert_eq!(OnlineModel::n_outputs(&m), 3);
    m.step(&[0.0; 4], &[Some(1.0), None, Some(2.0)], 1.0, 2.0);
    for trait_read in [false, true] {
        let mut got = vec![-1.0; 5];
        let held = if trait_read {
            OnlineModel::target_n_eff_into(&m, &mut got)
        } else {
            m.target_n_eff_into(&mut got)
        };
        assert!(held);
        assert_eq!(got, [2.0, 0.0, 2.0]);
    }
}

/// A new model has one leaf a target, all active, and no branch; a trained one
/// has one leaf more than branches in each tree and as many splits as
/// branches.
#[test]
fn the_tree_counts_add_over_the_targets() {
    let m = SgtRegressor::new(cfg(3)).unwrap();
    assert_eq!((m.total_leaves(), m.total_branches()), (3, 0));
    assert_eq!((m.n_splits(), m.active_leaves()), (0, 3));
    let m = trained();
    let splits = m.total_branches();
    assert!(splits > 1);
    assert_eq!(m.total_leaves(), splits + 2);
    assert_eq!(m.n_splits(), splits as u64);
    assert_eq!(m.active_leaves(), m.total_leaves());
}

/// The bytes are a header of 48, 8 a target, and each tree's own.
#[test]
fn the_state_bytes_are_the_header_and_the_trees() {
    for m in [SgtRegressor::new(cfg(3)).unwrap(), trained()] {
        let p = m.cfg().tree_params();
        let trees: u64 = m.targets.iter().map(|t| t.tree.state_bytes(p)).sum();
        assert_eq!(m.state_bytes(), 48 + 8 * m.cfg().n_targets as u64 + trees);
    }
}

/// A cap below what the structure needs is refused and nothing changes; the
/// least cap taken is the one reported.
#[test]
fn a_cap_is_taken_from_the_least_on_and_refused_below() {
    let mut m = trained();
    let before = m.clone();
    assert!(m.try_set_state_cap(Some(1)).is_err());
    assert_eq!(m, before);
    let least = m.min_cap_now();
    assert!(least > 1 && least < m.reserved_bytes(), "{least}");
    assert!(m.try_set_state_cap(Some(least - 1)).is_err());
    assert_eq!(m, before);
    m.try_set_state_cap(Some(least)).unwrap();
    assert!(m.reserved_bytes() <= least);
}

/// A restored state is sound only with weights that are finite and not below 0.
#[test]
fn a_weight_that_is_not_a_weight_is_not_sound() {
    let m = trained();
    assert!(m.sound());
    for bad in [-1.0, f64::INFINITY, f64::NAN] {
        let mut x = m.clone();
        x.w_sum = bad;
        assert!(!x.sound(), "w_sum {bad}");
        let mut x = m.clone();
        x.targets[1].labeled_weight = bad;
        assert!(!x.sound(), "labeled_weight {bad}");
    }
}

/// The bytes reported held are the reserve, against the cap, which the run's
/// cap replaces.
#[test]
fn the_bytes_held_are_the_reserve_under_the_cap_in_force() {
    let mut m = trained();
    let reserved = m.reserved_bytes();
    assert_eq!(m.held_state(), Some((reserved, m.cfg().cap())));
    assert_eq!(m.grown_bytes(), Some(reserved));
    let cap = (reserved + m.state_bytes()) / 2;
    assert!(cap < reserved);
    m.set_state_cap(Some(cap));
    assert_eq!(m.cfg().max_state_bytes, Some(cap));
    let reserved = m.reserved_bytes();
    assert!(reserved <= cap);
    assert_eq!(m.held_state(), Some((reserved, cap)));
    assert_eq!(m.grown_bytes(), Some(reserved));
}

/// A config of no target, or of no feature, or of fewer than two bins is
/// refused for that alone, not also for a cap measured against a model that
/// cannot be built.
#[test]
fn a_shape_no_model_has_is_refused_for_its_shape_alone() {
    let refusals = |f: fn(&mut SgtRegressorCfg)| {
        let mut c = cfg(1);
        c.max_state_bytes = Some(1);
        f(&mut c);
        c.validate().unwrap_err()
    };
    let floor = "active root leaf";
    assert!(refusals(|_| ()).contains(floor));
    for (what, f) in [
        ("targets", (|c| c.n_targets = 0) as fn(&mut SgtRegressorCfg)),
        ("feature", |c| c.n_features = 0),
        ("max_bins", |c| c.max_bins = 1),
    ] {
        let e = refusals(f);
        assert!(e.contains(what) && !e.contains(floor), "{e}");
    }
}
