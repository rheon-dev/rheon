//! The classifier's refusals, the reasons it gives for a null, its gates, and
//! what it reports to the bank, each held to the rule it states.

use super::*;
use crate::model::{Extra, OnlineModel};

fn cfg(n_classes: usize) -> SgtClassifierCfg {
    SgtClassifierCfg {
        n_features: 2,
        n_classes,
        grace_period: 30.0,
        delta: 0.5,
        gamma: 0.0,
        ..Default::default()
    }
}

/// A model that has learned labeled rows, then unlabeled ones, so that
/// `weight_sum` and the labeled weight differ.
fn trained(n_classes: usize) -> SgtClassifier {
    let mut m = SgtClassifier::new(cfg(n_classes)).unwrap();
    for i in 0..300 {
        let x = [(i as f64 * 0.7).sin(), (i as f64 * 0.3).cos()];
        let y = if x[0] > 0.0 { 1.0 } else { 0.0 };
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    for _ in 0..5 {
        m.step(&[0.1, 0.1], &[None], 1.0, 1.0);
    }
    assert!(m.n_eff() > m.labeled_weight);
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

/// A row refused reports `1 + n_classes` nulls, the model's weights before the
/// row, and no reason or extra of an earlier row.
fn assert_refused(out: &Step, m: &SgtClassifier, n_classes: usize, what: &str) {
    assert_eq!(out.pred.len(), 1 + n_classes, "{what}");
    assert!(
        out.pred.iter().all(|p| p.is_nan()),
        "{what}: {:?}",
        out.pred
    );
    assert_eq!(out.n_eff, m.n_eff(), "{what}");
    assert_eq!(out.target_n_eff, [m.labeled_weight], "{what}");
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
    for n in [2, 3] {
        let m = trained(n);
        for (what, x, d) in bad_reads() {
            let mut out = junk();
            m.predict_into(&x, d, &mut out);
            assert_refused(&out, &m, n, what);
        }
        let mut out = junk();
        m.predict_into(&[0.1, 0.2], 0.0, &mut out);
        assert!(out.pred.iter().all(|p| p.is_finite()), "{:?}", out.pred);
    }
}

#[test]
fn learn_into_refuses_each_unusable_row_alone_and_leaves_the_model() {
    let n = 3;
    let m = trained(n);
    let good = |what: &'static str| (what, vec![0.1, 0.2], vec![Some(1.0)], 1.0, 1.0);
    let mut cases: Vec<Case> = bad_reads()
        .into_iter()
        .map(|(what, x, d)| (what, x, vec![Some(1.0)], d, 1.0))
        .collect();
    cases.push({
        let mut c = good("no target slot");
        c.2 = vec![];
        c
    });
    cases.push({
        let mut c = good("two target slots");
        c.2 = vec![Some(1.0), Some(1.0)];
        c
    });
    cases.push({
        let mut c = good("a NaN weight");
        c.4 = f64::NAN;
        c
    });
    cases.push({
        let mut c = good("a negative weight");
        c.4 = -1.0;
        c
    });
    for (what, x, y, d, w) in cases {
        let mut held = m.clone();
        let mut out = junk();
        held.learn_into(&x, &y, d, w, &mut out);
        assert_refused(&out, &m, n, what);
        assert_eq!(held, m, "{what}");
    }
    // A step of 0 is taken, and a row of weight 0 is predicted and teaches
    // nothing.
    let mut held = m.clone();
    let mut out = junk();
    held.learn_into(&[0.1, 0.2], &[Some(1.0)], 1.0, 0.0, &mut out);
    assert!(out.pred.iter().all(|p| p.is_finite()), "{:?}", out.pred);
    assert_eq!(held, m);
    held.learn_into(&[0.1, 0.2], &[Some(1.0)], 0.0, 1.0, &mut out);
    assert!(out.pred.iter().all(|p| p.is_finite()), "{:?}", out.pred);
    assert_eq!(held.n_eff(), m.n_eff() + 1.0);
}

/// A weight below the smallest normal double teaches nothing; that one does.
#[test]
fn the_smallest_weight_learned_is_the_smallest_normal_double() {
    let mut m = SgtClassifier::new(cfg(2)).unwrap();
    let mut out = Step::default();
    m.learn_into(
        &[0.0, 0.0],
        &[Some(1.0)],
        1.0,
        f64::MIN_POSITIVE / 2.0,
        &mut out,
    );
    assert_eq!((m.n_eff(), m.labeled_weight), (0.0, 0.0));
    m.learn_into(&[0.0, 0.0], &[Some(1.0)], 1.0, f64::MIN_POSITIVE, &mut out);
    assert_eq!(m.n_eff(), f64::MIN_POSITIVE);
    assert_eq!(m.labeled_weight, f64::MIN_POSITIVE);
}

#[test]
fn the_weights_of_the_rows_add_up() {
    let mut m = SgtClassifier::new(cfg(2)).unwrap();
    for w in [2.0, 3.0, 4.0] {
        m.step(&[0.0, 0.0], &[Some(1.0)], 1.0, w);
    }
    assert_eq!(m.n_eff(), 9.0);
}

/// Before any labeled row the reason is the warm-up while no row has come,
/// and want of identification once rows have.
#[test]
fn a_model_of_no_labeled_row_says_why_it_is_silent() {
    let mut m = SgtClassifier::new(cfg(3)).unwrap();
    let mut out = Step::default();
    m.predict_into(&[0.0, 0.0], 1.0, &mut out);
    assert_eq!((out.pred.len(), out.withheld), (4, Reason::WarmRows));
    assert!(out.pred.iter().all(|p| p.is_nan()));
    m.learn_into(&[0.0, 0.0], &[None], 1.0, 1.0, &mut out);
    m.predict_into(&[0.0, 0.0], 1.0, &mut out);
    assert_eq!((out.pred.len(), out.withheld), (4, Reason::NotIdentified));
}

#[test]
fn the_read_names_its_nulls_by_whether_rows_have_come() {
    let m = SgtClassifier::new(cfg(2)).unwrap();
    for (n_eff, reason) in [(0.0, Reason::WarmRows), (0.5, Reason::NotIdentified)] {
        let mut out = Step {
            pred: vec![f64::NAN; 3],
            n_eff,
            ..Default::default()
        };
        m.name_nulls(&mut out);
        assert_eq!(out.withheld, reason, "{n_eff}");
    }
}

/// `min_weight` is compared with the labeled weight before the row: below it
/// every slot is null, at it the model predicts.
#[test]
fn a_model_predicts_from_its_min_weight_on() {
    for n in [2, 3] {
        let mut c = cfg(n);
        c.min_weight = 2.0;
        let mut m = SgtClassifier::new(c).unwrap();
        m.step(&[0.0, 0.0], &[Some(1.0)], 1.0, 1.0);
        let s = m.predict(&[0.0, 0.0], 1.0);
        assert_eq!(s.pred.len(), 1 + n);
        assert!(s.pred.iter().all(|p| p.is_nan()), "{:?}", s.pred);
        m.step(&[0.0, 0.0], &[Some(1.0)], 1.0, 1.0);
        let s = m.predict(&[0.0, 0.0], 1.0);
        assert!(s.pred.iter().all(|p| p.is_finite()), "{:?}", s.pred);
    }
}

/// The class is the one of the largest probability, the earliest of the
/// classes on a tie.
#[test]
fn the_class_is_the_likeliest_and_the_first_of_a_tie() {
    let mut m = SgtClassifier::new(cfg(3)).unwrap();
    // One labeled row in the grace period: the three trees are as new, so
    // their probabilities are equal.
    m.step(&[0.0, 0.0], &[Some(2.0)], 1.0, 1.0);
    let s = m.predict(&[0.0, 0.0], 1.0);
    assert!(s.pred[1] == s.pred[2] && s.pred[2] == s.pred[3]);
    assert_eq!(s.pred[0], 0.0);
    for class in [1.0, 2.0] {
        let mut m = SgtClassifier::new(cfg(3)).unwrap();
        for _ in 0..90 {
            m.step(&[0.0, 0.0], &[Some(class)], 1.0, 1.0);
        }
        let s = m.predict(&[0.0, 0.0], 1.0);
        let top = 1 + class as usize;
        assert!((1..4).all(|i| i == top || s.pred[top] > s.pred[i]));
        assert_eq!(s.pred[0], class, "{:?}", s.pred);
    }
}

/// With rows of one class at one point, each tree's gradient and Hessian are
/// `g = p - [class is its own]` and `h = p (1 - p)` at the new trees' `p = 1/3`,
/// and the leaf's first step is `-g / (h + lambda_value)`: the probabilities
/// after the first grace period are the softmax of those three steps.
#[test]
fn three_classes_step_on_the_softmax_gradient_and_hessian() {
    let mut c = cfg(3);
    c.grace_period = 20.0;
    c.max_depth = Some(1);
    c.gamma = 1.0;
    let lambda = c.lambda_value;
    let mut m = SgtClassifier::new(c).unwrap();
    for _ in 0..20 {
        m.step(&[1.0, 1.0], &[Some(1.0)], 1.0, 1.0);
    }
    assert_eq!(m.n_node_updates(), 3);
    assert_eq!(m.n_splits(), 0);
    let p: f64 = 1.0 / 3.0;
    let h = p * (1.0 - p);
    let logits = [0.0, 1.0, 0.0].map(|own| -(p - own) / (h + lambda));
    let total: f64 = logits.iter().map(|&z: &f64| z.exp()).sum();
    let s = m.predict(&[1.0, 1.0], 1.0);
    for (i, z) in logits.iter().enumerate() {
        let want = z.exp() / total;
        assert!((s.pred[1 + i] - want).abs() < 1e-12, "{:?}", s.pred);
    }
}

#[test]
fn a_read_at_a_lower_floor_predicts_and_puts_the_floor_back() {
    let mut c = cfg(2);
    c.min_weight = 100.0;
    let mut m = SgtClassifier::new(c).unwrap();
    for _ in 0..3 {
        m.step(&[0.0, 0.0], &[Some(1.0)], 1.0, 1.0);
    }
    assert!(m.predict(&[0.0, 0.0], 1.0).pred[0].is_nan());
    let s = m.predict_with_floor(&[0.0, 0.0], &[None], 1.0, 0.0);
    assert_eq!(s.pred.len(), 3);
    assert!(s.pred.iter().all(|p| p.is_finite()), "{:?}", s.pred);
    assert_eq!(m.cfg().min_weight, 100.0);
}

#[test]
fn the_bank_reads_the_labeled_weight_and_the_shape() {
    let mut c = cfg(3);
    c.n_features = 3;
    let mut m = SgtClassifier::new(c).unwrap();
    m.step(&[0.0; 3], &[Some(1.0)], 1.0, 2.0);
    m.step(&[0.0; 3], &[None], 1.0, 1.0);
    let mut got = vec![-1.0];
    assert!(OnlineModel::target_n_eff_into(&m, &mut got));
    assert_eq!(got, [2.0]);
    assert_eq!(OnlineModel::n_targets(&m), 1);
    assert_eq!(OnlineModel::n_features(&m), 3);
    assert_eq!(OnlineModel::n_outputs(&m), 4);
}

/// The bytes reported held are the reserve, against the cap, which the run's
/// cap replaces.
#[test]
fn the_bytes_held_are_the_reserve_under_the_cap_in_force() {
    let mut m = trained(2);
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
