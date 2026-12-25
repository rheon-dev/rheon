//! The classifier's sizes, settings and probabilities, held to what each tree
//! reserves and to the logistic and softmax of its trees' scores.

use super::*;
use crate::model::OnlineModel;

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

/// One tree's root: its structure, and its bins full; a header of 48 bytes,
/// one tree of two classes and one of each class above.
fn least(n_classes: usize) -> u64 {
    let trees = if n_classes == 2 { 1 } else { n_classes as u64 };
    let per_tree =
        sgt_tree_struct_bytes(2, 1, 0, n_classes > 2) + sgt_obs_reserve(2, 32, n_classes > 2);
    48 + trees * per_tree
}

#[test]
fn a_new_model_reserves_one_full_root_a_tree() {
    for n in [2, 3, 5] {
        let c = cfg(n);
        assert_eq!(c.min_state_bytes(), least(n), "{n}");
        let m = SgtClassifier::new(c).unwrap();
        assert_eq!(m.reserved_bytes(), least(n), "{n}");
    }
}

#[test]
fn a_config_past_its_range_is_refused() {
    let mut c = cfg(2);
    c.n_classes = 1;
    assert!(c.validate().unwrap_err().contains("2 classes"));
    let mut c = cfg(3);
    c.max_state_bytes = Some(least(3) - 1);
    assert!(c.validate().unwrap_err().contains("bytes"));
    c.max_state_bytes = Some(least(3));
    assert_eq!(c.validate(), Ok(()));
    assert!(SgtClassifier::new(cfg(1)).is_err());
}

/// Rows of class 1 above 0, class 0 below.
fn train(m: &mut SgtClassifier, rows: usize) {
    for i in 0..rows {
        let x = [(i as f64 * 0.7).sin(), (i as f64 * 0.3).cos()];
        let y = if x[0] > 0.0 { 1.0 } else { 0.0 };
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
}

#[test]
fn a_lower_cap_is_set_and_held() {
    let mut m = SgtClassifier::new(cfg(2)).unwrap();
    train(&mut m, 600);
    assert!(m.n_splits() > 0);
    let before = m.reserved_bytes();
    let held = m.state_bytes();
    let cap = (before + held) / 2;
    assert!(cap < before);
    m.try_set_state_cap(Some(cap)).unwrap();
    assert_eq!(m.cfg().max_state_bytes, Some(cap));
    assert!(m.reserved_bytes() <= cap);
    assert!(m.sound());
}

/// Before any attempt a new tree's score is `init_pred`, so two classes have
/// `p = sigmoid(init_pred)` and three are even.
#[test]
fn probabilities_are_the_logistic_or_softmax_of_the_scores() {
    let mut c = cfg(2);
    c.init_pred = 0.8;
    let mut m = SgtClassifier::new(c).unwrap();
    m.step(&[0.0, 0.0], &[Some(1.0)], 1.0, 1.0);
    let s = m.predict(&[0.0, 0.0], 1.0);
    let p = 1.0 / (1.0 + libm::exp(-0.8));
    assert_eq!((s.pred[0], s.pred.len()), (1.0, 3));
    assert!((s.pred[2] - p).abs() < 1e-15 && (s.pred[1] - (1.0 - p)).abs() < 1e-15);
    let mut m = SgtClassifier::new(cfg(3)).unwrap();
    m.step(&[0.0, 0.0], &[Some(2.0)], 1.0, 1.0);
    let s = m.predict(&[0.0, 0.0], 1.0);
    for i in 1..4 {
        assert!((s.pred[i] - 1.0 / 3.0).abs() < 1e-15, "{:?}", s.pred);
    }
}

#[test]
fn a_binary_model_learns_which_side_is_which() {
    let mut m = SgtClassifier::new(cfg(2)).unwrap();
    train(&mut m, 600);
    for (x, class) in [(0.9, 1.0), (-0.9, 0.0)] {
        let s = m.predict(&[x, 0.0], 1.0);
        assert_eq!(s.pred[0], class, "{:?}", s.pred);
        assert!(s.pred[1 + class as usize] > 0.5);
    }
}
