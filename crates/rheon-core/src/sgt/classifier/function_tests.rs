//! The logistic and the softmax against their definitions, what the classifier
//! reports of itself, and the labels and caps it takes.

use super::*;
use crate::Reason;
use crate::model::OnlineModel;

/// `1 / (1 + e^-z)`, by the form that cannot overflow on either side.
fn logistic(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        z.exp() / (1.0 + z.exp())
    }
}

#[test]
fn the_logistic_is_that_of_its_definition_to_the_ends_of_the_range() {
    for z in [
        -30.0, -5.0, -1.0, -0.1, -0.0, 0.0, 0.1, 1.0, 3.0, 30.0, 700.0, 709.0, 710.0, 1e9,
    ] {
        let (got, want) = (sigmoid(z), logistic(z));
        assert!(
            (got - want).abs() <= 4.0 * f64::EPSILON * want,
            "{z}: {got} {want}"
        );
    }
    assert_eq!(sigmoid(f64::INFINITY), 1.0);
    assert_eq!(sigmoid(f64::NEG_INFINITY), 0.0);
    assert_eq!(sigmoid(-1e9), 0.0);
    // The least value still served is above 0, as every logistic is.
    let least = sigmoid(-709.0);
    assert!(
        least > 0.0 && (least / (-709f64).exp() - 1.0).abs() < 1e-12,
        "{least}"
    );
}

fn softmax(z: &[f64]) -> Vec<f64> {
    let top = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = z.iter().map(|v| (v - top).exp()).collect();
    let sum: f64 = e.iter().sum();
    e.iter().map(|v| v / sum).collect()
}

fn softmaxed(z: &[f64]) -> Vec<f64> {
    let mut p = vec![0.0; z.len()];
    softmax_into(z, &mut p);
    p
}

#[test]
fn the_softmax_is_that_of_its_definition() {
    for z in [
        vec![0.3, -1.2, 2.0],
        vec![5.0, 5.0, 5.0],
        vec![900.0, 899.0, 0.0, -3.0],
        vec![-4000.0, -4001.0],
    ] {
        for (got, want) in softmaxed(&z).iter().zip(softmax(&z)) {
            assert!(
                (got - want).abs() <= 4.0 * f64::EPSILON,
                "{z:?}: {got} {want}"
            );
        }
    }
    // A share too small for a normal double is still above 0.
    let p = softmaxed(&[0.0, -745.0]);
    assert_eq!(p[0], 1.0);
    assert!(p[1] > 0.0, "{p:?}");
    // Logits that are no numbers leave the classes even.
    assert_eq!(softmaxed(&[f64::NAN; 4]), [0.25; 4]);
}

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

/// Three classes by the sign of the first feature and a band about 0, at
/// weight 2 a row.
fn grown(n_classes: usize) -> SgtClassifier {
    let mut m = SgtClassifier::new(cfg(n_classes)).unwrap();
    for i in 0..600 {
        let x = [(i as f64 * 0.7).sin(), (i as f64 * 0.3).cos()];
        let y = if x[0] > 0.3 {
            1.0
        } else if x[0] < -0.3 {
            0.0
        } else {
            (n_classes - 1) as f64
        };
        m.step(&x, &[Some(y)], 1.0, 2.0);
    }
    m
}

#[test]
fn a_model_reports_its_shape_its_weight_and_its_trees() {
    let m = grown(3);
    assert_eq!(*m.cfg(), cfg(3));
    assert_eq!((m.n_features(), m.n_targets(), m.n_outputs()), (2, 1, 4));
    assert_eq!(m.n_eff(), 1200.0);
    let mut got = vec![7.0, 8.0];
    assert!(m.target_n_eff_into(&mut got));
    assert_eq!(got, [1200.0]);
    // Every split adds one branch and one leaf to its tree.
    let splits = m.n_splits();
    assert!(splits > 1, "{splits}");
    assert_eq!(m.total_branches() as u64, splits);
    assert_eq!(m.total_leaves() as u64, splits + 3);
    let active: usize = m
        .trees
        .iter()
        .map(|t| t.leaves.iter().filter(|l| l.active).count())
        .sum();
    assert_eq!(m.active_leaves(), active);
    assert!(active > 1);
}

/// The bytes held: a header of 48, and each tree's header of 32, its root's
/// leaf of 171 bytes at two features, 203 under a softmax, and two empty
/// observers of 34.
#[test]
fn a_new_models_bytes_are_its_headers_and_roots() {
    let m = SgtClassifier::new(cfg(2)).unwrap();
    assert_eq!(m.state_bytes(), 48 + 32 + 171 + 68);
    assert_eq!(m.total_leaves(), 1);
    assert_eq!((m.total_branches(), m.n_splits()), (0, 0));
    assert_eq!(m.active_leaves(), 1);
    let m = SgtClassifier::new(cfg(3)).unwrap();
    assert_eq!(m.state_bytes(), 48 + 3 * (32 + 203 + 68));
    assert_eq!(
        (m.n_outputs(), m.total_leaves(), m.active_leaves()),
        (4, 3, 3)
    );
}

#[test]
fn the_least_cap_is_the_least_one_the_model_takes() {
    let mut m = grown(3);
    let least = m.min_cap_now();
    assert!(least > 48 && least <= m.reserved_bytes(), "{least}");
    let mut held = m.clone();
    assert!(held.try_set_state_cap(Some(least)).is_ok());
    assert!(held.sound());
    let before = m.clone();
    assert!(m.try_set_state_cap(Some(least - 1)).is_err());
    assert_eq!(m, before);
    assert!(m.try_set_state_cap(None).is_ok());
}

#[test]
fn a_label_that_names_no_class_teaches_nothing() {
    let mut m = SgtClassifier::new(cfg(2)).unwrap();
    for y in [1.5, 2.0, 5.0, -1.0, f64::NAN, f64::INFINITY] {
        let s = m.step(&[0.0, 0.0], &[Some(y)], 1.0, 1.0);
        assert!(s.pred.iter().all(|p| p.is_nan()), "{y}");
        assert_eq!(s.pred.len(), 3, "{y}");
    }
    let mut got = Vec::new();
    assert!(m.target_n_eff_into(&mut got));
    assert_eq!(got, [0.0]);
    assert_eq!(m.n_eff(), 6.0);
    // Rows seen but none labeled: nothing identifies the classes.
    assert_eq!(m.predict(&[0.0, 0.0], 1.0).withheld, Reason::NotIdentified);
    let fresh = SgtClassifier::new(cfg(2))
        .unwrap()
        .predict(&[0.0, 0.0], 1.0);
    assert_eq!((fresh.withheld, fresh.pred.len()), (Reason::WarmRows, 3));
}

/// The check of the least state is made only of a shape that has one.
#[test]
fn a_classifier_of_one_class_is_refused_for_the_class_alone() {
    let mut c = cfg(1);
    c.max_state_bytes = Some(1);
    let msg = c.validate().unwrap_err();
    assert!(msg.contains("2 classes"), "{msg}");
    assert!(!msg.contains("root leaf"), "{msg}");
}
