//! What [`AnyModel`] passes to the model under it: a held row's age, the fit's
//! prior, and the gate statistic a parent hands down.

use rheon_core::InflationForm;

use crate::spec::Spec;
use crate::stream::{AnyModel, build_models};

fn model(model: &str) -> AnyModel {
    let spec: Spec = serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {model}, "targets": ["y"], "features": ["x0", "x1"],
            "half_life": 100.0}}"#
    ))
    .unwrap();
    build_models(&spec).unwrap().remove(0).1
}

/// Rows `0..n` of two features and a target they explain, at weight 1.
fn warm(m: &mut AnyModel, n: usize) {
    for i in 0..n {
        let x = [(i % 5) as f64 - 2.0, (i % 3) as f64 - 1.0];
        let y = 0.5 * x[0] - x[1] + (i % 7) as f64 * 0.1;
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
}

fn read(f: impl FnOnce(&mut Vec<f64>) -> bool) -> (bool, Vec<f64>) {
    let mut out = Vec::new();
    (f(&mut out), out)
}

/// A row learned late at its aged weight keeps its own weight in the mean
/// weight the model measures its steps by: after rows of weight 1, a row of
/// weight 1 that is half a half-life late leaves it 1.
#[test]
fn a_late_row_keeps_its_own_weight_in_the_models_mean_weight() {
    let mut m = model(r#"{"type": "sgd"}"#);
    warm(&mut m, 5);
    m.hold_row_age(0.5, 1.0);
    m.step(&[1.0, 1.0], &[Some(1.0)], 1.0, 0.5);
    let AnyModel::Sgd(sgd) = &m else {
        panic!("not an sgd")
    };
    assert_eq!(sgd.own_size(0), 1.0);
}

#[test]
fn only_a_fit_solved_under_a_prior_is_under_one() {
    let mut child = model(r#"{"type": "ewridge", "prior_from": "p", "prior_weight": 1.0}"#);
    let prior = [0.0, 0.5, -1.0];
    child.set_step_priors_flat(Some(&prior), Some(&prior));
    warm(&mut child, 10);
    assert!(child.fit_under_prior(0));
    for name in [
        r#"{"type": "ewridge"}"#,
        r#"{"type": "kalman", "coef_half_life": 40}"#,
    ] {
        let mut plain = model(name);
        warm(&mut plain, 10);
        assert!(!plain.fit_under_prior(0), "{name}");
    }
}

/// Under the bound, a `kalman` gate that has opened reads 1 whatever the row,
/// and that is what it hands down; under the per-row form it hands down the
/// row statistic's mean over the design.
#[test]
fn a_kalman_parent_hands_down_the_gate_that_reads_no_row() {
    let mut m = model(r#"{"type": "kalman", "coef_half_life": 40}"#);
    warm(&mut m, 60);
    let infinite = f64::INFINITY;
    let gate = read(|o| m.error_inflation_gate_into(&[3.0, -3.0], 1.0, o, infinite));
    assert_eq!(gate, (true, vec![1.0]), "the gate is open");
    let mean = read(|o| m.error_inflation_into(o));
    assert!(mean.0 && mean.1[0] > 1.0, "{mean:?}");
    let handed = read(|o| m.handover_inflation_into(None, o, infinite));
    assert_eq!(handed, gate);

    m.set_inflation_form(InflationForm::InSample);
    let mean = read(|o| m.error_inflation_into(o));
    let handed = read(|o| m.handover_inflation_into(None, o, infinite));
    assert_eq!(handed, mean);
}
