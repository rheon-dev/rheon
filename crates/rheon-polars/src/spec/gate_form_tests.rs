//! The noise gate of `rls` and a linear-Gaussian `kalman` (PLAN 763, 901): on
//! by default on the bound, `rls` with the floor of a row a coefficient; a spec saved before
//! schema 76 pinned to the form it read, with its gate off and its floor;
//! the words each model's `error_inflation_form` takes.

use super::Spec;
use super::pinned::{Era, GATE_FORM_PINNED_FROM_SCHEMA, pin_released};

fn spec(model: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {{"type": {model}}}, "targets": ["y"],
            "features": ["x0", "x1", "x2"], "half_life": 50}}"#
    ))
    .unwrap()
}

const RLS: &str = r#""rls""#;
const KALMAN: &str = r#""kalman", "coef_half_life": 20"#;

#[test]
fn a_new_spec_gates_on_the_bound_and_rls_keeps_the_floor() {
    for (model, floor) in [(RLS, 4.0), (KALMAN, 0.0)] {
        let mut s = spec(model);
        s.pin(Era::Current);
        assert_eq!(s.max_error_inflation_or_default(), 2f64.sqrt(), "{model}");
        assert!(s.inflation_form().is_bound(), "{model}");
        assert_eq!(s.inflation_form_word(), Some("bound"), "{model}");
        assert!(s.start_gate(), "{model}");
        assert_eq!(s.min_periods_or_default(), floor, "{model}");
        // A gate given off keeps the floor of a row a coefficient.
        let mut off = spec(model);
        off.max_error_inflation = Some(super::Num(f64::INFINITY));
        off.pin(Era::Current);
        assert_eq!(off.min_periods_or_default(), 4.0, "{model}");
    }
}

/// A non-Gaussian `kalman` reads no bound: its gate stays off, and takes
/// no form.
#[test]
fn a_glm_kalman_takes_no_form() {
    let mut s = spec(r#""kalman", "family": "poisson", "link": "log""#);
    s.pin(Era::Current);
    assert!(!s.takes_inflation_form());
    assert_eq!(s.max_error_inflation_or_default(), f64::INFINITY);
    assert_eq!(s.inflation_form_word(), None);
}

/// 2.2.0 (schema 75) wrote `max_error_inflation = inf` into the pins of an
/// `rls` and a `kalman` spec and no form; loaded, each reads the form it
/// read then, and its floor stays. One of 76 keeps its own.
#[test]
fn a_spec_saved_before_76_keeps_its_form_and_floor() {
    for (model, word) in [(RLS, "in_sample"), (KALMAN, "per_row")] {
        let mut now = spec(model);
        now.pin(Era::Current);
        let mut old = now.clone();
        let pins = old.pinned.as_mut().unwrap();
        pins.error_inflation_form = None;
        pins.max_error_inflation = Some(super::Num(f64::INFINITY));
        let mut specs = [old.clone()];
        pin_released(&mut specs, GATE_FORM_PINNED_FROM_SCHEMA - 1);
        let [loaded] = specs;
        assert_eq!(loaded.inflation_form_word(), Some(word), "{model}");
        assert!(!loaded.inflation_form().is_bound(), "{model}");
        assert!(!loaded.start_gate(), "{model}");
        assert_eq!(loaded.max_error_inflation_or_default(), f64::INFINITY);
        assert_eq!(loaded.min_periods_or_default(), 4.0, "{model}");
        let mut specs = [now.clone()];
        pin_released(&mut specs, GATE_FORM_PINNED_FROM_SCHEMA);
        assert_eq!(specs[0].inflation_form_word(), Some("bound"), "{model}");
        // Before schema 74 every pin is 2.1.0's: the same.
        let mut bare = spec(model);
        bare.pin(Era::Released);
        assert_eq!(bare.inflation_form_word(), Some(word), "{model}");
        assert_eq!(bare.max_error_inflation_or_default(), f64::INFINITY);
        // A form given is kept.
        let mut given = old;
        given.error_inflation_form = Some("bound".into());
        let mut specs = [given];
        pin_released(&mut specs, GATE_FORM_PINNED_FROM_SCHEMA - 1);
        assert!(specs[0].inflation_form().is_bound(), "{model}");
    }
}

#[test]
fn each_model_takes_its_own_words() {
    let refused = |model: &str, word: &str| {
        let mut s = spec(model);
        s.error_inflation_form = Some(word.into());
        s.validate().err()
    };
    assert_eq!(refused(RLS, "in_sample"), None);
    assert_eq!(refused(RLS, "bound"), None);
    assert_eq!(refused(KALMAN, "per_row"), None);
    assert_eq!(refused(KALMAN, "bound"), None);
    let e = refused(RLS, "per_row").unwrap();
    assert!(
        e.contains(r#""per_row" is not a form rls reads: its forms are "bound" and "in_sample""#),
        "{e}"
    );
    let e = refused(KALMAN, "in_sample").unwrap();
    assert!(
        e.contains(r#"not a form kalman reads: its forms are "bound" and "per_row""#),
        "{e}"
    );
    let e = refused(r#""ewridge""#, "per_row").unwrap();
    assert!(
        e.contains(r#"its forms are "bound" and "in_sample""#),
        "{e}"
    );
    let e = refused(RLS, "zz").unwrap();
    assert!(
        e.contains(r#"must be "bound", "in_sample" or "per_row", but it is "zz""#),
        "{e}"
    );
    let e = refused(r#""sgd""#, "bound").unwrap();
    assert!(e.contains("reads none"), "{e}");
    let e = refused(r#""kalman", "family": "poisson", "link": "log""#, "bound").unwrap();
    assert!(e.contains("reads none"), "{e}");
}
