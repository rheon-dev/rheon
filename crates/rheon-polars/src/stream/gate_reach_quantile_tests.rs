//! The `quantile` notice the settings alone decide: the rows' Kish size at a
//! row clock's ceiling, `(1 + λ)/(1 − λ)`, against the rows the fit needs.

use super::*;

/// A `quantile` spec over ten features, eleven coefficients.
fn spec(extra: &str) -> Spec {
    let features: Vec<String> = (0..10).map(|i| format!("\"x{i}\"")).collect();
    let mut s: Spec = serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {{"type": "quantile", "quantile": 0.9}},
            "targets": ["y"], "features": [{}]{extra}}}"#,
        features.join(", ")
    ))
    .unwrap();
    s.check().unwrap();
    s
}

fn said(extra: &str) -> usize {
    unreachable_quantile_notices(&spec(extra)).len()
}

/// The rows' size reaches the need at `λ = (need − 1)/(need + 1)`, and no
/// notice is raised there, only a little below it: here the need of eleven
/// coefficients, `Robust::quantile_rows_needed`.
#[test]
fn said_below_the_factor_that_reaches_the_need_and_not_at_it() {
    let need = Robust::quantile_rows_needed(11, true);
    let lam = (need - 1.0) / (need + 1.0);
    assert_eq!(quantile_need(&spec(r#", "half_life": 5.0"#)), Some(need));
    assert_eq!(said(&format!(r#", "lam": {lam}"#)), 0);
    // A size one part in a million under the need.
    let under = need * (1.0 - 1e-6);
    let lower = (under - 1.0) / (under + 1.0);
    assert_eq!(said(&format!(r#", "lam": {lower}"#)), 1);
}

/// Only a `quantile` fit has such a need.
#[test]
fn another_kind_has_no_need() {
    let mut s: Spec = serde_json::from_str(
        r#"{"name": "m", "model": {"type": "ewridge"}, "targets": ["y"],
            "features": ["a"], "half_life": 5.0}"#,
    )
    .unwrap();
    s.check().unwrap();
    assert_eq!(quantile_need(&s), None);
    assert!(unreachable_quantile_notices(&s).is_empty());
}
