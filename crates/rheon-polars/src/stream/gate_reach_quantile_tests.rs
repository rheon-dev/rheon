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

/// The notice gives the ceiling, the coefficients, the size they need and
/// the decay that reaches it. Eleven coefficients need
/// `(23 + √481)/2 = 22.466` rows by Kish's size; a half-life of 5 rows has
/// `λ = 2^(−1/5)` and tops out at `(1 + λ)/(1 − λ) = 14.45`, `lam = 0.5` at
/// 3. The need is reached at `λ = 21.466/23.466 = 0.91477`, a half-life of
/// 7.781: each figure is rounded to the side that keeps it true.
#[test]
fn the_notice_gives_the_ceiling_the_need_and_the_decay_that_reaches_it() {
    let notice = |decay: &str, ceiling: &str, to: &str| {
        format!(
            "every prediction stays withheld (withheld_reason \"not_identified\"): {decay} keeps \
             the rows' effective number (Kish's size) below {ceiling}, and the model's 11 \
             coefficients need 22.5. Increase {to}, or use fewer features, as \
             https://github.com/rheon-dev/rheon/blob/main/docs/DIAGNOSTICS.md#is-it-ready \
             explains."
        )
    };
    assert_eq!(
        unreachable_quantile_notices(&spec(r#", "half_life": 5.0"#)),
        [notice("half_life 5", "14.5", "half_life above 7.79")]
    );
    assert_eq!(
        unreachable_quantile_notices(&spec(r#", "lam": 0.5"#)),
        [notice("lam 0.5", "3", "lam above 0.9148")]
    );
    // Of a grid, only the half-life that cannot reach it, named.
    let grid = unreachable_quantile_notices(&spec(r#", "half_life": [5.0, 500.0]"#));
    assert_eq!(grid.len(), 1, "{grid:?}");
    assert!(
        grid[0].starts_with("the instance for half_life 5 "),
        "{grid:?}"
    );
}
