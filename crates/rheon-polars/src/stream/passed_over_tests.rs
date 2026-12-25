//! `n_passed_over` in a bank's summary: the rows `fm` held back from its
//! coefficients, a feature past its bound, added up over the half-lives.

use polars::prelude::*;

use crate::{Bank, spec::Spec};

/// The rows `fm` passed over after 600 rows of small features, seven of them
/// (from row 500 on) with `x0` a hundred thousand out where `wild`.
fn passed_over(model: &str, half_life: &str, wild: bool) -> Option<i64> {
    let spec: Spec = serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {model}, "targets": ["y"], "features": ["x0", "x1"],
            "half_life": {half_life}}}"#
    ))
    .unwrap();
    let mut bank = Bank::new(vec![spec]).unwrap();
    let x0: Vec<f64> = (0..600)
        .map(|i| {
            let far = if wild && (500..507).contains(&i) {
                1e5
            } else {
                0.0
            };
            (i % 7) as f64 - 3.0 + far
        })
        .collect();
    let x1: Vec<f64> = (0..600).map(|i| (i % 5) as f64 - 2.0).collect();
    let y: Vec<f64> = (0..600).map(|i| (i % 3) as f64).collect();
    bank.fit_predict(&df!("x0" => x0, "x1" => x1, "y" => y).unwrap())
        .unwrap();
    let summary = bank.summary(0, None).unwrap();
    summary
        .column("n_passed_over")
        .unwrap()
        .i64()
        .unwrap()
        .get(0)
}

#[test]
fn the_rows_fm_passed_over_are_counted_over_its_half_lives() {
    let fm = r#"{"type": "fm", "n_factors": 2, "seed": 1}"#;
    assert_eq!(passed_over(fm, "100.0", false), Some(0));
    let one = passed_over(fm, "100.0", true).unwrap();
    assert_eq!(one, 7);
    let other = passed_over(fm, "200.0", true).unwrap();
    assert_eq!(passed_over(fm, "[100.0, 200.0]", true), Some(one + other));
}

#[test]
fn a_model_with_no_bound_passes_over_nothing_to_count() {
    assert_eq!(passed_over(r#"{"type": "sgd"}"#, "100.0", true), None);
}
