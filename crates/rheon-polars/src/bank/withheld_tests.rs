//! A spec whose independence tests a horizon on the clock withholds: ARCH
//! LM's, White's and Spiegelhalter's fields are null on every row, and every
//! other field is what the same spec gives without them. A new bank refuses
//! such a spec; [`Bank::built`] takes it, as a load does.

use super::*;
use polars::prelude::*;

fn spec(flags: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "s", "model": {{"type": "ftrl"}}, "targets": ["y"],
            "features": ["x"], "clock": "t", "gap_cap": 10.0, "half_life": 30.0,
            "embargo": 2.0, "emit_tails": true{flags}}}"#
    ))
    .unwrap()
}

fn rows() -> DataFrame {
    let x = |i: u32| (f64::from(i) * 0.618_033_988_75).fract() * 2.0 - 1.0;
    let z = |i: u32| (f64::from(i) * 0.754_877_666_25).fract() * 2.0 - 1.0;
    df!(
        "t" => (0..200).map(f64::from).collect::<Vec<_>>(),
        "x" => (0..200).map(x).collect::<Vec<_>>(),
        "y" => (0..200).map(|i| f64::from(x(i) + z(i) > 0.0)).collect::<Vec<_>>()
    )
    .unwrap()
}

fn run(flags: &str) -> StructChunked {
    let mut bank = Bank::built(vec![spec(flags)]).unwrap();
    let out = bank.fit_predict(&rows()).unwrap();
    out[0].struct_().unwrap().clone()
}

#[test]
fn the_withheld_tests_are_null_and_move_no_other_field() {
    let without = run("");
    let with = run(r#", "emit_arch_lm": true, "emit_white": true, "emit_spiegelhalter": true"#);
    let mut withheld = 0;
    for field in with.fields_as_series() {
        let name = field.name().as_str();
        if ["arch_lm", "white", "spiegelhalter"]
            .iter()
            .any(|w| name.starts_with(w))
        {
            withheld += 1;
            assert_eq!(field.null_count(), field.len(), "{name}");
        } else {
            let other = without.field_by_name(name).unwrap();
            assert!(field.equals_missing(&other), "{name}: {field:?} {other:?}");
        }
    }
    assert_eq!(withheld, 3);
    // The tests after them in the row's order do run: the tails are read.
    let tails: Vec<_> = without
        .fields_as_series()
        .into_iter()
        .filter(|f| f.name().contains("jarque") || f.name().contains("tail"))
        .collect();
    assert!(
        tails.iter().any(|f| f.null_count() < f.len()),
        "{:?}",
        without
            .fields_as_series()
            .iter()
            .map(|f| f.name().clone())
            .collect::<Vec<_>>()
    );
}

/// With no embargo there is no horizon on the clock, and the three tests are
/// read.
#[test]
fn without_a_horizon_on_the_clock_the_tests_are_read() {
    let mut s = spec(r#", "emit_arch_lm": true, "emit_white": true, "emit_spiegelhalter": true"#);
    s.embargo = None;
    let mut bank = Bank::built(vec![s]).unwrap();
    let out = bank.fit_predict(&rows()).unwrap();
    let out = out[0].struct_().unwrap().clone();
    for prefix in ["arch_lm", "white", "spiegelhalter"] {
        let field = out
            .fields_as_series()
            .into_iter()
            .find(|f| f.name().starts_with(prefix))
            .unwrap();
        assert!(field.null_count() < field.len(), "{prefix}");
    }
}

/// A new bank refuses each of the three under a horizon on the clock, by its
/// key, and takes it without one. ARCH LM's and White's on a linear fit,
/// Spiegelhalter's on a probability.
#[test]
fn a_new_bank_refuses_the_tests_under_a_horizon_on_the_clock() {
    for (model, key) in [
        ("ewridge", "emit_arch_lm"),
        ("ewridge", "emit_white"),
        ("ftrl", "emit_spiegelhalter"),
    ] {
        let mut s: Spec = serde_json::from_str(&format!(
            r#"{{"name": "s", "model": {{"type": "{model}"}}, "targets": ["y"],
                "features": ["x"], "clock": "t", "gap_cap": 10.0, "half_life": 30.0,
                "embargo": 2.0, "{key}": true}}"#
        ))
        .unwrap();
        let why = Bank::new(vec![s.clone()]).err().unwrap();
        assert!(why.contains(key), "{key}: {why}");
        s.embargo = None;
        let taken = Bank::new(vec![s]);
        assert!(taken.is_ok(), "{key}: {:?}", taken.err());
    }
}

/// An `rls` that never starts its fit again keeps the diagnostics of its
/// stream: the residuals' tails are read at the end of it.
#[test]
fn a_fit_that_does_not_start_again_keeps_its_diagnostics() {
    let s: Spec = serde_json::from_str(
        r#"{"name": "s", "model": {"type": "rls"}, "targets": ["y"], "features": ["x"],
            "half_life": 30.0, "emit_tails": true}"#,
    )
    .unwrap();
    let mut bank = Bank::new(vec![s]).unwrap();
    let out = bank.fit_predict(&rows()).unwrap();
    let out = out[0].struct_().unwrap().clone();
    let tails: Vec<_> = out
        .fields_as_series()
        .into_iter()
        .filter(|f| f.name().contains("jarque"))
        .collect();
    assert!(!tails.is_empty());
    for f in &tails {
        assert!(f.get(f.len() - 1).is_ok_and(|v| !v.is_null()), "{f:?}");
    }
}
