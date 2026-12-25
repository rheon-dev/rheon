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
