//! An embargo only delays learning: a break's effects run when its row is
//! learned, so once every row is released the fit is the one without the
//! embargo.

use crate::{Bank, Spec};
use polars::prelude::*;

const N: usize = 45;

fn spec(model: &str, targets: &str, extra: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {model}, "targets": {targets},
            "features": ["x0", "x1"], "half_life": 30.0, "clock": "t",
            "gap_cap": 5.0, "session": "s", "session_gap": 1.0, "coef_every": 1{extra}}}"#
    ))
    .unwrap()
}

/// `N` rows a unit apart but for a step past `gap_cap` before row 20, a new
/// session from row 30, then one row far ahead, which releases every row
/// before it.
fn rows() -> DataFrame {
    let n = N + 1;
    let t: Vec<f64> = (0..n)
        .map(|i| match i {
            N => 1000.0,
            20.. => i as f64 + 5.0,
            _ => i as f64,
        })
        .collect();
    let s: Vec<&str> = (0..n).map(|i| if i < 30 { "a" } else { "b" }).collect();
    let wave = |a: usize, m: usize| -> Vec<f64> {
        (0..n)
            .map(|i| ((i * a) % m) as f64 - (m / 2) as f64)
            .collect()
    };
    let (x0, x1) = (wave(7, 11), wave(5, 9));
    // No target from row 3 to row 14: by row 15 the three rows before are
    // learned with or without an embargo, so both runs have residuals from
    // there on, and from there only.
    let y: Vec<Option<f64>> = (0..n)
        .map(|i| {
            let y = 2.0 * x0[i] - x1[i] + ((i * 3) % 7) as f64 + if i < 30 { 0.0 } else { 9.0 };
            (!(3..15).contains(&i)).then_some(y)
        })
        .collect();
    df!("t" => &t, "s" => &s, "x0" => &x0, "x1" => &x1, "y" => &y).unwrap()
}

/// The `coef` list at `row` of the one spec's output.
fn coef(out: &[Column], row: usize) -> Vec<f64> {
    let field = out[0].struct_().unwrap().field_by_name("coef").unwrap();
    let list = field.list().unwrap().get_as_series(row).expect("a fit");
    list.f64()
        .unwrap()
        .iter()
        .map(|v| v.unwrap_or(f64::NAN))
        .collect()
}

fn released_is_as_learned_at_once(model: &str, targets: &str) {
    let fit = |extra: &str| {
        Bank::new(vec![spec(model, targets, extra)])
            .unwrap()
            .fit_predict(&rows())
            .unwrap()
    };
    let at_once = coef(&fit(""), N - 1);
    let late = coef(&fit(r#", "embargo": 3.0"#), N);
    assert_eq!(late.len(), at_once.len());
    for (a, b) in late.iter().zip(&at_once) {
        assert_eq!(a.to_bits(), b.to_bits(), "{model}: {late:?} {at_once:?}");
    }
}

/// `session_shrink`'s blend toward the long-run fit runs once a session, as
/// its first row is learned.
#[test]
fn a_blend_runs_when_its_row_is_learned() {
    released_is_as_learned_at_once(
        r#"{"type": "ewridge", "ridge": 0.1, "session_shrink": 0.5, "long_half_life": 200.0}"#,
        r#"["y"]"#,
    );
}

/// The residual autocorrelation pairs a residual with the one before it, but
/// for a pair a gap past `gap_cap` or a new session comes between. A ridge so
/// heavy that every prediction is 0 has the same residuals with and without
/// an embargo, so the two agree once every row is released. The gap before
/// row 20 and the session's step are shorter than the embargo, so rows still
/// wait when each arrives.
#[test]
fn a_residual_pair_is_broken_when_its_row_is_learned() {
    let model = r#"{"type": "ewridge", "ridge": 1e300,
        "coef_prior": [[0.0, 0.0]]}"#;
    let fit = |extra: &str| {
        let extra =
            format!(r#", "emit_autocorr": true, "min_weight": 0.0, "fit_intercept": false{extra}"#);
        let out = Bank::new(vec![spec(model, r#"["y"]"#, &extra)])
            .unwrap()
            .fit_predict(&rows())
            .unwrap();
        let fields = out[0].struct_().unwrap().fields_as_series();
        fields
            .into_iter()
            .filter(|f| f.name().starts_with("autocorr"))
            .map(|f| f.f64().unwrap().get(N).expect("an estimate"))
            .collect::<Vec<_>>()
    };
    let (at_once, late) = (fit(""), fit(r#", "embargo": 8.0"#));
    assert!(!at_once.is_empty());
    for (a, b) in late.iter().zip(&at_once) {
        assert!((a - b).abs() < 1e-9, "{late:?} {at_once:?}");
    }
}
