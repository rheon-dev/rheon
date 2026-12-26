//! The noise gate a spec's settings keep shut (`gate_reach`): the ceiling
//! it reads against a direct sum, and each side of every threshold.

use super::gate_reach::{geometric_kish, stream_kish, unreachable_gate_notices};
use crate::spec::Spec;

fn spec(model: &str, k: usize, extra: &str) -> Spec {
    let features: Vec<String> = (0..k).map(|j| format!("\"x{j}\"")).collect();
    serde_json::from_str::<Spec>(&format!(
        r#"{{"name": "m", "model": {model}, "targets": ["y"], "features": [{}]{extra}}}"#,
        features.join(", ")
    ))
    .unwrap()
}

fn ewridge(k: usize, extra: &str) -> Vec<String> {
    let mut s = spec(r#"{"type": "ewridge"}"#, k, extra);
    s.check().unwrap();
    unreachable_gate_notices(&s)
}

/// The half-life a row at which Kish's size of an unbroken stream reaches
/// `n`: `(1 + λ)/(1 - λ) = n`.
fn half_life_at(n: f64) -> f64 {
    1.0 / -((n - 1.0) / (n + 1.0)).log2()
}

/// Kish's size `(Σw)²/Σw²` of weights given directly.
fn kish(w: &[f64]) -> f64 {
    let s: f64 = w.iter().sum();
    let q: f64 = w.iter().map(|v| v * v).sum();
    s * s / q
}

#[test]
fn the_ceilings_are_kish_of_the_rows_summed() {
    for lam in [0.5f64, 0.9, 0.99] {
        for rows in [1usize, 2, 7, 50] {
            let w: Vec<f64> = (0..rows).map(|j| lam.powi(j as i32)).collect();
            let direct = kish(&w);
            let closed = stream_kish(lam, Some(rows as f64));
            assert!((closed / direct - 1.0).abs() < 1e-12, "{lam} {rows}");
            assert!(direct < geometric_kish(lam), "{lam} {rows}");
        }
        let long: Vec<f64> = (0..20_000).map(|j| lam.powi(j)).collect();
        assert!(
            (kish(&long) / geometric_kish(lam) - 1.0).abs() < 1e-9,
            "{lam}"
        );
        assert_eq!(stream_kish(lam, None), geometric_kish(lam));
    }
    assert_eq!(stream_kish(1.0, Some(23.0)), 23.0);
    assert_eq!(stream_kish(0.0, Some(0.0)), 0.0);
    assert_eq!(stream_kish(0.0, Some(39.0)), 1.0);
    assert!(geometric_kish(1.0).is_infinite());
}

/// The derivation's bound: rows at distinct whole ages, any of them
/// missing, never pass `(1 + λ)/(1 - λ)`.
#[test]
fn no_set_of_rows_on_a_row_clock_passes_the_ceiling() {
    let mut s: u64 = 11;
    let mut next = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        s >> 33
    };
    for lam in [0.3f64, 0.8, 0.97] {
        for _ in 0..500 {
            let w: Vec<f64> = (0..200)
                .filter(|_| next() % 3 != 0)
                .map(|age| lam.powi(age))
                .collect();
            if !w.is_empty() {
                assert!(kish(&w) < geometric_kish(lam), "{lam}");
            }
        }
    }
}

/// Ten features and the intercept at the default limit √2 need Kish's size
/// above 23, which an unbroken stream reaches above a half-life of 7.97
/// rows: just below it the spec is told, just above it is not.
#[test]
fn a_half_life_either_side_of_the_need() {
    let h = half_life_at(23.0);
    assert!((h - 7.966_167_236).abs() < 1e-6, "{h}");
    let below = ewridge(10, &format!(r#", "half_life": {}"#, 0.999 * h));
    assert_eq!(below.len(), 1, "{below:?}");
    assert!(ewridge(10, &format!(r#", "half_life": {}"#, 1.001 * h)).is_empty());
}

#[test]
fn the_message_names_the_ceiling_the_need_and_each_way_out() {
    let said = ewridge(10, r#", "half_life": 5"#);
    // lam = 2^(-1/5) = 0.8706: the ceiling 14.45, the need 23; the
    // half-life 7.97 reaches 23; a fit opens below (14.45 - 1)/2 = 6.72
    // effective degrees of freedom, so 6 coefficients; √(1 + 11/2.45).
    assert_eq!(
        said,
        vec![
            "max_error_inflation = 1.41 (its default) can never be met, so every prediction \
             stays withheld: half_life 5 keeps the rows' effective number (Kish's size) below \
             14.5, and the model's 11 coefficients need more than 23. A ridge, or features that \
             nearly copy one another, would meet it only by taking the fit's effective degrees \
             of freedom below 6.72. Increase half_life above 7.97, use fewer features so the fit \
             has at most 6 coefficients, increase ridge, or set max_error_inflation above 2.35, \
             as https://github.com/rheon-dev/rheon/blob/main/docs/DIAGNOSTICS.md#is-it-ready \
             explains."
                .to_string()
        ]
    );
}

/// A window of `W` rows' clock units holds `ceil(W) - 1` learned rows at
/// prediction time (`closed = "right"`), or `floor(W)` under `closed =
/// "both"`; with no decay, Kish's size is their count, and 23 rows is the
/// need itself, which the gate's ratio meets exactly: not said, since the
/// sums' roundings could put it a hair either way.
#[test]
fn a_window_either_side_of_the_need() {
    let flat = r#", "half_life": "inf""#;
    let at = |w: &str, closed: &str| {
        let model = format!(r#"{{"type": "ewridge", "window_size": {w}{closed}}}"#);
        let mut s = spec(&model, 10, flat);
        s.check().unwrap();
        unreachable_gate_notices(&s)
    };
    let shut = at("23", "");
    assert_eq!(shut.len(), 1);
    assert!(
        shut[0].contains(
            "window_size 23 keeps the rows' effective number (Kish's size) at or below 22,"
        ) && shut[0].contains("ncrease window_size to at least 25"),
        "{shut:?}"
    );
    assert_eq!(at("22.5", "").len(), 1);
    assert!(at("23.5", "").is_empty());
    assert!(at("24", "").is_empty());
    let both = r#", "closed": "both""#;
    let shut_both = at("22", both);
    assert_eq!(shut_both.len(), 1);
    assert!(
        shut_both[0].contains(
            "window_size 22 keeps the rows' effective number (Kish's size) at or below 22,"
        ) && shut_both[0].contains("ncrease window_size to at least 24"),
        "{shut_both:?}"
    );
    assert!(at("23", both).is_empty());
    // Tiny windows (ceiling <= 1) omit the "effective degrees of freedom below" sentence.
    for w in ["1", "2"] {
        let tiny = at(w, "");
        assert_eq!(tiny.len(), 1, "{w}");
        assert!(
            !tiny[0].contains("effective degrees of freedom below"),
            "{w}: {tiny:?}"
        );
    }
    let three = at("3", "");
    assert_eq!(three.len(), 1);
    assert!(
        three[0].contains("effective degrees of freedom below 0.5."),
        "{three:?}"
    );
}

/// A weight column can undo the decay, so only a window bounds the size.
#[test]
fn a_weight_column_leaves_only_the_window() {
    assert!(ewridge(10, r#", "half_life": 2, "weight": "w""#).is_empty());
    let mut s = spec(
        r#"{"type": "ewridge", "window_size": 20}"#,
        10,
        r#", "half_life": 2, "weight": "w""#,
    );
    s.check().unwrap();
    let said = unreachable_gate_notices(&s);
    assert_eq!(said.len(), 1);
    assert!(said[0].contains("window_size 20 keeps"), "{said:?}");
    assert!(!said[0].contains("half_life above"), "{said:?}");
}

#[test]
fn nothing_is_said_where_the_gate_is_off_or_has_no_certain_ceiling() {
    let short = r#", "half_life": 2"#;
    assert_eq!(ewridge(10, short).len(), 1);
    for extra in [
        r#", "error_inflation_form": "in_sample""#,
        r#", "max_error_inflation": "inf""#,
        r#", "clock": "t", "gap_cap": 10"#,
    ] {
        assert!(
            ewridge(10, &format!("{short}{extra}")).is_empty(),
            "{extra}"
        );
    }
    // A looser limit lowers the need: 2·11 + 1 = 23 at √2, 11 + 1 + 11/3
    // = 15.7 at 2, which a half-life of 5.42 reaches.
    let h = half_life_at(11.0 + 1.0 + 11.0 / 3.0);
    let at_two = |h: f64| {
        ewridge(
            10,
            &format!(r#", "half_life": {h}, "max_error_inflation": 2"#),
        )
    };
    let at_two_below = at_two(0.999 * h);
    assert_eq!(at_two_below.len(), 1);
    // At max_error_inflation = 2, (max^2 - 1)/max^2 = 3/4, so edf < (15.65 - 1) * 3/4 = 10.99.
    assert!(
        at_two_below[0].contains("effective degrees of freedom below 10.9."),
        "{at_two_below:?}"
    );
    assert!(at_two(1.001 * h).is_empty());
    let hawkes = spec(r#"{"type": "hawkes", "kernel_decays": [1.0]}"#, 0, short);
    assert!(unreachable_gate_notices(&hawkes).is_empty());
}

/// `ar` counts its lags with its features; under `select` its lowest
/// order, 0, has none.
#[test]
fn ar_counts_its_lags() {
    let ar = |model: &str, h: f64| {
        let mut s = spec(model, 2, &format!(r#", "half_life": {h}"#));
        s.check().unwrap();
        unreachable_gate_notices(&s)
    };
    // Five lags, two features and the intercept: 8 coefficients, need 17.
    let lags = r#"{"type": "ar", "lags": 5}"#;
    let h = half_life_at(17.0);
    let said = ar(lags, 0.999 * h);
    assert_eq!(said.len(), 1);
    assert!(
        said[0].contains("the model's 8 coefficients need more than 17")
            && said[0].contains("use fewer lags or features"),
        "{said:?}"
    );
    assert!(ar(lags, 1.001 * h).is_empty());
    // Under select, order 0: 3 coefficients, need 7.
    let select = r#"{"type": "ar", "lags": 5, "select": "aic"}"#;
    let h = half_life_at(7.0);
    let said = ar(select, 0.999 * h);
    assert!(
        said.len() == 1
            && said[0].contains("the 3 coefficients of its lowest order")
            && !said[0].contains("increase ridge"),
        "{said:?}"
    );
    assert!(ar(select, 1.001 * h).is_empty());
}

/// `vector_ar`: each lag is a coefficient per target in every equation.
#[test]
fn vector_ar_counts_a_lag_per_target() {
    let var = |h: f64| {
        let mut s = serde_json::from_str::<Spec>(&format!(
            r#"{{"name": "m", "model": {{"type": "vector_ar", "lags": 2}},
                "targets": ["a", "b", "c"], "features": [], "half_life": {h}}}"#
        ))
        .unwrap();
        s.check().unwrap();
        unreachable_gate_notices(&s)
    };
    // 2 lags of 3 targets and the intercept: 7 coefficients, need 15.
    let h = half_life_at(15.0);
    assert_eq!(var(0.999 * h).len(), 1);
    assert!(var(1.001 * h).is_empty());
}

/// A spec that gives `lam` is answered in `lam`.
#[test]
fn a_lam_is_answered_as_a_lam() {
    let said = ewridge(10, r#", "lam": 0.8"#);
    assert_eq!(said.len(), 1);
    assert!(
        said[0].contains("lam 0.8 keeps") && said[0].contains("Increase lam above 0.9167"),
        "{said:?}"
    );
}

/// The wide benchmark's spec, 1,000 features at a half-life of 1,000: its
/// 1,001 coefficients need Kish's size above 2,003, and a half-life of
/// 1,000 rows tops out at 2,885, so on a row clock it is not told; nor on
/// its own clock column, where nothing bounds the size. Below a half-life
/// of 694 rows it would be.
#[test]
fn the_wide_benchmark_spec_is_not_told() {
    let wide = |h: f64, clock: &str| ewridge(1000, &format!(r#", "half_life": {h}{clock}"#));
    assert!((half_life_at(2003.0) - 694.0).abs() < 0.5);
    assert!(wide(1000.0, "").is_empty());
    assert!(wide(1000.0, r#", "clock": "t", "gap_cap": 100"#).is_empty());
    assert_eq!(wide(690.0, "").len(), 1);
}

/// `rls` and `kalman` are told nothing at build, however short their
/// memory: theirs is a start gate, which counts the rows since the fit
/// started and so opens under any (the module docs).
#[test]
fn a_start_gate_is_not_told() {
    let told = |model: &str, extra: &str| {
        let mut s = spec(model, 10, extra);
        s.check().unwrap();
        unreachable_gate_notices(&s)
    };
    // k = 10: the need is 23 rows, a half-life of 5 rows holds 14.5.
    let ewridge = told(r#"{"type": "ewridge"}"#, r#", "half_life": 5"#);
    assert_eq!(ewridge.len(), 1, "{ewridge:?}");
    for (model, extra) in [
        (r#"{"type": "rls"}"#, r#", "half_life": 5"#),
        (
            r#"{"type": "kalman", "coef_half_life": 5}"#,
            r#", "half_life": 50"#,
        ),
        (
            r#"{"type": "kalman", "coef_half_life": 5, "p0": 0.01}"#,
            r#", "half_life": 50"#,
        ),
        (
            r#"{"type": "kalman", "coef_half_life": 1}"#,
            r#", "half_life": 1"#,
        ),
    ] {
        assert!(told(model, extra).is_empty(), "{model}");
    }
}

/// `quantile` is withheld until its rows' Kish size carries its
/// coefficients, `(23 + √(529 − 48))/2 = 22.47` rows at eleven of them, and
/// `(1 + λ)/(1 − λ)` reaches that at a half-life of 7.78: said below it, and
/// not above, nor where a clock or a weight column could give more rows.
#[test]
fn a_quantile_half_life_either_side_of_the_need() {
    let at = |h: &str, more: &str| {
        let extra = format!(r#", "half_life": {h}{more}"#);
        let mut s = spec(r#"{"type": "quantile", "quantile": 0.9}"#, 10, &extra);
        s.check().unwrap();
        assert!(unreachable_gate_notices(&s).is_empty());
        super::gate_reach::unreachable_quantile_notices(&s)
    };
    assert_eq!(
        at("7.77", ""),
        [
            "every prediction stays withheld (withheld_reason \"not_identified\"): half_life 7.77 \
             keeps the rows' effective number (Kish's size) below 22.5, and the model's 11 \
             coefficients need 22.5. Increase half_life above 7.79, or use fewer features, as \
             https://github.com/rheon-dev/rheon/blob/main/docs/DIAGNOSTICS.md#is-it-ready \
             explains."
        ]
    );
    assert!(at("7.8", "").is_empty());
    assert!(at("\"inf\"", "").is_empty());
    assert_eq!(at("[4, 6, 50]", "").len(), 2);
    assert!(at("7.77", r#", "clock": "t", "gap_cap": 100"#).is_empty());
    assert!(at("7.77", r#", "weight": "w""#).is_empty());
}
