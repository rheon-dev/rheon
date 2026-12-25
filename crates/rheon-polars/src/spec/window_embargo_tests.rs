//! A window no longer than its `embargo` is refused when the bank is built
//! (PLAN 687; TIME-RULES rule 4): both sides of the threshold, the equal
//! case refused, for a running-sum kind and the kinds that keep their rows,
//! on a number clock, a temporal clock and the row clock.

use super::Spec;

fn spec(model: &str, rest: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {model}, "targets": ["y"], "features": ["x"]{rest}}}"#
    ))
    .unwrap_or_else(|e| panic!("{model} {rest}: {e}"))
}

/// What a new bank checks: the spec, and then the window.
fn check(model: &str, rest: &str) -> Result<(), String> {
    let s = spec(model, rest);
    s.validate().expect("a load takes it");
    s.check_window_outlasts_embargo()
}

const CLOCKED: &str = r#", "clock": "t", "gap_cap": 100, "half_life": "inf""#;

/// Every kind that reads a window and takes an embargo, with its window key.
fn windowed() -> Vec<(&'static str, &'static str)> {
    vec![
        (r#"{"type": "ewridge", "window_size": WIN}"#, "window_size"),
        (
            r#"{"type": "lasso", "penalties": [0.1], "window_size": WIN}"#,
            "window_size",
        ),
        (r#"{"type": "ew_cov", "window_size": WIN}"#, "window_size"),
        (r#"{"type": "krls", "window_size": WIN}"#, "window_size"),
        (
            r#"{"type": "expectile", "expectile": 0.9, "window_size": WIN}"#,
            "window_size",
        ),
        (r#"{"type": "isotonic", "window_size": WIN}"#, "window_size"),
        (
            r#"{"type": "knn_regressor", "window_size": WIN}"#,
            "window_size",
        ),
        (
            r#"{"type": "knn_classifier", "classes": ["a", "b"], "window_size": WIN}"#,
            "window_size",
        ),
    ]
}

fn refusal(err: &str, key: &str) -> bool {
    err.contains(&format!("{key} is"))
        && err.contains("no longer than embargo")
        && err.contains(&format!("Set {key} longer than embargo"))
}

#[test]
fn a_window_must_outlast_its_embargo_on_both_sides_of_the_threshold() {
    for (model, key) in windowed() {
        let at = |w: &str| model.replace("WIN", w);
        // Longer than the embargo: built.
        check(&at("5.5"), &format!(r#"{CLOCKED}, "embargo": 5"#))
            .unwrap_or_else(|e| panic!("{model}: {e}"));
        // Equal, and shorter: refused, saying to lengthen the window.
        for w in ["5", "4.5"] {
            let err = check(&at(w), &format!(r#"{CLOCKED}, "embargo": 5"#)).expect_err(&at(w));
            assert!(refusal(&err, key), "{model} at {w}: {err}");
        }
        // No embargo: no refusal of this kind.
        check(&at("1"), CLOCKED).unwrap_or_else(|e| panic!("{model}: {e}"));
    }
}

#[test]
fn the_equal_case_is_refused_under_closed_both_too() {
    let err = check(
        r#"{"type": "ewridge", "window_size": 5, "closed": "both"}"#,
        &format!(r#"{CLOCKED}, "embargo": 5"#),
    )
    .expect_err("equal under both");
    assert!(refusal(&err, "window_size"), "{err}");
}

#[test]
fn durations_compare_as_lengths_of_time() {
    let model = |w: &str| format!(r#"{{"type": "ewridge", "window_size": "{w}"}}"#);
    let rest = r#", "clock": "t", "gap_cap": "1h", "half_life": "inf", "embargo": "1m""#;
    // A duration's value is its length in seconds whatever its unit.
    check(&model("61s"), rest).unwrap_or_else(|e| panic!("61s: {e}"));
    for w in ["60s", "1m", "59s"] {
        let err = check(&model(w), rest).expect_err(w);
        assert!(refusal(&err, "window_size"), "{w}: {err}");
        assert!(err.contains(&format!("window_size is {w}")), "{err}");
    }
}

#[test]
fn window_rows_without_a_clock_compare_with_an_embargo_in_rows() {
    let model = |n: u32| format!(r#"{{"type": "krls", "window_rows": {n}}}"#);
    let err = check(&model(3), r#", "embargo": 3"#).expect_err("equal rows");
    assert!(refusal(&err, "window_rows"), "{err}");
    check(&model(4), r#", "embargo": 3"#).unwrap_or_else(|e| panic!("4 rows: {e}"));
}
