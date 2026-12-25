//! What a new bank refuses and a loaded one is told: a window no longer than
//! its embargo, which would never hold a row the model has learned, and a
//! check whose null is a constant variance on a fit whose variance follows
//! its mean.

use super::*;

fn spec(model: &str, extra: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "s", "model": {model}, "targets": ["y"], "features": ["x"],
            "half_life": 20.0{extra}}}"#
    ))
    .unwrap()
}

const EWRIDGE: &str = r#"{"type": "ewridge"}"#;

#[test]
fn a_window_no_longer_than_its_embargo_is_refused_in_a_new_bank() {
    let embargo = r#", "clock": "t", "gap_cap": 50.0, "embargo": 5.0"#;
    for (window, short) in [(4.0, true), (5.0, true), (6.0, false)] {
        let s = spec(
            &format!(r#"{{"type": "ewridge", "window_size": {window}}}"#),
            embargo,
        );
        let got = Bank::new(vec![s.clone()]);
        assert_eq!(got.is_err(), short, "{window}: {:?}", got.as_ref().err());
        let notice = s.window_runs_out_notice();
        assert_eq!(notice.is_some(), short, "{window}: {notice:?}");
        if short {
            let why = got.err().unwrap();
            let shown = format!("window_size is {window}, no longer than embargo 5");
            assert!(why.contains(&shown), "{why}");
            let notice = notice.unwrap();
            let shown = format!("window_size {window} is no longer than embargo 5");
            assert!(notice.contains(&shown), "{notice}");
            assert!(notice.contains("spec \"s\""), "{notice}");
        }
    }
    // With no embargo, any window is taken.
    let s = spec(r#"{"type": "ewridge", "window_size": 4.0}"#, "");
    assert!(Bank::new(vec![s.clone()]).is_ok());
    assert_eq!(s.window_runs_out_notice(), None);
}

/// A kind that keeps its rows counts its window in rows, and is held alike.
#[test]
fn a_row_window_no_longer_than_its_embargo_is_refused_too() {
    for (rows, short) in [(3, true), (8, false)] {
        // A row window takes no decay, so no half-life is given.
        let s: Spec = serde_json::from_str(&format!(
            r#"{{"name": "s", "model": {{"type": "expectile", "expectile": 0.5,
                "window_rows": {rows}}}, "targets": ["y"], "features": ["x"], "half_life": "inf",
                "embargo": 5.0}}"#
        ))
        .unwrap();
        let got = Bank::new(vec![s.clone()]);
        assert_eq!(got.is_err(), short, "{rows}: {:?}", got.as_ref().err());
        assert_eq!(s.window_runs_out_notice().is_some(), short, "{rows}");
    }
}

/// A bank saved with such a window loads, and says it will predict no more
/// once the rows it holds have left.
#[test]
fn a_loaded_window_within_its_embargo_is_told() {
    let s = spec(
        r#"{"type": "ewridge", "window_size": 4.0}"#,
        r#", "clock": "t", "gap_cap": 50.0, "embargo": 5.0"#,
    );
    let bank = Bank::built(vec![s]).unwrap();
    let mut back = Bank::load_bytes(&bank.save_bytes().unwrap(), None).unwrap();
    let notices = back.take_notices();
    assert!(
        notices
            .iter()
            .any(|n| n.contains("no prediction will come")),
        "{notices:?}"
    );
}

#[test]
fn a_check_of_a_constant_variance_is_refused_where_it_follows_the_mean() {
    let glm = r#"{"type": "glm", "family": "binomial"}"#;
    for key in ["emit_white", "emit_specification", "emit_tails"] {
        let flag = format!(r#", "{key}": true"#);
        let why = Bank::new(vec![spec(glm, &flag)]).err().unwrap();
        assert!(why.contains(key) && why.contains("a glm's"), "{key}: {why}");
        let got = Bank::new(vec![spec(EWRIDGE, &flag)]);
        assert!(got.is_ok(), "{key}: {:?}", got.err());
    }
}
