//! What a new bank refuses and a loaded state is spared (task 625 (1), (3)
//! and (4); review 2026-12-05, IMP-01, IMP-02, THY-01): each refusal names
//! the setting and the way out, and a state 2.1.0 saved with one still
//! loads, re-saves byte for byte, and is told by a notice (rule 5, tier (a)).
use crate::{Bank, Spec};

fn spec(json: &str) -> Spec {
    serde_json::from_str(json).unwrap()
}

/// `ewridge` over `x` with a column prior `pc` and `extra`.
fn column_prior(extra: &str) -> Spec {
    spec(&format!(
        r#"{{"name": "d", "model": {{"type": "ewridge", "coef_prior": "pc", "prior_weight": 5.0}},
            "targets": ["y"], "features": ["x"], "clock": "t", "gap_cap": 100,
            "half_life": 50{extra}}}"#
    ))
}

/// A forward window's formula target, as the Python builder writes it.
const FWD: &str = r#"{"name": "fwd", "formula": ["-", ["rewm_mean", ["col", "mid"], {"closed": "right", "half_life": 2.0, "min_samples": 1, "window_size": 5.0}], ["col", "mid"]]}"#;

fn refused(specs: Vec<Spec>) -> String {
    let e = Bank::new(specs)
        .map(|_| ())
        .expect_err("refused for a new bank");
    e.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn a_column_prior_beside_a_delay_is_refused_naming_the_delay_and_the_way_out() {
    // Undelayed, the column is a prior after the row and is accepted.
    Bank::new(vec![column_prior("")]).expect("no delay");
    let e = refused(vec![column_prior(r#", "embargo": 5"#)]);
    assert!(
        e.starts_with(
            r#"spec "d": coef_prior as a column ("pc") cannot be used beside embargo=5."#
        ),
        "{e}"
    );
    assert!(
        e.ends_with(
            "Shrink toward an upstream spec of the same bank with prior_from, which holds the \
             two delays apart, or leave out embargo."
        ),
        "{e}"
    );
    let e = refused(vec![column_prior(r#", "label_clock": "lt""#)]);
    assert!(e.contains(r#"beside label_clock="lt"."#), "{e}");
    assert!(e.ends_with("or leave out label_clock."), "{e}");
}

#[test]
fn a_column_prior_beside_a_formula_target_is_refused() {
    let s = spec(&format!(
        r#"{{"name": "d", "model": {{"type": "ewridge", "coef_prior": "pc", "prior_weight": 5.0}},
            "targets": [{FWD}], "features": ["x"], "clock": "t", "gap_cap": 100,
            "half_life": 50, "embargo": 5}}"#
    ));
    // The embargo is named first; without one the formula is.
    let e = refused(vec![s.clone()]);
    assert!(e.contains("beside embargo=5."), "{e}");
    let mut no_embargo = s;
    no_embargo.embargo = None;
    let e = refused(vec![no_embargo]);
    assert!(e.contains(r#"beside the formula target "fwd"."#), "{e}");
    assert!(e.ends_with("or give the target as a column."), "{e}");
}

/// A side over the forward target, and the test comparing two of them.
fn side(name: &str, half_life: f64) -> Spec {
    spec(&format!(
        r#"{{"name": "{name}", "model": {{"type": "ewridge"}}, "targets": [{FWD}],
            "features": ["x"], "clock": "t", "gap_cap": 100, "half_life": {half_life},
            "embargo": 5}}"#
    ))
}

#[test]
fn a_seqtest_whose_side_has_a_formula_target_is_refused() {
    let test = spec(
        r#"{"name": "c", "model": {"type": "seqtest", "a": "fast", "b": "slow"},
            "targets": ["fwd"], "features": [], "clock": "t", "gap_cap": 100, "embargo": 10}"#,
    );
    let e = refused(vec![side("fast", 5.0), side("slow", 50.0), test]);
    assert!(
        e.starts_with(
            r#"spec "c": seqtest a = "fast" has the formula target "fwd", which is known only once its window closes"#
        ),
        "{e}"
    );
    assert!(
        e.contains(
            "the test would count nothing on any row. Compare sides whose target is a column"
        ),
        "{e}"
    );
    assert!(e.contains("rheon.polars.stream.with_windows"), "{e}");
}

/// A parent and its child over the forward target, with `parent` and
/// `child` added to each.
fn pair(parent: &str, child: &str) -> Vec<Spec> {
    let one = |name: &str, model: &str, extra: &str| {
        let gap_cap = if extra.contains("gap_cap") {
            ""
        } else {
            r#", "gap_cap": 100"#
        };
        spec(&format!(
            r#"{{"name": "{name}", "model": {{"type": "ewridge"{model}}}, "targets": [{FWD}],
                "features": ["x"], "clock": "t", "half_life": 50, "embargo": 5{gap_cap}{extra}}}"#
        ))
    };
    vec![
        one("p", "", parent),
        one("c", r#", "prior_from": "p", "prior_weight": 5.0"#, child),
    ]
}

#[test]
fn a_prior_from_pair_with_windowed_targets_needs_one_clock_policy() {
    // The same policy: the same quantity, accepted.
    Bank::new(pair(r#", "group": "g""#, r#", "group": "g""#)).expect("same groups");
    // A pooled parent resolves the window across the groups.
    let e = refused(pair("", r#", "group": "g""#));
    assert!(
        e.starts_with(
            r#"spec "c": prior_from="p" shares the formula target "fwd", over a window operator"#
        ),
        "{e}"
    );
    assert!(
        e.contains(r#"the two differ: group is none on "p" and "g" on "c"."#),
        "{e}"
    );
    assert!(
        e.ends_with(
            r#"Give "p" the same group, clock, gap_cap, session, session_gap, restart_after_step_back and on_step_back as "c"."#
        ),
        "{e}"
    );
    // Every difference is named.
    let e = refused(pair(
        r#", "gap_cap": 50, "on_step_back": "skip""#,
        r#", "session": "s", "session_gap": "reset""#,
    ));
    assert!(
        e.contains(
            r#"gap_cap is 50 on "p" and 100 on "c"; session is none on "p" and "s" on "c"; session_gap is none on "p" and "reset" on "c"; on_step_back is "skip" on "p" and none on "c""#
        ),
        "{e}"
    );
}

#[test]
fn a_state_saved_with_a_refused_combination_loads_resaves_and_is_told() {
    // Built as 2.1.0 built it, without the refusals a load spares.
    let mut specs = pair("", r#", "group": "g""#);
    specs.push(column_prior(r#", "embargo": 5"#));
    let saved = Bank::resuming(specs)
        .expect("2.1.0 took it")
        .save_bytes()
        .unwrap();
    let mut loaded = Bank::load_bytes(&saved, None).expect("a saved state loads");
    assert_eq!(
        loaded.save_bytes().unwrap(),
        saved,
        "and re-saves as it was"
    );
    let notices = loaded.take_notices();
    let said = |start: &str| {
        notices.iter().any(|n| {
            let n = n.split_whitespace().collect::<Vec<_>>().join(" ");
            n.starts_with(start)
                && n.ends_with("A state saved with it still loads; a new bank refuses it.")
        })
    };
    assert!(
        said(r#"spec "c": prior_from="p" shares the formula target"#),
        "{notices:?}"
    );
    assert!(
        said(r#"spec "d": coef_prior as a column ("pc")"#),
        "{notices:?}"
    );
    // A new bank over the same specs is refused.
    assert!(Bank::new(loaded.specs().to_vec()).is_err());
}
