//! A `prior_from` parent learns no target before its child may (PLAN
//! 584-tr): without a clock an embargo counts the rows of its spec's group,
//! so a parent pooled over a grouped child's groups releases each label
//! after fewer rows than the child does and passes it on in its
//! coefficients. That parent is refused when the bank is built, naming the
//! remedy, as `seqtest` refuses a test pooled over a side's groups
//! (`compare_causality_tests`); a grouped parent under a pooled child, the
//! same grouping, and any grouping on a clock are accepted.
use crate::{Bank, Spec};

fn spec(name: &str, extra: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "{name}", "model": {{"type": "ewridge"{}}}, "targets": ["y"],
            "features": ["x0"], "half_life": 100{extra}}}"#,
        if name == "c" {
            r#", "prior_from": "p", "prior_weight": 5.0"#
        } else {
            ""
        }
    ))
    .unwrap()
}

/// The bank over parent `p` and its child `c`, its error if refused.
fn build(p: &str, c: &str) -> Result<(), String> {
    Bank::new(vec![spec("p", p), spec("c", c)]).map(|_| ())
}

fn refused(p: &str, c: &str) -> String {
    build(p, c).expect_err("a parent whose row embargo passes sooner is refused")
}

const E5: &str = r#", "embargo": 5"#;
const GROUPED: &str = r#", "group": "g", "embargo": 5"#;

#[test]
fn a_row_embargo_pooled_over_a_childs_groups_is_refused_naming_the_remedy() {
    let e = refused(E5, GROUPED);
    assert!(
        e.contains(
            r#"spec "c": child sets embargo=5 in rows of its group "g", but prior_from="p" counts its embargo in rows of the whole bank, which pass sooner"#
        ),
        "{e}"
    );
    assert!(
        e.contains(
            r#"Give "p" group="g", or give both specs a clock and the embargo in its units."#
        ),
        "{e}"
    );
    // A longer parent embargo in bank rows is no cover: a group's rows can
    // be as sparse as the data makes them.
    refused(r#", "embargo": 50"#, GROUPED);
}

#[test]
fn a_parent_grouped_by_another_key_is_refused() {
    let e = refused(r#", "group": "h", "embargo": 5"#, GROUPED);
    assert!(
        e.contains(r#"counts its embargo in rows of group "h""#),
        "{e}"
    );
}

#[test]
fn the_same_grouping_a_grouped_parent_and_a_clock_are_accepted() {
    build(GROUPED, GROUPED).unwrap();
    build(r#", "group": "g", "embargo": 8"#, GROUPED).unwrap();
    // A pooled child counts every row; a grouped parent's rows pass no sooner.
    build(GROUPED, E5).unwrap();
    build(E5, E5).unwrap();
    // A child with no embargo learns at its row, before any parent.
    build("", r#", "group": "g""#).unwrap();
    // On a clock the embargo is time, whatever the groups.
    let clocked = r#", "clock": "t", "gap_cap": 10, "embargo": 5"#;
    build(clocked, &format!(r#"{clocked}, "group": "g""#)).unwrap();
}

// Review 2026-12-11, GAP-03: two embargoes compare only if they are
// counted on the same delay clock. On a clock that clock is the elapsed
// one, which a session change steps by `session_gap` where the clock
// restarts, and a step back larger than `restart_after_step_back`, or one
// `on_step_back` resets on, starts over; without a clock it counts the
// group's rows of weight above 0. A parent whose delay clock runs another
// way learns a label at another time than its child may use it, sooner on
// some rows, and is refused, the differences named.

const CLOCKED: &str = r#", "clock": "t", "gap_cap": 100, "embargo": 10, "session": "s""#;

#[test]
fn a_parent_counting_its_embargo_under_another_session_gap_is_refused() {
    let e = refused(
        &format!(r#"{CLOCKED}, "session_gap": 50"#),
        &format!(r#"{CLOCKED}, "session_gap": 1"#),
    );
    assert!(
        e.contains(
            r#"spec "c": child sets embargo=10, but prior_from="p" counts its embargo on a delay clock that runs another way: session_gap is 50 on "p" and 1 on "c""#
        ),
        "{e}"
    );
    assert!(
        e.contains(
            r#"Give "p" the same session, session_gap, restart_after_step_back and on_step_back as "c"."#
        ),
        "{e}"
    );
    // Both sides of it: the same session_gap is accepted, a longer parent
    // embargo with it too.
    build(
        &format!(r#"{CLOCKED}, "session_gap": 1"#),
        &format!(r#"{CLOCKED}, "session_gap": 1"#),
    )
    .unwrap();
    build(
        r#", "clock": "t", "gap_cap": 100, "embargo": 20, "session": "s", "session_gap": 1"#,
        &format!(r#"{CLOCKED}, "session_gap": 1"#),
    )
    .unwrap();
}

#[test]
fn a_parent_with_another_session_or_step_back_policy_is_refused() {
    let clock = r#", "clock": "t", "gap_cap": 100, "embargo": 10"#;
    let e = refused(clock, &format!(r#"{CLOCKED}, "session_gap": 1"#));
    assert!(
        e.contains(
            r#"session is none on "p" and "s" on "c"; session_gap is none on "p" and 1 on "c""#
        ),
        "{e}"
    );
    let e = refused(&format!(r#"{clock}, "restart_after_step_back": 5"#), clock);
    assert!(
        e.contains(r#"restart_after_step_back is 5 on "p" and none on "c""#),
        "{e}"
    );
    let e = refused(clock, &format!(r#"{clock}, "on_step_back": "skip""#));
    assert!(
        e.contains(r#"on_step_back is none on "p" and "skip" on "c""#),
        "{e}"
    );
    // A child with no delay learns at its row: nothing to compare.
    build(
        &format!(r#"{CLOCKED}, "session_gap": 1"#),
        r#", "clock": "t", "gap_cap": 100"#,
    )
    .unwrap();
}

#[test]
fn a_row_embargo_under_another_weight_column_is_refused_and_a_clock_is_not() {
    let e = refused(E5, r#", "embargo": 5, "weight": "w""#);
    assert!(
        e.contains(
            r#"counts its embargo on a delay clock that runs another way: weight is none on "p" and "w" on "c""#
        ),
        "{e}"
    );
    assert!(
        e.contains(
            r#"Give "p" the same session, session_gap, restart_after_step_back, on_step_back and weight as "c"."#
        ),
        "{e}"
    );
    build(
        r#", "embargo": 5, "weight": "w""#,
        r#", "embargo": 5, "weight": "w""#,
    )
    .unwrap();
    // On a clock a row of weight 0 releases nothing, for either spec, and
    // the time a label is known does not depend on it.
    let clocked = r#", "clock": "t", "gap_cap": 10, "embargo": 5"#;
    build(clocked, &format!(r#"{clocked}, "weight": "w""#)).unwrap();
}

/// 2.1.0 took a parent counting its embargo on another delay clock, so a
/// state saved with one still loads, re-saves as it was and is told (rule
/// 5, tier (a)); a new bank over its specs is refused.
#[test]
fn a_state_saved_with_another_delay_clock_loads_and_is_told() {
    let specs = vec![
        spec("p", &format!(r#"{CLOCKED}, "session_gap": 50"#)),
        spec("c", &format!(r#"{CLOCKED}, "session_gap": 1"#)),
    ];
    let saved = Bank::resuming(specs).unwrap().save_bytes().unwrap();
    let mut loaded = Bank::load_bytes(&saved, None).expect("a saved state loads");
    assert_eq!(loaded.save_bytes().unwrap(), saved);
    let notices = loaded.take_notices();
    assert!(
        notices
            .iter()
            .any(|n| n.contains("counts its embargo on a delay")
                && n.contains("a new bank refuses it")),
        "{notices:?}"
    );
    assert!(Bank::new(loaded.specs().to_vec()).is_err());
}
