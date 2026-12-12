//! A `seqtest` comparing two specs counts no trial before either side's
//! label is released (PLAN 584-tr, review item 7): a side under an
//! `embargo` or `label_clock` the test does not carry is refused when the
//! bank is built, naming the remedy, and every timing that covers the
//! side's is accepted.
use crate::{Bank, Spec};

fn side(name: &str, extra: &str) -> Spec {
    let half_life = if extra.contains("half_life") {
        ""
    } else {
        r#", "half_life": 100"#
    };
    serde_json::from_str(&format!(
        r#"{{"name": "{name}", "model": {{"type": "ewridge"}}, "targets": ["y"],
            "features": ["x0"]{half_life}{extra}}}"#
    ))
    .unwrap()
}

fn test(extra: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "t", "model": {{"type": "seqtest", "a": "a", "b": "b"}},
            "targets": ["y"], "features": []{extra}}}"#
    ))
    .unwrap()
}

/// The bank over sides `a` and `b` and the test, its error if refused.
fn build(a: &str, b: &str, t: &str) -> Result<(), String> {
    Bank::new(vec![side("a", a), side("b", b), test(t)]).map(|_| ())
}

fn refused(a: &str, b: &str, t: &str) -> String {
    build(a, b, t).expect_err("a timing that leaks is refused")
}

const E5: &str = r#", "embargo": 5"#;

#[test]
fn an_embargoed_side_and_a_test_without_one_is_refused_naming_the_remedy() {
    let e = refused(E5, E5, "");
    assert!(
        e.contains(r#"spec "t": seqtest a = "a" sets embargo=5"#),
        "{e}"
    );
    assert!(e.contains(r#"but "t" has no embargo"#), "{e}");
    assert!(
        e.contains(r#"Set "t"'s embargo to at least 5, on the same clock as "a"."#),
        "{e}"
    );
}

#[test]
fn each_side_is_checked_by_its_own_name() {
    let e = refused("", E5, "");
    assert!(e.contains(r#"seqtest b = "b" sets embargo=5"#), "{e}");
}

#[test]
fn a_shorter_embargo_is_refused_and_an_equal_or_longer_one_accepted() {
    let e = refused(E5, "", r#", "embargo": 4.5"#);
    assert!(e.contains(r#"but "t" has the shorter embargo=4.5"#), "{e}");
    assert!(e.contains(r#"Set "t"'s embargo to at least 5."#), "{e}");
    build(E5, E5, E5).unwrap();
    build(E5, "", r#", "embargo": 8"#).unwrap();
}

#[test]
fn sides_without_a_delay_need_none_and_a_test_may_wait_longer() {
    build("", "", "").unwrap();
    build("", "", E5).unwrap();
}

#[test]
fn an_embargo_on_another_clock_cannot_be_compared() {
    let clocked = r#", "clock": "c", "gap_cap": 10, "embargo": 5"#;
    let e = refused(clocked, "", E5);
    assert!(
        e.contains(r#"sets embargo=5 on clock=Some("c"), but "t" uses clock=None"#),
        "{e}"
    );
    build(clocked, "", clocked).unwrap();
}

#[test]
fn an_embargo_in_other_units_is_refused() {
    let side_s = r#", "clock": "c", "gap_cap": "1h", "half_life": "1h", "embargo": "5s""#;
    let test_n = r#", "clock": "c", "gap_cap": 3600, "embargo": 5"#;
    let e = refused(side_s, "", test_n);
    assert!(e.contains("use incompatible units"), "{e}");
    build(
        side_s,
        "",
        r#", "clock": "c", "gap_cap": "1h", "embargo": "5s""#,
    )
    .unwrap();
}

#[test]
fn a_label_clock_must_be_the_sides_own() {
    let lc = r#", "clock": "c", "gap_cap": 10, "label_clock": "l""#;
    let e = refused(lc, "", "");
    assert!(
        e.contains(r#"seqtest a = "a" uses label_clock="l" (clock=Some("c"))"#),
        "{e}"
    );
    assert!(
        e.contains(r#"Give "t" label_clock="l" and clock=Some("c"), as "a" has."#),
        "{e}"
    );
    refused(
        lc,
        "",
        r#", "clock": "c", "gap_cap": 10, "label_clock": "l2""#,
    );
    refused(
        lc,
        "",
        r#", "clock": "c2", "gap_cap": 10, "label_clock": "l""#,
    );
    build(lc, "", lc).unwrap();
}

#[test]
fn a_row_embargo_pooled_over_a_sides_groups_is_refused() {
    let grouped = r#", "group": "g", "embargo": 5"#;
    let e = refused(grouped, "", E5);
    assert!(
        e.contains(r#"sets embargo=5 in rows of its group "g", but "t" counts its embargo in rows of the whole bank"#),
        "{e}"
    );
    assert!(e.contains(r#"Give "t" group="g""#), "{e}");
    let e = refused(grouped, "", r#", "group": "h", "embargo": 5"#);
    assert!(e.contains(r#"in rows of group "h""#), "{e}");
    build(grouped, "", grouped).unwrap();
    // A pooled side counts every row; a grouped test's rows pass no sooner.
    build(E5, "", grouped).unwrap();
    // On a clock the embargo is time, whatever the groups.
    let clocked = r#", "clock": "c", "gap_cap": 10, "embargo": 5"#;
    build(&format!(r#"{clocked}, "group": "g""#), "", clocked).unwrap();
}

/// Review 2026-12-11, GAP-03: a side's embargo counted under another
/// `session_gap` than the test's is refused, the difference named.
#[test]
fn a_test_counting_its_embargo_under_another_session_gap_is_refused() {
    let clocked = r#", "clock": "t", "gap_cap": 100, "embargo": 10, "session": "s""#;
    let side = format!(r#"{clocked}, "session_gap": 1"#);
    let e = refused(&side, "", &format!(r#"{clocked}, "session_gap": 50"#));
    assert!(
        e.contains(r#"session_gap is 50 on "t" and 1 on "a""#),
        "{e}"
    );
    build(&side, "", &side).unwrap();
}
