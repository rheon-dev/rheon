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
