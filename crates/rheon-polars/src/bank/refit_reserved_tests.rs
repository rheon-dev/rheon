//! The reservations a bank keeps for its groups' refits.
use crate::{Bank, GroupKey, Spec};
use polars::prelude::*;

fn spec(extra: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {{"type": "huber", "huber_refit_rows": 1000,
            "refit_budget": 0.5}}, "targets": ["y"], "features": ["x"],
            "group": "g", "half_life": "inf", "coef_every": 0{extra}}}"#
    ))
    .unwrap()
}

fn rows(g: i64, n: usize) -> DataFrame {
    let x: Vec<f64> = (0..n).map(|i| ((i * 7) % 11) as f64 - 5.0).collect();
    let y: Vec<f64> = x.iter().map(|v| 2.0 * v + 1.0).collect();
    df!("g" => vec![g; n], "x" => &x, "y" => &y).unwrap()
}

const RESET: &str = r#", "drift_action": "reset", "emit_drift": true"#;

/// What a group of this spec reserves: its refit's most, in bytes.
const ONE: f64 = 216_000.0;

fn key(g: i64) -> GroupKey {
    GroupKey(Some(g.to_string()))
}

/// A spec that keeps each reservation for the bank's life (a drift reset
/// rebuilds a model, which refits again) under a budget of two groups: the
/// third group's refit is given up and reserves nothing, so the reserved
/// bytes stop at two groups'; and a group that leaves gives back what it
/// reserved, a group that gave its refit up nothing.
#[test]
fn a_group_that_leaves_gives_back_what_it_reserved() {
    let mut bank = Bank::new(vec![spec(RESET)]).unwrap();
    assert!(!bank.derived[0].returns_reservations);
    let mut seen = Vec::new();
    for g in 1..=3 {
        bank.fit_predict(&rows(g, 5)).unwrap();
        seen.push(bank.refit_reserved[0]);
    }
    assert_eq!(seen, [ONE, 2.0 * ONE, 2.0 * ONE]);
    // The third gave its refit up and reserved nothing: it gives nothing back.
    assert_eq!(bank.drop_groups(&[key(3)], Some(0)).unwrap(), 1);
    assert_eq!(bank.refit_reserved[0], 2.0 * ONE);
    assert_eq!(bank.drop_groups(&[key(1)], Some(0)).unwrap(), 1);
    assert_eq!(bank.refit_reserved[0], ONE);
    assert_eq!(bank.drop_groups(&[key(2)], Some(0)).unwrap(), 1);
    assert_eq!(bank.refit_reserved[0], 0.0);
}

/// Under the same spec whose groups close in the order of their keys, each
/// new group's first row closes every other group, each giving its
/// reservation back, so a group is admitted against its own alone: one
/// group's bytes are reserved after each, whatever the chunking.
#[test]
fn a_group_admitted_as_the_only_one_reserves_its_own() {
    let monotone = format!(r#", "group_close": "monotone"{RESET}"#);
    let mut bank = Bank::new(vec![spec(&monotone)]).unwrap();
    assert!(!bank.derived[0].returns_reservations);
    for g in 1..=4 {
        bank.fit_predict(&rows(g, 5)).unwrap();
        assert_eq!(bank.refit_reserved[0], ONE, "group {g}");
    }
    // Two new groups in one chunk: the later closes the earlier.
    let mut both = rows(5, 5);
    both.vstack_mut(&rows(6, 5)).unwrap();
    bank.fit_predict(&both).unwrap();
    assert_eq!(bank.refit_reserved[0], ONE);
}
