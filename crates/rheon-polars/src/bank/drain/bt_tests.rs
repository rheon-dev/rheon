//! What a drain releases and learns with, and what `predict` hands a group
//! it has never seen: the count, the parent's coefficients a `prior_from`
//! child reads, each against its definition.

use super::*;
use polars::prelude::*;

fn spec(text: &str) -> Spec {
    serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

/// An `ewridge` on `x` and `y` under `keys` in its model and `more` beside.
fn ridge(name: &str, keys: &str, more: &str) -> Spec {
    spec(&format!(
        r#"{{"name": "{name}", "model": {{"type": "ewridge", "solve_every": 0.0,
            "max_rows_between_solves": 1{keys}}}, "targets": ["y"], "features": ["x"],
            "clock": "t", "gap_cap": 100.0, "half_life": "inf",
            "max_error_inflation": "inf"{more}}}"#
    ))
}

/// `n` rows at clocks 0, 1, ..., with `y` near `0.5 + 2 x`, in `group` a.
fn frame(n: usize) -> DataFrame {
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let x: Vec<f64> = (0..n).map(|i| (i % 7) as f64 - 3.0).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 0.5 + 2.0 * x[i] + 0.1 * ((i % 3) as f64 - 1.0))
        .collect();
    df!("t" => t, "x" => x, "y" => y, "g" => vec!["a"; n]).unwrap()
}

/// A row waits `embargo` units: after rows at 0 to 9 and a wait of 2.5, those
/// at 7, 8 and 9 are held in each spec. A drain releases, and counts, the
/// ones whose wait has ended by its clock, over the specs it is given.
#[test]
fn a_drain_counts_the_rows_it_releases() {
    let specs = vec![
        ridge("a", "", r#", "embargo": 2.5"#),
        ridge("b", "", r#", "embargo": 2.5"#),
    ];
    let mut bank = Bank::new(specs).unwrap();
    bank.fit_predict(&frame(10)).unwrap();
    assert_eq!(bank.drain_to(ClockValue::F64(9.0)).unwrap(), 0);
    // The row at 7 alone has waited by 10, in one spec.
    assert_eq!(
        bank.drain_to_selected(ClockValue::F64(10.0), Some(1), None)
            .unwrap(),
        1
    );
    // The row at 7 in the other, and the rows at 8 and 9 in both.
    assert_eq!(bank.drain_to(ClockValue::F64(100.0)).unwrap(), 5);
    assert_eq!(bank.drain_to(ClockValue::F64(101.0)).unwrap(), 0);
}

/// A `prior_from` child learns its released rows toward its parent's ready
/// coefficients: the parent's own fit, in the order `coef` gives it.
#[test]
fn a_child_reads_its_parents_coefficients() {
    let specs = vec![
        ridge("p", "", ""),
        ridge("c", r#", "prior_from": "p", "prior_weight": 2.0"#, ""),
    ];
    let mut bank = Bank::new(specs).unwrap();
    bank.fit_predict(&frame(20)).unwrap();
    let parent = bank.coef(0, None).unwrap()[0].coef.clone().unwrap();
    assert!(
        (parent[0] - 0.5).abs() < 0.1 && (parent[1] - 2.0).abs() < 0.1,
        "{parent:?}"
    );
    let read = read_parent_post(
        &bank.specs,
        &bank.derived,
        &bank.states,
        None,
        1,
        &GroupKey::ungrouped(),
    );
    assert_eq!(read, Some(parent));
}

/// A group the child has never seen is scored by its parent's live
/// coefficients, and `predict` scores it as `fit_predict` would.
#[test]
fn predict_hands_a_new_group_its_parents_coefficients() {
    let specs = vec![
        ridge("p", "", ""),
        ridge(
            "c",
            r#", "prior_from": "p", "prior_weight": 2.0"#,
            r#", "group": "g""#,
        ),
    ];
    let mut bank = Bank::new(specs).unwrap();
    bank.fit_predict(&frame(20)).unwrap();
    let probe = df!("t" => [20.0], "x" => [1.5], "y" => [0.0], "g" => ["new"]).unwrap();
    let pred = |out: &[Column], name: &str| {
        let s = out.iter().find(|c| c.name() == name).unwrap();
        let s = s
            .as_materialized_series()
            .struct_()
            .unwrap()
            .field_by_name("pred_y")
            .unwrap();
        s.f64().unwrap().get(0)
    };
    let out = bank.predict(&probe).unwrap();
    let (parent, child) = (pred(&out, "p"), pred(&out, "c"));
    let parent = parent.expect("the parent predicts");
    assert!((parent - 3.5).abs() < 0.2, "{parent}");
    let child = child.expect("the child predicts by its parent's coefficients");
    assert!((child - parent).abs() < 1e-9, "{child} {parent}");
    let learned = bank.fit_predict(&probe).unwrap();
    assert_eq!(pred(&learned, "c"), Some(child));
}
