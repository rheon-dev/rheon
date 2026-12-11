//! A `prior_from` child reads its parent's fit only as the parent held it at
//! a row's own clock (hard rule 2), and a delayed child's released rows are
//! learned with the parent's post-row fit. The Python suite holds the first
//! (`tests/test_prior_out_of_sample.py`); `cargo mutants` runs only these.

use polars::prelude::*;
use rheon_polars::{Bank, Spec};

fn spec_of(text: &str) -> Spec {
    serde_json::from_str(text).unwrap()
}

/// A pooled parent under an embargo of 10 (a stale row skipped), read by a
/// child grouped by `sym` with no embargo of its own.
fn pooled(on_step_back: &str) -> Vec<Spec> {
    vec![
        spec_of(&format!(
            r#"{{"name": "parent", "model": {{"type": "ewridge"}}, "targets": ["y"],
                "features": ["x"], "clock": "ts", "embargo": 10.0, "gap_cap": 100.0,
                "half_life": 100.0, "min_weight": 1.0, "min_settled_frac": 0.0,
                "weight": "wp", "on_step_back": "{on_step_back}"}}"#
        )),
        spec_of(
            r#"{"name": "child", "model": {"type": "ewridge", "prior_from": "parent",
                "prior_weight": 10.0, "prior_include_intercept": true, "solve_every": 0.0,
                "max_rows_between_solves": 1},
                "targets": ["y"], "features": ["x"], "clock": "ts", "gap_cap": 100.0,
                "half_life": 100.0, "group": "sym", "min_weight": 0.0,
                "min_settled_frac": 0.0}"#,
        ),
    ]
}

fn child_preds(specs: Vec<Spec>, df: &DataFrame, chunk: usize) -> Vec<Option<f64>> {
    let mut bank = Bank::new(specs).unwrap();
    let mut out = Vec::new();
    let mut from = 0;
    while from < df.height() {
        let n = chunk.min(df.height() - from);
        let got = bank.fit_predict(&df.slice(from as i64, n)).unwrap();
        let s = got.iter().find(|c| c.name() == "child").unwrap();
        let pred = s
            .as_materialized_series()
            .struct_()
            .unwrap()
            .field_by_name("pred_y")
            .unwrap();
        out.extend(pred.f64().unwrap().iter());
        from += n;
    }
    out
}

/// The parent skips MSFT's stale rows (`on_step_back = "skip"`): its state
/// has learned AAPL's ts=0 labels, released at ts=10, and a child must take
/// no fit from it at the rows behind its clock. The oracle is a twin whose
/// parent never saw AAPL's ts=10 row (weight 0 there, which releases
/// nothing and moves no clock): on the rows behind, the child predicts as
/// the twin's does. The warm frame's last row says 2, from its own rows.
/// (`delete !` of `!plan.behind` in the capture of a row the stream does not
/// accept, `Stream::run_instance`.)
#[test]
fn a_child_takes_no_fit_from_a_skipped_parent_row_behind_its_clock() {
    let frames = [
        df!("sym" => ["AAPL", "AAPL", "MSFT", "MSFT"], "ts" => [0.0, 10.0, 2.0, 3.0],
            "x" => [0.0, 0.0, 0.0, 0.0], "y" => [100.0, 0.0, 0.0, 0.0],
            "wp" => [1.0, 1.0, 1.0, 1.0])
        .unwrap(),
        df!("sym" => ["AAPL", "AAPL", "MSFT", "MSFT", "AAPL", "MSFT", "MSFT"],
            "ts" => [0.0, 0.0, 1.0, 1.5, 10.0, 2.0, 3.0],
            "x" => [1.0, -1.0, 1.0, -1.0, 0.0, 0.5, 2.0],
            "y" => [100.0, 100.0, 1.0, -1.0, 0.0, 0.5, 2.0],
            "wp" => [1.0; 7])
        .unwrap(),
    ];
    for df in frames {
        let n = df.height();
        let late = n - 3;
        let mut wp = vec![1.0; n];
        wp[late] = 0.0;
        let mut twin = df.clone();
        twin.with_column(Column::new("wp".into(), wp)).unwrap();
        let got = child_preds(pooled("skip"), &df, n);
        let want = child_preds(pooled("skip"), &twin, n);
        assert_eq!(got[n - 2..], want[n - 2..], "{got:?} against {want:?}");
        for chunk in [1, 2, 3] {
            assert_eq!(
                child_preds(pooled("skip"), &df, chunk),
                got,
                "chunk {chunk}"
            );
        }
    }
}

/// A child under an `embargo` learns each released row with the parent's
/// fit after that row: with no column `coef_prior` the held rows carry no
/// prior of their own, and the parent's is read. Group `b` has y = 0 and the
/// pooled parent, which also sees group `a`'s y = 10x, a slope between; with
/// a prior weight of 1e6 the child's slope in `b` stays at the parent's.
/// (`>` against `>=` in `held_prior > 0`, `Stream::run_instance`.)
#[test]
fn a_delayed_child_learns_released_rows_with_its_parents_fit() {
    let n = 60;
    let t: Vec<f64> = (0..n).map(|i| (i / 2) as f64).collect();
    let g: Vec<&str> = (0..n).map(|i| if i % 2 == 0 { "a" } else { "b" }).collect();
    let x: Vec<f64> = (0..n).map(|i| 1.0 + ((i / 2) % 5) as f64).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| if i % 2 == 0 { 10.0 * x[i] } else { 0.0 })
        .collect();
    let df = df!("t" => t, "g" => g, "x" => x, "y" => y).unwrap();
    let specs = vec![
        spec_of(
            r#"{"name": "parent", "model": {"type": "ewridge"}, "targets": ["y"],
                "features": ["x"], "clock": "t", "embargo": 2.0, "gap_cap": 100.0,
                "half_life": 100.0, "min_weight": 0.0, "min_settled_frac": 0.0}"#,
        ),
        spec_of(
            r#"{"name": "child", "model": {"type": "ewridge", "prior_from": "parent",
                "prior_weight": 1e6, "solve_every": 0.0, "max_rows_between_solves": 1},
                "targets": ["y"], "features": ["x"], "clock": "t", "embargo": 2.0,
                "group": "g", "gap_cap": 100.0, "half_life": 100.0, "min_weight": 0.0,
                "min_settled_frac": 0.0}"#,
        ),
    ];
    let got = child_preds(specs, &df, n);
    let xs: Vec<f64> = (0..n).map(|i| 1.0 + ((i / 2) % 5) as f64).collect();
    for i in 20..n {
        let p = got[i].unwrap();
        assert!(
            (p - 5.0 * xs[i]).abs() < 0.1,
            "row {i}: {p} against {}",
            5.0 * xs[i]
        );
    }
}
