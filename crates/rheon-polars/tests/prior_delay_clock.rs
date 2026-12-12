//! A `prior_from` parent and child with one row embargo, counted on the
//! same delay clock -- the same weight column, whose rows of weight 0 count
//! in no clock -- hand the child no label before its own row clock has
//! counted the embargo (hard rule 2; review 2026-12-11, GAP-03). A parent
//! whose weight differs is refused when the bank is built
//! (`bank/prior/prior_causality_tests.rs`); this is the side that is
//! accepted, perturbed one label at a time.

use polars::prelude::*;
use rheon_polars::{Bank, Spec};

const N: usize = 160;

fn spec_of(text: &str) -> Spec {
    serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

fn child_preds(y: &[f64], x: &[f64], w: &[f64]) -> Vec<u64> {
    let df = df!("x" => x, "y" => y, "w" => w).unwrap();
    let specs = vec![
        spec_of(
            r#"{"name": "p", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x"],
                "half_life": 30, "embargo": 5, "weight": "w"}"#,
        ),
        spec_of(
            r#"{"name": "c", "model": {"type": "ewridge", "prior_from": "p",
                "prior_weight": 5.0, "solve_every": 0.0, "max_rows_between_solves": 1},
                "targets": ["y"], "features": ["x"], "half_life": 30, "embargo": 5,
                "weight": "w", "min_weight": 0.0, "min_settled_frac": 0.0}"#,
        ),
    ];
    let out = Bank::new(specs).unwrap().fit_predict(&df).unwrap();
    let c = out.iter().find(|c| c.name() == "c").unwrap();
    c.as_materialized_series()
        .struct_()
        .unwrap()
        .field_by_name("pred_y")
        .unwrap()
        .f64()
        .unwrap()
        .iter()
        .map(|v| v.map_or(u64::MAX, f64::to_bits))
        .collect()
}

#[test]
fn a_row_embargo_on_one_weight_column_hands_the_child_no_label_early() {
    let x: Vec<f64> = (0..N).map(|i| (i as f64 * 0.37).sin()).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, v)| 2.0 * v + (i as f64 * 1.3).cos())
        .collect();
    // Runs of rows of weight 0, which count in no clock.
    let w: Vec<f64> = (0..N).map(|i| if i % 7 < 3 { 0.0 } else { 1.0 }).collect();
    let base = child_preds(&y, &x, &w);
    let mut moved_late = 0;
    for j in (40..120).filter(|&j| w[j] > 0.0) {
        let mut yj = y.clone();
        yj[j] += 1000.0;
        let p = child_preds(&yj, &x, &w);
        for r in j + 1..N {
            // The label is known once five rows of weight above 0 after it
            // have come, the row predicted among them if its weight is.
            let counted = (j + 1..=r).filter(|&i| w[i] > 0.0).count();
            if p[r] != base[r] {
                assert!(
                    counted >= 5,
                    "row {r} moved by label {j} after {counted} rows"
                );
                moved_late += 1;
            }
        }
    }
    assert!(moved_late > 0, "no label ever reached the child");
}
