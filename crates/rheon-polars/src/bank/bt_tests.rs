//! What a bank says of its groups, and the refusal of a chunk that would
//! take a state past its bound, before any of it is learned.

use super::*;
use polars::prelude::*;

fn spec(text: &str) -> Spec {
    serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

/// `n` rows at clocks 0, 1, ..., the first `b` of them in group b.
fn frame(n: usize, b: usize) -> DataFrame {
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let x: Vec<f64> = (0..n).map(|i| (i % 7) as f64 - 3.0).collect();
    let y: Vec<f64> = (0..n).map(|i| 0.5 + 2.0 * x[i]).collect();
    let g: Vec<&str> = (0..n).map(|i| if i < b { "b" } else { "a" }).collect();
    df!("t" => t, "x" => x, "y" => y, "g" => g).unwrap()
}

/// `summary` has one row per group, in key order, counting the rows the
/// group was given.
#[test]
fn a_summary_counts_each_groups_rows() {
    let s = spec(
        r#"{"name": "p", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x"],
            "clock": "t", "gap_cap": 100.0, "half_life": "inf", "group": "g"}"#,
    );
    let mut bank = Bank::new(vec![s]).unwrap();
    bank.fit_predict(&frame(10, 3)).unwrap();
    let out = bank.summary(0, None).unwrap();
    let group: Vec<Option<&str>> = out.column("group").unwrap().str().unwrap().iter().collect();
    assert_eq!(group, [Some("a"), Some("b")]);
    let rows = out.column("rows_processed").unwrap();
    let rows = rows.cast(&DataType::UInt64).unwrap();
    let rows: Vec<Option<u64>> = rows.u64().unwrap().iter().collect();
    assert_eq!(rows, [Some(7), Some(3)]);
}

/// A chunk that would hold more rows for their labels than `max_held_rows`
/// is refused whole, before any group learns from it: the bank's state is
/// what it was.
#[test]
fn a_chunk_past_the_held_rows_bound_teaches_nothing() {
    let s = spec(
        r#"{"name": "p", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x"],
            "clock": "t", "gap_cap": 100.0, "half_life": 40.0, "embargo": 10.0,
            "max_held_rows": 12, "group": "g"}"#,
    );
    let mut bank = Bank::new(vec![s]).unwrap();
    bank.fit_predict(&frame(5, 0)).unwrap();
    let before = bank.save_bytes().unwrap();
    // Group b's rows are learned as they go; group a's would pile up.
    let mut long = frame(30, 4);
    let t: Vec<f64> = (0..30)
        .map(|i| {
            100.0
                + if i < 4 {
                    20.0 * i as f64
                } else {
                    80.0 + i as f64 / 10.0
                }
        })
        .collect();
    long.with_column(Column::new("t".into(), t)).unwrap();
    let err = bank.fit_predict(&long).unwrap_err().to_string();
    assert!(err.contains("max_held_rows = 12"), "{err}");
    assert_eq!(bank.save_bytes().unwrap(), before);
}
