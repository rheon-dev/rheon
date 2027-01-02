//! `n_recovered` and `n_capped` in a bank's summary: the breaks `bocpd`
//! found by a run its `prune_below` alone drops, and the rows its byte cap
//! took a run its `max_break_date_error` would have kept.

use polars::prelude::*;
use rheon_core::{Bocpd, OnlineModel};

use crate::stream::bocpd_cfg;
use crate::{Bank, Spec};

const D: usize = 8;

/// 1,300 rows of eight normal features whose spread halves at row 300 and at
/// row 900 and doubles back at row 600: a halving is the break `prune_below`
/// alone misses, so there are two to recover.
fn rows() -> Vec<[f64; D]> {
    let mut s = 11u64;
    let mut uniform = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    (0..1300)
        .map(|t| {
            let sd = if (t / 300) % 2 == 1 { 0.5 } else { 1.0 };
            std::array::from_fn(|_| {
                let (u, v) = (uniform(), uniform());
                sd * (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
            })
        })
        .collect()
}

fn spec(model: &str) -> Spec {
    let names: Vec<String> = (0..D).map(|j| format!(r#""x{j}""#)).collect();
    serde_json::from_str(&format!(
        r#"{{"name": "b", "model": {model}, "features": [{}]}}"#,
        names.join(", ")
    ))
    .unwrap()
}

/// `n_recovered` and `n_capped` of a bank's summary after `rows`.
fn summed(spec: &Spec, rows: &[[f64; D]]) -> [Option<u64>; 2] {
    let columns = (0..D)
        .map(|j| {
            let x: Vec<f64> = rows.iter().map(|r| r[j]).collect();
            Column::new(format!("x{j}").into(), x)
        })
        .collect();
    let mut bank = Bank::new(vec![spec.clone()]).unwrap();
    bank.fit_predict(&DataFrame::new(rows.len(), columns).unwrap())
        .unwrap();
    let summary = bank.summary(0, None).unwrap();
    ["n_recovered", "n_capped"].map(|name| {
        let n = summary.column(name).unwrap().i64().unwrap().get(0);
        n.map(|n| u64::try_from(n).unwrap())
    })
}

/// The counts a summary gives are those of the model fed the same rows by
/// itself: the breaks recovered where nothing caps the runs, and the rows
/// capped under a cap of eight runs, `3 + 4 d` numbers each.
#[test]
fn a_summary_counts_the_breaks_recovered_and_the_rows_capped() {
    let rows = rows();
    let alone = |spec: &Spec| {
        let mut m = Bocpd::new(bocpd_cfg(spec).unwrap()).unwrap();
        for x in &rows {
            m.step(x, &[], 1.0, 1.0);
        }
        [m.n_recovered(), m.n_capped()]
    };
    let free = spec(r#"{"type": "bocpd"}"#);
    let [recovered, capped] = summed(&free, &rows);
    assert_eq!([recovered, capped], alone(&free));
    assert!(recovered >= Some(2), "{recovered:?}");
    assert_eq!(capped, Some(0));

    let bytes = 8 * 8 * (3 + 4 * D);
    let tight = spec(&format!(
        r#"{{"type": "bocpd", "max_state_bytes": {bytes}}}"#
    ));
    let [recovered, capped] = summed(&tight, &rows);
    assert_eq!([recovered, capped], alone(&tight));
    assert!(capped > Some(100), "{capped:?}");
}

/// A model that keeps no run by its place has neither count: null, not 0.
#[test]
fn a_model_that_keeps_no_run_by_its_place_counts_neither() {
    let rows = &rows()[..50];
    for model in [
        r#"{"type": "bocpd", "max_break_date_error": "inf"}"#,
        r#"{"type": "ew_cov"}, "half_life": 50.0"#,
    ] {
        assert_eq!(summed(&spec(model), rows), [None, None], "{model}");
    }
}
