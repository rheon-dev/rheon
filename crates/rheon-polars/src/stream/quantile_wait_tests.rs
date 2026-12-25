//! The warning that a `quantile` fit's own gate keeps it withheld: which
//! rows it waits on, and the Kish size it reads from a weighted stream.

use polars::prelude::*;

use crate::{Bank, Spec};

/// A `quantile` spec over four features, five coefficients, which need
/// `(11 + √97)/2 = 10.42` rows by Kish's size.
fn spec(extra: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {{"type": "quantile", "quantile": 0.5}}, "targets": ["y"],
            "features": ["x0", "x1", "x2", "x3"]{extra}}}"#
    ))
    .unwrap()
}

/// Rows at the clock values `t`, every weight `w`.
fn frame(t: &[f64], w: f64) -> DataFrame {
    let n = t.len();
    let mut cols: Vec<Column> = (0..4)
        .map(|j| {
            let v: Vec<f64> = (0..n)
                .map(|i| ((i * (7 + 6 * j) + i * i * (j + 1)) % 23) as f64 - 11.0)
                .collect();
            Column::new(format!("x{j}").into(), v)
        })
        .collect();
    let y: Vec<f64> = (0..n).map(|i| ((i * i * 5) % 17) as f64).collect();
    cols.push(Column::new("y".into(), y));
    cols.push(Column::new("t".into(), t.to_vec()));
    cols.push(Column::new("w".into(), vec![w; n]));
    DataFrame::new(n, cols).unwrap()
}

/// Rows of weight 3 and no clock: the weights' scale cancels in Kish's size,
/// which tops out at `(1 + λ)/(1 − λ) = 10.13` for a half-life of 3.5 rows,
/// under the 10.42 needed; the need's own half-life is
/// `1/−log2((need − 1)/(need + 1)) = 3.602` rows.
#[test]
fn a_weighted_fit_its_rate_keeps_withheld_says_so() {
    let t: Vec<f64> = (0..80).map(|i| i as f64).collect();
    let df = frame(&t, 3.0);
    let mut bank = Bank::new(vec![spec(r#", "half_life": 3.5, "weight": "w""#)]).unwrap();
    bank.fit_predict(&df).unwrap();
    assert_eq!(
        bank.take_notices(),
        [
            "spec \"m\": every prediction has been withheld (withheld_reason \"not_identified\") \
             for the last half-life, with the model within 5% of its steady state. At this \
             decay, the rows' effective number (Kish's size) tops out near 10.1, below the 10.5 \
             that the model's 5 coefficients need, so predictions stay withheld. Increase \
             half_life above 3.61, or use fewer features, as \
             https://github.com/rheon-dev/rheon/blob/main/docs/DIAGNOSTICS.md#is-it-ready \
             explains."
        ]
    );
}

/// The warning speaks of a half-life already spent withheld: on rows that
/// come a quarter apart and then two apart, at a half-life of 7, the fit
/// predicts, then the rows' size falls under the need, and the warning comes
/// a half-life after the first row withheld, not before.
#[test]
fn it_waits_a_half_life_of_withheld_rows() {
    let dense = 400;
    let t: Vec<f64> = (0..dense)
        .map(|i| 0.25 * i as f64)
        .chain((0..60).map(|i| 0.25 * dense as f64 + 2.0 * i as f64))
        .collect();
    let df = frame(&t, 1.0);
    let sp = spec(r#", "half_life": 7.0, "clock": "t", "gap_cap": 100.0"#);
    let mut bank = Bank::new(vec![sp]).unwrap();
    // The clock of the first row of the run of withheld rows in hand, and of
    // the row the warning came with.
    let (mut since, mut said) = (None, None);
    for (row, &now) in t.iter().enumerate() {
        let out = bank.fit_predict(&df.slice(row as i64, 1)).unwrap();
        let out = DataFrame::new(1, out).unwrap().unnest(["m"], None).unwrap();
        let pred = out.column("pred_y").unwrap().f64().unwrap().get(0);
        if pred.is_some_and(f64::is_finite) {
            since = None;
        } else {
            since.get_or_insert(now);
        }
        if !bank.take_notices().is_empty() {
            assert!(said.is_none(), "once, not again at {now}");
            said = Some((now, since.expect("a withheld row")));
        }
    }
    let (now, since) = said.expect("a warning");
    // The fit predicted through the dense rows; the run withheld is of the
    // sparse ones.
    assert!(since > 0.25 * dense as f64, "{since}");
    assert!((7.0..10.0).contains(&(now - since)), "{since} {now}");
}
