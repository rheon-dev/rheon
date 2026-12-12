//! A column `coef_prior` under a per-row `label_clock` reaches no
//! prediction before every target it may hold is known (hard rule 2;
//! review 2026-12-11, GAP-01).
//!
//! A row's value in the column is the prior after that row: fed from an
//! upstream spec's `coef` that learns with no delay, it holds the target of
//! that row and of every row before it. Under one shared delay those are
//! all known by the row's release. Under a label time that differs by row
//! they are not: a row with a short delay is learned before an earlier row
//! with a long one, and its value holds that earlier row's label. So a
//! row's value is applied only where no row before it, in the bank, has a
//! later label time; any other row is learned with the prior already in
//! place.
//!
//! The check is the review's: add 1,000 to one label at a time and count
//! the child's predictions that move at rows whose clock is before that
//! label's time. A causal fit moves none.

use polars::prelude::*;
use rheon_polars::{Bank, Spec};

const N: usize = 360;

fn spec_of(text: &str) -> Spec {
    serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

/// A small deterministic generator, so the test needs no data file.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.next().max(1e-300), self.next());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// The stream: an irregular clock, two features, a target, a group of two
/// symbols, and a label delay drawn per row from 0, 1, 5 and 40.
struct Stream {
    t: Vec<f64>,
    x1: Vec<f64>,
    x2: Vec<f64>,
    y: Vec<f64>,
    delay: Vec<f64>,
    g: Vec<&'static str>,
}

fn stream() -> Stream {
    let mut r = Lcg(7);
    let mut t = Vec::with_capacity(N);
    let mut now = 0.0;
    let (mut x1, mut x2, mut y, mut delay, mut g) = (vec![], vec![], vec![], vec![], vec![]);
    for _ in 0..N {
        now += 1.0 + (r.next() * 3.0).floor();
        t.push(now);
        let (a, b) = (r.normal(), r.normal());
        x1.push(a);
        x2.push(b);
        y.push(0.6 * a - 0.3 * b + r.normal());
        delay.push([0.0, 1.0, 5.0, 40.0][(r.next() * 4.0) as usize % 4]);
        g.push(if r.next() < 0.5 { "a" } else { "b" });
    }
    Stream {
        t,
        x1,
        x2,
        y,
        delay,
        g,
    }
}

/// Every output row of the spec named `name`, its `field`.
fn field(out: &[Column], name: &str, field: &str) -> Series {
    out.iter()
        .find(|c| c.name() == name)
        .unwrap()
        .as_materialized_series()
        .struct_()
        .unwrap()
        .field_by_name(field)
        .unwrap()
}

/// The child's `pred_y` on the stream with targets `y` and label times
/// `lab`, the upstream fit `upstream` (its JSON's extra keys) feeding the
/// child's column prior, the child's extra keys `child`, fed in chunks of
/// `chunk` rows.
fn child_preds(
    s: &Stream,
    y: &[f64],
    lab: &[f64],
    upstream: &str,
    child: &str,
    chunk: usize,
) -> Vec<u64> {
    let df = df!(
        "t" => &s.t, "x1" => &s.x1, "x2" => &s.x2, "y" => y, "lab" => lab, "g" => &s.g
    )
    .unwrap();
    let up = spec_of(&format!(
        r#"{{"name": "u", "model": {{"type": "ewridge"}}, "targets": ["y"],
            "features": ["x1", "x2"], "clock": "t", "half_life": 50.0, "gap_cap": 10.0,
            "coef_every": 0.0{upstream}}}"#
    ));
    let coef = field(
        &Bank::new(vec![up]).unwrap().fit_predict(&df).unwrap(),
        "u",
        "coef",
    );
    let mut df = df;
    df.with_column(coef.with_name("upc".into()).into()).unwrap();
    let c = spec_of(&format!(
        r#"{{"name": "c", "model": {{"type": "ewridge", "coef_prior": "upc",
            "prior_weight": 5.0}}, "targets": ["y"], "features": ["x1", "x2"], "clock": "t",
            "half_life": 50.0, "gap_cap": 10.0{child}}}"#
    ));
    let mut bank = Bank::new(vec![c]).unwrap();
    let mut out = Vec::with_capacity(N);
    let mut from = 0;
    while from < N {
        let n = chunk.min(N - from);
        let got = bank.fit_predict(&df.slice(from as i64, n)).unwrap();
        let p = field(&got, "c", "pred_y");
        out.extend(
            p.f64()
                .unwrap()
                .iter()
                .map(|v| v.map_or(u64::MAX, f64::to_bits)),
        );
        from += n;
    }
    out
}

/// Over the first rows with a delay of 40, each label perturbed alone by
/// 1,000: the number of the child's predictions that moved at rows whose
/// clock is before that label's time `known(j)`, and the number of labels.
fn early_cells(
    s: &Stream,
    lab: &[f64],
    upstream: &str,
    child: &str,
    known: &dyn Fn(usize) -> f64,
) -> (usize, usize) {
    let base = child_preds(s, &s.y, lab, upstream, child, N);
    let rows: Vec<usize> = (30..N - 60)
        .filter(|&j| s.delay[j] == 40.0)
        .take(6)
        .collect();
    let mut moved = 0;
    for &j in &rows {
        let mut y = s.y.clone();
        y[j] += 1000.0;
        let p = child_preds(s, &y, lab, upstream, child, N);
        moved += (j + 1..N)
            .filter(|&r| s.t[r] < known(j) && p[r] != base[r])
            .count();
    }
    (moved, rows.len())
}

fn per_row_labels(s: &Stream) -> Vec<f64> {
    s.t.iter().zip(&s.delay).map(|(t, d)| t + d).collect()
}

const LABELLED: &str = r#", "label_clock": "lab""#;

/// The review's case: an upstream with no delay, a child under a label
/// time that differs by row. Before the fix 102 cells moved early in the
/// review's run of the library (this stream: 62 over six labels).
#[test]
fn a_column_prior_under_per_row_label_times_moves_no_prediction_early() {
    let s = stream();
    let lab = per_row_labels(&s);
    let (moved, labels) = early_cells(&s, &lab, "", LABELLED, &|j| lab[j]);
    assert_eq!(labels, 6);
    assert_eq!(moved, 0, "predictions moved before their label was known");
}

/// The same, the child grouped by symbol and the upstream pooled over
/// both: a row of one symbol is learned before the other's long label is
/// known, and the pooled value holds that label.
#[test]
fn a_pooled_column_prior_reaches_no_group_before_a_label_of_another_is_known() {
    let s = stream();
    let lab = per_row_labels(&s);
    let child = r#", "label_clock": "lab", "group": "g""#;
    let (moved, _) = early_cells(&s, &lab, "", child, &|j| lab[j]);
    assert_eq!(moved, 0, "predictions moved before their label was known");
}

/// The review's controls, clean before the fix and after: the upstream
/// under the same `label_clock`, one constant delay on the child's
/// `label_clock`, and an `embargo`. A perturbed label does move the child's
/// predictions once it is known, so the count is not empty by accident.
#[test]
fn the_review_controls_stay_clean_and_a_label_moves_predictions_once_known() {
    let s = stream();
    let lab = per_row_labels(&s);
    assert_eq!(early_cells(&s, &lab, LABELLED, LABELLED, &|j| lab[j]).0, 0);
    let lab7: Vec<f64> = s.t.iter().map(|t| t + 7.0).collect();
    assert_eq!(early_cells(&s, &lab7, "", LABELLED, &|j| lab7[j]).0, 0);
    let embargo = r#", "embargo": 7.0"#;
    assert_eq!(early_cells(&s, &lab7, "", embargo, &|j| s.t[j] + 7.0).0, 0);
    // Once the label is known the prior and the fit both carry it.
    let j = (30..N).find(|&j| s.delay[j] == 40.0).unwrap();
    let mut y = s.y.clone();
    y[j] += 1000.0;
    let base = child_preds(&s, &s.y, &lab, "", LABELLED, N);
    let p = child_preds(&s, &y, &lab, "", LABELLED, N);
    assert!((j + 1..N).any(|r| s.t[r] >= lab[j] && p[r] != base[r]));
}

/// A row whose label time is the latest yet -- a tie included -- is
/// learned with its own value; one a single unit earlier than an earlier
/// row's is learned with the prior in place, and its value reaches no
/// prediction. Both sides of the boundary, by the value of one row's prior.
#[test]
fn a_rows_value_applies_at_the_latest_label_time_a_tie_included_and_not_below() {
    let n = 40;
    let t: Vec<f64> = (0..n).map(f64::from).collect();
    let x: Vec<f64> = t.iter().map(|v| (v * 0.7).sin()).collect();
    let y: Vec<f64> = x.iter().map(|v| 1.0 + 2.0 * v).collect();
    // Row 10's label comes at 30; row 11's at `l11`; the rest at their row.
    let run = |l11: f64, p11: f64| -> Vec<u64> {
        let lab: Vec<f64> = (0..n)
            .map(|i| match i {
                10 => 30.0,
                11 => l11,
                _ => t[i as usize],
            })
            .collect();
        let pc: ListChunked = (0..n)
            .map(|i| {
                let v = if i == 11 { p11 } else { 0.5 };
                Some(Series::new("".into(), &[0.0, v]))
            })
            .collect();
        let mut df = df!("t" => &t, "x" => &x, "y" => &y, "lab" => lab).unwrap();
        df.with_column(pc.into_series().with_name("pc".into()).into())
            .unwrap();
        let c = spec_of(
            r#"{"name": "c", "model": {"type": "ewridge", "coef_prior": "pc",
                "prior_weight": 50.0, "solve_every": 0.0, "max_rows_between_solves": 1},
                "targets": ["y"], "features": ["x"], "clock": "t", "half_life": 50.0,
                "gap_cap": 10.0, "label_clock": "lab"}"#,
        );
        let out = Bank::new(vec![c]).unwrap().fit_predict(&df).unwrap();
        field(&out, "c", "pred_y")
            .f64()
            .unwrap()
            .iter()
            .map(|v| v.map_or(u64::MAX, f64::to_bits))
            .collect()
    };
    // At the latest label time, a tie with row 10's: row 11's value is
    // applied when it is learned, at 30, and moves the predictions after.
    assert_ne!(run(30.0, 0.5), run(30.0, 9.0), "a tie is the latest label");
    // One unit before row 10's: the value may hold row 10's label, so it
    // is applied nowhere.
    assert_eq!(run(29.0, 0.5), run(29.0, 9.0), "a stale value was applied");
}

/// The fix keeps chunk invariance: the bank-wide latest label time is
/// carried from chunk to chunk.
#[test]
fn the_column_prior_under_label_times_is_chunk_invariant() {
    let s = stream();
    let lab = per_row_labels(&s);
    let child = r#", "label_clock": "lab", "group": "g""#;
    let whole = child_preds(&s, &s.y, &lab, "", child, N);
    for chunk in [1, 7, 64] {
        assert_eq!(
            child_preds(&s, &s.y, &lab, "", child, chunk),
            whole,
            "{chunk}"
        );
    }
}
