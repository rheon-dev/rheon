//! A windowed fit is withheld once its window has emptied (PLAN 671).
//!
//! A model that cuts its window from snapshots of its running sums
//! (`ewridge`, `lasso`, `ew_cov`, `ew_class`, `marginal`, `ar`, `vector_ar`,
//! `spectral`) serves the fit of its last solve. After a halt longer than the
//! window that fit is made only of rows older than the window: `ewridge`
//! served it at the weight of the rows before the halt, where the models that
//! cut their window at each read (`krls`, `isotonic`, ...) served nothing.
//! The window ends at the row read, so once the newest row learned has left
//! it every row has, and the read is withheld, its weight 0 (hard rule 8),
//! until a row enters again.
//!
//! The oracles are the definition and the same model fed fewer rows: on the
//! row after a halt the window holds nothing, so its weight is 0 and there is
//! no fit; on the row after that the window holds the one row learned since,
//! and the fit is a fresh bank's fed that row alone. Both edges of the window
//! are run, at a halt exactly one window long, and either side of it.

use polars::prelude::*;
use rheon_codec::BankFiles;
use rheon_polars::{Bank, Spec};

/// The windowed models that cut their window from snapshots, each over the
/// one feature `x` (`spectral` transforms its target alone): the model's JSON with `{window}` where its window
/// settings go, and its targets and features.
const MODELS: [(&str, &str, &str); 8] = [
    (
        "ewridge",
        r#"{"type": "ewridge", "ridge": 1e-6, {window}}"#,
        r#""targets": ["y"], "features": ["x"],"#,
    ),
    (
        "lasso",
        r#"{"type": "lasso", "penalties": [0.1, 0.01], {window}}"#,
        r#""targets": ["y"], "features": ["x"],"#,
    ),
    (
        "ew_cov",
        r#"{"type": "ew_cov", "stats": ["mean"], {window}}"#,
        r#""features": ["x"],"#,
    ),
    (
        "ew_class",
        r#"{"type": "ew_class", "classes": ["a", "b"], "precision_prior": 1.0, {window}}"#,
        r#""targets": ["label"], "features": ["x"],"#,
    ),
    (
        "marginal",
        r#"{"type": "marginal", {window}}"#,
        r#""targets": ["y"], "features": ["x"],"#,
    ),
    (
        "ar",
        r#"{"type": "ar", "lags": 1, "ridge": 1e-6, {window}}"#,
        r#""targets": ["y"], "features": ["x"],"#,
    ),
    (
        "vector_ar",
        r#"{"type": "vector_ar", "lags": 1, "ridge": 1e-6, {window}}"#,
        r#""targets": ["y"], "features": ["x"],"#,
    ),
    (
        "spectral",
        r#"{"type": "spectral", "periods": [8.0], {window}}"#,
        r#""targets": ["y"], "features": [],"#,
    ),
];

const WINDOW: f64 = 8.0;

fn spec(kind: &str, closed: &str, rest: &str) -> Spec {
    let (_, model, targets) = MODELS.iter().find(|(k, _, _)| *k == kind).unwrap();
    let model = model.replace(
        "{window}",
        &format!(r#""window_size": {WINDOW}, "closed": "{closed}""#),
    );
    let text = format!(
        r#"{{"name": "m", "model": {model}, {targets} "half_life": "inf", {rest}
            "clock": "t"}}"#
    );
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

fn lcg(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// Rows at the clock values `t`, with weights `w`.
fn frame(t: &[f64], w: &[f64], seed: u64) -> DataFrame {
    let n = t.len();
    let mut r = lcg(seed);
    let x: Vec<f64> = (0..n).map(|_| r()).collect();
    let y: Vec<f64> = x.iter().map(|x| 0.5 + 2.0 * x + 0.1 * r()).collect();
    let label: Vec<&str> = (0..n)
        .map(|i| if (i * 7) % 3 == 0 { "a" } else { "b" })
        .collect();
    df!("t" => t, "x" => x, "y" => y, "label" => label, "w" => w).unwrap()
}

fn run(spec: &Spec, df: &DataFrame, size: usize) -> DataFrame {
    let mut bank = Bank::new(vec![spec.clone()]).unwrap();
    let size = if size == 0 { df.height() } else { size };
    let mut out: Option<DataFrame> = None;
    let mut start = 0;
    while start < df.height() {
        let piece = df.slice(start as i64, size);
        let got = DataFrame::new(piece.height(), bank.fit_predict(&piece).unwrap()).unwrap();
        match out.as_mut() {
            None => out = Some(got),
            Some(o) => {
                o.vstack_mut(&got).unwrap();
            }
        }
        start += size;
    }
    out.unwrap()
}

fn strukt(out: &DataFrame) -> StructChunked {
    out.column("m").unwrap().struct_().unwrap().clone()
}

fn field(out: &DataFrame, name: &str) -> Vec<Option<f64>> {
    strukt(out)
        .field_by_name(name)
        .unwrap()
        .cast(&DataType::Float64)
        .unwrap()
        .f64()
        .unwrap()
        .iter()
        .collect()
}

/// The struct without `coef` and `support_coef`, written at each chunk's last row
/// with no `coef_every` given, so moves with the chunking by design.
fn without_coef(out: &DataFrame) -> Vec<Series> {
    strukt(out)
        .fields_as_series()
        .into_iter()
        .filter(|s| !s.name().contains("coef"))
        .collect()
}

/// Every prediction field of the struct: the fields a read withholds.
fn pred_fields(out: &DataFrame) -> Vec<String> {
    strukt(out)
        .fields_as_series()
        .iter()
        .map(|s| s.name().to_string())
        .filter(|n| n.starts_with("pred") || n.starts_with("prob") || n.starts_with("mean"))
        .collect()
}

/// The row's `withheld_reason`; `"(no field)"` for a spec that writes none.
fn reason(out: &DataFrame, row: usize) -> Option<String> {
    let Ok(s) = strukt(out).field_by_name("withheld_reason") else {
        return Some("(no field)".to_string());
    };
    let s = s.cast(&DataType::String).unwrap();
    s.str().unwrap().get(row).map(str::to_string)
}

/// Whether `r` names an emptied read: the reason an empty window of a
/// model that cuts its window at each read is given, or the floor that
/// names it first (a model's own, as `ew_cov`'s), or no field to name it in.
fn names_emptied(r: Option<&str>) -> bool {
    matches!(
        r,
        Some("not_identified" | "below_min_weight" | "(no field)")
    )
}

/// 30 rows a unit apart, a halt of `gap`, then 6 rows a unit apart; with a
/// row of weight 0 inside the halt, one unit before its end, when `zero`.
fn halted(gap: f64, zero: bool) -> (Vec<f64>, Vec<f64>, usize) {
    let mut t: Vec<f64> = (0..30).map(f64::from).collect();
    let mut w = vec![1.0; 30];
    if zero && gap > 1.0 {
        t.push(29.0 + gap - 1.0);
        w.push(0.0);
    }
    let after = t.len();
    for k in 0..6 {
        t.push(29.0 + gap + f64::from(k));
        w.push(1.0);
    }
    (t, w, after)
}

/// Whether a read `gap` past the newest row learned finds the window empty.
fn emptied(closed: &str, gap: f64) -> bool {
    if closed == "right" {
        gap >= WINDOW
    } else {
        gap > WINDOW
    }
}

/// At a halt shorter than, exactly as long as and longer than the window,
/// under both edges: the first row after it (and a row of weight 0 inside
/// it) is withheld with its weight 0 exactly where the window has emptied,
/// the rows after it are read from the one row learned since, as a fresh
/// bank fed that row reads them, and nothing before the halt moves. One row
/// a chunk gives the same output to the bit.
#[test]
fn a_fit_is_withheld_once_its_window_has_emptied() {
    let mut failures = Vec::new();
    for (kind, _, _) in MODELS {
        for closed in ["right", "both"] {
            for gap in [WINDOW - 0.5, WINDOW, WINDOW + 0.5, 40.0] {
                let s = spec(
                    kind,
                    closed,
                    r#""gap_cap": 100.0, "weight": "w", "min_weight": 0.0,"#,
                );
                let (t, w, after) = halted(gap, true);
                let df = frame(&t, &w, 7);
                let whole = run(&s, &df, 0);
                let rows = run(&s, &df, 1);
                for (a, b) in without_coef(&whole).iter().zip(without_coef(&rows)) {
                    if !a.equals_missing(&b) {
                        failures.push(format!(
                            "{kind} {closed} {gap}: chunking moved {}: {a} {b}",
                            a.name()
                        ));
                    }
                }
                let ws = field(&whole, "weight_sum");
                let preds = pred_fields(&whole);
                let empty = emptied(closed, gap);
                // The row of weight 0 one unit before the halt's end, and
                // the first row after it.
                for (row, at) in [(after - 1, gap - 1.0), (after, gap)] {
                    let gone = emptied(closed, at);
                    let all_null = preds.iter().all(|p| field(&whole, p)[row].is_none());
                    if gone {
                        if ws[row] != Some(0.0) || !all_null {
                            failures.push(format!(
                                "{kind} {closed} gap {gap}: row {row} ({at} past the last \
                                 learned) not withheld: weight_sum {:?}",
                                ws[row]
                            ));
                        }
                        if !names_emptied(reason(&whole, row).as_deref()) {
                            failures.push(format!(
                                "{kind} {closed} gap {gap}: row {row} reason {:?}",
                                reason(&whole, row)
                            ));
                        }
                    } else if ws[row].is_none_or(|v| v <= 0.0) {
                        failures.push(format!(
                            "{kind} {closed} gap {gap}: row {row} withheld inside the window: \
                             weight_sum {:?}",
                            ws[row]
                        ));
                    }
                }
                if empty {
                    // The next row reads the one row learned since: a fresh
                    // bank's fed that row, to rounding (the window subtracts
                    // a snapshot where the fresh bank never added).
                    let tail = df.slice(after as i64, 2);
                    let fresh = run(&s, &tail, 0);
                    for p in &preds {
                        let (a, b) = (field(&whole, p)[after + 1], field(&fresh, p)[1]);
                        let close = match (a, b) {
                            (Some(a), Some(b)) => (a - b).abs() <= 1e-9 * (1.0 + b.abs()),
                            (None, None) => true,
                            _ => false,
                        };
                        if !close {
                            failures.push(format!(
                                "{kind} {closed} gap {gap}: {p} after the halt {a:?}, a fresh \
                                 bank's {b:?}"
                            ));
                        }
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A halt `gap_cap` caps below the window does not empty it: the model
/// forgets a capped gap as `gap_cap` long, so the rows before it are inside
/// the window when the next row is read, and the fit stands. `spectral`
/// clears its ring at a gap past `gap_cap`, as a lag ring is, and warms
/// again of its own accord, so it is not read here.
#[test]
fn a_halt_capped_below_the_window_keeps_the_fit() {
    for (kind, _, _) in MODELS.iter().filter(|(k, _, _)| *k != "spectral") {
        let s = spec(kind, "right", r#""gap_cap": 5.0, "min_weight": 0.0,"#);
        let (t, w, after) = halted(40.0, false);
        let df = frame(&t, &w, 11);
        let out = run(&s, &df, 0);
        let ws = field(&out, "weight_sum");
        assert!(
            ws[after].is_some_and(|v| v > 0.0),
            "{kind}: {:?}",
            ws[after]
        );
        assert!(
            !matches!(
                reason(&out, after).as_deref(),
                Some("not_identified" | "below_min_weight")
            ),
            "{kind}: {:?}",
            reason(&out, after)
        );
    }
}

/// Under a `min_weight`, the floor names the emptied read first, as it names
/// an empty window of a model that cuts its window at each read.
#[test]
fn a_min_weight_names_the_emptied_read() {
    let s = spec(
        "ewridge",
        "right",
        r#""gap_cap": 100.0, "min_weight": 2.0,"#,
    );
    let (t, w, after) = halted(40.0, false);
    let df = frame(&t, &w, 13);
    let out = run(&s, &df, 0);
    assert_eq!(field(&out, "weight_sum")[after], Some(0.0));
    assert_eq!(field(&out, "pred_y")[after], None);
    assert_eq!(reason(&out, after).as_deref(), Some("below_min_weight"));
}

/// `predict` against a bank reads the same window: a row inside the window
/// of the last row learned is served, a row past it is withheld, and the
/// bank is not moved.
#[test]
fn predict_withholds_past_the_window() {
    for (kind, _, _) in MODELS {
        let s = spec(kind, "right", r#""gap_cap": 100.0, "min_weight": 0.0,"#);
        let (t, w, _) = halted(1.0, false);
        let df = frame(&t, &w, 17);
        let mut bank = Bank::new(vec![s.clone()]).unwrap();
        bank.fit_predict(&df).unwrap();
        let last = *t.last().unwrap();
        let before = bank.save_bytes().unwrap();
        let query = frame(&[last + WINDOW - 0.5, last + WINDOW], &[1.0, 1.0], 19);
        let out = DataFrame::new(2, bank.predict(&query).unwrap()).unwrap();
        assert_eq!(
            bank.save_bytes().unwrap(),
            before,
            "{kind}: predict moved the bank"
        );
        let ws = field(&out, "weight_sum");
        assert!(ws[0].is_some_and(|v| v > 0.0), "{kind}: {ws:?}");
        assert_eq!(ws[1], Some(0.0), "{kind}: {ws:?}");
        assert!(
            names_emptied(reason(&out, 1).as_deref()),
            "{kind}: {:?}",
            reason(&out, 1)
        );
        for p in pred_fields(&out) {
            assert_eq!(field(&out, &p)[1], None, "{kind}: {p}");
        }
    }
}

/// PLAN 671's delayed cases, with 688: under an `embargo` each read cuts the
/// window at its own row, so after a halt longer than the window the rows
/// read before the first row after it is learned find the window empty and
/// are withheld, and the first read with that row inside is served, from
/// it alone (as a fresh bank fed the rows after the halt serves it), under a
/// `solve_every` longer than the window too: the emptied read brings the
/// solve due, so no fit from before the halt is read on the second row
/// after it (671's open case).
#[test]
fn under_an_embargo_a_halt_past_the_window_is_withheld_until_a_row_enters() {
    let mut failures = Vec::new();
    for (kind, _, _) in MODELS
        .iter()
        .filter(|(k, _, _)| *k != "ar" && *k != "vector_ar")
    {
        let rest = r#""gap_cap": 100.0, "min_weight": 0.0, "embargo": 2.0,"#;
        for every in [false, true] {
            if every && *kind != "ewridge" {
                continue;
            }
            let mut s = spec(kind, "right", rest);
            if every {
                let mut v = serde_json::to_value(&s).unwrap();
                v["model"]["solve_every"] = serde_json::json!(50.0);
                s = serde_json::from_value(v).unwrap();
            }
            let rest = if every { "solve_every 50" } else { "" };
            let (t, w, after) = halted(40.0, false);
            let df = frame(&t, &w, 23);
            let whole = run(&s, &df, 0);
            let ws = field(&whole, "weight_sum");
            let preds = pred_fields(&whole);
            for row in [after, after + 1] {
                let null = preds.iter().all(|p| field(&whole, p)[row].is_none());
                if ws[row] != Some(0.0) || !null || !names_emptied(reason(&whole, row).as_deref()) {
                    failures.push(format!(
                        "{kind} {rest}: row {row} not withheld: weight_sum {:?}, reason {:?}",
                        ws[row],
                        reason(&whole, row)
                    ));
                }
            }
            if ws[after + 2].is_none_or(|v| v <= 0.0) {
                failures.push(format!("{kind} {rest}: row {} withheld", after + 2));
            }
            let fresh = run(&s, &df.slice(after as i64, 3), 0);
            for p in &preds {
                let (a, b) = (field(&whole, p)[after + 2], field(&fresh, p)[2]);
                let close = match (a, b) {
                    (Some(a), Some(b)) => (a - b).abs() <= 1e-9 * (1.0 + b.abs()),
                    (None, None) => true,
                    _ => false,
                };
                if !close {
                    failures.push(format!("{kind} {rest}: {p} {a:?}, a fresh bank's {b:?}"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
