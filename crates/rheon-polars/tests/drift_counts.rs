//! The trees' and the rules' own changes on a drift through the bank (PLAN
//! 819): `arf_*`'s trees replaced and `hat_*`'s subtrees replaced by their
//! alternates (`emit_n_replaced`), `amrules`' rules dropped
//! (`emit_n_dropped`). For each kind, on a stream whose concept turns over
//! halfway: the field is absent by default and an `Int64` under the switch,
//! never null, starting at 0, never falling and moving after the change; it
//! is pre-target, the count at row `i` being `summary()`'s total of a bank fed
//! the first `i` rows; it is chunk invariant; the switch moves no other field;
//! and `summary()` writes null for both counts on another kind.

use polars::prelude::*;
use rheon_polars::{Bank, Spec};

const N: usize = 3_000;

fn lcg(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// A boundary and a plane in two of four features, each turned over halfway.
fn frame() -> DataFrame {
    let mut r = lcg(11);
    let (mut x, mut lbl, mut y) = (vec![Vec::new(); 4], Vec::new(), Vec::new());
    for i in 0..N {
        let row: Vec<f64> = (0..4).map(|_| r()).collect();
        let after = i >= N / 2;
        let pos = (row[0] + row[1] > 0.0) != after;
        lbl.push(if pos { "pos" } else { "neg" });
        let plane = 3.0 * row[0] - 2.0 * row[1] + 0.1 * r();
        y.push(if after { 4.0 - plane } else { plane });
        for (c, v) in x.iter_mut().zip(row) {
            c.push(v);
        }
    }
    df!(
        "x0" => &x[0], "x1" => &x[1], "x2" => &x[2], "x3" => &x[3],
        "lbl" => lbl, "y" => y
    )
    .unwrap()
}

/// Each kind: the model's keys, its targets, its switch and the field the
/// switch adds.
const KINDS: &[(&str, &str, &str, &str, &str)] = &[
    (
        "arf_classifier",
        r#""classes": ["neg", "pos"], "n_models": 5"#,
        r#"["lbl"]"#,
        "emit_n_replaced",
        "n_replaced",
    ),
    (
        "arf_regressor",
        r#""n_models": 5"#,
        r#"["y"]"#,
        "emit_n_replaced",
        "n_replaced_y",
    ),
    (
        "hat_classifier",
        r#""classes": ["neg", "pos"], "grace_period": 50.0, "delta": 1e-4"#,
        r#"["lbl"]"#,
        "emit_n_replaced",
        "n_replaced",
    ),
    (
        "hat_regressor",
        r#""grace_period": 50.0, "delta": 1e-4"#,
        r#"["y"]"#,
        "emit_n_replaced",
        "n_replaced_y",
    ),
    (
        "hoeffding_tree_classifier",
        r#""classes": ["neg", "pos"], "grace_period": 50.0, "delta": 1e-4, "alternate_share": 0.3"#,
        r#"["lbl"]"#,
        "emit_n_replaced",
        "n_replaced",
    ),
    (
        "hoeffding_tree_regressor",
        r#""grace_period": 50.0, "delta": 1e-4, "alternate_share": 0.3"#,
        r#"["y"]"#,
        "emit_n_replaced",
        "n_replaced_y",
    ),
    (
        "amrules",
        r#""n_min": 20.0"#,
        r#"["y"]"#,
        "emit_n_dropped",
        "n_dropped_y",
    ),
];

fn spec(kind: &str, keys: &str, targets: &str, switch: Option<&str>) -> Spec {
    let on = switch.map_or(String::new(), |s| format!(r#", "{s}": true"#));
    let text = format!(
        r#"{{"name": "m", "model": {{"type": "{kind}", {keys}{on}}}, "targets": {targets},
            "features": ["x0", "x1", "x2", "x3"]}}"#
    );
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

fn fit(spec: &Spec, df: &DataFrame) -> (Bank, StructChunked) {
    let mut bank = Bank::new(vec![spec.clone()]).unwrap();
    let cols = bank.fit_predict(df).unwrap();
    let out = DataFrame::new(df.height(), cols).unwrap();
    let s = out.column("m").unwrap().struct_().unwrap().clone();
    (bank, s)
}

fn total(bank: &Bank, field: &str) -> Option<i64> {
    let column = if field.starts_with("n_dropped") {
        "n_dropped"
    } else {
        "n_replaced"
    };
    bank.summary(0, None)
        .unwrap()
        .column(column)
        .unwrap()
        .i64()
        .unwrap()
        .get(0)
}

#[test]
fn each_kind_counts_its_changes_before_the_row() {
    let df = frame();
    for &(kind, keys, targets, switch, field) in KINDS {
        let (_, plain) = fit(&spec(kind, keys, targets, None), &df);
        assert!(
            plain.field_by_name(field).is_err(),
            "{kind}: {field} off by default"
        );
        let on = spec(kind, keys, targets, Some(switch));
        let (bank, out) = fit(&on, &df);
        let got = out.field_by_name(field).unwrap();
        assert_eq!(got.dtype(), &DataType::Int64, "{kind}");
        let counts: Vec<i64> = got
            .i64()
            .unwrap()
            .iter()
            .map(|v| v.expect("never null"))
            .collect();
        assert_eq!(counts[0], 0, "{kind}");
        assert!(
            counts.windows(2).all(|w| w[0] <= w[1]),
            "{kind}: a count never falls"
        );
        let last = *counts.last().unwrap();
        assert!(
            last > 0,
            "{kind}: no change counted after the concept turned over"
        );
        // The switch adds its field and moves no other.
        for f in plain.fields_as_series() {
            assert!(
                f.equals_missing(&out.field_by_name(f.name()).unwrap()),
                "{kind}: {} moved",
                f.name()
            );
        }
        // Pre-target: row i reads what the first i rows left.
        let first = counts.iter().position(|&c| c > 0).unwrap();
        for i in [first - 1, first, first + 1, N / 2, N - 1] {
            let mut part = Bank::new(vec![on.clone()]).unwrap();
            part.fit_predict(&df.slice(0, i)).unwrap();
            assert_eq!(total(&part, field), Some(counts[i]), "{kind}: row {i}");
        }
        assert!(total(&bank, field).unwrap() >= last, "{kind}");
        // Chunk invariance.
        let mut chunked = Bank::new(vec![on]).unwrap();
        let mut parts: Vec<i64> = Vec::new();
        for start in (0..N).step_by(137) {
            let len = 137.min(N - start);
            let cols = chunked.fit_predict(&df.slice(start as i64, len)).unwrap();
            let o = DataFrame::new(len, cols).unwrap();
            let s = o
                .column("m")
                .unwrap()
                .struct_()
                .unwrap()
                .field_by_name(field)
                .unwrap();
            parts.extend(s.i64().unwrap().iter().map(Option::unwrap));
        }
        assert_eq!(parts, counts, "{kind}: chunk invariance");
    }
}

#[test]
fn the_counts_are_null_on_another_kind() {
    let text = r#"{"name": "m", "model": {"type": "hoeffding_tree_regressor"},
        "targets": ["y"], "features": ["x0", "x1", "x2", "x3"]}"#;
    let mut bank = Bank::new(vec![serde_json::from_str(text).unwrap()]).unwrap();
    bank.fit_predict(&frame()).unwrap();
    let s = bank.summary(0, None).unwrap();
    for c in ["n_replaced", "n_dropped", "n_passed_over"] {
        assert_eq!(s.column(c).unwrap().null_count(), s.height(), "{c}");
    }
}

#[test]
fn hoeffding_tree_regressor_emits_leaf_interval_and_n_replaced_together() {
    let df = frame();
    let plain = spec(
        "hoeffding_tree_regressor",
        r#""grace_period": 50.0, "delta": 1e-4, "alternate_share": 0.3, "leaf_interval": 0.9"#,
        r#"["y"]"#,
        None,
    );
    let both = spec(
        "hoeffding_tree_regressor",
        r#""grace_period": 50.0, "delta": 1e-4, "alternate_share": 0.3, "leaf_interval": 0.9"#,
        r#"["y"]"#,
        Some("emit_n_replaced"),
    );
    let (_, out_plain) = fit(&plain, &df);
    let (bank, out_both) = fit(&both, &df);
    for f in out_plain.fields_as_series() {
        assert!(
            f.equals_missing(&out_both.field_by_name(f.name()).unwrap()),
            "{} moved when emit_n_replaced enabled alongside leaf_interval",
            f.name()
        );
    }
    let lo = out_both.field_by_name("leaf_lo_y").unwrap();
    let hi = out_both.field_by_name("leaf_hi_y").unwrap();
    assert!(lo.null_count() < N / 2 && hi.null_count() < N / 2);
    let counts = out_both.field_by_name("n_replaced_y").unwrap();
    assert_eq!(counts.dtype(), &DataType::Int64);
    assert_eq!(counts.null_count(), 0);
    let last = counts.i64().unwrap().get(N - 1).unwrap();
    assert!(last > 0);
    assert!(total(&bank, "n_replaced_y").unwrap() >= last);
}
