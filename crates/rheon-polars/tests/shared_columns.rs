//! Specs on one group column share its partition, and the clock, session
//! and weight columns they read alike are gathered once for it (review
//! 2026-12-05, PERF-08 (2)): a bank of several specs gives each spec's
//! output, and saves each spec's state, as a bank of that spec alone does,
//! to the bit, whether it shares a partition and columns, shares the
//! partition alone, or shares nothing; and a column refused for every spec
//! that reads it is refused naming the first of them, every call.

use polars::prelude::*;
use rheon_polars::{Bank, Spec};

fn frame(n: usize) -> DataFrame {
    let mut s = 8u64;
    let mut r = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    let [mut t, mut x0, mut x1, mut y, mut w]: [Vec<f64>; 5] = Default::default();
    let (mut g, mut h, mut sess) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let (a, b) = (r(), r());
        t.push(i as f64 * 0.5);
        x0.push(a);
        x1.push(b);
        y.push(0.4 + a - 0.5 * b + 0.2 * r());
        w.push(if i % 9 == 4 { 0.0 } else { 1.0 + 0.5 * r() });
        g.push(["a", "b", "c"][i % 3]);
        h.push(i as i64 % 5);
        sess.push(format!("s{}", i / 40));
    }
    df! {
        "t" => t, "x0" => x0, "x1" => x1, "y" => y, "w" => w,
        "g" => g, "h" => h, "s" => sess,
    }
    .unwrap()
}

fn spec(name: &str, extra: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "{name}", "model": {{"type": "ewridge", "ridge": 0.1}}, "targets": ["y"],
            "features": ["x0", "x1"], "clock": "t", "gap_cap": 100.0, "half_life": 30.0{extra}}}"#
    ))
    .unwrap()
}

fn specs() -> Vec<Spec> {
    vec![
        spec("g_w", r#", "group": "g", "weight": "w""#),
        spec(
            "g_w_s",
            r#", "group": "g", "weight": "w", "session": "s", "session_gap": 1.0"#,
        ),
        spec(
            "g_s",
            r#", "group": "g", "session": "s", "group_close": "session""#,
        ),
        spec("h_w", r#", "group": "h", "weight": "w""#),
        spec("one_w", r#", "weight": "w""#),
        spec("one", ""),
        serde_json::from_str(
            r#"{"name": "c", "model": {"type": "seqtest", "a": "g_w", "b": "g_s"},
                "targets": ["y"], "features": [], "group": "g", "clock": "t",
                "gap_cap": 100.0, "min_weight": 0}"#,
        )
        .unwrap(),
    ]
}

#[test]
fn a_bank_of_specs_sharing_columns_gives_each_spec_s_own_output() {
    let df = frame(600);
    let (first, second) = (df.slice(0, 250), df.slice(250, 350));
    let mut all = Bank::new(specs()).unwrap();
    let out_all: Vec<Vec<Column>> = [&first, &second]
        .iter()
        .map(|c| all.fit_predict(c).unwrap())
        .collect();
    let predicted = all.predict(&second).unwrap();
    for (i, spec) in specs().into_iter().enumerate() {
        // A comparison runs beside the specs it compares.
        let alone_specs = if spec.name == "c" {
            vec![specs()[0].clone(), specs()[2].clone(), spec.clone()]
        } else {
            vec![spec.clone()]
        };
        let at = alone_specs.len() - 1;
        let mut alone = Bank::new(alone_specs).unwrap();
        for (c, out) in [&first, &second].iter().zip(&out_all) {
            let got = alone.fit_predict(c).unwrap();
            assert!(
                got[at]
                    .as_materialized_series()
                    .equals_missing(out[i].as_materialized_series()),
                "{}",
                spec.name
            );
        }
        let p = alone.predict(&second).unwrap();
        assert!(
            p[at]
                .as_materialized_series()
                .equals_missing(predicted[i].as_materialized_series()),
            "{} predicted",
            spec.name
        );
    }
}

#[test]
fn a_shared_column_s_refusal_names_the_first_spec_that_reads_it() {
    let mut df = frame(60);
    let mut w: Vec<f64> = vec![1.0; 60];
    w[17] = -2.0;
    df.with_column(Column::new("w".into(), w)).unwrap();
    for _ in 0..3 {
        let mut bank = Bank::new(specs()).unwrap();
        let e = bank.fit_predict(&df).unwrap_err().to_string();
        assert!(e.starts_with(r#"spec "g_w": weight column "w""#), "{e}");
        assert!(e.contains("at row 17"), "{e}");
    }
}
