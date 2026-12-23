//! `ewridge` slope bounds beside a parent's prior (`prior_from`): the noise
//! gate reads the unbounded prior fit's error inflation, so a bounded child
//! is served and withheld on the rows of the same child without bounds. The
//! Python suite holds more forms (`tests/test_bounded_prior.py`); `cargo
//! mutants` runs only these.

use polars::prelude::*;
use rheon_polars::{Bank, Spec};

const K: usize = 6;
const GROUPS: usize = 4;

/// A uniform in [-1, 1) from a fixed linear congruential stream.
fn uniform(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// `n` clock units of one row a group, each group's slopes around pooled
/// ones, weights over two decades.
fn panel(n: usize) -> DataFrame {
    let mut s = 886;
    let slopes: Vec<Vec<f64>> = (0..GROUPS)
        .map(|_| {
            (0..K)
                .map(|i| 0.5 - 0.2 * i as f64 + 0.3 * uniform(&mut s))
                .collect()
        })
        .collect();
    let rows = n * GROUPS;
    let x: Vec<Vec<f64>> = (0..K)
        .map(|_| (0..rows).map(|_| 2.0 * uniform(&mut s)).collect())
        .collect();
    let y: Vec<f64> = (0..rows)
        .map(|r| {
            let fit: f64 = (0..K).map(|i| slopes[r % GROUPS][i] * x[i][r]).sum();
            0.7 + fit + uniform(&mut s)
        })
        .collect();
    let mut cols = vec![
        Column::new(
            "t".into(),
            (0..rows).map(|r| (r / GROUPS) as f64).collect::<Vec<_>>(),
        ),
        Column::new(
            "g".into(),
            (0..rows)
                .map(|r| format!("g{}", r % GROUPS))
                .collect::<Vec<_>>(),
        ),
        Column::new(
            "w".into(),
            (0..rows)
                .map(|_| (2.3 * uniform(&mut s)).exp())
                .collect::<Vec<_>>(),
        ),
        Column::new("y".into(), y),
    ];
    for (i, xi) in x.into_iter().enumerate() {
        cols.push(Column::new(format!("x{i}").into(), xi));
    }
    DataFrame::new(rows, cols).unwrap()
}

/// The parent, and a child of it free, under slack bounds and under bounds
/// that bind, all with `common` in the spec.
fn specs(common: &str) -> Vec<Spec> {
    let features: Vec<String> = (0..K).map(|i| format!("\"x{i}\"")).collect();
    let spec = |name: &str, model: &str, group: &str| {
        serde_json::from_str(&format!(
            r#"{{"name": "{name}", "model": {{"type": "ewridge"{model}}}, "targets": ["y"],
                "features": [{}], "clock": "t", "gap_cap": 100.0, "half_life": 5.0,
                "weight": "w"{group}{common}}}"#,
            features.join(", ")
        ))
        .unwrap()
    };
    let child = |name: &str, bounds: &str| {
        spec(
            name,
            &format!(r#", "prior_from": "parent", "prior_weight": 1.0{bounds}"#),
            r#", "group": "g""#,
        )
    };
    vec![
        spec("parent", "", ""),
        child("free", ""),
        child("slack", r#", "coef_min": -100.0, "coef_max": 100.0"#),
        child("held", r#", "coef_min": -0.1, "coef_max": 0.2"#),
    ]
}

/// Spec `name`'s prediction and its reason for a null, row by row.
fn read(out: &[Column], name: &str) -> (Vec<Option<f64>>, Vec<Option<String>>) {
    let s = out.iter().find(|c| c.name() == name).unwrap();
    let s = s.as_materialized_series().struct_().unwrap();
    let pred = s.field_by_name("pred_y").unwrap();
    let why = s
        .field_by_name("withheld_reason")
        .unwrap()
        .cast(&DataType::String)
        .unwrap();
    (
        pred.f64().unwrap().iter().collect(),
        why.str()
            .unwrap()
            .iter()
            .map(|v| v.map(str::to_owned))
            .collect(),
    )
}

/// The child's rows fall on both sides of the default gate, and a bounded
/// child's verdict and reason are the unbounded child's on each, learning
/// (`fit_predict`) and not (`predict`).
#[test]
fn a_bounded_child_is_gated_as_the_unbounded_one() {
    let df = panel(80);
    let cut = 60 * GROUPS;
    let mut bank = Bank::new(specs("")).unwrap();
    let fitted = bank.fit_predict(&df.slice(0, cut)).unwrap();
    let scored = bank.predict(&df.slice(cut as i64, GROUPS)).unwrap();
    let (free, why) = read(&fitted, "free");
    let served = free.iter().flatten().count();
    assert!(served > 40 && served < cut - 40, "{served} of {cut}");
    assert!(
        why.iter()
            .any(|w| w.as_deref() == Some("above_max_error_inflation"))
    );
    for out in [&fitted, &scored] {
        let (free, why) = read(out, "free");
        for name in ["slack", "held"] {
            let (got, got_why) = read(out, name);
            assert_eq!(got_why, why, "{name}");
            for (r, (a, b)) in got.iter().zip(&free).enumerate() {
                assert_eq!(a.is_some(), b.is_some(), "{name} row {r}");
                if let ("slack", Some(a), Some(b)) = (name, a, b) {
                    assert!((a - b).abs() < 1e-8, "row {r}: {a} against {b}");
                }
            }
        }
    }
    // The bounds of `held` bind: its fit is another one.
    let held = read(&fitted, "held").0;
    assert!(
        held.iter()
            .zip(&free)
            .any(|(a, b)| a.zip(*b).is_some_and(|(a, b)| (a - b).abs() > 0.1))
    );
}

/// An infinite limit serves a bounded child on every row its parent has a
/// fit for, and moves no value the gated child serves.
#[test]
fn an_infinite_limit_serves_every_row_of_a_bounded_child() {
    let df = panel(80);
    let run = |common: &str| Bank::new(specs(common)).unwrap().fit_predict(&df).unwrap();
    let (open, gated) = (run(r#", "max_error_inflation": "inf""#), run(""));
    for name in ["free", "slack", "held"] {
        let (all, _) = read(&open, name);
        let (some, _) = read(&gated, name);
        let first = all.iter().position(Option::is_some).unwrap();
        assert!(first < 3 * K * GROUPS, "{name}: first served row {first}");
        assert!(all[first..].iter().all(Option::is_some), "{name}");
        assert!(some[first..].iter().any(Option::is_none), "{name}");
        for (a, b) in all.iter().zip(&some) {
            assert!(b.is_none() || a == b, "{name}: {a:?} against {b:?}");
        }
    }
}
