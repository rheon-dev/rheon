//! Review 584, P3-10: `coef_sum = s` with no finite bound is the linear
//! equality `1ᵀβ = s`, and the two spellings of it (`coef_sum`, and
//! `constraints` with one row of ones) are one fit: the same readers taken
//! (`emit_se_coef`, `emit_influence`, `emit_error_inflation`), the same
//! default `min_weight`, and the same outputs to the bit. `coef_sum` alone
//! was a bounded fit that refused the readers and waited `k + 1` rows.

use polars::prelude::*;
use rheon_polars::{Bank, Spec};

fn frame(n: usize) -> DataFrame {
    let mut s = 584u64;
    let mut r = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    let (mut x0, mut x1, mut x2, mut y) = (vec![], vec![], vec![], vec![]);
    for _ in 0..n {
        let (a, b, c) = (r(), r(), r());
        x0.push(a);
        x1.push(b);
        x2.push(c);
        y.push(0.3 + 0.5 * a + 0.2 * b + 0.3 * c + 0.2 * r());
    }
    df!("x0" => x0, "x1" => x1, "x2" => x2, "y" => y).unwrap()
}

fn spec(constraint: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {{"type": "ewridge", {constraint}}}, "targets": ["y"],
            "features": ["x0", "x1", "x2"], "half_life": 40.0, "emit_se_coef": true,
            "emit_influence": true, "emit_error_inflation": true}}"#
    ))
    .unwrap()
}

#[test]
fn coef_sum_alone_is_the_one_row_constraint() {
    let df = frame(300);
    let run = |s: Spec| {
        let mut bank = Bank::new(vec![s]).unwrap_or_else(|e| panic!("{e}"));
        let cols = bank.fit_predict(&df).unwrap();
        cols[0].struct_().unwrap().clone().unnest()
    };
    let by_sum = run(spec(r#""coef_sum": 1.0"#));
    let by_rows = run(spec(
        r#""constraints": {"matrix": [[1.0, 1.0, 1.0]], "rhs": [1.0]}"#,
    ));
    assert_eq!(by_sum.get_column_names(), by_rows.get_column_names());
    for name in by_sum.get_column_names() {
        let (a, b) = (by_sum.column(name).unwrap(), by_rows.column(name).unwrap());
        assert!(a.equals_missing(b), "{name} differs:\n{a:?}\n{b:?}");
    }
    // The slopes sum to 1 once the fit is read.
    let coef = by_sum
        .column("coef")
        .unwrap()
        .list()
        .unwrap()
        .get_as_series(299)
        .unwrap();
    let c: Vec<f64> = coef.f64().unwrap().into_no_null_iter().collect();
    let slopes: f64 = c[c.len() - 3..].iter().sum();
    assert!((slopes - 1.0).abs() < 1e-12, "{c:?}");
    let pred = by_sum.column("pred_y").unwrap();
    assert!(
        pred.null_count() < 10,
        "the noise gate, not k + 1 rows: {pred:?}"
    );
}
