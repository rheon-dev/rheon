//! The fixed-lag smoother's output columns without delayed learning, against
//! the core model stepped on the same rows: each target's values stand in its
//! place in the row's lists, the standard errors are its variances' roots,
//! `smoothed_for_<t>` is the clock of the row the values describe, and a row
//! on which a target learned nothing has none of its values.

use super::*;
use polars::prelude::*;
use rheon_core::{ClockValue, Smoothed};

const T: [f64; 6] = [0.0, 1.0, 2.0, 3.0, 5.0, 6.0];
const X: [f64; 6] = [1.0, -1.0, 0.5, 2.0, -0.5, 1.5];
const A: [f64; 6] = [1.0, 0.0, 0.5, 2.0, -1.0, 1.0];
const B: [Option<f64>; 6] = [Some(2.0), Some(1.0), None, Some(0.0), Some(1.0), None];
const C: [f64; 6] = [0.5, 1.5, -0.5, 1.0, 0.0, 2.0];

fn spec() -> Spec {
    serde_json::from_str(
        r#"{"name": "s", "model": {"type": "kalman", "q": [0.1, 0.1], "obs_var": 1.0,
                "smooth_lag": 2, "emit_smoothed_se": true},
            "targets": ["a", "b", "c"], "features": ["x"], "clock": "t", "gap_cap": 10.0,
            "half_life": "inf", "min_weight": 0.0}"#,
    )
    .unwrap()
}

fn list(c: &Column, row: usize) -> Option<Vec<Option<f64>>> {
    match c.get(row).unwrap() {
        AnyValue::List(v) => Some(v.f64().unwrap().iter().collect()),
        AnyValue::Null => None,
        other => panic!("{other:?}"),
    }
}

#[test]
fn each_targets_smoothed_values_stand_in_its_place() {
    let df = df!("t" => T, "x" => X, "a" => A, "b" => B, "c" => C).unwrap();
    let mut bank = Bank::new(vec![spec()]).unwrap();
    let out = bank.fit_predict(&df).unwrap();
    let out = out[0].struct_().unwrap().clone().unnest();

    let mut model = crate::stream::build_models(&spec()).unwrap().remove(0).1;
    let mut seen = [false; 3];
    for row in 0..6 {
        let d = if row == 0 { 0.0 } else { T[row] - T[row - 1] };
        model.label_next(ClockValue::F64(T[row]));
        model.step(&[X[row]], &[Some(A[row]), B[row], Some(C[row])], d, 1.0);
        let mut buf = Smoothed::default();
        let any = model.smoothed_into(&mut buf) && buf.emitted.contains(&true);
        // Three targets, an intercept and a slope each, in target order.
        let want = |values: &[f64], root: bool| {
            any.then(|| {
                (0..6)
                    .map(|i| {
                        let v = values[i];
                        let v = if root { v.max(0.0).sqrt() } else { v };
                        (buf.emitted[i / 2] && !values[i].is_nan()).then_some(v)
                    })
                    .collect::<Vec<_>>()
            })
        };
        let coef = out.column("smoothed_coef").unwrap();
        let se = out.column("smoothed_se_coef").unwrap();
        assert_eq!(list(coef, row), want(&buf.coef, false), "coef {row}");
        assert_eq!(list(se, row), want(&buf.var, true), "se {row}");
        let names = ["smoothed_for_a", "smoothed_for_b", "smoothed_for_c"];
        for (j, name) in names.into_iter().enumerate() {
            let got = out.column(name).unwrap().f64().unwrap().get(row);
            let label = (any && buf.emitted[j]).then(|| match buf.label[j] {
                Some(ClockValue::F64(v)) => v,
                other => panic!("{other:?}"),
            });
            assert_eq!(got, label, "{name} {row}");
            seen[j] |= label.is_some();
        }
    }
    // Every target was smoothed, and a row smoothed some of them alone.
    assert_eq!(seen, [true; 3]);
    let last = list(out.column("smoothed_coef").unwrap(), 5).unwrap();
    assert!(
        last[0].is_some() && last[2].is_none() && last[5].is_some(),
        "{last:?}"
    );
}
