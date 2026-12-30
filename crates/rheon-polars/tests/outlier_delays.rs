//! `outlier_threshold` on a row learned after its hold, in a window that has
//! lost rows since the model was last read: the row is judged by the
//! prediction of the rows still in the window, whether or not `min_weight`
//! withholds that prediction.

use polars::prelude::*;
use rheon_polars::{Bank, Spec};
use serde_json::{Value, json};

const WINDOW: f64 = 30.0;
const THRESHOLD: f64 = 3.0;
/// The far row, and how far its target is off.
const FAR: usize = 57;
const OFF: f64 = 20.0;

/// Rows a unit apart to t = 57, then from t = 83 on. Each label is known at
/// its row's own time, so a row is learned just before the next one is
/// predicted. The far row's is known at 81, and it is learned before the row
/// at 83, when the window holds the rows after 53.
struct Line {
    t: Vec<f64>,
    k: Vec<f64>,
    a: Vec<f64>,
    y: Vec<f64>,
}

fn line() -> Line {
    let n = 75;
    let t: Vec<f64> = (0..n)
        .map(|i| i as f64 + if i <= FAR { 0.0 } else { 25.0 })
        .collect();
    let mut k = t.clone();
    k[FAR] = 81.0;
    let a: Vec<f64> = (0..n)
        .map(|i| ((i * i * 5) % 17) as f64 / 8.0 - 1.0)
        .collect();
    let mut y: Vec<f64> = a
        .iter()
        .enumerate()
        .map(|(i, a)| 1.0 + 2.0 * a + 0.02 * (((i * 7) % 11) as f64 - 5.0))
        .collect();
    y[FAR] += OFF;
    Line { t, k, a, y }
}

struct Ran {
    pred: Vec<Option<f64>>,
    weight_sum: Vec<Option<f64>>,
    capped: Option<f64>,
}

fn column(df: &DataFrame, name: &str) -> Vec<Option<f64>> {
    let c = df.column(name).unwrap().cast(&DataType::Float64).unwrap();
    c.f64()
        .unwrap()
        .iter()
        .map(|v| v.filter(|v| !v.is_nan()))
        .collect()
}

fn run(rows: &Line, model: &Value, min_weight: f64, threshold: Option<f64>) -> Ran {
    let mut v = json!({
        "name": "m", "model": model, "targets": ["y"], "features": ["a"], "clock": "t",
        "gap_cap": 100.0, "half_life": "inf", "min_weight": min_weight, "label_clock": "k",
    });
    if model["type"] != "expectile" {
        v["max_error_inflation"] = json!("inf");
    }
    if let Some(c) = threshold {
        v["outlier_threshold"] = json!(c);
        v["outlier_features"] = json!(false);
    }
    let spec: Spec = serde_json::from_value(v).unwrap();
    let mut bank = Bank::new(vec![spec]).unwrap();
    let df = df!("t" => &rows.t, "k" => &rows.k, "a" => &rows.a, "y" => &rows.y).unwrap();
    let out = bank.fit_predict(&df).unwrap();
    let out = DataFrame::new(df.height(), out)
        .unwrap()
        .unnest(["m"], None)
        .unwrap();
    let pred = out
        .get_column_names()
        .into_iter()
        .find(|c| c.starts_with("pred_y"))
        .unwrap()
        .to_string();
    Ran {
        pred: column(&out, &pred),
        weight_sum: column(&out, "weight_sum"),
        capped: threshold
            .and_then(|_| column(&bank.summary(0, None).unwrap(), "outlier_rows_target")[0]),
    }
}

/// The least-squares line through `rows`, read at `x`; their mean where one
/// value of the feature gives no slope.
fn least_squares(rows: &[(f64, f64)], x: f64) -> f64 {
    let n = rows.len() as f64;
    let (ma, my) = (
        rows.iter().map(|r| r.0).sum::<f64>() / n,
        rows.iter().map(|r| r.1).sum::<f64>() / n,
    );
    let saa: f64 = rows.iter().map(|r| (r.0 - ma).powi(2)).sum();
    let say: f64 = rows.iter().map(|r| (r.0 - ma) * (r.1 - my)).sum();
    if saa == 0.0 {
        return my;
    }
    my + say / saa * (x - ma)
}

/// The weight the far row is learned at, from the definition: each row before
/// it predicted, as it is learned, by the line through the window at the next
/// row's time, a scale of those residuals,
/// each counted for the weight of the rows before it, that fades as the
/// window's does, and the cut at Kish's size of the scale. `first` is the
/// first row the model predicts.
fn far_weight(rows: &Line, first: usize) -> f64 {
    let inside = |now: f64, n: usize| -> Vec<(f64, f64)> {
        (0..n)
            .filter(|&j| rows.t[j] > now - WINDOW)
            .map(|j| (rows.a[j], rows.y[j]))
            .collect()
    };
    // The exponential weights of a window's Kish size: a rate of 2 / window.
    let lam = (-2.0 / WINDOW).exp();
    let (mut given, mut w, mut w2, mut s) = (0.0, 0.0, 0.0, 0.0);
    for i in 0..FAR {
        (given, w, w2, s) = (lam * given, lam * w, lam * lam * w2, lam * s);
        if i >= first {
            let r = rows.y[i] - least_squares(&inside(rows.t[i + 1], i), rows.a[i]);
            (w, w2, s) = (w + given, w2 + given * given, s + given * r * r);
        }
        given += 1.0;
    }
    let nu = w * w / w2;
    let c = THRESHOLD * (8.0 * nu + 3.0) / (8.0 * nu + 1.0);
    let limit2 = nu * (c * c / nu).exp_m1() * s / w;
    let left = inside(rows.t[FAR + 1], FAR);
    assert_eq!(left.len(), 3);
    limit2 / (rows.y[FAR] - least_squares(&left, rows.a[FAR])).powi(2)
}

/// A gap leaves 3 rows of the window, fewer than `min_weight`, when the far
/// row's label comes. It is learned at the weight its distance from their line
/// leaves it, at either `min_weight`, and so are the rows after it.
#[test]
fn a_late_far_row_is_judged_in_a_window_that_lost_rows() {
    let rows = line();
    for model in [
        json!({"type": "ewridge", "ridge": 1e-12, "window_size": WINDOW}),
        json!({"type": "lasso", "penalties": [0.0], "window_size": WINDOW}),
        json!({"type": "expectile", "expectile": 0.5, "window_size": WINDOW}),
    ] {
        let plain = run(&rows, &model, 0.0, None);
        let first = plain.pred.iter().position(Option::is_some).unwrap();
        let want = far_weight(&rows, first);
        assert!(want < 1e-3, "{model}: {want}");
        let open = run(&rows, &model, 0.0, Some(THRESHOLD));
        let shut = run(&rows, &model, 10.0, Some(THRESHOLD));
        for (ran, floor) in [(&open, 0.0), (&shut, 10.0)] {
            // The three rows left, and the far one.
            let got = ran.weight_sum[FAR + 1].unwrap() - 3.0;
            assert!(
                (got / want - 1.0).abs() < 2e-5,
                "{model}, min_weight {floor}: {got:e} against {want:e}"
            );
        }
        assert_eq!(open.weight_sum, shut.weight_sum, "{model}");
        assert_eq!(open.capped, shut.capped, "{model}");
        assert_eq!(shut.pred[FAR + 1], None, "{model}");
        let mut both = 0;
        for (a, b) in open.pred.iter().zip(&shut.pred).skip(FAR + 1) {
            if b.is_some() {
                assert_eq!(a, b, "{model}");
                both += 1;
            }
        }
        assert!(both >= 5, "{model}: {both}");
    }
}
