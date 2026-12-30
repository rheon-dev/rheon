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
    let open = model["type"] != "expectile";
    run_gated(rows, model, min_weight, threshold, open)
}

/// [`run`] with the noise gate off (`open`) or as it stands by default.
fn run_gated(
    rows: &Line,
    model: &Value,
    min_weight: f64,
    threshold: Option<f64>,
    open: bool,
) -> Ran {
    let mut v = json!({
        "name": "m", "model": model, "targets": ["y"], "features": ["a"], "clock": "t",
        "gap_cap": 100.0, "half_life": "inf", "min_weight": min_weight, "label_clock": "k",
    });
    if open {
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

/// The same at the default noise gate, which also judges a row by its own
/// leverage: a `min_weight` the window does not meet leaves that to be read of
/// the rows there are, so the far row is learned at next to nothing.
#[test]
fn a_late_far_row_is_judged_at_the_default_noise_gate() {
    let rows = line();
    let model = json!({"type": "ewridge", "ridge": 1e-12, "window_size": WINDOW});
    let at = |min_weight| run_gated(&rows, &model, min_weight, Some(THRESHOLD), false);
    let (open, shut) = (at(0.0), at(10.0));
    for ran in [&open, &shut] {
        // The three rows left, and the far one.
        let got = ran.weight_sum[FAR + 1].unwrap() - 3.0;
        assert!(got > 0.0 && got < 1e-3, "{got:e}");
    }
    assert_eq!(open.weight_sum, shut.weight_sum);
    assert_eq!(open.capped, shut.capped);
    assert_eq!(shut.pred[FAR + 1], None);
}

/// The same of a row learned as it comes, right after a gap that leaves the
/// window fewer rows than `min_weight`: it is learned at the weight it has
/// where no `min_weight` is given.
#[test]
fn a_far_row_right_after_a_gap_is_judged_below_min_weight() {
    let mut rows = line();
    // The gap falls before the far row, not after it.
    rows.t[FAR] = 82.0;
    let far = |min_weight: Option<f64>| {
        let mut v = json!({
            "name": "m", "model": {"type": "ewridge", "window_size": WINDOW}, "targets": ["y"],
            "features": ["a"], "clock": "t", "gap_cap": 100.0, "half_life": "inf",
            "outlier_threshold": THRESHOLD, "outlier_features": false,
        });
        if let Some(w) = min_weight {
            v["min_weight"] = json!(w);
        }
        let mut bank = Bank::new(vec![serde_json::from_value(v).unwrap()]).unwrap();
        let df = df!("t" => &rows.t, "a" => &rows.a, "y" => &rows.y).unwrap();
        let out = DataFrame::new(df.height(), bank.fit_predict(&df).unwrap()).unwrap();
        let out = out.unnest(["m"], None).unwrap();
        assert_eq!(column(&out, "pred_y")[FAR], None);
        column(&out, "weight_sum")
    };
    let (open, shut) = (far(None), far(Some(10.0)));
    assert_eq!(open, shut);
    // The rows after 53 at the row after it: four, and the far one.
    let got = shut[FAR + 1].unwrap() - 3.0;
    assert!(got > 0.0 && got < 1e-2, "{got:e}");
}

/// A window that is empty when a row is learned predicts nothing, whatever
/// prior the model has. The rows after the first 57, which are a unit apart
/// from t = 0: each a time, how far its target is off, and the time its label
/// is known.
struct Tail<'a> {
    rows: &'a [(f64, f64, f64)],
    closed: &'a str,
}

/// The weight each row of `tail` but the last was learned at, read off
/// `weight_sum` on the row that follows it, with the weight of the
/// `inside` earlier rows in the window there taken out.
fn learned(tail: &Tail<'_>, delay: &Value, min_weight: f64, inside: f64) -> (f64, Option<f64>) {
    let n = 57 + tail.rows.len();
    let a: Vec<f64> = (0..n)
        .map(|i| ((i * i * 5) % 17) as f64 / 8.0 - 1.0)
        .collect();
    let (mut t, mut k) = (vec![], vec![]);
    let mut y: Vec<f64> = a
        .iter()
        .enumerate()
        .map(|(i, a)| 1.0 + 2.0 * a + 0.02 * (((i * 7) % 11) as f64 - 5.0))
        .collect();
    for (i, y) in y.iter_mut().enumerate() {
        let (at, off, known) = match i.checked_sub(57) {
            Some(j) => tail.rows[j],
            None => (i as f64, 0.0, i as f64),
        };
        t.push(at);
        k.push(known);
        *y += off;
    }
    let mut df = df!("t" => t, "k" => k, "a" => a, "y" => y).unwrap();
    let said = Series::new("".into(), [1.0, 2.0]);
    df.with_column(Column::new("prior".into(), vec![said; n]))
        .unwrap();
    let mut v = json!({
        "name": "m", "targets": ["y"], "features": ["a"], "clock": "t", "gap_cap": 100.0,
        "model": {"type": "ewridge", "window_size": WINDOW, "closed": tail.closed,
                  "coef_prior": "prior", "prior_weight": 5.0},
        "half_life": "inf", "min_weight": min_weight, "max_error_inflation": "inf",
        "outlier_threshold": THRESHOLD, "outlier_features": false,
    });
    for (key, value) in delay.as_object().unwrap() {
        v[key] = value.clone();
    }
    let mut bank = Bank::new(vec![serde_json::from_value::<Spec>(v).unwrap()]).unwrap();
    let out = DataFrame::new(n, bank.fit_predict(&df).unwrap())
        .unwrap()
        .unnest(["m"], None)
        .unwrap();
    let served = column(&out, "pred_y");
    let weight = column(&out, "weight_sum")[n - 1].unwrap() - inside;
    (weight, served[57])
}

/// The three ways a row is learned: at once, or at its label's time.
fn delays(embargo: f64) -> [Value; 3] {
    [
        json!({}),
        json!({"embargo": embargo}),
        json!({"label_clock": "k"}),
    ]
}

/// A far row whose window is empty when it is learned is not judged, not by
/// what the prior says either: it is learned whole, delay or none.
#[test]
fn a_row_that_meets_an_empty_window_is_learned_whole() {
    let tail = Tail {
        rows: &[(100.0, OFF, 100.5), (101.0, 0.0, 101.0)],
        closed: "right",
    };
    for delay in delays(0.5) {
        for min_weight in [0.0, 10.0] {
            let (weight, served) = learned(&tail, &delay, min_weight, 0.0);
            assert_eq!(weight, 1.0, "{delay}, min_weight {min_weight}");
            assert_eq!(served, None, "{delay}, min_weight {min_weight}");
        }
    }
}

/// With one row still inside the window when it is learned, the same far row
/// is judged by the prior and that row.
#[test]
fn a_row_that_meets_one_row_in_its_window_is_judged() {
    // The row at 56 is 28.5 old when the far row comes and 29.5 at the next.
    let tail = Tail {
        rows: &[(84.5, OFF, 85.0), (85.5, 0.0, 85.5)],
        closed: "right",
    };
    for delay in delays(0.5) {
        for min_weight in [0.0, 10.0] {
            let (weight, _) = learned(&tail, &delay, min_weight, 1.0);
            assert!(
                weight > 0.0 && weight < 1e-2,
                "{delay}, min_weight {min_weight}: {weight}"
            );
        }
    }
}

/// A row exactly `window_size` old has left the window under
/// `closed="right"` and is in it under `"both"`; one just younger is in it
/// under either. The window is the one at the time the far row is learned:
/// its own time, or under `label_clock` the next row's.
#[test]
fn the_windows_edge_decides_whether_a_late_row_is_judged() {
    for (delay, at_its_own_time) in delays(0.5).into_iter().zip([true, true, false]) {
        for (closed, age, empty) in [
            ("right", WINDOW, true),
            ("both", WINDOW, false),
            ("right", WINDOW - 0.25, false),
            ("both", WINDOW - 0.25, false),
            ("right", WINDOW + 0.25, true),
            ("both", WINDOW + 0.25, true),
        ] {
            let edge = 56.0 + age;
            let far = if at_its_own_time { edge } else { edge - 4.0 };
            let next = if at_its_own_time { edge + 4.0 } else { edge };
            let tail = Tail {
                rows: &[(far, OFF, far + 0.5), (next, 0.0, next)],
                closed,
            };
            for min_weight in [0.0, 10.0] {
                // Of the first 57 rows the last alone can be left at `next`.
                let inside = f64::from(!at_its_own_time && !empty);
                let (weight, _) = learned(&tail, &delay, min_weight, inside);
                let what = format!("{delay}, closed {closed}, age {age}, min_weight {min_weight}");
                if empty {
                    assert_eq!(weight, 1.0, "{what}");
                } else {
                    assert!(weight > 0.0 && weight < 1e-2, "{what}: {weight}");
                }
            }
        }
    }
}

/// Two far rows released together into an empty window: the first is learned
/// whole, and the second is judged, since the first is in the window by then.
#[test]
fn a_released_row_refills_the_window_for_the_next() {
    let tail = Tail {
        rows: &[
            (100.0, OFF, 101.5),
            (101.0, -OFF, 101.75),
            (104.0, 0.0, 104.0),
        ],
        closed: "right",
    };
    for delay in delays(2.0) {
        for min_weight in [0.0, 10.0] {
            let (second, _) = learned(&tail, &delay, min_weight, 1.0);
            assert!(
                second > 0.0 && second < 1e-2,
                "{delay}, min_weight {min_weight}: {second}"
            );
        }
    }
}
