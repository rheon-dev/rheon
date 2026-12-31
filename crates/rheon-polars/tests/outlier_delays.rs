//! `outlier_threshold` on a row learned after its hold: it is judged at its own
//! time, by the window as it was before the row that releases it, whether or
//! not `min_weight` withholds the prediction it is judged by.

use polars::prelude::*;
use rheon_core::ClockValue;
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
/// at 83, whose window holds the rows after 53.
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
/// it predicted by the line through the window at its own time, a scale of
/// those residuals, each counted for the weight of the rows before it, that
/// fades as the window's does, and the cut at Kish's size of the scale. `first` is the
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
            let r = rows.y[i] - least_squares(&inside(rows.t[i], i), rows.a[i]);
            (w, w2, s) = (w + given, w2 + given * given, s + given * r * r);
        }
        given += 1.0;
    }
    let nu = w * w / w2;
    let c = THRESHOLD * (8.0 * nu + 3.0) / (8.0 * nu + 1.0);
    let limit2 = nu * (c * c / nu).exp_m1() * s / w;
    let left = inside(rows.t[FAR], FAR);
    assert_eq!(left.len(), 29);
    limit2 / (rows.y[FAR] - least_squares(&left, rows.a[FAR])).powi(2)
}

/// The row that releases the far one comes after a gap that leaves its window 3
/// rows, fewer than `min_weight`. The far row is judged by the 29 rows of its
/// own window, at either `min_weight`, and so are the rows after it.
#[test]
fn a_late_far_row_is_judged_before_the_gap_that_releases_it() {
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
/// leverage: a `min_weight` the window does not meet withholds nothing there,
/// so the far row is learned at next to nothing.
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
/// under either. The window is the one at the far row's own time, delay or
/// none: by the row that releases it, 4 later, it is empty in every case.
#[test]
fn the_windows_edge_decides_whether_a_late_row_is_judged() {
    for delay in delays(0.5) {
        for (closed, age, empty) in [
            ("right", WINDOW, true),
            ("both", WINDOW, false),
            ("right", WINDOW - 0.25, false),
            ("both", WINDOW - 0.25, false),
            ("right", WINDOW + 0.25, true),
            ("both", WINDOW + 0.25, true),
        ] {
            let far = 56.0 + age;
            let tail = Tail {
                rows: &[(far, OFF, far + 0.5), (far + 4.0, 0.0, far + 4.0)],
                closed,
            };
            for min_weight in [0.0, 10.0] {
                let (weight, _) = learned(&tail, &delay, min_weight, 0.0);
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

/// Rows a unit apart, but for `gaps`, each the step before a row; the rows of
/// `far` have targets 8 off, those of `still` a weight of 0, and every ninth a
/// half.
struct Layout<'a> {
    gaps: &'a [(usize, f64)],
    far: &'a [usize],
    still: &'a [usize],
}

/// Gaps that take most of the window and leave no held row older than it, with
/// far rows on both sides of each, and rows of weight 0 after and in them.
const INSIDE: Layout<'_> = Layout {
    gaps: &[
        (90, 27.0),
        (91, 27.0),
        (150, 27.0),
        (151, 0.5),
        (200, 13.0),
        (201, 14.0),
    ],
    far: &[60, 89, 91, 148, 149, 150, 199, 202, 203, 230],
    still: &[70, 92, 151, 200],
};

/// The gaps before rows 150 and 200 are so long that rows still held are
/// `WINDOW` old when they are released.
const OUTSIDE: Layout<'_> = Layout {
    gaps: &[(90, 27.0), (91, 27.0), (150, 29.0), (200, 40.0)],
    far: &[60, 89, 149, 150, 199, 201, 230],
    still: &[70, 92, 151, 202],
};

fn stream(delay: f64, layout: &Layout<'_>) -> DataFrame {
    let n = 260;
    let (mut t, mut at) = (vec![], 0.0);
    for i in 0..n {
        at += layout.gaps.iter().find(|g| g.0 == i).map_or(1.0, |g| g.1);
        t.push(at);
    }
    let a: Vec<f64> = (0..n)
        .map(|i| ((i * i * 5) % 17) as f64 / 8.0 - 1.0)
        .collect();
    let y: Vec<f64> = a
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let off = if i % 2 == 1 { 8.0 } else { -8.0 };
            let off = if layout.far.contains(&i) { off } else { 0.0 };
            1.0 + 2.0 * a + 0.02 * (((i * 7) % 11) as f64 - 5.0) + off
        })
        .collect();
    let w: Vec<f64> = (0..n)
        .map(|i| match i {
            _ if layout.still.contains(&i) => 0.0,
            _ if i % 9 == 0 => 0.5,
            _ => 1.0,
        })
        .collect();
    let k: Vec<f64> = t.iter().map(|t| t + delay).collect();
    df!("t" => t, "k" => k, "a" => a, "y" => y, "w" => w).unwrap()
}

/// The windowed models that take `outlier_threshold` and a delay, at both
/// edges, with a decay too where the model takes one under a window: each
/// spec's own fields. The lagged models take no delay.
fn windowed() -> Vec<Value> {
    let mut all = vec![];
    for closed in ["right", "both"] {
        for (model, decays) in [
            (json!({"type": "ewridge", "ridge": 1e-12}), true),
            (json!({"type": "lasso", "penalties": [0.01, 0.0]}), true),
            (json!({"type": "expectile", "expectile": 0.5}), false),
            (json!({"type": "isotonic"}), false),
            (json!({"type": "krls"}), false),
            (json!({"type": "knn_regressor", "n_neighbors": 3}), false),
        ] {
            let mut model = model.clone();
            model["window_size"] = json!(WINDOW);
            model["closed"] = json!(closed);
            all.push(json!({"model": model, "half_life": "inf"}));
            if decays {
                all.push(json!({"model": model, "half_life": 20.0}));
            }
        }
    }
    all
}

/// The spec of `own`'s fields and `delay`'s, over the columns of [`stream`].
fn bank_of(own: &Value, delay: &Value) -> Bank {
    let mut v = json!({
        "name": "m", "targets": ["y"], "features": ["a"], "clock": "t", "weight": "w",
        "gap_cap": 100.0, "outlier_threshold": THRESHOLD, "outlier_features": false,
    });
    for more in [own, delay] {
        for (key, value) in more.as_object().unwrap() {
            v[key] = value.clone();
        }
    }
    v.as_object_mut()
        .unwrap()
        .retain(|_, value| !value.is_null());
    Bank::new(vec![serde_json::from_value::<Spec>(v).unwrap()]).unwrap()
}

struct Judged {
    out: DataFrame,
    capped: Vec<Option<f64>>,
    taken: Vec<Option<f64>>,
}

/// `own` over `df` in chunks of `chunk` rows, with `delay`'s fields.
fn judged(df: &DataFrame, own: &Value, delay: &Value, chunk: usize) -> Judged {
    let mut bank = bank_of(own, delay);
    let mut out: Option<DataFrame> = None;
    let mut at = 0;
    while at < df.height() {
        let part = df.slice(at as i64, chunk);
        let part = DataFrame::new(part.height(), bank.fit_predict(&part).unwrap()).unwrap();
        out = Some(match out {
            None => part,
            Some(o) => o.vstack(&part).unwrap(),
        });
        at += chunk;
    }
    let summary = bank.summary(0, None).unwrap();
    Judged {
        out: out.unwrap().unnest(["m"], None).unwrap(),
        capped: column(&summary, "outlier_rows_target"),
        taken: column(&summary, "outlier_weight_target"),
    }
}

/// `embargo = d` and a label time of `clock + d` learn each row at the same
/// weight, to the bit, while no row is released after it has left the window.
#[test]
fn an_embargo_and_a_label_clock_of_one_delay_judge_alike() {
    let delay = 2.0;
    let df = stream(delay, &INSIDE);
    for model in windowed() {
        {
            let what = format!("{model}");
            let run = |by: Value, chunk| judged(&df, &model, &by, chunk);
            let held = run(json!({"embargo": delay}), df.height());
            assert!(held.capped[0].unwrap() >= 5.0, "{what}: {:?}", held.capped);
            for chunk in [df.height(), 7] {
                let late = run(json!({"label_clock": "k"}), chunk);
                assert_eq!(late.capped, held.capped, "{what}, chunks of {chunk}");
                assert_eq!(late.taken, held.taken, "{what}, chunks of {chunk}");
                for c in held.out.columns() {
                    // Written on the last row of each chunk.
                    if !c.name().contains("coef") {
                        let same = c.equals_missing(late.out.column(c.name()).unwrap());
                        assert!(same, "{what}, chunks of {chunk}: {}", c.name());
                    }
                }
            }
        }
    }
}

/// A delay shorter than the step between any two rows changes no weight: each
/// row is learned before the next is predicted, delay or none.
#[test]
fn a_delay_shorter_than_every_step_changes_no_weight() {
    let delay = 0.25;
    let df = stream(delay, &INSIDE);
    let learned = df.column("w").unwrap().f64().unwrap().not_equal(0.0);
    for model in windowed() {
        {
            let run = |by: Value| judged(&df, &model, &by, df.height());
            let none = run(json!({}));
            for by in [json!({"embargo": delay}), json!({"label_clock": "k"})] {
                let what = format!("{model}, {by}");
                let late = run(by);
                assert_eq!(late.capped, none.capped, "{what}");
                assert_eq!(late.taken, none.taken, "{what}");
                // A row of weight 0 releases nothing, so under a delay it reads
                // the fit without the row before it.
                let of = |r: &Judged| column(&r.out.filter(&learned).unwrap(), "weight_sum");
                assert_eq!(of(&late), of(&none), "{what}");
            }
        }
    }
}

/// What a held far row is worth does not depend on how long the stream is
/// silent before the next row, nor on whether that row or `drain_to` releases
/// it.
#[test]
fn a_silence_after_a_held_row_does_not_change_its_weight() {
    let base = stream(0.5, &INSIDE).slice(0, 61);
    let far = 61.0;
    enum Next {
        Row(f64),
        Drain(f64),
    }
    for model in windowed() {
        for delay in [json!({"embargo": 0.5}), json!({"label_clock": "k"})] {
            let worth = |next: Next| {
                let mut bank = bank_of(&model, &delay);
                bank.fit_predict(&base).unwrap();
                match next {
                    Next::Row(s) => {
                        let row = df!("t" => [far + s], "k" => [far + s + 0.5], "a" => [0.5],
                                      "y" => [2.0], "w" => [1.0]);
                        bank.fit_predict(&row.unwrap()).unwrap();
                    }
                    Next::Drain(s) => {
                        assert_eq!(bank.drain_to(ClockValue::F64(far + s)).unwrap(), 1);
                    }
                }
                let s = bank.summary(0, None).unwrap();
                (
                    column(&s, "outlier_rows_target")[0].unwrap(),
                    column(&s, "outlier_weight_target")[0].unwrap(),
                )
            };
            let want = worth(Next::Row(1.0));
            assert!(want.0 >= 1.0 && want.1 > 0.9, "{model}, {delay}: {want:?}");
            for s in [0.5, 10.0, 25.0, 29.5] {
                assert_eq!(
                    worth(Next::Row(s)),
                    want,
                    "{model}, {delay}, a row {s} later"
                );
                assert_eq!(
                    worth(Next::Drain(s)),
                    want,
                    "{model}, {delay}, drained {s} later"
                );
            }
        }
    }
}

/// The weight that targets took from the rows each row of `df` released.
fn taken_at(df: &DataFrame, own: &Value, by: &Value) -> Vec<f64> {
    let mut bank = bank_of(own, by);
    let mut before = 0.0;
    (0..df.height())
        .map(|i| {
            bank.fit_predict(&df.slice(i as i64, 1)).unwrap();
            let s = bank.summary(0, None).unwrap();
            let now = column(&s, "outlier_weight_target")[0].unwrap();
            let taken = now - before;
            before = now;
            taken
        })
        .collect()
}

/// A row released once it has left the window is where the two delays part:
/// `embargo` learns it, until the next read cuts it out, and `label_clock`
/// never does. Both judge it and take it into the ranges, so the rows after it
/// keep nearly the same weights: no row is capped under one delay alone, and
/// no weight differs by more than 0.02. The far rows 199, outside itself, and
/// 230 are capped under both.
#[test]
fn a_row_outside_the_window_still_teaches_the_ranges() {
    let delay = 2.0;
    let beside = stream(delay, &OUTSIDE);
    let away = stream(
        delay,
        &Layout {
            far: &[60, 89, 230],
            ..OUTSIDE
        },
    );
    for (far_beside, df) in [(true, &beside), (false, &away)] {
        for model in windowed() {
            for threshold in [3.0, 5.0] {
                let mut own = model.clone();
                own["outlier_threshold"] = json!(threshold);
                let what = format!("{own}, far rows beside the gaps: {far_beside}");
                let held = taken_at(df, &own, &json!({"embargo": delay}));
                let late = taken_at(df, &own, &json!({"label_clock": "k"}));
                for (i, (h, l)) in held.iter().zip(&late).enumerate() {
                    assert_eq!(*h > 0.0, *l > 0.0, "{what}, at row {i}: {h} and {l}");
                    assert!((h - l).abs() < 0.02, "{what}, at row {i}: {h} and {l}");
                }
                // The row before the gap is released by the one after it, and
                // row 230 two rows on.
                if threshold == 3.0 {
                    assert!(!far_beside || late[200] > 0.7, "{what}: {}", late[200]);
                    assert!(late[232] > 0.4, "{what}: {}", late[232]);
                }
            }
        }
    }
}

/// Under `label_clock` the fit never takes a row that has left the window,
/// judged or not: at a threshold no row reaches, every output is the one with
/// the option off.
#[test]
fn a_row_outside_the_window_is_in_no_fit() {
    let df = stream(2.0, &OUTSIDE);
    let by = json!({"label_clock": "k"});
    for model in windowed() {
        let mut out = vec![];
        for threshold in [json!(1e9), Value::Null] {
            let mut own = model.clone();
            own["outlier_threshold"] = threshold;
            if own["outlier_threshold"].is_null() {
                own["outlier_features"] = Value::Null;
            }
            let mut bank = bank_of(&own, &by);
            out.push(DataFrame::new(df.height(), bank.fit_predict(&df).unwrap()).unwrap());
            let s = bank.summary(0, None).unwrap();
            assert!(
                column(&s, "labels_outside_window")[0].unwrap() >= 2.0,
                "{model}"
            );
            assert!(matches!(
                column(&s, "outlier_rows_target")[0],
                None | Some(0.0)
            ));
        }
        assert!(out[0].equals_missing(&out[1]), "{model}");
    }
}
