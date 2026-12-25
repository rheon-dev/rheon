//! What a row of weight 0 leaves alone past the model: the drift detectors,
//! and the noise gate's wait for its "not met" notice. And the gate that
//! raises no notice: a start gate, which no memory keeps shut.

use polars::prelude::*;

use crate::{Bank, spec::Spec};

const N: usize = 200;

/// `N` rows of weight 1 over `k` features in `[-1, 1)`, the level of the
/// target moving by 8 at the middle row; with `between`, a row of weight 0
/// after each, its features at their middle and its target far out.
fn frame(k: usize, between: bool) -> DataFrame {
    let mut s = 1u64;
    let mut next = move || {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    let mut x = vec![Vec::new(); k];
    let (mut y, mut w) = (Vec::new(), Vec::new());
    for i in 0..N {
        let row: Vec<f64> = (0..k).map(|_| next()).collect();
        let level = if i < N / 2 { 2.0 } else { 10.0 };
        y.push((row[0] + level + 0.1 * next()).round());
        w.push(1.0);
        for (c, v) in x.iter_mut().zip(row) {
            c.push(v);
        }
        if between {
            y.push(90.0);
            w.push(0.0);
            for c in x.iter_mut() {
                c.push(0.0);
            }
        }
    }
    let mut out: Vec<Column> = x
        .into_iter()
        .enumerate()
        .map(|(j, c)| Column::new(format!("x{j}").into(), c))
        .collect();
    out.push(Column::new("y".into(), y));
    out.push(Column::new("w".into(), w));
    DataFrame::new(out[0].len(), out).unwrap()
}

/// What `frame` gives, and what was said of it.
fn run(model: &str, k: usize, more: &str, frame: &DataFrame) -> (DataFrame, Vec<String>) {
    let features: Vec<String> = (0..k).map(|j| format!("\"x{j}\"")).collect();
    let spec: Spec = serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {model}, "targets": ["y"], "features": [{}],
            "weight": "w", "min_weight": 0.0{more}}}"#,
        features.join(", ")
    ))
    .unwrap();
    let mut bank = Bank::new(vec![spec]).unwrap();
    let out = bank.fit_predict(frame).unwrap();
    let out = DataFrame::new(frame.height(), out)
        .unwrap()
        .unnest(["m"], None)
        .unwrap();
    (out, bank.take_notices())
}

#[test]
fn a_row_of_weight_0_reaches_no_drift_detector() {
    let more = r#", "half_life": 30.0, "emit_drift": true, "drift_threshold": 5.0"#;
    let model = r#"{"type": "ewridge"}"#;
    let (plain, _) = run(model, 2, more, &frame(2, false));
    let (between, _) = run(model, 2, more, &frame(2, true));
    let fired = |df: &DataFrame| df.column("drift_y").unwrap().bool().unwrap().any();
    assert!(fired(&plain), "the level's move is detected");
    let kept: BooleanChunked = (0..between.height()).map(|i| i % 2 == 0).collect();
    let between = between.filter(&kept).unwrap();
    for c in plain.columns() {
        let got = between.column(c.name()).unwrap();
        assert!(got.equals_missing(c), "{}: {got:?} {c:?}", c.name());
    }
}

/// A `glm` whose gate shuts on every row of weight and opens at the middle of
/// the design, where the rows of weight 0 sit: the notice is the same beside
/// them.
#[test]
fn a_row_of_weight_0_does_not_restart_the_gates_wait() {
    let model = r#"{"type": "glm", "family": "poisson"}"#;
    let more = r#", "half_life": 6.0, "max_error_inflation": 1.1"#;
    let (_, plain) = run(model, 8, more, &frame(8, false));
    assert_eq!(plain.len(), 1, "{plain:#?}");
    assert!(
        plain[0].contains("has not been met on any row"),
        "{plain:#?}"
    );
    let (out, between) = run(model, 8, more, &frame(8, true));
    let shown = out.column("pred_y").unwrap().f64().unwrap();
    assert!(
        shown.iter().any(|p| p.is_some_and(f64::is_finite)),
        "the rows of weight 0 pass the gate"
    );
    assert_eq!(between, plain);
}

/// `rls`'s gate is its start, open for good once passed: however long it is
/// shut, nothing is said.
#[test]
fn a_start_gate_that_is_still_shut_raises_no_notice() {
    let more = r#", "half_life": 2.0, "max_error_inflation": 1.02"#;
    let (out, said) = run(r#"{"type": "rls"}"#, 12, more, &frame(12, false));
    let shown = out.column("pred_y").unwrap().f64().unwrap();
    assert!(shown.iter().all(|p| !p.is_some_and(f64::is_finite)));
    assert!(said.is_empty(), "{said:#?}");
}

/// Rows with a feature `x` and a target `y`, and each row's clock and the
/// clock its label is known at.
fn labelled(t: &[f64], known: &[f64], y: Vec<Option<f64>>) -> DataFrame {
    let x: Vec<f64> = (0..t.len()).map(|i| ((i * 7) % 5) as f64 - 2.0).collect();
    df!("t" => t, "lab" => known, "x0" => x, "y" => y, "w" => vec![1.0; t.len()]).unwrap()
}

const ADWIN: &str = r#", "emit_drift": true, "drift_kind": "adwin""#;

/// The drift flags of the rows of `df` that `keep` picks.
fn flags(more: &str, df: &DataFrame, keep: impl Fn(usize) -> bool) -> Vec<Option<bool>> {
    let (out, _) = run(r#"{"type": "ewridge"}"#, 1, more, df);
    let flags = out.column("drift_y").unwrap().bool().unwrap();
    flags
        .iter()
        .enumerate()
        .filter_map(|(i, f)| keep(i).then_some(f))
        .collect()
}

/// A row with no target has no residual: the detector reads the others as it
/// would without it. The fit decays nothing, so it is the same too.
#[test]
fn a_row_with_no_target_reaches_no_drift_detector() {
    let more = format!(r#", "half_life": "inf"{ADWIN}"#);
    let level = |i: usize| if i < 60 { 0.0 } else { 20.0 } + (i % 3) as f64;
    let t = |n: usize| (0..n).map(|i| i as f64).collect::<Vec<f64>>();
    let plain = labelled(&t(120), &t(120), (0..120).map(|i| Some(level(i))).collect());
    // Every row twice, the second time with no target; its features are the
    // same row's, so the fit is untouched.
    let mut both = plain.clone();
    both = both
        .sort(["t"], Default::default())
        .and_then(|d| {
            let idx: IdxCa = IdxCa::from_vec(
                "".into(),
                (0..240).map(|i| (i / 2) as IdxSize).collect::<Vec<_>>(),
            );
            d.take(&idx)
        })
        .unwrap();
    let y: Vec<Option<f64>> = (0..240)
        .map(|i| (i % 2 == 0).then(|| level(i / 2)))
        .collect();
    both.with_column(Series::new("y".into(), y).into()).unwrap();
    let want = flags(&more, &plain, |_| true);
    assert!(want.contains(&Some(true)), "the move is detected");
    assert_eq!(flags(&more, &both, |i| i % 2 == 0), want);
}

/// Labels so late that their rows' weights have decayed to exactly 0 teach the
/// detector nothing: the flags are those of a stream whose rows never had a
/// target.
#[test]
fn labels_so_late_their_weight_is_0_reach_no_drift_detector() {
    let more = concat!(
        r#", "half_life": 1.0, "clock": "t", "gap_cap": 1e9, "label_clock": "lab","#,
        r#" "emit_drift": true, "drift_kind": "ddm", "drift_options": {"error_above": 100.0}"#,
    );
    let n = 200;
    // Rows 31 to 40 are learned 3000 clock units late, behind rows 3000 units
    // after them.
    let t: Vec<f64> = (0..n)
        .map(|i| if i <= 40 { i as f64 } else { 3000.0 + i as f64 })
        .collect();
    let held = |i: usize| (31..=40).contains(&i);
    let known: Vec<f64> = (0..n)
        .map(|i| if held(i) { 3060.0 } else { t[i] })
        .collect();
    let y = |late: Option<f64>| -> Vec<Option<f64>> {
        (0..n)
            .map(|i| {
                if held(i) {
                    late
                } else {
                    Some((i % 3) as f64 * 0.1 + ((i * 7) % 5) as f64)
                }
            })
            .collect()
    };
    let never = flags(more, &labelled(&t, &known, y(None)), |_| true);
    let late = flags(more, &labelled(&t, &known, y(Some(1e6))), |_| true);
    assert_eq!(late, never);
    // The same rows learned in their places do reach it.
    let soon = flags(more, &labelled(&t, &t, y(Some(1e6))), |_| true);
    assert!(soon.contains(&Some(true)), "{soon:?}");
}
