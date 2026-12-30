//! A drift detector over a grid of half-lives, through a chunk and through
//! `drain_to`: a reset is of every half-life together, detection without one
//! leaves each its own, and rows released by a drain are learned as the rows
//! of a chunk are.

use polars::prelude::*;
use rheon_core::ClockValue;

use crate::{Bank, spec::Spec};

const N: usize = 80;

/// A level of 0 that moves to 4 at the middle row, one row a unit of the
/// clock, against small features and noise.
fn frame() -> DataFrame {
    let t: Vec<f64> = (0..N).map(|i| i as f64).collect();
    let x: Vec<f64> = (0..N).map(|i| ((i * 7) % 5) as f64 - 2.0).collect();
    let y: Vec<f64> = (0..N)
        .map(|i| {
            let level = if i < N / 2 { 0.0 } else { 4.0 };
            level + 0.5 * x[i] + [0.1, -0.2, 0.15, -0.05, 0.0][i % 5]
        })
        .collect();
    df!("t" => t, "x0" => x, "y" => y).unwrap()
}

fn spec(name: &str, model: &str, half_life: &str, more: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "{name}", "model": {model}, "targets": ["y"], "features": ["x0"],
            "clock": "t", "gap_cap": 10.0, "half_life": {half_life}, "min_weight": 2.0{more}}}"#
    ))
    .unwrap()
}

const EWRIDGE: &str = r#"{"type": "ewridge"}"#;
const SMOOTHED: &str = r#"{"type": "kalman", "coef_half_life": 20, "smooth_span": 9.5}"#;
const DETECT: &str = r#", "emit_drift": true, "drift_threshold": 5.0, "coef_every": 1"#;
const RESET: &str =
    r#", "emit_drift": true, "drift_threshold": 5.0, "coef_every": 1, "drift_action": "reset""#;

fn fed(bank: &mut Bank, df: &DataFrame) -> DataFrame {
    let out = bank.fit_predict(df).unwrap();
    DataFrame::new(df.height(), out)
        .unwrap()
        .unnest(["m"], None)
        .unwrap()
}

/// `df` through `spec` with the rows before `cut` fed first, the clock then
/// drained to row `cut`'s and the rest fed: the rest's output.
fn drained(spec: &Spec, df: &DataFrame, cut: usize) -> DataFrame {
    let mut bank = Bank::new(vec![spec.clone()]).unwrap();
    fed(&mut bank, &df.slice(0, cut));
    bank.drain_to(ClockValue::F64(cut as f64)).unwrap();
    fed(&mut bank, &df.slice(cut as i64, N - cut))
}

/// Every column alike, but for the drift flag of the first row: a detection
/// on a row the drain released has no output row to be flagged on.
fn assert_same(got: &DataFrame, want: &DataFrame, at: &str) {
    for c in want.columns() {
        let mut g = got.column(c.name()).unwrap().clone();
        let mut c = c.clone();
        if c.name().starts_with("drift_") {
            let rows = c.len() - 1;
            (g, c) = (g.slice(1, rows), c.slice(1, rows));
        }
        assert!(
            g.equals_missing(&c),
            "{at}: {} is {g:?} where {c:?} was to be",
            c.name()
        );
    }
}

/// The rows where each half-life's detector fired, in a run that does not
/// reset.
fn fired(half_life: &str) -> Vec<usize> {
    let mut bank = Bank::new(vec![spec("m", EWRIDGE, half_life, DETECT)]).unwrap();
    let out = fed(&mut bank, &frame());
    let flags = out.column("drift_y").unwrap().bool().unwrap();
    flags
        .iter()
        .enumerate()
        .filter_map(|(i, f)| (f == Some(true)).then_some(i))
        .collect()
}

#[test]
fn a_drain_learns_what_a_chunk_would_wherever_it_cuts() {
    // The long half-life fires and the short one does not, so which of them
    // a reset takes shows.
    assert_eq!(fired("8.0"), [0; 0]);
    assert!(!fired("60.0").is_empty());
    let df = frame();
    let specs = [
        (EWRIDGE, "60.0", RESET),
        (EWRIDGE, "[8.0, 60.0]", RESET),
        (EWRIDGE, "60.0", DETECT),
        (EWRIDGE, "[8.0, 60.0]", DETECT),
        (SMOOTHED, "60.0", RESET),
    ];
    for (model, half_life, action) in specs {
        let spec = spec(
            "m",
            model,
            half_life,
            &format!(r#"{action}, "embargo": 6.0"#),
        );
        let whole = fed(&mut Bank::new(vec![spec.clone()]).unwrap(), &df);
        let fires = whole
            .columns()
            .iter()
            .any(|c| c.name().starts_with("drift_y") && c.bool().unwrap().any());
        assert!(fires, "{model} {half_life} {action} detects nothing");
        for cut in 1..N {
            let rest = drained(&spec, &df, cut);
            assert_same(
                &rest,
                &whole.slice(cut as i64, N - cut),
                &format!("{model} {half_life} {action} cut {cut}"),
            );
        }
    }
}

/// A child learns the rows a drain releases against its parent's
/// coefficients, one at a time, and resets on the row its detector fires on
/// as it does where a chunk's row releases them.
#[test]
fn a_drain_resets_a_child_where_a_chunk_would() {
    let df = frame();
    let held = r#", "embargo": 6.0"#;
    let parent = spec("p", EWRIDGE, "200.0", held);
    let model = r#"{"type": "ewridge", "prior_from": "p", "prior_weight": 0.5}"#;
    for (half_life, action) in [
        ("60.0", RESET),
        ("[8.0, 60.0]", RESET),
        ("[8.0, 60.0]", DETECT),
    ] {
        let child = spec("m", model, half_life, &format!("{action}{held}"));
        let new = || Bank::new(vec![parent.clone(), child.clone()]).unwrap();
        let fed = |bank: &mut Bank, df: &DataFrame| {
            let out = bank.fit_predict(df).unwrap();
            DataFrame::new(df.height(), vec![out[1].clone()])
                .unwrap()
                .unnest(["m"], None)
                .unwrap()
        };
        let whole = fed(&mut new(), &df);
        let fires = whole
            .columns()
            .iter()
            .any(|c| c.name().starts_with("drift_y") && c.bool().unwrap().any());
        assert!(fires, "{half_life} {action} detects nothing");
        for cut in 1..N {
            let mut bank = new();
            fed(&mut bank, &df.slice(0, cut));
            bank.drain_to(ClockValue::F64(cut as f64)).unwrap();
            let rest = fed(&mut bank, &df.slice(cut as i64, N - cut));
            let want = whole.slice(cut as i64, N - cut);
            assert_same(&rest, &want, &format!("{half_life} {action} cut {cut}"));
        }
    }
}

#[test]
fn without_a_reset_each_half_life_detects_on_its_own() {
    let df = frame();
    let both = fed(
        &mut Bank::new(vec![spec("m", EWRIDGE, "[8.0, 60.0]", DETECT)]).unwrap(),
        &df,
    );
    for (half_life, suffix) in [("8.0", "@h8"), ("60.0", "@h60")] {
        let one = fed(
            &mut Bank::new(vec![spec("m", EWRIDGE, half_life, DETECT)]).unwrap(),
            &df,
        );
        for c in one.columns() {
            let name = format!("{}{suffix}", c.name());
            let Ok(got) = both.column(&name) else {
                continue;
            };
            let got = got.clone().with_name(c.name().clone());
            assert!(got.equals_missing(c), "{name}: {got:?} where {c:?}");
        }
        assert!(both.column(&format!("pred_y{suffix}")).is_ok());
    }
}

/// A child that reads its parent's coefficients reads the same ones beside a
/// detector that resets and never fires as beside none.
#[test]
fn a_parent_that_could_reset_hands_its_child_the_same_prior() {
    let df = frame().slice(0, N / 2);
    let child = spec(
        "c",
        r#"{"type": "ewridge", "prior_from": "m", "prior_weight": 5.0}"#,
        "8.0",
        "",
    );
    let run = |more: &str| {
        let parent = spec("m", EWRIDGE, "8.0", more);
        let mut bank = Bank::new(vec![parent, child.clone()]).unwrap();
        let out = bank.fit_predict(&df).unwrap();
        out[1].clone()
    };
    let plain = run("");
    let watched =
        run(r#", "emit_drift": true, "drift_threshold": 1000.0, "drift_action": "reset""#);
    assert!(watched.equals_missing(&plain), "{watched:?}\n{plain:?}");
}
