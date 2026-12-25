//! A `lasso`'s state: what it holds before and after its first solve, how
//! its configuration reads back, and what two shards' states may be merged
//! from.

use super::*;
use crate::{Decay, OnlineModel};

fn cfg() -> LassoCfg {
    LassoCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(8.0),
        lasso_path: vec![0.05, 0.001],
        l1_ratio: 1.0,
        select_half_life: Some(5.0),
        min_weight: 0.0,
        target_min_weight: Vec::new(),
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        max_iter: 2000,
        tol: 1e-12,
        target_gaps: TargetGaps::OwnRows,
        min_weight_holds_learning: false,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        positive: false,
    }
}

/// Row `i`'s features, target and weight.
fn row(i: usize) -> ([f64; 2], f64, f64) {
    let t = i as f64;
    let x = [(1.3 * t).sin() + 0.1 * t, (0.7 * t).cos()];
    let y = 0.5 * x[0] - 2.0 * x[1] + 3.0 + (2.9 * t).sin();
    (x, y, 1.0 + (i % 3) as f64)
}

/// A state that has not solved holds no coefficients, and names a bound on
/// the bytes its first solve adds to the state; once solved it adds none.
#[test]
fn the_bytes_a_first_solve_adds_are_bounded_beforehand() {
    let mut c = cfg();
    c.min_weight = 5.0;
    let mut m = Lasso::new(c).unwrap();
    let bytes = |m: &Lasso| rmp_serde::to_vec(m).unwrap().len() as u64;
    let mut before = None;
    for i in 0..40 {
        if m.beta.is_none() {
            before = Some((bytes(&m), m.unsolved_fit_bytes()));
        }
        let (x, y, w) = row(i);
        m.step(&x, &[Some(y)], 1.0, w);
    }
    assert!(m.beta.is_some());
    assert_eq!(m.unsolved_fit_bytes(), 0);
    let (unsolved, bound) = before.unwrap();
    // The path's two points over three coefficients, at least a byte each.
    assert!(bound >= 6, "{bound}");
    let mut fit = m.clone();
    fit.beta = None;
    let added = bytes(&m) - bytes(&fit);
    assert!(added > 40 && added <= bound, "{added} past {bound}");
    assert!(unsolved > 0);
}

/// A configuration reads back as it was written, with a cap on the rows
/// between snapshots, with `positive`, with both and with neither: each of
/// the two is written only when a later field needs it.
#[test]
fn a_configuration_round_trips_with_each_of_its_trailing_fields() {
    for max_rows_between_snapshots in [None, Some(5)] {
        for positive in [false, true] {
            let c = LassoCfg {
                window: Some(10.0),
                max_rows_between_snapshots,
                positive,
                ..cfg()
            };
            let bytes = rmp_serde::to_vec(&c).unwrap();
            let back: LassoCfg = rmp_serde::from_slice(&bytes).unwrap();
            assert_eq!(back, c);
        }
    }
}

/// Only states that neither decay nor window merge: each refusal says which
/// of the two it is.
#[test]
fn only_states_without_decay_or_window_are_merged() {
    let new = |decay, window| {
        Lasso::new(LassoCfg {
            decay,
            window,
            ..cfg()
        })
        .unwrap()
    };
    let never = Decay::Halflife(f64::INFINITY);
    assert!(new(never, None).merge_acc().is_ok());
    let refusal = new(Decay::Halflife(8.0), None).merge_acc().unwrap_err();
    assert!(refusal.contains("with decay"), "{refusal}");
    let refusal = new(never, Some(10.0)).merge_acc().unwrap_err();
    assert!(refusal.contains("windowed"), "{refusal}");
}

/// Each solve runs one descent per target and penalty, and each is counted
/// as an attempt.
#[test]
fn every_descent_is_counted_as_an_attempt() {
    let mut c = cfg();
    c.n_targets = 2;
    c.lasso_path = vec![0.1, 0.05, 0.001];
    let mut m = Lasso::new(c).unwrap();
    let mut solves = 0;
    let mut last = 0;
    for i in 0..20 {
        let (x, y, w) = row(i);
        m.step(&x, &[Some(y), Some(-y)], 1.0, w);
        if m.solve_attempts > last {
            assert_eq!(m.solve_attempts - last, 6, "row {i}");
            last = m.solve_attempts;
            solves += 1;
        }
    }
    assert!(solves >= 5, "{solves}");
}

/// A windowed model's ring holds snapshots of its sums, so it reports their
/// bytes; a model with no window reports none.
#[test]
fn a_window_reports_the_bytes_its_snapshots_hold() {
    let run = |window| {
        let mut m = Lasso::new(LassoCfg { window, ..cfg() }).unwrap();
        for i in 0..30 {
            let (x, y, w) = row(i);
            m.step(&x, &[Some(y)], 1.0, w);
        }
        m.window_bytes()
    };
    assert_eq!(run(None), 0);
    // Ten snapshots, each at least a mean, a co-moment and a weight a number.
    assert!(run(Some(10.0)) >= 10 * 8 * 10);
}
