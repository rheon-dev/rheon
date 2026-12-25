//! What the bank asks a model of its coefficient row and of its window: the
//! row it is served with, and the most a snapshot can grow to.

use super::*;
use rheon_core::{OnlineModel, WindowGrowth};

/// The rows read through a copy of every coefficient, on this thread.
fn copied() -> usize {
    ROWS_THROUGH_COEFFICIENTS.with(std::cell::Cell::get)
}

fn built(model: &str, targets: &str, features: &str) -> AnyModel {
    let spec: Spec = serde_json::from_str(&format!(
        r#"{{"name": "m", "targets": [{targets}], "features": [{features}],
            "half_life": 1000.0, "min_weight": 0.0, "model": {model}}}"#
    ))
    .unwrap();
    crate::stream::build::build_one_for(&spec, Decay::Halflife(1000.0), 0).unwrap()
}

fn row(i: usize) -> ([f64; 2], f64) {
    let x = [
        ((i * 37) % 11) as f64 / 11.0 - 0.5,
        ((i * 53) % 13) as f64 / 13.0 - 0.5,
    ];
    let y = 2.0 * x[0] - x[1] + ((i * 29) % 7) as f64 / 7.0;
    (x, y)
}

/// The served row is the one the next row is predicted from, `ŷ = b₀ + b·x`:
/// a `quantile` fit's least-squares rows are served with a level in their
/// intercept, which the row holds and the fit's own coefficients do not.
#[test]
fn a_robust_row_is_the_coefficients_the_next_row_is_served_with() {
    for model in [
        r#"{"type": "quantile", "quantile": 0.9}"#,
        r#"{"type": "huber"}"#,
    ] {
        let mut m = built(model, r#""y""#, r#""a", "b""#);
        let (mut compared, mut lifted) = (0, 0);
        for i in 0..60 {
            let (x, y) = row(i);
            let AnyModel::Robust(r) = &mut m else {
                panic!("{model}");
            };
            r.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            let (next, _) = row(i + 1);
            let pred = r.predict(&next, 0.0).pred[0];
            if !pred.is_finite() {
                continue;
            }
            let own = r.coefficients().expect("a fit")[0].clone();
            let mut served = [f64::NAN; 3];
            // Read in place, as a `prior_from` parent's is twice a row.
            let before = copied();
            assert!(m.coefficient_row_into(0, &mut served), "{model} row {i}");
            assert_eq!(copied(), before, "{model} row {i}: copied");
            let from_row = served[0] + served[1] * next[0] + served[2] * next[1];
            assert!(
                (from_row - pred).abs() < 1e-9,
                "{model} row {i}: {from_row} {pred}"
            );
            compared += 1;
            lifted += usize::from(served[0] != own[0]);
        }
        assert!(compared > 20, "{model}: {compared}");
        assert_eq!(lifted > 0, model.contains("quantile"), "{model}: {lifted}");
    }
}

/// The most a snapshot can grow to is at least what it reaches once a row
/// parts the targets' Grams, and is said only where a ring of that size
/// would pass its budget.
#[test]
fn a_snapshot_can_outgrow_up_to_what_a_parted_gram_takes() {
    let ridge = |mib: f64| {
        built(
            &format!(
                r#"{{"type": "ewridge", "window_size": 1e6, "snapshot_every": 1,
                    "window_budget": {{"refuse": {mib}}}}}"#
            ),
            r#""y0", "y1""#,
            r#""a""#,
        )
    };
    // The bytes of the model's next snapshot, past what its ring holds.
    let size = |m: &AnyModel| {
        let mut shadow = m.window_shadow().expect("a window");
        let held = shadow.bytes();
        shadow.learn(1.0, None);
        shadow.bytes() - held
    };
    // Both targets learn a row, so they share one Gram.
    let learned = |mib: f64| {
        let mut m = ridge(mib);
        let AnyModel::EwRidge(r) = &mut m else {
            panic!("an ewridge");
        };
        r.step(&[0.5], &[Some(1.0), Some(2.0)], 0.0, 1.0);
        m
    };
    let both = WindowGrowth {
        parts: true,
        weighs: false,
    };
    let shared = size(&learned(1.0));
    // Room for ten shared snapshots and a half.
    let budget = (10 * shared + shared / 2) as f64 / (1024.0 * 1024.0);
    let mut m = learned(budget);
    let most = m.window_could_outgrow(10, both).expect("grown past");
    assert!(most > shared, "{most} {shared}");
    // A row with one of the two targets parts the Grams; the next snapshot
    // is that size.
    let AnyModel::EwRidge(r) = &mut m else {
        panic!("an ewridge");
    };
    r.step(&[0.25], &[Some(1.0), None], 1.0, 1.0);
    assert!(size(&m) > shared);
    assert!(size(&m) <= most, "{} {most}", size(&m));
    // Too few rows to fill the budget even grown, a row that cannot part
    // the targets, and no window.
    let m = learned(budget);
    assert_eq!(m.window_could_outgrow(2, both), None);
    let neither = WindowGrowth {
        parts: false,
        weighs: false,
    };
    assert_eq!(m.window_could_outgrow(10, neither), None);
    let plain = built(r#"{"type": "ewridge"}"#, r#""y0", "y1""#, r#""a""#);
    assert_eq!(plain.window_could_outgrow(1000, both), None);
}

/// A kind that keeps no row to read in place gives its row from a copy of its
/// coefficients, which is what the count counts.
#[test]
fn a_kind_without_a_row_of_its_own_reads_a_copy() {
    let mut m = built(r#"{"type": "holt"}"#, r#""y""#, "");
    let AnyModel::Holt(h) = &mut m else {
        panic!("a holt");
    };
    for i in 0..5 {
        h.step(
            &[],
            &[Some(f64::from(i))],
            if i == 0 { 0.0 } else { 1.0 },
            1.0,
        );
    }
    let width = m.coefficients().expect("a fit")[0].len();
    let mut row = vec![f64::NAN; width];
    let before = copied();
    assert!(m.coefficient_row_into(0, &mut row));
    assert_eq!(copied(), before + 1);
    assert_eq!(row, m.coefficients().expect("a fit")[0]);
}
