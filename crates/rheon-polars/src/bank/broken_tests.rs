//! The broken latch is set as the streams start to learn, so whatever stops
//! a call from there -- a panic in a worker, an error after a layer learned
//! -- leaves the bank refusing to go on, as a refusal mid-chunk does. Only
//! the hook the notice tests use (`Bank::fail_next_call_after_learning`)
//! returns without the latch: those tests save the bank it leaves, to
//! freeze the notices such a call keeps.
use crate::{Bank, Spec};
use polars::prelude::*;

fn spec() -> Spec {
    serde_json::from_str(
        r#"{"name": "m", "model": {"type": "ewridge", "ridge": 0.5},
            "targets": ["y"], "features": ["x"], "half_life": 4.0, "group": "g"}"#,
    )
    .unwrap()
}

fn rows(from: usize, n: usize) -> DataFrame {
    let x: Vec<f64> = (from..from + n).map(|i| (i % 7) as f64 - 3.0).collect();
    let y: Vec<f64> = x.iter().map(|v| 2.0 * v + 1.0).collect();
    let g: Vec<i64> = (from..from + n).map(|i| (i % 3) as i64).collect();
    df!("g" => g, "x" => x, "y" => y).unwrap()
}

#[test]
fn a_panic_while_the_streams_learn_breaks_the_bank() {
    let mut bank = Bank::new(vec![spec()]).unwrap();
    bank.fit_predict(&rows(0, 12)).unwrap();
    bank.panic_while_learning = true;
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = bank.fit_predict(&rows(12, 12));
    }));
    assert!(caught.is_err(), "the call panicked");
    assert!(bank.is_broken());
    for e in [
        bank.fit_predict(&rows(24, 3)).unwrap_err().to_string(),
        bank.save_bytes().unwrap_err(),
        bank.coef(0, None).unwrap_err(),
    ] {
        assert!(e.contains("cannot go on"), "{e}");
    }
}

#[test]
fn the_notice_tests_hook_leaves_the_bank_unbroken() {
    let mut bank = Bank::new(vec![spec()]).unwrap();
    bank.fit_predict(&rows(0, 12)).unwrap();
    bank.fail_next_call_after_learning();
    assert!(bank.fit_predict(&rows(12, 12)).is_err());
    assert!(!bank.is_broken());
    bank.save_bytes().unwrap();
    bank.fit_predict(&rows(24, 3)).unwrap();
}

#[test]
fn a_call_that_completes_or_is_refused_before_learning_leaves_it_unbroken() {
    let mut bank = Bank::new(vec![spec()]).unwrap();
    bank.fit_predict(&rows(0, 12)).unwrap();
    assert!(!bank.is_broken());
    // A missing column is refused before any row is learned.
    let bad = rows(12, 3).drop("y").unwrap();
    assert!(bank.fit_predict(&bad).is_err());
    assert!(!bank.is_broken());
    bank.fit_predict(&rows(12, 3)).unwrap();
    assert!(!bank.is_broken());
}

fn formula_spec() -> Spec {
    serde_json::from_str(
        r#"{"name": "f", "model": {"type": "ewridge", "ridge": 0.5},
            "targets": [{"name": "fwd", "formula": ["-", ["rewm_mean", ["col", "y"],
                {"half_life": 5.0, "window_size": 10.0}], ["col", "y"]]}],
            "features": ["x"], "clock": "t", "gap_cap": 100.0, "half_life": 4.0,
            "group": "g", "embargo": 10.0}"#,
    )
    .unwrap()
}

fn timed(from: usize, n: usize) -> DataFrame {
    let mut df = rows(from, n);
    df.with_column(Column::new(
        "t".into(),
        (from..from + n).map(|i| i as f64).collect::<Vec<_>>(),
    ))
    .unwrap();
    df
}

/// The latch is set where the formula cores begin to move, for a bank with
/// a formula target, whose cores a panic leaves half moved; a bank with
/// none has moved nothing there, and a panic at that point leaves it whole
/// (`delete !` of `!formula_specs.is_empty()`).
#[test]
fn a_panic_as_the_formula_cores_move_breaks_a_bank_with_formula_targets_only() {
    let mut formulas = Bank::new(vec![formula_spec()]).unwrap();
    formulas.fit_predict(&timed(0, 12)).unwrap();
    formulas.panic_as_cores_move = true;
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = formulas.fit_predict(&timed(12, 12));
    }));
    assert!(caught.is_err(), "the call panicked");
    assert!(formulas.is_broken());

    let mut plain = Bank::new(vec![spec()]).unwrap();
    plain.fit_predict(&rows(0, 12)).unwrap();
    plain.panic_as_cores_move = true;
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = plain.fit_predict(&rows(12, 12));
    }));
    assert!(caught.is_err(), "the call panicked");
    assert!(!plain.is_broken());
    plain.fit_predict(&rows(24, 3)).unwrap();
}
