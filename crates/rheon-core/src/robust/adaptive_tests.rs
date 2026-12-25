//! When the adaptive refit hands a fit to the stream, and when a target's
//! first rows each solve its fit.

use super::refit_tests::{adaptive, commit_row, one};
use super::*;

/// The fits of the rows' first try are not the stream's until the rows settle
/// them: a clean stream settles within the room, and past the second try.
#[test]
fn a_clean_streams_fit_settles_past_64_rows_and_within_the_room() {
    for seed in [1, 2, 3, 5, 11] {
        let data = one(1000, 0.0, seed);
        let huber = commit_row(&mut adaptive(RobustLoss::Huber { delta: 1.345 }), &data)
            .expect("commits within the room");
        assert!(huber > 64 && huber < 1000, "seed {seed}: huber at {huber}");
        let quantile = commit_row(&mut adaptive(RobustLoss::Quantile { tau: 0.7 }), &data)
            .expect("commits within the room");
        assert!(
            quantile > 64 && quantile < 1000,
            "seed {seed}: quantile at {quantile}"
        );
    }
}

/// Outliers raise the variance of the fit the rows give, and a try whose rows
/// do not settle it keeps collecting.
#[test]
fn a_try_whose_rows_do_not_settle_the_fit_keeps_collecting() {
    for seed in [1, 2, 3, 5, 7] {
        let data = one(1000, 0.4, seed);
        for loss in [
            RobustLoss::Huber { delta: 1.345 },
            RobustLoss::Quantile { tau: 0.7 },
        ] {
            let at = commit_row(&mut adaptive(loss), &data).expect("commits within the room");
            assert!(at > 16, "seed {seed}: {loss:?} at {at}, the first try");
        }
    }
}

/// A model that holds `rows` rows of a target under a floor of `floor` rows.
fn holding(holds_learning: bool, min_weight: f64, rows: u32) -> Robust {
    let mut cfg = adaptive(RobustLoss::Huber { delta: 1.345 }).cfg().clone();
    cfg.min_weight_holds_learning = holds_learning;
    cfg.min_weight = min_weight;
    let mut m = Robust::new(cfg).expect("a valid configuration");
    if let Some(seen) = m.seen.get_mut(0) {
        *seen = rows;
    }
    m.wobs[0] = f64::from(rows);
    m
}

/// The row that fills the model's floor solves the target's fit; no other row
/// does, and neither does one that is not there or carries no weight.
#[test]
fn a_row_solves_its_target_when_it_fills_the_floor() {
    let m = holding(false, 3.0, 2);
    assert!(m.own_solve(0, true, 1.0, 1.0, 3));
    assert!(!m.own_solve(0, true, 1.0, 1.0, 4));
    assert!(!m.own_solve(0, true, 1.0, 1.0, 2));
    assert!(!m.own_solve(0, false, 1.0, 1.0, 3));
    for weight in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(!m.own_solve(0, true, 1.0, weight, 3), "weight {weight}");
    }
}

/// Where `min_weight` holds learning back, the row that reaches it solves the
/// target: a weight of nothing reaches no floor, a floor of 0 included.
#[test]
fn a_floor_of_nothing_is_reached_by_the_first_weight() {
    let m = holding(true, 0.0, 0);
    assert!(m.own_solve(0, true, 1.0, 1.0, 9));
    let m = holding(true, 2.0, 0);
    assert!(!m.own_solve(0, true, 1.0, 1.0, 9));
    assert!(m.own_solve(0, true, 1.0, 2.0, 9));
}
