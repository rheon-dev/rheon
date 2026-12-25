//! A `lasso`'s floors: the warm-up a descent's sweeps are excused by, read
//! per Gram under `target_gaps = "pairwise"`, and which targets a row's
//! prediction serves.

use super::*;
use crate::{Decay, OnlineModel};

fn cfg(k: usize, m: usize) -> LassoCfg {
    LassoCfg {
        n_features: k,
        n_targets: m,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        lasso_path: vec![0.01, 0.001, 0.0],
        l1_ratio: 1.0,
        select_half_life: None,
        min_weight: 0.0,
        target_min_weight: Vec::new(),
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        max_iter: 100,
        tol: 1e-10,
        target_gaps: TargetGaps::Pairwise,
        min_weight_holds_learning: false,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        positive: false,
    }
}

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

/// `rows` rows of 50 correlated features and one target, a clock unit
/// apart, under `window`: the descents that ran out of sweeps and counted,
/// after row 400 and in all.
fn failures(window: f64, rows: usize) -> (u64, u64) {
    let k = 50;
    let mut c = cfg(k, 1);
    c.window = Some(window);
    let mut m = Lasso::new(c).unwrap();
    let mut s = 13u64;
    let mut at_row_400 = 0;
    for i in 0..rows {
        let common = lcg(&mut s);
        let x: Vec<f64> = (0..k).map(|_| 0.7 * common + lcg(&mut s)).collect();
        let y = x[0] - 0.5 * x[1] + 0.25 * x[2] + 0.5 * lcg(&mut s);
        m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        if i == 399 {
            at_row_400 = m.solve_failures;
        }
    }
    (at_row_400, m.solve_failures)
}

/// Under `pairwise`, a window that has dropped no row is still warming up:
/// its sweeps running out at 50 features, on a Kish size under the 115 that
/// 100 sweeps need, is not a failure.
#[test]
fn a_pairwise_window_that_has_dropped_no_row_is_in_its_warm_up() {
    assert_eq!(failures(2000.0, 100).1, 0);
}

/// Once rows age out of it, a pairwise window of 80 rows holds no more
/// however long the stream, so its sweeps running out counts.
#[test]
fn a_pairwise_window_that_drops_rows_counts_its_failures() {
    let (at_row_400, all) = failures(80.0, 900);
    assert!(at_row_400 > 0, "none counted in the first 400 rows");
    assert!(
        all - at_row_400 >= 300,
        "{} counted after",
        all - at_row_400
    );
}

/// Three targets under a window of 10 rows and one solve, at the first row
/// the floor is reached: target 0 present on every row, target 1 on rows 0
/// to 14 only, target 2 on one row in three. The last row's predictions, and
/// those of a read without a step after it.
fn last_predictions(min_weight: f64, floor_reads_kish: bool) -> [Vec<f64>; 2] {
    let mut c = cfg(2, 3);
    c.target_gaps = TargetGaps::OwnRows;
    c.min_weight = min_weight;
    c.window = Some(10.0);
    c.solve_every = 1e9;
    c.max_rows_between_solves = 100_000;
    let mut m = Lasso::new(c).unwrap();
    m.set_min_weight_kish(floor_reads_kish);
    let mut s = 5u64;
    let mut last = Vec::new();
    for i in 0..60 {
        let x = [lcg(&mut s), lcg(&mut s)];
        let y = [
            Some(x[0] + lcg(&mut s)),
            (i < 15).then(|| x[1] + lcg(&mut s)),
            (i % 3 == 0).then(|| x[0] - x[1]),
        ];
        let d = if i == 0 { 0.0 } else { 1.0 };
        last = m.step(&x, &y, d, 1.0).pred;
        if i == 20 {
            assert!(m.beta.is_some(), "a solve has run");
        }
    }
    [last, m.predict(&[0.5, -0.5], 0.0).pred]
}

/// Under the default floor, a count of rows compared with each target's
/// Kish size, a row serves a target whose size meets it and no other: not
/// target 2, about 3 rows of the 10 the window holds under a floor of 8.
#[test]
fn a_row_serves_the_targets_whose_kish_size_meets_the_floor() {
    for last in last_predictions(8.0, true) {
        assert!(last[..3].iter().all(|p| p.is_finite()), "{last:?}");
        assert!(
            last[3..].iter().all(|p| p.is_nan()),
            "targets short of the floor: {last:?}"
        );
    }
}

/// A target with no row left in the window is not served, though the model
/// has solved it before and the floor, here a weight of 0, is met.
#[test]
fn a_target_with_no_row_in_the_window_is_not_served() {
    for last in last_predictions(0.0, false) {
        assert!(last[..3].iter().all(|p| p.is_finite()), "{last:?}");
        assert!(last[3..6].iter().all(|p| p.is_nan()), "{last:?}");
        assert!(last[6..].iter().all(|p| p.is_finite()), "{last:?}");
    }
}

/// The default floor is a count of rows the bank sets on: the model then
/// hands each target's Kish size, `(Σw)²/Σw²` of the rows it is present on,
/// and otherwise hands none.
#[test]
fn each_targets_kish_size_is_handed_out_while_the_floor_reads_it() {
    let mut c = cfg(2, 2);
    // Each target's Gram is of its own rows.
    c.target_gaps = TargetGaps::OwnRows;
    c.min_weight = 3.0;
    let mut m = Lasso::new(c).unwrap();
    let mut s = 3u64;
    let (mut sum, mut sq) = ([0.0; 2], [0.0; 2]);
    for i in 0..30 {
        let x = [lcg(&mut s), lcg(&mut s)];
        let y = [Some(x[0]), (i % 2 == 0).then(|| x[1])];
        let w = 1.0 + (i % 4) as f64;
        m.step(&x, &y, if i == 0 { 0.0 } else { 1.0 }, w);
        for j in 0..2 {
            if y[j].is_some() {
                sum[j] += w;
                sq[j] += w * w;
            }
        }
    }
    let mut out = vec![7.0];
    assert!(!m.min_weight_kish());
    assert!(!m.target_kish_into(&mut out) && out.is_empty(), "{out:?}");
    m.set_min_weight_kish(true);
    assert!(m.min_weight_kish());
    assert!(m.target_kish_into(&mut out));
    for j in 0..2 {
        let want = sum[j] * sum[j] / sq[j];
        assert!((out[j] - want).abs() < 1e-9 * want, "{out:?}: {want}");
    }
}

/// Each target short of the default floor is withheld alone, whichever its
/// place: here the first, one row in three of a window of 10 under a floor
/// of 8, beside one on every row.
#[test]
fn a_short_first_target_is_withheld_alone() {
    let mut c = cfg(2, 2);
    c.target_gaps = TargetGaps::OwnRows;
    c.min_weight = 8.0;
    c.window = Some(10.0);
    let mut m = Lasso::new(c).unwrap();
    m.set_min_weight_kish(true);
    let mut s = 5u64;
    let mut last = Vec::new();
    for i in 0..40 {
        let x = [lcg(&mut s), lcg(&mut s)];
        let y = [(i % 3 == 0).then(|| x[0]), Some(x[1])];
        last = m.step(&x, &y, if i == 0 { 0.0 } else { 1.0 }, 1.0).pred;
    }
    assert!(last[..3].iter().all(|p| p.is_nan()), "{last:?}");
    assert!(last[3..].iter().all(|p| p.is_finite()), "{last:?}");
}

/// Where every target is short of the default floor, the row serves none:
/// each row is predicted only once 8 rows are behind it.
#[test]
fn a_row_with_every_target_short_of_the_floor_is_withheld() {
    let mut c = cfg(2, 1);
    c.min_weight = 8.0;
    let mut m = Lasso::new(c).unwrap();
    m.set_min_weight_kish(true);
    let mut s = 5u64;
    for i in 0..12 {
        let x = [lcg(&mut s), lcg(&mut s)];
        let pred = m.step(&x, &[Some(x[0])], 1.0, 1.0).pred;
        assert_eq!(
            pred.iter().all(|p| p.is_finite()),
            i >= 8,
            "row {i}: {pred:?}"
        );
        assert_eq!(pred.iter().all(|p| p.is_nan()), i < 8, "row {i}: {pred:?}");
    }
}
