//! A windowed `lasso`'s reads between rows: the copy a later read is cut
//! at, the copy a due solve runs in, and the keys that say which of two
//! reads see the same window. Each fit is held to an exact solve of the
//! rows its window holds (`crate::oracle`).

use super::*;
use crate::{Decay, OnlineModel};

/// The window, in clock units; rows are a clock unit apart.
const WINDOW: f64 = 10.0;

fn model(window: Option<f64>) -> Lasso {
    Lasso::new(LassoCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        lasso_path: vec![0.0],
        l1_ratio: 1.0,
        select_half_life: None,
        min_weight: 0.0,
        target_min_weight: Vec::new(),
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        max_iter: 10_000,
        tol: 1e-14,
        target_gaps: TargetGaps::OwnRows,
        min_weight_holds_learning: false,
        window,
        window_every: None,
        max_rows_between_snapshots: None,
        positive: false,
    })
    .unwrap()
}

/// Row `i`: two features that are not collinear and a target no line of
/// them fits, so each window has a fit of its own.
fn row(i: usize) -> ([f64; 2], f64) {
    let t = i as f64;
    let x = [(t * 0.7).sin(), (t * 1.3).cos()];
    (x, 1.0 + 2.0 * x[0] - x[1] + 0.3 * (t * 2.9).sin())
}

/// Thirty rows, at clocks 0 to 29.
fn run(window: Option<f64>) -> Lasso {
    let mut m = model(window);
    for i in 0..30 {
        let (x, y) = row(i);
        m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    m
}

/// Whether `m`'s coefficients are the least-squares fit of the rows `from`
/// to 29: its own normal equations, solved by an LU no model runs.
#[track_caller]
fn assert_fit_of_rows_from(m: &Lasso, from: usize) {
    let (mut a, mut b) = (vec![0.0; 9], vec![0.0; 3]);
    for i in from..30 {
        let (x, y) = row(i);
        let z = [1.0, x[0], x[1]];
        for r in 0..3 {
            b[r] += z[r] * y;
            for c in 0..3 {
                a[r * 3 + c] += z[r] * z[c];
            }
        }
    }
    let want = crate::oracle::solve(&a, &b);
    let got = &m.coefficients().expect("a fit")[0][0];
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 1e-7, "rows {from}..30: {got:?} {want:?}");
    }
}

/// A solve a learned row brought due under a window waits for the next read;
/// a copy solves it at the last read's cut, the rows of age under 10 at the
/// newest row's stamp and that row, and leaves the model as it was.
#[test]
fn a_due_solve_runs_in_a_copy_at_the_last_reads_cut() {
    let m = run(Some(WINDOW));
    let before = m.coefficients().cloned();
    let copy = m.solved_copy().expect("a solve is due");
    assert_fit_of_rows_from(&copy, 20);
    assert_eq!(m.coefficients().cloned(), before);
    // Nothing is due without a window: the row solved as it was learned.
    assert!(run(None).solved_copy().is_none());
}

/// A read five units after the newest row reads the rows of age under 10
/// there, rows 25 to 29, in a copy.
#[test]
fn a_later_read_fits_the_rows_its_window_holds() {
    let m = run(Some(WINDOW));
    let at = m.next_stamp(5.0).unwrap();
    let copy = m.read_copy_at(at).expect("the window has moved");
    assert_fit_of_rows_from(&copy, 25);
    assert!(!copy.window_emptied());
    assert!(run(None).next_stamp(5.0).is_none());
}

/// A read with every row out of its window finds it empty; the model says
/// so only once it has itself been read there.
#[test]
fn a_read_past_every_row_finds_the_window_empty() {
    let mut m = run(Some(WINDOW));
    let far = m.next_stamp(50.0).unwrap();
    assert!(m.read_copy_at(far).expect("moved").window_emptied());
    assert!(!m.window_emptied());
    m.settle_at(far);
    assert!(m.window_emptied());
    assert!(!run(None).window_emptied());
}

/// Two reads see the same copy exactly when their windows hold the same
/// rows. A read has a key while a solve is due, though its window has not
/// moved, and once the model is solved only where its window has moved.
#[test]
fn a_read_key_names_the_window_read() {
    let mut m = run(Some(WINDOW));
    let same = m.next_stamp(0.0).unwrap();
    let five = m.next_stamp(5.0).unwrap();
    let eight = m.next_stamp(8.0).unwrap();
    let unmoved = m.read_key_at(same).expect("a solve is due");
    assert!(m.read_copy_at(same).is_some(), "the copy solves it");
    assert!(m.read_key_holds(same, &unmoved));
    let key = m.read_key_at(five).expect("moved");
    assert!(m.read_key_holds(five, &key));
    assert!(!m.read_key_holds(eight, &key), "three rows fewer");
    m.settle_at(same);
    assert!(m.read_key_at(same).is_none(), "solved, and not moved");
    assert!(!m.read_key_holds(same, &key));
    assert!(!m.read_key_holds(same, &unmoved), "nothing to copy for");
    assert!(m.solved_copy().is_none(), "nothing is due");
    assert!(m.read_copy_at(five).is_some(), "the window has moved");
    assert!(m.read_copy_at(same).is_none());
    let again = m.read_key_at(five).expect("moved");
    assert!(m.read_key_holds(five, &again));
}

/// A window with no decay takes its oldest rows out by subtraction. A row
/// of weight 1e8 that has left one leaves the ten rows inside it, weights 1
/// and 3 in turn, their Kish size of `20² / 50 = 8`: their squares are kept
/// past the big one's rounding, so the count of rows is not read for it.
#[test]
fn a_heavy_row_that_has_left_the_window_leaves_the_kish_size_exact() {
    let mut m = model(Some(WINDOW));
    m.set_min_weight_kish(true);
    for i in 0..40 {
        let (x, y) = row(i);
        let w = if i == 0 {
            1e8
        } else if i % 2 == 0 {
            1.0
        } else {
            3.0
        };
        m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, w);
    }
    let mut out = Vec::new();
    assert!(m.target_kish_into(&mut out));
    assert!((out[0] - 8.0).abs() < 1e-9, "{out:?}");
}

/// With two targets, each penalty's error is scored where that target's own
/// prediction is within the doubles: a prediction past them, for the smaller
/// penalty of one target and no other, leaves that penalty's error as it was.
#[test]
fn a_prediction_past_the_doubles_is_left_out_of_its_own_targets_errors() {
    let mut c = model(None).cfg;
    c.n_features = 1;
    c.n_targets = 2;
    c.lasso_path = vec![1e9, 0.0];
    let mut m = Lasso::new(c).unwrap();
    for i in 0..30 {
        let u = (i as f64 * 0.7).sin();
        // Target 0 is flat, target 1 has a slope of 1e60.
        m.step(&[u * 1e-60], &[Some(2.0), Some(u)], 1.0, 1.0);
    }
    let before = m.sel_err.clone();
    let pred = m.step(&[1e100], &[Some(3.0), Some(1.0)], 1.0, 1.0).pred;
    assert!(pred[1].is_finite() && pred[2].is_finite(), "{pred:?}");
    assert!(!((1.0 - pred[3]) * (1.0 - pred[3])).is_finite(), "{pred:?}");
    assert_eq!(m.sel_err[1][1], before[1][1]);
    assert!(m.sel_err[1][0] != before[1][0] && m.sel_err[1][0].is_finite());
    assert!(m.sel_err[0][1] != before[0][1] && m.sel_err[0][1].is_finite());
}

/// A model read at a stamp is solved there: not again while its window holds
/// the same rows, and again once a row has left.
#[test]
fn a_read_solves_again_only_where_the_window_has_moved() {
    let mut m = run(Some(WINDOW));
    let same = m.next_stamp(0.0).unwrap();
    m.settle_at(same);
    assert_fit_of_rows_from(&m, 20);
    let attempts = m.solve_attempts;
    m.settle_at(same);
    assert_eq!(m.solve_attempts, attempts);
    let five = m.next_stamp(5.0).unwrap();
    m.settle_at(five);
    assert!(m.solve_attempts > attempts);
    assert_fit_of_rows_from(&m, 25);
}

/// Where the window moves under a read, the penalty is chosen again on the
/// errors inside it, and two penalties of the same error keep the first of
/// the path.
#[test]
fn a_tie_after_the_window_moves_keeps_the_first_of_the_path() {
    let mut c = model(Some(WINDOW)).cfg;
    // Both penalties hold every slope at 0, so their errors are the same.
    c.lasso_path = vec![1e9, 1e8];
    let mut m = Lasso::new(c).unwrap();
    for i in 0..30 {
        let (x, y) = row(i);
        m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let five = m.next_stamp(5.0).unwrap();
    m.settle_at(five);
    assert_eq!(m.sel_idx, vec![0]);
}

/// A model and its copy compare equal: what a step is handed between rows
/// is not state.
#[test]
fn a_model_equals_its_clone() {
    let m = run(Some(WINDOW));
    assert!(m == m.clone());
}
