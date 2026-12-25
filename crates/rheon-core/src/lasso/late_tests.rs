//! A windowed `lasso` learning a row late (one whose stamp is older than a
//! learned row's): the window holds it by its stamp, and the weight handed
//! decays from the row it was learned on (a stream hands one already decayed
//! by the row's age), in the fit's sums and in the errors the penalty is
//! chosen by. Each is a closed form over the rows the window holds.

use super::*;
use crate::{Decay, OnlineModel, Stamp};

const WINDOW: f64 = 10.0;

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
        window: Some(WINDOW),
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

/// A row as the model took it: its stamp, the clock it was learned on, its
/// prediction at each penalty.
struct Fed {
    at: usize,
    on: usize,
    y: f64,
    pred: Vec<f64>,
}

/// Rows 0 to `last` in order, one clock unit apart, but row `late`, learned
/// after row `late + 5` under its own stamp and no step of the clock, its
/// target `late_y` where one is given.
fn run(late: usize, last: usize, late_y: Option<f64>) -> (Lasso, Vec<Fed>) {
    let mut m = Lasso::new(cfg()).unwrap();
    let mut fed = Vec::new();
    let mut clock = 0;
    for i in 0..=last {
        let due = if i == late + 5 {
            vec![i, late]
        } else if i == late {
            vec![]
        } else {
            vec![i]
        };
        for at in due {
            let (x, mut y, w) = row(at);
            if at == late {
                y = late_y.unwrap_or(y);
            }
            let step = if at == late { 0 } else { at - clock };
            clock += step;
            m.stamp_next(Stamp::from(at as f64));
            let pred = m.step(&x, &[Some(y)], step as f64, w).pred;
            fed.push(Fed {
                at,
                on: clock,
                y,
                pred,
            });
        }
    }
    (m, fed)
}

/// The rows of `fed` the window holds at clock `now`, each with its weight
/// under a half-life of `half_life`: its own, decayed since it was learned.
fn held(fed: &[Fed], now: usize, half_life: f64) -> Vec<(&Fed, f64)> {
    fed.iter()
        .filter(|f| ((now - f.at) as f64) < WINDOW)
        .map(|f| {
            let age = (now - f.on) as f64;
            (f, row(f.at).2 * 0.5f64.powf(age / half_life))
        })
        .collect()
}

fn close(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-9 * (1.0 + want.abs()),
        "{what}: {got} for {want}"
    );
}

/// The late row, row 20 learned after row 25, is in the window's weight and
/// column means while its stamp is under 10 old, and out of both afterwards:
/// at row 32 by a boundary snapshot taken before the row was learned, at row
/// 35 by one taken after.
#[test]
fn a_late_row_is_in_the_windows_moments_while_its_stamp_is_in_the_window() {
    for (last, inside) in [(27, true), (32, false), (35, false)] {
        let (m, fed) = run(20, last, None);
        let rows = held(&fed, last, 8.0);
        assert_eq!(rows.iter().any(|(f, _)| f.at == 20), inside);
        let total: f64 = rows.iter().map(|(_, a)| a).sum();
        let (parts, _) = m.gram_parts();
        close(parts[0].target_weights[0], total, "weight");
        for c in 0..2 {
            let mean = rows.iter().map(|(f, a)| a * row(f.at).0[c]).sum::<f64>() / total;
            // Index 0 of the Gram is the intercept's column.
            close(parts[0].cov.mean(c + 1), mean, "mean");
        }
    }
}

/// The errors the penalty is chosen by hold the late row in the same way:
/// the window's mean squared error at each penalty, at the selection's own
/// half-life, and the weight it is a mean over.
#[test]
fn a_late_row_is_in_the_windows_selection_errors_while_its_stamp_is_in_the_window() {
    // The late row's own prediction at the first penalty, as a target that
    // penalty has no error on.
    let (_, fed) = run(20, 27, None);
    let exact = fed.iter().find(|f| f.at == 20).unwrap().pred[0];
    for late_y in [None, Some(exact)] {
        for (last, inside) in [(27, true), (32, false), (35, false)] {
            let (m, fed) = run(20, last, late_y);
            let rows = held(&fed, last, 5.0);
            assert_eq!(rows.iter().any(|(f, _)| f.at == 20), inside);
            let total: f64 = rows.iter().map(|(_, a)| a).sum();
            let win = m.win.as_ref().unwrap();
            let (f, old) = win.snaps.cut(win.clock, m.select_decay(), 1).unwrap();
            close(m.sel_w[0] - f * old.sel_w[0], total, "selection weight");
            let got = m.window_sel_err(0, true).unwrap();
            for (l, &err) in got.iter().enumerate() {
                let want = rows
                    .iter()
                    .map(|(fed, a)| a * (fed.y - fed.pred[l]).powi(2))
                    .sum::<f64>()
                    / total;
                close(err, want, "mean squared error");
            }
        }
    }
}
