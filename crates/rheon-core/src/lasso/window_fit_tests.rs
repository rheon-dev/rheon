//! A windowed lasso's fit is the fit of the window's rows alone.

use super::tests::{cfg, lcg};
use super::*;
use crate::OnlineModel;

/// A fit is of the rows in the window and of nothing before them: a
/// long run's is the one of a model fed those rows alone, at the default
/// `max_iter`, over a path (`path`) or at one penalty. A window of `w`
/// serves a fit of `w - 1` rows: of fewer than the 20 features, of as
/// many, one more and well past them. The two are held together at every
/// sixth of the rows from 130 on, and at the last.
/// Where the rows are too few most descents end short of `tol`, and one
/// that started from its own last solution ended somewhere that solution
/// chose: 0.1 to 13 noise standard deviations away on 50 features. The
/// count returned is of the long runs' descents that ended short: each
/// caller holds it to a floor, so that the case is one of short descents
/// (1,413, 427, 426 and 231 of them here).
fn windows_fits_are_those_of_their_rows_alone(path: &[f64]) -> u64 {
    let k = 20;
    let mut short = 0;
    for window in [12.0, 20.0, 21.0, 22.0, 30.0, 60.0] {
        let mut c = cfg(k, 1, path.to_vec());
        c.window = Some(window);
        c.min_weight = 0.0;
        c.max_iter = 100;
        c.tol = 1e-10;
        let mut s = 11u64;
        let rows: Vec<(Vec<f64>, f64)> = (0..160)
            .map(|_| {
                let f = lcg(&mut s);
                let x: Vec<f64> = (0..k).map(|_| 0.8 * f + 0.6 * lcg(&mut s)).collect();
                let y = x
                    .iter()
                    .enumerate()
                    .map(|(j, v)| (1.0 - j as f64 / 9.5) * v);
                (x.clone(), y.sum::<f64>() + 0.5 * lcg(&mut s))
            })
            .collect();
        let mut long = Lasso::new(c.clone()).unwrap();
        for (i, (x, y)) in rows.iter().enumerate() {
            if i >= 130 && (i % 6 == 4 || i + 1 == rows.len()) {
                let mut fresh = Lasso::new(c.clone()).unwrap();
                for (q, (x, y)) in rows[i - window as usize..i].iter().enumerate() {
                    fresh.step(x, &[Some(*y)], if q == 0 { 0.0 } else { 1.0 }, 1.0);
                }
                let (a, b) = (long.coefficients().unwrap(), fresh.coefficients().unwrap());
                for (lam, (a, b)) in path.iter().zip(a[0].iter().zip(&b[0])) {
                    let gap =
                        a[0] - b[0] + (0..k).map(|j| x[j] * (a[j + 1] - b[j + 1])).sum::<f64>();
                    assert!(
                        gap.abs() < 1e-6,
                        "window {window}, {path:?} at {lam}, row {i}: {gap:e}"
                    );
                }
            }
            long.step(x, &[Some(*y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        assert!(window < 22.0 || long.solve_failures == 0, "window {window}");
        short += long.solve_failures;
    }
    short
}

#[test]
fn a_windows_fit_over_a_path_is_the_one_of_its_rows_alone() {
    let short = windows_fits_are_those_of_their_rows_alone(&[0.3, 0.1, 1e-2, 1e-4, 0.0]);
    assert!(short > 1000, "{short} descents ended short of `tol`");
}

#[test]
fn a_windows_fit_at_a_penalty_of_1e_2_is_the_one_of_its_rows_alone() {
    let short = windows_fits_are_those_of_their_rows_alone(&[1e-2]);
    assert!(short > 300, "{short} descents ended short of `tol`");
}

#[test]
fn a_windows_fit_at_a_penalty_of_1e_4_is_the_one_of_its_rows_alone() {
    let short = windows_fits_are_those_of_their_rows_alone(&[1e-4]);
    assert!(short > 300, "{short} descents ended short of `tol`");
}

#[test]
fn a_windows_fit_at_no_penalty_is_the_one_of_its_rows_alone() {
    let short = windows_fits_are_those_of_their_rows_alone(&[0.0]);
    assert!(short > 150, "{short} descents ended short of `tol`");
}

/// After a target is absent longer than `window_size` (so its selection
/// weight decays to a subnormal fixed point), rows that fold no error must
/// leave its choice at 0.05: weight 0, null target, its first row back, and
/// subsequent unscored rows back while the window still holds fewer rows than
/// the scoring floor (PLAN 1126, PLAN 1143). Once re-warmed and scored, the
/// choice updates normally.
#[test]
fn a_row_that_folds_no_error_leaves_an_empty_selection_window_empty() {
    let mut c = cfg(2, 2, vec![0.05, 0.0]);
    c.decay = Decay::Lam(0.75);
    c.window = Some(5.0);
    c.min_weight = 0.0;
    let mut m = Lasso::new(c).unwrap();
    let mut s = 21u64;
    let row = |s: &mut u64| {
        let x = [lcg(s), lcg(s)];
        let y0 = 0.5 + x[0] - x[1] + 0.1 * lcg(s);
        let y1 = -0.2 + 0.8 * x[0] + 0.6 * x[1] + 0.05 * lcg(s);
        (x, y0, y1)
    };
    for i in 0..60 {
        let (x, y0, mut y1) = row(&mut s);
        if i == 59 {
            y1 = m.predict_with(&x, None, false).pred[2];
        }
        m.step(
            &x,
            &[Some(y0), Some(y1)],
            if i == 0 { 0.0 } else { 1.0 },
            1e-150,
        );
    }
    for _ in 0..1400 {
        let (x, y0, _) = row(&mut s);
        m.step(&x, &[Some(y0), None], 1.0, 1.0);
    }
    assert_eq!(m.lam_selected()[1], 0.05, "the fixture: the choice before");
    assert!(m.sel_err[1][1] < m.sel_err[1][0], "the fixture: the errors");
    assert!(
        m.sel_w[1] > 0.0 && m.sel_w[1] < 1e-320,
        "the fixture: {:e}",
        m.sel_w[1]
    );
    let (x, y0, y1) = row(&mut s);
    m.step(&x, &[Some(y0), Some(y1)], 1.0, 0.0);
    assert_eq!(m.lam_selected()[1], 0.05, "the target at weight 0");
    let (x, y0, _) = row(&mut s);
    m.step(&x, &[Some(y0), None], 1.0, 1.0);
    assert_eq!(
        m.lam_selected()[1],
        0.05,
        "a row of weight without the target"
    );
    let (x, y0, y1) = row(&mut s);
    m.step(&x, &[Some(y0), Some(y1)], 1.0, 1.0);
    assert_eq!(m.lam_selected()[1], 0.05, "the target's first row back");
    let mut reloaded = Lasso::restore(&m.state()).unwrap();
    let (x_null, y0_null, _) = row(&mut s);
    reloaded.step(&x_null, &[Some(y0_null), None], 1.0, 1.0);
    assert_eq!(
        reloaded.lam_selected()[1],
        0.05,
        "advancing null step after first row back"
    );
    let mut unscored_steps = 0usize;
    let mut scored_step = false;
    for step_idx in 0..12 {
        let (x, y0, _) = row(&mut s);
        let y1 = 0.8 * x[0] + 0.4 * x[1];
        let was_unscored = m.sel_w[1].is_subnormal();
        let out = m.step(&x, &[Some(y0), Some(y1)], 1.0, 1.0);
        if m.sel_w[1].is_subnormal() {
            assert_eq!(
                m.lam_selected()[1],
                0.05,
                "unscored returning step {step_idx}"
            );
            unscored_steps += 1;
        } else if was_unscored {
            assert_eq!(
                out.extra,
                Some(Extra::Lasso {
                    lam_selected: vec![m.lam_selected()[0], 0.05]
                }),
                "first scored step reports prior selection OOS"
            );
            scored_step = true;
        }
    }
    assert!(
        unscored_steps >= 2,
        "must exercise 2nd+ unscored steps back"
    );
    assert!(scored_step, "must re-warm and score target 1");
    assert_eq!(
        m.lam_selected()[1],
        0.0,
        "once re-warmed and scored, selection updates to 0.0"
    );
}

/// Every clause of PLAN 1143's subnormal-remainder guard in `window_sel_err`
/// is required.
#[test]
fn window_sel_err_subnormal_guard_clauses() {
    let mut c = cfg(1, 1, vec![0.05, 0.0]);
    c.decay = Decay::Lam(0.75);
    c.window = Some(4.0);
    c.max_rows_between_snapshots = Some(1);
    c.min_weight = 0.0;
    let build = || {
        let mut m = Lasso::new(c.clone()).unwrap();
        for i in 0..10 {
            let x = [f64::from(i % 3) + 1.0];
            let y = 2.0 * x[0];
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        m
    };
    let set_old_sel = |m: &mut Lasso, w: f64, e: [f64; 2]| {
        let win = m.win.as_mut().unwrap();
        for snap in win.snaps.edit().iter_mut() {
            snap.sel_w[0] = w;
            snap.sel_err[0] = e.to_vec();
        }
    };

    let mut m = build();
    set_old_sel(&mut m, 2e-322, [1.0, 0.2]);
    m.sel_w[0] = 1.5e-322;
    m.sel_err[0] = vec![1.0, 0.2];
    assert!(
        m.window_sel_err(0, false).is_none(),
        "strictly smaller subnormal"
    );
    assert!(
        m.window_sel_err(0, true).is_some(),
        "this_row bypasses guard"
    );

    set_old_sel(&mut m, 1e-323, [1.0, 0.2]);
    m.sel_w[0] = 1e-310;
    m.sel_err[0] = vec![1.0, 0.2];
    assert!(m.window_sel_err(0, false).is_some(), "subnormal grew");

    set_old_sel(&mut m, 1e-310, [1.0, 0.2]);
    m.sel_w[0] = 5e-311;
    m.sel_err[0] = vec![0.9, 0.2];
    assert!(
        m.window_sel_err(0, false).is_some(),
        "subnormal changed sel_err"
    );

    set_old_sel(&mut m, 2.0, [0.0, 0.0]);
    m.sel_w[0] = 1.5;
    m.sel_err[0] = vec![0.0, 0.0];
    assert!(
        m.window_sel_err(0, false).is_some(),
        "normal sel_w with equal sel_err"
    );
}
