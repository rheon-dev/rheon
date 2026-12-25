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
