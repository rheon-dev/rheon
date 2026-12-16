//! PLAN 683: the adaptive refit's check reads the rows' own information,
//! not the ridge's. Under a ridge every leverage is small because the
//! penalty holds the fit, and this ridge is a share of the rows' weight, so
//! it holds the fit as much at every later row: a check that counted it
//! handed over at a quarter of the rows a ridge of 0 waits for, and the one
//! pass from there stood 0.054 sampling errors from the batch fit (mean of
//! six seeds at `τ = 0.9`, ridge 1) against 0.018 handing over where the
//! rows alone decide.

use super::tests::stream_of;
use super::*;

/// The rows `(x, y)` in a refit's scratch at `ridge`, its penalty set.
fn fit_of(rows: &[(Vec<f64>, f64)], ridge: f64, tau: f64) -> (Fit, Vec<f64>) {
    let mut fit = Fit {
        ridge,
        icpt: true,
        ..Fit::default()
    };
    for (x, y) in rows {
        fit.z.push(1.0);
        fit.z.extend_from_slice(x);
        fit.y.push(*y);
        fit.v.push(1.0);
    }
    let p = rows[0].0.len() + 1;
    let beta = fit.refit(p, tau, None).unwrap().beta;
    (fit, beta)
}

fn same(a: &crate::refit_rule::Leverage, b: &crate::refit_rule::Leverage) {
    for (x, y) in [(a.h_max, b.h_max), (a.edf, b.edf), (a.n_kish, b.n_kish)] {
        assert!((x - y).abs() <= 1e-12 * y.abs(), "{x} vs {y}");
    }
    assert_eq!(a.hi_count, b.hi_count);
}

/// **A ridge does not shrink the check's leverages.** The same 200 rows at
/// the same fit, read under a ridge of 1 and of 0: every leverage, the
/// `edf` (3, the coefficients, not the penalized fit's 1.4) and the Kish
/// count are the same, since the rows determine the fit only as far as
/// they would alone.
#[test]
fn a_ridge_does_not_shrink_the_checks_leverages() {
    let rows = stream_of(2, 200, 683);
    let (ridged, beta) = fit_of(&rows, 1.0, 0.9);
    assert!(ridged.pen[1] > 0.0 && ridged.pen[2] > 0.0);
    let (bare, _) = fit_of(&rows, 0.0, 0.9);
    let a = leverage_check(&ridged, &beta, 3, 0.9).unwrap();
    let b = leverage_check(&bare, &beta, 3, 0.9).unwrap();
    same(&a, &b);
    assert!((a.edf - 3.0).abs() <= 1e-9, "{}", a.edf);
}

/// **A slope no row moves keeps its penalty.** A feature 0 on every row
/// beside one that varies, under a ridge of 1: the penalty alone holds the
/// idle slope, at 0, whatever rows come, so the check reads it as the rows
/// would leave it, and its leverages are those of the varying feature
/// alone with no ridge.
#[test]
fn a_slope_no_row_moves_keeps_its_penalty() {
    let one = stream_of(1, 200, 684);
    let two: Vec<(Vec<f64>, f64)> = one.iter().map(|(x, y)| (vec![x[0], 0.0], *y)).collect();
    let (ridged, beta) = fit_of(&two, 1.0, 0.9);
    let (bare, _) = fit_of(&one, 0.0, 0.9);
    let a = leverage_check(&ridged, &beta, 3, 0.9).unwrap();
    let b = leverage_check(&bare, &beta[..2], 2, 0.9).unwrap();
    same(&a, &b);
}

/// **Where the rows cannot determine the fit, the ridge does, for good.**
/// Two features exactly collinear: the rows alone have no factor, and the
/// penalty holds the direction they share at every later row as at this
/// one, so the check reads the penalized system (`edf` under 3) rather than
/// waiting for rows that cannot come. With no ridge there is no check.
#[test]
fn collinear_features_are_checked_under_their_ridge() {
    let rows: Vec<(Vec<f64>, f64)> = stream_of(1, 200, 685)
        .into_iter()
        .map(|(x, y)| (vec![x[0], 2.0 * x[0] + 1.0], y))
        .collect();
    let (ridged, beta) = fit_of(&rows, 1.0, 0.9);
    let a = leverage_check(&ridged, &beta, 3, 0.9).unwrap();
    assert!(a.edf > 1.0 && a.edf < 2.5, "{}", a.edf);
    let mut bare = Fit {
        pen: vec![0.0; 3],
        ..ridged
    };
    bare.ridge = 0.0;
    assert!(leverage_check(&bare, &beta, 3, 0.9).is_none());
}
