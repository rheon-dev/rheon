//! The ridge an `sgd` refit solves under (mutation testing of `refit_ridge`):
//! `REFIT_RIDGE` times each column's weighted spread -- its variance with an
//! intercept, its raw second moment without one.

use super::*;

/// Rows of `[x.., y, w, lam, lam_s]` with no decay.
fn buffer(rows: &[(&[f64], f64)]) -> Vec<f64> {
    rows.iter()
        .flat_map(|(x, w)| x.iter().copied().chain([0.0, *w, 1.0, 1.0]))
        .collect()
}

/// The definition: `Σw (x - c)² / Σw`, `c` the weighted mean with an
/// intercept and 0 without one.
fn spread(rows: &[(&[f64], f64)], i: usize, intercept: bool) -> f64 {
    let total: f64 = rows.iter().map(|(_, w)| w).sum();
    let c = if intercept {
        rows.iter().map(|(x, w)| w * x[i]).sum::<f64>() / total
    } else {
        0.0
    };
    rows.iter()
        .map(|(x, w)| w * (x[i] - c) * (x[i] - c))
        .sum::<f64>()
        / total
}

/// Columns far from 0 and unevenly weighted: centred with an intercept, not
/// without one.
#[test]
fn the_ridge_is_relative_to_the_spread_the_fit_is_solved_on() {
    let rows: [(&[f64], f64); 3] = [
        (&[3.0, -7.0], 1.0),
        (&[5.0, -9.0], 2.0),
        (&[4.0, -2.0], 5.0),
    ];
    let buf = buffer(&rows);
    let view = Rows::new(&buf, &[], 2);
    for intercept in [true, false] {
        let got = refit_ridge(&view, 2, intercept);
        for (i, g) in got.iter().enumerate() {
            let want = REFIT_RIDGE * spread(&rows, i, intercept);
            assert!(
                (g / want - 1.0).abs() < 1e-12,
                "intercept {intercept}, column {i}: {g} against {want}"
            );
        }
    }
}

/// A column with no spread -- a constant one with an intercept, a zero one
/// without -- takes the ridge itself, not a ridge of 0.
#[test]
fn a_column_without_spread_takes_the_ridge_itself() {
    let rows: [(&[f64], f64); 3] = [(&[4.0, 0.0], 1.0), (&[4.0, 0.0], 2.0), (&[4.0, 0.0], 5.0)];
    let buf = buffer(&rows);
    let view = Rows::new(&buf, &[], 2);
    assert_eq!(refit_ridge(&view, 2, true), [REFIT_RIDGE, REFIT_RIDGE]);
    let without = refit_ridge(&view, 2, false);
    assert_eq!(without[1], REFIT_RIDGE);
}
