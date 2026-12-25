//! `monitor_crit` against the table's interpolation rules: exact at a row's
//! span, a listed bandwidth and level; linear in `√(−ln α)` between levels,
//! in `γ` (or `γ/T` past 8 lags) between bandwidths, and in `1/√T` between
//! spans, which also extrapolates past the longest; below the shortest, the
//! limit's value less its grid shift.

use super::data::{ALPHAS, ROWS, Row};
use super::*;

/// The line through `(x0, y0)` and `(x1, y1)` read at `x`.
fn line(x0: f64, y0: f64, x1: f64, y1: f64, x: f64) -> f64 {
    let w = (x - x0) / (x1 - x0);
    y0 * (1.0 - w) + y1 * w
}

fn row(t: u32) -> &'static Row {
    ROWS.iter().find(|r| r.t == t).expect("a row of the table")
}

/// The row's quantile at its `k`-th bandwidth and its `j`-th level.
fn cell(r: &Row, gamma: u32, j: usize) -> f64 {
    let k = r.gammas.iter().position(|&g| g == gamma).expect("listed");
    r.crit[k][j]
}

fn close(got: f64, want: f64) {
    assert!((got - want).abs() <= 1e-10 * want.abs(), "{got} vs {want}");
}

#[test]
fn a_row_of_the_table_is_read_exactly_at_its_own_points() {
    for t in [8u32, 40, 96] {
        let r = row(t);
        for &gamma in r.gammas {
            for (j, &alpha) in ALPHAS.iter().enumerate() {
                close(
                    monitor_crit(t as usize, gamma as usize, alpha),
                    cell(r, gamma, j),
                );
            }
        }
    }
}

#[test]
fn a_level_between_two_is_linear_in_the_root_of_its_log() {
    let r = row(40);
    let s = |a: f64| (-a.ln()).sqrt();
    for (j, alpha) in [
        (2usize, 0.03),
        (0, 0.15),
        (9, 0.0002),
        (10, 0.00001),
        (0, 0.5),
    ] {
        // Past either end of the listed levels the outer segment is
        // extended.
        let (lo, hi) = (j.min(ALPHAS.len() - 2), j.min(ALPHAS.len() - 2) + 1);
        let want = line(
            s(ALPHAS[lo]),
            cell(r, 3, lo),
            s(ALPHAS[hi]),
            cell(r, 3, hi),
            s(alpha),
        );
        close(monitor_crit(40, 3, alpha), want);
    }
}

/// Up to 8 lags a bandwidth is read at the same `γ`; above, at the same
/// share of the span.
#[test]
fn a_bandwidth_above_eight_is_read_at_its_share_of_the_span() {
    let j = 2;
    let (lo, hi) = (row(96), row(128));
    for gamma in [9u32, 20, 50] {
        let t = 100usize;
        let x = |t: f64| 1.0 / t.sqrt();
        let at = |r: &Row| {
            let g = f64::from(gamma) * f64::from(r.t) / t as f64;
            let gs: Vec<f64> = r.gammas.iter().map(|&v| f64::from(v)).collect();
            let k = gs.iter().position(|&v| v > g).unwrap().max(1);
            line(gs[k - 1], r.crit[k - 1][j], gs[k], r.crit[k][j], g)
        };
        let want = line(x(96.0), at(lo), x(128.0), at(hi), x(t as f64));
        close(monitor_crit(t, gamma as usize, ALPHAS[j]), want);
    }
    // At 8 lags and below, the same `γ` on both rows.
    let x = |t: f64| 1.0 / t.sqrt();
    for gamma in [1u32, 5, 8] {
        let want = line(
            x(96.0),
            cell(lo, gamma, j),
            x(128.0),
            cell(hi, gamma, j),
            x(100.0),
        );
        close(monitor_crit(100, gamma as usize, ALPHAS[j]), want);
    }
}

#[test]
fn a_span_past_the_longest_row_is_extrapolated_from_the_last_two() {
    let j = 2;
    let (lo, hi) = (&ROWS[ROWS.len() - 2], &ROWS[ROWS.len() - 1]);
    let x = |t: f64| 1.0 / t.sqrt();
    for t in [4000usize, 1_000_000] {
        let want = line(
            x(f64::from(lo.t)),
            cell(lo, 4, j),
            x(f64::from(hi.t)),
            cell(hi, 4, j),
            x(t as f64),
        );
        close(monitor_crit(t, 4, ALPHAS[j]), want);
    }
}

/// Below the table's shortest span the limit's quantile less the grid shift,
/// and a level outside `(0, 1)` has none.
#[test]
fn a_span_below_the_table_reads_the_limit_less_its_shift() {
    assert_eq!(ROWS[0].t, 3);
    for t in [1usize, 2] {
        let want = crate::corrchange::kolmogorov_quantile(0.05)
            - crate::corrchange::GRID_SHIFT / (t as f64).sqrt();
        assert_eq!(monitor_crit(t, 1, 0.05).to_bits(), want.to_bits());
    }
    for alpha in [0.0, 1.0, -0.5, f64::NAN] {
        assert!(monitor_crit(40, 3, alpha).is_nan(), "{alpha}");
    }
}
