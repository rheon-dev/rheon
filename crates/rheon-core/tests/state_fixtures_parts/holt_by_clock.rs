//! Kept `holt` states whose trend goes on weighed by the clock its slopes were
//! measured over, and not by its rows' weights, since PLAN 908 (rule 5's
//! hundred-and-seventh exception, the user's, 2026-12-24).
//!
//! What is held: the state loads and serves the frozen first forecast to the
//! bit; it re-saves bytes that load back the same and go on to the bit; no
//! forecast is null that the frozen continuation served; `weight_sum` is the
//! frozen one's; and the forecasts after the first move by at most the case's
//! own bound in [`CASES`], which is the largest move measured on macOS arm64
//! (2026-12-24), rounded up. `holt_inf`, whose trend never forgets, does not
//! move.

use super::*;
use crate::cases::Run;

const CASES: &[(&str, f64)] = &[
    ("holt", 6.5e-3),
    ("holt_inf", 0.0),
    ("holt_trending", 3e-2),
    ("holt_known_horizons", 5.5e-2),
    ("holt_season_add", 8e-3),
    ("holt_season_mul_damped", 4.5e-3),
    ("holt_heuristic", 7.5e-3),
    ("holt_heuristic_holding", 4e-3),
];

pub(super) fn kept(schema: u32, name: &str) -> bool {
    schema <= 75 && CASES.iter().any(|&(n, _)| n == name)
}

pub(super) fn check(case: &Case, m: &mut Box<dyn Run>, f: &Fixture, what: &str) {
    let bound = CASES.iter().find(|&&(n, _)| n == f.name).unwrap().1;
    let saved = named(&m.state());
    let mut again = load(case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
    let tol = if f.writer == writer() { 0.0 } else { TOL };
    let mut moved = 0.0f64;
    for (i, (row, want)) in f.rows().iter().zip(f.outs()).enumerate() {
        let got = m.step(row);
        let what = format!("{what}, row {i} after the save");
        same_out(&format!("{what}, saved again"), &again.step(row), &got, 0.0);
        let slots = want.pred.len();
        same_out_by(&what, &got, &want, |n| {
            if i == 0 || n == slots {
                tol
            } else {
                bound.max(tol)
            }
        });
        for (g, w) in got.pred.iter().zip(&want.pred) {
            if g.is_finite() && w.is_finite() {
                moved = moved.max((g - w).abs());
            }
        }
    }
    eprintln!("{what}: moved from its frozen continuation by at most {moved:e}");
    assert!(
        moved > 0.0 || bound == 0.0,
        "{what}: now goes on to the bit"
    );
}
