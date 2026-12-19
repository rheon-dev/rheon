//! Kept `v72/` and `v73/` `corrchange_sequential` and
//! `corrchange_sequential_clock` states under exact `sup_inflation` and
//! debiased pooled sequential variance (`Monitoring::lrv0`, review 2026-12-11,
//! TIME-02 / REG-04 and RUN-04; rule 5's 75th exception).
//!
//! Before this change, `boundary::sup_inflation` integrated over a 400-point
//! midpoint grid with a 25-point linear table and a silent `hi < 1e3` bracket
//! cap, and sequential `corrchange` normalised only by the history's biased
//! Bartlett standard deviation at the history's degrees of freedom. Now
//! `sup_inflation` inverts the exact Student-`t` alternating series via a
//! 5-panel Chebyshev curve without a silent bracket cap, and sequential
//! `corrchange` pools the finite-sample debiased lag-0 variance of history and
//! monitoring rows (scaling by the history's debiased Bartlett autocorrelation
//! ratio `ac_h`) with pooled Satterthwaite degrees of freedom `nu_pool(k)`.
//!
//! Kept `v72/` and `v73/` states were saved without `lrv0` (schema 74,
//! optional trailing `#[serde(default, skip_serializing_if = "Vec::is_empty")]`).
//! Each loads cleanly, falls back to `ac_h = 1` with debiased history variance
//! for any in-progress monitoring period, re-saves bytes that load back the
//! same (tier (a)), continues with `weight_sum` and `crit` bit-identical to
//! its frozen continuation on the writer's platform (within the fixtures'
//! tolerance on another), and moves its reported sequential statistics by a
//! bounded amount. `v72/corrchange_sequential_clock_monitoring` is 2.1.0's
//! own file of that case, saved mid-monitoring, kept since task 793 under
//! the same rule and the `_clock` bound (it moves 6.58e-2 at most).

use super::*;
use crate::cases::Run;

pub(super) fn kept(schema: u32, name: &str) -> bool {
    matches!(schema, 72 | 73)
        && matches!(
            name,
            "corrchange_sequential"
                | "corrchange_sequential_clock"
                | "corrchange_sequential_clock_monitoring"
        )
}

pub(super) fn check(
    case: &Case,
    m: &mut Box<dyn Run>,
    f: &Fixture,
    current: &Fixture,
    same_writer: bool,
    what: &str,
) {
    let saved = named(&m.state());
    let again = load(case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
    assert!(saved != current.bytes(), "{what}: now converts exactly");

    // To the bit only on the platform that wrote both fixtures: the
    // continuation's last bits are its math library's.
    let tol = if same_writer && f.writer == writer() {
        0.0
    } else {
        TOL
    };
    let mut moved = 0.0f64;
    for (i, ((row, frozen), now)) in f
        .rows()
        .iter()
        .zip(f.outs())
        .zip(current.outs())
        .enumerate()
    {
        let got = m.step(row);
        assert!(
            agree(got.n_eff, frozen.n_eff, tol) && agree(got.n_eff, now.n_eff, tol),
            "{what}, row {i} after the save: weight_sum {} against frozen {} / current {}",
            got.n_eff,
            frozen.n_eff,
            now.n_eff,
        );
        assert_eq!(
            got.pred.len(),
            frozen.pred.len(),
            "{what}, row {i}: pred len"
        );
        // Critical value (slot 1) is unchanged by the variance pooling and
        // exact inflation fixes.
        assert!(
            agree(got.pred[1], frozen.pred[1], tol),
            "{what}, row {i}: crit {} against frozen {}",
            got.pred[1],
            frozen.pred[1],
        );
        for (j, (&g, &w)) in got.pred.iter().zip(&frozen.pred).enumerate() {
            assert_eq!(
                g.is_nan(),
                w.is_nan(),
                "{what}, row {i}, slot {j}: {g} against frozen {w}"
            );
            if w.is_finite() {
                assert!(g.is_finite(), "{what}, row {i}, slot {j}: non-finite {g}");
                moved = moved.max((g - w).abs() / (1.0 + w.abs()));
            }
        }
    }
    if std::env::var_os("RHEON_PRINT_MOVES").is_some() {
        eprintln!("{what}: sequential level moved from frozen by at most {moved:.6e}");
    }
    let bound = if f.name == "corrchange_sequential" {
        0.13
    } else {
        0.09
    };
    assert!(
        moved <= bound,
        "{what}: sequential level moved by {moved:.6e} past bound {bound}"
    );
}
