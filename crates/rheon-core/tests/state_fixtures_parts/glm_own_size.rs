//! Kept `v72/` and `v75/` `glm` states under the weights' own size (PLAN
//! 782, rule 5's eighty-first exception, the user's, 2026-12-18; `v73/`
//! and `v74/` went with task 791, and `v75/` is the set 763 kept).
//!
//! `glm` reads its rows at their weights over their own size `u = Q/d`
//! (`Q = Σ λ^(2 age) w²`, `d = Σ λ^(2 age) w`), and its ridge is `R`
//! pseudo-rows of the rows' decayed mean weight `m = Σ λ^a w / Σ λ^a`, `R
//! m` (PLAN 788 moved the ridge from `R u` to `R m`, before either
//! shipped). A state saved before keeps no `Q` and no `m`: it loads,
//! starts `Q` from `d` on its first row of a weight neither 0 nor 1 (`u`
//! reads 1 for its history, as every such state was written) and `m` at 1
//! for its history, and goes on under the new definition from its fit and
//! sums as saved (tier (c)). Every kept case's stream weighs rows 0.5, 1 and 2.5 (and 0), so
//! each continuation moves from its first such row after the load. What
//! is held: the state re-saves bytes that load back the same (tier (a));
//! `n_eff` continues to the bit; every prediction within 0.03 of `1 +
//! |frozen|` of the frozen continuation's (measured at most 0.0257, on
//! `v72/glm_refit`, a half-life of 10 rows; 0.099 when the ridge was `R
//! u`); and at most one prediction of a case changes between withheld and
//! served (none under `R m`), besides those the seventy-second
//! exception withholds in a kept mid-buffer state of 72
//! ([`glm_first_rows`]).
//!
//! Since PLAN 871 (rule 5's ninety-first exception, the user's,
//! 2026-12-20) a learned row under the log link of the Poisson, the Tweedie
//! and the inverse Gaussian re-reads the past rows' curvature at the fit
//! its step moves to, `G ← (1 + a)^(2−p) G'`, once the target's start is
//! over: a change of definition (tier (c)) that a kept state takes from
//! its first such row after the load.
//!
//! Since PLAN 873 (rule 5's ninety-second exception, the user's,
//! 2026-12-21) `rescale` (and `cadence_solve`) scales `(P' − P) β` by the
//! target's decayed rows share `Λ` (`rows_share`, defaulting to 1 on kept
//! states saved before schema 76, decaying by `λ` alongside `G` after load,
//! and resetting to 1 on commit/install/restart): a change of definition
//! (tier (c)). Ten kept cases move past [`BOUND`] and are held to their
//! own measured moves with about a tenth more ([`moved_after_own_size`]):
//! `v72/glm_gamma_draws` 0.0566, `v72/glm_refit` 0.0690,
//! `v72/glm_refit_clock` 0.0398, `v75/glm_cadence_first_period` 0.0647,
//! `v75/glm_gamma_draws` 0.0566, `v75/glm_kish` 0.0333,
//! `v75/glm_null_target` 0.0306, `v75/glm_raw_ridge` 0.0320,
//! `v75/glm_refit` 0.0366, and `v75/glm_refit_clock` 0.0398 of
//! `1 + |frozen|` (macOS arm64). `n_eff` still continues to the bit and no
//! prediction flips between withheld and served; every other case keeps
//! [`BOUND`].

use super::*;
use crate::cases::Run;

/// The largest move of a prediction from its frozen continuation, against
/// `1 + |frozen|`.
const BOUND: f64 = 0.03;

/// The kept cases moved past [`BOUND`] by exceptions 91 (`PLAN 871`) and
/// 92 (`PLAN 873`), each held to its measured move with about a tenth more.
fn moved_after_own_size(schema: u32, name: &str) -> Option<f64> {
    match (schema, name) {
        // Exception 92: measured 0.0566.
        (72 | 75, "glm_gamma_draws") => Some(0.063),
        // Exception 92: measured 0.0690.
        (72, "glm_refit") => Some(0.076),
        // Exception 92: measured 0.0398.
        (72 | 75, "glm_refit_clock") => Some(0.044),
        // Exceptions 91 & 92: measured 0.0647 (was 0.0360 under 91).
        (75, "glm_cadence_first_period") => Some(0.072),
        // Exception 92: measured 0.0333.
        (75, "glm_kish") => Some(0.037),
        // Exception 92: measured 0.0306.
        (75, "glm_null_target") => Some(0.034),
        // Exceptions 91 & 92: measured 0.0320 (was 0.0331 under 91).
        (75, "glm_raw_ridge") => Some(0.037),
        // Exception 92: measured 0.0366.
        (75, "glm_refit") => Some(0.041),
        _ => None,
    }
}

pub(super) fn kept(schema: u32, name: &str) -> bool {
    matches!(schema, 72 | 75) && name.starts_with("glm")
}

pub(super) fn check(case: &Case, m: &mut Box<dyn Run>, f: &Fixture, schema: u32, what: &str) {
    let cut = glm_first_rows::kept(schema, f.name);
    let bound = moved_after_own_size(schema, f.name).unwrap_or(BOUND);
    let saved = named(&m.state());
    let again = load(case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
    let (mut moved, mut flips, mut largest) = (0, 0, 0.0f64);
    for (i, (row, frozen)) in f.rows().iter().zip(f.outs()).enumerate() {
        let got = m.step(row);
        assert_eq!(
            got.n_eff.to_bits(),
            frozen.n_eff.to_bits(),
            "{what}, row {i}: n_eff {} against {}",
            got.n_eff,
            frozen.n_eff
        );
        assert_eq!(got.pred.len(), frozen.pred.len(), "{what}, row {i}");
        for (g, w) in got.pred.iter().zip(&frozen.pred) {
            if g.is_nan() && w.is_finite() && cut {
                // The seventy-second exception's withheld row.
                continue;
            }
            if g.is_nan() != w.is_nan() {
                flips += 1;
                continue;
            }
            if g.is_nan() || g.to_bits() == w.to_bits() {
                continue;
            }
            moved += 1;
            let gap = (g - w).abs() / (1.0 + w.abs());
            assert!(
                gap <= bound,
                "{what}, row {i}: {g:e} against the frozen {w:e}, {gap:e} of 1 + |frozen|"
            );
            largest = largest.max(gap);
        }
    }
    assert!(
        flips <= 1,
        "{what}: {flips} predictions withheld or served anew"
    );
    if std::env::var_os("RHEON_PRINT_MOVES").is_some() {
        eprintln!(
            "{what}: {moved} predictions moved, at most {largest:e}; {flips} withheld or served anew"
        );
    }
}
