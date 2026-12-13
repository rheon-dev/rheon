//! Mid-buffer `glm` states under F13 (`GATE-01`; review 2026-12-11, FABLE-A
//! F13; rule 5's seventy-second exception): while a refit is pending on a log or logit
//! link beside an intercept, the waiting recursion now starts from `g(ȳ)`
//! once the level's standard error meets `max_se`, and a row immediately
//! following a learned step cut by `WAITING_CAP` is withheld as
//! `not_identified` (`GlmRefit::cut_step`, schema 74, `#[serde(default)]`).
//!
//! Kept `v72/` and `v73/` mid-buffer `glm` fixtures (`glm_refit`,
//! `glm_adaptive`, `glm_refit_clock`) were saved from the pre-F13 start (no
//! waiting level, every coefficient 0), so their saved states differ from the
//! current fixtures' states. Each loads with `cut_step = false` and no waiting
//! level, saves bytes that load back the same (tier (a)), and continues to
//! the bit in every coefficient, weight, and prediction except on rows
//! immediately after a `WAITING_CAP`-cut step before the refit commits, which
//! now report `NaN` (`not_identified`) instead of serving the unconverged
//! prediction. Post-commit and no-refit `glm` fixtures are untouched and
//! continue to the bit.

use super::*;

/// The kept mid-buffer `glm` cases of schema 72 and 73.
const MID_BUFFER_GLM: &[&str] = &["glm_refit", "glm_adaptive", "glm_refit_clock"];

/// Whether `name` of schema `schema` is a kept mid-buffer `glm` case.
pub(super) fn kept(schema: u32, name: &str) -> bool {
    matches!(schema, 72 | 73) && MID_BUFFER_GLM.contains(&name)
}

/// Tier (a) of a [`kept`] mid-buffer `glm` state: it is not the current
/// fixture's bytes (which started from the waiting level), and its re-saved
/// bytes load back to the same bytes.
pub(super) fn tier_a(case: &Case, saved: &[u8], current: &[u8], what: &str) {
    let again = load(case, saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
    assert!(saved != current, "{what}: now converts exactly");
}

/// On a kept mid-buffer `glm` case, map predictions withheld by `cut_step`
/// (`got.pred[j].is_nan()` where `want.pred[j].is_finite()`) so every other
/// prediction, `n_eff`, and extra is still held to the bit. Returns how many
/// prediction slots were withheld by `cut_step` on this row.
pub(super) fn cut_withheld(schema: u32, name: &str, got: &Out, want: &Out) -> (Out, usize) {
    if !kept(schema, name) {
        return (want.clone(), 0);
    }
    let mut out = want.clone();
    let mut withheld = 0;
    for (w, g) in out.pred.iter_mut().zip(&got.pred) {
        if g.is_nan() && w.is_finite() {
            *w = f64::NAN;
            withheld += 1;
        }
    }
    (out, withheld)
}
