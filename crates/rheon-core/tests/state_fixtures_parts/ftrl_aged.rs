//! Kept `ftrl` states of schema 73 and earlier under the aged proximal prior,
//! squared-gradient decay `lam²` and unpenalized intercept (review 2026-12-11,
//! GLM-01; rule 5's seventieth exception, the user's grant of 2026-12-12).
//!
//! No state layout changed. Under a half-life, round 0's `beta / alpha` now
//! starts in `prox` and ages with every other round's proximal weight instead
//! of sitting un-aged in the denominator, `n` ages by `owed²` so `sqrt(n)`
//! ages at the same rate `owed` as `zz` and `prox`, and the intercept is
//! outside `l1` and `l2` at every half-life. A kept state saved before this
//! change holds `prox` without round 0's aged share (taken as 0 on load,
//! which is exact once a state is a few half-lives old) and sums built under
//! the old rule, so it loads, re-saves its own bytes back unchanged (not the
//! current fixture's bytes, tier (a)), continues with `weight_sum` to the bit,
//! and moves in its predictions under the new definition (tier (c)).

use super::*;

const CASES: &[&str] = &["ftrl", "ftrl_standardized", "ftrl_standardized_warming"];

/// Whether `name` of `schema` is a kept `ftrl` state moved by GLM-01.
pub(super) fn kept(schema: u32, name: &str) -> bool {
    schema <= 73 && CASES.contains(&name)
}

/// Tier (a): the loaded state re-saves its own bytes back unchanged and is
/// not the current fixture's state (which was fitted from row 0 under the
/// aged prior and unpenalized intercept).
pub(super) fn tier_a(case: &Case, saved: &[u8], current: &[u8], what: &str) {
    let again = load(case, saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
    assert!(saved != current, "{what}: now converts exactly");
}

/// One continued row of a [`kept`] `ftrl` case: `weight_sum` agrees to `tol`
/// (to the bit on the writer platform), every prediction keeps its NaN-ness
/// and finiteness (and stays in `[0, 1]` for logistic cases), and we track
/// the largest relative movement `|g - w| / (1 + |w|)`.
pub(super) fn check_row(got: &Out, want: &Out, tol: f64, worst: &mut f64, what: &str) {
    assert!(agree(got.n_eff, want.n_eff, tol), "{what}: weight_sum");
    assert_eq!(got.pred.len(), want.pred.len(), "{what}: pred len");
    for (j, (&g, &w)) in got.pred.iter().zip(&want.pred).enumerate() {
        assert_eq!(g.is_nan(), w.is_nan(), "{what}: slot {j}: {g} vs {w}");
        if w.is_finite() {
            assert!(g.is_finite(), "{what}: slot {j} non-finite {g}");
            let rel = (g - w).abs() / (1.0 + w.abs());
            *worst = worst.max(rel);
        }
    }
}
