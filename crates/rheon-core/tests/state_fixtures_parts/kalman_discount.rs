//! Kept `kalman` states of schema 73 and earlier under the discount-factor
//! form (`coef_half_life`), linear process noise (`q * D`), exact OU reversion
//! variance, and clock-only ageing (`elapsed` retired; review 2026-12-11,
//! TS-01 / RUN-10; rule 5's seventy-third exception, the user's grant of
//! 2026-12-12).
//!
//! `KalmanV4` keeps a `#[serde(default)] elapsed: Vec<f64>` loader field so
//! every schema 61..73 `kalman` state loads cleanly, drops `elapsed` on save,
//! and re-saves its own schema-74 bytes back unchanged (tier (a)). A kept
//! state's continuation runs under the new transition law: `weight_sum` stays
//! to the bit, every prediction and extra value keeps its finiteness and
//! NaN-ness (except where `GAP2-05 (c)` or `RUN-10` ages an open slot), and
//! we track the largest relative movement `|g - w| / (1 + |w|)` (tier (c)).

use super::*;

const CASES: &[&str] = &[
    "kalman",
    "kalman_gap",
    "kalman_noise_units",
    "kalman_output_only",
    "kalman_horizons",
    "kalman_tied",
    "kalman_calibrated",
    "kalman_square_root",
    "kalman_smooth",
    "kalman_smooth_shared",
    "kalman_smooth_early",
    "kalman_smooth_break",
    "kalman_ekf_poisson",
    "kalman_ukf_gamma_inverse",
    "kalman_ukf_gaussian_logit",
    "kalman_ukf_merwe_binomial",
    "kalman_prior_loglik_mahal",
    "kalman_ekf_prior",
    "kalman_smooth_span",
];

/// Whether `name` of `schema` is a kept `kalman` state moved by TS-01 / RUN-10.
pub(super) fn kept(schema: u32, name: &str) -> bool {
    schema <= 73 && CASES.contains(&name)
}

/// Tier (a): the loaded state re-saves its own schema-74 bytes back unchanged.
pub(super) fn tier_a(case: &Case, saved: &[u8], _current: &[u8], what: &str) {
    let again = load(case, saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
}

/// One continued row of a [`kept`] `kalman` case: `weight_sum` agrees to `tol`
/// (to the bit on the writer platform), every prediction keeps its NaN-ness
/// and finiteness, and we track the largest relative movement
/// `|g - w| / (1 + |w|)`.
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
