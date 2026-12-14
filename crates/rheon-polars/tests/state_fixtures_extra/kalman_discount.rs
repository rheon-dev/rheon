//! Kept bank fixtures of schema 73 and earlier holding `kalman` specs moved by
//! the discount-factor form (`coef_half_life`), linear process noise (`q * D`),
//! exact OU reversion variance, and clock-only ageing (`elapsed` retired;
//! review 2026-12-11, TS-01 / RUN-10; rule 5's seventy-third exception, the
//! user's grant of 2026-12-12).
//!
//! - `bank_since_2_0` holds `state` (`kalman`, `q`, `obs_var`, `square_root`
//!   on a unit row clock) beside `vol` (`garch`) and `events` (`hawkes`).
//!   Every frame continues **to the bit**; only the re-saved bytes drop
//!   `elapsed` (tier (a)).
//! - `bank_smoothed`, `bank_smoothed_embargo`, `bank_kalman_nonlinear`,
//!   `bank_kalman_extras`, and `bank_smooth_span` hold `kalman` specs on
//!   irregular clocks (`coef_half_life` or `q * D`): their `kalman` spec
//!   predictions, coefficients, standard errors, innovations, and smoothed
//!   values move under the new transition law (tier (c)), while `weight_sum`,
//!   `withheld_reason`, and every non-`kalman` spec (`hmm_emb`, `hmm_span`)
//!   continue **to the bit**.

use super::super::*;

/// Kept bank fixtures of schema 73 and earlier holding a `kalman` spec whose
/// re-saved bytes differ from schema 74's freshly-fitted bytes (either because
/// `elapsed` was retired or because pre-save rows evolved under the old
/// transition law).
pub(crate) fn kept_bytes(schema: u32, name: &str) -> bool {
    schema <= 73
        && matches!(
            name,
            "bank_since_2_0"
                | "bank_smoothed"
                | "bank_smoothed_embargo"
                | "bank_kalman_nonlinear"
                | "bank_kalman_extras"
                | "bank_smooth_span"
        )
}

/// Kept bank fixtures holding a `kalman` spec whose continued outputs move
/// under TS-01 / RUN-10 (rule 5's seventy-third exception). `bank_since_2_0` is excluded
/// because its `kalman` spec (`q`, `obs_var`, unit row clock) continues to
/// the bit.
pub(crate) fn kept_kalman(schema: u32, name: &str) -> bool {
    schema <= 73
        && matches!(
            name,
            "bank_smoothed"
                | "bank_smoothed_embargo"
                | "bank_kalman_nonlinear"
                | "bank_kalman_extras"
                | "bank_smooth_span"
        )
}

const KALMAN_FIELDS: &[&str] = &[
    "pred_",
    "resid_",
    "coef",
    "se_coef",
    "loglik_",
    "mahal_",
    "smoothed_coef",
    "smoothed_se_coef",
    "forecast_",
    "error_inflation_",
];

/// Fields of the `kalman` specs in the kept banks that move under TS-01 /
/// RUN-10, while `weight_sum`, `smoothed_for_*`, and every non-`kalman` spec
/// (`vol`, `events`, `hmm_emb`, `hmm_span`) continue to the bit.
pub(crate) const WITHIN: &[Within] = &[
    ("smoothed", KALMAN_FIELDS, f64::INFINITY),
    ("kalman_emb", KALMAN_FIELDS, f64::INFINITY),
    ("kalman_ekf_emb", KALMAN_FIELDS, f64::INFINITY),
    ("ekf_pois", KALMAN_FIELDS, f64::INFINITY),
    ("ukf_gamma", KALMAN_FIELDS, f64::INFINITY),
    ("ukf_merwe", KALMAN_FIELDS, f64::INFINITY),
    ("lin_extras", KALMAN_FIELDS, f64::INFINITY),
    ("ekf_prior", KALMAN_FIELDS, f64::INFINITY),
    ("ukf_prior", KALMAN_FIELDS, f64::INFINITY),
    ("kalman_span", KALMAN_FIELDS, f64::INFINITY),
    ("kalman_span_emb", KALMAN_FIELDS, f64::INFINITY),
];

/// Tier (a): the loaded bank re-saves its own schema-74 bytes back unchanged.
pub(crate) fn tier_a(kind: &Kind, again: &[u8], _current: &Fixture, f: &Fixture, what: &str) {
    let (resaved, _) =
        (kind.run)(again, &from_ipc(f.input)).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
}
