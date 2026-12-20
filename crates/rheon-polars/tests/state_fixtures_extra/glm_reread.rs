//! Kept bank fixtures with a `glm` spec whose curvature PLAN 871 re-reads
//! (rule 5's ninety-first exception, the user's, 2026-12-20). Under the
//! log link of the Poisson, the Tweedie and the inverse Gaussian, a learned
//! row re-reads the past rows' curvature at the fit its step moves to, `G
//! ← (1 + a)^(2−p) G'`, once the target's start is over, so the one-pass
//! fit follows the decayed maximum-likelihood fit under a drifting level.
//! A kept state holds the curvature as each row put it; it loads, and goes
//! on under the re-read from its first such row after the load (tier (c)).
//!
//! What is held: the state loads and re-saves as before (tier (a)); the
//! `counts` spec's continued predictions, residuals and coefficients are
//! within the bounds below of `1 + |frozen|`, each its measured move with
//! about a tenth more (macOS arm64, 2026-12-20: 58 values of `v72/`'s
//! continuation and 59 of `v75/`'s moved, at most 0.0318 of a prediction,
//! 0.0561 of a residual and 0.0199 of a coefficient); every other field,
//! `weight_sum` and `withheld_reason` among them, and every other spec's
//! output, to the bit.

use super::*;

/// The kept bank fixtures whose `glm` spec the re-read moves.
const KEPT: &[&str] = &["bank_refit_span"];

/// Exception 91: the predictions, measured at most 0.0318.
const PRED: f64 = 0.035;

/// Exception 91: the residuals, measured at most 0.0561.
const RESID: f64 = 0.062;

/// Exception 91: the coefficients, measured at most 0.0199.
const COEF: f64 = 0.022;

pub(crate) fn kept(schema: u32, name: &str) -> bool {
    matches!(schema, 72 | 75) && KEPT.contains(&name)
}

/// The continued outputs of a [`kept`] bank's `glm` spec, held within
/// rule 5's ninety-first exception's bounds.
pub(crate) fn within(schema: u32, name: &str) -> Vec<Within> {
    if !kept(schema, name) {
        return Vec::new();
    }
    vec![
        ("counts", &["pred_"], PRED),
        ("counts", &["resid_"], RESID),
        ("counts", &["coef"], COEF),
    ]
}
