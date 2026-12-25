//! Kept bank fixtures with a `quantile` spec moved by PLAN 821 (rule 5's
//! ninety-third exception, granted by the user 2026-12-21): centered MAD
//! residual scale via `SignedEwQuantile(32, 6)` and vanishing *conquer*
//! bandwidth with true decayed Kish sample size.
//! Since PLAN 889 a state under the MAD also starts the store of its served
//! level from what it holds (the hundred-and-twelfth exception), and the bounds
//! are its moves where they are past the ninety-third's.
//!
//! What is held: every kept bank loads and re-saves bytes that load back the
//! same (tier (a)); `weight_sum`, `withheld_reason`, nullity, and every other
//! spec's output continue to the bit; only the `quantile` spec's predictions,
//! residuals, coefficients, and residual-fed diagnostics move, each held to
//! its measured move on macOS arm64 plus about a tenth.

use super::*;

const KEPT: &[(&str, &str)] = &[
    ("bank_diagnosed", "quantiled"),
    ("bank_robust_se_types", "robust_se_quantile"),
    ("bank_robust_se_warming", "warm_quantile"),
    ("bank_breaks_factor", "qs_clock"),
    ("bank_calibration_clock_embargo", "cov_num"),
];

pub(crate) fn kept(schema: u32, name: &str) -> bool {
    schema < 76 && KEPT.iter().any(|&(k, _)| k == name)
}

pub(crate) fn tier_a(kind: &Kind, again: &[u8], f: &Fixture, what: &str) {
    let (resaved, _) =
        (kind.run)(again, &from_ipc(f.input)).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
}

pub(crate) fn within(schema: u32, name: &str) -> Vec<Within> {
    if !kept(schema, name) {
        return Vec::new();
    }
    match (schema, name) {
        (61..=67, "bank_diagnosed") => vec![
            ("quantiled", &["pred_"], 0.0042),
            ("quantiled", &["resid_"], 0.0079),
            ("quantiled", &["coef"], 0.0028),
            ("quantiled", &["support_coef"], 1e-7),
            ("quantiled", &["calibration_coverage_"], 0.033),
            ("quantiled", &["calibration_wald_"], 0.53),
            ("quantiled", &["studentized_"], 0.077),
            ("quantiled", &["break_wald_"], 1.58),
        ],
        (72, "bank_diagnosed") => vec![
            ("quantiled", &["pred_"], 0.0041),
            ("quantiled", &["resid_"], 0.0075),
            ("quantiled", &["coef"], 0.0028),
            ("quantiled", &["support_coef"], 1e-7),
            ("quantiled", &["calibration_coverage_"], 0.018),
            ("quantiled", &["calibration_wald_"], 0.32),
            ("quantiled", &["studentized_"], 0.073),
            ("quantiled", &["cusum_sq_"], 0.21),
            ("quantiled", &["cusum_"], 1.16),
            ("quantiled", &["break_wald_"], 1.53),
        ],
        (75, "bank_diagnosed") => vec![
            ("quantiled", &["pred_"], 0.0022),
            ("quantiled", &["resid_"], 0.0048),
            ("quantiled", &["coef"], 0.00083),
            ("quantiled", &["support_coef"], 1e-7),
            ("quantiled", &["calibration_coverage_"], 0.019),
            ("quantiled", &["calibration_wald_"], 0.55),
            ("quantiled", &["studentized_"], 0.034),
            ("quantiled", &["cusum_sq_"], 0.11),
            ("quantiled", &["cusum_"], 1.91),
            ("quantiled", &["break_wald_"], 0.0085),
        ],
        (72, "bank_calibration_clock_embargo") => vec![
            ("cov_num", &["pred_"], 0.036),
            ("cov_num", &["resid_"], 0.051),
            ("cov_num", &["coef"], 0.015),
            ("cov_num", &["support_coef"], 2e-6),
            ("cov_num", &["calibration_coverage_"], 0.028),
            ("cov_num", &["calibration_wald_"], 0.71),
        ],
        (75, "bank_calibration_clock_embargo") => vec![
            ("cov_num", &["pred_"], 0.025),
            ("cov_num", &["resid_"], 0.055),
            ("cov_num", &["coef"], 0.015),
            ("cov_num", &["support_coef"], 2e-6),
            ("cov_num", &["calibration_coverage_"], 0.045),
            ("cov_num", &["calibration_wald_"], 0.90),
        ],
        (72, "bank_robust_se_types") => vec![
            ("robust_se_quantile", &["pred_"], 0.014),
            ("robust_se_quantile", &["resid_"], 0.033),
            ("robust_se_quantile", &["coef"], 0.022),
            ("robust_se_quantile", &["support_coef"], 1.5e-06),
            ("robust_se_quantile", &["se_coef_"], 0.027),
        ],
        (75, "bank_robust_se_types") => vec![
            ("robust_se_quantile", &["pred_"], 0.08),
            ("robust_se_quantile", &["resid_"], 0.16),
            ("robust_se_quantile", &["coef"], 0.06),
            ("robust_se_quantile", &["support_coef"], 6e-6),
            ("robust_se_quantile", &["se_coef_hc0"], 0.02),
            ("robust_se_quantile", &["se_coef_cluster"], 0.09),
        ],
        // 2.1.0's own file (PLAN 794): measured on macOS arm64, 2026-12-22,
        // at 7.80e-3, 1.07e-2, 7.39e-3 and 3.10e-7. Its `se_coef_*` are held
        // to this build's own continuation (`robust_cover`).
        (72, "bank_robust_se_warming") => vec![
            ("warm_quantile", &["pred_"], 0.0097),
            ("warm_quantile", &["resid_"], 0.023),
            ("warm_quantile", &["coef"], 0.0082),
            ("warm_quantile", &["support_coef"], 4.1e-07),
        ],
        (75, "bank_robust_se_warming") => vec![
            ("warm_quantile", &["pred_"], 0.012),
            ("warm_quantile", &["resid_"], 0.02),
            ("warm_quantile", &["coef"], 0.01),
            ("warm_quantile", &["support_coef"], 8e-7),
            ("warm_quantile", &["se_coef_"], 0.02),
        ],
        (75, "bank_breaks_factor") => vec![
            ("qs_clock", &["pred_"], 0.056),
            ("qs_clock", &["resid_"], 0.086),
            ("qs_clock", &["coef"], 0.085),
            ("qs_clock", &["support_coef"], 1e-5),
            ("qs_clock", &["studentized_"], 0.73),
            ("qs_clock", &["cusum_sq_"], 0.43),
            ("qs_clock", &["cusum_"], 1.18),
            ("qs_clock", &["break_wald_"], 0.5),
        ],
        _ => Vec::new(),
    }
}
