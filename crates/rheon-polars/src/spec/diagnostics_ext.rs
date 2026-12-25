//! Validation for residual diagnostics (calibration, breaks, robust standard
//! errors, specification tests, ARCH LM, White, Spiegelhalter, tails, and
//! influence). Extracted from `spec.rs` to keep every source file under the
//! repository size cap.

use super::{ModelKind, Spec};

impl Spec {
    /// ARCH LM, White's or Spiegelhalter's test under a horizon on the
    /// clock, which a new bank refuses and a loaded state is told of: the
    /// field is null on every row ([`Spec::independence_withheld`]).
    pub(crate) fn check_independence_on_clock(&self, no: &mut rheon_core::Refusals) {
        let Some(h) = self
            .clock_horizon()
            .filter(|_| !self.model.predicts_no_target())
        else {
            return;
        };
        let name = &self.name;
        for (on, key, field) in [
            (self.emit_arch_lm, "emit_arch_lm", "arch_lm"),
            (self.emit_white, "emit_white", "white"),
            (
                self.emit_spiegelhalter,
                "emit_spiegelhalter",
                "spiegelhalter",
            ),
        ] {
            if on {
                no.refuse(format!(
                    "spec {name:?}: {key} reads its residuals as independent in the order \
                     scored, but under a horizon of {h} on the clock a look-ahead target's \
                     residuals share the shocks of the rows inside it, so the test would reject \
                     a fit that is exact on most streams, and {field} is null on every row. \
                     Leave out {key}, or give horizon_span=0 where the target does not look \
                     ahead."
                ));
            }
        }
    }

    /// Validate diagnostic flags, lag orders, model compatibility, and state
    /// byte caps for this spec.
    pub(super) fn validate_diagnostics(
        &self,
        name: &str,
        predicts: bool,
        needs: &dyn Fn(&str, &str) -> String,
        no: &mut rheon_core::Refusals,
    ) {
        for (on, key) in [
            (self.emit_influence, "emit_influence"),
            (self.emit_cooks_distance, "emit_cooks_distance"),
            (self.emit_dfbetas, "emit_dfbetas"),
        ] {
            if on && predicts && !self.has_linear_leverage() {
                no.refuse(format!(
                    "spec {name:?}: {key} needs a model that reads one row's leverage, as \
                     ewridge, rls and kalman do, but {} does not: {}. Leave out {key}, or \
                     use one of those models.",
                    self.model.kind_name(),
                    self.no_leverage()
                ));
            }
        }
        if predicts
            && (self.emit_cooks_distance || self.emit_dfbetas)
            && matches!(self.model, ModelKind::EwRidge { evidence: true, .. })
        {
            let key = if self.emit_cooks_distance {
                "emit_cooks_distance"
            } else {
                "emit_dfbetas"
            };
            no.refuse(format!(
                "spec {name:?}: {key} reads a row's leverage against the ridge system its \
                 fit was solved from, but under evidence=True the fit is the posterior \
                 mean of the marginal-likelihood fit, whose system the model does not keep \
                 as a factor, so the distance would read nothing. Leave out {key} beside \
                 evidence, or fix the ridge and leave evidence out."
            ));
        }
        if self.emit_spiegelhalter && predicts && !self.is_logistic() {
            no.refuse(format!(
                "spec {name:?}: emit_spiegelhalter tests binary probability calibration against \
                 a 0/1 target, as ftrl, sgd(loss=\"logistic\") and glm(family=\"binomial\") \
                 produce, but {} does not. Leave out emit_spiegelhalter, or use one of those \
                 models.",
                self.model.kind_name()
            ));
        }
        self.check_robust_se(no, predicts);
        self.check_max_state_bytes(no);
        self.check_group_parts(no);
        self.check_held_rows_part(no);
        self.check_count_caps(no);
        self.check_calibration_clock_hac(no);
        if predicts {
            self.check_residual_assumptions(no);
        }
        if self.ljung_box_lags.is_some() && !self.emit_specification {
            no.refuse(needs("ljung_box_lags", "emit_specification"));
        }
        if let Some(l) = self.ljung_box_lags {
            let skip = self.ljung_box_skip();
            let most = rheon_core::lag_most(self.state_cap_given()).saturating_sub(skip);
            if l == 0 {
                no.refuse(format!(
                    "spec {name:?}: ljung_box_lags must be at least 1, but it is 0. Set \
                     ljung_box_lags to 1 or more, such as the default 10, or leave it out."
                ));
            } else if l > most {
                no.refuse(if skip == 0 {
                    format!(
                        "spec {name:?}: ljung_box_lags must be at most {most}, but it is {l}: \
                         memory for every lag is set aside before the first row. Lower \
                         ljung_box_lags to {most} or below{}.",
                        rheon_core::lift_clause(self.state_cap_given(), "16 bytes a lag")
                    )
                } else {
                    format!(
                        "spec {name:?}: ljung_box_lags must be at most {most}, since \
                         horizon_rows={} skips the first {skip} lags and memory for every lag \
                         is set aside before the first row, but it is {l}. Lower \
                         ljung_box_lags to {most} or below, or lower horizon_rows{}.",
                        self.horizon(),
                        rheon_core::lift_clause(self.state_cap_given(), "16 bytes a lag")
                    )
                });
            }
        }
        if self.arch_lm_lags.is_some() && !self.emit_arch_lm {
            no.refuse(needs("arch_lm_lags", "emit_arch_lm"));
        }
        if let Some(0) = self.arch_lm_lags {
            no.refuse(format!(
                "spec {name:?}: arch_lm_lags must be at least 1, but it is 0. Set \
                 arch_lm_lags to 1 or more, such as the default {}, or leave it out.",
                rheon_core::DEFAULT_ARCH_LM_LAGS
            ));
        }
        let n_slots_all = || {
            let n_models = self.decays().map_or(1, |d| d.len());
            n_models
                .saturating_mul(self.m())
                .saturating_mul(crate::stream::combos(self).len())
        };
        // The group's cap, as every part of its state reads it (review
        // 584, P3-9: a fixed 256 KiB no key moved).
        let cap = usize::try_from(self.state_cap()).unwrap_or(usize::MAX);
        if self.emit_arch_lm && predicts {
            let lags = self.arch_lm_lags_or_default();
            if lags >= 1 {
                let bytes = n_slots_all().saturating_mul(rheon_core::ArchLm::state_bytes(lags));
                if bytes > cap {
                    no.refuse(format!(
                        "spec {name:?}: emit_arch_lm at arch_lm_lags={lags} would hold {bytes} \
                         bytes in each group across {} slots, past max_state_bytes of {cap}. \
                         Lower arch_lm_lags, reduce the grid size, or raise \
                         max_state_bytes.",
                        n_slots_all(),
                    ));
                }
            }
        }
        if self.white_interaction_terms.is_some() && !self.emit_white {
            no.refuse(needs("white_interaction_terms", "emit_white"));
        }
        if self.emit_white && predicts && self.variance_follows_mean().is_none() {
            let k = self.k();
            if k == 0 {
                no.refuse(format!(
                    "spec {name:?}: emit_white regresses squared residuals on the features and \
                     their squares, but {} has no features. Leave out emit_white.",
                    self.model.kind_name()
                ));
            } else {
                let full = self.white_interaction_terms_or_default();
                let bytes =
                    n_slots_all().saturating_mul(rheon_core::WhiteTest::state_bytes(k, full));
                if bytes > cap {
                    if full {
                        no.refuse(format!(
                            "spec {name:?}: emit_white with {k} features across {} slots would \
                             hold {bytes} bytes in each group, past max_state_bytes of {cap}. \
                             Set white_interaction_terms=False (allows up to {} features for one \
                             slot at the default cap), reduce features to {} or fewer, or raise \
                             max_state_bytes.",
                            n_slots_all(),
                            rheon_core::MAX_WHITE_SQUARES_K,
                            rheon_core::MAX_WHITE_FULL_K
                        ));
                    } else {
                        no.refuse(format!(
                            "spec {name:?}: emit_white with {k} features across {} slots would \
                             hold {bytes} bytes in each group, past max_state_bytes of {cap}. \
                             Reduce features to {} or fewer (at the default cap), reduce the \
                             grid size, or raise max_state_bytes.",
                            n_slots_all(),
                            rheon_core::MAX_WHITE_SQUARES_K
                        ));
                    }
                }
            }
        }
        if self.horizon_rows.is_some() && self.horizon_readers().is_empty() {
            no.refuse(format!(
                "spec {name:?}: horizon_rows applies only when emit_calibration, emit_breaks, \
                 emit_specification, emit_robust_se, emit_arch_lm, emit_white or \
                 emit_spiegelhalter is on, but none is. Turn on the diagnostic that should \
                 read it, or leave out horizon_rows."
            ));
        }
        // ARCH LM, White and Spiegelhalter read their residuals as
        // independent: under a horizon of `h` rows the residuals of a
        // look-ahead target share `h − 1` shocks, the statistic's null
        // variance is the long-run variance of its terms, and the test
        // rejects an exact fit on most streams (at `h = 5`, statsmodels'
        // `het_arch` on every one of 300, `het_white` on 40%, and
        // Spiegelhalter's `|z| > 1.96` on 26%). No long-run form of the
        // three is built, so each is refused under a horizon above 1 row.
        // One of rows is refused here, and one on the clock by a new bank
        // alone (`check_independence_on_clock`): 2.1.0 took that one beside
        // `emit_calibration`, and its states load, the three withheld.
        self.check_horizon_span(no);
        self.check_hac_kernel(no);
        if predicts && self.horizon() > 1 {
            for (on, key) in [
                (self.emit_arch_lm, "emit_arch_lm"),
                (self.emit_white, "emit_white"),
                (self.emit_spiegelhalter, "emit_spiegelhalter"),
            ] {
                if on {
                    no.refuse(format!(
                        "spec {name:?}: {key} reads its residuals as independent, but under a \
                         horizon of {} rows a look-ahead target's residuals share the shocks of \
                         the rows between, so the test rejects a fit that is exact on most \
                         streams. Leave out {key}, or give horizon_rows=1 where the target \
                         does not look ahead.",
                        self.horizon()
                    ));
                }
            }
        }
        let half = rheon_core::lag_most(self.state_cap_given()) / 2;
        if let Some(h) = self.horizon_rows.filter(|h| *h > half) {
            no.refuse(format!(
                "spec {name:?}: horizon_rows must be at most {half}, but it is {h}: the \
                 diagnostics read twice as many lags, and memory for every lag is set aside \
                 before the first row. Lower horizon_rows to {half} or below{}.",
                if self.state_cap_given().is_none() {
                    ", or write max_state_bytes to hold more lags, at least 16 bytes a row of \
                     horizon"
                } else {
                    ", or raise max_state_bytes"
                }
            ));
        }
        if self.robust_se_lags.is_some() && !self.emit_robust_se {
            no.refuse(needs("robust_se_lags", "emit_robust_se"));
        }
        if let Some(l) = self.robust_se_lags {
            let bytes = {
                let b = self.robust_se_bytes();
                (b < u64::MAX).then_some(b)
            };
            no.take(
                rheon_core::check_lag_ceiling_bytes(
                    "robust_se_lags",
                    l,
                    self.state_cap_given(),
                    bytes,
                )
                .map_err(|e| format!("spec {name:?}: {e}")),
            );
        }
        if self.emit_error_inflation && !self.has_row_error_inflation() {
            no.refuse(format!(
                "spec {name:?}: emit_error_inflation needs a model that reads one row's \
                 leverage, as ewridge, rls, kalman, glm and tobit do, but {} does not: {}. Leave out \
                 emit_error_inflation, or use one of those models.",
                self.model.kind_name(),
                self.no_leverage()
            ));
        }
    }
}
