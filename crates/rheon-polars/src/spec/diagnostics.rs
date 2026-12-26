//! The diagnostics with a memory of their own (docs/PLAN.md task 221):
//! each switch's memory key, and the decay it resolves to.

use rheon_core::{Decay, RobustSeType};

use super::{ModelKind, Spec};
use crate::span::Span;

/// The heteroskedasticity-consistent standard-error variants accepted by
/// `robust_se_types`.
pub const ROBUST_SE_TYPES: [&str; 3] = ["hc0", "hc2", "cluster"];

/// Default group state cap for robust standard-error accumulators (256 KB).
pub const ROBUST_SE_MAX_STATE_BYTES: u64 = rheon_core::DEFAULT_STATE_BYTES;

impl ModelKind {
    /// Any `max_state_bytes` set directly inside the `model` block.
    pub fn model_max_state_bytes(&self) -> Option<u64> {
        match self {
            ModelKind::Kalman {
                max_state_bytes, ..
            }
            | ModelKind::Huber {
                max_state_bytes, ..
            }
            | ModelKind::Quantile {
                max_state_bytes, ..
            }
            | ModelKind::Sgd {
                max_state_bytes, ..
            }
            | ModelKind::Holt {
                max_state_bytes, ..
            }
            | ModelKind::CorrChange {
                max_state_bytes, ..
            }
            | ModelKind::Audit {
                max_state_bytes, ..
            }
            | ModelKind::Glm {
                max_state_bytes, ..
            }
            | ModelKind::Hawkes {
                max_state_bytes, ..
            }
            | ModelKind::Expectile {
                max_state_bytes, ..
            }
            | ModelKind::Garch {
                max_state_bytes, ..
            }
            | ModelKind::Dcc {
                max_state_bytes, ..
            }
            | ModelKind::Realized {
                max_state_bytes, ..
            }
            | ModelKind::Pca {
                max_state_bytes, ..
            }
            | ModelKind::PowerVariation {
                max_state_bytes, ..
            }
            | ModelKind::TDigest {
                max_state_bytes, ..
            }
            | ModelKind::DdSketch {
                max_state_bytes, ..
            }
            | ModelKind::EwmMoments {
                max_state_bytes, ..
            }
            | ModelKind::Ar {
                max_state_bytes, ..
            }
            | ModelKind::Isotonic {
                max_state_bytes, ..
            }
            | ModelKind::Hmm {
                max_state_bytes, ..
            }
            | ModelKind::Bocpd {
                max_state_bytes, ..
            }
            | ModelKind::Sarima {
                max_state_bytes, ..
            } => *max_state_bytes,
            ModelKind::Spectral(s) => s.max_state_bytes,
            ModelKind::VectorAr(v) => v.max_state_bytes,
            ModelKind::Krls(k) => k.max_state_bytes,
            ModelKind::Dependence(d) => d.max_state_bytes,
            ModelKind::HoeffdingTreeClassifier(t) => t.max_state_bytes,
            ModelKind::HoeffdingTreeRegressor(t) => t.max_state_bytes,
            ModelKind::AmfClassifier(t) => t.max_state_bytes,
            ModelKind::AmfRegressor(t) => t.max_state_bytes,
            ModelKind::HatClassifier(t) => t.max_state_bytes,
            ModelKind::HatRegressor(t) => t.max_state_bytes,
            ModelKind::ArfClassifier(t) => t.max_state_bytes,
            ModelKind::ArfRegressor(t) => t.max_state_bytes,
            ModelKind::OnlineBaggingClassifier(t) => t.max_state_bytes,
            ModelKind::OnlineBaggingRegressor(t) => t.max_state_bytes,
            ModelKind::OnlineBoostingClassifier(t) => t.max_state_bytes,
            ModelKind::KnnRegressor(t) => t.max_state_bytes,
            ModelKind::KnnClassifier(t) => t.max_state_bytes,
            ModelKind::DynamicFactor(t) => t.max_state_bytes,
            ModelKind::Multinomial(m) => m.max_state_bytes,
            ModelKind::Tobit(t) => t.max_state_bytes,
            ModelKind::SgtClassifier(t) => t.max_state_bytes,
            ModelKind::SgtRegressor(t) => t.max_state_bytes,
            ModelKind::AmRules(t) => t.max_state_bytes,
            ModelKind::HalfSpaceTrees(h) => h.max_state_bytes,
            ModelKind::Bandit(b) => b.max_state_bytes,
            ModelKind::Fm(f) => f.max_state_bytes,
            ModelKind::Ordinal(o) => o.max_state_bytes,
            ModelKind::RandomCutForest(r) => r.max_state_bytes,
            ModelKind::Gmm(g) => g.max_state_bytes,
            _ => None,
        }
    }

    /// The `max_state_bytes` slot inside the `model` block, where the kind
    /// has one: what a load clears, the cap being the run's (review 584,
    /// P5-1).
    pub fn model_max_state_bytes_mut(&mut self) -> Option<&mut Option<u64>> {
        match self {
            ModelKind::Kalman {
                max_state_bytes, ..
            }
            | ModelKind::Huber {
                max_state_bytes, ..
            }
            | ModelKind::Quantile {
                max_state_bytes, ..
            }
            | ModelKind::Sgd {
                max_state_bytes, ..
            }
            | ModelKind::Holt {
                max_state_bytes, ..
            }
            | ModelKind::CorrChange {
                max_state_bytes, ..
            }
            | ModelKind::Audit {
                max_state_bytes, ..
            }
            | ModelKind::Glm {
                max_state_bytes, ..
            }
            | ModelKind::Hawkes {
                max_state_bytes, ..
            }
            | ModelKind::Expectile {
                max_state_bytes, ..
            }
            | ModelKind::Garch {
                max_state_bytes, ..
            }
            | ModelKind::Dcc {
                max_state_bytes, ..
            }
            | ModelKind::Realized {
                max_state_bytes, ..
            }
            | ModelKind::Pca {
                max_state_bytes, ..
            }
            | ModelKind::PowerVariation {
                max_state_bytes, ..
            }
            | ModelKind::TDigest {
                max_state_bytes, ..
            }
            | ModelKind::DdSketch {
                max_state_bytes, ..
            }
            | ModelKind::EwmMoments {
                max_state_bytes, ..
            }
            | ModelKind::Ar {
                max_state_bytes, ..
            }
            | ModelKind::Isotonic {
                max_state_bytes, ..
            }
            | ModelKind::Hmm {
                max_state_bytes, ..
            }
            | ModelKind::Bocpd {
                max_state_bytes, ..
            }
            | ModelKind::Sarima {
                max_state_bytes, ..
            } => Some(max_state_bytes),
            ModelKind::Spectral(s) => Some(&mut s.max_state_bytes),
            ModelKind::VectorAr(v) => Some(&mut v.max_state_bytes),
            ModelKind::Krls(k) => Some(&mut k.max_state_bytes),
            ModelKind::Dependence(d) => Some(&mut d.max_state_bytes),
            ModelKind::HoeffdingTreeClassifier(t) => Some(&mut t.max_state_bytes),
            ModelKind::HoeffdingTreeRegressor(t) => Some(&mut t.max_state_bytes),
            ModelKind::AmfClassifier(t) => Some(&mut t.max_state_bytes),
            ModelKind::AmfRegressor(t) => Some(&mut t.max_state_bytes),
            ModelKind::HatClassifier(t) => Some(&mut t.max_state_bytes),
            ModelKind::HatRegressor(t) => Some(&mut t.max_state_bytes),
            ModelKind::ArfClassifier(t) => Some(&mut t.max_state_bytes),
            ModelKind::ArfRegressor(t) => Some(&mut t.max_state_bytes),
            ModelKind::OnlineBaggingClassifier(t) => Some(&mut t.max_state_bytes),
            ModelKind::OnlineBaggingRegressor(t) => Some(&mut t.max_state_bytes),
            ModelKind::OnlineBoostingClassifier(t) => Some(&mut t.max_state_bytes),
            ModelKind::KnnRegressor(t) => Some(&mut t.max_state_bytes),
            ModelKind::KnnClassifier(t) => Some(&mut t.max_state_bytes),
            ModelKind::DynamicFactor(t) => Some(&mut t.max_state_bytes),
            ModelKind::Multinomial(m) => Some(&mut m.max_state_bytes),
            ModelKind::Tobit(t) => Some(&mut t.max_state_bytes),
            ModelKind::SgtClassifier(t) => Some(&mut t.max_state_bytes),
            ModelKind::SgtRegressor(t) => Some(&mut t.max_state_bytes),
            ModelKind::AmRules(t) => Some(&mut t.max_state_bytes),
            ModelKind::HalfSpaceTrees(h) => Some(&mut h.max_state_bytes),
            ModelKind::Bandit(b) => Some(&mut b.max_state_bytes),
            ModelKind::Fm(f) => Some(&mut f.max_state_bytes),
            ModelKind::Ordinal(o) => Some(&mut o.max_state_bytes),
            ModelKind::RandomCutForest(r) => Some(&mut r.max_state_bytes),
            ModelKind::Gmm(g) => Some(&mut g.max_state_bytes),
            _ => None,
        }
    }

    /// Whether this model kind has its own bounded-state `max_state_bytes` setting.
    pub fn takes_model_max_state_bytes(&self) -> bool {
        matches!(
            self,
            ModelKind::Kalman { .. }
                | ModelKind::Huber { .. }
                | ModelKind::Quantile { .. }
                | ModelKind::Sgd { .. }
                | ModelKind::Holt { .. }
                | ModelKind::CorrChange { .. }
                | ModelKind::Audit { .. }
                | ModelKind::Glm { .. }
                | ModelKind::Hawkes { .. }
                | ModelKind::Expectile { .. }
                | ModelKind::Garch { .. }
                | ModelKind::Dcc { .. }
                | ModelKind::Realized { .. }
                | ModelKind::Pca { .. }
                | ModelKind::PowerVariation { .. }
                | ModelKind::TDigest { .. }
                | ModelKind::DdSketch { .. }
                | ModelKind::EwmMoments { .. }
                | ModelKind::Ar { .. }
                | ModelKind::Spectral(_)
                | ModelKind::Isotonic { .. }
                | ModelKind::Hmm { .. }
                | ModelKind::Bocpd { .. }
                | ModelKind::VectorAr(_)
                | ModelKind::Krls(_)
                | ModelKind::Dependence(_)
                | ModelKind::HoeffdingTreeClassifier(_)
                | ModelKind::HoeffdingTreeRegressor(_)
                | ModelKind::AmfClassifier(_)
                | ModelKind::AmfRegressor(_)
                | ModelKind::HatClassifier(_)
                | ModelKind::HatRegressor(_)
                | ModelKind::ArfClassifier(_)
                | ModelKind::ArfRegressor(_)
                | ModelKind::OnlineBaggingClassifier(_)
                | ModelKind::OnlineBaggingRegressor(_)
                | ModelKind::OnlineBoostingClassifier(_)
                | ModelKind::SgtClassifier(_)
                | ModelKind::SgtRegressor(_)
                | ModelKind::AmRules(_)
                | ModelKind::KnnRegressor(_)
                | ModelKind::KnnClassifier(_)
                | ModelKind::HalfSpaceTrees(_)
                | ModelKind::Bandit(_)
                | ModelKind::Fm(_)
                | ModelKind::Ordinal(_)
                | ModelKind::RandomCutForest(_)
                | ModelKind::Sarima { .. }
                | ModelKind::DynamicFactor(_)
                | ModelKind::Multinomial(_)
                | ModelKind::Tobit(_)
                | ModelKind::Gmm(_)
                | ModelKind::KMeans { .. }
                | ModelKind::DistFit { .. }
                // The rows a bin warm-up or refit over a span of the clock
                // holds, which the data numbers.
                | ModelKind::Marginal {
                    bin_warm_span: Some(_),
                    ..
                }
                | ModelKind::Marginal {
                    bin_refit_span: Some(_),
                    ..
                }
        ) || matches!(
            // A discrete naive Bayes likelihood's classes, which its
            // categories size (PLAN 808).
            self,
            ModelKind::EwClass { likelihood: Some(l), .. } if l != "gaussian"
        )
    }
}

impl Spec {
    /// The diagnostics with a memory of their own (docs/PLAN.md task 221):
    /// each memory's key, its switch, whether the switch is on, and the
    /// memory as given.
    pub fn diagnostic_memories(&self) -> [(&'static str, &'static str, bool, Option<&Span>); 7] {
        [
            (
                "calibration_half_life",
                "emit_calibration",
                self.emit_calibration || self.emit_spiegelhalter,
                self.calibration_half_life.as_ref(),
            ),
            (
                "breaks_half_life",
                "emit_breaks",
                self.emit_breaks,
                self.breaks_half_life.as_ref(),
            ),
            (
                "robust_se_half_life",
                "emit_robust_se",
                self.emit_robust_se,
                self.robust_se_half_life.as_ref(),
            ),
            (
                "specification_half_life",
                "emit_specification",
                self.emit_specification || self.emit_arch_lm || self.emit_white,
                self.specification_half_life.as_ref(),
            ),
            (
                "tails_half_life",
                "emit_tails",
                self.emit_tails,
                self.tails_half_life.as_ref(),
            ),
            (
                "influence_half_life",
                "emit_influence",
                self.emit_influence || self.emit_cooks_distance || self.emit_dfbetas,
                self.influence_half_life.as_ref(),
            ),
            (
                "feature_health_half_life",
                "emit_feature_health",
                self.emit_feature_health,
                self.feature_health_half_life.as_ref(),
            ),
        ]
    }

    /// Whether a switch reads the row's own error inflation (task 221):
    /// its field (for any model with row error inflation, including `glm`),
    /// and the recursive residual of the breaks, tails, HC2, and influence
    /// (only for linear least-squares models, [`Self::has_linear_leverage`]).
    /// Cheap boolean switches are checked before [`Self::has_linear_leverage`]
    /// so the common off-path stays inline in hot stream loops.
    #[inline]
    pub fn reads_row_inflation(&self) -> bool {
        self.emit_error_inflation
            || ((self.emit_breaks
                || self.emit_tails
                || self.emit_influence
                || self.emit_cooks_distance
                || self.emit_dfbetas
                || (self.emit_robust_se && self.emits_robust_se_type(RobustSeType::Hc2)))
                && self.has_linear_leverage())
    }

    /// Whether a switch reads the row's unscaled Gram leverage (`emit_cooks_distance`
    /// or `emit_dfbetas`).
    pub fn reads_gram_leverage(&self) -> bool {
        self.emit_cooks_distance || self.emit_dfbetas
    }

    /// Whose residuals `y − μ` have a variance that is a function of the
    /// mean, so a test whose null is a constant variance or a normal shape
    /// rejects on a stream the model fits exactly, as the label the refusal
    /// names it by: the loss decides it, not the builder's name. `glm`, a
    /// non-Gaussian `kalman`, a logistic fit (`ftrl`'s default,
    /// `sgd(loss="logistic")`) and `sgd(loss="poisson")`.
    pub fn variance_follows_mean(&self) -> Option<&'static str> {
        match &self.model {
            super::ModelKind::Glm { .. } => Some("a glm's"),
            super::ModelKind::Kalman { .. } if self.kalman_is_non_gaussian() => {
                Some("a non-Gaussian kalman's")
            }
            super::ModelKind::Sgd { loss, .. } if loss.as_deref() == Some("poisson") => {
                Some("a Poisson fit's")
            }
            _ if self.is_logistic() => Some("a logistic fit's"),
            _ => None,
        }
    }

    /// Whether this spec's model produces binary probabilities against a 0/1
    /// target (`ftrl` logistic, `sgd(loss="logistic")`, `fm(loss="logistic")`, or
    /// `glm(family="binomial")`).
    pub fn is_logistic(&self) -> bool {
        match &self.model {
            super::ModelKind::Ftrl { loss, .. } => {
                loss.as_deref().unwrap_or("logistic") == "logistic"
            }
            super::ModelKind::Sgd { loss, .. } => loss.as_deref() == Some("logistic"),
            super::ModelKind::Fm(f) => f.loss.as_deref() == Some("logistic"),
            super::ModelKind::Glm { family, .. } => family.as_deref() == Some("binomial"),
            _ => false,
        }
    }

    /// Engle's ARCH LM lag order: `arch_lm_lags` when set, else 10.
    pub fn arch_lm_lags_or_default(&self) -> usize {
        self.arch_lm_lags
            .or_else(|| self.pins().and_then(|p| p.arch_lm_lags))
            .unwrap_or(rheon_core::DEFAULT_ARCH_LM_LAGS)
    }

    /// Whether White's test includes linear and cross-product terms alongside
    /// squared features (`true` by default).
    pub fn white_interaction_terms_or_default(&self) -> bool {
        self.white_interaction_terms
            .or_else(|| self.pins().and_then(|p| p.white_interaction_terms))
            .unwrap_or(true)
    }

    /// The target's horizon in rows, `h`: the rows a look-ahead target's
    /// residuals are correlated over by construction (task 221). One number
    /// for every diagnostic that reads it (task 232 (3); review round 6,
    /// B-1, B-2, A-4, A-8, F-4, G-5): `horizon_rows` where given; else
    /// `embargo`, rounded up, on a spec with no clock column, where a row is
    /// a unit; else 0. On a clock column `embargo` is in clock units and the
    /// rows it spans are not known before the stream, so a spec there gives
    /// `horizon_rows` itself, and a notice says so where it does not
    /// ([`Self::horizon_notices`]).
    pub fn horizon(&self) -> usize {
        if let Some(h) = self.horizon_rows {
            return h.min(rheon_core::lag_most(self.state_cap_given()));
        }
        match (&self.clock, &self.embargo) {
            (None, Some(Span::Units(h))) if h.is_finite() && *h > 0.0 => {
                (h.ceil() as usize).min(rheon_core::lag_most(self.state_cap_given()))
            }
            _ => 0,
        }
    }

    /// Newey and West's lags for the diagnostics under a horizon: twice it,
    /// as `se_coef_hac`'s default ([`Self::robust_se_lags_or_default`] has
    /// the measurement behind twice), `0` without one (task 232 (3)). A
    /// horizon read from `embargo` gives at most [`NW_LAG_CAP`] (task 232
    /// (14)); `horizon_rows`, given, gives twice it whatever it costs.
    pub fn nw_lags(&self) -> usize {
        let lags = self
            .horizon()
            .saturating_mul(2)
            .min(rheon_core::lag_most(self.state_cap_given()));
        if self.horizon_rows.is_some() {
            lags
        } else {
            lags.min(NW_LAG_CAP)
        }
    }

    /// The Newey-West lags a horizon read from `embargo` asks for, and the
    /// notice that they were capped at [`NW_LAG_CAP`] (task 232 (14); review
    /// round 6, F-7), where a diagnostic reads them.
    pub fn lag_cap_notices(&self) -> Vec<String> {
        if self.horizon_rows.is_some() || self.horizon_readers().is_empty() {
            return Vec::new();
        }
        let asked = 2 * self.horizon();
        // `robust_se_lags` given sets `se_coef_hac`'s own lags: alone, it
        // leaves nothing capped.
        let robust_only = self.robust_se_lags.is_some()
            && self
                .horizon_readers()
                .iter()
                .all(|(n, _)| *n == "emit_robust_se");
        if asked <= NW_LAG_CAP || robust_only {
            return Vec::new();
        }
        vec![format!(
            "embargo reads as a horizon of {} rows, whose Newey-West lags would be {asked}: \
             the diagnostics take {NW_LAG_CAP}, the cap on lags read from embargo, since each \
             slot keeps a sum of (k + 1)^2 numbers per lag (at {asked} lags and 10 features, \
             {:.1} MB a slot for each of se_coef_hac and Breusch-Pagan). Give horizon_rows to \
             take them all, or robust_se_lags for se_coef_hac's alone (docs/DIAGNOSTICS.md).",
            self.horizon(),
            (asked * 121 * 8) as f64 / 1e6
        )]
    }

    /// What a `marginal` learning bin edges with the default `bin_warm_rows`
    /// is told where its warm-up hold's budget cut that default: the edges
    /// are set from fewer rows than put every edge within a quarter of a
    /// bin, and never move again (review 584, M7-5). An explicit
    /// `bin_warm_rows` past the budget is refused instead.
    pub fn bin_warm_notices(&self) -> Vec<String> {
        let ModelKind::Marginal {
            bins,
            bin_edges: None,
            bin_warm_rows: None,
            bin_budget,
            ..
        } = &self.model
        else {
            return Vec::new();
        };
        let Some(n_bins) = *bins else {
            return Vec::new();
        };
        let warm = crate::stream::default_bin_warm(self, n_bins, *bin_budget);
        if warm.capped >= warm.wanted {
            return Vec::new();
        }
        // The median edge's rank standard error in bins at the rows kept.
        let se = (0.25 / warm.capped as f64).sqrt() * n_bins as f64;
        vec![format!(
            "bin_warm_rows defaults to {} rows for {n_bins} bins, which put every bin edge's \
             rank standard error within a quarter of a bin, but a warm-up hold of that many \
             rows of {} features and {} targets passes bin_budget's {} bytes: the edges are \
             set from the first {} rows, where the median edge's rank error is {se:.2} of a \
             bin, and never move again. Raise bin_budget, use fewer bins, or give \
             bin_warm_rows.",
            warm.wanted,
            self.k(),
            self.m(),
            warm.cap.unwrap_or(0),
            warm.capped,
        )]
    }

    /// The diagnostics that read the horizon and are on: each switch's
    /// name and what it does with the horizon (task 232 (3)).
    pub fn horizon_readers(&self) -> Vec<(&'static str, &'static str)> {
        [
            (
                self.emit_calibration,
                "emit_calibration",
                "the calibration's Wald test takes Newey and West's variance",
            ),
            (
                self.emit_breaks,
                "emit_breaks",
                "the CUSUMs and break_wald take the long-run variance",
            ),
            (
                self.emit_specification,
                "emit_specification",
                "Ljung-Box skips the lags inside it, and Breusch-Pagan and RESET take Newey \
                 and West's variance",
            ),
            (
                self.emit_robust_se,
                "emit_robust_se",
                "se_coef_hac's lags default to twice it",
            ),
            (
                self.emit_arch_lm,
                "emit_arch_lm",
                "it is refused above 1 row, since it reads its residuals as independent",
            ),
            (
                self.emit_white,
                "emit_white",
                "it is refused above 1 row, since it reads its residuals as independent",
            ),
            (
                self.emit_spiegelhalter,
                "emit_spiegelhalter",
                "it is refused above 1 row, since it reads its residuals as independent",
            ),
        ]
        .into_iter()
        .filter(|(on, _, _)| *on)
        .map(|(_, name, what)| (name, what))
        .collect()
    }

    /// Clock-duration Newey-West Bartlett bandwidth `(B, B_ns)` for
    /// `emit_calibration` when `clock` and `embargo` are set without explicit
    /// `horizon_rows`: `B = 2 * embargo` in clock units (and exact nanoseconds
    /// on temporal durations).
    pub fn calibration_clock_bandwidth(&self) -> Option<(f64, Option<i128>)> {
        if !self.emit_calibration || self.model.predicts_no_target() {
            return None;
        }
        // `2 * horizon_span`, which is `embargo` unless set.
        self.clock_bandwidth()
    }

    /// Whether `emit_calibration` uses a clock-duration Newey-West Bartlett
    /// kernel inferred from `embargo` rather than discrete row lags.
    pub fn uses_calibration_clock_hac(&self) -> bool {
        self.calibration_clock_bandwidth().is_some()
    }

    /// Group byte budget applied to clocked-embargo calibration HAC rings:
    /// their share of a cap given ([`Self::part_cap`]).
    pub fn calibration_clock_cap_bytes(&self) -> u64 {
        self.part_cap().unwrap_or_else(|| self.state_cap())
    }

    /// Total `(instance, slot)` calibration accumulators in one group.
    pub fn calibration_clock_slot_count(&self) -> u64 {
        self.conformal_p_ring_count()
    }

    /// Per-slot byte budget for each clocked-embargo calibration HAC ring.
    pub fn calibration_clock_per_slot_cap(&self) -> u64 {
        // On the group's counter each slot is held to the counter: the
        // group's sum is what is checked.
        if let Some(c) = self.counter() {
            return c.cap.max(self.calibration_clock_fixed_bytes());
        }
        // The diagnostics' clock rings share the calibration's part.
        let n_slots = self.clock_ring_count().max(1);
        self.calibration_clock_cap_bytes() / n_slots
    }

    /// Fixed byte overhead of one clocked-embargo calibration HAC accumulator.
    pub fn calibration_clock_fixed_bytes(&self) -> u64 {
        if self.quantile_level().is_some() {
            rheon_core::CLOCK_COVERAGE_HAC_FIXED_BYTES
        } else {
            rheon_core::CLOCK_HAC_FIXED_BYTES
        }
    }

    /// What a spec on a clock column with an `embargo` and no
    /// `horizon_rows` is told, once per diagnostic that reads the horizon
    /// (task 232 (3); review round 6, B-2, A-8, F-4, G-5): its horizon is
    /// 0, so a look-ahead target's overlapping residuals read as a fault.
    /// `emit_calibration` infers a clock-duration Bartlett kernel over
    /// `2 * embargo` directly and needs no notice.
    pub fn horizon_notices(&self) -> Vec<String> {
        self.clock_horizon_notices()
    }

    /// The level a quantile fit predicts -- `quantile`'s, or `sgd`'s under
    /// `loss="quantile"` -- whose calibration is a coverage and whose CUSUM
    /// sums indicators (task 232 (6); review round 6, G-1, F-2). `None` for
    /// a fit of the mean.
    pub fn quantile_level(&self) -> Option<f64> {
        match &self.model {
            super::ModelKind::Quantile { quantile, .. } => Some(*quantile),
            super::ModelKind::Sgd { loss, quantile, .. } if loss.as_deref() == Some("quantile") => {
                *quantile
            }
            _ => None,
        }
    }

    /// The lags Ljung and Box skip: the horizon's `h − 1`, inside which a
    /// look-ahead target's residuals share their shocks (task 221 (d)).
    pub fn ljung_box_skip(&self) -> usize {
        self.horizon().saturating_sub(1)
    }

    /// Ljung and Box's lags past the skipped ones: 10 unless set.
    pub fn ljung_box_lags_or_default(&self) -> usize {
        self.ljung_box_lags
            .or_else(|| self.pins().and_then(|p| p.ljung_box_lags))
            .unwrap_or(10)
    }

    /// Whether this spec's model takes `emit_robust_se`: the least-squares
    /// fits, whose coefficients the sandwich is of (task 221 (c)).
    pub fn has_robust_se(&self) -> bool {
        match &self.model {
            super::ModelKind::EwRidge { constraints, .. } => {
                !self.ewridge_has_bounds() && constraints.is_none()
            }
            super::ModelKind::Rls { constraints, .. } => constraints.is_none(),
            // The M-estimator's sandwich (review 584, M10-3): `huber`'s
            // scores and their derivative's bread, not the least-squares
            // ones.
            super::ModelKind::Huber { norm, .. } => norm.as_deref().is_none_or(|n| n == "huber"),
            // The quantile fit's sandwich (review 584, M10-3): its scores
            // `τ − 1{e ≤ 0}` over the density of its errors at the quantile,
            // as statsmodels' `QuantReg` reads it.
            super::ModelKind::Quantile { .. } => true,
            _ => false,
        }
    }

    /// A `quantile` fit's level, where its robust standard errors are on:
    /// its sandwich then keeps the density of its errors at the quantile.
    pub fn robust_se_quantile(&self) -> Option<f64> {
        match &self.model {
            super::ModelKind::Quantile { quantile, .. } if self.emit_robust_se => Some(*quantile),
            _ => None,
        }
    }

    /// Newey and West's lags: `robust_se_lags` where given; else twice the
    /// target's horizon in rows ([`Self::horizon`]: `horizon_rows`, or
    /// `embargo` rounded up on a spec with no clock column, where a row is a
    /// unit -- a look-ahead target in a fit needs an embargo as long as its
    /// window); else `0`, HC0 alone. That is [`Self::nw_lags`], the rule
    /// every diagnostic under a horizon reads, capped alike: `2 ·
    /// ceil(embargo)`, not `ceil(2 · embargo)`, which read one lag fewer at
    /// an embargo of 2.5.
    ///
    /// Twice, not once: a horizon of `h` rows correlates the residuals up
    /// to `h − 1` rows apart, and Bartlett's weights `1 − l/(L+1)` count a
    /// lag at less than its whole. Measured on overlapping labels with a
    /// persistent feature (task 221 (c)), the standard error read 83-97%
    /// of the coefficients' true spread at `L = h` and 90-104% at `2h`.
    pub fn robust_se_lags_or_default(&self) -> usize {
        self.robust_se_lags.unwrap_or_else(|| self.nw_lags())
    }

    /// Whether this spec carries a bounded diagnostic state that reads the
    /// top-level `max_state_bytes` cap.
    pub fn has_diagnostic_state_cap(&self) -> bool {
        self.emit_conformal_p
            || (self.emit_robust_se && self.has_robust_se())
            || self.has_feature_ks()
            || self.uses_calibration_clock_hac()
            || self.clock_ring_count() > 0
            || self.emit_arch_lm
            || self.emit_white
            || self.holds_rows()
    }

    /// Whether a group holds rows until their labels are known -- under
    /// `embargo`, a formula target or `label_clock` -- a part of its state
    /// the data sizes, held to `max_state_bytes` (review 584, P4a-8).
    pub fn holds_rows(&self) -> bool {
        self.embargo.is_some() || self.label_clock.is_some() || self.targets.any_formula()
    }

    /// The floats a row held for its label keeps of its own column
    /// `coef_prior`: one prior a target, `k + fit_intercept` long, under a
    /// column prior, and none otherwise (task 626). A held row is learned
    /// at its release with the prior its own row gave, not the releasing
    /// row's, which may already hold that row's target.
    pub fn held_prior_width(&self) -> usize {
        if self.model.coef_prior_column().is_some() {
            self.m() * (self.k() + usize::from(self.fit_intercept))
        } else {
            0
        }
    }

    /// The most bytes one row held for its label takes, from the spec
    /// alone (the width of a prediction read from one model built for it):
    /// the row (its features, its own column `coef_prior` and its targets),
    /// and for each model
    /// instance the record of what the row was scored with -- its
    /// prediction for each slot and, where a diagnostic reads them at the
    /// release, the conformal radius or each level's two offsets, the
    /// spread `emit_conformal_p` scales by, the row's own error inflation
    /// and the prediction before the gates. An upper bound: a part a model
    /// cannot give (a row inflation it does not compute) is counted all
    /// the same (review 584, task H; `state_cap_contract.rs` holds it over
    /// every kind against the bytes a held row takes). Where no model
    /// builds to read the width, the spec's slots stand in, and the spec's
    /// check refuses it under `max_held_rows` ([`Self::check`]), so no
    /// spec admitted reads that figure.
    pub fn held_row_bytes_bound(&self) -> u64 {
        let width = crate::stream::outputs_per_instance(self)
            .map(|w| w.saturating_sub(self.forecast_slots()))
            .unwrap_or_else(|_| self.slots_per_instance());
        self.held_row_bytes_for(width)
    }

    /// [`Self::held_row_bytes_bound`] for instances whose prediction is
    /// `width` slots wide.
    pub fn held_row_bytes_for(&self, width: usize) -> u64 {
        let instances = self.decays().map_or(1, |d| d.len()).max(1) as u64;
        let multi = if self.uses_multi_conformal() {
            2 * self.conformal_level_count() as u64
        } else {
            0
        };
        let parts = 1
            + u64::from(self.uses_legacy_conformal())
            + multi
            + u64::from(self.emit_conformal_p)
            + u64::from(self.reads_row_inflation())
            + u64::from(self.holds_spread_deflator())
            + u64::from(!self.model.predicts_no_target());
        let record = (std::mem::size_of::<Vec<f64>>() as u64)
            .saturating_add((width as u64).saturating_mul(parts).saturating_mul(8));
        let row = std::mem::size_of::<crate::stream::PendingRow>() as u64
            + 8 * (self.k() + self.held_prior_width()) as u64
            + 16 * self.m() as u64;
        row.saturating_add(instances.saturating_mul(record))
    }

    /// The bytes `max_held_rows` holds the rows held for their labels to,
    /// in a group: the rows times [`Self::held_row_bytes_bound`]. A part of
    /// the group's cap of its own, sized by the setting (review 584, task
    /// H), where without it the held rows share what the settings leave.
    pub fn held_rows_part(&self) -> Option<u64> {
        self.max_held_rows
            .filter(|_| self.holds_rows())
            .map(|n| n.saturating_mul(self.held_row_bytes_bound()))
    }

    /// The row bound held on a copy of the group before the chunk is
    /// learned (`bank::cap_prepass`): `max_held_rows` under `embargo` or a
    /// formula target. Under `label_clock` the bank checks it on the
    /// chunk's schedule ([`crate::Stream::check_labels`]), where
    /// `held_overflow` decides.
    pub fn held_rows_bound(&self) -> Option<u64> {
        self.max_held_rows
            .filter(|_| self.label_clock.is_none() && self.holds_rows())
    }

    /// `max_state_bytes` as given: on the spec, or inside `model`, where a
    /// spec written before the key moved to the spec carries it (the spec
    /// refuses both). The one reading of the key (review 584, CC4): the
    /// model's own state, the conformal p-value rings, the calibration's
    /// clock rings, the robust standard errors, the feature KS rings, the
    /// smoother of a half-life grid and ARCH LM and White all read it here,
    /// at the call and at a load, where four readings used to disagree
    /// (P3-4, P3-5, M18-2). The drift detectors keep their own key in
    /// `drift_options`.
    pub fn state_cap_given(&self) -> Option<u64> {
        self.max_state_bytes
            .or_else(|| self.model.model_max_state_bytes())
    }

    /// What a group's state is held to: [`Self::state_cap_given`], else
    /// every model's default, 256 KiB.
    pub fn state_cap(&self) -> u64 {
        self.state_cap_given()
            .unwrap_or(rheon_core::DEFAULT_STATE_BYTES)
    }

    /// The cap the model's own configuration takes: [`Self::state_cap_given`]
    /// where the model holds a state the key bounds, `None` where it holds
    /// none and the key is the diagnostics' alone: `sgd` under a loss
    /// other than `"huber"` (whose refit is the one part it bounds), `kalman`
    /// with no smoother, `corrchange` with no `window_size` (review 584,
    /// P3-4: the cap given for a diagnostic was handed to the model, which
    /// refused it).
    pub fn model_state_cap(&self) -> Option<u64> {
        self.model_takes_cap()
            .then(|| {
                self.probe_model_cap
                    .or_else(|| self.model_share_terms().map(|(part, _, _)| part))
            })
            .flatten()
    }

    /// Whether the model's own state reads the group's cap
    /// ([`Self::model_state_cap`]).
    pub(super) fn model_takes_cap(&self) -> bool {
        !matches!(
            &self.model,
            ModelKind::Sgd { loss, .. } if loss.as_deref() != Some("huber")
        ) && !matches!(
            &self.model,
            ModelKind::Kalman {
                smooth_lag: None,
                smooth_span: None,
                ..
            }
        ) && !matches!(
            &self.model,
            ModelKind::CorrChange {
                window_size: None,
                ..
            } if self.state_cap_given().is_none_or(|c| c <= 64 << 20)
        )
    }

    /// The parts of a group's state that its settings size and that read
    /// the group's cap, each with its bytes in a group, over every instance
    /// and slot: the robust standard errors' sandwiches, the feature KS
    /// rings, ARCH LM's and White's sums, the rows `max_held_rows` holds
    /// for their labels, and the settings rheon 2.0.0 held to a count
    /// (`count_caps`: lags, rings, penalties, clusters, a ridge grid's
    /// systems). The one account of them (review
    /// 584, X3-2): together they and the parts the data sizes are held to
    /// one `max_state_bytes`.
    pub fn settings_parts(&self) -> Vec<(&'static str, u64)> {
        let mut parts = Vec::new();
        if self.emit_robust_se && self.has_robust_se() {
            parts.push(("emit_robust_se", self.robust_se_bytes()));
        }
        if let Some((w, _)) = self.feature_ks_rows() {
            parts.push(("feature_ks_window_rows", self.feature_ks_bytes(w)));
        }
        let slots = || {
            (self.decays().map_or(1, |d| d.len()) as u64)
                .saturating_mul(self.m() as u64)
                .saturating_mul(crate::stream::combos(self).len() as u64)
        };
        if self.emit_arch_lm {
            let lags = self.arch_lm_lags_or_default();
            parts.push((
                "emit_arch_lm",
                slots().saturating_mul(rheon_core::ArchLm::state_bytes(lags) as u64),
            ));
        }
        if self.emit_white && self.k() > 0 {
            let full = self.white_interaction_terms_or_default();
            parts.push((
                "emit_white",
                slots().saturating_mul(rheon_core::WhiteTest::state_bytes(self.k(), full) as u64),
            ));
        }
        if let Some(bytes) = self.held_rows_part() {
            parts.push(("max_held_rows", bytes));
        }
        // The settings rheon 2.0.0 held to a count (`count_caps`): their
        // bytes are known at the call, and were left out of the sum, so a
        // spec that gave a cap held them beside a share computed as if they
        // were not there (review 2026-12-05, IMP-05).
        parts.extend(
            self.count_held_parts()
                .into_iter()
                .map(|p| (p.setting, p.bytes)),
        );
        let origin = self.window_origin_counted();
        if let Some(lags) = parts.iter_mut().find(|p| p.0 == "lags") {
            lags.1 = lags.1.saturating_add(origin);
        }
        parts
    }

    /// The feature KS rings' bytes in a group: a ring of `w` rows of every
    /// feature for each instance (review 584, X3-2: checked for one
    /// instance and held by each).
    pub fn feature_ks_bytes(&self, w: usize) -> u64 {
        let instances = self.decays().map_or(1, |d| d.len()) as u64;
        rheon_core::feature_ks_state_bytes(self.k(), w).saturating_mul(instances)
    }

    /// The parts of a group's state the data sizes, or that a model holds,
    /// which share what the settings' parts leave of the group's cap: each
    /// model instance (one a half-life) whose state reads the cap, the
    /// conformal p-value rings, the calibration's clock rings, and the rows
    /// held for their labels. Each with its count of shares.
    pub fn shared_parts(&self) -> Vec<(&'static str, u64)> {
        let mut parts = Vec::new();
        if self.model.takes_model_max_state_bytes() && self.model_takes_cap() {
            parts.push((
                "model instances",
                self.decays().map_or(1, |d| d.len()) as u64,
            ));
        }
        if self.emit_conformal_p {
            parts.push(("conformal p-value rings", 1));
        }
        if self.clock_ring_count() > 0 {
            parts.push((self.clock_rings_words(), 1));
        }
        if self.feature_ks_clocked() {
            parts.push(("the feature KS rings", 1));
        }
        // `max_held_rows` makes the held rows a part the settings size.
        if self.holds_rows() && self.held_rows_part().is_none() {
            parts.push(("rows held for their labels", 1));
        }
        parts
    }

    /// The bytes each share of a given `max_state_bytes` holds: the cap,
    /// less the parts its settings size, split evenly over the shares of
    /// [`Self::shared_parts`] (review 584, X3-2). A group then holds at most
    /// the cap in all its parts together, where each part read the whole
    /// cap and a grid of eight half-lives held eight times it. `None` where
    /// the spec gives no cap: each part then keeps its own default, as
    /// rheon 2.0.0's parts kept theirs, and the bank's total bounds them.
    pub fn part_cap(&self) -> Option<u64> {
        let cap = self.state_cap_given()?;
        // A cap of 0 is handed on whole, for each part's own check to
        // refuse in the words of the cap the spec gives.
        if cap == 0 {
            return Some(cap);
        }
        let settings = self
            .settings_parts()
            .iter()
            .map(|&(_, b)| b)
            .fold(0, u64::saturating_add);
        let shares = self
            .shared_parts()
            .iter()
            .map(|&(_, n)| n)
            .sum::<u64>()
            .max(1);
        Some((cap.saturating_sub(settings) / shares).max(1))
    }

    /// Whether a given cap is shared by more than one part, and in what
    /// words: `max_state_bytes of 1048576, shared by 8 model instances and
    /// the conformal p-value rings, 116508 each`. `None` for a cap one part
    /// holds whole, or none given.
    pub fn cap_share_words(&self) -> Option<String> {
        let cap = self.state_cap_given()?;
        if let Some(words) = self.counter_words(cap) {
            return Some(words);
        }
        let shared = self.shared_parts();
        let settings = self.settings_parts();
        let shares: u64 = shared.iter().map(|&(_, n)| n).sum();
        if shares <= 1 && settings.is_empty() {
            return None;
        }
        let mut names: Vec<String> = shared
            .iter()
            .map(|&(what, n)| {
                if what == "model instances" {
                    format!("{n} model instance{}", if n == 1 { "" } else { "s" })
                } else {
                    format!("the {what}")
                }
            })
            .collect();
        names.extend(
            settings
                .iter()
                .map(|&(what, b)| format!("{what}'s {b} bytes")),
        );
        let list = match names.len() {
            0 => String::new(),
            1 => names[0].clone(),
            n => format!("{} and {}", names[..n - 1].join(", "), names[n - 1]),
        };
        Some(format!(
            "max_state_bytes of {cap} is the group's in all, shared by {list}: each share \
             holds {}",
            self.part_cap().unwrap_or(cap)
        ))
    }

    /// Total group `max_state_bytes` needed so each shared part receives at
    /// least `part_need` bytes after deducting `settings_parts`.
    pub fn total_cap_for_part(&self, part_need: u64) -> u64 {
        match self.model_share_terms() {
            Some((_, shares, rest)) => part_need.saturating_mul(shares).saturating_add(rest),
            None => part_need,
        }
    }

    /// Open the share this spec's `max_state_bytes` is divided into, for a
    /// model's validation or build to word its refusals under: each refusal
    /// then names the part's share where it names the cap it was refused
    /// under, and the group's total where it asks for a raise
    /// ([`rheon_core::cap_words`] writes both, from the numbers). `None`
    /// where the cap is held whole by one part, or none is given.
    pub fn cap_share(&self) -> Option<CapShare> {
        let words = self.cap_share_words()?;
        let cap = self.state_cap_given()?;
        if cap == 0 {
            return None;
        }
        let (part, shares, rest) = self.model_share_terms()?;
        if part >= cap {
            return None;
        }
        Some(CapShare {
            words,
            _scope: rheon_core::cap_words::share_scope(part, shares, rest),
        })
    }

    /// Per-combo active feature indices for `ewridge`/`huber` feature sets, or
    /// all features for every other model.
    pub fn combo_features(&self) -> Vec<Vec<usize>> {
        let all: Vec<usize> = (0..self.k()).collect();
        match &self.model {
            ModelKind::EwRidge {
                feature_sets: Some(sets),
                ridge,
                ..
            } => {
                let nr = ridge.as_ref().map_or(1, |r| r.to_vec().len());
                sets.iter()
                    .flat_map(|(_, cols)| {
                        let idx: Vec<usize> = cols
                            .iter()
                            .filter_map(|c| self.features.iter().position(|f| f == c))
                            .collect();
                        std::iter::repeat_n(idx, nr)
                    })
                    .collect()
            }
            ModelKind::Huber {
                feature_sets: Some(sets),
                ..
            } => sets
                .iter()
                .map(|(_, cols)| {
                    cols.iter()
                        .filter_map(|c| self.features.iter().position(|f| f == c))
                        .collect()
                })
                .collect(),
            _ => vec![all; crate::stream::combos(self).len().max(1)],
        }
    }

    /// Parsed `robust_se_types` when explicitly requested, `None` when absent
    /// (`emit_robust_se` then emits `se_coef_hc0` alone, 2.0.0's column: the
    /// out-of-sample residual's meat, which `"hc0"` names on every spec).
    pub fn robust_se_types_parsed(&self) -> Option<Vec<RobustSeType>> {
        let words = self.robust_se_types.as_ref()?;
        let parsed: Vec<RobustSeType> = words
            .iter()
            .filter_map(|w| RobustSeType::from_name(w))
            .collect();
        Some(parsed)
    }

    /// Whether this spec emits the field for heteroskedasticity-consistent
    /// variant `kind`.
    pub fn emits_robust_se_type(&self, kind: RobustSeType) -> bool {
        if !self.emit_robust_se || !self.has_robust_se() {
            return false;
        }
        // Without `robust_se_types` the one column is 2.0.0's `se_coef_hc0`,
        // and `"hc0"` names that same quantity on every spec, the raw
        // out-of-sample residual's meat (HC3's numbers in the taxonomy); the
        // other member takes a name of its own, `se_coef_hc2`, written only
        // where it is asked for. So every 2.0.0 bank loads and writes its
        // columns as it did, and no name means two things (review 584,
        // M10-4).
        match self.robust_se_types_parsed() {
            None => kind == RobustSeType::Hc0,
            Some(ts) => ts.contains(&kind),
        }
    }

    /// Total bytes held in one group by the robust-SE sandwiches across all
    /// instances and slots.
    pub fn robust_se_bytes(&self) -> u64 {
        if !self.emit_robust_se || !self.has_robust_se() {
            return 0;
        }
        let k = self.k();
        let intercept = self.fit_intercept;
        let lags = self.robust_se_lags_or_default();
        let types = self.robust_se_types_parsed();
        let combos = self.combo_features();
        let m = self.m() as u64;
        let slot_bytes = rheon_core::Sandwich::state_bytes(k, intercept, lags, types.as_deref())
            .saturating_add(if self.robust_se_quantile().is_some() {
                rheon_core::Sandwich::quantile_density_bytes()
            } else {
                0
            })
            .saturating_add(if self.robust_se_bandwidth().is_some() {
                // The bucket sums on the clock: `M d + d²` numbers.
                rheon_core::ClockBuckets::bytes_for(
                    k + usize::from(intercept),
                    rheon_core::CLOCK_HAC_BUCKETS,
                )
            } else {
                0
            });
        let per_instance = slot_bytes
            .saturating_mul(m)
            .saturating_mul(combos.len() as u64);
        let instances = self.decays().map_or(1, |d| d.len()) as u64;
        per_instance.saturating_mul(instances)
    }

    /// Whether the robust-SE `max_state_bytes` budget is enforced for this
    /// spec: where the reader gave the cap. Whether a state is capped cannot
    /// depend on whether a key that sets something else is spelled out:
    /// `robust_se_types=["hc0"]`, the documented default, used to turn the
    /// cap on (review 584, P3-11). With no cap given, a sandwich past the
    /// default is said in a notice ([`Self::robust_se_cap_notices`]).
    fn enforces_robust_se_cap(&self) -> bool {
        self.emit_robust_se && self.has_robust_se() && self.state_cap_given().is_some()
    }

    /// Warning raised when the robust-SE state exceeds half of
    /// `max_state_bytes`, or, with no cap given, the default cap's bytes.
    pub fn robust_se_cap_notices(&self) -> Vec<String> {
        if !self.emit_robust_se || !self.has_robust_se() {
            return Vec::new();
        }
        let bytes = self.robust_se_bytes();
        if !self.enforces_robust_se_cap() {
            return if bytes > ROBUST_SE_MAX_STATE_BYTES {
                vec![format!(
                    "emit_robust_se holds {bytes} bytes in each group, past the \
                     {ROBUST_SE_MAX_STATE_BYTES} (256 KiB) a group's state is held to by \
                     default, and no max_state_bytes caps it. Give max_state_bytes to cap it, \
                     or lower robust_se_lags or the features."
                )]
            } else {
                Vec::new()
            };
        }
        let cap = self.state_cap();
        if cap == 0 {
            return Vec::new();
        }
        if bytes > cap / 2 && bytes <= cap {
            vec![format!(
                "emit_robust_se holds {bytes} bytes in each group, past half of max_state_bytes \
                 of {cap}. Raise max_state_bytes if you add features, lags or \
                 robust_se_types."
            )]
        } else {
            Vec::new()
        }
    }

    /// Validate `emit_robust_se`, `robust_se_lags`, `robust_se_types`, and
    /// their `max_state_bytes` budget.
    pub(super) fn check_robust_se(&self, no: &mut rheon_core::Refusals, predicts: bool) {
        let name = &self.name;
        if self.emit_robust_se && predicts && !self.has_robust_se() {
            let why = match &self.model {
                ModelKind::EwRidge {
                    constraints: Some(_),
                    ..
                }
                | ModelKind::Rls {
                    constraints: Some(_),
                    ..
                } => {
                    "under equality constraints the fit is the projection of the \
                     unconstrained one, so its covariance is the sandwich projected through \
                     the constraints (zero along them), which the sandwich does not form: \
                     its unprojected one read 39% above the constrained coefficients' spread \
                     on a slope; se_coef is the constrained fit's"
                }
                ModelKind::EwRidge { .. } => {
                    "a bounded ewridge fit's active constraints change with the \
                     data, so a least-squares sandwich does not hold for it"
                }
                ModelKind::Kalman { .. } => {
                    "its coefficients' covariance is its own posterior, which emit_se_coef \
                     reports"
                }
                ModelKind::Lasso { .. } => {
                    "it chooses its coefficients from the same rows, and a covariance that \
                     ignores the choice understates their error"
                }
                ModelKind::Huber { .. } => {
                    "its sandwich is the Huber norm's, clamp(e, ±c) over the bread of \
                     1{|e| <= c}, and a redescending norm's score and derivative are others"
                }
                ModelKind::Glm { .. } => {
                    "a generalized linear fit weighs each row by its family's variance, not as \
                     least squares does"
                }
                ModelKind::Expectile { .. } => {
                    "an expectile fit weighs each row by the side its residual falls on, not as \
                     least squares does"
                }
                ModelKind::Sgd { .. }
                | ModelKind::Pa { .. }
                | ModelKind::Ftrl { .. }
                | ModelKind::Fm(_) => "a gradient fit is not a weighted least-squares fit",
                _ => "it has no least-squares coefficients",
            };
            no.refuse(format!(
                "spec {name:?}: emit_robust_se needs a least-squares fit, as ewridge and rls \
                 have, but {} has none: {why}. Leave out emit_robust_se, or use one of those \
                 models.",
                self.model.kind_name()
            ));
        }
        let mut types_ok = true;
        if let Some(words) = &self.robust_se_types {
            if !self.emit_robust_se {
                types_ok = false;
                no.refuse(format!(
                    "spec {name:?}: robust_se_types applies only when emit_robust_se is on, but \
                     emit_robust_se is off. Turn on emit_robust_se, or leave out \
                     robust_se_types."
                ));
            }
            if words.is_empty() {
                types_ok = false;
                no.refuse(format!(
                    "spec {name:?}: robust_se_types must list at least one type from \"hc0\", \
                     \"hc2\" and \"cluster\", but it is empty. List the types to report, or leave out \
                     robust_se_types."
                ));
            }
            let mut seen = std::collections::HashSet::new();
            for w in words {
                if let Some(why) = retired_robust_se_type(w) {
                    types_ok = false;
                    no.refuse(format!(
                        "spec {name:?}: robust_se_types does not offer {w:?}: {why}. List \"hc0\" \
                         or \"hc2\" instead."
                    ));
                } else if RobustSeType::from_name(w).is_none() {
                    types_ok = false;
                    no.refuse(super::spec_words_refusal(
                        name,
                        "robust_se_types",
                        &ROBUST_SE_TYPES,
                        w,
                    ));
                } else if w == "hc2"
                    && matches!(
                        self.model,
                        ModelKind::Huber { .. } | ModelKind::Quantile { .. }
                    )
                {
                    types_ok = false;
                    no.refuse(format!(
                        "spec {name:?}: robust_se_types lists \"hc2\", which divides each \
                         residual by the fit's own error inflation, and {} keeps none. List \
                         \"hc0\", its M-estimator sandwich, or leave out robust_se_types.",
                        self.model.kind_name()
                    ));
                } else if w == "cluster" && self.session.is_none() {
                    types_ok = false;
                    no.refuse(format!(
                        "spec {name:?}: robust_se_types lists \"cluster\", whose clusters are \
                         the sessions, one after another, but session is not set. Set session \
                         to the column whose runs of one value are the clusters, or leave out \
                         \"cluster\"."
                    ));
                } else if !seen.insert(w.as_str()) {
                    types_ok = false;
                    no.refuse(format!(
                        "spec {name:?}: robust_se_types must list each type once, but it lists \
                         {w:?} more than once. Remove the repeats from robust_se_types."
                    ));
                }
            }
        }
        if self.enforces_robust_se_cap() {
            let cap = self.state_cap();
            if cap == 0 {
                no.refuse(format!(
                    "spec {name:?}: max_state_bytes must be above 0, but it is {cap}. Give the \
                     bytes a group's robust standard errors may hold, or leave it out."
                ));
            } else if types_ok {
                let lags = self.robust_se_lags_or_default();
                if lags <= rheon_core::lag_most(self.state_cap_given()) {
                    let bytes = self.robust_se_bytes();
                    if bytes > cap {
                        no.refuse(format!(
                            "spec {name:?}: emit_robust_se holds {bytes} bytes in each group, \
                             past max_state_bytes of {cap} (with {} features and {lags} lags). \
                             Lower robust_se_lags, request fewer robust_se_types, or raise \
                             max_state_bytes.",
                            self.k()
                        ));
                    }
                }
            }
        }
    }

    /// Validate the fixed-size floor of clocked-embargo calibration HAC rings
    /// against `max_state_bytes`.
    pub(super) fn check_calibration_clock_hac(&self, no: &mut rheon_core::Refusals) {
        if self.clock_ring_count() == 0 {
            return;
        }
        let cap = self.calibration_clock_cap_bytes();
        if cap > 0 {
            let n_slots = self.clock_ring_count().max(1);
            let fixed = self.clock_ring_fixed_bytes();
            if fixed > cap {
                let (what, holds, unit) = if self.diagnostic_clock_ring_count() == 0 {
                    (
                        "emit_calibration with a clocked embargo",
                        "holds",
                        "slot(s)",
                    )
                } else {
                    (
                        "the diagnostics under a horizon on the clock",
                        "hold",
                        "ring(s)",
                    )
                };
                no.refuse(format!(
                    "spec {:?}: {what} {holds} {fixed} fixed bytes a group across {n_slots} \
                     {unit}, past max_state_bytes of {cap}. Give horizon_rows, or raise \
                     max_state_bytes.",
                    self.name
                ));
            }
        }
    }

    /// The parts a group's settings size, together, against a cap given
    /// (review 584, X3-2): each was held to the whole cap alone, so three
    /// of them could hold three times it.
    pub(super) fn check_group_parts(&self, no: &mut rheon_core::Refusals) {
        let Some(cap) = self.state_cap_given() else {
            return;
        };
        let parts = self.settings_parts();
        let total = parts.iter().map(|&(_, b)| b).fold(0, u64::saturating_add);
        // The origin's bytes are a new bank's to refuse, which a load is
        // spared (`Self::window_origin_past_cap`).
        if parts.len() > 1 && total.saturating_sub(self.window_origin_counted()) > cap {
            let each: Vec<String> = parts
                .iter()
                .map(|(what, b)| format!("{what} {b}"))
                .collect();
            no.refuse(format!(
                "spec {:?}: the parts its settings size hold {total} bytes in each group ({}), \
                 past max_state_bytes of {cap}, which is the group's in all. Turn one of them \
                 off, lower its lags, window or rows, or raise max_state_bytes.",
                self.name,
                each.join(", ")
            ));
        }
    }

    /// The rows `max_held_rows` holds, at the most bytes a row takes,
    /// against the group's cap (review 584, task H): a part its settings
    /// size, refused at the call with its bytes, never as the rows go in.
    /// Under `embargo` the setting is new, so a spec that gives no
    /// `max_state_bytes` is held to the default; under `label_clock`, where
    /// rheon 2.0.0 took it with no byte cap, only to a cap the spec gives.
    pub(super) fn check_held_rows_part(&self, no: &mut rheon_core::Refusals) {
        let (Some(rows), Some(bytes)) = (self.max_held_rows, self.held_rows_part()) else {
            return;
        };
        // The bound is read from a model built for the spec at the probe's
        // cap (`stream::probe_cap`):
        // one that does not build gives no bound to hold the rows to
        // (review 2026-12-05, IMP-03). One that does not build under the
        // spec's own cap either is the model's own check's to name.
        if let Err(e) = crate::stream::outputs_per_instance(self)
            && crate::stream::first_model_builds(self)
        {
            no.refuse(format!(
                "spec {:?}: max_held_rows sizes the held rows by the width of a model's \
                 prediction, but no model of this spec builds under a cap of {} to read it \
                 ({e}). Change the model's settings so that it builds, or leave out \
                 max_held_rows.",
                self.name,
                crate::stream::probe_cap(self)
            ));
            return;
        }
        let given = self.state_cap_given();
        let Some(cap) = given.or_else(|| self.label_clock.is_none().then(|| self.state_cap()))
        else {
            return;
        };
        if cap == 0 || bytes <= cap {
            return;
        }
        let what = if given.is_some() {
            format!("max_state_bytes of {cap}")
        } else {
            format!("the default max_state_bytes of {cap}, which a spec gets when it sets none")
        };
        no.refuse(format!(
            "spec {:?}: max_held_rows = {rows} holds up to {bytes} bytes of rows in each group \
             until their labels are known, {} a row, past {what}, which is the group's in all. \
             Lower max_held_rows, or raise max_state_bytes to hold the rows \
             beside the model's state.",
            self.name,
            self.held_row_bytes_bound()
        ));
    }

    /// Validate top-level `Spec::max_state_bytes` placement across all model kinds.
    pub(super) fn check_max_state_bytes(&self, no: &mut rheon_core::Refusals) {
        let Some(_) = self.max_state_bytes else {
            return;
        };
        let name = &self.name;
        if self.model.model_max_state_bytes().is_some() {
            no.refuse(format!(
                "spec {name:?}: max_state_bytes is set both on the spec and inside model. Set \
                 max_state_bytes once."
            ));
            return;
        }
        // A count-held setting (`count_caps`) is a part the cap holds: the
        // notice that names it says to give the cap (review 2026-12-05,
        // IMP-05).
        if !self.model.takes_model_max_state_bytes()
            && !self.has_diagnostic_state_cap()
            && self.count_held_parts().is_empty()
        {
            if self.has_robust_se() {
                no.refuse(format!(
                    "spec {name:?}: max_state_bytes applies on {} only when emit_robust_se is \
                     on, but emit_robust_se is off. Turn on emit_robust_se, or leave out \
                     max_state_bytes.",
                    self.model.kind_name()
                ));
            } else {
                // Name what does bound the kind's state: a ring sized by its
                // own budget key, a warm-up's fixed ceiling, or the shape
                // alone (review 584, P3-19).
                let bound = match &self.model {
                    ModelKind::Lasso { .. }
                    | ModelKind::EwClass { .. }
                    | ModelKind::EwRidge { .. }
                    | ModelKind::EwCov { .. }
                    | ModelKind::Ar { .. }
                    | ModelKind::Spectral(_)
                    | ModelKind::VectorAr(_)
                        if self.model.window_parts().is_some_and(|(w, _)| w.is_some()) =>
                    {
                        "whose window's ring is bounded by window_budget"
                    }
                    ModelKind::Marginal { .. } => {
                        "whose rings are bounded by window_budget and bin_budget, and its bin \
                         refit by refit_budget"
                    }
                    ModelKind::Rcov { .. } if self.rcov_has_block() => {
                        "whose block is bounded by block_rows"
                    }
                    _ => "whose state has a fixed size for its parameters",
                };
                no.refuse(format!(
                    "spec {name:?}: max_state_bytes does not apply to {}, {bound}. Leave out \
                     max_state_bytes.",
                    self.model.kind_name()
                ));
            }
        }
    }

    /// How many of the fit's memories ([`Self::fit_memory`]: the instance's
    /// half-life but beside a window or a `kalman`) a diagnostic's memory is
    /// when its `*_half_life` is left out (task 221): 4 for the calibration,
    /// 1 for the others.
    ///
    /// The calibration's 4: a fit that forgets absorbs a miscalibration at
    /// its own pace, so a calibration read at the fit's memory is
    /// conservative. Measured beside `ewridge` at half-lives of 50 and 200
    /// (400 streams of 3,000 rows), Wald's statistic passed 5.99, its 5%
    /// value, on 0.3-0.6% of the rows of calibrated fits at 1x and on 0-0.3%
    /// at 4x; on a weak fit whose slope was 0.7, on 5% of rows at 1x and
    /// 42% at 4x (89% run once), and on one at 0.91, 2% and 4%. The breaks keep 1x: at 4x their `cusum`
    /// passed 1.96 on 0.03% of rows with no break (0.6% at 1x) and found an
    /// intercept break in 224 rows rather than 100, and `cusum_sq` a
    /// variance break in 36 rather than 20 -- a longer memory only slowed
    /// them. The specification tests keep 1x: they read the residuals'
    /// second moments, which a fit does not absorb, and passed their 5%
    /// values on 4.2-6.1% of no-break rows at 1x and 4x alike, finding what
    /// they look for on 98-100% of rows at either. So do the tails: Jarque
    /// and Bera's statistic passed 5.99 on 4.7-5.0% of the rows of Gaussian
    /// residuals at 1x, 4x and run once, and on every row of Student's t
    /// with 5 degrees of freedom at each. The influence's scale too: with
    /// one row in 200 planted at six spreads out and six off the line, its
    /// clean rows' 99.9th percentile read 0.29 at 1x and 4x, and the planted
    /// rows' median 1.19 and 1.18. The feature health keeps 1x for its
    /// fast memory, its slow one four times that: on docs/DATA-QUALITY.md's
    /// frozen feed (half-life 20) the held feature's spread ratio fell below
    /// 0.5 2.9 half-lives in at 1x and 14 at 4x, where `rls`'s slope passed
    /// 1 at 52.6; and a one-spread move read `|mean_shift| > 0.3` within 190
    /// rows at 1x (half-life 200) and never at 4x.
    pub fn memory_multiple(&self, key: &str) -> u32 {
        self.pins()
            .and_then(|p| p.memory_multiples.as_ref()?.get(key).copied())
            .unwrap_or_else(|| Self::memory_multiple_rule(key))
    }

    /// [`Self::memory_multiple`] where nothing is pinned.
    pub(crate) fn memory_multiple_rule(key: &str) -> u32 {
        if key == "calibration_half_life" { 4 } else { 1 }
    }

    /// The fit's own memory, which a diagnostic's default memory is a
    /// multiple of (task 232 (2); review round 6, A-2, A-3, B-4, G-4, F-5):
    /// the instance's decay `model`, but for two models whose fit forgets
    /// on another clock.
    ///
    /// - **Under `window_size`** the half-life whose exponential weights
    ///   have the window's Kish size. A window of `W` rows holds `W` rows of
    ///   Kish's size; weights `λ^i` hold `(1 + λ) / (1 − λ)`, so
    ///   `λ = (W − 1) / (W + 1)` and the half-life is
    ///   `ln 2 / ln((W + 1) / (W − 1))`, about `W / 2.885` (`W ln 2 / 2`).
    ///   Beside a decay `λ` as well, the window's weights `λ^i, i < W`, have
    ///   Kish's size `n = (1 + λ)(1 − λ^W) / ((1 − λ)(1 + λ^W))`, and the
    ///   half-life is the one whose weights have `n`. On a clock column the
    ///   window is `W` clock units and the rows' rate is unknown, so the
    ///   continuous form is taken: a decay rate `κ` (`ln 2` over the
    ///   half-life, 0 with none) cut at `W` has the Kish size of the rate
    ///   `κ / tanh(κ W / 2)`, which is `2 / W` with no decay -- a half-life
    ///   of `W ln 2 / 2` clock units.
    /// - **`kalman`** forgets its coefficients at `coef_half_life`, not at
    ///   the `half_life` its noise statistics read: the shortest finite one
    ///   where a list gives one per coefficient. A `q` given outright, or
    ///   every coefficient pinned (`inf`), leaves the instance's decay.
    pub fn fit_memory(&self, model: Decay) -> Decay {
        if let super::ModelKind::Kalman {
            coef_half_life: Some(list),
            ..
        } = &self.model
        {
            let h = list
                .to_vec()
                .into_iter()
                .filter(|h| h.is_finite() && *h > 0.0)
                .fold(f64::INFINITY, f64::min);
            if h.is_finite() {
                return Decay::Halflife(h);
            }
        }
        match self.memory_window() {
            Some(w) if w.is_finite() && w > 0.0 => {
                Decay::Halflife(window_half_life(w, model, self.clock.is_some()))
            }
            _ => model,
        }
    }

    /// The window a fit is read over, in clock units: a windowed model's
    /// `window_size`, and `expectile`'s `window_size`, or its `window_rows`
    /// where there is no clock column and a row is a unit. `None` for a fit
    /// with no window, and for `window_rows` on a clock, whose rows are no
    /// span of the clock.
    pub fn memory_window(&self) -> Option<f64> {
        match &self.model {
            super::ModelKind::Expectile {
                window_size,
                window_rows,
                ..
            }
            | super::ModelKind::Krls(super::KrlsSpec {
                window_size,
                window_rows,
                ..
            })
            | super::ModelKind::Isotonic {
                window_size,
                window_rows,
                ..
            }
            | super::ModelKind::KnnRegressor(super::KnnRegressorSpec {
                window_size,
                window_rows,
                ..
            })
            | super::ModelKind::KnnClassifier(super::KnnClassifierSpec {
                window_size,
                window_rows,
                ..
            }) => window_size.as_ref().map(Span::value).or_else(|| {
                window_rows
                    .filter(|_| self.clock.is_none())
                    .map(|n| n as f64)
            }),
            _ => self.model.window_parts().and_then(|(w, _)| w),
        }
    }

    /// How the fit absorbs a level in the target, which the windowed
    /// CUSUM's null share reads (task 232 (4); review round 7, A-1, A-3):
    /// the half-life of the decay it absorbs at and the window that decay
    /// is cut at, in clock units, `inf` for none
    /// ([`rheon_core::cusum_null_window`] takes the two).
    ///
    /// - **Under `window_size`**, the instance's decay and the window: the
    ///   fit's prediction is a mean over the window, weighted by the decay
    ///   inside it. Read as an exponential at the window's Kish half-life
    ///   ([`Self::fit_memory`]), the share of a window of 100 rows with no
    ///   decay read 1/2 where a rolling mean's is 0.703, and the CUSUM
    ///   spread 1.20 on 20 sets of 20 clean streams (1.19 at 400 rows);
    ///   beside a half-life of 200 the window of 100 spread 1.17 and the
    ///   one of 400 1.08. Over the window's share each reads 1.00-1.02.
    /// - **A `kalman` whose `coef_half_life` list gives each coefficient
    ///   its own**, the intercept's entry (the first): a level is absorbed
    ///   by the intercept's coefficient alone, and `inf` there pins it, so
    ///   it absorbs nothing and the share is 1. Read as the shortest entry,
    ///   `[inf, 30, 30]` divided a plain sum by 1/2 and the CUSUM spread
    ///   1.40 on clean streams, and `[30, 10, 10]` 1.29, where `[30, 30,
    ///   30]` read 1.03.
    /// - Otherwise the fit's own memory ([`Self::fit_memory`]) and no
    ///   window: a scalar `coef_half_life`, or `q` given, is the fit's.
    pub fn level_absorber(&self, model: Decay) -> (f64, f64) {
        if let super::ModelKind::Kalman {
            coef_half_life: Some(list),
            ..
        } = &self.model
        {
            let hs = list.to_vec();
            // The first entry is the intercept's only where there is one:
            // under `fit_intercept = false` it is the first slope's. That
            // spec never reads this, since only a fit with an intercept
            // takes the absorber ([`crate::checks::CheckCfg::of`]); without
            // one its CUSUM keeps the plain sum, and a test pins it there.
            if hs.len() > 1 {
                return (hs[0], f64::INFINITY);
            }
        }
        match self.memory_window() {
            Some(w) if w.is_finite() && w > 0.0 => (half_life_of(model), w),
            _ => (half_life_of(self.fit_memory(model)), f64::INFINITY),
        }
    }

    /// The memory a diagnostic's readiness reads (task 232 (1), task 234):
    /// the longest finite one the model keeps, since a fit with several is
    /// settled only once the longest has. That is the fit's own
    /// ([`Self::fit_memory`]) but for the models that keep a second:
    ///
    /// - **`holt`**, its trend's `trend_half_life` (default four times the
    ///   level's) unless `trend = False`, and a season's
    ///   `seasonal_half_life`. Settled on the level alone, its
    ///   CUSUM spread 2.7 and passed 3 on 28% of the 2,000 rows after the
    ///   diagnostics started on clean streams at a half-life of 200.
    /// - **`kalman`**, the longest of its finite `coef_half_life`s and the
    ///   `half_life` its standardization and noise statistics read.
    /// - **`ewridge`**, the long fit's `long_half_life` under
    ///   `session_shrink`; **`lasso`**, the `select_half_life` its choice of
    ///   `lambda` reads; **`huber`** and **`sgd`**, the Huber scale's
    ///   `huber_scale_half_life` (task 271).
    ///
    /// The instance's decay comes back as it was where it is the longest,
    /// so no platform's logarithm enters a `lam`'s readiness. `inf` where
    /// nothing forgets: such a stream never settles, and waits on the gates.
    pub fn ready_memory(&self, model: Decay) -> Decay {
        let fit = self.fit_memory(model);
        let mut longest = (half_life_of(fit), fit);
        let mut take = |h: f64| {
            if h.is_finite() && !(longest.0.is_finite() && h <= longest.0) {
                longest = (h, Decay::Halflife(h));
            }
        };
        match &self.model {
            super::ModelKind::Holt {
                trend_half_life,
                trend,
                seasonal_half_life,
                ..
            } => {
                if *trend != Some(false) {
                    take(
                        trend_half_life
                            .as_ref()
                            .map_or(half_life_of(model) * 4.0, Span::value),
                    );
                }
                // A season's values are learned once a season each, so a
                // diagnostic waits for them too (task 488).
                if let Some(h) = seasonal_half_life {
                    take(h.value());
                }
            }
            super::ModelKind::Kalman { coef_half_life, .. } => {
                take(half_life_of(model));
                for h in coef_half_life.iter().flat_map(|l| l.to_vec()) {
                    take(h);
                }
            }
            super::ModelKind::EwRidge {
                long_half_life: Some(h),
                ..
            }
            | super::ModelKind::Lasso {
                select_half_life: Some(h),
                ..
            }
            | super::ModelKind::Huber {
                huber_scale_half_life: Some(h),
                ..
            }
            | super::ModelKind::Sgd {
                huber_scale_half_life: Some(h),
                ..
            } => take(h.value()),
            _ => {}
        }
        longest.1
    }

    /// A diagnostic's default memory, `multiple` of the fit's own
    /// ([`Self::fit_memory`]) for the instance decaying by `model`, or its
    /// own half-life `memory` where given.
    pub fn diagnostic_decay_of(&self, memory: Option<&Span>, model: Decay, multiple: u32) -> Decay {
        Self::diagnostic_decay(memory, self.fit_memory(model), multiple)
    }

    /// A diagnostic's decay for the model instance decaying by `model`: its
    /// own half-life where given, else `multiple` of the instance's, `inf`
    /// staying `inf` (task 221). A `lam` decay's multiple of 4 is its fourth
    /// root, two square roots, which every libm rounds exactly.
    pub fn diagnostic_decay(memory: Option<&Span>, model: Decay, multiple: u32) -> Decay {
        if let Some(h) = memory {
            return Decay::Halflife(h.value());
        }
        match (model, multiple) {
            (_, 1) => model,
            (Decay::Halflife(h), m) => Decay::Halflife(h * f64::from(m)),
            (Decay::Lam(l), 4) => Decay::Lam(l.sqrt().sqrt()),
            (Decay::Lam(l), 2) => Decay::Lam(l.sqrt()),
            (Decay::Lam(l), m) => Decay::Lam(l.powf(1.0 / f64::from(m))),
        }
    }
}

/// The most Newey-West lags a horizon read from `embargo` gives (task 232
/// (14); review round 6, F-7): each lag costs a slot a sum of `(k + 1)²`
/// numbers in `se_coef_hac`'s sandwich and Breusch and Pagan's, 16 in
/// RESET's, 4 in the calibration's and 2 in each CUSUM's, so an embargo of
/// 5,000 rows asked 40 MB a slot. 64 lags cover a horizon of 32 rows at
/// twice it; a spec that wants more gives `horizon_rows`, or
/// `robust_se_lags` for `se_coef_hac`'s alone, and a notice says so.
pub const NW_LAG_CAP: usize = 64;

/// A decay's half-life in clock units, `inf` for none: a `lam`'s by its
/// logarithm, which is compared and never kept.
pub(crate) fn half_life_of(d: Decay) -> f64 {
    match d {
        Decay::Halflife(h) => h,
        Decay::Lam(l) if l < 1.0 => std::f64::consts::LN_2 / -l.ln(),
        Decay::Lam(_) => f64::INFINITY,
    }
}

/// The half-life whose exponential weights have the Kish size of a window
/// of `w` -- rows, or clock units on a clock (`clocked`) -- under the
/// decay `model` ([`Spec::fit_memory`] has the formulas).
pub(crate) fn window_half_life(w: f64, model: Decay, clocked: bool) -> f64 {
    let ln2 = std::f64::consts::LN_2;
    // The decay rate per clock unit, 0 for none.
    let kappa = match model {
        Decay::Halflife(h) if h.is_finite() && h > 0.0 => ln2 / h,
        Decay::Lam(l) if l > 0.0 && l < 1.0 => -l.ln(),
        _ => 0.0,
    };
    if !clocked {
        // A window of `w` rows: Kish's size of its weights, exactly.
        let n = if kappa == 0.0 {
            w
        } else {
            let lam = (-kappa).exp();
            let lw = lam.powf(w);
            (1.0 + lam) * (1.0 - lw) / ((1.0 - lam) * (1.0 + lw))
        };
        if n > 1.0 {
            return ln2 / ((n + 1.0) / (n - 1.0)).ln();
        }
    }
    // The continuous form: the rate whose weights have the window's Kish
    // size, `κ / tanh(κ w / 2)`, `2 / w` with no decay.
    let rate = if kappa == 0.0 {
        2.0 / w
    } else {
        kappa / (kappa * w / 2.0).tanh()
    };
    ln2 / rate
}

/// Why a spelling of the HC taxonomy that `robust_se_types` does not offer
/// is not offered (review 584, M10-4, M10-5), `None` for any other word.
fn retired_robust_se_type(w: &str) -> Option<&'static str> {
    match w {
        "hc3" => Some(
            "the out-of-sample residual is the in-sample one over 1 - h, so HC3's sandwich is \
             se_coef_hc0, which \"hc0\" names",
        ),
        "hc1" => Some(
            "it scales the in-sample meat by n / (n - p), and under decay the in-sample meat reads \
             low by about 3p / n_kish (0.83 of the coefficients' variance at a half-life of 20 \
             rows): \"hc2\" divides each residual by the fit's own error inflation, which is \
             unbiased",
        ),
        _ => None,
    }
}

/// A share open on this thread ([`Spec::cap_share`]): the words that
/// account for it, and the scope the cap's writer reads it from.
pub struct CapShare {
    words: String,
    _scope: rheon_core::cap_words::ShareScope,
}

impl CapShare {
    /// `msg` as written under the share: each line the writer reworded
    /// ends with the account of the share (` (max_state_bytes of 1048576,
    /// shared by ...).`), and the writer's marks are gone.
    pub fn finish(&self, msg: &str) -> String {
        let line = |l: &str| -> String {
            let (plain, marked) = rheon_core::cap_words::strip_marks(l);
            if marked && !plain.contains(&self.words) {
                format!("{} ({}).", plain.trim_end_matches('.'), self.words)
            } else {
                plain
            }
        };
        if msg.contains('\n') {
            msg.lines().map(line).collect::<Vec<_>>().join("\n")
        } else {
            line(msg)
        }
    }
}

/// `msg` finished under `share`, or as it is where none is open.
pub fn finish_cap_refusal(share: &Option<CapShare>, msg: String) -> String {
    match share {
        Some(s) => s.finish(&msg),
        None => msg,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Kish's size of a set of weights.
    fn kish(w: impl Iterator<Item = f64> + Clone) -> f64 {
        let s: f64 = w.clone().sum();
        s * s / w.map(|v| v * v).sum::<f64>()
    }

    /// The half-life a window resolves to has the window's Kish size, by
    /// the weights summed one by one: `W` rows, the decayed weights cut at
    /// `W` rows, and on a clock the continuous weights cut at `W` units.
    #[test]
    fn a_windows_half_life_has_its_kish_size() {
        let inf = Decay::Halflife(f64::INFINITY);
        for w in [12.0, 100.0, 500.0] {
            let h = window_half_life(w, inf, false);
            let lam = 0.5f64.powf(1.0 / h);
            let n = kish((0..200_000).map(|i| lam.powi(i)));
            assert!((n - w).abs() < 1e-6 * w, "{w}: {n}");
            let clocked = window_half_life(w, inf, true);
            assert!((clocked - w * std::f64::consts::LN_2 / 2.0).abs() < 1e-12 * w);
        }
        let (w, h) = (300.0, 100.0);
        let lam = 0.5f64.powf(1.0 / h);
        let want = kish((0..300).map(|i| lam.powi(i)));
        let got = window_half_life(w, Decay::Halflife(h), false);
        let mu = 0.5f64.powf(1.0 / got);
        let n = kish((0..200_000).map(|i| mu.powi(i)));
        assert!((n - want).abs() < 1e-6 * want, "{n} vs {want}");
        // On a clock: a rate's weights `e^(−κt)` on a fine grid, cut at `w`.
        let dt = 1e-3;
        let kappa = std::f64::consts::LN_2 / h;
        let cut = kish((0..(w / dt) as usize).map(|i| (-kappa * i as f64 * dt).exp())) * dt;
        let got = window_half_life(w, Decay::Halflife(h), true);
        let rate = std::f64::consts::LN_2 / got;
        let full =
            kish((0..(40.0 * got / dt) as usize).map(|i| (-rate * i as f64 * dt).exp())) * dt;
        assert!((cut - full).abs() < 1e-3 * cut, "{cut} vs {full}");
    }

    fn spec(model: &str) -> Spec {
        let json = format!(
            r#"{{"name": "m", "model": {model}, "targets": ["y"], "features": ["a", "b"]}}"#
        );
        serde_json::from_str(&json).unwrap()
    }

    /// The CUSUM's null share reads how the fit absorbs a level (review
    /// round 7, A-1, A-3): a `kalman` list's intercept entry -- `inf`
    /// where the intercept is pinned, whatever the slopes forget at --
    /// the instance's decay and the window under `window_size`, not the
    /// window's Kish half-life, and the fit's own memory beside a scalar,
    /// a `q` or any other model.
    #[test]
    fn the_level_absorber_is_the_intercepts() {
        let (inf, h) = (f64::INFINITY, Decay::Halflife(20.0));
        let level = |model: &str, decay: Decay| spec(model).level_absorber(decay);
        let list = r#"{"type": "kalman", "coef_half_life": [30.0, 10.0, 10.0]}"#;
        assert_eq!(level(list, h), (30.0, inf));
        assert_eq!(spec(list).fit_memory(h), Decay::Halflife(10.0));
        let pinned = r#"{"type": "kalman", "coef_half_life": ["inf", 30.0, 30.0]}"#;
        assert_eq!(level(pinned, h), (inf, inf));
        assert_eq!(spec(pinned).fit_memory(h), Decay::Halflife(30.0));
        let scalar = r#"{"type": "kalman", "coef_half_life": 50.0}"#;
        assert_eq!(level(scalar, h), (50.0, inf));
        let one = r#"{"type": "kalman", "coef_half_life": [50.0]}"#;
        assert_eq!(level(one, h), (50.0, inf));
        let q = r#"{"type": "kalman", "q": [0.01, 0.01, 0.01]}"#;
        assert_eq!(level(q, h), (20.0, inf));
        let plain = r#"{"type": "ewridge"}"#;
        assert_eq!(level(plain, h), (20.0, inf));
        assert_eq!(level(plain, Decay::Lam(0.5)), (1.0, inf));
        let windowed = r#"{"type": "ewridge", "window_size": 100.0}"#;
        assert_eq!(level(windowed, h), (20.0, 100.0));
        assert_eq!(level(windowed, Decay::Halflife(inf)), (inf, 100.0));
        assert_ne!(spec(windowed).fit_memory(h), h);
        let lasso = r#"{"type": "lasso", "penalties": [0.1], "window_size": 40.0}"#;
        assert_eq!(level(lasso, h), (20.0, 40.0));
    }

    /// Readiness reads the longest finite memory the model keeps (task
    /// 234): `holt`'s trend, four times its level's by default, the
    /// longest of `kalman`'s coefficient memories and its `half_life`,
    /// `ewridge`'s `long_half_life`, `lasso`'s `select_half_life`; a `lam`
    /// that is the longest comes back as it was, and a stream that forgets
    /// nothing reads `inf`.
    #[test]
    fn readiness_reads_the_longest_memory_the_model_keeps() {
        let h = Decay::Halflife(20.0);
        let ready = |model: &str, decay: Decay| spec(model).ready_memory(decay);
        let holt = r#"{"type": "holt"}"#;
        assert_eq!(ready(holt, h), Decay::Halflife(80.0));
        let short = r#"{"type": "holt", "trend_half_life": 5.0}"#;
        assert_eq!(ready(short, h), h);
        let flat = r#"{"type": "holt", "trend": false}"#;
        assert_eq!(ready(flat, h), h);
        let pinned = r#"{"type": "holt", "trend_half_life": "inf"}"#;
        assert_eq!(ready(pinned, h), h);
        // A `lam` whose trend is longer reads the trend, in clock units.
        assert_eq!(ready(holt, Decay::Lam(0.5)), Decay::Halflife(4.0));
        assert_eq!(ready(short, Decay::Lam(0.5)), Decay::Halflife(5.0));
        let shorter = r#"{"type": "holt", "trend_half_life": 0.5}"#;
        assert_eq!(ready(shorter, Decay::Lam(0.5)), Decay::Lam(0.5));
        assert_eq!(ready(holt, Decay::Lam(1.0)), Decay::Lam(1.0));
        let kalman = r#"{"type": "kalman", "coef_half_life": [10.0, 60.0, 10.0]}"#;
        assert_eq!(ready(kalman, h), Decay::Halflife(60.0));
        let kalman = r#"{"type": "kalman", "coef_half_life": [10.0, "inf", 10.0]}"#;
        assert_eq!(ready(kalman, h), h);
        assert_eq!(
            ready(kalman, Decay::Lam(1.0)),
            Decay::Halflife(10.0),
            "the coefficients forget where the standardization does not"
        );
        let long = r#"{"type": "ewridge", "session_shrink": 0.5, "long_half_life": 70.0}"#;
        assert_eq!(ready(long, h), Decay::Halflife(70.0));
        let select = r#"{"type": "lasso", "penalties": [0.1], "select_half_life": 90.0}"#;
        assert_eq!(ready(select, h), Decay::Halflife(90.0));
        let plain = r#"{"type": "ewridge"}"#;
        assert_eq!(ready(plain, h), h);
        assert_eq!(ready(plain, Decay::Lam(0.9)), Decay::Lam(0.9));
        assert_eq!(half_life_of(Decay::Lam(0.5)), 1.0);
        assert_eq!(half_life_of(Decay::Lam(1.0)), f64::INFINITY);
    }

    /// `se_coef_hac`'s lags default to the rule every diagnostic under a
    /// horizon shares, twice the horizon in rows, `2 · ceil(embargo)` on a
    /// spec with no clock column: an embargo of 2.5 is a horizon of 3 rows
    /// and 6 lags, where `ceil(2 · 2.5)` read 5, one fewer than the
    /// calibration, Breusch and Pagan and RESET take beside it. Given
    /// lags stay as given, and a horizon past the cap is capped alike.
    #[test]
    fn the_hac_lags_default_to_the_shared_rule() {
        let robust = |extra: &str| {
            let json = format!(
                r#"{{"name": "m", "model": {{"type": "ewridge"}}, "targets": ["y"],
                    "features": ["a"], "half_life": 10, "emit_robust_se": true{extra}}}"#
            );
            serde_json::from_str::<Spec>(&json).unwrap()
        };
        for (embargo, horizon) in [(2.5, 3), (0.3, 1), (4.0, 4), (31.5, 32), (40.2, 41)] {
            let s = robust(&format!(r#", "embargo": {embargo}"#));
            assert_eq!(s.horizon(), horizon, "embargo {embargo}");
            assert_eq!(
                s.robust_se_lags_or_default(),
                s.nw_lags(),
                "embargo {embargo}"
            );
            assert_eq!(
                s.robust_se_lags_or_default(),
                (2 * horizon).min(NW_LAG_CAP),
                "embargo {embargo}"
            );
        }
        let s = robust(r#", "embargo": 2.5, "robust_se_lags": 5"#);
        assert_eq!(s.robust_se_lags_or_default(), 5);
        let s = robust(r#", "embargo": 2.5, "horizon_rows": 40"#);
        assert_eq!(s.robust_se_lags_or_default(), 80);
        assert_eq!(robust("").robust_se_lags_or_default(), 0);
        let s = robust(r#", "embargo": 2.5, "clock": "t", "gap_cap": 10"#);
        assert_eq!(s.robust_se_lags_or_default(), 0);
    }
}

#[cfg(test)]
#[path = "cap_words_tests.rs"]
mod cap_words_tests;
