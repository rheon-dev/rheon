//! Adaptive model rules spec (`amrules`): its settings, validation, and
//! `rheon-core` config builder.

use rheon_core::{AmRulesCfg, Refusals, RegLeafPrediction};
use serde::{Deserialize, Serialize};

use super::hat::{leaf_model_of, reg_leaf_prediction_of};
use super::tree::de_htr_radius;
use super::{ModelKind, Num, Spec};

/// Settings for online adaptive model rules (`rheon_core::AmRules`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AmRulesSpec {
    /// Weight a rule takes between expansion attempts (default `200`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_min: Option<f64>,
    /// Hoeffding bound's error probability in `(0, 1)` (default `1e-7`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<f64>,
    /// Tie-breaking threshold (default `0.05`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tau: Option<f64>,
    /// A rule's prediction: `"adaptive"` (default), `"model"`, or `"mean"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pred_type: Option<String>,
    /// A rule's linear model: `"perceptron"` (default) or `"ridge"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pred_model: Option<String>,
    /// The perceptron's learning rate (default `0.01`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pred_learning_rate: Option<f64>,
    /// The perceptron's L2 weight decay (default `0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pred_l2: Option<f64>,
    /// The ridge model's penalty (default `1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pred_ridge: Option<f64>,
    /// Standardize the linear model's features and target (default `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pred_standardize: Option<bool>,
    /// `"adaptive"`'s fading factor for each predictor's absolute error (default `0.95`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fading_factor: Option<f64>,
    /// Least weight on each side of a candidate literal (default `5`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_samples_split: Option<f64>,
    /// Quantization bin width, or `None` / `"auto"` for each feature's spread.
    #[serde(
        default,
        deserialize_with = "de_htr_radius",
        skip_serializing_if = "Option::is_none"
    )]
    pub radius: Option<f64>,
    /// Most quantization bins a feature keeps (default `32`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_slots: Option<usize>,
    /// Confidence of each rule's drift detector in `[0, 1)`; `0` detects
    /// nothing, so no rule is pruned (default `0.002`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adwin_delta: Option<f64>,
    /// The anomaly score below which a row teaches no rule; `-inf` skips
    /// none (default `-ln(1 + e^0.75)`). A [`Num`], since JSON writes
    /// `-inf` as the string `"-inf"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anomaly_threshold: Option<Num>,
    /// Weight a rule takes before it skips anomalies (default `30`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub m_min: Option<f64>,
    /// First matching rule (`true`, default) or the mean of every match.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ordered_rule_set: Option<bool>,
    /// Most rules a target keeps besides its default rule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_rules: Option<usize>,
    /// Per-group packed state cap in bytes (default 256 KB, at most the run's max_total_bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
    /// Emit `n_dropped_<target>` (`Int64`): each target's rules dropped on a drift before the row. Default `false`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub emit_n_dropped: bool,
}

/// Build and validate an [`AmRulesCfg`] from a spec.
pub fn amrules_cfg(spec: &Spec) -> Result<AmRulesCfg, String> {
    let ModelKind::AmRules(t) = &spec.model else {
        return Err(format!(
            "amrules_cfg: spec {:?} is a {} spec, not an amrules spec. Pass an amrules spec.",
            spec.name,
            spec.model.kind_name()
        ));
    };
    let d = AmRulesCfg::default();
    let words = |e: String| {
        e.replace("leaf_prediction", "pred_type")
            .replace("leaf_model", "pred_model")
    };
    let mut pred_model = leaf_model_of(
        t.pred_model.as_deref(),
        t.pred_learning_rate,
        t.pred_l2,
        t.pred_ridge,
        t.pred_standardize,
        t.fading_factor,
    )
    .map_err(words)?;
    pred_model.leaf_selector_decay = t.fading_factor.unwrap_or(d.pred_model.leaf_selector_decay);
    let cfg = AmRulesCfg {
        emit_n_dropped: t.emit_n_dropped,
        n_features: spec.k(),
        n_targets: spec.m(),
        n_min: t.n_min.unwrap_or(d.n_min),
        delta: t.delta.unwrap_or(d.delta),
        tau: t.tau.unwrap_or(d.tau),
        pred_type: reg_leaf_prediction_of(t.pred_type.as_deref(), RegLeafPrediction::Adaptive)
            .map_err(words)?,
        pred_model,
        min_samples_split: t.min_samples_split.unwrap_or(d.min_samples_split),
        radius: t.radius,
        max_slots: t.max_slots.unwrap_or(d.max_slots),
        // A confidence of 0 is the limit of a detector that never fires.
        adwin_delta: match t.adwin_delta {
            None => d.adwin_delta,
            Some(0.0) => None,
            Some(v) => Some(v),
        },
        adwin_max_width: d.adwin_max_width,
        // No score is below -inf: the limit of a filter that skips nothing.
        anomaly_threshold: match t.anomaly_threshold {
            None => d.anomaly_threshold,
            Some(Num(v)) if v == f64::NEG_INFINITY => None,
            Some(Num(v)) => Some(v),
        },
        m_min: t.m_min.unwrap_or(d.m_min),
        ordered_rule_set: t.ordered_rule_set.unwrap_or(d.ordered_rule_set),
        max_rules: t.max_rules,
        min_weight: spec.min_periods_or_default(),
        max_state_bytes: spec.model_state_cap(),
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Spec-level validation for `amrules`.
pub(super) fn validate_amrules(spec: &Spec, decay_key: &str, no: &mut Refusals) {
    super::wired_trees::refuse_decay(
        spec,
        "amrules",
        super::wired_trees::RULES_FORGET_BY_DETECTORS,
        decay_key,
        no,
    );
    no.take(
        amrules_cfg(spec)
            .map(|_| ())
            .map_err(|e| super::wired_trees::prefix_lines(&spec.name, "amrules: ", e)),
    );
}
