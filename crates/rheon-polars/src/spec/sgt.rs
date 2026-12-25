//! Stochastic gradient tree specs (`sgt_classifier` and `sgt_regressor`):
//! their settings, validation, and `rheon-core` config builders.

use rheon_core::{Refusals, SgtClassifierCfg, SgtRegressorCfg};
use serde::{Deserialize, Serialize};

use super::tree::de_htr_radius;
use super::{ModelKind, Spec};

/// Settings for an online stochastic gradient tree classifier
/// (`rheon_core::SgtClassifier`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SgtClassifierSpec {
    /// Ordered class labels the label column takes.
    pub classes: Vec<String>,
    /// Significance level of the split and update test in `(0, 1)` (default `1e-7`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<f64>,
    /// Rows a leaf takes between split attempts, by Kish's count (default `200`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grace_period: Option<f64>,
    /// The root leaf's starting raw score (default `0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub init_pred: Option<f64>,
    /// Optional maximum tree depth (`>= 1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_depth: Option<usize>,
    /// The Newton step's L2 penalty (default `0.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda_value: Option<f64>,
    /// The split penalty, per effective row of the leaf and, for the
    /// regressor, in its gradient variance (default `1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gamma: Option<f64>,
    /// The root's quantization bin width (`None` or `"auto"`: each
    /// feature's spread sets it).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_htr_radius"
    )]
    pub radius: Option<f64>,
    /// Share of a feature's standard deviation a child's bin width takes (default `0.25`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub std_prop: Option<f64>,
    /// Most quantization bins a feature keeps at an active leaf (default `32`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_bins: Option<usize>,
    /// Per-group packed state cap in bytes (default 256 KB, at most the run's max_total_bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
}

/// Settings for an online stochastic gradient tree regressor
/// (`rheon_core::SgtRegressor`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SgtRegressorSpec {
    /// Significance level of the split and update test in `(0, 1)` (default `1e-7`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<f64>,
    /// Rows a leaf takes between split attempts, by Kish's count (default `200`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grace_period: Option<f64>,
    /// The root leaf's starting prediction (`None`: its rows' weighted mean
    /// until it splits).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub init_pred: Option<f64>,
    /// Optional maximum tree depth (`>= 1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_depth: Option<usize>,
    /// The Newton step's L2 penalty (default `0.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda_value: Option<f64>,
    /// The split penalty, per effective row of the leaf and, for the
    /// regressor, in its gradient variance (default `1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gamma: Option<f64>,
    /// The root's quantization bin width (`None` or `"auto"`: each
    /// feature's spread sets it).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_htr_radius"
    )]
    pub radius: Option<f64>,
    /// Share of a feature's standard deviation a child's bin width takes (default `0.25`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub std_prop: Option<f64>,
    /// Most quantization bins a feature keeps at an active leaf (default `32`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_bins: Option<usize>,
    /// Per-group packed state cap in bytes (default 256 KB, at most the run's max_total_bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
}

/// Build and validate an [`SgtClassifierCfg`] from a spec.
pub fn sgt_classifier_cfg(spec: &Spec) -> Result<SgtClassifierCfg, String> {
    let ModelKind::SgtClassifier(t) = &spec.model else {
        return Err(format!(
            "sgt_classifier_cfg: spec {:?} is a {} spec, not an sgt_classifier spec. Pass an \
             sgt_classifier spec.",
            spec.name,
            spec.model.kind_name()
        ));
    };
    let d = SgtClassifierCfg::default();
    let cfg = SgtClassifierCfg {
        n_features: spec.k(),
        n_classes: t.classes.len(),
        delta: t.delta.unwrap_or(d.delta),
        grace_period: t.grace_period.unwrap_or(d.grace_period),
        init_pred: t.init_pred.unwrap_or(d.init_pred),
        max_depth: t.max_depth,
        lambda_value: t.lambda_value.unwrap_or(d.lambda_value),
        gamma: t.gamma.unwrap_or(d.gamma),
        radius: t.radius,
        std_prop: t.std_prop.unwrap_or(d.std_prop),
        max_bins: t.max_bins.unwrap_or(d.max_bins),
        min_weight: spec.min_periods_or_default(),
        max_state_bytes: spec.model_state_cap(),
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Build and validate an [`SgtRegressorCfg`] from a spec.
pub fn sgt_regressor_cfg(spec: &Spec) -> Result<SgtRegressorCfg, String> {
    let ModelKind::SgtRegressor(t) = &spec.model else {
        return Err(format!(
            "sgt_regressor_cfg: spec {:?} is a {} spec, not an sgt_regressor spec. Pass an \
             sgt_regressor spec.",
            spec.name,
            spec.model.kind_name()
        ));
    };
    let d = SgtRegressorCfg::default();
    let cfg = SgtRegressorCfg {
        n_features: spec.k(),
        n_targets: spec.m(),
        delta: t.delta.unwrap_or(d.delta),
        grace_period: t.grace_period.unwrap_or(d.grace_period),
        init_pred: t.init_pred,
        max_depth: t.max_depth,
        lambda_value: t.lambda_value.unwrap_or(d.lambda_value),
        gamma: t.gamma.unwrap_or(d.gamma),
        radius: t.radius,
        std_prop: t.std_prop.unwrap_or(d.std_prop),
        max_bins: t.max_bins.unwrap_or(d.max_bins),
        min_weight: spec.min_periods_or_default(),
        max_state_bytes: spec.model_state_cap(),
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Spec-level validation for `sgt_classifier`.
pub(super) fn validate_sgt_classifier(
    spec: &Spec,
    t: &SgtClassifierSpec,
    decay_key: &str,
    no: &mut Refusals,
) {
    super::wired_trees::refuse_decay(
        spec,
        "sgt_classifier",
        super::wired_trees::SGT_ACCUMULATES,
        decay_key,
        no,
    );
    if super::wired_trees::check_classes(spec, "sgt_classifier", &t.classes, no) {
        no.take(
            sgt_classifier_cfg(spec)
                .map(|_| ())
                .map_err(|e| super::wired_trees::prefix_lines(&spec.name, "sgt_classifier: ", e)),
        );
    }
}

/// Spec-level validation for `sgt_regressor`.
pub(super) fn validate_sgt_regressor(spec: &Spec, decay_key: &str, no: &mut Refusals) {
    super::wired_trees::refuse_decay(
        spec,
        "sgt_regressor",
        super::wired_trees::SGT_ACCUMULATES,
        decay_key,
        no,
    );
    no.take(
        sgt_regressor_cfg(spec)
            .map(|_| ())
            .map_err(|e| super::wired_trees::prefix_lines(&spec.name, "sgt_regressor: ", e)),
    );
}
