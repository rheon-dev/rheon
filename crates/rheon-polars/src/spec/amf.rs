//! Aggregated Mondrian forest specs (`amf_classifier` and `amf_regressor`):
//! their settings, validation, and `rheon-core` config builders.

use std::collections::HashSet;

use rheon_core::{AmfClassifierCfg, AmfRegressorCfg, AmfStepScale, Refusals};
use serde::{Deserialize, Serialize};

use super::{ModelKind, Spec, columns_counted};

/// Settings for an online aggregated Mondrian forest classifier
/// (`rheon_core::AmfClassifier`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AmfClassifierSpec {
    /// Ordered class labels the label column takes.
    pub classes: Vec<String>,
    /// Number of Mondrian trees in the forest (default `10`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_estimators: Option<usize>,
    /// Step of the exponential weights over the prunings (default `1.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<f64>,
    /// Average over every pruning of each tree (default `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub use_aggregation: Option<bool>,
    /// Dirichlet prior on each node's class counts (default `0.5`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dirichlet: Option<f64>,
    /// Split a node that has seen one class only (default `false`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_pure: Option<bool>,
    /// The most nodes a tree keeps (`>= 1`); the cap's budget otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_nodes: Option<usize>,
    /// Seed of the cuts' draws (default `0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Per-group packed state cap in bytes (default 256 KB, at most the run's max_total_bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
}

/// Settings for an online aggregated Mondrian forest regressor
/// (`rheon_core::AmfRegressor`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AmfRegressorSpec {
    /// Number of Mondrian trees per target (default `10`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_estimators: Option<usize>,
    /// Step of the exponential weights over the prunings (default `1.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<f64>,
    /// What the squared loss is divided by before `step` multiplies it:
    /// `"residual"` (default), `"target"` or `"absolute"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_scale: Option<String>,
    /// Average over every pruning of each tree (default `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub use_aggregation: Option<bool>,
    /// The most nodes a tree keeps (`>= 1`); the cap's budget otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_nodes: Option<usize>,
    /// Seed of the cuts' draws (default `0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Per-group packed state cap in bytes (default 256 KB, at most the run's max_total_bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
}

/// Parse `step_scale`.
pub fn amf_step_scale_of(word: Option<&str>) -> Result<AmfStepScale, String> {
    match word {
        None | Some("residual") => Ok(AmfStepScale::Residual),
        Some("target") => Ok(AmfStepScale::Target),
        Some("absolute") => Ok(AmfStepScale::Absolute),
        Some(other) => Err(format!(
            "amf_regressor: step_scale must be \"residual\", \"target\" or \"absolute\", but it \
             is {other:?}. Use one of those words."
        )),
    }
}

/// Build and validate an [`AmfClassifierCfg`] from a spec, for the group
/// whose Philox coordinate is `group_hash`.
pub fn amf_classifier_cfg(
    spec: &Spec,
    group_hash: u64,
    slot: u64,
) -> Result<AmfClassifierCfg, String> {
    let ModelKind::AmfClassifier(t) = &spec.model else {
        return Err(format!(
            "amf_classifier_cfg: spec {:?} is a {} spec, not an amf_classifier spec. Pass an \
             amf_classifier spec.",
            spec.name,
            spec.model.kind_name()
        ));
    };
    let d = AmfClassifierCfg::default();
    let cfg = AmfClassifierCfg {
        n_features: spec.k(),
        n_classes: t.classes.len(),
        n_estimators: t.n_estimators.unwrap_or(d.n_estimators),
        step: t.step.unwrap_or(d.step),
        use_aggregation: t.use_aggregation.unwrap_or(d.use_aggregation),
        dirichlet: t.dirichlet.unwrap_or(d.dirichlet),
        split_pure: t.split_pure.unwrap_or(d.split_pure),
        max_nodes: t.max_nodes,
        min_weight: spec.min_periods_or_default(),
        max_state_bytes: spec.model_state_cap(),
        seed: t.seed.unwrap_or(d.seed),
        group_hash,
        slot,
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Build and validate an [`AmfRegressorCfg`] from a spec, for the group
/// whose Philox coordinate is `group_hash`.
pub fn amf_regressor_cfg(
    spec: &Spec,
    group_hash: u64,
    slot: u64,
) -> Result<AmfRegressorCfg, String> {
    let ModelKind::AmfRegressor(t) = &spec.model else {
        return Err(format!(
            "amf_regressor_cfg: spec {:?} is a {} spec, not an amf_regressor spec. Pass an \
             amf_regressor spec.",
            spec.name,
            spec.model.kind_name()
        ));
    };
    let d = AmfRegressorCfg::default();
    let cfg = AmfRegressorCfg {
        n_features: spec.k(),
        n_targets: spec.m(),
        n_estimators: t.n_estimators.unwrap_or(d.n_estimators),
        step: t.step.unwrap_or(d.step),
        step_scale: amf_step_scale_of(t.step_scale.as_deref())?,
        use_aggregation: t.use_aggregation.unwrap_or(d.use_aggregation),
        max_nodes: t.max_nodes,
        min_weight: spec.min_periods_or_default(),
        max_state_bytes: spec.model_state_cap(),
        seed: t.seed.unwrap_or(d.seed),
        group_hash,
        slot,
    };
    cfg.validate()?;
    Ok(cfg)
}

fn prefix_lines(name: &str, prefix: &str, err: String) -> String {
    err.lines()
        .map(|l| format!("spec {name:?}: {}", l.trim_start_matches(prefix)))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The decay keys a forest that weighs every row alike refuses.
fn refuse_decay(spec: &Spec, kind: &str, decay_key: &str, no: &mut Refusals) {
    if spec.half_life.is_some() || spec.lam.is_some() {
        no.refuse(format!(
            "spec {:?}: {decay_key} does not apply to {kind}, whose trees and weights over \
             their prunings accumulate every row alike, without exponential decay. Leave \
             {decay_key} out.",
            spec.name
        ));
    }
}

/// Spec-level validation for `amf_classifier`.
pub(super) fn validate_amf_classifier(
    spec: &Spec,
    t: &AmfClassifierSpec,
    decay_key: &str,
    no: &mut Refusals,
) {
    refuse_decay(spec, "amf_classifier", decay_key, no);
    if spec.targets.len() != 1 {
        no.refuse(format!(
            "spec {:?}: amf_classifier reads one target, the column of classes, but targets \
             names {}. Set targets to that column alone.",
            spec.name,
            columns_counted(spec.targets.len())
        ));
    }
    let bad_classes = t.classes.len() < 2;
    if bad_classes {
        no.refuse(format!(
            "spec {:?}: classes must list at least 2 classes, but it lists {}. List every class \
             the column of classes holds in classes.",
            spec.name,
            t.classes.len()
        ));
    }
    let mut seen = HashSet::new();
    if let Some(dup) = t.classes.iter().find(|c| !seen.insert(c.as_str())) {
        no.refuse(format!(
            "spec {:?}: classes must name each class once, but it lists {dup:?} more than once. \
             Remove the repeats from classes.",
            spec.name
        ));
    }
    if t.classes.iter().any(|c| c.is_empty()) {
        no.refuse(format!(
            "spec {:?}: classes must name each class, but one of its names is empty. Give that \
             class a name.",
            spec.name
        ));
    }
    if !bad_classes {
        // The configuration the stream builds, so the check is of it.
        no.take(
            amf_classifier_cfg(spec, 0, 0)
                .map(|_| ())
                .map_err(|e| prefix_lines(&spec.name, "amf_classifier: ", e)),
        );
    }
}

/// Spec-level validation for `amf_regressor`.
pub(super) fn validate_amf_regressor(spec: &Spec, decay_key: &str, no: &mut Refusals) {
    refuse_decay(spec, "amf_regressor", decay_key, no);
    no.take(
        amf_regressor_cfg(spec, 0, 0)
            .map(|_| ())
            .map_err(|e| prefix_lines(&spec.name, "amf_regressor: ", e)),
    );
}
