//! Adaptive Random Forest specs (`arf_classifier` and `arf_regressor`):
//! their settings, validation, and `rheon-core` config builders.

use rheon_core::{ArfAggregation, ArfClassifierCfg, ArfMaxFeatures, ArfRegressorCfg, Refusals};
use serde::{Deserialize, Serialize};

use super::hat::{leaf_model_of, reg_leaf_prediction_of};
use super::tree::{de_htr_radius, leaf_prediction_of, split_criterion_of};
use super::{ModelKind, Spec};

/// How many features a leaf may split on: `"sqrt"` (default), `"log2"`,
/// `"all"`, a count, or a share in `(0, 1]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MaxFeaturesSpec {
    /// A count of features.
    Count(u64),
    /// A share of the features.
    Share(f64),
    /// `"sqrt"`, `"log2"` or `"all"`.
    Word(String),
}

impl MaxFeaturesSpec {
    fn resolve(&self, who: &str) -> Result<ArfMaxFeatures, String> {
        Ok(match self {
            Self::Count(n) => ArfMaxFeatures::Count(usize::try_from(*n).unwrap_or(usize::MAX)),
            Self::Share(f) => ArfMaxFeatures::Fraction(*f),
            Self::Word(w) => match w.as_str() {
                "sqrt" => ArfMaxFeatures::Sqrt,
                "log2" => ArfMaxFeatures::Log2,
                "all" => ArfMaxFeatures::All,
                other => {
                    return Err(format!(
                        "{who}: max_features must be \"sqrt\", \"log2\", \"all\", a count or a \
                         share in (0, 1], but it is {other:?}. Use one of those."
                    ));
                }
            },
        })
    }
}

/// A detector's confidence: left out, its default; `0`, the limit of a
/// detector that never fires, so none.
fn detector_delta(set: Option<f64>, default: Option<f64>) -> Option<f64> {
    match set {
        None => default,
        Some(0.0) => None,
        Some(v) => Some(v),
    }
}

/// Settings for an online Adaptive Random Forest classifier
/// (`rheon_core::ArfClassifier`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArfClassifierSpec {
    /// Ordered class labels the label column takes.
    pub classes: Vec<String>,
    /// Trees in the forest (default `10`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_models: Option<usize>,
    /// Features a leaf may split on (default `"sqrt"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_features: Option<MaxFeaturesSpec>,
    /// Mean of each tree's `Poisson` weight on a row (default `6`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda_value: Option<f64>,
    /// Weigh each tree's vote by its accuracy (default `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weighted_vote: Option<bool>,
    /// Confidence of each tree's drift detector in `(0, 1)`, or `0` for none
    /// (default `0.001`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adwin_delta: Option<f64>,
    /// Confidence of each tree's warning detector in `(0, 1)`, or `0` for
    /// none (default `0.01`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warning_delta: Option<f64>,
    /// Weight a leaf takes between split attempts (default `50`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grace_period: Option<f64>,
    /// Hoeffding bound's error probability in `(0, 1)` (default `0.01`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<f64>,
    /// Tie-breaking threshold (default `0.05`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tau: Option<f64>,
    /// Split criterion: `"info_gain"` (default), `"gini"`, or `"hellinger"` (binary only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_criterion: Option<String>,
    /// Leaf prediction: `"adaptive"` (default), `"naive_bayes"`, or `"majority"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_prediction: Option<String>,
    /// Leaf weight before `"naive_bayes"` leaves the majority class (default `0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nb_threshold: Option<f64>,
    /// Candidate thresholds a feature is cut at (default `10`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_splits: Option<usize>,
    /// Least share of a leaf's weight on each side of a cut (default `0.01`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_branch_fraction: Option<f64>,
    /// Majority share past which a leaf stops trying to split (default `0.99`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_share_to_split: Option<f64>,
    /// Include the null split as a competitor (default `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub merit_preprune: Option<bool>,
    /// Optional maximum tree depth (`>= 1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_depth: Option<usize>,
    /// Seed of the bagging weights and the feature subsets (default `0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Per-group packed state cap in bytes (default 256 KB, at most the run's max_total_bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
    /// Emit `n_replaced` (`Int64`): the trees replaced on a drift before the row. Default `false`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub emit_n_replaced: bool,
}

/// Settings for an online Adaptive Random Forest regressor
/// (`rheon_core::ArfRegressor`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArfRegressorSpec {
    /// Trees in the forest (default `10`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_models: Option<usize>,
    /// Features a leaf may split on (default `"sqrt"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_features: Option<MaxFeaturesSpec>,
    /// Mean of each tree's `Poisson` weight on a row (default `6`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda_value: Option<f64>,
    /// How the trees' predictions are pooled: `"median"` (default) or `"mean"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aggregation: Option<String>,
    /// Weigh each tree by its inverse mean squared error (default `false`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weighted_vote: Option<bool>,
    /// Confidence of each tree's drift detector in `(0, 1)`, or `0` for none
    /// (default `0.001`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adwin_delta: Option<f64>,
    /// Confidence of each tree's warning detector in `(0, 1)`, or `0` for
    /// none (default `0.01`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warning_delta: Option<f64>,
    /// Weight a leaf takes between split attempts (default `50`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grace_period: Option<f64>,
    /// Hoeffding bound's error probability in `(0, 1)` (default `0.01`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<f64>,
    /// Tie-breaking threshold (default `0.05`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tau: Option<f64>,
    /// Quantization observer bucket width (`None` or `"auto"`: each
    /// feature's spread sets it).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_htr_radius"
    )]
    pub radius: Option<f64>,
    /// Most quantization slots a feature keeps at an active leaf (default `32`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_slots: Option<usize>,
    /// Least weight on each side of a cut (default `5`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_child_weight: Option<f64>,
    /// Include the null split as a competitor (default `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub merit_preprune: Option<bool>,
    /// What a leaf predicts: `"adaptive"` (default), `"model"` or `"mean"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_prediction: Option<String>,
    /// The leaves' linear model: `"perceptron"` (default) or `"ridge"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_model: Option<String>,
    /// The perceptron leaf's step size (default `0.01`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_learning_rate: Option<f64>,
    /// The perceptron leaf's L2 penalty (default `0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_l2: Option<f64>,
    /// The ridge leaf's penalty (default `1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_ridge: Option<f64>,
    /// Fit the leaf model on running standardized features and target (default `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_standardize: Option<bool>,
    /// `"adaptive"`'s fading factor for each predictor's squared error (default `0.95`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_selector_decay: Option<f64>,
    /// Optional maximum tree depth (`>= 1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_depth: Option<usize>,
    /// Seed of the bagging weights and the feature subsets (default `0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Per-group packed state cap in bytes (default 256 KB, at most the run's max_total_bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
    /// Emit `n_replaced_<target>` (`Int64`): each target's trees replaced on a drift before the row. Default `false`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub emit_n_replaced: bool,
}

/// Build and validate an [`ArfClassifierCfg`] from a spec, for the group
/// whose Philox coordinate is `group_hash`.
pub fn arf_classifier_cfg(
    spec: &Spec,
    group_hash: u64,
    slot: u64,
) -> Result<ArfClassifierCfg, String> {
    let ModelKind::ArfClassifier(t) = &spec.model else {
        return Err(format!(
            "arf_classifier_cfg: spec {:?} is a {} spec, not an arf_classifier spec. Pass an \
             arf_classifier spec.",
            spec.name,
            spec.model.kind_name()
        ));
    };
    let words = |e: String| e.replace("hoeffding_tree_classifier", "arf_classifier");
    let d = ArfClassifierCfg::default();
    let cfg = ArfClassifierCfg {
        emit_n_replaced: t.emit_n_replaced,
        n_features: spec.k(),
        n_classes: t.classes.len(),
        n_models: t.n_models.unwrap_or(d.n_models),
        max_features: match &t.max_features {
            None => d.max_features,
            Some(m) => m.resolve("arf_classifier")?,
        },
        lambda_value: t.lambda_value.unwrap_or(d.lambda_value),
        weighted_vote: t.weighted_vote.unwrap_or(d.weighted_vote),
        adwin_delta: detector_delta(t.adwin_delta, d.adwin_delta),
        warning_delta: detector_delta(t.warning_delta, d.warning_delta),
        adwin_max_width: d.adwin_max_width,
        grace_period: t.grace_period.unwrap_or(d.grace_period),
        delta: t.delta.unwrap_or(d.delta),
        tau: t.tau.unwrap_or(d.tau),
        split_criterion: split_criterion_of(t.split_criterion.as_deref()).map_err(words)?,
        leaf_prediction: leaf_prediction_of(t.leaf_prediction.as_deref()).map_err(words)?,
        nb_threshold: t.nb_threshold.unwrap_or(d.nb_threshold),
        n_splits: t.n_splits.unwrap_or(d.n_splits),
        min_branch_fraction: t.min_branch_fraction.unwrap_or(d.min_branch_fraction),
        max_share_to_split: t.max_share_to_split.unwrap_or(d.max_share_to_split),
        merit_preprune: t.merit_preprune.unwrap_or(d.merit_preprune),
        max_depth: t.max_depth,
        min_weight: spec.min_periods_or_default(),
        max_state_bytes: spec.model_state_cap(),
        seed: t.seed.unwrap_or(d.seed),
        group_hash,
        slot,
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Build and validate an [`ArfRegressorCfg`] from a spec, for the group
/// whose Philox coordinate is `group_hash`.
pub fn arf_regressor_cfg(
    spec: &Spec,
    group_hash: u64,
    slot: u64,
) -> Result<ArfRegressorCfg, String> {
    let ModelKind::ArfRegressor(t) = &spec.model else {
        return Err(format!(
            "arf_regressor_cfg: spec {:?} is a {} spec, not an arf_regressor spec. Pass an \
             arf_regressor spec.",
            spec.name,
            spec.model.kind_name()
        ));
    };
    let d = ArfRegressorCfg::default();
    let cfg = ArfRegressorCfg {
        emit_n_replaced: t.emit_n_replaced,
        n_features: spec.k(),
        n_targets: spec.m(),
        n_models: t.n_models.unwrap_or(d.n_models),
        max_features: match &t.max_features {
            None => d.max_features,
            Some(m) => m.resolve("arf_regressor")?,
        },
        lambda_value: t.lambda_value.unwrap_or(d.lambda_value),
        aggregation: match t.aggregation.as_deref() {
            None => d.aggregation,
            Some(w) => ArfAggregation::parse(w).map_err(|e| format!("arf_regressor: {e}"))?,
        },
        weighted_vote: t.weighted_vote.unwrap_or(d.weighted_vote),
        adwin_delta: detector_delta(t.adwin_delta, d.adwin_delta),
        warning_delta: detector_delta(t.warning_delta, d.warning_delta),
        adwin_max_width: d.adwin_max_width,
        grace_period: t.grace_period.unwrap_or(d.grace_period),
        delta: t.delta.unwrap_or(d.delta),
        tau: t.tau.unwrap_or(d.tau),
        min_child_weight: t.min_child_weight.unwrap_or(d.min_child_weight),
        radius: t.radius,
        max_slots: t.max_slots.unwrap_or(d.max_slots),
        merit_preprune: t.merit_preprune.unwrap_or(d.merit_preprune),
        leaf_prediction: reg_leaf_prediction_of(t.leaf_prediction.as_deref(), d.leaf_prediction)?,
        leaf_model: leaf_model_of(
            t.leaf_model.as_deref(),
            t.leaf_learning_rate,
            t.leaf_l2,
            t.leaf_ridge,
            t.leaf_standardize,
            t.leaf_selector_decay,
        )?,
        max_depth: t.max_depth,
        min_weight: spec.min_periods_or_default(),
        max_state_bytes: spec.model_state_cap(),
        seed: t.seed.unwrap_or(d.seed),
        group_hash,
        slot,
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Spec-level validation for `arf_classifier`.
pub(super) fn validate_arf_classifier(
    spec: &Spec,
    t: &ArfClassifierSpec,
    decay_key: &str,
    no: &mut Refusals,
) {
    super::wired_trees::refuse_decay(
        spec,
        "arf_classifier",
        super::wired_trees::FOREST_FORGETS_BY_DETECTORS,
        decay_key,
        no,
    );
    if super::wired_trees::check_classes(spec, "arf_classifier", &t.classes, no) {
        no.take(
            arf_classifier_cfg(spec, 0, 0)
                .map(|_| ())
                .map_err(|e| super::wired_trees::prefix_lines(&spec.name, "arf_classifier: ", e)),
        );
    }
}

/// Spec-level validation for `arf_regressor`.
pub(super) fn validate_arf_regressor(spec: &Spec, decay_key: &str, no: &mut Refusals) {
    super::wired_trees::refuse_decay(
        spec,
        "arf_regressor",
        super::wired_trees::FOREST_FORGETS_BY_DETECTORS,
        decay_key,
        no,
    );
    no.take(
        arf_regressor_cfg(spec, 0, 0)
            .map(|_| ())
            .map_err(|e| super::wired_trees::prefix_lines(&spec.name, "arf_regressor: ", e)),
    );
}
