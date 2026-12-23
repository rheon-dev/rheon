//! Hoeffding adaptive tree specs (`hat_classifier` and `hat_regressor`):
//! their settings, validation, and `rheon-core` config builders.

use rheon_core::{
    HatClassifierCfg, HatRegressorCfg, LeafLinearCfg, LeafLinearKind, Refusals, RegLeafPrediction,
};
use serde::{Deserialize, Serialize};

use super::tree::{de_htr_radius, leaf_prediction_of, split_criterion_of};
use super::{ModelKind, Spec};

/// Settings for an online Hoeffding adaptive tree classifier
/// (`rheon_core::HatClassifier`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HatClassifierSpec {
    /// Ordered class labels the label column takes.
    pub classes: Vec<String>,
    /// Weight a leaf takes between split attempts (default `200`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grace_period: Option<f64>,
    /// Hoeffding bound's error probability in `(0, 1)` (default `1e-7`).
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
    /// Weigh each leaf update by a `Poisson(1)` draw (default `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap_sampling: Option<bool>,
    /// Rows both a subtree and its alternate see before they are compared (default `300`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drift_window_threshold: Option<u64>,
    /// Confidence of each node's drift detector in `(0, 1)` (default `0.002`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adwin_delta: Option<f64>,
    /// Level of the test that swaps or prunes an alternate (default `0.05`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub switch_significance: Option<f64>,
    /// Seed of the bootstrap draws (default `0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Per-group packed state cap in bytes (default 256 KB, at most the run's max_total_bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
    /// Emit `n_replaced` (`Int64`): the subtrees replaced by their alternates before the row. Default `false`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub emit_n_replaced: bool,
}

/// Settings for an online Hoeffding adaptive tree regressor
/// (`rheon_core::HatRegressor`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HatRegressorSpec {
    /// Weight a leaf takes between split attempts (default `200`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grace_period: Option<f64>,
    /// Hoeffding bound's error probability in `(0, 1)` (default `1e-7`).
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
    /// Weigh each leaf update by a `Poisson(1)` draw (default `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap_sampling: Option<bool>,
    /// Rows both a subtree and its alternate see before they are compared (default `300`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drift_window_threshold: Option<u64>,
    /// Confidence of each node's drift detector in `(0, 1)` (default `0.002`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adwin_delta: Option<f64>,
    /// Level of the test that swaps or prunes an alternate (default `0.05`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub switch_significance: Option<f64>,
    /// Seed of the bootstrap draws (default `0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Per-group packed state cap in bytes (default 256 KB, at most the run's max_total_bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
    /// Emit `n_replaced_<target>` (`Int64`): each target's subtrees replaced by their alternates before the row. Default `false`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub emit_n_replaced: bool,
}

/// The leaves' linear model a regressor's spec names (shared by the
/// adaptive trees, the forests and the rules).
pub(crate) fn leaf_model_of(
    leaf_model: Option<&str>,
    learning_rate: Option<f64>,
    l2: Option<f64>,
    ridge: Option<f64>,
    standardize: Option<bool>,
    selector_decay: Option<f64>,
) -> Result<LeafLinearCfg, String> {
    let d = LeafLinearCfg::default();
    Ok(LeafLinearCfg {
        kind: match leaf_model {
            None => d.kind,
            Some(w) => LeafLinearKind::parse(w)?,
        },
        learning_rate: learning_rate.unwrap_or(d.learning_rate),
        l2: l2.unwrap_or(d.l2),
        ridge: ridge.unwrap_or(d.ridge),
        standardize: standardize.unwrap_or(d.standardize),
        leaf_selector_decay: selector_decay.unwrap_or(d.leaf_selector_decay),
    })
}

/// A regressor's `leaf_prediction` word, or `default` without one.
pub(crate) fn reg_leaf_prediction_of(
    word: Option<&str>,
    default: RegLeafPrediction,
) -> Result<RegLeafPrediction, String> {
    word.map_or(Ok(default), RegLeafPrediction::parse)
}

/// Build and validate a [`HatClassifierCfg`] from a spec, for the group
/// whose Philox coordinate is `group_hash`.
pub fn hat_classifier_cfg(
    spec: &Spec,
    group_hash: u64,
    slot: u64,
) -> Result<HatClassifierCfg, String> {
    let ModelKind::HatClassifier(t) = &spec.model else {
        return Err(format!(
            "hat_classifier_cfg: spec {:?} is a {} spec, not a hat_classifier spec. Pass a \
             hat_classifier spec.",
            spec.name,
            spec.model.kind_name()
        ));
    };
    let d = HatClassifierCfg::default();
    let cfg = HatClassifierCfg {
        emit_n_replaced: t.emit_n_replaced,
        n_features: spec.k(),
        n_classes: t.classes.len(),
        grace_period: t.grace_period.unwrap_or(d.grace_period),
        delta: t.delta.unwrap_or(d.delta),
        tau: t.tau.unwrap_or(d.tau),
        split_criterion: split_criterion_of(t.split_criterion.as_deref())
            .map_err(|e| e.replace("hoeffding_tree_classifier", "hat_classifier"))?,
        leaf_prediction: leaf_prediction_of(t.leaf_prediction.as_deref())
            .map_err(|e| e.replace("hoeffding_tree_classifier", "hat_classifier"))?,
        nb_threshold: t.nb_threshold.unwrap_or(d.nb_threshold),
        n_splits: t.n_splits.unwrap_or(d.n_splits),
        min_branch_fraction: t.min_branch_fraction.unwrap_or(d.min_branch_fraction),
        max_share_to_split: t.max_share_to_split.unwrap_or(d.max_share_to_split),
        merit_preprune: t.merit_preprune.unwrap_or(d.merit_preprune),
        max_depth: t.max_depth,
        bootstrap_sampling: t.bootstrap_sampling.unwrap_or(d.bootstrap_sampling),
        drift_window_threshold: t.drift_window_threshold.unwrap_or(d.drift_window_threshold),
        adwin_delta: t.adwin_delta.unwrap_or(d.adwin_delta),
        adwin_max_width: d.adwin_max_width,
        switch_significance: t.switch_significance.unwrap_or(d.switch_significance),
        min_weight: spec.min_periods_or_default(),
        max_state_bytes: spec.model_state_cap(),
        seed: t.seed.unwrap_or(d.seed),
        group_hash,
        slot,
        stream: 0,
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Build and validate a [`HatRegressorCfg`] from a spec, for the group
/// whose Philox coordinate is `group_hash`.
pub fn hat_regressor_cfg(
    spec: &Spec,
    group_hash: u64,
    slot: u64,
) -> Result<HatRegressorCfg, String> {
    let ModelKind::HatRegressor(t) = &spec.model else {
        return Err(format!(
            "hat_regressor_cfg: spec {:?} is a {} spec, not a hat_regressor spec. Pass a \
             hat_regressor spec.",
            spec.name,
            spec.model.kind_name()
        ));
    };
    let d = HatRegressorCfg::default();
    let cfg = HatRegressorCfg {
        emit_n_replaced: t.emit_n_replaced,
        n_features: spec.k(),
        n_targets: spec.m(),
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
        bootstrap_sampling: t.bootstrap_sampling.unwrap_or(d.bootstrap_sampling),
        drift_window_threshold: t.drift_window_threshold.unwrap_or(d.drift_window_threshold),
        adwin_delta: t.adwin_delta.unwrap_or(d.adwin_delta),
        adwin_max_width: d.adwin_max_width,
        switch_significance: t.switch_significance.unwrap_or(d.switch_significance),
        min_weight: spec.min_periods_or_default(),
        max_state_bytes: spec.model_state_cap(),
        seed: t.seed.unwrap_or(d.seed),
        group_hash,
        slot,
        stream: 0,
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Spec-level validation for `hat_classifier`.
pub(super) fn validate_hat_classifier(
    spec: &Spec,
    t: &HatClassifierSpec,
    decay_key: &str,
    no: &mut Refusals,
) {
    super::wired_trees::refuse_decay(
        spec,
        "hat_classifier",
        super::wired_trees::FORGETS_BY_DETECTORS,
        decay_key,
        no,
    );
    if super::wired_trees::check_classes(spec, "hat_classifier", &t.classes, no) {
        no.take(
            hat_classifier_cfg(spec, 0, 0)
                .map(|_| ())
                .map_err(|e| super::wired_trees::prefix_lines(&spec.name, "hat_classifier: ", e)),
        );
    }
}

/// Spec-level validation for `hat_regressor`.
pub(super) fn validate_hat_regressor(spec: &Spec, decay_key: &str, no: &mut Refusals) {
    super::wired_trees::refuse_decay(
        spec,
        "hat_regressor",
        super::wired_trees::FORGETS_BY_DETECTORS,
        decay_key,
        no,
    );
    no.take(
        hat_regressor_cfg(spec, 0, 0)
            .map(|_| ())
            .map_err(|e| super::wired_trees::prefix_lines(&spec.name, "hat_regressor: ", e)),
    );
}
