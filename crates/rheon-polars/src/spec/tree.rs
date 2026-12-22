//! Hoeffding tree specs (`hoeffding_tree_classifier` and
//! `hoeffding_tree_regressor`): their settings, validation, and
//! `rheon-core` config builders.

use std::collections::HashSet;

use rheon_core::{
    AlternateCfg, DEFAULT_DRIFT_DELTA, DEFAULT_SWITCH_SIGNIFICANCE, HoeffdingTreeClassifierCfg,
    HoeffdingTreeRegressorCfg, LeafIntervalKind, LeafLinearCfg, LeafLinearKind, LeafPrediction,
    LeafQuantileCfg, NbPrior, Refusals, RegLeafPrediction, SplitCriterion, SplitTest,
};
use serde::{Deserialize, Serialize};

use super::{ConformalSpec, ModelKind, Spec, columns_counted};

/// Settings for an online Hoeffding tree classifier
/// (`rheon_core::HoeffdingTreeClassifier`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HoeffdingTreeClassifierSpec {
    /// Ordered class labels the label column takes.
    pub classes: Vec<String>,
    /// Minimum weight accumulated in a leaf between split attempts (default 200).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grace_period: Option<f64>,
    /// Hoeffding bound confidence level in `(0, 1)` (default `1e-7`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<f64>,
    /// Tie-breaking threshold in `[0, 1]` (default `0.05`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tau: Option<f64>,
    /// Split criterion: `"info_gain"` (default), `"gini"`, or `"hellinger"` (binary only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_criterion: Option<String>,
    /// Leaf prediction mode: `"adaptive"` (default), `"naive_bayes"`, or `"majority"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_prediction: Option<String>,
    /// Minimum leaf weight before `"naive_bayes"` switches from majority class to Naive Bayes (default `0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nb_threshold: Option<f64>,
    /// Candidate split thresholds evaluated per numeric feature (default `10`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_splits: Option<usize>,
    /// Minimum weight fraction in each child branch for a split to be considered (default `0.01`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_branch_fraction: Option<f64>,
    /// Maximum majority-class share at which a leaf still attempts splits (default `0.99`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_share_to_split: Option<f64>,
    /// Include the null (no-split) candidate at merit `0.0` (default `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub merit_preprune: Option<bool>,
    /// Optional maximum tree depth (`>= 1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_depth: Option<usize>,
    /// Per-group packed state cap in bytes (default 256 KB, at most the run's max_total_bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
    /// Bernoulli prior on mixed (zero-inflated) features in the hurdle naive
    /// Bayes leaf: `"laplace"` (default) or `"two_part"` (spike-and-slab).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nb_prior: Option<String>,
    /// Prior odds `P(H_0) / P(H_1)` of the pooled-rate spike against the
    /// class-specific `Beta(1, 1)` slab when `nb_prior = "two_part"`
    /// (default `1.0`, finite and above `0.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nb_prior_odds: Option<f64>,
    /// Null-split test under `merit_preprune = true`: `"class_means"`
    /// (default, one-way ANOVA F-test across class means with Hoeffding
    /// fallback) or `"hoeffding"` (Hoeffding bound alone). Refused when
    /// `merit_preprune = false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_test: Option<String>,
    /// Drift adaptation: the share of `max_state_bytes` the alternate
    /// subtrees grown after a rise in a branch's error may hold, in `(0, 1)`
    /// (default none: no alternates).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alternate_share: Option<f64>,
    /// The drift flag's confidence under `alternate_share` (default `0.002`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alternate_delta: Option<f64>,
    /// The swap test's level over an alternate's life under
    /// `alternate_share` (default `0.05`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub switch_significance: Option<f64>,
    /// Emit `n_replaced`, the cumulative number of subtrees replaced by their
    /// alternates before each row (`Int64`, default `false`). Refused without
    /// `alternate_share`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub emit_n_replaced: bool,
}

/// Deserialize `HoeffdingTreeRegressorSpec::radius`, accepting `null`, `"auto"`
/// (identical to `None`), or a numeric bucket width.
pub(super) fn de_htr_radius<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<f64>, D::Error> {
    struct V;
    impl<'de> serde::de::Visitor<'de> for V {
        type Value = Option<f64>;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a number, \"auto\", or null")
        }
        fn visit_none<E: serde::de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_some<D2: serde::Deserializer<'de>>(
            self,
            d2: D2,
        ) -> Result<Self::Value, D2::Error> {
            d2.deserialize_any(self)
        }
        fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
            Ok(Some(v))
        }
        fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
            Ok(Some(v as f64))
        }
        fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
            Ok(Some(v as f64))
        }
        fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
            if v == "auto" {
                Ok(None)
            } else {
                Err(E::custom(format!(
                    "must be a number or \"auto\", but it is {v:?}. Use one of those."
                )))
            }
        }
    }
    d.deserialize_option(V)
}

/// Settings for an online Hoeffding tree regressor
/// (`rheon_core::HoeffdingTreeRegressor`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HoeffdingTreeRegressorSpec {
    /// Minimum weight accumulated in a leaf between split attempts (default 200).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grace_period: Option<f64>,
    /// Hoeffding bound confidence level in `(0, 1)` (default `1e-7`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<f64>,
    /// Tie-breaking threshold in `[0, 1]` (default `0.05`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tau: Option<f64>,
    /// Quantization observer bucket radius (`None` or `"auto"` = adaptive
    /// per-feature `(8 / max_slots) * sd_f`; `Some(r)` fixes an absolute
    /// bucket width).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_htr_radius"
    )]
    pub radius: Option<f64>,
    /// Maximum quantization slots per feature per active leaf (default `32`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_slots: Option<usize>,
    /// Minimum weight in each child branch for a split to be considered (default `5`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_child_weight: Option<f64>,
    /// Include the null (no-split) candidate at merit `0.0` (default `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub merit_preprune: Option<bool>,
    /// Optional maximum tree depth (`>= 1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_depth: Option<usize>,
    /// Per-group packed state cap in bytes (default 256 KB, at most the run's max_total_bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
    /// What a leaf predicts: `"mean"` (default), `"model"` (its linear
    /// model) or `"adaptive"` (whichever has the lower faded squared error).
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
    /// Fit the leaf model on running standardized features and target
    /// (default `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_standardize: Option<bool>,
    /// `"adaptive"`'s fading factor for each predictor's squared error, in
    /// `(0, 1]` (default `0.95`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_selector_decay: Option<f64>,
    /// Coverage (scalar) or ascending coverages (list) of each leaf's
    /// interval from its sketch of out-of-sample residuals (`leaf_lo_<t>`,
    /// `leaf_hi_<t>`; `leaf_lo_c<lvl>_<t>`, `leaf_hi_c<lvl>_<t>` for a list).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_interval: Option<ConformalSpec>,
    /// The leaf sketches' relative accuracy (default `0.02`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_relative_accuracy: Option<f64>,
    /// The most buckets each leaf's sketch keeps (default `128`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_max_bins: Option<usize>,
    /// How `leaf_interval` builds its bounds: `"quantile"` (default, per-leaf
    /// residual sketch) or `"conformal"` (locally scaled normalized conformal
    /// over a sliding window of `|resid| / s(leaf)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_interval_kind: Option<String>,
    /// Calibration window size in positive-weight scored rows for
    /// `leaf_interval_kind = "conformal"` (default `1000`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_conformal_window_rows: Option<usize>,
    /// Drift adaptation: the share of `max_state_bytes` the alternate
    /// subtrees grown after a rise in a node's error may hold, in `(0, 1)`
    /// (default none: no alternates).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alternate_share: Option<f64>,
    /// The drift flag's confidence under `alternate_share` (default `0.002`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alternate_delta: Option<f64>,
    /// The swap test's level over an alternate's life under
    /// `alternate_share` (default `0.05`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub switch_significance: Option<f64>,
    /// Emit `n_replaced_<t>`, each target's cumulative subtrees replaced by
    /// their alternates before each row (`Int64`, default `false`). Refused
    /// without `alternate_share`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub emit_n_replaced: bool,
}

impl HoeffdingTreeRegressorSpec {
    /// The coverages `leaf_interval` names, ascending (empty without it).
    pub fn leaf_interval_levels(&self) -> Vec<f64> {
        self.leaf_interval
            .as_ref()
            .map_or_else(Vec::new, ConformalSpec::levels)
    }
}

/// Parse `split_criterion` word.
pub fn split_criterion_of(word: Option<&str>) -> Result<SplitCriterion, String> {
    match word {
        None | Some("info_gain") => Ok(SplitCriterion::InfoGain),
        Some("gini") => Ok(SplitCriterion::Gini),
        Some("hellinger") => Ok(SplitCriterion::Hellinger),
        Some(other) => Err(format!(
            "hoeffding_tree_classifier: split_criterion must be \"info_gain\", \"gini\" or \
             \"hellinger\", but it is {other:?}. Use one of those words."
        )),
    }
}

/// Parse `leaf_prediction` word.
pub fn leaf_prediction_of(word: Option<&str>) -> Result<LeafPrediction, String> {
    match word {
        None | Some("adaptive") => Ok(LeafPrediction::NaiveBayesAdaptive),
        Some("majority") => Ok(LeafPrediction::MajorityClass),
        Some("naive_bayes") => Ok(LeafPrediction::NaiveBayes),
        Some(other) => Err(format!(
            "hoeffding_tree_classifier: leaf_prediction must be \"adaptive\", \"naive_bayes\" or \
             \"majority\", but it is {other:?}. Use one of those words."
        )),
    }
}

/// Parse `nb_prior` word.
pub fn nb_prior_of(word: Option<&str>) -> Result<NbPrior, String> {
    match word {
        None | Some("laplace") => Ok(NbPrior::Laplace),
        Some("two_part") => Ok(NbPrior::TwoPart),
        Some(other) => Err(format!(
            "hoeffding_tree_classifier: nb_prior must be \"laplace\" or \"two_part\", but it is \
             {other:?}. Use one of those words."
        )),
    }
}

/// Parse `split_test` word.
pub fn split_test_of(word: Option<&str>) -> Result<SplitTest, String> {
    match word {
        None | Some("class_means") => Ok(SplitTest::ClassMeans),
        Some("hoeffding") => Ok(SplitTest::Hoeffding),
        Some(other) => Err(format!(
            "hoeffding_tree_classifier: split_test must be \"class_means\" or \"hoeffding\", but \
             it is {other:?}. Use one of those words."
        )),
    }
}

/// Build and validate a [`HoeffdingTreeClassifierCfg`] from a spec.
pub fn hoeffding_tree_classifier_cfg(spec: &Spec) -> Result<HoeffdingTreeClassifierCfg, String> {
    let ModelKind::HoeffdingTreeClassifier(t) = &spec.model else {
        return Err(format!(
            "hoeffding_tree_classifier_cfg: spec {:?} is a {} spec, not a \
             hoeffding_tree_classifier spec. Pass a hoeffding_tree_classifier spec.",
            spec.name,
            spec.model.kind_name()
        ));
    };
    let d = HoeffdingTreeClassifierCfg::default();
    let merit_preprune = t.merit_preprune.unwrap_or(d.merit_preprune);
    let split_test = if merit_preprune {
        split_test_of(Some(spec.split_test_or_default()))?
    } else {
        if t.split_test.is_some() {
            return Err(
                "hoeffding_tree_classifier: split_test selects the null-split test under \
                 merit_preprune = true, so it does not apply when merit_preprune = false. Leave \
                 split_test out, or set merit_preprune = true."
                    .into(),
            );
        }
        SplitTest::default()
    };
    let cfg = HoeffdingTreeClassifierCfg {
        n_features: spec.k(),
        n_classes: t.classes.len(),
        grace_period: t.grace_period.unwrap_or(d.grace_period),
        delta: t.delta.unwrap_or(d.delta),
        tau: t.tau.unwrap_or(d.tau),
        split_criterion: split_criterion_of(t.split_criterion.as_deref())?,
        leaf_prediction: leaf_prediction_of(t.leaf_prediction.as_deref())?,
        nb_threshold: t.nb_threshold.unwrap_or(d.nb_threshold),
        n_splits: t.n_splits.unwrap_or(d.n_splits),
        min_branch_fraction: t.min_branch_fraction.unwrap_or(d.min_branch_fraction),
        max_share_to_split: t.max_share_to_split.unwrap_or(d.max_share_to_split),
        merit_preprune,
        max_depth: t.max_depth,
        min_weight: spec.min_periods_or_default(),
        max_state_bytes: spec.model_state_cap(),
        nb_prior: nb_prior_of(t.nb_prior.as_deref())?,
        nb_prior_odds: t.nb_prior_odds,
        split_test,
        alternates: alternates_of(
            "hoeffding_tree_classifier",
            t.alternate_share,
            t.alternate_delta,
            t.switch_significance,
        )?,
        emit_n_replaced: t.emit_n_replaced,
    };
    cfg.validate()?;
    Ok(cfg)
}

/// The drift adaptation `alternate_share`, `alternate_delta` and
/// `switch_significance` ask for: none without `alternate_share`, which the
/// other two then refuse.
pub fn alternates_of(
    who: &str,
    share: Option<f64>,
    alternate_delta: Option<f64>,
    switch_significance: Option<f64>,
) -> Result<Option<AlternateCfg>, String> {
    match share {
        Some(share) => Ok(Some(AlternateCfg {
            share,
            delta: alternate_delta.unwrap_or(DEFAULT_DRIFT_DELTA),
            switch_significance: switch_significance.unwrap_or(DEFAULT_SWITCH_SIGNIFICANCE),
        })),
        None if alternate_delta.is_some() || switch_significance.is_some() => Err(format!(
            "{who}: alternate_delta and switch_significance set the alternate subtrees' tests, \
             which grow only under alternate_share. Set alternate_share, or leave alternate_delta \
             and switch_significance out."
        )),
        None => Ok(None),
    }
}

/// Build and validate a [`HoeffdingTreeRegressorCfg`] from a spec.
pub fn hoeffding_tree_regressor_cfg(spec: &Spec) -> Result<HoeffdingTreeRegressorCfg, String> {
    let ModelKind::HoeffdingTreeRegressor(t) = &spec.model else {
        return Err(format!(
            "hoeffding_tree_regressor_cfg: spec {:?} is a {} spec, not a \
             hoeffding_tree_regressor spec. Pass a hoeffding_tree_regressor spec.",
            spec.name,
            spec.model.kind_name()
        ));
    };
    let d = HoeffdingTreeRegressorCfg::default();
    // Given, pinned (a bank saved before the default moved keeps its mean
    // leaves), or the code's.
    let leaf_prediction = RegLeafPrediction::parse(&spec.tree_leaf_prediction_or_default())?;
    let dm = LeafLinearCfg::default();
    let leaf_model = LeafLinearCfg {
        kind: match t.leaf_model.as_deref() {
            None => dm.kind,
            Some(w) => LeafLinearKind::parse(w)?,
        },
        learning_rate: t.leaf_learning_rate.unwrap_or(dm.learning_rate),
        l2: t.leaf_l2.unwrap_or(dm.l2),
        ridge: t.leaf_ridge.unwrap_or(dm.ridge),
        standardize: t.leaf_standardize.unwrap_or(dm.standardize),
        leaf_selector_decay: t.leaf_selector_decay.unwrap_or(dm.leaf_selector_decay),
    };
    let leaf_interval = t.leaf_interval_levels();
    let leaf_interval_kind = match t.leaf_interval_kind.as_deref() {
        None => d.leaf_interval_kind,
        Some(w) => LeafIntervalKind::parse(w)?,
    };
    let uses_quantile_sketch =
        !leaf_interval.is_empty() && leaf_interval_kind == LeafIntervalKind::Quantile;
    let leaf_quantiles = uses_quantile_sketch.then(|| {
        let dq = LeafQuantileCfg::default();
        LeafQuantileCfg {
            relative_accuracy: t.leaf_relative_accuracy.unwrap_or(dq.relative_accuracy),
            max_bins: t.leaf_max_bins.unwrap_or(dq.max_bins),
        }
    });
    if !uses_quantile_sketch && (t.leaf_relative_accuracy.is_some() || t.leaf_max_bins.is_some()) {
        if leaf_interval.is_empty() {
            return Err(
                "hoeffding_tree_regressor: leaf_relative_accuracy and leaf_max_bins set the leaf \
                 sketches leaf_interval reads, but leaf_interval is not set. Set leaf_interval, \
                 or leave them out."
                    .into(),
            );
        }
        return Err(
            "hoeffding_tree_regressor: leaf_relative_accuracy and leaf_max_bins apply only when \
             leaf_interval_kind is \"quantile\", not \"conformal\". Leave them out, or set \
             leaf_interval_kind=\"quantile\"."
                .into(),
        );
    }
    let cfg = HoeffdingTreeRegressorCfg {
        n_features: spec.k(),
        n_targets: spec.m(),
        grace_period: t.grace_period.unwrap_or(d.grace_period),
        delta: t.delta.unwrap_or(d.delta),
        tau: t.tau.unwrap_or(d.tau),
        radius: spec.tree_radius_or_default(),
        max_slots: t.max_slots.unwrap_or(d.max_slots),
        min_child_weight: t.min_child_weight.unwrap_or(d.min_child_weight),
        merit_preprune: t.merit_preprune.unwrap_or(d.merit_preprune),
        max_depth: t.max_depth,
        min_weight: spec.min_periods_or_default(),
        max_state_bytes: spec.model_state_cap(),
        leaf_prediction,
        leaf_model,
        leaf_quantiles,
        leaf_interval,
        leaf_interval_kind,
        leaf_conformal_window_rows: t.leaf_conformal_window_rows,
        alternates: alternates_of(
            "hoeffding_tree_regressor",
            t.alternate_share,
            t.alternate_delta,
            t.switch_significance,
        )?,
        emit_n_replaced: t.emit_n_replaced,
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

/// Spec-level validation for `hoeffding_tree_classifier`.
pub(super) fn validate_hoeffding_tree_classifier(
    spec: &Spec,
    t: &HoeffdingTreeClassifierSpec,
    decay_key: &str,
    no: &mut Refusals,
) {
    if spec.half_life.is_some() || spec.lam.is_some() {
        no.refuse(format!(
            "spec {:?}: {decay_key} does not apply to hoeffding_tree_classifier, whose \
             Hoeffding-bound splits accumulate leaf statistics without exponential decay. \
             Leave {decay_key} out.",
            spec.name
        ));
    }
    if spec.targets.len() != 1 {
        no.refuse(format!(
            "spec {:?}: hoeffding_tree_classifier reads one target, the column of classes, but \
             targets names {}. Set targets to that column alone.",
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
    let mut split_criterion = Ok(SplitCriterion::InfoGain);
    if t.split_criterion.is_some() {
        split_criterion = split_criterion_of(t.split_criterion.as_deref());
        if let Err(e) = &split_criterion {
            no.refuse(prefix_lines(
                &spec.name,
                "hoeffding_tree_classifier: ",
                e.clone(),
            ));
        }
    }
    let mut leaf_prediction = Ok(LeafPrediction::NaiveBayesAdaptive);
    if t.leaf_prediction.is_some() {
        leaf_prediction = leaf_prediction_of(t.leaf_prediction.as_deref());
        if let Err(e) = &leaf_prediction {
            no.refuse(prefix_lines(
                &spec.name,
                "hoeffding_tree_classifier: ",
                e.clone(),
            ));
        }
    }
    let mut nb_prior = Ok(NbPrior::Laplace);
    if t.nb_prior.is_some() {
        nb_prior = nb_prior_of(t.nb_prior.as_deref());
        if let Err(e) = &nb_prior {
            no.refuse(prefix_lines(
                &spec.name,
                "hoeffding_tree_classifier: ",
                e.clone(),
            ));
        }
    }
    let mut split_test_ok = true;
    if t.split_test.is_some() {
        if let Err(e) = split_test_of(t.split_test.as_deref()) {
            split_test_ok = false;
            no.refuse(prefix_lines(&spec.name, "hoeffding_tree_classifier: ", e));
        } else if t.merit_preprune == Some(false) {
            split_test_ok = false;
            no.refuse(format!(
                "spec {:?}: split_test selects the null-split test under merit_preprune = true, \
                 so it does not apply when merit_preprune = false. Leave split_test out, or set \
                 merit_preprune = true.",
                spec.name
            ));
        }
    }
    if !bad_classes
        && split_criterion.is_ok()
        && leaf_prediction.is_ok()
        && nb_prior.is_ok()
        && split_test_ok
    {
        // The configuration the stream builds, so the check is of it.
        no.take(
            hoeffding_tree_classifier_cfg(spec)
                .map(|_| ())
                .map_err(|e| prefix_lines(&spec.name, "hoeffding_tree_classifier: ", e)),
        );
    }
}

/// Spec-level validation for `hoeffding_tree_regressor`.
pub(super) fn validate_hoeffding_tree_regressor(spec: &Spec, decay_key: &str, no: &mut Refusals) {
    if spec.half_life.is_some() || spec.lam.is_some() {
        no.refuse(format!(
            "spec {:?}: {decay_key} does not apply to hoeffding_tree_regressor, whose \
             Hoeffding-bound splits accumulate leaf statistics without exponential decay. \
             Leave {decay_key} out.",
            spec.name
        ));
    }
    no.take(
        hoeffding_tree_regressor_cfg(spec)
            .map(|_| ())
            .map_err(|e| prefix_lines(&spec.name, "hoeffding_tree_regressor: ", e)),
    );
}
