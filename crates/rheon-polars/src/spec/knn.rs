//! The k-nearest-neighbor specs (`knn_regressor`, `knn_classifier`): their
//! settings, validation, and the `rheon-core` configurations they build
//! under a decay.

use rheon_core::{
    Decay, KnnAggregation, KnnCfg, KnnClassifierCfg, KnnMetric, KnnRegressorCfg, KnnWeights,
    RbfCfg, RbfKernel, Refusals,
};
use serde::{Deserialize, Serialize};

use super::{ModelClosed, ModelKind, Span, Spec};

/// `knn_regressor`'s settings: each target the weighted mean of its `k`
/// nearest neighbors in the window, or the radial basis interpolant
/// through them (`rheon_core::KnnRegressor`, whose docs state the math).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KnnRegressorSpec {
    /// The neighbors an estimate reads (default `5`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_neighbors: Option<usize>,
    /// `"uniform"` (default) or `"distance"`: how a neighbor's distance
    /// weighs it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<String>,
    /// `"euclidean"` (default) or `"manhattan"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric: Option<String>,
    /// Each feature's scale, its distance divided by it; absent, the
    /// window's own weighted standard deviation read at the row.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<Vec<f64>>,
    /// `"mean"` (default) or `"rbf"`: the neighbor-only radial basis
    /// interpolant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aggregation: Option<String>,
    /// The RBF's kernel (default `"thin_plate_spline"`); `"rbf"` alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel: Option<String>,
    /// The RBF kernel's shape parameter; `"rbf"` alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epsilon: Option<f64>,
    /// The RBF's polynomial degree (default the kernel's least, at least
    /// 0); `"rbf"` alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub degree: Option<i64>,
    /// The RBF's smoothing (default `0`, an interpolant); `"rbf"` alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smoothing: Option<f64>,
    /// Keep the last this many rows of positive weight.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_rows: Option<usize>,
    /// Keep the rows of the last this long on the clock.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_size: Option<Span>,
    /// Which edge of `window_size` holds a row exactly that old
    /// (`"right"`, the default, or `"both"`).
    #[serde(default, skip_serializing_if = "ModelClosed::is_right")]
    pub closed: ModelClosed,
    /// Per-group state cap in bytes (default 256 KB, at most the run's
    /// max_total_bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
}

/// `knn_classifier`'s settings: each class's share of its `k` nearest
/// neighbors' weight in the window (`rheon_core::KnnClassifier`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KnnClassifierSpec {
    /// Ordered class labels the label column takes.
    pub classes: Vec<String>,
    /// The neighbors an estimate reads (default `5`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_neighbors: Option<usize>,
    /// `"uniform"` (default) or `"distance"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<String>,
    /// `"euclidean"` (default) or `"manhattan"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric: Option<String>,
    /// Each feature's scale; absent, the window's own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<Vec<f64>>,
    /// Keep the last this many rows of positive weight.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_rows: Option<usize>,
    /// Keep the rows of the last this long on the clock.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_size: Option<Span>,
    /// Which edge of `window_size` holds a row exactly that old.
    #[serde(default, skip_serializing_if = "ModelClosed::is_right")]
    pub closed: ModelClosed,
    /// Per-group state cap in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
}

/// The settings both share, as the core reads them.
#[allow(clippy::too_many_arguments)]
fn knn_of(
    spec: &Spec,
    kind: &str,
    n_neighbors: Option<usize>,
    weights: Option<&str>,
    metric: Option<&str>,
    scale: Option<&[f64]>,
    window_rows: Option<usize>,
    window_size: Option<&Span>,
    closed: ModelClosed,
    decay: Decay,
) -> Result<KnnCfg, String> {
    Ok(KnnCfg {
        n_features: spec.k(),
        n_neighbors: n_neighbors.unwrap_or(KnnCfg::default().n_neighbors),
        weights: KnnWeights::parse(kind, weights)?,
        metric: KnnMetric::parse(kind, metric)?,
        scale: scale.map(<[f64]>::to_vec),
        min_weight: spec.min_periods_or_default(),
        window_rows,
        window_clock: window_size.map(Span::value),
        closed: closed.edge(),
        decay,
        max_state_bytes: spec.model_state_cap(),
    })
}

/// Build and validate a [`KnnRegressorCfg`] from a `knn_regressor` spec
/// under `decay`.
pub fn knn_regressor_cfg(spec: &Spec, decay: Decay) -> Result<KnnRegressorCfg, String> {
    const KIND: &str = "knn_regressor";
    let ModelKind::KnnRegressor(t) = &spec.model else {
        return Err(format!(
            "knn_regressor_cfg: spec {:?} is a {} spec, not a knn_regressor spec. Pass a \
             knn_regressor spec.",
            spec.name,
            spec.model.kind_name()
        ));
    };
    let rbf_only = [
        ("kernel", t.kernel.is_some()),
        ("epsilon", t.epsilon.is_some()),
        ("degree", t.degree.is_some()),
        ("smoothing", t.smoothing.is_some()),
    ];
    let aggregation = match t.aggregation.as_deref() {
        None | Some("mean") => {
            if let Some((key, _)) = rbf_only.iter().find(|(_, given)| *given) {
                return Err(format!(
                    "knn_regressor: {key} is a setting of aggregation = \"rbf\", and the aggregation \
                     is the neighbors' mean. Give aggregation = \"rbf\", or leave {key} out."
                ));
            }
            KnnAggregation::Mean
        }
        Some("rbf") => KnnAggregation::Rbf(RbfCfg {
            kernel: RbfKernel::parse(t.kernel.as_deref())?,
            epsilon: t.epsilon,
            degree: t.degree,
            smoothing: t.smoothing.unwrap_or(0.0),
        }),
        Some(other) => {
            return Err(format!(
                "knn_regressor: aggregation must be \"mean\" or \"rbf\", but it is {other:?}. Use one \
                 of those words."
            ));
        }
    };
    let cfg = KnnRegressorCfg {
        knn: knn_of(
            spec,
            KIND,
            t.n_neighbors,
            t.weights.as_deref(),
            t.metric.as_deref(),
            t.scale.as_deref(),
            t.window_rows,
            t.window_size.as_ref(),
            t.closed,
            decay,
        )?,
        n_targets: spec.m(),
        aggregation,
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Build and validate a [`KnnClassifierCfg`] from a `knn_classifier` spec
/// under `decay`.
pub fn knn_classifier_cfg(spec: &Spec, decay: Decay) -> Result<KnnClassifierCfg, String> {
    let ModelKind::KnnClassifier(t) = &spec.model else {
        return Err(format!(
            "knn_classifier_cfg: spec {:?} is a {} spec, not a knn_classifier spec. Pass a \
             knn_classifier spec.",
            spec.name,
            spec.model.kind_name()
        ));
    };
    let cfg = KnnClassifierCfg {
        knn: knn_of(
            spec,
            "knn_classifier",
            t.n_neighbors,
            t.weights.as_deref(),
            t.metric.as_deref(),
            t.scale.as_deref(),
            t.window_rows,
            t.window_size.as_ref(),
            t.closed,
            decay,
        )?,
        n_classes: t.classes.len(),
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Each of the spec's decays, its configuration built and checked: the
/// first refusal, its lines the spec's.
fn check_each_decay(
    spec: &Spec,
    kind: &str,
    build: impl Fn(&Spec, Decay) -> Result<(), String>,
    no: &mut Refusals,
) {
    let decays = spec
        .decays()
        .unwrap_or_else(|_| vec![(String::new(), Decay::Halflife(f64::INFINITY))]);
    for (_, decay) in &decays {
        if let Err(e) = build(spec, *decay) {
            no.refuse(super::wired_trees::prefix_lines(
                &spec.name,
                &format!("{kind}: "),
                e,
            ));
            break;
        }
    }
}

/// Spec-level validation for `knn_regressor`.
pub(super) fn validate_knn_regressor(spec: &Spec, no: &mut Refusals) {
    check_each_decay(
        spec,
        "knn_regressor",
        |s, d| knn_regressor_cfg(s, d).map(|_| ()),
        no,
    );
}

/// Spec-level validation for `knn_classifier`.
pub(super) fn validate_knn_classifier(spec: &Spec, t: &KnnClassifierSpec, no: &mut Refusals) {
    if super::wired_trees::check_classes(spec, "knn_classifier", &t.classes, no) {
        check_each_decay(
            spec,
            "knn_classifier",
            |s, d| knn_classifier_cfg(s, d).map(|_| ()),
            no,
        );
    }
}
