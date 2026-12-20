//! Dynamic factor model spec (`dynamic_factor`): its settings, validation,
//! and `rheon-core` config builder.

use rheon_core::{Decay, DynamicFactorCfg, DynamicFactorParams, Refusals};
use serde::{Deserialize, Serialize};

use super::{ModelKind, Spec};

/// Settings for a dynamic factor model (`rheon_core::DynamicFactor`): the
/// targets are its series, observed through `factors` common factors that
/// follow a VAR(`factor_order`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DynamicFactorSpec {
    /// The common factors, at least 1 and fewer than the targets.
    pub factors: usize,
    /// The factors' VAR order (default 1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub factor_order: Option<usize>,
    /// The fixed-lag smoother's lag in learned rows: each learned row also
    /// writes the factors of the row this many learned rows back, given
    /// every row up to it. Absent is no smoother.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smooth_lag: Option<usize>,
    /// Given parameters, statsmodels' flat `DynamicFactor(...).params`
    /// (loadings a series at a time, each series' intercept with
    /// `fit_intercept`, the idiosyncratic variances, then the VAR a factor's
    /// equation at a time): the filter runs at them and nothing is
    /// estimated. Absent, they are estimated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<Vec<f64>>,
    /// The bytes a group's state may hold, the start's buffer included.
    /// Default 256 KB, at most the run's max_total_bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
}

/// A `dynamic_factor` spec's [`DynamicFactorCfg`] under `decay`. Every value
/// is the model's own to check.
pub fn dynamic_factor_cfg(spec: &Spec, decay: Decay) -> Result<DynamicFactorCfg, String> {
    let ModelKind::DynamicFactor(d) = &spec.model else {
        return Err(format!(
            "dynamic_factor_cfg: spec {:?} is a {} spec, not a dynamic_factor spec. Pass a \
             dynamic_factor spec.",
            spec.name,
            spec.model.kind_name()
        ));
    };
    let (n, r, p) = (spec.m(), d.factors, d.factor_order.unwrap_or(1));
    let params = match &d.params {
        None => None,
        Some(flat) => Some(
            DynamicFactorParams::from_flat(flat, n, r, p, spec.fit_intercept).ok_or_else(
                || {
                    format!(
                        "dynamic_factor: params must hold {} values, statsmodels' \
                         DynamicFactor(...).param_names for {n} series, {r} factors and order \
                         {p}{} (the loadings, {}the variances, then the factors' VAR), but it \
                         holds {}. Give the fitted model's .params.",
                        DynamicFactorParams::flat_len(n, r, p, spec.fit_intercept),
                        if spec.fit_intercept {
                            " with a constant exog"
                        } else {
                            ""
                        },
                        if spec.fit_intercept {
                            "the constant's betas, "
                        } else {
                            ""
                        },
                        flat.len()
                    )
                },
            )?,
        ),
    };
    let cfg = DynamicFactorCfg {
        n_targets: n,
        factors: r,
        factor_order: p,
        fit_intercept: spec.fit_intercept,
        params,
        smooth_lag: d.smooth_lag,
        decay,
        min_weight: spec.min_periods_or_default(),
        max_state_bytes: spec.model_state_cap(),
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Spec-level validation for `dynamic_factor`: the model's own checks,
/// under the first decay the spec's grid gives.
pub(super) fn validate_dynamic_factor(spec: &Spec, no: &mut Refusals) {
    let decays = spec
        .decays()
        .unwrap_or_else(|_| vec![(String::new(), Decay::Halflife(f64::INFINITY))]);
    if let Some((_, decay)) = decays.first() {
        no.take(dynamic_factor_cfg(spec, *decay).map(|_| ()).map_err(|e| {
            format!(
                "spec {:?}: {}",
                spec.name,
                e.trim_start_matches("dynamic_factor: ")
            )
        }));
    }
}
