//! Censored regression spec (`tobit`): its settings, validation, and
//! `rheon-core` config builder.

use rheon_core::{Decay, Refusals, TobitCfg};
use serde::{Deserialize, Serialize};

use super::{ModelKind, Spec};

/// Settings for censored regression (`rheon_core::Tobit`): each target is a
/// normal latent value seen through its limits, a value at or below the
/// lower limit known only to be there, and one at or above the upper limit
/// likewise.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TobitSpec {
    /// The lower limit, a finite number. Skipped when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left: Option<f64>,
    /// The upper limit, a finite number above `left`. Skipped when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub right: Option<f64>,
    /// A column of each row's lower limit, read as a feature is (a null
    /// skips the row). Skipped when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left_column: Option<String>,
    /// A column of each row's upper limit, read as a feature is (a null
    /// skips the row). Skipped when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub right_column: Option<String>,
    /// A column added to each row's latent mean, `μ = x̃'β + o`, read as a
    /// feature is (a null skips the row). Skipped when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset: Option<String>,
    /// The bytes a group's state may hold, the start's buffer included.
    /// Default 256 KB, at most the run's max_total_bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
}

impl TobitSpec {
    /// The columns a row carries after its features, in the order the
    /// model reads them: the offset, the lower limit, the upper limit,
    /// each where the spec names one.
    pub fn row_extra_columns(&self) -> Vec<&str> {
        self.offset
            .iter()
            .chain(&self.left_column)
            .chain(&self.right_column)
            .map(String::as_str)
            .collect()
    }

    /// Row-specific censoring limits `(left, right)` extracted from a row's
    /// `xs` slice (`k` features + optional offset + optional limit columns).
    #[inline]
    pub fn row_limits(&self, k: usize, xs: &[f64]) -> (Option<f64>, Option<f64>) {
        let mut idx = k + usize::from(self.offset.is_some());
        let lo = if self.left_column.is_some() {
            let v = xs.get(idx).copied();
            idx += 1;
            v
        } else {
            self.left
        };
        let hi = if self.right_column.is_some() {
            xs.get(idx).copied()
        } else {
            self.right
        };
        (lo, hi)
    }
}

impl Spec {
    /// For a `tobit` spec, extract this row's censoring limits `(left, right)`;
    /// returns `None` for all other model kinds.
    #[inline]
    pub fn tobit_row_limits(&self, xs: &[f64]) -> Option<(Option<f64>, Option<f64>)> {
        match &self.model {
            ModelKind::Tobit(tb) => Some(tb.row_limits(self.k(), xs)),
            _ => None,
        }
    }
}

/// A `tobit` spec's [`TobitCfg`] under `decay`. Every value is the model's
/// own to check.
pub fn tobit_cfg(spec: &Spec, decay: Decay) -> Result<TobitCfg, String> {
    let ModelKind::Tobit(t) = &spec.model else {
        return Err(format!(
            "tobit_cfg: spec {:?} is a {} spec, not a tobit spec. Pass a tobit spec.",
            spec.name,
            spec.model.kind_name()
        ));
    };
    let cfg = TobitCfg {
        n_features: spec.k(),
        n_targets: spec.m(),
        fit_intercept: spec.fit_intercept,
        decay,
        left: t.left,
        right: t.right,
        left_column: t.left_column.is_some(),
        right_column: t.right_column.is_some(),
        offset: t.offset.is_some(),
        min_weight: spec.min_periods_or_default(),
        max_state_bytes: spec.model_state_cap(),
        brackets: if spec.targets.any_bracket() {
            spec.targets.defs().iter().map(|t| t.is_bracket()).collect()
        } else {
            Vec::new()
        },
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Spec-level validation for `tobit`: the model's own checks, under the
/// first decay the spec's grid gives.
pub(super) fn validate_tobit(spec: &Spec, no: &mut Refusals) {
    // `coef` names the noise's scale `sigma` after the slopes, so a feature
    // of that name would give two coefficients one name, as a feature named
    // `intercept` would beside the fit's own constant.
    if spec.features.iter().any(|f| f == "sigma") {
        no.refuse(format!(
            "spec {:?}: features lists \"sigma\", but tobit names the noise's standard \
             deviation \"sigma\" in coef and the bank's tables, so two coefficients would \
             share one name. Rename the column.",
            spec.name
        ));
    }
    let decays = spec
        .decays()
        .unwrap_or_else(|_| vec![(String::new(), Decay::Halflife(f64::INFINITY))]);
    if let Some((_, decay)) = decays.first() {
        no.take(
            tobit_cfg(spec, *decay)
                .map(|_| ())
                .map_err(|e| format!("spec {:?}: {}", spec.name, e.trim_start_matches("tobit: "))),
        );
    }
}
