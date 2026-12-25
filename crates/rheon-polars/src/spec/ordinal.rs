//! The cumulative-link spec (`ordinal`): its settings, validation, and the
//! `rheon-core` configuration it builds under a decay.

use rheon_core::{Decay, OrdinalCfg, OrdinalLink, Refusals};
use serde::{Deserialize, Serialize};

use super::{ModelKind, Num, Spec};

/// `ordinal`'s settings: ordered classes from the features by a
/// cumulative-link model (`rheon_core::Ordinal`, whose docs state the
/// math).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OrdinalSpec {
    /// The classes the label column takes, lowest first: their order is
    /// the model's.
    pub classes: Vec<String>,
    /// The latent distribution: `"logit"` (default), `"probit"` or
    /// `"cloglog"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link: Option<String>,
    /// The prior's strength in rows, above 0 (default 1): each class
    /// topped up to `ridge / C` rows, and a ridge of `ridge` rows on the
    /// slopes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ridge: Option<f64>,
    /// A column added to each row's linear predictor, `η = x'β + o`, read
    /// as a feature is (a null skips the row).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset: Option<String>,
    /// Per-group cap in bytes on the start's buffer (default 256 KB, at
    /// most the run's max_total_bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
    /// The gate's limit: a row is served where its expected excess log loss
    /// is at most `max_se² / 8`; above 0, `"inf"` no limit; absent is 1.
    /// Skipped when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_se: Option<Num>,
    /// What the gate holds to that limit: `"log_odds"` (absent), the row's
    /// expected excess log loss and the same with each class at its share
    /// of the stream, or `"probability"`, the row's alone. Skipped when
    /// absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub se_gate: Option<String>,
}

/// Build and validate an [`OrdinalCfg`] from an `ordinal` spec under
/// `decay`.
pub fn ordinal_cfg(spec: &Spec, decay: Decay) -> Result<OrdinalCfg, String> {
    let ModelKind::Ordinal(o) = &spec.model else {
        return Err(format!(
            "ordinal_cfg: spec {:?} is a {} spec, not an ordinal spec. Pass an ordinal spec.",
            spec.name,
            spec.model.kind_name()
        ));
    };
    let cfg = OrdinalCfg {
        n_features: spec.k(),
        n_classes: o.classes.len(),
        link: OrdinalLink::parse(o.link.as_deref())?,
        decay,
        ridge: o.ridge.unwrap_or(rheon_core::DEFAULT_ORDINAL_RIDGE),
        min_weight: spec.min_periods_or_default(),
        offset: o.offset.is_some(),
        max_state_bytes: spec.model_state_cap(),
        max_se: o.max_se.map_or(rheon_core::DEFAULT_ORDINAL_MAX_SE, |n| n.0),
        se_gate: super::multinomial::class_se_gate("ordinal", o.se_gate.as_deref())?,
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Spec-level validation for `ordinal`: its classes, and the configuration
/// each decay builds.
pub(super) fn validate_ordinal(spec: &Spec, o: &OrdinalSpec, no: &mut Refusals) {
    if !super::wired_trees::check_classes(spec, "ordinal", &o.classes, no) {
        return;
    }
    let decays = spec
        .decays()
        .unwrap_or_else(|_| vec![(String::new(), Decay::Halflife(f64::INFINITY))]);
    for (_, decay) in &decays {
        if let Err(e) = ordinal_cfg(spec, *decay) {
            no.refuse(super::wired_trees::prefix_lines(&spec.name, "ordinal: ", e));
            break;
        }
    }
}
