//! The softmax logistic regression spec (`multinomial`): its settings,
//! validation, and the `rheon-core` configuration it builds under a decay.

use rheon_core::{ClassSeGate, Decay, MultinomialCfg, Refusals};
use serde::{Deserialize, Serialize};

use super::{ModelKind, Num, Spec};

/// `multinomial`'s settings: unordered classes from the features by
/// softmax logistic regression (`rheon_core::Multinomial`, whose docs state
/// the math).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultinomialSpec {
    /// The classes the label column takes, in the order their
    /// probabilities are written.
    pub classes: Vec<String>,
    /// The prior's pseudo-rows, above 0 (default 1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ridge: Option<f64>,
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
    /// One column a class, in the order of `classes`, added to that
    /// class's score, `z_c = x̃'β_c + o_c`, read as features are (a null
    /// skips the row). Skipped when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset: Option<Vec<String>>,
}

/// A classifier's `se_gate`, by `glm`'s two words, or the refusal naming
/// them.
pub(super) fn class_se_gate(kind: &str, word: Option<&str>) -> Result<ClassSeGate, String> {
    match word {
        None | Some("log_odds") => Ok(ClassSeGate::LogOdds),
        Some("probability") => Ok(ClassSeGate::Probability),
        Some(other) => Err(format!(
            "{kind}: {}",
            super::words_refusal("se_gate", &crate::stream::GLM_SE_GATES, other)
        )),
    }
}

/// Build and validate a [`MultinomialCfg`] from a `multinomial` spec under
/// `decay`.
pub fn multinomial_cfg(spec: &Spec, decay: Decay) -> Result<MultinomialCfg, String> {
    let ModelKind::Multinomial(m) = &spec.model else {
        return Err(format!(
            "multinomial_cfg: spec {:?} is a {} spec, not a multinomial spec. Pass a \
             multinomial spec.",
            spec.name,
            spec.model.kind_name()
        ));
    };
    let cfg = MultinomialCfg {
        n_features: spec.k(),
        n_classes: m.classes.len(),
        fit_intercept: spec.fit_intercept,
        decay,
        ridge: m.ridge.unwrap_or(rheon_core::DEFAULT_MULTINOMIAL_RIDGE),
        min_weight: spec.min_periods_or_default(),
        max_state_bytes: spec.model_state_cap(),
        max_se: m
            .max_se
            .map_or(rheon_core::DEFAULT_MULTINOMIAL_MAX_SE, |n| n.0),
        se_gate: class_se_gate("multinomial", m.se_gate.as_deref())?,
        offset: m.offset.is_some(),
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Spec-level validation for `multinomial`: its classes, and the
/// configuration each decay builds.
pub(super) fn validate_multinomial(spec: &Spec, m: &MultinomialSpec, no: &mut Refusals) {
    if !super::wired_trees::check_classes(spec, "multinomial", &m.classes, no) {
        return;
    }
    if let Some(off) = &m.offset {
        let name = &spec.name;
        if off.len() != m.classes.len() {
            no.refuse(format!(
                "spec {name:?}: multinomial: offset names {} columns, but there are {} \
                 classes. Name one column a class, in the order of classes.",
                off.len(),
                m.classes.len()
            ));
            return;
        }
        for (i, c) in off.iter().enumerate() {
            if off[..i].contains(c) || spec.features.contains(c) {
                no.refuse(format!(
                    "spec {name:?}: multinomial: offset names {c:?} twice, or as a feature \
                     too. Name each class's offset column once, apart from the features."
                ));
                return;
            }
        }
    }
    let decays = spec
        .decays()
        .unwrap_or_else(|_| vec![(String::new(), Decay::Halflife(f64::INFINITY))]);
    for (_, decay) in &decays {
        if let Err(e) = multinomial_cfg(spec, *decay) {
            no.refuse(super::wired_trees::prefix_lines(
                &spec.name,
                "multinomial: ",
                e,
            ));
            break;
        }
    }
}
