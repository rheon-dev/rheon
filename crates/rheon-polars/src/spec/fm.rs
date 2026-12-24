//! Factorization machine spec (`fm`, plain or field-aware): its settings,
//! validation, and `rheon-core` config builder.

use rheon_core::{Decay, FmCfg, FmLoss, LearningRate};
use serde::{Deserialize, Serialize};

use super::{ModelKind, Spec};

/// Settings for an online factorization machine (`rheon_core::Fm`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmSpec {
    /// `"squared"` (default) or `"logistic"`, a probability against a 0/1 label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loss: Option<String>,
    /// The latent vectors' length `k` (default 10).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_factors: Option<usize>,
    /// The rate's numerator (default 1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub learning_rate: Option<f64>,
    /// `"inv_scaling"` (default) or `"constant"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schedule: Option<String>,
    /// `inv_scaling`'s power (default 1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power: Option<f64>,
    /// The latents' rate over the weights' (default 8).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latent_rate: Option<f64>,
    /// Ridge on the standardized linear weights (default 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l2: Option<f64>,
    /// Ridge on the latents, in the target's spread (default 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l2_latent: Option<f64>,
    /// The pairs' share of the score at the start, in target spreads
    /// (default 0.01).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub init_scale: Option<f64>,
    /// The seed of the initial latents' draws (default 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Field-aware: one field label per feature, in the features' order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fields: Option<Vec<String>>,
    /// Per-group state cap in bytes (default 256 KB, at most the run's
    /// max_total_bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
}

/// Each feature's field as an index, in order of the labels' first
/// appearance.
fn field_indices(labels: &[String]) -> Vec<u32> {
    let mut seen: Vec<&str> = Vec::new();
    labels
        .iter()
        .map(|l| {
            let i = seen
                .iter()
                .position(|s| *s == l.as_str())
                .unwrap_or_else(|| {
                    seen.push(l);
                    seen.len() - 1
                });
            i as u32
        })
        .collect()
}

/// Build and validate an [`FmCfg`] from a spec, for the group whose draw
/// coordinate is `group_hash` and the spec's `slot`.
pub fn fm_cfg(spec: &Spec, decay: Decay, group_hash: u64, slot: u64) -> Result<FmCfg, String> {
    let ModelKind::Fm(f) = &spec.model else {
        return Err(format!(
            "fm_cfg: spec {:?} is a {} spec, not an fm spec. Pass an fm spec.",
            spec.name,
            spec.model.kind_name()
        ));
    };
    let mut no = rheon_core::Refusals::new();
    let loss = no.value(match f.loss.as_deref().unwrap_or("squared") {
        "squared" => Ok(FmLoss::Squared),
        "logistic" => Ok(FmLoss::Logistic),
        other => Err(format!(
            "fm: {}",
            crate::words_refusal("loss", &["squared", "logistic"], other)
        )),
    });
    let schedule = no.value(match f.schedule.as_deref().unwrap_or("inv_scaling") {
        "constant" => Ok(LearningRate::Constant),
        "inv_scaling" => Ok(LearningRate::InvScaling {
            power: f.power.unwrap_or(1.0),
        }),
        "adagrad" => Err(
            "fm: schedule \"adagrad\" is not available: the model already divides each \
             parameter's step by its own curvature, which is what AdaGrad's sums estimate. Use \
             \"inv_scaling\" or \"constant\"."
                .to_string(),
        ),
        other => Err(format!(
            "fm: {}",
            crate::words_refusal("schedule", &["inv_scaling", "constant"], other)
        )),
    });
    if f.power.is_some() && !matches!(f.schedule.as_deref(), None | Some("inv_scaling")) {
        no.refuse(
            "fm: power is inv_scaling's, but schedule is not \"inv_scaling\". Leave out power, \
             or set schedule=\"inv_scaling\"."
                .to_string(),
        );
    }
    if let Some(labels) = &f.fields
        && labels.len() != spec.k()
    {
        no.refuse(format!(
            "fm: fields gives {} labels for {} features: each feature takes the label of its \
             field, in the features' order. Give one label a feature.",
            labels.len(),
            spec.k()
        ));
    }
    no.finish()?;
    let (Some(loss), Some(schedule)) = (loss, schedule) else {
        unreachable!("a refused word is in the refusal just returned");
    };
    let d = FmCfg::default();
    let cfg = FmCfg {
        n_features: spec.k(),
        n_targets: spec.m(),
        fit_intercept: spec.fit_intercept,
        decay,
        loss,
        n_factors: f.n_factors.unwrap_or(d.n_factors),
        learning_rate: f.learning_rate.unwrap_or(d.learning_rate),
        schedule,
        l2: f.l2.unwrap_or(d.l2),
        l2_latent: f.l2_latent.unwrap_or(d.l2_latent),
        latent_rate: f.latent_rate.unwrap_or(d.latent_rate),
        init_scale: f.init_scale.unwrap_or(d.init_scale),
        seed: f.seed.unwrap_or(d.seed),
        group_hash,
        slot,
        fields: f.fields.as_deref().map(field_indices),
        min_weight: spec.min_periods_or_default(),
        max_state_bytes: spec.model_state_cap(),
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Spec-level validation for `fm`: the config the first decay builds.
pub(super) fn validate_fm(spec: &Spec, no: &mut rheon_core::Refusals) {
    let decay = spec
        .decays()
        .ok()
        .and_then(|d| d.first().map(|(_, d)| *d))
        .unwrap_or(Decay::Halflife(f64::INFINITY));
    no.take(
        fm_cfg(spec, decay, 0, 0)
            .map(|_| ())
            .map_err(|e| super::wired_trees::prefix_lines(&spec.name, "fm: ", e)),
    );
}

#[cfg(test)]
mod tests {
    use super::field_indices;

    #[test]
    fn fields_are_numbered_by_first_appearance() {
        let l = |s: &[&str]| s.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        assert_eq!(
            field_indices(&l(&["user", "item", "user", "ctx"])),
            [0, 1, 0, 2]
        );
    }
}
