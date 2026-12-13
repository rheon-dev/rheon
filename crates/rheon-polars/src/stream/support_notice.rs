//! Support-dominance notice (RUN-03 notice wording and RUN-05 undecayed
//! mean-scale trigger).
//!
//! When a coefficient's data share `support_coef` is below 0.5 on an accepted
//! prediction, the notice fires once per instance:
//! - On a decayed stream (`learned.is_finite()`), once `settled_enough(learned)`
//!   holds (`>= 0.95`), keeping the rule calibrated for decayed streams.
//! - On an undecayed (`half_life = inf`, `learned.is_nan()`) mean-scale stream
//!   (where `settled_frac` is `NaN` forever), once the chi-squared upper
//!   confidence bound on the feature's partial variance falls below the
//!   penalty at spending level `alpha = 1e-4` over doublings of Kish degrees
//!   of freedom `nu = n_kish - (k_sub - 1)` (FABLE-C §7).
//! - Undecayed sum-scale streams stay silent because their data share grows
//!   monotonically with sample size.

use super::{AnyModel, Notified, combos, settled_enough, standardizes};
use crate::spec::{ModelKind, RidgeScale, Spec};

/// Familywise type-I level for the undecayed (`half_life = inf`) mean-scale
/// ridge-dominance notice, spent across doublings of Kish degrees of freedom
/// via `alpha / (j * (j + 1))`.
pub(crate) const SUPPORT_UCB_ALPHA: f64 = 1e-4;

/// Whether `spec` uses a sum-scale penalty (`ridge_scale = "sum"`), whose
/// data share grows with sample size under `half_life = inf`.
fn is_ridge_scale_sum(spec: &Spec) -> bool {
    matches!(
        spec.model,
        ModelKind::EwRidge {
            ridge_scale: RidgeScale::Sum,
            ..
        } | ModelKind::Huber {
            ridge_scale: RidgeScale::Sum,
            ..
        }
    )
}

/// Number of coefficients (including intercept when fitted) in combo `ci`.
fn combo_k_total(spec: &Spec, ci: usize) -> usize {
    let off = usize::from(spec.fit_intercept);
    let nf = match &spec.model {
        ModelKind::EwRidge {
            feature_sets: Some(sets),
            ..
        } => {
            let nr = spec.resolved_ridge().0.len().max(1);
            sets.get(ci / nr).map_or(spec.k(), |(_, cols)| cols.len())
        }
        ModelKind::Huber {
            feature_sets: Some(sets),
            ..
        } => sets.get(ci).map_or(spec.k(), |(_, cols)| cols.len()),
        _ => spec.k(),
    };
    nf + off
}

/// Ridge value (absolute or relative factor) for combo `ci`.
fn combo_ridge(spec: &Spec, ci: usize) -> f64 {
    let (ridges, _) = spec.resolved_ridge();
    if ridges.is_empty() {
        return 0.0;
    }
    match &spec.model {
        ModelKind::EwRidge { .. } => ridges[ci % ridges.len()],
        _ => ridges[0],
    }
}

/// Whether the user explicitly supplied `ridge_factor` on `spec`.
fn has_explicit_ridge_factor(spec: &Spec) -> bool {
    matches!(
        spec.model,
        ModelKind::EwRidge {
            ridge_factor: Some(_),
            ..
        } | ModelKind::Huber {
            ridge_factor: Some(_),
            ..
        } | ModelKind::Quantile {
            ridge_factor: Some(_),
            ..
        }
    )
}

/// Under `half_life = inf` (`learned.is_nan()`), test whether `share` (in
/// `[0, 0.5)`) proves that the true data share is below `0.5` at doubling-spent
/// level [`SUPPORT_UCB_ALPHA`].
fn undecayed_ucb_below_half(n_kish: f64, k_sub: usize, share: f64) -> bool {
    let nu = n_kish - k_sub.saturating_sub(1) as f64;
    if !(nu.is_finite() && nu >= 1.0 && n_kish.is_finite() && n_kish > 0.0) {
        return false;
    }
    let stage = (nu.log2().floor().max(0.0) as u32).saturating_add(1);
    let alpha_j = rheon_core::special::spent_level(SUPPORT_UCB_ALPHA, stage);
    let ratio = if share <= 0.0 {
        0.0
    } else {
        share / (1.0 - share)
    };
    let p = rheon_core::special::gammainc(0.5 * nu, 0.5 * n_kish * ratio);
    p.is_finite() && p <= alpha_j
}

/// Check `support` for ridge dominance and raise the notice at most once per
/// instance.
#[allow(clippy::too_many_arguments)]
pub(super) fn check_support_notice(
    spec: &Spec,
    fit: &AnyModel,
    notified: &mut Notified,
    reason: u8,
    learned: f64,
    pred_finite: bool,
    support: &[f64],
) {
    if notified.support
        || spec.model.has_dynamic_prior()
        || reason != 0
        || !pred_finite
        || support.is_empty()
    {
        return;
    }
    let decayed = learned.is_finite();
    if decayed && !settled_enough(learned) {
        return;
    }
    if !decayed && is_ridge_scale_sum(spec) {
        return;
    }
    let k_total = spec.k() + usize::from(spec.fit_intercept);
    let Some((i, &share)) = support
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .min_by(|a, b| a.1.total_cmp(b.1))
    else {
        return;
    };
    if share >= 0.5 {
        return;
    }
    let slot = i / k_total;
    let n_combos = combos(spec).len().max(1);
    let ci = slot % n_combos;
    if !decayed {
        let target = slot / n_combos;
        let Some(n_kish) = fit
            .support_kish()
            .and_then(|v| v.get(target).copied().flatten())
        else {
            return;
        };
        if !undecayed_ucb_below_half(n_kish, combo_k_total(spec, ci), share) {
            return;
        }
    }
    let feature = spec
        .features
        .get(i % k_total - usize::from(spec.fit_intercept))
        .map_or("?", String::as_str);
    notified.support = true;
    // Three figures (WRITING §11): two decimals read a share of 0.004 as
    // "0.00 data and 1.00 ridge".
    let (data, ridge) = {
        use crate::figures::{Round, three_figures};
        (
            three_figures(share, Round::Down),
            three_figures(1.0 - share, Round::Up),
        )
    };
    let (_, is_relative) = spec.resolved_ridge();
    let slot_ridge = combo_ridge(spec, ci);
    let msg = if !is_relative && slot_ridge == 0.0 {
        format!(
            "the coefficient of {feature:?} is {data} data and {ridge} solver jitter (ridge is \
             0), so its support_coef is below 0.5 and the rows do not determine it. Where the \
             column duplicates another or is constant, predictions are unaffected but the \
             coefficient's split among such columns is arbitrary. Remove the duplicated or \
             constant column."
        )
    } else if is_relative && has_explicit_ridge_factor(spec) {
        format!(
            "the coefficient of {feature:?} is {data} data and {ridge} ridge, so its \
             support_coef is below 0.5 and the rows do not determine it. Where the column \
             duplicates another or is constant, predictions are unaffected but the coefficient's \
             split among such columns is arbitrary, and where ridge_factor is at least 1, the \
             ridge shrinks the coefficient toward 0. Remove the duplicated or constant column, \
             or lower ridge_factor below 1."
        )
    } else if is_relative {
        format!(
            "the coefficient of {feature:?} is {data} data and {ridge} ridge, so its \
             support_coef is below 0.5 and the rows do not determine it. Where the column \
             duplicates another or is constant, predictions are unaffected but the coefficient's \
             split among such columns is arbitrary. Remove the duplicated or constant column."
        )
    } else {
        // Under `standardize` the ridge competes with a standardized feature's
        // variance, 1; otherwise with the feature's own.
        let below = if standardizes(spec) {
            "1, a standardized feature's variance"
        } else {
            "the feature's variance"
        };
        format!(
            "the coefficient of {feature:?} is {data} data and {ridge} ridge, so \
             its support_coef is below 0.5 and the rows do not determine it. Where \
             the column duplicates another or is constant, predictions are \
             unaffected but the coefficient's split among such columns is arbitrary, \
             and where the ridge is as large as {below}, the ridge shrinks the \
             coefficient toward 0. Remove the duplicated or constant column, or \
             lower ridge below {below}."
        )
    };
    notified.raise(msg);
}
