//! The per-target readiness gates' small reads: a target's floor by its
//! weight or its Kish size, and the slot predictions kept before a gate
//! withholds them. Split from `stream.rs` to keep it under the repository's
//! file-size cap.

/// Target `tj`'s Kish size as the row's read gated on it: the step's
/// ([`rheon_core::Step::target_kish`]), which a step and a read fill from
/// the state before the row and a read that trims a window writes over;
/// else none. A model that keeps one size for every target (`ew_cov`,
/// `ew_class`) reports it once, as it reports one shared weight.
#[inline]
pub(super) fn kish_of(step_kish: &[f64], tj: usize) -> f64 {
    match step_kish {
        [only] => *only,
        v => v.get(tj).copied().unwrap_or(0.0),
    }
}

/// Whether target `target`'s Kish size `n` is short of its floor: met
/// within the rounding a computed size carries
/// ([`rheon_core::kish_meets`]).
#[inline]
pub(super) fn kish_below(n: f64, min_weight: &[f64], target: usize) -> bool {
    min_weight
        .get(target)
        .is_some_and(|t| !rheon_core::kish_meets(n, *t))
}

/// True when this target has not reached its own warmup threshold yet.
#[inline]
pub(super) fn step_n_eff_below(n_eff: f64, min_weight: &[f64], target: usize) -> bool {
    min_weight.get(target).is_some_and(|t| n_eff < *t)
}

/// Keep each slot's prediction as the step gave it, once, before the first
/// readiness gate withholds any of it, where the spread folds the
/// predictions a gate withholds ([`Persisted::ungated_spread`]).
#[inline]
pub(super) fn keep_ungated(keep: bool, kept: &mut bool, ungated: &mut Vec<f64>, pred: &[f64]) {
    if keep && !*kept {
        ungated.clear();
        ungated.extend_from_slice(pred);
        *kept = true;
    }
}
