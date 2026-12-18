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

/// Whether a read of `model` before the row is below the floor `top`: each
/// target's Kish size under the default floor, else each target's weight
/// (the shared one where the model keeps no other). The weight is not read
/// under the default floor, where small weights would take it below the
/// floor on every row. The sizes read land in `kish` for the row's gate.
pub(super) fn read_below_floor(
    model: &super::AnyModel,
    kish_min_weight: bool,
    top: f64,
    kish: &mut Vec<f64>,
    tn: &mut Vec<f64>,
) -> bool {
    if kish_min_weight {
        model.target_kish_into(kish);
        kish.iter().any(|&k| k < top)
    } else if model.target_n_eff_into(tn) {
        tn.iter().any(|&w| w < top)
    } else {
        model.n_eff() < top
    }
}

/// The closes of the bank's rules (`group_close`) in a chunk, in row
/// order. Each starts a fresh stream at its row, whose clock holds no row
/// to step from: a step back across a close is no step back, in one chunk
/// as across two.
pub(super) struct Closes<'a> {
    bounds: &'a [crate::bank::CloseBound],
    next: usize,
}

impl<'a> Closes<'a> {
    pub(super) fn new(bounds: Option<&'a Vec<crate::bank::CloseBound>>) -> Self {
        Self {
            bounds: bounds.map_or(&[], Vec::as_slice),
            next: 0,
        }
    }

    /// Whether a close starts a fresh stream at row `ri`, read in order.
    pub(super) fn at(&mut self, ri: usize) -> bool {
        let start = self.next;
        while self.bounds.get(self.next).is_some_and(|b| b.pos == ri) {
            self.next += 1;
        }
        self.next > start
    }
}
