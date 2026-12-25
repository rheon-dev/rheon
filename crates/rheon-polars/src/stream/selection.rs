//! The score `emit_selected` and `emit_averaged` rank a grid's slots on.
//!
//! Two slots' losses on a row share the row's noise. Averaged over the same
//! rows at the same weights the noise cancels in their difference; averaged
//! over each slot's own memory, as each slot's `sigma` is, it does not, and
//! the shortest slot's score is as noisy as the differences being ranked.
//! So each slot keeps a second EW mean, of its raw squared out-of-sample
//! residuals, at one memory for the whole grid (`selection_half_life`):
//!
//! ```text
//! S ← (λ W S + w e²) / (λ W + w),   W ← λ W + w,   R ← λ R + 1
//! ```
//!
//! over the rows the slot's spread folds, `λ` the selection memory's factor
//! on the row's clock step, read before the row. `R`, the score's rows
//! decayed, is the average's default sharpness: under forgetting the slot's
//! log-likelihood is `−(R/2)·S/σ²`, so the posterior weight is
//! `exp(−(R/2)(S/S_best − 1))`. A selection never takes a slot that does not
//! predict on the row.
//!
//! A row learned late, behind newer ones, is aged by the score's own `λ` too,
//! not by its model's: at an age `a` its weight is `λ^a w` and it is `λ^a` of
//! a row in `R`, so the score is the one its rows give in their own places.

use rheon_core::Decay;
use serde::{Deserialize, Serialize};

use crate::spec::Spec;

/// One slot's score: its mean, its weight and its decayed count of rows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Score(pub f64, pub f64, pub f64);

/// A fresh stream's scores: a slot list per instance where the spec ranks
/// on one memory ([`Spec::ranks_on_score`]), none otherwise.
pub(super) fn fresh(spec: &Spec, slots: &[usize]) -> Vec<Vec<Score>> {
    if !spec.ranks_on_score() {
        return Vec::new();
    }
    slots.iter().map(|&n| vec![Score::default(); n]).collect()
}

/// Fold a row's residuals into `scores`, aged by `decay` over `d_clock`:
/// a slot with a residual and a weight above 0 takes it, every other ages.
/// `w` is the row's own weight, and `age` how far a row learned late sits
/// behind the newest one learned, 0 for a row in its place.
pub(super) fn fold(
    scores: &mut [Score],
    decay: Decay,
    d_clock: f64,
    r: &[f64],
    (w, age): (f64, f64),
) {
    let lam = decay.factor(d_clock);
    let (w, row) = if age > 0.0 {
        let f = decay.factor(age);
        (w * f, f)
    } else {
        (w, 1.0)
    };
    for (slot, s) in scores.iter_mut().enumerate() {
        let rv = r.get(slot).copied().unwrap_or(f64::NAN);
        let aged = lam * s.1;
        if rv.is_finite() && w > 0.0 {
            let w_new = aged + w;
            let next = (aged * s.0 + w * rv * rv) / w_new;
            if next.is_finite() {
                *s = Score(next, w_new, lam * s.2 + row);
                continue;
            }
        }
        *s = Score(s.0, aged, lam * s.2);
    }
}

/// Each slot's score and count before the row into `score` and `rows` at
/// `slot · n_rows + ri`: NaN for a slot with no weight yet.
pub(super) fn emit(
    scores: &[Score],
    score: &mut [f64],
    rows: &mut [f64],
    n_rows: usize,
    ri: usize,
) {
    for (slot, s) in scores.iter().enumerate() {
        let at = slot * n_rows + ri;
        if at >= score.len() {
            break;
        }
        let ok = s.1 > 0.0;
        score[at] = if ok { s.0 } else { f64::NAN };
        rows[at] = if ok { s.2 } else { f64::NAN };
    }
}

/// The scores [`super::Persisted::selection`] keeps, per model instance:
/// none where no grid ranks on them.
#[allow(clippy::box_collection)]
pub(crate) fn slots(kept: &mut Option<Box<Vec<Vec<Score>>>>) -> &mut [Vec<Score>] {
    kept.as_deref_mut().map_or(&mut [], Vec::as_mut_slice)
}

#[cfg(test)]
#[path = "selection/cd_tests.rs"]
mod cd_tests;
