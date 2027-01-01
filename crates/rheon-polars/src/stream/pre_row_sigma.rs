//! The residual spread a row reads, moved out of `stream.rs`, which is held
//! to the size a source file may reach (task 368).

use super::*;

/// A slot's `sigma` as the row finds it: read from the state BEFORE this
/// row's residual is folded in, so `zscore` is out-of-sample like the
/// prediction it scales -- under a window (`ring`), inside it, where the
/// model reads its fit (review 2026-09-12, S1). NaN for a slot with no
/// weight yet, none inside the window, or a spread that is lost
/// ([`lost_into`]).
///
/// One slot at a time, where it is read: a held row's record reads it for
/// the conformal radius the row is shown (the tracker's multiplier times
/// it, task 368), and the residual loop reads it beside each residual. A
/// pass of its own over every slot, before the record, put a call and a
/// loop on every row of every spec, conformal or not (task 372).
/// A slot's spread as the rows find it: `(resid_w, resid_var, eps, lost)`,
/// `eps` each slot's deflator ([`Persisted::bound_warmup`]), empty where the
/// spread folds the residuals as they are, and `lost` the slots whose spread
/// has no digit left ([`lost_into`]), empty where none is.
pub(super) type Spread<'a> = (&'a [f64], &'a [f64], &'a [f64], &'a [bool]);

/// The slots whose spread is lost: the window holds rows of a file saved
/// before it kept their own sums, whose difference left only rounding, and
/// the model's window says that the target moved there while a value far off,
/// since gone, took every digit of its variance
/// ([`rheon_core::EwRidge::spreads_lost`]; docs/PLAN.md task 981). The far
/// row's squared residual is what the spread lost its digits to as well, so
/// it is unknown, not the 0 or the remainder it reads. Read before the row's
/// step, as the spread is. `lost` is left empty where no slot is.
#[inline]
pub(super) fn lost_into(
    ring: Option<&ResidWindow>,
    (resid_w, resid_var): (&[f64], &[f64]),
    model: &AnyModel,
    lost: &mut Vec<bool>,
) {
    lost.clear();
    let Some(ring) = ring else { return };
    let slots = resid_w.len();
    let gone = |s: usize| ring.unresolved(s, resid_w[s], resid_var[s]);
    if (0..slots).any(gone)
        && let Some(targets) = model.spreads_lost()
    {
        let per_target = slots / targets.len();
        lost.extend((0..slots).map(|s| targets[s / per_target] && gone(s)));
    }
}

/// Under the bound warm-up the spread folds each residual over its row's
/// deflator, so the row's predictive `sigma` is `eps · sqrt(S)` (for `sigma`,
/// `zscore`, conformal intervals and drift) while the underlying noise scale
/// is `sqrt(S)` (for `se_coef`: a coefficient's standard error has no next-row
/// leverage factor; RDG-03). Both are `NaN` where `eps` is infinite.
#[inline]
pub(super) fn pre_row_sigma_pair(
    ring: Option<&ResidWindow>,
    (resid_w, resid_var, eps, lost): Spread<'_>,
    slot: usize,
) -> (f64, f64) {
    if lost.get(slot) == Some(&true) {
        return (f64::NAN, f64::NAN);
    }
    let (w, var) = (resid_w[slot], resid_var[slot]);
    let var = match ring {
        Some(ring) => ring.inside(slot, w, var),
        None => (w > 0.0).then_some(var),
    };
    let sd = var.map_or(f64::NAN, |var| var.max(0.0).sqrt());
    match eps.get(slot) {
        None => (sd, sd),
        Some(&e) if e.is_finite() => (e * sd, sd),
        Some(_) => (f64::NAN, f64::NAN),
    }
}

/// Predictive `sigma` (`eps · sqrt(S)` under the bound warm-up, `sqrt(S)`
/// otherwise), `NaN` when the slot has no weight or `eps` is non-finite.
#[inline]
pub(super) fn pre_row_sigma(ring: Option<&ResidWindow>, spread: Spread<'_>, slot: usize) -> f64 {
    pre_row_sigma_pair(ring, spread, slot).0
}
