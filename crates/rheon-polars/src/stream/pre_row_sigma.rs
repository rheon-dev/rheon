//! The residual spread a row reads, moved out of `stream.rs`, which is held
//! to the size a source file may reach (task 368).

use super::*;

/// A slot's `sigma` as the row finds it: read from the state BEFORE this
/// row's residual is folded in, so `zscore` is out-of-sample like the
/// prediction it scales -- under a window (`ring`), inside it, where the
/// model reads its fit (review 2026-09-12, S1). NaN for a slot with no
/// weight yet, or none inside the window.
///
/// One slot at a time, where it is read: a held row's record reads it for
/// the conformal radius the row is shown (the tracker's multiplier times
/// it, task 368), and the residual loop reads it beside each residual. A
/// pass of its own over every slot, before the record, put a call and a
/// loop on every row of every spec, conformal or not (task 372).
/// A slot's spread as the rows find it: `(resid_w, resid_var, eps)`, `eps`
/// each slot's deflator ([`Persisted::bound_warmup`]), empty where the
/// spread folds the residuals as they are.
pub(super) type Spread<'a> = (&'a [f64], &'a [f64], &'a [f64]);

/// Under the bound warm-up the spread folds each residual over its row's
/// deflator, so the row's `sigma` is the fold's root times the row's own:
/// `sigma = eps · sqrt(S)`, NaN where `eps` is infinite -- a fit whose
/// Kish size does not yet exceed its coefficients by one has no finite
/// error to scale.
#[inline]
pub(super) fn pre_row_sigma(
    ring: Option<&ResidWindow>,
    decay: Decay,
    (resid_w, resid_var, eps): Spread<'_>,
    slot: usize,
) -> f64 {
    let w = resid_w[slot];
    if w <= 0.0 {
        return f64::NAN;
    }
    let var = match ring {
        Some(ring) => ring.inside(decay, slot, w, resid_var[slot]),
        None => Some(resid_var[slot]),
    };
    let sd = var.map_or(f64::NAN, |var| var.max(0.0).sqrt());
    match eps.get(slot) {
        None => sd,
        Some(&e) if e.is_finite() => e * sd,
        Some(_) => f64::NAN,
    }
}
