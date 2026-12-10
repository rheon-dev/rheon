//! A row of a model that cuts its window from snapshots of its running sums
//! at each read (PLAN 688; [`ModelKind::cuts_at_reads`]): the window is cut
//! at the row read, so before anything of the model is read for the row it
//! is brought there.
//!
//! - A row the stream learns directly is handed its stamp first, which
//!   settles the model at it ([`rheon_core::OnlineModel::settle`]): the
//!   readiness reads, the floor's read and the step all read the window cut
//!   there, and the step's own settle finds nothing left to do.
//! - A row held for its label, scored with its weight, settles the model
//!   where it is read: the rows learned are the same, and a later read cuts
//!   later still.
//! - A row of weight 0, or one `predict` scores, reads a copy cut at its
//!   stamp ([`AnyModel::read_copy_at`]) and keeps nothing (hard rule 9). The
//!   copy is kept beside the instance, keyed by the cut, for the next such
//!   row that reads the same window, until a row the model learns.

use super::*;

/// What [`begin_row`] found: the key the row's copy is kept under, where
/// it may be kept, and whether the window the row reads holds no row
/// (PLAN 671's rule, read from the model: a step clears it as it learns).
#[derive(Default)]
pub(super) struct RowCut {
    pub(super) key: Option<u64>,
    pub(super) emptied: bool,
}

/// Bring an instance's model to the read of `plan`'s row, before the row
/// reads it.
pub(super) fn begin_row(
    model: &mut ModelRef<'_>,
    cache: &mut Option<(u64, Box<AnyModel>)>,
    plan: &RowPlan,
    stamp: Option<Stamp>,
    row_clock: bool,
) -> RowCut {
    let key = bring(model, cache, plan, stamp, row_clock);
    // A row released from its hold is learned, not read: its score was
    // kept where it was read.
    let read = !plan.learn || plan.direct();
    RowCut {
        key,
        emptied: read && model.get().window_emptied(),
    }
}

fn bring(
    model: &mut ModelRef<'_>,
    cache: &mut Option<(u64, Box<AnyModel>)>,
    plan: &RowPlan,
    stamp: Option<Stamp>,
    row_clock: bool,
) -> Option<u64> {
    if plan.learn {
        *cache = None;
        if plan.direct()
            && let Some(s) = stamp
        {
            let m = model.get_mut();
            if row_clock {
                m.stamp_next_on_rows(s);
            } else {
                m.stamp_next(s);
            }
        }
        return None;
    }
    let s = stamp?;
    if plan.zero == Weightless::No && plan.w > 0.0 && model.is_learn() {
        *cache = None;
        model.get_mut().settle(s);
        return None;
    }
    let key = model.own().read_key_at(s)?;
    let keeps = matches!(plan.zero, Weightless::No | Weightless::AsIs);
    let copy = match cache.take() {
        Some((k, c)) if keeps && k == key => c,
        _ => Box::new(model.own().read_copy_at(s)?),
    };
    model.put_read(copy);
    keeps.then_some(key)
}

/// The row read: its copy, where it read one, kept under `key`.
pub(super) fn end_row(
    model: &mut ModelRef<'_>,
    cache: &mut Option<(u64, Box<AnyModel>)>,
    key: Option<u64>,
) {
    if let Some(copy) = model.take_read()
        && let Some(k) = key
    {
        *cache = Some((k, copy));
    }
}

/// The spread's ring as a row read at `stamp` reads it, where its boundary
/// has left the window there ([`ResidWindow::read_at`]): so `sigma` and
/// what reads it are of the rows the fit is read from. `None` where the
/// ring itself is read.
pub(super) fn resid_at(
    cuts: bool,
    stamp: Option<Stamp>,
    ring: Option<&SpreadRef<'_>>,
    w: &[f64],
    var: &[f64],
) -> Option<ResidWindow> {
    if !cuts {
        return None;
    }
    ring?.get().read_at(stamp?, (w, var))
}
