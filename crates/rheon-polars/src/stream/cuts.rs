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
    pub(super) key: Option<CutKey>,
    pub(super) emptied: bool,
}

/// Bring an instance's model to the read of `plan`'s row, before the row
/// reads it.
pub(super) fn begin_row(
    model: &mut ModelRef<'_>,
    cache: &mut Option<(Option<CutKey>, Box<AnyModel>)>,
    plan: &RowPlan,
    stamp: Option<Stamp>,
    row_clock: bool,
) -> RowCut {
    let key = bring(model, cache, plan, stamp, row_clock);
    // A row released from its hold is learned, not read: its score was
    // kept where it was read. What judges it reads its window apart
    // ([`empty_at`]).
    let read = !plan.learn || plan.direct();
    RowCut {
        key,
        emptied: read && model.get().window_emptied(),
    }
}

/// Whether the window of a row released from its hold is empty at `stamp`,
/// where the row is learned: what [`RowCut::emptied`] says of a row read,
/// for a model that has not been brought to the row. A read that cuts where
/// the last one did (no key) finds the window as that one left it.
pub(super) fn empty_at(model: &AnyModel, stamp: Option<Stamp>) -> bool {
    stamp
        .and_then(|s| model.read_key_at(s))
        .map_or_else(|| model.window_emptied(), |key| key.is_empty())
}

fn bring(
    model: &mut ModelRef<'_>,
    cache: &mut Option<(Option<CutKey>, Box<AnyModel>)>,
    plan: &RowPlan,
    stamp: Option<Stamp>,
    row_clock: bool,
) -> Option<CutKey> {
    if plan.learn {
        let kept = cache.take();
        if plan.direct()
            && let Some(s) = stamp
        {
            // A copy a read of this same window made, with nothing learned
            // since, is this row's settle already done: the model takes its
            // fit rather than solve a second time. A window read with no
            // snapshot inside has no solve to share.
            let m = model.get_mut();
            match kept {
                Some((Some(k), copy)) if !k.is_empty() && m.read_key_holds(s, &k) => {
                    m.stamp_next_taking(s, row_clock, *copy);
                }
                other => {
                    // Any copy left is kept for its buffers alone, under no
                    // key (`read_copy_reusing`).
                    *cache = other.map(|(_, c)| (None, c));
                    if row_clock {
                        m.stamp_next_on_rows(s);
                    } else {
                        m.stamp_next(s);
                    }
                }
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
    let keeps = matches!(plan.zero, Weightless::No | Weightless::AsIs);
    // The copy kept reads this row's window: checked in a pair of
    // comparisons, where the key of a new copy walks the ring.
    let (key, copy) = match cache.take() {
        Some((Some(k), c)) if keeps && model.own().read_key_holds(s, &k) => (k, c),
        kept => {
            let key = model.own().read_key_at(s)?;
            let copy = match kept {
                Some((_, old)) => model.own().read_copy_reusing(s, *old)?,
                None => model.own().read_copy_at(s)?,
            };
            (key, Box::new(copy))
        }
    };
    model.put_read(copy);
    keeps.then_some(key)
}

/// The row read: its copy, where it read one, kept under `key`.
pub(super) fn end_row(
    model: &mut ModelRef<'_>,
    cache: &mut Option<(Option<CutKey>, Box<AnyModel>)>,
    key: Option<CutKey>,
) {
    if let Some(copy) = model.take_read()
        && let Some(k) = key
    {
        *cache = Some((Some(k), copy));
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
