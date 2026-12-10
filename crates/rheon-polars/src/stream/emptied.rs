//! A windowed fit read once its window has emptied (PLAN 671).
//!
//! A windowed model that cuts its window from snapshots of its running sums
//! serves the fit of its last solve, and after a halt longer than the window
//! that fit is made only of rows older than the window. The window ends at
//! the model's clock -- the row read, with no delay -- so once the newest row
//! learned has left the window there, so has every row the fit holds, and
//! the fit is withheld until a row enters again, as the models that cut their
//! window at each read already withhold it. Since PLAN 688 the eight models
//! cut theirs at each read too, and say so themselves
//! ([`super::cuts::RowCut::emptied`]), delay or none; the gap below remains
//! for a model whose window is read otherwise. The step from the newest row
//! learned is the gap the read sees: a learned row's own step, a row only
//! scored its step on a copy of the clock. A spec with a delay reads its
//! window one delay behind the row (`embargo`, a formula target) or on the
//! labels' clock (`label_clock`), which that step is not, so the caller
//! judges only a spec without one.

use rheon_core::Stamp;

/// Whether a window of `window` clock units has emptied at a read `gap` past
/// the newest row learned (PLAN 671): that row has left it, by the edge
/// `closed` keeps, and every older row with it. The comparison is the
/// window's own ([`rheon_core::WindowClosed::has_left`]) on the gap.
pub(super) fn window_emptied(closed: rheon_core::WindowClosed, gap: f64, window: f64) -> bool {
    closed.has_left(Stamp::from(gap), Stamp::from(0.0), window)
}

/// Withhold a read whose window has emptied ([`window_emptied`]): the
/// window holds no row, so its weight is 0 (hard rule 8) and its fit is
/// identified by nothing, the reason the models that cut their window at
/// each read give an empty one, in place of any the model's read of its
/// empty window gave (its warm-up, say: PLAN 688 reads the window cut at
/// the row, so the read itself saw nothing). A gate's `min_weight` names it
/// first. The prediction a gate would have withheld, kept for the spread,
/// goes too: there is none.
#[cold]
pub(super) fn withhold_emptied(step: &mut rheon_core::Step, ungated: &mut [f64], kept: bool) {
    step.n_eff = 0.0;
    step.target_n_eff.iter_mut().for_each(|w| *w = 0.0);
    step.pred.fill(f64::NAN);
    step.withheld = rheon_core::Reason::NotIdentified;
    if kept {
        ungated.fill(f64::NAN);
    }
}
