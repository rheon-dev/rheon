//! `marginal`'s window cut at the row read (PLAN 688; `ewridge`'s `settle`
//! module has the account): the rows that have left are dropped at the read. Nothing is solved, so there is no fit to bring due.

use super::*;

impl Marginal {
    pub(super) fn next_stamp(&self, d_clock: f64) -> Option<crate::Stamp> {
        let win = self.win.as_ref()?;
        Some(win.snaps.next_at(win.clock, d_clock).stamp)
    }

    /// Bring the window to a read at `now`. Where it turns over there, the
    /// model's own sums start again, so rows held for a sharded flush are
    /// learned first.
    pub(super) fn settle_at(&mut self, now: crate::Stamp) -> bool {
        let Some(win) = self.win.as_ref().filter(|w| w.snaps.moves_at(now)) else {
            return false;
        };
        if self.defer.n > 0 && win.snaps.reads_live_at(now) {
            self.flush(&Shards::inline());
        }
        let (Some(win), mut live) = self.beside(&[], &[], 1.0, 0.0) else {
            return false;
        };
        win.snaps.settle(now, &mut live)
    }

    /// [`Self::settle_at`] the stamp the next step takes; whether the window
    /// moved.
    pub(super) fn settle_for_step(&mut self, d_clock: f64) -> bool {
        self.next_stamp(d_clock)
            .is_some_and(|now| self.settle_at(now))
    }

    /// The copy a read at `now` reads, where it differs from the model: its
    /// window cut there. Read for its weight alone, which the pairs held for
    /// a flush do not move.
    pub(super) fn copy_read_at(&self, now: crate::Stamp) -> Option<Self> {
        let win = self.win.as_ref().filter(|w| w.snaps.moves_at(now))?;
        let (snaps, live) = win.snaps.cut_copy_at(now);
        let mut copy = self.clone();
        copy.win = Some(window::Windowed {
            clock: win.clock,
            snaps,
        });
        if !live {
            copy.clear_rows();
        }
        Some(copy)
    }

    /// [`Self::n_eff`] as a read at `now` has it, without a copy of the
    /// pairs.
    pub(super) fn n_eff_at(&self, now: crate::Stamp) -> f64 {
        let Some(win) = self.win.as_ref().filter(|w| w.snaps.moves_at(now)) else {
            return self.n_eff();
        };
        let (snaps, live) = win.snaps.cut_copy_at(now);
        window::Older::of(&snaps).weight(if live { self.w_sum } else { 0.0 })
    }
}
