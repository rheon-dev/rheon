//! `marginal`'s window cut at the row read (PLAN 688; `ewridge`'s `settle`
//! module has the account): the snapshots that have left are dropped at the
//! read. Nothing is solved, so there is no fit to bring due.

use super::*;

impl Marginal {
    pub(super) fn next_stamp(&self, d_clock: f64) -> Option<crate::Stamp> {
        let win = self.win.as_ref()?;
        Some(win.snaps.next_at(win.clock, d_clock).stamp)
    }

    /// Bring the window to a read at `now`. Where nothing is left inside
    /// it, the snapshot that empties it copies the pairs as they stand, so
    /// rows held for a sharded flush are learned first.
    pub(super) fn settle_at(&mut self, now: crate::Stamp) -> bool {
        let Some(win) = self.win.as_mut() else {
            return false;
        };
        if !win.snaps.moves_at(now) {
            return false;
        }
        win.snaps.trim(now);
        if win.snaps.moves_at(now) && self.defer.n > 0 {
            self.flush(&Shards::inline());
        }
        let Some(win) = self.win.as_mut() else {
            return false;
        };
        win.snaps.settle(now, win.clock, || MarginalOf {
            w_sum: self.w_sum,
            wt: &self.wt,
            qt: &self.qt,
            kept: [&self.my, &self.syy, &self.mx, &self.sxx, &self.sxy],
            rows: &self.rows_t,
            lag: self.lag.as_ref().map(|l| l.moments()),
            qt_lo: &self.qt_lo,
            lam: 1.0,
        });
        true
    }

    /// [`Self::settle_at`] the stamp the next step takes; whether the window
    /// moved.
    pub(super) fn settle_for_step(&mut self, d_clock: f64) -> bool {
        self.next_stamp(d_clock)
            .is_some_and(|now| self.settle_at(now))
    }

    /// The copy a read at `now` reads, where it differs from the model: its
    /// ring cut there. Read for its weight alone, which the pairs held for
    /// a flush do not move.
    pub(super) fn copy_read_at(&self, now: crate::Stamp) -> Option<Self> {
        let win = self.win.as_ref()?;
        if !win.snaps.moves_at(now) {
            return None;
        }
        let snaps = win.snaps.cut_copy_at(now, win.clock, || MarginalOf {
            w_sum: self.w_sum,
            wt: &self.wt,
            qt: &self.qt,
            kept: [&self.my, &self.syy, &self.mx, &self.sxx, &self.sxy],
            rows: &self.rows_t,
            lag: self.lag.as_ref().map(|l| l.moments()),
            qt_lo: &self.qt_lo,
            lam: 1.0,
        });
        let mut copy = self.clone();
        copy.win = Some(Windowed {
            clock: win.clock,
            snaps,
        });
        Some(copy)
    }

    /// [`Self::n_eff`] as a read at `now` has it, without a copy of the
    /// pairs.
    pub(super) fn n_eff_at(&self, now: crate::Stamp) -> f64 {
        let Some(win) = self.win.as_ref() else {
            return self.n_eff();
        };
        if !win.snaps.moves_at(now) {
            return self.n_eff();
        }
        let snaps = win.snaps.cut_copy_at(now, win.clock, || MarginalOf {
            w_sum: self.w_sum,
            wt: &self.wt,
            qt: &self.qt,
            kept: [&self.my, &self.syy, &self.mx, &self.sxx, &self.sxy],
            rows: &self.rows_t,
            lag: self.lag.as_ref().map(|l| l.moments()),
            qt_lo: &self.qt_lo,
            lam: 1.0,
        });
        match snaps.cut(win.clock, self.cfg.decay, 0) {
            Some((f, old)) if old.w_sum != 0.0 => empty_or(self.w_sum - f * old.w_sum, self.w_sum),
            _ => self.w_sum,
        }
    }
}
