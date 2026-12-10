//! `vector_ar`'s window cut at the row predicted (PLAN 688): its fit is
//! settled at the row's stamp ([`EwRidge::settle_at`]), and a solve that
//! runs there is read as a solve on a learned row was
//! ([`VectorAr::refresh`]): identification, order, tests and variances
//! move with the solve.

use super::*;

impl VectorAr {
    /// Settle the fit at `now`, and read a solve that ran there.
    pub(super) fn settle_at(&mut self, now: crate::Stamp) {
        if self.cfg.window.is_none() {
            return;
        }
        let before = self.fit.solves();
        self.fit.settle_at(now);
        if self.fit.solves() != before {
            self.refresh();
        }
    }

    /// [`Self::settle_at`] at the stamp the next step takes.
    pub(super) fn settle_for_step(&mut self, d_clock: f64) {
        if let Some(now) = self.fit.next_stamp(d_clock) {
            self.settle_at(now);
        }
    }

    /// The model with `fit` in place of its own, every other field copied.
    fn with_fit(&self, fit: EwRidge) -> Self {
        Self {
            cfg: self.cfg.clone(),
            fit,
            ring: self.ring.clone(),
            defined: self.defined,
            last: self.last.clone(),
            keep_factor: self.keep_factor,
            work: Work::default(),
            settle_held: false,
        }
    }

    /// The copy `fit` makes read as the model reads a solve.
    fn read_solved(&self, fit: EwRidge) -> Self {
        let solved = fit.solves() != self.fit.solves();
        let mut copy = self.with_fit(fit);
        if solved {
            copy.refresh();
        }
        copy
    }

    /// [`crate::OnlineModel::read_copy_at`].
    pub(super) fn copy_read_at(&self, now: crate::Stamp) -> Option<Self> {
        if !self.fit.read_differs_at(now) {
            return None;
        }
        Some(self.read_solved(self.fit.cut_copy(now)?))
    }

    /// [`crate::OnlineModel::solved_copy`].
    pub(super) fn copy_solved(&self) -> Option<Self> {
        Some(self.read_solved(self.fit.copy_solved()?))
    }
}
