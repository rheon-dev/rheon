//! `ar`'s window cut at the row predicted (PLAN 688): each target's fit is
//! settled at the row's stamp ([`EwRidge::settle_at`]), and what the model
//! derives from a fit's window -- whether it is defined, and under `select`
//! the order and its coefficients -- is derived again there, from the
//! window the read reads.

use super::*;

impl Ar {
    /// Settle every target's fit at `now`, and under a window derive each
    /// one's definiteness and chosen order from the window cut there.
    pub(super) fn settle_at(&mut self, now: crate::Stamp) {
        if self.cfg.window.is_none() {
            return;
        }
        let mut moved = false;
        for fit in &mut self.fits {
            moved |= fit.settle_at(now);
        }
        if moved {
            for j in 0..self.fits.len() {
                self.recheck(j);
            }
        }
    }

    /// [`Self::settle_at`] at the stamp the next step takes.
    pub(super) fn settle_for_step(&mut self, d_clock: f64) {
        if let Some(now) = self.fits.first().and_then(|f| f.next_stamp(d_clock)) {
            self.settle_at(now);
        }
    }

    /// The model with `fits` in place of its own, every other field copied.
    fn with_fits(&self, fits: Vec<EwRidge>) -> Self {
        Self {
            cfg: self.cfg.clone(),
            fits,
            rings: self.rings.clone(),
            defined: self.defined.clone(),
            chosen: self.chosen.clone(),
            orders: self.orders.clone(),
            pos: self.pos,
            z: Vec::with_capacity(self.cfg.n_regressors()),
            one: Step::default(),
            work: Work::default(),
            settle_held: false,
        }
    }

    /// [`crate::OnlineModel::read_copy_at`]: each fit's copy cut at `now`,
    /// and what the model derives from them derived again.
    pub(super) fn copy_read_at(&self, now: crate::Stamp) -> Option<Self> {
        if !self.fits.iter().any(|f| f.read_differs_at(now)) {
            return None;
        }
        let fits = self
            .fits
            .iter()
            .map(|f| f.cut_copy(now))
            .collect::<Option<Vec<_>>>()?;
        let mut copy = self.with_fits(fits);
        for j in 0..copy.fits.len() {
            copy.recheck(j);
        }
        Some(copy)
    }

    /// [`crate::OnlineModel::solved_copy`]: each fit's due solve run at the
    /// cut of the last read, and what the model derives from its window
    /// derived from the rows learned since, in a copy. Under a window only:
    /// without one the learned row has done both.
    pub(super) fn copy_solved(&self) -> Option<Self> {
        self.cfg.window?;
        let fits = self
            .fits
            .iter()
            .map(|f| f.copy_solved().unwrap_or_else(|| f.clone()))
            .collect();
        let mut copy = self.with_fits(fits);
        for j in 0..copy.fits.len() {
            copy.recheck(j);
        }
        Some(copy)
    }
}
