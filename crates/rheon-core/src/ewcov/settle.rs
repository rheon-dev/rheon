//! `ew_cov`'s window cut at the row read (PLAN 688; `ewridge`'s `settle`
//! module has the account): the snapshots that have left are dropped at the
//! read, and under a window the components the cadence brought due on a
//! learned row are refreshed there, from the window the read reads.

use super::*;
use crate::FitAge;

impl EwCovModel {
    fn fit_age(&self) -> Option<FitAge> {
        self.win.as_ref().and_then(|w| w.fit_age)
    }

    fn set_fit_age(&mut self, age: Option<FitAge>) {
        if let Some(w) = self.win.as_mut() {
            w.fit_age = age;
        }
    }

    /// The refresh a learned row brings due: run now without a window;
    /// under one, the cadence restarts here and the components wait for the
    /// next read.
    pub(super) fn refresh_or_mark(&mut self) {
        if self.win.is_some() {
            self.rows_since_pca = 0;
            self.since_pca.restart();
            self.set_fit_age(Some(FitAge::Due));
        } else {
            self.refresh_pca();
        }
    }

    /// A learned row that refreshed nothing: components refreshed at the
    /// last read are behind the rows learned since.
    pub(super) fn learned_without_refresh(&mut self) {
        if self.fit_age() == Some(FitAge::Current) {
            self.set_fit_age(None);
        }
    }

    pub(super) fn next_stamp(&self, d_clock: f64) -> Option<crate::Stamp> {
        let win = self.win.as_ref()?;
        Some(win.snaps.next_at(win.clock, d_clock).stamp)
    }

    /// Bring the window to a read at `now` and the components to it.
    pub(super) fn settle_at(&mut self, now: crate::Stamp) -> bool {
        let Some(win) = self.win.as_mut() else {
            return false;
        };
        let moved = win
            .snaps
            .settle(now, win.clock, || crate::window::MomentsOf {
                cov: &self.cov,
                lam: 1.0,
            });
        if moved && let Some(first) = win.firsts.as_mut() {
            if win.snaps.is_emptied() {
                first.snapshot(self.cov.rows_learned());
            }
            if let Some(edge) = win.snaps.boundary().and_then(|(_, old)| old.rows) {
                first.trim(edge);
            }
        }
        self.settle_fit(moved);
        moved
    }

    /// The sums rebuilt at the window's scale where what has left it would
    /// cost the rest its digits ([`crate::window::rebase`]): on a learned
    /// row, once it has been read and before it is added.
    pub(super) fn mend_window(&mut self) {
        use crate::window::rebase::{Loss, moments_loss, moments_stay};
        let Some(win) = self.win.as_mut().filter(|w| !w.snaps.is_guarded()) else {
            return;
        };
        let Some((f, old)) = win.snaps.cut(win.clock, self.cfg.decay, 0) else {
            return;
        };
        if old.w == 0.0 {
            return;
        }
        match moments_loss(&self.cov, old, f) {
            Loss::None => {
                let (clock, cov) = (win.clock, &self.cov);
                win.snaps
                    .guard_by(clock, self.cfg.decay, |mid, f| moments_stay(cov, mid, f));
            }
            Loss::Half => {
                let view = self.view().into_owned();
                self.cov.stand_on(&view);
                let mut work = crate::window::TruncWork::default();
                if let Some(win) = self.win.as_mut() {
                    win.snaps.rebase(&[self.cfg.decay], |edge, snap, f| {
                        snap.less(edge, f[0], &mut work);
                    });
                }
            }
            Loss::All => {
                self.cov.start_over();
                if let Some(win) = self.win.as_mut() {
                    let none = crate::Moments::of(&self.cov, 1.0);
                    win.snaps.start_over(win.clock, none);
                    if let Some(first) = win.firsts.as_mut() {
                        first.snapshot(self.cov.rows_learned());
                        first.trim(self.cov.rows_learned());
                    }
                }
                if self.cfg.pca > 0 {
                    self.set_fit_age(Some(FitAge::Due));
                }
            }
        }
    }

    /// [`Self::settle_at`] the stamp the next step takes; whether the window
    /// moved.
    pub(super) fn settle_for_step(&mut self, d_clock: f64) -> bool {
        self.next_stamp(d_clock)
            .is_some_and(|now| self.settle_at(now))
    }

    fn settle_fit(&mut self, moved: bool) {
        if self.cfg.pca == 0 {
            return;
        }
        if self.win.as_ref().is_some_and(|w| w.snaps.is_emptied()) {
            if moved {
                self.set_fit_age(Some(FitAge::Due));
            }
            return;
        }
        match self.fit_age() {
            Some(FitAge::Due) => self.refresh_arithmetic(),
            Some(FitAge::Current) if moved => self.refresh_arithmetic(),
            _ => {}
        }
    }

    fn refresh_arithmetic(&mut self) {
        self.refresh_components();
        self.set_fit_age(Some(FitAge::Current));
    }

    /// The model, its ring cut at `now`, the components as they stand.
    fn cut_unsettled(&self, now: crate::Stamp) -> Option<Self> {
        let win = self.win.as_ref()?;
        let snaps = win
            .snaps
            .cut_copy_at(now, win.clock, || crate::window::MomentsOf {
                cov: &self.cov,
                lam: 1.0,
            });
        let mut firsts = win.firsts.clone();
        if snaps.is_emptied()
            && let Some(first) = firsts.as_mut()
        {
            first.snapshot(self.cov.rows_learned());
        }
        Some(Self {
            cfg: self.cfg.clone(),
            cov: self.cov.clone(),
            mahal_q: self.mahal_q.clone(),
            pca: self.pca.clone(),
            rows_since_pca: self.rows_since_pca,
            since_pca: self.since_pca.clone(),
            lag: self.lag.clone(),
            win: Some(Windowed {
                clock: win.clock,
                snaps,
                firsts,
                fit_age: win.fit_age,
            }),
            shrink: self.shrink.clone(),
            std: Scratch::default(),
            view: crate::window::Kept::default(),
            stats_mask: self.stats_mask,
            shrunk: crate::window::Kept::default(),
            settle_held: false,
            min_weight_kish: self.min_weight_kish,
            decay_cache: crate::shrink::ExpCache::default(),
        })
    }

    /// Whether a read at `now` reads other than the model as it stands.
    pub(super) fn read_differs_at(&self, now: crate::Stamp) -> bool {
        self.win.as_ref().is_some_and(|w| {
            w.snaps.moves_at(now) || (self.cfg.pca > 0 && w.fit_age == Some(FitAge::Due))
        })
    }

    pub(super) fn copy_read_at(&self, now: crate::Stamp) -> Option<Self> {
        if !self.read_differs_at(now) {
            return None;
        }
        let moved = self.win.as_ref()?.snaps.moves_at(now);
        let mut copy = self.cut_unsettled(now)?;
        copy.settle_fit(moved);
        Some(copy)
    }

    /// Due components refreshed at the cut of the last read, in a copy.
    pub(super) fn copy_solved(&self) -> Option<Self> {
        if self.cfg.pca == 0 || self.fit_age() != Some(FitAge::Due) {
            return None;
        }
        let front = self.win.as_ref()?.snaps.boundary_stamp()?;
        let mut copy = self.cut_unsettled(front)?;
        copy.refresh_arithmetic();
        Some(copy)
    }

    pub(super) fn cut_key(&self, now: crate::Stamp) -> Option<crate::CutKey> {
        let win = self.win.as_ref()?;
        self.read_differs_at(now).then(|| win.snaps.cut_key_at(now))
    }

    pub(super) fn cut_key_holds(&self, now: crate::Stamp, key: &crate::CutKey) -> bool {
        self.read_differs_at(now)
            && self
                .win
                .as_ref()
                .is_some_and(|win| win.snaps.cut_holds(now, key))
    }

    pub(super) fn emptied(&self) -> bool {
        self.win.as_ref().is_some_and(|w| w.snaps.is_emptied())
    }

    /// The read of the model as it stands, settled at the row's stamp.
    pub(super) fn read_settled_into(&self, x: &[f64], d_clock: f64, out: &mut crate::Step) {
        self.predict_into(
            x,
            d_clock,
            None,
            out,
            &mut Vec::new(),
            &mut crate::window::Kept::default(),
            &mut crate::window::Kept::default(),
        );
    }
}

#[cfg(test)]
mod mutant_tests;
