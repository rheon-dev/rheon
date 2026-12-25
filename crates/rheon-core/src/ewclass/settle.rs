//! `ew_class`'s window cut at the row read (PLAN 688; `ewridge`'s `settle`
//! module has the account): the snapshots that have left are dropped at the
//! read, and each class's record of its first learned row with them.
//! Nothing is solved between reads, so there is no fit to bring due.

use super::*;

impl EwClass {
    pub(super) fn next_stamp(&self, d_clock: f64) -> Option<crate::Stamp> {
        let win = self.win.as_ref()?;
        Some(win.snaps.next_at(win.clock, d_clock).stamp)
    }

    /// The window's ring and records at a read at `now`.
    fn settle_win(&self, win: &mut Windowed, now: crate::Stamp, copy: bool) {
        let make = || ClassesOf {
            n_eff: self.n_eff,
            classes: &self.classes,
            diag: &self.diag_classes,
            lam: 1.0,
        };
        if copy {
            win.snaps = win.snaps.cut_copy_at(now, win.clock, make);
        } else if !win.snaps.settle(now, win.clock, make) {
            return;
        }
        let Some(firsts) = win.firsts.as_mut() else {
            return;
        };
        let rows = |c: usize| match self.classes.get(c) {
            Some(cov) => cov.rows_learned(),
            None => self.diag_classes.get(c).map_or(0, EwCovDiag::rows_learned),
        };
        let emptied = win.snaps.is_emptied();
        let front = win.snaps.boundary().map(|(_, old)| old);
        for (c, first) in firsts.iter_mut().enumerate() {
            if emptied {
                first.snapshot(rows(c));
            }
            let edge = front.and_then(|old| match old.classes.get(c) {
                Some(m) => m.rows,
                None => old.diag_classes.get(c).and_then(|m| m.rows),
            });
            if let Some(edge) = edge {
                first.trim(edge);
            }
        }
    }

    pub(super) fn settle_at(&mut self, now: crate::Stamp) -> bool {
        let Some(mut win) = self.win.take() else {
            return false;
        };
        let moved = win.snaps.moves_at(now);
        self.settle_win(&mut win, now, false);
        self.win = Some(win);
        if moved {
            self.factors.invalidate_all();
        }
        moved
    }

    /// The classes' sums rebuilt at the window's scale where what has left
    /// it would cost the rest its digits, the classes together, whose ring is
    /// one ([`crate::window::rebase`]).
    pub(super) fn mend_window(&mut self) {
        use crate::window::rebase::{Loss, diag_loss, diag_stays, moments_loss, moments_stay};
        let Some(win) = self.win.as_mut().filter(|w| !w.snaps.is_guarded()) else {
            return;
        };
        let Some((f, old)) = win.snaps.cut(win.clock, self.cfg.decay, 0) else {
            return;
        };
        if old.n_eff == 0.0
            || old.classes.len() != self.classes.len()
            || old.diag_classes.len() != self.diag_classes.len()
        {
            return;
        }
        let full = self.classes.iter().zip(&old.classes);
        let diag = self.diag_classes.iter().zip(&old.diag_classes);
        let worst = full
            .map(|(c, then)| moments_loss(c, then, f))
            .chain(diag.map(|(c, then)| diag_loss(c, then, f)))
            .max()
            .unwrap_or(Loss::None);
        match worst {
            Loss::None => {
                let (clock, classes, diag) = (win.clock, &self.classes, &self.diag_classes);
                win.snaps.guard_by(clock, self.cfg.decay, |mid, f| {
                    mid.classes.len() == classes.len()
                        && mid.diag_classes.len() == diag.len()
                        && (classes.iter().zip(&mid.classes)).all(|(c, m)| moments_stay(c, m, f))
                        && (diag.iter().zip(&mid.diag_classes)).all(|(c, m)| diag_stays(c, m, f))
                });
                return;
            }
            Loss::Half => {
                let Some(view) = self.view() else { return };
                self.n_eff = self.n_eff();
                for (c, v) in self.classes.iter_mut().zip(&view.classes) {
                    c.stand_on(v);
                }
                for (c, v) in self.diag_classes.iter_mut().zip(&view.diag) {
                    c.stand_on(v);
                }
                let mut work = crate::window::TruncWork::default();
                if let Some(win) = self.win.as_mut() {
                    win.snaps.rebase(&[self.cfg.decay], |edge, snap, f| {
                        snap.n_eff =
                            crate::window::rebase::weight_left(snap.n_eff, f[0] * edge.n_eff);
                        for (m, then) in snap.classes.iter_mut().zip(&edge.classes) {
                            m.less(then, f[0], &mut work);
                        }
                        for (m, then) in snap.diag_classes.iter_mut().zip(&edge.diag_classes) {
                            m.less(then, f[0], &mut work);
                        }
                    });
                }
            }
            Loss::All => {
                self.n_eff = 0.0;
                self.classes.iter_mut().for_each(EwCov::start_over);
                self.diag_classes.iter_mut().for_each(EwCovDiag::start_over);
                let none = ClassMoments::of(0.0, &self.classes, &self.diag_classes, 1.0);
                let full = self.classes.iter().map(EwCov::rows_learned);
                let diag = self.diag_classes.iter().map(EwCovDiag::rows_learned);
                if let Some(win) = self.win.as_mut() {
                    win.snaps.start_over(win.clock, none);
                    for (first, rows) in win.firsts.iter_mut().flatten().zip(full.chain(diag)) {
                        first.snapshot(rows);
                        first.trim(rows);
                    }
                }
            }
        }
        self.factors.invalidate_all();
    }

    /// [`Self::settle_at`] the stamp the next step takes; whether the window
    /// moved.
    pub(super) fn settle_for_step(&mut self, d_clock: f64) -> bool {
        self.next_stamp(d_clock)
            .is_some_and(|now| self.settle_at(now))
    }

    /// The copy a read at `now` reads, where it differs from the model.
    pub(super) fn copy_read_at(&self, now: crate::Stamp) -> Option<Self> {
        let win = self.win.as_ref()?;
        if !win.snaps.moves_at(now) {
            return None;
        }
        let mut copy = self.clone();
        let mut cut = copy.win.take()?;
        self.settle_win(&mut cut, now, true);
        copy.win = Some(cut);
        copy.factors.invalidate_all();
        Some(copy)
    }

    /// [`crate::OnlineModel::predict`] of the model as it stands.
    pub(super) fn predict_settled(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let valid = x.iter().all(|v| v.is_finite());
        let mut failed = false;
        let mut pred = Vec::new();
        let mut work = ScoreWork::default();
        // The counts of a discrete likelihood are read at the row's clock.
        let lam = self.cfg.decay.factor(d_clock);
        let refused = self.naive_bayes().and_then(|nb| nb.refuses(x));
        self.score(
            x,
            lam,
            valid && refused.is_none(),
            &mut failed,
            None,
            &mut work,
            &mut pred,
        );
        Step {
            withheld: refused.unwrap_or(crate::Reason::None),
            target_n_eff: Vec::new(),
            target_kish: Vec::new(),
            pred,
            n_eff: self.n_eff(),
            extra: None,
        }
    }
}
