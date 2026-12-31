//! `ew_class`'s window cut at the row read (PLAN 688; `ewridge`'s `settle`
//! module has the account): the rows that have left are dropped at the read.
//! Nothing is solved between reads, so there is no fit to bring due.

use super::*;

impl EwClass {
    pub(super) fn next_stamp(&self, d_clock: f64) -> Option<crate::Stamp> {
        let win = self.win.as_ref()?;
        Some(win.snaps.next_at(win.clock, d_clock).stamp)
    }

    pub(super) fn settle_at(&mut self, now: crate::Stamp) -> bool {
        let (Some(win), mut live) = self.beside(&[], None, (1.0, 0.0)) else {
            return false;
        };
        let moved = win.snaps.settle(now, &mut live);
        if moved {
            self.factors.invalidate_all();
        }
        moved
    }

    /// [`Self::settle_at`] the stamp the next step takes; whether the window
    /// moved.
    pub(super) fn settle_for_step(&mut self, d_clock: f64) -> bool {
        self.next_stamp(d_clock)
            .is_some_and(|now| self.settle_at(now))
    }

    /// The copy a read at `now` reads, where it differs from the model.
    pub(super) fn copy_read_at(&self, now: crate::Stamp) -> Option<Self> {
        let win = self.win.as_ref().filter(|w| w.snaps.moves_at(now))?;
        let (snaps, live) = win.snaps.cut_copy_at(now);
        let mut copy = Self {
            cfg: self.cfg.clone(),
            classes: self.classes.clone(),
            n_eff: self.n_eff,
            solve_failures: self.solve_failures,
            diag_classes: self.diag_classes.clone(),
            win: Some(Windowed {
                clock: win.clock,
                snaps,
                firsts: None,
            }),
            opts: self.opts.clone(),
            shrink: self.shrink.clone(),
            factors: Factors::default(),
            work: ScoreWork::default(),
            settle_held: false,
            decay_cache: crate::shrink::ExpCache::default(),
            min_weight_kish: self.min_weight_kish,
        };
        if !live {
            copy.clear_rows();
        }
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
