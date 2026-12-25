//! `lasso`'s window cut at the row predicted (PLAN 688; `ewridge`'s
//! `settle` module has the account): the snapshots that have left are
//! dropped at the read, a path the cadence brought due on a learned row is
//! solved there, and under a moved cut the penalty is chosen again on the
//! selection errors inside the window the read reads.

use super::*;
use crate::FitAge;

/// [`Lasso::hold_settle`]'s flag for the next step: not state.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct SettleHeld(pub(super) bool);

impl PartialEq for SettleHeld {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// [`Lasso::score_served_next`]'s predictions for the next step, kept
/// between rows so a hand allocates nothing once the buffer has grown: not
/// state. `set` says whether the next step takes them.
#[derive(Debug, Default, Clone)]
pub(super) struct Served {
    pub(super) set: bool,
    pub(super) pred: Vec<f64>,
}

impl PartialEq for Served {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// Each target's selection errors with the edge's taken off, `f` the decay
/// since by the selection's own.
fn errors_less(w: &mut [f64], err: &mut [Vec<f64>], (w_old, old): (&[f64], &[Vec<f64>]), f: f64) {
    for (((w, err), &w_old), old) in w.iter_mut().zip(err).zip(w_old).zip(old) {
        match crate::truncated_mean(*w, err, w_old, old, f) {
            Some((left, e)) => {
                *w = left;
                *err = e.into_iter().map(|v| v.max(0.0)).collect();
            }
            None => {
                *w = 0.0;
                err.fill(0.0);
            }
        }
    }
}

impl Lasso {
    /// The solve a learned row brings due: run now without a window; under
    /// one, the schedule restarts here and the path waits for the next read.
    pub(super) fn solve_or_mark(&mut self) {
        if self.win.is_some() {
            self.restart_schedule();
            self.fit_age = Some(FitAge::Due);
        } else {
            self.solve();
        }
    }

    /// The stamp the next step takes.
    pub(super) fn next_stamp(&self, d_clock: f64) -> Option<crate::Stamp> {
        let win = self.win.as_ref()?;
        Some(win.snaps.next_at(win.clock, d_clock).stamp)
    }

    /// Bring the window to a read at `now` ([`crate::Snapshots::settle`])
    /// and the path to it ([`Self::settle_fit`]); whether the window moved.
    pub(super) fn settle_at(&mut self, now: crate::Stamp) -> bool {
        let Some(win) = self.win.as_mut() else {
            return false;
        };
        let moved = win.snaps.settle(now, win.clock, || LassoOf {
            acc: crate::gaps::AccSnapOf {
                acc: &self.acc,
                lam: 1.0,
            },
            sel_w: &self.sel_w,
            sel_lam: 1.0,
            sel_err: &self.sel_err,
        });
        self.settle_fit(moved);
        moved
    }

    /// The sums rebuilt at the window's scale where what has left it would
    /// cost the rest its digits, as `ewridge`'s ([`crate::window::rebase`]):
    /// on a learned row, once it has been read and before it is added.
    /// Whether the window started over, so that the row's predictions, read
    /// from sums with no digits left, are not scored.
    pub(super) fn mend_window(&mut self) -> bool {
        use crate::window::rebase::Loss;
        let decays = [self.cfg.decay, self.select_decay()];
        let Some(win) = self.win.as_ref().filter(|w| !w.snaps.is_guarded()) else {
            return false;
        };
        let Some((f, old)) = win.snaps.cut(win.clock, decays[0], 0) else {
            return false;
        };
        match self.acc.loss(&old.acc, f) {
            Loss::None => {
                let acc = &self.acc;
                if let Some(win) = self.win.as_mut() {
                    let clock = win.clock;
                    win.snaps
                        .guard_by(clock, decays[0], |mid, f| acc.stays(&mid.acc, f));
                }
                false
            }
            Loss::Half => {
                let mut view = LassoView::default();
                if !self.view_into(&mut view) {
                    return false;
                }
                let Some((f_sel, _)) = win.snaps.cut(win.clock, decays[1], 1) else {
                    return false;
                };
                let mut sel = (
                    std::mem::take(&mut self.sel_w),
                    std::mem::take(&mut self.sel_err),
                );
                errors_less(&mut sel.0, &mut sel.1, (&old.sel_w, &old.sel_err), f_sel);
                (self.sel_w, self.sel_err) = sel;
                self.acc.stand_on(&view.acc);
                let mut work = crate::window::TruncWork::default();
                if let Some(win) = self.win.as_mut() {
                    win.snaps.rebase(&decays, |edge, snap, f| {
                        snap.acc.less(&edge.acc, f[0], &mut work);
                        let edge = (edge.sel_w.as_slice(), edge.sel_err.as_slice());
                        errors_less(&mut snap.sel_w, &mut snap.sel_err, edge, f[1]);
                    });
                }
                false
            }
            Loss::All => {
                self.acc.start_over();
                self.sel_w.fill(0.0);
                self.sel_err.iter_mut().for_each(|e| e.fill(0.0));
                let none = crate::Offer::<LassoMoments>::into_snapshot(LassoOf {
                    acc: crate::gaps::AccSnapOf {
                        acc: &self.acc,
                        lam: 1.0,
                    },
                    sel_w: &self.sel_w,
                    sel_lam: 1.0,
                    sel_err: &self.sel_err,
                });
                if let Some(win) = self.win.as_mut() {
                    win.snaps.start_over(win.clock, none);
                }
                self.fit_age = Some(FitAge::Due);
                true
            }
        }
    }

    /// [`Self::settle_at`] the stamp the next step takes; whether the window
    /// moved.
    pub(super) fn settle_for_step(&mut self, d_clock: f64) -> bool {
        self.next_stamp(d_clock)
            .is_some_and(|now| self.settle_at(now))
    }

    /// The path at a read: as `ewridge`'s fit ([`crate::EwRidge`]'s
    /// `settle_fit`), and where the cut moved, each target's penalty chosen
    /// again on the errors inside the window, as a learned row chooses it.
    fn settle_fit(&mut self, moved: bool) {
        if self.win.as_ref().is_some_and(|w| w.snaps.is_emptied()) {
            if moved {
                self.fit_age = Some(FitAge::Due);
            }
            return;
        }
        match self.fit_age {
            Some(FitAge::Due) => self.solve_arithmetic(),
            Some(FitAge::Current) if moved => self.solve_arithmetic(),
            _ => {}
        }
        if moved {
            self.rechoose();
        }
    }

    fn solve_arithmetic(&mut self) {
        self.solve_fit();
        self.fit_age = Some(FitAge::Current);
    }

    /// Each target's penalty, the least windowed error on the path.
    fn rechoose(&mut self) {
        for j in 0..self.cfg.n_targets {
            let Some(err) = self.window_sel_err(j, false) else {
                continue;
            };
            let mut best: Option<usize> = None;
            for li in 0..err.len() {
                if best.is_none_or(|b| err[li] < err[b]) {
                    best = Some(li);
                }
            }
            if let Some(best) = best {
                self.sel_idx[j] = best;
            }
        }
    }

    /// The model, its ring replaced by `snaps`.
    fn with_ring(&self, snaps: crate::Snapshots<LassoMoments>) -> Self {
        let clock = self.win.as_ref().map_or(0.0, |w| w.clock);
        Self {
            cfg: self.cfg.clone(),
            acc: self.acc.clone(),
            beta: self.beta.clone(),
            sel_err: self.sel_err.clone(),
            sel_w: self.sel_w.clone(),
            sel_idx: self.sel_idx.clone(),
            since_solve: self.since_solve.clone(),
            rows_since_solve: self.rows_since_solve,
            weight_since_solve: self.weight_since_solve,
            solve_failures: self.solve_failures,
            solve_attempts: self.solve_attempts,
            first_period_by_share: self.first_period_by_share,
            win: Some(Windowed { clock, snaps }),
            fit_age: self.fit_age,
            row_age: Default::default(),
            zbuf: self.zbuf.clone(),
            view: crate::window::Kept::default(),
            sweep: crate::window::Kept::default(),
            kish: crate::window::Kept::default(),
            settle_held: SettleHeld::default(),
            served: Served::default(),
            min_weight_kish: self.min_weight_kish,
        }
    }

    /// The copy a read at `now` reads, cut and settled.
    fn cut_copy(&self, now: crate::Stamp) -> Option<Self> {
        let moved = self.win.as_ref()?.snaps.moves_at(now);
        let mut copy = self.cut_unsettled(now)?;
        copy.settle_fit(moved);
        Some(copy)
    }

    /// The copy with its ring cut at `now`, the fit as it stands.
    fn cut_unsettled(&self, now: crate::Stamp) -> Option<Self> {
        let win = self.win.as_ref()?;
        let snaps = win.snaps.cut_copy_at(now, win.clock, || LassoOf {
            acc: crate::gaps::AccSnapOf {
                acc: &self.acc,
                lam: 1.0,
            },
            sel_w: &self.sel_w,
            sel_lam: 1.0,
            sel_err: &self.sel_err,
        });
        Some(self.with_ring(snaps))
    }

    pub(super) fn copy_read_at(&self, now: crate::Stamp) -> Option<Self> {
        let win = self.win.as_ref()?;
        if self.fit_age != Some(FitAge::Due) && !win.snaps.moves_at(now) {
            return None;
        }
        self.cut_copy(now)
    }

    /// A due path solved at the cut of the last read, in a copy.
    pub(super) fn copy_solved(&self) -> Option<Self> {
        if self.fit_age != Some(FitAge::Due) {
            return None;
        }
        let front = self.win.as_ref()?.snaps.boundary_stamp()?;
        let mut copy = self.cut_unsettled(front)?;
        copy.solve_arithmetic();
        Some(copy)
    }
}
