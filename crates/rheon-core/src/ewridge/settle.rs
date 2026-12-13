//! The window cut at the row predicted (PLAN 688; TIME-RULES rule 4).
//!
//! A window holds the learned rows younger than `window_size` at the row
//! *predicted*, whose stamp is known only when that row arrives. So the step
//! that drops old snapshots, and the arithmetic of a solve the cadence
//! brings due, move from after a row is learned to before the next row is
//! read ([`EwRidge::settle_at`]). The decision that a solve is due stays on
//! the learned row, by the same tests on the same values: only
//! `self.solve()` becomes "mark the fit due" ([`FitAge::Due`]), and only
//! under a window, since without one a solve after row `r` reads the same
//! sums as one before row `s`. The schedule restarts on the learned row as
//! it did, so the rows that bring a solve due do not move.
//!
//! A read without the step -- a row of weight 0, `predict` -- reads a copy
//! cut at its own stamp ([`EwRidge::read_copy_at`]): the copy runs the solve
//! a row with weight there would run, and the model is left as it was (hard
//! rule 9). A field read after the row is learned (`coef`) reads a copy whose
//! due solve has run at the cut of the last read ([`EwRidge::solved_copy`]).
//! A copy holds the ring's one snapshot it reads, so it costs the model's
//! sums and the solve, not the ring.

use super::*;
use crate::FitAge;

/// [`EwRidge::hold_settle`]'s flag for the next step: not state, so two
/// models compare equal whatever it holds.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct SettleHeld(pub(super) bool);

impl PartialEq for SettleHeld {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl EwRidge {
    /// The solve a learned row brings due: run now without a window; under
    /// one, the schedule restarts here as after a solve and the arithmetic
    /// waits for the next read ([`Self::settle_at`]).
    pub(super) fn solve_or_mark(&mut self) {
        if self.win.is_some() {
            self.restart_schedule();
            self.fit_age = Some(FitAge::Due);
        } else {
            self.solve();
        }
    }

    /// A learned row that brought no solve due: a fit solved at the last
    /// read is now behind the rows it holds.
    pub(super) fn learned_without_solve(&mut self) {
        if self.fit_age == Some(FitAge::Current) {
            self.fit_age = None;
        }
    }

    /// Whether a fresh model's first solve is already marked due and waits
    /// for its read: the level test `beta.is_none()` reads no fit until it
    /// has run.
    pub(super) fn first_solve_waits(&self) -> bool {
        self.fit_age == Some(FitAge::Due)
    }

    /// The stamp the next step takes: the one handed, or the model's clock
    /// `d_clock` on.
    pub(crate) fn next_stamp(&self, d_clock: f64) -> Option<crate::Stamp> {
        let win = self.win.as_ref()?;
        Some(win.snaps.next_at(win.clock, d_clock).stamp)
    }

    /// Bring the window to a read at `now` and run what the fit's age asks
    /// for ([`Self::settle_fit`]).
    /// Whether anything a read reads moved: the cut, or the fit.
    pub(crate) fn settle_at(&mut self, now: crate::Stamp) -> bool {
        let Some(win) = self.win.as_mut() else {
            return false;
        };
        let moved = win.snaps.settle(now, win.clock, || RidgeOf {
            acc: crate::gaps::AccSnapOf {
                acc: &self.acc,
                lam: 1.0,
            },
            wsig: &self.wsig,
            sig2: &self.sig2,
        });
        let age = self.fit_age;
        self.settle_fit(moved);
        moved || age != self.fit_age
    }

    /// The fit at a read whose cut has just been settled, `moved` whether
    /// the cut moved: a due solve runs, and a fit solved at the last read
    /// solves again where the cut has moved. A window the read found empty
    /// has nothing to solve: the read is withheld, and the fit is due, so
    /// the first read with rows inside solves rather than serve a fit made
    /// wholly of rows the window has dropped (PLAN 671).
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
    }

    /// The solve's arithmetic alone, the schedule left where the learned row
    /// put it: the fit is current.
    fn solve_arithmetic(&mut self) {
        self.solve_fit();
        self.fit_age = Some(FitAge::Current);
    }

    /// The model, its ring replaced by `snaps`: every field but the ring
    /// copied, so a copy costs the sums and not the snapshots.
    fn with_ring(&self, snaps: crate::Snapshots<RidgeMoments>) -> Self {
        let clock = self.win.as_ref().map_or(0.0, |w| w.clock);
        Self {
            cfg: self.cfg.clone(),
            acc: self.acc.clone(),
            wsig: self.wsig.clone(),
            sig2: self.sig2.clone(),
            beta: self.beta.clone(),
            slow: self.slow.clone(),
            since_solve: self.since_solve.clone(),
            rows_since_solve: self.rows_since_solve,
            weight_since_solve: self.weight_since_solve,
            solve_failures: self.solve_failures,
            ready: self.ready.clone(),
            keep_factor: self.keep_factor,
            target_min_weight: self.target_min_weight.clone(),
            min_weight_output_only: self.min_weight_output_only,
            first_period_by_share: self.first_period_by_share,
            inflation_form: self.inflation_form,
            ridge_relative: self.ridge_relative,
            win: Some(Box::new(Windowed { clock, snaps })),
            evidence: self.evidence.clone(),
            dynamic_prior: self.dynamic_prior.clone(),
            fit_age: self.fit_age,
            identify_limit: self.identify_limit,
            zbuf: self.zbuf.clone(),
            factors: self.factors.clone(),
            view: crate::window::Kept::default(),
            spare_fit: crate::window::Kept::default(),
            solves: self.solves,
            residual_held: ResidualHeld::default(),
            step_prior: StepPrior::default(),
            settle_held: SettleHeld::default(),
            all_fit: self.all_fit,
        }
    }

    /// Whether a read at `now` reads other than the model as it stands:
    /// its cut has moved, or a solve is due.
    pub(crate) fn read_differs_at(&self, now: crate::Stamp) -> bool {
        self.win
            .as_ref()
            .is_some_and(|win| self.fit_age == Some(FitAge::Due) || win.snaps.moves_at(now))
    }

    /// The copy a read at `now` reads, made whether or not it differs from
    /// the model: the ring cut to the one snapshot it reads and the fit
    /// settled as [`Self::settle_at`] settles it. `None` without a window.
    pub(crate) fn cut_copy(&self, now: crate::Stamp) -> Option<Self> {
        self.cut_copy_reusing(now, None)
    }

    /// [`Self::cut_copy`], the solve's buffers -- not state, written over
    /// by each solve -- taken from `old`, an earlier copy, so a run of
    /// reads whose cut moves does not form them afresh for each copy.
    pub(crate) fn cut_copy_reusing(&self, now: crate::Stamp, old: Option<Self>) -> Option<Self> {
        let win = self.win.as_ref()?;
        let moved = win.snaps.moves_at(now);
        let (mut copy, reused) = match old {
            Some(mut old) if old.win.is_some() => {
                self.cut_copy_into(now, &mut old);
                (old, true)
            }
            _ => (
                self.with_ring(win.snaps.cut_copy_at(now, win.clock, || self.ridge_of())),
                false,
            ),
        };
        copy.settle_fit(moved);
        // A missed field, or a buffer read before it is written, is caught
        // wherever the tests run: the copy made over an old one is the copy
        // made afresh ([`same_copy`]).
        #[cfg(debug_assertions)]
        if reused {
            let mut fresh =
                self.with_ring(win.snaps.cut_copy_at(now, win.clock, || self.ridge_of()));
            fresh.settle_fit(moved);
            same_copy(&copy, &fresh);
        }
        #[cfg(not(debug_assertions))]
        let _ = reused;
        Some(copy)
    }

    /// The sums a snapshot of this model's window holds, as a view.
    fn ridge_of(&self) -> RidgeOf<'_> {
        RidgeOf {
            acc: crate::gaps::AccSnapOf {
                acc: &self.acc,
                lam: 1.0,
            },
            wsig: &self.wsig,
            sig2: &self.sig2,
        }
    }

    /// [`Self::with_ring`] of the ring cut at `now`, made over `into`, an
    /// earlier copy with a window: each field cloned into `into`'s own, so
    /// the copy keeps the allocations the last one made; the solve's
    /// buffers, which are not state, are `into`'s. Every field is named, so
    /// one added to the model and not here does not compile.
    fn cut_copy_into(&self, now: crate::Stamp, into: &mut Self) {
        let Self {
            cfg,
            acc,
            wsig,
            sig2,
            beta,
            slow,
            since_solve,
            rows_since_solve,
            weight_since_solve,
            solve_failures,
            ready,
            keep_factor,
            target_min_weight,
            min_weight_output_only,
            first_period_by_share,
            win,
            evidence,
            dynamic_prior,
            fit_age,
            identify_limit,
            inflation_form,
            ridge_relative,
            zbuf,
            factors,
            view: _,
            spare_fit: _,
            solves,
            residual_held,
            step_prior,
            settle_held,
            all_fit,
        } = into;
        cfg.clone_from(&self.cfg);
        acc.clone_from(&self.acc);
        wsig.clone_from(&self.wsig);
        sig2.clone_from(&self.sig2);
        beta.clone_from(&self.beta);
        slow.clone_from(&self.slow);
        since_solve.clone_from(&self.since_solve);
        *rows_since_solve = self.rows_since_solve;
        *weight_since_solve = self.weight_since_solve;
        *solve_failures = self.solve_failures;
        ready.clone_from(&self.ready);
        *keep_factor = self.keep_factor;
        target_min_weight.clone_from(&self.target_min_weight);
        *min_weight_output_only = self.min_weight_output_only;
        *identify_limit = self.identify_limit;
        *inflation_form = self.inflation_form;
        *ridge_relative = self.ridge_relative;
        *first_period_by_share = self.first_period_by_share;
        evidence.clone_from(&self.evidence);
        dynamic_prior.clone_from(&self.dynamic_prior);
        *fit_age = self.fit_age;
        zbuf.clone_from(&self.zbuf);
        factors.clone_from(&self.factors);
        *solves = self.solves;
        *residual_held = ResidualHeld::default();
        *step_prior = StepPrior::default();
        *settle_held = SettleHeld::default();
        *all_fit = self.all_fit;
        if let (Some(src), Some(dst)) = (self.win.as_ref(), win.as_mut()) {
            dst.clock = src.clock;
            src.snaps
                .cut_copy_into(now, src.clock, || self.ridge_of(), &mut dst.snaps);
        }
    }

    /// [`OnlineModel::read_copy_at`].
    pub(super) fn copy_read_at(&self, now: crate::Stamp) -> Option<Self> {
        self.copy_read_reusing(now, None)
    }

    /// [`OnlineModel::read_copy_reusing`].
    pub(super) fn copy_read_reusing(&self, now: crate::Stamp, old: Option<Self>) -> Option<Self> {
        if !self.read_differs_at(now) {
            return None;
        }
        self.cut_copy_reusing(now, old)
    }

    /// [`OnlineModel::solved_copy`]: a due fit solved at the cut of the
    /// last read, in a copy.
    pub(crate) fn copy_solved(&self) -> Option<Self> {
        if self.fit_age != Some(FitAge::Due) {
            return None;
        }
        let win = self.win.as_ref()?;
        let front = win.snaps.boundary_stamp()?;
        let snaps = win.snaps.cut_copy_at(front, win.clock, || RidgeOf {
            acc: crate::gaps::AccSnapOf {
                acc: &self.acc,
                lam: 1.0,
            },
            wsig: &self.wsig,
            sig2: &self.sig2,
        });
        let mut copy = self.with_ring(snaps);
        copy.solve_arithmetic();
        Some(copy)
    }

    /// [`OnlineModel::settle_step`].
    pub(super) fn settle_for_step(&mut self, d_clock: f64) {
        if let Some(now) = self.next_stamp(d_clock) {
            self.settle_at(now);
        }
    }

    /// The read a step at `d_clock` makes, without the step: from a copy
    /// where the read differs from the model's own ([`Self::copy_read_at`]).
    pub(super) fn read_into(&self, x: &[f64], d_clock: f64, out: &mut Step) {
        match self
            .next_stamp(d_clock)
            .and_then(|now| self.copy_read_at(now))
        {
            Some(copy) => copy.predict_into(x, d_clock, out),
            None => self.predict_into(x, d_clock, out),
        }
    }

    /// [`Self::read_into`] at a stamp the caller holds.
    pub fn predict_at(&self, x: &[f64], d_clock: f64, now: crate::Stamp, out: &mut Step) {
        match self.copy_read_at(now) {
            Some(copy) => copy.predict_into(x, d_clock, out),
            None => self.predict_into(x, d_clock, out),
        }
    }

    /// Whether the last read found the window empty.
    pub(crate) fn emptied(&self) -> bool {
        self.win.as_ref().is_some_and(|w| w.snaps.is_emptied())
    }

    /// The fit's age: what a test reads.
    pub fn fit_age(&self) -> Option<FitAge> {
        self.fit_age
    }

    /// [`crate::OnlineModel::stamp_next`] without the settle: what a
    /// wrapper that settles its fits itself (`ar`, `vector_ar`) hands each.
    pub(crate) fn stamp_only(&mut self, stamp: crate::Stamp) {
        if let Some(win) = self.win.as_mut() {
            win.snaps.stamp_next(stamp);
        }
        self.since_solve.stamp_next(stamp);
    }

    /// [`crate::OnlineModel::stamp_next_taking`]: the model stamped and its
    /// ring settled at `stamp` as [`Self::settle_at`] settles it, the rest
    /// of the settle -- the due solve, and with it the sums' held block
    /// flushed -- taken from `read`, the copy [`Self::copy_read_at`] made of
    /// this model for a read of the same window ([`Self::read_key_at`]'s
    /// key), with nothing learned since. The copy differs from the model
    /// settled here only in its ring, the stamps the model is handed, and
    /// the flags and buffers that are not state; those are the model's.
    pub(crate) fn stamp_taking(&mut self, stamp: crate::Stamp, on_rows: bool, mut read: Self) {
        if on_rows {
            self.stamp_only_on_rows(stamp);
        } else {
            self.stamp_only(stamp);
        }
        let Some(win) = self.win.as_mut() else {
            return;
        };
        // The ring's part of the settle; the fit's part is the copy's, whose
        // cut moved exactly where this one does (the same key).
        win.snaps.settle(stamp, win.clock, || RidgeOf {
            acc: crate::gaps::AccSnapOf {
                acc: &self.acc,
                lam: 1.0,
            },
            wsig: &self.wsig,
            sig2: &self.sig2,
        });
        std::mem::swap(&mut read.win, &mut self.win);
        std::mem::swap(&mut read.since_solve, &mut self.since_solve);
        std::mem::swap(&mut read.residual_held, &mut self.residual_held);
        std::mem::swap(&mut read.step_prior, &mut self.step_prior);
        std::mem::swap(&mut read.settle_held, &mut self.settle_held);
        *self = read;
    }

    /// [`Self::stamp_only`] on the row clock.
    pub(crate) fn stamp_only_on_rows(&mut self, stamp: crate::Stamp) {
        if let Some(win) = self.win.as_mut() {
            win.snaps.stamp_next(stamp);
        }
        self.since_solve.stamp_next_on_rows(stamp);
    }
}

/// [`EwRidge::cut_copy_reusing`]'s check: two copies the same in every
/// field `Debug` shows, which is every field but the buffers that are not
/// state, each double as its shortest exact decimal; and in the unit tests
/// in their state's bytes too.
#[cfg(debug_assertions)]
fn same_copy(reused: &EwRidge, fresh: &EwRidge) {
    #[cfg(test)]
    {
        use crate::OnlineModel;
        let bytes = |m: &EwRidge| rmp_serde::to_vec_named(&m.state()).ok();
        assert!(bytes(reused) == bytes(fresh), "a reused read copy's state");
    }
    let (r, f) = (format!("{reused:?}"), format!("{fresh:?}"));
    if r != f {
        let at = r.bytes().zip(f.bytes()).take_while(|(a, b)| a == b).count();
        let from = at.saturating_sub(200);
        panic!(
            "a reused read copy's fields differ at byte {at}:\n  reused: ...{}\n  fresh:  ...{}",
            &r[from..(at + 200).min(r.len())],
            &f[from..(at + 200).min(f.len())],
        );
    }
}
