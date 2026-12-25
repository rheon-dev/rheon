//! Deferred read-time settles for [`EwRidge`]: hard-cutoff windows cut at the
//! row predicted (PLAN 688; TIME-RULES rule 4) and non-decaying `prior_weight`
//! under finite decay, where `W` decays to the row predicted while `tau` does
//! not (TIME-RULES rule 3).
//!
//! Under either setting, the arithmetic of a solve the cadence brings due
//! moves from after a row is learned to before the next row is read
//! ([`EwRidge::settle_at`]). The decision that a solve is due stays on the
//! learned row, by the same tests on the same values: only `self.solve()`
//! becomes "mark the fit due" ([`FitAge::Due`]), and the schedule restarts on
//! the learned row as it did, so the rows that bring a solve due do not move.
//! Under `prior_weight` with finite decay, a read also re-solves at the
//! decayed `W` when the clock alone has moved the data's share `W / (W + tau)`
//! by more than the schedule's share since the last solve. Without a window or
//! a decaying prior, a solve after row `r` reads the same system as one before
//! row `s`, so nothing defers and plain fits pay zero overhead.
//!
//! A read without the step -- a row of weight 0, `predict` -- reads a copy
//! settled at its own stamp ([`EwRidge::read_copy_at`]): the copy runs the
//! solve a row with weight there would run, and the model is left as it was
//! (hard rule 9). A field read after the row is learned (`coef`) reads a copy
//! whose due solve has run at `read_lam = 1.0` and the cut of the last read
//! ([`EwRidge::solved_copy`]).

use std::cmp::Ordering;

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

/// Clock and weight state kept for a non-decaying `prior_weight` under finite
/// decay so each read can decay `W` to its own stamp and detect when the
/// clock alone has moved `W / (W + tau)` past the schedule's share.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct PriorClock {
    /// Monotonic newest stamp among learned rows (`acc`'s reference clock):
    /// out-of-order `label_clock` releases can hand an older stamp, so this
    /// stays at the maximum rather than `since_solve`'s last stamp.
    #[serde(default)]
    pub(super) newest: Option<crate::Stamp>,
    /// Per-target decayed data weight `W_dec` at which `beta` was last solved
    /// with a valid dynamic prior (`-1.0` for targets solved without one).
    #[serde(default)]
    pub(super) solved_w: Vec<f64>,
}

impl PriorClock {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.newest.is_none() && self.solved_w.is_empty()
    }
}

/// Record each target's solved decayed data weight (`-1.0` where no valid
/// dynamic prior applied) into `pc`.
pub(super) fn fill_prior_solved_w(
    pc: &mut PriorClock,
    dyn_priors: Option<&[Vec<f64>]>,
    wj_view: &[f64],
    read_lam: f64,
    k_total: usize,
) {
    pc.solved_w.clear();
    pc.solved_w.reserve(wj_view.len());
    for (j, &w_raw) in wj_view.iter().enumerate() {
        if prior::valid_prior_of(dyn_priors, j, k_total).is_some() {
            pc.solved_w.push(prior::scale_w(w_raw, read_lam));
        } else {
            pc.solved_w.push(-1.0);
        }
    }
}

// The read copies made into an earlier copy's buffers, for the tests: a copy
// made afresh reads the same, so only a count tells them apart.
#[cfg(test)]
thread_local! {
    static REUSED_COPIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl EwRidge {
    /// Whether this model has a non-decaying `prior_weight` beside a finite
    /// decay, so `W` decays to the read's clock while `tau` does not.
    #[inline]
    pub(crate) fn prior_decays_at_read(&self) -> bool {
        self.cfg.prior_weight.is_some() && self.cfg.decay.decays()
    }

    /// Whether due solves defer from the learned row to the next read.
    #[inline]
    pub(crate) fn defers_solve(&self) -> bool {
        self.win.is_some() || self.prior_decays_at_read()
    }

    /// Validate `prior_clock` invariants on restore, normalizing an empty box
    /// back to `None`.
    pub(super) fn check_and_norm_prior_clock(&mut self) -> bool {
        let n = self.cfg.n_targets;
        let Some(pc) = self.prior_clock.as_deref() else {
            return true;
        };
        if !self.prior_decays_at_read() {
            return false;
        }
        if let Some(s) = pc.newest
            && !s.is_finite()
        {
            return false;
        }
        if !pc.solved_w.is_empty()
            && (pc.solved_w.len() != n
                || pc
                    .solved_w
                    .iter()
                    .any(|&w| !w.is_finite() || (w < 0.0 && w != -1.0)))
        {
            return false;
        }
        if pc.is_empty() {
            self.prior_clock = None;
        }
        true
    }

    /// Record the newest learned stamp for a non-decaying prior.
    pub(super) fn note_prior_learned_stamp(&mut self) {
        let stamp = self
            .since_solve
            .last_stamp()
            .or_else(|| self.win.as_ref().map(|w| crate::Stamp::Raw(w.clock, 0.0)));
        let Some(stamp) = stamp else {
            return;
        };
        let pc = self.prior_clock.get_or_insert_default();
        if pc
            .newest
            .is_none_or(|cur| stamp.cmp_span(cur, 0.0) == Ordering::Greater)
        {
            pc.newest = Some(stamp);
        }
    }

    /// The schedule's data-share move threshold for clock-only re-solves under
    /// `prior_weight`.
    fn prior_share_threshold(&self) -> f64 {
        if self.cfg.max_rows_between_solves <= 1 {
            return 0.0;
        }
        if let Some(share) = self.cfg.solve_share {
            return share;
        }
        if self.cfg.solve_every <= 0.0 {
            return 0.0;
        }
        if crate::solve_never(self.cfg.solve_every) {
            return f64::INFINITY;
        }
        let c = 1.0 - self.cfg.decay.factor(self.cfg.solve_every);
        if self.in_first_period() {
            c.min(crate::DEFAULT_SOLVE_SHARE)
        } else {
            c
        }
    }

    /// Decay factor from the newest learned row to a read at `now` (`1.0` when
    /// no prior decays at reads, before any learned row, or when `now` is not
    /// strictly after `newest`).
    pub(super) fn read_lam_at(&self, now: crate::Stamp) -> f64 {
        if !self.prior_decays_at_read() {
            return 1.0;
        }
        let newest = self
            .prior_clock
            .as_deref()
            .and_then(|pc| pc.newest)
            .or_else(|| self.since_solve.last_stamp());
        let Some(newest) = newest else {
            return 1.0;
        };
        let dt = now.since(newest);
        if dt > 0.0 && dt.is_finite() {
            self.cfg.decay.factor(dt)
        } else {
            1.0
        }
    }

    /// Decay factor for an unstamped direct Rust step or predict at `d_clock`.
    fn read_lam_step(&self, d_clock: f64) -> f64 {
        if !self.prior_decays_at_read() || self.acc.cross.w <= 0.0 {
            return 1.0;
        }
        if d_clock > 0.0 && d_clock.is_finite() {
            self.cfg.decay.factor(d_clock)
        } else {
            1.0
        }
    }

    /// Whether the clock alone (decaying `W` by `read_lam`) has moved any
    /// target's data share `W / (W + tau)` by more than the schedule's share
    /// since the last solve.
    fn prior_share_moved(&self, read_lam: f64) -> bool {
        if !self.prior_decays_at_read() || self.beta.is_none() {
            return false;
        }
        if self.cfg.prior_weight.is_none() {
            return false;
        }
        let Some(dyn_priors) = self.dynamic_prior.as_deref().map(|f| f.0.as_slice()) else {
            return false;
        };
        let threshold = self.prior_share_threshold();
        if !threshold.is_finite() {
            return false;
        }
        let k_total = self.cfg.k_total();
        let win_w = self.window_weights();
        let wj_cur: &[f64] = match win_w.as_ref() {
            Some((_, wj)) => wj.as_slice(),
            None => self.acc.wj.as_slice(),
        };
        let solved_w = self
            .prior_clock
            .as_deref()
            .map_or(&[][..], |pc| pc.solved_w.as_slice());
        let current = self.fit_age == Some(FitAge::Current);
        for (j, &w_cur) in wj_cur.iter().enumerate() {
            if w_cur <= 0.0 || prior::valid_prior_of(Some(dyn_priors), j, k_total).is_none() {
                continue;
            }
            let Some(tau) = self.prior_tau(j) else {
                continue;
            };
            let w_prev = match solved_w.get(j).copied() {
                Some(w) if w < 0.0 => continue,
                Some(w) => w,
                None => w_cur,
            };
            let w_now = prior::scale_w(w_cur, read_lam);
            let s_now = w_now / (w_now + tau);
            let moved = if current {
                let s_prev = w_prev / (w_prev + tau);
                (s_prev - s_now).abs()
            } else {
                let w_ref = w_prev.max(w_cur);
                let s_ref = w_ref / (w_ref + tau);
                s_ref - s_now
            };
            if moved > threshold {
                return true;
            }
        }
        false
    }

    /// The solve a learned row brings due: run now when nothing defers;
    /// otherwise the schedule restarts here as after a solve and the
    /// arithmetic waits for the next read ([`Self::settle_at`]).
    pub(super) fn solve_or_mark(&mut self) {
        if self.defers_solve() {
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

    /// The stamp the next step takes: the window's clock `d_clock` on, or the
    /// pending stamp handed to `since_solve` when `prior_weight` decays at
    /// reads.
    pub(crate) fn next_stamp(&self, d_clock: f64) -> Option<crate::Stamp> {
        if let Some(win) = self.win.as_ref() {
            return Some(win.snaps.next_at(win.clock, d_clock).stamp);
        }
        if self.prior_decays_at_read() {
            return self.since_solve.next_stamp();
        }
        None
    }

    /// Bring the window and/or decaying-prior fit to a read at `now` and run
    /// what the fit's age asks for ([`Self::settle_fit`]).
    /// Whether anything a read reads moved: the cut, or the fit.
    pub(crate) fn settle_at(&mut self, now: crate::Stamp) -> bool {
        if !self.defers_solve() {
            return false;
        }
        let moved = if let Some(win) = self.win.as_mut() {
            win.snaps.settle(now, win.clock, || RidgeOf {
                acc: crate::gaps::AccSnapOf {
                    acc: &self.acc,
                    lam: 1.0,
                },
                wsig: &self.wsig,
                sig2: &self.sig2,
                own_size: self.own_size.as_deref().map_or(&[], Vec::as_slice),
            })
        } else {
            false
        };
        let read_lam = self.read_lam_at(now);
        let solved = self.settle_fit(moved, read_lam);
        moved || solved
    }

    /// The sums rebuilt at the window's scale where what has left it would
    /// cost the rest its digits ([`crate::window::rebase`]): on a learned
    /// row, once it has been read and before it is added. Where the window
    /// starts over the row's prediction was read from sums with no digits
    /// left, so its residual is held out of `σ²`.
    pub(super) fn mend_window(&mut self) {
        use crate::window::rebase::{Loss, weight_left};
        let Some(win) = self.win.as_ref().filter(|w| !w.snaps.is_guarded()) else {
            return;
        };
        let Some((f, old)) = win.snaps.cut(win.clock, self.cfg.decay, 0) else {
            return;
        };
        match self.acc.loss(&old.acc, f) {
            Loss::None => {
                let acc = &self.acc;
                if let Some(win) = self.win.as_mut() {
                    let (clock, decay) = (win.clock, self.cfg.decay);
                    win.snaps
                        .guard_by(clock, decay, |mid, f| acc.stays(&mid.acc, f));
                }
            }
            Loss::Half => {
                let mut view = RidgeView::default();
                if !self.view_into(&mut view) {
                    return;
                }
                let counted = self.own_size.is_some() && self.cfg.prior_weight.is_some();
                let sizes = counted.then(|| {
                    (0..self.cfg.n_targets)
                        .map(|j| self.prior_unit(j))
                        .collect()
                });
                let wsig = (self.wsig.iter().zip(&old.wsig).zip(&view.acc.wj))
                    .map(|((w, then), &wj)| {
                        if wj > 0.0 {
                            weight_left(*w, f * then)
                        } else {
                            0.0
                        }
                    })
                    .collect();
                self.wsig = wsig;
                self.sig2 = view.sig2;
                self.acc.stand_on(&view.acc);
                if let Some(m) = sizes {
                    self.set_own_sizes(m);
                }
                let mut work = crate::window::TruncWork::default();
                if let Some(win) = self.win.as_mut() {
                    win.snaps.rebase(&[self.cfg.decay], |edge, snap, f| {
                        snap.less(edge, f[0], counted, &mut work);
                    });
                }
            }
            Loss::All => {
                self.acc.start_over();
                self.wsig.fill(0.0);
                self.sig2.fill(0.0);
                let none = crate::Offer::<RidgeMoments>::into_snapshot(self.ridge_of());
                if let Some(win) = self.win.as_mut() {
                    win.snaps.start_over(win.clock, none);
                }
                self.fit_age = Some(FitAge::Due);
                self.residual_held.0 = true;
            }
        }
    }

    /// The fit at a read whose cut has just been settled, `moved` whether
    /// the cut moved and `read_lam` the decay from the newest learned row to
    /// the read: a due solve runs, a fit solved at the last read solves again
    /// where the cut moved, and any fit under `prior_weight` solves again when
    /// the clock alone moved `W / (W + tau)` past the schedule's share.
    fn settle_fit(&mut self, moved: bool, read_lam: f64) -> bool {
        if self.win.as_ref().is_some_and(|w| w.snaps.is_emptied()) {
            if moved {
                self.fit_age = Some(FitAge::Due);
            }
            return moved;
        }
        match self.fit_age {
            Some(FitAge::Due) => {
                self.solve_arithmetic_at(read_lam);
                true
            }
            Some(FitAge::Current) if moved || self.prior_share_moved(read_lam) => {
                self.solve_arithmetic_at(read_lam);
                true
            }
            None if self.prior_share_moved(read_lam) => {
                self.solve_arithmetic_at(read_lam);
                true
            }
            _ => false,
        }
    }

    /// The solve's arithmetic alone at `read_lam`, the schedule left where the
    /// learned row put it: the fit is current.
    fn solve_arithmetic_at(&mut self, read_lam: f64) {
        self.solve_fit_at(read_lam);
        self.fit_age = Some(FitAge::Current);
    }

    /// The model with its window replaced by `win` and transient buffers clean.
    fn clone_with_win(&self, win: Option<Box<Windowed>>) -> Self {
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
            own_size: self.own_size.clone(),
            win,
            evidence: self.evidence.clone(),
            dynamic_prior: self.dynamic_prior.clone(),
            prior_clock: self.prior_clock.clone(),
            fit_age: self.fit_age,
            identify_limit: self.identify_limit,
            zbuf: self.zbuf.clone(),
            factors: self.factors.clone(),
            spare_fit: crate::window::Kept::default(),
            solves: self.solves,
            residual_held: ResidualHeld::default(),
            step_prior: StepPrior::default(),
            settle_held: SettleHeld::default(),
            all_fit: self.all_fit,
        }
    }

    /// The model, its ring replaced by `snaps`: every field but the ring
    /// copied, so a copy costs the sums and not the snapshots.
    fn with_ring(&self, snaps: crate::Snapshots<RidgeMoments>) -> Self {
        let clock = self.win.as_ref().map_or(0.0, |w| w.clock);
        self.clone_with_win(Some(Box::new(Windowed {
            clock,
            snaps,
            view: crate::window::Kept::default(),
        })))
    }

    /// An unwindowed read copy of the model, transient buffers clean.
    fn clone_for_read(&self) -> Self {
        self.clone_with_win(None)
    }

    /// Whether a read at `now` reads other than the model as it stands:
    /// a solve is due, the window cut has moved, or the clock alone moved
    /// `W / (W + tau)` past the schedule's share.
    pub(crate) fn read_differs_at(&self, now: crate::Stamp) -> bool {
        if !self.defers_solve() {
            return false;
        }
        self.fit_age == Some(FitAge::Due)
            || self.win.as_ref().is_some_and(|win| win.snaps.moves_at(now))
            || self.prior_share_moved(self.read_lam_at(now))
    }

    /// [`OnlineModel::read_key_at`].
    pub(super) fn key_at(&self, stamp: crate::Stamp) -> Option<crate::CutKey> {
        if !self.read_differs_at(stamp) {
            return None;
        }
        let mut key = match self.win.as_ref() {
            Some(w) => w.snaps.cut_key_at(stamp),
            None => crate::CutKey::UNMOVED,
        };
        if self.prior_decays_at_read() {
            key = key.with_lam(self.read_lam_at(stamp));
        }
        Some(key)
    }

    /// [`OnlineModel::read_key_holds`].
    pub(super) fn key_holds(&self, stamp: crate::Stamp, key: &crate::CutKey) -> bool {
        if !self.read_differs_at(stamp) {
            return false;
        }
        let win_ok = match self.win.as_ref() {
            Some(w) => w.snaps.cut_holds(stamp, key),
            None => true,
        };
        win_ok && (!self.prior_decays_at_read() || key.same_lam(self.read_lam_at(stamp)))
    }

    /// The copy a read at `now` reads, made whether or not it differs from
    /// the model: the ring cut to the one snapshot it reads (if windowed) and
    /// the fit settled as [`Self::settle_at`] settles it. `None` when nothing
    /// defers.
    pub(crate) fn cut_copy(&self, now: crate::Stamp) -> Option<Self> {
        self.cut_copy_reusing(now, None)
    }

    /// [`Self::cut_copy`], the solve's buffers -- not state, written over
    /// by each solve -- taken from `old`, an earlier copy, so a run of
    /// reads whose cut or decay moves does not form them afresh for each copy.
    pub(crate) fn cut_copy_reusing(&self, now: crate::Stamp, old: Option<Self>) -> Option<Self> {
        if let Some(win) = self.win.as_ref() {
            let moved = win.snaps.moves_at(now);
            let read_lam = self.read_lam_at(now);
            let (mut copy, reused) = match old {
                Some(mut old) if old.win.is_some() => {
                    #[cfg(test)]
                    {
                        REUSED_COPIES.with(|n| n.set(n.get() + 1));
                    }
                    self.copy_fields_into(&mut old, Some(now));
                    (old, true)
                }
                _ => (
                    self.with_ring(win.snaps.cut_copy_at(now, win.clock, || self.ridge_of())),
                    false,
                ),
            };
            copy.settle_fit(moved, read_lam);
            // A missed field, or a buffer read before it is written, is caught
            // wherever the tests run: the copy made over an old one is the copy
            // made afresh ([`same_copy`]).
            #[cfg(debug_assertions)]
            if reused {
                let mut fresh =
                    self.with_ring(win.snaps.cut_copy_at(now, win.clock, || self.ridge_of()));
                fresh.settle_fit(moved, read_lam);
                same_copy(&copy, &fresh);
            }
            #[cfg(not(debug_assertions))]
            let _ = reused;
            return Some(copy);
        }
        if !self.prior_decays_at_read() {
            return None;
        }
        let read_lam = self.read_lam_at(now);
        let (mut copy, reused) = match old {
            Some(mut old) if old.win.is_none() => {
                #[cfg(test)]
                {
                    REUSED_COPIES.with(|n| n.set(n.get() + 1));
                }
                self.copy_fields_into(&mut old, None);
                (old, true)
            }
            _ => (self.clone_for_read(), false),
        };
        copy.settle_fit(false, read_lam);
        #[cfg(debug_assertions)]
        if reused {
            let mut fresh = self.clone_for_read();
            fresh.settle_fit(false, read_lam);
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
            own_size: self.own_sizes(),
        }
    }

    /// Copy every state field of `self` into `into`, reusing `into`'s heap
    /// allocations and solve buffers; when `cut_at` is `Some(now)`, also cut
    /// the window ring into `into.win`. Every field is named so a newly added
    /// field cannot be silently missed.
    fn copy_fields_into(&self, into: &mut Self, cut_at: Option<crate::Stamp>) {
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
            prior_clock,
            fit_age,
            identify_limit,
            inflation_form,
            ridge_relative,
            own_size,
            zbuf,
            factors,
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
        own_size.clone_from(&self.own_size);
        *first_period_by_share = self.first_period_by_share;
        evidence.clone_from(&self.evidence);
        dynamic_prior.clone_from(&self.dynamic_prior);
        prior_clock.clone_from(&self.prior_clock);
        *fit_age = self.fit_age;
        zbuf.clone_from(&self.zbuf);
        factors.clone_from(&self.factors);
        *solves = self.solves;
        *residual_held = ResidualHeld::default();
        *step_prior = StepPrior::default();
        *settle_held = SettleHeld::default();
        *all_fit = self.all_fit;
        if let (Some(now), Some(src), Some(dst)) = (cut_at, self.win.as_ref(), win.as_mut()) {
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

    /// Read copy for an unstamped direct Rust read at `d_clock`.
    fn copy_read_for_step(&self, d_clock: f64) -> Option<Self> {
        if !self.prior_decays_at_read() {
            return None;
        }
        let read_lam = self.read_lam_step(d_clock);
        if self.fit_age != Some(FitAge::Due) && !self.prior_share_moved(read_lam) {
            return None;
        }
        let mut copy = self.clone_for_read();
        copy.settle_fit(false, read_lam);
        Some(copy)
    }

    /// [`OnlineModel::solved_copy`]: a due fit solved at `read_lam = 1.0` and
    /// the cut of the last read, in a copy.
    pub(crate) fn copy_solved(&self) -> Option<Self> {
        if self.fit_age != Some(FitAge::Due) {
            return None;
        }
        if let Some(win) = self.win.as_ref() {
            let front = win.snaps.boundary_stamp()?;
            let snaps = win.snaps.cut_copy_at(front, win.clock, || self.ridge_of());
            let mut copy = self.with_ring(snaps);
            copy.solve_arithmetic_at(1.0);
            return Some(copy);
        }
        if self.prior_decays_at_read() {
            let mut copy = self.clone_for_read();
            copy.solve_arithmetic_at(1.0);
            return Some(copy);
        }
        None
    }

    /// [`OnlineModel::settle_step`].
    #[inline]
    pub(super) fn settle_for_step(&mut self, d_clock: f64) {
        if self.win.is_none() && self.cfg.prior_weight.is_none() {
            return;
        }
        self.settle_for_step_slow(d_clock);
    }

    #[cold]
    #[inline(never)]
    fn settle_for_step_slow(&mut self, d_clock: f64) {
        if let Some(now) = self.next_stamp(d_clock) {
            self.settle_at(now);
        } else if self.prior_decays_at_read() {
            let read_lam = self.read_lam_step(d_clock);
            self.settle_fit(false, read_lam);
        }
    }

    /// The read a step at `d_clock` makes, without the step: from a copy
    /// where the read differs from the model's own ([`Self::copy_read_at`]).
    pub(super) fn read_into(&self, x: &[f64], d_clock: f64, out: &mut Step) {
        let copy = match self.next_stamp(d_clock) {
            Some(now) => self.copy_read_at(now),
            None => self.copy_read_for_step(d_clock),
        };
        match copy {
            Some(copy) => copy.predict_into(x, d_clock, out),
            None => self.predict_into(x, d_clock, out),
        }
    }

    /// [`OnlineModel::predict_with_floor`] settled at `d_clock` (or pending
    /// stamp), keeping the shared configuration untouched on return.
    pub(super) fn predict_floor_into(
        &mut self,
        x: &[f64],
        d_clock: f64,
        floor: f64,
        out: &mut Step,
    ) {
        let copy = if self.cfg.prior_weight.is_some() && self.min_weight_output_only {
            let saved = Arc::clone(&self.cfg);
            Arc::make_mut(&mut self.cfg).min_weight = floor;
            let c = match self.next_stamp(d_clock) {
                Some(now) => self.copy_read_at(now),
                None => self.copy_read_for_step(d_clock),
            };
            self.cfg = saved;
            c
        } else {
            match self.next_stamp(d_clock) {
                Some(now) => self.copy_read_at(now),
                None => self.copy_read_for_step(d_clock),
            }
        };
        match copy {
            Some(copy) => copy.predict_at_floor_into(x, d_clock, floor, None, out),
            None => self.predict_at_floor_into(x, d_clock, floor, None, out),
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
    /// ring (if any) settled at `stamp` as [`Self::settle_at`] settles it, the
    /// rest of the settle -- the due solve, and with it the sums' held block
    /// flushed -- taken from `read`, the copy [`Self::copy_read_at`] made of
    /// this model for a read of the same window and decay factor
    /// ([`Self::read_key_at`]'s key), with nothing learned since. The copy
    /// differs from the model settled here only in its ring, the stamps the
    /// model is handed, and the flags and buffers that are not state; those
    /// are the model's.
    pub(crate) fn stamp_taking(&mut self, stamp: crate::Stamp, on_rows: bool, mut read: Self) {
        if on_rows {
            self.stamp_only_on_rows(stamp);
        } else {
            self.stamp_only(stamp);
        }
        if let Some(win) = self.win.as_mut() {
            // The ring's part of the settle; the fit's part is the copy's, whose
            // cut moved exactly where this one does (the same key).
            win.snaps.settle(stamp, win.clock, || RidgeOf {
                acc: crate::gaps::AccSnapOf {
                    acc: &self.acc,
                    lam: 1.0,
                },
                wsig: &self.wsig,
                sig2: &self.sig2,
                own_size: self.own_size.as_deref().map_or(&[], Vec::as_slice),
            });
        } else if !self.prior_decays_at_read() {
            return;
        }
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

#[cfg(all(test, debug_assertions))]
mod same_copy_tests {
    use super::*;
    use crate::OnlineModel;

    fn refusal(a: &EwRidge, b: &EwRidge) -> Option<String> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| same_copy(a, b)))
            .err()
            .map(|e| {
                e.downcast_ref::<String>().cloned().unwrap_or_else(|| {
                    (*e.downcast_ref::<&str>().expect("a panic message")).to_string()
                })
            })
    }

    /// The check of a reused read copy passes a copy that is the fresh one,
    /// and refuses one whose state differs, or a field its state does not
    /// hold, naming the first byte that differs.
    #[test]
    fn a_reused_copy_that_differs_is_refused() {
        let mut m = EwRidge::new(EwRidgeCfg {
            n_features: 1,
            n_targets: 1,
            fit_intercept: true,
            decay: Decay::Halflife(10.0),
            ridge: vec![0.1],
            feature_sets: vec![],
            standardize: false,
            ridge_scale: false,
            coef_prior: None,
            session_shrink: None,
            long_half_life: None,
            min_weight: 0.0,
            solve_every: 0.0,
            max_rows_between_solves: 1,
            solve_share: None,
            gram_block_rows: 0,
            target_gaps: TargetGaps::OwnRows,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            constraints: None,
            evidence: None,
            constraint: None,
            prior_weight: None,
            prior_include_intercept: true,
        })
        .unwrap();
        m.step(&[1.0], &[Some(2.0)], 1.0, 1.0);
        assert_eq!(refusal(&m, &m.clone()), None);

        let mut later = m.clone();
        later.step(&[2.0], &[Some(1.0)], 1.0, 1.0);
        assert!(refusal(&m, &later).is_some());

        let mut flagged = m.clone();
        flagged.all_fit = !flagged.all_fit;
        let (a, b) = (format!("{m:?}"), format!("{flagged:?}"));
        let at = (0..a.len().min(b.len()))
            .find(|&i| a.as_bytes()[i] != b.as_bytes()[i])
            .expect("the flag shows");
        assert!(at > 0);
        let said = refusal(&m, &flagged).expect("refused");
        assert!(said.contains(&format!("differ at byte {at}:")), "{said}");
    }
}

#[cfg(test)]
mod mutant_tests;
