//! How a model instance reaches its model and its spread's ring
//! ([`ModelRef`], [`SpreadRef`]: exclusively to learn, shared to score), and
//! how it is set aside and rebuilt: [`Instance::reset`], the restart a clock
//! reset or a drift break applies to one instance, and what a row of weight
//! 0 that starts a fresh stream sets aside while a fresh instance scores it
//! ([`KeptFresh`], [`Kept`]). Moved out of `stream.rs` unchanged, to keep
//! that file under the repository's source cap.

use super::*;

/// The row a fit started again on, as the diagnostics take it.
pub(super) struct FirstRow<'a> {
    pub stamps: (Option<Stamp>, Option<Stamp>),
    pub w: f64,
    pub xs: &'a [f64],
    pub ys: &'a [Option<f64>],
    pub nc: usize,
}

/// The diagnostics after a stream's first row alone: no step to age it by,
/// and no prediction to score.
#[cold]
pub(super) fn checks_of_first(
    spec: &Spec,
    cfg: &CheckCfg,
    n_slots: usize,
    first: FirstRow<'_>,
) -> Checks {
    let none = vec![f64::NAN; n_slots];
    let row = RowView {
        preds: &none,
        resid: &none,
        of_robust: None,
        inflation: None,
        gram_h: None,
        gram_g_inv_x: None,
        gram_diag: None,
        w: first.w,
        age: 0.0,
        score_d: 0.0,
        ys: first.ys,
        xs: first.xs,
        nc: first.nc,
    };
    let mut checks = Checks::new(spec, n_slots);
    // A cap's warning is the row's own `learn`'s to give.
    let _ = checks.learn(cfg, 0.0, first.stamps, &row, &[], false);
    checks
}

/// How an instance reaches its model: exclusively, to learn, or shared, to
/// score. [`Stream::predict_chunk`] runs on `&Stream`, so it can only hand
/// out the latter -- which is what lets a bank be scored from several
/// threads at once.
///
/// A row read without a step, of a model that cuts its window from
/// snapshots of its running sums at each read (PLAN 688), may read a copy
/// cut at its stamp ([`AnyModel::read_copy_at`]): while the row is read the
/// copy is what [`Self::get`] gives, and it is kept after the row, keyed by
/// the cut, for the next row that reads the same window ([`Self::put_read`],
/// [`Self::take_read`]). Nothing of it reaches the model (hard rule 9).
pub(super) struct ModelRef<'a> {
    base: Base<'a>,
    read: Option<Box<AnyModel>>,
}

enum Base<'a> {
    Learn(&'a mut AnyModel),
    Score(&'a AnyModel),
}

impl<'a> ModelRef<'a> {
    pub(super) fn learn(m: &'a mut AnyModel) -> Self {
        Self {
            base: Base::Learn(m),
            read: None,
        }
    }

    pub(super) fn score(m: &'a AnyModel) -> Self {
        Self {
            base: Base::Score(m),
            read: None,
        }
    }
}

impl ModelRef<'_> {
    /// The model a read of the row reads: the copy cut at its stamp while
    /// one is in place, else the instance's own.
    pub(super) fn get(&self) -> &AnyModel {
        if let Some(r) = self.read.as_deref() {
            return r;
        }
        self.own()
    }

    /// The instance's own model, a read copy or not.
    pub(super) fn own(&self) -> &AnyModel {
        match &self.base {
            Base::Learn(m) => m,
            Base::Score(m) => m,
        }
    }

    /// Whether the instance learns.
    pub(super) fn is_learn(&self) -> bool {
        matches!(self.base, Base::Learn(_))
    }

    /// Only a learning instance is ever stepped, blended or reset; the
    /// scoring plans never ask for any of the three, and no row that reads
    /// a copy does.
    pub(super) fn get_mut(&mut self) -> &mut AnyModel {
        debug_assert!(self.read.is_none(), "a row reading a copy updates no model");
        match &mut self.base {
            Base::Learn(m) => m,
            Base::Score(_) => unreachable!("a scoring instance never updates its model"),
        }
    }

    /// The model, where the instance learns: what a read that sets the
    /// model's floor aside for a moment needs
    /// ([`AnyModel::predict_with_floor`]). A scoring instance folds
    /// nothing and keeps nothing, so it never reads past a floor; nor does
    /// a row that reads a copy.
    pub(super) fn learning(&mut self) -> Option<&mut AnyModel> {
        if self.read.is_some() {
            return None;
        }
        match &mut self.base {
            Base::Learn(m) => Some(m),
            Base::Score(_) => None,
        }
    }

    /// Read `copy` in the model's place until [`Self::take_read`].
    pub(super) fn put_read(&mut self, copy: Box<AnyModel>) {
        self.read = Some(copy);
    }

    /// The copy read in the model's place, the model's own back.
    pub(super) fn take_read(&mut self) -> Option<Box<AnyModel>> {
        self.read.take()
    }
}

/// How an instance reaches its spread's ring (S1): exclusively, to learn,
/// or shared, to score, as [`ModelRef`] reaches the model.
pub(super) enum SpreadRef<'a> {
    Learn(&'a mut ResidWindow),
    Score(&'a ResidWindow),
}

impl SpreadRef<'_> {
    pub(super) fn get(&self) -> &ResidWindow {
        match self {
            SpreadRef::Learn(r) => r,
            SpreadRef::Score(r) => r,
        }
    }

    pub(super) fn get_mut(&mut self) -> &mut ResidWindow {
        match self {
            SpreadRef::Learn(r) => r,
            SpreadRef::Score(_) => unreachable!("a scoring instance never updates its spread"),
        }
    }
}

/// What a row of weight 0 that starts a fresh stream sets aside while a
/// fresh instance scores it: everything [`Instance::reset`] rebuilds, and
/// the held rows' clock, put back after the row (review 2026-11-23,
/// STRM-2). Only the model was set aside before, so such a row read the
/// closed session's `settled_frac`, `sigma`, metrics and the rest beside a
/// fresh model's prediction, where `predict` reads a fresh stream's.
pub(super) struct KeptFresh {
    model: AnyModel,
    resid_var: Vec<f64>,
    resid_w: Vec<f64>,
    decay_time: f64,
    restarted: bool,
    notified: Notified,
    resid_win: Option<ResidWindow>,
    drift: Option<Vec<DriftDetector>>,
    resid_q: Option<Vec<EwQuantile>>,
    autocorr: Option<Vec<EwAutoCorr>>,
    metrics: Option<Vec<SlotMetrics>>,
    scores: Option<Vec<SlotScores>>,
    interval_scores: Option<Vec<SlotIntervalScores>>,
    conformal: Option<Vec<Conformal>>,
    conformal_multi: Option<Vec<ConformalSlot>>,
    conformal_p: Option<Vec<ConformalPRing>>,
    checks: Option<Checks>,
    selection: Option<Vec<selection::Score>>,
    outliers: Option<outliers::Ranges>,
    /// Taken, not copied: a fresh stream has no row held, and a `bandit`
    /// draws past those that are.
    score_pred: HeldPreds,
    pending_clock: Option<f64>,
}

/// What a row of weight 0 is scored by, set aside and put back after it.
pub(super) enum Kept {
    Model(AnyModel),
    Fresh(Box<KeptFresh>),
}

impl Instance<'_> {
    /// Set this instance aside and leave a fresh one in its place, as a
    /// fresh stream's ([`KeptFresh`]).
    ///
    /// Every field is named, so that one added to an instance does not
    /// compile until it is set aside here or listed as no state of its own.
    pub(super) fn swap_fresh(&mut self) -> KeptFresh {
        let Self {
            model,
            resid_var,
            resid_w,
            decay_time,
            restarted,
            notified,
            resid_win,
            drift,
            resid_q,
            autocorr,
            metrics,
            scores,
            interval_scores,
            conformal,
            conformal_multi,
            conformal_p,
            checks,
            selection,
            outliers,
            score_pred,
            pending_clock,
            // The run's own: its spec, its counts, its buffers. The model a
            // reset builds reads the flags.
            steps: _,
            counter: _,
            spec: _,
            decay: _,
            residuals: _,
            check_cfg: _,
            scratch: _,
            held_rows: _,
            inherited: _,
            n_slots: _,
            n_rows: _,
            shards: _,
            refit_over_budget: _,
            ungated_spread: _,
            weighted_autocorr: _,
            ungated_drift: _,
            bound_warmup: _,
            selection_decay: _,
            group_hash: _,
            places: _,
            // What the rows write.
            o_pred: _,
            o_resid: _,
            o_sigma: _,
            o_resid_z: _,
            o_autocorr: _,
            o_metrics: _,
            o_scores: _,
            o_interval_scores: _,
            o_conformal: _,
            o_conformal_p: _,
            o_checks: _,
            o_health: _,
            o_health_ks: _,
            o_resid_q: _,
            o_drift: _,
            o_n_eff: _,
            o_lam: _,
            o_target_weight: _,
            o_coef: _,
            o_settled: _,
            o_reason: _,
            o_inflation: _,
            o_support_coef: _,
            o_se_coef: _,
            o_se_hc0: _,
            o_se_hc2: _,
            o_se_cluster: _,
            o_se_hac: _,
            o_dfbetas: _,
            o_smoothed: _,
            o_smoothed_se: _,
            o_smoothed_for: _,
            o_smoothed_list: _,
            o_smoothed_se_list: _,
            o_smoothed_state_list: _,
            o_smoothed_for_list: _,
            o_sel_score: _,
            o_sel_rows: _,
        } = self;
        let kept = KeptFresh {
            model: model.get().clone(),
            resid_var: resid_var.clone(),
            resid_w: resid_w.clone(),
            decay_time: **decay_time,
            restarted: **restarted,
            notified: notified.clone(),
            resid_win: resid_win.as_ref().map(|r| r.get().clone()),
            drift: drift.as_deref().cloned(),
            resid_q: resid_q.as_deref().cloned(),
            autocorr: autocorr.as_deref().cloned(),
            metrics: metrics.as_deref().cloned(),
            scores: scores.as_deref().cloned(),
            interval_scores: interval_scores.as_deref().cloned(),
            conformal: conformal.as_deref().cloned(),
            conformal_multi: conformal_multi.as_deref().cloned(),
            conformal_p: conformal_p.as_deref().cloned(),
            checks: checks.as_deref().cloned(),
            selection: selection.as_deref().cloned(),
            outliers: outliers.as_ref().map(|o| o.ranges().clone()),
            score_pred: std::mem::take(*score_pred),
            pending_clock: pending_clock.as_deref().copied(),
        };
        self.reset();
        if let Some(c) = self.pending_clock.as_deref_mut() {
            *c = 0.0;
        }
        kept
    }

    /// Put back what [`Self::swap_fresh`] set aside.
    pub(super) fn restore_fresh(&mut self, kept: KeptFresh) {
        *self.model.get_mut() = kept.model;
        *self.resid_var = kept.resid_var;
        *self.resid_w = kept.resid_w;
        *self.decay_time = kept.decay_time;
        *self.restarted = kept.restarted;
        *self.notified = kept.notified;
        if let (Some(ring), Some(r)) = (self.resid_win.as_mut(), kept.resid_win) {
            *ring.get_mut() = r;
        }
        if let (Some(d), Some(k)) = (self.drift.as_deref_mut(), kept.drift) {
            *d = k;
        }
        if let (Some(d), Some(k)) = (self.resid_q.as_deref_mut(), kept.resid_q) {
            *d = k;
        }
        if let (Some(d), Some(k)) = (self.autocorr.as_deref_mut(), kept.autocorr) {
            *d = k;
        }
        if let (Some(d), Some(k)) = (self.metrics.as_deref_mut(), kept.metrics) {
            *d = k;
        }
        if let (Some(d), Some(k)) = (self.scores.as_deref_mut(), kept.scores) {
            *d = k;
        }
        if let (Some(d), Some(k)) = (self.interval_scores.as_deref_mut(), kept.interval_scores) {
            *d = k;
        }
        if let (Some(d), Some(k)) = (self.conformal.as_deref_mut(), kept.conformal) {
            *d = k;
        }
        if let (Some(d), Some(k)) = (self.conformal_multi.as_deref_mut(), kept.conformal_multi) {
            *d = k;
        }
        if let (Some(d), Some(k)) = (self.conformal_p.as_deref_mut(), kept.conformal_p) {
            *d = k;
        }
        if let (Some(d), Some(k)) = (self.checks.as_deref_mut(), kept.checks) {
            *d = k;
        }
        if let (Some(d), Some(k)) = (self.selection.as_deref_mut(), kept.selection) {
            *d = k;
        }
        if let (Some(d), Some(k)) = (self.outliers.as_mut(), kept.outliers) {
            d.put_back(k);
        }
        *self.score_pred = kept.score_pred;
        if let (Some(d), Some(k)) = (self.pending_clock.as_deref_mut(), kept.pending_clock) {
            *d = k;
        }
    }

    /// Restart this instance: the same thing a clock reset or a drift break
    /// does, applied to one instance rather than the whole stream.
    pub(super) fn reset(&mut self) {
        let spec = self.spec;
        // An audit is a record of what the stream held, not a fit: a
        // restart breaks its runs and its clock steps and keeps the rest
        // (docs/PLAN.md task 223 (b)).
        if let AnyModel::Audit(m) = self.model.get_mut() {
            m.restart();
            return;
        }
        // This instance alone, at its own decay: `build_models` built every
        // instance of the grid to keep one (review 2026-09-12, P2).
        *self.model.get_mut() =
            build::rebuild_one_for(spec, self.decay, self.group_hash, self.bound_warmup)
                .expect("spec was already validated");
        // The bank reserved no refit buffers for a group it gave them up
        // for, and a rebuilt model must not hold one (docs/PLAN.md task 277).
        if self.refit_over_budget {
            self.model.get_mut().refit_give_up();
        }
        self.reset_beside();
        if let Some(c) = self.checks.as_deref_mut() {
            *c = Checks::new(spec, self.n_slots.saturating_sub(spec.forecast_slots()));
        }
        // A rebuilt model has seen no decay: it settles from here. The
        // clock of the rows held under `embargo` is the held rows' own: a
        // drift reset keeps them, and each teaches the rebuilt model as it
        // is released, its delta moving from the held clock to the decay
        // time as any held row's does, so the held clock stays as it stands
        // -- the kept rows' summed `d_clock`. Zeroed here, each release took
        // back a delta the reset had never added, and `settled_frac` left
        // the held rows out for the rest of the stream (review round 4,
        // PB1). A clock reset drops the rows, and the held clock with them
        // (`run_instance`).
        //
        // The restart is marked ([`Persisted::restarted`]): the next row the
        // instance learns reads the step a fresh stream begun after the row
        // that fired reads there ([`RowPlan::d_fresh`]) -- 0, as a fresh
        // stream's first row, unless rows were skipped in between -- and
        // its learning clears the mark (`run_instance`). Under an `embargo`
        // that row is the first held one, whose own step from the row that
        // fired the held clock goes on counting until it is released; a row
        // scored meanwhile reads the held clock without it
        // ([`Stream::front_cut`]). Unmarked under an `embargo`, the first
        // held row decayed the rebuilt model by that step, and `rls` after
        // a slope break predicted up to 1.1e-2 away from a fresh bank
        // (review round 10, S7-1). The mark is state, so it crosses a chunk
        // boundary and a save with the rebuilt model.
        *self.restarted = true;
        // The rows the rebuilt model has learned, which bound its rounding
        // from here ([`Notified::learned_since_restart`]).
        self.notified.learned_since_restart = Some(0);
    }

    /// The model started its own fit again on the row it has just learned
    /// ([`AnyModel::take_started_again`]): what the instance sums beside it
    /// restarts as under [`Instance::reset`], and the row, a fresh stream's
    /// first, moves no clock and had no prediction to score. The diagnostics
    /// have taken it already ([`checks_of_first`]).
    #[cold]
    pub(super) fn started_again(&mut self) {
        self.reset_beside();
        *self.restarted = false;
        self.notified.learned_since_restart = Some(1);
    }

    /// Every sum that describes the model it stands beside, as a fresh
    /// instance has it: the selection score, the residuals' spread, the
    /// settled clock and the residual diagnostics, but for [`Checks`].
    fn reset_beside(&mut self) {
        let spec = self.spec;
        if let Some(scores) = self.selection.as_deref_mut() {
            scores.fill(selection::Score::default());
        }
        if let Some(o) = self.outliers.as_mut() {
            o.restart();
        }
        self.resid_var.iter_mut().for_each(|v| *v = 0.0);
        self.resid_w.iter_mut().for_each(|v| *v = 0.0);
        *self.decay_time = 0.0;
        self.notified.restart_waits();
        if let Some(ring) = self.resid_win.as_mut() {
            *ring.get_mut() = resid_window(spec)
                .expect("spec was already validated")
                .expect("the spec that built the ring keeps one");
        }
        if let Some(d) = self.drift.as_deref_mut() {
            d.iter_mut().for_each(DriftDetector::reset);
        }
        // Residual diagnostics restart with the model they describe.
        if let Some(q) = self.resid_q.as_deref_mut() {
            q.iter_mut().for_each(EwQuantile::reset);
        }
        if let Some(a) = self.autocorr.as_deref_mut() {
            let lag = spec.resid_autocorr_lag_or_default();
            a.iter_mut()
                .for_each(|e| *e = EwAutoCorr::new(lag).expect("validated"));
        }
        if let Some(m) = self.metrics.as_deref_mut() {
            m.iter_mut().for_each(|s| *s = SlotMetrics::new());
        }
        if let Some(s) = self.scores.as_deref_mut() {
            s.iter_mut().for_each(SlotScores::reset);
        }
        if let Some(s) = self.interval_scores.as_deref_mut() {
            s.iter_mut().for_each(SlotIntervalScores::reset);
        }
        if let Some(c) = self.conformal.as_deref_mut() {
            let level = spec.conformal_levels()[0];
            let rate = spec.conformal_rate_or_default();
            c.iter_mut()
                .for_each(|e| *e = Conformal::new(level, rate).expect("validated"));
        }
        if let Some(c) = self.conformal_multi.as_deref_mut() {
            let levels = spec.conformal_levels();
            let rate = spec.conformal_rate_or_default();
            let sym = spec.conformal_symmetric;
            c.iter_mut()
                .for_each(|e| *e = ConformalSlot::new(&levels, rate, sym).expect("validated"));
        }
        if let Some(cp) = self.conformal_p.as_deref_mut() {
            cp.iter_mut().for_each(ConformalPRing::reset);
        }
    }
}
