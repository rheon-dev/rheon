//! Advance a stream's clock to a time without feeding a new row, releasing and
//! learning every held row whose wait (`embargo` or `label_clock`) has matured
//! (`Bank::drain_to`).

use super::*;

/// Format a clock value concisely for refusal messages.
pub(crate) fn format_clock_value(clock: ClockValue) -> String {
    match clock {
        ClockValue::F64(x) => format!("{x}"),
        ClockValue::I64(v) => format!("{v}"),
        ClockValue::Ns(ns) => format!("{ns} ns"),
    }
}

/// Convert a row-count clock value into its integer row index, or refuse.
fn row_target(spec: &Spec, clock: ClockValue) -> Result<u64, String> {
    match clock {
        ClockValue::I64(v) if v >= 0 => Ok(v as u64),
        ClockValue::I64(v) => Err(format!(
            "spec {:?}: drain_to clock must be a non-negative row index, but it is {v}. \
             Pass an integer row index at or past the stream's current row.",
            spec.name
        )),
        ClockValue::F64(x)
            if x.is_finite() && x >= 0.0 && x.fract() == 0.0 && x <= (u64::MAX as f64) =>
        {
            Ok(x as u64)
        }
        ClockValue::F64(x) => Err(format!(
            "spec {:?}: drain_to clock must be a finite non-negative integer row index, but it is \
             {x}. Pass a whole row index at or past the stream's current row.",
            spec.name
        )),
        ClockValue::Ns(_) => Err(format!(
            "spec {:?}: drain_to received a temporal clock, but this spec has no clock column \
             (row-count clock). Pass an integer row index instead.",
            spec.name
        )),
    }
}

impl Stream {
    /// Validate that `clock` can advance this stream without stepping backwards
    /// or overflowing clock arithmetic. Called across all target streams before
    /// any stream is mutated so refusals are atomic.
    pub fn check_drain_clock(
        &self,
        spec: &Spec,
        cfg: &rheon_core::ClockCfg,
        clock: ClockValue,
        group: &str,
    ) -> Result<(), String> {
        let prefix = format!("spec {:?}{group}", spec.name);
        if spec.clock.is_none() {
            let target = row_target(spec, clock)?;
            if self.persisted.clock.started() {
                let last_idx = self.persisted.clock.row_count().saturating_sub(1);
                if target < last_idx {
                    return Err(format!(
                        "{prefix}: drain_to clock {target} is before the stream's current row \
                         index {last_idx}. Pass a row index at or after {last_idx}."
                    ));
                }
            }
            return Ok(());
        }
        if let ClockValue::F64(x) = clock
            && !x.is_finite()
        {
            return Err(format!(
                "{prefix}: drain_to clock must be finite, but it is {x}. Pass a finite clock \
                 value at or after the stream's last clock."
            ));
        }
        if let Some(last) = self.persisted.clock.last_clock() {
            if clock.is_before(last) {
                let got = format_clock_value(clock);
                let prev = format_clock_value(last);
                return Err(format!(
                    "{prefix}: drain_to clock {got} is before the stream's last clock {prev}. \
                     Pass a clock value at or after {prev}."
                ));
            }
            let raw = clock.delta(last);
            if !raw.is_finite() {
                let got = format_clock_value(clock);
                let prev = format_clock_value(last);
                return Err(format!(
                    "{prefix}: drain_to step from {prev} to {got} overflows finite clock units. \
                     Pass a closer clock value."
                ));
            }
            if matches!(clock, ClockValue::F64(_)) {
                let (removed, elapsed_removed) = self.persisted.clock.removed_times();
                let d = raw.min(cfg.gap_cap);
                if !(removed + (raw - d)).is_finite() || !elapsed_removed.is_finite() {
                    let got = format_clock_value(clock);
                    let prev = format_clock_value(last);
                    return Err(format!(
                        "{prefix}: drain_to step from {prev} to {got} overflows clock accounting. \
                         Pass a closer clock value."
                    ));
                }
            }
        }
        Ok(())
    }

    /// Advance this stream's clock to `clock` without adding a new row,
    /// releasing and learning every held row whose wait (`embargo` or
    /// `label_clock`) has matured. Returns the number of held rows released.
    ///
    /// Caller must have validated `clock` with [`Self::check_drain_clock`]
    /// first.
    pub fn drain_to(
        &mut self,
        spec: &Spec,
        cfg: &rheon_core::ClockCfg,
        clock: ClockValue,
        formula_slots: Option<&[usize]>,
        parent_post: Option<&[f64]>,
    ) -> u64 {
        if !self.persisted.clock.started() {
            return 0;
        }
        // Advance the stream's clock as a skipped (unaccepted) step to `clock`,
        // folding the gap into `pending` so the next real row and `predict()`
        // see the exact true gap from the last accepted row while stepping
        // `last_clock` forward to `clock`.
        // The place drained to, on the elapsed clock and, with a clock
        // column, on the decayed clock a window is cut on (PLAN 670).
        let (now_elapsed, now_read) = if spec.clock.is_none() {
            let target = row_target(spec, clock).expect("validated by check_drain_clock");
            let last_idx = self.persisted.clock.row_count().saturating_sub(1);
            let steps = target.saturating_sub(last_idx);
            let (capped, stamp) = self.persisted.clock.advance_rows_skipped(cfg, steps);
            self.persisted.held_break.capped |= capped;
            (stamp, None)
        } else {
            let (adv, stamp) =
                self.persisted
                    .clock
                    .advance_clock_skipped(cfg, &self.shared.exact_caps, clock);
            self.persisted.held_break.capped |= adv.capped;
            (stamp, adv.stamp)
        };

        if self.persisted.pending.is_empty() {
            return 0;
        }

        let mut released: Vec<PendingRow> = Vec::new();
        let mut plans: Vec<RowPlan> = Vec::new();

        if spec.label_clock.is_some() {
            let learned = self
                .persisted
                .label_learned
                .get_or_insert_with(Box::default);
            Self::release_labels_at(
                clock,
                usize::MAX,
                cfg,
                &self.shared.exact_caps,
                learned,
                &mut self.persisted.label_newest,
                (
                    label_delay::RowTime::of(spec),
                    (now_read, now_elapsed),
                    &mut self.persisted.labels_outside_window,
                ),
                &mut self.persisted.pending,
                &mut released,
                &mut plans,
            );
        } else {
            while let Some(row) = self.persisted.pending.pop_front_if(|r| {
                r.resolved
                    && self
                        .shared
                        .embargo
                        .is_none_or(|e| e.passed(now_elapsed, r.arrived))
            }) {
                let slot = released.len();
                let plan = RowPlan {
                    ri: usize::MAX,
                    i: usize::MAX,
                    pending: slot,
                    d_clock: row.d_clock,
                    d_fresh: row.d_fresh,
                    elapsed_step: row.d_clock,
                    stamp: row.stamp,
                    elapsed: row.arrived,
                    clock: row.clock,
                    reset: false,
                    blend: row.blend,
                    session_changed: row.session_changed,
                    backwards: false,
                    stale: false,
                    behind: false,
                    capped: row.capped,
                    accept: true,
                    want_coef: false,
                    emit: false,
                    drift_ri: usize::MAX,
                    learn: true,
                    buffered: false,
                    parks: false,
                    w: row.w,
                    zero: Weightless::No,
                    outside: false,
                    label: f64::NAN,
                };
                released.push(row);
                plans.push(plan);
            }
        }

        if released.is_empty() {
            return 0;
        }

        // Keep `DataSummary` in step for any already-resolved formula targets
        // that matured during this drain.
        if let (Some(summary), Some(slots)) = (self.persisted.summary.as_mut(), formula_slots) {
            let n_features = spec.row_width();
            let any_bracket = spec.targets.any_bracket();
            for plan in &plans {
                let row = &released[plan.pending];
                let ys = &row.ys;
                for &k in slots {
                    if let Some(y) = ys[k] {
                        summary.resolved(n_features, k, y);
                    }
                }
                let late = if any_bracket {
                    crate::bank::brackets::bracket_row_learned_late(spec, &row.xs, ys, slots)
                } else {
                    let plain = ys
                        .iter()
                        .enumerate()
                        .any(|(k, y)| !slots.contains(&k) && y.is_some());
                    let formula = slots.iter().any(|&k| ys[k].is_some());
                    !plain && formula
                };
                if plan.w > 0.0 && late {
                    summary.learned_late();
                }
            }
        }

        // The group's counter, read as `process_chunk` reads it: the rows
        // held before the drain, each released at its plan. The bank runs a
        // copy first wherever the drain could pass the line, so the drain
        // itself goes no plan at a time (task 611).
        let follow =
            self.follow_counter(spec, &plans, self.persisted.pending.len() + released.len());

        // Replay matured rows through the exact same `run_instance` path as
        // `process_chunk`, with zero output rows (`ChunkOut::empty()`).
        let drift_resets = spec.drift_action.as_deref() == Some("reset");
        let coupled = !self.persisted.drift.is_empty() && drift_resets;
        let sibling_refit = self.refit_returned && self.models.len() > 1 && self.refit_pending();
        let shared = Arc::clone(&self.shared);
        let min_weight = shared.min_weight.as_slice();
        let mut out = ChunkOut::new(spec, self.n_models(), self.n_slots(), 0);
        let features = FeatureRows::pooled();
        let targets: [Vec<f64>; 0] = [];
        let front_cuts: [Option<f64>; 0] = [];
        let places: [(u32, u32); 0] = [];
        let rows_before = self.persisted.rows_seen;
        // Under a column `coef_prior`, each released row is learned with its
        // own row's value, kept with it, as `process_chunk` learns it; the
        // view holds no chunk row, so nothing else is read from it.
        let held_prior = spec.held_prior_width();
        let own_prior = (held_prior > 0).then_some(PriorView {
            width: held_prior,
            rows: &[],
            pre: &[],
            post: &[],
            stale: &[],
        });

        let inherited = self.inherited(spec);
        let mut lease = scratch_pool::Lease::take(self.models.len(), &mut self.read_copies);
        let models = self.models.iter_mut().map(|(_, m)| ModelRef::learn(m));
        let rings = self
            .persisted
            .resid_win
            .iter_mut()
            .map(|r| r.as_mut().map(SpreadRef::Learn))
            .chain(std::iter::repeat_with(|| None));
        let diag = Diagnostics {
            resid_var: &mut self.persisted.resid_var,
            resid_w: &mut self.persisted.resid_w,
            drift: &mut self.persisted.drift,
            resid_q: &mut self.persisted.resid_q,
            autocorr: &mut self.persisted.autocorr,
            metrics: &mut self.persisted.metrics,
            scores: &mut self.persisted.scores,
            interval_scores: &mut self.persisted.interval_scores,
            conformal: &mut self.persisted.conformal,
            conformal_multi: &mut self.persisted.conformal_multi,
            conformal_p: &mut self.persisted.conformal_p,
            checks: &mut self.persisted.checks,
            scratch: lease.sets(),
            score_pred: &mut self.persisted.score_pred,
            decay_time: &mut self.persisted.decay_time,
            restarted: &mut self.persisted.restarted,
            pending_clock: &mut self.persisted.pending_clock,
            notified: &mut self.persisted.notified,
            refit_over_budget: self.persisted.refit_over_budget,
            ungated_spread: self.persisted.ungated_spread,
            weighted_autocorr: self.persisted.weighted_autocorr,
            ungated_drift: self.persisted.ungated_drift,
            bound_warmup: self.persisted.bound_warmup,
            selection: super::selection::slots(&mut self.persisted.selection),
            selection_decay: self.shared.selection_decay,
            group_hash: self.group_hash,
            held_rows: 0,
            inherited,
        };
        let mut built = build_instances(
            spec,
            models,
            rings,
            &shared.decays,
            &shared.check_cfgs,
            diag,
            &mut out,
            0,
            rows_before,
        );
        let insts = built.as_mut_slice();
        follow.arm(insts, plans.len());
        let mut fired: Vec<usize> = Vec::new();
        if let Some(post) = parent_post {
            // Re-arm the parent's ready post-row coefficients before each
            // replayed row because `ewridge` clears step priors after each
            // step.
            for pi in 0..plans.len() {
                if sibling_refit {
                    sync_sibling_refits(insts);
                }
                let mut seen = false;
                let single_reset = !coupled && drift_resets && insts.len() == 1;
                for inst in insts.iter_mut() {
                    if let Some(m) = inst.model.learning() {
                        m.set_step_priors_flat(None, Some(post));
                    }
                    seen |= run_instance(
                        inst,
                        &plans[pi..=pi],
                        &features,
                        &targets,
                        &released,
                        min_weight,
                        single_reset,
                        None,
                        &front_cuts,
                        &places,
                        own_prior,
                        None,
                    );
                    if let Some(m) = inst.model.learning() {
                        m.clear_step_priors();
                    }
                }
                if seen && (coupled || single_reset) {
                    if coupled {
                        insts.iter_mut().for_each(Instance::reset);
                    }
                    fired.push(pi);
                }
            }
            if sibling_refit {
                clear_sibling_refits(insts);
            }
        } else if (coupled || sibling_refit) && insts.len() > 1 {
            for pi in 0..plans.len() {
                if sibling_refit {
                    sync_sibling_refits(insts);
                }
                let mut seen = false;
                for inst in insts.iter_mut() {
                    seen |= run_instance(
                        inst,
                        &plans[pi..=pi],
                        &features,
                        &targets,
                        &released,
                        min_weight,
                        false,
                        None,
                        &front_cuts,
                        &places,
                        own_prior,
                        None,
                    );
                }
                if coupled && seen {
                    insts.iter_mut().for_each(Instance::reset);
                    fired.push(pi);
                }
            }
            if sibling_refit {
                clear_sibling_refits(insts);
            }
        } else if insts.len() > 1 {
            use rayon::prelude::*;
            let run = |inst: &mut Instance| {
                run_instance(
                    inst,
                    &plans,
                    &features,
                    &targets,
                    &released,
                    min_weight,
                    false,
                    None,
                    &front_cuts,
                    &places,
                    own_prior,
                    None,
                );
            };
            if crate::pool::inline() {
                insts.iter_mut().for_each(run);
            } else {
                insts.par_iter_mut().for_each(run);
            }
        } else if let Some(inst) = insts.first_mut() {
            run_instance(
                inst,
                &plans,
                &features,
                &targets,
                &released,
                min_weight,
                drift_resets,
                Some(&mut fired),
                &front_cuts,
                &places,
                own_prior,
                None,
            );
        }
        let traces = if follow.trace {
            super::counter::take_traces(built.as_mut_slice())
        } else {
            Vec::new()
        };
        drop(built);
        lease.give_back(&mut self.read_copies);
        if follow.trace {
            self.read_counter(spec, &traces, &follow.held, &plans);
        }

        // Update `last_learned` identically to `process_chunk`.
        let has_targets = !spec.targets.is_empty();
        let any_bracket = spec.targets.any_bracket();
        let mut fired = fired.into_iter().peekable();
        for (pi, plan) in plans.iter().enumerate() {
            let restarted_here = fired.next_if_eq(&pi).is_some();
            let has_target = !has_targets
                || if any_bracket {
                    let row = &released[plan.pending];
                    crate::bank::brackets::bracket_row_learnable(spec, &row.xs, &row.ys)
                } else {
                    released[plan.pending].ys.iter().any(Option::is_some)
                };
            if plan.accept && plan.learn && plan.w > 0.0 && (restarted_here || has_target) {
                self.persisted.last_learned = if restarted_here {
                    None
                } else {
                    released[plan.pending].clock
                };
            }
        }

        released.len() as u64
    }

    /// Update `out.{scored,known,learned}_clock` and `self.persisted.last_learned`
    /// across `plans` after the model instances have stepped and recorded which
    /// plans triggered a drift reset.
    ///
    /// Branched outside the per-row loop via a `const` generic so non-bracket
    /// specs (`learnable.is_none()`) execute zero extra checks.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn update_last_learned(
        &mut self,
        spec: &Spec,
        plans: &[RowPlan],
        targets: &[Vec<f64>],
        label: Option<&LabelTimes>,
        released: &[PendingRow],
        fired: Vec<usize>,
        out: &mut ChunkOut,
        learnable: Option<&[bool]>,
    ) {
        match learnable {
            None => self.update_last_learned_inner::<false>(
                spec,
                plans,
                targets,
                label,
                released,
                fired,
                out,
                &[],
            ),
            Some(flags) => self.update_last_learned_inner::<true>(
                spec, plans, targets, label, released, fired, out, flags,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn update_last_learned_inner<const MARKED: bool>(
        &mut self,
        spec: &Spec,
        plans: &[RowPlan],
        targets: &[Vec<f64>],
        label: Option<&LabelTimes>,
        released: &[PendingRow],
        fired: Vec<usize>,
        out: &mut ChunkOut,
        learnable: &[bool],
    ) {
        let mut fired = fired.into_iter().peekable();
        for (pi, plan) in plans.iter().enumerate() {
            if plan.reset {
                self.persisted.last_learned = None;
            }
            if spec.emit_clocks && plan.emit && plan.accept {
                out.scored_clock[plan.ri] = plan.clock;
                out.known_clock[plan.ri] =
                    self.known_clock(spec, plan.clock, label.and_then(|l| l.at(plan.i)));
                // A row a fresh stream scores reads a fresh stream's clock
                // of rows learned: none (review 2026-11-23, STRM-2).
                out.learned_clock[plan.ri] = if plan.zero == Weightless::Fresh {
                    None
                } else {
                    self.persisted.last_learned
                };
            }
            let restarted_here = fired.next_if_eq(&pi).is_some();
            // A row learned from has a target to learn: one whose every
            // target is null (or, for a bracketed spec, crossed / covering
            // `[L, U]` / under crossed limits) is only predicted, as the
            // summary counts it. A model without targets learns every row.
            let has_target = || {
                targets.is_empty()
                    || if MARKED {
                        if plan.direct() {
                            learnable[plan.i]
                        } else {
                            let row = &released[plan.pending];
                            crate::bank::brackets::bracket_row_learnable(spec, &row.xs, &row.ys)
                        }
                    } else if plan.direct() {
                        targets.iter().any(|t| usable(t[plan.i]))
                    } else {
                        released[plan.pending].ys.iter().any(Option::is_some)
                    }
            };
            if plan.accept && plan.learn && plan.w > 0.0 && (restarted_here || has_target()) {
                self.persisted.last_learned = if restarted_here {
                    None
                } else if plan.direct() {
                    plan.clock
                } else {
                    let row = released[plan.pending].clock;
                    match (self.persisted.last_learned, row) {
                        (Some(newest), Some(at)) if plan.label > 0.0 && at.is_before(newest) => {
                            Some(newest)
                        }
                        _ => row,
                    }
                };
            }
        }
    }
}

/// Update each learning instance's `sibling_refit_pending` latch before
/// stepping a row on a grouped returning spec with multiple `half_lives`
/// (PLAN 874): count pending instances before any instance steps the row so
/// sibling visibility is independent of `half_lives` order and chunking.
pub(super) fn sync_sibling_refits(insts: &mut [Instance<'_>]) {
    let mut pending = 0usize;
    for inst in insts.iter() {
        if inst.model.get().refit_status().iter().any(|s| !s.done) {
            pending += 1;
        }
    }
    for inst in insts.iter_mut() {
        let mine = usize::from(inst.model.get().refit_status().iter().any(|s| !s.done));
        if let Some(m) = inst.model.learning() {
            m.set_sibling_refit_pending(pending > mine);
        }
    }
}

/// Clear `sibling_refit_pending` on every learning instance once a lockstep
/// loop finishes so no transient latch lingers outside a run.
pub(super) fn clear_sibling_refits(insts: &mut [Instance<'_>]) {
    for inst in insts.iter_mut() {
        if let Some(m) = inst.model.learning() {
            m.set_sibling_refit_pending(false);
        }
    }
}
