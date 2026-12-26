//! The window's pre-pass: whether a chunk's rows would take a ring past a
//! refusing `window_budget`, found before any model learns them (moved out of
//! `stream.rs` under the 250 KB cap a source file is held to).

use super::*;
use rheon_core::WindowGrowth;

/// What [`Stream::window_prepass`] found.
pub enum Prepass {
    /// Every ring holds the rows' snapshots within its budget.
    Fits,
    /// The bytes and the cadence a ring would report, and the chunk's row
    /// that takes it past.
    Over(usize, rheon_core::Cadence, usize),
    /// A ring would pass its budget were every snapshot as large as these
    /// rows can make it: only the rows themselves tell.
    Unsure,
}

impl Stream {
    /// The first overrun a chunk's rows would give a window's ring past a
    /// refusing budget -- the bytes and the cadence, as the ring would report
    /// them -- found by replaying the chunk's schedule on shadows of every
    /// ring ([`rheon_core::WindowShadow`]) before any model is touched
    /// (docs/PLAN.md task 115 (d)). The bank refuses such a chunk whole; the
    /// ring used to find the overrun with the chunk half learned, and the
    /// bank then refused every call after it. A model whose snapshots can
    /// grow on these rows is replayed at the most they can reach: rows that
    /// fit there fit, and rows that do not are [`Prepass::Unsure`], for the
    /// caller to run on a copy. [`Prepass::Fits`] as well where the replay
    /// cannot see: under `drift_action = "reset"`, whose resets depend on
    /// the residuals. There the ring's own refusal still stops the run.
    #[allow(clippy::too_many_arguments)]
    pub fn window_prepass(
        &self,
        spec: &Spec,
        cfg: &rheon_core::ClockCfg,
        features: &FeatureCols,
        targets: &[Vec<f64>],
        clock: Option<&ClockCol>,
        label: Option<&LabelTimes>,
        session: Option<&[u64]>,
        weight: Option<&[f64]>,
        rows: &[usize],
        base: usize,
        formulas: Option<FormulaTargets<'_>>,
    ) -> Prepass {
        // A learned row adds at most one snapshot to a ring, and the rows a
        // `embargo` holds are learned in this chunk at the most. A shadow
        // copies its ring, so it is formed only where one could refuse.
        let most = rows.len() + self.persisted.pending.len();
        // What the rows can do to a snapshot is read from them, so only where
        // the most they could do would matter.
        if !self.could_refuse_window(rows.len()) {
            return Prepass::Fits;
        }
        let growth = self.growth(spec, targets, weight, rows, base, formulas.is_some());
        let outgrow = self
            .models
            .iter()
            .any(|(_, m)| m.window_could_outgrow(most, growth).is_some());
        if !outgrow && !self.rings_could_refuse(most) {
            return Prepass::Fits;
        }
        if !self.persisted.drift.is_empty() && spec.drift_action.as_deref() == Some("reset") {
            return Prepass::Fits;
        }
        let mut live = self.window_shadows(most, growth);
        // The rows at once, only for a replay that may refuse: the replay is
        // one pass over them.
        let features = &features.rows(base, rows.len());
        let Ok(Scheduled {
            mut plans, elapsed, ..
        }) = self.schedule(
            spec,
            cfg,
            features,
            clock,
            session,
            weight,
            rows,
            base,
            None,
            self.keeps_elapsed(formulas.is_some()),
            &mut self.persisted.restart_fold.clone(),
            Vec::new(),
        )
        else {
            return Prepass::Fits;
        };
        let mut pending = self.persisted.pending.clone();
        let mut held_break = self.persisted.held_break;
        let mut learned = self.persisted.label_learned.clone();
        let (mut missing, mut dropped, mut outside) = (0, 0, 0);
        let mut newest = self.persisted.label_newest;
        let mut places = Vec::new();
        let mut labels = LabelRun::of(
            spec,
            cfg,
            self.shared.exact_caps,
            label,
            (&mut learned, &mut newest),
            &mut missing,
            (&mut dropped, &mut outside),
            &mut places,
        );
        let released = Self::apply_label_delay(
            self.shared.embargo,
            &mut pending,
            &mut held_break,
            &mut plans,
            &elapsed,
            features,
            targets,
            formulas,
            None,
            labels.as_mut(),
            // The copy's held rows are read for their clock alone.
            None,
            &mut None,
        );
        // A reset rebuilds each instance's model and its residual ring, as
        // `Instance::reset` does, so their shadows start empty.
        let mut fresh: Option<Vec<(WindowShadow, bool)>> = None;
        // A released label row enters the window at its own time, as
        // `run_instance` stamps it (PLAN 670).
        let cuts = spec.model.cuts_at_reads();
        let own_stamps = spec.label_clock.is_some() && spec.reads_at_stamp();
        for plan in &plans {
            if plan.reset {
                live = fresh
                    .get_or_insert_with(|| {
                        Stream::new_shared(spec, self.group_hash, &self.shared)
                            .map(|s| s.window_shadows(most, growth))
                            .unwrap_or_default()
                    })
                    .clone();
            }
            // The rows `run_instance` steps the models on, with the delta and
            // the stamp it steps them with.
            if plan.accept && !plan.learn && plan.w > 0.0 && !plan.weightless() {
                // Scored and held for its label: the read settles the
                // model's ring (`cuts::begin_row`).
                if let Some(stamp) = plan.stamp.filter(|_| cuts) {
                    live.iter_mut().for_each(|(shadow, _)| shadow.read(stamp));
                }
                continue;
            }
            if !(plan.accept && plan.learn) || plan.outside {
                continue;
            }
            let stamp = if own_stamps && !plan.direct() {
                released[plan.pending].stamp
            } else {
                plan.stamp
            };
            for (shadow, grown) in &mut live {
                shadow.learn(plan.d_clock, stamp);
                if let Some((bytes, cadence)) = shadow.over_budget() {
                    if *grown {
                        return Prepass::Unsure;
                    }
                    // The row that took it past: the input row, counted
                    // from 0 in the chunk, a held row's the one whose clock
                    // released it.
                    return Prepass::Over(bytes, cadence, rows[plan.drift_ri]);
                }
            }
        }
        Prepass::Fits
    }

    /// What the rows learned in a chunk can do to a snapshot's size: those
    /// of the chunk and those waiting for their labels.
    fn growth(
        &self,
        spec: &Spec,
        targets: &[Vec<f64>],
        weight: Option<&[f64]>,
        rows: &[usize],
        base: usize,
        formulas: bool,
    ) -> WindowGrowth {
        let parts = |mut has: Box<dyn Iterator<Item = bool> + '_>| {
            has.next().is_some_and(|first| has.any(|h| h != first))
        };
        let held = &self.persisted.pending;
        WindowGrowth {
            // A formula's targets are not known until they resolve.
            parts: formulas
                || (base..base + rows.len())
                    .any(|i| parts(Box::new(targets.iter().map(move |t| usable(t[i])))))
                || held
                    .iter()
                    .any(|r| parts(Box::new(r.ys.iter().map(Option::is_some)))),
            weighs: spec.label_clock.is_some()
                || weight.is_some_and(|w| w[base..base + rows.len()].iter().any(|&w| w != 1.0))
                || held.iter().any(|r| r.w != 1.0),
        }
    }

    /// Whether a ring of this stream could refuse a chunk of `rows` rows
    /// past its budget: what the window pre-pass replays for.
    pub(crate) fn could_refuse_window(&self, rows: usize) -> bool {
        let rows = rows + self.persisted.pending.len();
        let any = WindowGrowth {
            parts: true,
            weighs: true,
        };
        self.rings_could_refuse(rows)
            || self
                .models
                .iter()
                .any(|(_, m)| m.window_could_outgrow(rows, any).is_some())
    }

    /// Whether a model of this stream, or an instance's residual spread,
    /// keeps a ring.
    pub(super) fn keeps_window_ring(&self) -> bool {
        self.models.iter().any(|(_, m)| m.window_shadow().is_some())
            || self.persisted.resid_win.iter().any(Option::is_some)
    }

    /// [`WindowShadow::could_refuse`] of any of [`Self::window_shadows`],
    /// read from the rings without copying them.
    fn rings_could_refuse(&self, most: usize) -> bool {
        let n_preds = self.persisted.resid_var.first().map_or(0, Vec::len);
        self.models.iter().any(|(_, m)| m.window_could_refuse(most))
            || self
                .persisted
                .resid_win
                .iter()
                .flatten()
                .any(|r| r.could_refuse(n_preds, most))
    }

    /// A shadow of every window ring: each model's, at the most its
    /// snapshots can reach where they could then refuse (`true` beside it),
    /// then each instance's residual ring.
    fn window_shadows(&self, most: usize, growth: WindowGrowth) -> Vec<(WindowShadow, bool)> {
        let n_preds = self.persisted.resid_var.first().map_or(0, Vec::len);
        self.models
            .iter()
            .filter_map(|(_, m)| {
                let shadow = m.window_shadow()?;
                Some(match m.window_could_outgrow(most, growth) {
                    Some(bytes) => (shadow.grown(bytes), true),
                    None => (shadow, false),
                })
            })
            .chain(
                self.persisted
                    .resid_win
                    .iter()
                    .flatten()
                    .map(|r| (r.shadow(n_preds), false)),
            )
            .collect()
    }
}

#[cfg(test)]
#[path = "window_prepass_tests.rs"]
mod tests;
