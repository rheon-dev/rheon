//! The group's counter at run time ([`crate::spec::Counter`]): the bytes the
//! parts that refuse at the cap hold together, read after each row where a
//! run could take them past what is left, and the refusal and the notice
//! that read it.
//!
//! A run whose rows cannot take the sum past the line, by the most a row
//! adds to each part, runs as it did: the instances in parallel, nothing
//! read a row. Otherwise each instance records its parts' bytes after each
//! of its plans, and the records are added up after the run, with the rows
//! held for their labels, plan by plan: the first plan past the line is a
//! function of the stream alone, however it is cut into chunks or runs, and
//! a sum that passes the line and falls back within a run is seen. On the
//! bank's copy of a group (its pre-pass) that names the row, and the chunk
//! is refused whole, so the state itself never passes the line. Where no
//! copy ran first, the instances go a plan at a time together and stop at
//! that plan.

use super::state_cap::PastCap;
use super::*;
use crate::spec::Counter;

/// How a run follows the counter. Not state: the bank sets it for each run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CounterRun {
    /// No copy of the group ran the chunk first: at risk, the instances go
    /// a plan at a time together and stop at the plan past the line.
    #[default]
    Guard,
    /// A copy ran the chunk first and passed: the run follows the count
    /// only for the notice at half the line.
    Checked,
    /// The bank's copy: at risk, each instance records its parts after each
    /// plan, in parallel, and the sum is read after the run.
    Copy,
}

/// What an instance's parts hold after a plan: its model's state the data
/// sizes, its conformal p-value rings over the clock, its calibration
/// clock rings, the records of the rows it holds for their labels, and its
/// clock-form feature KS rings.
pub(super) type Parts = [u64; 5];

/// An instance's part of a run that follows the counter.
#[derive(Debug, Default)]
pub(super) struct InstCounter {
    /// Whether the model's state is on the counter.
    pub models: bool,
    /// The parts after each plan, where the run records them.
    pub trace: Option<Vec<Parts>>,
}

/// The plan at which the group's parts passed the line, and what each held.
#[derive(Debug, Clone, PartialEq)]
pub struct CounterOver {
    /// The run's row the plan belongs to.
    pub ri: usize,
    /// The parts' sum after the plan.
    pub bytes: u64,
    /// The line: what the cap leaves the parts.
    pub cap: u64,
    /// Each part's bytes after the plan, largest first.
    pub parts: Vec<(String, u64)>,
}

impl Instance<'_> {
    /// This instance's parts on the counter, now.
    pub(super) fn counter_parts(&self) -> Parts {
        let models = self.counter.as_ref().is_some_and(|c| c.models);
        let model = if models {
            self.model.get().held_state().map_or(0, |(h, _)| h)
        } else {
            0
        };
        let rings = self.conformal_p.as_deref().map_or(0, |r| {
            r.iter()
                .filter(|r| r.is_clocked())
                .map(ConformalPRing::state_bytes)
                .fold(0, u64::saturating_add)
        });
        let slots = self.checks.as_deref().map_or(0, Checks::clock_bytes);
        let ks = self.checks.as_deref().map_or(0, Checks::ks_bytes);
        [model, rings, slots, self.score_pred.bytes(), ks]
    }

    /// Record the parts after a plan, where the run follows the count.
    pub(super) fn record_parts(&mut self) {
        if self
            .counter
            .as_ref()
            .and_then(|c| c.trace.as_ref())
            .is_none()
        {
            return;
        }
        let parts = self.counter_parts();
        if let Some(t) = self.counter.as_mut().and_then(|c| c.trace.as_mut()) {
            t.push(parts);
        }
    }
}

/// The bytes one row held for its label takes, which every held row of a
/// spec takes alike: the row and its two vectors at their lengths.
pub(super) fn held_row_size(spec: &Spec) -> u64 {
    (std::mem::size_of::<PendingRow>() + 8 * (spec.k() + spec.held_prior_width()) + 16 * spec.m())
        as u64
}

/// The rows held after each plan: the count before the run, then each plan's
/// reset, release and buffering in that order, as the label delay applies
/// them.
pub(super) fn held_after_each(before: usize, plans: &[RowPlan]) -> Vec<u64> {
    let mut held = before;
    plans
        .iter()
        .map(|plan| {
            if plan.reset {
                held = 0;
            }
            if !plan.direct() {
                held = held.saturating_sub(1);
            }
            if plan.buffered {
                held += 1;
            }
            held as u64
        })
        .collect()
}

/// How one run follows the counter: whether it records the parts after
/// each plan, whether its instances go a plan at a time together, the
/// line, and the rows held after each plan.
pub(super) struct Follow {
    pub trace: bool,
    pub lockstep: bool,
    pub line: u64,
    pub held: Vec<u64>,
    held_on: bool,
    row_size: u64,
    models: bool,
    on: bool,
}

impl Follow {
    /// Give each instance its part of the counter.
    pub(super) fn arm(&self, insts: &mut [Instance<'_>], plans: usize) {
        if !self.on {
            return;
        }
        for inst in insts {
            inst.counter = Some(InstCounter {
                models: self.models,
                trace: self.trace.then(|| Vec::with_capacity(plans)),
            });
        }
    }

    /// The parts' sum after plan `pi`, from the instances' last records.
    pub(super) fn sum_at(&self, insts: &[Instance<'_>], pi: usize) -> u64 {
        insts
            .iter()
            .filter_map(|i| i.counter.as_ref()?.trace.as_ref()?.last())
            .map(|p| {
                p[0].saturating_add(p[1])
                    .saturating_add(p[2])
                    .saturating_add(if self.held_on { p[3] } else { 0 })
                    .saturating_add(p[4])
            })
            .fold(0, u64::saturating_add)
            .saturating_add(
                self.held
                    .get(pi)
                    .copied()
                    .unwrap_or(0)
                    .saturating_mul(self.row_size),
            )
    }
}

/// Each instance's records of a run, taken.
pub(super) fn take_traces(insts: &mut [Instance<'_>]) -> Vec<Vec<Parts>> {
    insts
        .iter_mut()
        .map(|i| {
            i.counter
                .as_mut()
                .and_then(|c| c.trace.take())
                .unwrap_or_default()
        })
        .collect()
}

/// The spec's counter, with each model instance on it held to its line:
/// built within its part of what the cap leaves, the group's sum is what is
/// checked as the rows come.
pub(super) fn run_caps(spec: &Spec, models: &mut [(String, AnyModel)]) -> Option<Counter> {
    let counter = spec.counter();
    if let Some(c) = counter.filter(|c| c.models) {
        models
            .iter_mut()
            .for_each(|(_, m)| m.set_state_cap(Some(c.cap)));
    }
    counter
}

impl Stream {
    /// A restored group's parts on its counter, together, at the caller's
    /// cap: a state past it is refused at the load in the counter's words.
    pub(super) fn hold_counter_to_cap(&self, spec: &Spec) -> Result<(), PastCap> {
        let Some(c) = self.counter else {
            return Ok(());
        };
        let bytes = self.counter_bytes();
        if bytes <= c.cap {
            return Ok(());
        }
        let over = CounterOver {
            ri: 0,
            bytes,
            cap: c.cap,
            parts: Vec::new(),
        };
        let why = crate::bank::refusals::over_counter_message(
            spec,
            "",
            &over,
            crate::bank::refusals::CapFound::AtLoad,
        );
        let top = c.settings.saturating_add(c.allotments);
        Err(PastCap::new(why, top.saturating_add(bytes)))
    }

    /// How a run of `plans` follows the counter: it records the parts after
    /// each plan where the plans could take them past the line, or past half
    /// of it before the notice was said, by the most a plan adds; and where
    /// no copy ran the chunk first and the line is in reach, its instances go
    /// a plan at a time together and stop at the plan past it.
    pub(super) fn follow_counter(&self, spec: &Spec, plans: &[RowPlan], before: usize) -> Follow {
        let (trace, lockstep, line) = match self.counter {
            Some(c) => {
                let past = self.counter_plans_could_pass_bounded(spec, plans, before, c.cap);
                let half = || {
                    !self.counter_warned()
                        && self.counter_plans_could_pass_bounded(spec, plans, before, c.cap / 2)
                };
                // A run after a copy that passed cannot pass the line: it
                // reads the parts only for the notice.
                let trace = match self.counter_run {
                    CounterRun::Checked => half(),
                    _ => past || half(),
                };
                (trace, past && self.counter_run == CounterRun::Guard, c.cap)
            }
            None => (false, false, u64::MAX),
        };
        let held_on = self.counter_holds_rows();
        Follow {
            trace,
            lockstep,
            line,
            held: if trace {
                held_after_each(before, plans)
            } else {
                Vec::new()
            },
            held_on,
            row_size: if held_on { held_row_size(spec) } else { 0 },
            models: self.counter_models(),
            on: self.counter.is_some(),
        }
    }

    /// Whether the model instances' state is on the counter.
    pub(super) fn counter_models(&self) -> bool {
        self.counter.is_some_and(|c| c.models)
    }

    /// The parts on the counter: their bytes now, summed.
    pub fn counter_bytes(&self) -> u64 {
        if self.counter.is_none() {
            return 0;
        }
        let models = if self.counter_models() {
            self.models
                .iter()
                .filter_map(|(_, m)| m.held_state())
                .map(|(h, _)| h)
                .fold(0, u64::saturating_add)
        } else {
            0
        };
        let rings = self
            .persisted
            .conformal_p
            .iter()
            .flatten()
            .filter(|r| r.is_clocked())
            .map(ConformalPRing::state_bytes)
            .fold(0, u64::saturating_add);
        let slots = self
            .persisted
            .checks
            .iter()
            .map(|c| c.clock_bytes().saturating_add(c.ks_bytes()))
            .fold(0, u64::saturating_add);
        let held = if self.counter_holds_rows() {
            self.held_row_bytes()
        } else {
            0
        };
        models
            .saturating_add(rings)
            .saturating_add(slots)
            .saturating_add(held)
    }

    /// Whether the rows held for their labels are on the counter.
    pub(super) fn counter_holds_rows(&self) -> bool {
        self.counter.is_some() && self.held_on_counter
    }

    /// Whether the group said its notice at half the line: any part's
    /// latch, the one each part keeps for its own warning.
    pub(super) fn counter_warned(&self) -> bool {
        (self.counter_models() && self.models.iter().any(|(_, m)| m.state_warned()))
            || self
                .persisted
                .conformal_p
                .iter()
                .flatten()
                .any(|r| r.is_clocked() && r.warned())
            || self
                .persisted
                .checks
                .iter()
                .any(|c| c.clock_warned() == Some(true) || c.ks_warned() == Some(true))
    }

    /// Set every part's latch: the group's notice is said.
    fn mark_counter_warned(&mut self) {
        if self.counter_models() {
            self.models
                .iter_mut()
                .for_each(|(_, m)| m.mark_state_warned());
        }
        self.persisted
            .conformal_p
            .iter_mut()
            .flatten()
            .filter(|r| r.is_clocked())
            .for_each(ConformalPRing::mark_warned);
        self.persisted.checks.iter_mut().for_each(|c| {
            c.mark_clock_warned();
            c.mark_ks_warned();
        });
    }

    /// Whether `plans` plans could take the parts past `line`, by the most a
    /// plan adds to each: a model's row bound (none known is no bound), a
    /// ring's and a clock slot's entry, a held row and its records.
    pub(super) fn counter_could_pass(&self, spec: &Spec, plans: usize, line: u64) -> bool {
        let Some(c) = self.counter else {
            return false;
        };
        let mut row: u64 = 0;
        if c.models {
            for (_, m) in &self.models {
                if m.held_state().is_some() {
                    match m.state_row_bytes() {
                        Some(b) => row = row.saturating_add(b),
                        None => return true,
                    }
                }
            }
        }
        let rings = self
            .persisted
            .conformal_p
            .iter()
            .flatten()
            .filter(|r| r.is_clocked())
            .count() as u64;
        row = row.saturating_add(
            rings.saturating_mul(ConformalPRing::bytes_for(1) - ConformalPRing::bytes_for(0)),
        );
        row = row.saturating_add(
            self.persisted
                .checks
                .iter()
                .map(Checks::clock_row_bytes)
                .fold(0, u64::saturating_add),
        );
        // A row adds at most one row to each instance's feature KS rings.
        row = row.saturating_add(
            self.persisted
                .checks
                .iter()
                .filter_map(|c| c.health_ks.as_ref().filter(|h| h.is_clocked()))
                .map(|h| rheon_core::feature_ks_clock_row_bytes(h.n_features()))
                .fold(0, u64::saturating_add),
        );
        if self.counter_holds_rows() {
            row = row.saturating_add(self.held_row_bound(spec));
        }
        self.counter_bytes()
            .saturating_add(row.saturating_mul(plans as u64))
            > line
    }

    /// The parts' sum after each plan, from the instances' records and the
    /// rows held, and the parts at the plan.
    fn counter_sums(
        &self,
        spec: &Spec,
        traces: &[Vec<Parts>],
        held: &[u64],
    ) -> impl Iterator<Item = (usize, u64)> {
        let size = if self.counter_holds_rows() {
            held_row_size(spec)
        } else {
            0
        };
        let on_held = self.counter_holds_rows();
        (0..held.len()).map(move |pi| {
            let inst = traces
                .iter()
                .filter_map(|t| t.get(pi))
                .flat_map(|p| {
                    let records = if on_held { p[3] } else { 0 };
                    [p[0], p[1], p[2], records, p[4]]
                })
                .fold(0, u64::saturating_add);
            (pi, inst.saturating_add(held[pi].saturating_mul(size)))
        })
    }

    /// Whether a chunk of `rows` rows could take the group's parts on its
    /// counter past its line: each row a plan, and each row held a plan more
    /// when it is released.
    pub fn counter_could_pass_chunk(&self, spec: &Spec, rows: usize) -> bool {
        self.counter.is_some_and(|c| {
            let plans = rows
                .saturating_mul(2)
                .saturating_add(self.persisted.pending.len());
            self.counter_could_pass(spec, plans, c.cap)
        })
    }

    /// The parts by name at plan `pi`, largest first.
    fn counter_named(
        &self,
        spec: &Spec,
        traces: &[Vec<Parts>],
        held: &[u64],
        pi: usize,
    ) -> Vec<(String, u64)> {
        let mut out: Vec<(String, u64)> = Vec::new();
        let labels = self.shared.decays.len() > 1;
        for (i, t) in traces.iter().enumerate() {
            let Some(p) = t.get(pi) else { continue };
            let which = if labels {
                format!(" of model instance {}", i + 1)
            } else {
                String::new()
            };
            if p[0] > 0 {
                out.push((format!("the model's state{which}"), p[0]));
            }
            if p[1] > 0 {
                out.push((format!("the conformal p-value rings{which}"), p[1]));
            }
            if p[2] > 0 {
                let words = self
                    .persisted
                    .checks
                    .get(i)
                    .map_or_else(|| spec.clock_rings_words(), Checks::clock_rings_words);
                out.push((format!("{words}{which}"), p[2]));
            }
            if p[4] > 0 {
                out.push((format!("the feature KS rings{which}"), p[4]));
            }
        }
        if self.counter_holds_rows() {
            let records: u64 = traces
                .iter()
                .filter_map(|t| t.get(pi))
                .map(|p| p[3])
                .fold(0, u64::saturating_add);
            let rows = held[pi].saturating_mul(held_row_size(spec));
            out.push((
                "the rows held for their labels".to_string(),
                rows.saturating_add(records),
            ));
        }
        out.sort_by_key(|a| std::cmp::Reverse(a.1));
        out
    }

    /// Read a run's records: the first plan past the line is recorded as
    /// the group's refusal, and the first past half of it, where the group
    /// has not said so, as its notice, said once and latched in every part.
    /// Returns the plan past the line, if any.
    pub(super) fn read_counter(
        &mut self,
        spec: &Spec,
        traces: &[Vec<Parts>],
        held: &[u64],
        plans: &[RowPlan],
    ) -> Option<usize> {
        let c = self.counter?;
        let warned = self.counter_warned();
        let mut notice = None;
        let mut over = None;
        for (pi, sum) in self.counter_sums(spec, traces, held) {
            if !warned && notice.is_none() && 2 * sum > c.cap {
                notice = Some((pi, sum));
            }
            if sum > c.cap {
                over = Some((pi, sum));
                break;
            }
        }
        if let Some((pi, sum)) = notice {
            let parts = self.counter_named(spec, traces, held, pi);
            let text = state_cap::counter_notice(spec, sum, c.cap, &parts);
            self.mark_counter_warned();
            if let Some(n) = self.persisted.notified.first_mut() {
                n.raise(text);
            }
        }
        let (pi, sum) = over?;
        if self.counter_over.is_none() {
            self.counter_over = Some(CounterOver {
                ri: plans.get(pi).map_or(0, |p| p.ri),
                bytes: sum,
                cap: c.cap,
                parts: self.counter_named(spec, traces, held, pi),
            });
        }
        Some(pi)
    }

    /// The plan past the line a run found, if any.
    pub fn counter_over(&self) -> Option<&CounterOver> {
        self.counter_over.as_ref()
    }

    /// The group past its counter's line: the plan a run found, or a part
    /// on the counter that refused a row on its own (one part alone past
    /// the line), with the other parts as they stand.
    pub fn group_over(&self) -> Option<CounterOver> {
        if let Some(o) = &self.counter_over {
            return Some(o.clone());
        }
        let c = self.counter?;
        let now = self.counter_bytes();
        let one = |what: &str, with: u64, held: u64| {
            let others = now.saturating_sub(held);
            let mut parts = vec![(what.to_string(), with)];
            if others > 0 {
                parts.push(("the other parts".to_string(), others));
            }
            CounterOver {
                ri: 0,
                bytes: with.saturating_add(others),
                cap: c.cap,
                parts,
            }
        };
        if c.models {
            for (_, m) in &self.models {
                if let (Some((with, _)), Some((held, _))) = (m.state_over_cap(), m.held_state()) {
                    return Some(one("the model's state", with, held));
                }
            }
        }
        for r in self.persisted.conformal_p.iter().flatten() {
            if let (true, Some((with, _))) = (r.is_clocked(), r.state_over_cap()) {
                return Some(one("the conformal p-value rings", with, r.state_bytes()));
            }
        }
        for ch in &self.persisted.checks {
            if let Some((with, _)) = ch.calibration_over_cap() {
                return Some(one(ch.clock_rings_words(), with, ch.clock_bytes()));
            }
            if let Some((with, _)) = ch.ks_over_cap() {
                return Some(one("the feature KS rings", with, ch.ks_bytes()));
            }
        }
        None
    }
}
