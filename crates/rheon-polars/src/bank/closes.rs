//! The close rules that end a group at a row of the stream and free it:
//! `group_close = ["idle"]` with `group_idle` (PLAN 707), and `["flag"]`
//! with `group_close_on` (PLAN 709).
//!
//! **The flag.** A row of weight above 0 its `group_close_on` column holds
//! true at is predicted and learned, then its group closes, with that row
//! as the closed row's place in the queue: the output is the output of
//! `drop_groups` called just after it. A flag on a row of weight 0 closes
//! nothing and is counted (`close_flags_ignored`); false and null close
//! nothing. The flag reads the group's own rows alone, so it asks no order
//! across groups, unless `"idle"` beside it does.
//!
//! **The rule.** A spec's rows of weight above 0 are read in input order
//! across its groups, and each must be at or after the newest clock the
//! spec has read: a row behind it is refused by row, the bank left as it
//! was. A group closes at the first such row, of any group, whose clock is
//! more than `group_idle` past the group's last such row, a difference of
//! raw clocks ([`idle_past`]). That row is the closed row's place in the
//! queue (`queue_closed` sorts by it), so the queue is a function of the
//! data alone, whatever the chunking; a group's own returning row is the
//! case where the closing row is its own. The group's state is freed, and
//! every later row of it, weight 0 included, meets a fresh stream: the
//! output is the output of `drop_groups` called just before the closing
//! row. A row of weight 0 moves no clock (hard rule 9): it is not held to
//! the order, closes nothing and keeps no group alive.
//!
//! **How.** Before any group learns, [`plan`] walks the chunk in input
//! order with the spec's live groups in the order of their last rows: the
//! saved ones in a set ordered by clock ([`Closes::silent`]), the chunk's in
//! a queue, which under the order rule is sorted by construction. It is
//! read only, so a refused chunk moves nothing. Its product is each chunk
//! group's spans ([`CloseBound`], handed to the group's run on its stream),
//! the saved groups closed without a row in the chunk, and what the spec
//! keeps after the chunk, which [`commit`] takes once the chunk is learned.
//!
//! **Refit budgets.** A group's refit reservation is kept for the group's
//! life and given back when it closes, and a new group, or a group started
//! afresh after its close, is admitted against the budget at its first
//! row. Both are decided here, in row order, so which groups refit does not
//! depend on the chunking (hard rule 3).
//!
//! **State.** The spec's newest clock and the close counts are saved
//! ([`CloseMark`]); the set of live groups is not, as each group's stream
//! keeps its last clock and the set is rebuilt from them at a load
//! ([`Closes::rebuild`]).

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap};

use polars::prelude::*;
use rheon_core::ClockValue;
use serde::{Deserialize, Serialize};

use super::{GroupKey, Groups, Streams};
use crate::arrow::ClockCol;
use crate::span::Span;
use crate::spec::Spec;
use crate::stream::Stream;

/// Where a close rule ends one of a group's spans in a chunk: the rows of
/// the group from `pos` (a place in its rows) on belong to a fresh stream,
/// and the span before closes with its row at chunk row `at`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CloseBound {
    pub pos: usize,
    pub at: usize,
    /// Whether the fresh stream gives its refits up, past the spec's
    /// `refit_budget`; `None` takes the closed stream's standing, as a
    /// session close does.
    pub give_up: Option<bool>,
}

/// A clock value ordered: a float clock by its total order, an integer or
/// temporal one by its integer. A spec's clock keeps one form.
#[derive(Debug, Clone, Copy)]
pub(crate) struct OrdClock(pub ClockValue);

impl PartialEq for OrdClock {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for OrdClock {}

impl PartialOrd for OrdClock {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrdClock {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.0, other.0) {
            (ClockValue::F64(a), ClockValue::F64(b)) => a.total_cmp(&b),
            (ClockValue::Ns(a), ClockValue::Ns(b)) | (ClockValue::I64(a), ClockValue::I64(b)) => {
                a.cmp(&b)
            }
            (a, b) => a.seconds().total_cmp(&b.seconds()),
        }
    }
}

/// The close counts a spec keeps, for `summary()`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// Groups closed by `"idle"`.
    pub idle: u64,
    /// Groups closed by `"flag"`.
    pub flag: u64,
    /// Flags on rows of weight 0, which close nothing.
    pub flags_ignored: u64,
}

/// One spec's close state under a rule that closes at rows.
#[derive(Debug, Clone, Default)]
pub(crate) struct Closes {
    /// The live groups under `"idle"`, by their last row of weight above 0:
    /// each group's stream's last clock. Rebuilt at a load, never saved.
    silent: BTreeSet<(OrdClock, GroupKey)>,
    /// The newest clock of a row of weight above 0 the spec has read.
    pub newest: Option<ClockValue>,
    /// Under `"idle"` beside `"flag"`, the groups a flag closed at a row at
    /// `newest`: their rows at that clock were learned, which their last
    /// clocks, gone with them, no longer say (`skip_learned`).
    pub flagged: Vec<GroupKey>,
    pub counts: Counts,
}

/// What a bank file keeps of a spec's [`Closes`] (schema 75): every field
/// written only when it is not empty, so a spec that never closed writes
/// nothing.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct CloseMark {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub newest: Option<ClockValue>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub closed_idle: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub closed_flag: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub flags_ignored: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flagged: Vec<GroupKey>,
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

impl CloseMark {
    pub(crate) fn is_empty(&self) -> bool {
        *self == CloseMark::default()
    }
}

impl Closes {
    /// The mark a bank file keeps.
    pub(crate) fn mark(&self) -> CloseMark {
        let mut flagged = self.flagged.clone();
        flagged.sort();
        flagged.dedup();
        CloseMark {
            newest: self.newest,
            closed_idle: self.counts.idle,
            closed_flag: self.counts.flag,
            flags_ignored: self.counts.flags_ignored,
            flagged,
        }
    }

    /// A spec's close state from its mark and its streams, as a load
    /// rebuilds it: every group with a last clock is live.
    pub(crate) fn rebuild(spec: &Spec, mark: Option<&CloseMark>, streams: &Streams) -> Self {
        let mut c = Closes::default();
        if let Some(m) = mark {
            c.newest = m.newest;
            c.flagged = m.flagged.clone();
            c.counts = Counts {
                idle: m.closed_idle,
                flag: m.closed_flag,
                flags_ignored: m.flags_ignored,
            };
        }
        if spec.closes_idle() {
            for (key, stream) in streams {
                if let Some(last) = stream.persisted.clock.last_row_clock() {
                    c.silent.insert((OrdClock(last), key.clone()));
                }
            }
        }
        c
    }

    /// A group leaves the bank between calls (`drop_groups`).
    pub(crate) fn forget(&mut self, key: &GroupKey, stream: &Stream) {
        if let Some(last) = stream.persisted.clock.last_row_clock() {
            self.silent.remove(&(OrdClock(last), key.clone()));
        }
    }
}

/// Whether `now` is more than `idle` past `last`: on a temporal clock with
/// a duration, in integer nanoseconds exactly; otherwise as `gap_cap`'s
/// cut is read ([`crate::windows::past_cap`]), exactly on an integer clock.
pub(crate) fn idle_past(now: ClockValue, last: ClockValue, idle: &Span) -> bool {
    match (now, last, idle.nanos()) {
        (ClockValue::Ns(c), ClockValue::Ns(p), Some(ns)) => i128::from(c) - i128::from(p) > ns,
        _ => crate::windows::past_cap(now, last, idle.value()),
    }
}

/// Where a group is in the walk.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Local {
    /// No row of weight above 0 in the chunk yet: its saved standing holds.
    Untouched,
    /// Its last row of weight above 0, and the version its queue entry
    /// carries.
    Live(ClockValue, u32),
    /// Closed in the chunk, with no row of weight above 0 since.
    Closed,
}

/// One spec's plan for a chunk ([`plan`]).
pub(crate) struct Plan {
    /// Per chunk group, in the groups' order, its spans' ends.
    pub bounds: Vec<Vec<CloseBound>>,
    /// Per chunk group, whether it ends the chunk closed with no row after
    /// its close: freed then.
    pub ends_closed: Vec<bool>,
    /// Per chunk group, its last clock at the chunk's end where it moved.
    last: Vec<Option<ClockValue>>,
    /// Per chunk group, its key, and its last clock as the chunk found it.
    pub keys: Vec<GroupKey>,
    before: Vec<Option<ClockValue>>,
    /// Per chunk group, whether the walk moved its place among the live.
    moved: Vec<bool>,
    /// Saved groups with no row in the chunk that close in it, each with
    /// the row it closes at and its last clock.
    pub outside: Vec<(GroupKey, usize, ClockValue)>,
    newest: Option<ClockValue>,
    flagged: Vec<GroupKey>,
    counts: Counts,
    /// The chunk's new groups whose refits are given up as they are made.
    pub give_up_new: Vec<usize>,
    /// The spec's refit reservations after the chunk.
    pub reserved: f64,
}

/// The clock and weight [`plan`] reads, laid out as the spec's runs read
/// them.
pub(crate) type Cols<'a> = (Option<&'a ClockCol>, Option<&'a [f64]>);

/// The refit bookkeeping [`plan`] moves, in the bank's own fields: a refused
/// chunk puts them back (`RefitsBefore`).
pub(crate) struct Refits<'a> {
    pub reserved: f64,
    pub noticed: &'a mut bool,
    pub notices: &'a mut Vec<String>,
}

/// The chunk's plan for spec `spec` ([module docs](self)), or the first row
/// it refuses, with the error.
///
/// `places` are the chunk groups' places in `streams`, and `fresh` which of
/// them the chunk made.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan(
    spec: &Spec,
    closes: &Closes,
    groups: &Groups<'_>,
    places: &[usize],
    fresh: &[bool],
    streams: &Streams,
    (clock, weight): Cols<'_>,
    chunk: &crate::arrow::ArrowChunk,
    refits: Refits<'_>,
) -> Result<Plan, (usize, PolarsError)> {
    let rows = chunk.rows();
    // The flags as the chunk holds them, by input row.
    let flags = match spec
        .group_close_on
        .as_deref()
        .filter(|_| spec.closes_flag())
    {
        Some(c) => Some(chunk.f64(spec, "group_close_on", c).map_err(|e| (0, e))?),
        None => None,
    };
    let n_g = groups.len();
    let n: usize = (0..n_g).map(|g| groups.rows(g).len()).sum();
    // Each chunk row's group and place in the laid-out columns.
    let mut owner = vec![(0u32, 0usize); n];
    let mut base = Vec::with_capacity(n_g);
    let mut b = 0usize;
    for g in 0..n_g {
        base.push(b);
        for (ri, &r) in groups.rows(g).iter().enumerate() {
            owner[r] = (g as u32, b + ri);
        }
        b += groups.rows(g).len();
    }
    let keys: Vec<GroupKey> = (0..n_g).map(|g| groups.key(g).to_key()).collect();
    let in_chunk: HashMap<&GroupKey, usize> =
        keys.iter().enumerate().map(|(g, k)| (k, g)).collect();
    let idle = spec.group_idle.as_ref().filter(|_| spec.closes_idle());
    let mut local = vec![Local::Untouched; n_g];
    let mut bounds: Vec<Vec<CloseBound>> = vec![Vec::new(); n_g];
    let mut outside: Vec<(GroupKey, usize, ClockValue)> = Vec::new();
    let mut queue: std::collections::VecDeque<(ClockValue, usize, u32)> =
        std::collections::VecDeque::new();
    let mut version = vec![0u32; n_g];
    let mut saved = closes.silent.iter().peekable();
    let mut newest = closes.newest;
    let mut flagged = closes.flagged.clone();
    let mut counts = closes.counts;
    let close_in_chunk = |g: usize, r: usize, bounds: &mut Vec<Vec<CloseBound>>| {
        let pos = groups.rows(g).partition_point(|&i| i < r);
        bounds[g].push(CloseBound {
            pos,
            at: r,
            give_up: None,
        });
    };
    for (r, &(g, at)) in owner.iter().enumerate() {
        let g = g as usize;
        let flag = flags.is_some_and(|f| f.get(r).is_some_and(|v| v != 0.0));
        if weight.is_some_and(|w| w[at] == 0.0) {
            counts.flags_ignored += u64::from(flag);
            continue;
        }
        if let (Some(idle), Some(clock)) = (idle, clock) {
            let t = clock.at(at);
            if let Some(nw) = newest
                && t.is_before(nw)
            {
                return Err((r, behind_newest(spec, t, nw, rows.at(r))));
            }
            if newest.is_none_or(|nw| nw.is_before(t)) {
                flagged.clear();
            }
            newest = Some(t);
            // The saved groups no row of the chunk has moved come first: their
            // last clocks are at or before every clock of the chunk.
            loop {
                while let Some((_, k)) = saved.peek() {
                    match in_chunk.get(k) {
                        Some(&g2) if local[g2] != Local::Untouched => {
                            saved.next();
                        }
                        _ => break,
                    }
                }
                let Some((c, k)) = saved.peek() else { break };
                if !idle_past(t, c.0, idle) {
                    break;
                }
                match in_chunk.get(k) {
                    Some(&g2) => {
                        close_in_chunk(g2, r, &mut bounds);
                        local[g2] = Local::Closed;
                    }
                    None => outside.push(((*k).clone(), r, c.0)),
                }
                counts.idle += 1;
                saved.next();
            }
            // Then the chunk's own, oldest first; an entry a later row of its
            // group has moved is passed over.
            while let Some(&(c, g2, v)) = queue.front() {
                if local[g2] != Local::Live(c, v) {
                    queue.pop_front();
                    continue;
                }
                if !idle_past(t, c, idle) {
                    break;
                }
                close_in_chunk(g2, r, &mut bounds);
                local[g2] = Local::Closed;
                counts.idle += 1;
                queue.pop_front();
            }
            version[g] = version[g].wrapping_add(1);
            local[g] = Local::Live(t, version[g]);
            queue.push_back((t, g, version[g]));
        }
        // The flagged row is its span's last: the group's rows after it
        // meet a fresh stream.
        if flag {
            let pos = groups.rows(g).partition_point(|&i| i <= r);
            bounds[g].push(CloseBound {
                pos,
                at: r,
                give_up: None,
            });
            local[g] = Local::Closed;
            counts.flag += 1;
            if idle.is_some() {
                flagged.push(keys[g].clone());
            }
        }
    }
    // A group ends the chunk closed, and is freed, where no row of it
    // follows its last close: a row of weight 0 after it is a fresh
    // stream's, which stays, as it would after `drop_groups`.
    let ends_closed: Vec<bool> = (0..n_g)
        .map(|g| {
            bounds[g]
                .last()
                .is_some_and(|b| b.pos == groups.rows(g).len())
        })
        .collect();
    let last: Vec<Option<ClockValue>> = local
        .iter()
        .map(|l| match l {
            Local::Live(c, _) => Some(*c),
            _ => None,
        })
        .collect();
    let before = (0..n_g)
        .map(|g| {
            streams
                .get_index(places[g])
                .and_then(|(_, s)| s.persisted.clock.last_row_clock())
        })
        .collect();
    let moved = (0..n_g).map(|g| local[g] != Local::Untouched).collect();
    let mut plan = Plan {
        bounds,
        ends_closed,
        last,
        keys,
        before,
        moved,
        outside,
        newest,
        flagged,
        counts,
        give_up_new: Vec::new(),
        reserved: refits.reserved,
    };
    admit(spec, &mut plan, groups, places, fresh, streams, refits);
    Ok(plan)
}

/// The refusal of a row behind the spec's newest clock.
fn behind_newest(spec: &Spec, now: ClockValue, newest: ClockValue, row: usize) -> PolarsError {
    let column = spec.clock.as_deref().unwrap_or("");
    let back = match (now, newest) {
        (ClockValue::Ns(c), ClockValue::Ns(p)) => {
            crate::span::format_duration(i128::from(p) - i128::from(c))
        }
        (ClockValue::I64(c), ClockValue::I64(p)) => (i128::from(p) - i128::from(c)).to_string(),
        (c, p) => crate::spec::num_label(p.delta(c)),
    };
    polars_err!(ComputeError:
        "spec {:?}: row {row} (counting from 0) has clock column {column:?} {back} behind the \
         newest clock the spec has read, but group_close=[\"idle\"] reads the clock across the \
         spec's groups, so its rows of weight above 0 must be in clock order across groups. The \
         bank refused the chunk and learned none of it. Sort the rows by the clock, skip the rows \
         a saved state has learned with ModelBank.skip_learned (or --skip-learned), or leave \
         \"idle\" out of group_close.",
        spec.name
    )
}

/// The refit reservations of the plan's spans, in row order (module docs):
/// at a close the span's reservation comes back, and at a span's first row
/// it is admitted against the budget or gives its refits up.
#[allow(clippy::too_many_arguments)]
fn admit(
    spec: &Spec,
    plan: &mut Plan,
    groups: &Groups<'_>,
    places: &[usize],
    fresh: &[bool],
    streams: &Streams,
    refits: Refits<'_>,
) {
    let Some(budget) = spec.model.refit_budget_mib() else {
        return;
    };
    let budget = budget * 1024.0 * 1024.0;
    // (row, phase, group or outside index, span): a close at a row comes
    // before the row's own span opens (phase 0, then 1).
    #[derive(Clone, Copy)]
    enum Who {
        Chunk(usize, usize),
        Outside(usize),
    }
    let mut events: Vec<(usize, u8, Who)> = Vec::new();
    for (g, &new) in fresh.iter().enumerate().take(groups.len()) {
        let idx = groups.rows(g);
        if new {
            events.push((idx[0], 1, Who::Chunk(g, 0)));
        }
        for (k, b) in plan.bounds[g].iter().enumerate() {
            events.push((b.at, 0, Who::Chunk(g, k)));
            if b.pos < idx.len() {
                events.push((idx[b.pos], 1, Who::Chunk(g, k + 1)));
            }
        }
    }
    for (o, (_, at, _)) in plan.outside.iter().enumerate() {
        events.push((*at, 0, Who::Outside(o)));
    }
    if events.is_empty() {
        return;
    }
    events.sort_by_key(|&(row, phase, who)| {
        let tie = match who {
            Who::Chunk(g, _) => g,
            Who::Outside(o) => groups.len() + o,
        };
        (row, phase, tie)
    });
    // What a span reserves: its spec's alone decides it, as a fresh
    // stream's models are sized by it.
    let need = Stream::new_for(spec, 0).map_or(0.0, |s| s.refit_reservation() as f64);
    if need == 0.0 {
        return;
    }
    // Per chunk group, each span's admission; a saved group's first span
    // stands as its stream does.
    let mut admitted: Vec<Vec<bool>> = (0..groups.len())
        .map(|g| {
            let first = streams
                .get_index(places[g])
                .is_some_and(|(_, s)| !s.refit_over_budget());
            let mut v = vec![first];
            v.resize(plan.bounds[g].len() + 1, false);
            v
        })
        .collect();
    let mut reserved = refits.reserved;
    for (_, phase, who) in events {
        match (phase, who) {
            (0, Who::Chunk(g, k)) => {
                if admitted[g][k] {
                    reserved = (reserved - need).max(0.0);
                }
            }
            (0, Who::Outside(o)) => {
                let key = &plan.outside[o].0;
                if let Some(s) = streams.get(key)
                    && !s.refit_over_budget()
                {
                    reserved = (reserved - need).max(0.0);
                }
            }
            (_, Who::Chunk(g, k)) => {
                if reserved + need <= budget {
                    reserved += need;
                    admitted[g][k] = true;
                } else {
                    admitted[g][k] = false;
                    super::refit_notice(
                        spec,
                        &plan.keys[g],
                        need,
                        true,
                        &mut *refits.noticed,
                        &mut *refits.notices,
                    );
                    if k == 0 {
                        plan.give_up_new.push(g);
                    }
                }
            }
            (_, Who::Outside(_)) => {}
        }
    }
    for (g, spans) in admitted.iter().enumerate() {
        for (k, b) in plan.bounds[g].iter_mut().enumerate() {
            b.give_up = Some(!spans[k + 1]);
        }
    }
    plan.reserved = reserved;
}

/// Take the chunk's plan into the spec's close state once the chunk is
/// learned: each chunk group's place in the live set moves to its last
/// clock, and a closed one leaves it, as do the saved groups closed
/// without a row in the chunk.
pub(crate) fn commit(closes: &mut Closes, plan: &Plan) {
    for (g, key) in plan.keys.iter().enumerate() {
        if !plan.moved[g] && plan.bounds[g].is_empty() {
            continue;
        }
        if let Some(b) = plan.before[g] {
            closes.silent.remove(&(OrdClock(b), key.clone()));
        }
        if let Some(l) = plan.last[g] {
            closes.silent.insert((OrdClock(l), key.clone()));
        }
    }
    for (key, _, c) in &plan.outside {
        closes.silent.remove(&(OrdClock(*c), key.clone()));
    }
    closes.newest = plan.newest;
    closes.flagged.clone_from(&plan.flagged);
    closes.counts = plan.counts;
}

impl super::Bank {
    /// Each spec's close state from the marks a file keeps and its streams
    /// (`load`). A spec whose groups close at rows and whose file has no
    /// mark has read no row of weight above 0.
    pub(super) fn restore_closes(&mut self, saved: &[(usize, CloseMark)]) -> Result<(), String> {
        let mut marks: Vec<Option<&CloseMark>> = vec![None; self.specs.len()];
        for (si, m) in saved {
            let Some(slot) = marks.get_mut(*si) else {
                return Err(format!(
                    "state file: it is damaged, since what it keeps of the groups it closed names \
                     spec {si} (counting from 0), and it has {} specs. Load an undamaged copy of \
                     the state file, or rebuild it from its input.",
                    self.specs.len()
                ));
            };
            *slot = Some(m);
        }
        for (si, spec) in self.specs.iter().enumerate() {
            self.closes[si] = if spec.closes_at_rows() {
                Closes::rebuild(spec, marks[si], &self.states[si])
            } else {
                Closes::default()
            };
        }
        Ok(())
    }

    /// The close counts of spec `si`, for `summary()`: each of its rules'
    /// own, `None` for a rule it does not close by.
    pub(crate) fn summary_closes(&self, si: usize) -> crate::summary::CloseCounts {
        let (spec, c) = (&self.specs[si], self.closes[si].counts);
        crate::summary::CloseCounts {
            idle: spec.closes_idle().then_some(c.idle),
            flag: spec.closes_flag().then_some(c.flag),
            flags_ignored: spec.closes_flag().then_some(c.flags_ignored),
        }
    }
}

impl super::Bank {
    /// Free a group a close rule closed: its stream, its window core, its
    /// share of the bank's total and, keyed by it, its PCA signs. Its
    /// refit reservation is not given back here: the plan gave it back at
    /// the close.
    pub(super) fn free_closed(&mut self, si: usize, key: &GroupKey) {
        if let Some(mut stream) = self.states[si].swap_remove(key) {
            super::say_notices(&mut self.notices, &self.specs[si], key, &mut stream);
            self.total.held[si] = self.total.held[si].saturating_sub(stream.held_noted);
        }
        self.resolvers[si].runs.remove(key);
        self.resolvers[si].saved.remove(key);
        if !self.pca_prev.is_empty() {
            self.pca_prev
                .retain(|(s, g, _), _| *s != si || g.as_ref() != Some(key));
        }
    }
}

impl super::Bank {
    /// Per spec under `group_close = ["idle"]`, the newest clock of a row
    /// of weight above 0 it has read: every row before it was read, in
    /// whichever group (`skip_learned`); `None` for every other spec, and
    /// before the first such row.
    pub fn close_floors(&self) -> Vec<Option<ClockValue>> {
        self.specs
            .iter()
            .zip(&self.closes)
            .map(|(spec, c)| c.newest.filter(|_| spec.closes_idle()))
            .collect()
    }

    /// Per spec under `group_close = ["idle", "flag"]`, the groups a flag
    /// closed at a row at its [`close_floors`](Self::close_floors) clock:
    /// their rows at that clock were learned (`skip_learned`). Empty for
    /// every other spec.
    pub fn close_flagged(&self) -> Vec<Vec<GroupKey>> {
        self.specs
            .iter()
            .zip(&self.closes)
            .map(|(spec, c)| {
                let mut keys = if spec.closes_idle() {
                    c.flagged.clone()
                } else {
                    Vec::new()
                };
                keys.sort();
                keys.dedup();
                keys
            })
            .collect()
    }
}
