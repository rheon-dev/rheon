//! `rp.stream.merge`'s `group_close = ["idle"]` and `["flag"]` (PLAN 718):
//! the bank's rules (`bank/closes.rs`, PLAN 707 and 709) over the merged
//! rows, so the merge's state per key is bounded by the keys live.
//!
//! A group closes at the first merged row, of any group, whose clock is
//! more than `group_idle` past the group's last merged row (the live groups
//! in the order of their last rows, `idle_list.rs`); and after a merged row
//! its `group_close_on` column holds true at. A close drops what the merge
//! keeps of the group -- its last clock, its carried values, its stale-row
//! count (kept in the state's total, as the monotone close keeps it) -- and
//! its key's next row starts it fresh: the order check of its merged rows
//! and the values `carry` fills start over, as for a key never seen. The
//! merged rows are in clock order across groups by construction; under
//! `"idle"` a resumed run's row behind the newest merged clock is refused,
//! as the bank refuses it.
//!
//! A closed group keeps its id while rows queued in the inputs' chunks may
//! name it; once the closed ids outnumber the live, those no queued row
//! names are dropped and the rest renumbered, so the ids are bounded by the
//! live groups and one chunk of each input.

use polars::prelude::*;
use rheon_core::ClockValue;

use super::{Merge, Mode, WHO, float_of, keep_vec};
use crate::idle_list::{Idle, IdleList};
use crate::span::Span;

/// `group_close`'s rules for a merge, as the call gives them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MergeClose {
    /// `group_idle` under `"idle"`.
    pub idle: Option<Span>,
    /// `group_close_on` under `"flag"`: a Boolean column of the inputs.
    pub flag: Option<String>,
}

impl MergeClose {
    pub fn is_set(&self) -> bool {
        self.idle.is_some() || self.flag.is_some()
    }
}

/// What a closing merge keeps beside its groups ([module docs](self)).
#[derive(Debug, Clone)]
pub(super) struct Closing {
    idle: Option<(Idle, IdleList)>,
    /// Per group id, whether it is closed, and the count.
    closed: Vec<bool>,
    n_closed: usize,
    /// The merged rows' newest clock key, under `"idle"`: saved.
    pub(super) newest: Option<i64>,
    /// The closes of the pull in flight, settled as it ends.
    closes: Vec<u32>,
}

/// A clock key as the clock it keys.
fn clock_value(mode: Mode, key: i64) -> ClockValue {
    match mode {
        Mode::Int => ClockValue::I64(key),
        Mode::Float => ClockValue::F64(float_of(key)),
        Mode::Temporal { unit_ns } => ClockValue::Ns(key.saturating_mul(unit_ns)),
    }
}

impl Closing {
    /// The live groups of `last` in the order of their last rows.
    fn list(last: &[Option<i64>], closed: &[bool]) -> IdleList {
        let mut live: Vec<(i64, usize)> = last
            .iter()
            .enumerate()
            .filter(|&(g, _)| !closed.get(g).copied().unwrap_or(false))
            .filter_map(|(g, l)| l.map(|l| (l, g)))
            .collect();
        live.sort_unstable();
        IdleList::of(live.into_iter().map(|(_, g)| g))
    }

    /// Before a merged row at `key`: the groups idle at it close, their
    /// last clocks dropped.
    #[inline]
    pub(super) fn before_row(&mut self, key: i64, mode: Mode, last: &mut [Option<i64>]) {
        let Some((span, l)) = self.idle.as_mut() else {
            return;
        };
        let now = clock_value(mode, key);
        while let Some(h) = l.head() {
            let Some(at) = last[h] else {
                l.remove(h);
                continue;
            };
            if !span.past(now, clock_value(mode, at)) {
                break;
            }
            l.remove(h);
            last[h] = None;
            self.closed[h] = true;
            self.n_closed += 1;
            self.closes.push(h as u32);
        }
    }

    /// Whether a row at `key` is behind the newest merged row, under
    /// `"idle"`.
    #[inline]
    pub(super) fn behind(&self, key: i64) -> bool {
        self.idle.is_some() && self.newest.is_some_and(|n| key < n)
    }

    /// A merged row of group `gid` at `key` went out: whether it reopens a
    /// closed group, its carried values starting over.
    #[inline]
    pub(super) fn took(&mut self, gid: usize, key: i64) -> bool {
        if self.idle.is_some() {
            self.newest = Some(self.newest.map_or(key, |n| n.max(key)));
        }
        if let Some((_, l)) = self.idle.as_mut() {
            l.touch(gid);
        }
        if gid >= self.closed.len() {
            self.closed.resize(gid + 1, false);
        }
        if self.closed[gid] {
            self.closed[gid] = false;
            self.n_closed -= 1;
            return true;
        }
        false
    }

    /// Whether group `gid` is closed and not yet taken up again.
    #[inline]
    pub(super) fn is_closed(&self, gid: usize) -> bool {
        self.closed.get(gid) == Some(&true)
    }

    /// The row of group `gid` its flag holds true at closes the group after
    /// it.
    #[inline]
    pub(super) fn flagged(&mut self, gid: usize, last: &mut [Option<i64>]) {
        if let Some((_, l)) = self.idle.as_mut() {
            l.remove(gid);
        }
        last[gid] = None;
        self.closed[gid] = true;
        self.n_closed += 1;
        self.closes.push(gid as u32);
    }
}

impl Merge {
    /// The call's rules checked; the closing state built.
    pub(super) fn check_closes(&mut self) -> PolarsResult<()> {
        let c = self.cfg.close.clone();
        if !c.is_set() {
            return Ok(());
        }
        if self.cfg.group.is_none() {
            polars_bail!(ComputeError:
                "{WHO}: group_close needs a group column, but no group is given, so every row \
                 belongs to one group. Give group, or leave out group_close."
            );
        }
        if self.cfg.monotone {
            polars_bail!(ComputeError:
                "{WHO}: group_close=\"monotone\" closes every group but the one with the \
                 largest key as that key arrives, so it is given alone. Give \"monotone\" alone, \
                 or leave it out."
            );
        }
        let idle = match &c.idle {
            None => None,
            Some(span) => {
                let v = span.value();
                if !(v > 0.0 && v.is_finite()) {
                    polars_bail!(ComputeError:
                        "{WHO}: group_idle must be a positive, finite span, but it is {span}. \
                         Set it to the span after which a group with no row is closed."
                    );
                }
                let temporal = matches!(self.mode, Mode::Temporal { .. });
                if span.is_duration() != temporal {
                    let want = if temporal {
                        "a duration, such as \"30m\", since the clock is temporal"
                    } else {
                        "a number of clock units, since the clock is a number"
                    };
                    return Err(crate::wrong_type(format!(
                        "{WHO}: group_idle is {span}, but it must be {want}."
                    )));
                }
                if self.cfg.restart.is_some() {
                    polars_bail!(ComputeError:
                        "{WHO}: group_close=[\"idle\"] and restart_after_step_back cannot both \
                         be set: \"idle\" needs the merged rows in clock order across the \
                         groups, and refuses a row behind the newest clock merged, so no step \
                         back is left to start an input again at. Leave out \
                         restart_after_step_back, or \"idle\"."
                    );
                }
                if self.cfg.skip_step_back {
                    polars_bail!(ComputeError:
                        "{WHO}: group_close=[\"idle\"] and on_step_back=\"skip\" cannot both be \
                         set: \"idle\" needs the merged rows in clock order across the groups, \
                         and refuses a row behind the newest clock merged rather than skip it. \
                         Leave out on_step_back, or \"idle\"."
                    );
                }
                Some(Idle::of(span))
            }
        };
        if let Some(f) = &c.flag {
            let mut found = false;
            for input in &self.inputs {
                match input.schema.get(f) {
                    None => {}
                    Some(DataType::Boolean | DataType::Null) => found = true,
                    Some(d) => {
                        return Err(crate::wrong_type(format!(
                            "{WHO}: the group_close_on column {f:?} of input {:?} must be \
                             Boolean, but it is {}. Cast it, such as with \
                             pl.col({f:?}).cast(pl.Boolean).",
                            input.name,
                            super::dtype_text(d)
                        )));
                    }
                }
            }
            if !found {
                return Err(PolarsError::ColumnNotFound(
                    format!(
                        "{WHO}: no input has the group_close_on column {f:?}. Give it to the \
                         inputs whose rows close their group, or leave out group_close_on."
                    )
                    .into(),
                ));
            }
        }
        self.closing = Some(Box::new(Closing {
            idle: idle.map(|s| (s, IdleList::new())),
            closed: Vec::new(),
            n_closed: 0,
            newest: None,
            closes: Vec::new(),
        }));
        Ok(())
    }

    /// The refusal of a row behind the newest merged clock under
    /// `group_close = ["idle"]`: at row `row` of input `i` (`None` for a row
    /// a state held).
    #[cold]
    pub(super) fn behind_refusal(&self, i: usize, row: Option<u64>) -> PolarsError {
        let at = match row {
            Some(r) => format!(
                "input {:?}'s row {r} (counting from 0)",
                self.inputs[i].name
            ),
            None => format!("a row of input {:?} the state held", self.inputs[i].name),
        };
        polars_err!(ComputeError:
            "{WHO}: {at} is behind the newest clock of the merged rows, but \
             group_close=[\"idle\"] needs the merged rows in clock order across the groups: a \
             group closed by a later clock would have taken this row. Resume on the inputs cut \
             after the clock the state last read, or leave out \"idle\"."
        )
    }

    /// The newest clock of the merged rows, under `"idle"`.
    pub(super) fn newest(&self) -> Option<i64> {
        self.closing.as_ref()?.newest
    }

    /// The live groups in the order of their last rows again, at a load:
    /// none closed, the newest merged clock the state's, or the latest
    /// group's.
    pub(super) fn rebuild_closes(&mut self, newest: Option<i64>) {
        let last = &self.group_last;
        if let Some(c) = self.closing.as_mut() {
            c.closed = vec![false; last.len()];
            c.n_closed = 0;
            if let Some((_, l)) = c.idle.as_mut() {
                *l = Closing::list(last, &c.closed);
                c.newest = newest.or_else(|| last.iter().flatten().max().copied());
            }
        }
    }

    /// Each input's rows' flags under `"flag"`: true where the row closes
    /// its group; empty where the call names no flag or the chunk none.
    pub(super) fn flags(&self, df: &DataFrame) -> PolarsResult<Vec<bool>> {
        let Some(f) = self.cfg.close.flag.as_deref() else {
            return Ok(Vec::new());
        };
        let Ok(col) = df.column(f) else {
            return Ok(Vec::new());
        };
        let ca = col.cast(&DataType::Boolean)?;
        let ca = ca.bool()?;
        if !ca.any() {
            return Ok(Vec::new());
        }
        Ok(ca.iter().map(|v| v.unwrap_or(false)).collect())
    }

    /// As a pull ends: a closed group's carried values and stale-row count
    /// are dropped, and the closed ids no queued row names are dropped once
    /// they outnumber the live, their bytes leaving the total then (a
    /// closed id keeps its key's entry until that point, so the total
    /// counts it).
    pub(super) fn settle_closes(&mut self) {
        let Some(mut c) = self.closing.take() else {
            return;
        };
        for &g in &c.closes {
            let gi = g as usize;
            if c.closed[gi] {
                for col in &mut self.carry {
                    col.slots[gi] = None;
                }
                self.skipped_closed = self
                    .skipped_closed
                    .saturating_add(std::mem::take(&mut self.skipped_step_back[gi]));
            }
        }
        c.closes.clear();
        let n = self.group_keys.len();
        if c.n_closed > 64 && 2 * c.n_closed > n {
            self.compact(&mut c);
        }
        self.closing = Some(c);
    }

    /// The closed ids no queued row names dropped, and the rest renumbered
    /// in their order ([module docs](self)).
    fn compact(&mut self, c: &mut Closing) {
        let n = self.group_keys.len();
        // The groups made since the last merged row of one are open.
        c.closed.resize(n, false);
        let mut named = vec![false; n];
        for input in &self.inputs {
            for block in &input.queue {
                for &g in &block.gids[block.pos.min(block.gids.len())..] {
                    named[g as usize] = true;
                }
            }
        }
        let mut remap = vec![super::CLOSED; n];
        let mut kept = 0u32;
        for g in 0..n {
            if !c.closed[g] || named[g] {
                remap[g] = kept;
                kept += 1;
            }
        }
        if kept as usize == n {
            return;
        }
        for (g, &to) in remap.iter().enumerate() {
            if to == super::CLOSED {
                let len = self.group_keys[g].as_deref().map_or(0, str::len);
                self.total.release(self.group_bytes(len));
                // A dropped id's stale rows stay counted, as a closed
                // group's.
                self.skipped_closed = self
                    .skipped_closed
                    .saturating_add(std::mem::take(&mut self.skipped_step_back[g]));
            }
        }
        keep_vec(&mut self.group_keys, &remap);
        keep_vec(&mut self.group_last, &remap);
        keep_vec(&mut self.skipped_step_back, &remap);
        keep_vec(&mut self.skipped_run, &remap);
        keep_vec(&mut c.closed, &remap);
        if !self.carry.is_empty() {
            keep_vec(&mut self.pos, &remap);
        }
        for col in &mut self.carry {
            keep_vec(&mut col.slots, &remap);
        }
        self.gid_of.clear();
        self.null_gid = None;
        for (gid, key) in self.group_keys.iter().enumerate() {
            match key {
                Some(k) => {
                    self.gid_of.insert(k.clone(), gid as u32);
                }
                None => self.null_gid = Some(gid as u32),
            }
        }
        for input in &mut self.inputs {
            for block in &mut input.queue {
                // A row already out may name a dropped id, which becomes
                // `CLOSED`: it is read no more, and a block still queued at
                // a later compaction keeps it so (it indexes no remap).
                for g in &mut block.gids {
                    if *g != super::CLOSED {
                        *g = remap[*g as usize];
                    }
                }
            }
        }
        c.n_closed = c.closed.iter().filter(|&&x| x).count();
        if let Some((_, l)) = c.idle.as_mut() {
            *l = Closing::list(&self.group_last, &c.closed);
        }
    }
}
