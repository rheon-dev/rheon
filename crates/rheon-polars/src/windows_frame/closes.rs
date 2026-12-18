//! `with_windows`' `group_close` (PLAN 718): the bank's `"idle"` and
//! `"flag"` rules (`bank/closes.rs`, PLAN 707 and 709), so a run's state per
//! key is bounded by the keys live at once, not the keys seen.
//!
//! A group closes at the first row of weight above 0, of any group, whose
//! clock is more than `group_idle` past the group's last such row; and
//! after a row of weight above 0 its `group_close_on` column holds true at.
//! The closed group's open windows end there as at a gap past `gap_cap`,
//! its state is dropped, and its key's next row starts it fresh: every
//! output, the row operators that carry across a `gap_cap` cut included
//! (`increment`, `tick_sign`, `run_length`, `ewm_profile`), is the output
//! of a stream whose rows of the key after the close carry another key.
//! Rows of weight 0 close nothing, as they count in no clock.
//!
//! The core closes (`windows/closing.rs`); this module reads the call's
//! rules, the flag column, and per chunk caps the plain loop's blocks
//! before each row a close may fall at, so a block never runs across one.

use super::*;
use crate::bank::GroupKey;
use crate::idle_list::Idle;

/// The words `with_windows` takes in `group_close`.
const RULES: [&str; 2] = ["idle", "flag"];

/// The call's rules checked against the input: the span the core reads
/// under `"idle"`, if it is named.
///
/// # Errors
///
/// A rule this call cannot keep, or one set without what it reads.
pub(super) fn check(
    config: &WindowsConfig,
    input: &Schema,
    cross: bool,
) -> Result<Option<Idle>, Refused> {
    let no = |msg: String| -> Result<Option<Idle>, Refused> { Err(format!("{WHO}: {msg}").into()) };
    let gc = config.group_close.as_ref();
    let has = |w: &str| gc.is_some_and(|g| g.has(w));
    if config.group_close_on.is_some() && !has("flag") {
        return no(
            "group_close_on is the column whose true rows close their group under \
             group_close=[\"flag\"], but group_close does not name \"flag\". Add \"flag\" to \
             group_close, or leave group_close_on out."
                .into(),
        );
    }
    if config.group_idle.is_some() && !has("idle") {
        return no(
            "group_idle is the span after which group_close=[\"idle\"] closes a group, but \
             group_close does not name \"idle\". Add \"idle\" to group_close, or leave \
             group_idle out."
                .into(),
        );
    }
    let Some(gc) = gc else { return Ok(None) };
    let words = gc.words();
    if words.is_empty() {
        return no(
            "group_close is an empty list, which names no rule to close a group by. Name \
             \"idle\", \"flag\" or both, or leave group_close out."
                .into(),
        );
    }
    for (i, w) in words.iter().enumerate() {
        if !RULES.contains(&w.as_str()) {
            let why = match w.as_str() {
                "monotone" | "session" => format!(
                    " A spec's group_close takes {w:?}; with_windows takes \"idle\" and \
                     \"flag\", since a window already ends at a session change and a key that \
                     comes back starts a fresh group only by a rule that says when."
                ),
                _ => String::new(),
            };
            return no(format!(
                "group_close names {w:?}, which is not a rule with_windows closes a group by: \
                 it takes \"idle\" and \"flag\".{why} Name \"idle\", \"flag\" or both."
            ));
        }
        if words[..i].contains(w) {
            return no(format!(
                "group_close names {w:?} twice. Name each rule once."
            ));
        }
    }
    if config.group.is_none() {
        return no(
            "group_close needs a group column, but group is not set, so every row belongs to \
             one group. Set group, or leave out group_close."
                .into(),
        );
    }
    if cross {
        return no(
            "group_close cannot be set beside a cross-group operator (cross_mean, cross_std, \
             cross_rank, cross_quantile, cross_min, cross_max, cross_ref): each reads every \
             group's rows at a stamp, and a group closed inside one would leave the stamp's \
             rows. Leave out group_close, or compute the cross-group operators in a call of \
             their own."
                .into(),
        );
    }
    if config.on_step_back.as_deref() == Some("skip") {
        return no(
            "group_close and on_step_back=\"skip\" cannot both be set: a group's skipped rows \
             are counted in its state, which a close drops. Leave out on_step_back, or \
             group_close."
                .into(),
        );
    }
    if has("flag") {
        match config.group_close_on.as_deref() {
            None => {
                return no(
                    "group_close=[\"flag\"] closes a group after a row its group_close_on column \
                     holds true at, but group_close_on is not set. Set group_close_on to a \
                     Boolean column, or leave \"flag\" out."
                        .into(),
                );
            }
            Some(c) => match input.get(c) {
                None => {
                    return no(format!(
                        "the group_close_on column {c:?} is not in the input, whose columns are \
                         {:?}. Name a column the input has, or add {c:?} to it.",
                        input.iter_names().map(|n| n.as_str()).collect::<Vec<_>>()
                    ));
                }
                Some(DataType::Boolean | DataType::Null) => {}
                Some(dtype) => {
                    return Err(Refused::wrong_type(format!(
                        "{WHO}: the group_close_on column {c:?} must be Boolean, but it is {}. \
                         Cast it, such as with pl.col({c:?}).cast(pl.Boolean), or compare it, \
                         such as with pl.col({c:?}) == 1.",
                        crate::arrow::dtype_name(dtype)
                    )));
                }
            },
        }
    }
    if !has("idle") {
        return Ok(None);
    }
    let Some(span) = &config.group_idle else {
        return no(
            "group_close=[\"idle\"] closes a group once the clock is more than group_idle past \
             the group's last row, but group_idle is not set. Set group_idle to that span, in \
             clock units or as a duration such as \"30m\"."
                .into(),
        );
    };
    let v = span.value();
    if !(v > 0.0 && v.is_finite()) {
        return no(format!(
            "group_idle must be a positive, finite span, but it is {span}. Set it to the span \
             after which a group with no row is closed."
        ));
    }
    if config.clock.is_none() {
        return no(
            "group_close=[\"idle\"] reads the clock across the groups, but clock is not set, so \
             each group counts only its own rows. Set clock, or leave \"idle\" out."
                .into(),
        );
    }
    if config.restart_after_step_back.is_some() {
        return no(
            "group_close=[\"idle\"] and restart_after_step_back cannot both be set: \"idle\" \
             needs the rows in clock order across the groups, and refuses a row behind the \
             newest clock it has read, so no step back is left to start over at. Leave out \
             restart_after_step_back, or \"idle\"."
                .into(),
        );
    }
    Ok(Some(Idle::of(span)))
}

/// `group_close` as a refusal names it: its words, or "not set".
pub(super) fn words(config: &WindowsConfig) -> String {
    config
        .group_close
        .as_ref()
        .map_or_else(|| "not set".to_string(), |g| format!("{:?}", g.words()))
}

/// One chunk's closes ([module docs](self)).
pub(super) struct ChunkCloses {
    idle: bool,
    /// The rows of weight above 0 the flag column holds true at, in order,
    /// and the first not yet passed.
    flagged: Vec<usize>,
    next_flag: usize,
    /// No row before this one closes an idle group, as the core stood when
    /// it was found.
    trigger: usize,
    closed: Vec<(usize, GroupKey)>,
    /// The keys closed in the chunk, once each close.
    pub(super) keys: Vec<GroupKey>,
}

impl ChunkCloses {
    pub(super) fn new(idle: bool, flags: Option<Vec<bool>>, zero_weight: Option<&[bool]>) -> Self {
        let flagged = flags.map_or_else(Vec::new, |f| {
            f.iter()
                .enumerate()
                .filter(|&(i, &on)| on && !zero_weight.is_some_and(|z| z[i]))
                .map(|(i, _)| i)
                .collect()
        });
        Self {
            idle,
            flagged,
            next_flag: 0,
            trigger: 0,
            closed: Vec::new(),
            keys: Vec::new(),
        }
    }

    /// Before row `i`, of weight above 0: the groups idle at its clock
    /// close, and the rows of their keys after this make fresh groups.
    #[inline]
    pub(super) fn before_row(
        &mut self,
        core: &mut Windows,
        codes: &mut ChunkKeys,
        i: usize,
        clock: &[ClockValue],
        zero_weight: Option<&[bool]>,
    ) {
        if !self.idle || i < self.trigger {
            return;
        }
        core.close_idle(clock[i], &mut self.closed);
        for (slot, key) in self.closed.drain(..) {
            codes.closed(slot, key.clone());
            self.keys.push(key);
        }
        // The next row that can close one: past the span from the oldest
        // live group's last row, or from this row's where none is live. A
        // group's last row only moves later, so no row before it closes
        // one, whatever rows come between.
        let from = core.idle_head().map_or(clock[i], |(_, last)| last);
        let span = core.idle_head().map(|(s, _)| s);
        let mut k = i + 1;
        if let Some(span) = span {
            while k < clock.len()
                && (zero_weight.is_some_and(|z| z[k]) || !span.past(clock[k], from))
            {
                k += 1;
            }
        } else {
            // No live group before this row: this row's group is the
            // oldest, and its span is the core's.
            k = i + 1;
        }
        self.trigger = k;
    }

    /// After row `i` of group `gi`, taken by the core: a row its flag holds
    /// true at closes its group.
    #[inline]
    pub(super) fn after_row(
        &mut self,
        core: &mut Windows,
        codes: &mut ChunkKeys,
        i: usize,
        gi: usize,
    ) {
        if self.flagged.get(self.next_flag) != Some(&i) {
            return;
        }
        self.next_flag += 1;
        let key = core.close_group(gi);
        codes.closed(gi, key.clone());
        self.keys.push(key);
    }

    /// The end of the plain loop's block from row `i`: before the next row
    /// a close may fall at, before or after it.
    #[inline]
    pub(super) fn plain_end(&mut self, i: usize, end: usize) -> usize {
        while self.flagged.get(self.next_flag).is_some_and(|&f| f < i) {
            self.next_flag += 1;
        }
        let flag = self.flagged.get(self.next_flag).copied().unwrap_or(end);
        let idle = if self.idle { self.trigger } else { end };
        end.min(flag).min(idle)
    }
}

impl WindowsRun {
    /// The `group_close_on` column's rows, null as false; `None` where the
    /// call names no flag or no row of `df` holds true.
    pub(super) fn close_flags(&self, df: &DataFrame) -> PolarsResult<Option<Vec<bool>>> {
        let Some(c) = &self.k.config.group_close_on else {
            return Ok(None);
        };
        let col = df.column(c.as_str())?.cast(&DataType::Boolean)?;
        let ca = col.bool()?;
        if !ca.any() {
            return Ok(None);
        }
        Ok(Some(ca.iter().map(|v| v.unwrap_or(false)).collect()))
    }

    /// The row operators' state as a file holds it: under `group_close`, in
    /// the order of the keys, since a close moves the last key's state into
    /// the place it frees and so leaves an order that depends on the
    /// chunking; otherwise as the run holds it.
    pub(super) fn saved_increments(&self) -> Cow<'_, [IncrState]> {
        if self.k.config.group_close.is_none() {
            return Cow::Borrowed(&self.incr_state);
        }
        let mut sorted = self.incr_state.clone();
        sorted.sort_by(|a, b| a.key.cmp(&b.key));
        Cow::Owned(sorted)
    }

    /// After a chunk: the closed groups' bytes leave the total, and the row
    /// operators' state of each key whose group is not live again leaves
    /// with them.
    pub(super) fn settle_closes(&mut self, closes: ChunkCloses) {
        let mut bytes = 0u64;
        for key in &closes.keys {
            let len = key.0.as_ref().map_or(0, String::len);
            bytes = bytes.saturating_add(self.group_bytes(len));
        }
        if bytes > 0 {
            self.total.release(bytes);
        }
        for key in closes.keys {
            if self.core.find(&key).is_some() {
                continue;
            }
            let at = match &key.0 {
                Some(k) => self.incr_index.remove(k.as_str()),
                None => self.incr_null.take(),
            };
            let Some(at) = at else { continue };
            self.incr_state.swap_remove(at);
            if let Some(moved) = self.incr_state.get(at) {
                match &moved.key {
                    Some(k) => {
                        self.incr_index.insert(k.clone(), at);
                    }
                    None => self.incr_null = Some(at),
                }
            }
        }
    }
}
