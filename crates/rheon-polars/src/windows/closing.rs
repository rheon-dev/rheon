//! A core whose groups close at rows (`with_windows` under `group_close`,
//! PLAN 718): the group a close names ends its open windows as a gap past
//! `gap_cap` ends them, is freed, and leaves the index, so its key's next
//! row makes a fresh group.
//!
//! **Slots.** A freed group's slot is kept, holding a fresh group, and the
//! next group made takes the lowest free slot. Closes and makes both happen
//! at rows, so which slot a group takes is a function of the rows alone, and
//! the saved state is the same at any chunking; the free slots are the ones
//! the index does not name, so a load finds them again. The slots number at
//! most the most groups live at once, never the keys the stream has seen.
//!
//! **Keys.** Each slot's key, beside the index, so a group closed with no
//! row of its own in the chunk leaves the index.
//!
//! **Idle.** Under `group_idle`, the live groups in the order of their last
//! rows (`idle_list.rs`): every row that moves a group to the back of the
//! silent list ([`Windows::link_back`]) moves it there too, and a group the
//! silent list lets go at a gap past `gap_cap` stays, since its key's next
//! row goes on from it. Neither is saved: a load rebuilds both from the
//! index and the groups' last clocks.

use std::collections::BTreeSet;

use rheon_core::ClockValue;

use super::{End, Windows};
use crate::bank::GroupKey;
use crate::idle_list::{Idle, IdleList};

/// What a closing core keeps beside its groups ([module docs](self)).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Closing {
    /// Per slot, its group's key; `None` for a free slot.
    keys: Vec<Option<GroupKey>>,
    free: BTreeSet<usize>,
    idle: Option<(Idle, IdleList)>,
}

impl Closing {
    /// Slot `s` took a row with a clock.
    #[inline]
    pub(super) fn touch(&mut self, s: usize) {
        if let Some((_, l)) = self.idle.as_mut() {
            l.touch(s);
        }
    }
}

impl Windows {
    /// Turn closing on, with `idle` for `group_idle`: each slot's key, the
    /// free slots, and the live groups in the order of their last rows, from
    /// the index.
    pub(crate) fn enable_closing(&mut self, idle: Option<Idle>) {
        let mut keys: Vec<Option<GroupKey>> = vec![None; self.groups.len()];
        for (k, &gi) in &self.index {
            keys[gi] = Some(GroupKey(Some(k.clone())));
        }
        if let Some(gi) = self.null_group {
            keys[gi] = Some(GroupKey(None));
        }
        let free = (0..keys.len()).filter(|&gi| keys[gi].is_none()).collect();
        let idle = idle.map(|span| {
            let mut live: Vec<(crate::bank::OrdClock, usize)> = keys
                .iter()
                .enumerate()
                .filter(|(_, k)| k.is_some())
                .filter_map(|(gi, _)| {
                    self.groups[gi]
                        .last_raw
                        .map(|t| (crate::bank::OrdClock(t), gi))
                })
                .collect();
            live.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
            (span, IdleList::of(live.into_iter().map(|(_, gi)| gi)))
        });
        self.closing = Some(Box::new(Closing { keys, free, idle }));
    }

    /// The slot a new group takes, and the key it records: the lowest free
    /// one under a close, else the next.
    pub(super) fn slot_for(&mut self, key: Option<&str>) -> usize {
        let Some(c) = self.closing.as_mut() else {
            return self.groups.len();
        };
        let gi = c.free.pop_first().unwrap_or(c.keys.len());
        if gi == c.keys.len() {
            c.keys.push(None);
        }
        c.keys[gi] = Some(GroupKey(key.map(str::to_owned)));
        gi
    }

    /// The group in slot `gi` closes: its open windows end as at a gap past
    /// `gap_cap` (a forward window is whole or partial by the group's own
    /// rows, whenever it ends), it is freed, and its key leaves the index.
    /// Returns the key.
    pub(crate) fn close_group(&mut self, gi: usize) -> GroupKey {
        self.scratch();
        self.end_group(gi, End::Cut);
        let fresh = self.fresh_group();
        drop(std::mem::replace(&mut self.groups[gi], fresh));
        let c = self.closing.as_mut().expect("a close is of a closing core");
        c.free.insert(gi);
        if let Some((_, l)) = c.idle.as_mut() {
            l.remove(gi);
        }
        let key = c.keys[gi].take().expect("a close names a live group");
        match &key.0 {
            Some(k) => {
                self.index.remove(k.as_str());
                if let Ok(v) = k.parse::<i64>()
                    && v.to_string() == *k
                {
                    self.int_groups.forget(v);
                }
            }
            None => self.null_group = None,
        }
        key
    }

    /// Every group idle at `now` closes, the oldest first, each with its
    /// slot and key into `closed`. Called before a row of weight above 0 at
    /// `now` that is no step back, before its group is found: a row past
    /// its own group's span makes the key a fresh group.
    pub(crate) fn close_idle(&mut self, now: ClockValue, closed: &mut Vec<(usize, GroupKey)>) {
        loop {
            let Some((span, l)) = self.closing.as_ref().and_then(|c| c.idle.as_ref()) else {
                return;
            };
            let Some(h) = l.head() else { return };
            let last = self.groups[h].last_raw.expect("a listed group has a clock");
            if !span.past(now, last) {
                return;
            }
            let key = self.close_group(h);
            closed.push((h, key));
        }
    }

    /// The clock of the live group whose last row is oldest, under
    /// `group_idle`: no row before one more than the span past it closes a
    /// group.
    pub(crate) fn idle_head(&self) -> Option<(Idle, ClockValue)> {
        let (span, l) = self.closing.as_ref()?.idle.as_ref()?;
        let h = l.head()?;
        Some((*span, self.groups[h].last_raw?))
    }

    /// The bytes closing keeps beside the groups: a key and 9 bytes of list
    /// a slot.
    pub(crate) fn closing_bytes(&self) -> usize {
        self.closing.as_ref().map_or(0, |c| {
            c.keys.capacity() * std::mem::size_of::<Option<GroupKey>>()
                + c.free.len() * 2 * std::mem::size_of::<usize>()
                + c.idle.as_ref().map_or(0, |(_, l)| l.bytes())
        })
    }

    /// The slots, live and free.
    pub(crate) fn slots(&self) -> usize {
        self.groups.len()
    }

    /// The group of `key`, if it is live.
    pub(crate) fn find(&self, key: &GroupKey) -> Option<usize> {
        match &key.0 {
            Some(k) => self.index.get(k.as_str()).copied(),
            None => self.null_group,
        }
    }
}
