//! Carried cross-sections (`carry=True`): at each stamp, a statistic over
//! every group's latest row, not only the rows at that stamp.
//!
//! **Definition.** At a stamp `t`, the cross-section is each group's latest
//! row at or before `t` (`closed = "right"`) or before `t` (`"left"`); every
//! row of the stamp reads that one cross-section. A group whose latest row
//! has no value, or no weight above 0, contributes nothing: a later row
//! takes its group's place whatever it holds, so a value is never carried
//! past a row of its group that says the value is unknown. A value leaves
//! once its age `t - p` at the stamp read reaches `max_age`, or once it is
//! past `gap_cap` (its group's cut, where a row of that group at `t` would
//! start its windows over); a clock break on the stream (a gap past
//! `gap_cap`, a session change) and a reset drop every value.
//!
//! **State.** Per operator, each group's latest row as an entry `(seq,
//! group, stamp, value, weight)`, in arrival order, which is clock order:
//! the values that leave by age leave from the front. A group's new row
//! marks its old entry dead in place, and the dead are dropped from the
//! front and, when they outnumber the living, all at once. Beside the
//! entries, rebuilt from them and never saved: the exact sums of
//! [`super::exact`] for a mean or a deviation, or the order-statistic tree
//! of [`crate::windows::exact_order`] for a rank, a quantile, a minimum or a
//! maximum. Saved: the living entries alone, and the rows of the open stamp
//! not yet taken (under `"left"`, a stamp's rows join the carried values
//! only once the stamp closes, so its rows read the values before it).

use std::collections::VecDeque;

use rheon_core::{ClockValue, usable, usable_weight};
use serde::{Deserialize, Serialize};

use super::super::exact_order::OrdSide;
use super::super::gap::{Gap, elapsed, is_after, past_cap};
use super::exact::Sums;
use super::{CrossClosed, CrossDef, CrossStat, Interp};

/// No entry for a group.
const NONE: u64 = u64::MAX;

/// One group's latest row: its `seq`, group, stamp, value and weight. A
/// dead entry (its group has a later one) has weight 0.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(from = "EntryOut", into = "EntryOut")]
pub(super) struct Entry {
    pub(super) seq: u64,
    pub(super) group: usize,
    pub(super) stamp: ClockValue,
    pub(super) x: f64,
    pub(super) w: f64,
}

/// An entry as it is written: a tuple.
#[derive(Serialize, Deserialize)]
struct EntryOut(u64, usize, ClockValue, f64, f64);

impl From<EntryOut> for Entry {
    fn from(e: EntryOut) -> Self {
        Self {
            seq: e.0,
            group: e.1,
            stamp: e.2,
            x: e.3,
            w: e.4,
        }
    }
}

impl From<Entry> for EntryOut {
    fn from(e: Entry) -> Self {
        Self(e.seq, e.group, e.stamp, e.x, e.w)
    }
}

/// A row of the open stamp not yet taken: its `seq`, group, value and
/// weight (NaN and 0 where it has none).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(from = "PendingOut", into = "PendingOut")]
pub(super) struct Pending {
    pub seq: u64,
    pub group: usize,
    pub x: f64,
    pub w: f64,
}

#[derive(Serialize, Deserialize)]
struct PendingOut(u64, usize, f64, f64);

impl From<PendingOut> for Pending {
    fn from(p: PendingOut) -> Self {
        Self {
            seq: p.0,
            group: p.1,
            x: p.2,
            w: p.3,
        }
    }
}

impl From<Pending> for PendingOut {
    fn from(p: Pending) -> Self {
        Self(p.seq, p.group, p.x, p.w)
    }
}

/// The bytes one carried group costs an operator: its entry twice (a dead
/// one may stand beside each living one before they are dropped) and its
/// place in the group index; a value in the order tree beside it for an
/// ordering operator.
pub(super) const ENTRY_BYTES: u64 = 2 * std::mem::size_of::<Entry>() as u64 + 8;
/// A row of the open stamp kept to be taken or ranked.
pub(super) const PENDING_BYTES: u64 = std::mem::size_of::<Pending>() as u64;

/// What a carried cross-section is written as: its living entries, in
/// arrival order, and the open stamp's rows not yet taken.
#[derive(Serialize, Deserialize)]
struct CarryOut {
    entries: Vec<Entry>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pending: Vec<Pending>,
}

/// One operator's carried cross-section.
#[derive(Debug, Clone)]
pub(super) struct Carry {
    pub(super) entries: VecDeque<Entry>,
    pub(super) pending: Vec<Pending>,
    /// Each group's living entry's `seq`, [`NONE`] where it has none.
    index: Vec<u64>,
    live: usize,
    sums: Option<Sums>,
    tree: Option<OrdSide>,
    /// Whether `index`, `live`, `sums` and `tree` are built from the
    /// entries: false after a load until the first row.
    built: bool,
    /// Under `"left"`, the open stamp's value, read once as the stamp opens.
    left: Option<f64>,
}

impl Serialize for Carry {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        CarryOut {
            entries: self.living().copied().collect(),
            pending: self.pending.clone(),
        }
        .serialize(s)
    }
}

impl<'de> Deserialize<'de> for Carry {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let f = CarryOut::deserialize(d)?;
        Ok(Self {
            entries: f.entries.into(),
            pending: f.pending,
            index: Vec::new(),
            live: 0,
            sums: None,
            tree: None,
            built: false,
            left: None,
        })
    }
}

impl PartialEq for Carry {
    fn eq(&self, o: &Self) -> bool {
        self.living().eq(o.living()) && self.pending == o.pending
    }
}

/// Whether a value stamped `p` has left the cross-section read at `now`.
pub(super) fn expired(def: &CrossDef, gap_cap: f64, now: ClockValue, p: ClockValue) -> bool {
    if gap_cap.is_finite() && past_cap(now, p, gap_cap) {
        return true;
    }
    match def.max_age {
        None => false,
        Some(age) => {
            let g = match (now, p) {
                (ClockValue::Ns(a), ClockValue::Ns(b)) => Gap::Ns(a.saturating_sub(b)),
                (ClockValue::I64(a), ClockValue::I64(b)) => Gap::Int(i128::from(a) - i128::from(b)),
                _ => Gap::Secs(elapsed(now, p)),
            };
            g.cmp_span(age, def.max_age_ns.map(i128::from)) != std::cmp::Ordering::Less
        }
    }
}

impl Carry {
    pub(super) fn new(def: &CrossDef) -> Self {
        let mut c = Self {
            entries: VecDeque::new(),
            pending: Vec::new(),
            index: Vec::new(),
            live: 0,
            sums: None,
            tree: None,
            built: false,
            left: None,
        };
        c.ensure(def);
        c
    }

    fn living(&self) -> impl Iterator<Item = &Entry> {
        self.entries.iter().filter(|e| e.w > 0.0)
    }

    /// The groups carried.
    pub(super) fn live(&self) -> usize {
        if self.built {
            self.live
        } else {
            self.living().count()
        }
    }

    /// The fixed bytes beside the entries: the exact sums.
    pub(super) fn fixed_bytes(def: &CrossDef) -> u64 {
        match def.stat {
            CrossStat::Mean | CrossStat::Std => {
                Sums::bytes(def.weight.is_some(), def.stat == CrossStat::Std)
            }
            _ => 0,
        }
    }

    /// Build the index, the count and the sums or the tree from the
    /// entries, once after a load.
    pub(super) fn ensure(&mut self, def: &CrossDef) {
        if self.built {
            return;
        }
        let mut sums = matches!(def.stat, CrossStat::Mean | CrossStat::Std)
            .then(|| Sums::new(def.weight.is_some(), def.stat == CrossStat::Std));
        let mut tree =
            (!matches!(def.stat, CrossStat::Mean | CrossStat::Std)).then(OrdSide::default);
        self.entries.retain(|e| e.w > 0.0);
        self.index.clear();
        for e in &self.entries {
            if self.index.len() <= e.group {
                self.index.resize(e.group + 1, NONE);
            }
            self.index[e.group] = e.seq;
            if let Some(s) = &mut sums {
                s.put(e.x, e.w, false);
            }
            if let Some(t) = &mut tree {
                t.insert(e.x);
            }
        }
        self.live = self.entries.len();
        self.sums = sums;
        self.tree = tree;
        self.built = true;
    }

    fn take(&mut self, e: Entry) {
        if let Some(s) = &mut self.sums {
            s.put(e.x, e.w, true);
        }
        if let Some(t) = &mut self.tree {
            t.remove(e.x);
        }
        self.index[e.group] = NONE;
        self.live -= 1;
    }

    /// Drop the group's living entry, if it has one.
    fn drop_group(&mut self, group: usize) {
        let Some(&seq) = self.index.get(group) else {
            return;
        };
        if seq == NONE {
            return;
        }
        let at = self
            .entries
            .binary_search_by_key(&seq, |e| e.seq)
            .expect("an indexed entry is held");
        let e = self.entries[at];
        self.take(e);
        self.entries[at].w = 0.0;
        // The dead outnumber the living: drop them all at once.
        if self.entries.len() > 2 * self.live + 32 {
            self.entries.retain(|e| e.w > 0.0);
        }
    }

    /// The group's row `seq` at `stamp`: it takes its group's place, and is
    /// carried where it has a value and a weight above 0.
    pub(super) fn put(&mut self, seq: u64, group: usize, stamp: ClockValue, x: f64, w: f64) {
        debug_assert!(self.built);
        self.drop_group(group);
        if !(usable(x) && usable_weight(w) && w > 0.0) {
            return;
        }
        debug_assert!(self.entries.back().is_none_or(|b| b.seq < seq));
        self.entries.push_back(Entry {
            seq,
            group,
            stamp,
            x,
            w,
        });
        if self.index.len() <= group {
            self.index.resize(group + 1, NONE);
        }
        self.index[group] = seq;
        if let Some(s) = &mut self.sums {
            s.put(x, w, false);
        }
        if let Some(t) = &mut self.tree {
            t.insert(x);
        }
        self.live += 1;
    }

    /// Take the open stamp's rows, `stamp`, in arrival order.
    pub(super) fn take_pending(&mut self, stamp: Option<ClockValue>) {
        let rows = std::mem::take(&mut self.pending);
        if let Some(t) = stamp {
            for p in rows {
                self.put(p.seq, p.group, t, p.x, p.w);
            }
        }
    }

    /// Drop every value that has left the cross-section read at `now`.
    pub(super) fn expire(&mut self, def: &CrossDef, gap_cap: f64, now: ClockValue) {
        debug_assert!(self.built);
        while let Some(&front) = self.entries.front() {
            if front.w > 0.0 {
                if !expired(def, gap_cap, now, front.stamp) {
                    break;
                }
                self.take(front);
            }
            self.entries.pop_front();
        }
    }

    /// Whether `expire` at `now` would drop a value.
    fn would_expire(&self, def: &CrossDef, gap_cap: f64, now: ClockValue) -> bool {
        self.living()
            .next()
            .is_some_and(|e| expired(def, gap_cap, now, e.stamp))
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.pending.clear();
        self.index.fill(NONE);
        self.live = 0;
        if let Some(s) = &mut self.sums {
            s.clear();
        }
        if let Some(t) = &mut self.tree {
            t.clear();
        }
        self.left = None;
    }

    /// Whether the row `seq` of `group` is its group's carried value.
    pub(super) fn holds(&self, group: usize, seq: u64) -> bool {
        self.index.get(group) == Some(&seq)
    }

    /// The statistic of the values carried, and for a rank the rank of `x`
    /// among them (as one of them where `member`): null below two values.
    pub(super) fn read(&self, def: &CrossDef, x: f64, member: bool) -> f64 {
        debug_assert!(self.built);
        if self.live < 2 {
            return f64::NAN;
        }
        match def.stat {
            CrossStat::Mean => self.sums.as_ref().expect("a mean's sums").mean(),
            CrossStat::Std => self
                .sums
                .as_ref()
                .expect("a deviation's sums")
                .std(def.bias),
            CrossStat::Rank => self.tree.as_ref().expect("a rank's tree").rank_among(
                x,
                def.rank,
                def.descending,
                member,
            ),
            CrossStat::Quantile => self.tree.as_ref().expect("a quantile's tree").quantile(
                def.quantile,
                def.interpolation,
                None,
            ),
            CrossStat::Min => {
                self.tree
                    .as_ref()
                    .expect("a minimum's tree")
                    .quantile(0.0, Interp::Lower, None)
            }
            CrossStat::Max => {
                self.tree
                    .as_ref()
                    .expect("a maximum's tree")
                    .quantile(1.0, Interp::Higher, None)
            }
            CrossStat::Ref => unreachable!("a reference read carries nothing"),
        }
    }

    /// Under `"left"`, the rank of the row `x` of `group` in the cross-section
    /// it would make: the values carried, its group's own in its place (a
    /// later row takes its group's place, as everywhere in a carried
    /// cross-section), so ranks run 1 to the groups. Counting the group's
    /// earlier value beside the row ranked a row whose group held 1 among
    /// groups holding 2 and 3 at 1.5 where its value did not move and at 2
    /// where it rose a little, a time-series term in a cross-sectional
    /// rank. Null where no other group is carried.
    pub(super) fn rank_in_place(&mut self, def: &CrossDef, x: f64, group: usize) -> f64 {
        debug_assert!(self.built);
        let own = self.own_value(group);
        let others = self.live - usize::from(own.is_some());
        if others < 1 {
            return f64::NAN;
        }
        let tree = self.tree.as_mut().expect("a rank's tree");
        if let Some(v) = own {
            tree.remove(v);
        }
        let r = tree.rank_among(x, def.rank, def.descending, false);
        if let Some(v) = own {
            tree.insert(v);
        }
        r
    }

    /// The value `group` carries, if it carries one.
    fn own_value(&self, group: usize) -> Option<f64> {
        match self.index.get(group) {
            Some(&seq) if seq != NONE => {
                let at = self
                    .entries
                    .binary_search_by_key(&seq, |e| e.seq)
                    .expect("an indexed entry is held");
                Some(self.entries[at].x)
            }
            _ => None,
        }
    }

    /// [`Self::rank_in_place`] without changing what is held, for a row
    /// that takes no part (`group` `None` for a group never met).
    fn rank_in_place_read(&self, def: &CrossDef, x: f64, group: Option<usize>) -> f64 {
        debug_assert!(self.built);
        let own = group.and_then(|g| self.own_value(g));
        if self.live - usize::from(own.is_some()) < 1 {
            return f64::NAN;
        }
        let tree = self.tree.as_ref().expect("a rank's tree");
        match own {
            None => tree.rank_among(x, def.rank, def.descending, false),
            Some(v) => {
                let mut t = tree.clone();
                t.remove(v);
                t.rank_among(x, def.rank, def.descending, false)
            }
        }
    }

    /// Under `"left"`, the open stamp's value (a rank's is the row's own).
    pub(super) fn left_value(&mut self, def: &CrossDef) -> f64 {
        match self.left {
            Some(v) => v,
            None => {
                let v = self.read(def, f64::NAN, false);
                self.left = Some(v);
                v
            }
        }
    }

    /// The stamp opened: the cached `"left"` value is the old stamp's.
    pub(super) fn forget_left(&mut self) {
        self.left = None;
    }

    /// What a row that takes no part reads at `now` (a zero-weight row
    /// under `like=spec`): the values carried with the open stamp's rows so
    /// far, where `with_pending`, each dropped that has left by `now`,
    /// without changing what is held. A rank under `"left"` reads the row in
    /// its `group`'s place, as a row of weight above 0 does
    /// ([`Self::rank_in_place`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn peek(
        &self,
        def: &CrossDef,
        gap_cap: f64,
        now: ClockValue,
        open: Option<ClockValue>,
        with_pending: bool,
        x: f64,
        group: Option<usize>,
    ) -> f64 {
        let in_place = def.closed == CrossClosed::Left && def.stat == CrossStat::Rank;
        let pending = with_pending && !self.pending.is_empty();
        if self.built && !pending && !self.would_expire(def, gap_cap, now) {
            return if in_place {
                self.rank_in_place_read(def, x, group)
            } else {
                self.read(def, x, false)
            };
        }
        let mut c = self.clone();
        c.ensure(def);
        if pending {
            c.take_pending(open);
        }
        c.expire(def, gap_cap, now);
        if in_place {
            c.rank_in_place_read(def, x, group)
        } else {
            c.read(def, x, false)
        }
    }

    /// That the state is a carried cross-section of this operator: living
    /// entries in arrival order, one a group, each a usable value of weight
    /// above 0 (1 without a weight), stamped in clock order and none that
    /// has left the open stamp's cross-section; and the open stamp's rows,
    /// in order, inside it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn check(
        &self,
        def: &CrossDef,
        gap_cap: f64,
        open: Option<(Option<ClockValue>, u64)>,
        next_seq: u64,
        n_groups: usize,
        seen: u64,
        tail: &[u64],
    ) -> Result<(), String> {
        let bad = |what: &str| Err(format!("its carried cross-section {what}"));
        let mut groups = vec![false; n_groups];
        let mut last: Option<&Entry> = None;
        let (open_stamp, first) = match open {
            Some((s, f)) => (s, f),
            None => (None, next_seq),
        };
        for e in self.living() {
            if e.group >= n_groups || std::mem::replace(&mut groups[e.group], true) {
                return bad("holds a group twice or one the state does not have");
            }
            if !usable(e.x) || !usable_weight(e.w) || (def.weight.is_none() && e.w != 1.0) {
                return bad("holds a value or a weight it could not have taken");
            }
            let limit = match def.closed {
                CrossClosed::Left => first,
                CrossClosed::Right => next_seq,
            };
            if e.seq >= limit || last.is_some_and(|l| l.seq >= e.seq) {
                return bad("holds rows out of their order");
            }
            if last.is_some_and(|l| is_after(l.stamp, e.stamp)) {
                return bad("holds rows out of clock order");
            }
            if let Some(t) = open_stamp {
                let late = match def.closed {
                    CrossClosed::Left => !is_after(t, e.stamp),
                    CrossClosed::Right => is_after(e.stamp, t),
                };
                if late || expired(def, gap_cap, t, e.stamp) {
                    return bad("holds a value the open stamp does not read");
                }
            }
            last = Some(e);
        }
        if open.is_none() && !self.pending.is_empty() {
            return bad("keeps rows of a stamp that is not open");
        }
        let kept = def.closed == CrossClosed::Left || def.stat == CrossStat::Rank;
        if !kept && !self.pending.is_empty() {
            return bad("keeps rows it does not read");
        }
        let lead = self.pending.len().saturating_sub(tail.len());
        let in_order = self.pending.windows(2).all(|p| p[0].seq < p[1].seq)
            && self.pending[lead..]
                .iter()
                .map(|p| p.seq)
                .eq(tail.iter().copied())
            && self.pending[..lead]
                .iter()
                .all(|p| p.seq >= first && p.seq < seen)
            && self.pending.iter().all(|p| {
                p.group < n_groups
                    && (p.x.is_nan() || usable(p.x))
                    && (p.w == 0.0 || (usable_weight(p.w) && p.w > 0.0))
            });
        if kept && open.is_some() && (!in_order || self.pending.len() < tail.len()) {
            return bad("keeps rows that are not the open stamp's rows in order");
        }
        if def.closed == CrossClosed::Right && kept && lead > 0 {
            return bad("keeps rows that are not the open stamp's rows in order");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{CROSS_STATE_BYTES, RankMethod};
    use super::*;

    fn def(stat: CrossStat, max_age: Option<f64>) -> CrossDef {
        CrossDef {
            stat,
            closed: CrossClosed::Right,
            input: 0,
            weight: None,
            bias: false,
            cap: CROSS_STATE_BYTES,
            rank: RankMethod::Average,
            descending: false,
            quantile: 0.5,
            interpolation: Interp::Nearest,
            neighbors: None,
            pick: None,
            carry: true,
            max_age,
            max_age_ns: None,
        }
    }

    fn t(v: f64) -> ClockValue {
        ClockValue::F64(v)
    }

    /// A group's new row takes its place, a missing value empties it, and
    /// values leave at `max_age` (an age equal to it has left) and past
    /// `gap_cap` (an age equal to it has not).
    #[test]
    fn a_group_keeps_its_latest_row_until_it_ages_out() {
        let d = def(CrossStat::Mean, Some(5.0));
        let mut c = Carry::new(&d);
        c.put(0, 0, t(0.0), 1.0, 1.0);
        c.put(1, 1, t(1.0), 3.0, 1.0);
        c.put(2, 2, t(2.0), 8.0, 1.0);
        assert_eq!(c.read(&d, f64::NAN, false), 4.0);
        // Group 2's next row has no value: it contributes nothing.
        c.put(3, 2, t(3.0), f64::NAN, 1.0);
        assert_eq!(c.read(&d, f64::NAN, false), 2.0);
        // Group 0 again, a new value.
        c.put(4, 0, t(4.0), 5.0, 1.0);
        assert_eq!(c.read(&d, f64::NAN, false), 4.0);
        // At 6, group 1's value (stamped 1) is 5 old: it has left.
        c.expire(&d, 100.0, t(6.0));
        assert_eq!(c.live(), 1);
        assert!(c.read(&d, f64::NAN, false).is_nan());
        // Past gap_cap: at 4 + 3 = 7 with a cap of 3 the value stays, past
        // it the value leaves.
        let d2 = def(CrossStat::Mean, None);
        let mut c = Carry::new(&d2);
        c.put(0, 0, t(4.0), 5.0, 1.0);
        c.expire(&d2, 3.0, t(7.0));
        assert_eq!(c.live(), 1);
        c.expire(&d2, 3.0, t(7.5));
        assert_eq!(c.live(), 0);
    }

    /// Dead entries are dropped once they outnumber the living, and the
    /// state round-trips as its living entries, rebuilt to the same reads.
    #[test]
    fn dead_entries_do_not_pile_up_and_the_state_rebuilds() {
        let d = CrossDef {
            weight: Some(1),
            ..def(CrossStat::Std, None)
        };
        let mut c = Carry::new(&d);
        let mut seq = 0;
        for round in 0..200 {
            for g in 0..5 {
                let x = f64::from(round * 7 + g * 3 % 11) * 0.1;
                c.put(seq, g as usize, t(f64::from(round)), x, 0.5 + f64::from(g));
                seq += 1;
            }
        }
        assert_eq!(c.live(), 5);
        assert!(c.entries.len() <= 2 * 5 + 32 + 1, "{}", c.entries.len());
        let bytes = rmp_serde::to_vec_named(&c).unwrap();
        let mut back: Carry = rmp_serde::from_slice(&bytes).unwrap();
        back.ensure(&d);
        assert_eq!(back, c);
        assert_eq!(
            back.read(&d, f64::NAN, false).to_bits(),
            c.read(&d, f64::NAN, false).to_bits()
        );
        assert_eq!(rmp_serde::to_vec_named(&back).unwrap(), bytes);
    }

    /// The order statistics over the values carried: a rank as a member and
    /// as added, ascending and descending, with ties and signed zeros, and
    /// the extremes.
    #[test]
    fn the_order_statistics_read_the_carried_values() {
        let mut d = def(CrossStat::Rank, None);
        let mut c = Carry::new(&d);
        for (g, x) in [3.0, 1.0, 3.0, -0.0, 0.0, 7.0].iter().enumerate() {
            c.put(g as u64, g, t(0.0), *x, 1.0);
        }
        // Ascending: -0.0 and 0.0 tie at the bottom (places 1-2), 1 is 3,
        // the 3s share 4-5, 7 is 6.
        assert_eq!(c.read(&d, 3.0, true), 4.5);
        assert_eq!(c.read(&d, 0.0, true), 1.5);
        assert_eq!(c.read(&d, 3.0, false), 5.0);
        d.rank = RankMethod::Dense;
        assert_eq!(c.read(&d, 7.0, true), 4.0);
        d.descending = true;
        assert_eq!(c.read(&d, 7.0, true), 1.0);
        assert_eq!(c.read(&d, -0.0, true), 4.0);
        d.rank = RankMethod::Max;
        assert_eq!(c.read(&d, 1.0, true), 4.0);
        assert_eq!(c.read(&d, 2.0, false), 4.0);
        d.rank = RankMethod::Min;
        assert_eq!(c.read(&d, 3.0, true), 2.0);
        let dm = def(CrossStat::Min, None);
        let mut m = Carry::new(&dm);
        for (g, x) in [0.0, -0.0, 4.0].iter().enumerate() {
            m.put(g as u64, g, t(0.0), *x, 1.0);
        }
        assert!(m.read(&dm, f64::NAN, false).is_sign_negative());
        let dx = def(CrossStat::Max, None);
        let mut m = Carry::new(&dx);
        for (g, x) in [-0.0, 0.0, -4.0].iter().enumerate() {
            m.put(g as u64, g, t(0.0), *x, 1.0);
        }
        assert!(m.read(&dx, f64::NAN, false).is_sign_positive());
    }
}
