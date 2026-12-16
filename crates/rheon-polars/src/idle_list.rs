//! The live groups in the order of their last rows, for the idle close of
//! `with_windows` and `rp.stream.merge` (`group_close = ["idle"]`, PLAN 718;
//! the bank's own is `bank/closes.rs`, PLAN 707).
//!
//! A stream's rows of weight above 0 come in clock order across its groups,
//! and a group closes at the first such row, of any group, whose clock is
//! more than `group_idle` past the group's last such row. So the groups
//! close from the one whose last row is oldest: a list in the order of the
//! groups' last rows, each row moving its group to the back, is the index,
//! and a row reads only the front. O(1) a row and O(1) a close. Groups are
//! named by slot, `0..n`; the list is rebuilt from the groups' last clocks
//! at a load and never saved, and groups tied at a clock close at the same
//! row whichever of them is first.

use rheon_core::ClockValue;

use crate::span::Span;

/// `group_idle` as the walk reads it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Idle {
    nanos: Option<i128>,
    value: f64,
}

impl Idle {
    pub(crate) fn of(span: &Span) -> Self {
        Self {
            nanos: span.nanos(),
            value: span.value(),
        }
    }

    /// Whether `now` is more than the span past `last`: on a temporal clock
    /// with a duration, in integer nanoseconds exactly; otherwise as
    /// `gap_cap`'s cut is read ([`crate::windows::past_cap`]), exactly on an
    /// integer clock. The bank's rule, `bank/closes.rs`'s `idle_past`.
    #[inline]
    pub(crate) fn past(self, now: ClockValue, last: ClockValue) -> bool {
        match (now, last, self.nanos) {
            (ClockValue::Ns(c), ClockValue::Ns(p), Some(ns)) => i128::from(c) - i128::from(p) > ns,
            _ => crate::windows::past_cap(now, last, self.value),
        }
    }
}

const NONE: u32 = u32::MAX;

/// The list ([module docs](self)).
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct IdleList {
    prev: Vec<u32>,
    next: Vec<u32>,
    on: Vec<bool>,
    head: u32,
    tail: u32,
}

impl IdleList {
    pub(crate) fn new() -> Self {
        Self {
            head: NONE,
            tail: NONE,
            ..Self::default()
        }
    }

    /// The list of `slots`, oldest first.
    pub(crate) fn of(slots: impl IntoIterator<Item = usize>) -> Self {
        let mut l = Self::new();
        for s in slots {
            l.touch(s);
        }
        l
    }

    /// The slot whose last row is oldest.
    #[inline]
    pub(crate) fn head(&self) -> Option<usize> {
        (self.head != NONE).then_some(self.head as usize)
    }

    /// Slot `s` took a row: it moves to the back.
    #[inline]
    pub(crate) fn touch(&mut self, s: usize) {
        let s32 = u32::try_from(s).expect("fewer than 2^32 groups");
        if self.tail == s32 {
            return;
        }
        if s >= self.on.len() {
            self.prev.resize(s + 1, NONE);
            self.next.resize(s + 1, NONE);
            self.on.resize(s + 1, false);
        }
        self.remove(s);
        self.prev[s] = self.tail;
        self.next[s] = NONE;
        self.on[s] = true;
        match self.tail {
            NONE => self.head = s32,
            t => self.next[t as usize] = s32,
        }
        self.tail = s32;
    }

    /// Slot `s` leaves the list.
    #[inline]
    pub(crate) fn remove(&mut self, s: usize) {
        if !self.on.get(s).copied().unwrap_or(false) {
            return;
        }
        let (p, n) = (self.prev[s], self.next[s]);
        match p {
            NONE => self.head = n,
            p => self.next[p as usize] = n,
        }
        match n {
            NONE => self.tail = p,
            n => self.prev[n as usize] = p,
        }
        self.on[s] = false;
        self.prev[s] = NONE;
        self.next[s] = NONE;
    }

    /// The bytes the list holds: 9 a slot.
    pub(crate) fn bytes(&self) -> usize {
        self.on.capacity() + 4 * (self.prev.capacity() + self.next.capacity())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn order(l: &IdleList) -> Vec<usize> {
        let mut out = Vec::new();
        let mut at = l.head;
        while at != NONE {
            out.push(at as usize);
            at = l.next[at as usize];
        }
        out
    }

    #[test]
    fn the_list_keeps_the_order_of_last_rows() {
        let mut l = IdleList::of([3, 0, 2]);
        assert_eq!(order(&l), [3, 0, 2]);
        l.touch(3);
        assert_eq!(order(&l), [0, 2, 3]);
        l.touch(5);
        l.remove(2);
        assert_eq!(order(&l), [0, 3, 5]);
        l.remove(0);
        l.remove(0);
        assert_eq!(l.head(), Some(3));
        l.remove(5);
        l.remove(3);
        assert_eq!(l.head(), None);
        l.touch(1);
        assert_eq!(order(&l), [1]);
    }

    #[test]
    fn the_idle_rule_is_exact_in_nanoseconds() {
        let idle = Idle::of(&Span::Duration(
            crate::span::Duration::parse("1s").expect("a duration"),
        ));
        let (a, b) = (ClockValue::Ns(0), ClockValue::Ns(1_000_000_000));
        assert!(!idle.past(b, a));
        assert!(idle.past(ClockValue::Ns(1_000_000_001), a));
        let units = Idle::of(&Span::Units(2.0));
        assert!(!units.past(ClockValue::I64(5), ClockValue::I64(3)));
        assert!(units.past(ClockValue::I64(6), ClockValue::I64(3)));
    }
}
