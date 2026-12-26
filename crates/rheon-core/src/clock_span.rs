//! The two rules every span of the clock that holds rows keeps (docs/PLAN.md
//! task 538): when a span that began at one row has run its length, and how
//! the rows it holds are checked as they come.
//!
//! **A span's length** is read off the rows' exact stamps
//! ([`Stamp::cmp_span`]): integer nanoseconds on a temporal clock, one
//! subtraction of raw values on a number clock, the stream's row number on
//! the row clock (a skipped row moves it, a row of weight 0 does not). Each
//! row's stamp is read from one [`Place`]. A span that began at the row
//! stamped `first` has run at `now` once `now` is at least `span` clock
//! units past it. The row that reaches it is the span's last: a start or a
//! refit over the first `D` of the clock holds the rows from its first
//! through the first row at least `D` after it, so on the row clock, where
//! each row is one unit and a row of weight 0 is none, `D + 1` rows less
//! any skipped among them. `garch`'s `warm_span`, `expectile`'s and `glm`'s
//! `refit_span` read it here.
//!
//! **The rows such a span holds** are the data's to number, so the state's
//! bytes are checked as each row is taken (docs/PLAN.md task 537): the first
//! row to take the state past half of its cap raises a warning, once, and a
//! row that would take it past the cap is not taken, nor any after it; the
//! caller refuses the run ([`crate::OnlineModel::state_over_cap`]). Every
//! model with such a span keeps the same three fields for it -- the bytes
//! past the cap, whether the warning was raised and the warning not yet
//! taken -- and moves them here, so no model words the rule its own way.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use crate::Stamp;

/// Sliding clock-span occupancy bound for a data-sized state ring.
///
/// A ring that holds only rows within `span` clock units of the current stamp
/// can never hold more rows from a chunk than the largest number of chunk rows
/// falling inside one interval of width `span` (plus what the ring and any
/// embargo buffer already hold).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClockSpanBound {
    /// Window width in clock units (`f64`).
    pub span: f64,
    /// Exact integer nanosecond width when configured as a temporal duration.
    pub span_ns: Option<i128>,
    /// `true` when entries at exact age `== span` remain inside (`closed = "both"`),
    /// `false` when exact age `>= span` is evicted (`closed = "right"`).
    pub inclusive: bool,
    /// `true` when a capped gap (`gap_cap`) or session boundary empties the ring.
    pub clears_on_gap: bool,
}

/// What one bank, or one stream operator's run, may hold in all where the
/// caller sets no `max_total_bytes`: 1 GiB (the user, 2026-12-01). It is the
/// one figure of the bounded-state policy that no principle sets -- what a
/// process may spend on state is the machine owner's to say -- and every
/// other default is derived from it (review 584, X3, rule 2): a group's
/// [`DEFAULT_STATE_BYTES`] is a 4,096th of it, so the default total holds
/// four thousand groups each at its cap. It is also the most a group's cap
/// may be where the caller sets no total: no group may hold more than the
/// whole, and a caller who sets `max_total_bytes` (or `inf`) raises both
/// (the user, 2026-12-12; PLAN 700).
pub const DEFAULT_TOTAL_BYTES: u64 = 1 << 30;

/// A group's `max_state_bytes` where a spec sets none: 256 KiB, a 4,096th
/// of [`DEFAULT_TOTAL_BYTES`], every model's default cap on a state the
/// data sizes (docs/PLAN.md task 537).
pub const DEFAULT_STATE_BYTES: u64 = DEFAULT_TOTAL_BYTES / 4096;

/// A state whose size its settings fix (class S of the bounded-state
/// policy), held where no cap is written: to the larger of the group's
/// default cap and what `default_bytes` -- the kind's own default settings
/// at this spec's width -- hold, so a spec that changes no shape setting
/// always builds, and one that raises a shape setting past the default cap
/// names its bytes (review 584, X3, rule 3). A cap written is the cap.
pub fn settings_cap(given: Option<u64>, default_bytes: u64) -> u64 {
    given.unwrap_or_else(|| DEFAULT_STATE_BYTES.max(default_bytes))
}

/// `kind`'s `max_state_bytes`, as every model words it: above 0. Its most
/// is no model's to say: a group's cap is bounded by what the whole run may
/// hold, the bank's or the operator's `max_total_bytes`, which the caller
/// sets and checks against every group's cap ([`check_cap_within_total`]).
pub fn check_max_state_bytes(kind: &str, cap: Option<u64>) -> Result<(), String> {
    match cap {
        Some(0) => Err(format!(
            "{kind}: max_state_bytes must be above 0, but it is 0. Give the bytes a group's \
             state may hold, or leave it out for 256 KB."
        )),
        _ => Ok(()),
    }
}

/// The most a group's cap may be under a `max_total_bytes` of `total`:
/// the total itself, [`DEFAULT_TOTAL_BYTES`] where none is set, and no
/// bound under `inf`.
#[must_use]
pub fn group_cap_bound(total: Option<f64>) -> Option<u64> {
    match total {
        None => Some(DEFAULT_TOTAL_BYTES),
        Some(t) if t.is_finite() => Some(t as u64),
        Some(_) => None,
    }
}

/// `who`'s `what` (a group's cap, `cap` bytes) held to the run's
/// `max_total_bytes` (`total`, `None` for the default): one group may not
/// hold more than every group together, so a cap above the total is
/// refused in the total's words.
///
/// # Errors
///
/// The refusal, where `cap` is above the total.
pub fn check_cap_within_total(
    who: &str,
    what: &str,
    cap: u64,
    total: Option<f64>,
) -> Result<(), String> {
    let Some(most) = group_cap_bound(total) else {
        return Ok(());
    };
    if cap <= most {
        return Ok(());
    }
    let set = if total.is_some() {
        format!("of {most}")
    } else {
        format!("of {most} (1 GiB) where none is set")
    };
    Err(format!(
        "{who}: {what} is {cap} bytes a group, above max_total_bytes {set}: one group cannot \
         hold more than every group together. Raise max_total_bytes to at least {cap} (inf \
         for no bound), or lower {what}."
    ))
}

/// The words a raise of a group's cap to `need` bytes adds where `need` is
/// above the default total: the total must come up with it. Empty below.
#[must_use]
pub fn total_too(need: u64) -> String {
    if need > DEFAULT_TOTAL_BYTES {
        format!(
            ", with max_total_bytes at least {need} (1 GiB where none is set; inf for no bound)"
        )
    } else {
        String::new()
    }
}

/// Whether a span that began at the row stamped `first` has run its length
/// `span` (clock units) by the row stamped `now`: `now` at least `span` past
/// `first`, decided on the exact stamps (the module docs).
pub(crate) fn span_reached(now: Stamp, first: Stamp, span: f64) -> bool {
    now.cmp_span(first, span) != Ordering::Less
}

/// Whether a start of `span` clock units (a warm-up, a refit of the first
/// rows) has closed at the row stamped `now`, `rows` rows in it counting
/// this one: the row's stamp is the start's first where none is held yet,
/// and the start closes once it has run its length and holds `least` rows
/// (the module docs).
pub(crate) fn start_due(
    first: &mut Option<Stamp>,
    now: Stamp,
    span: f64,
    rows: usize,
    least: usize,
) -> bool {
    let first = *first.get_or_insert(now);
    rows >= least && span_reached(now, first, span)
}

/// A model's place on the clock for its spans: the one clock every window
/// over the clock, warm-up span and refit span is keyed by, so no model
/// words "where is this row" its own way (review 584, M22-4 and M22-5).
///
/// A row's place is, in this order:
///
/// 1. **the stamp the caller hands** for it ([`crate::OnlineModel::stamp_next`],
///    or `stamp_next_on_rows` without a clock column, where the stamp is the
///    stream's row number and a skipped row still moves it): the row's own
///    stamp, on every clock -- a number clock below zero, a temporal one in
///    integer nanoseconds, the row clock;
/// 2. else the **last stamp handed, moved on by the row's `d_clock`**, for a
///    read ahead of a row whose stamp is not known yet;
/// 3. else, on a place no stamp was ever handed, **the clock summed from the
///    steps**, which starts at 0: a caller that stamps nothing has only its
///    own clock, and it is compared with nothing else.
///
/// Rule 9: a row of weight 0 counts in no clock. The stream never steps such
/// a row (it scores it and carries its step into the next row's `d_clock`),
/// so it neither hands its stamp nor moves the row number. A caller that
/// steps one directly ages the state by its `d_clock` and keeps no row: the
/// place moves to it ([`Self::step`]) and nothing else is kept.
///
/// Kept only by a model with a span of the clock, so a model without one
/// writes nothing of it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Place {
    /// The clock summed from every step.
    #[serde(with = "crate::humanfloat::f64_or_tag")]
    own: f64,
    /// The place of the last row stepped, once a stamp was handed: its
    /// stamp, or the last one moved on by the steps since. `None` on a
    /// place no stamp was ever handed, which writes nothing of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last: Option<Stamp>,
    /// The next row's stamp, taken by [`Self::step`]. Never state.
    #[serde(skip)]
    next: Option<Stamp>,
}

impl Place {
    /// The next row's stamp.
    pub fn hand(&mut self, stamp: Stamp) {
        self.next = Some(stamp);
    }

    /// Drop any handed stamp without advancing the clock (used on atomic cap refusal).
    pub fn discard_next(&mut self) {
        self.next = None;
    }

    /// The stamp handed for the next row, if one is: where an accessor
    /// read between the hand and the step reads the window (hard rule 8:
    /// the weight a row reports is the weight of the rows its read sees).
    pub fn handed(&self) -> Option<Stamp> {
        self.next
    }

    /// The clock summed from every step.
    pub fn own(&self) -> f64 {
        self.own
    }

    /// The summed clock set outright, for a test of a damaged state.
    #[cfg(test)]
    pub fn set_own(&mut self, own: f64) {
        self.own = own;
    }

    /// The place of the last row stepped, once a stamp was handed: where a
    /// caller that stamps its rows resumes from a restored state.
    pub fn last(&self) -> Option<Stamp> {
        self.last
    }

    /// The last row's place moved by `f` onto another clock, `false` where
    /// `f` cannot (the place is then as it was).
    pub fn rebase(&mut self, f: impl Fn(Stamp) -> Option<Stamp>) -> bool {
        match self.last.map(&f) {
            Some(None) => false,
            Some(s) => {
                self.last = s;
                true
            }
            None => true,
        }
    }

    /// The place of a row `d_clock` after the last, read and not taken (the
    /// type's docs).
    pub fn peek(&self, d_clock: f64) -> Stamp {
        match (self.next, self.last) {
            (Some(s), _) => s,
            (None, Some(last)) => crate::since::back_by(last, -d_clock),
            (None, None) => Stamp::from(self.own + d_clock),
        }
    }

    /// Advance `last` to at least `stamp`: used when loading a pre-76 state
    /// whose `last` regressed backwards on an out-of-order late stamp.
    pub fn lift_last(&mut self, stamp: Stamp) {
        if self
            .last
            .is_some_and(|prev| prev.cmp_span(stamp, 0.0) == Ordering::Less)
        {
            self.last = Some(stamp);
        }
    }

    /// One row stepped `d_clock` after the last: its place, as
    /// [`Self::peek`] reads it. `last` stays monotone so an out-of-order late
    /// stamp (`label_clock`) never moves the frontier backwards.
    pub fn step(&mut self, d_clock: f64) -> Stamp {
        let at = self.peek(d_clock);
        self.own += d_clock;
        if self.next.take().is_some() || self.last.is_some() {
            self.last = Some(match self.last {
                Some(prev) if at.cmp_span(prev, 0.0) == Ordering::Less => prev,
                _ => at,
            });
        }
        at
    }
}

/// The run-time check of a state whose size the data decides (the module
/// docs), over a model's own fields.
pub(crate) struct HeldCap<'a> {
    /// The bytes a row would have taken the state to, past the cap: set
    /// once, and from then on no row is taken.
    pub over: &'a mut Option<u64>,
    /// The half-of-the-cap warning has been raised (once a group).
    pub warned: &'a mut bool,
    /// The warning raised and not yet taken by the caller.
    pub warning: &'a mut Option<u64>,
}

impl HeldCap<'_> {
    /// Whether a row that takes the state to `with` bytes may be taken under
    /// `cap`: not once a row has passed it, nor a row that would. A row
    /// refused here is recorded as the one past the cap.
    pub fn admit(&mut self, with: u64, cap: u64) -> bool {
        if self.over.is_some() {
            return false;
        }
        if with > cap {
            *self.over = Some(with);
            return false;
        }
        true
    }

    /// The state now holds `bytes`: past half of `cap` for the first time,
    /// the warning is raised.
    pub fn note(&mut self, bytes: u64, cap: u64) {
        if !*self.warned && 2 * bytes > cap {
            *self.warned = true;
            *self.warning = Some(bytes);
        }
    }
}

#[cfg(test)]
mod atomic_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// Both sides of the length: a span is run at exactly its length and
    /// past it, and not a nanosecond (or a row) short of it, on every form
    /// of stamp.
    #[test]
    fn a_span_has_run_at_its_length_and_not_before() {
        let s = 1_000_000_000_i128;
        assert!(span_reached(Stamp::Ns(5 * s), Stamp::Ns(2 * s), 3.0));
        assert!(span_reached(Stamp::Ns(5 * s + 1), Stamp::Ns(2 * s), 3.0));
        assert!(!span_reached(Stamp::Ns(5 * s - 1), Stamp::Ns(2 * s), 3.0));
        assert!(span_reached(Stamp::from(4.0), Stamp::from(1.0), 3.0));
        assert!(!span_reached(Stamp::from(3.0), Stamp::from(1.0), 3.0));
        // 0.1 + 0.2 is not 0.3 in doubles; the stamps' one subtraction is
        // what the edge reads, as the window operators do.
        assert!(span_reached(
            Stamp::from(0.4),
            Stamp::from(0.1),
            0.30000000000000004
        ));
        assert!(span_reached(Stamp::Int(7, 0.0), Stamp::Int(4, 0.0), 3.0));
        assert!(!span_reached(Stamp::Int(6, 0.0), Stamp::Int(4, 0.0), 3.0));
    }

    /// A start closes at its length with its least rows, and not before
    /// either; its first stamp is the first row's.
    #[test]
    fn a_start_closes_at_its_length_once_it_holds_its_rows() {
        let mut first = None;
        assert!(!start_due(&mut first, Stamp::from(1.0), 3.0, 1, 2));
        assert_eq!(first, Some(Stamp::from(1.0)));
        assert!(!start_due(&mut first, Stamp::from(3.9), 3.0, 2, 2));
        assert!(!start_due(&mut first, Stamp::from(4.0), 3.0, 1, 2));
        assert!(start_due(&mut first, Stamp::from(4.0), 3.0, 2, 2));
        assert_eq!(first, Some(Stamp::from(1.0)));
    }

    /// A place is the stamp handed; else the last one moved on by the
    /// step; else, where no stamp was ever handed, the summed clock.
    #[test]
    fn a_place_is_the_stamp_handed_or_the_last_moved_on_or_the_summed_clock() {
        let mut p = Place::default();
        assert_eq!(p.peek(2.0), Stamp::from(2.0));
        assert_eq!(p.step(2.0), Stamp::from(2.0));
        assert_eq!(p.handed(), None);
        p.hand(Stamp::Ns(7_000_000_000));
        assert_eq!(p.handed(), Some(Stamp::Ns(7_000_000_000)));
        assert_eq!(p.peek(1.0), Stamp::Ns(7_000_000_000));
        assert_eq!(p.step(1.0), Stamp::Ns(7_000_000_000));
        // A read ahead of an unstamped row: the last stamp moved on.
        assert_eq!(p.peek(0.5), Stamp::Ns(7_500_000_000));
        assert_eq!(p.step(0.5), Stamp::Ns(7_500_000_000));
        assert_eq!(p.peek(0.25), Stamp::Ns(7_750_000_000));
        assert_eq!(p.own(), 3.5);
        assert_eq!(p.last(), Some(Stamp::Ns(7_500_000_000)));
        // A number clock below zero is a place like any other.
        let mut q = Place::default();
        q.hand(Stamp::Raw(-7.25, 0.0));
        assert_eq!(q.step(0.0), Stamp::Raw(-7.25, 0.0));
        assert_eq!(
            q.peek(0.75),
            crate::since::back_by(Stamp::Raw(-7.25, 0.0), -0.75)
        );
    }

    /// A place never handed a stamp writes no `last`; one handed one does,
    /// and reads back by name.
    #[test]
    fn a_place_writes_its_last_stamp_only_once_it_has_one() {
        let mut p = Place::default();
        p.step(1.0);
        let unstamped = rmp_serde::to_vec_named(&p).unwrap();
        assert!(!unstamped.windows(4).any(|w| w == b"last"));
        p.hand(Stamp::Raw(3.0, 0.0));
        p.step(1.0);
        let stamped = rmp_serde::to_vec_named(&p).unwrap();
        let back: Place = rmp_serde::from_slice(&stamped).unwrap();
        assert_eq!(back, p);
        assert_eq!(
            back.peek(1.0),
            crate::since::back_by(Stamp::Raw(3.0, 0.0), -1.0)
        );
    }

    /// The cap: under it a row is taken, at it too, past it not, and after
    /// one row past it no row is; the warning comes once, past half.
    #[test]
    fn the_cap_warns_once_past_half_and_refuses_past_the_cap() {
        let (mut over, mut warned, mut warning) = (None, false, None);
        let mut cap = HeldCap {
            over: &mut over,
            warned: &mut warned,
            warning: &mut warning,
        };
        assert!(cap.admit(50, 100));
        cap.note(50, 100);
        assert_eq!(*cap.warning, None, "exactly half is not past it");
        assert!(cap.admit(51, 100));
        cap.note(51, 100);
        assert_eq!(cap.warning.take(), Some(51));
        cap.note(60, 100);
        assert_eq!(*cap.warning, None, "said once");
        assert!(cap.admit(100, 100), "the cap itself holds");
        assert!(!cap.admit(101, 100));
        assert_eq!(*cap.over, Some(101));
        assert!(!cap.admit(10, 100), "nothing after a row past the cap");
        assert_eq!(*cap.over, Some(101));
    }

    /// `max_state_bytes` is above 0, and no model bounds it above: the
    /// 64 MiB a group was once held to is the user's to pass (PLAN 700).
    #[test]
    fn max_state_bytes_is_held_to_its_range() {
        assert_eq!(check_max_state_bytes("glm", None), Ok(()));
        assert_eq!(check_max_state_bytes("glm", Some(1)), Ok(()));
        assert_eq!(check_max_state_bytes("glm", Some(64 << 20)), Ok(()));
        assert_eq!(check_max_state_bytes("sgd", Some((64 << 20) + 1)), Ok(()));
        assert_eq!(check_max_state_bytes("sgd", Some(u64::MAX)), Ok(()));
        let zero = check_max_state_bytes("glm", Some(0)).unwrap_err();
        assert!(
            zero.starts_with("glm: max_state_bytes must be above 0"),
            "{zero}"
        );
    }

    /// A group's cap is held to the total: at it and below it is taken,
    /// above it is refused in the total's words, and `inf` lifts it. Both
    /// sides of the default total and of a total set.
    #[test]
    fn a_groups_cap_is_held_to_the_total() {
        let g = DEFAULT_TOTAL_BYTES;
        assert_eq!(
            check_cap_within_total("bank", "max_state_bytes", g, None),
            Ok(())
        );
        let over = check_cap_within_total("bank", "max_state_bytes", g + 1, None).unwrap_err();
        assert!(
            over.contains("above max_total_bytes of 1073741824 (1 GiB) where none is set"),
            "{over}"
        );
        assert!(
            over.contains("Raise max_total_bytes to at least 1073741825"),
            "{over}"
        );
        assert_eq!(
            check_cap_within_total("bank", "max_state_bytes", 1000, Some(1000.0)),
            Ok(())
        );
        let set =
            check_cap_within_total("bank", "max_state_bytes", 1001, Some(1000.0)).unwrap_err();
        assert!(set.contains("above max_total_bytes of 1000:"), "{set}");
        assert_eq!(
            check_cap_within_total("bank", "max_state_bytes", u64::MAX, Some(f64::INFINITY)),
            Ok(())
        );
        assert_eq!(total_too(g), "");
        assert!(total_too(g + 1).contains("max_total_bytes at least 1073741825"));
    }

    #[test]
    fn place_discard_next_drops_handed_stamp() {
        let mut p = Place::default();
        p.hand(Stamp::from(42.0));
        assert_eq!(p.peek(1.0), Stamp::from(42.0));
        p.discard_next();
        assert_eq!(p.handed(), None);
        assert_eq!(p.peek(1.0), Stamp::from(1.0));
        assert_eq!(p.step(1.0), Stamp::from(1.0));
    }

    /// Under a `max_total_bytes` of `inf` a group's cap has no bound, and a
    /// finite total is the bound.
    #[test]
    fn an_infinite_total_bounds_no_group_cap() {
        assert_eq!(group_cap_bound(Some(f64::INFINITY)), None);
        assert_eq!(group_cap_bound(Some(f64::NAN)), None);
        assert_eq!(group_cap_bound(Some(1024.0)), Some(1024));
    }

    /// Without a cap written, a state the settings size is held to the
    /// larger of the group's default and the kind's own default settings.
    #[test]
    fn a_settings_cap_is_the_one_written_or_the_larger_default() {
        assert_eq!(settings_cap(Some(7), 1 << 30), 7);
        assert_eq!(settings_cap(None, 5), DEFAULT_STATE_BYTES);
        assert_eq!(settings_cap(None, 1 << 30), 1 << 30);
    }

    /// A place moves to another clock where the move can be made, and stays,
    /// saying so, where it cannot; a place with no stamp has nothing to move.
    #[test]
    fn a_place_is_rebased_only_where_the_move_can_be_made() {
        let mut p = Place::default();
        assert!(p.rebase(|_| None));
        p.hand(Stamp::Ns(5));
        p.step(1.0);
        assert_eq!(p.last(), Some(Stamp::Ns(5)));
        assert!(!p.rebase(|_| None));
        assert_eq!(p.last(), Some(Stamp::Ns(5)));
        assert!(p.rebase(|_| Some(Stamp::Ns(9))));
        assert_eq!(p.last(), Some(Stamp::Ns(9)));
    }

    /// Stepping an earlier handed stamp keeps `last` monotone across all stamp
    /// kinds while still returning the row's own stamp, and `lift_last` raises
    /// `last` only when the given stamp is strictly ahead.
    #[test]
    fn place_step_keeps_last_monotone_and_lift_last_only_advances() {
        for (hi, lo, mid, step_d, expected_peek) in [
            (
                Stamp::from(14.0),
                Stamp::from(6.0),
                Stamp::from(10.0),
                2.0,
                Stamp::from(16.0),
            ),
            (
                Stamp::Ns(14_000_000_000),
                Stamp::Ns(6_000_000_000),
                Stamp::Ns(10_000_000_000),
                2.0,
                Stamp::Ns(16_000_000_000),
            ),
            (
                Stamp::Int(14, 1.0),
                Stamp::Int(6, 1.0),
                Stamp::Int(10, 1.0),
                2.0,
                Stamp::Int(16, 1.0),
            ),
        ] {
            let mut p = Place::default();
            // Before any stamp is handed, `lift_last` is a no-op and `last` stays None.
            p.lift_last(hi);
            assert_eq!(p.last(), None);

            p.hand(mid);
            assert_eq!(p.step(1.0), mid);
            assert_eq!(p.last(), Some(mid));

            // Advancing stamp moves `last` forward.
            p.hand(hi);
            assert_eq!(p.step(1.0), hi);
            assert_eq!(p.last(), Some(hi));

            // Out-of-order late stamp returns `lo` for the row, but `last` stays at `hi`.
            p.hand(lo);
            assert_eq!(p.step(0.0), lo);
            assert_eq!(p.last(), Some(hi));
            // Subsequent unstamped read advances from `hi`, not from `lo`.
            assert_eq!(p.peek(step_d).cmp_span(expected_peek, 0.0), Ordering::Equal);
            let stepped = p.step(step_d);
            assert_eq!(stepped.cmp_span(expected_peek, 0.0), Ordering::Equal);
            assert_eq!(
                p.last().unwrap().cmp_span(expected_peek, 0.0),
                Ordering::Equal
            );

            // Equal stamp leaves `last` unchanged.
            p.hand(expected_peek);
            assert_eq!(p.step(0.0), expected_peek);
            assert_eq!(
                p.last().unwrap().cmp_span(expected_peek, 0.0),
                Ordering::Equal
            );

            // `lift_last` never lowers `last` and advances it only when ahead.
            p.lift_last(lo);
            assert_eq!(
                p.last().unwrap().cmp_span(expected_peek, 0.0),
                Ordering::Equal
            );
            let further = crate::since::back_by(expected_peek, -5.0);
            p.lift_last(further);
            assert_eq!(p.last(), Some(further));
        }
    }
}
