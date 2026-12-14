//! Stream embargo, coefficient cadence, and formula-target resolution helpers
//! split out of [`super`] to keep `stream.rs` under the repository file-size
//! budget.

use rheon_core::{ClockAdvance, ClockValue, Stamp};
use serde::{Deserialize, Serialize};

use crate::span::Span;
use crate::spec::Spec;

/// A break's events while they wait in the `embargo` buffer: a session
/// change, the long-run blend it asks for, and a gap past `gap_cap`
/// (docs/PLAN.md task 153). A skipped row's wait with the next accepted row,
/// across a chunk boundary too.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct HeldBreak {
    pub session_changed: bool,
    pub blend: bool,
    pub capped: bool,
}

impl HeldBreak {
    #[inline]
    pub(super) fn is_none(&self) -> bool {
        *self == Self::default()
    }
}

/// A spec's `embargo` as the release compares the elapsed clock with it
/// (docs/PLAN.md task 176): its clock units, and its integer nanoseconds
/// where it is a duration, so two temporal places compare as integers at
/// any length ([`Stamp::cmp_span_ns`]), as a window operator's edge does.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Embargo {
    pub(super) units: f64,
    pub(super) ns: Option<i128>,
}

impl Embargo {
    pub(super) fn of(span: &Span) -> Self {
        Embargo {
            units: span.value(),
            ns: match span {
                Span::Duration(d) => Some(i128::from(d.nanos)),
                Span::Units(_) => None,
            },
        }
    }

    /// Whether a row that arrived at `then` on the elapsed clock has waited
    /// the embargo out at `now`: inclusive, so a row exactly one embargo
    /// back is learned, as the countdown's `<= 0` learned it. A place
    /// missing on either side, which no stream hands over, waits.
    #[inline]
    pub(super) fn passed(self, now: Option<Stamp>, then: Option<Stamp>) -> bool {
        match (now, then) {
            (Some(now), Some(then)) => {
                now.cmp_span_ns(then, self.units, self.ns) != std::cmp::Ordering::Less
            }
            _ => false,
        }
    }
}

/// What `coef_every` and `max_rows_between_coefs` ask of the `coef` field
/// (docs/PLAN.md task 178).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum CoefPlan {
    /// Neither given: each group's last accepted row in each chunk
    /// (`last_accepted`).
    ChunkEnds,
    /// A cadence, as `solve_every` and `max_rows_between_solves` schedule a
    /// solve: a `coef` row once the clock has moved `clock` units since the
    /// last, `0` every row, or at the `rows`-th accepted row since,
    /// whichever comes first; `INFINITY` and `u64::MAX` for the one not
    /// given.
    Cadence { clock: f64, rows: u64 },
}

impl CoefPlan {
    pub(super) fn of(spec: &Spec) -> Self {
        match (&spec.coef_every, spec.max_rows_between_coefs) {
            (None, None) => CoefPlan::ChunkEnds,
            (every, rows) => CoefPlan::Cadence {
                clock: every.as_ref().map_or(f64::INFINITY, Span::value),
                rows: rows.map_or(u64::MAX, u64::from),
            },
        }
    }
}

/// Where a stream's `coef` cadence stands (docs/PLAN.md task 178): the
/// stamp its clock is measured from -- the last `coef` row's, or before the
/// first the group's start or the clock's last reset ([`coef_origin`]) --
/// and the accepted rows since. The clock is a [`Stamp`], the decayed
/// clock held exactly, as a window spaces its snapshots by it (task 175):
/// summed in doubles, two thousand steps of a millisecond come to less than
/// two seconds, and `coef_every = "2s"` would write a row late.
///
/// Moved only under a cadence, so a spec without one writes the state it
/// did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct CoefCadence {
    /// `None` before the group's first row.
    pub from: Option<Stamp>,
    /// Accepted rows since `from`, rows with a null target included; a row
    /// of weight 0 is in no clock and never steps it (hard rule 9).
    pub rows: u64,
}

impl CoefCadence {
    #[inline]
    pub(super) fn is_unset(&self) -> bool {
        *self == Self::default()
    }

    /// One row under a cadence of `clock` units or `rows` accepted rows
    /// ([`CoefPlan::Cadence`]), whether the stream accepts the row or not,
    /// `now` its clock value and `adv` what the clock made of it: whether it
    /// is a `coef` row. The group's first row, and a row the clock resets
    /// at, start the cadence over, as they start the models over; a skipped
    /// row is never one, and moves the clock only as the next accepted
    /// row's stamp shows.
    #[inline]
    pub(super) fn step(
        &mut self,
        clock: f64,
        rows: u64,
        now: Option<ClockValue>,
        adv: &ClockAdvance,
        accept: bool,
    ) -> bool {
        if adv.reset || self.from.is_none() {
            *self = CoefCadence {
                from: Some(coef_origin(now)),
                rows: 0,
            };
        }
        // `advance_stamped` stamps every accepted row.
        debug_assert!(!accept || adv.stamp.is_some(), "an accepted row unstamped");
        let (true, Some(stamp), Some(from)) = (accept, adv.stamp, self.from) else {
            return false;
        };
        self.rows = self.rows.saturating_add(1);
        let due = self.rows >= rows
            || clock == 0.0
            || (clock.is_finite() && stamp.cmp_span(from, clock) != std::cmp::Ordering::Less);
        if due {
            *self = CoefCadence {
                from: Some(stamp),
                rows: 0,
            };
        }
        due
    }
}

/// The stamp a stream's `coef` clock is measured from at the group's first
/// row, or at a row the clock resets at (task 178). On a clock column, the
/// stamp that row takes (`ClockState::advance_stamped`): 0 on a temporal
/// clock, and the row's own value with nothing removed on a number clock,
/// whether the row is accepted or skipped. Without one, the place before
/// the row's: the clock is then the row's number, the first row being 1,
/// so `coef_every = N` writes the `N`-th, `2N`-th, ... row, as the count of
/// rows it read before task 178 did.
fn coef_origin(now: Option<ClockValue>) -> Stamp {
    match now {
        Some(ClockValue::Ns(_)) => Stamp::Ns(0),
        Some(ClockValue::I64(v)) => Stamp::Int(i128::from(v), 0.0),
        Some(v) => Stamp::Raw(v.seconds(), 0.0),
        None => Stamp::Raw(-1.0, 0.0),
    }
}

/// What a spec's window core resolved in one chunk for one group
/// (docs/PLAN.md task 104): per resolved row, in row order, its number,
/// the number of the row that resolved it -- the row that closed, cut or
/// discarded its windows -- and each formula target's value, NaN where the
/// window gave none, row-major. Flat, so a chunk of rows costs no
/// allocation per row. Applied in row order, so a resolution reaches the
/// buffer at the row that made it and never earlier; see the review under
/// task 104.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Resolutions {
    pub seqs: Vec<u64>,
    pub ats: Vec<u64>,
    pub values: Vec<f64>,
    pub width: usize,
}

impl Resolutions {
    /// The resolution of row `seq`, if the chunk made one: the number of
    /// the row that made it, and the values.
    pub fn find(&self, seq: u64) -> Option<(u64, &[f64])> {
        let i = self.seqs.binary_search(&seq).ok()?;
        Some((
            self.ats[i],
            &self.values[i * self.width..(i + 1) * self.width],
        ))
    }

    /// Advancing-cursor lookup for strictly increasing `seq` queries: O(1)
    /// amortized instead of repeated binary search over `self.seqs`.
    #[inline]
    pub fn find_from(&self, seq: u64, cursor: &mut usize) -> Option<(u64, &[f64])> {
        while *cursor < self.seqs.len() && self.seqs[*cursor] < seq {
            *cursor += 1;
        }
        let i = *cursor;
        if i < self.seqs.len() && self.seqs[i] == seq {
            Some((
                self.ats[i],
                &self.values[i * self.width..(i + 1) * self.width],
            ))
        } else {
            None
        }
    }
}
