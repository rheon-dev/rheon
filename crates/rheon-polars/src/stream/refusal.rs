//! What a refused clock hands the bank for its error: a step back, or a step
//! past the largest double.

use rheon_core::{ClockValue, Disorder, Stamp};

/// A refused backwards clock, for the bank to turn into the error naming it.
#[derive(Debug, Clone, Copy)]
pub struct ClockRefusal {
    /// The raw delta, negative.
    pub raw: f64,
    /// The absolute row it happened at, in the chunk.
    pub row: usize,
    /// Under `"reset_state"`, the late-row minimum that refused it; `None`
    /// under `"error"`, which refuses every step back.
    pub disorder: Option<Disorder>,
    /// On a temporal clock, the step back in integer nanoseconds: `raw` is a
    /// double of seconds, which above about 104 days resolves more than a
    /// nanosecond, and the message names the step exactly (review
    /// 2026-09-28).
    pub back_ns: Option<i128>,
    /// On an integer clock, the step back in the column's own units,
    /// exactly (docs/PLAN.md task 200).
    pub back_int: Option<i128>,
}

impl ClockRefusal {
    pub(super) fn new(
        raw: f64,
        row: usize,
        disorder: Option<Disorder>,
        clock: Option<ClockValue>,
        prev: Option<ClockValue>,
    ) -> Self {
        use ClockValue::Ns;
        let back_ns = match (clock, prev) {
            (Some(Ns(c)), Some(Ns(p))) => Some(i128::from(p) - i128::from(c)),
            _ => None,
        };
        let back_int = match (clock, prev) {
            (Some(c), Some(p)) => c.int_step(p).map(|step| -step),
            _ => None,
        };
        Self {
            raw,
            row,
            disorder,
            back_ns,
            back_int,
        }
    }
}

/// The row's own clock as a [`Stamp`], with nothing removed: what an audit
/// keys its window by. The group's row index without a clock column.
pub(super) fn raw_stamp(clock: Option<ClockValue>) -> Option<Stamp> {
    Some(match clock? {
        ClockValue::F64(v) => Stamp::Raw(v, 0.0),
        ClockValue::Ns(ns) => Stamp::Ns(i128::from(ns)),
        ClockValue::I64(v) => Stamp::Int(i128::from(v), 0.0),
    })
}

/// A refused clock step on a number clock: two values whose difference is
/// past the largest double, for the bank to turn into the error naming it
/// (review 2026-10-06, PB7).
#[derive(Debug, Clone, Copy)]
pub struct StepRefusal {
    /// The absolute row it happened at, in the chunk.
    pub row: usize,
    /// The clock value of the row before it in the stream, and its own.
    pub prev: f64,
    pub now: f64,
    /// Whether the step itself is finite and it is the time the caps and
    /// session steps remove that would pass the largest double (review
    /// 2026-11-23, CLOCK-1).
    pub removed: bool,
}
