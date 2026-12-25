//! Whether a chunk's clock can be refused at all, read from the column
//! alone: the two replays the bank runs before anything learns
//! ([`Stream::check_steps`], [`Stream::check_clock`]) are a pass over every
//! row each, and a stream in order needs neither.

use super::*;
use rheon_core::SessionGap;

/// The most a removed time may reach for [`Stream::check_steps`]'s bound to
/// be finite without its row-by-row sum: far enough inside the doubles that
/// no rounding of that sum reaches their end.
const FAR: f64 = 1e300;

impl Stream {
    /// Whether neither [`Self::check_steps`] nor [`Self::check_clock`] can
    /// refuse any of this stream's `n` rows at `base` of the chunk: the clock
    /// never steps back, from the one the stream last saw and then row to
    /// row, and the time it covers, with what the stream has removed already
    /// and a `session_gap` a row, stays far inside the doubles. A row count,
    /// which `clock = None` is, can do neither.
    ///
    /// A step back is what either policy refuses, and a number clock's step
    /// is refused only where it, or the removed time it adds to, leaves the
    /// doubles. Rows of weight 0, which count in no clock, are held to the
    /// order too, and a clock of another form than the stream's is judged by
    /// the checks: `false` says nothing, and the checks then decide.
    pub fn clock_runs_forward(
        &self,
        cfg: &rheon_core::ClockCfg,
        clock: Option<&ClockCol>,
        n: usize,
        base: usize,
    ) -> bool {
        let Some(clock) = clock else {
            return true;
        };
        let last = self.persisted.clock.last_clock();
        match (clock, last) {
            (ClockCol::F64(v), None | Some(ClockValue::F64(_))) => {
                let run = &v[base..base + n];
                let (Some(&first), Some(&to)) = (run.first(), run.last()) else {
                    return true;
                };
                let from = match last {
                    Some(ClockValue::F64(p)) => p,
                    _ => first,
                };
                if !non_decreasing(from, run) {
                    return false;
                }
                let (removed, elapsed) = self.persisted.clock.removed_times();
                let gap = match cfg.session_gap {
                    Some(SessionGap::Gap(g)) => g.abs(),
                    _ => 0.0,
                };
                // A NaN anywhere, or an infinite span, fails the comparison.
                removed.abs().max(elapsed.abs()) + (to - from) + gap * (n as f64) < FAR
            }
            // A temporal or integer clock's step is a difference of integers,
            // always a number: only a step back is refused.
            (ClockCol::Ns(v), None) | (ClockCol::I64(v), None) => {
                let run = &v[base..base + n];
                run.first().is_none_or(|&first| non_decreasing(first, run))
            }
            (ClockCol::Ns(v), Some(ClockValue::Ns(p)))
            | (ClockCol::I64(v), Some(ClockValue::I64(p))) => non_decreasing(p, &v[base..base + n]),
            _ => false,
        }
    }
}

/// Whether `from` and then each value of `run` is at most the next. Every
/// pair is read, with no early return, so the pass is vectorized.
fn non_decreasing<T: PartialOrd + Copy>(from: T, run: &[T]) -> bool {
    run.first().is_none_or(|&first| from <= first)
        && run.windows(2).fold(true, |ok, w| ok & (w[0] <= w[1]))
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "runs_forward/cd_tests.rs"]
mod cd_tests;
