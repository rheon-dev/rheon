//! The start of a target's level under the losses whose gradient is a sign,
//! `quantile` and `epsilon_insensitive` (PLAN 985): the weighted median of
//! the rows the level has been learned from, where the squared and Huber
//! losses take their running mean ([`super::Level`]; the `sgd` module docs,
//! *The target's level*).
//!
//! The start is the one step of such a loss whose size the target sets:
//! every step after it is at most the rate's. A running mean of the first
//! rows took one wild target whole -- `V` in one of 23 rows left the
//! intercept `V / 23` off -- and the bounded steps then never brought it
//! back: 43,439 at rows 3,000 to 4,000 for a target 1e6 out, against 0.25
//! without it. The median has the largest breakdown point a location can
//! have, a half: it holds to 11 wild rows of 23.
//!
//! **What is held.** One pair a learned row, `(e, w)`: `w` its own weight,
//! undecayed as the mean's was, and `e` its target less the slopes' part of
//! its prediction, as an offset from the intercept as it stands. A row
//! arrives with `e = y − p`; the intercept's step is the pairs' median, the
//! row's own among them, and the step taken comes off every `e`. Held as
//! offsets rather than as values, the pairs need no telling when the
//! intercept's coordinates change under them: the scaler's switch to the
//! caller's units, a projection onto a constraint and a slope step mapped
//! through the row's mean each move the intercept so that the prediction at
//! the features' means stays, which is what an offset is from.
//!
//! The median is Hazen's: each pair at the middle of its own share of the
//! weight, straight lines between, so it is continuous in the weights and
//! at two rows it is their mean. It is the start for every quantile: the
//! loss's own quantile of 23 rows is their extreme at 0.99, which one wild
//! row is.
//!
//! **Bounded.** The pairs are dropped once the level settles. That is on
//! the 24th row at weights all equal, and at no row at weights that keep
//! growing, so the pairs are capped at [`HELD_ROWS`]: past it the lightest
//! gives its weight to the nearer of its neighbours, whose value stays. A
//! clean row's nearer neighbour is another clean row, so no merge moves
//! weight out to a wild value.

use serde::{Deserialize, Serialize};

/// The most pairs a target holds: the rows the level is young over at
/// weights all equal, so no merge happens there.
pub(super) const HELD_ROWS: usize = 24;

/// A learned row as the level's start holds it, and the step its median
/// gave, which [`Start::take`] holds and takes off once the step is taken.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct StartRow {
    e: f64,
    w: f64,
    step: f64,
}

impl StartRow {
    pub(super) fn step(&self) -> f64 {
        self.step
    }
}

/// One target's held rows, `(e, w)` in order of `e` (the module docs).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub(super) struct Start {
    rows: Vec<(f64, f64)>,
}

impl Start {
    pub(super) fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The median with a row `e` off the intercept, of weight `w`, among
    /// the held ones: the intercept's step. Holds nothing: the step may yet
    /// be refused. `None` where `e` is not a number a state may hold.
    #[cold]
    #[inline(never)]
    pub(super) fn offer(&self, e: f64, w: f64) -> Option<StartRow> {
        if !e.is_finite() {
            return None;
        }
        let (at, n) = (self.place(e), self.rows.len());
        let mut rows = [(0.0, 0.0); HELD_ROWS + 1];
        rows[..at].copy_from_slice(&self.rows[..at]);
        rows[at] = (e, w);
        rows[at + 1..=n].copy_from_slice(&self.rows[at..]);
        let step = median(&rows[..=n]);
        step.is_finite().then_some(StartRow { e, w, step })
    }

    /// Hold a row whose step was taken, every pair again an offset from
    /// the intercept it moved.
    #[cold]
    #[inline(never)]
    pub(super) fn take(&mut self, row: StartRow) {
        if self.rows.is_empty() {
            // One allocation a start, of the most it holds with a row more.
            self.rows.reserve_exact(HELD_ROWS + 1);
        }
        let at = self.place(row.e);
        self.rows.insert(at, (row.e, row.w));
        if self.rows.len() > HELD_ROWS {
            self.merge_lightest();
        }
        for (e, _) in &mut self.rows {
            // Two values near the largest double, of opposite signs, would
            // differ by an infinity.
            *e = (*e - row.step).clamp(-f64::MAX, f64::MAX);
        }
    }

    /// Where a value `e` goes: after every one at most it.
    fn place(&self, e: f64) -> usize {
        self.rows.partition_point(|r| r.0 <= e)
    }

    /// The lightest pair, the first of those that tie, gives its weight to
    /// its nearer neighbour, the one below on a tie.
    fn merge_lightest(&mut self) {
        let r = &self.rows;
        let mut i = 0;
        for (k, row) in r.iter().enumerate() {
            if row.1 < r[i].1 {
                i = k;
            }
        }
        let below = i > 0 && (i + 1 == r.len() || r[i].0 - r[i - 1].0 <= r[i + 1].0 - r[i].0);
        let (_, w) = self.rows.remove(i);
        // With the pair gone, the one above it has its place.
        self.rows[if below { i - 1 } else { i }].1 += w;
    }

    /// Whether the pairs are ones a stream writes: at most [`HELD_ROWS`],
    /// finite and in order, each of a weight above 0.
    pub(super) fn is_valid(&self) -> bool {
        self.rows.len() <= HELD_ROWS
            && self
                .rows
                .iter()
                .all(|&(e, w)| e.is_finite() && w.is_finite() && w > 0.0)
            && self.rows.windows(2).all(|p| p[0].0 <= p[1].0)
    }

    /// The pairs' bytes in a saved state, none where it holds none.
    pub(super) fn held_bytes(&self) -> u64 {
        if self.is_empty() {
            0
        } else {
            crate::encoded_len::encoded_len_bound(self)
        }
    }

    /// The most bytes a target's pairs come to, a header with them.
    pub(super) fn most_bytes() -> u64 {
        crate::encoded_len::encoded_len_bound(&vec![(1.0f64, 1.0f64); HELD_ROWS])
    }
}

/// The weighted median of `rows`, given in order (the module docs): with
/// `S_i` the weight of the rows before row `i` and half its own, the value
/// at half the weight on the straight lines through `(S_i, e_i)`. The first
/// row's value where that is at or before it, the last's at or after it.
pub(crate) fn median(rows: &[(f64, f64)]) -> f64 {
    let half = rows.iter().map(|r| r.1).sum::<f64>() * 0.5;
    let mut before = 0.0;
    let mut last: Option<(f64, f64)> = None;
    for &(e, w) in rows {
        let mid = before + 0.5 * w;
        if mid >= half {
            return match last {
                Some((e0, mid0)) if mid > half => e0 + (half - mid0) / (mid - mid0) * (e - e0),
                _ => e,
            };
        }
        last = Some((e, mid));
        before += w;
    }
    last.map_or(f64::NAN, |(e, _)| e)
}

#[cfg(test)]
#[path = "start_tests.rs"]
mod tests;
