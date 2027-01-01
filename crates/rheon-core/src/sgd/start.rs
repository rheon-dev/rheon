//! The start of a target's level under the losses whose gradient is a sign,
//! `quantile` and `epsilon_insensitive` (PLAN 985): a mean of the rows the
//! level has been learned from that leaves out the far ones, where the
//! squared and Huber losses take their running mean ([`super::Level`]; the
//! `sgd` module docs, *The target's level*).
//!
//! The start is the one step of such a loss whose size the target sets:
//! every step after it is at most the rate's. A running mean of the first
//! rows took one wild target whole -- `V` in one of 23 rows left the
//! intercept `V / 23` off -- and the bounded steps then never brought it
//! back: 43,439 at rows 3,000 to 4,000 for a target 1e6 out, against 0.25
//! without it.
//!
//! **The centre** ([`centre`]) is one step of an M-estimate from the median
//! `m` at the scale `s` of the median absolute deviation, `MAD / Φ⁻¹(3/4)`:
//!
//! ```text
//! c = m + Σ w ω(|e − m| / s) (e − m) / Σ w ω(|e − m| / s)
//! ```
//!
//! with `ω` Hampel's weight ([`HuberNorm::Hampel`]) at the cuts `(d, 2d,
//! 4d)`: 1 up to `d` scales, falling to 0 at `4d`. `d` is
//! [`super::SgdCfg::start_outlier_threshold`], by default 2, the published
//! (2, 4, 8) and statsmodels' defaults; the figures here are at it. Its
//! efficiency under the normal law is 0.99, so on rows with none far out it
//! is their mean but for a little: the median alone, whose efficiency is
//! 0.64, left a 0.9 quantile's excess loss 20% higher at row
//! 1,000. Past 8 scales a row counts for nothing, so any number of far rows
//! the median holds against, 11 of 23 at equal weights, leaves the mean of
//! the others. One step suffices: the far rows' weight is 0 in it already.
//! That holds at every finite `d`, which changes only what becomes of rows `d`
//! to `4d` scales out, where a tail and a contamination look alike: the larger
//! it is, the nearer the centre is to the mean. At `inf` it is the mean, and
//! no row is held ([`super::holds_start`]).
//! Where `s` is 0, half the weight or more at one value, the centre is that
//! value, which is also its limit as `s` falls to 0. A cut so small that it
//! leaves no row, all of them past `4d` scales, is the median too.
//!
//! It is the start for every quantile: the loss's own quantile of 23 rows
//! is their extreme at 0.99, which one wild row is. On a skewed target it is
//! below the mean on the long tail's side, as every centre that leaves out
//! far rows is, so a high quantile of a target skewed to the right starts
//! farther off than from the mean, and the median and the low quantiles nearer.
//!
//! **What is held.** One pair a learned row, `(e, w)`: `w` its own weight,
//! undecayed as the mean's was, and `e` its target less the slopes' part of
//! its prediction, as an offset from the intercept as it stands. A row
//! arrives with `e = y − p`; the intercept's step is the pairs' centre, the
//! row's own among them, and the step taken comes off every `e`. Held as
//! offsets rather than as values, the pairs need no telling when the
//! intercept's coordinates change under them: the scaler's switch to the
//! caller's units, a projection onto a constraint and a slope step mapped
//! through the row's mean each move the intercept so that the prediction at
//! the features' means stays, which is what an offset is from.
//!
//! **The median** ([`middle`]) of weighted pairs is the mean of their
//! quantile function over a window about a half, as wide as one row of
//! Kish's count, `Σw² / W²` of the weight. At weights all equal the window is
//! the middle row, or half of each of the middle two: the usual median. At
//! any weights it is continuous in the values and the weights both, so it
//! reads neither the order the rows came in nor, where two values tie, which
//! of the two the rounding sorts first. A median that interpolates between
//! the rows' places does the latter, and one that takes the row at half the
//! weight jumps with the weights. A far row leaves it alone while the far
//! rows' share of the weight is under `(1 − Σw² / W²) / 2`.
//!
//! **Bounded.** The pairs are dropped once the level settles. That is on
//! the 24th row at weights all equal, and at no row at weights that keep
//! growing, so the pairs are capped at [`HELD_ROWS`]: past it the lightest
//! gives its weight to the nearer of its neighbours, whose value stays. A
//! clean row's nearer neighbour is another clean row, so no merge moves
//! weight out to a wild value.
//!
//! **Digits.** While the intercept stands at a wild first value `V`, a clean
//! row's offset `y − V` keeps only the digits above `V`'s last bit, and the
//! step back does not restore them. Past about `1e17` spreads a clean row
//! beside it in the first two or three so counts with few digits or none, by
//! its Hampel weight at most: the start was 0.23 target deviations off at the
//! median of 200 groups at `V = 1e18` and a level of 5, where the mean was
//! `4e16` off.

use crate::HuberNorm;
use crate::NORMAL_Q3;
use serde::{Deserialize, Serialize};

/// The most pairs a target holds: the rows the level is young over at
/// weights all equal, so no merge happens there.
pub(super) const HELD_ROWS: usize = 24;

/// A learned row as the level's start holds it, and the step their centre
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

    /// The centre at `cut` with a row `e` off the intercept, of weight `w`,
    /// among the held ones: the intercept's step. Holds nothing: the step may
    /// yet be refused. `None` where `e` is not a number a state may hold.
    #[cold]
    #[inline(never)]
    pub(super) fn offer(&self, e: f64, w: f64, cut: f64) -> Option<StartRow> {
        if !e.is_finite() {
            return None;
        }
        let (at, n) = (self.place(e), self.rows.len());
        let mut rows = [(0.0, 0.0); HELD_ROWS + 1];
        rows[..at].copy_from_slice(&self.rows[..at]);
        rows[at] = (e, w);
        rows[at + 1..=n].copy_from_slice(&self.rows[at..]);
        let step = centre(&rows[..=n], cut);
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

/// The centre of `rows`, given in order of their values: one step of
/// Hampel's M-estimate at the cuts `(cut, 2 cut, 4 cut)` from their median at
/// the scale of their MAD (the module docs), and the median where that scale
/// is 0 or the cuts leave no row.
fn centre(rows: &[(f64, f64)], cut: f64) -> f64 {
    let half = window(rows);
    let m = middle(rows.iter().copied(), half);
    let mad = middle(by_distance(rows, m), half);
    let s = mad / NORMAL_Q3;
    if !(s > 0.0 && s.is_finite()) {
        return m;
    }
    let (mut num, mut den) = (0.0, 0.0);
    for &(e, w) in rows {
        let d = e - m;
        let k = w * HuberNorm::Hampel.weight(d.abs() / s, cut);
        // A distance past the doubles is of weight 0, and is no number times it.
        if k > 0.0 {
            num += k * d;
            den += k;
        }
    }
    if den > 0.0 { m + num / den } else { m }
}

/// `rows`' distances from `m`, nearest first: the values are in order, so
/// the nearest of those left is at one end of the two sides.
fn by_distance(rows: &[(f64, f64)], m: f64) -> impl Iterator<Item = (f64, f64)> + '_ {
    let mut above = rows.partition_point(|r| r.0 < m);
    let mut below = above;
    std::iter::from_fn(move || {
        let up = rows.get(above).map(|r| (r.0 - m, r.1));
        let down = below.checked_sub(1).map(|i| (m - rows[i].0, rows[i].1));
        match (up, down) {
            (Some(u), Some(d)) if d.0 < u.0 => {
                below -= 1;
                Some(d)
            }
            (None, Some(d)) => {
                below -= 1;
                Some(d)
            }
            (u, _) => {
                above += 1;
                u
            }
        }
    })
}

/// The weight `W` of `rows` in any order, and how far about a half of it
/// their median reads, half of `Σw² / W²`. In shares of the weight, whose
/// squares no weight is too small for.
fn window(rows: &[(f64, f64)]) -> (f64, f64) {
    let total: f64 = rows.iter().map(|r| r.1).sum();
    let reach = 0.5 * rows.iter().map(|r| (r.1 / total).powi(2)).sum::<f64>();
    (total, reach)
}

/// The median of `sorted`, `(value, weight)` in order of the values (the
/// module docs): their quantile function's mean over the [`window`] of the
/// same rows.
fn middle(sorted: impl Iterator<Item = (f64, f64)>, (total, reach): (f64, f64)) -> f64 {
    let (lo, hi) = (0.5 - reach, 0.5 + reach);
    let (mut before, mut num, mut den) = (0.0, 0.0, 0.0);
    for (e, w) in sorted {
        let upto = before + w / total;
        let part = f64::min(upto, hi) - f64::max(before, lo);
        before = upto;
        // At equal weights the window ends where a row does, and a sum's
        // rounding must not let in a sliver of the next one, which may be a
        // wild row.
        if part > SLIVER {
            num += part * e;
            den += part;
        }
        if before >= hi {
            break;
        }
    }
    num / den
}

/// The share of the weight under which a row's part of the window is the
/// rounding of sums of [`HELD_ROWS`] weights and one more, `2⁻⁴⁶`.
const SLIVER: f64 = 64.0 * f64::EPSILON;

#[cfg(test)]
#[path = "start_tests.rs"]
mod tests;
