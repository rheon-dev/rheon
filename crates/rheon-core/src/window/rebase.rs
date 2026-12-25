//! A window's sums rebuilt at the window's own scale, once what has left it
//! would cost the rest its digits.
//!
//! A windowed model keeps sums over every row it has learned and subtracts
//! the snapshot at the window's edge from them. Without decay the sums never
//! shrink, so one value of `1e9` beside a spread of 1 leaves them at `1e18`
//! for good: each later row is rounded to about `ε·1e18 = 222`, and the
//! subtraction, exact as it is, returns those roundings. The window read a
//! wild value's rounding for the rest of the stream, however long ago the
//! value had left it.
//!
//! **The condition** ([`loss`]). With `B` a variance of the sums before the
//! subtraction and `L` what is left of it, both weighted by the window, each
//! row the window holds was rounded at `B`, so what is left is off by at most
//! about `n·ε·B` over its `n` rows. Two marks on `B/L` say what that means:
//!
//! - at `B > 2²⁶·L`, `1/√ε`, more than half of `L`'s digits are gone, and the
//!   sums are **rebased** ([`Snapshots::rebase`]): the live sums become the
//!   window's, and every snapshot has the one at the edge subtracted from it.
//!   What the window reads on that row does not change. Every later row is
//!   rounded at the window's own scale, and the rows rounded before it leave
//!   within a window's length.
//! - at `L ≤ n·ε·B` what is left may be rounding alone. No subtraction brings
//!   it back, so the window **starts over** from the next row
//!   ([`Snapshots::start_over`]), and the weight it reports is that of the
//!   rows it is read from. So may a column be that did not move, for which 0 is
//!   right: only one known to have moved starts the window over, by what is
//!   linear in it, its mean ([`mean_left`]) or a target's cross-moments. One
//!   not known to have is left as it is, or rebased where the value left was
//!   far enough past its own ([`unproven`]). Past about 1e14 spreads what is
//!   linear has no digit either, and the sums are rebased.
//!
//! The marks read what the last value to leave took, not one before it: of two
//! in a window, 1e9 and then 1e5, the first is followed by a rebuild that keeps
//! what the second is rounded at, and the second leaves rows whose digits the
//! first had taken. The window reads those until they leave too, and no longer.
//!
//! Both are read at equal weights ([`ByWeight`]): a weight far from the others
//! is not a wild value, and light rows after heavy ones are read as before.
//!
//! On rows of one scale `B/L` is about the rows learned over the rows inside,
//! so no ordinary stream meets either before some 67 million windows' worth.
//!
//! **When it is tested** ([`Guard`]). The test is `O(k)`, and is not made on
//! every row: with `A` the sums' sum of squares about their mean `m`, and `a`
//! that of the rows since the snapshot halfway along the ring, about `m_a`,
//! any rows learned later add the same squares `N` to both, and by the
//! pooling identity, `W` and `W_a` the weights,
//!
//! ```text
//! B ≤ A + 2 W (m_a − m)² + N + 2 (W/W_a) L_b        L ≥ a + N + L_b
//! ```
//!
//! at every edge up to that snapshot, `L_b ≥ 0` what lies between the later
//! rows' mean and `m_a`. So where `A + 2 W (m_a − m)² ≤ q·a` and `2 W/W_a ≤
//! q`, no edge up to it meets `B > q·L`. Tested at `q = 2²⁶/4`, for the
//! roundings, once in half a window, and the rows between cost one compare.
//! Where a column fails it, one that did not move over those rows say, each
//! row is tested until the next snapshot halfway along.
//!
//! **The cost.** A rebase passes the ring once, `O(k²)` a snapshot. It leaves `B = L`, so another needs `L` to
//! fall by `2²⁶` again: for one column the marks that fall inside a window's
//! length are each `2²⁶` under the one before, and the doubles hold fewer
//! than 80 of them. On a stream with one wild value a window it is one pass a
//! window, so one more snapshot's subtraction a row.

use super::{DiagMoments, Entry, Footprint, Moments, Pack, Ring, Snapshots, TruncWork};
use crate::{EwCov, EwCovDiag};

/// `1/√ε`: past it, what is left of a sum has lost more than half its digits.
const HALF_THE_DIGITS: f64 = 67_108_864.0;

/// What the rows that have left a window did to a sum's digits, the worst
/// last (the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Loss {
    /// At least half of them are left.
    None,
    /// Fewer than half are.
    Half,
    /// None need be: what is left is no larger than its rounding can be.
    All,
}

/// Whether no edge the window comes to within the ring's next half can lose
/// digits, and how many more edges that, or its failing, holds for (the
/// module docs). It spares tests that find nothing, so it is no state: two
/// rings that differ in it are equal, and a loaded one tests afresh.
#[derive(Debug, Clone, Default)]
pub(super) struct Guard {
    safe: bool,
    left: usize,
}

impl PartialEq for Guard {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Guard {
    /// The edge has moved by one snapshot.
    pub(super) fn moved(&mut self) {
        self.left = self.left.saturating_sub(1);
    }
}

/// A ring shorter than this is tested on every row: finding its middle costs
/// more than it spares.
const SHORT: usize = 16;

/// Whether one variance keeps every edge up to a snapshot from the mark, that
/// snapshot's taken off by `shares` ([`Guard`]).
#[inline]
fn stays((ratio, g): (f64, f64), c: f64, c_old: f64, d: f64) -> bool {
    let q = HALF_THE_DIGITS / 4.0;
    let (before, left) = variance((ratio, g), c, c_old, d);
    let apart = ratio * d;
    before + 2.0 * g * apart * apart <= q * left && 2.0 * g <= q
}

/// What of a variance's two sides is the rows' weights and not their values,
/// which is all a rebuild answers.
///
/// - `heavier`: the rows so far against the window's, on average and at least
///   1, `(W/n)/(W_R/n_R)`. Rows of 1e-6 after rows of 1 leave a variance 1e6
///   times smaller than their values do.
/// - `spread`: `1 − Q_R/W_R²`, one less Kish's size inverted, which the
///   window's weighted variance is of its values' on average. One heavy row
///   among light ones leaves nearly none, and a row that holds all the weight
///   none at all: there is then no spread to have lost.
///
/// Such a window is left as it was. A rebuild would cost its Kish size the
/// count it is read by where its digits are gone
/// ([`crate::sqsum::window_sum`]): 2.9 for 11 rows of 1e-7 under a decay.
#[derive(Clone, Copy)]
pub(crate) struct ByWeight {
    heavier: f64,
    spread: f64,
}

impl ByWeight {
    /// Of a window of `rows` and weight `w`, `g = W/W_R`, among `all` learned;
    /// `q` its squares' sum and whether that keeps a digit
    /// ([`crate::sqsum::window_q`]), `None` where none is kept at all. One row
    /// has no spread, and neither has a window whose `spread` is no more than
    /// the rounding its weight carries, `ε·g`.
    pub(crate) fn of(g: f64, rows: u64, all: u64, w: f64, q: Option<(f64, bool)>) -> Self {
        let n = rows as f64;
        let inverse = match q {
            Some((q, true)) => (q / w) / w,
            Some((_, false)) => 1.0 / n,
            None => 0.0,
        };
        Self {
            heavier: (g * n / all.max(1) as f64).max(1.0),
            spread: if rows <= 1 || 1.0 - inverse <= super::rounding_floor(g) {
                0.0
            } else {
                1.0 - inverse
            },
        }
    }

    /// The [`Loss`] of [`loss`], each side read at equal weights.
    #[inline]
    pub(crate) fn loss(self, before: f64, left: f64, rows: u64) -> Loss {
        loss(before / self.heavier, left / self.spread, rows)
    }
}

/// The [`Loss`] of a sum of squares `before` the subtraction and `left` after
/// it, over the window's `rows`. A sum that is not a number loses nothing by
/// it: there is none to keep.
#[inline]
pub(crate) fn loss(before: f64, left: f64, rows: u64) -> Loss {
    if !(before.is_finite() && before > HALF_THE_DIGITS * left) {
        Loss::None
    } else if left <= rows.max(64) as f64 * f64::EPSILON * before {
        Loss::All
    } else {
        Loss::Half
    }
}

/// The two parts of a subtraction's shares, `W_u/W_R` and `W/W_R`, over
/// weights `w` now and `w_old` at the edge, decayed to now; `None` where the
/// window is empty.
#[inline]
pub(crate) fn shares(w: f64, w_old: f64) -> Option<(f64, f64)> {
    let left = weight_left(w, w_old);
    (left > 0.0).then(|| (w_old / left, w / left))
}

/// One variance through the subtraction: before it and after it, in the
/// window's units ([`super::truncated`]). `c` and `c_old` are the live sums'
/// and the edge's, `d` the edge's mean less the live one.
#[inline]
pub(crate) fn variance((ratio, g): (f64, f64), c: f64, c_old: f64, d: f64) -> (f64, f64) {
    let before = g * c;
    let left = before - ratio * c_old - ratio * g * d * d;
    (before, crate::solve::clamp_rounding(left))
}

/// A weight with the edge's, decayed to now, taken off: 0 where that leaves
/// an empty window ([`super::EMPTY_FRACTION`]).
#[inline]
pub(crate) fn weight_left(w: f64, w_old: f64) -> f64 {
    let left = w - w_old;
    if left > super::EMPTY_FRACTION * w && left.is_finite() {
        left
    } else {
        0.0
    }
}

/// An accumulator's sums, live or in a snapshot.
#[derive(Clone, Copy)]
pub(super) struct Sums<'a> {
    pub(super) w: f64,
    pub(super) m: &'a [f64],
    /// The co-moments' lower triangle, packed, or the variances alone.
    pub(super) c: &'a [f64],
    q: Option<f64>,
    ql: Option<f64>,
    rows: Option<u64>,
}

impl<'a> Sums<'a> {
    #[inline]
    pub(super) fn of(cov: &'a EwCov) -> Self {
        Self {
            w: cov.n_eff(),
            m: cov.means(),
            c: cov.comoments().packed(),
            q: cov.q_sum(),
            ql: cov.q_lo(),
            rows: Some(cov.rows_learned()),
        }
    }

    #[inline]
    pub(super) fn of_diag(cov: &'a EwCovDiag) -> Self {
        Self {
            w: cov.n_eff(),
            m: cov.means(),
            c: cov.comoments(),
            q: cov.q_sum(),
            ql: cov.q_lo(),
            rows: Some(cov.rows_learned()),
        }
    }

    /// Whether a row has been learned since a snapshot of `then` rows
    /// ([`Moments::holds_rows`]).
    #[inline]
    pub(super) fn holds_rows_past(&self, then: Option<u64>) -> bool {
        match (self.rows, then) {
            (Some(now), Some(then)) => now > then,
            _ => true,
        }
    }

    /// Kish's sum over the window of weight `w` since a snapshot of `then`
    /// rows and sum `old`, the pair of it and its low part.
    #[inline]
    pub(super) fn window_q(
        &self,
        then: Option<u64>,
        old: (Option<f64>, Option<f64>),
        f: f64,
        w: f64,
    ) -> Option<f64> {
        let (Some(q_now), Some(q_then)) = (self.q, old.0) else {
            return None;
        };
        let then = then.filter(|_| self.rows.is_some());
        let now = self.rows.unwrap_or(0);
        let rows = then.map(|r| now.saturating_sub(r));
        Some(crate::sqsum::window_sum(
            w,
            crate::sqsum::window_q(q_now, self.ql, q_then, old.1, f, rows),
            now,
            then,
        ))
    }
}

/// The worst [`Loss`] over the features of `cov` with the snapshot `old`
/// subtracted, `f` the decay since. A feature that held one value over the
/// window loses nothing: its spread is 0 by its run, not by the subtraction.
pub(crate) fn moments_loss(cov: &EwCov, old: &Moments, f: f64) -> Loss {
    let (c, c_old) = (cov.comoments().packed(), old.c.packed());
    let at = |i: usize| crate::ewcov::row_at(i) + i;
    let Some(shares) = shares(cov.n_eff(), f * old.w).filter(|_| old.holds_rows(cov)) else {
        return Loss::None;
    };
    let runs = (|i, r| cov.held_from(i, r).is_some(), |i| cov.last_value(i));
    let of = |i: usize| variance(shares, c[at(i)], c_old[at(i)], old.m[i] - cov.means()[i]);
    let edge = (old.w, old.q, old.ql, old.rows);
    worst(Sums::of(cov), (edge, &old.m), (f, shares), runs, of)
}

/// [`moments_loss`] of a diagonal accumulator.
pub(crate) fn diag_loss(cov: &EwCovDiag, old: &DiagMoments, f: f64) -> Loss {
    let Some(shares) = shares(cov.n_eff(), f * old.w).filter(|_| old.holds_rows(cov)) else {
        return Loss::None;
    };
    let runs = (|i, r| cov.held_from(i, r).is_some(), |i| cov.last_value(i));
    let of = |i: usize| {
        let d = old.m[i] - cov.means()[i];
        variance(shares, cov.comoments()[i], old.v[i], d)
    };
    let edge = (old.w, old.q, old.ql, old.rows);
    worst(Sums::of_diag(cov), (edge, &old.m), (f, shares), runs, of)
}

/// Whether every feature of `cov` keeps every edge up to the snapshot `mid`
/// from the mark ([`Guard`]).
pub(crate) fn moments_stay(cov: &EwCov, mid: &Moments, f: f64) -> bool {
    let (c, c_mid) = (cov.comoments().packed(), mid.c.packed());
    let at = |i: usize| crate::ewcov::row_at(i) + i;
    mid.holds_rows(cov)
        && shares(cov.n_eff(), f * mid.w).is_some_and(|s| {
            (0..cov.k()).all(|i| stays(s, c[at(i)], c_mid[at(i)], mid.m[i] - cov.means()[i]))
        })
}

/// [`moments_stay`] of a diagonal accumulator.
pub(crate) fn diag_stays(cov: &EwCovDiag, mid: &DiagMoments, f: f64) -> bool {
    let c = cov.comoments();
    mid.holds_rows(cov)
        && shares(cov.n_eff(), f * mid.w).is_some_and(|s| {
            (0..cov.k()).all(|i| stays(s, c[i], mid.v[i], mid.m[i] - cov.means()[i]))
        })
}

/// [`moments_stay`] of one target's variance ([`crate::TargetMoments::against`]).
pub(crate) fn target_stays(shares: (f64, f64), (c, c_mid, d): (f64, f64, f64)) -> bool {
    stays(shares, c, c_mid, d)
}

/// The worst [`Loss`] of the pairs `of` gives, one a feature, before the
/// subtraction and after: told by the pairs as they are, which costs least, and
/// only where one of those is told, at equal weights.
///
/// `runs` are whether a feature has held one value since a learned row, and the
/// value on the last one. The first is forgotten where rows come late, and a
/// feature that did not move then leaves the same rounding as one whose spread
/// is lost. So a feature's loss is [`Loss::All`] only where it is known to have
/// moved, the window's mean ([`mean_left`]) not being its last value, and
/// otherwise what [`unproven`] says.
#[inline]
fn worst(
    now: Sums<'_>,
    ((w_old, q_old, lo_old, then), m_old): (Edge, &[f64]),
    (f, shares): (f64, (f64, f64)),
    (held, last): (impl Fn(usize, u64) -> bool, impl Fn(usize) -> Option<f64>),
    of: impl Fn(usize) -> (f64, f64),
) -> Loss {
    let told = |(before, left)| loss(before, left, 0) != Loss::None;
    if !(0..now.m.len()).any(|i| told(of(i))) {
        return Loss::None;
    }
    let all = now.rows.unwrap_or(0);
    let rows = then.map_or(0, |r| all.saturating_sub(r));
    let w = now.w - f * w_old;
    let q = now.q.zip(q_old);
    let q = q.map(|(q, old)| crate::sqsum::window_q(q, now.ql, old, lo_old, f, Some(rows)));
    let by_weight = ByWeight::of(shares.1, rows, all, w, q);
    let lost = |i: usize| {
        let (before, left) = of(i);
        match (by_weight.loss(before, left, rows), last(i)) {
            (Loss::All, None) => Loss::None,
            (Loss::All, Some(x)) => {
                let (mean, rounding) = mean_left(shares, (now.m[i], m_old[i]), before, rows);
                if (mean - x).abs() > rounding + super::rounding_floor(x.abs()) {
                    Loss::All
                } else {
                    unproven(x, rounding)
                }
            }
            (l, _) => l,
        }
    };
    (0..now.m.len())
        .filter(|&i| !then.is_some_and(|r| held(i, r + 1)))
        .map(lost)
        .max()
        .unwrap_or(Loss::None)
}

/// A snapshot's weight, its squares' sum and low part, and its count of rows.
type Edge = (f64, Option<f64>, Option<f64>, Option<u64>);

/// The mean of the rows left in a window and what its rounding can be. It is
/// linear in the values, and keeps digits where their square has none: `ε` of
/// the largest the sums have held, at most `√(n·B)`, and of the means at their
/// level.
#[inline]
pub(crate) fn mean_left(
    (ratio, g): (f64, f64),
    (m, m_old): (f64, f64),
    before: f64,
    rows: u64,
) -> (f64, f64) {
    let terms = (rows as f64 * before).sqrt() + g * m.abs() + ratio * m_old.abs();
    (m - ratio * (m_old - m), super::rounding_floor(terms))
}

/// The [`Loss`] of a column that leaves a remainder of rounding and is not
/// known to have moved, about `value` with a mean good to `rounding`. One that
/// holds a value has lost nothing, and its sums are left as they are, unless
/// half the digits of the value itself are gone, as after one 1e9 times it:
/// then they are rebuilt, whatever the column did.
#[inline]
pub(crate) fn unproven(value: f64, rounding: f64) -> Loss {
    if rounding > value.abs() / HALF_THE_DIGITS {
        Loss::Half
    } else {
        Loss::None
    }
}

impl Moments {
    /// This snapshot with the ring's edge `base` subtracted, `f` the decay
    /// from its row to this one's; nothing where no row lies between them.
    /// Its count of rows stands: a window's is a difference of two.
    pub(crate) fn less(&mut self, base: &Moments, f: f64, work: &mut TruncWork) {
        let now = Sums {
            w: self.w,
            m: &self.m,
            c: self.c.packed(),
            q: self.q,
            ql: self.ql,
            rows: self.rows,
        };
        let cut = super::subtract::<false>(now, base, f, |_, _| None, work);
        self.w = cut.map_or(0.0, |c| c.0);
        self.q = self.q.map(|_| cut.and_then(|c| c.1).unwrap_or(0.0));
        self.ql = self.ql.map(|_| 0.0);
        if cut.is_some() {
            self.m.copy_from_slice(&work.mean);
            self.c.copy_from_packed(&work.cen);
        } else {
            self.m.fill(0.0);
            self.c.packed_mut().fill(0.0);
        }
    }
}

impl DiagMoments {
    /// [`Moments::less`].
    pub(crate) fn less(&mut self, base: &DiagMoments, f: f64, work: &mut TruncWork) {
        let now = Sums {
            w: self.w,
            m: &self.m,
            c: &self.v,
            q: self.q,
            ql: self.ql,
            rows: self.rows,
        };
        let cut = super::subtract_diag::<false>(now, base, f, |_, _| None, work);
        self.w = cut.map_or(0.0, |c| c.0);
        self.q = self.q.map(|_| cut.and_then(|c| c.1).unwrap_or(0.0));
        self.ql = self.ql.map(|_| 0.0);
        if cut.is_some() {
            self.m.copy_from_slice(&work.mean);
            self.v.copy_from_slice(&work.cen);
        } else {
            self.m.fill(0.0);
            self.v.fill(0.0);
        }
    }
}

impl<S: Pack + Footprint + Clone> Snapshots<S> {
    /// Whether the sums need no test at this edge ([`Guard`]).
    #[inline]
    pub(crate) fn is_guarded(&self) -> bool {
        self.guard.safe && self.guard.left > 0
    }

    /// Look for a guard where the last has run out: `stays` says whether the
    /// snapshot handed it, `f` the decay since, keeps every edge up to it
    /// from the mark.
    pub(crate) fn guard_by(
        &mut self,
        clock: f64,
        decay: crate::Decay,
        stays: impl FnOnce(&S, f64) -> bool,
    ) {
        if self.guard.left > 0 || self.ring.len() < SHORT {
            return;
        }
        let half = self.ring.len() / 2;
        let Some(mid) = self.ring.nth_entry(half) else {
            return;
        };
        let f = match (mid.decay.get(0), self.decay.get(0)) {
            (Some(then), Some(now)) => now.since(then),
            _ => decay.factor(clock - mid.clock),
        };
        // Good at the edge halfway, and spent once that has left too.
        self.guard = Guard {
            safe: stays(&mid.snap, f),
            left: half + 1,
        };
    }

    /// Subtract the snapshot at the edge from every snapshot, itself
    /// included, by `less`: handed that snapshot, the one to change and, per
    /// decay the model reads its window with, the decay from the one's row to
    /// the other's. One snapshot is decoded at a time, so the ring is held
    /// about once.
    pub(crate) fn rebase(
        &mut self,
        decay: &[crate::Decay],
        mut less: impl FnMut(&S, &mut S, &[f64]),
    ) {
        let Some(edge) = self.ring.front().cloned() else {
            return;
        };
        let mut ring = Ring::new();
        let mut fs = vec![1.0; decay.len()];
        let mut held = 0;
        while let Some(e) = self.ring.front() {
            let mut e: Entry<S> = e.clone();
            for (i, f) in fs.iter_mut().enumerate() {
                *f = match (edge.decay.get(i), e.decay.get(i)) {
                    (Some(then), Some(now)) => now.since(then),
                    _ => decay[i].factor(e.clock - edge.clock),
                };
            }
            less(&edge.snap, &mut e.snap, &fs);
            held += e.snap.footprint();
            ring.push_back(e);
            self.ring.pop_front();
        }
        self.ring = ring;
        self.guard = Guard::default();
        // Counted afresh only where the ring counts at all: past a refusing
        // budget it holds the size that would have crossed it.
        if self.limit.over.is_none() {
            self.limit.held = held;
        }
    }

    /// The window begun again from the next learned row: the ring holds
    /// `empty`, the sums with nothing in them, and is marked emptied
    /// ([`Self::settle`]).
    pub(crate) fn start_over(&mut self, clock: f64, empty: S) {
        let Some(edge) = self.ring.front().map(|e| e.stamp) else {
            return;
        };
        self.empty_with(edge, clock, || empty);
    }
}

#[cfg(test)]
mod tests;
