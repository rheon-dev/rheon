//! The first rows of a tube's spread, held until the spread is known
//! ([`super`]'s module docs, *The tube's spread*).
//!
//! **What is held.** One pair a learned row, `(y, ω)`, `ω` its weight aged
//! by the clock since, in order of `y`, and `Q = Σ ω²` over the rows, with
//! its own power of two ([`crate::sqsum`]). Kish's count of them,
//! `(Σ ω)² / Q`, says when the spread is known
//! ([`crate::warmup::level_unsettled`]); it is taken over the rows held and
//! not over the memory, so a state saved before there were any needs no sum
//! it did not keep.
//!
//! **What they are held for.** A row can be held to what the rows before it
//! add up to only once there are enough of them: on the third row nothing
//! tells a wild target from the stream's own. So the young rows are learned
//! as they come, and on the row that settles their count they are read
//! again in the order that puts a wild one last, from their median outward:
//! the nearer half of their weight as they come, the rest each held to those
//! before it ([`EwDiag::update_one_capped`]). Half is what the median itself
//! stands on. Where the spread they were learned at is over twice that
//! variance, the second reading takes its place; otherwise nothing moves.
//! The pairs are then dropped.
//!
//! Over 100,000 draws of 24 clean rows the second reading was taken in none
//! under a normal law, 4% under Student's t at 3 degrees of freedom, 2%
//! under an exponential one. Held from the first pair on, it was taken in
//! 2.5% of the normal draws: two rows that all but tie at the median have a
//! sum of squares that doubling does not bring back in 24 rows.
//!
//! **Bounded, and settled by the bound where the count cannot settle it.**
//! The pairs are capped at [`HELD_ROWS`]: past it the lightest gives its
//! weight to the nearer of its neighbours, whose value stays. The count
//! settles on the 24th row held at weights all equal without decay, the
//! stream's 25th, and on the 33rd at a half-life of 10 rows, and at 8 rows
//! or less it never does. With
//! `Λ` the decay over the rows since the first, a count under a steady decay
//! has come `(1 − Λ) / (1 + Λ)` of the way to where it ends, so it ends at
//!
//! ```text
//! n∞ = n (1 + Λ) / (1 − Λ)
//! ```
//!
//! which at equal weights is `(1 + λ) / (1 − λ)` on every row. Where the
//! pairs are full and `n∞` does not reach the condition, no row to come would
//! tell more than those held do, and they are read then. **That is the
//! memory kept and not a statistical condition**: the spread is known less
//! well than the count asks, 14 rows' worth at a half-life of 5 where 23 are
//! asked for, and it is known no better ever after. The same rule then holds
//! at every half-life, for a stream from its first row and for a saved state
//! that kept no rows. What stays young for good, or for very long, is what
//! no number of rows tells more of: weights that grow without end at no decay,
//! or that are as uneven as a log-normal draw of spread 3 (some 190,000 rows),
//! and streams where a row outweighs all before it again and again, as every
//! row does at a half-life of a row or less.
//!
//! `n∞` is exact for a steady decay. A gap among the first rows leaves `Λ`
//! short of it, and the pairs can be read at a count of 8 to 15 that had more
//! to come: with gaps of 1 and 3 half-lives before row 13 or 23, the error of
//! a clean stream moved by 0.4% at most.
//!
//! **Not read while one pair has half the weight.** A median stands on half,
//! so the reading would start from that pair, and where it is a wild row
//! heavy enough to be believed whole, would take it for the stream. Its share
//! falls with each row, and the pairs are read on the first where it is under
//! half. A count that settles has no such pair: with half the weight in one
//! it is under 4.
//!
//! **Started over** by a row that outweighs the memory (the module docs of
//! [`super`]), as a known spread is made young by one: after a gap the pairs
//! from before it are no evidence of what the count comes to, and would fill
//! places with no weight. The memory and not the pairs is what the row is
//! compared with. Pairs started over by one heavy row are a small part of the
//! memory, and each heavy row after it would outweigh them again: at weights
//! of 100 and 1 in turn they would never fill.

use serde::{Deserialize, Serialize};

use crate::EwDiag;
use crate::warmup::level_unsettled;

/// The most pairs a target holds: the rows its spread is young over at
/// weights all equal without decay, so no merge happens there.
pub(super) const HELD_ROWS: usize = 24;

/// One target's young rows (the module docs).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Young {
    /// `(y, ω)` in order of `y`.
    pub(super) rows: Vec<(f64, f64)>,
    /// `Σ ω²` over every row learned since the first held one, and its
    /// power of two.
    q: f64,
    #[serde(default, skip_serializing_if = "crate::sqsum::is_zero")]
    q_scale: i32,
    /// `Λ`, the decay over the rows since the first: the share of its weight
    /// that row has left.
    left: f64,
}

impl Young {
    pub(super) fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The clock's step for a row that teaches the target nothing. A pair
    /// whose weight reaches 0 is no longer in the spread either.
    pub(super) fn age(&mut self, lam: f64) {
        let mut least = f64::INFINITY;
        for (_, w) in &mut self.rows {
            *w *= lam;
            least = least.min(*w);
        }
        if least <= 0.0 {
            self.rows.retain(|&(_, w)| w > 0.0);
        }
        if self.rows.is_empty() {
            *self = Self::default();
        } else {
            crate::sqsum::add(&mut self.q, &mut self.q_scale, lam, 0.0);
            self.left *= lam;
        }
    }

    /// The row `y` at weight `w`, after `lam` of decay, which `spread` has
    /// learned; `over` where it outweighs the memory and the rows start over
    /// from it. On the row that settles the count, the rows are read again at
    /// the threshold `again`, take the spread's place where it is over twice
    /// their variance, and are dropped; at `None` they are dropped unread.
    #[cold]
    #[inline(never)]
    pub(super) fn learn(
        &mut self,
        y: f64,
        lam: f64,
        w: f64,
        over: bool,
        spread: &mut EwDiag,
        again: Option<f64>,
    ) {
        if over {
            (self.q, self.q_scale) = (0.0, 0);
            self.rows.clear();
        } else {
            self.age(lam);
        }
        if self.rows.is_empty() {
            // One allocation, of the most it holds with a row more: a start
            // over keeps the one it has.
            self.rows.reserve_exact(HELD_ROWS + 1);
            self.left = 1.0;
        }
        let at = self.rows.partition_point(|r| r.0 <= y);
        self.rows.insert(at, (y, w));
        crate::sqsum::add(&mut self.q, &mut self.q_scale, 1.0, w);
        let held = self.weight();
        let count = crate::sqsum::count(held, self.q, self.q_scale);
        if count.is_none_or(|n| level_unsettled(n) && !self.is_all_there_is(n, held, lam)) {
            if self.rows.len() > HELD_ROWS {
                self.merge_lightest();
            }
            return;
        }
        if let Some(t) = again {
            let read = self.read_outward(held, t);
            let v = read.var(0);
            if v > 0.0 && spread.var(0) > 2.0 * v {
                spread.take_moments_of(&read);
            }
        }
        *self = Self::default();
    }

    fn weight(&self) -> f64 {
        self.rows.iter().map(|r| r.1).sum()
    }

    /// Whether the pairs are full and the count, `n` now, ends short of the
    /// condition (the module docs), with no pair of half of `held`, their
    /// weight: `lam` is the last row's decay, which stands for the one `left`
    /// lacks of `Λ`'s as many as there are rows.
    fn is_all_there_is(&self, n: f64, held: f64, lam: f64) -> bool {
        let left = self.left * lam;
        self.rows.len() >= HELD_ROWS
            && left < 1.0
            && level_unsettled(n * (1.0 + left) / (1.0 - left))
            && self.rows.iter().all(|r| r.1 < 0.5 * held)
    }

    /// The rows read from their median outward, the nearer first and the
    /// one below on a tie: as they come up to half of `held`, their weight,
    /// and each held to those before it from there, at the threshold `t`.
    fn read_outward(&self, held: f64, t: f64) -> EwDiag {
        let m = median(&self.rows);
        let mut spread = EwDiag::new(1);
        let mut above = self.rows.partition_point(|r| r.0 <= m);
        let mut below = above;
        while below > 0 || above < self.rows.len() {
            let down = below > 0
                && (above == self.rows.len()
                    || m - self.rows[below - 1].0 <= self.rows[above].0 - m);
            let (y, w) = if down {
                below -= 1;
                self.rows[below]
            } else {
                above += 1;
                self.rows[above - 1]
            };
            if spread.n_eff() < 0.5 * held {
                spread.update_one(y, 1.0, w);
            } else {
                spread.update_one_capped(y, 1.0, w, 0.0, t);
            }
        }
        spread
    }

    /// The lightest pair, the first of those that tie, gives its weight to
    /// its nearer neighbour, the one below on a tie.
    fn merge_lightest(&mut self) {
        let r = &self.rows;
        // The least weight and then its place: a search that kept both would
        // branch on each new least, in no order the processor can learn.
        let least = r.iter().fold(f64::INFINITY, |a, r| a.min(r.1));
        let i = r.iter().position(|r| r.1 == least).unwrap_or(0);
        let below = i > 0 && (i + 1 == r.len() || r[i].0 - r[i - 1].0 <= r[i + 1].0 - r[i].0);
        let (_, w) = self.rows.remove(i);
        // With the pair gone, the one above it has its place.
        self.rows[if below { i - 1 } else { i }].1 += w;
    }

    /// Whether the pairs are ones a stream writes: at most [`HELD_ROWS`],
    /// finite and in order, each of a weight above 0, with a sum of squares
    /// where there are any and none where there are none.
    pub(super) fn is_valid(&self) -> bool {
        self.rows.len() <= HELD_ROWS
            && self
                .rows
                .iter()
                .all(|&(y, w)| y.is_finite() && w.is_finite() && w > 0.0)
            && self.rows.windows(2).all(|p| p[0].0 <= p[1].0)
            && self.q.is_finite()
            && (self.q > 0.0) != self.is_empty()
            && crate::sqsum::scale_fits(self.q_scale)
            && (0.0..=1.0).contains(&self.left)
    }

    /// A target's rows at their most, for a count of a state's bytes.
    pub(super) fn full() -> Self {
        Self {
            rows: vec![(1.0, 1.0); HELD_ROWS],
            q: 1.0,
            q_scale: 1,
            left: 0.5,
        }
    }
}

/// The weighted median of `rows`, given in order, each row at the middle of
/// its own share of the weight and straight lines between: with `S_i` the
/// weight of the rows before row `i` and half its own, the value at half the
/// weight on the straight lines through `(S_i, e_i)`. The first row's value
/// where that is at or before it, the last's at or after it.
fn median(rows: &[(f64, f64)]) -> f64 {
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
#[path = "young_tests.rs"]
mod tests;
