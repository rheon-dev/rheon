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
//! **Bounded.** The count settles on the 24th row at weights all equal
//! without decay, and at no row under a half-life of 8 rows or less or at
//! weights that keep growing, so the pairs are capped at [`HELD_ROWS`]: past
//! it the lightest gives its weight to the nearer of its neighbours, whose
//! value stays.

use serde::{Deserialize, Serialize};

use crate::EwDiag;
use crate::sgd::start::median;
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
        }
    }

    /// The row `y` at weight `w`, after `lam` of decay, which `spread` has
    /// learned. On the row that settles the count, the rows read again take
    /// the spread's place where it is over twice their variance, and are
    /// dropped.
    #[cold]
    #[inline(never)]
    pub(super) fn learn(&mut self, y: f64, lam: f64, w: f64, spread: &mut EwDiag) {
        self.age(lam);
        if self.rows.is_empty() {
            // One allocation a start, of the most it holds with a row more.
            self.rows.reserve_exact(HELD_ROWS + 1);
        }
        let at = self.rows.partition_point(|r| r.0 <= y);
        self.rows.insert(at, (y, w));
        crate::sqsum::add(&mut self.q, &mut self.q_scale, 1.0, w);
        let held = self.rows.iter().map(|r| r.1).sum::<f64>();
        let count = crate::sqsum::count(held, self.q, self.q_scale);
        if count.is_none_or(level_unsettled) {
            if self.rows.len() > HELD_ROWS {
                self.merge_lightest();
            }
            return;
        }
        let again = self.read_outward(held);
        let v = again.var(0);
        if v > 0.0 && spread.var(0) > 2.0 * v {
            spread.take_moments_of(&again);
        }
        *self = Self::default();
    }

    /// The rows read from their median outward, the nearer first and the
    /// one below on a tie: as they come up to half of `held`, their weight,
    /// and each held to those before it from there.
    fn read_outward(&self, held: f64) -> EwDiag {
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
                spread.update_one_capped(y, 1.0, w);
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
    }

    /// A target's rows at their most, for a count of a state's bytes.
    pub(super) fn full() -> Self {
        Self {
            rows: vec![(1.0, 1.0); HELD_ROWS],
            q: 1.0,
            q_scale: 1,
        }
    }
}

#[cfg(test)]
#[path = "young_tests.rs"]
mod tests;
