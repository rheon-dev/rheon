//! The bet that the level a quantile fit is served at is not its target's
//! ([`super::quantile_level`]), and how many of the rows it is won with say
//! one thing.
//!
//! **What the rows are bet against.** While the level served is right, the
//! next target is under it with the chance `p₀ = (τm + ½)/(m + 1)`, that of a
//! quantile read of `m` rows, whatever the noise, and past the quantile at
//! the mirrored rank `1 − τ` of the same rows, `g` from it, with the same
//! chance on that side. So a row's distance `e` over the prediction falls in
//! one of three cells:
//!
//! ```text
//! q = min(p₀, 1 − p₀)
//! under  e < min(0, g)   q
//! middle                 1 − 2q
//! over   e > max(0, g)   q
//! ```
//!
//! The third cell is what sees a level left behind on its long side. The 0.9
//! quantile of a target that has fallen has every row under it, for the 0.9
//! that are there while it is right: a row says little, and a bet on the
//! side alone took hundreds. All of them are under the 0.1 quantile too, for
//! 0.1. Where the middle holds less than one row, `(1 − 2q) m < 1`, as at the
//! median, there are two cells, and the row counts by its side of the
//! prediction alone. So too where the store cannot say where `g` is: it holds
//! values further out than its buckets reach at the last of them, and with
//! many rows within a millionth of the prediction that is where all the others
//! are ([`crate::stats::LevelSketch::places`]).
//!
//! The rows are bet on at the share of those before them in each cell since
//! the bet began, `h` of `c` rows, `p` the cell's chance:
//!
//! ```text
//! f = (h + p)/(c + 1)/p        at an edge, the least of the cells it parts
//! W ← W (1 + u (f − 1))^(1/D),   u = v/max(top, v)
//! ```
//!
//! with `top` the heaviest weight a row the store holds was taken at, and `D`
//! below.
//!
//! A target with a share of its rows at one value has its quantile there, and
//! any part of them may lie to the side `τ` says. A row at an edge is so of any
//! cell that edge parts, and of all where the edges are one. Shared among them
//! so that each cell has its chance, the rows would be paid 1 in expectation,
//! and each is paid no more than its share would be. It is counted in those
//! cells by their chances. Taken as in the middle, more rows at the prediction
//! than `1 − 2q` won the bet at a level that was right.
//!
//! The stake is in proportion to that weight because nothing else is fair. The
//! level is the quantile of the rows at the weights the store takes them at, so
//! with `π(x)` the chance that a row at `x` is under it, what the level solves
//! is `E[v (π − p₀)] = 0`. A row moves a bet of two cells by
//!
//! ```text
//! E[u (f − 1)] = (p̂ − p₀)(1/p₀ + 1/(1 − p₀)) E[u (π − p₀)]
//! ```
//!
//! in expectation, `p̂ = (h + p₀)/(c + 1)`, which is 0 whatever `p̂` is and
//! wherever the fit misses in the features only where `u` is `v` times a
//! constant. A store that took a row whole and staked a part of it, or the
//! other way round, let go of rows over and over whose level was right,
//! wherever the rows staked less lay to one side. So too in each of three:
//! the quantile at the mirrored rank is one of the same rows at the same
//! weights.
//!
//! The bet starts over at `W = 1` wherever `W` is less, so a change is met
//! without the stake lost before it. Then `W` is at most the sum of the bets
//! begun at every row so far, which after `t` rows is `t` in expectation, so
//! the chance that it has passed `n/α` by then is at most `α t/n` (Ville's
//! inequality; Shiryaev and Roberts's sum): read at every row, it is wrong at
//! most `α` = 0.05 times in as many rows as the fit holds, for rows whose
//! cells do not depend on the rows before them.
//!
//! **Rows that say one thing.** Targets learned late are predicted together:
//! every row predicted before the first of them was known is off by what
//! happened since, and they fall on one side in a run, at a level that is
//! right. Counted as so many rows, each run wins the bet. How many of them
//! say what one alone would is read off them. A block is the rows predicted
//! before the block's first row was learned, so what makes rows in flight
//! together alike is inside a block. What a block shares with the one before
//! it is not counted: rows alike for longer than they wait are still let go
//! now and then at a level that is right. With
//! `z = u (1{e < 0} − p₀)` over the rows that are not at the prediction,
//!
//! ```text
//! D = max(1, 1 + Σ over blocks ((Σ z)² − Σ z²) / Σ over rows u² p₀ (1 − p₀))
//! ```
//!
//! the design effect of a sample of clusters: the variance of the sum of the
//! rows' sides over what it would be if none said anything of another. Its
//! sums over the blocks that have closed decay as the store's rows do, and a
//! win leaves them, since a level that has moved says nothing of how the rows
//! hang together. A step of the bet raised to `1/D` has an expectation of at
//! most 1 where the step has one of 1 (Jensen), and a run of `D` rows then
//! counts as one. A bet keeps the `D` it began with: read as it goes, a level
//! that has moved puts every row of a block on one side, and the bet that
//! should see it would be held back by it.
//!
//! A row learned from where it sits is a block of its own: `(Σ z)² − Σ z²` is
//! 0 to the bit, `D` is 1, and no power is taken.
//!
//! The power is the `libm` crate's and not the platform's: the wealth is held
//! to a bound, and on one side of it the rows are let go and on the other they
//! are not, so a last bit there would part two platforms' predictions for
//! good.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use crate::Stamp;

/// The bet against the level served.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(super) struct Bet {
    /// `W`, at least 1.
    pub(super) wealth: f64,
    /// `h` of the cell under.
    pub(super) under: f64,
    /// `c`, all of the rows since it began.
    pub(super) rows: f64,
    /// Their decayed weight, each at the weight it was taken at.
    pub(super) held: f64,
    /// `h` of the cell over, `None` where the bet is on two cells.
    #[serde(default)]
    pub(super) over: Option<f64>,
    /// `D` as the bet began.
    #[serde(default = "alone")]
    pub(super) alike: f64,
}

/// The `D` of rows that say nothing of one another.
fn alone() -> f64 {
    1.0
}

/// A row as the bet takes it.
#[derive(Debug, Clone, Copy)]
pub(super) struct Row {
    /// Its side of the prediction.
    pub(super) side: Ordering,
    /// Its side of the point at the mirrored rank, where there are three cells.
    pub(super) far: Option<Ordering>,
    /// Its stake `u`.
    pub(super) u: f64,
    /// `p₀`.
    pub(super) p0: f64,
    /// Its weight, as it was taken.
    pub(super) w: f64,
}

impl Bet {
    pub(super) const NEW: Self = Self {
        wealth: 1.0,
        under: 0.0,
        rows: 0.0,
        held: 0.0,
        over: None,
        alike: 1.0,
    };

    /// `row` where the rows stand at the design effect `alike`. A bet on one
    /// number of cells says nothing of one on the other, and starts over.
    pub(super) fn row(&mut self, row: Row, alike: f64) {
        if row.far.is_some() != self.over.is_some() {
            *self = Self::NEW;
        }
        if self.rows == 0.0 {
            self.over = row.far.map(|_| 0.0);
            self.alike = alike;
        }
        self.held += row.w;
        let Row {
            side, far, u, p0, ..
        } = row;
        let f = if let (Some(over), Some(far)) = (self.over, far) {
            let q = p0.min(1.0 - p0);
            // The cells the row may be in: one, or those an edge it is at parts.
            let under = side.is_le() && far.is_le();
            let past = side.is_ge() && far.is_ge();
            let middle = !(side == far && side.is_ne());
            let (mut f, mut of) = (f64::INFINITY, 0.0);
            let between = (self.rows - self.under - over).max(0.0);
            let cells = [
                (under, self.under, q),
                (middle, between, 1.0 - 2.0 * q),
                (past, over, q),
            ];
            for (may, held, p) in cells {
                if may {
                    f = f.min((held + p) / (self.rows + 1.0) / p);
                    of += p;
                }
            }
            self.under += if under { u * q / of } else { 0.0 };
            self.over = Some(over + if past { u * q / of } else { 0.0 });
            f
        } else {
            let p = (self.under + p0) / (self.rows + 1.0);
            let (under, over) = (p / p0, (1.0 - p) / (1.0 - p0));
            let (f, hit) = match side {
                Ordering::Less => (under, 1.0),
                Ordering::Greater => (over, 0.0),
                Ordering::Equal => (under.min(over), p0),
            };
            self.under += u * hit;
            f
        };
        let step = 1.0 + u * (f - 1.0);
        self.wealth *= if self.alike > 1.0 {
            libm::pow(step, 1.0 / self.alike)
        } else {
            step
        };
        self.rows += u;
        if self.wealth < 1.0 {
            *self = Self::NEW;
        }
    }

    /// Whether a restored bet is one this build writes.
    pub(super) fn has_shape(&self) -> bool {
        let over = self.over.unwrap_or(0.0);
        self.wealth >= 1.0
            && self.under >= 0.0
            && over >= 0.0
            && self.rows * (1.0 + 1e-9) >= self.under + over
            && self.held >= 0.0
            && self.alike >= 1.0
            && (self.wealth + self.rows + self.held + self.alike).is_finite()
    }
}

/// The sums `D` is read from (the module docs).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct Blocks {
    /// Where the open block's first row was learned: a row predicted before it
    /// is of that block. `None` before any row that came with its places.
    until: Option<Stamp>,
    /// `Σ z`, `Σ z²` and `Σ u² p₀ (1 − p₀)` over the open block.
    z: f64,
    zz: f64,
    alone: f64,
    /// `Σ ((Σ z)² − Σ z²)` and `Σ u² p₀ (1 − p₀)` over the blocks that have
    /// closed, decayed as the store's rows are.
    across: f64,
    within: f64,
}

impl Blocks {
    #[inline]
    pub(super) fn age(&mut self, lam: f64) {
        self.across *= lam;
        self.within *= lam;
    }

    /// `D` before a row that was predicted and learned at `places`, on `side`
    /// of the prediction at the stake `u`; then the row is counted. Without
    /// places the row was learned from where it sits.
    pub(super) fn row(
        &mut self,
        places: Option<(Stamp, Stamp)>,
        side: Ordering,
        u: f64,
        p0: f64,
    ) -> f64 {
        let joins = match (places, self.until) {
            // No row of this stream waits: each is a block of its own.
            (None, None) => return 1.0,
            (Some((at, _)), Some(until)) => at.cmp_span(until, 0.0) == Ordering::Less,
            _ => false,
        };
        if !joins {
            self.across += self.z * self.z - self.zz;
            self.within += self.alone;
            (self.z, self.zz, self.alone) = (0.0, 0.0, 0.0);
            self.until = places.map(|(_, learned)| learned);
        }
        let over = self.across + (self.z * self.z - self.zz);
        let of = self.within + self.alone;
        let d = if of >= f64::MIN_POSITIVE {
            (1.0 + over / of).max(1.0)
        } else {
            1.0
        };
        let z = match side {
            Ordering::Less => u * (1.0 - p0),
            Ordering::Greater => -u * p0,
            Ordering::Equal => 0.0,
        };
        self.z += z;
        self.zz += z * z;
        if side.is_ne() {
            self.alone += u * u * p0 * (1.0 - p0);
        }
        d
    }

    /// Whether restored sums are ones this build writes.
    pub(super) fn has_shape(&self) -> bool {
        self.until.is_none_or(Stamp::is_finite)
            && self.zz >= 0.0
            && self.alone >= 0.0
            && self.within >= 0.0
            && (self.z + self.zz + self.alone + self.across + self.within).is_finite()
    }

    /// The bits of all of it.
    #[cfg(test)]
    pub(super) fn bits(&self) -> [u64; 5] {
        [self.z, self.zz, self.alone, self.across, self.within].map(f64::to_bits)
    }
}

#[cfg(test)]
#[path = "quantile_bet_tests.rs"]
mod tests;
