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
//! The third cell is what sees a level left behind on its long side at once.
//! The 0.9 quantile of a target that has fallen has every row under it, for the
//! 0.9 that are there while it is right: a row says little, and a bet on the
//! side alone took hundreds. All of them are under the 0.1 quantile too, for
//! 0.1. Where the middle holds less than one row, `(1 − 2q) m < 1`, as at the
//! median, the row is of two cells, by its side of the prediction alone. So
//! too where the store cannot say where `g` is: it holds values further out
//! than its buckets reach at the last of them, and with many rows within a
//! millionth of the prediction that is where all the others are
//! ([`crate::stats::LevelSketch::places`]).
//!
//! **Two bets.** A level that is left behind slowly is seen by the side sooner
//! than by the cells. The first row in a cell that none of `c` rows was in
//! costs a bet the factor `1/(c + 1)` (below). At a tail two of the three cells
//! are rare and one of the two sides is, and while a level lags by little the
//! rows of either cell are few: a bet on the cells pays twice, falls under 1
//! and begins again, over and over, where one on the sides pays once and gains
//! on the rows of the other. So there are two ([`Bets`]), of wealth `W₂` on the
//! two sides of the prediction and `W₃` on the three cells, and the level is
//! let go at
//!
//! ```text
//! (W₂ + W₃)/2 > n/α
//! ```
//!
//! Half of the stake on each is a bet as fair as either, so the bound is that
//! of one bet at the whole of `α`; and as the mean is at least half of the
//! greater, it is won no later than by either held to `2n/α`. A row of two
//! cells is taken by the bet on three as by the one on two, at its factor,
//! which is as fair to it: where no row has a third cell the two are one bet,
//! and the bound is that bet's.
//!
//! What is won is won against the level, so both start over with the store that
//! let go: the other's wealth was against the level that went, and would let go
//! of the next for it. A bet that falls under 1 starts over alone: the one on
//! three cells would take what the other had seen of a drift with it.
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
//! A bet starts over at `W = 1` wherever `W` is less, so a change is met
//! without the stake lost before it. Then `W` is at most the sum of the bets
//! begun at every row so far, which after `t` rows is `t` in expectation, and
//! so is the mean of two such sums. So the chance that `(W₂ + W₃)/2` has
//! passed `n/α` by then is at most `α t/n` (Ville's
//! inequality; Shiryaev and Roberts's sum): read at every row, it is wrong at
//! most `α` = 0.05 times in as many rows as the fit holds, for rows whose
//! cells do not depend on the rows before them.
//!
//! A row learned late is held against the level that stands as it is learned,
//! which is the one a win lets go.
//!
//! **Rows that say one thing.** Targets learned late are predicted together:
//! every row predicted before the first of them was known is off by what
//! happened since, and they fall on one side in a run, at a level that is
//! right. Counted as so many rows, each run wins the bet. How many of them
//! say what one alone would is read off them. A block is the rows predicted
//! before the block's first row was learned, so what makes rows in flight
//! together alike is inside a block. What a block shares with the one before
//! it is not counted, so the bound is for independent rows and for those alike
//! within whole blocks alone. Runs of 40 rows learned 40 later lie across two
//! blocks, and a level that is right was let go 0.10 to 0.42 times in as many
//! rows as the fit holds; at a wait of 5 and noise that keeps 0.95 of its last
//! value, 4 to 7 times. With
//! `z = u (1{e < 0} − c)` over the rows that are not at the prediction,
//!
//! ```text
//! D = max(1, 1 + Σ over blocks ((Σ z)² − Σ z²) / Σ over rows u² p₀ (1 − p₀))
//! ```
//!
//! the design effect of a sample of clusters: the variance of the sum of the
//! rows' sides over what it would be if none said anything of another. `c` is
//! the share of rows under the prediction so far,
//!
//! ```text
//! c = (H + p₀)/(U + 1),   H = Σ u 1{e < 0},  U = Σ u   over the blocks closed
//! ```
//!
//! read as a block opens and kept for it. About `p₀` itself the rows of a level
//! that lags would all seem alike: more than `p₀` of them are under it in every
//! block, so any two of a block agree, and independent rows came to a `D` of
//! 2.6 to 5.7 on a slow drift, which held back the bet when it was the level
//! that was wrong. What rows have in common with all the others is the level's;
//! what they have in common with those of their block alone is theirs. The 1 is
//! a row at the level's own chance, so that `c` is `p₀` until a block has
//! closed and never 0 or 1. The rows are measured against `p₀ (1 − p₀)` and not
//! `c (1 − c)`, which nears 0 where they are nearly all on one side. So with
//! `m` rows a block
//!
//! ```text
//! D ≤ 1 + (m − 1) max(c, 1 − c)²/(p₀ (1 − p₀))
//! ```
//!
//! The sums over the blocks that have closed decay as the store's rows do, and a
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
//! The power is the `libm` crate's and not the platform's, for its discrete
//! outcome: the wealth is held to a bound, and on one side of it the rows are
//! let go and on the other they are not, so a last bit there would part two
//! platforms' predictions for good.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use crate::Stamp;

/// The two bets against the level served, that a row falls on its side of the
/// prediction and in its cell of three.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(super) struct Bets {
    pub(super) two: Bet,
    pub(super) three: Bet,
}

impl Default for Bets {
    fn default() -> Self {
        Self::NEW
    }
}

impl Bets {
    pub(super) const NEW: Self = Self {
        two: Bet::NEW,
        three: Bet {
            over: Some(0.0),
            ..Bet::NEW
        },
    };

    /// `row` where the rows stand at the design effect `alike`.
    pub(super) fn row(&mut self, row: Row, alike: f64) {
        let side = self.two.on_sides(&row);
        let cell = match row.far {
            Some(far) => self.three.on_cells(&row, far),
            None => side,
        };
        self.two.takes(&row, alike);
        self.three.takes(&row, alike);
        // One power where the two bets are one.
        let one = cell.to_bits() == side.to_bits() && self.three.alike == self.two.alike;
        let step = self.two.step(side, row.u);
        self.two.wins(step);
        let step = if one {
            step
        } else {
            self.three.step(cell, row.u)
        };
        self.three.wins(step);
    }

    #[inline]
    pub(super) fn age(&mut self, lam: f64) {
        self.two.held *= lam;
        self.three.held *= lam;
    }

    /// What half of the stake on each has come to.
    #[inline]
    pub(super) fn wealth(&self) -> f64 {
        0.5 * (self.two.wealth + self.three.wealth)
    }

    /// The weight of the rows that say the most against the level, those of the
    /// bet that has won the more.
    pub(super) fn held(&self) -> f64 {
        if self.three.wealth > self.two.wealth {
            self.three.held
        } else {
            self.two.held
        }
    }

    /// Whether restored bets are ones this build writes.
    pub(super) fn has_shape(&self) -> bool {
        self.two.has_shape()
            && self.three.has_shape()
            && self.two.over.is_none()
            && self.three.over.is_some()
    }

    /// The bits of all of it.
    #[cfg(test)]
    pub(super) fn bits(&self) -> [u64; 12] {
        let of = |b: &Bet| {
            [
                b.wealth,
                b.under,
                b.rows,
                b.held,
                b.over.unwrap_or(-1.0),
                b.alike,
            ]
            .map(f64::to_bits)
        };
        std::array::from_fn(|i| of(if i < 6 { &self.two } else { &self.three })[i % 6])
    }
}

/// A bet against the level served.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(super) struct Bet {
    /// `W`, at least 1.
    pub(super) wealth: f64,
    /// `h` of the cell under.
    pub(super) under: f64,
    /// `c`, all of the rows since it began that were in its cells.
    pub(super) rows: f64,
    /// The decayed weight of the rows since it began, each at the weight it was
    /// taken at.
    pub(super) held: f64,
    /// `h` of the cell over, `None` where the bet is on two cells.
    pub(super) over: Option<f64>,
    /// `D` as the bet began.
    pub(super) alike: f64,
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

    /// One bet alone at `row`, by the cells it is on.
    #[cfg(test)]
    pub(super) fn row(&mut self, row: Row, alike: f64) {
        let f = match (self.over, row.far) {
            (Some(_), Some(far)) => self.on_cells(&row, far),
            _ => self.on_sides(&row),
        };
        self.takes(&row, alike);
        self.wins(self.step(f, row.u));
    }

    /// The factor of a row by its side of the prediction, which is counted.
    fn on_sides(&mut self, &Row { side, u, p0, .. }: &Row) -> f64 {
        let p = (self.under + p0) / (self.rows + 1.0);
        let (under, over) = (p / p0, (1.0 - p) / (1.0 - p0));
        let (f, hit) = match side {
            Ordering::Less => (under, 1.0),
            Ordering::Greater => (over, 0.0),
            Ordering::Equal => (under.min(over), p0),
        };
        self.under += u * hit;
        self.rows += u;
        f
    }

    /// The factor of a row by its cell of three, `far` its side of the point at
    /// the mirrored rank. The row is counted.
    fn on_cells(&mut self, &Row { side, u, p0, .. }: &Row, far: Ordering) -> f64 {
        let q = p0.min(1.0 - p0);
        // The cells the row may be in: one, or those an edge it is at parts.
        let under = side.is_le() && far.is_le();
        let past = side.is_ge() && far.is_ge();
        let middle = !(side == far && side.is_ne());
        let over = self.over.unwrap_or(0.0);
        let between = (self.rows - self.under - over).max(0.0);
        let cells = [
            (under, self.under, q),
            (middle, between, 1.0 - 2.0 * q),
            (past, over, q),
        ];
        let (mut f, mut of) = (f64::INFINITY, 0.0);
        for (may, held, p) in cells {
            if may {
                f = f.min((held + p) / (self.rows + 1.0) / p);
                of += p;
            }
        }
        self.under += if under { u * q / of } else { 0.0 };
        self.over = Some(over + if past { u * q / of } else { 0.0 });
        self.rows += u;
        f
    }

    /// The row's weight is the bet's, which begins where the rows stand at the
    /// design effect `alike`.
    fn takes(&mut self, row: &Row, alike: f64) {
        if self.held == 0.0 {
            self.alike = alike;
        }
        self.held += row.w;
    }

    /// What a factor `f` at the stake `u` multiplies the wealth by.
    fn step(&self, f: f64, u: f64) -> f64 {
        let step = 1.0 + u * (f - 1.0);
        if self.alike > 1.0 {
            libm::pow(step, 1.0 / self.alike)
        } else {
            step
        }
    }

    fn wins(&mut self, step: f64) {
        self.wealth *= step;
        if self.wealth < 1.0 {
            *self = Self {
                over: self.over.map(|_| 0.0),
                ..Self::NEW
            };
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
    /// `Σ u 1{e < 0}` and `Σ u` over the open block.
    under: f64,
    staked: f64,
    /// `H` and `U`, the same over the blocks that have closed, decayed.
    all_under: f64,
    all_staked: f64,
    /// `c` of the open block.
    centre: f64,
}

impl Blocks {
    #[inline]
    pub(super) fn age(&mut self, lam: f64) {
        self.across *= lam;
        self.within *= lam;
        self.all_under *= lam;
        self.all_staked *= lam;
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
            self.all_under += self.under;
            self.all_staked += self.staked;
            (self.z, self.zz, self.alone) = (0.0, 0.0, 0.0);
            (self.under, self.staked) = (0.0, 0.0);
            self.centre = (self.all_under + p0) / (self.all_staked + 1.0);
            self.until = places.map(|(_, learned)| learned);
        }
        let over = self.across + (self.z * self.z - self.zz);
        let of = self.within + self.alone;
        let d = if of >= f64::MIN_POSITIVE {
            (1.0 + over / of).max(1.0)
        } else {
            1.0
        };
        if side.is_ne() {
            let hit = if side.is_lt() { 1.0 } else { 0.0 };
            let z = u * (hit - self.centre);
            self.z += z;
            self.zz += z * z;
            self.alone += u * u * p0 * (1.0 - p0);
            self.under += u * hit;
            self.staked += u;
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
            && self.under >= 0.0
            && self.staked >= self.under
            && self.all_under >= 0.0
            && self.all_staked >= self.all_under
            && (self.staked + self.all_staked).is_finite()
            && (0.0..=1.0).contains(&self.centre)
    }

    /// The bits of all of it.
    #[cfg(test)]
    pub(super) fn bits(&self) -> [u64; 10] {
        let open = [self.z, self.zz, self.alone, self.under, self.staked];
        let closed = [self.across, self.within, self.all_under, self.all_staked];
        std::array::from_fn(|i| match i {
            0..5 => open[i],
            5..9 => closed[i - 5],
            _ => self.centre,
        })
        .map(f64::to_bits)
    }
}

#[cfg(test)]
#[path = "quantile_bet_tests.rs"]
mod tests;
