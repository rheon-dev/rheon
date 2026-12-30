//! The level a quantile fit is served with (PLAN 889): what its own
//! residuals say its intercept is off by.
//!
//! **The condition.** A fit of the `τ`-quantile with an intercept solves
//! `F(0) = τ`, `F` the weighted distribution of its rows' residuals: the
//! subgradient condition of the check loss in the intercept. Neither step the
//! stream takes solves it exactly. A least-squares row fits the mean, and a
//! Newton row the check loss smoothed over a band. So the prediction served is
//! the fit's plus the constant that solves it for the residuals at the fit as
//! it stands, `Q_τ`.
//!
//! `Q_τ` is the weighted quantile averaged over the ranks within half a row of
//! `τ`, a row being `1/m` of the weight, and within as much as fits in
//! `[0, 1]` about it: `h = min(1/(2m), τ, 1 − τ)`. Rows of one weight give
//! what taking each at the midpoint of its weight and joining them by lines
//! does, the ends included. Joined by lines, rows of uneven weight do not
//! hold: past the midpoint of a heavy last row the line runs to the next one
//! out however little that one weighs, so one long forgotten sets the level at
//! a tail the rows do not reach. In a window a row counts by its weight there.
//!
//! **While the first rows are held** (`RefitBuf`, the rows the refit waits
//! for) the residuals are read exactly: every held row's at the fit as it
//! stands ([`held_level`]). The fit has seen those rows, so its residuals of
//! them are smaller than a new row's, by `1 − p/m` in expectation at `p`
//! coefficients: the level is divided by it, and there is none where `m` is
//! not past `p + 1`. It is shrunk by how surely they say it is not 0:
//!
//! ```text
//! d = F(0) − τ,   se² = τ(1 − τ)/m,   m = (Σ v)²/Σ v²
//! level = max(0, 1 − se²/d²) · Q_τ/(1 − p/m)
//! ```
//!
//! A fit at its level has `E[d²] = se²`, one off it by `δ` has `δ² + se²`, so
//! the factor is the share `δ²/(δ² + se²)` the best linear shrinkage keeps,
//! read off the one `d` there is: 0 within a standard error of the level and
//! continuous past it.
//!
//! **After them** the rows are gone, and a residual against the fit of its own
//! row is not one against the fit of today. To first order it is off by what
//! the fit has moved since, and all rows alike by what it moved at the
//! features' centre:
//!
//! ```text
//! ω ← ω + (b₀' − b₀) + (β' − β)·x̄        at each change of the fit
//! v = r + ω                               each row's, at its own ω
//! level = Q_τ(v) − ω
//! ```
//!
//! It is served whole where the store has held every row of the fit's. These
//! residuals are of rows the fit had not seen, and what each says of the level
//! is what the next row's error will be. Shrunk, a fit that is never within a
//! standard error of its level for long, as one of a short memory, was left
//! part of the way to it on every row, all on the mean's side, and 0.880 of
//! the targets lay under the 0.9 quantile at a half-life of 20 rows for 0.895.
//!
//! A fit saved without a store has learned rows, of the weight `U`, whose
//! residuals are gone. What it was served at when it was saved is all that is
//! left of them, a level of 0 at the `ω₀` of then, and the level of all its
//! rows is the two at their shares:
//!
//! ```text
//! level = (S (Q_τ(v) − ω) + U (ω₀ − ω))/(S + U),   S = Σ v over the store
//! ```
//!
//! A bet won against that level (below) lets the rows without residuals go, and
//! ages the store with them only where it is the greater share: until then what
//! was refuted is mostly their level, and the store's rows are the evidence.
//!
//! At `ω₀` and not at the fit as it stands: where one heavy row leaves too few
//! by Kish's size for a band, the next step is a least-squares one, and moves a
//! fit of the 0.99 quantile to the mean at once.
//!
//! There is no level where `ω` is itself within the window of ranks, half a
//! row to either side of `τ`.
//!
//! So [`LevelStore`] holds `v`, in a sketch, and a move of the fit moves the
//! point it is read at and no row. Without `ω` a fit that jumps is served its
//! own move twice, once in the coefficients and once in the residuals it left
//! behind, until they are forgotten. `x̄` is the features' decayed mean over the
//! rows as the store takes them.
//!
//! **How much of a row is taken.** A row far out misses its prediction by the
//! slopes' error there, which says nothing of the level. It is taken at the
//! weight `v = w φ`, `φ = min(1, 1/(s·d²))` of its own weight `w`, where `s·d²`
//! is its leverage ([`super::quantile_centre`]): whole within the fit's reach,
//! and past it at the weight at which the slopes' error is as large as the
//! noise. The centre, the store and the bet below take it at that one weight.
//!
//! **Where the level is wrong the rows are let go.** `ω` puts a residual right
//! for what the fit moved by, and not for why it did: the rows of a level the
//! target has left lie to one side of the ones it is at, and with no half-life
//! are never forgotten. What says so is the prediction served. While its level
//! is right, the next target is under it with the chance `p₀ = (τm + ½)/(m +
//! 1)`, that of a quantile read of `m` rows, whatever the noise. So the rows
//! are bet against that at the share `p̂ = (h + p₀)/(c + 1)` of those under it
//! since the bet began, `h` of `c`:
//!
//! ```text
//! f = p̂/p₀ under it,  (1 − p̂)/(1 − p₀) over it,  the smaller of the two at it
//! W ← W (1 + u (f − 1)),   u = v/max(top, v)
//! ```
//!
//! with `top` the heaviest weight a row the store holds was taken at.
//!
//! The stake is in proportion to that weight because nothing else is fair. The
//! level is the quantile of the rows at the weights the store takes them at, so
//! with `π(x)` the chance that a row at `x` is under it, what the level solves
//! is `E[v (π − p₀)] = 0`. A row moves the bet by
//!
//! ```text
//! E[u (f − 1)] = (p̂ − p₀)(1/p₀ + 1/(1 − p₀)) E[u (π − p₀)]
//! ```
//!
//! in expectation, which is 0 whatever `p̂` is and wherever the fit misses in
//! the features only where `u` is `v` times a constant. A store that took a row
//! whole and staked a part of it, or the other way round, let go of rows over
//! and over whose level was right, wherever the rows staked less lay to one
//! side.
//!
//! The bet starts over at `W = 1` wherever `W` is less, so a change is met
//! without the stake lost before it. Then `W` is at most the sum of the bets
//! begun at every row so far, which after `t` rows is `t` in expectation, so
//! the chance that it has passed `n/α` by then is at most `α t/n` (Ville's
//! inequality; Shiryaev and Roberts's sum): read at every row, it is wrong at
//! most `α` = 0.05 times in as many rows as the fit holds, for rows whose
//! sides do not depend on the rows before them. Noise that comes
//! in runs is to the bet a level that keeps moving, and the level follows it.
//! Past `n/α` all the rows held are aged until they weigh together what the
//! rows scored since the bet began do. Those rows are the evidence that the
//! level was wrong, and that is how much of it there is: a store emptied
//! instead served the next row's residual as the level after a false alarm.
//! Where the level did jump, the rows since it are the greater share within as
//! many again.
//!
//! A row at the prediction counts against the bet either way: a target with a
//! share of its rows at one value has its quantile there, and any share of
//! them may lie to the side `τ` says. "At" is within two buckets' width, as
//! the store knows no better.
//!
//! The sketch's buckets are 2.2% of a value's distance from 0 wide, so it
//! holds `v − origin`, and `origin` moves to `ω` once the two are further
//! apart than the residuals' median absolute deviation, each bucket's weight
//! spread over its width, as both reads take it. Only `ω − origin` is ever needed.

use std::cell::Cell;
use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use super::quantile_centre::Centre;
use crate::huber_refit::{Rows, fitted, kish_of_weights, side_anchors, weighted_mean_between};
use crate::solve::dot_aug_inline;
use crate::stats::LevelSketch;

/// The share of the held rows' level served, `max(0, 1 − se²/d²)` with `se² =
/// τ(1 − τ)/m`, `per_row` being `1/m`.
fn kept(d: f64, tau: f64, per_row: f64) -> f64 {
    let (d2, se2) = (d * d, tau * (1.0 - tau) * per_row);
    if d2 > se2 { 1.0 - se2 / d2 } else { 0.0 }
}

/// What `p` coefficients fitted to rows of Kish's size `m` shrink their
/// residuals by, undone: `1/(1 − p/m)`, and `None` where `m` is not past
/// `p + 1`.
fn unshrunk(p: usize, m: f64) -> Option<f64> {
    let p = p as f64;
    (m > p + 1.0).then_some(1.0 / (1.0 - p / m))
}

/// The share of the heaviest row's weight up to which a row is left out of a
/// read of the rows held, and the least a store is aged by at once.
const FORGOTTEN: f64 = 1.0 / (1u64 << 40) as f64;

/// The residuals of a refit's rows, kept from row to row for as long as the
/// coefficients stand: working space, no state.
#[derive(Debug, Clone, Default)]
pub(super) struct HeldResiduals {
    b: Vec<f64>,
    r: Vec<f64>,
}

impl HeldResiduals {
    /// Those of `rows` at `b`, of which only the rows since the last call are
    /// new where `b` is the same.
    pub(super) fn update(&mut self, rows: &Rows<'_>, b: &[f64], intercept: bool) {
        if self.b != b || self.r.len() > rows.len() {
            self.r.clear();
            self.b.clear();
            self.b.extend_from_slice(b);
        }
        let from = self.r.len();
        let new = |i| rows.y(i) - dot_aug_inline(b, rows.x(i), intercept);
        self.r.extend((from..rows.len()).map(new));
    }

    /// The residuals, where they are of these rows at `b`.
    pub(super) fn of(&self, rows: &Rows<'_>, b: &[f64]) -> Option<&[f64]> {
        (self.r.len() == rows.len() && self.b == b).then_some(&self.r)
    }
}

/// The working space of a read of the rows held.
#[derive(Default)]
struct HeldRead {
    r: Vec<f64>,
    v: Vec<f64>,
    between: Vec<(u64, f64)>,
    kept: Vec<(f64, f64)>,
    sides: [Side; 2],
}

thread_local! {
    static READ: Cell<Option<Box<HeldRead>>> = const { Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// The reads on this thread whose weights were taken in units of the
    /// heaviest.
    static RESCALED: Cell<usize> = const { Cell::new(0) };
    /// The values on this thread whose neighbours were read for their spread.
    static SPREAD_ASKED: Cell<usize> = const { Cell::new(0) };
    /// The distances [`apart`] has asked the weight within, on this thread.
    static REACHES_ASKED: Cell<usize> = const { Cell::new(0) };
}

/// The level of the rows a refit holds, at the coefficients `b` (the module
/// docs), `known` their residuals where they are kept: 0 where they are no
/// fit.
pub(super) fn held_level(
    rows: &Rows<'_>,
    b: &[f64],
    known: Option<&[f64]>,
    intercept: bool,
    tau: f64,
) -> f64 {
    crate::scratch::lend(&READ, |read| {
        held_level_in(read, rows, b, known, intercept, tau)
    })
}

fn held_level_in(
    read: &mut HeldRead,
    rows: &Rows<'_>,
    b: &[f64],
    known: Option<&[f64]>,
    intercept: bool,
    tau: f64,
) -> f64 {
    let HeldRead {
        r,
        v,
        between,
        kept: kept_buf,
        sides,
    } = read;
    r.clear();
    v.clear();
    r.reserve(rows.len());
    v.reserve(rows.len());
    let mut at = rows.len();
    let (mut heaviest, mut total, mut squares, mut finite) = (0.0, 0.0, 0.0, true);
    rows.each_decayed(|x, y, w| {
        at -= 1;
        // Rows forgotten to the rounding cost a pass each and move nothing.
        if w > heaviest * FORGOTTEN {
            heaviest = f64::max(heaviest, w);
            let e = known.map_or_else(|| y - dot_aug_inline(b, x, intercept), |r| r[at]);
            finite &= e.is_finite();
            r.push(e);
            v.push(w);
            total += w;
            squares += w * w;
        }
    });
    if squares < 1e-200 {
        // Weights whose squares leave the doubles' range, in units of one.
        #[cfg(test)]
        RESCALED.with(|n| n.set(n.get() + 1));
        v.iter_mut().for_each(|v| *v /= heaviest);
        (total, squares) = v.iter().fold((0.0, 0.0), |s, v| (s.0 + v, s.1 + v * v));
        heaviest = 1.0;
    }
    let m = total * total / squares;
    let Some(scale) = unshrunk(b.len(), m).filter(|_| finite) else {
        return 0.0;
    };
    let (under, over) = either_side_of_0(r, v, total / m, heaviest, kept_buf, sides);
    let total = under + over;
    let d = ((1.0 - tau) * under - tau * over) / total;
    let share = kept(d, tau, 1.0 / m);
    if share <= 0.0 {
        return 0.0;
    }
    // From the end the quantile is on, so that the mirrored rows at `1 - tau`
    // give the negated bits. The row spread about 0 may put `d` past its error
    // while the window still holds 0: a mean on `d`'s own side is no level.
    let q = if d > 0.0 {
        window_mean(between, r, v, total, tau, 1.0 / m).min(0.0)
    } else {
        r.iter_mut().for_each(|r| *r = -*r);
        -window_mean(between, r, v, total, 1.0 - tau, 1.0 / m).min(0.0)
    };
    share * scale * q
}

/// The weight of `r` on either side of 0, each value's spread evenly to
/// either side of it as far as half of `g`, the mean distance of the nearest
/// `1/m` of the weight, `row`, at other values. Counted whole, the
/// value nearest 0 would go from side to side on its rounding, and a Newton
/// step held at a row's own residual leaves that row at 0.
///
/// At equal weights `g` is the distance of the nearest other value, and the
/// value nearest 0 is the only one spread across it: any other, at `x` from
/// 0, has that one within `2|x|`. At uneven ones a row counts in `g` by its
/// weight, so one long forgotten beside a heavy one does not set how far that
/// one is spread.
///
/// Rows at exactly one value are one value, and no distance of 0 is counted: a
/// row held twice is off its fit by the same bits, and as its own neighbour it
/// would be a point again. Two rows an ulp apart are neighbours, so there `g`
/// jumps as the residuals meet.
fn either_side_of_0(
    r: &[f64],
    v: &[f64],
    row: f64,
    heaviest: f64,
    kept: &mut Vec<(f64, f64)>,
    sides: &mut [Side; 2],
) -> (f64, f64) {
    // A value with a row's weight nearer 0 than it is has that weight within
    // twice its own distance, and is whole on its side. Around the rest, three
    // times the radius that holds a row's weight beside any one value's does.
    let mut most = heaviest;
    loop {
        let reach = 3.0 * radius(r, v, row + most, kept);
        let (mut at_0, mut whole) = (0.0, [0.0; 2]);
        sides[0].clear();
        sides[1].clear();
        for (&r, &v) in r.iter().zip(v) {
            // Added on every row, as 0 where it is not whole there: which side
            // the next residual is on is a coin's toss to a branch.
            let far = r.abs() > reach;
            whole[0] += if far && r <= 0.0 { v } else { 0.0 };
            whole[1] += if far && r > 0.0 { v } else { 0.0 };
            if far {
                continue;
            }
            let side = usize::from(r > 0.0);
            if r == 0.0 {
                at_0 += v;
            } else if v > 0.0 {
                sides[side].rows.push((r.abs(), v));
            }
        }
        let one = f64::max(sides[0].sum(), sides[1].sum()).max(at_0);
        // Rows at one value may hold more than any row does.
        if one > most {
            most = one;
            continue;
        }
        return spread(sides, at_0, whole, row);
    }
}

/// The weight on either side of 0 of `whole`, of `at_0` and of the values
/// around it ([`either_side_of_0`]).
fn spread(sides: &[Side; 2], at_0: f64, whole: [f64; 2], row: f64) -> (f64, f64) {
    let mut sum = [whole[0] + 0.5 * at_0, whole[1] + 0.5 * at_0];
    let (mut at, mut seen) = ([0, 0], at_0);
    // From 0 out and two at one distance together, so that the negated values
    // add up in the same order.
    loop {
        let next = [0, 1].map(|s| sides[s].rows.get(at[s]).map_or(f64::INFINITY, |e| e.0));
        let x = next[0].min(next[1]);
        if x == f64::INFINITY {
            return (sum[0], sum[1]);
        }
        let (mut near, mut far) = ([0.0; 2], [0.0; 2]);
        for s in [0, 1] {
            if next[s] == x {
                let w = sides[s].rows[at[s]].1;
                let past = if seen < row {
                    apart(&sides[s], &sides[1 - s], at_0, at[s], row)
                        .map_or(0.0, |g| (0.5 - x / g).max(0.0))
                } else {
                    0.0
                };
                (near[s], far[1 - s]) = (w * (1.0 - past), w * past);
                at[s] += 1;
            }
        }
        for s in [0, 1] {
            sum[s] += near[s] + far[s];
        }
        seen += (near[0] + far[1]) + (near[1] + far[0]);
    }
}

/// The values on one side of 0 by their distance from it, each once.
#[derive(Default)]
struct Side {
    rows: Vec<(f64, f64)>,
    /// `Σ v` and `Σ v|r|` over the values before each.
    before: Vec<(f64, f64)>,
}

impl Side {
    fn clear(&mut self) {
        self.rows.clear();
        self.before.clear();
    }

    /// Put the rows in order and sum them; the most weight at one value.
    fn sum(&mut self) -> f64 {
        self.rows.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        self.rows.dedup_by(|b, a| {
            let same = a.0 == b.0;
            a.1 += if same { b.1 } else { 0.0 };
            same
        });
        let (mut most, mut sum) = (0.0, (0.0, 0.0));
        self.before.reserve(self.rows.len() + 1);
        self.before.push(sum);
        for &(x, w) in &self.rows {
            most = f64::max(most, w);
            sum = (sum.0 + w, sum.1 + w * x);
            self.before.push(sum);
        }
        most
    }
}

/// The mean distance from the value `i` of `own` of the nearest `row` of the
/// weight at other values, or of all there is, where it reaches 0; `None`
/// where it does not, and where there is no other.
fn apart(own: &Side, other: &Side, at_0: f64, i: usize, row: f64) -> Option<f64> {
    #[cfg(test)]
    SPREAD_ASKED.with(|n| n.set(n.get() + 1));
    let x = own.rows[i].0;
    let (inner, outer) = (own.before[i], own.before[i + 1]);
    // The weight and its distances summed, over the values before `a` on this
    // side, at 0, and before `b` on the other side.
    let within = |a: usize, b: usize| {
        let (a, b) = (own.before[a], other.before[b]);
        let out = (a.0 - outer.0, (a.1 - outer.1) - x * (a.0 - outer.0));
        (
            inner.0 + out.0 + at_0 + b.0,
            (x * inner.0 - inner.1) + out.1 + x * at_0 + (x * b.0 + b.1),
        )
    };
    let under = |far: f64| {
        let a = own.rows.partition_point(|e| e.0 - x < far);
        (a, other.rows.partition_point(|e| e.0 + x < far))
    };
    let reaches = |far: f64| {
        #[cfg(test)]
        REACHES_ASKED.with(|n| n.set(n.get() + 1));
        let a = own.rows.partition_point(|e| e.0 - x <= far);
        let b = other.rows.partition_point(|e| e.0 + x <= far);
        within(a, b).0 >= row
    };
    // Nearer than 0 is, a row's weight is all on one side.
    if reaches(x) {
        return None;
    }
    // The first value on either side to bring the weight to `row`.
    let a = own
        .rows
        .partition_point(|e| !(e.0 - x > x && reaches(e.0 - x)));
    let b = other.rows.partition_point(|e| !reaches(e.0 + x));
    let far = f64::min(
        own.rows.get(a).map_or(f64::INFINITY, |e| e.0 - x),
        other.rows.get(b).map_or(f64::INFINITY, |e| e.0 + x),
    );
    let (a, b) = under(far);
    let (seen, sum) = within(a, b);
    if far < f64::INFINITY {
        return Some((sum + (row - seen) * far) / row);
    }
    (seen > 0.0).then_some(sum / seen)
}

#[cfg(test)]
thread_local! {
    /// The rows [`radius`] has kept on this thread: what a test reads to see
    /// that a row past the reach is passed over, which moves no value.
    static RADIUS_KEPT: Cell<u64> = const { Cell::new(0) };
}

/// How far from 0 the nearest `w` of the weight reaches, infinite where there
/// is less: those kept are the nearest so far, with no more of them than `w`
/// takes. The heaviest come first, as the newest.
fn radius(r: &[f64], v: &[f64], w: f64, kept: &mut Vec<(f64, f64)>) -> f64 {
    kept.clear();
    let mut held = 0.0;
    let mut most = f64::INFINITY;
    for (&r, &v) in r.iter().zip(v) {
        let size = r.abs();
        if size >= most || v <= 0.0 {
            continue;
        }
        let at = kept.partition_point(|e| e.0 <= size);
        #[cfg(test)]
        RADIUS_KEPT.with(|n| n.set(n.get() + 1));
        kept.insert(at, (size, v));
        held += v;
        while let Some(&(size, v)) = kept.last()
            && held >= w
        {
            most = size;
            if held - v < w {
                break;
            }
            held -= v;
            kept.pop();
        }
    }
    most
}

fn residuals(rows: &Rows<'_>, b: &[f64], intercept: bool) -> Vec<f64> {
    (0..rows.len())
        .map(|i| rows.y(i) - fitted(b, rows.x(i), intercept))
        .collect()
}

/// The weighted quantile of `r` averaged over the ranks `[p − h, p + h]`,
/// `h = min(per_row/2, p, 1 − p)`: a window one row of `1/per_row` wide. At
/// equal weights that is each value at the midpoint of its own weight and
/// linear between two; at others a value counts by its weight in the window,
/// however far off it is. 0 where no row has weight.
fn window_mean(
    e: &mut Vec<(u64, f64)>,
    r: &[f64],
    v: &[f64],
    total: f64,
    p: f64,
    per_row: f64,
) -> f64 {
    let h = (0.5 * per_row).min(p).min(1.0 - p);
    weighted_mean_between(e, r, v, total, (p - h) * total, (p + h) * total).unwrap_or(0.0)
}

/// One target's residuals once no row of it is held, each re-centred by what
/// the fit has moved since (the module docs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct LevelStore {
    /// `v − origin` of each row at its decayed weight.
    sketch: LevelSketch,
    /// `ω − origin`: where the fit as it stands is on the sketch.
    moved: f64,
    /// `Σ v²/(Σ v)²` over the rows' decayed weights, `1/m`: a decay does not
    /// move it. 1 while no row is held.
    per_row: f64,
    /// `x̄`, over every row learned.
    centre: Centre,
    /// The bet that the served level is not the target's.
    bet: Bet,
    /// The weight of the rows the fit has learned and the store never held.
    unread: f64,
    /// `ω₀ − origin`: where the fit of those rows was on the sketch.
    stood: f64,
    /// The heaviest weight a row held was taken at, aged as the rows are.
    top: f64,
}

/// What the bet against the level served has come to (the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct Bet {
    /// `W`, at least 1.
    wealth: f64,
    /// `h`, the rows under the prediction since it began.
    under: f64,
    /// `c`, all of them.
    rows: f64,
    /// Their decayed weight, each at the weight it was taken at.
    held: f64,
}

impl Bet {
    const NEW: Self = Self {
        wealth: 1.0,
        under: 0.0,
        rows: 0.0,
        held: 0.0,
    };

    /// A row on `side` of the prediction, at the stake `u`, where one is under
    /// it with the chance `p0`.
    fn row(&mut self, side: Ordering, u: f64, p0: f64) {
        let p = (self.under + p0) / (self.rows + 1.0);
        let (under, over) = (p / p0, (1.0 - p) / (1.0 - p0));
        let (f, hit) = match side {
            Ordering::Less => (under, 1.0),
            Ordering::Greater => (over, 0.0),
            Ordering::Equal => (under.min(over), p0),
        };
        self.wealth *= 1.0 + u * (f - 1.0);
        self.under += u * hit;
        self.rows += u;
        if self.wealth < 1.0 {
            *self = Self::NEW;
        }
    }
}

/// How often the rows of a level that is right are let go, at most, in as many
/// rows as the fit holds.
const FALSE_ALARM: f64 = 0.05;

impl LevelStore {
    /// Of no row, of `k` features.
    pub(super) fn new(k: usize) -> Self {
        Self {
            sketch: LevelSketch::new(1.0, 1.0),
            moved: 0.0,
            per_row: 1.0,
            centre: Centre::new(k),
            bet: Bet::NEW,
            unread: 0.0,
            stood: 0.0,
            top: 0.0,
        }
    }

    /// A fit saved without a store goes on with none of its rows' residuals,
    /// `w` their weight.
    pub(super) fn lacks(&mut self, w: f64) {
        self.unread = w;
        self.stood = self.moved;
    }

    pub(super) fn centre(&self) -> &Centre {
        &self.centre
    }

    pub(super) fn centre_mut(&mut self) -> &mut Centre {
        &mut self.centre
    }

    /// The residuals held become those of [`Self::of`].
    pub(super) fn rebuild(&mut self, rows: &Rows<'_>, b: &[f64], intercept: bool) {
        let centre = std::mem::replace(&mut self.centre, Centre::new(0));
        *self = Self {
            centre,
            ..Self::of(rows, b, intercept)
        };
    }

    /// The store of the rows let go, at the coefficients `b` that stand: each
    /// row's residual, divided by `1 − p/m` as [`held_level`] divides its
    /// level, and as it is where `m` is not past `p + 1`. Empty where `b` is
    /// no fit, or none.
    fn of(rows: &Rows<'_>, b: &[f64], intercept: bool) -> Self {
        if b.is_empty() {
            return Self::new(0);
        }
        let v = rows.decayed_weights();
        let m = kish_of_weights(&v);
        let mut r = residuals(rows, b, intercept);
        let scale = unshrunk(b.len(), m).unwrap_or(1.0);
        r.iter_mut().for_each(|r| *r *= scale);
        if !(m > 0.0 && r.iter().all(|r| r.is_finite())) {
            return Self::new(0);
        }
        let (neg, pos) = side_anchors(&r, &v);
        let mut sketch = LevelSketch::new(neg, pos);
        sketch.reserve_for(&r);
        for (&r, &v) in r.iter().zip(&v) {
            sketch.add(r, v);
        }
        Self {
            sketch,
            per_row: 1.0 / m,
            top: v.iter().copied().fold(0.0, f64::max),
            ..Self::new(0)
        }
    }

    #[inline]
    pub(super) fn age(&mut self, lam: f64) {
        self.sketch.age(lam);
        self.unread *= lam;
        if self.unread == 0.0 {
            self.stood = 0.0;
        }
        self.bet.held *= lam;
        self.top *= lam;
    }

    /// A row's residual `r` against the fit it was predicted with, at the
    /// weight `w` it is taken at ([`Centre::update`]), the rows before it aged.
    #[inline]
    pub(super) fn add(&mut self, r: f64, w: f64) {
        let v = r + self.moved;
        if !(v.is_finite() && w > 0.0 && w.is_finite()) {
            return;
        }
        let share = w / (self.sketch.weight() + w);
        let old = 1.0 - share;
        self.per_row = old * old * self.per_row + share * share;
        self.sketch.add(v, w);
        self.top = self.top.max(w);
    }

    /// A row taken at the weight `w` was `r` over the prediction served at the
    /// level `level`, of a fit that has learned `n` rows by Kish's size: the
    /// bet against that level goes on, and past its bound the rows before it
    /// weigh together what its own do (the module docs). The rows before this
    /// one aged, and called before [`Self::add`].
    pub(super) fn score(&mut self, (r, w): (f64, f64), level: f64, tau: f64, n: f64) {
        let held = self.sketch.weight();
        if !(r.is_finite() && w > 0.0 && w.is_finite() && held > 0.0) {
            return;
        }
        let m = 1.0 / self.per_row;
        // The rank a level is read at is half a row from either end at least.
        let rank = (tau * m).min(m - 0.5).max(0.5);
        let p0 = (rank + 0.5) / (m + 1.0);
        let at = level + self.moved;
        let near = LevelSketch::TWO_BUCKETS * f64::max(at.abs(), (at + r).abs());
        let side = if r.abs() <= near {
            Ordering::Equal
        } else {
            r.total_cmp(&0.0)
        };
        self.bet.held += w;
        self.bet.row(side, w / self.top.max(w), p0);
        if self.bet.wealth * FALSE_ALARM > n {
            // The level refuted is the rows' whose share of it is the greater.
            if held >= self.unread && self.bet.held < held {
                let to = (self.bet.held / held).max(FORGOTTEN);
                self.sketch.age(to);
                self.top *= to;
            }
            self.unread = 0.0;
            self.stood = 0.0;
            self.bet = Bet::NEW;
        }
    }

    /// The fit has moved by `by` at the features' centre: `ω` moves with it,
    /// and `origin` to it once they are further apart than the residuals'
    /// median absolute deviation `mad`, or at once where there is none.
    pub(super) fn follow(&mut self, by: f64, mad: Option<f64>) {
        let to = self.moved + by;
        if !to.is_finite() {
            return;
        }
        self.moved = to;
        if to.abs() > mad.unwrap_or(0.0) {
            self.sketch.shift(-to);
            self.moved = 0.0;
            if self.unread > 0.0 {
                self.stood -= to;
            }
        }
    }

    /// The level at the fit as it stands.
    #[inline]
    pub(super) fn level(&self, tau: f64) -> f64 {
        let half = (0.5 * self.per_row).min(tau).min(1.0 - tau);
        let read = self.read();
        let own = self.sketch.off(self.moved, tau, self.per_row, |d| {
            if d.abs() > half { read } else { 0.0 }
        });
        if read < 1.0 {
            own + (1.0 - read) * (self.stood - self.moved)
        } else {
            own
        }
    }

    /// The share of the fit's rows, by weight, that the store holds or held.
    #[inline]
    fn read(&self) -> f64 {
        if self.unread > 0.0 {
            let held = self.sketch.weight();
            held / (held + self.unread)
        } else {
            1.0
        }
    }

    #[cfg(test)]
    pub(super) fn held(&self) -> f64 {
        self.sketch.weight()
    }

    #[cfg(test)]
    pub(super) fn bet_held(&self) -> f64 {
        self.bet.held
    }

    /// The bits of all that a row moves but its sketch, which a move of the fit
    /// may shift, and the centre.
    #[cfg(test)]
    pub(super) fn but_where_it_is_read(&self) -> [u64; 7] {
        let Bet {
            wealth,
            under,
            rows,
            held,
        } = self.bet;
        [
            self.per_row,
            self.top,
            self.unread,
            wealth,
            under,
            rows,
            held,
        ]
        .map(f64::to_bits)
    }

    /// Whether a restored store is one this build writes, of a fit of `k`
    /// features.
    pub(super) fn has_shape(&self, k: usize) -> bool {
        self.sketch.has_shape()
            && self.centre.has_shape(k)
            && self.moved.is_finite()
            && self.unread >= 0.0
            && self.unread.is_finite()
            && self.stood.is_finite()
            && self.top >= 0.0
            && self.top.is_finite()
            && self.per_row > 0.0
            && self.per_row <= 1.0 + 1e-9
            && self.bet.wealth >= 1.0
            && self.bet.under >= 0.0
            && self.bet.rows >= self.bet.under
            && self.bet.held >= 0.0
            && (self.bet.wealth + self.bet.rows + self.bet.held).is_finite()
    }

    pub(super) fn held_bytes(&self) -> u64 {
        let own = std::mem::size_of::<Self>() - std::mem::size_of::<LevelSketch>();
        let centre = self.centre.held_bytes();
        self.sketch.held_bytes() + (own + centre) as u64
    }
}

#[cfg(test)]
#[path = "quantile_level_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "quantile_level_read_tests.rs"]
mod read_tests;

#[cfg(test)]
#[path = "quantile_level_store_tests.rs"]
#[cfg(test)]
mod store_tests;

#[cfg(test)]
#[path = "quantile_level_change_tests.rs"]
mod change_tests;
