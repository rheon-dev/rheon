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
//! It is served whole. These residuals are of rows the fit had not seen, and
//! what each says of the level is what the next row's error will be: shrunk,
//! a fit that is never within a standard error of its level for long, as one
//! of a short memory, was left part of the way to it on every row, all on the
//! mean's side, and 0.880 of the targets lay under the 0.9 quantile at a
//! half-life of 20 rows for 0.895. There is no level where `ω` is itself
//! within the window of ranks, half a row to either side of `τ`.
//!
//! So [`LevelStore`] holds `v`, in a sketch, and a move of the fit moves the
//! point it is read at and no row. Without `ω` a fit that jumps is served its
//! own move twice, once in the coefficients and once in the residuals it left
//! behind, until they are forgotten.
//!
//! **Where the fit is going somewhere the rows are let go faster.** `ω` puts a
//! residual right for what the fit moved by, and not for why it did: the rows
//! scored on the way to a new level or slope lie to one side of it, as the fit
//! trailed them. A decay forgets them in half-lives, and none never does. So at
//! each solve, `δ` its step at the centre and in each slope and `a` the share
//! of the store's weight learned since the one before,
//!
//! ```text
//! ‖δ‖² = δ₀² + Σ δᵢ² var(xᵢ)              a step's size at a typical row
//! s ← s + a (δ − s)                        the mean step over the rows held
//! q ← (1 − a)² q + a² ‖δ‖²                 ‖s‖² of steps that are independent
//! x = √max(0, ‖s‖² − 4q) · κ √m / σ,       κ = φ(Φ⁻¹(τ))/√(τ(1 − τ))
//! ```
//!
//! and every row held is weighed by `1/(1 + x)` of what it was. A fit at rest
//! steps about it at random, so `‖s‖²` is near `q` and nothing fades; `n`
//! equal steps one way make it `nq`, so the fifth is the first to count. (The
//! statistic is the ratio of the two, valid at any number of rows.) `σ/(κ √m)`
//! is the level's own standard error at normal errors, so a row has lost a
//! factor `e` once the fit has gone one of them since it was scored: the bias
//! of the rows left behind is kept to the noise of those that are not. `1/(1 +
//! x)` and not `exp(−x)` leaves no math library's bits in the state.
//!
//! The sketch's buckets are 2.2% of a value's distance from 0 wide, so it
//! holds `v − origin`, and `origin` moves to `ω` once the two are further
//! apart than the residuals' median absolute deviation, each bucket's weight
//! spread over its width, as both reads take it. Only `ω − origin` is ever needed.

use serde::{Deserialize, Serialize};

use crate::huber_refit::{Rows, fitted, kish_of_weights, side_anchors, weighted_mean_between};
use crate::solve::dot_aug_inline;
use crate::stats::LevelSketch;
use crate::{EwDiag, EwQuantile};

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
    (m > p + 1.0).then(|| 1.0 / (1.0 - p / m))
}

/// The share of the heaviest row's weight up to which a row is left out of a
/// read of the rows held.
const FORGOTTEN: f64 = 1.0 / (1u64 << 40) as f64;

/// The level of the rows a refit holds, at the coefficients `b` (the module
/// docs): 0 where they are no fit.
pub(super) fn held_level(rows: &Rows<'_>, b: &[f64], intercept: bool, tau: f64) -> f64 {
    let mut r = Vec::with_capacity(rows.len());
    let mut v = Vec::with_capacity(rows.len());
    let (mut heaviest, mut total, mut squares, mut finite) = (0.0, 0.0, 0.0, true);
    rows.each_decayed(|x, y, w| {
        // Rows forgotten to the rounding cost a pass each and move nothing.
        if w > heaviest * FORGOTTEN {
            heaviest = f64::max(heaviest, w);
            let e = y - dot_aug_inline(b, x, intercept);
            finite &= e.is_finite();
            r.push(e);
            v.push(w);
            total += w;
            squares += w * w;
        }
    });
    if squares < 1e-200 {
        // Weights whose squares leave the doubles' range, in units of one.
        v.iter_mut().for_each(|v| *v /= heaviest);
        (total, squares) = v.iter().fold((0.0, 0.0), |s, v| (s.0 + v, s.1 + v * v));
        heaviest = 1.0;
    }
    let m = total * total / squares;
    let Some(scale) = unshrunk(b.len(), m).filter(|_| finite) else {
        return 0.0;
    };
    let (under, over) = either_side_of_0(&r, &v, total / m, heaviest);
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
        window_mean(&r, &v, total, tau, 1.0 / m).min(0.0)
    } else {
        r.iter_mut().for_each(|r| *r = -*r);
        -window_mean(&r, &v, total, 1.0 - tau, 1.0 / m).min(0.0)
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
fn either_side_of_0(r: &[f64], v: &[f64], row: f64, heaviest: f64) -> (f64, f64) {
    // A value with a row's weight nearer 0 than it is has that weight within
    // twice its own distance, and is whole on its side. Around the rest, three
    // times the radius that holds a row's weight beside any one value's does.
    let mut most = heaviest;
    loop {
        let reach = 3.0 * radius(r, v, row + most);
        let (mut at_0, mut whole) = (0.0, [0.0; 2]);
        let mut sides = [Side::default(), Side::default()];
        for (&r, &v) in r.iter().zip(v) {
            let side = usize::from(r > 0.0);
            if r.abs() > reach {
                whole[side] += v;
            } else if r == 0.0 {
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
        return spread(&sides, at_0, whole, row);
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
    (seen > 0.0).then(|| sum / seen)
}

/// How far from 0 the nearest `w` of the weight reaches, infinite where there
/// is less: those kept are the nearest so far, with no more of them than `w`
/// takes. The heaviest come first, as the newest.
fn radius(r: &[f64], v: &[f64], w: f64) -> f64 {
    let (mut kept, mut held) = (Vec::<(f64, f64)>::new(), 0.0);
    let mut most = f64::INFINITY;
    for (&r, &v) in r.iter().zip(v) {
        let size = r.abs();
        if size >= most || v <= 0.0 {
            continue;
        }
        let at = kept.partition_point(|e| e.0 <= size);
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
fn window_mean(r: &[f64], v: &[f64], total: f64, p: f64, per_row: f64) -> f64 {
    let h = (0.5 * per_row).min(p).min(1.0 - p);
    weighted_mean_between(r, v, total, (p - h) * total, (p + h) * total).unwrap_or(0.0)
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
    /// `x̄`, the features' means over every row learned, where the fit keeps
    /// none for its scales.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    centre: Option<EwDiag>,
    /// The mean of the fit's steps over the rows held, as they are weighed:
    /// at the features' centre, then of each feature's coefficient. Empty
    /// until the fit has taken one.
    #[serde(default)]
    step: Vec<f64>,
    /// What the square of `step` would be were the steps independent.
    #[serde(default)]
    step_sq: f64,
    /// The weight added since the fit's last step.
    #[serde(default)]
    added: f64,
}

/// The square of the standard errors of independent steps' mean that the mean
/// step must pass before the rows fade: two of them.
const DIRECTED: f64 = 4.0;

impl LevelStore {
    pub(super) fn new() -> Self {
        Self {
            sketch: LevelSketch::new(1.0, 1.0),
            moved: 0.0,
            per_row: 1.0,
            centre: None,
            step: Vec::new(),
            step_sq: 0.0,
            added: 0.0,
        }
    }

    /// Whether the store keeps the features' means: of so many features, or
    /// not.
    pub(super) fn keep_centre(&mut self, features: Option<usize>) {
        self.centre = features.map(|k| self.centre.take().unwrap_or_else(|| EwDiag::new(k)));
    }

    /// The means a store that keeps them starts from, over rows of weight `w`.
    pub(super) fn start_centre(&mut self, mean: impl Fn(usize) -> f64, w: f64) {
        if let Some(c) = &mut self.centre {
            let to = c.parts_mut().0;
            to.iter_mut().enumerate().for_each(|(i, m)| *m = mean(i));
            c.set_n_eff(w);
        }
    }

    pub(super) fn centre(&self) -> Option<&EwDiag> {
        self.centre.as_ref()
    }

    pub(super) fn centre_mut(&mut self) -> Option<&mut EwDiag> {
        self.centre.as_mut()
    }

    /// The residuals held become those of [`Self::of`].
    pub(super) fn rebuild(&mut self, rows: &Rows<'_>, b: &[f64], intercept: bool) {
        let centre = self.centre.take();
        *self = Self::of(rows, b, intercept);
        self.centre = centre;
    }

    /// And those of [`Self::of_sizes`].
    pub(super) fn rebuild_of_sizes(&mut self, sizes: &EwQuantile, below: f64, m: f64) {
        let centre = self.centre.take();
        *self = Self::of_sizes(sizes, below, m);
        self.centre = centre;
    }

    /// The store of the rows let go, at the coefficients `b` that stand: each
    /// row's residual, divided by `1 − p/m` as [`held_level`] divides its
    /// level, and as it is where `m` is not past `p + 1`. Empty where `b` is
    /// no fit, or none.
    fn of(rows: &Rows<'_>, b: &[f64], intercept: bool) -> Self {
        if b.is_empty() {
            return Self::new();
        }
        let v = rows.decayed_weights();
        let m = kish_of_weights(&v);
        let mut r = residuals(rows, b, intercept);
        let scale = unshrunk(b.len(), m).unwrap_or(1.0);
        r.iter_mut().for_each(|r| *r *= scale);
        if !(m > 0.0 && r.iter().all(|r| r.is_finite())) {
            return Self::new();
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
            ..Self::new()
        }
    }

    /// The store a state saved before it goes on with, from the sketch of its
    /// residuals' sizes `|r|`, which held no sign: `below` of each bucket's
    /// weight below 0 and the rest above it, `m` its rows' Kish size.
    fn of_sizes(sizes: &EwQuantile, below: f64, m: f64) -> Self {
        let mut to = Self::new();
        sizes.each(|size, w| {
            to.sketch.add(-size, below * w);
            to.sketch.add(size, (1.0 - below) * w);
        });
        if m >= 1.0 && m.is_finite() {
            to.per_row = 1.0 / m;
        }
        to
    }

    #[inline]
    pub(super) fn age(&mut self, lam: f64) {
        self.sketch.age(lam);
        self.added *= lam;
    }

    /// A row's residual `r` against the fit it was predicted with, at its
    /// weight `w`, the rows before it aged.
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
        self.added += w;
    }

    /// The fit has moved by `by` at the features' centre and its slopes `from`
    /// some `to` others, the features' moments `centre`'s or the store's own:
    /// where its steps over the rows held go one way, those rows fade (the
    /// module docs), `per_error` being `κ/σ`. Called before [`Self::follow`].
    /// Nothing moves where no row was learned since the last solve.
    pub(super) fn fade(
        &mut self,
        by: f64,
        (from, to): (&[f64], &[f64]),
        centre: Option<&EwDiag>,
        per_error: Option<f64>,
    ) {
        let held = self.sketch.weight();
        let Some(centre) = centre.or(self.centre.as_ref()) else {
            return;
        };
        if !(self.added > 0.0 && held > 0.0) {
            return;
        }
        let share = (self.added / held).min(1.0);
        self.added = 0.0;
        let var = |i| Some(centre.var(i)).filter(|v| v.is_finite()).unwrap_or(0.0);
        let steps = || to.iter().zip(from).map(|(to, from)| to - from).enumerate();
        let size = steps().fold(by * by, |s, (i, d)| s + d * d * var(i));
        if !size.is_finite() {
            return;
        }
        self.step.resize(to.len() + 1, 0.0);
        let (level, slopes) = self.step.split_at_mut(1);
        level[0] += share * (by - level[0]);
        let mut mean = level[0] * level[0];
        for (s, (i, d)) in slopes.iter_mut().zip(steps()) {
            *s += share * (d - *s);
            mean += *s * *s * var(i);
        }
        let old = 1.0 - share;
        self.step_sq = old * old * self.step_sq + share * share * size;
        let directed = mean - DIRECTED * self.step_sq;
        if directed > 0.0
            && let Some(per_error) = per_error
        {
            let errors = directed.sqrt() * per_error * (1.0 / self.per_row).sqrt();
            if errors.is_finite() {
                self.sketch.age((1.0 / (1.0 + errors)).max(FORGOTTEN));
            }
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
        }
    }

    /// The level at the fit as it stands.
    #[inline]
    pub(super) fn level(&self, tau: f64) -> f64 {
        let half = (0.5 * self.per_row).min(tau).min(1.0 - tau);
        self.sketch
            .off(self.moved, tau, self.per_row, |d| f64::from(d.abs() > half))
    }

    #[cfg(test)]
    pub(super) fn held(&self) -> f64 {
        self.sketch.weight()
    }

    /// Whether a restored store is one this build writes, of a fit of `k`
    /// features whose means it `keeps`.
    pub(super) fn has_shape(&self, k: usize, keeps: bool) -> bool {
        self.sketch.has_shape()
            && self.centre.as_ref().map(EwDiag::k) == keeps.then_some(k)
            && self.moved.is_finite()
            && self.per_row > 0.0
            && self.per_row <= 1.0 + 1e-9
            && (self.step.is_empty() || self.step.len() == k + 1)
            && self.step.iter().all(|s| s.is_finite())
            && [self.step_sq, self.added]
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0)
    }

    pub(super) fn held_bytes(&self) -> u64 {
        let own = std::mem::size_of::<Self>() - std::mem::size_of::<LevelSketch>();
        let centre = self
            .centre
            .as_ref()
            .map_or(0, |c| 3 * c.k() * size_of::<f64>());
        let step = self.step.len() * size_of::<f64>();
        self.sketch.held_bytes() + (own + centre + step) as u64
    }
}

#[cfg(test)]
#[path = "quantile_level_tests.rs"]
mod tests;
