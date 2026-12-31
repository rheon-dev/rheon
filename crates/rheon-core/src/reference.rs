//! Sums kept about references near the data, for a model whose rows enter
//! as `w = (1, x, u)` and whose state is a second-moment matrix `G = Σ v w w'`
//! with a cross term `h = Σ v a w` beside it.
//!
//! **Why.** What such a fit reads from `G` is what is left of a diagonal once
//! the columns before it are taken out, its pivot. A column whose mean is `r`
//! of its spreads from 0 keeps `1/(1 + r²)` of its diagonal, so the roundings
//! of the sum, which are shares of the diagonal, count `1 + r²` times over.
//! They do not average out either: the squares of integers, or of values on a
//! binary tick, round one way, and a decayed count settles up to a half-life
//! of half-ulps from its limit.
//!
//! **The change of coordinates.** Beside an intercept a row may be read as
//! `x − ρ` in place of `x`, `ρ` one reference a column: `w_c = S w` with `S`
//! unit lower triangular, so
//!
//! ```text
//! G_c = S G S'      h_c = S h      ψ_c = S⁻ᵀ ψ
//! ```
//!
//! and every `w'ψ` is the same number. The fit is the same fit; its sums are
//! of numbers the size of the spreads.
//!
//! **When.** A reference is 0, and nothing is stored, until its column's mean
//! `m = G_i0/G_00` about it is more than 16 of its spreads ([`far`]):
//!
//! ```text
//! m² > 256 (G_ii/G_00 − m²)
//! ```
//!
//! and then moves by `m`. The 16 is a tolerance, not a count of rows: it
//! leaves a level at most `1 + 16² = 257` times a rounding, eight bits. After
//! a move `m` is 0, so a reference moves again only once the mean has gone 16
//! spreads from where it was put. A stream that never passes keeps the bits
//! it had about 0.
//!
//! **What is carried.** A reference is a double, so it moves by `(ρ + m)`
//! rounded, less `ρ`, and the sums are carried by that difference
//! ([`moved`]), not by `m`: carried by `m` they would be about a point the
//! next rows are not read about.
//!
//! **Several levels.** `multinomial` and `ordinal` keep one reference a
//! feature and no target or line: their information has a level a class, or
//! a threshold a gap, among its numbers, so `S` takes `δ_i` times a class's
//! level from the row of its slope ([`shift_levels`] at that level). Their
//! test reads the mean and the variance the model keeps ([`any_far`]).

use serde::{Deserialize, Serialize};

/// The square of the spreads a column's mean may lie from its reference, and
/// the ratio of a pivot to its diagonal under which a line is moved, less 1.
pub(crate) const FAR: f64 = 256.0;

/// Whether a column's mean about its reference is more than 16 of its spreads
/// from it: `first = G_i0`, `own = G_ii` and `inv = 1/G_00`. Written as `(1 +
/// R²) (G_i0/G_00) G_i0 > R² G_ii`, with no product of two weights to
/// overflow; a column of no spread off its reference passes, and one on it
/// does not.
#[inline]
pub(crate) fn far(first: f64, own: f64, inv: f64) -> bool {
    (1.0 + FAR) * (first * inv * first) > FAR * own
}

/// Whether a column of features is [`far`] from its reference, read from the
/// moments a model keeps: `mean` about the reference and `spread` about the
/// mean. Every column is read, with no early way out, so the loop is a few
/// instructions a column.
#[inline]
pub(crate) fn any_far(mean: &[f64], spread: &[f64]) -> bool {
    mean.iter()
        .zip(spread)
        .fold(false, |any, (m, s)| any | (m * m > FAR * s))
}

/// The reference `rho` moved by `m`: the double it lands on, and the change
/// that made, which is what the sums are carried by.
#[inline]
pub(crate) fn moved(rho: f64, m: f64) -> (f64, f64) {
    let to = rho + m;
    (to, to - rho)
}

/// Index of `(i, j)`, `j ≤ i`, in a lower triangle packed row by row.
#[inline]
fn at(i: usize, j: usize) -> usize {
    i * (i + 1) / 2 + j
}

/// `G ← S G S'` and `h ← S h` where `S` adds `c_i` of number `level` to
/// number `i` (`c` is 0 at `level`): the change of the columns' references,
/// `c = −dρ` beside a row's `1`. `g` is packed lower, of `c.len()` numbers;
/// `h` may be empty, for a matrix that stands alone.
pub(crate) fn shift_levels(level: usize, c: &[f64], g: &mut [f64], h: &mut [f64]) {
    let n = c.len();
    // The level's own column as it was.
    let col: Vec<f64> = (0..n).map(|i| g[at(i.max(level), i.min(level))]).collect();
    for (i, &ci) in c.iter().enumerate() {
        let first = col[i] + ci * col[level];
        for (j, &cj) in c[..=i].iter().enumerate() {
            let v = &mut g[at(i, j)];
            if ci != 0.0 {
                *v += ci * col[j];
            }
            if cj != 0.0 {
                *v += cj * first;
            }
        }
    }
    if let Some(&h0) = h.get(level) {
        for (h, ci) in h.iter_mut().zip(c) {
            *h += ci * h0;
        }
    }
}

/// `ψ ← S⁻ᵀψ` for the `S` of [`shift_levels`]: the level takes `−Σ_i c_i
/// ψ_i`, and every `w'ψ` stays the number it was.
pub(crate) fn shift_level(level: usize, c: &[f64], psi: &mut [f64]) {
    let rise: f64 = c.iter().zip(psi.iter()).map(|(c, p)| c * p).sum();
    psi[level] -= rise;
}

/// The share of a sum of `n` rows, in Kish's count, that its rounding comes
/// to: `sqrt(n) ε`. A row rounds a sum `S` by up to half its ulp, `c ε S` in
/// the root mean square with `c` from `1/(2 sqrt(12))` to `1/sqrt(12)` by
/// where `S` lies between two powers of 2, and rows of unequal terms round it
/// independently. Without a decay `S` grows as the rows do, and the roundings
/// add to `c ε S sqrt(n/3)`. With one a row rounds it twice, and what a decay
/// keeps of them is `c ε S sqrt(n/2)`. What a move leaves of `G_ii` is `G_ii −
/// 2δ G_i0 + δ² G_00`, three such sums at weights 1, 2 and 1, `sqrt(6)` times
/// one: 0.20 to 0.41 of `sqrt(n) ε G_ii`, and 0.25 to 0.50 with a decay. So
/// the share is 2 to 5 of its deviations. Terms equal to the last bit would
/// round one way and add as `n`; an information weight moves with the fit,
/// so a model's do not.
pub(crate) fn rounding(n: f64) -> f64 {
    n.sqrt() * f64::EPSILON
}

/// How far a column's numbers about its reference are from its own spread,
/// `sqrt(1 + m²/s)`, for a row's 1 and then each feature: a sum of products
/// of columns `i` and `j` is up to `r_i r_j` times what the spreads give.
pub(crate) fn reaches(mean: &[f64], spread: &[f64]) -> Vec<f64> {
    let of = |(&m, &s): (&f64, &f64)| {
        if m == 0.0 {
            1.0
        } else {
            (1.0 + m / s * m).sqrt()
        }
    };
    std::iter::once(1.0)
        .chain(mean.iter().zip(spread).map(of))
        .collect()
}

/// What [`Columns::restate`] puts in place of a column's own numbers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Own {
    /// The level's information times the column's spread, and every product
    /// with another column that is more than rounding.
    Spread,
    /// The same, and no product with another column.
    Alone,
    /// Nothing.
    None,
}

/// The columns of an information matrix, and the moments they are judged by.
pub(crate) struct Columns<'a> {
    /// Each number's level, and its column: 0 for a level (or a gap between
    /// two), `i + 1` for feature `i`.
    pub of: Vec<(usize, usize)>,
    /// [`reaches`] before the move.
    pub reach: &'a [f64],
    /// The features' variances.
    pub spread: &'a [f64],
    /// [`rounding`]'s share.
    pub share: f64,
}

impl Columns<'_> {
    /// Whether the sums' rounding covers what the spreads of columns `i` and
    /// `j` give of their product.
    pub fn lost(&self, i: usize, j: usize) -> bool {
        self.share * self.reach[i] * self.reach[j] >= 1.0
    }

    /// Column `i` (1 on) of `g` stated again from the moments, where a move
    /// left its sums no digit. The rows' information on a slope is `Σ v (x −
    /// m)²`, and the level's `Σ v` times the variance is that for weights that
    /// do not follow the feature: the slope is held as firmly as its rows hold
    /// it. A product with a column nearer by loses fewer digits, and is kept
    /// where they are not all lost. Beside a score `h`, the quadratic `h'ψ − ½
    /// ψ'Gψ` keeps the others' slope at `ψ` and has its top along the column's
    /// own numbers there.
    pub fn restate(&self, i: usize, own: Own, g: &mut [f64], h: &mut [f64], psi: &[f64]) {
        let n = self.of.len();
        let mine: Vec<usize> = (0..n).filter(|&p| self.of[p].1 == i).collect();
        for &p in &mine {
            for (c, &(level, col)) in self.of.iter().enumerate() {
                let e = at(p.max(c), p.min(c));
                let new = match own {
                    Own::None => 0.0,
                    _ if col == i => {
                        let l = self.of[p].0;
                        g[at(l.max(level), l.min(level))] * self.spread[i - 1]
                    }
                    Own::Spread if !self.lost(i, col) => g[e],
                    _ => 0.0,
                };
                let old = std::mem::replace(&mut g[e], new);
                if col != i && !h.is_empty() {
                    h[c] += (new - old) * psi[p];
                }
            }
        }
        if !h.is_empty() {
            for p in mine {
                h[p] = (0..n).map(|c| g[at(p.max(c), p.min(c))] * psi[c]).sum();
            }
        }
    }
}

/// The features a move by `dx` moved, the one that went most of its spreads
/// first: the order in which their sums can have lost their digits. They are
/// [`Columns`]' numbers, `i + 1` for feature `i`.
pub(crate) fn farthest_first(dx: &[f64], spread: &[f64]) -> Vec<usize> {
    let mut far: Vec<(f64, usize)> = dx
        .iter()
        .zip(spread)
        .enumerate()
        .filter(|(_, (d, _))| **d != 0.0)
        .map(|(i, (d, s))| (d.abs() / s.sqrt(), i))
        .collect();
    far.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    far.into_iter().map(|(_, i)| i + 1).collect()
}

/// `G ← S G S'` and `h ← S h` where `S` adds `Σ_i d_i` of number `off + i` to
/// the last number: the change of the last column's line. `g` is packed
/// lower, of `h.len()` numbers.
pub(crate) fn shift_line(off: usize, d: &[f64], g: &mut [f64], h: &mut [f64]) {
    let p = h.len() - 1;
    let old: Vec<f64> = (0..p).map(|j| g[at(p, j)]).collect();
    for j in 0..p {
        let add: f64 = d
            .iter()
            .enumerate()
            .map(|(i, di)| di * g[at((off + i).max(j), (off + i).min(j))])
            .sum();
        g[at(p, j)] += add;
    }
    for (i, di) in d.iter().enumerate() {
        g[at(p, p)] += di * (old[off + i] + g[at(p, off + i)]);
        h[p] += di * h[off + i];
    }
}

/// One fit's references: a level a feature and one for the target, and the
/// slopes of a line the target is read about,
///
/// ```text
/// x_c = x − ρ_x        t_c = (t − ρ_t) − b'x_c
/// ```
///
/// each empty, or 0, and left out of a saved state until it first moves. A
/// model whose target enters no second moment holds the features' levels
/// alone.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Reference {
    /// `ρ_x`; empty while every one is 0.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub x: Vec<f64>,
    /// `ρ_t`.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub t: f64,
    /// `b`; empty while the line has no slope.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub line: Vec<f64>,
}

fn is_zero(v: &f64) -> bool {
    *v == 0.0
}

impl Reference {
    /// Whether every reference is 0: rows are read as they are.
    pub fn is_empty(&self) -> bool {
        self.x.is_empty() && self.t == 0.0 && self.line.is_empty()
    }

    /// `ρ_x` of feature `i`.
    #[inline]
    pub fn level(&self, i: usize) -> f64 {
        self.x.get(i).copied().unwrap_or(0.0)
    }

    /// `b` of feature `i`.
    #[inline]
    pub fn slope(&self, i: usize) -> f64 {
        self.line.get(i).copied().unwrap_or(0.0)
    }

    /// `x_c` of the features `x`, into `out`.
    #[inline]
    pub fn row_into(&self, x: &[f64], out: &mut Vec<f64>) {
        out.clear();
        if self.x.is_empty() {
            out.extend_from_slice(x);
        } else {
            out.extend(x.iter().zip(&self.x).map(|(v, r)| v - r));
        }
    }

    /// [`Self::row_into`] without the copy while every reference is 0.
    #[inline]
    pub fn near<'a>(&self, x: &'a [f64], out: &'a mut Vec<f64>) -> &'a [f64] {
        if self.x.is_empty() {
            return x;
        }
        self.row_into(x, out);
        out
    }

    /// `rows` of `width` numbers, each row's features first, with the
    /// features about their references.
    pub fn rows(&self, rows: &[f64], width: usize) -> Vec<f64> {
        let mut out = rows.to_vec();
        for r in out.chunks_exact_mut(width) {
            for (v, rho) in r.iter_mut().zip(&self.x) {
                *v -= rho;
            }
        }
        out
    }

    /// Whether only features' levels are held, for `nf` of them: what a
    /// model without a target in its second moments may hold.
    pub fn levels_only(&self, nf: usize, intercept: bool) -> bool {
        self.sound(nf, intercept) && self.t == 0.0 && self.line.is_empty()
    }

    /// `b'x_c`, the line's rise from its reference.
    #[inline]
    pub fn rise(&self, xc: &[f64]) -> f64 {
        self.line.iter().zip(xc).map(|(b, v)| b * v).sum()
    }

    /// `t_c` of a target (or limit) `t` on a row whose line rises by `rise`.
    #[inline]
    pub fn target(&self, t: f64, rise: f64) -> f64 {
        (t - self.t) - rise
    }

    /// The numbers held.
    pub fn numbers(&self) -> usize {
        self.x.len() + self.line.len() + usize::from(self.t != 0.0)
    }

    /// Whether the shapes fit `nf` features, beside an intercept or without
    /// one (which leaves the levels no change of coordinates), and every
    /// number is finite.
    pub fn sound(&self, nf: usize, intercept: bool) -> bool {
        (self.x.is_empty() || (intercept && self.x.len() == nf))
            && (intercept || self.t == 0.0)
            && (self.line.is_empty() || self.line.len() == nf)
            && self.t.is_finite()
            && self.x.iter().chain(&self.line).all(|v| v.is_finite())
    }

    /// Move the references by `by`, whose numbers become the changes the
    /// rounded references made; `false` where none moved.
    pub fn go(&mut self, by: &mut Move) -> bool {
        if by.x.iter().any(|d| *d != 0.0) {
            self.x.resize(by.x.len(), 0.0);
            for (r, d) in self.x.iter_mut().zip(&mut by.x) {
                (*r, *d) = moved(*r, *d);
            }
        }
        // The line goes through the old reference, which it now rises to.
        let rise = self.rise(&by.x);
        let (to, by_t) = moved(self.t, rise + by.t);
        self.t = to;
        by.t = by_t - rise;
        if by.line.iter().any(|d| *d != 0.0) {
            self.line.resize(by.line.len(), 0.0);
            for (b, d) in self.line.iter_mut().zip(&mut by.line) {
                (*b, *d) = moved(*b, *d);
            }
        }
        // Back at 0, a reference is none.
        for held in [&mut self.x, &mut self.line] {
            if held.iter().all(|v| *v == 0.0) {
                held.clear();
            }
        }
        by.t != 0.0 || by.x.iter().chain(&by.line).any(|d| *d != 0.0)
    }
}

/// A move of a [`Reference`]: `x_c' = x_c − x` and `t_c' = t_c − t −
/// line'x_c'`. `x` and `line` are a number a feature.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Move {
    pub x: Vec<f64>,
    pub t: f64,
    pub line: Vec<f64>,
}

impl Move {
    /// The move of the features' levels alone that their moments about the
    /// references ask for ([`any_far`]): by its mean for a far column, and
    /// by 0 for the others.
    pub fn of_levels(mean: &[f64], spread: &[f64]) -> Self {
        let by = |(&m, &s): (&f64, &f64)| if m * m > FAR * s { m } else { 0.0 };
        Self {
            x: mean.iter().zip(spread).map(by).collect(),
            t: 0.0,
            line: Vec::new(),
        }
    }

    /// Carry sums of `w = (1, x_c, −t_c)`, or `(x_c, −t_c)` without the
    /// `intercept`, across the move: `G ← S G S'`, `h ← S h`.
    pub fn sums(&self, intercept: bool, g: &mut [f64], h: &mut [f64]) {
        if intercept {
            let mut c = vec![0.0; h.len()];
            for (c, d) in c[1..].iter_mut().zip(&self.x) {
                *c = -d;
            }
            c[h.len() - 1] = self.t;
            shift_levels(0, &c, g, h);
        }
        if self.line.iter().any(|d| *d != 0.0) {
            shift_line(usize::from(intercept), &self.line, g, h);
        }
    }

    /// Carry coefficients `ψ = (γ₀, γ, θ)` of `w` across it: `ψ ← S⁻ᵀψ`.
    pub fn coefficients(&self, intercept: bool, psi: &mut [f64]) {
        let p = psi.len() - 1;
        let off = usize::from(intercept);
        let theta = psi[p];
        if intercept {
            let rise: f64 = psi[1..p].iter().zip(&self.x).map(|(g, d)| g * d).sum();
            psi[0] += rise - theta * self.t;
        }
        for (g, d) in psi[off..p].iter_mut().zip(&self.line) {
            *g -= theta * d;
        }
    }
}

#[cfg(test)]
mod tests;
