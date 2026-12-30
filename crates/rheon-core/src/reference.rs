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

/// `G ← S G S'` and `h ← S h` where `S` adds `c_i` of number 0 to number `i`
/// (`c_0 = 0`): the change of the columns' references, `c = −dρ`. `g` is
/// packed lower, of `c.len()` numbers.
pub(crate) fn shift_levels(c: &[f64], g: &mut [f64], h: &mut [f64]) {
    let n = c.len();
    let g00 = g[0];
    // Row by row from the last, so a row reads the first column of the rows
    // before it as it was.
    for i in (1..n).rev() {
        if c[i] != 0.0 {
            for j in 1..=i {
                g[at(i, j)] += c[i] * g[at(j, 0)];
            }
        }
        let first = g[at(i, 0)] + c[i] * g00;
        for j in 1..=i {
            g[at(i, j)] += c[j] * first;
        }
        g[at(i, 0)] = first;
        h[i] += c[i] * h[0];
    }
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
    /// Carry sums of `w = (1, x_c, −t_c)`, or `(x_c, −t_c)` without the
    /// `intercept`, across the move: `G ← S G S'`, `h ← S h`.
    pub fn sums(&self, intercept: bool, g: &mut [f64], h: &mut [f64]) {
        if intercept {
            let mut c = vec![0.0; h.len()];
            for (c, d) in c[1..].iter_mut().zip(&self.x) {
                *c = -d;
            }
            c[h.len() - 1] = self.t;
            shift_levels(&c, g, h);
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
