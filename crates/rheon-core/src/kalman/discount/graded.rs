//! The eigenvectors and eigenvalues of `F P F`, `F = diag(2^e_i)`, for slots
//! that forget at different half-lives.
//!
//! After a gap `d` the slots' factors `2^(d / 2h_i)` are as far apart as the
//! half-lives make them: an hour beside a day, over a weekend, are `2^31`
//! apart, and `2^63` in the product `F P F`. An eigensolver of the product
//! carries an error of the rounding of its largest eigenvalue on every one,
//! so past about 50 half-lives of the fast slot the slow slot's eigenvalue is
//! all error, and one that comes out negative is no variance at all. Two
//! things keep each eigenvalue to its own rounding:
//!
//! - **The powers of two are never multiplied out.** With `P = C Cᵀ`, row `i`
//!   of `G = F C` is held as `2^n_i b_i`: a whole exponent and a row whose
//!   largest entry is in `[1/2, 2)`.
//! - **The rows of `G` are made orthogonal by plane rotations** (one-sided
//!   Jacobi), whose error on each row is the rounding of that row, whatever
//!   the others' sizes (Demmel and Veselić, 1992: the error of each
//!   eigenvalue is `ε κ`, `κ` the condition of `P` as a correlation matrix).
//!
//! The rotation of rows `i` and `j`, `n_i ≥ n_j`, reads the exponents only as
//! `ε = 2^(n_j − n_i)`. With `α = |b_i|²`, `β = |b_j|²`, `γ = b_i · b_j`:
//!
//! ```text
//! ζ = (α − β ε²) / 2γ      τ = sign(ζ) / (|ζ| + sqrt(ε² + ζ²))
//! t = τ ε      c = 1 / sqrt(1 + t²)      s = c t
//! b_i <- c b_i + s ε b_j   b_j <- c b_j − c τ b_i
//! q_i <- c q_i + s q_j     q_j <- c q_j − s q_i
//! ```
//!
//! the usual one of `2^n_i b_i` and `2^n_j b_j`, whose `cot 2θ` is `ζ / ε`.
//! Where `ε` is 0 to the doubles, `c = 1` and `s = 0`: `b_j` loses its part
//! along `b_i` and nothing else moves, the exact limit, in which a slow
//! slot's eigenvalue is its variance given the faster ones. Once no pair
//! turns, `F P F = Q diag(λ) Qᵀ` with `λ_m = 4^n_m |b_m|²` and `Q`'s columns
//! the `q_m`.
//!
//! A slot's factor is `libm::exp2`, as every discount factor's is: the
//! covariance it scales accumulates recursively across rows.

use crate::held_median::frexp;
use crate::sqsum::ldexp;

/// Past this many doublings a slot's factor is taken as `2^(2^40)`, so slots
/// both past it forget equally fast: a gap of `2^41` half-lives,
/// or 2.2e12.
const MOST_DOUBLINGS: f64 = (1u64 << 40) as f64;

/// The sweeps before the rows are given up on. Rows whose correlations are
/// above their rounding take up to about 6.
pub(super) const MOST_SWEEPS: usize = 30;

/// A pivot this far below 0, as a share of its slot's variance, is a matrix
/// that is no covariance rather than one rounded.
const INDEFINITE: f64 = 1e-9;

/// `Σ a_i b_i`, in four sums at a time.
#[inline]
pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (a4, a_rest) = a.as_chunks::<4>();
    let (b4, b_rest) = b.as_chunks::<4>();
    let mut s = [0.0; 4];
    for (x, y) in a4.iter().zip(b4) {
        for l in 0..4 {
            s[l] += x[l] * y[l];
        }
    }
    let rest: f64 = a_rest.iter().zip(b_rest).map(|(x, y)| x * y).sum();
    (s[0] + s[1]) + (s[2] + s[3]) + rest
}

/// `x <- c x + u y`, `y <- c y − v x`, both read before either is written.
#[inline]
fn turn(x: &mut [f64], y: &mut [f64], c: f64, u: f64, v: f64) {
    for (x, y) in x.iter_mut().zip(y) {
        let (p, q) = (*x, *y);
        *x = c * p + u * q;
        *y = c * q - v * p;
    }
}

/// Rows `i` and `j` of a row-major matrix of `width` columns.
fn two_rows(m: &mut [f64], width: usize, i: usize, j: usize) -> (&mut [f64], &mut [f64]) {
    let (first, second) = m.split_at_mut(i.max(j) * width);
    let (lo, hi) = (
        &mut first[i.min(j) * width..][..width],
        &mut second[..width],
    );
    if i < j { (lo, hi) } else { (hi, lo) }
}

/// The rows `2^n_i b_i`, and what their rotation leaves (the module doc).
/// Its buffers are kept from one call to the next.
#[derive(Default)]
pub(super) struct Graded {
    width: usize,
    b: Vec<f64>,
    n: Vec<i64>,
    /// `|b_i|²`.
    sq: Vec<f64>,
    /// `Qᵀ`: the eigenvectors, a row each.
    qt: Vec<f64>,
}

impl Graded {
    /// Empties it for rows of `width` entries.
    pub(super) fn begin(&mut self, width: usize) {
        self.width = width;
        self.b.clear();
        self.n.clear();
        self.sq.clear();
    }

    /// Adds the row `2^e · row`, `row` finite. An `e` past
    /// [`MOST_DOUBLINGS`], or not a number, is taken as that.
    pub(super) fn push(&mut self, row: &[f64], e: f64) {
        let (whole, part) = if e <= MOST_DOUBLINGS {
            (e.floor(), e - e.floor())
        } else {
            (MOST_DOUBLINGS, 0.0)
        };
        let big = row.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let own = if big > 0.0 { frexp(big).1 } else { 0 };
        // `2^-own` is past the doubles for a row below `2^-1022`, so it is
        // applied as two halves.
        let half = own / 2;
        let (s0, s1) = (ldexp(1.0, -half), ldexp(libm::exp2(part), half - own));
        self.b.extend(row.iter().map(|v| v * s0 * s1));
        self.n.push(whole as i64 + own);
    }

    fn row(&self, i: usize) -> &[f64] {
        &self.b[i * self.width..(i + 1) * self.width]
    }

    /// Turns the rows until each pair is orthogonal to its rounding. `false`
    /// if they are not after `sweeps` ([`MOST_SWEEPS`]).
    pub(super) fn orthogonalize(&mut self, sweeps: usize) -> bool {
        let (r, w) = (self.n.len(), self.width);
        self.sq.clear();
        self.sq.resize(r, 0.0);
        self.qt.clear();
        self.qt.resize(r * r, 0.0);
        for i in 0..r {
            self.qt[i * r + i] = 1.0;
        }
        let tol = (r as f64 * f64::EPSILON).powi(2);
        for _ in 0..sweeps {
            let mut turned = false;
            // Afresh each sweep, so the one that turns nothing has them to
            // their own rounding.
            for i in 0..r {
                self.sq[i] = dot(self.row(i), self.row(i));
            }
            for a in 0..r {
                for b in a + 1..r {
                    let (i, j) = if self.n[a] >= self.n[b] {
                        (a, b)
                    } else {
                        (b, a)
                    };
                    let gamma = dot(self.row(i), self.row(j));
                    let (alpha, beta) = (self.sq[i], self.sq[j]);
                    if gamma * gamma <= tol * (alpha * beta) {
                        continue;
                    }
                    turned = true;
                    let eps = ldexp(1.0, self.n[j] - self.n[i]);
                    let zeta = (alpha - beta * eps * eps) / (2.0 * gamma);
                    let tau =
                        1.0f64.copysign(zeta) / (zeta.abs() + (eps * eps + zeta * zeta).sqrt());
                    let t = tau * eps;
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = c * t;
                    let (bi, bj) = two_rows(&mut self.b, w, i, j);
                    turn(bi, bj, c, s * eps, c * tau);
                    if s != 0.0 {
                        let (qi, qj) = two_rows(&mut self.qt, r, i, j);
                        turn(qi, qj, c, s, s);
                    }
                    // `|b_i|²` and `|b_j|²` after the turn. One falls: where
                    // it loses half, its difference has lost digits, and it
                    // is summed again.
                    let (to_i, to_j) = (alpha + tau * eps * eps * gamma, beta - tau * gamma);
                    self.sq[i] = if to_i > 0.5 * alpha {
                        to_i
                    } else {
                        dot(self.row(i), self.row(i))
                    };
                    self.sq[j] = if to_j > 0.5 * beta {
                        to_j
                    } else {
                        dot(self.row(j), self.row(j))
                    };
                }
            }
            if !turned {
                return true;
            }
        }
        false
    }

    /// Eigenvalue `m`, `4^n |b|²`: infinite past the doubles.
    pub(super) fn variance(&self, m: usize) -> f64 {
        ldexp(self.sq[m], 2 * self.n[m])
    }

    /// The root of eigenvalue `m`, `2^n |b|`.
    pub(super) fn deviation(&self, m: usize) -> f64 {
        ldexp(self.sq[m].sqrt(), self.n[m])
    }

    /// Eigenvector `m`.
    pub(super) fn vector(&self, m: usize) -> &[f64] {
        let r = self.n.len();
        &self.qt[m * r..(m + 1) * r]
    }

    /// `out <- Q diag(var) Qᵀ`, row-major, `out` of zeros.
    pub(super) fn product(&self, var: &[f64], out: &mut [f64]) {
        let r = self.n.len();
        for (m, v) in var.iter().enumerate() {
            let q = self.vector(m);
            for (i, qi) in q.iter().enumerate() {
                let x = v * qi;
                for (o, qj) in out[i * r..i * r + i + 1].iter_mut().zip(q) {
                    *o += x * qj;
                }
            }
        }
        for i in 0..r {
            for j in 0..i {
                out[j * r + i] = out[i * r + j];
            }
        }
    }

    /// `out = Q diag(size) B̂`, row-major, `B̂` the turned rows at length 1:
    /// the slots' rows once direction `m`'s standard deviation is `size[m]`.
    pub(super) fn resized(&self, size: &[f64], out: &mut Vec<f64>) {
        let (r, w) = (self.n.len(), self.width);
        out.clear();
        out.resize(r * w, 0.0);
        for (m, &to) in size.iter().enumerate() {
            if self.sq[m] == 0.0 {
                continue;
            }
            let by = to / self.sq[m].sqrt();
            for (p, q) in self.vector(m).iter().enumerate() {
                let x = q * by;
                for (o, b) in out[p * w..(p + 1) * w].iter_mut().zip(self.row(m)) {
                    *o += x * b;
                }
            }
        }
    }
}

/// The rows of the factor `C` of `P = C Cᵀ`, `P` row-major of order `r`: the
/// slots `finite` first, whose block is lower triangular, then `pinned`'s
/// rows over the same columns, so that `P_IF = C_I C_Fᵀ`. `c` is row-major,
/// `finite.len()` wide.
///
/// A slot whose variance given the ones before it is within rounding of 0
/// takes a column of zeros. `false` where one is below 0 by more than
/// rounding: `P` is then no covariance, and has no factor.
pub(super) fn factor_rows(
    p: &[f64],
    r: usize,
    finite: &[usize],
    pinned: &[usize],
    c: &mut Vec<f64>,
) -> bool {
    let w = finite.len();
    c.clear();
    c.resize((w + pinned.len()) * w, 0.0);
    let least = w as f64 * f64::EPSILON;
    for (j, &pj) in finite.iter().enumerate() {
        let var = p[pj * r + pj];
        let pivot = var - dot(&c[j * w..j * w + j], &c[j * w..j * w + j]);
        if pivot < -INDEFINITE * var {
            return false;
        }
        if pivot <= least * var {
            continue;
        }
        let root = pivot.sqrt();
        c[j * w + j] = root;
        for (i, &pi) in finite.iter().chain(pinned).enumerate().skip(j + 1) {
            let pij = 0.5 * (p[pi * r + pj] + p[pj * r + pi]);
            let v = pij - dot(&c[i * w..i * w + j], &c[j * w..j * w + j]);
            c[i * w + j] = v / root;
        }
    }
    true
}

#[cfg(test)]
mod tests;
