//! The factor without a prior (`delta = 0`): which directions the rows have
//! not excited, and what stands in for one.
//!
//! `R` starts at 0 and gains a pivot where a row first reaches a direction, by
//! the same rotation as any other. A direction the rows never reach -- a
//! feature that holds one value beside an intercept, a copy of another
//! feature -- has an exact pivot of 0, but not a computed one. Such a
//! column's part of each row should cancel in the rotations of the pivots
//! before it, and is left at their rounding, which the entries `R_mj` gather
//! row by row: `|z_j|` of about `n` ulps of the column after `n` rows, and a
//! pivot of up to 2,000 ulps measured at a half-life of 1,000 rows. Rotated
//! in, that is a pivot like any other, and the coefficient is one rounding
//! over another.
//!
//! So an entry left for rotation `j` counts as rounding where
//!
//! ```text
//! |z_j| <= ρ √(h A_jj),     A_jj = Σ_m R_mj²,  h = 1 − Π c_m²
//! ρ = min(8 (j + 1) (D + 1) ε, √ε),            ε = 2^-52
//! ```
//!
//! `h`, the row's leverage in the pivots before `j`, is its share of them and
//! so `√(h A_jj)` the most a row inside their span can hold in column `j`.
//! `ρ` is what the entry can be off by as a share of that: `j + 1` rotations
//! of the row, each rounding by at most 8 ulps (Higham 2002, lemma 19.7: `√2
//! γ_6`), against entries that carry the rounding of `D` folds. The entry is
//! then 0, and the pivot stays as it was. It is free of every column's unit
//! and of the weights'.
//!
//! **What the entries carry.** A fold takes `R_mj` to `c √λ R_mj + s z_j`, so
//! the rounding it held comes through at `c² = λ W / (λ W + w)` of the
//! column's size and the fold adds its own ([`folds_after`]):
//!
//! ```text
//! D ← D λ W / (λ W + w) + 1          on a learned row, and on no other
//! ```
//!
//! `D` is about the rows the fit holds on a steady stream, half of them
//! without a decay. It is kept, not read off the weight, because the two
//! part: a decay scales the entries and their rounding alike, so after a gap
//! the weight is a row's and the rounding still that of all the rows before.
//! Against `W` over the mean weight the entries of dependent columns read up
//! to 23 of the units `(j + 1)(n + 1) ε`, at a half-life of 20,000 rows, after
//! a gap or under weights in blocks of 1 and 10⁴, and more the longer the
//! memory; against `D`, up to 0.8 on the same streams.
//!
//! `√ε` is where the entry's square is under the last place of the column's
//! sum of squares, so the information matrix itself could not hold it.
//!
//! What it costs: a feature whose spread is under `ρ` of its level reads as
//! constant, some `1e-12` of it at 100 rows held.

use super::{base, is_normal_square};

/// `√ε`, the most of its column's size an entry of rounding is taken to be.
const ROOT_EPS: f64 = 1.0 / (1u64 << 26) as f64;

/// `ε^(1/4)`: see [`metric`].
const FOURTH_ROOT_EPS: f64 = 1.0 / (1u64 << 13) as f64;

/// The rounding of one rotation, in ulps (the module docs).
const ROTATION: f64 = 8.0;

/// What entry `j` of a row can be off by once the pivots before it are taken
/// out, as a share of the most a row in their span holds there: `ρ` of the
/// module docs, the factor's entries carrying the rounding of `folds` rows.
fn rounding(j: usize, folds: f64) -> f64 {
    (ROTATION * (j + 1) as f64 * (folds + 1.0) * f64::EPSILON).min(ROOT_EPS)
}

/// `D` of the module docs after a row of weight `w > 0` is folded into a fit
/// that holds `held`, decayed to the row.
#[inline]
pub(super) fn folds_after(folds: f64, held: f64, w: f64) -> f64 {
    folds * (held / (held + w)) + 1.0
}

/// `D` of a factor formed from a sum of information matrices: past `√ε`,
/// which is what is left of an entry whose square was summed.
pub(super) const FOLDS_OF_A_SUM: f64 = ROOT_EPS / f64::EPSILON;

/// Whether the pivot `d` of a decayed row of the factor, or what stands over
/// it, has left the normal doubles. Under them a product by `√λ > 1/2` rounds
/// back to itself: the two stop decaying, and their quotient, the slope, is
/// any number.
pub(super) fn ran_out(d: f64, mut over: impl Iterator<Item = f64>) -> bool {
    d < f64::MIN_POSITIVE || over.any(|v| v != 0.0 && v.abs() < f64::MIN_POSITIVE)
}

/// Row `i` of the factor, from its pivot, and the entries over it set to 0
/// where a decay has taken them out of the doubles ([`ran_out`]); whether a
/// pivot went. A call, so that the rotations keep their registers.
#[cold]
#[inline(never)]
pub(super) fn clear_if_out(row: &mut [f64], u: &mut [Vec<f64>], i: usize) -> bool {
    if !ran_out(row[0], u.iter().map(|u| u[i])) {
        return false;
    }
    let had = row[0] != 0.0;
    row.fill(0.0);
    for u in u {
        u[i] = 0.0;
    }
    had
}

/// The norm of column `j` of the packed factor above its diagonal, and
/// `diag` on it.
fn column_norm(r: &[f64], k: usize, j: usize, diag: f64) -> f64 {
    // `base(k, m) + j`, which grows by `k - m - 1` from one row to the next.
    let column = || {
        (0..j).scan(j, |at, m| {
            let v = r[*at];
            *at += k - m - 1;
            Some(v)
        })
    };
    let squares = column().fold(diag * diag, |a, v| a + v * v);
    if is_normal_square(squares) {
        squares.sqrt()
    } else {
        column().fold(diag.abs(), f64::hypot)
    }
}

/// Whether the last of `row`, what is left of a row's column `j` once the
/// pivots before it are taken out, is rounding: `diag` is the pivot at `j`
/// before the row, the entries before it hold their rotations' sines, and
/// `folds` is `D`.
#[cold]
#[inline(never)]
pub(super) fn is_rounding(
    r: &[f64],
    k: usize,
    j: usize,
    diag: f64,
    row: &[f64],
    folds: f64,
) -> bool {
    let (z, sines) = (row[j], &row[..j]);
    // `1 - Π (1 - s²)`, with nothing subtracted from 1.
    let h = sines.iter().fold(0.0, |h, s| h + (1.0 - h) * s * s);
    z.abs() <= rounding(j, folds) * h.sqrt() * column_norm(r, k, j, diag)
}

/// [`is_rounding`] for a row that is read and not learned, whose leverage in
/// the pivots before `j` is `h`.
#[cold]
#[inline(never)]
pub(super) fn is_rounding_at(r: &[f64], k: usize, j: usize, z: f64, h: f64, folds: f64) -> bool {
    let norm = column_norm(r, k, j, r[base(k, j) + j]);
    z.abs() <= rounding(j, folds) * h.sqrt() * norm
}

/// The sum of squares of the factor, `tr A`.
pub(super) fn trace(r: &[f64]) -> f64 {
    r.iter().map(|v| v * v).sum()
}

/// The factor an equality constraint is met in: `r`, with a pivot of 0 given
/// `ε^(1/4)` of its column's norm.
///
/// Rows leave a coefficient free in a direction they do not excite, so a
/// constraint on it is met there at no cost to the fit: the limit of a ridge
/// going to 0. A ridge of share `p²` of the column's sum of squares is off
/// that limit by `p²`, and a constraint that leans on two pivots, one absent,
/// is solved in a matrix of condition `1 / p²`, so to `ε / p²`: the two meet
/// at `p² = √ε`. A column of zeros takes the mean column's size.
pub(super) fn metric(r: &[f64], k: usize) -> std::borrow::Cow<'_, [f64]> {
    if (0..k).all(|j| r[base(k, j) + j] > 0.0) {
        return r.into();
    }
    let mean = (trace(r) / k as f64).sqrt();
    let mut out = r.to_vec();
    for j in 0..k {
        let d = base(k, j) + j;
        if out[d] > 0.0 {
            continue;
        }
        let norm = column_norm(r, k, j, 0.0);
        let size = [norm, mean, 1.0].into_iter().find(|v| *v > 0.0);
        out[d] = FOURTH_ROOT_EPS * size.unwrap_or(1.0);
    }
    out.into()
}

/// The factor `A = L Lᵀ` of a sum of shards' information, over `a` (`k × k`,
/// symmetric), its lower triangle: a pivot whose square is the rounding of
/// the `j + 1` terms it is formed from is 0, and its column of `L` with it.
/// `false` where the sum is not one of squares.
pub(crate) fn cholesky_lower_semidefinite(a: &mut [f64], k: usize) -> bool {
    for j in 0..k {
        let whole = a[j * k + j];
        let left = whole - (0..j).map(|p| a[j * k + p] * a[j * k + p]).sum::<f64>();
        if !(whole.is_finite() && whole >= 0.0 && left.is_finite()) {
            return false;
        }
        let absent = left <= (j + 1) as f64 * f64::EPSILON * whole;
        let d = if absent { 0.0 } else { left.sqrt() };
        a[j * k + j] = d;
        for i in j + 1..k {
            let v = a[i * k + j] - (0..j).map(|p| a[i * k + p] * a[j * k + p]).sum::<f64>();
            a[i * k + j] = if absent { 0.0 } else { v / d };
        }
    }
    true
}
