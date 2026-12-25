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
//! z_j² <= ε h (A_jj),     A_jj = Σ_m R_mj²,  h = 1 − Π c_m²,  ε = 2^-52
//! ```
//!
//! `h`, the row's leverage in the pivots before `j`, is its share of them and
//! so `h A_jj` the most a row inside their span can hold in column `j`: the
//! test asks whether what the row adds to the column's unexplained sum of
//! squares is under the last place of what it adds to the column. The
//! information matrix `A` itself could not hold it. The entry is then 0, a
//! change to the row's value under `2^-26` of its size, and the pivot stays as
//! it was. It is free of every column's unit and of the weights', and holds no
//! count of rows. The rounding stays under it while `4.5 j n ε < 2^-26`, `n`
//! the rows of the memory: 3 million at `j = 1` were every rounding to add up,
//! and far more as they fall.
//!
//! What it costs: a feature whose spread is under `1.5e-8` of its level reads
//! as constant.

use super::{base, is_normal_square};

/// `√ε`, the size against the column's below which an entry is rounding.
const ROOT_EPS: f64 = 1.0 / (1u64 << 26) as f64;

/// `ε^(1/4)`: see [`metric`].
const FOURTH_ROOT_EPS: f64 = 1.0 / (1u64 << 13) as f64;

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
/// before the row, and the entries before it hold their rotations' sines.
#[cold]
#[inline(never)]
pub(super) fn is_rounding(r: &[f64], k: usize, j: usize, diag: f64, row: &[f64]) -> bool {
    let (z, sines) = (row[j], &row[..j]);
    // `1 - Π (1 - s²)`, with nothing subtracted from 1.
    let h = sines.iter().fold(0.0, |h, s| h + (1.0 - h) * s * s);
    z.abs() <= ROOT_EPS * h.sqrt() * column_norm(r, k, j, diag)
}

/// [`is_rounding`] for a row that is read and not learned, whose leverage in
/// the pivots before `j` is `h`.
#[cold]
#[inline(never)]
pub(super) fn is_rounding_at(r: &[f64], k: usize, j: usize, z: f64, h: f64) -> bool {
    let norm = column_norm(r, k, j, r[base(k, j) + j]);
    z.abs() <= ROOT_EPS * h.sqrt() * norm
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
