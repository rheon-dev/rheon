//! The diagonal of `A⁻¹` from the columns of `L⁻¹`, for a wide system.
//!
//! `A = L Lᵀ`, so `A⁻¹ = L⁻ᵀ L⁻¹` and `(A⁻¹)_jj = Σ_{i ≥ j} (L⁻¹)_ij²`: the
//! squared norm of column `j` of `L⁻¹`, which is lower triangular.
//! [`SpdFactor::inverse_diagonal`] solves `L Lᵀ X = I` in full instead,
//! `k³` multiply-adds for a diagonal: a forward solve that fills the columns
//! from their first row and a back solve of all of them. Here column `j` is
//! one forward substitution of `e_j` that starts at row `j`, the zeros above
//! it never touched, and no back solve: `k³/6` multiply-adds.
//!
//! The sum has no cancellation, each term a square, where the back solve
//! forms `(A⁻¹)_jj` as a difference of products; the squares are summed to
//! a rounding ([`sum_squares`]), so what is left is the one substitution's
//! error. Against the exact diagonal of the same factor (floats of 320
//! bits, `inverse_columns_tests`), over the systems a wide `ewridge` solves
//! in its warm-up, the two forms' errors are of one size, a few roundings
//! at the factor's condition, and pooled the columns' is the smaller: a
//! root mean square of 1.3 to 1.6 last places against 1.9 to 2.9, a
//! largest of 30 against 83. So it is not `inverse_diagonal`'s bits, and a caller takes
//! it only where it says so (`ewridge`'s shares from [`WIDE_SHARES`]
//! columns).
//!
//! The columns are taken in near-equal bands of [`BAND`] or more ([`col_parts`]), cut by `k` alone, each band
//! one sequential faer solve on the trailing block of `L` that its columns
//! reach and its sums of squares in a fixed order, on the pool's threads:
//! the same bits in a pool of any size.

use faer::Par;
use faer::linalg::triangular_solve::solve_lower_triangular_in_place;
use faer::prelude::*;
use faer::reborrow::{Reborrow, ReborrowMut};

use super::SpdFactor;
use crate::pieces::{TILE, col_parts, spread};

/// The least order at which `ewridge` reads a solve's shares from
/// [`SpdFactor::inverse_diagonal_columns`]: the order from which
/// [`SpdFactor::inverse_diagonal`] cuts its own solves in two, under which a
/// read is a third of a millisecond and every fit keeps the bits it has.
pub(crate) const WIDE_SHARES: usize = 2 * TILE;

/// The fewest columns a band holds, from twice as many on. A band's solve runs over the rows from its
/// first column's down, so each of its columns pays for the rows above its
/// own, half a band on average, and the bands are what the pool's threads
/// share: a narrow band wastes less and spreads better, a wide one gives
/// the solve's matrix product more columns at once. Timed on arm64 at 500
/// to 1,500 columns, alone and in a pool of 4 and of 14: 48 is as fast alone
/// as 64 or 128 and the fastest of them in the pool of 14 (1.9 ms at 1,000
/// columns against 2.3 and 3.5), 32 a tenth slower alone at 1,500. The
/// bits follow it, as they follow the order of any sum.
const BAND: usize = 48;

/// `a + b` and what the sum rounded away, exactly (Knuth's two-sum).
#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// `Σ v_i²` of the squares as rounded, to about a rounding of the sum: eight
/// running sums over the whole eights, each carrying what its additions
/// rounded away (Kahan's sum), joined with what the joins round away kept
/// too, then the rest in order. A plain running sum of a column of a
/// thousand squares is off by a few last places of its own, which is the
/// size of the substitution's error it would be added to. The order is
/// fixed here, whatever the compiler's vector width.
#[inline]
fn sum_squares(v: &[f64]) -> f64 {
    const LANES: usize = 8;
    let (mut sum, mut lost) = ([0.0f64; LANES], [0.0f64; LANES]);
    let (eights, rest) = v.as_chunks::<LANES>();
    for c in eights {
        for i in 0..LANES {
            let y = c[i] * c[i] - lost[i];
            let t = sum[i] + y;
            lost[i] = (t - sum[i]) - y;
            sum[i] = t;
        }
    }
    // What the lanes still owe is subtracted; what the joins round away is
    // added back.
    let (mut total, mut low) = (0.0f64, 0.0f64);
    for i in 0..LANES {
        let (t, e) = two_sum(total, sum[i]);
        total = t;
        low += e - lost[i];
    }
    for &x in rest {
        let (t, e) = two_sum(total, x * x);
        total = t;
        low += e;
    }
    total + low
}

impl SpdFactor {
    /// The diagonal of `A⁻¹` as the squared norms of `L⁻¹`'s columns (the
    /// module docs): `k³/6` multiply-adds where [`Self::inverse_diagonal`]
    /// takes `k³`, and no farther from the exact diagonal, but not its bits.
    /// Finite wherever [`Self::inverse_is_finite`] says the inverse is: an
    /// entry of `L⁻¹` is at most that bound's `b`, and `k b² ≤ 1e300 / k`.
    pub(crate) fn inverse_diagonal_columns(&self) -> Vec<f64> {
        #[cfg(test)]
        COLUMNS_TAKEN.with(|t| t.set(t.get() + 1));
        let l = self.l.as_ref();
        let k = l.nrows();
        let mut x = Mat::<f64>::zeros(k, k);
        let mut bands = Vec::new();
        let mut c0 = 0;
        for band in col_parts(x.as_mut(), BAND) {
            let w = band.ncols();
            // The rows this band's columns reach: from its first column's.
            let (_, low) = band.split_at_row_mut(c0);
            bands.push((c0, low));
            c0 += w;
        }
        spread(bands, crate::pieces::degree(), |(c0, mut low)| {
            let n = low.nrows();
            for j in 0..low.ncols() {
                low[(j, j)] = 1.0;
            }
            solve_lower_triangular_in_place(l.submatrix(c0, c0, n, n), low.rb_mut(), Par::Seq);
            for j in 0..low.ncols() {
                let norm2 = {
                    let col = low.rb().col(j);
                    match col.try_as_col_major() {
                        Some(c) => sum_squares(&c.as_slice()[j..]),
                        // A matrix faer made is column-major: not reached.
                        None => (j..n).map(|i| col[i] * col[i]).sum(),
                    }
                };
                low[(j, j)] = norm2;
            }
        });
        (0..k).map(|i| x[(i, i)]).collect()
    }
}

// How many times this thread has taken the columns' diagonal.
#[cfg(test)]
thread_local! {
    pub(crate) static COLUMNS_TAKEN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
#[path = "inverse_columns_tests.rs"]
pub(crate) mod tests;
