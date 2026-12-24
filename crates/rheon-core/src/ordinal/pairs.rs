//! Each pair of classes' log-odds at a row, and its variance, from the cut
//! values' covariance (`ordinal`'s module docs, *Serving*).

use super::fit::{Cats, at};

/// The variance of `ln p_a − ln p_b`, `a < b`, at the row `cats` was read
/// at, given `cov`, the packed covariance of the cut values `θ_j − η`:
///
/// ```text
/// ∇ ln p_c = B_c e_c − A_c e_{c−1},    s²_ab = (∇ ln p_a − ∇ ln p_b)' cov (∇ ln p_a − ∇ ln p_b)
/// ```
///
/// `A_c` and `B_c` [`Cats`]' ratios, both 0 past the ends. Not a number
/// where a class has no probability in the doubles, whose log-odds nothing
/// places.
pub(super) fn log_odds_variance(cats: &Cats, cov: &[f64], a: usize, b: usize) -> f64 {
    if !(cats.scored(a) && cats.scored(b)) {
        return f64::NAN;
    }
    let q = cats.p.len() - 1;
    // The cuts under and over each class; an end's coefficient is 0, so the
    // cut it is written at does not matter. Neighbours share the one between
    // them, where the two coefficients are of one sign.
    let terms = [
        (a.saturating_sub(1), -cats.a[a]),
        (a.min(q - 1), cats.b[a]),
        (b - 1, cats.a[b]),
        (b.min(q - 1), -cats.b[b]),
    ];
    let mut s2 = 0.0;
    for (n, &(i, gi)) in terms.iter().enumerate() {
        s2 += gi * gi * cov[at(i, i)];
        for &(j, gj) in &terms[..n] {
            s2 += 2.0 * gi * gj * cov[if i >= j { at(i, j) } else { at(j, i) }];
        }
    }
    // A sum of squares, but for its rounding; a NaN stays one.
    if s2 < 0.0 { 0.0 } else { s2 }
}
