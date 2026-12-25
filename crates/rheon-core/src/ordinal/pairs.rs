//! Each pair of classes' log-odds at a row, and its variance, from the cut
//! values' covariance (`ordinal`'s module docs, *Serving*).

use super::OrdinalLink;
use super::fit::{Cats, at};

/// The variance of `ln p_a − ln p_b`, `a < b`, at the row `cats` was read
/// at, given `cov`, the packed covariance of the cut values `θ_j − η`:
///
/// ```text
/// ∇ ln p_c = B_c e_c − A_c e_{c−1},    s²_ab = (∇ ln p_a − ∇ ln p_b)' cov (∇ ln p_a − ∇ ln p_b)
/// ```
///
/// `lo` and `hi` the ratios `A` and `B`, both 0 past the ends: [`Cats`]' own
/// for the row's variance, [`ShareRatios`]' for the shares'. Not a number
/// where a class has no probability in the doubles, whose log-odds nothing
/// places.
pub(super) fn log_odds_variance(
    cats: &Cats,
    (lo, hi): (&[f64], &[f64]),
    cov: &[f64],
    a: usize,
    b: usize,
) -> f64 {
    if !(cats.scored(a) && cats.scored(b)) {
        return f64::NAN;
    }
    let q = cats.p.len() - 1;
    // The cuts under and over each class; an end's coefficient is 0, so the
    // cut it is written at does not matter. Neighbours share the one between
    // them, where the two coefficients are of one sign.
    let terms = [
        (a.saturating_sub(1), -lo[a]),
        (a.min(q - 1), hi[a]),
        (b - 1, lo[b]),
        (b.min(q - 1), -hi[b]),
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

/// The link's factor at a cumulative share `p`, `f/(F S)` at `F⁻¹(p)`: how
/// fast the cumulative log-odds move with the cut value there.
pub(super) fn link_factor(link: OrdinalLink, p: f64) -> f64 {
    link.uniform_density(p) / (p * (1.0 - p))
}

/// [`Cats`]' ratios with the link's factor read at the stream's cumulative
/// shares and not at the row. With `h = f/(F S)`,
///
/// ```text
/// A_c = h_{c−1} F_{c−1} S_{c−1}/p_c,    B_c = h_c F_c S_c/p_c
/// ```
///
/// where `F S/p` is bounded and `h` is 1 under the logit, near `|u|` in the
/// probit's tails and near `e^u` in the cloglog's upper one: these put
/// `k_j`, [`link_factor`] at `P_j = π_0 + … + π_j`, in place of `h_j`.
#[derive(Debug, Clone, Default)]
pub(super) struct ShareRatios {
    pub lo: Vec<f64>,
    pub hi: Vec<f64>,
}

impl ShareRatios {
    pub(super) fn read(&mut self, link: OrdinalLink, cats: &Cats, shares: &[f64]) {
        let q = shares.len() - 1;
        self.lo.clear();
        self.hi.clear();
        self.lo.push(0.0);
        let mut below = 0.0;
        for (j, share) in shares[..q].iter().enumerate() {
            below += share;
            let k = link_factor(link, below);
            let fs = cats.lf[j] + cats.ls[j];
            self.hi.push(k * (fs - cats.logp[j]).exp());
            self.lo.push(k * (fs - cats.logp[j + 1]).exp());
        }
        self.hi.push(0.0);
    }
}

#[cfg(test)]
#[path = "pairs_tests.rs"]
mod pairs_tests;
