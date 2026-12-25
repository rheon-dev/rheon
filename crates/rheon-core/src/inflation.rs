//! The noise gate's statistic and the residual spread's deflator: what a
//! least-squares fit's estimation error adds to the error of a row it has
//! not seen.
//!
//! A fit of `p` coefficients from rows of Kish's size `n = (Σw)² / Σw²`
//! predicts a row it has not seen with an error whose variance over the
//! noise's is `1 + V`, `V = E[x' A⁻¹ G₂ A⁻¹ x]` (`A = Σ w z z'`, `G₂ = Σ w²
//! z z'`). At equal weights and Gaussian features `V = p / (n - p - 1)`
//! exactly: the mean of an inverse Wishart matrix. To second order in `r =
//! p / n`, `V = r + c r²` with `c = 3 - 2 S₃ W / Q²` (`S₃ = Σ w³`), and
//! `S₃ W ≥ Q²` by Cauchy-Schwarz, so at a given Kish size equal weights are
//! the worst case: `sqrt(1 + p / (n - p - 1))` bounds the inflation of every
//! weight profile, and is exact where the bound binds. It is infinite where
//! `n ≤ p + 1`: at `n = p + 1` rows of equal weight the fit passes through
//! every row it has seen and the next row's error has no finite variance.
//!
//! [`InflationForm::Bound`] is that statistic, the gate's and the spread's.
//! [`InflationForm::InSample`] is the mean leverage of the rows already in
//! the fit, `sqrt(1 + p / n)`, which the gate read before: it reads 0.33
//! where a fresh row's `V` is 0.53 (ten coefficients, 30 rows) and 0.83
//! where it is 13.5 (12 rows), and served rows at many times the noise. A
//! state saved under it goes on under it (rule 5, tier (c)): it is the
//! form every model's state defaults to, and a spec sets `Bound`.

use serde::{Deserialize, Serialize};

/// Which statistic a model's noise gate reads, and whether its residual
/// spread is folded deflated by it ([`crate::OnlineModel::spread_inflation_into`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InflationForm {
    /// `sqrt(1 + edf / n_kish)`, the rows already fitted: every state saved
    /// before the bound, which goes on reading it, with the spread folded
    /// raw and the first solve at a weight of a row per coefficient.
    #[default]
    InSample,
    /// `sqrt(1 + edf / (n_kish - edf - 1))`, a row the fit has not seen,
    /// infinite where the denominator is not positive; the first solve at
    /// Kish's size of a row per coefficient; the spread folded deflated.
    Bound,
}

impl InflationForm {
    /// Whether this is [`Self::Bound`].
    #[inline]
    pub fn is_bound(self) -> bool {
        self == Self::Bound
    }

    /// The statistic at `edf` coefficients and Kish's size `n`; `None`
    /// where it cannot be formed (`n` not positive, `edf` not a number), as
    /// a model reads a slot it leaves infinite.
    #[inline]
    pub fn ratio(self, edf: f64, n: f64) -> Option<f64> {
        if !(n > 0.0 && edf.is_finite()) {
            return None;
        }
        Some(match self {
            Self::InSample => (1.0 + edf / n).sqrt(),
            Self::Bound => bound_ratio(edf, n),
        })
    }
}

/// Serde's `skip_serializing_if` for a form: `InSample`, every state's
/// default, is not written by a model whose state predates the field.
pub(crate) fn is_in_sample(form: &InflationForm) -> bool {
    *form == InflationForm::InSample
}

/// `sqrt(1 + p / (n - p - 1))`, infinite where `n - p - 1` is not positive
/// (or `n` is not a number).
#[inline]
pub fn bound_ratio(p: f64, n: f64) -> f64 {
    let d = n - p - 1.0;
    // `n` as computed carries a few roundings, and within them of `p + 1`
    // it is `p + 1`: rows of equal weight at another scale would otherwise
    // read a finite ratio of `1e8` where the exact count reads infinite.
    if d > (p + 1.0) * KISH_ROUNDING {
        (1.0 + p / d).sqrt()
    } else {
        f64::INFINITY
    }
}

/// The relative rounding a computed Kish size `W² / Q` is read within at a
/// count it is compared with: the square, the quotient and each sum's last
/// addition, a few units of `ε`, with room to spare; far below any real
/// difference between two weight profiles' sizes. Three rows of weight
/// 0.01 read `2.9999999999999996`.
pub(crate) const KISH_ROUNDING: f64 = 16.0 * f64::EPSILON;

#[cfg(test)]
mod tests {
    use super::*;

    /// The bound is the inverse Wishart mean's trace: `tr E[W⁻¹] = p / (n -
    /// p - 1)` for `W ~ Wishart(n, I_p)`, checked against a Monte Carlo of
    /// `x' (X'X)⁻¹ x` read through `crate::oracle`'s LU, which shares no
    /// arithmetic with the formula.
    #[test]
    fn the_bound_is_a_fresh_rows_mean_variance_at_equal_weights() {
        // Standard normals from a seeded LCG (Box-Muller).
        let mut s: u64 = 7;
        let mut uniform = move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
        };
        let mut normal = move || {
            let (a, b) = (uniform(), uniform());
            (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
        };
        for (p, n) in [(3usize, 9usize), (4, 12), (5, 20)] {
            let reps = 20_000;
            let mut sum = 0.0;
            for _ in 0..reps {
                let mut a = vec![0.0; p * p];
                for _ in 0..n {
                    let row: Vec<f64> = (0..p).map(|_| normal()).collect();
                    for i in 0..p {
                        for j in 0..p {
                            a[i * p + j] += row[i] * row[j];
                        }
                    }
                }
                let fresh: Vec<f64> = (0..p).map(|_| normal()).collect();
                sum += crate::oracle::quad_form(&a, &fresh);
            }
            let mc = sum / reps as f64;
            let want = bound_ratio(p as f64, n as f64).powi(2) - 1.0;
            // A heavy-tailed mean of 20,000 draws: within 6%.
            assert!(
                (mc / want - 1.0).abs() < 0.06,
                "p {p} n {n}: {mc} vs {want}"
            );
        }
    }

    #[test]
    fn both_sides_of_the_denominator() {
        assert!(bound_ratio(4.0, 5.0).is_infinite());
        assert!(bound_ratio(4.0, 4.5).is_infinite());
        // Within the rounding of `p + 1` is `p + 1`, on both sides of it.
        assert!(bound_ratio(4.0, 5.0 * (1.0 + 4.0 * f64::EPSILON)).is_infinite());
        assert!(bound_ratio(4.0, 5.0 * (1.0 + 32.0 * f64::EPSILON)).is_finite());
        assert_eq!(bound_ratio(4.0, 6.0), 5f64.sqrt());
        assert!(bound_ratio(4.0, f64::NAN).is_infinite());
        assert_eq!(InflationForm::Bound.ratio(4.0, 0.0), None);
        assert_eq!(InflationForm::InSample.ratio(4.0, 8.0), Some(1.5f64.sqrt()));
        assert_eq!(InflationForm::Bound.ratio(f64::NAN, 8.0), None);
        // The bound reads above the in-sample form everywhere it is finite.
        for n in [6.5, 10.0, 100.0, 1e6] {
            let (b, i) = (
                InflationForm::Bound.ratio(4.0, n).unwrap(),
                InflationForm::InSample.ratio(4.0, n).unwrap(),
            );
            assert!(b > i, "{n}");
        }
    }
}

#[cfg(test)]
mod mutant_tests;
