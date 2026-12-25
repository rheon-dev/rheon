//! The three latent distributions of a cumulative-link model, as `ordinal`
//! reads them: each one's log distribution function, log survival
//! function and log density at `u`, and its quantile for the start.
//!
//! ```text
//! logit     F(u) = 1/(1 + e^−u)        ln F = −softplus(−u)   ln S = −softplus(u)   ln f = ln F + ln S
//! probit    F(u) = Φ(u)                ln S(u) = ln F(−u)     ln f = −u²/2 − ln √(2π)
//! cloglog   F(u) = 1 − exp(−e^u)       ln S = −e^u            ln F = ln(−expm1(−e^u))   ln f = u − e^u
//! ```
//!
//! Each is read in logarithms, so that a category whose probability is far
//! below the doubles' resolution near 1 keeps its digits: a category's
//! probability is formed from the two tails it lies in (`ordinal`'s module
//! docs), never as a difference of two numbers near 1. The probit's `Φ` is
//! [`crate::special::norm_cdf`] (the `libm` crate's `erfc`, a
//! special function with no platform counterpart) down to `u = −30`,
//! `Φ(−30) ≈ 4.9e-198`, and past it the asymptotic series
//!
//! ```text
//! ln Φ(u) = −u²/2 − ln √(2π) − ln(−u) + ln(1 − u⁻² + 3u⁻⁴ − 15u⁻⁶ + 105u⁻⁸ − 945u⁻¹⁰)
//! ```
//!
//! whose next term is below `2e-14` of the sum there. Every other function
//! is the platform's (`exp`, `ln`, `ln_1p`, `exp_m1`).

use serde::{Deserialize, Serialize};

/// `ln √(2π)`.
const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_7;

/// Where the probit's log distribution function leaves `norm_cdf` for its
/// asymptotic series (the module docs).
const PROBIT_SERIES_BELOW: f64 = -30.0;

/// The latent distribution `F` of a cumulative-link model: `P(y ≤ c | x) =
/// F(θ_c − x'β − o)`. The names are statsmodels' `OrderedModel(distr=...)`
/// words for the two it names, and `glm`'s link for the third.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrdinalLink {
    /// The logistic distribution: the proportional-odds model.
    Logit,
    /// The standard normal distribution.
    Probit,
    /// The minimum extreme-value (Gumbel) distribution, `F(u) = 1 −
    /// exp(−e^u)`: the proportional-hazards model of a grouped duration.
    Cloglog,
}

impl OrdinalLink {
    /// The spec's word.
    pub fn name(self) -> &'static str {
        match self {
            Self::Logit => "logit",
            Self::Probit => "probit",
            Self::Cloglog => "cloglog",
        }
    }

    /// The link a spec's word names, or the refusal naming the three.
    pub fn parse(word: Option<&str>) -> Result<Self, String> {
        match word {
            None | Some("logit") => Ok(Self::Logit),
            Some("probit") => Ok(Self::Probit),
            Some("cloglog") => Ok(Self::Cloglog),
            Some(other) => Err(format!(
                "ordinal: link must be \"logit\", \"probit\" or \"cloglog\", but it is {other:?}. \
                 Use one of those words."
            )),
        }
    }

    /// `(ln F(u), ln S(u), ln f(u))` at `u`; at `u = ±∞` the limits.
    #[inline]
    pub(crate) fn logs(self, u: f64) -> (f64, f64, f64) {
        match self {
            Self::Logit => {
                let lf = -softplus(-u);
                let ls = -softplus(u);
                (lf, ls, lf + ls)
            }
            Self::Probit => {
                let lf = ln_norm_cdf(u);
                let ls = ln_norm_cdf(-u);
                (lf, ls, -0.5 * u * u - LN_SQRT_2PI)
            }
            Self::Cloglog => {
                let e = u.exp();
                let ls = -e;
                let lf = (-(-e).exp_m1()).ln();
                (lf, ls, u - e)
            }
        }
    }

    /// `F⁻¹(p)` for `p` in `(0, 1)`: the start's thresholds.
    pub(crate) fn quantile(self, p: f64) -> f64 {
        match self {
            Self::Logit => (p / (1.0 - p)).ln(),
            Self::Probit => crate::special::ndtri(p),
            Self::Cloglog => (-(-p).ln_1p()).ln(),
        }
    }

    /// `f(F⁻¹(p))` for `p` in `(0, 1)`: the latent density at the `p`-quantile,
    /// used by the solve's damping matrix at uniform `1/C` class shares.
    #[inline]
    pub(crate) fn uniform_density(self, p: f64) -> f64 {
        match self {
            Self::Logit => p * (1.0 - p),
            Self::Probit => {
                let u = crate::special::ndtri(p);
                (-0.5 * u * u - LN_SQRT_2PI).exp()
            }
            Self::Cloglog => -(1.0 - p) * (-p).ln_1p(),
        }
    }

    /// `f'(u)` from `(u, ln F(u), ln S(u), ln f(u))` ([`Self::logs`]), returning
    /// `0` in far tails where `f(u)` underflows to avoid `0 * inf = NaN`.
    #[inline]
    pub(crate) fn density_deriv(self, u: f64, lf: f64, ls: f64, ld: f64) -> f64 {
        if !(u.is_finite() && ld.is_finite() && ld > -745.0) {
            return 0.0;
        }
        match self {
            Self::Logit => ld.exp() * (ls.exp() - lf.exp()),
            Self::Probit => -u * ld.exp(),
            Self::Cloglog => -u.exp_m1() * ld.exp(),
        }
    }

    /// `f''(u)`, returning `0` in far tails where `f(u)` underflows.
    #[inline]
    pub(crate) fn density_second_deriv(self, u: f64) -> f64 {
        if !u.is_finite() {
            return 0.0;
        }
        let (_, _, ld) = self.logs(u);
        if !(ld.is_finite() && ld > -745.0) {
            return 0.0;
        }
        let f = ld.exp();
        match self {
            Self::Logit => f * (1.0 - 6.0 * f),
            Self::Probit => (u * u - 1.0) * f,
            Self::Cloglog => {
                let eu = u.exp();
                (1.0 - 3.0 * eu + eu * eu) * f
            }
        }
    }
}

/// `ln(1 + e^z)`, with no `exp` of a large positive number.
#[inline]
fn softplus(z: f64) -> f64 {
    if z > 0.0 {
        z + (-z).exp().ln_1p()
    } else {
        z.exp().ln_1p()
    }
}

/// `ln Φ(u)`, to its digits in both tails (the module docs).
#[inline]
fn ln_norm_cdf(u: f64) -> f64 {
    if u.is_nan() {
        return f64::NAN;
    }
    if u > 0.0 {
        // `Φ(u) = 1 − Φ(−u)`, its digits in the small `Φ(−u)`.
        return (-crate::special::norm_cdf(-u)).ln_1p();
    }
    if u >= PROBIT_SERIES_BELOW {
        return crate::special::norm_cdf(u).ln();
    }
    if u == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    let r = 1.0 / (u * u);
    let series = 1.0 - r * (1.0 - r * (3.0 - r * (15.0 - r * (105.0 - r * 945.0))));
    -0.5 * u * u - LN_SQRT_2PI - (-u).ln() + series.ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each link's logs against their definitions in plain arithmetic where
    /// those keep their digits, and the three identities `F + S = 1`, `f =
    /// F'` (a central difference) and `F(F⁻¹(p)) = p`.
    #[test]
    fn the_logs_are_the_distributions() {
        for link in [
            OrdinalLink::Logit,
            OrdinalLink::Probit,
            OrdinalLink::Cloglog,
        ] {
            for &u in &[-6.0, -2.5, -1.0, -0.3, 0.0, 0.4, 1.7, 3.0, 5.5] {
                let (lf, ls, ld) = link.logs(u);
                assert!((lf.exp() + ls.exp() - 1.0).abs() < 1e-14, "{link:?} {u}");
                let h = 1e-5;
                let d = (link.logs(u + h).0.exp() - link.logs(u - h).0.exp()) / (2.0 * h);
                assert!(
                    (d - ld.exp()).abs() < 1e-8,
                    "{link:?} {u}: {d} {}",
                    ld.exp()
                );
                // The quantile and density-at-quantile where `F(u)` keeps the digits to invert.
                if ls > -20.0 {
                    let p = lf.exp();
                    assert!((link.quantile(p) - u).abs() < 1e-7, "{link:?} {u}");
                    assert!(
                        (link.uniform_density(p) - ld.exp()).abs() < 1e-7,
                        "{link:?} {u}"
                    );
                }
            }
        }
        let (lf, ls, _) = OrdinalLink::Logit.logs(0.7);
        assert!((lf - (1.0 / (1.0 + (-0.7f64).exp())).ln()).abs() < 1e-15);
        assert!((ls - (1.0 / (1.0 + 0.7f64.exp())).ln()).abs() < 1e-15);
        let (lf, ls, _) = OrdinalLink::Cloglog.logs(0.7);
        assert!((ls + 0.7f64.exp()).abs() < 1e-15);
        assert!((lf - (1.0 - (-(0.7f64.exp())).exp()).ln()).abs() < 1e-15);
    }

    /// The probit's far lower tail: the series meets `norm_cdf` where both
    /// hold digits, and goes on past `norm_cdf`'s underflow, where `ln Φ`
    /// is `−u²/2` to leading order.
    #[test]
    fn the_probit_tail_keeps_its_digits() {
        let at = |u: f64| crate::special::norm_cdf(u).ln();
        for &u in &[-29.0, -30.0, -31.0, -35.0] {
            let r = 1.0 / (u * u);
            let series = 1.0 - r * (1.0 - r * (3.0 - r * (15.0 - r * (105.0 - r * 945.0))));
            let asym = -0.5 * u * u - LN_SQRT_2PI - (-u).ln() + series.ln();
            assert!(((asym - at(u)) / at(u)).abs() < 1e-13, "{u}");
        }
        let far = ln_norm_cdf(-60.0);
        assert!(far.is_finite() && (far + 1800.0).abs() < 10.0);
        assert_eq!(ln_norm_cdf(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert_eq!(ln_norm_cdf(f64::INFINITY), 0.0);
        // The upper tail: `ln Φ(9)` is `−Φ(−9)`, not 0.
        assert!((ln_norm_cdf(9.0) + crate::special::norm_cdf(-9.0)).abs() < 1e-30);
    }

    #[test]
    fn a_word_names_one_link() {
        assert_eq!(OrdinalLink::parse(None), Ok(OrdinalLink::Logit));
        for l in [
            OrdinalLink::Logit,
            OrdinalLink::Probit,
            OrdinalLink::Cloglog,
        ] {
            assert_eq!(OrdinalLink::parse(Some(l.name())), Ok(l));
        }
        let e = OrdinalLink::parse(Some("loglog")).unwrap_err();
        assert!(e.contains("\"loglog\""), "{e}");
    }

    /// `density_deriv` and `density_second_deriv` match central differences
    /// across all three links and stay finite (0, never NaN) in extreme tails.
    #[test]
    fn density_derivatives_match_differences_and_guard_tails() {
        let h = 1e-5;
        for link in [
            OrdinalLink::Logit,
            OrdinalLink::Probit,
            OrdinalLink::Cloglog,
        ] {
            for &u in &[-5.0, -2.0, -0.4, 0.0, 0.7, 2.0, 4.0] {
                let (lf, ls, ld) = link.logs(u);
                let fp = link.density_deriv(u, lf, ls, ld);
                let fd1 = (link.logs(u + h).2.exp() - link.logs(u - h).2.exp()) / (2.0 * h);
                assert!(
                    (fp - fd1).abs() <= 1e-7 * (1.0 + fd1.abs()),
                    "{link:?} u={u}: fp={fp:e} fd={fd1:e}"
                );
                let fpp = link.density_second_deriv(u);
                let (lf_p, ls_p, ld_p) = link.logs(u + h);
                let (lf_m, ls_m, ld_m) = link.logs(u - h);
                let fd2 = (link.density_deriv(u + h, lf_p, ls_p, ld_p)
                    - link.density_deriv(u - h, lf_m, ls_m, ld_m))
                    / (2.0 * h);
                assert!(
                    (fpp - fd2).abs() <= 1e-6 * (1.0 + fd2.abs()),
                    "{link:?} u={u}: fpp={fpp:e} fd2={fd2:e}"
                );
            }
            for &u in &[-1000.0, 1000.0, 1e100, f64::INFINITY, f64::NEG_INFINITY] {
                let (lf, ls, ld) = link.logs(u);
                assert_eq!(link.density_deriv(u, lf, ls, ld), 0.0, "{link:?} u={u}");
                assert_eq!(link.density_second_deriv(u), 0.0, "{link:?} u={u}");
            }
            for &u in &[-40.0, 40.0, 709.5, 720.0] {
                let (lf, ls, ld) = link.logs(u);
                let fp = link.density_deriv(u, lf, ls, ld);
                let fpp = link.density_second_deriv(u);
                assert!(fp.is_finite() && fpp.is_finite(), "{link:?} {u}");
                if link == OrdinalLink::Cloglog && u > 10.0 {
                    assert_eq!(fp, 0.0, "cloglog u={u}");
                    assert_eq!(fpp, 0.0, "cloglog u={u}");
                }
            }
        }
    }
}

#[cfg(test)]
mod tail_tests;
