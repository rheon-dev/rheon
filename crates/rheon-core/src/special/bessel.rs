//! The modified Bessel functions of the second kind of orders 0 and 1,
//! exponentially scaled: `K₀(x) eˣ` and `K₁(x) eˣ` for `x > 0`, the pair the
//! normal inverse Gaussian's density and scores read.
//!
//! Both come from one evaluation, by the method of Temme (1975) as Press,
//! Teukolsky, Vetterling and Flannery's `bessik` writes it, at order `μ = 0`:
//!
//! - **`x < 2`**: Temme's series. With `f₀ = −ln(x/2) − γ` (Euler's
//!   constant), `p₀ = q₀ = ½`, `c₀ = 1` and, for `i ≥ 1`,
//!   `fᵢ = (i fᵢ₋₁ + pᵢ₋₁ + qᵢ₋₁)/i²`, `cᵢ = cᵢ₋₁ (x²/4)/i`,
//!   `pᵢ = pᵢ₋₁/i`, `qᵢ = qᵢ₋₁/i`:
//!
//!   ```text
//!   K₀(x) = Σ cᵢ fᵢ,      K₁(x) = (2/x) Σ cᵢ (pᵢ − i fᵢ)
//!   ```
//!
//!   which at `μ = 0` is the series `K₀ = −(ln(x/2) + γ) I₀(x) + Σ Hₖ
//!   (x²/4)ᵏ/(k!)²` (Abramowitz and Stegun 9.6.13) summed in a form whose
//!   terms are all of one sign. Its cancellation is at most `e^{2x} ε`, a
//!   few ulps below 2.
//! - **`x ≥ 2`**: Steed's continued fraction CF2 (Thompson and Barnett
//!   1987), which gives `K₀(x) = √(π/2x) e⁻ˣ / s` and `K₁(x) = K₀(x) (x +
//!   ½ − h)/x` from the fraction `h` and the sum `s`, both of which converge
//!   in a few dozen terms there; the scaled forms drop `e⁻ˣ`.
//! - **`x ≥ 10⁸`**: Hankel's expansion (Abramowitz and Stegun 9.7.2),
//!   `K_ν(x) eˣ = √(π/2x) Σ_k a_k(ν)/xᵏ`, `a_k = ∏_{j ≤ k} (4ν² − (2j −
//!   1)²)/(k! 8ᵏ)`, to four terms.
//!
//! Held to mpmath's `besselk` at fifty digits by the second-opinion tests of
//! the special functions.
//!
//! **Math library.** Implements special functions (`K₀`, `K₁`) with no
//! platform counterpart on Rust's `f64`, using `libm` so callers whose
//! optimizers depend on them agree across platforms.

use std::f64::consts::{EULER_GAMMA as EULER, PI};

/// The relative size of a term at which a sum stops.
const EPS: f64 = 1e-17;
/// A safety bound on either sum's terms: each converges long before.
const MAX_TERMS: usize = 500;
/// The argument from which Hankel's asymptotic expansion replaces Steed's
/// fraction: there its first four terms are exact to far below a double's
/// resolution, and the fraction, whose recurrence `q` grows as a power of
/// `2(1 + x)` a term, can overflow before its sum's stop is read (`K₁` at
/// `x = 2.01·10²⁰` was not a number).
const ASYMPTOTIC: f64 = 1e8;

/// `(K₀(x) eˣ, K₁(x) eˣ)` for `x > 0`; `(0, 0)` at `+∞`, and NaN for `x ≤ 0`
/// or NaN.
pub fn bessel_k01e(x: f64) -> (f64, f64) {
    if x.is_nan() || x <= 0.0 {
        return (f64::NAN, f64::NAN);
    }
    if x.is_infinite() {
        return (0.0, 0.0);
    }
    if x >= ASYMPTOTIC {
        // Hankel's expansion, its fourth term under 10⁻³³ of the first.
        let r = 1.0 / x;
        let front = libm::sqrt(PI / (2.0 * x));
        let k0 = front * (1.0 - r * (0.125 - r * (9.0 / 128.0 - r * (225.0 / 3072.0))));
        let k1 = front * (1.0 + r * (0.375 - r * (15.0 / 128.0 - r * (315.0 / 3072.0))));
        return (k0, k1);
    }
    if x < 2.0 {
        let x2 = 0.5 * x;
        let dd = x2 * x2;
        let mut ff = -libm::log(x2) - EULER;
        let (mut p, mut q, mut c) = (0.5, 0.5, 1.0);
        let mut sum = ff;
        let mut sum1 = p;
        for i in 1..MAX_TERMS {
            #[cfg(test)]
            super::gamma::costs::step();
            let fi = i as f64;
            ff = (fi * ff + p + q) / (fi * fi);
            c *= dd / fi;
            p /= fi;
            q /= fi;
            let del = c * ff;
            sum += del;
            sum1 += c * (p - fi * ff);
            if del.abs() < sum.abs() * EPS {
                break;
            }
        }
        let e = libm::exp(x);
        (sum * e, sum1 * (2.0 / x) * e)
    } else {
        let a1 = 0.25;
        let mut b = 2.0 * (1.0 + x);
        let mut d = 1.0 / b;
        let mut h = d;
        let mut delh = d;
        let (mut q1, mut q2) = (0.0, 1.0);
        let mut q = a1;
        let mut c = a1;
        let mut a = -a1;
        let mut s = 1.0 + q * delh;
        for i in 1..MAX_TERMS {
            let fi = i as f64;
            a -= 2.0 * fi;
            c = -a * c / (fi + 1.0);
            let qnew = (q1 - b * q2) / a;
            q1 = q2;
            q2 = qnew;
            q += c * qnew;
            b += 2.0;
            d = 1.0 / (b + a * d);
            delh *= b * d - 1.0;
            h += delh;
            let dels = q * delh;
            s += dels;
            if (dels / s).abs() < EPS {
                break;
            }
        }
        let h = a1 * h;
        let k0 = libm::sqrt(PI / (2.0 * x)) / s;
        (k0, k0 * (x + 0.5 - h) / x)
    }
}

/// `K₀(x) eˣ`, the exponentially scaled modified Bessel function of the
/// second kind of order 0 (scipy's `k0e`).
pub fn bessel_k0e(x: f64) -> f64 {
    bessel_k01e(x).0
}

/// `K₁(x) eˣ`, the exponentially scaled modified Bessel function of the
/// second kind of order 1 (scipy's `k1e`).
pub fn bessel_k1e(x: f64) -> f64 {
    bessel_k01e(x).1
}

#[cfg(test)]
mod tests {
    use super::*;

    /// mpmath's `besselk(n, x) * exp(x)` at 30 digits, rounded to 20.
    const MPMATH: [(f64, f64, f64); 10] = [
        (1e-8, 18.536612444976903, 100000000.99999991),
        (0.01, 4.768694028544462, 100.97864845824004),
        (0.5, 1.5241093857739094, 2.731009708211786),
        (1.0, 1.144463079806895, 1.6361534862632583),
        (1.9999, 0.8415874065986028, 1.0335093314872252),
        (2.0, 0.8415682150707714, 1.0334768470686886),
        (3.7, 0.6322180591987407, 0.7130065010495761),
        (10.0, 0.39163193443659866, 0.41076657059578875),
        (40.0, 0.19755558495729816, 0.20000996725443349),
        (700.0, 0.04736236945461357, 0.04739618765349454),
    ];

    #[test]
    fn agrees_with_mpmath() {
        for (x, k0, k1) in MPMATH {
            let (g0, g1) = bessel_k01e(x);
            assert!(
                (g0 - k0).abs() <= 8.0 * f64::EPSILON * k0,
                "K0e({x}): {g0} vs {k0}"
            );
            assert!(
                (g1 - k1).abs() <= 8.0 * f64::EPSILON * k1,
                "K1e({x}): {g1} vs {k1}"
            );
        }
    }

    #[test]
    fn the_two_branches_meet_at_two() {
        let below = bessel_k01e(2.0 - 1e-12);
        let at = bessel_k01e(2.0);
        assert!((below.0 - at.0).abs() < 1e-11 && (below.1 - at.1).abs() < 1e-11);
    }

    /// Both sides of the switch to Hankel's expansion at `10⁸`, and far past
    /// it, where Steed's fraction once overflowed into not a number: each
    /// against the expansion's two leading terms, whose third is under
    /// `10⁻¹⁶` of the first from `10⁸` on.
    #[test]
    fn far_out_both_forms_are_the_expansion() {
        for x in [
            1e8 * (1.0 - 1e-12),
            1e8,
            1e10,
            2.011_560_844_971_487e20,
            1e100,
            1e300,
        ] {
            let (k0, k1) = bessel_k01e(x);
            let front = (PI / (2.0 * x)).sqrt();
            let (w0, w1) = (front * (1.0 - 0.125 / x), front * (1.0 + 0.375 / x));
            assert!(
                (k0 - w0).abs() <= 4.0 * f64::EPSILON * w0,
                "K0e({x}): {k0} vs {w0}"
            );
            assert!(
                (k1 - w1).abs() <= 4.0 * f64::EPSILON * w1,
                "K1e({x}): {k1} vs {w1}"
            );
        }
    }

    /// Below 2 the series stops as soon as its terms are under the sum's
    /// rounding, in a dozen terms or fewer.
    #[test]
    fn the_series_stops_once_its_terms_no_longer_count() {
        use super::super::gamma::costs;
        for x in [1e-8, 0.5, 1.9999] {
            costs::take_steps();
            let (k0, _) = bessel_k01e(x);
            let steps = costs::take_steps();
            assert!(k0 > 0.0 && steps <= 14, "{x}: {steps} terms");
        }
    }

    #[test]
    fn outside_the_domain_is_not_a_number() {
        assert!(bessel_k0e(0.0).is_nan() && bessel_k1e(-1.0).is_nan());
        assert!(bessel_k0e(f64::NAN).is_nan());
        assert_eq!(bessel_k01e(f64::INFINITY), (0.0, 0.0));
    }
}
