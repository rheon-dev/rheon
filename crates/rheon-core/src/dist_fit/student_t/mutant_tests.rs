//! Student's t near the normal (below the switch to Fisher's expansion),
//! and its tails, against high-precision values and definitions.

use super::*;

/// `η = 9.9e-6`, `df` about 101,010, just under the switch to the expansion.
const NEAR_NORMAL: f64 = 9.9e-6;

/// mpmath 1.3 at 60 digits, `ν = 1/mpf(9.9e-6)`:
/// `betainc(ν/2, ½, 0, ν/(ν+z²), regularized=True) / 2` for `P(T ≤ −|z|)`.
/// Under the switch the distribution function solves the expansion for the
/// normal quantile by Newton's method; far out its derivative must be right
/// for the steps allowed to converge.
#[test]
fn the_near_normal_distribution_function_is_students() {
    for (z, want, rel) in [
        (-8.0, 6.286_296_768_828_305e-16, 1e-12),
        (-2.5, 0.006_210_451_653_382_589, 1e-13),
        (3.0, 0.998_649_772_882_287_2, 1e-14),
    ] {
        let got = cdf(z, NEAR_NORMAL);
        assert!((got / want - 1.0).abs() < rel, "{z}: {got:e} {want:e}");
    }
    // Farther out the expansion's own error grows as `z⁹η⁴`, so what is
    // asked is that the distribution function and the quantile, both of the
    // expansion, still undo each other.
    for z in [-37.5, -36.0, -30.0, -20.0, -8.0] {
        let back = ppf(cdf(z, NEAR_NORMAL), NEAR_NORMAL);
        assert!((back - z).abs() < 3e-13, "{z}: {back}");
    }
}

/// The quantile under the switch, `findroot` of the same distribution
/// function: the expansion's third order term is of order `10⁻¹⁵` of the
/// normal quantile there, and it is needed at the far ones.
#[test]
fn the_near_normal_quantile_is_students() {
    for (p, want) in [
        (1e-15, -7.942_604_681_607_792),
        (1e-30, -11.467_783_047_371_514),
    ] {
        let got = ppf(p, NEAR_NORMAL);
        assert!((got - want).abs() < 5e-14, "{p:e}: {got} {want}");
    }
}

/// An infinite value is past every quantile.
#[test]
fn the_near_normal_distribution_function_ends_at_zero_and_one() {
    assert_eq!(cdf(f64::INFINITY, 1e-6), 1.0);
    assert_eq!(cdf(f64::NEG_INFINITY, 1e-6), 0.0);
}

/// The survival function of a negative value is one less the distribution
/// function.
#[test]
fn the_pair_of_a_negative_value_adds_to_one() {
    for eta in [0.0, 0.2, NEAR_NORMAL] {
        let (f, s) = cdf_sf(-2.0, eta);
        assert_eq!(f, cdf(-2.0, eta));
        assert!((s - (1.0 - f)).abs() < 1e-15, "{eta}: {s}");
    }
}

/// The mean below the quantile is below the quantile, also where the density
/// at it has underflowed and the quotient `f/α` is taken whole. There a t of
/// few degrees of freedom to spare, `ηt² = 0.16`, and the normal both keep
/// it within the tail's own width of the quantile.
#[test]
fn the_shortfall_of_a_vanishing_level_is_just_below_its_quantile() {
    for eta in [0.0, 1e-4] {
        let alpha = 1e-310;
        let t = ppf(alpha, eta);
        assert!(
            log_density(t, eta) < libm::log(f64::MIN_POSITIVE),
            "{eta}: {t} {}",
            log_density(t, eta)
        );
        let es = lower_es(alpha, eta);
        assert!(es < t, "{eta}: {es} {t}");
        assert!(es > 1.002 * t, "{eta}: {es} {t}");
    }
}

/// A normal's log density far enough out that `z²` overflows is not a
/// certainty, `+∞`.
#[test]
fn the_log_density_far_out_is_never_positive() {
    let v = log_density(1e200, 0.0);
    assert!(v.is_nan() || v <= 0.0, "{v}");
}

/// The t is symmetric: half its mass is below 0, exactly, on every route to
/// its distribution function.
#[test]
fn half_the_mass_is_below_zero() {
    for eta in [0.0, 1e-6, 9.9e-6, 1e-5, 0.02, 0.2, 1.0, 3.0] {
        assert_eq!(cdf(0.0, eta), 0.5, "{eta}");
        assert_eq!(cdf(-0.0, eta), 0.5, "{eta}");
    }
}

/// The series' coefficients are their derivation. With `ν = 1/η`,
/// `C(η) = ln Γ((ν+1)/2) − ln Γ(ν/2) − ½ ln ν + ½ ln 2` has
/// `c_{n−1} = (1 − 2ⁿ) Bₙ / (n (n − 1))` for even `n` (Stirling's series with
/// the Bernoulli polynomials at ½) and nothing at even powers. The `η`
/// score's constant is `A = C′`, and
/// `I_η,η = 1/(2η²) − 2C′/η − C″ − (1 + 5η)/(2η² (1+η)(1+3η))`, whose
/// coefficient of `ηᵐ` is `−(m+2)(m+3) c_{m+2} − r_{m+2}/2` with
/// `r_k = 2(−1)ᵏ − (−3)ᵏ`.
#[test]
fn the_series_coefficients_are_their_derivation() {
    // Bernoulli's numbers B₂, B₄, …, B₂₂.
    const BERNOULLI: [(f64, f64); 11] = [
        (1.0, 6.0),
        (-1.0, 30.0),
        (1.0, 42.0),
        (-1.0, 30.0),
        (5.0, 66.0),
        (-691.0, 2_730.0),
        (7.0, 6.0),
        (-3_617.0, 510.0),
        (43_867.0, 798.0),
        (-174_611.0, 330.0),
        (854_513.0, 138.0),
    ];
    let c = |k: usize| -> f64 {
        if k.is_multiple_of(2) {
            return 0.0;
        }
        let n = k + 1;
        let (num, den) = BERNOULLI[n / 2 - 1];
        let nf = n as f64;
        (1.0 - (1u64 << n) as f64) * num / (den * nf * (nf - 1.0))
    };
    let near = |got: f64, want: f64| (got - want).abs() <= 1e-15 * want.abs();
    for k in 0..20 {
        assert!(near(C_SERIES[k], c(k)), "C {k}: {} {}", C_SERIES[k], c(k));
        let a = (k + 1) as f64 * c(k + 1);
        assert!(near(A_SERIES[k], a), "A {k}: {} {a}", A_SERIES[k]);
        let m = k + 2;
        let r = 2.0 * (-1.0_f64).powi(m as i32) - (-3.0_f64).powi(m as i32);
        let iee = -((m * (m + 1)) as f64) * c(m) - 0.5 * r;
        assert!(near(IEE_SERIES[k], iee), "I {k}: {} {iee}", IEE_SERIES[k]);
    }
}

/// Far out under the switch, where the tail's mass is under the smallest
/// double, the distribution function is exactly 0 below and 1 above.
#[test]
fn the_near_normal_distribution_function_far_out_is_0_and_1() {
    for eta in [1e-9, 1e-6, 9e-6] {
        for z in [1e4, 77_800.540_234_334_84, 285_640.970_318_824_34, 1e6, 1e7] {
            assert_eq!(cdf(z, eta), 1.0, "{eta} {z}");
            assert_eq!(cdf(-z, eta), 0.0, "{eta} {z}");
        }
    }
}

/// Far enough out that the expansion's seventh power passes the doubles
/// (`|z|` from about `9.4e43`), the distribution function is 0 or 1 as it is
/// just short of there. mpmath at 60 digits: the tail beyond `8e43` is under
/// `10^-4500000` at each of these `η`.
#[test]
fn the_near_normal_distribution_function_holds_past_the_expansions_range() {
    let eta = 9e-6;
    // Either side of where the first step is a number.
    assert!(expand(8e43, eta).is_finite() && !expand(1e44, eta).is_finite());
    for eta in [eta, 1e-6, 1e-12, 1e-300] {
        for z in [8e43, 1e44, 1e46, 1e60, 1e155, f64::MAX] {
            assert_eq!(cdf(z, eta), 1.0, "{z:e}, {eta:e}");
            assert_eq!(cdf(-z, eta), 0.0, "-{z:e}, {eta:e}");
            assert_eq!(cdf_sf(z, eta), (1.0, 0.0), "{z:e}, {eta:e}");
        }
    }
}
