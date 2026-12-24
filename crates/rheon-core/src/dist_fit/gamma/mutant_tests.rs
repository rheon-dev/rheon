//! The gamma family's special functions and density against their
//! definitions, at the points where one operator or one term decides.

use super::*;

/// `ζ(2) = π²/6` and `ζ(3)`.
const ZETA2: f64 = std::f64::consts::PI * std::f64::consts::PI / 6.0;
const ZETA3: f64 = 1.202_056_903_159_594_3;

/// Stirling's tail is what is left of `ln Γ(a)` once
/// `(a − ½) ln a − a + ½ ln 2π` is taken off, here by mpmath at 60 digits.
/// At `a = 20`, the smallest it is asked for, the series cut after `a⁻⁹` is
/// `1·10⁻¹⁷` off and one cut after `a⁻⁷` is `1.6·10⁻¹⁵` off. The difference
/// itself cannot be taken in doubles to this: `ln Γ(20)` rounds by `7·10⁻¹⁵`.
#[test]
fn stirlings_tail_is_the_rest_of_ln_gamma() {
    let want = 0.004_166_319_691_996_922_5;
    let got = stirling_tail(20.0);
    assert!((got - want).abs() < 3e-17, "{got:e} {want:e}");
}

/// The information's `g(a) = ln a − ψ(a)` for a shape so small that `1/a`
/// is a large number beside its logarithm: `ψ(a) = −1/a − γ + ζ(2)a − ζ(3)a²`
/// there, to far below a double.
#[test]
fn ln_minus_digamma_holds_at_tiny_shapes() {
    for a in [1e-9_f64, 1e-7, 9.9e-7] {
        let want = libm::log(a) + 1.0 / a + EULER_GAMMA - ZETA2 * a + ZETA3 * a * a;
        let (g, _) = ln_minus_digamma(a);
        assert!((g - want).abs() <= 1e-15 * want, "{a:e}: {g:e} {want:e}");
    }
}

/// `g′(a) = 1/a − ψ′(a)`, and `ψ′(n) = π²/6 − Σ_{k<n} k⁻²` at a whole `n`.
#[test]
fn the_derivative_of_ln_minus_digamma_is_one_over_a_less_the_trigamma() {
    for n in [1u32, 2, 5, 8, 17] {
        let trigamma = ZETA2 - (1..n).map(|k| 1.0 / f64::from(k * k)).sum::<f64>();
        let want = 1.0 / f64::from(n) - trigamma;
        let (_, gp) = ln_minus_digamma(f64::from(n));
        assert!((gp - want).abs() < 1e-13, "{n}: {gp:e} {want:e}");
    }
}

/// The log density of a gamma of shape `a`, about `z = x / scale`, in the
/// form that keeps its terms small at a large `a`: with `r = z/a − 1`,
/// `−½ ln 2πa − ln(z/a) − a (r − ln(1 + r)) − δ(a) − ln scale`, where `δ` is
/// Stirling's tail, read from `ln Γ` below `a = 1000` and from `1/(12a)`
/// above, where the next term is below `10⁻¹¹`.
fn stirling_form(x: f64, scale: f64, a: f64) -> f64 {
    let z = x / scale;
    let r = (z - a) / a;
    let delta = if a < 1000.0 {
        libm::lgamma(a)
            - ((a - 0.5) * libm::log(a) - a + 0.5 * libm::log(2.0 * std::f64::consts::PI))
    } else {
        1.0 / (12.0 * a) - 1.0 / (360.0 * a * a * a)
    };
    -0.5 * libm::log(2.0 * std::f64::consts::PI * a)
        - libm::log(z / a)
        - a * (r - libm::log1p(r))
        - delta
        - libm::log(scale)
}

/// At a shape of 20 or more the density is taken apart so that nothing
/// large cancels: near the mode through the series of `r − ln(1 + r)`, away
/// from it through the logarithm, at `|r| = 0.1` exactly through the
/// logarithm, and with Stirling's tail for the rest of `ln Γ(a)`.
#[test]
fn a_large_shapes_log_density_is_its_definition() {
    let near: f64 = 0.0999;
    let cases: [(f64, f64); 8] = [
        // (a, z)
        (20.0, 20.0),
        (25.0, 25.0 * (1.0 + near)),
        (25.0, 25.0 * (1.0 - near)),
        (1e6, 1e6 * (1.0 + near)),
        (1e6, 1e6 * (1.0 - near)),
        (1e9, 1e9 * (1.0 + 3e-6)),
        (25.0, 60.0),
        // r = 0.1 exactly: the two forms differ here by r¹²/12
        (20.0 * 1_048_576.0, 22.0 * 1_048_576.0),
    ];
    for (a, z) in cases {
        for scale in [1.0, 2.0] {
            let x = z * scale;
            let want = stirling_form(x, scale, a);
            let got = log_density(x, scale, a);
            let r = (z - a) / a;
            let size = a * (r - libm::log1p(r)).abs() + want.abs();
            // where the series is used, what it leaves out past `r¹¹`; where
            // the logarithm is, `a` times the rounding of `z/a`
            let cut = if r.abs() < 0.1 {
                a * r.abs().powi(12) / 10.0
            } else {
                4e-16 * a
            };
            let tol = 1e-12 + 4e-15 * size + cut;
            assert!((got - want).abs() < tol, "a {a} z {z}: {got} {want}");
        }
    }
}

/// A fit is within its bounds when the scale is a number and the shape's
/// logarithm is between those of the shape's limits.
#[test]
fn a_gamma_lattice_fit_is_in_bounds_only_inside_both() {
    let fam = GammaLattice { floc: 0.0, h: 0.1 };
    let inside = [0.0, 0.0];
    assert!(fam.theta_in_bounds(&inside, None));
    assert!(!fam.theta_in_bounds(&[f64::NAN, 0.0], None));
    assert!(!fam.theta_in_bounds(&[0.0, libm::log(A_MAX) + 1.0], None));
    assert!(!fam.theta_in_bounds(&[0.0, libm::log(A_MIN) - 1.0], None));
}
