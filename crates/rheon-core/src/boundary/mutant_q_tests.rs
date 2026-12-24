//! The range of the absorbed diffusion's arguments, and the Student mixture
//! of the sup law against its definition as an integral.

use super::*;

/// No law outside `0 <= γ < 1/2`, nor for a NaN boundary. Neither `γ` here
/// would leave the solve running for ever, as `γ = 1/2` would if it were let
/// through.
#[test]
fn an_argument_outside_its_range_is_refused_before_the_solve() {
    for gamma in [-0.1, 0.7] {
        assert!(boundary_cdf(2.0, gamma).is_nan(), "{gamma}");
    }
    assert!(boundary_cdf(f64::NAN, 0.2).is_nan());
}

/// `P(sup|W| / S > c)`, `S² ~ χ²_ν / ν`, as the integral of the normal sup
/// law's tail over `S`: the density of `u = ln S` is `2 (ν/2)^(ν/2) /
/// Γ(ν/2) · e^(νu − ν e^(2u) / 2)`, summed on a fine grid from where its
/// left tail is under `e^-40` to where the right one is.
fn mixture(c: f64, nu: f64) -> f64 {
    let h = 1e-3;
    let lo = -40.0 / nu - 2.0;
    let hi = 0.5 * (1.0 + 80.0 / nu).ln() + 1.0;
    let norm = 2f64.ln() + 0.5 * nu * (0.5 * nu).ln() - libm::lgamma(0.5 * nu);
    let steps = ((hi - lo) / h).ceil() as usize;
    let mut sum = 0.0;
    for i in 0..=steps {
        let u = lo + h * i as f64;
        let density = (norm + nu * u - 0.5 * nu * (2.0 * u).exp()).exp();
        sum += density * sup_abs_bm_sf(c * u.exp());
    }
    h * sum
}

/// The alternating Student series equals the mixture integral, across small
/// and large degrees of freedom and from the body into the tail.
#[test]
fn the_student_mixture_is_its_integral() {
    for nu in [1.0, 2.5, 7.0, 40.0] {
        for c in [0.3, 0.9, 1.6, 2.5, 4.0, 8.0] {
            let (got, want) = (sup_t_sf(c, nu), mixture(c, nu));
            assert!(
                (got - want).abs() <= 1e-11 * want,
                "nu {nu}, c {c}: {got:e} against {want:e}"
            );
        }
    }
    // At infinitely many degrees of freedom the scale is known.
    assert_eq!(sup_t_sf(1.3, f64::INFINITY), sup_abs_bm_sf(1.3));
    assert_eq!(sup_t_sf(0.0, 3.0), 1.0);
    assert_eq!(sup_t_sf(-1.0, 3.0), 1.0);
    assert_eq!(sup_t_sf(f64::INFINITY, 3.0), 0.0);
    for (c, nu) in [(f64::NAN, 3.0), (1.0, f64::NAN), (1.0, 0.0), (1.0, -2.0)] {
        assert!(sup_t_sf(c, nu).is_nan(), "c {c} nu {nu}");
    }
}
