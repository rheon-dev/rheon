//! The normal inverse Gaussian's integrals against their definitions.

use super::*;

/// The information is the scores' mean over the mass, so it moves smoothly
/// with the shape, at a tail weight `ζ` that is a whole multiple of `π` as
/// anywhere else.
#[test]
fn the_information_is_smooth_through_a_multiple_of_pi() {
    let zeta = (1..40)
        .map(|k| f64::from(k) * std::f64::consts::PI)
        .find(|&z| libm::exp(libm::log(z)) == z)
        .expect("some multiple of π is the exponential of its logarithm");
    let at = |z: f64| NigFree::info(&[0.0, 0.0, 0.0, libm::log(z)]).expect("a finite information");
    let (here, near) = (at(zeta), at(zeta * (1.0 + 1e-9)));
    let size = near.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (a, b) in here.iter().zip(&near) {
        assert!((a - b).abs() < 1e-6 * size, "{here:?} {near:?}");
    }
}

/// An integral over an empty range, or one with a bound that is no number,
/// is 0.
#[test]
fn an_integral_over_no_range_is_zero() {
    let g = Grid::of(&[0.0, 0.0, 0.0, 0.0]);
    for (lo, hi) in [
        (f64::NAN, 1.0),
        (0.0, f64::NAN),
        (f64::NAN, f64::NAN),
        (1.0, 1.0),
        (1.0, 0.0),
    ] {
        assert_eq!(g.integral(lo, hi, |_| 1.0), 0.0, "{lo} {hi}");
    }
}

/// A tail past the range a tail is usually cut at is still counted: here
/// `ζ = 1`, the cut 4.6 from `τ₀ = 0` in `asinh`, the point 5.7 out, and the
/// distribution function within a factor of two of the density's integral.
#[test]
fn a_tail_past_the_usual_cut_is_still_counted() {
    let theta = [0.0, 0.0, 0.0, 0.0];
    let out = 5.7;
    // `∫ f(y) dy` beyond `sinh(±out)`, in `s = asinh y`, by the midpoint
    // rule; the integrand falls doubly exponentially, so 3 units suffice.
    let beyond = |sign: f64| -> f64 {
        let h = 1e-4;
        (0..30_000)
            .map(|i| {
                let s = out + h * (f64::from(i) + 0.5);
                libm::exp(log_density(sign * libm::sinh(s), &theta)) * libm::cosh(s) * h
            })
            .sum()
    };
    let x = libm::sinh(out);
    for (got, want) in [
        (cdf_sf(-x, &theta).0, beyond(-1.0)),
        (cdf_sf(x, &theta).1, beyond(1.0)),
    ] {
        assert!(got > 0.5 * want && got < 2.0 * want, "{got:e} {want:e}");
    }
}
