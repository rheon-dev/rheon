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
