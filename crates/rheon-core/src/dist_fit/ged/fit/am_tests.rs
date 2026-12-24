//! The fit's small parts at their definitions: the 3×3 inverse and the
//! finiteness of a row's likelihood.

use super::*;
use crate::oracle;

/// `inv3` is the inverse, entry by entry (the oracle's LU), and refuses a
/// singular matrix and one whose determinant overflows.
#[test]
fn the_three_by_three_inverse_is_the_inverse() {
    let m: Mat = [[4.0, 1.3, -0.7], [1.3, 3.0, 0.4], [-0.7, 0.4, 2.5]];
    let got = inv3(&m).unwrap();
    let want = oracle::inverse(&m.concat());
    for i in 0..3 {
        for j in 0..3 {
            let (g, w) = (got[i][j], want[i * 3 + j]);
            assert!((g - w).abs() < 1e-14, "({i}, {j}): {g} {w}");
        }
    }
    let singular: Mat = [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 1.0]];
    assert_eq!(inv3(&singular), None);
    let huge: Mat = [[1e200, 0.0, 0.0], [0.0, 1e200, 0.0], [0.0, 0.0, 1.0]];
    assert_eq!(inv3(&huge), None);
}

/// A row whose log likelihood or whose score is not finite is refused: a
/// location score past the doubles beside a finite log likelihood, and an
/// infinite log likelihood beside a finite score.
#[test]
fn a_likelihood_with_an_infinite_term_is_refused() {
    let theta = [0.0, -700.0, NU_MIN];
    let s = libm::exp(theta[1]);
    let y = s * 1e-16;
    let z = y / s;
    let [d_mu, ..] = scores(z, NU_MIN);
    assert!((d_mu / s).is_infinite() && log_density(z, NU_MIN).is_finite());
    assert_eq!(eval(y, &theta), None);
    // `ln s = ∞`: the log likelihood is `−∞`, the score at `z = 0` finite.
    assert_eq!(eval(1.0, &[1.0, f64::INFINITY, 2.0]), None);
}

/// A light-tailed sample's maximum runs to the shape's upper bound, the
/// uniform limit of the family and no fit of it: no start is taken there. A
/// normal sample of the same size starts.
#[test]
fn a_maximum_at_the_uniform_limit_is_no_start() {
    let n = 400;
    let uniform = |i: usize| ((i * 7919 % n) as f64 + 0.5) / n as f64 * 2.0 - 1.0;
    let normal = |i: usize| super::super::ppf(((i * 7919 % n) as f64 + 0.5) / n as f64, 2.0);
    for (rows, starts) in [
        (&uniform as &dyn Fn(usize) -> f64, false),
        (&normal as &dyn Fn(usize) -> f64, true),
    ] {
        let mut fit = GedFit::new();
        let mut started = false;
        for i in 0..n {
            started |= fit.try_start(rows(i), 1.0, n, None);
        }
        assert_eq!(started, starts);
        assert_eq!(fit.started(), starts);
    }
}

/// A step crosses a row's cusp where the shape is at most 1 and the row is
/// within the step's span of the location.
#[test]
fn a_step_crosses_the_cusp_within_its_span_at_a_shape_of_at_most_one() {
    let cusp = |nu: f64, step: f64| GedLikelihood.cusp(1.5, &[1.0, 0.0, nu], step);
    for step in [0.6, -0.6, 0.5] {
        assert!(cusp(0.9, step), "{step}");
        assert!(cusp(1.0, step), "{step}");
        assert!(!cusp(1.5, step), "{step}");
    }
    for step in [0.4, -0.4] {
        assert!(!cusp(0.9, step), "{step}");
    }
}
