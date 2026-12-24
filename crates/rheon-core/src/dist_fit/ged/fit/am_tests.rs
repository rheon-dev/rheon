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
