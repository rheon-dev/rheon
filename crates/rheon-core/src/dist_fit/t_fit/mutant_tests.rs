//! A row's information and the refusal of one that overflows.

use super::*;

/// The observed information is the negated derivative of the score, by
/// central differences, and the expected information's location entry is
/// `I(η)/s²` with `I(η) = (1+η)/(1+3η)` (Lange, Little and Taylor 1989), at a
/// scale other than 1.
#[test]
fn a_rows_information_is_in_the_scales_units() {
    let pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
    let theta = [0.4, 1.1, 0.2];
    let s2 = libm::exp(2.0 * theta[1]);
    let e = eval(3.0, &theta).unwrap();
    for (slot, (i, j)) in pairs.into_iter().enumerate() {
        let h = 1e-5;
        let (mut up, mut down) = (theta, theta);
        up[j] += h;
        down[j] -= h;
        let want = -(eval(3.0, &up).unwrap().g[i] - eval(3.0, &down).unwrap().g[i]) / (2.0 * h);
        assert!(
            (e.obs[slot] - want).abs() < 1e-6 * want.abs().max(1.0),
            "({i}, {j}): {} {want}",
            e.obs[slot]
        );
    }
    let want = (1.0 + theta[2]) / ((1.0 + 3.0 * theta[2]) * s2);
    assert!((e.exp[0] / want - 1.0).abs() < 1e-12, "{} {want}", e.exp[0]);
}

/// A scale so small that `1/s²` overflows leaves no information to step on,
/// though the log density and the score are finite: the row is refused.
#[test]
fn a_row_whose_information_overflows_is_refused() {
    let theta = [0.0, -400.0, 0.2];
    assert!(eval(0.0, &theta).is_none());
}
