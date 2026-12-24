//! Rescaling an accumulator's weight.

use super::*;

/// The rows' features and weights.
const ROWS: [([f64; 2], f64); 5] = [
    ([1.0, 2.0], 1.0),
    ([-0.5, 0.25], 3.0),
    ([2.0, -1.0], 0.5),
    ([0.75, 0.5], 2.0),
    ([-1.5, 3.0], 0.25),
];

/// An accumulator of the rows, each weight `scale` times its own.
fn fed(scale: f64) -> EwCov {
    let mut c = EwCov::new(2);
    for (x, w) in ROWS {
        c.update(&x, 0.875, scale * w);
    }
    c
}

/// Rescaling the total weight by a factor above 0 is the accumulator of the
/// same rows with every weight that many times its own: the weight scales,
/// the means, co-moments and Kish size do not.
#[test]
fn scaling_the_weight_is_scaling_every_rows_weight() {
    for factor in [0.5, 4.0, 1.0 / 1024.0] {
        let mut got = fed(1.0);
        got.scale_weight(factor);
        let want = fed(factor);
        assert_eq!(got.n_eff(), want.n_eff(), "{factor}");
        assert_eq!(got.n_kish(), want.n_kish(), "{factor}");
        for i in 0..2 {
            assert_eq!(got.mean(i), want.mean(i), "{factor}");
            for j in 0..2 {
                assert_eq!(got.cov(i, j), want.cov(i, j), "{factor}");
            }
        }
    }
}

/// A factor that is not above 0, or not finite, is no weight to rescale by:
/// the accumulator stays as it was.
#[test]
fn a_factor_that_is_not_a_positive_number_scales_nothing() {
    let as_is = fed(1.0);
    for factor in [
        0.0,
        -0.0,
        -0.5,
        -1.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ] {
        let mut got = fed(1.0);
        got.scale_weight(factor);
        assert_eq!(got.n_eff(), as_is.n_eff(), "{factor}");
        assert_eq!(got.n_kish(), as_is.n_kish(), "{factor}");
        assert_eq!(
            rmp_serde::to_vec_named(&got).unwrap(),
            rmp_serde::to_vec_named(&as_is).unwrap(),
            "{factor}"
        );
    }
}
