//! The factor's collinearity threshold and the widest weights the weighted
//! path takes.

use super::*;

/// A column of no spread has no pivot: it is refused, and factored only
/// when forced, at the floor.
#[test]
fn a_column_of_no_spread_is_collinear() {
    let mut f = Factor::default();
    assert!(!f.push(&[], 0.0, false));
    assert!(f.rows.is_empty());
    assert!(!f.push(&[], f64::NAN, false));
    assert!(f.push(&[], 0.0, true));
    assert_eq!(f.rows, vec![vec![f64::MIN_POSITIVE.sqrt()]]);
}

/// Weights up to a factor of `2^256` apart are taken, and past it refused.
#[test]
fn weights_a_factor_of_2_to_the_256_apart_are_taken() {
    let r = [1.0, 0.0, 0.0, 1.0];
    let path = |w: f64| {
        lars_lasso_weighted(
            &DenseRows { r: &r, k: 2 },
            &[1.0, 1.0],
            &[true, true],
            &[1.0, w],
            LarsLimits::default(),
        )
    };
    assert!(path(2f64.powi(256)).is_ok());
    let e = path(2f64.powi(257)).unwrap_err();
    assert!(e.contains("2^256"), "{e}");
}
