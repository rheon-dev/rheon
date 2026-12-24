//! The accumulator's powers of two and the audit's Cholesky factor.

use super::*;

/// `2^e` exactly over the doubles' range, subnormals included, and infinite
/// above it.
#[test]
fn a_power_of_two_is_exact_over_the_range_and_infinite_above() {
    for e in [
        -1074i64, -1073, -1030, -1023, -1022, -1021, -1, 0, 1, 52, 1022, 1023,
    ] {
        assert_eq!(pow2(e), 2f64.powf(e as f64), "{e}");
    }
    assert_eq!(pow2(1024), f64::INFINITY);
    assert_eq!(pow2(5000), f64::INFINITY);
}

/// `L Lᵀ = A` with `L` lower triangular and its upper part zeroed; a pivot
/// that is not positive or not finite is refused.
#[test]
fn a_cholesky_factors_a_positive_definite_matrix_and_refuses_the_rest() {
    let l = [2.0, 0.0, 0.0, 1.0, 3.0, 0.0, -1.0, 0.5, 4.0];
    let mut a = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            a[i * 3 + j] = (0..3).map(|p| l[i * 3 + p] * l[j * 3 + p]).sum();
        }
    }
    assert!(cholesky_lower_in_place(&mut a, 3));
    for (got, want) in a.iter().zip(&l) {
        assert!((got - want).abs() <= 1e-14, "{a:?}");
    }
    for bad in [
        [1.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0, 1.0],
        [f64::INFINITY, 0.0, 0.0, 1.0],
        [f64::NAN, 0.0, 0.0, 1.0],
    ] {
        let mut m = bad;
        assert!(!cholesky_lower_in_place(&mut m, 2), "{bad:?}");
    }
}
