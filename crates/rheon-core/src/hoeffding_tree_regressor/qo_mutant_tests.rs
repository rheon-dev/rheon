//! The quantization observer's tests for what a changed operator could slip
//! past, read against the doc comments' definitions.

use super::*;

/// `2^k`, `-1074 <= k <= 1023`.
fn two(k: i64) -> f64 {
    crate::sqsum::ldexp(1.0, k)
}

/// The largest power of two at most `v`, by trying them all.
fn floor_by_search(v: f64) -> f64 {
    (-1074..=1023).rev().map(two).find(|&p| p <= v).unwrap()
}

/// Only positive zero is skipped in a saved state.
#[test]
fn only_positive_zero_is_zero() {
    assert!(is_zero(&0.0));
    for v in [-0.0, 1.0, -1.0, f64::MIN_POSITIVE, f64::NAN, f64::INFINITY] {
        assert!(!is_zero(&v), "{v}");
    }
}

/// The powers of two below, above and nearest (in log space, `sqrt 2` going
/// up) a positive number: subnormals, the least normal and the largest double
/// among them, the last two clamped at `2^1023`.
#[test]
fn the_powers_of_two_round_a_number_down_up_and_to_the_nearest() {
    let mut values = vec![f64::MAX, two(1023), 1.5 * two(1022), f64::MIN_POSITIVE];
    for k in [
        -1074, -1073, -1060, -1023, -1022, -4, 0, 1, 10, 969, 1000, 1022,
    ] {
        let p = two(k);
        values.push(p);
        for by in [1.25, 1.4, std::f64::consts::SQRT_2, 1.5, 1.75] {
            values.push(p * by);
        }
    }
    values.extend([f64::from_bits(3), f64::from_bits(5), 3.0, 1000.0]);
    for v in values {
        let floor = floor_by_search(v);
        let ceil = if floor == v {
            v
        } else {
            (2.0 * floor).min(two(1023))
        };
        let nearest = if v / floor >= std::f64::consts::SQRT_2 {
            (2.0 * floor).min(two(1023))
        } else {
            floor
        };
        assert_eq!(pow2_floor(v), floor, "floor {v:e}");
        assert_eq!(pow2_ceil(v), ceil, "ceil {v:e}");
        assert_eq!(pow2_nearest(v), nearest, "nearest {v:e}");
    }
}
