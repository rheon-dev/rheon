//! The critical value at the smallest levels a double holds.

use super::*;

/// The expected values solve `2 erfc(x/√2) = α`, the first term of the
/// series, at 30 digits. The tail there is one or two of the smallest
/// doubles, which place `x` to about `ln 2/x`, 0.02.
#[test]
fn the_smallest_levels_have_a_critical_value() {
    for (alpha, want) in [
        (1e-300, 37.084_470_1),
        (1.5e-323, 38.474_878_4),
        (1e-323, 38.485_408_3),
        (5e-324, 38.503_402_6),
    ] {
        let got = sup_abs_bm_isf(alpha);
        assert!((got - want).abs() < 0.03, "{alpha:e}: {got} against {want}");
    }
}

/// `corrchange` builds the curve for any level where `crit` is given.
#[test]
fn a_curve_is_built_or_declined_at_the_smallest_levels() {
    for alpha in [1e-323, 5e-324] {
        let infl = sup_inflation(30.0, alpha);
        assert!(infl.is_nan() || infl >= 1.0, "{alpha:e}: {infl}");
    }
}
