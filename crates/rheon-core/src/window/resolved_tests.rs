//! [`covariance_resolved`]'s bound, each of its terms on its two sides
//! (docs/PLAN.md task 981). Every number is a power of two, so the bounds
//! named are exact but for a square root of the smallest double, 1e-161
//! beside them.

use super::{Side, covariance_resolved};

const E: f64 = f64::EPSILON;

/// A column with no spread, level or shift: every term it enters is 0 or
/// nothing beside the case's own.
const NONE: Side = Side {
    mean: 0.0,
    then: 0.0,
    live: 0.0,
    left: 0.0,
};

#[track_caller]
fn assert_bound(g: f64, a: Side, b: Side, rows: u64, want: f64) {
    for (a, b) in [(a, b), (b, a)] {
        for sign in [1.0, -1.0] {
            let at = |v: f64| covariance_resolved(sign * v, g, a, b, rows);
            assert!(!at(want * (1.0 - 1e-9)), "under {want:e}");
            assert!(at(want * (1.0 + 1e-9)), "over {want:e}");
        }
    }
}

#[test]
fn the_sums_rounding_grows_with_the_scatters_and_the_rows() {
    let of = |live: f64| Side { live, ..NONE };
    // M = g √(C_aa C_bb) = 4 · √(4 · 2^40) = 2^23.
    let (a, b, m) = (of(4.0), of(2f64.powi(40)), 2f64.powi(23));
    assert_bound(4.0, a, b, 0, 128.0 * E * m);
    assert_bound(4.0, a, b, 32, 256.0 * E * m);
    assert_bound(4.0, a, b, 320, (128.0 + 1280.0) * E * m);
}

#[test]
fn a_means_shift_is_rounded_at_the_other_columns_level() {
    let a = Side { then: 2.0, ..NONE };
    let b = Side {
        mean: -512.0,
        then: -512.0,
        ..NONE
    };
    // g² |d_a| L_b = 16 · 2 · 1024.
    assert_bound(4.0, a, b, 7, 64.0 * E * 32768.0);
}

#[test]
fn a_windows_spread_is_rounded_at_the_other_columns_level() {
    let b = Side {
        mean: 512.0,
        then: 512.0,
        ..NONE
    };
    let a = Side { left: 9.0, ..NONE };
    assert_bound(4.0, a, b, 0, 64.0 * E * 3.0 * 1024.0);
    // A spread the subtraction cannot resolve is read at what it can:
    // 64 ε · 2 g C = 2^-46 · 2 · 4 · 2^45 = 4, its root 2.
    let a = Side {
        live: 2f64.powi(45),
        ..NONE
    };
    assert_bound(4.0, a, b, 0, 64.0 * E * 2.0 * 1024.0);
}

#[test]
fn a_covariance_that_is_no_number_is_not_resolved() {
    assert!(!covariance_resolved(f64::NAN, 1.0, NONE, NONE, 0));
    let far = Side {
        live: f64::INFINITY,
        ..NONE
    };
    let one = Side { live: 1.0, ..NONE };
    assert!(!covariance_resolved(1.0, 1.0, one, far, 0));
    assert!(!covariance_resolved(0.0, 1.0, NONE, NONE, 0));
}
