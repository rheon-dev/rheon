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
    assert_bound(4.0, a, b, 32, (128.0 + 160.0) * E * m);
    assert_bound(4.0, a, b, 320, (128.0 + 1600.0) * E * m);
}

#[test]
fn the_windows_weight_is_rounded_with_the_rows() {
    // Both columns moved, about a level small beside the shift's own terms
    // only in the rows' count: g (g|d_a|)(g|d_b|) = 4 · 8 · 16 = 512, five ε
    // of it a row; and g²(|d_a| L_b + |d_b| L_a) = 16 (2·4 + 4·2) = 256.
    let (a, b) = (Side { then: 2.0, ..NONE }, Side { then: 4.0, ..NONE });
    assert_bound(4.0, a, b, 0, 64.0 * E * 256.0);
    assert_bound(4.0, a, b, 1000, (64.0 * 256.0 + 5000.0 * 512.0) * E);
}

#[test]
fn means_that_did_not_move_are_known_to_their_rounding() {
    let at = |level: f64| Side {
        mean: level,
        then: level,
        ..NONE
    };
    // No spread, no scatter and d = 0 on both sides: g² ε L_a L_b twice,
    // L = 2^11 and 2^21, at g = 2^30.
    let (a, b, g) = (at(1024.0), at(1_048_576.0), 2f64.powi(30));
    let low = g * g * E * 2f64.powi(32);
    assert_bound(g, a, b, 0, 64.0 * E * 2.0 * low);
    let steps = 5.0 * E * 7.0 * g * (g * E * 2048.0) * (g * E * 2_097_152.0);
    assert_bound(g, a, b, 7, 64.0 * E * 2.0 * low + steps);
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
    assert_bound(4.0, a, b, 0, 64.0 * E * 32768.0);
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

#[test]
fn a_mean_square_is_resolved_above_its_terms_the_rows_and_the_weights_rounding() {
    let resolved = |mean: f64, mean_old: f64, rows: u64| {
        let (now, old) = ((8.0, mean), (6.0, mean_old));
        let (_, left) = super::truncated_scalar(now.0, now.1, old.0, old.1, 1.0).unwrap();
        left > super::truncated_scalar_floor(now, old, 1.0, rows)
    };
    // W_R = 2, g = 4, r = 3: left = 4 m - 3 m_old, terms 4 m + 3 m_old, and
    // g r |m - m_old| = 12 |m - m_old|. At m_old = 1024 and m = 768 + δ,
    // left is 4 δ, the terms are 6144 and 12 · 256 = 3072.
    let bound = |rows: f64| (64.0 * 6144.0 + 5.0 * rows * (6144.0 + 3072.0)) * E;
    for rows in [0, 1, 1000] {
        let at = |share: f64| resolved(768.0 + 0.25 * share * bound(rows as f64), 1024.0, rows);
        assert!(!at(0.98), "{rows} rows, under");
        assert!(at(1.02), "{rows} rows, over");
    }
    // Nothing inside, and residuals of exactly 0 throughout.
    assert_eq!(
        super::truncated_scalar_floor((8.0, 1.0), (8.0, 1.0), 1.0, 3),
        0.0
    );
    assert!(!resolved(0.0, 0.0, 3));
}
