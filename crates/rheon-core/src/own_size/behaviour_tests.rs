//! When a prior is re-sized, and which sizes a state writes.

use super::*;

/// A prior is re-sized where `√δ · t · |m − sized| / m` is above
/// `RESIZE_SHARE · √rows`, and not on the line: both sides of it, the weight
/// above and below the size the prior is held at.
#[test]
fn a_prior_is_resized_past_its_share_of_the_noise() {
    // √9 · 0.25 · |4 − 1| / 4 = 0.5625, which 1e-3 · √rows reaches at
    // 316,406.25 rows.
    assert!(resize_due(9.0, 0.25, 4.0, 1.0, 316_000.0));
    assert!(!resize_due(9.0, 0.25, 4.0, 1.0, 317_000.0));
    // √4 · 1 · |1 − 4| / 1 = 6, reached at 36,000,000 rows.
    assert!(resize_due(4.0, 1.0, 1.0, 4.0, 35_900_000.0));
    assert!(!resize_due(4.0, 1.0, 1.0, 4.0, 36_100_000.0));
    // 1 on each side, to the bit.
    assert!(!resize_due(1.0, 1.0, 1.0, 2.0, 1e6));
}

/// A state writes no sizes while every one is 1.
#[test]
fn sizes_are_unit_only_while_every_one_is_one() {
    assert!(unit(&[]));
    assert!(unit(&[1.0, 1.0]));
    assert!(!unit(&[1.0, 2.0]));
    assert!(!unit(&[0.5]));
}
