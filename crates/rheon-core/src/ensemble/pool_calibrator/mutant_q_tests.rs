//! How the calibration's sums age.

use super::*;

/// A step's decay factor scales the three sums and not the posterior, and a
/// factor of 1 leaves them.
#[test]
fn the_sums_age_by_the_factor() {
    let mut cal = PoolCalibrator::default();
    let mut s = Vec::new();
    assert!(PoolCalibrator::tempered_into(&[0.2, 0.8], &mut s));
    cal.learn(&s, 2, 0, 2.0);
    cal.learn(&s, 2, 1, 3.0);
    let before = cal.clone();
    cal.age(1.0);
    assert_eq!(cal, before);
    cal.age(0.5);
    assert_eq!(cal.w1, before.w1 * 0.5);
    assert_eq!(cal.w2, before.w2 * 0.5);
    assert_eq!(cal.n, before.n * 0.5);
    assert_eq!(cal.pi, before.pi);
}
