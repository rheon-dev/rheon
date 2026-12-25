//! A saved set of tests adopting a horizon on the clock (a survivor of a
//! mutation sweep, 2026-12-24).

use super::*;

/// A set saved before its horizon on the clock was read takes the fresh
/// set's forms: the two sandwiches on the clock, and Ljung and Box's lags
/// with their sums empty. The moments go on.
#[test]
fn a_saved_set_adopts_the_horizons_forms() {
    let mut old = Specification::new(2, 0, 3, 2);
    for i in 0..30 {
        let x = [f64::from(i % 5) - 2.0, f64::from(i % 3) - 1.0];
        old.update(&x, 0.4 * x[0], 0.1 * x[1] - 0.02, 0.95, 1.0);
    }
    let fresh = Specification::new(2, 1, 2, 0).with_clock(4.0, None, 1 << 16, 8);
    assert!(fresh.clock_ring().is_some());
    let weight = old.w;
    old.adopt_clock(&fresh);
    assert_eq!((old.skip, old.lags), (1, 2));
    assert_eq!(old.pairs, vec![[0.0; 4]; 3]);
    assert!(old.ring.is_empty());
    assert!(old.clock_ring().is_some());
    assert!(old.has_shape_clock(&fresh));
    assert_eq!(old.w, weight, "the scored residuals' sums go on");
}
