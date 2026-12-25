//! [`EwCovDiag::means_lo`] is the means' low parts, those the full
//! accumulator keeps of the same rows.

use super::*;

/// Values a long way from 0 and no decimal fraction's double: the means' low
/// parts are not all 0.
#[test]
fn the_low_parts_are_the_full_accumulators() {
    let mut diag = EwCovDiag::with_precision_prior(3, 1.0).unwrap();
    let mut full = EwCov::with_precision_prior(3, 1.0).unwrap();
    for i in 0..40 {
        let t = f64::from(i);
        let x = [1e8 + 0.1 * t, 3.0 + 0.3 * t, -1e6 - 0.7 * t];
        diag.update(&x, 0.97, 1.0 + 0.1 * (t % 3.0));
        full.update(&x, 0.97, 1.0 + 0.1 * (t % 3.0));
    }
    assert_eq!(diag.means_lo(), full.means_lo());
    assert!(diag.means_lo().iter().any(|&v| v != 0.0));
}
