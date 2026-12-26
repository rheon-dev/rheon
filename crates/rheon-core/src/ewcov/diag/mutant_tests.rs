//! The diagonal accumulator's own checks and its window prior.

use super::*;

/// A diagonal accumulator's weights and prior scales are sound where every
/// one is finite and not negative.
#[test]
fn the_diagonals_weights_are_checked() {
    let mut d = EwCovDiag::with_precision_prior(1, 1.0).unwrap();
    d.update(&[1.0], 1.0, 1.0);
    assert!(d.has_valid_weights());
    let bad: [fn(&mut EwCovDiag); 7] = [
        |d| d.w_sum = -1.0,
        |d| d.prior_scale = -1.0,
        |d| d.precision_prior = -1.0,
        |d| d.precision_scale = -1.0,
        |d| d.q_sum = crate::sqsum::KishSum::of(Some(-1.0)),
        |d| d.q_lo = Some(f64::NAN),
        |d| d.q_sum.s = i32::MAX,
    ];
    for (i, f) in bad.iter().enumerate() {
        let mut b = d.clone();
        f(&mut b);
        assert!(!b.has_valid_weights(), "{i}");
    }
}

/// The diagonal's window prior is read as the full accumulator's: the first
/// row's weight over the window's total, or the decay since the window's
/// start over it; anything else leaves the scale.
#[test]
fn the_diagonals_window_prior() {
    let mut d = EwCovDiag::with_precision_prior(1, 1.0).unwrap();
    d.update(&[1.0], 1.0, 4.0);
    d.precision_scale = 7.0;
    let set = |sum: f64, w_sum: f64| {
        let mut e = d.clone();
        e.w_sum = w_sum;
        e.set_window_prior(sum);
        e.precision_scale
    };
    assert_eq!(set(2.0, 4.0), 0.5);
    for (sum, w_sum) in [(0.0, 4.0), (-2.0, 4.0), (1.0, 0.0), (1e308, 1e-308)] {
        assert_eq!(set(sum, w_sum), 7.0, "{sum} {w_sum}");
    }
    assert_eq!(set(1e-320, 1e10), 7.0);
    let mut e = d.clone();
    e.w_sum = 2.0;
    let mut src = d.clone();
    src.precision_scale = 3.0;
    e.scale_prior_to_window_of(&src, Some(0.5));
    assert_eq!(e.precision_scale, 0.25);
    e.scale_prior_to_window_of(&src, None);
    assert_eq!(e.precision_scale, 3.0);
}

/// A diagonal mean step of weight 0 leaves the mean's pair as it is, not even
/// rounding it afresh.
#[test]
fn a_zero_weight_row_leaves_the_diagonals_pair() {
    let step: [fn(&mut EwCovDiag); 2] = [
        |d| d.update_mean_only(&[5.0], 1.0, 0.0),
        |d| d.update(&[5.0], 1.0, 0.0),
    ];
    for f in step {
        let mut d = EwCovDiag::with_precision_prior(1, 1.0).unwrap();
        d.update(&[1.0], 1.0, 1.0);
        d.m_lo[0] = 0.9 * f64::EPSILON;
        let pair = (d.m.clone(), d.m_lo.clone());
        f(&mut d);
        assert_eq!((d.m.clone(), d.m_lo.clone()), pair);
    }
}
