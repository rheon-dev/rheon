//! CUSUM's AR(1) scaling held to its definition: the moments of adjacent
//! errors, their decay, and the factor the increments are divided by.

use super::*;

fn adjusted() -> Cusum {
    Cusum::with_autocorr_adjust(0.5, 1e12, true)
}

/// The moments of adjacent errors: `s_lag = Σ z z'`, `s_sq = Σ (z² + z'²)/2`.
#[test]
fn the_moments_are_those_of_the_adjacent_pairs() {
    let mut c = adjusted();
    assert!(c.autocorr_adjust());
    assert!(!Cusum::new(0.5, 5.0).autocorr_adjust());
    for &z in &[1.0, 3.0, -2.0] {
        c.update(z, 1.0);
    }
    // Pairs (1, 3) and (3, -2).
    assert_eq!(c.s_lag, 3.0 - 6.0);
    assert_eq!(c.s_sq, 0.5 * (1.0 + 9.0) + 0.5 * (9.0 + 4.0));
}

/// `rho` is 0 before any pair and when not adjusting, the ratio of the
/// moments after.
#[test]
fn the_autocorrelation_is_the_ratio_of_the_moments_once_there_is_a_pair() {
    let mut c = adjusted();
    assert_eq!(c.autocorr(), 0.0);
    c.update(2.0, 1.0);
    assert_eq!(c.autocorr(), 0.0);
    c.update(1.0, 1.0);
    assert_eq!(c.autocorr(), 2.0 / 2.5);
    let mut plain = c.clone();
    plain.autocorr_adjust = false;
    assert_eq!(plain.autocorr(), 0.0);
}

/// The increment is `z` over `sqrt((1 + ρ)/(1 − ρ))`, `ρ` clipped to
/// `[0, 0.99]`, read before the row's own pair.
#[test]
fn the_increment_is_divided_by_the_long_run_factor() {
    let mut c = adjusted();
    c.update(2.0, 1.0);
    c.update(1.0, 1.0);
    let rho: f64 = 0.8;
    let factor = ((1.0 + rho) / (1.0 - rho)).sqrt();
    let up = c.up;
    c.update(9.0, 1.0);
    let want = up + (9.0 / factor - 0.5);
    assert!((c.up - want).abs() < 1e-14, "{} {want}", c.up);
}

/// A negative autocorrelation never loosens the test.
#[test]
fn a_negative_autocorrelation_scales_nothing() {
    let mut c = adjusted();
    c.update(2.0, 1.0);
    c.update(-2.0, 1.0);
    let up = c.up;
    c.update(9.0, 1.0);
    assert_eq!(c.up, up + 8.5);
}

/// An unadjusted detector ignores moments a restored state holds.
#[test]
fn an_unadjusted_detector_ignores_moments_it_holds() {
    let mut c = Cusum::new(0.5, 1e12);
    c.s_lag = 2.0;
    c.s_sq = 2.5;
    c.update(9.0, 1.0);
    assert_eq!(c.up, 8.5);
}

/// The clock's step ages both moments, and leaves an unadjusted detector
/// alone.
#[test]
fn a_step_of_the_clock_decays_both_moments() {
    let mut c = adjusted();
    for &z in &[1.0, 3.0, 2.0] {
        c.update(z, 1.0);
    }
    let (lag, sq) = (c.s_lag, c.s_sq);
    c.age(0.5);
    assert_eq!((c.s_lag, c.s_sq), (0.5 * lag, 0.5 * sq));
}

/// Where the sums of the moments overflow, both are halved together.
#[test]
fn moments_that_overflow_are_halved_together() {
    let mut c = adjusted();
    c.s_lag = f64::MAX;
    c.s_sq = f64::MAX;
    c.prev_z = Some(1.2e154);
    c.update(1.2e154, 1.0);
    let prod = 1.2e154_f64 * 1.2e154;
    let sq = 0.5 * 1.2e154 * 1.2e154 + 0.5 * 1.2e154 * 1.2e154;
    assert_eq!(c.s_lag, 0.5 * f64::MAX + 0.5 * prod);
    assert_eq!(c.s_sq, 0.5 * f64::MAX + 0.5 * sq);
}

/// A square that overflows while the product does not still halves, and a
/// pair whose square overflows alone is skipped.
#[test]
fn an_overflowing_square_keeps_the_moments_finite() {
    // `s_lag` stays finite while `s_sq` passes the largest double.
    let mut c = adjusted();
    c.s_sq = 1.5e308;
    c.prev_z = Some(0.0);
    c.update(1.3e154, 1.0);
    assert_eq!(c.s_lag, 0.0);
    assert!((c.s_sq / (0.5 * 1.5e308 + 0.25 * 1.3e154 * 1.3e154) - 1.0).abs() < 1e-12);

    let mut c = adjusted();
    c.update(1.0, 1.0);
    c.update(1e200, 1.0);
    assert_eq!((c.s_lag, c.s_sq), (0.0, 0.0), "the pair's square is inf");
    assert_eq!(c.prev_z, None, "no partner whose square is inf");
    c.update(3.0, 1.0);
    assert_eq!((c.s_lag, c.s_sq), (0.0, 0.0));
}

/// With no pair folded (`s_sq == 0`) a restored state's `s_lag` divides
/// nothing: the error is taken as it is.
#[test]
fn a_zero_second_moment_scales_nothing() {
    let mut c = adjusted();
    c.s_lag = 1.0;
    c.update(9.0, 1.0);
    assert_eq!(c.up, 8.5);
}
