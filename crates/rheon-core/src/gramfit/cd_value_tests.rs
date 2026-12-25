//! The descent's stopping rule and the size a decayed Gram grows to, at
//! their thresholds.

use super::*;

#[test]
fn a_sweep_tolerance_is_in_the_targets_units() {
    assert_eq!(sweep_tol(1e-3, 2.0, &[5.0, -7.0]), 1e-3 * 7.0);
    assert_eq!(sweep_tol(1e-3, 9.0, &[5.0, -7.0]), 1e-3 * 9.0);
    assert_eq!(sweep_tol(1e-3, f64::NAN, &[4.0]), 1e-3 * 4.0);
}

#[test]
fn a_descent_settles_under_the_limit_or_without_moving() {
    assert!(settled(0.5, 1.0));
    assert!(!settled(1.0, 1.0));
    assert!(!settled(2.0, 1.0));
    assert!(settled(0.0, 0.0));
}

#[test]
fn finite_reads_every_coefficient() {
    assert!(finite(&[1.0, -2.0]));
    assert!(finite(&[]));
    for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert!(!finite(&[1.0, bad]));
    }
}

/// The size a stream of unit rows grows to under a decay, `(1 + λ)/(1 − λ)`,
/// read from the size after `t` of them, `n_t`, and the prior scale
/// `λ^(t−1)`: a fit is young only where that limit reaches the rows that end
/// the warm-up, here a part in a million either side of it.
#[test]
fn a_young_gram_is_one_whose_limit_ends_the_warm_up() {
    let (k, settings) = (50, (100u32, 1e-10));
    // The fewest Kish rows that end the warm-up, by bisection.
    let (mut lo, mut hi) = (10.0_f64, 1e4_f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if warming_up(Some(mid), k, true, 0.0, settings) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let end = hi;
    for (factor, young_fit) in [
        (1.0 + 1e-6, true),
        (1.0 - 1e-6, false),
        (1.5, true),
        (0.9, false),
    ] {
        let limit = end * factor;
        let lam = (limit - 1.0) / (limit + 1.0);
        for t in [2, 3, 5, 20, 60] {
            let s = lam.powi(t);
            let n = limit * (1.0 - s) / (1.0 + s);
            assert!(n < end, "t={t} {n}");
            let got = young(Some(n), s / lam, k, true, 0.0, settings);
            assert_eq!(got, young_fit, "t={t} limit {limit}");
        }
    }
}
