//! The wrapper that feeds any detector: what counts as an error, a scale that
//! is not above 0, and the calls that reach each kind.

use super::*;
use crate::drift::{AdwinCfg, KswinCfg};

fn rate(error_above: f64, in_sigma: bool) -> ErrorRate<Ddm> {
    ErrorRate {
        error_above,
        detector: Ddm::new(30, 3.0),
        in_sigma,
    }
}

#[test]
fn an_error_in_sigmas_needs_a_positive_finite_scale() {
    let e = rate(1.5, true);
    assert_eq!(e.error(4.0, 2.0), Some(true));
    assert_eq!(e.error(-4.0, 2.0), Some(true));
    assert_eq!(e.error(3.0, 2.0), Some(false));
    for scale in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert_eq!(e.error(4.0, scale), None, "{scale}");
    }
    let plain = rate(1.5, false);
    assert_eq!(plain.error(2.0, f64::NAN), Some(true));
    assert_eq!(plain.error(1.0, 0.0), Some(false));
}

/// A scale of 0 is no scale: Page-Hinkley and CUSUM age and see nothing.
#[test]
fn a_row_with_no_scale_is_not_scored() {
    let mut cusum = DriftDetector::Cusum(Cusum::new(0.5, 5.0));
    let fresh = cusum.clone();
    assert!(!cusum.update(1.0, 0.0, 1.0, 1.0));
    assert_eq!(cusum, fresh);
    let mut ph = DriftDetector::PageHinkley(PageHinkley::new(0.5, 8.0));
    assert!(!ph.update(100.0, 0.0, 1.0, 1.0));
    let DriftDetector::PageHinkley(p) = &ph else {
        unreachable!()
    };
    assert_eq!(p.n(), 0.0);
}

fn adjusted_with_moments() -> Cusum {
    let mut c = Cusum::with_autocorr_adjust(0.5, 1e12, true);
    for &z in &[1.0, 3.0, 2.0] {
        c.update(z, 1.0);
    }
    c
}

/// Aging and lag breaking reach a CUSUM through the wrapper.
#[test]
fn the_wrapper_ages_and_breaks_a_cusum() {
    let c = adjusted_with_moments();
    let mut det = DriftDetector::Cusum(c.clone());
    det.age(0.5);
    let mut want = c.clone();
    want.age(0.5);
    assert_ne!(want, c);
    assert_eq!(det, DriftDetector::Cusum(want));
    let mut det = DriftDetector::Cusum(c.clone());
    det.clear_lags();
    let mut want = c.clone();
    want.clear_lags();
    assert_ne!(want, c);
    assert_eq!(det, DriftDetector::Cusum(want));
}

/// `reset` starts each kind again.
#[test]
fn a_reset_detector_is_as_new() {
    let fresh = [
        DriftDetector::PageHinkley(PageHinkley::new(0.5, 8.0)),
        DriftDetector::Adwin(Adwin::new(AdwinCfg::default())),
        DriftDetector::Kswin(Kswin::new(KswinCfg::default())),
        DriftDetector::Cusum(Cusum::with_autocorr_adjust(0.5, 1e12, true)),
        DriftDetector::Ddm(rate(1.0, false)),
        DriftDetector::Eddm(ErrorRate {
            error_above: 1.0,
            detector: Eddm::new(30, 0.9),
            in_sigma: false,
        }),
    ];
    for start in fresh {
        let mut det = start.clone();
        for i in 0..20 {
            det.update(f64::from(i % 3), 1.0, 1.0, 1.0);
        }
        assert_ne!(det, start);
        det.reset();
        assert_eq!(det, start);
    }
}
