//! A row whose prior index is exactly on the clip: inside the clip's range it
//! speaks, and where it pushes past the clip it says nothing of how far.

use super::*;

fn poisson() -> KalmanObs {
    KalmanObs {
        family: KalmanFamily::Poisson,
        link: KalmanLink::Log,
        filter: KalmanFilter::Ekf,
        ..KalmanObs::default()
    }
}

/// The mode of one Poisson row from `N(eta, 1e-3)`: the move in the index and
/// whether the row is flat there.
fn mode(eta: f64, y: f64) -> (f64, bool) {
    let obs = poisson();
    let row = RowPosterior {
        obs: &obs,
        eta,
        v: 1e-3,
        y,
        weight: 1.0,
        phi: 1.0,
    };
    let m = row.mode(None).expect("a mode");
    let at = row.mode(Some(libm::exp(eta))).expect("a mode");
    assert_eq!((m.delta, m.flat), (at.delta, at.flat));
    (m.delta, m.flat)
}

/// On either bound a target equal to the mean there has its mode at the
/// prior, and the row is not flat: the gradient is 0, not outward.
#[test]
fn a_target_at_the_mean_of_a_bound_is_not_flat() {
    for eta in [-ETA_CLIP, ETA_CLIP] {
        assert_eq!(mode(eta, libm::exp(eta)), (0.0, false), "{eta}");
    }
}

/// Just past the bound's mean the gradient points out of the clip, though the
/// step it asks for is under the index's rounding: the row is flat.
#[test]
fn a_target_just_past_a_bounds_mean_is_flat() {
    // Below: a count of 0 against a mean of `e^-30`.
    assert_eq!(mode(-ETA_CLIP, 0.0), (0.0, true));
    // Above: ten ulps over a mean of `e^30`, whose step is `2e-15`.
    let mu = libm::exp(ETA_CLIP);
    let y = mu * (1.0 + 10.0 * f64::EPSILON);
    assert!(y > mu);
    assert_eq!(mode(ETA_CLIP, y), (0.0, true));
}
