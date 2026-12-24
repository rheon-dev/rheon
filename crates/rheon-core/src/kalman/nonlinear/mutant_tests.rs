//! Tests of `kalman`'s nonlinear observations, each against a definition.

use super::*;

/// The word a variant is written as in a spec and a saved state.
fn word<T: serde::Serialize>(v: &T) -> String {
    rmp_serde::from_slice(&rmp_serde::to_vec(v).unwrap()).unwrap()
}

/// Each setting's name is the word the spec writes for it.
#[test]
fn a_settings_name_is_the_word_it_is_written_as() {
    for f in [
        KalmanFamily::Gaussian,
        KalmanFamily::Poisson,
        KalmanFamily::Binomial,
        KalmanFamily::Gamma,
        KalmanFamily::Tweedie,
    ] {
        assert_eq!(f.name(), word(&f));
    }
    for l in [
        KalmanLink::Identity,
        KalmanLink::Log,
        KalmanLink::Logit,
        KalmanLink::Inverse,
        KalmanLink::Power,
    ] {
        assert_eq!(l.name(), word(&l));
    }
    for f in [KalmanFilter::Linear, KalmanFilter::Ekf, KalmanFilter::Ukf] {
        assert_eq!(f.name(), word(&f));
    }
    for r in [UkfRule::ScalarIndex, UkfRule::Merwe] {
        assert_eq!(r.name(), word(&r));
    }
    for n in [UkfNoise::Expected, UkfNoise::Plugin] {
        assert_eq!(n.name(), word(&n));
    }
}

/// A family's default link is its usual one: the canonical link of the
/// Gaussian and the binomial, and the log for a positive mean.
#[test]
fn a_familys_default_link_is_its_usual_one() {
    for (family, link) in [
        (KalmanFamily::Gaussian, KalmanLink::Identity),
        (KalmanFamily::Binomial, KalmanLink::Logit),
        (KalmanFamily::Poisson, KalmanLink::Log),
        (KalmanFamily::Gamma, KalmanLink::Log),
        (KalmanFamily::Tweedie, KalmanLink::Log),
    ] {
        assert_eq!(family.default_link(), link, "{family:?}");
        assert!(family.links().contains(&link), "{family:?}");
    }
}
