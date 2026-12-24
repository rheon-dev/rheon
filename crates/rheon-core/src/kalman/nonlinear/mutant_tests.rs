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

fn obs(family: KalmanFamily, link: KalmanLink, var_power: Option<f64>) -> KalmanObs {
    KalmanObs {
        family,
        link,
        var_power,
        filter: KalmanFilter::Ekf,
        ..KalmanObs::default()
    }
}

/// Every family with every link it takes, the Tweedie at a power either side
/// of 2 (it is refused without one).
fn every_obs() -> Vec<KalmanObs> {
    let mut all = Vec::new();
    for family in [
        KalmanFamily::Gaussian,
        KalmanFamily::Poisson,
        KalmanFamily::Binomial,
        KalmanFamily::Gamma,
        KalmanFamily::Tweedie,
    ] {
        for &link in family.links() {
            if family == KalmanFamily::Tweedie {
                all.push(obs(family, link, Some(1.3)));
                all.push(obs(family, link, Some(2.5)));
            } else {
                all.push(obs(family, link, None));
            }
        }
    }
    all
}

fn power(o: &KalmanObs) -> f64 {
    o.var_power.expect("the Tweedie's")
}

/// `g⁻¹(η)`, from each link's definition.
fn mean(o: &KalmanObs, eta: f64) -> f64 {
    match o.link {
        KalmanLink::Identity => eta,
        KalmanLink::Log => eta.exp(),
        KalmanLink::Logit => 1.0 / (1.0 + (-eta).exp()),
        KalmanLink::Inverse => 1.0 / eta,
        KalmanLink::Power => eta.powf(1.0 / (1.0 - power(o))),
    }
}

/// `dμ/dη`, by a central difference.
fn slope(o: &KalmanObs, eta: f64) -> f64 {
    let h = 1e-5;
    (mean(o, eta + h) - mean(o, eta - h)) / (2.0 * h)
}

fn variance(o: &KalmanObs, mu: f64) -> f64 {
    match o.family {
        KalmanFamily::Gaussian => 1.0,
        KalmanFamily::Poisson => mu,
        KalmanFamily::Binomial => mu * (1.0 - mu),
        KalmanFamily::Gamma => mu * mu,
        KalmanFamily::Tweedie => mu.powf(power(o)),
    }
}

fn close(got: f64, want: f64, rel: f64, what: &str) {
    assert!(
        (got - want).abs() <= rel * (1.0 + want.abs()),
        "{what}: {got:e}, by its definition {want:e}"
    );
}

/// The inverse link, its derivative, the link itself, the variance, the unit
/// deviance `2∫_μ^y (y − t)/V(t) dt` and the curvature `−∂²ℓ/∂η²`, where the
/// score is `(w/φ)(y − μ)/V(μ) · dμ/dη`, for every family and link.
#[test]
fn an_observations_functions_are_their_definitions() {
    for o in every_obs() {
        for eta in [0.3, 0.8, 1.7] {
            let what = format!("{:?} {:?} {:?} at {eta}", o.family, o.link, o.var_power);
            let (kept, mu) = o.mean_libm(eta).expect("a mean");
            assert_eq!(kept, eta, "{what}");
            close(mu, mean(&o, eta), 1e-13, &what);
            close(o.link_libm(mu).unwrap(), eta, 1e-12, &what);
            close(o.inv_link_deriv_libm(mu), slope(&o, eta), 1e-8, &what);
            close(o.variance_libm(mu), variance(&o, mu), 1e-13, &what);
            let y = match o.family {
                KalmanFamily::Binomial => 0.9,
                _ => 2.5,
            };
            // Simpson's rule on the deviance's integral.
            let n = 2000;
            let step = (y - mu) / n as f64;
            let at = |i: usize| {
                let t = mu + i as f64 * step;
                (y - t) / variance(&o, t)
            };
            let sum: f64 = (1..n)
                .map(|i| at(i) * if i % 2 == 1 { 4.0 } else { 2.0 })
                .sum();
            let deviance = 2.0 * (at(0) + sum + at(n)) * step / 3.0;
            close(o.deviance_libm(y, mu), deviance, 1e-9, &what);
            let (w, phi) = (1.75, 0.6);
            let score = |e: f64| {
                let m = mean(&o, e);
                w / phi * (y - m) / variance(&o, m) * slope(&o, e)
            };
            let h = 1e-4;
            let curvature = -(score(eta + h) - score(eta - h)) / (2.0 * h);
            close(
                o.observed_curvature_libm(y, mu, w, phi),
                curvature,
                1e-5,
                &what,
            );
        }
    }
}

/// The mean is read of `η` held to ±30 under the log and logit links, and
/// there is none at an `η` that is not finite, nor at one at or under 0
/// under the inverse and power links.
#[test]
fn a_mean_is_of_a_clipped_or_a_positive_linear_predictor() {
    for o in every_obs() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(o.mean_libm(bad), None);
        }
        match o.link {
            KalmanLink::Identity => assert_eq!(o.mean_libm(-80.0), Some((-80.0, -80.0))),
            KalmanLink::Log | KalmanLink::Logit => {
                for (eta, held) in [(80.0, 30.0), (-80.0, -30.0)] {
                    let (kept, mu) = o.mean_libm(eta).unwrap();
                    assert_eq!(kept, held);
                    close(mu, mean(&o, held), 1e-13, "clipped");
                }
            }
            KalmanLink::Inverse | KalmanLink::Power => {
                assert_eq!(o.mean_libm(0.0), None);
                assert_eq!(o.mean_libm(-0.5), None);
            }
        }
    }
}

/// The means a link gives: any number under the identity, `[0, 1]` under the
/// logit, and none below 0 under the others.
#[test]
fn a_link_holds_the_closed_range_of_its_means() {
    for o in every_obs() {
        let (below, above) = match o.link {
            KalmanLink::Identity => (true, true),
            KalmanLink::Logit => (false, false),
            KalmanLink::Log | KalmanLink::Inverse | KalmanLink::Power => (false, true),
        };
        assert!(o.holds_mean(0.0) && o.holds_mean(0.5) && o.holds_mean(1.0));
        assert_eq!(o.holds_mean(-1e-9), below, "{:?}", o.link);
        assert_eq!(o.holds_mean(1.0 + 1e-9), above, "{:?}", o.link);
    }
}

/// A level's start: the observation itself inside the link's domain; at a
/// count of 0 the Jeffreys posterior's mean, `1/(2w)`, and at an outcome of
/// 0 or 1 `(wy + ½)/(w + 1)`; none for a target outside the domain else.
#[test]
fn a_level_starts_at_the_mean_one_observation_puts_it_at() {
    use KalmanFamily as F;
    use KalmanLink as L;
    let w = 4.0;
    for (family, link, y, want) in [
        (F::Poisson, L::Log, 3.0, Some(3.0)),
        (F::Poisson, L::Log, 0.0, Some(0.125)),
        (F::Tweedie, L::Log, 0.0, Some(0.125)),
        (F::Tweedie, L::Power, 2.0, Some(2.0)),
        (F::Binomial, L::Logit, 0.25, Some(0.25)),
        (F::Binomial, L::Logit, 0.0, Some(0.1)),
        (F::Binomial, L::Logit, 1.0, Some(0.9)),
        (F::Gamma, L::Log, 2.0, Some(2.0)),
        (F::Gamma, L::Inverse, 0.0, None),
        (F::Gaussian, L::Identity, -3.0, Some(-3.0)),
        (F::Gaussian, L::Log, 2.0, Some(2.0)),
        (F::Gaussian, L::Log, 0.0, None),
        (F::Gaussian, L::Logit, 0.5, Some(0.5)),
        (F::Gaussian, L::Logit, 0.0, None),
        (F::Gaussian, L::Logit, 1.0, None),
    ] {
        let got = obs(family, link, None).start_mean(y, w);
        assert_eq!(got, want, "{family:?} {link:?} {y}");
    }
}
