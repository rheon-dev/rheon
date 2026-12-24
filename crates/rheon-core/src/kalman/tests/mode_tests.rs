//! The iterated step ends at a minimum of the row's objective whatever its
//! passes: it is the posterior's mode, or the update is no update.

use super::*;
use crate::family::ETA_CLIP;

fn step_from(obs: &KalmanObs, eta: f64, v: f64, y: f64, w: f64) -> f64 {
    let cfg = KalmanCfg {
        n_features: 1,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(200.0),
        half_life: Vec::new(),
        q: Some(vec![0.0; 2]),
        obs_var: (obs.family == KalmanFamily::Gaussian).then_some(obs.dispersion),
        p0: 1.0,
        share_p: false,
        min_weight: 0.0,
        revert_half_life: vec![f64::INFINITY],
        standardize: false,
        min_weight_holds_learning: false,
        noise_units: true,
        horizons: Vec::new(),
        obs: KalmanObs {
            dispersion: if obs.family == KalmanFamily::Gaussian {
                1.0
            } else {
                obs.dispersion
            },
            ..obs.clone()
        },
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: false,
    };
    let mut m = Kalman::new(cfg).unwrap();
    m.beta[0] = vec![eta, 0.0];
    m.p[0].fill(0.0);
    m.p[0][0] = v;
    m.wj[0] = 1.0;
    m.step(&[0.0], &[Some(y)], 0.0, w);
    m.beta[0][0]
}

fn tweedie(power: f64, link: KalmanLink, phi: f64) -> KalmanObs {
    KalmanObs {
        family: KalmanFamily::Tweedie,
        link,
        var_power: Some(power),
        dispersion: phi,
        filter: KalmanFilter::Ekf,
        ..KalmanObs::default()
    }
}

/// `f'` of the row's objective in the index `e`, from the score `w (y − μ)
/// m / (φ V)` of each family.
fn slope(obs: &KalmanObs, eta: f64, v: f64, y: f64, w: f64, e: f64) -> f64 {
    let p = match obs.family {
        KalmanFamily::Gaussian => 0.0,
        KalmanFamily::Poisson => 1.0,
        KalmanFamily::Gamma => 2.0,
        _ => obs.var_power.unwrap_or(1.5),
    };
    let score = match (obs.family, obs.link) {
        (KalmanFamily::Binomial, _) => y - 1.0 / (1.0 + (-e).exp()),
        (KalmanFamily::Gaussian, KalmanLink::Logit) => {
            let mu = 1.0 / (1.0 + (-e).exp());
            (y - mu) * mu * (1.0 - mu)
        }
        (_, KalmanLink::Inverse) => 1.0 / e - y,
        (_, KalmanLink::Power) => {
            // `μ = e^(1/(1−p))`, `m / V = 1 / (1 − p)`.
            (y - e.powf(1.0 / (1.0 - p))) / (1.0 - p)
        }
        _ => y * (e * (1.0 - p)).exp() - (e * (2.0 - p)).exp(),
    };
    (e - eta) / v - w * score / obs.dispersion
}

/// The case found by a search over random rows: a hundred passes left the
/// index at 2.929 where the objective's one minimum is at −1.2794.
#[test]
fn a_far_tweedie_row_ends_at_the_mode() {
    let obs = tweedie(2.5, KalmanLink::Log, 0.24704);
    let (eta, v, y, w) = (
        5.815_722_166_344_983,
        0.131_405_632_667_530_97,
        0.201_55,
        25.535,
    );
    let (mut lo, mut hi) = (-ETA_CLIP, eta);
    // One sign change on a grid of thousandths, so one minimum.
    let signs = (0..=35_815)
        .map(|i| slope(&obs, eta, v, y, w, -30.0 + 1e-3 * f64::from(i)) > 0.0)
        .collect::<Vec<_>>();
    assert_eq!(signs.windows(2).filter(|s| s[0] != s[1]).count(), 1);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if slope(&obs, eta, v, y, w, mid) < 0.0 {
            lo = mid
        } else {
            hi = mid
        }
    }
    assert!((lo + 1.279_413_2).abs() < 1e-7, "{lo}");
    let got = step_from(&obs, eta, v, y, w);
    assert!((got - lo).abs() < 1e-9, "{got} for {lo}");
}

/// Random rows of every family and link: the objective's slope changes sign
/// from below 0 to above it across the posterior's index, so it ends at a
/// minimum and nowhere short of one.
#[test]
#[ignore = "extended: 1.1 million random rows"]
fn every_step_ends_at_a_minimum() {
    let of = |family, link| KalmanObs {
        family,
        link,
        filter: KalmanFilter::Ekf,
        ..KalmanObs::default()
    };
    let cases = [
        of(KalmanFamily::Poisson, KalmanLink::Log),
        of(KalmanFamily::Binomial, KalmanLink::Logit),
        of(KalmanFamily::Gamma, KalmanLink::Log),
        of(KalmanFamily::Gamma, KalmanLink::Inverse),
        of(KalmanFamily::Gaussian, KalmanLink::Log),
        of(KalmanFamily::Gaussian, KalmanLink::Logit),
        tweedie(1.5, KalmanLink::Log, 1.0),
        tweedie(1.5, KalmanLink::Power, 1.0),
        tweedie(2.5, KalmanLink::Log, 1.0),
        tweedie(2.5, KalmanLink::Power, 1.0),
        tweedie(3.0, KalmanLink::Log, 1.0),
    ];
    let mut s = 5u64;
    let mut u = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut off = Vec::new();
    for case in cases {
        let (mut bad, mut worst) = (0, String::new());
        for _ in 0..100_000 {
            let phi = (6.0 * u() - 3.0).exp();
            let obs = KalmanObs {
                dispersion: phi,
                ..case.clone()
            };
            let positive = !obs.link.defined_at_zero();
            let eta = if positive {
                (8.0 * u() - 4.0).exp()
            } else {
                16.0 * u() - 8.0
            };
            let v = (12.0 * u() - 8.0).exp();
            let w = (6.0 * u() - 3.0).exp();
            let y = match (obs.family, obs.link) {
                (KalmanFamily::Binomial, _) | (_, KalmanLink::Logit) => u(),
                (KalmanFamily::Poisson, _) => (10.0 * u() - 2.0).exp().floor(),
                _ => (12.0 * u() - 6.0).exp(),
            };
            let e = step_from(&obs, eta, v, y, w);
            let g = |e: f64| slope(&obs, eta, v, y, w, e);
            // Within a rounding of the index's own and the target's: the
            // terms of `f'` cancel to a few ulps of the larger.
            let h = 1e-6 * (1.0 + e.abs()) * if positive { e.min(1.0) } else { 1.0 };
            if !(g(e - h) < 0.0 && g(e + h) > 0.0) {
                bad += 1;
                if worst.is_empty() {
                    worst = format!("eta {eta:?} v {v:?} y {y:?} w {w:?} phi {phi:?} -> {e:?}");
                }
            }
        }
        println!(
            "MODE {:?} {:?} {:?}: {bad} off, {worst}",
            case.family, case.link, case.var_power
        );
        if bad > 0 {
            off.push((case.family, case.link, case.var_power, bad));
        }
    }
    assert!(off.is_empty(), "{off:?}");
}
