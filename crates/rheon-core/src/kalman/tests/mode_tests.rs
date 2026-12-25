//! The iterated step ends at a minimum of the row's objective whatever its
//! passes: it is the posterior's mode, or the update is no update.

use super::*;
use crate::family::ETA_CLIP;
use crate::kalman::nonlinear::{BRACKETS, RowPosterior};

fn step_from(obs: &KalmanObs, eta: f64, v: f64, y: f64, w: f64) -> f64 {
    posterior(obs, eta, v, y, w).0
}

/// The index and its variance after one row, from `N(eta, v)`.
fn posterior(obs: &KalmanObs, eta: f64, v: f64, y: f64, w: f64) -> (f64, f64) {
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
    (m.beta[0][0], m.p[0][0])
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
/// minimum, and nowhere short of one that the posterior can tell.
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
            let (e, p) = posterior(&obs, eta, v, y, w);
            let g = |e: f64| slope(&obs, eta, v, y, w, e);
            // Within a rounding of the index's own and the target's: the
            // terms of `f'` cancel to a few ulps of the larger.
            let h = 1e-6 * (1.0 + e.abs()) * if positive { e.min(1.0) } else { 1.0 };
            let h = h.max(1e-3 * p.sqrt());
            let h = if positive { h.min(0.5 * e) } else { h };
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

/// The rows bracketed while `f` runs.
fn brackets(f: impl FnOnce()) -> usize {
    BRACKETS.with(|c| c.set(0));
    f();
    BRACKETS.with(std::cell::Cell::get)
}

/// Where no step lowers the objective in its own digits the slope is
/// bracketed if the step left is one the posterior can tell, over a
/// thousandth of its standard deviation, and the index is kept if it is not:
/// a binomial near a probability of 1, whose `ln(1 − μ)` moves in steps, and
/// a Poisson row 1.2e-7 of its move short of the mode, `1e-8` of a standard
/// deviation. A row whose steps converge is not bracketed.
#[test]
fn a_row_whose_objective_runs_out_of_digits_ends_at_the_mode() {
    let of = |family: KalmanFamily| KalmanObs {
        family,
        link: family.default_link(),
        filter: KalmanFilter::Ekf,
        ..KalmanObs::default()
    };
    let binomial = of(KalmanFamily::Binomial);
    let n = brackets(|| {
        // `η − v w (1 − 0)`, the slope being 1 to the doubles.
        let e = step_from(&binomial, 29.9, 1e-3, 0.0, 0.5);
        assert!((e - (29.9 - 5e-4)).abs() < 1e-12, "{e}");
    });
    assert_eq!(n, 1);
    let poisson = of(KalmanFamily::Poisson);
    let eta = 3.382_332_478_490_907_2;
    let v = 0.014_209_895_317_881_294;
    let n = brackets(|| {
        let delta = step_from(&poisson, eta, v, 26.0, 1.0) - eta;
        let off = delta + 0.034_632_925_095_940_82;
        assert!(off != 0.0 && off.abs() < 1e-3 * v.sqrt(), "{delta}");
    });
    assert_eq!(n, 0);
    let n = brackets(|| assert!(step_from(&poisson, 1.0, 0.1, 4.0, 1.0) > 1.0));
    assert_eq!(n, 0);
}

fn row(obs: &KalmanObs, eta: f64, v: f64, y: f64, weight: f64) -> RowPosterior<'_> {
    RowPosterior {
        obs,
        eta,
        v,
        y,
        weight,
        phi: obs.dispersion,
    }
}

/// The bracket alone, from the prior: upward and downward, on a link with a
/// clip and on one with a domain, to the sign change of the slope.
#[test]
fn the_bracket_ends_at_the_slopes_sign_change_either_way() {
    let inverse = KalmanObs {
        family: KalmanFamily::Gamma,
        link: KalmanLink::Inverse,
        filter: KalmanFilter::Ekf,
        ..KalmanObs::default()
    };
    for (obs, eta, v, y, w, up) in [
        (
            tweedie(2.5, KalmanLink::Log, 0.25),
            -1.0,
            0.13,
            40.0,
            25.0,
            true,
        ),
        (
            tweedie(2.5, KalmanLink::Log, 0.25),
            5.8,
            0.13,
            0.2,
            25.0,
            false,
        ),
        (inverse.clone(), 0.5, 2.0, 0.1, 3.0, true),
        // `η` less the first widths stays above 0, and then does not.
        (inverse.clone(), 2.0, 0.5, 3.0, 3.0, false),
        (inverse.clone(), 2.0, 50.0, 1e4, 3.0, false),
    ] {
        let mu = obs.mean_libm(eta).unwrap().1;
        let (delta, at, flat) = row(&obs, eta, v, y, w).bracketed(0.0, mu).unwrap();
        let e = eta + delta;
        assert!(!flat && (delta > 0.0) == up, "{y}: {delta}");
        assert_eq!(at, obs.mean_libm(e).unwrap().1);
        let h = 1e-9 * e.abs();
        let g = |e: f64| slope(&obs, eta, v, y, w, e);
        assert!(g(e - h) < 0.0 && g(e + h) > 0.0, "{y}: {e}");
    }
}

/// Where the objective falls all the way to the clip the bracket says so,
/// and says its far side is flat; just short of it, it does not.
#[test]
fn the_bracket_stops_at_the_clip() {
    let obs = KalmanObs {
        family: KalmanFamily::Poisson,
        link: KalmanLink::Log,
        filter: KalmanFilter::Ekf,
        ..KalmanObs::default()
    };
    let mu = 1.6f64.exp();
    for (y, clipped) in [(1.2e13, true), (0.9e13, false)] {
        let (delta, _, flat) = row(&obs, 1.6, 1.0, y, 1.0).bracketed(0.0, mu).unwrap();
        assert_eq!(flat, clipped, "{y:e}");
        assert_eq!(
            (1.6 + delta - ETA_CLIP).abs() < 1e-12,
            clipped,
            "{y:e}: {delta}"
        );
    }
    // Downward, on the other side.
    let gamma = KalmanObs {
        family: KalmanFamily::Gamma,
        ..obs
    };
    let (delta, _, flat) = row(&gamma, -20.0, 40.0, 1e-40, 3.0)
        .bracketed(0.0, (-20.0f64).exp())
        .unwrap();
    assert!(flat && (-20.0 + delta + ETA_CLIP).abs() < 1e-12, "{delta}");
}

/// A target 1e16 times the mean under the inverse link has its mode nearer
/// to 0 than the index can show. It is a mode still: the row steps, to an
/// index above 0, and teaches what its curvature there says.
#[test]
fn a_mode_at_the_edge_of_a_links_domain_teaches_the_row() {
    let obs = |phi| KalmanObs {
        family: KalmanFamily::Gamma,
        link: KalmanLink::Inverse,
        dispersion: phi,
        filter: KalmanFilter::Ekf,
        ..KalmanObs::default()
    };
    for (eta, v, y, w, phi) in [
        (
            1.740_146_846_206_829_5,
            4.797_962_253_195_074,
            6.661_623_755_296_755e18,
            1.288_589_918_664_008_2,
            0.962_865_920_148_697_7,
        ),
        (
            4.260_460_959_210_743,
            0.129_534_868_056_097_26,
            1.792_036_180_564_088e16,
            1.038_942_596_327_139_7,
            0.419_475_249_072_011_67,
        ),
    ] {
        let (e, p) = posterior(&obs(phi), eta, v, y, w);
        assert!(e > 0.0 && e < 1e-14, "{y:e}: {e:e}");
        assert!(p < 1e-6 * v, "{y:e}: {p:e} of {v}");
    }
}

/// Priors past the clip whose search inside it needs the bracket, and ones
/// that do not: the step ends at the least of the inside minimum and the
/// prior's own index, read on a grid. The families whose rows can need it
/// have a deviance that is not convex in the index.
#[test]
fn a_prior_past_the_clip_is_searched_by_the_bracket_too() {
    let mut s = 23u64;
    let mut u = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let (mut rows, mut kept) = (0, 0);
    let n = brackets(|| {
        for i in 0..40_000 {
            let phi = (4.0 * u() - 2.0).exp();
            let obs = if i % 2 == 0 {
                tweedie(2.5, KalmanLink::Log, phi)
            } else {
                KalmanObs {
                    link: KalmanLink::Log,
                    dispersion: phi,
                    filter: KalmanFilter::Ekf,
                    ..KalmanObs::default()
                }
            };
            let side = if u() < 0.5 { -1.0 } else { 1.0 };
            let eta = side * (ETA_CLIP + (6.0 * u() - 5.0).exp());
            let (v, w) = ((8.0 * u() - 3.0).exp(), (6.0 * u() - 1.0).exp());
            let y = (14.0 * u() - 8.0).exp();
            let at = format!("{:?} eta {eta} v {v} y {y} w {w} phi {phi}", obs.family);
            let (e, p) = posterior(&obs, eta, v, y, w);
            rows += 1;
            if (e - eta).abs() < 1e-9 {
                kept += 1;
                assert_eq!(p, v, "{at}");
                continue;
            }
            assert!(e.abs() < ETA_CLIP && p < v, "{at}: {e}");
            let g = |e: f64| slope(&obs, eta, v, y, w, e);
            let h = (1e-6 * (1.0 + e.abs())).max(1e-3 * p.sqrt());
            assert!(g(e - h) < 0.0 && g(e + h) > 0.0, "{at}: {e}");
        }
    });
    println!("PAST {n} bracketed, {kept} kept of {rows}");
    assert!(
        n > 0 && n < rows && kept > 0 && kept < rows,
        "{n} {kept} of {rows}"
    );
}
