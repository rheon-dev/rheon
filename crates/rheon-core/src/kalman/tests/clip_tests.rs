//! A row whose index the log or logit link clips, `|η| > 30`: the mean is
//! flat there, so the row's posterior along `P z` is that of the clipped
//! objective, and the filter goes on learning.

use super::*;
use crate::family::ETA_CLIP;

/// One step from the index `eta` with variance `v` at the target `y` and
/// weight `w`: the posterior's index and variance. The feature is 0 with no
/// variance, so the index is the intercept alone.
fn one(obs: &KalmanObs, eta: f64, v: f64, y: f64, w: f64) -> (f64, f64) {
    let mut m = held(obs, eta, v);
    m.step(&[0.0], &[Some(y)], 0.0, w);
    (m.beta[0][0], m.p[0][0])
}

fn held(obs: &KalmanObs, eta: f64, v: f64) -> Kalman {
    let mut m = Kalman::new(cfg(obs, false)).unwrap();
    m.beta[0] = vec![eta, 0.0];
    m.p[0].fill(0.0);
    m.p[0][0] = v;
    m.wj[0] = 1.0;
    m
}

fn cfg(obs: &KalmanObs, standardize: bool) -> KalmanCfg {
    KalmanCfg {
        n_features: 1,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(200.0),
        half_life: Vec::new(),
        q: Some(vec![1e-5; 2]),
        obs_var: None,
        p0: 1.0,
        share_p: false,
        min_weight: 0.0,
        revert_half_life: vec![f64::INFINITY],
        standardize,
        min_weight_holds_learning: false,
        noise_units: true,
        horizons: Vec::new(),
        obs: obs.clone(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: false,
    }
}

fn obs(family: KalmanFamily, filter: KalmanFilter) -> KalmanObs {
    KalmanObs {
        family,
        link: family.default_link(),
        filter,
        ..KalmanObs::default()
    }
}

/// The families whose default link clips, with targets from none to far past
/// the largest mean the clip leaves.
fn families() -> Vec<(KalmanObs, Vec<f64>)> {
    let ekf = |f| obs(f, KalmanFilter::Ekf);
    let gamma = KalmanObs {
        link: KalmanLink::Log,
        ..ekf(KalmanFamily::Gamma)
    };
    vec![
        (ekf(KalmanFamily::Poisson), vec![0.0, 5.0, 1e9, 1e14]),
        (ekf(KalmanFamily::Binomial), vec![0.0, 0.3, 1.0]),
        (gamma, vec![1e-20, 5.0, 1e9, 1e14, 1e20]),
    ]
}

/// The row's negative log-likelihood at the index `e`, up to terms in `y`,
/// written from each family's density with the index held to the clip.
fn cost(family: KalmanFamily, y: f64, w: f64, e: f64) -> f64 {
    let e = e.clamp(-ETA_CLIP, ETA_CLIP);
    w * match family {
        KalmanFamily::Poisson => e.exp() - y * e,
        // `−y ln p − (1 − y) ln(1 − p)`, `p` the logistic function.
        KalmanFamily::Binomial => y * (-e).exp().ln_1p() + (1.0 - y) * e.exp().ln_1p(),
        KalmanFamily::Gamma => y * (-e).exp() + e,
        _ => unreachable!(),
    }
}

/// The index that minimizes `(e − η)²/(2v) + cost(e)`, by search: on the
/// flat sides the least is at `η` or at the bound, and within the bounds each
/// family's cost is convex, so the derivative's one sign change is bisected.
fn searched(family: KalmanFamily, eta: f64, v: f64, y: f64, w: f64) -> f64 {
    let slope = |e: f64| {
        (e - eta) / v
            + w * match family {
                KalmanFamily::Poisson => e.exp() - y,
                KalmanFamily::Binomial => {
                    // `p − y`, each side's small part kept.
                    let (p, q) = (1.0 / (1.0 + (-e).exp()), 1.0 / (1.0 + e.exp()));
                    if y > 0.5 { (1.0 - y) - q } else { p - y }
                }
                KalmanFamily::Gamma => 1.0 - y * (-e).exp(),
                _ => unreachable!(),
            }
    };
    let (mut lo, mut hi) = (-ETA_CLIP, ETA_CLIP);
    let inside = if slope(lo) >= 0.0 {
        lo
    } else if slope(hi) <= 0.0 {
        hi
    } else {
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if slope(mid) < 0.0 { lo = mid } else { hi = mid }
        }
        0.5 * (lo + hi)
    };
    let f = |e: f64| (e - eta) * (e - eta) / (2.0 * v) + cost(family, y, w, e);
    if eta.abs() > ETA_CLIP && f(eta) <= f(inside) {
        eta
    } else {
        inside
    }
}

/// The posterior's index is the clipped objective's least wherever the prior
/// lies, and its variance falls by what the row says there: by its Fisher
/// information inside the clip, and by nothing on the flat side of it, the
/// bound included.
#[test]
fn the_step_ends_at_the_clipped_objectives_least() {
    let mut seen = [0usize; 3];
    for (obs, ys) in families() {
        for eta in [
            -45.0, -31.0, -30.0, -29.9, -4.0, 0.0, 1.6, 12.0, 29.9, 30.0, 30.5, 45.0,
        ] {
            for v in [1e-8, 1e-3, 0.05, 1.0, 40.0] {
                for &y in &ys {
                    for w in [0.5, 3.0] {
                        let at = format!("{:?} eta {eta} v {v} y {y} w {w}", obs.family);
                        let want = searched(obs.family, eta, v, y, w);
                        let (got, var) = one(&obs, eta, v, y, w);
                        let tell = 1e-7f64.max(1e-3 * var.sqrt());
                        assert!((got - want).abs() < tell, "{at}: {got} for {want}");
                        let flat = want.abs() >= ETA_CLIP;
                        let left = if flat {
                            v
                        } else {
                            let (mu, nu) = (want.exp(), 1.0 / (1.0 + want.exp()));
                            let info = match obs.family {
                                KalmanFamily::Poisson => mu,
                                KalmanFamily::Binomial => (1.0 - nu) * nu,
                                _ => 1.0,
                            };
                            1.0 / (1.0 / v + w * info)
                        };
                        assert!(
                            (var / left - 1.0).abs() < 1e-6 + 8.0 * f64::EPSILON * v / left,
                            "{at}: {var} for {left}"
                        );
                        seen[if !flat {
                            0
                        } else if want == eta {
                            1
                        } else {
                            2
                        }] += 1;
                    }
                }
            }
        }
    }
    assert!(seen.iter().all(|&n| n > 10), "{seen:?}");
}

/// The unscented filter's step is the iterated one's, to the bit, where the
/// prior's index is past the clip: every sigma point reads one mean there,
/// so its own gain is 0 whatever the target. So it is where its own step
/// would end past the clip.
#[test]
fn the_unscented_step_past_the_clip_is_the_iterated_one() {
    for (obs, ys) in families() {
        for rule in [UkfRule::ScalarIndex, UkfRule::Merwe] {
            let ukf = KalmanObs {
                filter: KalmanFilter::Ukf,
                ukf_rule: rule,
                ..obs.clone()
            };
            for eta in [-45.0, -30.5, 30.5, 45.0] {
                for v in [1e-3, 0.05, 1.0, 40.0] {
                    for &y in &ys {
                        let (a, b) = (one(&ukf, eta, v, y, 1.0), one(&obs, eta, v, y, 1.0));
                        assert_eq!(a, b, "{:?} {rule:?} eta {eta} v {v} y {y}", obs.family);
                    }
                }
            }
            for v in [0.05, 1.0] {
                for &y in &ys {
                    let (e, _) = one(&ukf, 25.0, v, y, 1.0);
                    assert!(
                        e.abs() <= ETA_CLIP + 1e-12,
                        "{:?} v {v} y {y}: {e}",
                        obs.family
                    );
                }
            }
        }
    }
}

struct Draws(u64);

impl Draws {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }

    fn poisson(&mut self, mean: f64) -> f64 {
        let (limit, mut p, mut n) = ((-mean).exp(), 1.0, 0.0);
        loop {
            p *= self.uniform();
            if p <= limit {
                return n;
            }
            n += 1.0;
        }
    }
}

/// One count of 1e14 at row 500 of a Poisson stream of mean 5: the rows after
/// it bring the prediction back, where the filter had stood at the clip's
/// 1.07e13 for good. A mean of `N` counts forgets one of them
/// as `1/N`, so it is within the target's own order after some hundreds.
#[test]
fn one_count_past_the_clip_does_not_stop_the_filter() {
    for filter in [KalmanFilter::Ekf, KalmanFilter::Ukf] {
        for standardize in [false, true] {
            for seed in 0..10 {
                let mut m =
                    Kalman::new(cfg(&obs(KalmanFamily::Poisson, filter), standardize)).unwrap();
                let mut r = Draws(700 + seed);
                let mut at = Vec::new();
                for i in 0..1_501 {
                    let (x, y) = (r.normal(), r.poisson(5.0));
                    let y = if i == 500 { 1e14 } else { y };
                    let p = m
                        .step(&[x], &[Some(y)], f64::from(u8::from(i > 0)), 1.0)
                        .pred[0];
                    if [499, 501, 502, 510, 550, 600, 700, 1_000, 1_500].contains(&i) {
                        at.push(p);
                    }
                }
                println!("BACK {filter:?} {standardize} {seed}: {at:.4?}");
                assert!((2.5..10.0).contains(&at[0]), "{at:?}");
                assert!(at[5] < 200.0, "{filter:?} {standardize} {seed}: {at:?}");
                assert!(
                    (2.0..10.0).contains(&at[8]),
                    "{filter:?} {standardize} {seed}: {at:?}"
                );
            }
        }
    }
}

/// A first observation past every mean the link gives says only that the
/// level is at the clip or beyond, which places none: the level waits for
/// one that does. One at the largest mean itself starts it.
#[test]
fn a_first_observation_past_the_clip_leaves_the_level_open() {
    let top = ETA_CLIP.exp();
    for (family, y, waits) in [
        (KalmanFamily::Poisson, 1e14, true),
        (KalmanFamily::Poisson, 0.99 * top, false),
        (KalmanFamily::Gamma, 1e14, true),
        (KalmanFamily::Gamma, 1e-14, true),
        (KalmanFamily::Gamma, 1.01 / top, false),
    ] {
        for (filter, standardize) in [
            (KalmanFilter::Ekf, false),
            (KalmanFilter::Ukf, false),
            (KalmanFilter::Ekf, true),
            (KalmanFilter::Ukf, true),
        ] {
            let obs = KalmanObs {
                link: KalmanLink::Log,
                ..obs(family, filter)
            };
            let mut m = Kalman::new(cfg(&obs, standardize)).unwrap();
            m.step(&[0.0], &[Some(y)], 0.0, 1.0);
            assert_eq!(
                m.level_open(0),
                waits,
                "{family:?} {filter:?} {standardize} {y}"
            );
            if waits {
                m.step(&[0.0], &[Some(5.0)], 1.0, 1.0);
                assert!(!m.level_open(0));
                let p = m.predict(&[0.0], 0.0).pred[0];
                assert!(
                    (2.0..15.0).contains(&p),
                    "{family:?} {filter:?} {standardize} {y}: {p}"
                );
            }
        }
    }
}

/// A step past the clip is held to it, tried there once, and halved from the
/// prior as any other: a count of 50 from an index of −2 proposes one of 45.
#[test]
fn a_step_held_to_the_clip_is_halved_back_inside() {
    let obs = obs(KalmanFamily::Poisson, KalmanFilter::Ekf);
    let (e, _) = one(&obs, -2.0, 1.0, 50.0, 1.0);
    let want = searched(KalmanFamily::Poisson, -2.0, 1.0, 50.0, 1.0);
    assert!((e - want).abs() < 1e-9, "{e} for {want}");
    assert!((3.0..4.0).contains(&want), "{want}");
}
