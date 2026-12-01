//! Review 584's M1-1 and M1-5: the nonlinear filters on targets far from a
//! mean of 1, from the default start. The level starts from the first
//! observation through the link, and each update is the iterated step, so
//! counts of mean 50 and 1,000, Gamma amounts of mean 100 and the inverse
//! link at mean 5 predict a number on every row after the first, near the
//! truth. The single linearized step from `η = 0` (or 1) ran to the clip
//! for hundreds of rows and left the inverse link dead.

use super::*;

/// SplitMix64 draws: uniform, normal, Poisson and Gamma(2).
struct Draws(u64);

impl Draws {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }

    /// A Poisson count: Knuth's product of uniforms below a mean of 30, the
    /// normal's rounding above (within a fraction of a count there).
    fn poisson(&mut self, mean: f64) -> f64 {
        if mean > 30.0 {
            return (mean + mean.sqrt() * self.normal()).round().max(0.0);
        }
        let (limit, mut p, mut n) = ((-mean).exp(), 1.0, 0.0);
        loop {
            p *= self.uniform();
            if p <= limit {
                return n;
            }
            n += 1.0;
        }
    }

    /// Gamma of shape 2 and the given mean: two exponentials.
    fn gamma2(&mut self, mean: f64) -> f64 {
        -0.5 * mean * (self.uniform().ln() + self.uniform().ln())
    }
}

/// The spec's form of a nonlinear filter on one feature: standardized,
/// an explicit drift.
fn cfg(family: KalmanFamily, link: KalmanLink, filter: KalmanFilter, q: f64) -> KalmanCfg {
    KalmanCfg {
        n_features: 1,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(200.0),
        half_life: Vec::new(),
        q: Some(vec![q; 2]),
        obs_var: None,
        p0: 1.0,
        share_p: false,
        min_weight: 0.0,
        revert_half_life: vec![f64::INFINITY],
        standardize: true,
        min_weight_holds_learning: false,
        noise_units: true,
        horizons: Vec::new(),
        obs: KalmanObs {
            family,
            link,
            filter,
            ..KalmanObs::default()
        },
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: true,
    }
}

/// A stream of `n` rows of the family at the mean `mean · e^(0.1 x)`, `x`
/// standard normal: each row's `(x, y, μ)`.
fn stream(family: KalmanFamily, mean: f64, n: usize, seed: u64) -> Vec<(f64, f64, f64)> {
    let mut r = Draws(seed);
    (0..n)
        .map(|_| {
            let x = r.normal();
            let mu = mean * (0.1 * x).exp();
            let y = match family {
                KalmanFamily::Poisson => r.poisson(mu),
                KalmanFamily::Gamma => r.gamma2(mu),
                _ => unreachable!(),
            };
            (x, y, mu)
        })
        .collect()
}

/// The truth's index `g(μ)`.
fn truth(m: &Kalman, mu: f64) -> f64 {
    m.cfg.obs.link_libm(mu).unwrap()
}

/// Every row after the first predicted, and the truth's index against the
/// filter's own reading of it before the row: `|η̂ − ln μ| / √(z' P z)`,
/// the error in units of the filter's own uncertainty, its worst over the
/// rows. No row count: each row is held to what the rows before it can
/// know.
fn worst_z(m: &mut Kalman, rows: &[(f64, f64, f64)]) -> f64 {
    let mut worst: f64 = 0.0;
    for (t, &(x, y, mu)) in rows.iter().enumerate() {
        let d = if t == 0 { 0.0 } else { 1.0 };
        // Read where the filter holds every coefficient: a slope waiting for
        // its feature's scale is 0 with no variance, which says nothing of
        // the truth's slope.
        let k = m.cfg.k_total();
        let held = m.predicts(0) && (0..k).all(|i| m.p[0][i * k + i] > 0.0);
        let (eta, var) = if held {
            let zs = m.anchored(&[x]);
            let eta: f64 = zs.iter().zip(&m.beta[0]).map(|(z, b)| z * b).sum();
            let p = m.cov(0);
            let var: f64 = (0..k)
                .map(|i| zs[i] * (0..k).map(|c| p[i * k + c] * zs[c]).sum::<f64>())
                .sum();
            (eta, var)
        } else {
            (f64::NAN, f64::NAN)
        };
        let p = m.step(&[x], &[Some(y)], d, 1.0).pred[0];
        if t == 0 {
            assert!(p.is_nan(), "the first row has no level to predict from");
            continue;
        }
        assert!(p.is_finite() && p > 0.0, "row {t}: prediction {p}");
        if !held {
            continue;
        }
        assert!(var > 0.0, "row {t}: {var}");
        let z = (eta - truth(m, mu)).abs() / var.sqrt();
        if std::env::var("KDEBUG").is_ok() {
            eprintln!(
                "t={t} x={x:.3} y={y} eta={eta:.5} truth={:.5} sd={:.5} z={z:.2}",
                truth(m, mu),
                var.sqrt()
            );
        }
        worst = worst.max(z);
    }
    worst
}

/// Counts of mean 50 and 1,000 and Gamma amounts of mean 100: the row-1
/// prediction of a Poisson filter on counts of mean 50 was 4.4e10, and at
/// a mean of 1,000 the clip's 1.07e13 for 497 rows. Now every row after the
/// first is predicted, and the truth's index lies within five of the
/// filter's own standard deviations of its reading on every row, over 20
/// seeds each (the Gamma's at a dispersion of 1 against the draws' 1/2, so
/// wider than it need be).
#[test]
fn large_targets_predict_near_the_truth_from_the_default_start() {
    for filter in [KalmanFilter::Ekf, KalmanFilter::Ukf] {
        for (family, link, mean) in [
            (KalmanFamily::Poisson, KalmanLink::Log, 50.0),
            (KalmanFamily::Poisson, KalmanLink::Log, 1_000.0),
            (KalmanFamily::Gamma, KalmanLink::Log, 100.0),
        ] {
            for seed in 0..20 {
                let rows = stream(family, mean, 300, seed);
                let mut m = Kalman::new(cfg(family, link, filter, 1e-4)).unwrap();
                let z = worst_z(&mut m, &rows);
                assert!(
                    z < 5.0,
                    "{filter:?} {family:?} mean {mean} seed {seed}: {z}"
                );
            }
        }
    }
}

/// The inverse link at mean 5, Gamma of shape 2: any first `y > 3` left the
/// filter with `b_0 ≤ 0` for good, 884 of 1,000 streams dead. Every stream
/// predicts on every row after the first now.
#[test]
fn the_inverse_link_never_dies() {
    for filter in [KalmanFilter::Ekf, KalmanFilter::Ukf] {
        for seed in 0..200 {
            // The level alone: a feature held at 0 carries no slope, so the
            // index is the intercept's, which the review's runs read.
            let rows: Vec<_> = stream(KalmanFamily::Gamma, 5.0, 200, 1_000 + seed)
                .into_iter()
                .map(|(_, y, _)| (0.0, y, 5.0))
                .collect();
            let mut c = cfg(KalmanFamily::Gamma, KalmanLink::Inverse, filter, 1e-6);
            c.standardize = false;
            let mut m = Kalman::new(c).unwrap();
            let z = worst_z(&mut m, &rows);
            assert!(z < 5.0, "{filter:?} seed {seed}: {z}");
        }
    }
}

/// The iterated step at the inverse link, on both sides of the domain's
/// edge: where the extended step would cross `η = 0` the line search stops
/// short of it, at the mode of the row's posterior along `P z`; where it
/// would not, the step is the mode too, which the first linearized step
/// alone does not reach. Each mode is checked by its own condition, `f'(δ)
/// = δ/v − w (y − μ) m / (φ V) = 0` at the posterior's index.
#[test]
fn the_iterated_step_reaches_the_mode_on_both_sides_of_the_domain() {
    let obs = KalmanObs {
        family: KalmanFamily::Gamma,
        link: KalmanLink::Inverse,
        filter: KalmanFilter::Ekf,
        ..KalmanObs::default()
    };
    let mut base = cfg(
        KalmanFamily::Gamma,
        KalmanLink::Inverse,
        KalmanFilter::Ekf,
        0.0,
    );
    base.standardize = false;
    for (y, crosses) in [(40.0, true), (1.3, false)] {
        let mut m = Kalman::new(base.clone()).unwrap();
        // The level from a first observation of 1: `η = 1`, its variance 1.
        m.step(&[0.0], &[Some(1.0)], 0.0, 1.0);
        let p_before = m.p[0].clone();
        let eta0 = m.beta[0][0];
        let v = p_before[0];
        // The extended step's move in `η`: `v m (y − μ) / s`.
        let (mu0, m0) = (1.0 / eta0, -1.0 / (eta0 * eta0));
        let ekf = v * m0 * (y - mu0) / (m0 * m0 * v + mu0 * mu0);
        assert_eq!(eta0 + ekf <= 0.0, crosses, "y = {y}: extended step {ekf}");
        m.step(&[0.0], &[Some(y)], 1.0, 1.0);
        let eta = m.beta[0][0];
        assert!(eta > 0.0, "y = {y}: the posterior's index {eta}");
        let delta = eta - eta0;
        let (mu, d) = (1.0 / eta, -1.0 / (eta * eta));
        let grad = delta / v - (y - mu) * d / obs.variance_libm(mu);
        let scale = delta.abs() / v + (y - mu).abs() * d.abs() / obs.variance_libm(mu);
        assert!(
            grad.abs() <= 1e-9 * scale.max(1.0),
            "y = {y}: f'(δ) = {grad} at η = {eta}"
        );
        if !crosses {
            assert!(
                (delta - ekf).abs() > 1e-6 * ekf.abs(),
                "y = {y}: the mode is the linearized step's"
            );
        }
    }
}

/// A prior slope on a feature of mean far from 0, at the default
/// `standardize` (M1-3 on the nonlinear filters): the first prediction is
/// the prior's, not `e^(c m)` off it.
#[test]
fn a_poisson_prior_slope_on_a_far_feature_starts_at_the_prior() {
    let mut c = cfg(
        KalmanFamily::Poisson,
        KalmanLink::Log,
        KalmanFilter::Ekf,
        1e-5,
    );
    c.coef_prior = Some(vec![vec![0.0, 0.3]]);
    let mut m = Kalman::new(c).unwrap();
    let mut r = Draws(9);
    for t in 0..100 {
        let x = 10.0 + r.normal();
        let mu = (1.0 + 0.3 * x).exp();
        let y = r.poisson(mu);
        let d = if t == 0 { 0.0 } else { 1.0 };
        let p = m.step(&[x], &[Some(y)], d, 1.0).pred[0];
        if t > 0 {
            assert!(
                (p / mu).ln().abs() < 0.5,
                "row {t}: {p} against the truth {mu}"
            );
        }
    }
}

/// The row's own curvature, `−∂²ℓ/∂η²`, for every offered family and link,
/// against the score `ℓ_η = w (y − μ) m / (φ V)` differenced across `η`
/// (Newton's step reads it; Fisher scoring alone converged at `1 − H/F`,
/// 0.9 for a Gamma target 2.5 times its mean under the log link).
#[test]
fn the_observed_curvature_is_the_scores_derivative() {
    let pairs = [
        (KalmanFamily::Poisson, KalmanLink::Log, None),
        (KalmanFamily::Binomial, KalmanLink::Logit, None),
        (KalmanFamily::Gamma, KalmanLink::Log, None),
        (KalmanFamily::Gamma, KalmanLink::Inverse, None),
        (KalmanFamily::Tweedie, KalmanLink::Log, Some(1.5)),
        (KalmanFamily::Tweedie, KalmanLink::Power, Some(1.5)),
        (KalmanFamily::Tweedie, KalmanLink::Power, Some(2.5)),
        (KalmanFamily::Gaussian, KalmanLink::Log, None),
        (KalmanFamily::Gaussian, KalmanLink::Logit, None),
    ];
    for (family, link, var_power) in pairs {
        let obs = KalmanObs {
            family,
            link,
            var_power,
            filter: KalmanFilter::Ekf,
            ..KalmanObs::default()
        };
        let (w, phi) = (1.7, 0.6);
        let score = |eta: f64, y: f64| {
            let (_, mu) = obs.mean_libm(eta).unwrap();
            w * (y - mu) * obs.inv_link_deriv_libm(mu) / (phi * obs.variance_libm(mu))
        };
        for (eta, y) in [(0.3_f64, 0.2_f64), (0.8, 2.5), (1.4, 1.0)] {
            let y = if family == KalmanFamily::Binomial {
                y.min(1.0) * 0.8
            } else {
                y
            };
            let (_, mu) = obs.mean_libm(eta).unwrap();
            let h = 1e-5;
            let fd = -(score(eta + h, y) - score(eta - h, y)) / (2.0 * h);
            let got = obs.observed_curvature_libm(y, mu, w, phi);
            assert!(
                (got - fd).abs() <= 1e-6 * (1.0 + fd.abs()),
                "{family:?}/{link:?} at eta {eta}, y {y}: {got} against {fd}"
            );
        }
    }
}
