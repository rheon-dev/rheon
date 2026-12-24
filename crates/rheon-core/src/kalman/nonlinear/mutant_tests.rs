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

fn cfg_of(k: usize, o: KalmanObs) -> KalmanCfg {
    KalmanCfg {
        n_features: k,
        n_targets: 1,
        fit_intercept: true,
        decay: crate::Decay::Halflife(200.0),
        half_life: Vec::new(),
        q: Some(vec![1e-4; k + 1]),
        obs_var: None,
        p0: 1.0,
        share_p: false,
        min_weight: 0.0,
        revert_half_life: vec![f64::INFINITY],
        standardize: false,
        min_weight_holds_learning: false,
        noise_units: false,
        horizons: Vec::new(),
        obs: o,
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: false,
    }
}

/// The Merwe rule's scale `c = α²(k + κ)` must be a finite number above 0:
/// it is refused where `α²` leaves the doubles though `k + κ` is above 0,
/// and taken wherever the product stays in them, `κ` above `k` or not.
#[test]
fn the_merwe_scale_must_be_a_finite_number_above_0() {
    let check = |alpha: f64, kappa: f64| {
        cfg_of(
            2,
            KalmanObs {
                filter: KalmanFilter::Ukf,
                ukf_rule: UkfRule::Merwe,
                ukf_alpha: alpha,
                ukf_kappa: kappa,
                ..obs(KalmanFamily::Poisson, KalmanLink::Log, None)
            },
        )
        .validate()
    };
    // With the intercept, `k` is 3.
    for (alpha, kappa) in [
        (1.0, 0.0),
        (1.0, 10.0),
        (1.0, -2.5),
        (1e-100, 0.0),
        (1e100, 0.0),
    ] {
        assert_eq!(check(alpha, kappa), Ok(()), "{alpha:e} {kappa}");
    }
    for (alpha, kappa) in [
        (1.0, -3.0),
        (1.0, -4.0),
        (1e-200, 0.0),
        (1e200, 0.0),
        // `α²` is a double and `α²(k + κ)` is not.
        (1e154, 1e10),
    ] {
        let refused = check(alpha, kappa).unwrap_err();
        assert!(
            refused.contains("Merwe sigma-point scale"),
            "{alpha:e} {kappa}: {refused}"
        );
    }
}

/// A config reads back as itself whichever of its trailing optional fields
/// are set, written as a list, where a field's place is what names it, or
/// with the names.
#[test]
fn a_config_reads_back_whichever_optional_fields_are_set() {
    for set in 0..128_u32 {
        let on = |bit: u32| set & (1 << bit) != 0;
        let mut cfg = cfg_of(1, KalmanObs::default());
        cfg.noise_units = on(0);
        if on(1) {
            cfg.horizons = vec![5.0, 20.0];
        }
        if on(2) {
            cfg.obs = obs(KalmanFamily::Poisson, KalmanLink::Log, None);
        }
        if on(3) {
            cfg.coef_prior = Some(vec![vec![0.5, -1.0]]);
        }
        cfg.emit_loglik = on(4);
        cfg.emit_mahal = on(5);
        cfg.calibrated_noise = on(6);
        for bytes in [
            rmp_serde::to_vec(&cfg).unwrap(),
            rmp_serde::to_vec_named(&cfg).unwrap(),
        ] {
            let back: KalmanCfg =
                rmp_serde::from_slice(&bytes).unwrap_or_else(|e| panic!("{set:07b}: {e}"));
            assert_eq!(back, cfg, "{set:07b}");
        }
    }
}

/// Two nonlinear filters fed the same rows are equal: the scratch a step
/// works in is no part of the model.
#[test]
fn a_filters_scratch_is_no_part_of_it() {
    use crate::OnlineModel;
    let cfg = cfg_of(2, obs(KalmanFamily::Poisson, KalmanLink::Log, None));
    let mut a = Kalman::new(cfg.clone()).unwrap();
    let mut b = Kalman::new(cfg).unwrap();
    for i in 0..5 {
        let x = [f64::from(i).sin(), f64::from(i).cos()];
        for m in [&mut a, &mut b] {
            m.step(&x, &[Some(2.0)], 1.0, 1.0);
        }
    }
    assert!(a == b);
    // And with one of the two's scratch made anew.
    assert!(a.nl_work.is_some());
    b.nl_work = Some(Default::default());
    assert!(a == b);
}

fn gaussian_log() -> KalmanCfg {
    let mut cfg = cfg_of(2, obs(KalmanFamily::Gaussian, KalmanLink::Log, None));
    cfg.obs_var = Some(0.5);
    cfg
}

fn poisson() -> KalmanCfg {
    cfg_of(2, obs(KalmanFamily::Poisson, KalmanLink::Log, None))
}

/// What `validate` says of `base` after `change`.
fn said(mut base: KalmanCfg, change: impl FnOnce(&mut KalmanCfg)) -> Result<(), String> {
    change(&mut base);
    base.validate()
}

fn refused(base: KalmanCfg, change: impl FnOnce(&mut KalmanCfg), words: &[&str]) {
    let said = said(base, change).expect_err(words[0]);
    for w in words {
        assert!(said.contains(w), "no {w:?} in: {said}");
    }
}

/// Each nonlinear observation's settings, on both sides of each bound.
#[test]
fn a_nonlinear_setting_outside_its_range_is_refused() {
    assert_eq!(poisson().validate(), Ok(()));
    assert_eq!(gaussian_log().validate(), Ok(()));
    refused(
        poisson(),
        |c| c.obs.family = KalmanFamily::Binomial,
        &[
            "the binomial family takes the link logit",
            "must stay below 1",
        ],
    );
    let other = said(poisson(), |c| c.obs.link = KalmanLink::Logit).unwrap_err();
    assert!(
        other.contains("the poisson family takes the link log"),
        "{other}"
    );
    assert!(!other.contains("must stay below 1"), "{other}");

    let tweedie = |p: Option<f64>| cfg_of(2, obs(KalmanFamily::Tweedie, KalmanLink::Log, p));
    for p in [1.0 + 1e-9, 1.5, 2.0 + 1e-9, 3.0] {
        assert_eq!(tweedie(Some(p)).validate(), Ok(()), "{p}");
    }
    for p in [0.5, 1.0, 2.0, f64::INFINITY] {
        refused(tweedie(Some(p)), |_| {}, &["var_power must be above 1"]);
    }
    refused(tweedie(None), |_| {}, &["needs var_power"]);
    refused(
        poisson(),
        |c| c.obs.var_power = Some(1.5),
        &["var_power is the Tweedie family's power"],
    );

    for d in [0.0, -1.0, f64::INFINITY] {
        refused(poisson(), |c| c.obs.dispersion = d, &["dispersion must be"]);
    }
    assert_eq!(said(poisson(), |c| c.obs.dispersion = 2.0), Ok(()));
    refused(
        gaussian_log(),
        |c| c.obs.dispersion = 2.0,
        &["dispersion is for the non-Gaussian families"],
    );
    refused(
        gaussian_log(),
        |c| c.obs_var = None,
        &["needs a fixed obs_var"],
    );
    refused(
        poisson(),
        |c| c.obs_var = Some(1.0),
        &["obs_var cannot be set"],
    );

    for a in [0.0, -1.0, f64::INFINITY] {
        refused(poisson(), |c| c.obs.ukf_alpha = a, &["ukf_alpha must be"]);
    }
    for v in [f64::NAN, f64::INFINITY] {
        refused(poisson(), |c| c.obs.ukf_beta = v, &["ukf_beta must be"]);
        refused(poisson(), |c| c.obs.ukf_kappa = v, &["ukf_kappa must be"]);
    }
    // The scale is Merwe's alone: the other filters take any finite kappa.
    assert_eq!(said(poisson(), |c| c.obs.ukf_kappa = -5.0), Ok(()));
    assert_eq!(
        said(poisson(), |c| {
            c.obs.filter = KalmanFilter::Ukf;
            c.obs.ukf_kappa = -5.0;
        }),
        Ok(())
    );
    assert_eq!(
        said(poisson(), |c| {
            c.obs.ukf_rule = UkfRule::Merwe;
            c.obs.ukf_kappa = -5.0;
        }),
        Ok(())
    );
}

/// What a nonlinear observation cannot be fitted beside.
#[test]
fn a_nonlinear_filter_refuses_what_needs_a_linear_observation() {
    refused(poisson(), |c| c.q = None, &["needs an explicit q"]);
    refused(
        poisson(),
        |c| c.half_life = vec![10.0],
        &["needs an explicit q"],
    );
    refused(poisson(), |c| c.share_p = true, &["share_p cannot be used"]);
    refused(
        poisson(),
        |c| c.horizons = vec![5.0],
        &["forecast_spans is only supported"],
    );
    let inverse = |fit_intercept: bool| {
        let mut c = cfg_of(2, obs(KalmanFamily::Gamma, KalmanLink::Inverse, None));
        c.fit_intercept = fit_intercept;
        c.q = Some(vec![1e-4; c.k_total()]);
        c
    };
    assert_eq!(inverse(true).validate(), Ok(()));
    refused(inverse(false), |_| {}, &["without an intercept"]);
    assert_eq!(
        said(poisson(), |c| {
            c.fit_intercept = false;
            c.q = Some(vec![1e-4; 2]);
        }),
        Ok(())
    );

    // The log likelihood and the Mahalanobis distance are the linear
    // Gaussian filter's: the refusal says which of the two it is not.
    type Ask = fn(&mut KalmanCfg);
    let asks: [(Ask, &str); 2] = [
        (|c| c.emit_loglik = true, "emit_loglik applies only"),
        (|c| c.emit_mahal = true, "emit_mahal applies only"),
    ];
    for (ask, words) in asks {
        refused(poisson(), ask, &[words, "not filter=\"ekf\""]);
        refused(
            poisson(),
            |c| {
                ask(c);
                c.obs.filter = KalmanFilter::Linear;
            },
            &[words, "not family=\"poisson\" with link=\"log\""],
        );
        assert_eq!(said(cfg_of(2, KalmanObs::default()), ask), Ok(()));
    }
}

/// `cholesky` leaves the lower triangle `L` with `L L' = A`, and refuses a
/// matrix with a pivot that is not a finite number above 0.
#[test]
fn a_cholesky_factor_times_its_transpose_is_the_matrix() {
    for n in 1..6_usize {
        // `B B' + I` for a `B` of no pattern.
        let b: Vec<f64> = (0..n * n).map(|i| ((i * i + 3 * i) as f64).sin()).collect();
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] = (0..n).map(|l| b[i * n + l] * b[j * n + l]).sum::<f64>();
            }
            a[i * n + i] += 1.0;
        }
        let mut l = a.clone();
        assert!(cholesky(&mut l, n));
        for i in 0..n {
            assert!(l[i * n + i] > 0.0);
            for j in 0..=i {
                let got: f64 = (0..=j).map(|c| l[i * n + c] * l[j * n + c]).sum();
                close(got, a[i * n + j], 1e-12, &format!("{n}: {i} {j}"));
            }
        }
    }
    for bad in [
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0, 1.0],
        [1.0, 0.0, 2.0, 1.0],
        [f64::INFINITY, 0.0, 0.0, 1.0],
        [f64::NAN, 0.0, 0.0, 1.0],
    ] {
        assert!(!cholesky(&mut bad.clone(), 2), "{bad:?}");
    }
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(!cholesky(&mut [bad], 1), "{bad}");
    }
}

/// `take_rank1_sym` takes `s g g'` from `p`, both triangles alike.
#[test]
fn a_rank_one_downdate_takes_s_g_g_transposed() {
    let n = 4;
    let gain = [0.5, -1.0, 2.0, 0.25];
    let s = 0.7;
    let start: Vec<f64> = (0..n * n)
        .map(|i| ((i / n) * (i % n) + i / n + i % n) as f64 + 10.0)
        .collect();
    let mut p = start.clone();
    take_rank1_sym(&mut p, &gain, s);
    for i in 0..n {
        for j in 0..n {
            let want = start[i * n + j] - s * gain[i] * gain[j];
            close(p[i * n + j], want, 1e-14, &format!("{i} {j}"));
        }
    }
}

/// `dμ/dη`, in closed form.
fn rise_of_mean(o: &KalmanObs, eta: f64) -> f64 {
    match o.link {
        KalmanLink::Identity => 1.0,
        KalmanLink::Log => eta.exp(),
        KalmanLink::Logit => mean(o, eta) * (1.0 - mean(o, eta)),
        KalmanLink::Inverse => -1.0 / (eta * eta),
        KalmanLink::Power => {
            let a = 1.0 / (1.0 - power(o));
            a * eta.powf(a - 1.0)
        }
    }
}

// One row's step, computed from the module docs' definitions on the whole
// vector: the prior is the state's `P` with the gap's process noise, and
// the posterior is read by dense products, a bisection and `crate::oracle`.

const Q: [f64; 3] = [2e-3, 3e-3, 5e-3];

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn times(a: &[f64], x: &[f64]) -> Vec<f64> {
    a.chunks(x.len()).map(|row| dot(row, x)).collect()
}

fn feature_row(i: u32) -> [f64; 2] {
    [(f64::from(i) * 1.3).sin(), (f64::from(i) * 0.7).cos() * 1.5]
}

/// A target of the family's support, different for each of two targets.
fn target(o: &KalmanObs, i: u32, j: usize) -> f64 {
    let u = 0.5 + 0.4 * (f64::from(i) * 2.1 + j as f64).sin();
    match o.family {
        KalmanFamily::Binomial => f64::from(u > 0.5),
        KalmanFamily::Poisson => (u * 4.0).floor(),
        KalmanFamily::Gaussian if o.link == KalmanLink::Identity => u,
        _ => 0.3 + u,
    }
}

/// The objective's variables for one target of one row.
struct Row {
    o: KalmanObs,
    x: [f64; 3],
    y: f64,
    w: f64,
    phi: f64,
    beta: Vec<f64>,
    p: Vec<f64>,
}

impl Row {
    fn eta(&self) -> f64 {
        dot(&self.x, &self.beta)
    }

    /// `f(δ) = δ²/(2v) + w d(y, g⁻¹(η̃ + δ))/(2φ)`'s derivative.
    fn slope_of_objective(&self, d: f64, v: f64) -> f64 {
        let eta = self.eta() + d;
        let mu = mean(&self.o, eta);
        d / v
            - self.w * (self.y - mu) * rise_of_mean(&self.o, eta)
                / (self.phi * variance(&self.o, mu))
    }

    fn objective(&self, d: f64, v: f64) -> f64 {
        let mu = mean(&self.o, self.eta() + d);
        d * d / (2.0 * v) + self.w * self.o.deviance_libm(self.y, mu) / (2.0 * self.phi)
    }

    /// The posterior mode along `P z`, by bisection on the derivative,
    /// inside the link's domain (`η > 0` under inverse and power links).
    fn mode(&self, v: f64) -> f64 {
        let floor = match self.o.link {
            KalmanLink::Inverse | KalmanLink::Power => 1e-9 - self.eta(),
            _ => f64::NEG_INFINITY,
        };
        let mut reach = 0.125;
        let (mut lo, mut hi) = loop {
            let (lo, hi) = (floor.max(-reach), floor.max(-reach) + 2.0 * reach);
            if self.slope_of_objective(lo, v) < 0.0 && self.slope_of_objective(hi, v) > 0.0 {
                break (lo, hi);
            }
            reach *= 2.0;
            assert!(reach < 1e6, "no mode: {:?}", self.o);
        };
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if self.slope_of_objective(mid, v) < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }

    /// The iterated step: `β + (δ/v) P z` and `(P⁻¹ + w m²/(φV) z z')⁻¹`.
    fn iterated(&self) -> (Vec<f64>, Vec<f64>) {
        let pz = times(&self.p, &self.x);
        let v = dot(&self.x, &pz);
        let d = self.mode(v);
        let beta = self
            .beta
            .iter()
            .zip(&pz)
            .map(|(b, g)| b + d / v * g)
            .collect();
        let eta = self.eta() + d;
        let mu = mean(&self.o, eta);
        let m = rise_of_mean(&self.o, eta);
        let information = self.w * m * m / (self.phi * variance(&self.o, mu));
        let mut precision = crate::oracle::inverse(&self.p);
        for i in 0..3 {
            for j in 0..3 {
                precision[i * 3 + j] += information * self.x[i] * self.x[j];
            }
        }
        (beta, crate::oracle::inverse(&precision))
    }

    /// Whether the link gives a mean at `η̃ + d`.
    fn inside(&self, d: f64) -> bool {
        !matches!(self.o.link, KalmanLink::Inverse | KalmanLink::Power) || self.eta() + d > 0.0
    }

    /// The unscented transform of the row: `(ζ̄, S, C)` at weight `w`, none
    /// where a sigma point leaves the link's domain.
    fn unscented(&self, w: f64) -> Option<(f64, f64, Vec<f64>)> {
        let o = &self.o;
        match o.ukf_rule {
            UkfRule::ScalarIndex => {
                let pz = times(&self.p, &self.x);
                let reach = (3.0 * dot(&self.x, &pz)).sqrt();
                if !self.inside(-reach) {
                    return None;
                }
                let mu = [0.0, reach, -reach].map(|d| mean(o, self.eta() + d));
                let share = [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0];
                let zbar: f64 = share.iter().zip(&mu).map(|(a, m)| a * m).sum();
                let noise: f64 = match o.ukf_noise {
                    UkfNoise::Plugin => variance(o, mu[0]),
                    UkfNoise::Expected => share
                        .iter()
                        .zip(&mu)
                        .map(|(a, m)| a * variance(o, *m))
                        .sum(),
                };
                let spread: f64 = share
                    .iter()
                    .zip(&mu)
                    .map(|(a, m)| a * (m - zbar) * (m - zbar))
                    .sum();
                let rise = (mu[1] - mu[2]) / (2.0 * reach);
                let cross = pz.iter().map(|g| rise * g).collect();
                Some((zbar, spread + self.phi * noise / w, cross))
            }
            UkfRule::Merwe => {
                let k = 3.0;
                let c = o.ukf_alpha * o.ukf_alpha * (k + o.ukf_kappa);
                // The lower-triangular root of `c P`.
                let mut root = [0.0_f64; 9];
                for j in 0..3 {
                    let d = c * self.p[j * 3 + j]
                        - (0..j)
                            .map(|l| root[j * 3 + l] * root[j * 3 + l])
                            .sum::<f64>();
                    root[j * 3 + j] = d.sqrt();
                    for i in j + 1..3 {
                        let s = c * self.p[i * 3 + j]
                            - (0..j)
                                .map(|l| root[i * 3 + l] * root[j * 3 + l])
                                .sum::<f64>();
                        root[i * 3 + j] = s / root[j * 3 + j];
                    }
                }
                let mut offsets = vec![[0.0; 3]];
                for col in 0..3 {
                    let column = [root[col], root[3 + col], root[6 + col]];
                    offsets.push(column);
                    offsets.push(column.map(|v| -v));
                }
                if offsets.iter().any(|d| !self.inside(dot(&self.x, d))) {
                    return None;
                }
                let mu: Vec<f64> = offsets
                    .iter()
                    .map(|d| mean(o, self.eta() + dot(&self.x, d)))
                    .collect();
                let first = (c - k) / c;
                let weights = |centre: f64| {
                    let mut all = vec![0.5 / c; offsets.len()];
                    all[0] = centre;
                    all
                };
                let wm = weights(first);
                let wc = weights(first + 1.0 - o.ukf_alpha * o.ukf_alpha + o.ukf_beta);
                let zbar = dot(&wm, &mu);
                let noise = match o.ukf_noise {
                    UkfNoise::Plugin => variance(o, mu[0]),
                    UkfNoise::Expected => {
                        wm.iter().zip(&mu).map(|(a, m)| a * variance(o, *m)).sum()
                    }
                };
                let spread: f64 = wc
                    .iter()
                    .zip(&mu)
                    .map(|(a, m)| a * (m - zbar) * (m - zbar))
                    .sum();
                let cross = (0..3)
                    .map(|i| {
                        wc.iter()
                            .zip(&mu)
                            .zip(&offsets)
                            .map(|((a, m), d)| a * d[i] * (m - zbar))
                            .sum()
                    })
                    .collect();
                Some((zbar, spread + self.phi * noise / w, cross))
            }
        }
    }

    /// The unscented step where it has a transform and its posterior is in
    /// the domain and no less likely than the prior along `P z`, else the
    /// iterated one. The flag says which.
    fn unscented_step(&self) -> (Vec<f64>, Vec<f64>, bool) {
        let iterated = || {
            let (beta, p) = self.iterated();
            (beta, p, false)
        };
        let Some((zbar, s, cross)) = self.unscented(self.w) else {
            return iterated();
        };
        let gain: Vec<f64> = cross.iter().map(|c| c / s).collect();
        let err = self.y - zbar;
        let v = dot(&self.x, &times(&self.p, &self.x));
        let d = err * dot(&self.x, &gain);
        if !self.inside(d) || self.objective(d, v) > self.objective(0.0, v) {
            return iterated();
        }
        let beta = self
            .beta
            .iter()
            .zip(&gain)
            .map(|(b, g)| b + g * err)
            .collect();
        let mut p = self.p.clone();
        for i in 0..3 {
            for j in 0..3 {
                p[i * 3 + j] -= s * gain[i] * gain[j];
            }
        }
        (beta, p, true)
    }
}

fn stepping_obs() -> Vec<KalmanObs> {
    let mut all = Vec::new();
    for base in every_obs() {
        if base.family == KalmanFamily::Gaussian && base.link == KalmanLink::Identity {
            continue;
        }
        let base = KalmanObs {
            dispersion: if base.family == KalmanFamily::Gaussian {
                1.0
            } else {
                1.7
            },
            ..base
        };
        all.push(base.clone());
        for (ukf_rule, ukf_noise) in [
            (UkfRule::ScalarIndex, UkfNoise::Expected),
            (UkfRule::ScalarIndex, UkfNoise::Plugin),
            (UkfRule::Merwe, UkfNoise::Expected),
            (UkfRule::Merwe, UkfNoise::Plugin),
        ] {
            all.push(KalmanObs {
                filter: KalmanFilter::Ukf,
                ukf_rule,
                ukf_noise,
                ukf_alpha: 0.9,
                ukf_beta: 1.5,
                ukf_kappa: 0.5,
                ..base.clone()
            });
        }
    }
    all
}

/// Two targets on two features and an intercept, at a prior wide enough for
/// the link to matter.
fn stepping_cfg(o: &KalmanObs) -> KalmanCfg {
    let mut cfg = cfg_of(2, o.clone());
    cfg.n_targets = 2;
    cfg.p0 = 0.05;
    cfg.q = Some(Q.to_vec());
    cfg.noise_units = false;
    if o.family == KalmanFamily::Gaussian {
        cfg.obs_var = Some(0.8);
    }
    cfg
}

/// Each row's prediction, variance of it and step are their definitions:
/// every family and link, the extended filter and both unscented rules with
/// both noises, at weights other than 1 and gaps other than 1.
#[test]
fn a_nonlinear_rows_step_is_its_definition() {
    use crate::OnlineModel;
    let (mut unscented, mut iterated) = (0, 0);
    for o in stepping_obs() {
        let cfg = stepping_cfg(&o);
        let phi = cfg.obs_var.unwrap_or(o.dispersion);
        let mut m = Kalman::new(cfg).unwrap();
        for i in 0..40_u32 {
            let what = format!("{o:?} row {i}");
            let x = feature_row(i);
            let y = [target(&o, i, 0), target(&o, i, 1)];
            let (d, w) = (0.5 + f64::from(i % 3), 0.4 + 0.5 * f64::from(i % 4));
            let before = m.clone();
            let read = m.predict(&x, d);
            let step = m.step(&x, &[Some(y[0]), Some(y[1])], d, w);
            assert_eq!(
                read.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                step.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{what}"
            );
            // The first rows start each level and leave the prior wide.
            if i < 8 {
                continue;
            }
            for j in 0..2 {
                let mut p = before.p[j].clone();
                for c in 0..3 {
                    p[c * 3 + c] += Q[c] * d;
                }
                let row = Row {
                    o: o.clone(),
                    x: [1.0, x[0], x[1]],
                    y: y[j],
                    w,
                    phi,
                    beta: before.beta[j].clone(),
                    p,
                };
                let (pred, beta, p) = match o.filter {
                    KalmanFilter::Ukf => {
                        let zbar = match row.unscented(w) {
                            Some((zbar, _, _)) => zbar,
                            None => mean(&o, row.eta()),
                        };
                        let (beta, p, took) = row.unscented_step();
                        if took {
                            unscented += 1;
                        } else {
                            iterated += 1;
                        }
                        (zbar, beta, p)
                    }
                    _ => {
                        let (beta, p) = row.iterated();
                        (mean(&o, row.eta()), beta, p)
                    }
                };
                close(step.pred[j], pred, 1e-9, &format!("{what}: pred {j}"));
                for c in 0..3 {
                    close(
                        m.beta[j][c],
                        beta[c],
                        1e-7,
                        &format!("{what}: beta {j} {c}"),
                    );
                }
                for c in 0..9 {
                    close(m.p[j][c], p[c], 1e-7, &format!("{what}: p {j} {c}"));
                }
            }
            // The variance of a prediction at this state, at weight 1.
            let var = m.pred_var(&x);
            for j in 0..2 {
                let row = Row {
                    o: o.clone(),
                    x: [1.0, x[0], x[1]],
                    y: y[j],
                    w: 1.0,
                    phi,
                    beta: m.beta[j].clone(),
                    p: m.p[j].clone(),
                };
                // The extended filter's where there is no transform.
                let extended = || {
                    let eta = row.eta();
                    let gradient = rise_of_mean(&o, eta);
                    let v = dot(&row.x, &times(&row.p, &row.x));
                    gradient * gradient * v + phi * variance(&o, mean(&o, eta))
                };
                let want = match o.filter {
                    KalmanFilter::Ukf => row.unscented(1.0).map_or_else(extended, |u| u.1),
                    _ => extended(),
                };
                close(var[j], want, 1e-7, &format!("{what}: variance {j}"));
            }
        }
    }
    assert!(unscented > 500, "{unscented} {iterated}");
}

/// The process noise of a slot over a gap `d`: `d` for a random walk, and
/// `(1 − φ^{2d}) / (1 − φ²)`, `φ = 2^{−1/r}`, for one that reverts with half
/// life `r`, at sizes of `r` and `d` far apart.
#[test]
fn a_reverting_slots_noise_is_the_ornstein_uhlenbeck_variance() {
    let with = |r: f64| {
        let mut cfg = cfg_of(1, KalmanObs::default());
        cfg.revert_half_life = vec![r];
        cfg
    };
    assert_eq!(ou_factor_portable(&with(f64::INFINITY), 0, 7.5), 7.5);
    assert_eq!(ou_factor_portable(&with(3.0), 0, 0.0), 0.0);
    for r in [0.5_f64, 1.0, 40.0] {
        let phi = 0.5_f64.powf(1.0 / r);
        for d in [0.5, 1.0, 3.0, 25.0] {
            let want = (1.0 - phi.powf(2.0 * d)) / (1.0 - phi * phi);
            close(ou_factor_portable(&with(r), 0, d), want, 1e-12, "moderate");
        }
        // A gap of next to nothing: `a d / (1 − e^{−a})`, `a = 2 ln 2 / r`.
        let a = std::f64::consts::LN_2 * 2.0 / r;
        let d = 1e-17;
        let want = a * d / (1.0 - (-a).exp());
        let got = ou_factor_portable(&with(r), 0, d);
        assert!((got - want).abs() <= 1e-12 * want, "{got:e} {want:e}");
    }
    // A half life past 1e15, over a gap as long: the reversion still tells,
    // `d (1 − x/2 + x²/6)` with `x = a d`.
    let (r, d) = (1e18, 1e15);
    let x = std::f64::consts::LN_2 * 2.0 / r * d;
    let want = d * (1.0 - x / 2.0 + x * x / 6.0);
    let got = ou_factor_portable(&with(r), 0, d);
    assert!((got - want).abs() <= 1e-9 * want, "{got:e} {want:e}");
}

/// The gap's noise on `P` in the anchor coordinates is `T diag(q g) T'`: an
/// anchor slope is the standardized one over `a_i`, and the anchor intercept
/// the standardized one less `Σ c_i/a_i` of the slopes. Without
/// standardizing `T` is the identity. A slot without a prior yet takes none,
/// nor does an intercept still waiting for its level.
#[test]
fn a_gaps_noise_is_the_congruence_of_the_standardized_noise() {
    let q = [0.3, 0.7, 1.1, 1.3];
    let map_a = [1.0, 2.0, 0.5, 4.0];
    let map_c = [0.0, 3.0, -1.0, 0.25];
    let start: Vec<f64> = (0..16)
        .map(|i| 0.01 * ((i / 4) * (i % 4) + i / 4 + i % 4) as f64 + 1.0)
        .collect();
    for case in 0..128_u32 {
        let on = |bit: u32| case & (1 << bit) != 0;
        let (standardize, intercept, open, reverts) = (on(0), on(1), on(2), on(3));
        // One or two slots of the four (or three) not yet sized.
        let unsized_slot = if on(4) { Some(2) } else { None };
        let d = if on(5) { 2.5 } else { 1.0 };
        let k = 3 + usize::from(intercept);
        let off = usize::from(intercept);
        let mut cfg = cfg_of(3, KalmanObs::default());
        cfg.fit_intercept = intercept;
        cfg.standardize = standardize;
        if reverts {
            cfg.revert_half_life = if on(6) {
                vec![5.0]
            } else {
                vec![5.0, 7.0, 11.0, 13.0][..k].to_vec()
            };
        }
        let mut before: Vec<f64> = (0..k)
            .flat_map(|i| (0..k).map(move |j| (i, j)))
            .map(|(i, j)| start[i * 4 + j])
            .collect();
        if let Some(u) = unsized_slot {
            for j in 0..k {
                before[u * k + j] = 0.0;
                before[j * k + u] = 0.0;
            }
        }
        let gap = |i: usize| {
            if reverts {
                let phi = 0.5_f64.powf(1.0 / cfg.revert_of(i));
                (1.0 - phi.powf(2.0 * d)) / (1.0 - phi * phi)
            } else {
                d
            }
        };
        let taken = |i: usize| Some(i) != unsized_slot && !(open && i < off);
        // `T`'s transpose, as the oracle's `T' A T` takes it.
        let mut t = vec![0.0; k * k];
        for i in 0..k {
            if !standardize || i < off {
                t[i * k + i] = 1.0;
                continue;
            }
            t[i * k + i] = 1.0 / map_a[i];
            // The intercept moves against the slopes once it is started.
            if off == 1 && !open {
                t[i * k] = -map_c[i] / map_a[i];
            }
        }
        let mut noise = vec![0.0; k * k];
        for i in 0..k {
            if taken(i) {
                noise[i * k + i] = q[i] * gap(i);
            }
        }
        let added = crate::oracle::congruence(&t, &noise);
        let want: Vec<f64> = before.iter().zip(&added).map(|(p, n)| p + n).collect();

        let sized: Vec<bool> = (0..k).map(|i| Some(i) != unsized_slot).collect();
        let mut p = before.clone();
        add_noise_to(
            &cfg,
            &q[..k],
            d,
            open,
            &sized,
            &map_a[..k],
            &map_c[..k],
            &mut p,
        );
        for i in 0..k * k {
            close(p[i], want[i], 1e-12, &format!("case {case} entry {i}"));
        }
        if !reverts {
            let mut p = before.clone();
            add_noise_rw_to(&cfg, &q[..k], d, open, &map_a[..k], &map_c[..k], &mut p);
            for i in 0..k * k {
                close(
                    p[i],
                    want[i],
                    1e-12,
                    &format!("case {case} entry {i}, random walk"),
                );
            }
        }
    }
    // No gap, no noise, whatever the half lives.
    let mut p = start.clone();
    let mut cfg = cfg_of(3, KalmanObs::default());
    cfg.revert_half_life = vec![5.0];
    add_noise_to(&cfg, &q, 0.0, false, &[true; 4], &map_a, &map_c, &mut p);
    assert_eq!(p, start);
}

/// Merwe's points are of the sized block of `P`: a slot with no variance yet
/// has a zero column in `√(c P)`, whose two points sit on the centre, so the
/// transform is still the one of `k` dimensions. And a filter's scratch grows
/// again as slots are sized.
#[test]
fn merwes_transform_is_of_every_slot_sized_or_not() {
    let mut o = obs(KalmanFamily::Binomial, KalmanLink::Logit, None);
    o.ukf_rule = UkfRule::Merwe;
    o.ukf_alpha = 0.9;
    o.ukf_kappa = 0.5;
    o.ukf_noise = UkfNoise::Expected;
    let k = 4;
    let zs = [1.0, 2.0, -0.5, 0.75];
    let eta0 = 0.3;
    let c = 0.81 * 4.5;
    let mut all = NonlinearWork::default();
    all.ensure(k, 1);
    let mut pz = vec![0.0; k];
    for sized in [&[0, 2, 3][..], &[0, 1, 2, 3][..], &[1][..]] {
        let mut p = vec![0.0; k * k];
        for &i in sized {
            for &j in sized {
                p[i * k + j] = if i == j {
                    0.5 + 0.1 * i as f64
                } else {
                    0.04 * (i + j) as f64
                };
            }
        }
        // The lower-triangular root of `c P`, its unsized columns zero.
        let mut root = vec![0.0_f64; k * k];
        for &j in sized {
            let below: f64 = (0..j).map(|l| root[j * k + l] * root[j * k + l]).sum();
            root[j * k + j] = (c * p[j * k + j] - below).sqrt();
            for &i in sized.iter().filter(|&&i| i > j) {
                let below: f64 = (0..j).map(|l| root[i * k + l] * root[j * k + l]).sum();
                root[i * k + j] = (c * p[i * k + j] - below) / root[j * k + j];
            }
        }
        let wi = 0.5 / c;
        let centre = mean(&o, eta0);
        let mut zbar = (c - k as f64) / c * centre;
        let mut noise = (c - k as f64) / c * variance(&o, centre);
        for col in 0..k {
            let d: f64 = (0..k).map(|r| zs[r] * root[r * k + col]).sum();
            for at in [eta0 + d, eta0 - d] {
                zbar += wi * mean(&o, at);
                noise += wi * variance(&o, mean(&o, at));
            }
        }
        let ev = eval_ukf(&o, eta0, &p, &zs, &mut pz, &mut all.ukf).expect("a centre mean");
        assert!(!ev.fallback_ekf, "{sized:?}");
        assert_eq!(ev.merwe_n, sized.len(), "{sized:?}");
        close(ev.pred, zbar, 1e-12, &format!("mean of {sized:?}"));
        close(ev.merwe_v, noise, 1e-12, &format!("noise of {sized:?}"));
    }
}

/// The scalar-index gain needs a noise, as Merwe's does: with none, the
/// spread of the points alone gives no gain.
#[test]
fn a_scalar_index_gain_needs_a_noise() {
    let ev = UkfEval {
        pred: 1.0,
        mu0: 1.0,
        fallback_ekf: false,
        sc_delta: 1.0,
        sc_mu_p: 2.0,
        sc_mu_m: 0.5,
        merwe_n: 0,
        merwe_v: 0.0,
    };
    let gain = |r_scale: f64, weight: f64| {
        let mut g = [0.0];
        let got = ukf_gain(
            &KalmanObs::default(),
            &ev,
            r_scale,
            weight,
            &[2.0],
            &mut UkfScratch::default(),
            &mut g,
        );
        (got, g[0])
    };
    // `S = 2/3·0 + (1² + 0.5²)/6 + R`, the slope `(2 − 0.5) / 2`.
    let s = 1.25 / 6.0 + 2.0;
    let (ok, g) = gain(4.0, 2.0);
    let (got_s, got_r, zbar) = ok.expect("a gain");
    close(got_s, s, 1e-15, "S");
    assert_eq!((got_r, zbar), (2.0, 1.0));
    close(g, 0.75 / s * 2.0, 1e-15, "K");
    assert_eq!(gain(0.0, 2.0).0, Err(NoGain::Undefined));
    assert_eq!(gain(4.0, f64::INFINITY).0, Err(NoGain::Undefined));
    // No spread, `z' P z = 0`: the points are the centre, the gain is 0.
    let mut g = [7.0];
    let got = ukf_gain(
        &KalmanObs::default(),
        &UkfEval {
            sc_delta: 0.0,
            sc_mu_p: 1.0,
            sc_mu_m: 1.0,
            ..ev
        },
        4.0,
        2.0,
        &[0.0],
        &mut UkfScratch::default(),
        &mut g,
    );
    assert_eq!((got, g[0]), (Ok((2.0, 2.0, 1.0)), 0.0));
}

/// The level's start: the index goes to `g(μ₀)` and the intercept takes
/// `z' P z + R/m²`, `R = φ V(μ₀) / w`, against `−P z` for the slopes. With no
/// variance to give it, an infinite one, or no finite shift, nothing moves.
#[test]
fn a_level_takes_the_variance_of_the_reading_that_starts_it() {
    // The observation, y, μ₀, g(μ₀) and `R/m²` at `φ = 1.7`, `w = 2.5`.
    let (phi, w) = (1.7_f64, 2.5_f64);
    let odds = |mu: f64| (mu / (1.0 - mu)).ln();
    let (b, c) = (3.0 / 3.5, 0.5 / w);
    let cases = [
        (
            obs(KalmanFamily::Gamma, KalmanLink::Log, None),
            3.0,
            3.0_f64.ln(),
            phi / w,
        ),
        (
            obs(KalmanFamily::Binomial, KalmanLink::Logit, None),
            1.0,
            odds(b),
            phi / (w * b * (1.0 - b)),
        ),
        (
            obs(KalmanFamily::Poisson, KalmanLink::Log, None),
            0.0,
            c.ln(),
            phi / (w * c),
        ),
    ];
    let slopes = [0.0, 0.0, 0.0, 0.0, 0.6, 0.2, 0.0, 0.2, 0.9];
    let zs = [1.0, 0.5, -2.0];
    let pz = times(&slopes, &zs);
    let zpz = dot(&zs, &pz);
    let fresh = |o: &KalmanObs, z: [f64; 3], eta: f64| {
        let mut m = Kalman::new(cfg_of(2, o.clone())).unwrap();
        assert_eq!(m.cfg.k_total(), 3);
        m.p[0] = slopes.to_vec();
        m.zs = z.to_vec();
        m.pz = vec![0.0; 3];
        m.zb = vec![eta];
        m
    };
    for (o, y, eta0, r) in cases {
        let mut m = fresh(&o, zs, 0.2);
        let level = m.beta[0][0];
        assert!(m.level_start(0, y, w, phi), "{o:?}");
        close(m.beta[0][0], level + eta0 - 0.2, 1e-14, "level");
        let s = zpz + r;
        let want = [s, -pz[1], -pz[2], -pz[1], 0.6, 0.2, -pz[2], 0.2, 0.9];
        for i in 0..9 {
            close(m.p[0][i], want[i], 1e-14, &format!("{o:?} entry {i}"));
        }
        // No noise and no slope: no variance to start from. An infinite
        // noise, or an index past every number: no start either.
        for (z, eta, scale) in [
            ([1.0, 0.0, 0.0], 0.2, 0.0),
            (zs, 0.2, f64::INFINITY),
            (zs, f64::INFINITY, phi),
        ] {
            let mut m = fresh(&o, z, eta);
            let held = (m.beta.clone(), m.p.clone());
            assert!(!m.level_start(0, y, w, scale), "{o:?} {eta} {scale}");
            assert_eq!((m.beta, m.p), held);
        }
    }
}

/// The iterated step ends at the posterior mode along `P z`, from the
/// prior's index or, where that has no mean, from the observation's own: on
/// priors narrow and wide, targets near and far, scales and weights other
/// than 1.
#[test]
fn the_iterated_step_reaches_the_posterior_mode() {
    let root = [1.0, 0.0, 0.0, 0.3, 0.8, 0.0, -0.2, 0.1, 0.9];
    let mut prior = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            prior[i * 3 + j] = (0..3).map(|l| root[i * 3 + l] * root[j * 3 + l]).sum();
        }
    }
    let x = [1.0, 0.6, -0.4];
    let mut reached = 0;
    for o in every_obs() {
        if o.family == KalmanFamily::Gaussian && o.link == KalmanLink::Identity {
            continue;
        }
        let ys: &[f64] = match o.family {
            KalmanFamily::Binomial => &[0.0, 1.0, 0.35],
            KalmanFamily::Poisson => &[0.0, 3.0, 60.0],
            KalmanFamily::Gaussian if o.link == KalmanLink::Logit => &[0.1, 0.9, 0.999],
            // Far above a small mean, the row's curvature is negative.
            KalmanFamily::Gaussian if o.link == KalmanLink::Log => &[0.2, 30.0, 1000.0],
            // No outcome of 0 past a power of 2.
            KalmanFamily::Tweedie if o.var_power < Some(2.0) => &[0.0, 2.0, 25.0],
            _ => &[0.2, 3.0, 30.0],
        };
        // Indices of the prior: inside every link's domain, and past the
        // edge of the inverse and power links'.
        for beta in [
            [0.8, 0.2, -0.1],
            [2.5, -0.3, 0.4],
            [-0.6, 0.1, 0.2],
            [-5.0, 0.1, 0.2],
        ] {
            for scale in [0.01, 1.0, 40.0] {
                for (phi, w) in [(0.1, 1.0), (1.7, 2.5), (100.0, 1.0)] {
                    for &y in ys {
                        let row = Row {
                            o: o.clone(),
                            x,
                            y,
                            w,
                            phi,
                            beta: beta.to_vec(),
                            p: prior.iter().map(|v| scale * v).collect(),
                        };
                        let what = format!("{o:?} beta {beta:?} scale {scale} phi {phi} y {y}");
                        let mut m = Kalman::new(stepping_cfg(&o)).unwrap();
                        m.beta[0] = row.beta.clone();
                        m.p[0] = row.p.clone();
                        m.zs = x.to_vec();
                        m.pz = vec![0.0; 3];
                        m.gain = vec![0.0; 3];
                        m.zb = vec![row.eta()];
                        assert!(m.iterated_step(0, y, w, phi, None), "{what}");
                        let (beta, p) = row.iterated();
                        // The step, not the state it lands on, is what the
                        // mode decides.
                        let size = beta
                            .iter()
                            .zip(&row.beta)
                            .map(|(a, b)| (a - b).abs())
                            .fold(1e-9, f64::max);
                        for i in 0..3 {
                            assert!(
                                (m.beta[0][i] - beta[i]).abs() <= 1e-6 * size,
                                "{what}: beta {i} {} {}",
                                m.beta[0][i],
                                beta[i]
                            );
                        }
                        for i in 0..9 {
                            assert!(
                                (m.p[0][i] - p[i]).abs() <= 1e-6 * scale,
                                "{what}: p {i} {} {}",
                                m.p[0][i],
                                p[i]
                            );
                        }
                        reached += 1;
                    }
                }
            }
        }
    }
    assert!(reached > 500, "{reached}");
}

/// The step on rows whose objective is hard for Newton: not convex, with two
/// modes, with no curvature at the start, or at an index of 1e15. Each ends on a mode, and where
/// there are two, on the one the step's own path leads to.
#[test]
fn the_iterated_step_ends_on_a_mode_of_a_hard_row() {
    let gaussian = obs(KalmanFamily::Gaussian, KalmanLink::Log, None);
    let tweedie = obs(KalmanFamily::Tweedie, KalmanLink::Log, Some(2.5));
    let binomial = obs(KalmanFamily::Binomial, KalmanLink::Logit, None);
    let gamma = obs(KalmanFamily::Gamma, KalmanLink::Inverse, None);
    // (observation, index, its variance, y, weight, scale, the step)
    for (o, eta, v, y, w, phi, want) in [
        (
            &gaussian,
            3.989_45,
            1.228e-5,
            117.077,
            28.23,
            0.0226,
            0.769_700_75,
        ),
        (
            &gaussian, -10.0047, 831.38, 111.675, 0.128, 0.485, 14.720_287,
        ),
        (&tweedie, 11.85, 577.0, 1.299_87, 28.9, 14.0, -11.576_530),
        (
            &binomial,
            3.922_772_903_686_649,
            16.723_160_015_026_96,
            0.0,
            0.189_212_749_576_602_72,
            0.014_452_300_838_079_387,
            -7.291_07,
        ),
        (&gaussian, 0.0, 1.0, 3.0, 1.0, 1.0, 0.967_863_551_202_904),
        // A vast index: `u = (η̃ + δ) / η̃` solves `u² + 2 u − 1 = 0`.
        (
            &gamma,
            1e15,
            1e30,
            3e-15,
            1.0,
            1.0,
            (2f64.sqrt() - 2.0) * 1e15,
        ),
    ] {
        let mut p = vec![0.0; 9];
        (p[0], p[4], p[8]) = (v, v, v);
        let row = Row {
            o: o.clone(),
            x: [1.0, 0.0, 0.0],
            y,
            w,
            phi,
            beta: vec![eta, 0.0, 0.0],
            p,
        };
        let mut m = Kalman::new(stepping_cfg(o)).unwrap();
        m.beta[0] = row.beta.clone();
        m.p[0] = row.p.clone();
        m.zs = vec![1.0, 0.0, 0.0];
        m.pz = vec![0.0; 3];
        m.gain = vec![0.0; 3];
        m.zb = vec![eta];
        assert!(m.iterated_step(0, y, w, phi, None), "{eta} {y}");
        let step = m.beta[0][0] - eta;
        // The objective turns upward within a hundred-thousandth of its
        // step's size on either side.
        let near = 1e-5 * step.abs().max(1e-3);
        assert!(
            row.slope_of_objective(step - near, v) < 0.0
                && row.slope_of_objective(step + near, v) > 0.0,
            "{eta} {y}: {step} is no mode"
        );
        assert!(
            (step - want).abs() <= 1e-4 * want.abs(),
            "{eta} {y}: {step}"
        );
    }
}

/// A prior variance past half the largest double still takes a step: at a
/// flat prior the mode is the row's own index, `ln y`.
#[test]
fn a_prior_variance_past_half_the_largest_double_takes_the_step() {
    let o = obs(KalmanFamily::Poisson, KalmanLink::Log, None);
    let mut m = Kalman::new(stepping_cfg(&o)).unwrap();
    m.p[0] = vec![1e308, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    m.beta[0] = vec![0.0; 3];
    m.zs = vec![1.0, 0.0, 0.0];
    m.pz = vec![0.0; 3];
    m.gain = vec![0.0; 3];
    m.zb = vec![0.0];
    assert!(m.iterated_step(0, 0.5, 1.0, 1.0, None));
    assert!((m.beta[0][0] + 2f64.ln()).abs() < 1e-9, "{}", m.beta[0][0]);
}

/// The iterated step refuses, with nothing moved, where the row gives no
/// step: a variance of the index past every number, or a noise of 0.
#[test]
fn the_iterated_step_refuses_a_row_that_gives_no_step() {
    let o = obs(KalmanFamily::Poisson, KalmanLink::Log, None);
    let fresh = |v: f64| {
        let mut m = Kalman::new(stepping_cfg(&o)).unwrap();
        m.p[0] = vec![v, 0.0, 0.0, 0.0, v, 0.0, 0.0, 0.0, v];
        m.beta[0] = vec![0.0; 3];
        m.zs = vec![1.0, 0.0, 0.0];
        m.pz = vec![0.0; 3];
        m.gain = vec![0.0; 3];
        m.zb = vec![0.0];
        m
    };
    // `v` is a number, `m² v` at the mode `μ = y = 1e12` is not.
    // `w / φ` past every number against a target at the mean: the noise
    // `φ V / w` is 0 in doubles.
    for (v, y, w, phi) in [(1e290, 1e12, 1.0, 1.0), (1.0, 1.0, 1e300, 1e-300)] {
        let mut m = fresh(v);
        let held = (m.beta.clone(), m.p.clone());
        assert!(!m.iterated_step(0, y, w, phi, None), "{v} {y} {w} {phi}");
        assert_eq!((m.beta, m.p), held);
    }
}

/// Where the mean is undefined at the index: only under the inverse and power
/// links, only for usable features, and only where a target that predicts has
/// no prediction.
#[test]
fn a_mean_is_undefined_only_where_a_predicting_target_has_none() {
    use crate::OnlineModel;
    let o = obs(KalmanFamily::Gamma, KalmanLink::Inverse, None);
    let mut m = Kalman::new(stepping_cfg(&o)).unwrap();
    // Nothing learned: no prediction, and that is not for want of a mean.
    assert!(!m.mean_undefined_in(&[f64::NAN, f64::NAN], &[0.5, -0.5], 1.0));
    for i in 0..30_u32 {
        let x = feature_row(i);
        m.step(
            &x,
            &[Some(target(&o, i, 0)), Some(target(&o, i, 1))],
            1.0,
            1.0,
        );
    }
    // Far along a slope the index is negative: no mean there.
    let far = [-1e3 * m.beta[0][1].signum(), -1e3 * m.beta[0][2].signum()];
    assert!(m.mean_undefined_at(&far, 1.0), "{:?}", m.beta[0]);
    assert!(!m.mean_undefined_at(&[0.1, 0.1], 1.0));
    let unusable = [f64::NAN, 0.1];
    assert!(!m.mean_undefined_in(&[f64::NAN, f64::NAN], &unusable, 1.0));
    assert!(!m.mean_undefined_at(&unusable, 1.0));
}

/// A slot sized after the others takes the prior variance `p0` in the
/// standardized coordinates: `p0 t t'` on the anchor `P`, `t` the unit slot
/// over its scale, less its centre over its scale on the intercept. A slot
/// with no usable scale is left for later.
#[test]
fn a_late_slot_is_sized_at_p0_in_the_standardized_coordinates() {
    use crate::OnlineModel;
    let o = obs(KalmanFamily::Poisson, KalmanLink::Log, None);
    let row = |i: u32, third: f64| {
        let [a, b] = feature_row(i);
        [a + 2.0, b - 1.0, third * ((f64::from(i) * 0.4).sin() + 3.0)]
    };
    for (intercept, prior) in [(true, false), (false, false), (true, true)] {
        let mut cfg = cfg_of(3, o.clone());
        cfg.standardize = true;
        cfg.fit_intercept = intercept;
        cfg.p0 = 3.0;
        let k = cfg.k_total();
        cfg.q = Some(vec![1e-4; k]);
        if prior {
            cfg.coef_prior = Some(vec![vec![0.5; k]]);
        }
        let fitted = |third: f64| {
            let mut m = Kalman::new(cfg.clone()).unwrap();
            for i in 0..20_u32 {
                m.step(&row(i, third), &[Some(target(&o, i, 0))], 1.0, 1.0);
            }
            m
        };
        // A third feature that never varied has no scale yet: not sized.
        let mut m = fitted(0.0);
        let held = m.p[0].clone();
        assert_eq!(m.size_slots_counting(0, 1.0, false), (false, false));
        assert_eq!(m.p[0], held);

        let mut m = fitted(1.0);
        let last = k - 1;
        let mut before = m.p[0].clone();
        for j in 0..k {
            before[last * k + j] = 0.0;
            before[j * k + last] = 0.0;
        }
        m.p[0] = before.clone();
        assert_eq!(m.size_slots_counting(0, 1.0, false), (true, prior));
        let mut t = vec![0.0; k];
        t[last] = 1.0 / m.map_a[last];
        if intercept {
            t[0] = -m.map_c[last] / m.map_a[last];
        }
        for i in 0..k {
            for j in 0..k {
                let want = before[i * k + j] + 3.0 * t[i] * t[j];
                let what = format!("{intercept} {prior} entry {i} {j}");
                close(m.p[0][i * k + j], want, 1e-12, &what);
            }
        }
    }
}

/// Under `standardize` a prior slope on a feature that has not yet varied is
/// an offset on the index: the variance of a prediction is read there, and a
/// mean is undefined where the offset takes the index out of the domain.
#[test]
fn a_prior_slope_not_yet_sized_is_part_of_the_index() {
    use crate::OnlineModel;
    for (family, link) in [
        (KalmanFamily::Poisson, KalmanLink::Log),
        (KalmanFamily::Gamma, KalmanLink::Inverse),
    ] {
        let o = obs(family, link, None);
        let mut cfg = stepping_cfg(&o);
        cfg.standardize = true;
        cfg.n_targets = 1;
        cfg.coef_prior = Some(vec![vec![0.5, 0.0, 0.25]]);
        let fresh = Kalman::new(cfg.clone()).unwrap();
        let mut m = Kalman::new(cfg).unwrap();
        for i in 0..30_u32 {
            let x = [feature_row(i)[0], 0.0];
            m.step(&x, &[Some(target(&o, i, 0))], 1.0, 1.0);
        }
        // The index at `x`: the fit's, and `0.25 x₂` of the prior.
        let fit = |x: &[f64; 2]| dot(&m.anchored(x), &m.beta[0]);
        let base = fit(&[0.1, 0.0]);
        assert!(base > 0.0, "{base}");
        let x = [0.1, 0.4 * base];
        let eta = fit(&x) + 0.25 * x[1];
        let mu = mean(&o, eta);
        let zs = m.anchored(&x);
        let zpz = dot(&zs, &times(&m.covariance_now(0), &zs));
        let rise = rise_of_mean(&o, eta);
        let want = rise * rise * zpz + o.dispersion * variance(&o, mu);
        close(m.pred_var_nonlinear(&x)[0], want, 1e-12, "variance");
        if link == KalmanLink::Inverse {
            // A filter that predicts nothing yet withholds nothing for want
            // of a mean, wherever the prior's index lies.
            assert!(!fresh.mean_undefined_in(&[f64::NAN], &[0.1, -100.0], 1.0));
            // `η̃ + 0.25 x₂` at `x₂ = −6 η̃` is `−η̃/2`: no mean there.
            let down = [0.1, -6.0 * base];
            assert!(m.mean_undefined_in(&[f64::NAN], &down, 1.0));
            let up = [0.1, -2.0 * base];
            assert!(!m.mean_undefined_in(&[f64::NAN], &up, 1.0));
        }
    }
}

/// A read before a row says what the row will say, predictions and reason
/// alike, on a fresh filter, with a target never yet observed, under a floor,
/// with a slot not yet sized and a prior slope waiting on it.
#[test]
fn a_read_says_what_the_row_will_say() {
    use crate::{OnlineModel, Reason};
    let o = obs(KalmanFamily::Poisson, KalmanLink::Log, None);
    for (standardize, intercept, floor, holds, prior) in [
        (false, true, 0.0, false, false),
        (false, true, 4.0, true, false),
        (false, true, 4.0, false, false),
        (true, true, 0.0, false, false),
        (true, false, 0.0, false, false),
        (true, true, 0.0, false, true),
    ] {
        let mut cfg = stepping_cfg(&o);
        cfg.standardize = standardize;
        cfg.fit_intercept = intercept;
        cfg.q = Some(vec![1e-3; cfg.k_total()]);
        cfg.min_weight = floor;
        cfg.min_weight_holds_learning = holds;
        if prior {
            cfg.coef_prior = Some(vec![vec![0.5; cfg.k_total()]; 2]);
        }
        let mut m = Kalman::new(cfg).unwrap();
        for i in 0..30_u32 {
            let [a, b] = feature_row(i);
            // The second feature is 0 until the eighth row, and the second
            // target unseen until the fifth.
            let x = [a, if i < 7 { 0.0 } else { b }];
            let y = [Some(target(&o, i, 0)), (i >= 4).then(|| target(&o, i, 1))];
            let gap = [1.0, 0.5, 2.0][i as usize % 3];
            let read = m.predict(&x, gap);
            let row = m.step(&x, &y, gap, 1.0);
            let what = format!("{standardize} {intercept} {floor} {holds} {prior} row {i}");
            let bits = |p: &[f64]| p.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&read.pred), bits(&row.pred), "{what}");
            assert_eq!(read.withheld, row.withheld, "{what}");
            if floor == 0.0 && i == 0 {
                assert_eq!(row.withheld, Reason::WarmRows, "{what}");
            }
            // Nothing sized yet for a target that has been observed.
            if standardize && !intercept && i == 1 {
                assert_eq!(row.withheld, Reason::WarmRows, "{what}");
            }
            // A fitted target, and one not yet observed, say nothing.
            if floor == 0.0 && !standardize && (1..4).contains(&i) {
                assert_eq!(row.withheld, Reason::None, "{what}");
                assert!(row.pred[0].is_finite() && row.pred[1].is_nan(), "{what}");
            }
            if i > 20 {
                assert_eq!(row.withheld, Reason::None, "{what}");
                assert!(row.pred.iter().all(|p| p.is_finite()), "{what}");
            }
        }
    }
}

/// `sigma2` is the decayed, weighted mean of the squared out-of-sample
/// residuals of the rows that observed the target, and a target's own weight
/// the decayed sum of those rows' weights.
#[test]
fn a_targets_weight_and_residual_variance_are_decayed_means() {
    use crate::OnlineModel;
    let o = obs(KalmanFamily::Poisson, KalmanLink::Log, None);
    let mut cfg = stepping_cfg(&o);
    cfg.decay = crate::Decay::Halflife(5.0);
    let mut m = Kalman::new(cfg).unwrap();
    // Each row's (time, weight, squared residual where it had a prediction),
    // for each target that it observed.
    let mut seen: [Vec<(f64, f64, Option<f64>)>; 2] = [Vec::new(), Vec::new()];
    let mut now = 0.0;
    for i in 0..30_u32 {
        let x = feature_row(i);
        let y = [
            (i % 5 != 2).then(|| target(&o, i, 0)),
            (i % 3 != 0).then(|| target(&o, i, 1)),
        ];
        let gap = [1.0, 0.5, 2.0][i as usize % 3];
        let weight = [1.0, 2.0, 0.0, 0.5][i as usize % 4];
        now += gap;
        let row = m.step(&x, &y, gap, weight);
        for j in 0..2 {
            if let Some(yj) = y[j].filter(|_| weight > 0.0) {
                let resid2 = row.pred[j].is_finite().then(|| (yj - row.pred[j]).powi(2));
                seen[j].push((now, weight, resid2));
            }
            let decayed = |t: f64, w: f64| w * 0.5_f64.powf((now - t) / 5.0);
            let weights: f64 = seen[j].iter().map(|&(t, w, _)| decayed(t, w)).sum();
            close(m.wj[j], weights, 1e-12, &format!("weight {j} row {i}"));
            let (mut top, mut under) = (0.0, 0.0);
            for &(t, w, r) in &seen[j] {
                if let Some(r) = r {
                    top += decayed(t, w) * r;
                    under += decayed(t, w);
                }
            }
            if under > 0.0 {
                close(
                    m.sigma2()[j],
                    top / under,
                    1e-12,
                    &format!("sigma2 {j} row {i}"),
                );
            }
        }
    }
}

/// The features' moments do not depend on the observation: they are the
/// linear filter's, through gaps past a half life and rows of weight 0.
#[test]
fn a_nonlinear_filters_moments_are_the_linear_filters() {
    use crate::OnlineModel;
    let of = |o: KalmanObs| {
        let mut cfg = cfg_of(2, o);
        cfg.standardize = true;
        cfg.decay = crate::Decay::Halflife(4.0);
        cfg.noise_units = false;
        if cfg.obs.family == KalmanFamily::Gaussian {
            cfg.obs_var = Some(1.0);
        }
        Kalman::new(cfg).unwrap()
    };
    let mut linear = of(KalmanObs::default());
    let mut poisson = of(obs(KalmanFamily::Poisson, KalmanLink::Log, None));
    for i in 0..30_u32 {
        let [a, b] = feature_row(i);
        let x = [a + 3.0, b - 1.0];
        let y = [Some(f64::from(i % 4))];
        let gap = [1.0, 9.0, 0.5, 3.0, 2.0][i as usize % 5];
        let weight = [1.0, 0.0, 2.0, 1.0][i as usize % 4];
        linear.step(&x, &y, gap, weight);
        poisson.step(&x, &y, gap, weight);
        let (got, want) = (poisson.stats.parts(), linear.stats.parts());
        for (g, w) in [(got.0, want.0), (got.2, want.2)] {
            for k in 0..3 {
                close(g[k], w[k], 1e-12, &format!("moment {k} row {i}"));
            }
        }
        close(poisson.stats.n_eff(), linear.stats.n_eff(), 1e-12, "weight");
    }
}

/// A gap that ages a reverting prior to nothing within the row's own step
/// leaves the targets without a prediction, and the row says why.
#[test]
fn a_prior_aged_away_within_the_row_still_names_its_reason() {
    use crate::{OnlineModel, Reason};
    let o = obs(KalmanFamily::Poisson, KalmanLink::Log, None);
    for standardize in [false, true] {
        let mut cfg = stepping_cfg(&o);
        cfg.q = Some(vec![0.0; 3]);
        cfg.revert_half_life = vec![1.0; 3];
        cfg.standardize = standardize;
        let mut m = Kalman::new(cfg).unwrap();
        for i in 0..5_u32 {
            let y = [Some(target(&o, i, 0)), Some(target(&o, i, 1))];
            let gap = if i == 4 { 1e6 } else { 1.0 };
            let row = m.step(&feature_row(i), &y, gap, 1.0);
            if row.pred.iter().any(|p| p.is_nan()) {
                assert_ne!(row.withheld, Reason::None, "{standardize} row {i}");
            }
        }
    }
}
