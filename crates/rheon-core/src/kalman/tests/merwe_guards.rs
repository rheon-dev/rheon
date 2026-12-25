//! Review 2026-12-05 THY-06 (PLAN 634): the `merwe` rule's scaled sigma
//! points carry a negative weight off its usual parameters -- the centre's
//! mean weight `1 − k/c` below `α = 1`, its covariance weight
//! `1 − k/c + 1 − α² + β` under `κ < 0` or `β < 0` -- and its quadrature can
//! then give what no distribution has: a posterior covariance that is not
//! positive definite, a mean outside the link's range, a negative expected
//! variance. Each row where it does takes the extended filter's reading, as a
//! failed Cholesky or a sigma point off the link's domain already did. With
//! `κ ≥ 0` and `β ≥ 0` no posterior loses its definiteness; with `c ≥ k` as
//! well (the defaults) no mean weight is negative, and none of the three
//! can happen.

use super::*;
use crate::model::OnlineModel;

/// SplitMix64 and Box-Muller: the draws.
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

    fn pick(&mut self, of: &[f64]) -> f64 {
        of[((self.uniform() * of.len() as f64) as usize).min(of.len() - 1)]
    }
}

/// One feature and an intercept, no process noise, unstandardized.
fn merwe_cfg(
    family: KalmanFamily,
    link: KalmanLink,
    alpha: f64,
    beta: f64,
    kappa: f64,
) -> KalmanCfg {
    KalmanCfg {
        n_features: 1,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(200.0),
        half_life: Vec::new(),
        q: Some(vec![0.0; 2]),
        obs_var: None,
        p0: 1.0,
        share_p: false,
        min_weight: 0.0,
        revert_half_life: vec![f64::INFINITY],
        standardize: false,
        min_weight_holds_learning: false,
        noise_units: true,
        horizons: Vec::new(),
        obs: KalmanObs {
            family,
            link,
            filter: KalmanFilter::Ukf,
            ukf_rule: UkfRule::Merwe,
            ukf_noise: UkfNoise::Expected,
            ukf_alpha: alpha,
            ukf_beta: beta,
            ukf_kappa: kappa,
            ..KalmanObs::default()
        },
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: false,
    }
}

/// The filter of `cfg` and its extended twin, both at the prior `(b, P)`.
fn pair_at(cfg: &KalmanCfg, b: &[f64], p: &[f64]) -> (Kalman, Kalman) {
    let mut ekf_cfg = cfg.clone();
    ekf_cfg.obs.filter = KalmanFilter::Ekf;
    let mut ukf = Kalman::new(cfg.clone()).unwrap();
    let mut ekf = Kalman::new(ekf_cfg).unwrap();
    for m in [&mut ukf, &mut ekf] {
        m.p[0] = p.to_vec();
        m.beta[0] = b.to_vec();
        m.wj[0] = 5.0;
    }
    (ukf, ekf)
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The posterior of every unscented update is positive definite, read by
/// faer's eigensolver (`crate::oracle`), which shares no arithmetic with the
/// update's own test of it (`c Σ δᵢ² < s`). On random priors, regressors,
/// targets and weights, `κ = −1.8` (`α = 1.5`) left 0.5% to 5% of the
/// updates indefinite with a positive diagonal, which the end-of-row check
/// (`lost_definiteness`, the diagonal alone) let through, and `β = −1` half
/// of them; the next row's Cholesky then failed and the filter ran on an
/// indefinite covariance. The test is not met by falling back everywhere: a
/// fifth of the rows or more still take the unscented update, which differs
/// from the extended twin's.
#[test]
fn every_merwe_update_leaves_a_positive_definite_posterior() {
    let mut draws = Draws(634);
    for (alpha, beta, kappa) in [(1.5, 2.0, -1.8), (1.0, -1.0, 0.0), (0.5, -0.5, -1.0)] {
        for (family, link) in [
            (KalmanFamily::Binomial, KalmanLink::Logit),
            (KalmanFamily::Poisson, KalmanLink::Log),
        ] {
            let cfg = merwe_cfg(family, link, alpha, beta, kappa);
            let (mut indefinite, mut unscented, mut extended) = (0, 0, 0);
            for _ in 0..4000 {
                let scale = draws.pick(&[0.3, 1.0, 3.0]);
                let a: Vec<f64> = (0..4).map(|_| scale * draws.normal()).collect();
                let p = [
                    a[0] * a[0] + a[1] * a[1] + 1e-3,
                    a[0] * a[2] + a[1] * a[3],
                    a[0] * a[2] + a[1] * a[3],
                    a[2] * a[2] + a[3] * a[3] + 1e-3,
                ];
                let b = [draws.normal(), draws.normal()];
                let x = [draws.normal() * draws.pick(&[0.3, 1.0, 3.0])];
                let w = draws.pick(&[1.0, 10.0, 1e3, 1e6]);
                let y = match family {
                    KalmanFamily::Binomial => f64::from(draws.uniform() < 0.5),
                    _ => (draws.uniform() * 6.0).floor(),
                };
                let (mut ukf, mut ekf) = pair_at(&cfg, &b, &p);
                ukf.step(&x, &[Some(y)], 0.0, w);
                ekf.step(&x, &[Some(y)], 0.0, w);
                let (values, _) = crate::oracle::sym_eigen(&ukf.p[0]);
                if values[0] <= 0.0 {
                    indefinite += 1;
                }
                if bits(&ukf.p[0]) == bits(&ekf.p[0]) {
                    extended += 1;
                } else {
                    unscented += 1;
                }
            }
            eprintln!(
                "alpha {alpha} beta {beta} kappa {kappa} {family:?}: indefinite {indefinite}, \
                 unscented {unscented}, extended {extended}"
            );
            assert_eq!(
                indefinite, 0,
                "alpha {alpha} beta {beta} kappa {kappa} {family:?}: {indefinite} of 4000 \
                 posteriors not positive definite"
            );
            assert!(
                5 * unscented > unscented + extended,
                "{family:?}: the unscented update was taken on {unscented} rows only"
            );
        }
    }
}

/// The centre's mean weight is `1 − k/c`, `−99` at `α = 0.1` and `k = 2`, so
/// the quadrature's mean of a logistic index can leave `[0, 1]`: from
/// `η = 2` with a spread of 5 along the regressor it was `−17.0`, emitted as
/// the prediction of a probability. The row now reads the extended filter's
/// mean, variance and update, to the bit.
#[test]
fn a_merwe_mean_outside_the_links_range_reads_the_extended_filter() {
    let cfg = merwe_cfg(KalmanFamily::Binomial, KalmanLink::Logit, 0.1, 2.0, 0.0);
    // `c P₀₀ = 0.02 · 1250 = 25`: the pair along the intercept is `η ± 5`.
    let (mut ukf, mut ekf) = pair_at(&cfg, &[2.0, 0.0], &[1250.0, 0.0, 0.0, 1250.0]);
    let x = [0.0];
    let got = ukf.predict(&x, 0.0).pred[0];
    assert!((0.0..=1.0).contains(&got), "a probability of {got}");
    assert_eq!(got.to_bits(), ekf.predict(&x, 0.0).pred[0].to_bits());
    assert_eq!(bits(&ukf.pred_var(&x)), bits(&ekf.pred_var(&x)));
    let (su, se) = (
        ukf.step(&x, &[Some(1.0)], 0.0, 1.0),
        ekf.step(&x, &[Some(1.0)], 0.0, 1.0),
    );
    assert_eq!(su.pred[0].to_bits(), se.pred[0].to_bits());
    assert_eq!(bits(&ukf.beta[0]), bits(&ekf.beta[0]));
    assert_eq!(bits(&ukf.p[0]), bits(&ekf.p[0]));
}

/// The expected noise `φ Σ Wᵢ V(μᵢ) / w` is a variance only while the
/// weights are; at `α = 0.1` it was `−11.4` on a binomial at `η = 0` with a
/// spread of 4, and the predictive variance read NaN while the row was
/// predicted and learned. A negative one reads the extended filter's mean
/// and variance; its update was the extended filter's already.
#[test]
fn a_negative_expected_noise_reads_the_extended_filter() {
    let cfg = merwe_cfg(KalmanFamily::Binomial, KalmanLink::Logit, 0.1, 2.0, 0.0);
    // `c P₀₀ = 0.02 · 800 = 16`: the pair along the intercept is `η ± 4`.
    let (mut ukf, mut ekf) = pair_at(&cfg, &[0.0, 0.0], &[800.0, 0.0, 0.0, 800.0]);
    let x = [0.0];
    let var = ukf.pred_var(&x)[0];
    assert!(
        var > 0.0 && var.is_finite(),
        "a predictive variance of {var}"
    );
    assert_eq!(var.to_bits(), ekf.pred_var(&x)[0].to_bits());
    assert_eq!(
        ukf.predict(&x, 0.0).pred[0].to_bits(),
        ekf.predict(&x, 0.0).pred[0].to_bits()
    );
    let (su, se) = (
        ukf.step(&x, &[Some(1.0)], 0.0, 1.0),
        ekf.step(&x, &[Some(1.0)], 0.0, 1.0),
    );
    assert_eq!(su.pred[0].to_bits(), se.pred[0].to_bits());
    assert_eq!(bits(&ukf.beta[0]), bits(&ekf.beta[0]));
    assert_eq!(bits(&ukf.p[0]), bits(&ekf.p[0]));
}

/// The unscented update of a binomial target on `(b, P)` at `x`, weight 1,
/// from its definition (Wan and van der Merwe's scaled sigma points on the
/// lower Cholesky factor of `c P`, `c = α² (k + κ)`): the predictive variance
/// `s = Σ Wᶜᵢ (μᵢ − ζ̄)² + Σ Wᵐᵢ V(μᵢ)`, the posterior `P − C Cᵀ / s` with
/// `C = Σ Wᶜᵢ (χᵢ − b)(μᵢ − ζ̄)`, and whether its mean and noise are a mean and
/// a variance.
fn unscented_by_hand(cfg: &KalmanCfg, b: &[f64; 2], p: &[f64; 4], x: f64) -> (f64, [f64; 4], bool) {
    let (alpha, beta, kappa) = (cfg.obs.ukf_alpha, cfg.obs.ukf_beta, cfg.obs.ukf_kappa);
    let c = alpha * alpha * (2.0 + kappa);
    let l00 = (c * p[0]).sqrt();
    let l10 = c * p[2] / l00;
    let l11 = (c * p[3] - l10 * l10).sqrt();
    let cols = [[l00, l10], [0.0, l11]];
    let mut chi = vec![*b];
    for col in cols {
        chi.push([b[0] + col[0], b[1] + col[1]]);
        chi.push([b[0] - col[0], b[1] - col[1]]);
    }
    let wm: Vec<f64> = (0..5)
        .map(|i| if i == 0 { 1.0 - 2.0 / c } else { 0.5 / c })
        .collect();
    let mut wc = wm.clone();
    wc[0] += 1.0 - alpha * alpha + beta;
    let mu: Vec<f64> = chi
        .iter()
        .map(|s| 1.0 / (1.0 + (-(s[0] + x * s[1])).exp()))
        .collect();
    let zbar: f64 = (0..5).map(|i| wm[i] * mu[i]).sum();
    let v: f64 = (0..5).map(|i| wm[i] * mu[i] * (1.0 - mu[i])).sum();
    let s = (0..5).map(|i| wc[i] * (mu[i] - zbar).powi(2)).sum::<f64>() + v;
    let mut cross = [0.0; 2];
    for i in 0..5 {
        for (r, cr) in cross.iter_mut().enumerate() {
            *cr += wc[i] * (chi[i][r] - b[r]) * (mu[i] - zbar);
        }
    }
    let post = [
        p[0] - cross[0] * cross[0] / s,
        p[1] - cross[0] * cross[1] / s,
        p[2] - cross[1] * cross[0] / s,
        p[3] - cross[1] * cross[1] / s,
    ];
    (s, post, (0.0..=1.0).contains(&zbar) && v > 0.0)
}

/// Where the quadrature's cross-covariance is more than its predictive
/// variance can carry, the update would leave `P` indefinite, and the row's
/// predictive variance `s` is below the variance its own cross-covariance
/// implies: that row reads the extended filter's predictive variance. Read
/// against the update written from its definition, with faer's eigensolver
/// deciding definiteness, on draws clear of the boundary either way.
#[test]
fn an_indefinite_merwe_update_reads_the_extended_variance() {
    let cfg = merwe_cfg(KalmanFamily::Binomial, KalmanLink::Logit, 1.0, -1.0, 0.0);
    let mut draws = Draws(6340);
    let (mut indefinite, mut definite) = (0, 0);
    for _ in 0..4000 {
        let a: Vec<f64> = (0..4).map(|_| 2.0 * draws.normal()).collect();
        let p = [
            a[0] * a[0] + a[1] * a[1] + 1e-3,
            a[0] * a[2] + a[1] * a[3],
            a[0] * a[2] + a[1] * a[3],
            a[2] * a[2] + a[3] * a[3] + 1e-3,
        ];
        let b = [draws.normal(), draws.normal()];
        let x = draws.normal();
        let (s, post, sound) = unscented_by_hand(&cfg, &b, &p, x);
        if !sound {
            continue; // the mean or the noise reads the extended filter's
        }
        let (values, _) = crate::oracle::sym_eigen(&post);
        let edge = 1e-9 * values[1].abs().max(1.0);
        let (ukf, ekf) = pair_at(&cfg, &b, &p);
        let (got, ext) = (ukf.pred_var(&[x])[0], ekf.pred_var(&[x])[0]);
        if values[0] < -edge {
            indefinite += 1;
            assert_eq!(
                got.to_bits(),
                ext.to_bits(),
                "indefinite at {b:?} {p:?} {x}"
            );
        } else if values[0] > edge {
            definite += 1;
            assert!(
                (got - s).abs() <= 1e-12 * s,
                "the unscented variance {s}, read {got}, at {b:?} {p:?} {x}"
            );
        }
    }
    eprintln!("indefinite {indefinite}, definite {definite}");
    assert!(indefinite > 0 && definite > 0);
}

/// The closed range of the means a link gives: `[0, 1]` under the logit,
/// `[0, ∞)` under the log, inverse and power links, and every number under
/// the identity.
#[test]
fn a_link_holds_the_means_it_gives() {
    use crate::kalman::nonlinear::{KalmanLink, KalmanObs};
    let obs = |link| KalmanObs {
        link,
        ..KalmanObs::default()
    };
    let id = obs(KalmanLink::Identity);
    assert!(
        [-1e300, -1.0, 0.0, 0.5, 1e300]
            .iter()
            .all(|&m| id.holds_mean(m))
    );
    let logit = obs(KalmanLink::Logit);
    for (m, want) in [
        (-1e-9, false),
        (0.0, true),
        (0.5, true),
        (1.0, true),
        (1.0 + 1e-15, false),
        (17.0, false),
    ] {
        assert_eq!(logit.holds_mean(m), want, "logit {m}");
    }
    for link in [KalmanLink::Log, KalmanLink::Inverse, KalmanLink::Power] {
        let o = obs(link);
        for (m, want) in [(-1e-300, false), (0.0, true), (3.0, true), (1e300, true)] {
            assert_eq!(o.holds_mean(m), want, "{link:?} {m}");
        }
    }
}

/// The sigma-point scale is the unscented filter's under the `merwe` rule
/// alone: a `κ` below `−k`, which leaves no scale there, is nobody else's
/// concern.
#[test]
fn only_merwes_unscented_filter_needs_its_scale() {
    let cfg = merwe_cfg(KalmanFamily::Poisson, KalmanLink::Log, 1.0, 2.0, -3.0);
    assert!(Kalman::new(cfg.clone()).is_err());
    let mut scalar = cfg.clone();
    scalar.obs.ukf_rule = UkfRule::ScalarIndex;
    Kalman::new(scalar).unwrap();
    let mut extended = cfg.clone();
    extended.obs.filter = KalmanFilter::Ekf;
    Kalman::new(extended).unwrap();
}
