//! The level of a nonlinear target first observed after its features have a
//! scale, under `standardize`: it starts from that observation, as it does
//! without `standardize` and as a target observed from the first row does.

use super::*;

fn cfg(family: KalmanFamily, filter: KalmanFilter, targets: usize, standardize: bool) -> KalmanCfg {
    KalmanCfg {
        n_features: 1,
        n_targets: targets,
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
        obs: KalmanObs {
            family,
            link: KalmanLink::Log,
            filter,
            // Near the draws' own: `1/60` of the square of the mean.
            dispersion: if family == KalmanFamily::Gamma {
                0.02
            } else {
                1.0
            },
            ..KalmanObs::default()
        },
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: false,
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
}

/// The last target, of mean 60, comes at row 300: its next prediction is
/// near its first observation, and every one after it near the same stream's
/// without `standardize`. The feature has a mean of 0 and a spread of 1, so
/// the two filters have the same prior on it but for the moments' own error.
#[test]
fn a_late_target_starts_from_its_first_observation_under_standardize() {
    for family in [KalmanFamily::Poisson, KalmanFamily::Gamma] {
        for filter in [KalmanFilter::Ekf, KalmanFilter::Ukf] {
            for targets in [1, 2] {
                {
                    let at = format!("{family:?} {filter:?} {targets}");
                    let new = |s| Kalman::new(cfg(family, filter, targets, s)).unwrap();
                    let (mut std, mut raw) = (new(true), new(false));
                    let mut r = Draws(11);
                    for i in 0..500 {
                        let x = [r.normal()];
                        let mean = 60.0 * (0.1 * x[0]).exp();
                        let late = (mean + mean.sqrt() * r.normal()).round().max(1.0);
                        let mut y = vec![Some((5.0 + 2.0 * r.normal()).round().max(1.0)); targets];
                        y[targets - 1] = (i >= 300).then_some(late);
                        let d = f64::from(u8::from(i > 0));
                        let (s, u) = (std.step(&x, &y, d, 1.0), raw.step(&x, &y, d, 1.0));
                        let (s, u) = (s.pred[targets - 1], u.pred[targets - 1]);
                        if i <= 300 {
                            assert!(s.is_nan() && u.is_nan(), "{at} row {i}: {s} {u}");
                        } else {
                            assert!((s / mean).ln().abs() < 1.5, "{at} row {i}: {s} of {mean}");
                            assert!((s / u).ln().abs() < 0.2, "{at} row {i}: {s} {u}");
                        }
                    }
                }
            }
        }
    }
}

/// A second target's level, first observed on a row of its own, is that
/// observation's index, and the slope sized on the same row keeps its prior
/// beside it: `P` holds the reading's variance `R / m²` on the row.
#[test]
fn the_slopes_sizing_leaves_the_level_open_for_the_row() {
    for filter in [KalmanFilter::Ekf, KalmanFilter::Ukf] {
        let mut m = Kalman::new(cfg(KalmanFamily::Poisson, filter, 2, true)).unwrap();
        let mut r = Draws(12);
        for i in 0..50 {
            let x = [3.0 + r.normal()];
            m.step(&x, &[Some(5.0), None], f64::from(u8::from(i > 0)), 1.0);
        }
        assert!(m.level_open(1) && !m.level_open(0));
        let x = [4.5];
        m.step(&x, &[Some(5.0), Some(60.0)], 1.0, 1.0);
        let zs = m.anchored(&x);
        let index: f64 = zs.iter().zip(&m.beta[1]).map(|(z, b)| z * b).sum();
        assert!((index - 60f64.ln()).abs() < 1e-12, "{filter:?}: {index}");
        let p = m.cov(1);
        let quad: f64 = (0..4).map(|e| zs[e / 2] * p[e] * zs[e % 2]).sum();
        assert!((quad * 60.0 - 1.0).abs() < 1e-9, "{filter:?}: {quad}");
        assert!(p[3] > 0.0, "the slope is sized");
    }
}
