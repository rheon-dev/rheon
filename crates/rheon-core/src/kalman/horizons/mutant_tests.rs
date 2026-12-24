//! A forecast `Δ` past the row is what the filter reads for a row `Δ` later
//! with nothing between: its `b` and `P` carried by a row of weight 0 that
//! observes nothing. Its integral is that of those forecasts.

use super::*;
use crate::OnlineModel;
use crate::kalman::{CovarianceForm, Decay, Kalman, KalmanObs};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

const SPANS: [f64; 3] = [0.0, 1.5, 9.0];
const M: usize = 2;

#[derive(Debug, Clone)]
struct Setup {
    standardize: bool,
    share_p: bool,
    intercept: bool,
    revert: Vec<f64>,
    q: Option<f64>,
    obs_var: Option<f64>,
    noise_units: bool,
    calibrated: bool,
    prior: bool,
    weights: bool,
    form: CovarianceForm,
}

fn cfg(s: &Setup) -> KalmanCfg {
    let k = 2 + usize::from(s.intercept);
    KalmanCfg {
        n_features: 2,
        n_targets: M,
        fit_intercept: s.intercept,
        decay: Decay::Halflife(200.0),
        half_life: vec![40.0],
        q: s.q.map(|q| vec![q; k]),
        obs_var: s.obs_var,
        p0: 4.0,
        share_p: s.share_p,
        min_weight: 0.0,
        revert_half_life: if s.revert.len() > 1 {
            s.revert[..k].to_vec()
        } else {
            s.revert.clone()
        },
        standardize: s.standardize,
        min_weight_holds_learning: false,
        noise_units: s.noise_units,
        horizons: SPANS.to_vec(),
        obs: KalmanObs::default(),
        coef_prior: s.prior.then(|| vec![vec![0.7; k]; M]),
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: s.calibrated,
    }
}

/// A filter that has seen 60 rows, its second target missing now and then.
fn trained(s: &Setup) -> (Kalman, Vec<f64>) {
    let mut m = Kalman::new(cfg(s))
        .unwrap()
        .with_covariance_form(s.form)
        .unwrap();
    let mut rng = Rng(7);
    for i in 0..60 {
        let x = [rng.next() + 0.5, 3.0 * rng.next() - 2.0];
        let y0 = 1.0 + 2.0 * x[0] - x[1] + 0.2 * rng.next();
        let y1 = (i % 6 != 2).then(|| -x[0] + 0.5 * x[1] + 3.0 * rng.next());
        let d = if i == 0 { 0.0 } else { 0.5 + rng.next().abs() };
        let w = if s.weights { 0.5 + (i % 4) as f64 } else { 1.0 };
        m.step(&x, &[Some(y0), y1], d, w);
    }
    (m, vec![0.9, -1.3])
}

/// The prediction and its variance for `x`, `dt` after the last row, with no
/// row between.
fn read_at(m: &Kalman, x: &[f64], dt: f64) -> (Vec<f64>, Vec<f64>) {
    let mut later = m.clone();
    if dt > 0.0 {
        later.step(x, &[None; M], dt, 0.0);
    }
    (later.predict(x, 0.0).pred, later.pred_var(x))
}

fn setups() -> Vec<Setup> {
    let mut out = Vec::new();
    let base = Setup {
        standardize: false,
        share_p: false,
        intercept: true,
        revert: vec![f64::INFINITY],
        q: None,
        obs_var: None,
        noise_units: true,
        calibrated: false,
        prior: false,
        weights: false,
        form: CovarianceForm::Covariance,
    };
    let noises = [
        // obs_var, noise_units, calibrated, weights
        (None, true, false, false),
        (None, true, true, true),
        (Some(0.8), true, false, false),
        (Some(0.8), true, true, true),
        (None, false, false, false),
    ];
    for (obs_var, noise_units, calibrated, weights) in noises {
        for share_p in [false, true] {
            for (standardize, intercept, prior) in [
                (false, true, false),
                (true, true, false),
                (true, true, true),
                (false, false, false),
                (true, false, false),
            ] {
                for revert in [vec![f64::INFINITY], vec![15.0], vec![10.0, 20.0, 35.0]] {
                    for q in [None, Some(0.02)] {
                        out.push(Setup {
                            obs_var,
                            noise_units,
                            calibrated,
                            weights,
                            share_p,
                            standardize,
                            intercept,
                            prior,
                            revert: revert.clone(),
                            q,
                            ..base.clone()
                        });
                    }
                }
            }
        }
    }
    let squares: Vec<Setup> = out
        .iter()
        .step_by(7)
        .map(|s| Setup {
            form: CovarianceForm::SquareRoot,
            ..s.clone()
        })
        .collect();
    out.extend(squares);
    out
}

fn close(got: f64, want: f64, tol: f64) -> bool {
    (got - want).abs() <= tol * (1.0 + want.abs()) || (got.is_nan() && want.is_nan())
}

/// `f(Δ)`, `V(Δ)` and `∫_0^Δ f` of every target against the later read.
#[test]
fn a_forecast_is_the_read_of_a_row_that_much_later() {
    let mut checked = 0;
    for s in setups() {
        let (m, x) = trained(&s);
        let out = m.predict(&x, 0.0).pred;
        assert_eq!(out.len(), M + M * 3 * SPANS.len(), "{s:?}");
        for j in 0..M {
            for (h, &dt) in SPANS.iter().enumerate() {
                let at = M + j * 3 * SPANS.len() + 3 * h;
                let (pred, var) = read_at(&m, &x, dt);
                let what = format!("{s:?} target {j} span {dt}");
                assert!(
                    close(out[at], pred[j], 1e-11),
                    "f {what}: {} {}",
                    out[at],
                    pred[j]
                );
                assert!(
                    close(out[at + 2], var[j], 1e-9),
                    "V {what}: {} {}",
                    out[at + 2],
                    var[j]
                );
                // Simpson's rule on the later reads.
                let n = 40;
                let step = dt / n as f64;
                let area: f64 = (0..=n)
                    .map(|i| {
                        let c = if i == 0 || i == n {
                            1.0
                        } else if i % 2 == 1 {
                            4.0
                        } else {
                            2.0
                        };
                        c * read_at(&m, &x, step * i as f64).0[j]
                    })
                    .sum::<f64>()
                    * step
                    / 3.0;
                assert!(
                    close(out[at + 1], area, 1e-8),
                    "F {what}: {} {area}",
                    out[at + 1]
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 1000, "{checked}");
}
