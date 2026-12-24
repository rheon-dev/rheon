//! A forecast `Δ` past the row is what the filter reads for a row `Δ` later
//! with nothing between: its `b` and `P` carried by a row of weight 0 that
//! observes nothing. Its integral is that of those forecasts.

use super::*;
use crate::OnlineModel;
use crate::kalman::horizons::KALMAN_MAX_HORIZONS;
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

/// The variance of a prediction from `q = zᵀ P z`: `q + R/w̄` with `obs_var`;
/// `σ² (q + 1/w̄)` in units of the noise; `σ² (q/σ̄² + 1)` under `share_p`
/// with the noise in the gain, `σ̄²` the positive noises' mean; `q + σ²`
/// otherwise; nothing before the noises it reads are above 0.
#[test]
fn the_variance_adds_the_noise_in_each_modes_units() {
    let base = setups().remove(0);
    let at = |obs_var, noise_units, share_p, calibrated| {
        let s = Setup {
            obs_var,
            noise_units,
            share_p,
            calibrated,
            ..base.clone()
        };
        let mut m = Kalman::new(cfg(&s)).unwrap();
        // A mean row weight of 2, read only under `calibrated_noise`.
        m.wj = vec![6.0; M];
        m.wr = vec![3.0; M];
        let w = if calibrated { 2.0 } else { 1.0 };
        (m, w)
    };
    let q = 3.0;
    for calibrated in [false, true] {
        for share_p in [false, true] {
            let (mut m, w) = at(Some(0.8), true, share_p, calibrated);
            m.sig2 = vec![0.0; M];
            assert_eq!(m.variance_of(1, q), q + 0.8 / w);
            let (mut m, w) = at(None, true, share_p, calibrated);
            m.sig2 = vec![4.0, 0.25];
            assert_eq!(m.variance_of(1, q), 0.25 * (q + 1.0 / w));
            m.sig2 = vec![4.0, 0.0];
            assert!(m.variance_of(1, q).is_nan());
        }
        let (mut m, _) = at(None, false, true, calibrated);
        m.sig2 = vec![4.0, 0.25];
        assert_eq!(m.variance_of(1, q), 0.25 * (q / 2.125 + 1.0));
        m.sig2 = vec![0.25, 0.0];
        // A target without a noise neither reads one nor counts in the mean.
        assert!(m.variance_of(1, q).is_nan());
        assert_eq!(m.variance_of(0, q), 0.25 * (q / 0.25 + 1.0));
        m.sig2 = vec![0.0, 0.0];
        assert!(m.variance_of(0, q).is_nan());
        let (mut m, _) = at(None, false, false, calibrated);
        m.sig2 = vec![4.0, 0.25];
        assert_eq!(m.variance_of(1, q), q + 0.25);
        m.sig2 = vec![4.0, 0.0];
        assert!(m.variance_of(1, q).is_nan());
    }
}

/// At most 64 spans, each a finite number of 0 or more, each asked for once.
#[test]
fn the_spans_are_checked() {
    let with = |horizons: Vec<f64>| {
        let mut c = cfg(&setups()[0]);
        c.horizons = horizons;
        c.validate()
    };
    let spans = |n: usize| (0..n).map(|i| i as f64).collect::<Vec<_>>();
    assert!(with(vec![]).is_ok());
    assert!(with(vec![0.0, 1.5]).is_ok());
    assert!(with(spans(KALMAN_MAX_HORIZONS)).is_ok());
    let err = with(spans(KALMAN_MAX_HORIZONS + 1)).unwrap_err();
    assert!(err.contains("at most 64 spans, but it holds 65"), "{err}");
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        let err = with(vec![1.0, bad]).unwrap_err();
        assert!(
            err.contains("must be a finite span of the clock of 0 or more"),
            "{bad}: {err}"
        );
    }
    let err = with(vec![1.0, 2.0, 1.0]).unwrap_err();
    assert!(err.contains("holds 1 twice"), "{err}");
}

/// A feature that never varies has no scale under `standardize`, so its slot
/// is never sized: its prior slope reads on the raw value and no noise goes
/// to it. Read at a value it has not taken, the forecast still is the read of
/// a row that much later.
#[test]
fn a_slot_never_sized_is_read_as_the_later_row_reads_it() {
    for s in setups().into_iter().filter(|s| s.standardize).step_by(3) {
        let mut m = Kalman::new(cfg(&s))
            .unwrap()
            .with_covariance_form(s.form)
            .unwrap();
        let mut rng = Rng(11);
        for i in 0..60 {
            let x = [rng.next() + 0.5, 2.0];
            let y0 = 1.0 + 2.0 * x[0] + 0.2 * rng.next();
            let y1 = -x[0] + 3.0 * rng.next();
            let d = if i == 0 { 0.0 } else { 0.5 + rng.next().abs() };
            m.step(&x, &[Some(y0), Some(y1)], d, 1.0);
        }
        let x = [0.9, 5.0];
        let out = m.predict(&x, 0.0).pred;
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
            }
        }
    }
}
