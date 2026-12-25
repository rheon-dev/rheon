//! `predict` reads a row without learning it, and reports what `step` would:
//! the prediction, the forecasts at the horizons and why either is withheld,
//! under process noise, a coefficient prior and reversion as much as without
//! them, from the first row on (mutation testing of `predict`'s ageing).

use super::*;
use crate::OnlineModel;

const K: usize = 2;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
}

/// The noise the filter weighs a row against: estimated and `p0` in its
/// units, a given variance, or estimated with `p0` absolute.
#[derive(Debug, Clone, Copy)]
enum Noise {
    Units,
    Given,
    Absolute,
}

#[derive(Debug, Clone, Copy)]
struct Case {
    q: bool,
    prior: bool,
    revert: usize,
    standardize: bool,
    share_p: bool,
    intercept: bool,
    noise: Noise,
    form: CovarianceForm,
}

fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    for q in [false, true] {
        for prior in [false, true] {
            for revert in 0..3 {
                for standardize in [false, true] {
                    for share_p in [false, true] {
                        for intercept in [false, true] {
                            for noise in [Noise::Units, Noise::Given, Noise::Absolute] {
                                for form in [CovarianceForm::Covariance, CovarianceForm::SquareRoot]
                                {
                                    out.push(Case {
                                        q,
                                        prior,
                                        revert,
                                        standardize,
                                        share_p,
                                        intercept,
                                        noise,
                                        form,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

fn filter(c: Case) -> Kalman {
    let k = K + usize::from(c.intercept);
    let cfg = KalmanCfg {
        n_features: K,
        n_targets: 2,
        fit_intercept: c.intercept,
        decay: Decay::Halflife(60.0),
        half_life: vec![30.0],
        q: c.q.then(|| (0..k).map(|i| 0.02 * (i + 1) as f64).collect()),
        obs_var: matches!(c.noise, Noise::Given).then_some(0.5),
        p0: 1.0,
        share_p: c.share_p,
        min_weight: 3.0,
        revert_half_life: match c.revert {
            0 => vec![f64::INFINITY],
            1 => vec![12.0],
            _ => (0..k).map(|i| 9.0 * (i + 1) as f64).collect(),
        },
        standardize: c.standardize,
        min_weight_holds_learning: false,
        noise_units: !matches!(c.noise, Noise::Absolute),
        horizons: vec![1.5, 9.0],
        obs: Default::default(),
        coef_prior: c.prior.then(|| {
            (0..2)
                .map(|j| (0..k).map(|i| 0.4 + 0.3 * (i + j) as f64).collect())
                .collect()
        }),
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: false,
    };
    Kalman::new(cfg)
        .unwrap()
        .with_covariance_form(c.form)
        .unwrap()
}

/// The features' scales change as the rows go, so the standardization's map
/// from the coordinates the filter holds is not the identity; the first
/// feature is constant for the first rows, so its slope waits for a scale.
fn row(i: usize, s: &mut u64) -> ([f64; K], [Option<f64>; 2], f64) {
    let grow = 1.0 + i as f64 / 8.0;
    let x0 = if i < 3 { 4.0 } else { 4.0 + grow * lcg(s) };
    let x = [x0, -2.0 + 0.5 * grow * lcg(s)];
    let y0 = 1.0 + 0.6 * x[0] - 0.4 * x[1] + 0.2 * lcg(s);
    let y1 = -3.0 + 0.3 * x[1] + 0.3 * lcg(s);
    // The second target arrives late, and is missing now and then.
    let y1 = (i > 4 && i % 6 != 2).then_some(y1);
    let d = [0.0, 0.7, 1.0, 2.5, 11.0][i % 5];
    (x, [Some(y0), y1], if i == 0 { 0.0 } else { d })
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn predict_reports_what_step_would_under_noise_prior_and_reversion() {
    let mut finite_forecasts = 0;
    for c in cases() {
        let mut m = filter(c);
        let mut s = 29;
        for i in 0..24 {
            let (x, y, d) = row(i, &mut s);
            for ahead in [d, 0.0, 3.5] {
                let read = m.predict(&x, ahead);
                let got = m.clone().step(&x, &y, ahead, 1.0);
                assert_eq!(
                    bits(&read.pred),
                    bits(&got.pred),
                    "{c:?} row {i} ahead {ahead}: {:?} vs {:?}",
                    read.pred,
                    got.pred
                );
                // The reported read, and the two ways a caller asks for it,
                // carry the model's own reason and weights as a step does.
                let reported = m.predict_reported(&x, &y, ahead);
                assert_eq!(bits(&reported.pred), bits(&got.pred), "{c:?} row {i}");
                assert_eq!(
                    reported.withheld, got.withheld,
                    "{c:?} row {i} ahead {ahead}"
                );
                assert_eq!(reported.n_eff, got.n_eff, "{c:?} row {i}");
                assert_eq!(reported.target_n_eff, got.target_n_eff, "{c:?} row {i}");
                let mut into = Step::default();
                m.predict_with_into(&x, &y, ahead, &mut into);
                assert_eq!(bits(&into.pred), bits(&got.pred), "{c:?} row {i}");
                assert_eq!(into.n_eff, got.n_eff, "{c:?} row {i}");
                finite_forecasts += read.pred[2..].iter().filter(|v| v.is_finite()).count();
            }
            m.step(&x, &y, d, if i % 7 == 5 { 0.0 } else { 1.0 });
        }
    }
    assert!(finite_forecasts > 100_000, "{finite_forecasts}");
}

/// A diffuse intercept stays diffuse across the clock: a covariance whose
/// intercept is unsized and whose slopes are sized takes no noise on it, nor
/// the correction the slopes' noise would carry to it, and `predict`'s
/// forecast variances are `step`'s. The state is set by hand: the filter's
/// own first rows size the intercept before any slope.
#[test]
fn an_unsized_intercept_takes_no_noise_across_the_clock() {
    for form in [CovarianceForm::Covariance, CovarianceForm::SquareRoot] {
        let c = Case {
            q: true,
            prior: false,
            revert: 0,
            standardize: true,
            share_p: false,
            intercept: true,
            noise: Noise::Units,
            form,
        };
        let mut m = filter(c);
        // Stationary features, so the moments drift from the anchor without
        // passing the bound that re-maps it: the map's correction to the
        // intercept is not 0.
        let at = |i: usize| {
            let t = i as f64;
            [3.0 + (1.3 * t).sin(), -2.0 + (0.7 * t).cos()]
        };
        for i in 0..20 {
            let x = at(i);
            m.step(&x, &[Some(x[0] - x[1]), Some(x[1])], 1.0, 1.0);
        }
        let k = K + 1;
        let (mut a, mut shift) = (vec![1.0; k], vec![0.0; k]);
        m.map_into(&[true; 3], &mut a, &mut shift);
        assert!(shift[1] != 0.0 && shift[2] != 0.0, "{shift:?}");
        for p in &mut m.p {
            for i in 0..k {
                p[i] = 0.0;
                p[i * k] = 0.0;
            }
        }
        let x = at(20);
        let y = [Some(1.0), Some(2.0)];
        let read = m.predict(&x, 2.5);
        let got = m.clone().step(&x, &y, 2.5, 1.0);
        assert_eq!(bits(&read.pred), bits(&got.pred), "{form:?}");
        assert_eq!(read.withheld, got.withheld, "{form:?}");
        assert!(read.pred[2..].iter().any(|v| v.is_finite()), "{form:?}");
    }
}
