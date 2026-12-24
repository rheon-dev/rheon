//! The evidence fit's coefficient variances against the posterior's own
//! definition, and the residual variance against the weighted mean of the
//! squared residuals.

use super::sweep_af_support_tests::*;
use super::*;
use crate::{CoefVariance, OnlineModel, Reason, oracle};

/// `Var β = (α Z'Z + λI)⁻¹` in the features scaled by their spreads: slope
/// `i`'s is that over `s_i²`, the intercept's `1/(α n) + m'Σm` in the same
/// units.
#[test]
fn an_evidence_fits_variances_are_its_posteriors() {
    for (intercept, standardize) in [(true, false), (true, true), (false, false), (false, true)] {
        let mut c = cfg(2, 1);
        c.fit_intercept = intercept;
        c.standardize = standardize;
        c.decay = Decay::Halflife(f64::INFINITY);
        c.evidence = Some(EvidenceCfg::ml2());
        c.ridge = vec![0.0];
        let mut m = EwRidge::new(c).unwrap();
        m.set_keep_factor(true);
        let mut data = rows(30, 2, 1, 95);
        for r in &mut data {
            r.x[0] = 3.0 * r.x[0] + 2.0;
            r.x[1] = 0.5 * r.x[1] - 1.0;
            r.w = 1.0;
        }
        feed(&mut m, &data);
        let es = m.evidence.as_ref().unwrap().slots[0].clone().unwrap();
        let n = data.len() as f64;
        let col = |i: usize| data.iter().map(move |r| r.x[i]);
        let mean: Vec<f64> = (0..2)
            .map(|i| {
                if intercept {
                    col(i).sum::<f64>() / n
                } else {
                    0.0
                }
            })
            .collect();
        // The spreads the fit divides by: 1 where it does not standardize.
        let s: Vec<f64> = (0..2)
            .map(|i| {
                if standardize {
                    (col(i).map(|v| (v - mean[i]).powi(2)).sum::<f64>() / n).sqrt()
                } else {
                    1.0
                }
            })
            .collect();
        let mut a = vec![0.0; 4];
        for i in 0..2 {
            for l in 0..2 {
                let g: f64 = data
                    .iter()
                    .map(|r| (r.x[i] - mean[i]) / s[i] * ((r.x[l] - mean[l]) / s[l]))
                    .sum();
                a[i * 2 + l] = es.alpha * g + if i == l { es.lambda } else { 0.0 };
            }
        }
        let sigma = oracle::inverse(&a);
        let Some(CoefVariance::Absolute(v)) = m.coef_variance() else {
            panic!("no variances");
        };
        let off = usize::from(intercept);
        for i in 0..2 {
            let want = sigma[i * 2 + i] / (s[i] * s[i]);
            assert_close(v[0][off + i], want, 1e-9, &format!("{intercept} slope {i}"));
        }
        if intercept {
            let u0: Vec<f64> = (0..2).map(|i| mean[i] / s[i]).collect();
            let want = 1.0 / (es.alpha * n) + oracle::quad_form(&a, &u0);
            assert_close(v[0][0], want, 1e-9, "intercept");
        }
    }
}

/// With no decay the residual variance is `Σ w r² / Σ w` over the rows that
/// had a prediction, `r` the out-of-sample residual, per target.
#[test]
fn the_residual_variance_is_the_weighted_mean_square() {
    let mut c = cfg(2, 2);
    c.decay = Decay::Halflife(f64::INFINITY);
    let mut m = EwRidge::new(c).unwrap();
    let mut sums = [(0.0, 0.0); 2];
    for (i, r) in rows(25, 2, 2, 96).iter().enumerate() {
        let w = 1.0 + (i % 3) as f64;
        let step = m.step(&r.x, &r.y, 1.0, w);
        for (j, (sw, swr)) in sums.iter_mut().enumerate() {
            if let Some(y) = r.y[j].filter(|_| step.pred[j].is_finite()) {
                *sw += w;
                *swr += w * (y - step.pred[j]).powi(2);
            }
        }
    }
    let (wsig, sig2) = m.residual_moments();
    for (j, (sw, swr)) in sums.iter().enumerate() {
        assert!(*sw > 0.0);
        assert_close(wsig[j], *sw, 1e-12, "weight");
        assert_close(sig2[j], swr / sw, 1e-12, "variance");
    }
}

/// Two equal columns with no ridge make a fit ill-conditioned, and that is
/// the reason it gives; a fit that is not gives none.
#[test]
fn an_ill_conditioned_fit_says_so() {
    for equal in [true, false] {
        let mut c = cfg(2, 1);
        c.ridge = vec![0.0];
        let mut m = EwRidge::new(c).unwrap();
        for mut r in rows(12, 2, 1, 97) {
            if equal {
                r.x[1] = r.x[0];
            }
            feed(&mut m, std::slice::from_ref(&r));
        }
        let want = if equal {
            Reason::IllConditioned
        } else {
            Reason::None
        };
        assert_eq!(m.own_reason(), want);
    }
}
