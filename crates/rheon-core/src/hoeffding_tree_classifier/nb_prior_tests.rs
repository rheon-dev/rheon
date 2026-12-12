use super::nb_prior::{
    DEFAULT_NB_PRIOR_ODDS, NbPrior, TwoPartPool, log_beta_unit_slab, posterior_weights,
};
use super::*;
use crate::model::{OnlineModel, State};

fn base_two_part_cfg(k: usize, nc: usize, odds: Option<f64>) -> HoeffdingTreeClassifierCfg {
    HoeffdingTreeClassifierCfg {
        n_features: k,
        n_classes: nc,
        grace_period: 1e12,
        leaf_prediction: LeafPrediction::NaiveBayes,
        nb_prior: NbPrior::TwoPart,
        nb_prior_odds: odds,
        ..HoeffdingTreeClassifierCfg::default()
    }
}

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64) / ((1u64 << 53) as f64)
}

#[test]
fn log_beta_and_posterior_weights_closed_form_and_extremes() {
    assert_eq!(log_beta_unit_slab(0.0, 0.0), 0.0);
    assert!((log_beta_unit_slab(0.0, 50.0) - (-libm::log(51.0))).abs() < 1e-15);
    assert!((log_beta_unit_slab(50.0, 0.0) - (-libm::log(51.0))).abs() < 1e-15);
    assert!((log_beta_unit_slab(1.0, 1.0) - (-libm::log(6.0))).abs() < 1e-14);
    // B(3, 4) = 2! 3! / 6! = 12 / 720 = 1 / 60
    assert!((log_beta_unit_slab(2.0, 3.0) - (-libm::log(60.0))).abs() < 1e-14);
    // Large asymmetric counts where naive 3 * lgamma loses 6-8 digits:
    // B(1, 1e8 + 1) = 1 / (1e8 + 1)
    let want_0_1e8 = -libm::log1p(1e8);
    assert!((log_beta_unit_slab(0.0, 1e8) - want_0_1e8).abs() < 1e-14);
    // B(2, 1e6 + 1) = 1 / ((1e6 + 1) * (1e6 + 2))
    let want_1_1e6 = -libm::log(1e6 + 1.0) - libm::log(1e6 + 2.0);
    assert!((log_beta_unit_slab(1.0, 1e6) - want_1_1e6).abs() < 1e-13);

    // Overflow-safe sigmoid weights at extremes.
    assert_eq!(posterior_weights(0.0), (0.5, 0.5));
    let (w0_hi, w1_hi) = posterior_weights(1e6);
    assert_eq!((w0_hi, w1_hi), (1.0, 0.0));
    let (w0_lo, w1_lo) = posterior_weights(-1e6);
    assert_eq!((w0_lo, w1_lo), (0.0, 1.0));
    assert_eq!(posterior_weights(f64::INFINITY), (1.0, 0.0));
    assert_eq!(posterior_weights(f64::NEG_INFINITY), (0.0, 1.0));
    assert_eq!(posterior_weights(f64::NAN), (0.0, 1.0));
}

#[test]
fn two_part_pool_extremes_and_odds_monotonicity() {
    // Pool: W = 1000, N+ = 10, d_leaf = 1 => qhat = 11 / 1002.
    // Rare class: n = 20, n+ = 0, d = 1 => Laplace p1 = 1 / 22.
    let qhat = 11.0 / 1002.0;
    let p1 = 1.0 / 22.0;
    let mut prev_p = p1;
    for odds in [1e-12, 0.01, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0, 1e12] {
        let pool = TwoPartPool::new(1000.0, 10.0, 1.0, odds);
        let (p, om_p) = pool.predictive(20.0, 0.0, 1.0);
        assert!((p + om_p - 1.0).abs() < 1e-15);
        assert!(p >= qhat - 1e-15 && p <= p1 + 1e-15);
        assert!(
            p <= prev_p + 1e-15,
            "larger odds should pull closer to qhat"
        );
        prev_p = p;
    }
    // Extreme tiny odds -> Laplace; extreme huge odds -> qhat.
    let (p_lo, _) = TwoPartPool::new(1000.0, 10.0, 1.0, 1e-30).predictive(20.0, 0.0, 1.0);
    assert!((p_lo - p1).abs() < 1e-12);
    let (p_hi, _) = TwoPartPool::new(1000.0, 10.0, 1.0, 1e30).predictive(20.0, 0.0, 1.0);
    assert!((p_hi - qhat).abs() < 1e-12);

    // Unseen class (n = 0): k+ = k0 = 0 => BF = 1 => w0 = odds / (1 + odds).
    let pool = TwoPartPool::new(100.0, 10.0, 1.0, 3.0);
    let (p_unseen, om_unseen) = pool.predictive(0.0, 0.0, 1.0);
    let want = 0.75 * (11.0 / 102.0) + 0.25 * 0.5;
    assert!((p_unseen - want).abs() < 1e-15);
    assert!((p_unseen + om_unseen - 1.0).abs() < 1e-15);
}

#[test]
fn weighted_single_leaf_matches_longhand_two_part_formula() {
    // 3 classes, 2 mixed features: f0 is 0/1 indicator (vbar = 0), f1 is
    // zero-inflated continuous (vbar > 0). Unequal weights throughout.
    let odds = 1.5;
    let mut m = HoeffdingTreeClassifier::new(base_two_part_cfg(2, 3, Some(odds))).unwrap();
    let mut seed = 0x697u64;
    let mut rows: Vec<([f64; 2], usize, f64)> = Vec::new();
    for i in 0..180 {
        let u = lcg(&mut seed);
        let c = if i < 3 {
            i
        } else if u < 0.7 {
            0
        } else if u < 0.92 {
            1
        } else {
            2
        };
        let p0 = [0.08, 0.45, 0.02][c];
        let p1 = [0.25, 0.60, 0.15][c];
        let x0 = if lcg(&mut seed) < p0 { 1.0 } else { 0.0 };
        let x1 = if lcg(&mut seed) < p1 {
            [1.0, 3.0, -2.0][c] + (lcg(&mut seed) - 0.5) * 2.0
        } else {
            0.0
        };
        let w = 0.25 + 3.5 * lcg(&mut seed);
        rows.push(([x0, x1], c, w));
        let mut step = Step::default();
        m.step_row_into(&[x0, x1], &[Some(c as f64)], 1.0, w, &mut step);
    }

    // Check predictions on 4 test queries covering (0,0), (1,0), (0,nz), (1,nz).
    for q in [[0.0, 0.0], [1.0, 0.0], [0.0, 2.2], [1.0, -1.5]] {
        let got = m.predict(&q, 1.0);
        // Compute independent longhand reference from raw rows.
        let mut w_c = [0.0f64; 3];
        let mut w2_c = [0.0f64; 3];
        for &(_, c, w) in &rows {
            w_c[c] += w;
            w2_c[c] += w * w;
        }
        let w_tot: f64 = w_c.iter().sum();
        let w2_tot: f64 = w2_c.iter().sum();
        let d_leaf = w2_tot / w_tot;

        let mut log_scores = [0.0f64; 3];
        for c in 0..3 {
            log_scores[c] = libm::log(w_c[c] / w_tot);
        }
        for f in 0..2 {
            let mut n_nz = [0.0f64; 3];
            let mut sum_nz = [0.0f64; 3];
            let mut mean_nz = [0.0f64; 3];
            let mut s_nz = [0.0f64; 3];
            for &(x, c, w) in &rows {
                if x[f] != 0.0 {
                    n_nz[c] += w;
                    sum_nz[c] += w * x[f];
                }
            }
            for c in 0..3 {
                if n_nz[c] > 0.0 {
                    mean_nz[c] = sum_nz[c] / n_nz[c];
                }
            }
            for &(x, c, w) in &rows {
                if x[f] != 0.0 {
                    let dx = x[f] - mean_nz[c];
                    s_nz[c] += w * dx * dx;
                }
            }
            let pn: f64 = n_nz.iter().sum();
            let pm = if pn > 0.0 {
                sum_nz.iter().sum::<f64>() / pn
            } else {
                0.0
            };
            let mut ps = 0.0;
            for &(x, _, w) in &rows {
                if x[f] != 0.0 {
                    let dx = x[f] - pm;
                    ps += w * dx * dx;
                }
            }
            let vbar = if pn - d_leaf > 0.0 && ps > 0.0 {
                ps / (pn - d_leaf)
            } else {
                0.0
            };
            let qhat = (pn + d_leaf) / (w_tot + 2.0 * d_leaf);
            let om_qhat = ((w_tot - pn) + d_leaf) / (w_tot + 2.0 * d_leaf);
            for c in 0..3 {
                let d = w2_c[c] / w_c[c];
                let kp = n_nz[c] / d;
                let kz = (w_c[c] - n_nz[c]) / d;
                let ln_m0 = kp * libm::log(qhat) + kz * libm::log(om_qhat);
                let ln_m1 = crate::special::ln_beta(kp + 1.0, kz + 1.0);
                let eta = libm::log(odds) + ln_m0 - ln_m1;
                let w0 = 1.0 / (1.0 + libm::exp(-eta));
                let w1 = 1.0 - w0;
                let p1 = (n_nz[c] + d) / (w_c[c] + 2.0 * d);
                let q1 = (w_c[c] - n_nz[c] + d) / (w_c[c] + 2.0 * d);
                let p = w0 * qhat + w1 * p1;
                let om_p = w0 * om_qhat + w1 * q1;
                if q[f] == 0.0 {
                    log_scores[c] += libm::log(om_p);
                } else if vbar <= 0.0 {
                    log_scores[c] += libm::log(p);
                } else {
                    let mu = if n_nz[c] > 0.0 { mean_nz[c] } else { pm };
                    let var = (s_nz[c] + HURDLE_NU0 * d * vbar) / (n_nz[c] - d + HURDLE_NU0 * d);
                    log_scores[c] += libm::log(p) + log_pdf_at(q[f], mu, var);
                }
            }
        }
        let mx = log_scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = log_scores.iter().map(|&v| libm::exp(v - mx)).collect();
        let norm: f64 = exps.iter().sum();
        for (c, e) in exps.iter().enumerate() {
            let want = e / norm;
            assert!(
                (got.pred[1 + c] - want).abs() < 1e-12,
                "query {q:?} class {c}: got {}, want {want}",
                got.pred[1 + c]
            );
        }
    }
}

#[test]
fn dense_nonzero_stream_is_bit_identical_to_laplace_and_plain_gaussian() {
    let mut lap = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 3,
        n_classes: 2,
        grace_period: 30.0,
        delta: 1e-2,
        leaf_prediction: LeafPrediction::NaiveBayesAdaptive,
        nb_prior: NbPrior::Laplace,
        ..HoeffdingTreeClassifierCfg::default()
    })
    .unwrap();
    let mut tp = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 3,
        n_classes: 2,
        grace_period: 30.0,
        delta: 1e-2,
        leaf_prediction: LeafPrediction::NaiveBayesAdaptive,
        nb_prior: NbPrior::TwoPart,
        nb_prior_odds: Some(2.5),
        ..HoeffdingTreeClassifierCfg::default()
    })
    .unwrap();
    let mut seed = 0xD35E_u64;
    let (mut s1, mut s2) = (Step::default(), Step::default());
    for _ in 0..300 {
        let c = usize::from(lcg(&mut seed) < 0.35);
        // Strictly nonzero features bounded away from 0.
        let mut x = [0.0; 3];
        for (j, xj) in x.iter_mut().enumerate() {
            let v = (lcg(&mut seed) - 0.5) * 4.0 + if c == 1 { 0.8 * (j as f64) } else { -0.5 };
            *xj = if v >= 0.0 { v + 0.1 } else { v - 0.1 };
        }
        let w = 0.5 + lcg(&mut seed);
        lap.step_row_into(&x, &[Some(c as f64)], 1.0, w, &mut s1);
        tp.step_row_into(&x, &[Some(c as f64)], 1.0, w, &mut s2);
        assert_eq!(s1.pred.len(), s2.pred.len());
        for (a, b) in s1.pred.iter().zip(&s2.pred) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
    assert_eq!(lap.state_bytes(), tp.state_bytes());
}

#[test]
fn all_zero_noise_columns_leave_predictions_bit_identical() {
    let run = |k0: usize| -> Vec<[u64; 3]> {
        let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            n_features: 2 + k0,
            n_classes: 2,
            grace_period: 1e12,
            leaf_prediction: LeafPrediction::NaiveBayes,
            nb_prior: NbPrior::TwoPart,
            max_state_bytes: Some(8 * 1024 * 1024),
            ..HoeffdingTreeClassifierCfg::default()
        })
        .unwrap();
        let mut seed = 0xA110_u64;
        let mut x = vec![0.0; 2 + k0];
        let mut out = Vec::new();
        let mut step = Step::default();
        for _ in 0..200 {
            let c = usize::from(lcg(&mut seed) < 0.08);
            x[0] = if lcg(&mut seed) < if c == 1 { 0.5 } else { 0.05 } {
                1.0
            } else {
                0.0
            };
            x[1] = if lcg(&mut seed) < if c == 1 { 0.4 } else { 0.1 } {
                2.0 + lcg(&mut seed)
            } else {
                0.0
            };
            m.step_row_into(&x, &[Some(c as f64)], 1.0, 1.0, &mut step);
            out.push([
                step.pred[0].to_bits(),
                step.pred[1].to_bits(),
                step.pred[2].to_bits(),
            ]);
        }
        out
    };
    let base = run(0);
    for k0 in [10, 50, 150, 300] {
        assert_eq!(base, run(k0), "k0 = {k0} moved predictions");
    }
}

#[test]
fn weight_scale_invariance_zero_weight_and_save_load() {
    let run = |scale: f64, with_zero_rows: bool, roundtrip_at: Option<usize>| -> Vec<Vec<f64>> {
        let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            n_features: 3,
            n_classes: 2,
            grace_period: 40.0,
            delta: 1e-2,
            leaf_prediction: LeafPrediction::NaiveBayesAdaptive,
            nb_prior: NbPrior::TwoPart,
            nb_prior_odds: Some(1.25),
            ..HoeffdingTreeClassifierCfg::default()
        })
        .unwrap();
        let mut seed = 0x5CA1E_u64;
        let mut preds = Vec::new();
        let mut step = Step::default();
        for i in 0..240 {
            if roundtrip_at == Some(i) {
                let st: State = m.state();
                let bytes = rmp_serde::to_vec_named(&st).unwrap();
                let back: State = rmp_serde::from_slice(&bytes).unwrap();
                m = HoeffdingTreeClassifier::restore(&back).unwrap();
            }
            let c = usize::from(lcg(&mut seed) < 0.12);
            let x = [
                if lcg(&mut seed) < if c == 1 { 0.5 } else { 0.05 } {
                    1.0
                } else {
                    0.0
                },
                if lcg(&mut seed) < if c == 1 { 0.4 } else { 0.08 } {
                    1.5 + lcg(&mut seed)
                } else {
                    0.0
                },
                (lcg(&mut seed) - 0.5) * 2.0 + if c == 1 { 1.0 } else { 0.0 },
            ];
            let w = (0.3 + 1.7 * lcg(&mut seed)) * scale;
            if with_zero_rows && i % 11 == 3 {
                m.step_row_into(&[100.0, -50.0, 999.0], &[Some(0.0)], 1.0, 0.0, &mut step);
            }
            m.step_row_into(&x, &[Some(c as f64)], 1.0, w, &mut step);
            preds.push(step.pred.clone());
        }
        preds
    };
    let unit = run(1.0, false, None);
    let scaled10 = run(10.0, false, None);
    let with_zeros = run(1.0, true, None);
    let saved = run(1.0, false, Some(123));

    for i in 0..unit.len() {
        for j in 0..unit[i].len() {
            assert_eq!(
                unit[i][j].to_bits(),
                with_zeros[i][j].to_bits(),
                "zero row {i},{j}"
            );
            assert_eq!(
                unit[i][j].to_bits(),
                saved[i][j].to_bits(),
                "save/load {i},{j}"
            );
            if unit[i][j].is_nan() {
                assert!(scaled10[i][j].is_nan());
            } else {
                assert!(
                    (unit[i][j] - scaled10[i][j]).abs() < 1e-11,
                    "scale10 row {i},{j}: {} vs {}",
                    unit[i][j],
                    scaled10[i][j]
                );
            }
        }
    }
}

#[test]
fn config_validation_and_default_serialization_omission() {
    assert_eq!(DEFAULT_NB_PRIOR_ODDS, 1.0);
    assert_eq!(NbPrior::Laplace.name(), "laplace");
    assert_eq!(NbPrior::TwoPart.name(), "two_part");
    assert_eq!(NbPrior::parse("laplace"), Ok(NbPrior::Laplace));
    assert_eq!(NbPrior::parse("two_part"), Ok(NbPrior::TwoPart));
    assert!(NbPrior::parse("pooled").is_err());

    // Default config omits nb_prior and nb_prior_odds in serialized JSON.
    let def_json = serde_json::to_value(HoeffdingTreeClassifierCfg::default()).unwrap();
    assert!(def_json.get("nb_prior").is_none(), "{def_json}");
    assert!(def_json.get("nb_prior_odds").is_none(), "{def_json}");

    // Refusals.
    assert!(
        HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            nb_prior: NbPrior::Laplace,
            nb_prior_odds: Some(1.0),
            ..HoeffdingTreeClassifierCfg::default()
        })
        .is_err()
    );
    assert!(
        HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            nb_prior: NbPrior::TwoPart,
            merit_preprune: false,
            ..HoeffdingTreeClassifierCfg::default()
        })
        .is_err()
    );
    assert!(
        HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            nb_prior: NbPrior::TwoPart,
            leaf_prediction: LeafPrediction::MajorityClass,
            ..HoeffdingTreeClassifierCfg::default()
        })
        .is_err()
    );
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
                nb_prior: NbPrior::TwoPart,
                nb_prior_odds: Some(bad),
                ..HoeffdingTreeClassifierCfg::default()
            })
            .is_err(),
            "odds {bad} should be refused"
        );
    }
}
