//! Predictions, their spread and their inflation, slot by slot: each
//! target's and feature set's own, the floors and the targets with no row.

use super::sweep_af_support_tests::*;
use super::*;
use crate::{Extra, InflationForm, OnlineModel, Step};

/// Three targets over two feature sets of three columns, targets 1 and 2
/// absent from every row where `seen` is false.
fn sets_cfg() -> EwRidgeCfg {
    let mut c = cfg(3, 3);
    c.decay = Decay::Halflife(f64::INFINITY);
    c.feature_sets = vec![("a".into(), vec![0, 1]), ("b".into(), vec![1, 2])];
    c
}

fn data(seen: [bool; 3]) -> Vec<Row> {
    let mut data = rows(30, 3, 3, 31);
    for (i, r) in data.iter_mut().enumerate() {
        for (t, y) in r.y.iter_mut().enumerate() {
            // Targets on unlike rows, so each has a size of its own.
            *y = (seen[t] && i % (t + 1) == 0).then(|| r.x[t] + 0.3 * r.w);
        }
    }
    data
}

fn dot(beta: &[f64], x: &[f64]) -> f64 {
    beta[0] + beta[1..].iter().zip(x).map(|(b, v)| b * v).sum::<f64>()
}

const PROBE: [f64; 3] = [0.4, -0.7, 1.3];

/// A `Step` whose lists are longer than the slots, as one reused from a
/// wider model is.
fn stale(len: usize) -> Step {
    Step {
        pred: vec![7.0; len],
        ..Step::default()
    }
}

/// Each slot's prediction is its own coefficients at the row, NaN for a
/// target with no row, whatever the `Step` held before.
#[test]
#[allow(clippy::needless_range_loop)]
fn each_slot_predicts_its_own_fit() {
    let mut m = EwRidge::new(sets_cfg()).unwrap();
    feed(&mut m, &data([true, false, true]));
    let beta = m.coefficients().unwrap().to_vec();
    for len in [0, 5, 6, 9] {
        let mut out = stale(len);
        m.predict_at_floor_into(&PROBE, 1.0, 0.0, None, &mut out);
        assert_eq!(out.pred.len(), 6);
        for slot in 0..6 {
            if slot / 2 == 1 {
                assert!(out.pred[slot].is_nan(), "slot {slot}");
            } else {
                assert_close(out.pred[slot], dot(&beta[slot], &PROBE), 1e-13, "pred");
            }
        }
    }
    for len in [5, 6] {
        let mut out = stale(len);
        m.predict_at_floor_into(&PROBE, 1.0, 1e9, None, &mut out);
        assert_eq!(out.pred.len(), 6);
        assert!(out.pred.iter().all(|p| p.is_nan()), "below the floor");
    }
}

/// Three targets over two ridges, under a prior of weight 4.
fn prior_cfg() -> EwRidgeCfg {
    let mut c = sets_cfg();
    c.feature_sets = Vec::new();
    c.ridge = vec![0.1, 1.0];
    c.prior_weight = Some(4.0);
    c
}

/// Under a prior a target with no row predicts from its parent's vector, a
/// seen one from its fit, each in its own slots; below the floor, neither.
#[test]
#[allow(clippy::needless_range_loop)]
fn a_cold_target_predicts_from_its_parent() {
    let mut m = EwRidge::new(prior_cfg()).unwrap();
    m.set_min_weight_output_only(true);
    let prior: Vec<f64> = (0..12).map(|i| 0.1 * f64::from(i) - 0.4).collect();
    // Target 1's vector is the second of four entries each.
    m.set_dynamic_prior_flat(Some(&prior));
    feed(&mut m, &data([true, false, true]));
    let beta = m.coefficients().unwrap().to_vec();
    let mut out = Step::default();
    m.predict_at_floor_into(&PROBE, 1.0, 0.0, None, &mut out);
    for slot in 0..6 {
        let want = if slot / 2 == 1 {
            dot(&prior[4..8], &PROBE)
        } else {
            dot(&beta[slot], &PROBE)
        };
        assert_close(out.pred[slot], want, 1e-13, &format!("slot {slot}"));
    }
    m.predict_at_floor_into(&PROBE, 1.0, 1e9, None, &mut out);
    assert!(out.pred.iter().all(|p| p.is_nan()), "below the floor");
}

/// With no row of its own and no vector to read, a target's row has no
/// finite inflation; with its parent's, `sqrt(1 + z'z/tau)` in every one of
/// its slots, the level alone once standardized.
#[test]
#[allow(clippy::needless_range_loop)]
fn a_cold_targets_inflation_is_its_priors() {
    for (standardize, dynamic) in [(false, false), (false, true), (true, true)] {
        let mut c = prior_cfg();
        c.standardize = standardize;
        let mut m = EwRidge::new(c).unwrap();
        m.set_inflation_form(InflationForm::Bound);
        m.set_keep_factor(true);
        if dynamic {
            m.set_dynamic_prior_flat(Some(&[0.25; 12]));
        }
        feed(&mut m, &data([true, false, false]));
        let mut out = vec![0.0; 6];
        assert!(m.row_error_inflation_with_prior_into(&PROBE, 1.0, None, &mut out));
        let row = if standardize {
            1.0
        } else {
            1.0 + PROBE.iter().map(|v| v * v).sum::<f64>()
        };
        for (slot, &got) in out.iter().enumerate().skip(2) {
            if dynamic {
                assert_close(got, (1.0 + row / 4.0).sqrt(), 1e-13, "cold");
            } else {
                assert_eq!(got, f64::INFINITY, "slot {slot}");
            }
        }
        // The seen target's inflation is its fit's, not its parent's.
        let cold = (1.0 + row / 4.0).sqrt();
        assert!(
            out[0].is_finite() && (out[0] - cold).abs() > 0.01,
            "{}",
            out[0]
        );
    }
}

fn evidence_sets_cfg(intercept: bool) -> EwRidgeCfg {
    let mut c = sets_cfg();
    c.ridge = vec![0.0];
    c.fit_intercept = intercept;
    c.evidence = Some(EvidenceCfg::ml2());
    c
}

/// Kish's size of target `t` over `data`, the first row's `d = 0` aside.
fn kish(data: &[Row], t: usize) -> f64 {
    let w: Vec<f64> = data
        .iter()
        .filter(|r| r.y[t].is_some())
        .map(|r| r.w)
        .collect();
    let (s, q) = (w.iter().sum::<f64>(), w.iter().map(|w| w * w).sum::<f64>());
    s * s / q
}

/// Under `evidence` each slot's predictive deviation and inflation are its
/// own posterior's: `sqrt(1 + 1/n + alpha u'Σu)`, `n` its target's size, the
/// level's `1/n` only beside an intercept.
#[test]
fn each_evidence_slot_reports_its_own_spread() {
    for intercept in [true, false] {
        let rows = data([true, false, true]);
        let mut m = EwRidge::new(evidence_sets_cfg(intercept)).unwrap();
        feed(&mut m, &rows);
        let x = PROBE;
        let z = |zi: usize| {
            if !intercept {
                x[zi]
            } else if zi == 0 {
                1.0
            } else {
                x[zi - 1]
            }
        };
        let slots = m.evidence.as_ref().unwrap().slots.clone();
        let mut out = Step::default();
        m.predict_at_floor_into(&x, 1.0, 0.0, None, &mut out);
        let Some(Extra::EwRidge { pred_std }) = &out.extra else {
            panic!("{:?}", out.extra);
        };
        let mut inflation = vec![0.0; 6];
        assert!(m.row_error_inflation_with_prior_into(&x, 1.0, None, &mut inflation));
        for slot in 0..6 {
            if slot / 2 == 1 {
                assert!(pred_std[slot].is_nan(), "slot {slot}");
                assert_eq!(inflation[slot], f64::INFINITY, "slot {slot}");
                continue;
            }
            let es = slots[slot].as_ref().unwrap();
            assert_close(pred_std[slot], es.pred_std(z), 1e-13, "pred_std");
            let n = kish(&rows, slot / 2);
            let level = if intercept { 1.0 / n } else { 0.0 };
            let h = es.alpha * es.quad_form(z) + level;
            assert_close(
                inflation[slot],
                (1.0 + h).sqrt(),
                1e-12,
                &format!("intercept {intercept} slot {slot}"),
            );
        }
        m.predict_at_floor_into(&x, 1.0, 1e9, None, &mut out);
        let Some(Extra::EwRidge { pred_std }) = &out.extra else {
            panic!("{:?}", out.extra);
        };
        assert!(pred_std.iter().all(|s| s.is_nan()), "below the floor");
    }
}

/// A residual mean whose running product overflows, though the mean does
/// not, is folded as the sum of the two shares.
#[test]
fn a_residual_mean_past_the_product_is_still_the_weighted_mean() {
    let mut c = cfg(1, 1);
    c.decay = Decay::Halflife(f64::INFINITY);
    let mut m = EwRidge::new(c).unwrap();
    for (i, x) in [0.0, 1.0, 2.0, 0.5].into_iter().enumerate() {
        m.step(&[x], &[Some(x)], f64::from(u8::from(i > 0)), 1.0);
    }
    // `1e100 * 4e210` is past the largest double.
    m.set_residual_moments(vec![1e100], vec![4e210]);
    m.step(&[1.0], &[Some(9e99)], 1.0, 5e99);
    let (wsig, sig2) = m.residual_moments();
    assert_close(wsig[0], 1.5e100, 1e-15, "weight");
    assert_close(sig2[0], 4e210 / 1.5 + 8.1e199 / 3.0, 1e-13, "mean");
}
