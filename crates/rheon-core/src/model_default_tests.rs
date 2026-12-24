//! What [`OnlineModel`]'s own methods answer for a model that keeps them: no
//! warning, no cap, no bytes to report, and reads that forward to the model's
//! own.

use super::*;
use crate::{CutKey, Decay, OnlineModel, Rls, RlsCfg, Robust, RobustCfg, RobustLoss, Stamp};

fn rls() -> Rls {
    let mut m = Rls::new(RlsCfg {
        n_features: 1,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        delta: 1.0,
        coef_prior: None,
        min_weight: 0.0,
        constraints: None,
    })
    .unwrap();
    for i in 0..8 {
        let x = f64::from(i);
        m.step(&[x], &[Some(2.0 * x + 1.0)], 1.0, 1.0);
    }
    m
}

/// A model whose state its settings fix warns of nothing, is over no cap,
/// reports no grown bytes and smooths nothing over the clock.
#[test]
fn a_model_of_fixed_size_reports_no_growth() {
    let mut m = rls();
    assert_eq!(m.take_state_warning(), None);
    assert_eq!(m.state_over_cap(), None);
    assert_eq!(m.grown_bytes(), None);
    assert!(!m.take_span_smoothed(&mut Vec::new()));
    assert!(!m.read_key_holds(Stamp::from(1.0), &CutKey::UNMOVED));
}

/// A step read into a buffer overwrites it with the step read.
#[test]
fn a_prediction_into_a_buffer_overwrites_it() {
    let m = rls();
    let want = m.predict_with(&[3.0], &[None], 1.0);
    let mut out = Step::default();
    m.predict_with_into(&[3.0], &[None], 1.0, &mut out);
    assert_eq!((out.pred, out.n_eff), (want.pred, want.n_eff));
    assert!(out.n_eff > 0.0);
}

/// The shares of support come as one list, slot after slot, and a model with
/// none says so and leaves the list empty.
#[test]
fn support_shares_come_as_one_list_where_there_are_any() {
    let mut out = vec![9.0];
    assert!(!rls().support_coef_into(&mut out));
    assert!(out.is_empty());

    let mut m = Robust::new(RobustCfg {
        n_features: 1,
        n_targets: 2,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        loss: RobustLoss::Huber { delta: 1.345 },
        ridge: 1e-8,
        standardize: false,
        min_weight: 2.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        quantile_eps: 1e-3,
        huber_scale: crate::HuberScale::Rms,
        huber_scale_decay: None,
        feature_sets: Vec::new(),
        ridge_scale: false,
        emit_scale: false,
        refit_rows: 0,
        min_weight_holds_learning: false,
        mad_anchor: false,
        refit_clock: None,
        max_state_bytes: None,
        norm: crate::HuberNorm::Huber,
    })
    .unwrap();
    for i in 0..8 {
        let x = f64::from(i);
        m.step(&[x], &[Some(x), Some(-x)], 1.0, 1.0);
    }
    let want: Vec<f64> = m
        .support_coef()
        .expect("a fit")
        .into_iter()
        .flatten()
        .collect();
    assert!(want.len() >= 4);
    assert!(m.support_coef_into(&mut out));
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&out), bits(&want));
}

/// A model with no floor of its own answers a prediction at a floor with its
/// prediction.
#[test]
fn a_model_with_no_floor_predicts_as_it_does() {
    let mut m = crate::Bocpd::new(crate::BocpdCfg {
        n_features: 1,
        hazard: 100.0,
        hazard_from_row: false,
        emission: crate::BocpdEmission::Diag,
        prior_mean: Some(vec![0.0]),
        prior_kappa: 1.0,
        prior_nu: None,
        prior_scale: Some(vec![1.0]),
        robust_beta: 0.0,
        prune_below: 0.0,
        max_run: 100,
        min_weight: 0.0,
        warm_rows: None,
        hazard_on_clock: false,
        warm_clock: None,
        extras: None,
    })
    .unwrap();
    m.step(&[0.5], &[], 1.0, 1.0);
    let want = m.predict_with(&[0.25], &[], 1.0);
    let got = m.predict_with_floor(&[0.25], &[], 1.0, 0.0);
    assert!(!want.pred.is_empty());
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!((bits(&got.pred), got.n_eff), (bits(&want.pred), want.n_eff));
}

/// A message names one feature alone, and more than one by their count.
#[test]
fn a_count_of_features_reads_as_words() {
    assert_eq!(per_feature(1), "feature");
    assert_eq!(per_feature(3), "of the 3 features");
}
