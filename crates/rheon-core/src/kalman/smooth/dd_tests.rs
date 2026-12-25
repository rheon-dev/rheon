//! When a row's clock step has the smoother check its gain for an indefinite
//! step: the discount scaled the covariance unevenly, or the slots revert at
//! half-lives of their own.

use super::*;
use crate::kalman::{Decay, KalmanCfg, KalmanObs};
use crate::model::OnlineModel;

/// The gains checked over the rows past the ones that size the slots, for two
/// features and an intercept under one `coef_half_life`.
fn repairs_under(revert_half_life: Vec<f64>) -> usize {
    let cfg = KalmanCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(200.0),
        half_life: vec![40.0],
        q: None,
        obs_var: Some(1.0),
        p0: 1e8,
        share_p: false,
        min_weight: 0.0,
        revert_half_life,
        standardize: false,
        min_weight_holds_learning: false,
        noise_units: true,
        horizons: Vec::new(),
        obs: KalmanObs::default(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: true,
    };
    let mut m = Kalman::new(cfg).unwrap().with_smoother(2, true).unwrap();
    let mut before = 0;
    for i in 0..30 {
        if i == 10 {
            before = REPAIRS.with(std::cell::Cell::get);
        }
        let t = f64::from(i);
        let x = [(0.7 * t).sin(), (1.3 * t).cos()];
        m.step(&x, &[Some(x[0] - x[1])], 1.0, 1.0);
    }
    REPAIRS.with(std::cell::Cell::get) - before
}

/// One discount for every slot needs no check, with no reversion and with one
/// half-life of reversion for all of them.
#[test]
fn an_even_step_is_not_checked_for_a_repair() {
    assert_eq!(repairs_under(vec![f64::INFINITY]), 0);
    assert_eq!(repairs_under(vec![50.0]), 0);
}

/// Slots that revert at half-lives of their own are checked, whatever the
/// discount did: one gain a row, over the twenty counted.
#[test]
fn a_reversion_per_slot_is_checked_for_a_repair() {
    assert_eq!(repairs_under(vec![f64::INFINITY, 50.0, 90.0]), 20);
}
