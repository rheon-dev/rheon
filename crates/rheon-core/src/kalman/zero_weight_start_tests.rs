//! A row of weight 0 opens no start gate: it learns nothing, and the gate is
//! judged after the rows a fit learns (hard rule 9).

use super::*;
use crate::OnlineModel;

/// A filter whose slots revert toward 0, so that a long wait shrinks its
/// covariance to nothing and takes the determined coefficients off the start
/// gate's ratio, which a row's own state judges.
fn reverting() -> Kalman {
    let cfg = KalmanCfg {
        min_weight_holds_learning: false,
        noise_units: false,
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        half_life: vec![f64::INFINITY],
        q: None,
        obs_var: Some(1.0),
        p0: 1.0,
        share_p: false,
        min_weight: 0.0,
        revert_half_life: vec![1.0],
        standardize: true,
        obs: Default::default(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: true,
        horizons: Vec::new(),
    };
    let mut m = Kalman::new(cfg).unwrap();
    m.set_gate_bound(true);
    m.set_inflation_limit(1.5);
    for t in 0..5 {
        let t = f64::from(t);
        let x = [(t * 0.7).sin(), (t * 1.3).cos()];
        m.step(&x, &[Some(x[0] - x[1])], 0.0, 1.0);
    }
    m
}

/// After a wait of a hundred half-lives on a row of weight 0, the gate that
/// was closed is still closed; the same wait on a row the fit learns leaves
/// nothing determined and opens it.
#[test]
fn a_row_of_no_weight_opens_no_start_gate() {
    let m = reverting();
    assert!(m.gate.start.is_closed(0), "closed after five rows");
    let mut quiet = m.clone();
    quiet.step(&[0.2, -0.1], &[Some(0.3)], 100.0, 0.0);
    assert!(quiet.gate.start.is_closed(0), "a row of weight 0");
    let mut learned = m;
    learned.step(&[0.2, -0.1], &[Some(0.3)], 100.0, 1.0);
    assert!(!learned.gate.start.is_closed(0), "a row with weight");
}
