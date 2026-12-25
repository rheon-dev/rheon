//! A saved state is read back only where each of its arrays has the shape its
//! settings give it.

use super::*;
use crate::OnlineModel;

/// Two targets with a covariance each, under Kish's count, after a few rows.
fn counted() -> Kalman {
    let cfg = KalmanCfg {
        min_weight_holds_learning: false,
        noise_units: false,
        n_features: 2,
        n_targets: 2,
        fit_intercept: true,
        decay: Decay::Halflife(50.0),
        half_life: vec![30.0],
        q: None,
        obs_var: Some(1.0),
        p0: 1.0,
        share_p: false,
        min_weight: 1.0,
        revert_half_life: vec![f64::INFINITY],
        standardize: true,
        obs: Default::default(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: false,
        horizons: Vec::new(),
    };
    let mut m = Kalman::new(cfg).unwrap();
    m.set_min_weight_kish(true);
    for t in 0..8 {
        let x = [(f64::from(t) * 0.7).sin(), (f64::from(t) * 1.3).cos()];
        m.step(&x, &[Some(x[0]), Some(x[1])], 1.0, 1.0);
    }
    m
}

/// Kish's sums are one a target and one for the shared weight: three here.
/// A state with that many loads; with a sum short or a sum over it is
/// refused.
#[test]
fn kishs_sums_are_one_a_target_and_one_shared() {
    let m = counted();
    let good = serde_json::to_value(&m).unwrap();
    assert_eq!(good["kish"].as_array().map(Vec::len), Some(3));
    let back: Kalman = serde_json::from_value(good.clone()).unwrap();
    assert!(back.min_weight_kish());
    for n in [1, 2, 4] {
        let mut v = good.clone();
        let sums = v["kish"].as_array_mut().unwrap();
        sums.resize(n, sums[0].clone());
        let err = serde_json::from_value::<Kalman>(v).unwrap_err();
        assert!(err.to_string().contains("wrong shape"), "{n}: {err}");
    }
}
