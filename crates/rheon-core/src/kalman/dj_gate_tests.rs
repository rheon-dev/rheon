//! The gate's two readings of a covariance: the share of a row's weight an
//! ageing keeps, and the count of coefficients the gate waits on (mutation
//! testing of `kalman/gate.rs`).

use super::gate::retention;
use super::*;
use crate::OnlineModel;

/// `tr(P)` before over after, at most 1, where both are numbers above 0; 1
/// where either is not, so that nothing but a shrinking `P` takes weight.
#[test]
fn retention_is_the_traces_ratio_where_both_are_above_zero() {
    assert_eq!(retention(2.0, 4.0), 0.5);
    assert_eq!(retention(4.0, 2.0), 1.0, "a P that shrinks keeps every row");
    for (before, after) in [
        (0.0, 2.0),
        (2.0, 0.0),
        (0.0, 0.0),
        (2.0, -4.0),
        (-1.0, 2.0),
        (-1.0, -2.0),
        (f64::INFINITY, 2.0),
        (f64::NAN, 2.0),
    ] {
        assert_eq!(retention(before, after), 1.0, "{before} {after}");
    }
}

fn filter(obs_var: f64) -> Kalman {
    let mut m = Kalman::new(KalmanCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(200.0),
        half_life: vec![200.0],
        q: None,
        obs_var: Some(obs_var),
        p0: 1e-2,
        share_p: false,
        min_weight: 0.0,
        revert_half_life: vec![f64::INFINITY],
        standardize: true,
        min_weight_holds_learning: false,
        noise_units: true,
        horizons: vec![],
        obs: Default::default(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: true,
    })
    .unwrap();
    m.set_gate_bound(true);
    for i in 0..12 {
        let t = f64::from(i);
        let x = [(1.3 * t).sin(), 2.0 + (0.7 * t).cos()];
        let d = if i == 0 { 0.0 } else { 1.0 };
        m.step(&x, &[Some(x[0] - x[1])], d, 1.0);
    }
    m
}

/// A slot's share is its variance in units of the noise, so a given noise
/// sizes the prior and divides out again: the count does not move with it.
#[test]
fn the_gate_counts_the_same_at_any_given_noise() {
    // The weight of the rows since the start, set by hand: the gate zeroes
    // it once these rows open it.
    let count = |r: f64| {
        let mut m = filter(r);
        m.gate.weight[0] = 12.0;
        m.gate_count(0)
    };
    let at_one = count(1.0);
    // The slopes are part determined: between the intercept alone and all.
    assert!(at_one > 1.0 && at_one < 3.0, "{at_one}");
    for r in [0.25, 16.0] {
        let got = count(r);
        assert!((got - at_one).abs() < 1e-9, "r {r}: {got} vs {at_one}");
    }
}

/// A slot whose share is not a number above 0 counts whole: with no weight
/// counted since the start, every coefficient does.
#[test]
fn a_share_of_nothing_counts_the_slot_whole() {
    let mut m = filter(1.0);
    for i in 1..3 {
        assert!(m.current_scale(i).1, "slot {i} has a scale");
    }
    m.gate.weight[0] = 0.0;
    assert_eq!(m.gate_count(0), 3.0);
}
