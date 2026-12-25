//! A loaded smoother is refused unless every one of its arrays has the shape
//! the filter's `k`, targets and covariances give it.

use super::*;
use crate::OnlineModel;
use crate::kalman::{Decay, KalmanCfg};

/// A two-target, two-covariance filter with a lag-3 smoother after enough
/// rows to hold complete slots and a pending pair.
fn smoothed() -> Kalman {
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
        min_weight: 0.0,
        revert_half_life: vec![f64::INFINITY],
        standardize: true,
        obs: Default::default(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: false,
        horizons: Vec::new(),
    };
    let mut m = Kalman::new(cfg).unwrap().with_smoother(3, true).unwrap();
    for t in 0..12 {
        let x = [(t as f64 * 0.7).sin(), (t as f64 * 1.3).cos()];
        m.step(
            &x,
            &[Some(x[0]), Some(x[1])],
            if t == 0 { 0.0 } else { 1.0 },
            1.0,
        );
    }
    m
}

/// The same filter with a smoother over a span of the clock.
fn smoothed_over_a_span() -> Kalman {
    let cfg = smoothed().cfg().clone();
    let mut m = Kalman::new(cfg)
        .unwrap()
        .with_span_smoother(3.0, true)
        .unwrap();
    for t in 0..12 {
        let x = [(t as f64 * 0.7).sin(), (t as f64 * 1.3).cos()];
        m.stamp_next(crate::Stamp::from(t as f64));
        m.step(
            &x,
            &[Some(x[0]), Some(x[1])],
            if t == 0 { 0.0 } else { 1.0 },
            1.0,
        );
    }
    m
}

fn valid(s: &Smoother) -> bool {
    s.is_valid(3, 2, 2, true)
}

/// Each array, one short or one long on its own, is enough to refuse it.
#[test]
fn every_array_of_a_loaded_smoother_is_checked() {
    let m = smoothed();
    let s = m.smoother.as_deref().expect("smoothing");
    assert!(valid(s));
    assert!(!s.rings[0].slots.is_empty() && s.rings[0].pending.is_some());
    let broken = |f: &dyn Fn(&mut Smoother)| {
        let mut s = s.clone();
        f(&mut s);
        !valid(&s)
    };
    let slot = |f: &dyn Fn(&mut Slot)| broken(&|s| f(&mut s.rings[1].slots[0]));
    let pending = |f: &dyn Fn(&mut Pending)| broken(&|s| f(s.rings[1].pending.as_mut().unwrap()));
    assert!(slot(&|s| s.of.sized.push(true)));
    assert!(slot(&|s| s.of.held.push(0)));
    assert!(slot(&|s| s.of.anchor.push(0.0)));
    assert!(slot(&|s| s.c.push(0.0)));
    assert!(slot(&|s| s.g.push(0.0)));
    assert!(slot(&|s| s.kk.push(0.0)));
    assert!(pending(&|p| p.of.sized.push(true)));
    assert!(pending(&|p| p.of.held.push(0)));
    assert!(pending(&|p| p.of.anchor.push(0.0)));
    assert!(pending(&|p| p.b.push(0.0)));
    assert!(pending(&|p| p.a.push(0.0)));
    assert!(pending(&|p| p.p.push(0.0)));
    assert!(broken(&|s| s.clock = f64::NAN));
    assert!(broken(&|s| {
        s.rings.pop();
    }));
}

/// The span form holds no lag and a span that fits its rings; the lag form
/// holds a lag.
#[test]
fn a_loaded_smoother_is_one_form_or_the_other() {
    let mut m = smoothed();
    let lag = m.smoother.take().expect("smoothing");
    let mut none = (*lag).clone();
    none.lag = 0;
    assert!(!valid(&none), "no lag and no span");

    let spanned = smoothed_over_a_span();
    let s = spanned.smoother.as_deref().expect("smoothing");
    assert!(valid(s));
    let mut both = s.clone();
    both.lag = 3;
    assert!(!valid(&both), "a lag beside a span");
    let mut torn = s.clone();
    torn.span.as_mut().unwrap().stamps.pop();
    assert!(!valid(&torn), "a span short of a ring's stamps");
}
