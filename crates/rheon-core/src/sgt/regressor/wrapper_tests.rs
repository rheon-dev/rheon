//! The regressor's sizes, its caps, and which targets it serves a prediction.

use super::*;
use crate::Reason;
use crate::model::OnlineModel;

fn cfg(n_targets: usize) -> SgtRegressorCfg {
    SgtRegressorCfg {
        n_features: 2,
        n_targets,
        grace_period: 30.0,
        delta: 0.5,
        gamma: 0.0,
        ..Default::default()
    }
}

/// A header of 48 bytes, 8 a target, and one root a target with its bins full.
fn least(n_targets: usize) -> u64 {
    let t = n_targets as u64;
    let per_tree = sgt_tree_struct_bytes(2, 1, 0, false) + sgt_obs_reserve(2, 32, false);
    48 + 8 * t + t * per_tree
}

#[test]
fn a_new_model_reserves_one_full_root_a_target() {
    for n in [1, 3] {
        assert_eq!(cfg(n).min_state_bytes(), least(n), "{n}");
        assert_eq!(
            SgtRegressor::new(cfg(n)).unwrap().reserved_bytes(),
            least(n)
        );
    }
    let mut c = cfg(2);
    c.max_state_bytes = Some(least(2) - 1);
    assert!(c.validate().is_err());
}

fn train(m: &mut SgtRegressor, rows: usize) {
    for i in 0..rows {
        let x = [(i as f64 * 0.7).sin(), (i as f64 * 0.3).cos()];
        let y = if x[0] > 0.0 { 5.0 } else { -5.0 };
        m.step(&x, &[Some(y), None], 1.0, 1.0);
    }
}

#[test]
fn a_lower_cap_is_set_and_held() {
    let mut m = SgtRegressor::new(cfg(2)).unwrap();
    train(&mut m, 600);
    assert!(m.n_splits() > 0);
    let before = m.reserved_bytes();
    let cap = (before + m.state_bytes()) / 2;
    assert!(cap < before);
    m.try_set_state_cap(Some(cap)).unwrap();
    assert_eq!(m.cfg().max_state_bytes, Some(cap));
    assert!(m.reserved_bytes() <= cap && m.sound());
}

/// A target of no labeled row is withheld, for want of identification once
/// rows have come; the rows labeled count toward it.
#[test]
fn only_targets_that_have_a_label_are_served() {
    let mut c = cfg(2);
    c.min_weight = 2.0;
    let mut m = SgtRegressor::new(c).unwrap();
    let s = m.predict(&[0.0, 0.0], 1.0);
    assert!(s.pred.iter().all(|p| p.is_nan()));
    assert_eq!(s.withheld, Reason::WarmRows);
    for i in 0..3 {
        let s = m.step(&[0.0, 0.0], &[Some(4.0), None], 1.0, 1.0 + f64::from(i));
        assert!(s.pred[0].is_nan() == (i < 2), "{i} {:?}", s.pred);
    }
    let mut got = Vec::new();
    assert!(m.target_n_eff_into(&mut got));
    assert_eq!(got, [6.0, 0.0]);
    let s = m.predict(&[0.0, 0.0], 1.0);
    assert_eq!(s.pred[0], 4.0);
    assert!(s.pred[1].is_nan());
    assert_eq!(s.withheld, Reason::NotIdentified);
    assert_eq!((s.n_eff, s.target_n_eff.as_slice()), (6.0, &[6.0, 0.0][..]));
    // Below `min_weight` a labeled target is withheld with no other reason.
    let mut c = cfg(1);
    c.min_weight = 5.0;
    let mut m = SgtRegressor::new(c).unwrap();
    m.step(&[0.0, 0.0], &[Some(1.0)], 1.0, 1.0);
    assert!(m.predict(&[0.0, 0.0], 1.0).pred[0].is_nan());
}
