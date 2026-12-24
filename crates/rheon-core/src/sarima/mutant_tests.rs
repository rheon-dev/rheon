//! The reported coefficients, the bytes a decay adds, the start's state read
//! as waiting, a restart's prediction, and states no stream writes.

use super::est_tests::{estimated, normal};
use super::*;
use crate::model::OnlineModel;

fn given(order: [usize; 3], k: usize) -> SarimaCfg {
    SarimaCfg {
        n_targets: 1,
        n_features: k,
        order,
        seasonal_order: [0, 0, 0, 0],
        params: vec![SarimaParams {
            exog: (0..k).map(|i| 0.5 + i as f64).collect(),
            ar: vec![0.25; order[0]],
            ma: vec![0.125; order[2]],
            seasonal_ar: vec![],
            seasonal_ma: vec![],
            sigma2: 1.7,
        }],
        spacing: 1.0,
        min_weight: 0.0,
        max_state_bytes: None,
        decay: crate::Decay::Halflife(f64::INFINITY),
        estimate: None,
    }
}

fn decaying(mut c: SarimaCfg) -> SarimaCfg {
    c.decay = crate::Decay::Halflife(200.0);
    c
}

#[test]
fn the_coefficients_are_each_targets_parameters_or_nan() {
    let m = Sarima::new(given([2, 0, 1], 2)).unwrap();
    assert_eq!(m.coefficients(), [vec![0.5, 1.5, 0.25, 0.25, 0.125, 1.7]]);
    assert_eq!(m.n_features(), 2);
    assert!(!m.starting());
    // Not accepted yet: as many NaN as there will be parameters.
    let mut c = estimated([3, 0, 4], [2, 0, 6, 12], 5);
    c.n_targets = 2;
    let m = Sarima::new(c).unwrap();
    assert!(m.starting());
    assert_eq!(m.own_reason(), crate::Reason::WarmRows);
    let got = m.coefficients();
    assert_eq!(got.len(), 2);
    for v in got {
        assert_eq!(v.len(), 5 + 3 + 4 + 2 + 6 + 1);
        assert!(v.iter().all(|x| x.is_nan()));
    }
}

#[test]
fn a_decay_adds_its_own_bytes_per_target() {
    for (targets, k) in [(1, 0), (3, 2)] {
        let mut c = estimated([1, 0, 1], [0, 0, 0, 0], k);
        c.n_targets = targets;
        let plain = Sarima::state_bytes(&c);
        let decayed = Sarima::state_bytes(&decaying(c));
        assert_eq!(decayed - plain, (36 + 18 * k as u64) * targets as u64 + 32);
    }
}

#[test]
fn the_bytes_grown_are_the_states_as_it_stands() {
    let mut m = Sarima::new(estimated([1, 0, 0], [0, 0, 0, 0], 0)).unwrap();
    for y in [1.0, 2.0, 0.5] {
        m.step(&[], &[Some(y)], 1.0, 1.0);
    }
    assert_eq!(m.grown_bytes(), Some(m.bytes()));
    assert!(m.bytes() > Sarima::state_bytes(m.cfg()));
}

/// A decayed run that a heavy row sends back to its start reports the slot
/// as it would have been predicted, the differencing's level taken off.
#[test]
fn a_restarting_slot_is_predicted_as_any_other() {
    let c = decaying(estimated([1, 1, 0], [0, 0, 0, 0], 1));
    let mut m = Sarima::new(c).unwrap();
    let (mut rng, mut y, mut u) = (5u64, 50.0, 0.0);
    let mut accepted = false;
    for _ in 0..3000 {
        let x = normal(&mut rng);
        u = 0.6 * u + normal(&mut rng);
        y += u + 0.5 * x;
        m.step(&[x], &[Some(y)], 1.0, 1.0);
        if m.wait(0).is_none() {
            accepted = true;
            break;
        }
    }
    assert!(accepted);
    for _ in 0..20 {
        let x = normal(&mut rng);
        u = 0.6 * u + normal(&mut rng);
        y += u + 0.5 * x;
        m.step(&[x], &[Some(y)], 1.0, 1.0);
    }
    let mut same = m.clone();
    let heavy = m.step(&[0.3], &[Some(y + 1.0)], 1.0, 1e9);
    let none = same.step(&[0.3], &[Some(y + 1.0)], 1.0, 0.0);
    assert!(m.wait(0).is_some(), "the run did not restart");
    assert!(heavy.pred[0].is_finite());
    assert_eq!(heavy.pred[0], none.pred[0]);
}

fn refused(m: &Sarima, edit: impl FnOnce(&mut Sarima)) -> bool {
    let mut s = m.state();
    let crate::ModelState::Sarima(b) = &mut s.model else {
        panic!("a sarima state")
    };
    edit(b);
    Sarima::restore(&s).is_err()
}

#[test]
fn a_state_no_stream_writes_is_refused() {
    let mut m = Sarima::new(given([1, 0, 1], 0)).unwrap();
    for y in [1.0, 2.0, 0.5] {
        m.step(&[], &[Some(y)], 1.0, 1.0);
    }
    assert!(!refused(&m, |_| {}));
    assert!(refused(&m, |m| m.series[0].a.push(0.0)));
    assert!(refused(&m, |m| m.series[0].p.push(0.0)));
    assert!(refused(&m, |m| m.pos = 1.5));
    // A decayed start's forward scale.
    let mut m = Sarima::new(decaying(estimated([1, 0, 0], [0, 0, 0, 0], 0))).unwrap();
    for y in [1.0, 2.0, 0.5] {
        m.step(&[], &[Some(y)], 1.0, 1.0);
    }
    assert!(!refused(&m, |_| {}));
    assert!(refused(&m, |m| m.est[0].forward = 0.25));
}
