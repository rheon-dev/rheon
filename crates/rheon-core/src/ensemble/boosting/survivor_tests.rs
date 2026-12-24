//! A damaged saved state is refused.

use super::*;
use crate::{Covariance, Decay, EwClass, EwClassCfg};

fn fed() -> OnlineBoostingClassifier<EwClass> {
    let base = EwClass::new(EwClassCfg {
        n_features: 2,
        n_classes: 2,
        decay: Decay::Halflife(20.0),
        min_weight: 0.0,
        covariance: Covariance::Diagonal,
        precision_prior: 1e-2,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        shrinkage: None,
    })
    .unwrap();
    let mut m = OnlineBoostingClassifier::new(
        OnlineBoostingClassifierCfg {
            n_classes: 2,
            n_models: 3,
            method: BoostingMethod::Oza,
            ..Default::default()
        },
        base,
    )
    .unwrap();
    for i in 0..20 {
        let v = i as f64;
        let x = [(0.7 * v).sin(), (1.3 * v).cos()];
        m.step(&x, &[Some(f64::from(u8::from(x[0] > 0.0)))], 1.0, 1.0);
    }
    m
}

type Damage = fn(&mut OnlineBoostingClassifier<EwClass>);

/// A state holds weights that are finite and not negative, one of each list
/// a member, and each member's place in the order once. One that does not is
/// unsound, and its load is refused.
#[test]
fn a_damaged_state_is_unsound_and_refused() {
    let whole = fed();
    assert!(whole.sound());
    assert!(whole.clone().validate_restored().is_ok());
    let damage: [(&str, Damage); 5] = [
        ("negative weight", |m| m.w_sum = -1.0),
        ("labelled weight not a number", |m| {
            m.labeled_weight = f64::NAN
        }),
        ("negative correct weight", |m| m.correct_weight[1] = -1.0),
        ("a member short", |m| {
            m.members.pop();
        }),
        ("one place twice", |m| {
            m.order_position[0] = m.order_position[1]
        }),
    ];
    for (name, damage) in damage {
        let mut m = whole.clone();
        damage(&mut m);
        assert!(!m.sound(), "{name}");
        assert!(m.validate_restored().is_err(), "{name}");
    }
}
