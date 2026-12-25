//! What two states must agree on to be equal, and which shape a config is
//! sized at.

use super::tests::{cfg, planted};
use super::*;

fn fitted() -> Fm {
    let mut m = Fm::new(FmCfg {
        n_targets: 2,
        decay: Decay::Halflife(20.0),
        ..cfg(3, 2)
    })
    .unwrap();
    for (x, y) in planted(3, 40, 5) {
        m.step(&x, &[Some(y), Some(-y)], 1.0, 1.5);
    }
    m
}

/// Two states are equal where every number the fit reads is: each one alone
/// that differs tells them apart, and a held age, which is no part of a
/// state, does not.
#[test]
fn states_that_differ_in_one_part_are_not_equal() {
    let m = fitted();
    assert_eq!(m, m.clone());
    let mut held = m.clone();
    held.row_age.hold(3.0, 1.0);
    assert_eq!(m, held);
    let edits: [(&str, fn(&mut Fm)); 9] = [
        ("cfg", |m| m.cfg.min_weight = 1.0),
        ("beta", |m| m.beta[0][0] += 1.0),
        ("latent", |m| m.latent[1][0] += 1.0),
        ("scaler", |m| m.scaler.passed += 1),
        ("target", |m| m.target[0].mean += 1.0),
        ("w_sum", |m| m.w_sum += 1.0),
        ("w_target", |m| m.w_target[1] += 1.0),
        ("kish", |m| {
            let w = m.w_target.clone();
            m.kish.set_on(true, &w);
        }),
        ("own_size", |m| m.own_size = vec![2.0, 2.0]),
    ];
    for (part, edit) in edits {
        let mut other = m.clone();
        edit(&mut other);
        assert!(other != m, "{part} differs");
        assert!(m != other, "{part} differs");
    }
}

/// The state's size is held against the cap only where the model has targets,
/// features and factors: a setting of 0 is refused by its own name, and no
/// size is reported for a model that has no shape.
#[test]
fn a_setting_of_0_is_refused_without_a_size_of_the_state() {
    let edits: [(&str, fn(&mut FmCfg)); 3] = [
        ("target", |c| c.n_targets = 0),
        ("feature", |c| c.n_features = 0),
        ("n_factors", |c| c.n_factors = 0),
    ];
    for (name, edit) in edits {
        let mut c = FmCfg {
            max_state_bytes: Some(1),
            ..cfg(2, 2)
        };
        edit(&mut c);
        let e = Fm::new(c).unwrap_err();
        assert!(e.contains(name), "{name}: {e}");
        assert!(!e.contains("the state takes"), "{name}: {e}");
    }
    // With the shape in hand, the size is what a cap of one byte refuses.
    let e = Fm::new(FmCfg {
        max_state_bytes: Some(1),
        ..cfg(2, 2)
    })
    .unwrap_err();
    assert!(e.contains("the state takes"), "{e}");
}

/// The logistic link is `σ(r) = 1/(1 + e^-r)` on both sides of 0, to rounding,
/// with `σ(0) = ½` and `σ(−r) = 1 − σ(r)`; far from 0 it is 0 or 1 with no
/// overflow on the way, and keeps the smallest doubles before it is 0.
#[test]
fn the_logistic_link_is_the_logistic_function_without_overflow() {
    assert_eq!(sigmoid(0.0), 0.5);
    for r in [1e-9f64, 0.3, 1.0, 2.5, 20.0, 36.0] {
        let want = 1.0 / (1.0 + (-r).exp());
        assert!((sigmoid(r) - want).abs() <= 2.0 * f64::EPSILON, "{r}");
        assert!(
            (sigmoid(-r) - (1.0 - want)).abs() <= 2.0 * f64::EPSILON,
            "{r}"
        );
    }
    assert_eq!(sigmoid(800.0), 1.0);
    assert_eq!(sigmoid(-800.0), 0.0);
    // e^-740 is a subnormal, and its own link there.
    let tiny = sigmoid(-740.0);
    assert!(tiny > 0.0 && tiny == (-740.0f64).exp(), "{tiny:e}");
}
