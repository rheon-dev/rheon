//! A member's budget near two smallest trees: what a background tree is
//! given and what the main tree may then wake are one rule, so the state a
//! row leaves is always one its own load takes.

use super::*;
use crate::OnlineModel;

fn uniform(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*s >> 11) as f64 / (1u64 << 53) as f64
}

/// `rows` rows whose target turns over halfway, so a warning comes: a
/// background tree, then rows enough for a leaf put to sleep to wake.
/// Returns the background trees held at the end; every row's state is held to
/// its cap, and loads.
fn walk<M: OnlineModel>(
    mut m: M,
    rows: usize,
    target: impl Fn(bool) -> f64,
    held: impl Fn(&M) -> (u64, u64, bool, u64),
    what: &str,
) -> u64 {
    let mut s = 0x00c0_ffee_u64;
    for i in 0..rows {
        let x = uniform(&mut s);
        m.step(&[x], &[Some(target(i >= rows / 2))], 1.0, 1.0);
        let (reserved, cap, sound, _) = held(&m);
        assert!(
            reserved <= cap,
            "{what}: row {i} reserves {reserved} of {cap}"
        );
        assert!(sound, "{what}: row {i} leaves a state its load refuses");
    }
    assert!(M::restore(&m.state()).is_ok(), "{what}");
    held(&m).3
}

fn classifier(cap: Option<u64>) -> ArfClassifierCfg {
    ArfClassifierCfg {
        n_features: 1,
        n_classes: 2,
        n_models: 1,
        grace_period: 20.0,
        // The feature tells nothing of the target, and no tie is broken: the
        // main tree stays one leaf, small enough for a second beside it.
        delta: 1e-12,
        tau: 0.0,
        // A detector for the warning alone: a drift would swap the trees.
        adwin_delta: Some(1e-300),
        warning_delta: Some(0.2),
        seed: 3,
        max_state_bytes: cap,
        ..Default::default()
    }
}

fn regressor(cap: Option<u64>) -> ArfRegressorCfg {
    ArfRegressorCfg {
        n_features: 1,
        n_targets: 1,
        n_models: 1,
        grace_period: 20.0,
        // The feature tells nothing of the target, and no tie is broken: the
        // main tree stays one leaf, small enough for a second beside it.
        delta: 1e-12,
        tau: 0.0,
        adwin_delta: Some(1e-300),
        warning_delta: Some(0.2),
        seed: 3,
        max_state_bytes: cap,
        ..Default::default()
    }
}

/// The caps walked: every byte within 16 of two smallest trees, and every
/// byte a background tree first fits at up to there, by sevens.
fn caps(overhead: u64, smallest: u64) -> Vec<u64> {
    let two = overhead + 2 * smallest;
    let mut caps: Vec<u64> = (overhead + smallest..two - 16).step_by(7).collect();
    caps.extend(two - 16..=two + 16);
    caps
}

#[test]
fn a_classifier_at_any_budget_near_two_smallest_trees_loads_its_own_state() {
    let free = classifier(None);
    for cap in caps(free.fixed_overhead_bytes(), free.min_tree_bytes()) {
        let m = ArfClassifier::new(classifier(Some(cap))).unwrap();
        let beside = walk(
            m,
            3_000,
            |turned| f64::from(u8::from(turned)),
            |m| {
                (
                    m.reserved_bytes(),
                    cap,
                    m.sound(),
                    m.n_background_trees() as u64,
                )
            },
            &format!("cap {cap}"),
        );
        let two = free.fixed_overhead_bytes() + 2 * free.min_tree_bytes();
        assert!(cap + 16 < two || beside == 1, "cap {cap}: one tree alone");
    }
}

#[test]
fn a_regressor_at_any_budget_near_two_smallest_trees_loads_its_own_state() {
    let free = regressor(None);
    for cap in caps(free.fixed_overhead_bytes(), free.min_tree_bytes()) {
        let m = ArfRegressor::new(regressor(Some(cap))).unwrap();
        let beside = walk(
            m,
            3_000,
            |turned| if turned { 2.0 } else { -2.0 },
            |m| {
                (
                    m.reserved_bytes(),
                    cap,
                    m.sound(),
                    m.n_background_trees() as u64,
                )
            },
            &format!("cap {cap}"),
        );
        let two = free.fixed_overhead_bytes() + 2 * free.min_tree_bytes();
        assert!(cap + 16 < two || beside == 1, "cap {cap}: one tree alone");
    }
}
