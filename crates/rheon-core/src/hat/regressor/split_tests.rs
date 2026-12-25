//! The adaptive tree regressor's cap, its restored-state checks, when it
//! tries a split and how many rows the split's bound counts.

use super::*;

fn cfg(n_features: usize) -> HatRegressorCfg {
    HatRegressorCfg {
        n_features,
        n_targets: 1,
        grace_period: 10.0,
        delta: 1e-7,
        tau: 0.0,
        bootstrap_sampling: false,
        ..Default::default()
    }
}

/// The cap may be exactly what the trees need, not a byte less.
#[test]
fn a_cap_of_the_smallest_trees_is_enough() {
    let base = cfg(3);
    let need = base.min_state_bytes();
    let with = |cap| HatRegressorCfg {
        max_state_bytes: Some(cap),
        ..base.clone()
    };
    assert!(with(need).validate().is_ok());
    assert!(with(need - 1).validate().is_err());
}

/// A fresh leaf is sound, and one with rows but no squared weight, or one
/// past any number, is not.
#[test]
fn a_leaf_with_rows_has_a_squared_weight() {
    let c = cfg(1);
    let mut m = HatRegressor::new(c.clone()).unwrap();
    assert!(m.trees[0].has_shape(&c, c.cap()));
    for i in 0..3 {
        m.step(&[i as f64], &[Some(1.0)], 1.0, 1.0);
    }
    assert!(m.trees[0].has_shape(&c, c.cap()));
    for w2 in [0.0, f64::INFINITY] {
        let mut bad = m.trees[0].clone();
        bad.leaves[0].stats_w2 = w2;
        assert!(!bad.has_shape(&c, c.cap()), "{w2}");
    }
}

/// A split that fails is remembered, and the next is tried a grace period
/// later, with pre-pruning or without it.
#[test]
fn a_failed_split_waits_a_grace_period() {
    for merit_preprune in [true, false] {
        let mut m = HatRegressor::new(HatRegressorCfg {
            merit_preprune,
            ..cfg(1)
        })
        .unwrap();
        for i in 0..25 {
            m.step(&[i as f64], &[Some(1.0)], 1.0, 1.0);
        }
        let leaf = &m.trees[0].leaves[0];
        assert_eq!(leaf.last_split_attempt, 20.0, "{merit_preprune}");
    }
}

/// Row `i` of 40: the target steps with the first feature; the second is the
/// first with the sign flipped on `flip` of the rows.
fn stepped(i: usize, flip: usize) -> ([f64; 2], f64) {
    let high = i % 2 == 1;
    let x = if high { 1.0 } else { -1.0 } * (1.0 + (i % 7) as f64 * 0.1);
    let other = if (i % 40) < flip { -x } else { x };
    ([x, other], if high { 10.0 } else { 0.0 })
}

/// The bound counts the rows of both sides: at 40 rows `ε = 0.45`, so a
/// second-best split with three quarters of the best one's merit holds it
/// back, and one with almost none of it does not.
#[test]
fn the_bound_counts_the_rows_on_both_sides() {
    let split = |flip: usize| {
        let mut m = HatRegressor::new(HatRegressorCfg {
            grace_period: 40.0,
            merit_preprune: false,
            ..cfg(2)
        })
        .unwrap();
        for i in 0..40 {
            let (x, y) = stepped(i, flip);
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        !m.trees[0].branches.is_empty()
    };
    assert!(!split(3));
    assert!(split(20));
}
