//! What a linear leaf's mean row weight weighs against the tree's cap:
//! nothing on rows of weight 1, whose saved leaves keep none, so such a tree
//! grows as it did before the leaves kept one; eight bytes a leaf once a row
//! weighs otherwise.

use super::*;
use crate::leaf_linear::{LeafLinearKind, OWN_SIZE_BYTES};

fn settings(kind: LeafLinearKind, cap: Option<u64>) -> HoeffdingTreeRegressorCfg {
    HoeffdingTreeRegressorCfg {
        n_features: 2,
        grace_period: 50.0,
        leaf_prediction: RegLeafPrediction::Model,
        leaf_model: LeafLinearCfg {
            kind,
            ..Default::default()
        },
        max_state_bytes: cap,
        ..Default::default()
    }
}

/// Rows whose target steps at several places of both features.
fn row(i: u64) -> ([f64; 2], f64) {
    let u = |m: u64| (i.wrapping_mul(m) >> 40) as f64 / (1u64 << 24) as f64;
    let x = [
        u(0x9e37_79b9_7f4a_7c15),
        u(0xd1b5_4a32_d192_ed03) * 4.0 - 2.0,
    ];
    let steps = (8.0 * x[0]).floor() + 3.0 * (2.0 * x[1]).floor();
    (x, steps * (1.0 + x[1]) + 0.1 * u(0xa24b_aed4_963e_e407))
}

fn fed(
    cfg: &HoeffdingTreeRegressorCfg,
    rows: std::ops::Range<u64>,
    w: f64,
) -> HoeffdingTreeRegressor {
    let mut m = HoeffdingTreeRegressor::new(cfg.clone()).unwrap();
    for i in rows {
        let (x, y) = row(i);
        m.step(&x, &[Some(y)], 1.0, w);
    }
    m
}

/// Saved and loaded: the bytes load back the same.
fn reload(m: &HoeffdingTreeRegressor) -> HoeffdingTreeRegressor {
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    let state = rmp_serde::from_slice::<State>(&bytes).unwrap();
    let back = HoeffdingTreeRegressor::restore(&state).unwrap();
    assert_eq!(rmp_serde::to_vec_named(&back.state()).unwrap(), bytes);
    back
}

const KINDS: [LeafLinearKind; 2] = [LeafLinearKind::Perceptron, LeafLinearKind::Ridge];

/// A tree of rows of weight 1 is its structure and its leaves' models; at any
/// other weight each leaf counts its mean row weight besides, in the bytes it
/// holds and in those it reserves.
#[test]
fn the_mean_row_weight_is_counted_where_it_is_not_1() {
    for kind in KINDS {
        let cfg = settings(kind, None);
        let unit = fed(&cfg, 0..4_000, 1.0);
        let leaves = unit.n_leaves(0) as u64;
        assert!(leaves > 4, "{leaves}");
        let tree = &unit.trees[0];
        assert_eq!(tree.own_size_bytes(), 0);
        assert_eq!(unit.reserved_bytes(), tree.reserved_bytes_at(&cfg, 0));
        for w in [0.5, 2.0, 3.0] {
            let m = fed(&cfg, 0..4_000, w);
            let tree = &m.trees[0];
            let leaves = m.n_leaves(0) as u64;
            assert_eq!(tree.own_size_bytes(), OWN_SIZE_BYTES);
            assert_eq!(
                m.reserved_bytes(),
                tree.reserved_bytes_at(&cfg, 0) + OWN_SIZE_BYTES * leaves
            );
            if w == 2.0 {
                // The same tree in another unit of weight.
                assert_eq!(leaves, unit.n_leaves(0) as u64);
                assert_eq!(
                    m.state_bytes(),
                    unit.state_bytes() + OWN_SIZE_BYTES * leaves,
                    "{kind:?}"
                );
            }
        }
    }
    // A tree of means has no such weight at all.
    let mut cfg = settings(LeafLinearKind::Ridge, None);
    cfg.leaf_prediction = RegLeafPrediction::Mean;
    assert_eq!(fed(&cfg, 0..500, 2.0).trees[0].own_size_bytes(), 0);
}

/// A split is added exactly where the split tree fits the cap: on rows of
/// weight 1 without the leaves' mean row weights, on others with them.
#[test]
fn a_split_leaves_room_for_the_weights_the_tree_keeps() {
    let cfg = settings(LeafLinearKind::Ridge, None);
    for (w, own) in [(1.0, 0), (2.0, OWN_SIZE_BYTES)] {
        let m = fed(&cfg, 0..4_000, w);
        let t = &m.trees[0];
        let need = t.struct_bytes_at(&cfg, 0, 1, 1, 0) + own * (t.leaves.len() as u64 + 1);
        assert!(t.may_grow(&cfg, need), "weight {w}");
        assert!(!t.may_grow(&cfg, need - 1), "weight {w}");
    }
}

/// A tree that fills its cap on rows of weight 1 is past it by eight bytes a
/// leaf once a row weighs otherwise, and by no more. It is not refused for
/// them: what it saves after any row loads and goes on to the bit. One with
/// that much room to spare stays within it.
#[test]
fn a_full_tree_that_meets_a_weight_still_loads() {
    for kind in KINDS {
        let free = fed(&settings(kind, None), 0..2_000, 1.0);
        let room = OWN_SIZE_BYTES * free.n_leaves(0) as u64;
        for (spare, over) in [(0, room), (room - 1, 1), (room, 0)] {
            let cap = free.reserved_bytes() + spare;
            let cfg = settings(kind, Some(cap));
            let mut m = reload(&fed(&cfg, 0..2_000, 1.0));
            assert_eq!(m.reserved_bytes(), free.reserved_bytes(), "{kind:?}");
            let (x, y) = row(2_000);
            m.step(&x, &[Some(y)], 1.0, 2.0);
            assert_eq!(m.reserved_bytes(), cap + over, "{kind:?} {spare}");
            for i in 2_001..2_200 {
                let (x, y) = row(i);
                let mut back = reload(&m);
                let w = 1.0 + (i % 3) as f64;
                let got = m.step(&x, &[Some(y)], 1.0, w);
                let again = back.step(&x, &[Some(y)], 1.0, w);
                assert_eq!(got.pred[0].to_bits(), again.pred[0].to_bits());
                let most = OWN_SIZE_BYTES * m.n_leaves(0) as u64;
                assert!(m.reserved_bytes() <= cap + most, "{kind:?} row {i}");
            }
        }
    }
}

/// The same in an ensemble: a member that fills its share of the cap on rows
/// of weight 1, a resampler's copies among them, does not put the ensemble
/// past the cap once a row weighs otherwise.
#[test]
fn an_ensemble_of_full_trees_that_meets_a_weight_still_loads() {
    use crate::{OnlineBaggingRegressor, OnlineBaggingRegressorCfg};
    for kind in KINDS {
        let base = HoeffdingTreeRegressor::new(settings(kind, None)).unwrap();
        let cfg = OnlineBaggingRegressorCfg {
            n_targets: 1,
            n_models: 1,
            ..Default::default()
        };
        let mut bag = OnlineBaggingRegressor::new(cfg, base).unwrap();
        for i in 0..2_000 {
            let (x, y) = row(i);
            bag.step(&x, &[Some(y)], 1.0, 1.0);
        }
        let held = bag.reserved_bytes();
        assert!(bag.set_state_cap(Some(held - 1)).is_ok(), "observers sleep");
        bag.set_state_cap(Some(bag.reserved_bytes())).unwrap();
        for i in 2_000..2_100 {
            let (x, y) = row(i);
            bag.step(&x, &[Some(y)], 1.0, 2.0);
            assert!(bag.sound(), "{kind:?} row {i}");
        }
        let tree = &bag.members()[0];
        assert!(tree.reserved_bytes() > tree.cfg.cap(), "{kind:?}");
    }
}
