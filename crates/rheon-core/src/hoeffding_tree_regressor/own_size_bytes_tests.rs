//! A linear leaf's mean row weight weighs nothing against the tree's cap,
//! whatever it is, so that a full tree is the same in every unit of weight.

use super::*;
use crate::leaf_linear::LeafLinearKind;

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

/// The same stream in another unit of weight is the same tree at a binding
/// cap: the same leaves, the same asleep, the same bytes counted.
#[test]
fn a_full_tree_is_the_same_in_every_unit_of_weight() {
    for kind in KINDS {
        for cap in [9_000, 12_000, 20_000] {
            let cfg = settings(kind, Some(cap));
            let shape = |w: f64| {
                let m = fed(&cfg, 0..6_000, w);
                let t = &m.trees[0];
                let awake: Vec<bool> = t.leaves.iter().map(|l| l.active).collect();
                (awake, m.reserved_bytes(), m.state_bytes())
            };
            let unit = shape(1.0);
            assert!(unit.0.contains(&false), "{kind:?} {cap}: no leaf sleeps");
            for w in [2.0, 0.5, 3.0, 0.1] {
                assert_eq!(shape(w), unit, "{kind:?} {cap} at {w}");
            }
        }
    }
}

/// What the cap leaves out, eight bytes a leaf, is under 5.6% of what it
/// counts at the least a linear leaf takes (one feature, a raw step, every
/// observer asleep), and under 3.6% at three standardized features.
#[test]
fn the_bytes_a_cap_leaves_out_are_a_small_share() {
    let share = |k: usize, standardize: bool| {
        let mut cfg = settings(LeafLinearKind::Perceptron, None);
        cfg.n_features = k;
        cfg.leaf_model.standardize = standardize;
        let leaves = 1_000_000;
        let counted = reg_struct_bytes_with(leaves, leaves - 1, cfg.leaf_extra_bytes());
        let kept = cfg.leaf_model.most_leaf_bytes(k) - cfg.leaf_model.leaf_bytes(k);
        (kept * leaves as u64) as f64 / counted as f64
    };
    assert!((share(1, false) - 8.0 / 143.0).abs() < 1e-6);
    assert!((share(3, true) - 8.0 / 223.0).abs() < 1e-6);
}

/// A tree at its cap that meets a first weight other than 1 saves a state
/// that loads and goes on to the bit, alone and as an ensemble's member.
#[test]
fn a_full_tree_that_meets_a_weight_still_loads() {
    use crate::{OnlineBaggingRegressor, OnlineBaggingRegressorCfg};
    for kind in KINDS {
        let free = fed(&settings(kind, None), 0..2_000, 1.0);
        let cap = free.reserved_bytes();
        let mut m = reload(&fed(&settings(kind, Some(cap)), 0..2_000, 1.0));
        assert_eq!(m.reserved_bytes(), cap, "{kind:?}");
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
        bag.set_state_cap(Some(bag.reserved_bytes())).unwrap();
        for i in 2_000..2_200 {
            let (x, y) = row(i);
            let w = 1.0 + (i % 3) as f64;
            let mut back = reload(&m);
            let got = m.step(&x, &[Some(y)], 1.0, w);
            let again = back.step(&x, &[Some(y)], 1.0, w);
            assert_eq!(got.pred[0].to_bits(), again.pred[0].to_bits());
            assert!(m.reserved_bytes() <= cap, "{kind:?} row {i}");
            bag.step(&x, &[Some(y)], 1.0, w);
            assert!(bag.sound(), "{kind:?} row {i}");
        }
    }
}
