//! Core state fixture cases for the stochastic gradient trees
//! (`sgt_classifier`, `sgt_regressor`, PLAN 619): the one tree of logits
//! of two classes and the softmax trees of three, under a cap the trees
//! reach; each target's own tree, the bin width each feature's spread
//! sets and a fixed one, a depth cap. Kept apart from `cases/mod.rs` to
//! hold that file under the repository's source-size cap.

use super::*;

pub(super) fn clf_cfg(n_classes: usize) -> SgtClassifierCfg {
    SgtClassifierCfg {
        n_features: K,
        n_classes,
        grace_period: 25.0,
        delta: 1e-2,
        gamma: 0.1,
        max_bins: 8,
        min_weight: 2.0,
        ..Default::default()
    }
}

pub(super) fn reg_cfg() -> SgtRegressorCfg {
    SgtRegressorCfg {
        n_features: K,
        n_targets: 2,
        grace_period: 25.0,
        delta: 1e-2,
        gamma: 0.1,
        max_bins: 8,
        min_weight: 2.0,
        ..Default::default()
    }
}

pub(super) fn cases() -> Vec<Case> {
    vec![
        // Two classes: one tree of logits, its split test's bins sized by
        // each feature's spread.
        case!(
            "sgt_classifier",
            "SgtClassifier",
            SgtClassifier,
            SgtClassifier::new(clf_cfg(2)).unwrap(),
            K,
            Targets::Class(2),
            1000
        ),
        // Three classes: a softmax tree a class, a fixed root bin width, a
        // depth cap, and a state cap the trees reach (leaves without bins).
        case!(
            "sgt_classifier_softmax",
            "SgtClassifier",
            SgtClassifier,
            {
                let cfg = SgtClassifierCfg {
                    radius: Some(0.25),
                    max_depth: Some(4),
                    init_pred: 0.5,
                    ..clf_cfg(3)
                };
                let cap = cfg.min_state_bytes() + 6_000;
                SgtClassifier::new(SgtClassifierCfg {
                    max_state_bytes: Some(cap),
                    ..cfg
                })
                .unwrap()
            },
            K,
            Targets::Class(3),
            1000
        ),
        // Two targets, each with its own tree.
        case!(
            "sgt_regressor",
            "SgtRegressor",
            SgtRegressor,
            SgtRegressor::new(reg_cfg()).unwrap(),
            K,
            Targets::Linear(2),
            1000
        ),
        // Stopped before the root's first test: its bins on the grid that
        // widens with the rows, no width settled, no branch.
        case!(
            "sgt_regressor_first_grid",
            "SgtRegressor",
            SgtRegressor,
            SgtRegressor::new(reg_cfg()).unwrap(),
            K,
            Targets::Linear(2),
            15
        ),
        // A fixed bin width that does not adapt (`std_prop` 0), a penalty
        // on the step, a given start (`init_pred`, where the case above has
        // the rows' mean), and a state cap the trees reach.
        case!(
            "sgt_regressor_capped",
            "SgtRegressor",
            SgtRegressor,
            {
                let cfg = SgtRegressorCfg {
                    radius: Some(0.5),
                    std_prop: 0.0,
                    init_pred: Some(0.5),
                    lambda_value: 1.0,
                    ..reg_cfg()
                };
                let cap = cfg.min_state_bytes() + 6_000;
                SgtRegressor::new(SgtRegressorCfg {
                    max_state_bytes: Some(cap),
                    ..cfg
                })
                .unwrap()
            },
            K,
            Targets::Linear(2),
            1000
        ),
    ]
}
