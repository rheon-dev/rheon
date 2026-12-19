//! Core state fixture cases for the Hoeffding adaptive trees
//! (`hat_classifier`, `hat_regressor`, PLAN 616). Each stream's concept
//! turns each time the model has taken `FLIP_WEIGHT` more weight -- the
//! classes move on by one, the targets change sign -- so the saved states
//! hold live alternate subtrees on a branch, swapped and pruned ones in
//! their counters, every node's detector, active and capped leaves, and
//! the forms of the settings. Kept apart from `cases/mod.rs` to hold that
//! file under the repository's source-size cap.

use super::*;

/// The weight each concept lasts: read from the model's own `n_eff`, so a
/// restored model moves on where the saved one would have.
const FLIP_WEIGHT: f64 = 200.0;

fn turns(n_eff: f64) -> f64 {
    (n_eff / FLIP_WEIGHT).floor()
}

struct DriftingClf(HatClassifier);

impl Run for DriftingClf {
    fn step(&mut self, r: &Row) -> Out {
        let shift = turns(self.0.n_eff());
        let y: Vec<Option<f64>> = r.y.iter().map(|v| v.map(|c| (c + shift) % 3.0)).collect();
        out_of(self.0.step(&r.x, &y, r.d, r.w))
    }

    fn state(&self) -> State {
        self.0.state()
    }
}

struct DriftingReg(HatRegressor);

impl Run for DriftingReg {
    fn step(&mut self, r: &Row) -> Out {
        let sign = if (turns(self.0.n_eff()) as u64).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        let y: Vec<Option<f64>> = r.y.iter().map(|v| v.map(|t| sign * t)).collect();
        out_of(self.0.step(&r.x, &y, r.d, r.w))
    }

    fn state(&self) -> State {
        self.0.state()
    }
}

fn restore_clf(s: &State) -> Result<Box<dyn Run>, String> {
    HatClassifier::restore(s)
        .map(|m| Box::new(DriftingClf(m)) as Box<dyn Run>)
        .map_err(|e| e.to_string())
}

fn restore_reg(s: &State) -> Result<Box<dyn Run>, String> {
    HatRegressor::restore(s)
        .map(|m| Box::new(DriftingReg(m)) as Box<dyn Run>)
        .map_err(|e| e.to_string())
}

pub(super) fn clf_cfg() -> HatClassifierCfg {
    HatClassifierCfg {
        n_features: K,
        n_classes: 3,
        grace_period: 15.0,
        delta: 1e-2,
        drift_window_threshold: 150,
        adwin_delta: 0.05,
        adwin_max_width: 256,
        min_weight: 2.0,
        seed: 5,
        group_hash: 17,
        slot: 3,
        ..Default::default()
    }
}

pub(super) fn reg_cfg() -> HatRegressorCfg {
    HatRegressorCfg {
        n_features: K,
        n_targets: 2,
        grace_period: 30.0,
        max_slots: 8,
        delta: 1e-2,
        drift_window_threshold: 150,
        adwin_delta: 0.05,
        adwin_max_width: 256,
        min_weight: 2.0,
        seed: 5,
        group_hash: 17,
        slot: 3,
        ..Default::default()
    }
}

pub(super) fn cases() -> Vec<Case> {
    vec![
        // The adaptive naive Bayes leaf, Gini, no bootstrap weights, a
        // depth cap.
        Case {
            name: "hat_classifier",
            variant: "HatClassifier",
            build: || {
                Box::new(DriftingClf(
                    HatClassifier::new(HatClassifierCfg {
                        split_criterion: SplitCriterion::Gini,
                        bootstrap_sampling: false,
                        max_depth: Some(8),
                        ..clf_cfg()
                    })
                    .unwrap(),
                ))
            },
            restore: restore_clf,
            n_features: K,
            targets: Targets::Class(3),
            before: 1080,
        },
        // Information gain, the majority leaf, bootstrap weights and a state
        // cap the tree reaches: live alternates, and capped leaves without
        // observers.
        Case {
            name: "hat_classifier_capped",
            variant: "HatClassifier",
            build: || {
                Box::new(DriftingClf(
                    HatClassifier::new(HatClassifierCfg {
                        leaf_prediction: LeafPrediction::MajorityClass,
                        max_state_bytes: Some(clf_cfg().min_state_bytes() + 8_000),
                        emit_n_replaced: true,
                        ..clf_cfg()
                    })
                    .unwrap(),
                ))
            },
            restore: restore_clf,
            n_features: K,
            targets: Targets::Class(3),
            before: 1080,
        },
        // The adaptive leaf over a perceptron, the radius each feature's
        // spread sets, two targets each with its own tree.
        Case {
            name: "hat_regressor",
            variant: "HatRegressor",
            build: || Box::new(DriftingReg(HatRegressor::new(reg_cfg()).unwrap())),
            restore: restore_reg,
            n_features: K,
            targets: Targets::Linear(2),
            before: 1080,
        },
        // The ridge leaf's model alone, a fixed radius, no bootstrap, a
        // depth cap and a state cap the trees reach.
        Case {
            name: "hat_regressor_ridge",
            variant: "HatRegressor",
            build: || {
                let cfg = HatRegressorCfg {
                    radius: Some(0.25),
                    leaf_prediction: RegLeafPrediction::Model,
                    leaf_model: LeafLinearCfg {
                        kind: LeafLinearKind::Ridge,
                        ..LeafLinearCfg::default()
                    },
                    bootstrap_sampling: false,
                    max_depth: Some(3),
                    ..reg_cfg()
                };
                let cap = cfg.min_state_bytes() + 12_000;
                Box::new(DriftingReg(
                    HatRegressor::new(HatRegressorCfg {
                        max_state_bytes: Some(cap),
                        ..cfg
                    })
                    .unwrap(),
                ))
            },
            restore: restore_reg,
            n_features: K,
            targets: Targets::Linear(2),
            before: 1080,
        },
        // The leaf's mean alone: no linear model in any leaf; saved with
        // live alternates and a new leaf no row has reached, its radii
        // pending.
        Case {
            name: "hat_regressor_mean",
            variant: "HatRegressor",
            build: || {
                Box::new(DriftingReg(
                    HatRegressor::new(HatRegressorCfg {
                        leaf_prediction: RegLeafPrediction::Mean,
                        emit_n_replaced: true,
                        ..reg_cfg()
                    })
                    .unwrap(),
                ))
            },
            restore: restore_reg,
            n_features: K,
            targets: Targets::Linear(2),
            before: 1080,
        },
    ]
}
