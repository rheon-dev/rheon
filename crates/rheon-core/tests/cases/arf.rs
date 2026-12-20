//! Core state fixture cases for the Adaptive Random Forests
//! (`arf_classifier`, `arf_regressor`, PLAN 615). Each stream's concept
//! turns each time the model has taken `FLIP_WEIGHT` more weight -- the
//! classes move on by one, the targets change sign -- so the saved states
//! hold members with a live background tree and members without, the
//! warning and drift detectors (and members without them), active and
//! capped leaves, and the forms of the settings. Kept apart from
//! `cases/mod.rs` to hold that file under the repository's source-size cap.

use super::*;

/// The weight each concept lasts: read from the model's own `n_eff`, so a
/// restored model moves on where the saved one would have.
const FLIP_WEIGHT: f64 = 200.0;

fn turns(n_eff: f64) -> f64 {
    (n_eff / FLIP_WEIGHT).floor()
}

struct DriftingClf(ArfClassifier);

impl Run for DriftingClf {
    fn step(&mut self, r: &Row) -> Out {
        // The class is read off the features, so every class holds a share
        // a split can separate (the rows' own label is mostly one class);
        // the rows' nulls are kept.
        let shift = turns(self.0.n_eff());
        let n = self.0.cfg().n_classes as f64;
        let (a, b) = (r.x[0], r.x[1]);
        let c = f64::from(u8::from(a > b)) + f64::from(u8::from(a + b > 0.0));
        let y: Vec<Option<f64>> = r.y.iter().map(|v| v.map(|_| (c + shift) % n)).collect();
        out_of(self.0.step(&r.x, &y, r.d, r.w))
    }

    fn state(&self) -> State {
        self.0.state()
    }
}

struct DriftingReg(ArfRegressor);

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
    ArfClassifier::restore(s)
        .map(|m| Box::new(DriftingClf(m)) as Box<dyn Run>)
        .map_err(|e| e.to_string())
}

fn restore_reg(s: &State) -> Result<Box<dyn Run>, String> {
    ArfRegressor::restore(s)
        .map(|m| Box::new(DriftingReg(m)) as Box<dyn Run>)
        .map_err(|e| e.to_string())
}

pub(super) fn clf_cfg() -> ArfClassifierCfg {
    ArfClassifierCfg {
        n_features: K,
        n_classes: 3,
        n_models: 4,
        grace_period: 15.0,
        delta: 1e-2,
        adwin_delta: Some(0.05),
        warning_delta: Some(0.2),
        adwin_max_width: 256,
        min_weight: 2.0,
        seed: 5,
        group_hash: 17,
        slot: 3,
        ..Default::default()
    }
}

pub(super) fn reg_cfg() -> ArfRegressorCfg {
    ArfRegressorCfg {
        n_features: K,
        n_targets: 2,
        n_models: 4,
        grace_period: 30.0,
        max_slots: 8,
        delta: 1e-2,
        adwin_delta: Some(0.05),
        warning_delta: Some(0.2),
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
        // The adaptive naive Bayes leaf, Gini, a fixed subspace size, a
        // depth cap; both detectors, so members hold background trees.
        Case {
            name: "arf_classifier",
            variant: "ArfClassifier",
            build: || {
                Box::new(DriftingClf(
                    ArfClassifier::new(ArfClassifierCfg {
                        split_criterion: SplitCriterion::Gini,
                        max_features: ArfMaxFeatures::Count(1),
                        max_depth: Some(8),
                        ..clf_cfg()
                    })
                    .unwrap(),
                ))
            },
            restore: restore_clf,
            n_features: K,
            targets: Targets::Class(3),
            // Saved while some members hold a background tree and some do
            // not (rows 832 to 1069 of this stream).
            before: 1040,
        },
        // Two classes under Hellinger, the majority leaf, an unweighted
        // vote, a subspace share, no warning detector and a state cap the
        // forest reaches: capped leaves without observers.
        Case {
            name: "arf_classifier_capped",
            variant: "ArfClassifier",
            build: || {
                let cfg = ArfClassifierCfg {
                    n_classes: 2,
                    split_criterion: SplitCriterion::Hellinger,
                    leaf_prediction: LeafPrediction::MajorityClass,
                    weighted_vote: false,
                    max_features: ArfMaxFeatures::Fraction(0.5),
                    warning_delta: None,
                    emit_n_replaced: true,
                    ..clf_cfg()
                };
                let cap = cfg.min_state_bytes() + 6_000;
                Box::new(DriftingClf(
                    ArfClassifier::new(ArfClassifierCfg {
                        max_state_bytes: Some(cap),
                        ..cfg
                    })
                    .unwrap(),
                ))
            },
            restore: restore_clf,
            n_features: K,
            targets: Targets::Class(2),
            before: 1080,
        },
        // No detectors at all, the naive Bayes leaf, the log2 subspace.
        Case {
            name: "arf_classifier_no_detectors",
            variant: "ArfClassifier",
            build: || {
                Box::new(DriftingClf(
                    ArfClassifier::new(ArfClassifierCfg {
                        adwin_delta: None,
                        warning_delta: None,
                        leaf_prediction: LeafPrediction::NaiveBayes,
                        max_features: ArfMaxFeatures::Log2,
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
        // The defaults' forms: the median, the adaptive leaf over a
        // perceptron, the radius each feature's spread sets, both detectors.
        Case {
            name: "arf_regressor",
            variant: "ArfRegressor",
            build: || Box::new(DriftingReg(ArfRegressor::new(reg_cfg()).unwrap())),
            restore: restore_reg,
            n_features: K,
            targets: Targets::Linear(2),
            before: 1080,
        },
        // The error-weighted mean, the leaf's mean alone, a fixed radius,
        // every feature, a drift detector without a warning one.
        Case {
            name: "arf_regressor_mean",
            variant: "ArfRegressor",
            build: || {
                Box::new(DriftingReg(
                    ArfRegressor::new(ArfRegressorCfg {
                        aggregation: ArfAggregation::Mean,
                        weighted_vote: true,
                        leaf_prediction: RegLeafPrediction::Mean,
                        radius: Some(0.25),
                        max_features: ArfMaxFeatures::All,
                        warning_delta: None,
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
        // The ridge leaf's model alone, no detectors, a subspace share, a
        // depth cap and a state cap the trees reach.
        Case {
            name: "arf_regressor_ridge_capped",
            variant: "ArfRegressor",
            build: || {
                let cfg = ArfRegressorCfg {
                    leaf_prediction: RegLeafPrediction::Model,
                    leaf_model: LeafLinearCfg {
                        kind: LeafLinearKind::Ridge,
                        ..LeafLinearCfg::default()
                    },
                    adwin_delta: None,
                    warning_delta: None,
                    max_features: ArfMaxFeatures::Fraction(0.5),
                    max_depth: Some(3),
                    ..reg_cfg()
                };
                let cap = cfg.min_state_bytes() + 12_000;
                Box::new(DriftingReg(
                    ArfRegressor::new(ArfRegressorCfg {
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
    ]
}
