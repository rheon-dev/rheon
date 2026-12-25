//! Core state fixture cases for the online bagging and boosting wrappers
//! (`OnlineBaggingClassifier`, `OnlineBaggingRegressor`,
//! `OnlineBoostingClassifier`, PLAN 618): a form for each method, a base
//! that reads a pair (the pool's lean holds evidence), a base that emits
//! one probability, a regressor of two targets over a decaying base on a
//! clock, a state after a replacement, bases that draw from a stream a
//! member, boosting's order permuted with its
//! vote sums non-zero, and the calibration on and off. The members are
//! held at `min_weight` 0 and the wrapper holds the floor, as a spec builds
//! them; a closed-form member also takes the warm-up form a spec gives it
//! (the bound form), on which its first solve, not `min_weight`, waits.
//! Kept apart from `cases/mod.rs` to hold that file under the
//! repository's source-size cap.

use super::*;

/// The weight each concept lasts: read from the wrapper's own `n_eff`, so
/// a restored wrapper moves on where the saved one would have.
const FLIP_WEIGHT: f64 = 150.0;

/// The classes move on by one each time the wrapper has taken
/// `FLIP_WEIGHT` more weight, read off the features so each class holds a
/// share a split can separate; the rows' nulls are kept.
fn flipped(n_eff: f64, n_classes: usize, r: &Row) -> Vec<Option<f64>> {
    let shift = (n_eff / FLIP_WEIGHT).floor();
    let n = n_classes as f64;
    let (a, b) = (r.x[0], r.x[1]);
    let c = f64::from(u8::from(a > b)) + f64::from(u8::from(a + b > 0.0));
    r.y.iter().map(|v| v.map(|_| (c + shift) % n)).collect()
}

struct DriftingBag(BaggingClassifierModel);

impl Run for DriftingBag {
    fn step(&mut self, r: &Row) -> Out {
        let y = flipped(self.0.n_eff(), self.0.cfg().n_classes, r);
        out_of(OnlineModel::step(&mut self.0, &r.x, &y, r.d, r.w))
    }

    fn state(&self) -> State {
        OnlineModel::state(&self.0)
    }
}

struct DriftingBoost(BoostingClassifierModel);

impl Run for DriftingBoost {
    fn step(&mut self, r: &Row) -> Out {
        let y = flipped(self.0.n_eff(), self.0.cfg().n_classes, r);
        out_of(OnlineModel::step(&mut self.0, &r.x, &y, r.d, r.w))
    }

    fn state(&self) -> State {
        OnlineModel::state(&self.0)
    }
}

fn restore_drifting_bag(s: &State) -> Result<Box<dyn Run>, String> {
    BaggingClassifierModel::restore(s)
        .map(|m| Box::new(DriftingBag(m)) as Box<dyn Run>)
        .map_err(|e| e.to_string())
}

fn restore_drifting_boost(s: &State) -> Result<Box<dyn Run>, String> {
    BoostingClassifierModel::restore(s)
        .map(|m| Box::new(DriftingBoost(m)) as Box<dyn Run>)
        .map_err(|e| e.to_string())
}

/// A Hoeffding tree of `n_classes` with the adaptive leaf, which reads a
/// pair (class shares and naive Bayes), at the members' `min_weight` 0.
pub(super) fn tree_base(n_classes: usize) -> EnsembleBase {
    EnsembleBase::HoeffdingTreeClassifier(Box::new(
        HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            n_classes,
            min_weight: 0.0,
            ..hoeffding_tree_classifier_cfg(None)
        })
        .unwrap(),
    ))
}

pub(super) fn bag_cfg(n_classes: usize) -> OnlineBaggingClassifierCfg {
    OnlineBaggingClassifierCfg {
        n_classes,
        n_models: 4,
        adwin_delta: 0.05,
        adwin_max_width: 256,
        seed: 5,
        group_id: 17,
        slot_id: 3,
        min_weight: 2.0,
        ..Default::default()
    }
}

pub(super) fn boost_cfg(n_classes: usize) -> OnlineBoostingClassifierCfg {
    OnlineBoostingClassifierCfg {
        n_classes,
        n_models: 4,
        adwin_delta: Some(0.05),
        adwin_max_width: 256,
        seed: 5,
        group_id: 17,
        slot_id: 3,
        min_weight: 2.0,
        ..Default::default()
    }
}

pub(super) fn cases() -> Vec<Case> {
    vec![
        // Oza's bagging with no detectors over the adaptive tree, which
        // reads a pair: the pool's lean holds evidence; calibrated.
        Case {
            name: "online_bagging_oza",
            variant: "OnlineBaggingClassifier",
            build: || {
                Box::new(Model(
                    BaggingClassifierModel::over(bag_cfg(3), tree_base(3)).unwrap(),
                ))
            },
            restore: restore::<BaggingClassifierModel>,
            n_features: K,
            targets: Targets::Class(3),
            before: 600,
        },
        // ADWIN bagging on a stream whose classes turn: members replaced,
        // and the count reported.
        Case {
            name: "online_bagging_adwin_replaced",
            variant: "OnlineBaggingClassifier",
            build: || {
                Box::new(DriftingBag(
                    BaggingClassifierModel::over(
                        OnlineBaggingClassifierCfg {
                            method: BaggingMethod::Adwin,
                            emit_n_replaced: true,
                            ..bag_cfg(3)
                        },
                        tree_base(3),
                    )
                    .unwrap(),
                ))
            },
            restore: restore_drifting_bag,
            n_features: K,
            targets: Targets::Class(3),
            before: 900,
        },
        // Leveraging bagging under its `me` rule over a decaying `ew_class`
        // on a clock with gaps, the calibration off.
        Case {
            name: "online_bagging_leveraging_me",
            variant: "OnlineBaggingClassifier",
            build: || {
                let base = EnsembleBase::EwClass(Box::new(
                    EwClass::new(EwClassCfg {
                        min_weight: 0.0,
                        ..ew_class_cfg()
                    })
                    .unwrap(),
                ));
                Box::new(Model(
                    BaggingClassifierModel::over(
                        OnlineBaggingClassifierCfg {
                            method: BaggingMethod::Leveraging(LeveragingRule::Me),
                            lambda_value: 6.0,
                            calibration: false,
                            decay: decay(),
                            ..bag_cfg(3)
                        },
                        base,
                    )
                    .unwrap(),
                ))
            },
            restore: restore::<BaggingClassifierModel>,
            n_features: K,
            targets: Targets::Class(3),
            before: 230,
        },
        // Two classes over a logistic `sgd`, which emits one probability.
        Case {
            name: "online_bagging_one_probability",
            variant: "OnlineBaggingClassifier",
            build: || {
                let base = EnsembleBase::Sgd(Box::new(
                    Sgd::new(SgdCfg {
                        min_weight: 0.0,
                        ..sgd_cfg(SgdLoss::Logistic, 1)
                    })
                    .unwrap(),
                ));
                Box::new(Model(
                    BaggingClassifierModel::over(
                        OnlineBaggingClassifierCfg {
                            decay: decay(),
                            ..bag_cfg(2)
                        },
                        base,
                    )
                    .unwrap(),
                ))
            },
            restore: restore::<BaggingClassifierModel>,
            n_features: K,
            targets: Targets::Class(2),
            before: 230,
        },
        // ADWIN bagging over an adaptive tree that draws its leaves'
        // bootstrap weights, on a stream whose classes turn: each member on
        // a draw stream of its own, a replaced one past the first `n_models`.
        Case {
            name: "online_bagging_hat_draws",
            variant: "OnlineBaggingClassifier",
            build: || {
                let base = EnsembleBase::HatClassifier(Box::new(
                    HatClassifier::new(HatClassifierCfg {
                        min_weight: 0.0,
                        ..super::hat::clf_cfg()
                    })
                    .unwrap(),
                ));
                Box::new(DriftingBag(
                    BaggingClassifierModel::over(
                        OnlineBaggingClassifierCfg {
                            method: BaggingMethod::Adwin,
                            ..bag_cfg(3)
                        },
                        base,
                    )
                    .unwrap(),
                ))
            },
            restore: restore_drifting_bag,
            n_features: K,
            targets: Targets::Class(3),
            before: 900,
        },
        // Oza's bagging of two targets over a regression tree that draws.
        Case {
            name: "online_bagging_regressor_hat_draws",
            variant: "OnlineBaggingRegressor",
            build: || {
                let base = EnsembleBase::HatRegressor(Box::new(
                    HatRegressor::new(HatRegressorCfg {
                        min_weight: 0.0,
                        ..super::hat::reg_cfg()
                    })
                    .unwrap(),
                ));
                Box::new(Model(
                    BaggingRegressorModel::over(
                        OnlineBaggingRegressorCfg {
                            n_targets: 2,
                            n_models: 3,
                            seed: 5,
                            group_id: 17,
                            slot_id: 3,
                            min_weight: 2.0,
                            ..Default::default()
                        },
                        base,
                    )
                    .unwrap(),
                ))
            },
            restore: restore::<BaggingRegressorModel>,
            n_features: K,
            targets: Targets::Linear(2),
            before: 600,
        },
        // Two targets over a decaying `ewridge` on a clock with gaps, the
        // median, ADWIN; saved after a row of weight 0, so each member holds
        // a step carried to its next update. The member is built as a spec
        // builds a wrapper's base (`build_one_for`): the bound form, whose
        // first solve waits for a row a coefficient by Kish's size whatever
        // `min_weight` is, with `min_weight` 0 on the output alone, and one
        // ridge, since the wrapper reads one output a target. Under the
        // in-sample form a `min_weight` of 0 also let a member solve on its
        // first row: a near-singular read that carried one ulp of the
        // platform's `exp2` some 1e5-fold into the detectors' sums.
        Case {
            name: "online_bagging_regressor",
            variant: "OnlineBaggingRegressor",
            build: || {
                let mut member = EwRidge::new(EwRidgeCfg {
                    min_weight: 0.0,
                    ridge: vec![1e-6],
                    ..ewridge_cfg()
                })
                .unwrap();
                OnlineModel::set_first_period_by_share(&mut member, true);
                member.set_inflation_form(InflationForm::Bound);
                member.set_target_min_weight(vec![0.0, 0.0]).unwrap();
                member.set_min_weight_output_only(true);
                let base = EnsembleBase::EwRidge(Box::new(member));
                Box::new(Model(
                    BaggingRegressorModel::over(
                        OnlineBaggingRegressorCfg {
                            n_targets: 2,
                            n_models: 3,
                            method: BaggingMethod::Adwin,
                            aggregation: EnsembleAggregation::Median,
                            adwin_delta: 0.05,
                            adwin_max_width: 256,
                            seed: 5,
                            group_id: 17,
                            slot_id: 3,
                            min_weight: 2.0,
                            decay: decay(),
                            emit_n_replaced: true,
                            ..Default::default()
                        },
                        base,
                    )
                    .unwrap(),
                ))
            },
            restore: restore::<BaggingRegressorModel>,
            n_features: K,
            targets: Targets::Linear(2),
            before: 212,
        },
        // BOLE on a stream whose classes turn: the members' order permuted,
        // their correct and wrong weights non-zero, members replaced.
        Case {
            name: "online_boosting_bole",
            variant: "OnlineBoostingClassifier",
            build: || {
                Box::new(DriftingBoost(
                    BoostingClassifierModel::over(
                        OnlineBoostingClassifierCfg {
                            method: BoostingMethod::Bole,
                            emit_n_replaced: true,
                            ..boost_cfg(3)
                        },
                        tree_base(3),
                    )
                    .unwrap(),
                ))
            },
            restore: restore_drifting_boost,
            n_features: K,
            targets: Targets::Class(3),
            before: 900,
        },
        // Oza's boosting over an adaptive tree with its bootstrap off, the
        // calibration off.
        Case {
            name: "online_boosting_oza_hat",
            variant: "OnlineBoostingClassifier",
            build: || {
                let base = EnsembleBase::HatClassifier(Box::new(
                    HatClassifier::new(HatClassifierCfg {
                        bootstrap_sampling: false,
                        min_weight: 0.0,
                        ..super::hat::clf_cfg()
                    })
                    .unwrap(),
                ));
                Box::new(Model(
                    BoostingClassifierModel::over(
                        OnlineBoostingClassifierCfg {
                            calibration: false,
                            ..boost_cfg(3)
                        },
                        base,
                    )
                    .unwrap(),
                ))
            },
            restore: restore::<BoostingClassifierModel>,
            n_features: K,
            targets: Targets::Class(3),
            before: 600,
        },
    ]
}
