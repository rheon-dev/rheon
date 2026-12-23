//! Core state fixture cases for the wrappers over the bases of PLAN 826:
//! `lasso` at one penalty, `glm` of each of its two uses (a mean under a
//! decay on a clock with gaps, saved with its members' refit buffers part
//! full; the binomial's one probability), `huber` with a residual sketch a
//! target, `quantile` past its refit, `expectile`, `isotonic`,
//! `sgt_classifier` boosted, `sgt_regressor` and `amrules`. Two members
//! each, held at `min_weight` 0 under the wrapper's floor, as a spec builds
//! them.

use super::*;

/// Bagging `base` by twos under the wrapper's `min_weight` of 2.
fn bag(n_targets: usize, decay: Decay, base: EnsembleBase) -> Box<dyn Run> {
    Box::new(Model(
        BaggingRegressorModel::over(
            OnlineBaggingRegressorCfg {
                n_targets,
                n_models: 2,
                seed: 5,
                group_id: 17,
                slot_id: 3,
                min_weight: 2.0,
                decay,
                ..Default::default()
            },
            base,
        )
        .unwrap(),
    ))
}

fn robust(loss: RobustLoss) -> EnsembleBase {
    EnsembleBase::Robust(Box::new(
        Robust::new(RobustCfg {
            min_weight: 0.0,
            huber_scale: HuberScale::Mad,
            mad_anchor: true,
            refit_rows: 40,
            min_weight_holds_learning: false,
            ..robust_cfg(loss)
        })
        .unwrap(),
    ))
}

fn regressor(
    name: &'static str,
    build: fn() -> Box<dyn Run>,
    n_features: usize,
    targets: Targets,
    before: usize,
) -> Case {
    Case {
        name,
        variant: "OnlineBaggingRegressor",
        build,
        restore: restore::<BaggingRegressorModel>,
        n_features,
        targets,
        before,
    }
}

pub(super) fn cases() -> Vec<Case> {
    vec![
        regressor(
            "online_bagging_lasso",
            || {
                let base = Lasso::new(LassoCfg {
                    lasso_path: vec![0.01],
                    select_half_life: None,
                    min_weight: 0.0,
                    min_weight_holds_learning: false,
                    ..lasso_cfg()
                });
                bag(1, decay(), EnsembleBase::Lasso(Box::new(base.unwrap())))
            },
            K,
            Targets::Linear(1),
            60,
        ),
        // Saved with the members' refit buffers part full.
        regressor(
            "online_bagging_glm",
            || {
                let base = Glm::new(GlmCfg {
                    min_weight: 0.0,
                    ..glm_forms::glm_cfg(60)
                });
                bag(2, decay(), EnsembleBase::Glm(Box::new(base.unwrap())))
            },
            K,
            Targets::GammaDraw(2),
            30,
        ),
        // Two classes over the binomial, which emits one probability.
        Case {
            name: "online_bagging_glm_binomial",
            variant: "OnlineBaggingClassifier",
            build: || {
                let base = Glm::new(GlmCfg {
                    n_targets: 1,
                    family: GlmFamily::Binomial,
                    link: GlmLink::Logit,
                    min_weight: 0.0,
                    ..glm_forms::glm_cfg(40)
                });
                Box::new(Model(
                    BaggingClassifierModel::over(
                        OnlineBaggingClassifierCfg {
                            n_classes: 2,
                            n_models: 2,
                            seed: 5,
                            group_id: 17,
                            slot_id: 3,
                            min_weight: 2.0,
                            decay: decay(),
                            ..Default::default()
                        },
                        EnsembleBase::Glm(Box::new(base.unwrap())),
                    )
                    .unwrap(),
                ))
            },
            restore: restore::<BaggingClassifierModel>,
            n_features: K,
            targets: Targets::Class(2),
            before: 120,
        },
        regressor(
            "online_bagging_huber",
            || bag(2, decay(), robust(RobustLoss::Huber { delta: 1.345 })),
            K,
            Targets::Linear(2),
            120,
        ),
        regressor(
            "online_bagging_quantile",
            || bag(2, decay(), robust(RobustLoss::Quantile { tau: 0.8 })),
            K,
            Targets::Linear(2),
            120,
        ),
        regressor(
            "online_bagging_expectile",
            || {
                let base = Expectile::new(ExpectileCfg {
                    min_weight: 0.0,
                    ..expectile_cfg(40)
                });
                bag(2, decay(), EnsembleBase::Expectile(Box::new(base.unwrap())))
            },
            K,
            Targets::Linear(2),
            120,
        ),
        regressor(
            "online_bagging_isotonic",
            || {
                let base = Isotonic::new(isotonic_cfg());
                let still = Decay::Halflife(f64::INFINITY);
                bag(2, still, EnsembleBase::Isotonic(Box::new(base.unwrap())))
            },
            1,
            Targets::Linear(2),
            60,
        ),
        Case {
            name: "online_boosting_sgt",
            variant: "OnlineBoostingClassifier",
            build: || {
                let base = SgtClassifier::new(SgtClassifierCfg {
                    min_weight: 0.0,
                    ..sgt::clf_cfg(2)
                });
                Box::new(Model(
                    BoostingClassifierModel::over(
                        OnlineBoostingClassifierCfg {
                            n_classes: 2,
                            n_models: 2,
                            seed: 5,
                            group_id: 17,
                            slot_id: 3,
                            min_weight: 2.0,
                            ..Default::default()
                        },
                        EnsembleBase::SgtClassifier(Box::new(base.unwrap())),
                    )
                    .unwrap(),
                ))
            },
            restore: restore::<BoostingClassifierModel>,
            n_features: K,
            targets: Targets::Class(2),
            before: 400,
        },
        regressor(
            "online_bagging_sgt",
            || {
                let base = SgtRegressor::new(SgtRegressorCfg {
                    min_weight: 0.0,
                    ..sgt::reg_cfg()
                });
                let still = Decay::Halflife(f64::INFINITY);
                bag(
                    2,
                    still,
                    EnsembleBase::SgtRegressor(Box::new(base.unwrap())),
                )
            },
            K,
            Targets::Linear(2),
            400,
        ),
        regressor(
            "online_bagging_amrules",
            || {
                let base = AmRules::new(AmRulesCfg {
                    min_weight: 0.0,
                    ..amrules::cfg()
                });
                let still = Decay::Halflife(f64::INFINITY);
                bag(2, still, EnsembleBase::AmRules(Box::new(base.unwrap())))
            },
            K,
            Targets::Linear(2),
            400,
        ),
    ]
}
