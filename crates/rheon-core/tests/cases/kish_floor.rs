//! The default `min_weight` floor on Kish's size (PLAN 753, schema 75): a
//! part of `mod.rs`, kept apart to hold that file under the repository's
//! size cap for a source file.

use super::*;

/// `m` with its `min_weight` floor read on Kish's size, as a bank sets it
/// on a model whose spec gives no `min_weight`.
fn kish_on<M: OnlineModel>(mut m: M) -> M {
    m.set_min_weight_kish(true);
    m
}

/// Each model that keeps `Σw²` for the floor (`kish`), on the cases'
/// uneven weights and decay: one sum a target (`pa`, `ftrl`, `sgd`, `glm`,
/// `expectile`, the online wrappers), one a target and one for the shared
/// weight (`kalman`), one for the shared weight (`kmeans`, `micro`).
pub(super) fn cases() -> Vec<Case> {
    vec![
        case!(
            "pa_kish",
            "Pa",
            Pa,
            kish_on(Pa::new(pa_cfg()).unwrap()),
            K,
            Targets::Linear(2),
            40
        ),
        case!(
            "ftrl_kish",
            "Ftrl",
            Ftrl,
            kish_on(
                Ftrl::new(FtrlCfg {
                    n_features: K,
                    n_targets: 1,
                    fit_intercept: true,
                    decay: decay(),
                    alpha: 0.1,
                    beta: 1.0,
                    l1: 0.01,
                    l2: 1.0,
                    min_weight: 3.0,
                    strict_binary: false,
                    loss: FtrlLoss::Logistic,
                    standardize: false,
                    max_step: None,
                })
                .unwrap()
            ),
            K,
            Targets::Binary,
            40
        ),
        case!(
            "sgd_kish",
            "Sgd",
            Sgd,
            kish_on(Sgd::new(sgd_cfg(SgdLoss::Squared, 2)).unwrap()),
            K,
            Targets::Linear(2),
            40
        ),
        case!(
            "glm_kish",
            "Glm",
            Glm,
            kish_on(Glm::new(glm_cfg(15)).unwrap()),
            K,
            Targets::Positive(2),
            40
        ),
        case!(
            "expectile_kish",
            "Expectile",
            Expectile,
            kish_on(Expectile::new(expectile_cfg(0)).unwrap()),
            K,
            Targets::Linear(2),
            41
        ),
        case!(
            "kalman_kish",
            "Kalman",
            Kalman,
            kish_on(Kalman::new(kalman_cfg()).unwrap()),
            K,
            Targets::Linear(2),
            40
        ),
        case!(
            "kmeans_kish",
            "KMeans",
            KMeans,
            kish_on(KMeans::new(kmeans_cfg()).unwrap()),
            K,
            Targets::None,
            40
        ),
        case!(
            "micro_kish",
            "Micro",
            Micro,
            kish_on(
                Micro::new(MicroCfg {
                    n_features: K,
                    decay: decay(),
                    min_weight: 3.0,
                    eps: 0.6,
                    beta_mu: 2.0,
                    max_clusters: 50,
                    prune_every: 6.0,
                    max_rows_between_prunes: 10,
                    macro_link: None,
                    standardize: true,
                    scale_floor: 0.1,
                })
                .unwrap()
            ),
            K,
            Targets::None,
            40
        ),
        case!(
            "online_bagging_kish",
            "OnlineBaggingClassifier",
            BaggingClassifierModel,
            kish_on(
                BaggingClassifierModel::over(
                    OnlineBaggingClassifierCfg {
                        decay: decay(),
                        ..ensemble::bag_cfg(3)
                    },
                    ensemble::tree_base(3)
                )
                .unwrap()
            ),
            K,
            Targets::Class(3),
            40
        ),
        case!(
            "online_bagging_regressor_kish",
            "OnlineBaggingRegressor",
            BaggingRegressorModel,
            kish_on(
                BaggingRegressorModel::over(
                    OnlineBaggingRegressorCfg {
                        n_targets: 2,
                        n_models: 3,
                        seed: 5,
                        min_weight: 2.0,
                        decay: decay(),
                        ..Default::default()
                    },
                    EnsembleBase::Pa(Box::new(
                        Pa::new(PaCfg {
                            min_weight: 0.0,
                            ..pa_cfg()
                        })
                        .unwrap()
                    )),
                )
                .unwrap()
            ),
            K,
            Targets::Linear(2),
            40
        ),
        case!(
            "online_boosting_kish",
            "OnlineBoostingClassifier",
            BoostingClassifierModel,
            kish_on(
                BoostingClassifierModel::over(
                    OnlineBoostingClassifierCfg {
                        decay: decay(),
                        ..ensemble::boost_cfg(3)
                    },
                    ensemble::tree_base(3)
                )
                .unwrap()
            ),
            K,
            Targets::Class(3),
            40
        ),
    ]
}
