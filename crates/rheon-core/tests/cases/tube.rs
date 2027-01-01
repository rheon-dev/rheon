//! The young rows of a tube's spread (`rheon-core`'s `spread` module), a part
//! of `mod.rs`, kept apart to hold that file under the repository's size cap
//! for a source file.

use super::*;

fn sgd() -> Sgd {
    sgd_at(rheon_core::EPS_OUTLIER_THRESHOLD)
}

fn sgd_at(eps_outlier_threshold: f64) -> Sgd {
    Sgd::new(SgdCfg {
        eps_outlier_threshold,
        target_spread: true,
        min_weight_holds_learning: false,
        schedule: LearningRate::Constant,
        ..sgd_cfg(SgdLoss::EpsilonInsensitive { eps: 0.1 }, 2)
    })
    .unwrap()
}

/// `pa` at the default threshold.
fn usual_pa() -> PaCfg {
    PaCfg {
        eps_outlier_threshold: rheon_core::EPS_OUTLIER_THRESHOLD,
        ..pa_cfg()
    }
}

fn pa_at(eps_outlier_threshold: f64) -> Pa {
    Pa::new(PaCfg {
        eps_outlier_threshold,
        ..pa_cfg()
    })
    .unwrap()
}

/// Saved with both targets' first rows held, wild values among them; past the
/// most rows a target holds, the lightest merged into their neighbours, where
/// uneven weights settle the count some rows later; one target's spread known and
/// the other's, which joined late, young; both known, with wild values
/// among the rows after the save; two known of targets that mostly repeat
/// one value, beside a third before its first row; and each model at a wider
/// `eps_outlier_threshold`, saved while young, and at `inf`, which holds
/// nothing; and the members of a wrapper, young.
pub(super) fn cases() -> Vec<Case> {
    vec![
        case!(
            "pa_tube_young",
            "Pa",
            Pa,
            Pa::new(usual_pa()).unwrap(),
            K,
            Targets::HeavyTailed(2),
            16
        ),
        case!(
            "pa_tube_merged",
            "Pa",
            Pa,
            Pa::new(PaCfg {
                decay: Decay::Halflife(1e3),
                ..usual_pa()
            })
            .unwrap(),
            K,
            Targets::HeavyTailed(2),
            34
        ),
        case!(
            "sgd_tube_joined",
            "Sgd",
            Sgd,
            sgd(),
            K,
            Targets::JoiningFrom(2, 40),
            50
        ),
        case!(
            "sgd_tube_known",
            "Sgd",
            Sgd,
            sgd(),
            K,
            Targets::HeavyTailed(2),
            60
        ),
        case!(
            "pa_tube_repeats",
            "Pa",
            Pa,
            Pa::new(PaCfg {
                n_targets: 3,
                ..usual_pa()
            })
            .unwrap(),
            K,
            Targets::Repeating(3),
            60
        ),
        case!(
            "pa_tube_threshold",
            "Pa",
            Pa,
            pa_at(12.0),
            K,
            Targets::HeavyTailed(2),
            16
        ),
        case!(
            "sgd_tube_threshold",
            "Sgd",
            Sgd,
            sgd_at(12.0),
            K,
            Targets::HeavyTailed(2),
            16
        ),
        case!(
            "pa_tube_unheld",
            "Pa",
            Pa,
            pa_at(f64::INFINITY),
            K,
            Targets::HeavyTailed(2),
            60
        ),
        case!(
            "sgd_tube_unheld",
            "Sgd",
            Sgd,
            sgd_at(f64::INFINITY),
            K,
            Targets::HeavyTailed(2),
            60
        ),
        case!(
            "online_bagging_regressor_tube",
            "OnlineBaggingRegressor",
            BaggingRegressorModel,
            BaggingRegressorModel::over(
                OnlineBaggingRegressorCfg {
                    n_targets: 2,
                    n_models: 2,
                    seed: 5,
                    min_weight: 2.0,
                    decay: decay(),
                    ..Default::default()
                },
                EnsembleBase::Pa(Box::new(
                    Pa::new(PaCfg {
                        min_weight: 0.0,
                        ..usual_pa()
                    })
                    .unwrap()
                )),
            )
            .unwrap(),
            K,
            Targets::HeavyTailed(2),
            16
        ),
    ]
}
