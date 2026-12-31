//! `sgd`'s young level under a sign-valued loss (PLAN 985, schema 78): a part
//! of `mod.rs`, kept apart to hold that file under the repository's size cap
//! for a source file.

use super::*;

fn cfg(loss: SgdLoss) -> SgdCfg {
    SgdCfg {
        target_spread: true,
        min_weight_holds_learning: false,
        schedule: LearningRate::Constant,
        ..sgd_cfg(loss, 2)
    }
}

/// Saved part way through the median, the second target six rows behind the
/// first and so settling after it, among them a wild value now and then; the
/// tube's the same; past the most rows a target holds, the lightest merged
/// into their neighbours, at weights so uneven that no level settles; and
/// before either target's first row, whose start holds nothing yet and is
/// begun among the rows after the save.
pub(super) fn cases() -> Vec<Case> {
    vec![
        case!(
            "sgd_start",
            "Sgd",
            Sgd,
            Sgd::new(cfg(SgdLoss::Quantile { tau: 0.8 })).unwrap(),
            K,
            Targets::JoiningFrom(2, 6),
            18
        ),
        case!(
            "sgd_start_tube",
            "Sgd",
            Sgd,
            Sgd::new(cfg(SgdLoss::EpsilonInsensitive { eps: 0.1 })).unwrap(),
            K,
            Targets::HeavyTailed(2),
            16
        ),
        Case {
            name: "sgd_start_merged",
            variant: "Sgd",
            build: || {
                Box::new(UnevenWeights(
                    Sgd::new(cfg(SgdLoss::Quantile { tau: 0.5 })).unwrap(),
                ))
            },
            restore: restore_uneven::<Sgd>,
            n_features: K,
            targets: Targets::HeavyTailed(2),
            before: 40,
        },
        case!(
            "sgd_start_awaited",
            "Sgd",
            Sgd,
            Sgd::new(cfg(SgdLoss::Quantile { tau: 0.8 })).unwrap(),
            K,
            Targets::LinearFrom(2, 28),
            26
        ),
    ]
}
