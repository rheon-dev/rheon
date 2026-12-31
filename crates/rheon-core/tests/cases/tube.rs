//! The young rows of a tube's spread (`rheon-core`'s `spread` module), a part
//! of `mod.rs`, kept apart to hold that file under the repository's size cap
//! for a source file.

use super::*;

fn sgd() -> Sgd {
    Sgd::new(SgdCfg {
        target_spread: true,
        min_weight_holds_learning: false,
        schedule: LearningRate::Constant,
        ..sgd_cfg(SgdLoss::EpsilonInsensitive { eps: 0.1 }, 2)
    })
    .unwrap()
}

/// Saved with both targets' first rows held, wild values among them; past the
/// most rows a target holds, the lightest merged into their neighbours, at
/// weights so uneven that no spread settles; one target's spread known and
/// the other's, which joined late, young; and both known, with wild values
/// among the rows after the save.
pub(super) fn cases() -> Vec<Case> {
    vec![
        case!(
            "pa_tube_young",
            "Pa",
            Pa,
            Pa::new(pa_cfg()).unwrap(),
            K,
            Targets::HeavyTailed(2),
            16
        ),
        Case {
            name: "pa_tube_merged",
            variant: "Pa",
            build: || Box::new(UnevenWeights(Pa::new(pa_cfg()).unwrap())),
            restore: restore_uneven::<Pa>,
            n_features: K,
            targets: Targets::HeavyTailed(2),
            before: 40,
        },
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
    ]
}
