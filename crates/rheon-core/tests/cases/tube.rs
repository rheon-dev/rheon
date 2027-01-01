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
/// most rows a target holds, the lightest merged into their neighbours, where
/// uneven weights settle the count some rows later; one target's spread known and
/// the other's, which joined late, young; both known, with wild values
/// among the rows after the save; and two known of targets that mostly repeat
/// one value, beside a third before its first row.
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
        case!(
            "pa_tube_merged",
            "Pa",
            Pa,
            Pa::new(PaCfg {
                decay: Decay::Halflife(1e3),
                ..pa_cfg()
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
                ..pa_cfg()
            })
            .unwrap(),
            K,
            Targets::Repeating(3),
            60
        ),
    ]
}
