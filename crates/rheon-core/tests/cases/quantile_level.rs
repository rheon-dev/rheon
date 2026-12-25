//! `quantile`'s served level (PLAN 889): a part of `mod.rs`, kept apart to hold
//! that file under the repository's size cap for a source file.

use super::*;

/// The state 2.2.0 wrote of `quantile_refit_done`, whose residuals it did not
/// keep.
mod older {
    include!("../state_fixtures/v75/quantile_refit_done.rs");
}

pub(super) fn cases() -> Vec<Case> {
    vec![
        // Without scales, and saved between two solves.
        case!(
            "quantile_raw",
            "Robust",
            Robust,
            Robust::new(RobustCfg {
                huber_scale: rheon_core::HuberScale::Mad,
                min_weight_holds_learning: false,
                mad_anchor: true,
                standardize: false,
                refit_rows: 20,
                solve_every: 1e9,
                max_rows_between_solves: 7,
                ..robust_cfg(RobustLoss::Quantile { tau: 0.75 })
            })
            .unwrap(),
            K,
            Targets::Linear(2),
            40
        ),
        // A state from before the level, gone on with: the weight of the rows
        // its store never had, and the level they are at.
        case!(
            "quantile_older",
            "Robust",
            Robust,
            {
                let kept = rheon_testkit::decode_state(&older::FIXTURE.bytes()).unwrap();
                Robust::restore(&kept).unwrap()
            },
            K,
            Targets::Linear(2),
            12
        ),
    ]
}
