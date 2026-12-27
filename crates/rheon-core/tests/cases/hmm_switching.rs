//! `hmm`'s Markov-switching regression (PLAN 806, within schema 76): a part
//! of `mod.rs`, kept apart to hold that file under the repository's size
//! cap for a source file. The learned case freezes every optional field of
//! the regression's state: the online EM's statistics of the emissions and
//! of the transitions, the lag ring, the target's shift and a mix of
//! switching and shared coefficients under switching variances (the
//! weighted M-step); the given case freezes the form without statistics.
//!
//! Their target has noise of scale 1. Where the line leaves next to nothing,
//! the regimes' variances are near 0 and their densities steep: a last bit of
//! a row, or of the platform's math library, came out some hundred times
//! larger in the report, past the bound the platforms are held to (3e-12
//! against 1e-12, on Windows).

use super::*;

fn switching(cfg: rheon_core::SwitchingCfg, learn: bool) -> HmmCfg {
    HmmCfg {
        learn,
        extras: Some(Box::new(rheon_core::HmmCfgExtras {
            switching: Some(Box::new(cfg)),
            ..Default::default()
        })),
        ..hmm_full_cfg(K)
    }
}

pub(super) fn cases() -> Vec<Case> {
    vec![
        case!(
            "hmm_switching",
            "Hmm",
            Hmm,
            Hmm::new(switching(
                rheon_core::SwitchingCfg {
                    intercept: true,
                    order: 1,
                    switching: vec![true, false, false, true],
                    switching_variance: true,
                    coefs: None,
                    variances: None,
                },
                true,
            ))
            .unwrap(),
            K,
            Targets::Noisy(1),
            40
        ),
        case!(
            "hmm_switching_given",
            "Hmm",
            Hmm,
            Hmm::new(switching(
                rheon_core::SwitchingCfg {
                    intercept: true,
                    order: 2,
                    switching: vec![true; 5],
                    switching_variance: true,
                    coefs: Some(vec![
                        0.0, 1.5, -0.75, 0.1, 0.0, //
                        1.0, 1.0, -0.5, 0.2, -0.1,
                    ]),
                    variances: Some(vec![0.01, 0.25]),
                },
                false,
            ))
            .unwrap(),
            K,
            Targets::Noisy(1),
            40
        ),
    ]
}
