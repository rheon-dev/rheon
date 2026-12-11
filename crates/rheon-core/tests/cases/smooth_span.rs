//! The smoother on the clock's cases (`smooth_span`, PLAN 538): a part of
//! `mod.rs`, kept apart to hold that file under the repository's size cap
//! for a source file.

use super::*;

/// `kalman`'s and `hmm`'s span smoothers.
pub(super) fn cases() -> Vec<Case> {
    vec![
        // The smoother on the clock (schema 73, before any release, PLAN
        // 538): each ring's open observations with their stamps, the place
        // that stamps them, and the values closed and not yet taken (no
        // stream takes them here, so the save holds them).
        case!(
            "kalman_smooth_span",
            "Kalman",
            Kalman,
            Kalman::new(KalmanCfg {
                noise_units: true,
                min_weight_holds_learning: false,
                calibrated_noise: true,
                ..kalman_cfg()
            })
            .unwrap()
            .with_span_smoother(3.5, true)
            .unwrap(),
            K,
            Targets::Linear(2),
            40
        ),
        // The smoother on the clock (PLAN 538): the rows of the last span
        // with their stamps and the matrix each reads, and the values
        // closed and not yet taken.
        case!(
            "hmm_smooth_span",
            "Hmm",
            Hmm,
            Hmm::new(HmmCfg {
                extras: Some(Box::new(rheon_core::HmmCfgExtras {
                    smooth_span: Some(2.5),
                    params: Some("tmc".into()),
                    ..Default::default()
                })),
                ..hmm_full_cfg(K)
            })
            .unwrap(),
            K,
            Targets::None,
            40
        ),
    ]
}
