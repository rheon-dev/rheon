//! Automatic-bandwidth `rcov` case (`iv_floor`, review 2026-12-11 VOL-01):
//! kept apart from `mod.rs` to hold that file under the repository's size cap.

use super::*;

/// `rcov` automatic-bandwidth case freezing `RcovCfg::iv_floor`.
pub(super) fn cases() -> Vec<Case> {
    vec![
        // `rcov` with automatic bandwidth and explicit `iv_floor = 0.05`
        // (schema 74, review 2026-12-11 VOL-01): freezes `RcovCfg::iv_floor`.
        case!(
            "rcov_auto",
            "Rcov",
            Rcov,
            Rcov::new(RcovCfg {
                n_features: K,
                kind: RcovKind::Kernel,
                kernel: "parzen".into(),
                bandwidth: None,
                jitter: 2,
                theta: 1.0,
                psd: true,
                block_rows: Some(40),
                max_bandwidth: None,
                preavg_rows: None,
                noise_stride: 1,
                iv_stride: 20,
                iv_floor: Some(rheon_core::RCOV_IV_FLOOR),
            })
            .unwrap(),
            K,
            Targets::None,
            40
        ),
    ]
}
