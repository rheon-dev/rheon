//! Automatic-bandwidth `rcov` case (`iv_floor`, review 2026-12-11 VOL-01),
//! and its covariance at each row (docs/PLAN.md task 789): kept apart from `mod.rs` to hold that file under the repository's size cap.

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
                spot: None,
            })
            .unwrap(),
            K,
            Targets::None,
            40
        ),
        // `rcov`'s covariance at each row: `lag1` alone, whose state holds
        // the last return and no block, and `plain` beside a block, which
        // pairs none.
        case!(
            "rcov_spot",
            "Rcov",
            Rcov,
            Rcov::new(spot(RcovSpotKind::Lag1, false)).unwrap(),
            K,
            Targets::None,
            40
        ),
        case!(
            "rcov_spot_block",
            "Rcov",
            Rcov,
            Rcov::new(spot(RcovSpotKind::Plain, true)).unwrap(),
            K,
            Targets::None,
            40
        ),
    ]
}

fn spot(kind: RcovSpotKind, block: bool) -> RcovCfg {
    RcovCfg {
        n_features: K,
        kind: RcovKind::Kernel,
        kernel: "parzen".into(),
        bandwidth: block.then_some(3),
        jitter: 2,
        theta: 1.0,
        psd: true,
        block_rows: None,
        max_bandwidth: None,
        preavg_rows: None,
        noise_stride: 1,
        iv_stride: 20,
        iv_floor: None,
        spot: Some(RcovSpotCfg {
            bandwidth: 12.0,
            kind,
            block,
        }),
    }
}
