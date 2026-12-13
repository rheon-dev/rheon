//! Diagonal-target shrinkage cases (schema 74): `ew_cov` under Ledoit-Wolf
//! (ordinary and with a far row at `INPUT_BOUND` that exercises per-feature
//! power-of-two scaling in `DiagFourth`), OAS, and fixed intensity, plus
//! `ew_class` under `tied` Ledoit-Wolf and `full` OAS. Kept apart from
//! `cases/mod.rs` to hold that file under the repository's size cap.

use super::*;

pub(super) fn cases() -> Vec<Case> {
    vec![
        case!(
            "ew_cov_lw_diag",
            "EwCovModel",
            EwCovModel,
            EwCovModel::new(EwCovCfg {
                stats: vec![EwCovStat::Var, EwCovStat::Corr, EwCovStat::Shrinkage],
                mahal_quantiles: Vec::new(),
                shrinkage: Some(rheon_core::Shrinkage::LedoitWolfDiag),
                ..ew_cov_cfg()
            })
            .unwrap(),
            3,
            Targets::None,
            40
        ),
        case!(
            "ew_cov_lw_diag_far",
            "EwCovModel",
            EwCovModel,
            EwCovModel::new(EwCovCfg {
                stats: vec![EwCovStat::Var, EwCovStat::Corr, EwCovStat::Shrinkage],
                mahal_quantiles: Vec::new(),
                shrinkage: Some(rheon_core::Shrinkage::LedoitWolfDiag),
                ..ew_cov_cfg()
            })
            .unwrap(),
            3,
            Targets::BoundAt(35),
            40
        ),
        case!(
            "ew_cov_oas_diag",
            "EwCovModel",
            EwCovModel,
            EwCovModel::new(EwCovCfg {
                stats: vec![EwCovStat::Var, EwCovStat::Mahal, EwCovStat::Shrinkage],
                mahal_quantiles: Vec::new(),
                lags: Vec::new(),
                shrinkage: Some(rheon_core::Shrinkage::OasDiag),
                ..ew_cov_cfg()
            })
            .unwrap(),
            3,
            Targets::None,
            40
        ),
        case!(
            "ew_cov_fixed_diag",
            "EwCovModel",
            EwCovModel,
            EwCovModel::new(EwCovCfg {
                stats: vec![EwCovStat::Var, EwCovStat::PartialCorr, EwCovStat::Shrinkage],
                mahal_quantiles: Vec::new(),
                lags: Vec::new(),
                shrinkage: Some(rheon_core::Shrinkage::FixedDiag { intensity: 0.2 }),
                ..ew_cov_cfg()
            })
            .unwrap(),
            3,
            Targets::None,
            40
        ),
        case!(
            "ew_class_tied_lw_diag",
            "EwClass",
            EwClass,
            EwClass::new(EwClassCfg {
                covariance: Covariance::Shared,
                shrinkage: Some(rheon_core::Shrinkage::LedoitWolfDiag),
                ..ew_class_cfg()
            })
            .unwrap(),
            K,
            Targets::Class(3),
            80
        ),
        case!(
            "ew_class_full_oas_diag",
            "EwClass",
            EwClass,
            EwClass::new(EwClassCfg {
                shrinkage: Some(rheon_core::Shrinkage::OasDiag),
                ..ew_class_cfg()
            })
            .unwrap(),
            K,
            Targets::Class(3),
            80
        ),
    ]
}
