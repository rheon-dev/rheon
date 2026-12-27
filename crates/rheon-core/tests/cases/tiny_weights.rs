//! An `EwCov` and an `EwCovDiag` on weights whose squares are not doubles
//! (schema 76): each `q_sum` as `[q, s]`, the square's power of four beside
//! it. `ew_cov` keeps the whole matrix, `ew_class`'s diagonal shape one
//! `EwCovDiag` a class. `the_kish_sums_exponents_are_written` holds the form
//! present.

use super::*;

fn cov() -> EwCovCfg {
    EwCovCfg {
        min_weight: 0.0,
        ..ew_cov_cfg()
    }
}

pub(super) fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "ew_cov_tiny_weights",
            variant: "EwCovModel",
            build: || Box::new(TinyWeights(EwCovModel::new(cov()).unwrap())),
            restore: restore_tiny::<EwCovModel>,
            n_features: 3,
            targets: Targets::None,
            before: 40,
        },
        Case {
            name: "ew_class_diag_tiny_weights",
            variant: "EwClass",
            build: || {
                Box::new(TinyWeights(
                    EwClass::new(EwClassCfg {
                        covariance: Covariance::Diagonal,
                        min_weight: 0.0,
                        ..ew_class_cfg()
                    })
                    .unwrap(),
                ))
            },
            restore: restore_tiny::<EwClass>,
            n_features: K,
            targets: Targets::Class(3),
            before: 40,
        },
    ]
}
