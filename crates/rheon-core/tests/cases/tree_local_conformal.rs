//! Core state fixture case for locally scaled normalized conformal intervals
//! (`leaf_interval_kind = Conformal`, `leaf_conformal_window_rows`) on
//! `HoeffdingTreeRegressor`. Kept apart from `cases/mod.rs` to hold that file
//! under the repository's source-size cap.

use super::*;

pub(super) fn case() -> Case {
    Case {
        name: "hoeffding_tree_regressor_local_conformal",
        variant: "HoeffdingTreeRegressor",
        build: || {
            Box::new(Model::<HoeffdingTreeRegressor>(
                HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
                    leaf_prediction: rheon_core::RegLeafPrediction::Adaptive,
                    leaf_interval: vec![0.5, 0.9],
                    leaf_interval_kind: rheon_core::LeafIntervalKind::Conformal,
                    leaf_conformal_window_rows: Some(64),
                    ..hoeffding_tree_regressor_cfg(None)
                })
                .unwrap(),
            ))
        },
        restore: restore::<HoeffdingTreeRegressor>,
        n_features: K,
        targets: Targets::Linear(2),
        before: 200,
    }
}
