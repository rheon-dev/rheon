//! Core state fixture case for adaptive per-feature QO bucket radius
//! (`radius = None`) on `HoeffdingTreeRegressor`. Kept apart from
//! `cases/mod.rs` to hold that file under the repository's source-size cap.

use super::*;

pub(super) fn case() -> Case {
    Case {
        name: "hoeffding_tree_regressor_adaptive_radius",
        variant: "HoeffdingTreeRegressor",
        build: || {
            Box::new(Model::<HoeffdingTreeRegressor>(
                HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
                    radius: None,
                    leaf_prediction: rheon_core::RegLeafPrediction::Mean,
                    ..hoeffding_tree_regressor_cfg(None)
                })
                .unwrap(),
            ))
        },
        restore: restore::<HoeffdingTreeRegressor>,
        n_features: K,
        targets: Targets::Linear(2),
        before: 100,
    }
}
