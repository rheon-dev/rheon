//! `ewridge`'s `prior_weight` in a window (PLAN 802): a part of `mod.rs`,
//! kept apart to hold that file under the repository's size cap for a
//! source file.

use super::*;

/// A dynamic prior in a hard window on uneven weights, solved at most every
/// fourth row: each target's rows' mean weight, the same on every snapshot,
/// and in each kept system the size its prior was solved at.
pub(super) fn window() -> Case {
    Case {
        name: "ewridge_prior_window",
        variant: "EwRidge",
        build: || {
            let mut m = EwRidge::new(EwRidgeCfg {
                feature_sets: Vec::new(),
                standardize: true,
                min_weight: 0.0,
                solve_every: 1e9,
                max_rows_between_solves: 4,
                window: Some(15.0),
                window_every: None,
                max_rows_between_snapshots: Some(2),
                prior_weight: Some(3.0),
                prior_include_intercept: true,
                ..ewridge_cfg()
            })
            .unwrap();
            m.set_keep_factor(true);
            m.set_dynamic_prior(Some(vec![vec![0.2, 1.2, -0.6], vec![-0.4, 2.4, -1.1]]))
                .unwrap();
            Box::new(Model::<EwRidge>(m))
        },
        restore: restore::<EwRidge>,
        n_features: K,
        targets: Targets::Linear(2),
        before: 39,
    }
}
