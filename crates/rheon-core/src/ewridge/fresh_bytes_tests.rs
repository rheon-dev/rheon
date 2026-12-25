//! What a fresh model says its first solve will add to its state
//! ([`OnlineModel::unsolved_fit_bytes`]): a caller sizes it against a cap by
//! its state plus that, so the count must cover what the first row adds. Once
//! it has solved, the solve's part is in the state and all that is still to
//! come is the targets' powers of 4, which a row writes only where a square
//! needs one.

use super::{EwRidge, EwRidgeCfg};
use crate::encoded_len::encoded_len_bound;
use crate::{Decay, OnlineModel, TargetGaps};

fn cfg(n_targets: usize, ridge: Vec<f64>) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: 4,
        n_targets,
        fit_intercept: true,
        decay: Decay::Halflife(50.0),
        ridge,
        feature_sets: vec![],
        standardize: false,
        ridge_scale: false,
        coef_prior: None,
        session_shrink: None,
        long_half_life: None,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        gram_block_rows: 0,
        target_gaps: TargetGaps::OwnRows,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        constraint: None,
        prior_weight: None,
        prior_include_intercept: true,
    }
}

/// The state's bytes before a row and after one, as the compact encoding
/// counts them at most: the difference is what the first solve added, and the
/// count said before covers it. A solved model has only the powers left to
/// write, one integer a target.
#[test]
fn a_fresh_models_count_covers_what_its_first_row_adds() {
    for (targets, ridge) in [(1, vec![0.1]), (3, vec![0.1, 1.0])] {
        let mut m = EwRidge::new(cfg(targets, ridge)).unwrap();
        let fresh = encoded_len_bound(&m);
        let said = OnlineModel::unsolved_fit_bytes(&m);
        let y = vec![Some(1.5); targets];
        m.step(&[0.3, -0.7, 1.1, 0.4], &y, 1.0, 1.0);
        assert!(m.coefficients().is_some(), "the premise: it has solved");
        let added = encoded_len_bound(&m) - fresh;
        assert!(added > 1, "the premise: the first row adds bytes: {added}");
        assert!(
            said >= added,
            "{targets} targets: said {said}, the first row added {added}"
        );
        assert_eq!(
            OnlineModel::unsolved_fit_bytes(&m),
            encoded_len_bound(&vec![1i32; targets]),
            "{targets} targets"
        );
    }
}
