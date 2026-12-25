//! The noise gate's reads: a cold target's own slots, and the per-target
//! floors at their edge.

use super::*;

fn cfg(n_targets: usize) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: 1,
        n_targets,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        ridge: vec![0.1, 1.0],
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
        prior_weight: Some(3.0),
        prior_include_intercept: true,
    }
}

/// A target with no weight and a parent's prior predicts from it alone, with
/// no estimation variance of its own: 1 in each of its own slots, one per
/// ridge, and the targets with rows keep theirs.
#[test]
fn a_cold_target_reads_one_in_each_of_its_own_slots() {
    let mut m = EwRidge::new(cfg(2)).unwrap();
    m.set_dynamic_prior(Some(vec![vec![0.5, 2.0]; 2])).unwrap();
    for i in 0..12 {
        let x = (i % 5) as f64 - 2.0;
        m.step(
            &[x],
            &[Some(1.0 + x + (i % 3) as f64 * 0.1), None],
            1.0,
            1.0,
        );
    }
    let mut out = Vec::new();
    assert!(m.inflation_with_prior_into(None, &mut out, f64::INFINITY));
    assert_eq!(out.len(), 4);
    assert_eq!(&out[2..], &[1.0, 1.0], "{out:?}");
    assert!(
        out[..2].iter().all(|&v| v > 1.0 && v.is_finite()),
        "{out:?}"
    );
}

/// A floor equal to a target's weight is met.
#[test]
fn a_floor_at_a_targets_weight_is_not_above_it() {
    let mut m = EwRidge::new(cfg(2)).unwrap();
    for i in 0..4 {
        m.step(&[i as f64], &[Some(1.0), Some(2.0)], 1.0, 0.5);
    }
    assert!(!m.all_targets_below(&[2.0, 3.0]));
    assert!(!m.all_targets_below(&[3.0, 2.0]));
    assert!(m.all_targets_below(&[2.5, 2.5]));
}
