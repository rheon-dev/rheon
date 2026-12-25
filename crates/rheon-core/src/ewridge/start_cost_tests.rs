//! What a bounded solve pays to choose its start (`qp.rs`, "Where a solve
//! starts"). Whether the answer forgets its start costs an elimination,
//! `k^3 / 3`. It is made only where the answer chooses something, and not
//! where every diagonal entry's own penalties already settle it. Neither
//! shows in the fit, so the eliminations are counted.

use super::*;
use crate::Constraint;
use crate::qp::ELIMINATIONS;

fn cfg(ridge: f64, sum_scale: bool) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Lam(1.0),
        ridge: vec![ridge],
        standardize: false,
        ridge_scale: sum_scale,
        min_weight: 0.0,
        constraint: Some(Constraint {
            lo: vec![-20.0; 2],
            hi: vec![20.0; 2],
            sum: None,
        }),
        prior_weight: None,
        feature_sets: vec![],
        session_shrink: None,
        long_half_life: None,
        coef_prior: None,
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
        prior_include_intercept: true,
    }
}

/// The eliminations of one more solve of a model of 40 rows, features of
/// variance about 1/8, from its earlier fit or from none.
fn eliminations(cfg: EwRidgeCfg, relative: bool, earlier: bool) -> u64 {
    let prior = cfg.prior_weight.map(|_| vec![vec![0.0; 3]]);
    let mut m = EwRidge::new(cfg).unwrap();
    m.set_ridge_relative(relative).unwrap();
    for i in 0..40 {
        if prior.is_some() {
            m.set_dynamic_prior(prior.clone()).unwrap();
        }
        let a = (i as f64 * 0.7).sin() * 0.5;
        let b = (i as f64 * 1.9).cos() * 0.5;
        let d = if i == 0 { 0.0 } else { 1.0 };
        m.step(&[a, b], &[Some(0.9 * a - 0.2 * b)], d, 1.0);
    }
    if prior.is_some() {
        m.set_dynamic_prior(prior).unwrap();
    }
    assert!(m.beta.is_some(), "the premise: it has solved");
    if !earlier {
        m.beta = None;
    }
    let before = ELIMINATIONS.get();
    m.solve();
    ELIMINATIONS.get() - before
}

/// On the sum scale with no earlier fit, only a ridge and a `coef_prior`
/// together leave a start to choose; an earlier fit always does.
#[test]
fn a_sum_scale_solve_asks_of_its_start_only_where_there_is_one_to_choose() {
    for (ridge, prior, earlier, want) in [
        (0.0, false, false, 0),
        (0.0, true, false, 0),
        (1e-9, false, false, 0),
        (1e-9, true, false, 1),
        (0.0, false, true, 1),
    ] {
        let mut c = cfg(ridge, true);
        c.coef_prior = prior.then(|| vec![vec![0.0, 0.3, -0.1]]);
        assert_eq!(
            eliminations(c, false, earlier),
            want,
            "ridge {ridge}, prior {prior}, earlier fit {earlier}"
        );
    }
}

/// With a prior, a feature's ridge and prior are weighed together, each
/// against that feature's own diagonal entry: where their sum is a visible
/// share of every one, no elimination is made.
#[test]
fn a_solve_with_a_prior_eliminates_only_where_the_penalties_do_not_settle_it() {
    for (ridge, tau, relative, want) in [
        // The prior outweighs the ridge, 10 rows to 4.
        (0.1, 10.0, false, 0),
        // The features' relative ridges alone: the intercept has none.
        (1e-2, 1e-6, true, 0),
        // Both lost beside the rows.
        (1e-9, 1e-9, false, 1),
    ] {
        let mut c = cfg(ridge, false);
        c.prior_weight = Some(tau);
        assert_eq!(
            eliminations(c, relative, true),
            want,
            "ridge {ridge}, prior weight {tau}, relative {relative}"
        );
    }
}
