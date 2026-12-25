//! Which start a bounded solve on the sum scale takes, read from how many
//! active-set steps it needs: from the solution itself it needs one, and from
//! zero, with a bound that holds at the solution, more. The rule is the
//! module docs' ("Where a solve starts" in `qp.rs`): an earlier fit where the
//! rows are well conditioned, else the centre of the penalty, else zero.

use super::*;
use crate::Constraint;
use crate::qp::MAX_ITER_CAP;

/// The first slope is held to 0.4, under the 0.9 the rows are built on.
fn empty(intercept: bool, ridge: f64, coef_prior: Option<Vec<f64>>) -> EwRidge {
    EwRidge::new(EwRidgeCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: intercept,
        decay: Decay::Halflife(20.0),
        ridge: vec![ridge],
        standardize: false,
        ridge_scale: true,
        min_weight: 0.0,
        constraint: Some(Constraint {
            lo: vec![f64::NEG_INFINITY, -20.0],
            hi: vec![0.4, 20.0],
            sum: None,
        }),
        prior_weight: None,
        feature_sets: vec![],
        session_shrink: None,
        long_half_life: None,
        coef_prior: coef_prior.map(|c| vec![c]),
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
    })
    .unwrap()
}

/// [`empty`] after 60 rows, `y = 0.9 a - 0.2 b`.
fn model(intercept: bool, ridge: f64, coef_prior: Option<Vec<f64>>) -> EwRidge {
    let mut m = empty(intercept, ridge, coef_prior);
    for i in 0..60 {
        let a = (i as f64 * 0.7).sin() * 0.5;
        let b = (i as f64 * 1.9).cos() * 0.5;
        let y = 0.9 * a - 0.2 * b;
        let d = if i == 0 { 0.0 } else { 1.0 };
        m.step(&[a, b], &[Some(y)], d, 1.0);
    }
    m
}

/// The solution of `m`, solved from no earlier fit.
fn solution(m: &EwRidge) -> Vec<f64> {
    let mut m = m.clone();
    m.beta = None;
    m.solve();
    m.coefficients().unwrap()[0].clone()
}

/// The solves of `m` from `start` that did not finish in one step.
fn unfinished(m: &EwRidge, start: Option<Vec<f64>>) -> u64 {
    let mut m = m.clone();
    m.beta = start.map(|b| crate::model::Fit(vec![b]));
    let before = m.solve_failures;
    MAX_ITER_CAP.set(Some(1));
    m.solve();
    MAX_ITER_CAP.set(None);
    m.solve_failures - before
}

/// With no `coef_prior`, an earlier fit is the start: from the solution one
/// step ends it, from zero it does not.
#[test]
fn a_well_conditioned_solve_starts_from_the_earlier_fit() {
    for intercept in [false, true] {
        for ridge in [0.0, 1e-9] {
            let m = model(intercept, ridge, None);
            let s = solution(&m);
            assert_eq!(s[usize::from(intercept)], 0.4, "the bound holds");
            assert_eq!(unfinished(&m, Some(s.clone())), 0, "{intercept} {ridge}");
            assert_eq!(unfinished(&m, None), 1, "{intercept} {ridge}");
        }
    }
}

/// With no earlier fit a well conditioned solve starts from zero, even where
/// the penalty's centre is the solution itself, and a fit of zeros is a start
/// like any other.
#[test]
fn a_well_conditioned_solve_with_no_earlier_fit_starts_from_zero() {
    for intercept in [false, true] {
        let s = solution(&model(intercept, 1e-9, None));
        let m = model(intercept, 1e-9, Some(s.clone()));
        let t = solution(&m);
        assert_eq!(t[usize::from(intercept)], 0.4, "the bound holds");
        assert_eq!(unfinished(&m, None), 1, "{intercept}");
        assert_eq!(unfinished(&m, Some(t)), 0, "{intercept}");
        let zeros = vec![0.0; s.len()];
        assert_eq!(unfinished(&m, Some(zeros)), 1, "{intercept}");
    }
}

/// A ridge too small to see beside the rows is still a ridge: equal columns
/// with one are counted as often on the sum scale as on the mean, where a
/// solve is counted once for what the solver says of it, and with no ridge
/// once more as the rows do not decide it.
#[test]
fn equal_columns_under_the_smallest_ridge_count_as_on_the_mean_scale() {
    for intercept in [false, true] {
        let failures = |sum: bool, ridge: f64| {
            let mut c = (*empty(intercept, ridge, None).cfg).clone();
            c.ridge_scale = sum;
            let mut m = EwRidge::new(c).unwrap();
            for i in 0..40 {
                let a = (i as f64 * 0.7).sin() * 0.5;
                m.step(&[a, a], &[Some(0.3 * a)], 1.0, 1.0);
            }
            m.solve_failures
        };
        let tiny = failures(true, 1e-30);
        assert_eq!(tiny, 39, "{intercept}: one a solve");
        assert_eq!(tiny, failures(false, 1e-30), "{intercept}");
        assert!(failures(true, 0.0) >= tiny + 39, "{intercept}");
    }
}

/// With no ridge a `coef_prior` pulls nothing, so the split between equal
/// columns is the start from zero: even, not the prior's.
#[test]
fn a_coef_prior_with_no_ridge_splits_nothing() {
    for intercept in [false, true] {
        let skip = usize::from(!intercept);
        let prior = [0.0, 0.3, -0.1][skip..].to_vec();
        let mut m = empty(intercept, 0.0, Some(prior));
        for i in 0..40 {
            let a = (i as f64 * 0.7).sin() * 0.5;
            m.step(&[a, a], &[Some(0.3 * a)], 1.0, 1.0);
        }
        let b = m.coefficients().unwrap()[0].clone();
        let at = usize::from(intercept);
        assert!((b[at] - b[at + 1]).abs() < 1e-9, "{intercept}: {b:?}");
    }
}
