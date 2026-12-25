//! A bounded solve that stops at the solver's iteration limit is counted, at
//! each place the model makes one. No input is known to reach the real limit,
//! `max(200, 10d)` passes, so these lower it on their own thread
//! ([`crate::qp::MAX_ITER_CAP`]) to one pass. A cold start inside the box,
//! with an optimum outside it, then steps to a bound and stops there.

use super::sweep_af_support_tests::*;
use super::*;
use crate::Constraint;
use crate::qp::MAX_ITER_CAP;

/// The solver's iteration limit on this thread until the guard is dropped,
/// which puts back the one before it, on a failing test too.
struct IterationLimit(Option<usize>);

impl IterationLimit {
    fn of(passes: usize) -> Self {
        Self(MAX_ITER_CAP.replace(Some(passes)))
    }
}

impl Drop for IterationLimit {
    fn drop(&mut self) {
        MAX_ITER_CAP.set(self.0);
    }
}

/// The box on each of the three slopes: narrow enough that the fit of
/// [`rows`] is held by two of its sides or more.
const SIDE: f64 = 0.05;

/// Three features and two targets, with the box of [`SIDE`].
fn boxed(intercept: bool, ridge_scale: bool) -> EwRidgeCfg {
    let mut c = cfg(3, 2);
    c.fit_intercept = intercept;
    c.ridge_scale = ridge_scale;
    c.ridge = if ridge_scale {
        vec![0.7]
    } else {
        vec![0.1, 0.9]
    };
    c.constraint = Some(Constraint {
        lo: vec![-SIDE; 3],
        hi: vec![SIDE; 3],
        sum: None,
    });
    c
}

/// Solves the model from a cold start three times: under the real limit,
/// under a limit of one pass, and under the real limit again. Only the second
/// counts, once for each of its `solves`.
fn counts_each_stopped_solve(mut m: EwRidge, solves: u64) {
    feed(&mut m, &rows(60, 3, 2, 81));
    assert_eq!(m.solve_failures, 0);

    m.beta = None;
    m.solve_fit();
    assert_eq!(m.solve_failures, 0, "under the real limit");
    let fit = m.coefficients().unwrap();
    assert_eq!(fit.len() as u64, solves, "one solve a slot");
    let off = usize::from(m.cfg.fit_intercept);
    for (slot, beta) in fit.iter().enumerate() {
        let held = beta[off..]
            .iter()
            .filter(|b| (b.abs() - SIDE).abs() < 1e-12)
            .count();
        assert!(held >= 2, "slot {slot} is held by {held} sides: {beta:?}");
    }

    m.beta = None;
    {
        let _limit = IterationLimit::of(1);
        m.solve_fit();
    }
    assert_eq!(m.solve_failures, solves, "one failure a stopped solve");
    // A stopped solve keeps the point it reached, which is inside the box.
    let stopped = m.coefficients().unwrap();
    assert!(stopped.iter().flatten().all(|v| v.is_finite()));
    for (slot, beta) in stopped.iter().enumerate() {
        assert!(
            beta[off..].iter().all(|b| b.abs() <= SIDE + 1e-12),
            "slot {slot} stopped outside the box: {beta:?}"
        );
    }

    m.beta = None;
    m.solve_fit();
    assert_eq!(m.solve_failures, solves, "the limit is put back");
}

#[test]
fn a_stopped_centred_solve_is_counted() {
    let m = EwRidge::new(boxed(true, false)).unwrap();
    counts_each_stopped_solve(m, 4);
}

#[test]
fn a_stopped_solve_through_the_origin_is_counted() {
    let m = EwRidge::new(boxed(false, false)).unwrap();
    counts_each_stopped_solve(m, 4);
}

#[test]
fn a_stopped_solve_under_the_sum_scaled_ridge_is_counted() {
    let m = EwRidge::new(boxed(true, true)).unwrap();
    counts_each_stopped_solve(m, 2);
}

#[test]
fn a_stopped_standardized_solve_through_the_origin_under_a_prior_is_counted() {
    let mut c = boxed(false, false);
    c.standardize = true;
    c.prior_weight = Some(2.0);
    let mut m = EwRidge::new(c).unwrap();
    // The dynamic prior is the cold start: zero, inside the box.
    m.set_dynamic_prior_flat(Some(&[0.0; 6]));
    counts_each_stopped_solve(m, 4);
}
