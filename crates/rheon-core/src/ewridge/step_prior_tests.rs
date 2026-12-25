//! A row's dynamic prior and when it makes the fit be solved again.

use super::*;
use crate::{Decay, OnlineModel};

/// Two features and an intercept, a prior worth 5 rows, and a cadence that
/// solves the first row and then none: whatever is solved after it, a prior
/// that came or went had solved.
fn cfg(half_life: f64) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(half_life),
        ridge: vec![0.25],
        feature_sets: vec![],
        standardize: false,
        ridge_scale: false,
        coef_prior: None,
        session_shrink: None,
        long_half_life: None,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1000,
        solve_share: Some(1e12),
        gram_block_rows: 0,
        target_gaps: TargetGaps::OwnRows,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        constraint: None,
        prior_weight: Some(5.0),
        prior_include_intercept: true,
    }
}

const PRIOR: [f64; 3] = [2.0, 0.5, -1.0];
/// No prior for the target: a row whose parent has none.
const NONE: [f64; 3] = [f64::NAN; 3];

/// One row for each prior; whether the fit after each row is another than
/// after the row before.
fn resolved(half_life: f64, priors: &[[f64; 3]]) -> Vec<bool> {
    let mut m = EwRidge::new(cfg(half_life)).unwrap();
    let rows = [([1.0, 2.0], 3.0), ([-1.0, 0.5], 1.0), ([0.5, -2.0], -2.0)];
    let mut last = None;
    let mut out = Vec::new();
    for (i, prior) in priors.iter().enumerate() {
        let (x, y) = rows[i % rows.len()];
        m.set_step_priors_flat(None, Some(prior));
        m.step(&x, &[Some(y)], 1.0, 1.0);
        // Bits, so that a fit not yet identified (NaN) compares as itself.
        let fit: Vec<u64> = m.coefficients().expect("a fit")[0]
            .iter()
            .map(|b| b.to_bits())
            .collect();
        out.push(last.as_ref().is_some_and(|l| *l != fit));
        last = Some(fit);
    }
    out
}

/// With no decay a solve keeps no record of the prior it used, so a row that
/// brings a prior where there was none, or takes it away, has the fit solved
/// again; a row whose prior is there as before leaves the fit to the cadence.
#[test]
fn with_no_decay_a_prior_that_comes_or_goes_is_solved_at_its_row() {
    let off = f64::INFINITY;
    assert_eq!(resolved(off, &[NONE, PRIOR, NONE]), [false, true, true]);
    assert_eq!(resolved(off, &[PRIOR, PRIOR, PRIOR]), [false, false, false]);
    assert_eq!(resolved(off, &[NONE, NONE, NONE]), [false, false, false]);
}

/// Before the first fit there is none to have been solved with or without a
/// prior: a prior that comes leaves the model waiting for its `min_weight`.
#[test]
fn a_prior_that_comes_before_the_first_fit_does_not_solve_early() {
    let mut c = cfg(f64::INFINITY);
    c.min_weight = 10.0;
    let mut m = EwRidge::new(c).unwrap();
    for _ in 0..3 {
        m.set_step_priors_flat(None, Some(&PRIOR));
        m.step(&[1.0, 2.0], &[Some(3.0)], 1.0, 1.0);
        assert!(m.coefficients().is_none(), "{:?}", m.coefficients());
    }
}

/// Whether a fit stands under a prior is told per slot, a target's and one of
/// its two ridges: the target whose rows brought a prior, at both, and the
/// other at neither. A target read from the rows alone stays so when a prior
/// is armed for the next row, and one with no row of its own is read from the
/// prior it is handed.
#[test]
fn each_slot_and_target_says_whether_its_fit_is_under_a_prior() {
    for half_life in [f64::INFINITY, 20.0] {
        let mut c = cfg(half_life);
        c.n_targets = 2;
        c.ridge = vec![0.25, 1.0];
        c.max_rows_between_solves = 1;
        let mut m = EwRidge::new(c.clone()).unwrap();
        #[rustfmt::skip]
        let first_only = [2.0, 0.5, -1.0, f64::NAN, f64::NAN, f64::NAN];
        for i in 0..6 {
            let t = f64::from(i);
            m.set_step_priors_flat(None, Some(&first_only));
            m.step(&[t.sin(), (2.0 * t).cos()], &[Some(t), Some(-t)], 1.0, 1.0);
        }
        let slots: Vec<bool> = (0..4).map(|s| m.fit_under_prior(s)).collect();
        assert_eq!(slots, [true, true, false, false], "{half_life}");
        let both = [2.0, 0.5, -1.0, 2.0, 0.5, -1.0];
        m.set_step_priors_flat(Some(&both), None);
        assert!(m.read_under_prior(0), "{half_life}");
        assert!(!m.read_under_prior(1), "{half_life}");

        let mut cold = EwRidge::new(c).unwrap();
        assert!(!cold.read_under_prior(0), "{half_life}");
        cold.set_step_priors_flat(Some(&both), None);
        assert!(cold.read_under_prior(0), "{half_life}");
        assert!(!cold.fit_under_prior(0), "no fit yet, {half_life}");
    }
}
