//! A target with no prior for a solve is the plain fit: its floor, its empty
//! system and its slots. And the support shares a solve records.

use super::sweep_af_support_tests::*;
use super::*;
use crate::{InflationForm, OnlineModel};

/// A prior spec with no dynamic prior set: every target is the plain fit.
fn prior_spec() -> EwRidgeCfg {
    let mut c = cfg(2, 2);
    c.decay = Decay::Halflife(f64::INFINITY);
    c.prior_weight = Some(1.0);
    c
}

fn fit_of(m: &EwRidge, slot: usize) -> bool {
    m.coefficients()
        .is_some_and(|b| b[slot].iter().all(|v| v.is_finite()))
}

/// With no prior of its own a target waits for a row per unknown, or under
/// the bound for Kish's size of that many: three rows of two features and an
/// intercept, not two.
#[test]
fn a_target_with_no_prior_waits_for_a_row_per_unknown() {
    for bound in [false, true] {
        let mut m = EwRidge::new(prior_spec()).unwrap();
        if bound {
            m.set_inflation_form(InflationForm::Bound);
        }
        let xs: [[f64; 2]; 3] = [[0.5, -0.25], [-1.0, 0.5], [0.25, 1.0]];
        for (i, x) in xs.iter().enumerate() {
            m.step(x, &[Some(x[0] + 1.0), Some(x[1])], 1.0, 1.0);
            assert_eq!(fit_of(&m, 0), i == 2, "bound {bound} row {i}");
            assert_eq!(fit_of(&m, 1), i == 2, "bound {bound} row {i}");
        }
    }
}

/// Under the bound a target whose window has emptied has no fit, however
/// many rows its own count holds.
#[test]
fn an_emptied_window_leaves_a_bound_target_unfit() {
    let mut c = prior_spec();
    c.window = Some(6.0);
    c.target_gaps = TargetGaps::Pairwise;
    let mut m = EwRidge::new(c).unwrap();
    m.set_inflation_form(InflationForm::Bound);
    let mut data = rows(30, 2, 2, 99);
    for r in data.iter_mut().skip(12) {
        r.y[1] = None;
    }
    for (i, r) in data.iter().enumerate() {
        m.step(&r.x, &r.y, 1.0, r.w);
        if i >= 22 {
            assert!(fit_of(&m, 0), "row {i}");
            assert!(!fit_of(&m, 1), "row {i}");
        }
    }
}

/// A target whose window has emptied and that has no prior is left out of
/// the solve: only the target with a prior has a system.
#[test]
fn an_emptied_target_keeps_no_system() {
    let mut c = prior_spec();
    c.window = Some(6.0);
    c.target_gaps = TargetGaps::Pairwise;
    let mut m = EwRidge::new(c).unwrap();
    m.set_inflation_form(InflationForm::Bound);
    m.set_keep_factor(true);
    let mut data = rows(30, 2, 2, 103);
    for r in data.iter_mut().skip(12) {
        r.y[1] = None;
    }
    let prior = [0.5, 0.5, 0.5, f64::NAN, f64::NAN, f64::NAN];
    m.set_dynamic_prior_flat(Some(&prior));
    for (i, r) in data.iter().enumerate() {
        m.step(&r.x, &r.y, 1.0, r.w);
        if i >= 22 {
            assert_eq!(m.ready.systems.as_slice().len(), 1, "row {i}");
        }
    }
}

/// Where `min_weight` only gates the output the floor is 0, and a target no
/// row has reached has an empty system. It has no fit, no solve of it fails,
/// and no other target's slot is touched.
#[test]
fn an_unseen_targets_empty_system_touches_no_other_slot() {
    for ridge in [[0.5, 0.0], [0.0, 0.5]] {
        let mut c = prior_spec();
        c.ridge = ridge.to_vec();
        let mut m = EwRidge::new(c).unwrap();
        m.set_min_weight_output_only(true);
        m.set_keep_factor(true);
        let mut data = rows(8, 2, 2, 100);
        for r in &mut data {
            r.y[1] = None;
        }
        feed(&mut m, &data);
        // The first rows, too few for `ridge = 0`, fail; no later one does.
        let early = m.solve_failures;
        feed(&mut m, &data);
        // Target 0's two ridges, then target 1's.
        assert!(fit_of(&m, 0) && fit_of(&m, 1), "{ridge:?}");
        assert!(!fit_of(&m, 2) && !fit_of(&m, 3), "{ridge:?}");
        let support = m.support_coef().unwrap();
        for slot in [0, 1] {
            assert!(support[slot][1].is_finite(), "{ridge:?} slot {slot}");
        }
        assert_eq!(m.solve_failures, early, "{ridge:?}");
    }
}

/// Targets with rows of their own are solved on systems of their own, and a
/// plain fit under a prior spec reads each one as a plain model does.
#[test]
fn plain_targets_under_a_prior_spec_read_their_own_systems() {
    let mut data = rows(40, 2, 2, 101);
    for (i, r) in data.iter_mut().enumerate() {
        r.y[usize::from(i % 3 == 0)] = None;
    }
    let run = |prior: Option<f64>| {
        let mut c = prior_spec();
        c.prior_weight = prior;
        let mut m = EwRidge::new(c).unwrap();
        m.set_keep_factor(true);
        feed(&mut m, &data);
        let mut out = Vec::new();
        assert!(m.row_error_inflation_with_prior_into(&[0.7, -1.3], 1.0, None, &mut out));
        (m.coefficients().unwrap().to_vec(), out)
    };
    let (with, without) = (run(Some(1.0)), run(None));
    for (a, b) in with.0.iter().flatten().zip(without.0.iter().flatten()) {
        assert_close(*a, *b, 1e-12, "coefficient");
    }
    for (a, b) in with.1.iter().zip(&without.1) {
        assert!(a.is_finite() && *a > 1.0, "{a}");
        assert_close(*a, *b, 1e-12, "inflation");
    }
}

/// A column that never moves has no support: the data says nothing of its
/// slope, which the standardizer drops.
#[test]
fn a_constant_column_has_no_support() {
    let mut c = cfg(2, 1);
    c.standardize = true;
    let mut m = EwRidge::new(c).unwrap();
    for mut r in rows(12, 2, 1, 102) {
        r.x[1] = 3.0;
        feed(&mut m, std::slice::from_ref(&r));
    }
    let support = &m.support_coef().unwrap()[0];
    assert_eq!(support[2], 0.0);
    assert!(support[1] > 0.5 && support[1] <= 1.0, "{support:?}");
}

/// Two equal columns with all but no penalty share one direction: each has
/// half of it, whatever the solve added to its diagonal to stand.
///
/// After sixteen rows of ones the root of 16 is exact, so the second pivot
/// is exactly 0 and the system does not factorize. After seven the rounding
/// of the root leaves every pivot above 0 with three columns, and after
/// eight only where nothing is fused; such a system is refused for its
/// condition, and solved from the same rung.
#[test]
fn equal_columns_share_their_support_whatever_the_rows() {
    for (relative, n) in [true, false]
        .into_iter()
        .flat_map(|r| [7, 8, 16].map(|n| (r, n)))
    {
        let mut c = cfg(2, 1);
        c.decay = Decay::Halflife(f64::INFINITY);
        c.prior_weight = Some(1e-280);
        if relative {
            // Through the origin, each column's penalty its own.
            c.fit_intercept = false;
            c.ridge = vec![1e-280];
        } else {
            // The sum scale with an intercept the prior leaves alone.
            c.ridge_scale = true;
            c.ridge = vec![1e-280];
            c.prior_include_intercept = false;
        }
        let mut m = EwRidge::new(c).unwrap();
        m.set_ridge_relative(relative).unwrap();
        let k = if relative { 2 } else { 3 };
        m.set_dynamic_prior_flat(Some(&vec![0.0; k]));
        let mut before = 0;
        for i in 0..n {
            before = m.solve_failures;
            m.step(&[1.0, 1.0], &[Some(0.5 + f64::from(i % 2))], 1.0, 1.0);
        }
        assert_eq!(m.solve_failures - before, 1, "{relative} {n}: one refusal");
        assert!(!m.ill_conditioned(), "{relative}");
        // Three equal columns, or two, are one direction.
        assert_close(m.ready.edf_at(0), 1.0, 1e-2, &format!("{relative} edf"));
        let support = &m.support_coef().unwrap()[0];
        // The intercept, where it is in the system, is a third of it too.
        let want = 1.0 / k as f64;
        for (i, &s) in support.iter().enumerate().skip(usize::from(!relative)) {
            assert_close(s, want, 1e-2, &format!("{relative} col {i} {support:?}"));
        }
    }
}
