//! Saved states: what a fit's lists must be to load, the settled scratch,
//! the copies a read is made in, and the schedule of a warming model.

use super::readiness::{KeptSpare, Pending, Spare};
use super::sweep_af_support_tests::*;
use super::*;
use crate::{InflationForm, OnlineModel};

fn loads(m: &EwRidge) -> bool {
    EwRidge::restore(&m.state()).is_ok()
}

fn fitted(c: EwRidgeCfg) -> EwRidge {
    let (k, t) = (c.n_features, c.n_targets);
    let mut m = EwRidge::new(c).unwrap();
    feed(&mut m, &rows(20, k, t, 41));
    m
}

/// A kept system names columns of the model, and its intercept's share is a
/// share.
#[test]
fn a_damaged_kept_system_is_refused() {
    let mut m = EwRidge::new(cfg(2, 1)).unwrap();
    m.set_keep_factor(true);
    feed(&mut m, &rows(10, 2, 1, 42));
    assert!(loads(&m));
    let spoiled = |spoil: fn(&mut super::readiness::System)| {
        let mut bad = m.clone();
        spoil(bad.ready.systems.vec_mut()[0].as_mut().unwrap());
        loads(&bad)
    };
    assert!(spoiled(|s| s.intercept_weight = Some(0.5)));
    assert!(!spoiled(|s| s.intercept_weight = Some(2.0)));
    assert!(!spoiled(|s| s.intercept_weight = Some(f64::NAN)));
    // `k_total` is 3: slots 0, 1 and 2.
    assert!(!spoiled(|s| s.z[0] = 3));
    assert!(spoiled(|s| s.z[0] = 2));
}

/// An evidence model loads with a slot per target and set, each of its
/// shape, before its first solve and after.
#[test]
fn an_evidence_models_slots_are_checked() {
    let mut c = cfg(2, 2);
    c.ridge = vec![0.0];
    c.evidence = Some(EvidenceCfg::ml2());
    assert!(loads(&EwRidge::new(c.clone()).unwrap()));
    let m = fitted(c);
    assert!(loads(&m));
    let mut short = m.clone();
    short.evidence.as_mut().unwrap().slots.pop();
    assert!(!loads(&short), "a slot short");
    let mut bad = m.clone();
    let slot = bad.evidence.as_mut().unwrap().slots[1].as_mut().unwrap();
    slot.lambda = -1.0;
    assert!(!loads(&bad), "a slot of the wrong shape");
}

/// A dynamic prior without `prior_weight`, a fit's age on a model that
/// solves as it learns, and a window the spec does not have are each
/// refused on their own.
#[test]
fn a_state_the_spec_cannot_hold_is_refused() {
    let plain = fitted(cfg(2, 1));
    assert!(loads(&plain));
    let mut prior = plain.clone();
    prior.dynamic_prior = Some(Box::new(Fit(vec![vec![0.0; 3]])));
    assert!(!loads(&prior), "a prior with no prior_weight");

    let mut aged = plain.clone();
    aged.fit_age = Some(crate::FitAge::Current);
    assert!(!loads(&aged), "an age on a model that does not defer");

    let mut c = cfg(2, 1);
    c.window = Some(5.0);
    let windowed = fitted(c);
    assert!(loads(&windowed));
    let mut unringed = windowed.clone();
    unringed.win = None;
    unringed.fit_age = None;
    assert!(!loads(&unringed), "a window with no ring");
}

/// A loaded model builds its row on the heap only where it is wide and has
/// an intercept.
#[test]
fn a_loaded_model_sizes_its_row_buffer() {
    for (k, intercept, len) in [
        (STACK_Z + 4, true, STACK_Z + 5),
        (STACK_Z + 4, false, 0),
        (3, true, 0),
    ] {
        let mut c = cfg(k, 1);
        c.fit_intercept = intercept;
        let back = EwRidge::restore(&EwRidge::new(c).unwrap().state()).unwrap();
        assert_eq!(back.zbuf.len(), len, "{k} {intercept}");
    }
}

/// `prior_include_intercept = false` alone is saved, and a model with each
/// optional part it may hold saves and loads it.
#[test]
fn every_optional_part_survives_the_bytes() {
    let mut c = cfg(2, 1);
    c.prior_include_intercept = false;
    let bytes = rmp_serde::to_vec_named(&c).unwrap();
    let back: EwRidgeCfg = rmp_serde::from_slice(&bytes).unwrap();
    assert!(!back.prior_include_intercept);

    let mut c = cfg(2, 1);
    c.window = Some(5.0);
    let mut m = EwRidge::new(c).unwrap();
    m.set_identify_limit(Some(1e6));
    feed(&mut m, &rows(10, 2, 1, 43));
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    let state: State = rmp_serde::from_slice(&bytes).unwrap();
    let back = EwRidge::restore(&state).unwrap();
    assert_eq!(back.identify_limit, Some(1e6));
    assert_eq!(rmp_serde::to_vec_named(&back.state()).unwrap(), bytes);
}

/// `evidence` refuses a prior weight and a penalized-out intercept, each on
/// its own.
#[test]
fn evidence_refuses_each_prior_setting() {
    let base = || {
        let mut c = cfg(2, 1);
        c.ridge = vec![0.0];
        c.evidence = Some(EvidenceCfg::ml2());
        c
    };
    assert!(EwRidge::new(base()).is_ok());
    let mut weight = base();
    weight.prior_weight = Some(1.0);
    assert!(EwRidge::new(weight).is_err());
    let mut intercept = base();
    intercept.prior_include_intercept = false;
    assert!(EwRidge::new(intercept).is_err());
}

/// Settling takes every pending share and hands the working space and the
/// pending shells to the thread, whichever of them the model holds.
#[test]
fn settling_leaves_no_scratch_of_any_kind() {
    let solved = || {
        let m = fitted(cfg(2, 1));
        assert!(m.ready.has_pending());
        m
    };
    let settled = |mut m: EwRidge| {
        m.settle_readiness();
        assert!(!m.ready.has_pending(), "pending");
        assert!(m.factors.work.is_none(), "working space");
        assert!(!m.ready.spare.is_some(), "shells");
        m
    };
    let mut bare = solved();
    bare.factors.work = None;
    bare.ready.spare = KeptSpare(None);
    let quiet = settled(bare);

    let mut with_work = quiet.clone();
    with_work.factors.work = Some(Default::default());
    settled(with_work);
    let mut with_shells = quiet.clone();
    let shell = Arc::new(Pending::hollow());
    with_shells.ready.spare = KeptSpare(Some(Box::new(Spare(vec![shell]))));
    settled(with_shells);
}

/// Factors cloned into another model's are the source's.
#[test]
fn factors_cloned_over_others_are_the_sources() {
    let keeping = |k: usize| {
        let mut c = cfg(k, 1);
        c.ridge = vec![0.1, 1.0];
        let mut m = EwRidge::new(c).unwrap();
        m.set_keep_factor(true);
        feed(&mut m, &rows(10, k, 1, 44));
        m
    };
    let (two, four) = (keeping(2), keeping(4));
    let orders = |f: &Factors| -> Vec<Option<usize>> {
        f.kept_slice()
            .iter()
            .map(|s| s.as_ref().map(SpdFactor::order))
            .collect()
    };
    assert_ne!(orders(&two.factors), orders(&four.factors));
    for mut into in [Factors::default(), two.factors.clone()] {
        into.clone_from(&four.factors);
        assert_eq!(orders(&into), orders(&four.factors));
        into.clone_from(&Factors::default());
        assert!(into.kept_slice().is_empty());
    }
    let mut kept = two.factors.kept.clone().unwrap();
    kept.clone_from(four.factors.kept.as_ref().unwrap());
    assert_eq!(kept.kept.len(), 2);
    assert_eq!(
        kept.kept[0].as_ref().map(SpdFactor::order),
        orders(&four.factors)[0]
    );
}

/// Only a model whose solves wait for a read holds a step's settle back.
#[test]
fn a_held_settle_is_only_a_deferring_models() {
    let mut plain = EwRidge::new(cfg(2, 1)).unwrap();
    plain.hold_settle();
    assert!(!plain.settle_held.0);
    let mut c = cfg(2, 1);
    c.window = Some(5.0);
    let mut windowed = EwRidge::new(c).unwrap();
    windowed.hold_settle();
    assert!(windowed.settle_held.0);
}

/// A window a heavy row has left holds its light rows alone: each target's
/// size is the count of them, their weights being one.
#[test]
fn a_size_after_a_heavy_row_has_left_is_the_windows_count() {
    let mut c = cfg(1, 2);
    // All but no decay, so the rows inside are of one weight.
    c.decay = Decay::Halflife(1e12);
    c.target_gaps = TargetGaps::Pairwise;
    c.window = Some(6.0);
    let mut m = EwRidge::new(c).unwrap();
    for i in 0..16 {
        let x = f64::from(i % 3);
        let w = if i == 0 { 1e11 } else { 2.0 };
        m.step(&[x], &[Some(x), Some(-x)], f64::from(u8::from(i > 0)), w);
    }
    let (mut sizes, wj) = (Vec::new(), m.target_weights());
    m.pairwise_sizes_into(&mut sizes);
    for t in 0..2 {
        let rows = (wj[t] / 2.0).round();
        assert!(rows >= 3.0, "{}", wj[t]);
        // Their 1e-11 of decay a row is in the size too.
        assert!((sizes[t].unwrap() - rows).abs() < 1e-9, "{:?}", sizes[t]);
    }
}

/// Under the bound a target that joins after the first period is first
/// solved on the row its own size reaches a row per coefficient, not before,
/// and not at the cadence's next solve.
#[test]
fn a_late_targets_first_solve_is_at_its_own_third_row() {
    let mut c = cfg(2, 2);
    c.decay = Decay::Halflife(f64::INFINITY);
    c.solve_every = 1e9;
    c.max_rows_between_solves = 10;
    let mut m = EwRidge::new(c).unwrap();
    m.set_inflation_form(InflationForm::Bound);
    let mut s = 45u64;
    let mut before = Vec::new();
    for i in 0..29 {
        let x = [lcg(&mut s), lcg(&mut s)];
        let y = [Some(lcg(&mut s)), (i >= 24).then(|| lcg(&mut s))];
        let solves = m.solves();
        m.step(&x, &y, f64::from(u8::from(i > 0)), 1.0);
        let fit = |m: &EwRidge| {
            m.coefficients()
                .is_some_and(|b| b[1].iter().all(|v| v.is_finite()))
        };
        match i {
            23 => before = m.coefficients().unwrap()[0].clone(),
            24 | 25 => {
                assert!(!fit(&m), "row {i}");
                assert_eq!(m.solves(), solves, "row {i}");
                assert_eq!(m.coefficients().unwrap()[0], before, "row {i}");
            }
            26 => assert!(fit(&m), "its third row"),
            _ => {}
        }
    }
}

/// A model given its first period by share leaves it at its first solve the
/// explicit cadence brings due, run or passed unread, and at no solve a
/// share brings due.
#[test]
fn the_first_period_ends_at_the_first_explicit_solve() {
    for (bound, rows_cap, ends) in [(true, 1, true), (false, 1, true), (false, 1000, false)] {
        let mut c = cfg(2, 1);
        c.solve_every = 1e9;
        c.max_rows_between_solves = rows_cap;
        c.min_weight = 50.0;
        let mut m = EwRidge::new(c).unwrap();
        if bound {
            m.set_inflation_form(InflationForm::Bound);
        }
        m.set_first_period_by_share(true);
        assert!(m.in_first_period());
        for r in rows(3, 2, 1, 46) {
            m.step(&r.x, &r.y, 1.0, 1.0);
        }
        assert_eq!(!m.in_first_period(), ends, "{bound} {rows_cap}");
    }
}
