//! A windowed `ew_cov`'s components: when a read refreshes them, and when
//! a read differs from the model.

use super::*;
use crate::{Decay, OnlineModel, Stamp};

fn model_cfg(k: usize) -> EwCovCfg {
    EwCovCfg {
        bias: true,
        n_features: k,
        decay: Decay::Halflife(f64::INFINITY),
        stats: vec![EwCovStat::Mean],
        min_weight: 0.0,
        precision_prior: None,
        mahal_quantiles: Vec::new(),
        pca: 0,
        pca_every: 0.0,
        max_rows_between_pca: u32::MAX,
        lags: Vec::new(),
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        shrinkage: None,
    }
}

/// A windowed model with one component, fed rows one clock unit apart, the
/// first at clock 0.
fn windowed_pca() -> EwCovModel {
    let mut cfg = model_cfg(2);
    cfg.window = Some(3.0);
    cfg.pca = 1;
    cfg.max_rows_between_pca = 1;
    let mut m = EwCovModel::new(cfg).unwrap();
    for t in 0..5 {
        m.stamp_next(Stamp::from(f64::from(t)));
        let x = [f64::from(t), f64::from(t * t % 3)];
        m.step(&x, &[], if t == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    m
}

fn age_of(m: &EwCovModel) -> Option<FitAge> {
    m.win.as_ref().unwrap().fit_age
}

fn with_age(m: &EwCovModel, age: Option<FitAge>) -> EwCovModel {
    let mut m = m.clone();
    m.win.as_mut().unwrap().fit_age = age;
    m
}

/// A learned row that refreshed nothing leaves the components a read
/// refreshed behind the rows learned, and leaves a due refresh due.
#[test]
fn a_learned_row_ages_the_current_components_alone() {
    let m = windowed_pca();
    for (before, after) in [
        (Some(FitAge::Current), None),
        (Some(FitAge::Due), Some(FitAge::Due)),
        (None, None),
    ] {
        let mut c = with_age(&m, before);
        c.learned_without_refresh();
        assert_eq!(age_of(&c), after, "{before:?}");
    }
}

/// A read settles the components where a refresh is due, or current ones
/// where the window moved, and leaves the rest.
#[test]
fn a_read_refreshes_what_is_due_or_moved() {
    let m = windowed_pca();
    for (age, moved, refreshed) in [
        (Some(FitAge::Due), false, true),
        (Some(FitAge::Current), true, true),
        (Some(FitAge::Current), false, false),
        (None, true, false),
    ] {
        let mut c = with_age(&m, age);
        c.pca = None;
        c.settle_fit(moved);
        assert_eq!(c.pca.is_some(), refreshed, "{age:?} {moved}");
    }
    // Without a component there is nothing to settle.
    let mut c = with_age(&m, Some(FitAge::Due));
    c.cfg.pca = 0;
    c.settle_fit(true);
    assert_eq!(age_of(&c), Some(FitAge::Due));
}

/// A read differs from the model where the window moves or a refresh is due
/// with components asked for, and a solved copy is made of a due one alone.
#[test]
fn a_due_refresh_makes_the_read_differ() {
    let m = windowed_pca();
    let now = Stamp::from(4.0);
    let due = with_age(&m, Some(FitAge::Due));
    assert!(!with_age(&m, None).read_differs_at(now));
    assert!(due.read_differs_at(now));
    let mut none = due.clone();
    none.cfg.pca = 0;
    assert!(!none.read_differs_at(now));
    assert!(with_age(&m, None).read_differs_at(Stamp::from(100.0)));

    assert!(due.solved_copy().is_some());
    let solved = due.copy_solved().expect("a due refresh");
    assert_eq!(age_of(&solved), Some(FitAge::Current));
    assert!(solved.pca.is_some());
    assert!(with_age(&m, Some(FitAge::Current)).copy_solved().is_none());
    assert!(with_age(&m, None).copy_solved().is_none());
    assert!(none.copy_solved().is_none());
    // A model with no window keeps nothing to solve.
    let plain = EwCovModel::new(model_cfg(1)).unwrap();
    assert!(plain.copy_solved().is_none());
}

/// A key holds only for a read that differs and is cut where the key's was.
#[test]
fn a_key_holds_for_its_own_cut_alone() {
    let m = windowed_pca();
    let near = m.cut_key(Stamp::from(5.5)).expect("the window moves");
    assert!(m.cut_key_holds(Stamp::from(5.5), &near));
    let far = Stamp::from(100.0);
    assert!(m.read_differs_at(far));
    assert!(!m.cut_key_holds(far, &near));
}
