//! The regressor forest's split bound and split schedule, its leaves' squared
//! weights, and what a saved tree is refused for.

use super::*;
use crate::{OnlineModel, SplitMix64};

fn cfg() -> ArfRegressorCfg {
    ArfRegressorCfg {
        n_features: 2,
        n_models: 1,
        max_features: ArfMaxFeatures::All,
        adwin_delta: None,
        warning_delta: None,
        ..Default::default()
    }
}

/// A tree over two features of which the second repeats the first, and after
/// each row the root leaf's last attempted weight and its weight.
fn twins(c: &ArfRegressorCfg, rows: usize, w: f64) -> (ArfRegTree, Vec<(f64, f64)>) {
    let stream = c.draw_stream();
    let mut seq = 0;
    let mut tree = ArfRegTree::new(c, stream, 0, &mut seq);
    let mut g = SplitMix64::new(5);
    let mut schedule = Vec::new();
    for _ in 0..rows {
        let v = g.uniform() * 4.0;
        let y = if v < 2.0 { 0.0 } else { 1.0 } + 0.1 * g.uniform();
        tree.learn(&[v, v], y, w, w * w, u64::MAX, c, stream, 0, &mut seq);
        let lf = &tree.leaves[0];
        schedule.push((lf.last_split_attempt, lf.stats.n));
    }
    (tree, schedule)
}

/// Without the pre-prune, two features that repeat each other tie for the
/// best merit, so the leaf splits exactly where `tau` is above the Hoeffding
/// bound `sqrt(ln(1/delta) / 2n)` at the weight of the two sides.
#[test]
fn a_tie_is_split_where_tau_is_above_the_bound() {
    let eps = (100f64.ln() / 200.0).sqrt();
    for (tau, splits) in [(eps * 1.01, 1), (eps * 0.99, 0)] {
        let c = ArfRegressorCfg {
            grace_period: 100.0,
            delta: 0.01,
            tau,
            merit_preprune: false,
            ..cfg()
        };
        assert_eq!(twins(&c, 100, 1.0).0.branches.len(), splits, "tau {tau}");
    }
}

#[test]
fn without_the_pre_prune_an_attempt_comes_each_grace_period() {
    let c = ArfRegressorCfg {
        grace_period: 30.0,
        tau: 0.0,
        merit_preprune: false,
        ..cfg()
    };
    let (tree, schedule) = twins(&c, 65, 1.0);
    assert_eq!(tree.branches.len(), 0);
    for (i, &(last, n)) in schedule.iter().enumerate() {
        let want = ((i + 1) / 30 * 30) as f64;
        assert_eq!((last, n), (want, (i + 1) as f64), "row {i}");
    }
}

/// Under the pre-prune an attempt that splits nothing is noted at the weight
/// it was made at, and the leaf keeps its rows' squared weights.
#[test]
fn an_attempt_that_splits_nothing_is_noted() {
    let c = ArfRegressorCfg {
        grace_period: 30.0,
        tau: 0.0,
        ..cfg()
    };
    let (tree, schedule) = twins(&c, 40, 2.0);
    assert_eq!(tree.branches.len(), 0);
    let &(last, n) = schedule.last().unwrap();
    assert_eq!(n, 80.0);
    assert!(last > 0.0 && last <= n, "{last}");
    assert_eq!(tree.leaves[0].stats_w2, 160.0);
}

#[test]
fn a_tree_its_settings_could_not_write_is_refused() {
    let c = ArfRegressorCfg {
        grace_period: 1e18,
        ..cfg()
    };
    let stream = c.draw_stream();
    let mut seq = 0;
    // No row yet: no weight and no squared weight.
    assert!(ArfRegTree::new(&c, stream, 0, &mut seq).has_shape(&c));
    let tree = twins(&c, 10, 1.0).0;
    assert!(tree.has_shape(&c));
    let damaged = |edit: &dyn Fn(&mut ArfRegLeaf)| {
        let mut t = tree.clone();
        edit(&mut t.leaves[0]);
        !t.has_shape(&c)
    };
    assert!(damaged(&|l| l.stats.mean = f64::NAN));
    assert!(damaged(&|l| l.stats_w2 = 0.0));
    assert!(damaged(&|l| l.stats_w2 = f64::INFINITY));
    let mut fresh = ArfRegTree::new(&c, stream, 0, &mut seq);
    fresh.leaves[0].stats_w2 = 1.0;
    assert!(!fresh.has_shape(&c));
}

#[test]
fn a_forest_that_just_fits_its_cap_is_built() {
    let mut c = cfg();
    let need = c.min_state_bytes();
    c.max_state_bytes = Some(need);
    c.validate().unwrap();
    c.max_state_bytes = Some(need - 1);
    assert!(c.validate().is_err());
}

#[test]
fn each_target_reports_its_own_weight() {
    let mut m = ArfRegressor::new(ArfRegressorCfg {
        n_targets: 2,
        ..cfg()
    })
    .unwrap();
    m.step(&[1.0, 2.0], &[Some(1.0), None], 1.0, 1.0);
    let mut out = Vec::new();
    assert!(m.target_n_eff_into(&mut out));
    assert_eq!(out, [1.0, 0.0]);
}

/// The smallest weight above 0 a model takes is still learned from: each of
/// the bagging's draws multiplies it, so the row's weight in the tree stays a
/// number above 0.
#[test]
fn a_row_of_the_smallest_weight_is_learned() {
    let mut m = ArfRegressor::new(ArfRegressorCfg {
        n_features: 1,
        lambda_value: 50.0,
        adwin_delta: None,
        warning_delta: None,
        ..cfg()
    })
    .unwrap();
    m.step(&[1.0], &[Some(3.0)], 1.0, f64::MIN_POSITIVE);
    assert_eq!(m.predict(&[1.0], 1.0).pred[0], 3.0);
}
