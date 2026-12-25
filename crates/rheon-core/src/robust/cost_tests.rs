//! What a solve costs, held where an output cannot show it: a shortcut not
//! taken gives the same numbers, only slower.

use super::*;
use crate::OnlineModel;

fn model(n_features: usize, n_targets: usize, sets: Vec<(String, Vec<usize>)>) -> Robust {
    let mut cfg = super::refit_tests::adaptive(RobustLoss::Huber { delta: 1.345 })
        .cfg()
        .clone();
    cfg.n_features = n_features;
    cfg.n_targets = n_targets;
    cfg.feature_sets = sets;
    cfg.standardize = true;
    cfg.refit_rows = 0;
    cfg.min_weight = 0.0;
    Robust::new(cfg).expect("a valid configuration")
}

fn feed(m: &mut Robust, k: usize, targets: usize, present: usize) {
    for i in 0..30_u32 {
        let t = f64::from(i);
        let x: Vec<f64> = (0..k)
            .map(|c| (t * (0.37 + 0.2 * c as f64)).sin())
            .collect();
        let y: Vec<Option<f64>> = (0..targets)
            .map(|j| (j < present).then_some(x[0] + j as f64))
            .collect();
        m.step(&x, &y, 1.0, 1.0);
    }
}

fn reads(what: usize, f: impl FnOnce()) -> usize {
    let before = costs::get(what);
    f();
    costs::get(what) - before
}

/// A target's feature sets share one read of the columns' scales, and a
/// target with nothing to solve reads none.
#[test]
fn a_targets_sets_read_its_scales_once() {
    let sets = vec![("a".into(), vec![0, 1]), ("b".into(), vec![1, 2])];
    let mut m = model(3, 2, sets);
    feed(&mut m, 3, 2, 2);
    assert_eq!(reads(costs::SCALE_READS, || m.solve()), 2);

    let mut m = model(3, 2, Vec::new());
    feed(&mut m, 3, 2, 1);
    assert_eq!(reads(costs::SCALE_READS, || m.solve()), 1);
}

/// Scales every column has from the spread are copied whole.
#[test]
fn usable_columns_take_their_scales_whole() {
    let mut m = model(3, 1, Vec::new());
    feed(&mut m, 3, 1, 1);
    m.flush_spread_scale_target(0);
    assert_eq!(reads(costs::SCALE_FAST, || drop(m.band_scales(0))), 1);
}

/// Kept columns that run on are read as one block, wherever they start; with
/// a gap among them they are read one by one.
#[test]
fn columns_that_run_on_are_read_as_one_block() {
    let sets = vec![("a".into(), vec![1, 2, 3]), ("b".into(), vec![0, 2])];
    let mut m = model(4, 1, sets);
    feed(&mut m, 4, 1, 1);
    for (set, block) in [(0, 1), (1, 0)] {
        let got = reads(costs::BLOCKS, || drop(m.band_system(0, set)));
        assert_eq!(got, block, "set {set}");
    }
    m.ridge_relative = true;
    m.cfg.standardize = false;
    for (set, block) in [(0, 1), (1, 0)] {
        let got = reads(costs::BLOCKS, || drop(m.band_system(0, set)));
        assert_eq!(got, block, "relative, set {set}");
    }
}
