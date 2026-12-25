//! What a tree reports of itself, the spread a child's grid takes, and the
//! direction of a step.

use super::*;

fn params(std_prop: f64, max_bins: usize) -> SgtTreeParams {
    SgtTreeParams {
        n_features: 1,
        delta: 0.5,
        grace_period: 40.0,
        init_pred: Some(0.0),
        loss: SgtLoss::Squared,
        max_depth: DEFAULT_MAX_DEPTH,
        lambda_value: 0.0,
        gamma: 0.0,
        radius: None,
        std_prop,
        max_bins,
    }
}

/// `c` spreads: `std_prop`, or 8 standard deviations over the bins where it
/// is 0.
#[test]
fn a_childs_grid_takes_std_prop_spreads_or_eight_over_the_bins() {
    assert_eq!(params(0.25, 16).adaptive_c(), 0.25);
    assert_eq!(params(3.0, 16).adaptive_c(), 3.0);
    assert_eq!(params(0.0, 16).adaptive_c(), 0.5);
    assert_eq!(params(0.0, 2).adaptive_c(), 4.0);
}

#[test]
fn a_tree_counts_its_leaves_branches_and_splits() {
    let p = SgtTreeParams {
        radius: Some(1.0),
        std_prop: 0.25,
        ..params(0.25, 16)
    };
    let mut t = SgtTree::new(p);
    assert_eq!((t.n_leaves(), t.n_branches(), t.n_splits()), (1, 0, 0));
    for i in 0..40 {
        let x = if i % 2 == 0 { 0.5 } else { 1.5 };
        let y = if i % 2 == 0 { -1.0 } else { 1.0 } + 0.3 * f64::from(i).sin();
        t.update_squared(&[x], y, 1.0, p, u64::MAX);
    }
    assert_eq!((t.n_leaves(), t.n_branches(), t.n_splits()), (2, 1, 1));
}

/// A step never goes up the gradient, whatever the curvature.
#[test]
fn a_step_is_against_the_gradient() {
    for g in [1.5, -1.5] {
        for (h, lambda) in [(0.0, 0.0), (0.0, 0.5), (0.5, 0.0), (-2.0, 0.0)] {
            let s = GradHessStats {
                n: 4.0,
                w2: 4.0,
                g_mean: g,
                h_mean: h,
                ..Default::default()
            };
            assert!(s.delta_pred(lambda) * g <= 0.0, "{g} {h} {lambda}");
        }
    }
}

#[test]
fn two_neighbouring_bins_of_one_index_join() {
    let of =
        |idx: i64, x: f64| -> SgtQoSlot<GradStats> { sgt_new_slot(idx, x, 1.0, 1.0.into(), 1.0) };
    let mut two = vec![of(4, 1.0), of(4, 3.0)];
    merge_adjacent_sgt_slots(&mut two);
    assert_eq!(two.len(), 1);
    assert_eq!((two[0].x_mean, two[0].gh.n), (2.0, 2.0));
}
