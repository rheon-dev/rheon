//! A leaf born at the depth cap is born inactive: it holds no bins and asks for
//! no room, since it could never split.

use super::*;

/// One feature at two values, the target stepping between them, one attempt
/// after 40 rows, under a depth cap of `max_depth`.
fn split_once(max_depth: usize) -> (SgtTree, SgtTreeParams) {
    let p = SgtTreeParams {
        n_features: 1,
        delta: 0.5,
        grace_period: 40.0,
        init_pred: Some(0.0),
        loss: SgtLoss::Squared,
        max_depth,
        lambda_value: 0.0,
        gamma: 0.0,
        radius: Some(1.0),
        std_prop: 0.25,
        max_bins: 16,
    };
    let mut t = SgtTree::new(p);
    for i in 0..40 {
        let (x, level) = if i % 2 == 0 {
            (0.5, 2.0)
        } else {
            (1.5, 4.0)
        };
        let y = level + 0.7 * (1.3 * f64::from(i)).sin();
        t.update_squared(&[x], y, 1.0, p, u64::MAX);
    }
    assert_eq!((t.n_splits, t.leaves.len()), (1, 2));
    (t, p)
}

#[test]
fn a_child_at_the_depth_cap_holds_no_bins_and_one_under_it_does() {
    // However much room there is: the children are at depth 1, the cap.
    let (t, p) = split_once(1);
    let structure = sgt_tree_struct_bytes(1, 2, 1, false);
    assert_eq!(t.active_leaves(), 0);
    assert_eq!(t.reserved_bytes(p), structure);
    assert_eq!(t.state_bytes(p), structure);
    // One under the cap they are born active.
    let (t, p) = split_once(2);
    assert_eq!(t.active_leaves(), 2);
    let reserve = sgt_obs_reserve(1, p.max_bins, false);
    assert_eq!(t.reserved_bytes(p), structure + 2 * reserve);
}
