//! Unit tests for AMF state-cap behavior:
//! - time-ordered `prune_to` (vs breadth-first) on hand-built right-side-earlier trees;
//! - exact CTW `log_weight_tree` and top-down prediction verified against a
//!   brute-force enumeration of every tree pruning;
//! - `OnlineModel::set_state_cap` preserving nodes + `held_state()` reporting;
//! - one-time byte-cap notice firing on the exact cap-hitting row, absent one
//!   row before and on every row afterward (including across save/restore).

use super::NO_NODE;
use super::classifier::{
    AmfClassifier, AmfClassifierCfg, AmfClfNode, AmfClfTree, amf_clf_node_bytes,
};
use super::regressor::{AmfRegNode, AmfRegTree, AmfRegressor, AmfRegressorCfg, amf_reg_node_bytes};
use crate::clock_span::DEFAULT_STATE_BYTES;
use crate::model::OnlineModel;

struct Lcg(u64);

impl Lcg {
    fn next_u01(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

/// Enumerate every valid pruning of subtree `u` in a full binary tree.
/// Returns `(log_prior_plus_data_weight, leaf_indices)` for every pruning.
fn brute_force_prunings<F>(u: usize, node_info: &F) -> Vec<(f64, Vec<usize>)>
where
    F: Fn(usize) -> (bool, usize, usize, f64),
{
    let (is_leaf, l, r, lw) = node_info(u);
    if is_leaf {
        return vec![(lw, vec![u])];
    }
    let ln2 = std::f64::consts::LN_2;
    let mut out = vec![(lw - ln2, vec![u])];
    let left_p = brute_force_prunings(l, node_info);
    let right_p = brute_force_prunings(r, node_info);
    for (wl, ll) in &left_p {
        for (wr, lr) in &right_p {
            let mut leaves = Vec::with_capacity(ll.len() + lr.len());
            leaves.extend_from_slice(ll);
            leaves.extend_from_slice(lr);
            out.push((wl + wr - ln2, leaves));
        }
    }
    out
}

fn log_sum_exp(vals: &[f64]) -> f64 {
    let hi = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let s: f64 = vals.iter().map(|&v| (v - hi).exp()).sum();
    hi + s.ln()
}

/// Build a 9-node regression tree where the RIGHT subtree holds earlier cuts
/// (`t = 1.0`, `t = 2.0`) than the LEFT subtree (`t = 5.0`), so breadth-first
/// and time-ordered pruning disagree at targets 5 and 7.
fn right_side_earlier_reg_tree() -> (AmfRegTree, AmfRegressorCfg) {
    let cfg = AmfRegressorCfg {
        n_features: 1,
        n_targets: 1,
        n_estimators: 1,
        use_aggregation: true,
        ..Default::default()
    };
    let mk = |parent: u32,
              left: u32,
              right: u32,
              is_leaf: bool,
              time: f64,
              threshold: f64,
              mean: f64,
              log_weight: f64,
              lo: f64,
              hi: f64| AmfRegNode {
        parent,
        left,
        right,
        feature: 0,
        is_leaf,
        time,
        threshold,
        w_sum: 10.0,
        mean,
        log_weight,
        log_weight_tree: log_weight,
        box_min: vec![lo],
        box_max: vec![hi],
    };
    let nodes = vec![
        // 0: root, split at t=0.5 (x0 <= 0.0)
        mk(NO_NODE, 1, 2, false, 0.0, 0.0, 0.1, -4.2, -1.0, 1.0),
        // 1: left child (t=0.5), LATE split at t=5.0 (x0 <= -0.5)
        mk(0, 3, 4, false, 0.5, -0.5, -1.5, -2.1, -1.0, 0.0),
        // 2: right child (t=0.5), EARLY split at t=1.0 (x0 <= 0.5)
        mk(0, 5, 6, false, 0.5, 0.5, 2.0, -1.8, 0.0, 1.0),
        // 3, 4: left grandchildren at t=5.0
        mk(1, NO_NODE, NO_NODE, true, 5.0, 0.0, -2.5, -0.7, -1.0, -0.5),
        mk(1, NO_NODE, NO_NODE, true, 5.0, 0.0, -0.5, -0.9, -0.5, 0.0),
        // 5: right-left grandchild (t=1.0), split at t=2.0 (x0 <= 0.25)
        mk(2, 7, 8, false, 1.0, 0.25, 1.2, -1.1, 0.0, 0.5),
        // 6: right-right grandchild (t=1.0), leaf
        mk(2, NO_NODE, NO_NODE, true, 1.0, 0.0, 3.4, -0.6, 0.5, 1.0),
        // 7, 8: depth-3 great-grandchildren at t=2.0
        mk(5, NO_NODE, NO_NODE, true, 2.0, 0.0, 0.8, -0.4, 0.0, 0.25),
        mk(5, NO_NODE, NO_NODE, true, 2.0, 0.0, 1.9, -0.5, 0.25, 0.5),
    ];
    let mut tree = AmfRegTree { nodes };
    // Initialize exact CTW weights on the full tree.
    for u in (0..tree.nodes.len()).rev() {
        if !tree.nodes[u].is_leaf {
            let l = tree.nodes[u].left as usize;
            let r = tree.nodes[u].right as usize;
            let child_sum = tree.nodes[l].log_weight_tree + tree.nodes[r].log_weight_tree;
            tree.nodes[u].log_weight_tree = super::log_avg_exp(tree.nodes[u].log_weight, child_sum);
        }
    }
    assert!(tree.has_shape(&cfg));
    (tree, cfg)
}

/// Build the matching 9-node right-side-earlier classification tree.
fn right_side_earlier_clf_tree() -> (AmfClfTree, AmfClassifierCfg) {
    let cfg = AmfClassifierCfg {
        n_features: 1,
        n_classes: 2,
        n_estimators: 1,
        use_aggregation: true,
        dirichlet: 0.5,
        ..Default::default()
    };
    let mk = |parent: u32,
              left: u32,
              right: u32,
              is_leaf: bool,
              time: f64,
              threshold: f64,
              c0: f64,
              c1: f64,
              log_weight: f64,
              lo: f64,
              hi: f64| AmfClfNode {
        parent,
        left,
        right,
        feature: 0,
        is_leaf,
        time,
        threshold,
        w_sum: c0 + c1,
        log_weight,
        log_weight_tree: log_weight,
        box_min: vec![lo],
        box_max: vec![hi],
        counts: vec![c0, c1],
    };
    let nodes = vec![
        mk(NO_NODE, 1, 2, false, 0.0, 0.0, 5.0, 5.0, -3.8, -1.0, 1.0),
        mk(0, 3, 4, false, 0.5, -0.5, 8.0, 2.0, -1.9, -1.0, 0.0),
        mk(0, 5, 6, false, 0.5, 0.5, 2.0, 8.0, -1.7, 0.0, 1.0),
        mk(
            1, NO_NODE, NO_NODE, true, 5.0, 0.0, 9.0, 1.0, -0.5, -1.0, -0.5,
        ),
        mk(
            1, NO_NODE, NO_NODE, true, 5.0, 0.0, 6.0, 4.0, -0.8, -0.5, 0.0,
        ),
        mk(2, 7, 8, false, 1.0, 0.25, 3.0, 7.0, -1.2, 0.0, 0.5),
        mk(
            2, NO_NODE, NO_NODE, true, 1.0, 0.0, 1.0, 9.0, -0.4, 0.5, 1.0,
        ),
        mk(
            5, NO_NODE, NO_NODE, true, 2.0, 0.0, 4.0, 6.0, -0.6, 0.0, 0.25,
        ),
        mk(
            5, NO_NODE, NO_NODE, true, 2.0, 0.0, 1.5, 8.5, -0.3, 0.25, 0.5,
        ),
    ];
    let mut tree = AmfClfTree { nodes };
    for u in (0..tree.nodes.len()).rev() {
        if !tree.nodes[u].is_leaf {
            let l = tree.nodes[u].left as usize;
            let r = tree.nodes[u].right as usize;
            let child_sum = tree.nodes[l].log_weight_tree + tree.nodes[r].log_weight_tree;
            tree.nodes[u].log_weight_tree = super::log_avg_exp(tree.nodes[u].log_weight, child_sum);
        }
    }
    assert!(tree.has_shape(&cfg));
    (tree, cfg)
}

/// Find the unique leaf of pruning `leaves` that contains `x` by walking the
/// tree from root until hitting a node present in `leaves`.
fn routing_leaf_in_pruning<F>(x: f64, leaves: &[usize], step: F) -> usize
where
    F: Fn(usize) -> (bool, usize, usize, f64),
{
    let mut cur = 0usize;
    loop {
        if leaves.contains(&cur) {
            return cur;
        }
        let (is_leaf, l, r, thr) = step(cur);
        assert!(!is_leaf, "pruning leaves did not cover path");
        cur = if x <= thr { l } else { r };
    }
}

#[test]
fn time_ordered_prune_to_keeps_right_side_earlier_cuts_and_matches_brute_force_ctw() {
    let (full_reg, reg_cfg) = right_side_earlier_reg_tree();
    let (full_clf, clf_cfg) = right_side_earlier_clf_tree();
    let queries = [-0.8, -0.2, 0.1, 0.35, 0.8];

    // Expected retained node times (multiset) for each target node count:
    // Full times: [0.0, 0.5, 0.5, 1.0, 1.0, 2.0, 2.0, 5.0, 5.0]
    let expected_times: &[(usize, &[f64], f64)] = &[
        (1, &[0.0], 0.5),
        (3, &[0.0, 0.5, 0.5], 1.0),
        // Target 5: keeps right split at t=1.0, NOT left split at t=5.0!
        (5, &[0.0, 0.5, 0.5, 1.0, 1.0], 2.0),
        // Target 7: keeps depth-3 split at t=2.0, drops depth-2 left split at t=5.0!
        (7, &[0.0, 0.5, 0.5, 1.0, 1.0, 2.0, 2.0], 5.0),
        (
            9,
            &[0.0, 0.5, 0.5, 1.0, 1.0, 2.0, 2.0, 5.0, 5.0],
            f64::INFINITY,
        ),
    ];

    for &(target, want_times, min_dropped) in expected_times {
        // --- Regressor ---
        let mut r = full_reg.clone();
        r.prune_to(target, true);
        assert!(r.has_shape(&reg_cfg), "target {target}");
        assert_eq!(r.nodes.len(), want_times.len(), "target {target}");
        let mut got_times: Vec<f64> = r.nodes.iter().map(|n| n.time).collect();
        got_times.sort_by(f64::total_cmp);
        assert_eq!(got_times, want_times, "reg target {target}");
        let max_kept = got_times.iter().copied().fold(0.0_f64, f64::max);
        assert!(
            min_dropped >= max_kept,
            "reg target {target}: dropped {min_dropped} < kept {max_kept}"
        );
        // At target 5 and 7, left child of root (threshold -0.5 originally) MUST be a leaf
        // while right child of root MUST still be an internal branch.
        if target == 5 || target == 7 {
            let root_l = r.nodes[0].left as usize;
            let root_r = r.nodes[0].right as usize;
            assert!(
                r.nodes[root_l].is_leaf,
                "reg target {target}: left should be pruned to leaf"
            );
            assert!(
                !r.nodes[root_r].is_leaf,
                "reg target {target}: right should stay split"
            );
        }
        // Brute-force CTW log_weight_tree check at EVERY node.
        let r_info = |u: usize| {
            let n = &r.nodes[u];
            (n.is_leaf, n.left as usize, n.right as usize, n.log_weight)
        };
        for (u, node) in r.nodes.iter().enumerate() {
            let prunings = brute_force_prunings(u, &r_info);
            let weights: Vec<f64> = prunings.iter().map(|(w, _)| *w).collect();
            let bf_lwt = log_sum_exp(&weights);
            assert!(
                (node.log_weight_tree - bf_lwt).abs() < 1e-13,
                "reg target {target} node {u}: got {} vs brute-force {bf_lwt}",
                node.log_weight_tree
            );
        }
        // Brute-force CTW prediction check over all prunings at every query point.
        let root_prunings = brute_force_prunings(0, &r_info);
        let root_lwt = r.nodes[0].log_weight_tree;
        for &xq in &queries {
            let bf_pred: f64 = root_prunings
                .iter()
                .map(|(lw, leaves)| {
                    let leaf = routing_leaf_in_pruning(xq, leaves, |u| {
                        let n = &r.nodes[u];
                        (n.is_leaf, n.left as usize, n.right as usize, n.threshold)
                    });
                    (lw - root_lwt).exp() * r.nodes[leaf].mean
                })
                .sum();
            let got = r.predict(&reg_cfg, &[xq]).unwrap();
            assert!(
                (got - bf_pred).abs() < 1e-13,
                "reg target {target} x={xq}: pred {got} vs brute-force {bf_pred}"
            );
        }

        // --- Classifier ---
        let mut c = full_clf.clone();
        c.prune_to(target, true);
        assert!(c.has_shape(&clf_cfg), "clf target {target}");
        assert_eq!(c.nodes.len(), want_times.len(), "clf target {target}");
        let mut got_ct: Vec<f64> = c.nodes.iter().map(|n| n.time).collect();
        got_ct.sort_by(f64::total_cmp);
        assert_eq!(got_ct, want_times, "clf target {target}");
        if target == 5 || target == 7 {
            let root_l = c.nodes[0].left as usize;
            let root_r = c.nodes[0].right as usize;
            assert!(
                c.nodes[root_l].is_leaf,
                "clf target {target}: left should be pruned to leaf"
            );
            assert!(
                !c.nodes[root_r].is_leaf,
                "clf target {target}: right should stay split"
            );
        }
        let c_info = |u: usize| {
            let n = &c.nodes[u];
            (n.is_leaf, n.left as usize, n.right as usize, n.log_weight)
        };
        for (u, node) in c.nodes.iter().enumerate() {
            let prunings = brute_force_prunings(u, &c_info);
            let weights: Vec<f64> = prunings.iter().map(|(w, _)| *w).collect();
            let bf_lwt = log_sum_exp(&weights);
            assert!(
                (node.log_weight_tree - bf_lwt).abs() < 1e-13,
                "clf target {target} node {u}: got {} vs brute-force {bf_lwt}",
                node.log_weight_tree
            );
        }
        let root_prunings = brute_force_prunings(0, &c_info);
        let root_lwt = c.nodes[0].log_weight_tree;
        for &xq in &queries {
            let mut bf_p = [0.0_f64; 2];
            for (lw, leaves) in &root_prunings {
                let leaf = routing_leaf_in_pruning(xq, leaves, |u| {
                    let n = &c.nodes[u];
                    (n.is_leaf, n.left as usize, n.right as usize, n.threshold)
                });
                let prob_w = (lw - root_lwt).exp();
                let denom = c.nodes[leaf].w_sum + clf_cfg.dirichlet * 2.0;
                bf_p[0] += prob_w * (c.nodes[leaf].counts[0] + clf_cfg.dirichlet) / denom;
                bf_p[1] += prob_w * (c.nodes[leaf].counts[1] + clf_cfg.dirichlet) / denom;
            }
            let mut got = [0.0_f64; 2];
            assert!(c.predict_proba_into(&clf_cfg, &[xq], &mut got));
            for cls in 0..2 {
                assert!(
                    (got[cls] - bf_p[cls]).abs() < 1e-13,
                    "clf target {target} x={xq} c={cls}: got {} vs brute-force {}",
                    got[cls],
                    bf_p[cls]
                );
            }
        }
    }
}

#[test]
fn explicit_try_set_state_cap_orders_grown_forest_pruning_by_split_time() {
    let mut rng = Lcg(0x6940_0001);
    let mut reg = AmfRegressor::new(AmfRegressorCfg {
        n_features: 2,
        n_targets: 1,
        n_estimators: 3,
        seed: 11,
        max_state_bytes: Some(2 * 1024 * 1024),
        ..Default::default()
    })
    .unwrap();
    let mut clf = AmfClassifier::new(AmfClassifierCfg {
        n_features: 2,
        n_classes: 2,
        n_estimators: 3,
        seed: 11,
        max_state_bytes: Some(2 * 1024 * 1024),
        ..Default::default()
    })
    .unwrap();
    for _ in 0..80 {
        let x = [rng.next_u01(), rng.next_u01()];
        let y = (3.0 * x[0]).sin() + x[1];
        let c = f64::from(u8::from(x[0] + x[1] > 1.0));
        reg.step(&x, &[Some(y)], 1.0, 1.0);
        clf.step(&x, &[Some(c)], 1.0, 1.0);
    }

    let before_reg_times: Vec<Vec<f64>> = reg.targets[0]
        .trees
        .iter()
        .map(|t| {
            let mut ts: Vec<f64> = t.nodes.iter().map(|n| n.time).collect();
            ts.sort_by(f64::total_cmp);
            ts
        })
        .collect();
    let before_clf_times: Vec<Vec<f64>> = clf
        .trees
        .iter()
        .map(|t| {
            let mut ts: Vec<f64> = t.nodes.iter().map(|n| n.time).collect();
            ts.sort_by(f64::total_cmp);
            ts
        })
        .collect();

    // Target 9 nodes per tree: small enough to prune heavily, large enough for
    // brute-force CTW verification.
    let reg_cap = reg.cfg().min_state_bytes() + 8 * amf_reg_node_bytes(2) * 3;
    reg.try_set_state_cap(Some(reg_cap)).unwrap();
    assert!(reg.sound());
    assert!(reg.state_bytes() <= reg_cap);
    for (ti, tree) in reg.targets[0].trees.iter().enumerate() {
        let k = tree.nodes.len();
        assert_eq!(k, 9);
        let mut kept: Vec<f64> = tree.nodes.iter().map(|n| n.time).collect();
        kept.sort_by(f64::total_cmp);
        assert_eq!(kept, before_reg_times[ti][..k], "reg tree {ti}");
        assert!(
            before_reg_times[ti][k] >= kept[k - 1],
            "reg tree {ti}: dropped time below kept time"
        );
        let info = |u: usize| {
            let n = &tree.nodes[u];
            (n.is_leaf, n.left as usize, n.right as usize, n.log_weight)
        };
        let bf = log_sum_exp(
            &brute_force_prunings(0, &info)
                .into_iter()
                .map(|(w, _)| w)
                .collect::<Vec<_>>(),
        );
        assert!((tree.nodes[0].log_weight_tree - bf).abs() < 1e-12);
    }

    let clf_cap = clf.cfg().min_state_bytes() + 8 * amf_clf_node_bytes(2, 2) * 3;
    clf.try_set_state_cap(Some(clf_cap)).unwrap();
    assert!(clf.sound());
    assert!(clf.state_bytes() <= clf_cap);
    for (ti, tree) in clf.trees.iter().enumerate() {
        let k = tree.nodes.len();
        assert_eq!(k, 9);
        let mut kept: Vec<f64> = tree.nodes.iter().map(|n| n.time).collect();
        kept.sort_by(f64::total_cmp);
        assert_eq!(kept, before_clf_times[ti][..k], "clf tree {ti}");
        assert!(
            before_clf_times[ti][k] >= kept[k - 1],
            "clf tree {ti}: dropped time below kept time"
        );
        let info = |u: usize| {
            let n = &tree.nodes[u];
            (n.is_leaf, n.left as usize, n.right as usize, n.log_weight)
        };
        let bf = log_sum_exp(
            &brute_force_prunings(0, &info)
                .into_iter()
                .map(|(w, _)| w)
                .collect::<Vec<_>>(),
        );
        assert!((tree.nodes[0].log_weight_tree - bf).abs() < 1e-12);
    }
}

#[test]
fn uncapped_distinct_rows_grow_2n_minus_1_and_cap_notice_fires_once_at_budget() {
    // Uncapped: 1 tree, 10 distinct rows => exactly 2*10 - 1 = 19 nodes.
    let mut uncapped = AmfRegressor::new(AmfRegressorCfg {
        n_features: 2,
        n_targets: 1,
        n_estimators: 1,
        max_state_bytes: Some(1 << 20),
        seed: 3,
        ..Default::default()
    })
    .unwrap();
    let mut rng = Lcg(0xabc1);
    for n in 1..=10usize {
        let x = [rng.next_u01(), rng.next_u01()];
        uncapped.step(&x, &[Some(x[0] + x[1])], 1.0, 1.0);
        assert_eq!(uncapped.total_nodes(), 2 * n - 1);
        assert_eq!(uncapped.take_state_warning(), None);
    }

    // Tight byte cap: exactly 7 nodes per tree (1 tree) => hits cap on row 3 (0-indexed:
    // row 0 -> 1 node, row 1 -> 3 nodes, row 2 -> 5 nodes, row 3 -> 7 nodes = budget!).
    let base_reg = AmfRegressorCfg {
        n_features: 2,
        n_targets: 1,
        n_estimators: 1,
        seed: 5,
        ..Default::default()
    };
    let cap_reg = base_reg.min_state_bytes() + 6 * amf_reg_node_bytes(2);
    let mut reg = AmfRegressor::new(AmfRegressorCfg {
        max_state_bytes: Some(cap_reg),
        ..base_reg
    })
    .unwrap();
    assert_eq!(reg.effective_max_nodes(), 7);
    let mut rng = Lcg(0x1234);
    for i in 0..30usize {
        // Monotonically expanding x0 guarantees every row extends the box and splits while allowed.
        let x = [i as f64 + 0.1 * rng.next_u01(), rng.next_u01()];
        reg.step(&x, &[Some(x[0])], 1.0, 1.0);
        let warn = reg.take_state_warning();
        if i < 3 {
            assert_eq!(warn, None, "reg row {i} before cap should not warn");
            assert_eq!(reg.total_nodes(), 2 * (i + 1) - 1);
            assert!(!reg.state_warned());
        } else if i == 3 {
            assert_eq!(warn, Some((reg.state_bytes(), cap_reg)));
            assert_eq!(reg.total_nodes(), 7);
            assert!(reg.state_warned());
            assert_eq!(reg.take_state_warning(), None, "taken once");
        } else {
            assert_eq!(warn, None, "reg row {i} after cap should not warn again");
            assert_eq!(reg.total_nodes(), 7);
        }
    }
    // Saved & restored under the same cap: still warned, never re-emits.
    let saved = reg.state();
    let mut restored = AmfRegressor::restore(&saved).unwrap();
    assert!(restored.state_warned());
    for i in 30..45usize {
        restored.step(&[i as f64, 0.5], &[Some(i as f64)], 1.0, 1.0);
        assert_eq!(restored.take_state_warning(), None);
        assert_eq!(restored.total_nodes(), 7);
    }

    // Classifier: 3 trees, 7 nodes/tree budget.
    let base_clf = AmfClassifierCfg {
        n_features: 2,
        n_classes: 2,
        n_estimators: 3,
        seed: 9,
        ..Default::default()
    };
    let cap_clf = base_clf.min_state_bytes() + 6 * amf_clf_node_bytes(2, 2) * 3;
    let mut clf = AmfClassifier::new(AmfClassifierCfg {
        max_state_bytes: Some(cap_clf),
        ..base_clf
    })
    .unwrap();
    assert_eq!(clf.effective_max_nodes(), 7);
    let mut hit_row: Option<usize> = None;
    for i in 0..60usize {
        let x = [i as f64 * 0.5, (i % 7) as f64];
        let y = (i % 2) as f64;
        let max_before = (0..3).map(|t| clf.tree_nodes(t).unwrap()).max().unwrap();
        clf.step(&x, &[Some(y)], 1.0, 1.0);
        let max_after = (0..3).map(|t| clf.tree_nodes(t).unwrap()).max().unwrap();
        let warn = clf.take_state_warning();
        if max_after < 7 {
            assert_eq!(warn, None, "clf row {i}: max_after={max_after} < 7");
        } else if hit_row.is_none() {
            assert!(max_before < 7, "should have warned on exact crossing row");
            assert_eq!(warn, Some((clf.state_bytes(), cap_clf)));
            hit_row = Some(i);
        } else {
            assert_eq!(warn, None, "clf row {i}: duplicate warning after cap");
        }
    }
    assert!(hit_row.is_some(), "classifier should have hit its cap");
    let saved_c = clf.state();
    let mut restored_c = AmfClassifier::restore(&saved_c).unwrap();
    assert!(restored_c.state_warned());
    for i in 60..80usize {
        restored_c.step(&[i as f64, 0.2], &[Some((i % 2) as f64)], 1.0, 1.0);
        assert_eq!(restored_c.take_state_warning(), None);
    }

    // Explicit `max_nodes` well below `max_state_bytes` must NOT raise a byte-cap notice.
    let mut user_capped = AmfRegressor::new(AmfRegressorCfg {
        n_features: 2,
        n_targets: 1,
        n_estimators: 2,
        max_nodes: Some(5),
        ..Default::default()
    })
    .unwrap();
    for i in 0..30usize {
        user_capped.step(&[i as f64, 0.5], &[Some(i as f64)], 1.0, 1.0);
        assert_eq!(user_capped.take_state_warning(), None);
    }
    assert_eq!(user_capped.total_nodes(), 10);
    assert!(!user_capped.state_warned());
}

#[test]
fn online_model_set_state_cap_never_prunes_and_held_state_reports_exact_bytes() {
    let mut rng = Lcg(0xfeed_babe);
    let mut reg = AmfRegressor::new(AmfRegressorCfg {
        n_features: 2,
        n_targets: 1,
        n_estimators: 10,
        max_state_bytes: Some(16 << 20),
        seed: 7,
        ..Default::default()
    })
    .unwrap();
    let mut clf = AmfClassifier::new(AmfClassifierCfg {
        n_features: 2,
        n_classes: 2,
        n_estimators: 10,
        max_state_bytes: Some(16 << 20),
        seed: 7,
        ..Default::default()
    })
    .unwrap();
    for i in 0..400usize {
        let x = [rng.next_u01(), rng.next_u01()];
        reg.step(&x, &[Some(x[0] - x[1])], 1.0, 1.0);
        clf.step(&x, &[Some((i % 2) as f64)], 1.0, 1.0);
    }
    let reg_b = reg.state_bytes();
    let reg_nodes = reg.total_nodes();
    let clf_b = clf.state_bytes();
    let clf_nodes = clf.total_nodes();
    assert!(reg_b > DEFAULT_STATE_BYTES);
    assert!(clf_b > DEFAULT_STATE_BYTES);

    // Lowering cap via OnlineModel::set_state_cap does NOT prune nodes and
    // exposes `held > cap` through `held_state()`.
    let mut reg_small = reg.clone();
    OnlineModel::set_state_cap(&mut reg_small, Some(DEFAULT_STATE_BYTES));
    assert_eq!(reg_small.total_nodes(), reg_nodes);
    assert_eq!(reg_small.held_state(), Some((reg_b, DEFAULT_STATE_BYTES)));

    let mut clf_small = clf.clone();
    OnlineModel::set_state_cap(&mut clf_small, Some(DEFAULT_STATE_BYTES));
    assert_eq!(clf_small.total_nodes(), clf_nodes);
    assert_eq!(clf_small.held_state(), Some((clf_b, DEFAULT_STATE_BYTES)));

    // Setting cap to exact `state_bytes()` keeps sound(), never exceeds `cap`
    // even when trees have unequal node counts, and round-trips cleanly.
    OnlineModel::set_state_cap(&mut clf, Some(clf_b));
    assert_eq!(clf.held_state(), Some((clf_b, clf_b)));
    assert!(clf.sound());
    for i in 400..440usize {
        let x = [10.0 + i as f64, rng.next_u01()];
        clf.step(&x, &[Some((i % 2) as f64)], 1.0, 1.0);
        assert!(clf.state_bytes() <= clf_b);
        assert!(clf.sound());
    }
    let back = AmfClassifier::restore(&clf.state()).unwrap();
    assert_eq!(back, clf);
}

/// PLAN 694 (the user, 2026-12-12: "Raise the amf default to match river"):
/// a default of 64 MiB, not a ceiling (PLAN 700: a larger cap is the
/// caller's, up to the run's `max_total_bytes`). A forest with no
/// `max_state_bytes` is held to `AMF_DEFAULT_STATE_BYTES`, not every other model's 256 KiB, in its config, in the cap a run sets
/// with none given, and in the node budget the cap gives each tree.
#[test]
fn a_forest_without_a_cap_is_held_to_the_amf_default() {
    use super::AMF_DEFAULT_STATE_BYTES;
    const {
        assert!(AMF_DEFAULT_STATE_BYTES == 64 << 20);
        assert!(AMF_DEFAULT_STATE_BYTES > DEFAULT_STATE_BYTES);
        assert!(AMF_DEFAULT_STATE_BYTES <= crate::DEFAULT_TOTAL_BYTES);
    }
    let reg_cfg = AmfRegressorCfg {
        n_features: 2,
        ..Default::default()
    };
    let clf_cfg = AmfClassifierCfg {
        n_features: 2,
        ..Default::default()
    };
    assert_eq!(reg_cfg.cap(), AMF_DEFAULT_STATE_BYTES);
    assert_eq!(clf_cfg.cap(), AMF_DEFAULT_STATE_BYTES);
    let explicit = AmfRegressorCfg {
        max_state_bytes: Some(AMF_DEFAULT_STATE_BYTES),
        ..reg_cfg.clone()
    };
    assert_eq!(
        reg_cfg.effective_max_nodes(),
        explicit.effective_max_nodes()
    );
    // 10 trees of 2 features: the budget a tree gets at the default.
    let per_tree = (AMF_DEFAULT_STATE_BYTES - 64 - 48 - 10 * 16) / 10;
    assert_eq!(
        reg_cfg.effective_max_nodes() as u64,
        per_tree / amf_reg_node_bytes(2)
    );
    let mut reg = AmfRegressor::new(reg_cfg).unwrap();
    let mut clf = AmfClassifier::new(clf_cfg).unwrap();
    OnlineModel::set_state_cap(&mut reg, None);
    OnlineModel::set_state_cap(&mut clf, None);
    assert_eq!(reg.held_state().map(|h| h.1), Some(AMF_DEFAULT_STATE_BYTES));
    assert_eq!(clf.held_state().map(|h| h.1), Some(AMF_DEFAULT_STATE_BYTES));
}
