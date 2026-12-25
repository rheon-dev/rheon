//! A tree saved as columns comes back as it was, and columns that disagree are
//! refused.

use super::*;
use crate::sgt::{SgtLoss, SgtTreeParams};

fn params(loss: SgtLoss) -> SgtTreeParams {
    SgtTreeParams {
        n_features: 2,
        delta: 0.5,
        grace_period: 40.0,
        init_pred: Some(0.0),
        loss,
        max_depth: 1,
        lambda_value: 0.1,
        gamma: 0.0,
        radius: Some(1.0),
        std_prop: 0.25,
        max_bins: 8,
    }
}

/// A tree of one split, whose children are inactive at depth 1, and one that
/// has not split.
fn trees(loss: SgtLoss) -> Vec<SgtTree> {
    let p = params(loss);
    let mut split = SgtTree::new(p);
    for i in 0..40 {
        let x = [0.5 + f64::from(i % 2), 0.5 + f64::from(i % 3)];
        let g = if i % 2 == 0 { 1.0 } else { -1.0 } + 0.1 * f64::from(i).sin();
        split.update_with_grad_hess(
            &x,
            g,
            (0.5 + 0.01 * f64::from(i % 5)).into(),
            1.0,
            p,
            u64::MAX,
        );
    }
    assert_eq!(split.n_splits(), 1);
    let mut grown = SgtTree::new(p);
    for i in 0..10 {
        let x = [f64::from(i % 4), f64::from(i % 3)];
        grown.update_with_grad_hess(&x, f64::from(i), 0.5.into(), 1.0, p, u64::MAX);
    }
    vec![split, grown, SgtTree::new(p)]
}

fn back(c: SgtTreeCols) -> Result<SgtTree, String> {
    SgtTree::try_from(c)
}

#[test]
fn a_tree_comes_back_as_it_was() {
    for loss in [SgtLoss::Squared, SgtLoss::Softmax] {
        for t in trees(loss) {
            let got = back(SgtTreeCols::from(&t)).unwrap();
            assert_eq!(got, t, "{loss:?}");
            let bytes = rmp_serde::to_vec(&t).unwrap();
            let again: SgtTree = rmp_serde::from_slice(&bytes).unwrap();
            assert_eq!(again, t, "{loss:?}");
        }
    }
}

fn refused(t: &SgtTree, break_it: impl Fn(&mut SgtTreeCols)) -> String {
    let mut c = SgtTreeCols::from(t);
    break_it(&mut c);
    back(c).unwrap_err()
}

#[test]
fn columns_of_different_lengths_are_refused() {
    let t = &trees(SgtLoss::Softmax)[1];
    for f in [
        (|c| c.since.w2.pop()) as fn(&mut SgtTreeCols) -> Option<f64>,
        |c| c.since.g_mean.pop(),
        |c| c.since.h_mean.pop(),
        |c| c.since.h_var2.pop(),
        |c| c.stats.g_var2.pop(),
        |c| c.stats.gh_cov2.pop(),
        |c| c.slot_gh.n.pop(),
        |c| c.slot_gh.h_mean2.pop(),
        |c| c.slot_x_mean.pop(),
        |c| c.prediction.pop(),
        |c| c.obs_radius.pop(),
    ] {
        let msg = refused(t, |c| {
            f(c);
        });
        assert!(msg.contains("differ in length"), "{msg}");
    }
    let msg = refused(t, |c| c.obs_slots.push(0));
    assert!(msg.contains("differ in length"), "{msg}");
    let msg = refused(&trees(SgtLoss::Softmax)[0], |c| {
        c.branch_left.pop();
    });
    assert!(msg.contains("differ in length"), "{msg}");
}

/// A leaf that claims to be inactive yet holds bins, or active yet none, is
/// restored as it claims, for the tree's shape check to refuse.
#[test]
fn a_leafs_claims_survive_the_load() {
    let p = params(SgtLoss::Squared);
    let t = &trees(SgtLoss::Squared)[1];
    let mut c = SgtTreeCols::from(t);
    c.active[0] = false;
    let got = back(c).unwrap();
    assert!(matches!(got.leaves[0].observers, Bins::Grad(_)));
    assert!(!got.has_shape(p));
    let mut c = SgtTreeCols::from(&SgtTree::new(p));
    c.observers[0] = 0;
    c.obs_radius.clear();
    c.obs_provisional.clear();
    c.obs_slots.clear();
    c.obs_feat_stats = VarCols::default();
    let got = back(c).unwrap();
    assert!(matches!(&got.leaves[0].observers, Bins::Grad(o) if o.is_empty()));
    assert!(!got.has_shape(p));
}
