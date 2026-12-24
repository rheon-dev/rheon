//! The alternates' byte accounting and the limits it is held to, each limit
//! at the byte where it turns.

use super::*;
use crate::OnlineModel;
use crate::hoeffding_tree_classifier::{ClfBranch, HoeffdingTreeClassifierCfg};
use crate::tree_drift::AlternateCfg;

/// One feature, two classes, under alternates with `share` of the cap.
fn tree(share: f64) -> HoeffdingTreeClassifier {
    HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        alternates: Some(AlternateCfg::with_share(share)),
        ..Default::default()
    })
    .unwrap()
}

/// A root leaf shadowed by an alternate of one empty leaf.
fn shadowed() -> HoeffdingTreeClassifier {
    let mut m = tree(0.25);
    m.leaves.push(ClfLeaf::new(0, vec![0.0; 2], true));
    m.leaf_watches.push(ClfWatch::default());
    m.leaf_watches[0].alt = Some(ClfAlt {
        root: NodeRef::Leaf(1),
        race: Default::default(),
    });
    m
}

/// A leaf of two classes, its observers' reserve, a branch and the tree's
/// header, as the packed layout has them.
const LEAF: u64 = 4 * 8 + 2 + 1 + 2 * 8;
const RESERVE: u64 = 2 * 5 * 8 + 2 * 8;
const BRANCH: u64 = 4 + 8 + 4 + 4;
const HEADER: u64 = 40 + 2 * 8;

/// The alternate of [`shadowed`]: its fields, its leaf, the leaf's watch and
/// its observers.
const ALTERNATE: u64 = ALT_BYTES + LEAF + WATCH_BYTES + RESERVE;

/// The structure of a tree under alternates: the header, the nodes, the
/// counters, a watch a node and the fields of each live alternate.
fn structure(leaves: u64, branches: u64, alternates: u64) -> u64 {
    HEADER
        + LEAF * leaves
        + BRANCH * branches
        + COUNTER_BYTES
        + WATCH_BYTES * (leaves + branches)
        + ALT_BYTES * alternates
}

fn capped(mut m: HoeffdingTreeClassifier, share: f64, cap: u64) -> HoeffdingTreeClassifier {
    m.cfg.alternates = Some(AlternateCfg::with_share(share));
    m.cfg.max_state_bytes = Some(cap);
    m
}

#[test]
fn the_bytes_of_the_structure_and_of_the_alternates_are_the_layouts() {
    let m = shadowed();
    assert_eq!(m.struct_bytes_with(0, 0, 0), structure(2, 0, 1));
    assert_eq!(m.struct_bytes_with(3, 2, 1), structure(5, 2, 2));
    assert_eq!(m.alt_bytes(), (ALTERNATE, RESERVE));
    assert_eq!(m.alt_leaf_mask(), [false, true]);
}

/// An alternate's leaf may split while the alternates stay within their share
/// with a branch, two watches and another leaf and its observers, and the
/// tree within its cap; each at the last byte.
#[test]
fn an_alternate_grows_to_the_last_byte_of_its_share_and_of_the_cap() {
    let share = ALTERNATE + BRANCH + 2 * WATCH_BYTES + LEAF + RESERVE;
    assert!(capped(shadowed(), 0.25, 4 * share).may_grow_alt());
    assert!(!capped(shadowed(), 0.25, 4 * share - 4).may_grow_alt());
    let cap = structure(3, 1, 1) + RESERVE + RESERVE;
    assert!(capped(shadowed(), 1.0, cap).may_grow_alt());
    assert!(!capped(shadowed(), 1.0, cap - 1).may_grow_alt());
}

/// An alternate starts where the share holds its first leaf and the cap the
/// tree with it, each at the last byte.
#[test]
fn an_alternate_starts_at_the_last_byte_of_its_share_and_of_the_cap() {
    let spawns = |share: f64, cap: u64| {
        let mut m = capped(tree(0.25), share, cap);
        m.spawn_alt(At::Leaf(0), 0);
        assert_eq!(m.drift_counts.grown, m.n_live_alternates() as u64);
        m.n_live_alternates() == 1
    };
    assert!(spawns(0.25, 4 * ALTERNATE));
    assert!(!spawns(0.25, 4 * ALTERNATE - 4));
    let cap = structure(2, 0, 1) + RESERVE;
    assert!(spawns(1.0, cap));
    assert!(!spawns(1.0, cap - 1));
}

/// A leaf of an alternate keeps its observers while the alternates are within
/// their share, to the last byte, and gives them up past it.
#[test]
fn an_alternates_leaf_keeps_its_observers_within_the_share() {
    for (cap, keeps) in [
        (8 * ALTERNATE, true),
        (4 * ALTERNATE, true),
        (4 * ALTERNATE - 4, false),
    ] {
        let mut m = capped(shadowed(), 0.25, cap);
        m.hold_alt_leaf(1);
        assert_eq!(m.leaves[1].active, keeps, "cap {cap}");
    }
}

#[test]
fn alternates_a_smaller_cap_cannot_hold_are_dropped_and_counted() {
    let mut m = capped(shadowed(), 0.25, 4 * ALTERNATE);
    m.fit_alternates_to_cap();
    assert_eq!(m.n_live_alternates(), 1);
    let mut m = capped(shadowed(), 0.25, 4 * ALTERNATE - 4);
    m.fit_alternates_to_cap();
    assert_eq!(m.n_live_alternates(), 0);
    assert_eq!(m.drift_counts.pruned, 1);
    assert_eq!(m.leaves.len(), 1);
}

/// A leaf has lean terms under the adaptive read of the pre-prune alone.
#[test]
fn only_the_adaptive_leaf_of_the_pre_prune_has_lean_terms() {
    for (leaf_prediction, merit_preprune, leans) in [
        (LeafPrediction::NaiveBayesAdaptive, true, true),
        (LeafPrediction::NaiveBayesAdaptive, false, false),
        (LeafPrediction::NaiveBayes, true, false),
    ] {
        let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            leaf_prediction,
            merit_preprune,
            ..Default::default()
        })
        .unwrap();
        for t in 0..10 {
            m.step(&[f64::from(t)], &[Some(f64::from(t % 2))], 1.0, 1.0);
        }
        assert_eq!(
            m.terms_of(0, &[3.0], 0).is_some(),
            leans,
            "{leaf_prediction:?} {merit_preprune}"
        );
    }
}

/// A leaf's lean terms are `(d · (e_y − s), d · d)` with `d = p − s`, `s` the
/// class shares, `p` naive Bayes's probabilities and `e_y` the row's class as
/// a one-hot. A leaf with no weight, or not observing, has none.
#[test]
fn lean_terms_are_the_two_reads_difference_against_the_row() {
    let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_classes: 3,
        grace_period: 1e12,
        ..Default::default()
    })
    .unwrap();
    assert!(m.terms_of(0, &[1.0], 0).is_none(), "no weight");
    for t in 0..30u8 {
        let c = t % 5 % 3;
        let x = f64::from(c) * 2.0 + f64::from(t % 7) / 3.0;
        m.step(&[x], &[Some(f64::from(c))], 1.0, 1.0);
    }
    let mut bayes = m.clone();
    bayes.cfg.leaf_prediction = LeafPrediction::NaiveBayes;
    let x = [2.5];
    let p = bayes.predict(&x, 1.0).pred[1..].to_vec();
    let counts = m.leaves[0].counts.clone();
    let total: f64 = counts.iter().sum();
    for y in 0..3 {
        let (mut cov, mut var) = (0.0, 0.0);
        for c in 0..3 {
            let s = counts[c] / total;
            let d = p[c] - s;
            cov += d * (f64::from(u8::from(c == y)) - s);
            var += d * d;
        }
        let (got_cov, got_var) = m.terms_of(0, &x, y).expect("it leans");
        assert!((got_cov - cov).abs() < 1e-12, "{y}: {got_cov} {cov}");
        assert!((got_var - var).abs() < 1e-12, "{y}: {got_var} {var}");
    }
    m.leaves[0].active = false;
    assert!(m.terms_of(0, &x, 0).is_none(), "not observing");
}

/// An alternate's row goes left at a threshold, as the main tree's does.
#[test]
fn an_alternates_row_is_routed_as_the_main_trees() {
    let mut m = shadowed();
    m.leaves.push(ClfLeaf::new(1, vec![0.0; 2], true));
    m.leaves.push(ClfLeaf::new(1, vec![0.0; 2], true));
    m.branches.push(ClfBranch {
        feature: 0,
        threshold: 0.5,
        left: NodeRef::Leaf(2),
        right: NodeRef::Leaf(3),
    });
    for (x, leaf, link) in [
        (0.25, 2, Link::Left(0)),
        (0.5, 2, Link::Left(0)),
        (0.75, 3, Link::Right(0)),
    ] {
        let got = m.alt_leaf_of(NodeRef::Branch(0), Link::LeafAlt(0), &[x]);
        assert!(got == (leaf, link), "{x}: {}", got.0);
    }
}

/// The leaves of a subtree that joins the main tree: one that had stopped
/// observing is marked for the cap to take up again, the others left as they
/// are.
#[test]
fn a_joining_subtrees_stopped_leaves_are_marked_for_the_cap() {
    let mut m = shadowed();
    m.leaves.push(ClfLeaf::new(1, vec![0.0; 2], true));
    m.leaves.push(ClfLeaf::new(1, vec![0.0; 2], true));
    m.leaves[3].active = false;
    m.branches.push(ClfBranch {
        feature: 0,
        threshold: 0.5,
        left: NodeRef::Leaf(2),
        right: NodeRef::Leaf(3),
    });
    m.free_alt_leaves(NodeRef::Branch(0));
    let capped: Vec<bool> = m.leaves.iter().map(|l| l.capped).collect();
    assert_eq!(capped, [false, false, false, true]);
}

#[test]
fn the_branches_above_a_walk_are_renumbered() {
    let mut above = [2, 0];
    remap_above(&mut above, &[5, 6, 7]);
    assert_eq!(above, [7, 5]);
}
