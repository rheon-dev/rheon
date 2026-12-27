//! `alternates`' byte accounting: what a tree with alternates weighs, and the
//! two thresholds a new alternate node has to pass, checked against the sizes
//! of the tree that would then exist; and the way a row takes through an
//! alternate.

use super::super::qo::TargetVar;
use super::super::{RegBranch, RegLeafPrediction};
use super::*;
use crate::HoeffdingTreeRegressor;
use crate::tree_drift::AlternateCfg;

fn settings(share: f64) -> HoeffdingTreeRegressorCfg {
    let mut c = HoeffdingTreeRegressorCfg {
        n_features: 2,
        n_targets: 1,
        alternates: Some(AlternateCfg::with_share(share)),
        ..Default::default()
    };
    c.leaf_prediction = RegLeafPrediction::Mean;
    c
}

fn leaf(depth: u16, active: bool) -> RegLeaf {
    let mut lf = RegLeaf::new(
        depth,
        TargetVar::default(),
        0.0,
        usize::MAX,
        true,
        Vec::new(),
    );
    lf.active = active;
    lf
}

fn branch(left: u32, right: u32) -> RegBranch {
    RegBranch {
        feature: 0,
        threshold: 0.5,
        left: NodeRef::Leaf(left),
        right: NodeRef::Leaf(right),
    }
}

fn alternate(root: NodeRef) -> RegWatch {
    RegWatch {
        alt: Some(RegAlt {
            root,
            race: AltRace::default(),
        }),
        ..Default::default()
    }
}

/// A main tree of one split and two leaves.
fn main_tree(cfg: &HoeffdingTreeRegressorCfg) -> RegTree {
    let m = HoeffdingTreeRegressor::new(cfg.clone()).unwrap();
    let mut t = m.trees[0].clone();
    t.leaves = vec![leaf(1, true), leaf(1, true)];
    t.branches = vec![branch(0, 1)];
    t.root = NodeRef::Branch(0);
    t.watches = vec![RegWatch::default()];
    t.leaf_watches = vec![RegWatch::default(); 2];
    t
}

/// The same with an alternate of one split at the root (one of its leaves
/// inactive) and an alternate of one leaf at the left leaf.
fn with_alternates(cfg: &HoeffdingTreeRegressorCfg) -> RegTree {
    let mut t = main_tree(cfg);
    t.leaves
        .extend([leaf(1, true), leaf(1, false), leaf(2, true)]);
    t.leaf_watches.resize(5, RegWatch::default());
    t.branches.push(branch(2, 3));
    t.watches.push(RegWatch::default());
    t.watches[0] = alternate(NodeRef::Branch(1));
    t.leaf_watches[0] = alternate(NodeRef::Leaf(4));
    t
}

/// The tree's packed bytes and its alternates' active observers, within
/// `cap`, the alternates within their share of it.
fn fits(t: &RegTree, cfg: &HoeffdingTreeRegressorCfg, cap: u64) -> bool {
    let (alt, observers) = t.alt_bytes(cfg);
    alt <= cfg.alternates.unwrap().budget(cap)
        && t.struct_bytes_with(cfg, 0, 0, 0) + observers <= cap
}

/// What the alternates weigh without their observers is what they add to the
/// tree's packed bytes.
#[test]
fn the_alternates_bytes_are_what_they_add_to_the_tree() {
    let cfg = settings(0.5);
    let t = with_alternates(&cfg);
    let (alt, observers) = t.alt_bytes(&cfg);
    assert_eq!(observers, 2 * cfg.obs_reserve());
    let added =
        t.struct_bytes_with(&cfg, 0, 0, 0) - main_tree(&cfg).struct_bytes_with(&cfg, 0, 0, 0);
    assert_eq!(alt - observers, added);
}

/// The bytes asked for with more leaves, branches and alternates are those of
/// the tree that has them.
#[test]
fn the_bytes_with_more_nodes_are_the_grown_trees() {
    let cfg = settings(0.5);
    let t = with_alternates(&cfg);
    let mut grown = t.clone();
    for _ in 0..3 {
        grown.leaves.push(leaf(1, false));
        grown.leaf_watches.push(RegWatch::default());
    }
    for _ in 0..2 {
        grown.branches.push(branch(0, 1));
        grown.watches.push(RegWatch::default());
    }
    grown.watches[1] = alternate(NodeRef::Leaf(5));
    assert_eq!(
        t.struct_bytes_with(&cfg, 3, 2, 1),
        grown.struct_bytes_with(&cfg, 0, 0, 0)
    );
}

/// An alternate's leaf may split exactly where the tree holding the split
/// would still fit: at every cap across both thresholds, at a share that
/// binds and at one that does not.
#[test]
fn an_alternate_splits_where_the_split_tree_fits() {
    for share in [0.2, 0.999] {
        let cfg = settings(share);
        let t = with_alternates(&cfg);
        let mut split = t.clone();
        split.leaves.push(leaf(3, true));
        split.leaf_watches.push(RegWatch::default());
        split.branches.push(branch(4, 5));
        split.watches.push(RegWatch::default());
        split.leaf_watches[0] = alternate(NodeRef::Branch(2));
        let top = 2 * split
            .alt_bytes(&cfg)
            .0
            .max(split.struct_bytes_with(&cfg, 0, 0, 0))
            + 2 * split.alt_bytes(&cfg).1;
        let top = (top as f64 / share) as u64;
        let (mut yes, mut no) = (false, false);
        for cap in 0..top {
            let may = t.may_grow_alt(&cfg, cap);
            assert_eq!(may, fits(&split, &cfg, cap), "share {share}, cap {cap}");
            yes |= may;
            no |= !may;
        }
        assert!(yes && no, "share {share}");
    }
}

/// A new alternate is grown exactly where the tree holding it fits.
#[test]
fn an_alternate_is_grown_where_the_tree_with_it_fits() {
    for share in [0.2, 0.999] {
        let cfg = settings(share);
        let t = with_alternates(&cfg);
        let mut grown = t.clone();
        grown.spawn_alt(At::Leaf(1), 1, &cfg, u64::MAX);
        assert!(grown.leaf_watches[1].alt.is_some());
        let top = 2 * grown
            .alt_bytes(&cfg)
            .0
            .max(grown.struct_bytes_with(&cfg, 0, 0, 0))
            + 2 * grown.alt_bytes(&cfg).1;
        let top = (top as f64 / share) as u64;
        let (mut yes, mut no) = (false, false);
        for cap in 0..top {
            let want = fits(&grown, &cfg, cap);
            let mut m = t.clone();
            m.spawn_alt(At::Leaf(1), 1, &cfg, cap);
            let got = m.n_live_alternates() == 3;
            assert_eq!(got, want, "share {share}, cap {cap}");
            yes |= got;
            no |= !got;
        }
        assert!(yes && no, "share {share}");
    }
}

/// Alternates dropped for the cap are counted as pruned, each once.
#[test]
fn alternates_dropped_for_the_cap_are_counted() {
    let cfg = settings(0.5);
    let mut t = with_alternates(&cfg);
    t.fit_alternates_to_cap(&cfg, u64::MAX);
    assert_eq!((t.n_live_alternates(), t.drift_counts.pruned), (2, 0));
    t.fit_alternates_to_cap(&cfg, 0);
    assert_eq!((t.n_live_alternates(), t.drift_counts.pruned), (0, 2));
    assert_eq!((t.leaves.len(), t.branches.len()), (2, 1));
}

/// A row goes left in an alternate at or below the threshold, and the link
/// says where the leaf it reaches hangs.
#[test]
fn a_row_takes_its_side_of_an_alternates_split() {
    let cfg = settings(0.5);
    let t = with_alternates(&cfg);
    for (v, leaf, link) in [
        (0.25, 2, Link::Left(1)),
        (0.5, 2, Link::Left(1)),
        (0.75, 3, Link::Right(1)),
    ] {
        assert_eq!(
            t.alt_leaf_of(NodeRef::Branch(1), Link::Alt(0), &[v, 0.0]),
            (leaf, link),
            "x {v}"
        );
    }
    let at = Link::LeafAlt(0);
    assert_eq!(t.alt_leaf_of(NodeRef::Leaf(4), at, &[0.0, 0.0]), (4, at));
}

/// A linear-free leaf's watch scale needs more than one effective row: the
/// reliability denominator `n − Σw²/n` above `8εn`, not at it.
#[test]
fn the_watch_scale_needs_more_than_one_effective_row() {
    let cfg = settings(0.5);
    let mut t = main_tree(&cfg);
    for (w2, want) in [
        (1.0 - 8.0 * f64::EPSILON, None),
        (1.0 - 16.0 * f64::EPSILON, Some(2.0_f64.sqrt() / 2.0)),
    ] {
        t.leaves[0].stats.n = 1.0;
        t.leaves[0].stats.s = 8.0 * f64::EPSILON;
        t.leaves[0].stats_w2 = w2;
        assert_eq!(t.watch_scale_at(0), want, "w2 {w2}");
    }
}

/// Under `alternates` the conformal calibration takes the row's error from
/// the emitted prediction, over the emitting leaf's scale.
#[test]
fn a_drifting_tree_calibrates_on_the_emitted_error() {
    let mut cfg = settings(0.5);
    cfg.leaf_interval = vec![0.9];
    cfg.leaf_interval_kind = crate::normalized_conformal::LeafIntervalKind::Conformal;
    let mut t = main_tree(&cfg);
    t.leaves[0].stats.update(1.0, 1.0);
    t.leaves[0].stats.update(5.0, 1.0);
    t.leaves[0].stats_w2 = 2.0;
    let scale = t.leaf_scale_at(0).unwrap();
    assert!((scale - 8.0_f64.sqrt()).abs() < 1e-12);
    let mut want = t.leaf_conformal.clone().unwrap();
    want.push((10.0 - 4.0) / scale, 1.0);
    let read = RegPathRead::default();
    t.learn_with_drift(
        &[0.0, 0.0],
        10.0,
        1.0,
        1.0,
        0,
        4.0,
        &read,
        &cfg,
        None,
        u64::MAX,
    );
    assert_eq!(
        rmp_serde::to_vec_named(&t.leaf_conformal).unwrap(),
        rmp_serde::to_vec_named(&Some(want)).unwrap()
    );
}

/// Under `alternates` a capped leaf is reconsidered only every grace period
/// times the number of active leaves: not on a grace period alone.
#[test]
fn a_drifting_tree_reconsiders_its_capped_leaves_on_its_own_rows() {
    let mut cfg = settings(0.5);
    cfg.grace_period = 4.0;
    let mut t = main_tree(&cfg);
    t.leaves.push(leaf(2, false));
    t.leaf_watches.push(RegWatch::default());
    t.branches.push(branch(1, 2));
    t.watches.push(RegWatch::default());
    t.branches[0].right = NodeRef::Branch(1);
    for (l, s) in [1.0, 2.0, 100.0].into_iter().enumerate() {
        t.leaves[l].stats.s = s;
    }
    t.leaves[2].capped = true;
    let cap = t.struct_bytes_with(&cfg, 0, 0, 0) + 2 * cfg.obs_reserve();
    let read = RegPathRead::default();
    for (rows, active) in [(3, [true, true, false]), (7, [false, true, true])] {
        let mut m = t.clone();
        m.rows_learned = rows;
        m.learn_with_drift(&[0.0, 0.0], 0.0, 1.0, 1.0, 0, 0.0, &read, &cfg, None, cap);
        let got: Vec<bool> = m.leaves.iter().map(|l| l.active).collect();
        assert_eq!(got, active, "row {}", rows + 1);
    }
}

/// An alternate that joins the main tree hands its cap the leaves it can
/// still grow: the inactive ones below the depth limit, and no others.
#[test]
fn a_promoted_alternates_inactive_leaves_are_handed_to_the_cap() {
    let mut cfg = settings(0.5);
    cfg.max_depth = Some(3);
    let mut t = main_tree(&cfg);
    t.leaves = vec![leaf(2, false), leaf(3, false), leaf(2, true)];
    t.leaf_watches = vec![RegWatch::default(); 3];
    t.branches = vec![branch(0, 1), branch(0, 2)];
    t.branches[1].left = NodeRef::Branch(0);
    t.watches = vec![RegWatch::default(); 2];
    t.free_alt_leaves(NodeRef::Branch(1), &cfg);
    let capped: Vec<bool> = t.leaves.iter().map(|l| l.capped).collect();
    assert_eq!(capped, [true, false, false]);
}

/// The branches above a walk follow a renumbering.
#[test]
fn the_branches_above_a_walk_follow_a_renumbering() {
    let mut above = [2, 0];
    remap_above(&mut above, &[1, u32::MAX, 0]);
    assert_eq!(above, [0, 1]);
}

/// A leaf's read against a target: past the spread by more than the margin,
/// and closer than another read by more than half of both.
#[test]
fn a_read_is_compared_within_its_margin() {
    let read = |pred: f64, scale: Option<f64>, slack: f64| LeafRead { pred, scale, slack };
    let r = read(0.0, Some(1.0), 0.25);
    assert_eq!(r.exceeds(1.25), Some(false));
    assert_eq!(r.exceeds(1.25_f64.next_up()), Some(true));
    assert_eq!(r.exceeds(-1.5), Some(true));
    assert_eq!(read(0.0, None, 0.25).exceeds(9.0), None);
    assert_eq!(read(f64::NAN, Some(1.0), 0.0).exceeds(9.0), None);
    assert_eq!(LeafRead::NONE.exceeds(9.0), None);

    // Between 1 and 3 the residuals differ by `2 y - 4`; the margin is half
    // of 0.25 + 0.75.
    let (a, b) = (read(1.0, None, 0.25), read(3.0, None, 0.75));
    assert_eq!(a.closer(&b, 2.25), None);
    assert_eq!(a.closer(&b, 2.25_f64.next_up()), Some(false));
    assert_eq!(a.closer(&b, 1.75), None);
    assert_eq!(a.closer(&b, 1.75_f64.next_down()), Some(true));
    assert_eq!(b.closer(&a, 1.5), Some(false));
    assert_eq!(a.closer(&LeafRead::NONE, 1.0), None);
    assert_eq!(LeafRead::NONE.closer(&a, 1.0), None);
    assert_eq!(
        read(1.0, None, 0.0).closer(&read(3.0, None, 0.0), 2.0),
        None
    );
}

/// A leaf's margin is taken at the tree's rows, its prediction and its
/// targets' spread; an empty leaf reads nothing.
#[test]
fn a_leaf_s_margin_is_that_of_its_mean() {
    let cfg = settings(0.5);
    let mut t = main_tree(&cfg);
    t.rows_learned = 12;
    t.leaves[0].stats = TargetVar {
        n: 4.0,
        mean: -2.0,
        s: 16.0,
    };
    t.leaves[0].stats_w2 = 4.0;
    let r = t.leaf_read(0, &[0.0, 0.0], &cfg);
    assert_eq!((r.pred, r.scale), (-2.0, t.watch_scale_at(0)));
    assert_eq!(r.slack, 16.0 * f64::EPSILON * 8.0);
    let empty = t.leaf_read(1, &[0.0, 0.0], &cfg);
    assert_eq!(empty.exceeds(1.0), None);
    assert_eq!(empty.slack, 0.0);
}
