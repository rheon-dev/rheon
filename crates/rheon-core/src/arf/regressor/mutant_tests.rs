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

/// A tree of one leaf of weight 1e9 at `mean`, which a row barely moves.
fn stump(c: &ArfRegressorCfg, mean: f64) -> ArfRegTree {
    let mut tree = ArfRegTree::new(c, c.draw_stream(), 0, &mut 0);
    let mut stats = TargetVar::default();
    stats.update(mean, 1e9);
    tree.leaves[0].stats = stats;
    tree.leaves[0].stats_w2 = 1e9;
    tree.target_weight = 1e9;
    tree
}

/// A leaf's cfg with a mean alone at it, two features and no detector.
fn plain() -> ArfRegressorCfg {
    ArfRegressorCfg {
        leaf_prediction: RegLeafPrediction::Mean,
        ..cfg()
    }
}

/// A forest of one target whose members predict `means`.
fn forest(c: &ArfRegressorCfg, means: &[f64]) -> ArfRegressor {
    let c = ArfRegressorCfg {
        n_models: means.len(),
        ..c.clone()
    };
    let mut m = ArfRegressor::new(c.clone()).unwrap();
    for (member, &mean) in m.targets[0].members.iter_mut().zip(means) {
        member.tree = stump(&c, mean);
    }
    (m.w_sum, m.targets[0].target_weight) = (5.0, 5.0);
    m
}

fn scored(m: &ArfRegressor) -> Step {
    let mut out = Step::default();
    m.predict_into(&[1.0, 2.0], 1.0, &mut out);
    out
}

#[test]
fn a_forest_answers_the_median_or_the_mean_of_its_members() {
    use ArfAggregation::{Mean, Median};
    let means = [1.0, 2.0, 7.0, 10.0];
    for (rule, want) in [(Median, 4.5), (Mean, 5.0)] {
        let c = ArfRegressorCfg {
            aggregation: rule,
            ..plain()
        };
        assert_eq!(scored(&forest(&c, &means)).pred, [want]);
        assert_eq!(
            scored(&forest(&c, &means[..3])).pred,
            [if rule == Median { 2.0 } else { 10.0 / 3.0 }]
        );
        assert_eq!(scored(&forest(&c, &[3.0])).pred, [3.0]);
    }
}

/// The inverse-error weight of member `i` is `(E - e_i) / sum_j (E - e_j)`,
/// `E` the sum of the members' errors.
fn weighted(mse: &[f64], preds: &[f64], rule: ArfAggregation) -> f64 {
    let ready: Vec<(f64, f64)> = preds.iter().zip(mse).map(|(&p, &e)| (p, e)).collect();
    aggregate_predictions(&ready, rule, true)
}

#[test]
fn members_vote_by_how_little_they_have_erred() {
    use ArfAggregation::{Mean, Median};
    // Errors 1, 2, 3 weigh 5, 4 and 3 of 12.
    let preds = [1.0, 2.0, 9.0];
    let mse = [1.0, 2.0, 3.0];
    let want = (5.0 * 1.0 + 4.0 * 2.0 + 3.0 * 9.0) / 12.0;
    assert!((weighted(&mse, &preds, Mean) - want).abs() < 1e-14);
    // The median is where the weights cumulate past a half.
    assert_eq!(weighted(&mse, &preds, Median), 2.0);
    // At exactly a half, the mean of the two around it: errors 1, 1 weigh
    // one half each.
    assert_eq!(weighted(&[1.0, 1.0], &[4.0, 1.0], Median), 2.5);
    assert_eq!(weighted(&[1.0; 4], &[8.0, 1.0, 2.0, 4.0], Median), 3.0);
    // Below the half the next member decides: errors 2, 1, 1 weigh 1/4,
    // 3/8 and 3/8.
    assert_eq!(weighted(&[2.0, 1.0, 1.0], &[1.0, 5.0, 9.0], Median), 5.0);
    // Members that have not erred, or whose errors overflow, count alike.
    for mse in [[0.0; 3], [1e308, 0.0, 0.0]] {
        assert_eq!(weighted(&mse, &preds, Mean), 4.0);
        assert_eq!(weighted(&mse, &preds, Median), 2.0);
    }
    let unweighted = |p: &[f64], rule| {
        let ready: Vec<(f64, f64)> = p.iter().map(|&p| (p, 1.0)).collect();
        aggregate_predictions(&ready, rule, false)
    };
    assert_eq!(unweighted(&[9.0, 1.0, 2.0, 4.0], Median), 3.0);
    assert_eq!(unweighted(&[9.0, 1.0, 2.0], Median), 2.0);
    assert_eq!(unweighted(&[9.0, 1.0, 2.0], Mean), 4.0);
}

#[test]
fn a_forest_withholds_below_its_floor_and_names_why() {
    let mut m = forest(&plain(), &[1.0, 3.0]);
    m.cfg.min_weight = 5.0;
    assert_eq!(scored(&m).pred, [2.0]);
    m.cfg.min_weight = 6.0;
    let out = scored(&m);
    assert!(out.pred[0].is_nan());
    assert_eq!(out.withheld, Reason::NotIdentified);
    m.w_sum = 0.0;
    assert_eq!(scored(&m).withheld, Reason::WarmRows);
    let mut none = m.clone();
    none.cfg.min_weight = 0.0;
    none.targets[0].target_weight = 0.0;
    assert!(scored(&none).pred[0].is_nan());
    let mut unready = none.clone();
    unready.targets[0].target_weight = 1.0;
    for x in &mut unready.targets[0].members {
        x.tree.target_weight = 0.0;
    }
    assert!(scored(&unready).pred[0].is_nan());
    for (n_eff, want) in [(0.0, Reason::WarmRows), (3.0, Reason::NotIdentified)] {
        let mut out = Step {
            pred: vec![f64::NAN],
            n_eff,
            ..Default::default()
        };
        m.name_nulls(&mut out);
        assert_eq!(out.withheld, want);
    }
}

#[test]
fn a_row_the_forest_cannot_read_is_refused() {
    let m = forest(&plain(), &[1.0, 3.0]);
    let refused = |x: &[f64], d: f64| {
        let mut out = Step {
            pred: vec![7.0],
            ..Default::default()
        };
        m.predict_into(x, d, &mut out);
        assert_eq!(out.pred.len(), 1, "{x:?} {d}");
        out.pred[0].is_nan() && out.n_eff == 5.0
    };
    let inf = f64::INFINITY;
    assert!(!refused(&[1.0, 2.0], 0.0));
    assert!(refused(&[1.0], 1.0));
    assert!(refused(&[1.0, f64::NAN], 1.0));
    assert!(refused(&[1.0, 2.0], inf));
    assert!(refused(&[1.0, 2.0], -1.0));
    let refused = |x: &[f64], y: &[Option<f64>], d: f64, w: f64| {
        let mut fed = m.clone();
        let mut out = Step::default();
        fed.learn_into(x, y, d, w, &mut out);
        assert_eq!(out.pred.len(), 1);
        out.pred[0].is_nan() && fed == m
    };
    let y = [Some(1.0)];
    assert!(refused(&[1.0], &y, 1.0, 1.0));
    assert!(refused(&[1.0, 2.0], &[Some(1.0), Some(1.0)], 1.0, 1.0));
    assert!(refused(&[1.0, f64::NAN], &y, 1.0, 1.0));
    assert!(refused(&[1.0, 2.0], &y, inf, 1.0));
    assert!(refused(&[1.0, 2.0], &y, -1.0, 1.0));
    assert!(refused(&[1.0, 2.0], &y, 1.0, inf));
    assert!(refused(&[1.0, 2.0], &y, 1.0, -1.0));
    let mut fed = m.clone();
    let mut out = Step::default();
    fed.learn_into(&[1.0, 2.0], &y, 0.0, 0.0, &mut out);
    assert_eq!((out.pred[0], &fed), (2.0, &m));
    fed.w_sum = 0.0;
    fed.learn_into(&[1.0, 2.0], &[None], 1.0, f64::MIN_POSITIVE, &mut out);
    assert_eq!(fed.w_sum, f64::MIN_POSITIVE);
}

#[test]
fn each_member_is_charged_the_row_it_named() {
    let mut m = forest(&plain(), &[1.0, 3.0]);
    let mut out = Step::default();
    m.learn_into(&[1.0, 2.0], &[Some(5.0)], 1.0, 2.0, &mut out);
    assert_eq!(out.pred, [2.0]);
    assert_eq!((m.w_sum, m.targets[0].target_weight), (7.0, 7.0));
    let charged: Vec<(f64, f64)> = m.targets[0]
        .members
        .iter()
        .map(|x| (x.sq_err_sum, x.total_weight))
        .collect();
    assert_eq!(charged, [(32.0, 2.0), (8.0, 2.0)]);
    m.learn_into(&[1.0, 2.0], &[Some(1.0)], 1.0, 1.0, &mut out);
    let members = &m.targets[0].members;
    assert!((members[0].sq_err_sum - 32.0).abs() < 1e-6);
    assert!((members[1].sq_err_sum - 12.0).abs() < 1e-6);
    // Each row a target learns moves its draws on.
    assert_eq!(m.targets[0].rows_learned, 2);
}

#[test]
fn a_member_that_errs_more_warns_and_drifts() {
    let c = ArfRegressorCfg {
        adwin_delta: Some(0.001),
        warning_delta: Some(0.01),
        grace_period: 1e12,
        ..plain()
    };
    let mut m = forest(&c, &[0.0; 2]);
    let mut out = Step::default();
    for i in 0..400 {
        let y = if i < 200 { 0.0 } else { 100.0 };
        m.learn_into(&[1.0, 2.0], &[Some(y)], 1.0, 1.0, &mut out);
    }
    for (mi, x) in m.targets[0].members.iter().enumerate() {
        assert!(x.n_warnings > 0 && x.n_drifts > 0, "member {mi}");
    }
}

#[test]
fn a_member_with_no_row_has_no_error() {
    let c = plain();
    let mut member = ArfRegMember::new(&c, c.draw_stream(), 0);
    assert_eq!(member.mse(), 0.0);
    (member.sq_err_sum, member.total_weight) = (6.0, 4.0);
    assert_eq!(member.mse(), 1.5);
    // An error past a double is the largest one.
    (member.sq_err_sum, member.total_weight) = (f64::MAX, 0.5);
    assert_eq!(member.mse(), f64::MAX);
}

#[test]
fn members_draw_and_learn_their_own_rows() {
    let c = ArfRegressorCfg {
        n_features: 64,
        n_models: 8,
        max_features: ArfMaxFeatures::Sqrt,
        ..plain()
    };
    let mut m = ArfRegressor::new(c).unwrap();
    let subspaces: Vec<Vec<u32>> = m.targets[0]
        .members
        .iter()
        .map(|x| x.tree.leaves[0].subspace.clone())
        .collect();
    assert!(subspaces[1..].iter().any(|s| s != &subspaces[0]));
    let mut out = Step::default();
    for _ in 0..20 {
        m.learn_into(&[1.0; 64], &[Some(1.0)], 1.0, 1.0, &mut out);
    }
    let weights: Vec<f64> = m.targets[0]
        .members
        .iter()
        .map(|x| x.tree.target_weight)
        .collect();
    assert!(weights[1..].iter().any(|&w| w != weights[0]), "{weights:?}");
}

#[test]
fn a_forest_counts_its_members_trees_and_alarms() {
    let c = ArfRegressorCfg {
        n_targets: 2,
        n_models: 3,
        emit_n_replaced: true,
        ..cfg()
    };
    let mut m = ArfRegressor::new(c.clone()).unwrap();
    assert_eq!(m.cfg(), &c);
    assert_eq!(
        (m.n_features(), m.n_targets(), m.n_outputs(), m.n_models()),
        (2, 2, 2, 3)
    );
    assert_eq!(
        (
            OnlineModel::n_features(&m),
            OnlineModel::n_targets(&m),
            OnlineModel::n_outputs(&m)
        ),
        (2, 2, 2)
    );
    for (t, m_) in m.targets.iter_mut().enumerate() {
        for (i, x) in m_.members.iter_mut().enumerate() {
            (x.n_warnings, x.n_drifts) = ((10 * t + i) as u64, (10 * t + i + 1) as u64);
        }
    }
    (
        m.w_sum,
        m.targets[0].target_weight,
        m.targets[1].target_weight,
    ) = (2.5, 1.5, 0.5);
    assert_eq!(m.n_eff(), 2.5);
    assert_eq!((m.target_weight(0), m.target_weight(1)), (1.5, 0.5));
    assert_eq!((m.n_warnings_detected(), m.n_drifts_detected()), (36, 42));
    assert_eq!(
        [
            m.n_warnings_for(0, 2),
            m.n_warnings_for(1, 2),
            m.n_warnings_for(1, 3),
            m.n_warnings_for(2, 0)
        ],
        [Some(2), Some(12), None, None]
    );
    assert_eq!(
        [
            m.n_drifts_for(0, 2),
            m.n_drifts_for(1, 2),
            m.n_drifts_for(1, 3),
            m.n_drifts_for(2, 0)
        ],
        [Some(3), Some(13), None, None]
    );
    assert_eq!(
        m.counts_extra(),
        Some(Extra::Counts {
            counts: vec![6.0, 36.0]
        })
    );
    m.cfg.emit_n_replaced = false;
    assert_eq!(m.counts_extra(), None);
    let mut out = Vec::new();
    assert!(m.target_n_eff_into(&mut out));
    assert_eq!(out, [1.5, 0.5]);
    assert_eq!((m.n_background_trees(), m.total_leaves()), (0, 6));
    let stream = m.cfg.draw_stream();
    m.targets[0].members[0].background = Some(ArfRegTree::new(&m.cfg, stream, 0, &mut 0));
    m.targets[1].members[1].background = Some(ArfRegTree::new(&m.cfg, stream, 4, &mut 0));
    assert_eq!(m.n_background_trees(), 2);
    let lf = m.targets[0].members[0].tree.leaves[0].clone();
    m.targets[0].members[0].tree = split_tree(vec![lf.clone(), lf.clone(), lf]);
    assert_eq!((m.total_leaves(), m.total_branches()), (8, 2));
    let member = &m.targets[0].members[0];
    let bg = member.background.as_ref().unwrap();
    assert_eq!(
        member.state_bytes(&m.cfg),
        member.tree.state_bytes(&m.cfg) + bg.state_bytes(&m.cfg)
    );
    let trees: u64 = m
        .targets
        .iter()
        .flat_map(|t| t.members.iter())
        .map(|x| x.state_bytes(&m.cfg))
        .sum();
    assert_eq!(m.state_bytes(), m.cfg.fixed_overhead_bytes() + trees);
}

/// A tree of splits at 0 on the first feature, its leaves as given.
fn split_tree(leaves: Vec<ArfRegLeaf>) -> ArfRegTree {
    let branches = (0..leaves.len() - 1)
        .map(|i| ArfRegBranch {
            feature: 0,
            threshold: 0.0,
            left: NodeRef::Leaf(i as u32),
            right: NodeRef::Leaf(i as u32 + 1),
        })
        .collect();
    ArfRegTree {
        root: NodeRef::Branch(0),
        branches,
        leaves,
        target_weight: 0.0,
        rows_learned: 0,
    }
}

#[test]
fn a_tree_of_the_wrong_shape_is_refused() {
    let c = ArfRegressorCfg {
        max_depth: Some(2),
        ..cfg()
    };
    let lin = Some(LeafLinear::new(2, &c.leaf_model));
    let lf = || {
        ArfRegLeaf::new(
            1,
            TargetVar::default(),
            0.0,
            2,
            vec![0, 1],
            lin.clone(),
            true,
            Vec::new(),
        )
    };
    let tree = split_tree(vec![lf(), lf()]);
    assert!(tree.has_shape(&c));
    // Leaves at the depth cap itself are within it.
    let mut shallow = tree.clone();
    for lf in &mut shallow.leaves {
        lf.active = false;
    }
    let at_cap = ArfRegressorCfg {
        max_depth: Some(1),
        ..c.clone()
    };
    assert!(shallow.has_shape(&at_cap));
    let refused = |c: &ArfRegressorCfg, edit: &dyn Fn(&mut ArfRegTree)| {
        let mut t = tree.clone();
        edit(&mut t);
        !t.has_shape(c)
    };
    let inf = f64::INFINITY;
    for bad in [-1.0, inf, f64::NAN] {
        assert!(refused(&c, &|t| t.target_weight = bad), "{bad}");
        assert!(refused(&c, &|t| t.leaves[0].stats_w2 = bad), "{bad}");
        assert!(
            refused(&c, &|t| t.leaves[0].last_split_attempt = bad),
            "{bad}"
        );
        assert!(
            refused(&c, &|t| t.leaves[0].last_split_attempt_w2 = bad),
            "{bad}"
        );
    }
    assert!(refused(&c, &|t| t.leaves[0].stats.mean = f64::NAN));
    assert!(refused(&c, &|t| t.leaves[0].capped = true));
    assert!(refused(&c, &|t| {
        t.leaves[0].subspace.pop();
    }));
    assert!(refused(&c, &|t| t.root = NodeRef::Branch(5)));
    assert!(refused(&c, &|t| t.branches[0].left = NodeRef::Leaf(7)));
    assert!(refused(&c, &|t| t.branches[0].feature = 2));
    assert!(refused(&c, &|t| t.branches[0].threshold = f64::NAN));
    assert!(refused(&c, &|t| t.leaves[0].depth = 2));
    // An inactive leaf holds no observer and no seeded radius.
    assert!(refused(&c, &|t| {
        t.leaves[0].active = false;
        t.leaves[0].obs = Some(vec![QoObserver::default(); 2]);
    }));
    assert!(refused(&c, &|t| {
        t.leaves[0].active = false;
        t.leaves[0].pending_radii = vec![1.0; 2];
    }));
    // Radii are seeded only for adaptive observers not yet made, one a
    // feature, each finite and at least 0.
    let mut seeded = tree.clone();
    seeded.leaves[0].active = true;
    seeded.leaves[0].pending_radii = vec![0.0, 1.0];
    assert!(seeded.has_shape(&c));
    let fixed = ArfRegressorCfg {
        radius: Some(0.5),
        ..c.clone()
    };
    assert!(!seeded.has_shape(&fixed));
    let radii = |r: Vec<f64>| {
        let mut t = seeded.clone();
        t.leaves[0].pending_radii = r;
        !t.has_shape(&c)
    };
    assert!(radii(vec![1.0]));
    for bad in [-1.0, inf, f64::NAN] {
        assert!(radii(vec![1.0, bad]), "{bad}");
    }
    let mut both = seeded.clone();
    both.leaves[0].obs = Some(vec![QoObserver::new_adaptive_provisional(); 2]);
    assert!(!both.has_shape(&c));
    let mut wrong = tree.clone();
    wrong.leaves[0].obs = Some(vec![QoObserver::new_adaptive_provisional(); 1]);
    assert!(!wrong.has_shape(&c));
}

#[test]
fn a_restored_forest_with_a_damaged_weight_or_member_is_refused() {
    let m = forest(&plain(), &[1.0, 3.0]);
    assert!(m.sound());
    let bad = |edit: &dyn Fn(&mut ArfRegressor)| {
        let mut t = m.clone();
        edit(&mut t);
        !t.sound()
    };
    for v in [-1.0, f64::INFINITY] {
        assert!(bad(&|t| t.w_sum = v), "w_sum {v}");
        assert!(bad(&|t| t.targets[0].target_weight = v), "target {v}");
        assert!(bad(&|t| t.targets[0].members[0].sq_err_sum = v), "err {v}");
        assert!(
            bad(&|t| t.targets[0].members[0].total_weight = v),
            "total {v}"
        );
    }
    let mut both = plain();
    (both.adwin_delta, both.warning_delta) = (Some(0.001), Some(0.01));
    let full = ArfRegressor::new(both).unwrap();
    assert!(full.sound());
    let bad = |edit: &dyn Fn(&mut ArfRegMember)| {
        let mut t = full.clone();
        edit(&mut t.targets[0].members[0]);
        !t.sound()
    };
    assert!(bad(&|x| x.warning_detector = None));
    assert!(bad(&|x| x.drift_detector = None));
    let other = Adwin::new(arf_adwin_cfg(0.5, 2048, AdwinRange::Window));
    assert!(bad(&|x| x.warning_detector = Some(other.clone())));
    assert!(bad(&|x| x.drift_detector = Some(other.clone())));
}

#[test]
fn a_cap_can_be_lowered_to_what_the_structure_needs_and_no_further() {
    let c = ArfRegressorCfg {
        n_models: 2,
        grace_period: 10.0,
        ..plain()
    };
    let mut m = ArfRegressor::new(c).unwrap();
    for i in 0..200 {
        let x = [(i % 9) as f64, (i % 4) as f64];
        m.step(&x, &[Some(f64::from(i % 9 > 4) * 10.0)], 1.0, 1.0);
    }
    let held = m.reserved_bytes();
    let cap = m.cfg.cap();
    assert_eq!(OnlineModel::held_state(&m), Some((held, cap)));
    assert_eq!(OnlineModel::grown_bytes(&m), Some(held));
    let least = m.min_cap_now();
    assert!(least > 1 && least < held, "{least} of {held}");
    let mut kept = m.clone();
    kept.try_set_state_cap(Some(least)).unwrap();
    assert_eq!(kept.cfg.max_state_bytes, Some(least));
    assert!(kept.reserved_bytes() <= least);
    assert!(m.clone().try_set_state_cap(Some(least - 1)).is_err());
    let mut set = m.clone();
    OnlineModel::set_state_cap(&mut set, Some(least));
    assert_eq!(set.cfg.max_state_bytes, Some(least));
    assert!(set.reserved_bytes() <= least);
}

#[test]
fn a_predict_with_a_floor_answers_and_keeps_the_settings() {
    let mut m = forest(&plain(), &[1.0, 3.0]);
    let out = m.predict_with_floor(&[1.0, 2.0], &[Some(1.0)], 1.0, 0.0);
    assert_eq!(out.pred, [2.0]);
    let before = m.cfg.min_weight;
    let out = m.predict_with_floor(&[1.0, 2.0], &[Some(1.0)], 1.0, 100.0);
    assert!(out.pred[0].is_nan());
    assert_eq!(m.cfg.min_weight, before);
}

/// The message a configuration's refusal carries, or none where it is taken.
fn refused_cfg(c: &ArfRegressorCfg) -> String {
    c.validate().err().unwrap_or_default()
}

#[test]
fn a_setting_is_refused_outside_its_range_and_taken_at_its_ends() {
    let base = cfg();
    let held = |name: &str, set: &dyn Fn(&mut ArfRegressorCfg, f64), good: &[f64], bad: &[f64]| {
        for (values, taken) in [(good, true), (bad, false)] {
            for &v in values {
                let mut c = base.clone();
                set(&mut c, v);
                let e = refused_cfg(&c);
                assert_eq!(e.is_empty(), taken, "{name} = {v}: {e}");
                assert!(taken || e.contains(&format!("{name} must be")), "{v}: {e}");
            }
        }
    };
    let inf = f64::INFINITY;
    held(
        "lambda_value",
        &|c, v| c.lambda_value = v,
        &[0.5, 6.0],
        &[0.0, -1.0, inf, f64::NAN],
    );
    held(
        "grace_period",
        &|c, v| c.grace_period = v,
        &[0.5, 50.0],
        &[0.0, -1.0, inf, f64::NAN],
    );
    held(
        "delta",
        &|c, v| c.delta = v,
        &[0.01, 0.999],
        &[0.0, 1.0, -0.5, 2.0, inf, f64::NAN],
    );
    held(
        "tau",
        &|c, v| c.tau = v,
        &[0.0, 0.5],
        &[-1.0, inf, f64::NAN],
    );
    held(
        "min_child_weight",
        &|c, v| c.min_child_weight = v,
        &[1.0, 5.0],
        &[0.0, 0.5, -1.0, inf, f64::NAN],
    );
    held(
        "radius",
        &|c, v| c.radius = Some(v),
        &[0.25, 2.0],
        &[0.0, -1.0, inf, f64::NAN],
    );
}

#[test]
fn the_slots_and_the_depth_are_held_to_their_ends() {
    let mut c = cfg();
    for (slots, taken) in [(2, true), (32, true), (1, false), (0, false)] {
        c.max_slots = slots;
        let e = refused_cfg(&c);
        assert_eq!(e.is_empty(), taken, "max_slots {slots}: {e}");
        assert!(taken || e.contains("max_slots must be at least 2"), "{e}");
    }
    let mut c = cfg();
    for d in [None, Some(0), Some(3), Some(u16::MAX as usize)] {
        c.max_depth = d;
        assert_eq!(refused_cfg(&c), "", "{d:?}");
    }
    c.max_depth = Some(u16::MAX as usize + 1);
    assert!(refused_cfg(&c).contains("max_depth may be"));
    c.max_depth = None;
    assert_eq!(c.effective_max_depth(), u16::MAX as usize);
    for d in [0, 1, 3] {
        c.max_depth = Some(d);
        assert_eq!(c.effective_max_depth(), d);
    }
}

/// What the forest needs is not said where another setting already refuses it.
#[test]
fn a_cap_is_not_weighed_against_a_forest_that_cannot_exist() {
    for (n_features, n_targets, n_models, slots, cap) in [
        (0, 1, 1, 32, 1),
        (2, 0, 1, 32, 1),
        (2, 1, 0, 32, 1),
        (2, 1, 1, 1, 1),
        (2, 1, 1, 32, 0),
    ] {
        let c = ArfRegressorCfg {
            n_features,
            n_targets,
            n_models,
            max_slots: slots,
            max_state_bytes: Some(cap),
            ..cfg()
        };
        let e = refused_cfg(&c);
        assert!(!e.is_empty());
        assert!(
            !e.contains("lower n_models"),
            "{n_features} {n_targets} {n_models} {slots} {cap}: {e}"
        );
    }
    let c = ArfRegressorCfg {
        max_state_bytes: Some(1),
        ..cfg()
    };
    assert!(refused_cfg(&c).contains("lower n_models"));
}

/// The bytes of a tree of `l` leaves and `b` branches over `m` features a
/// leaf, `extra` bytes a leaf for a linear model: a 24-byte header, 20 a
/// branch, and a leaf's 51 fixed bytes, 4 a feature and the model.
fn tree_bytes(m: u64, l: u64, b: u64, extra: u64) -> u64 {
    24 + 20 * b + (51 + 4 * m + extra) * l
}

#[test]
fn a_forest_counts_its_bytes_by_its_parts() {
    let linear = LeafLinearCfg::default();
    for rule in [RegLeafPrediction::Mean, RegLeafPrediction::Adaptive] {
        let extra = if rule.uses_linear() {
            linear.most_leaf_bytes(9)
        } else {
            0
        };
        assert_eq!(
            arf_reg_struct_bytes(9, 3, 5, 2, rule, &linear),
            tree_bytes(3, 5, 2, extra)
        );
    }
    // Observers: 2 bytes a feature and 48 a slot, 9 more where the radius
    // adapts.
    assert_eq!(arf_reg_obs_reserve(3, 16), 3 * (2 + 48 * 16));
    assert_eq!(arf_reg_obs_reserve_adaptive(3, 16), 3 * (11 + 48 * 16));
    for (radius, per_feature) in [(None, 11 + 48 * 16), (Some(0.5), 2 + 48 * 16)] {
        let c = ArfRegressorCfg {
            n_features: 9,
            radius,
            max_slots: 16,
            max_features: ArfMaxFeatures::Sqrt,
            ..plain()
        };
        assert_eq!(c.uses_adaptive_radius(), radius.is_none());
        assert_eq!(c.subspace_len(), 3);
        assert_eq!(c.obs_reserve(), 3 * per_feature);
    }
    // 64 bytes of header, 16 a target, 48 a member and 1,976 a windowed
    // detector at 2,048 rows.
    for (adwin, warning, detectors) in [
        (Some(0.001), Some(0.01), 2),
        (Some(0.001), None, 1),
        (None, None, 0),
    ] {
        let c = ArfRegressorCfg {
            n_features: 9,
            n_targets: 2,
            n_models: 3,
            adwin_delta: adwin,
            warning_delta: warning,
            max_features: ArfMaxFeatures::Sqrt,
            ..plain()
        };
        let fixed = 64 + 2 * (16 + 3 * (48 + detectors * 1976));
        assert_eq!(c.fixed_overhead_bytes(), fixed, "{detectors}");
        let tree = tree_bytes(3, 1, 0, 0);
        let obs = c.obs_reserve();
        assert_eq!(c.min_tree_bytes(), tree + obs);
        assert_eq!(c.min_state_bytes(), fixed + 6 * (tree + obs));
        let c = ArfRegressorCfg {
            max_state_bytes: Some(fixed + 6 * 10_000 + 5),
            ..c
        };
        assert_eq!(c.per_member_budget(), 10_000);
    }
    let mut c = cfg();
    c.n_models = 0;
    assert_eq!(c.per_member_budget(), 0);
    // A tree that may not grow holds no observer.
    let c = ArfRegressorCfg {
        max_depth: Some(0),
        ..plain()
    };
    assert_eq!(c.min_tree_bytes(), tree_bytes(2, 1, 0, 0));
}

#[test]
fn the_draws_follow_the_seed_the_group_and_the_slot() {
    let subspaces = |seed, group_hash, slot| {
        let c = ArfRegressorCfg {
            n_features: 64,
            n_models: 8,
            seed,
            group_hash,
            slot,
            max_features: ArfMaxFeatures::Sqrt,
            ..plain()
        };
        let m = ArfRegressor::new(c).unwrap();
        m.targets[0]
            .members
            .iter()
            .map(|x| x.tree.leaves[0].subspace.clone())
            .collect::<Vec<_>>()
    };
    let base = subspaces(0, 0, 0);
    assert_eq!(base, subspaces(0, 0, 0));
    for other in [subspaces(1, 0, 0), subspaces(0, 1, 0), subspaces(0, 0, 1)] {
        assert_ne!(base, other);
    }
}

/// A leaf of two features of weight `n` whose values are a step of `y` at 0.
fn fed(c: &ArfRegressorCfg, rows: usize, y: &dyn Fn(f64) -> f64) -> ArfRegTree {
    let c = ArfRegressorCfg {
        grace_period: 1e12,
        ..c.clone()
    };
    let (mut seq, stream) = (0, c.draw_stream());
    let mut tree = ArfRegTree::new(&c, stream, 0, &mut seq);
    for i in 0..rows {
        let v = (i % 8) as f64 - 3.5;
        tree.learn(&[v, v], y(v), 1.0, 1.0, u64::MAX, &c, stream, 0, &mut seq);
    }
    tree
}

fn split(c: &ArfRegressorCfg, tree: &ArfRegTree) -> bool {
    let mut t = tree.clone();
    let (mut seq, stream) = (0, c.draw_stream());
    t.try_split(0, None, false, u64::MAX, c, stream, 0, &mut seq)
}

fn step(v: f64) -> f64 {
    f64::from(v > 0.0)
}

/// Two features that repeat each other tie for the best merit, so the leaf
/// splits where `tau` is above the bound `sqrt(ln(1/delta) / 2n)` alone, and
/// not on a target that never changes.
#[test]
fn a_split_needs_merit_and_a_tie_broken_past_the_bound() {
    let base = ArfRegressorCfg {
        radius: Some(0.5),
        delta: 1e-9,
        merit_preprune: false,
        ..plain()
    };
    let eps = (libm::log(1e9) / (2.0 * 64.0)).sqrt();
    let tree = fed(&base, 64, &step);
    for (tau, splits) in [(eps, false), (eps.next_up(), true), (1.0, true)] {
        let c = ArfRegressorCfg {
            tau,
            ..base.clone()
        };
        assert_eq!(split(&c, &tree), splits, "tau {tau}");
    }
    let c = ArfRegressorCfg { tau: 1.0, ..base };
    assert!(!split(&c, &fed(&c, 64, &|_| 1.0)));
}

#[test]
fn a_tree_grows_only_while_the_next_split_fits_the_cap() {
    let c = plain();
    let lf = || {
        ArfRegLeaf::new(
            1,
            TargetVar::default(),
            0.0,
            9,
            vec![0, 1],
            None,
            true,
            Vec::new(),
        )
    };
    let tree = split_tree(vec![lf(), lf(), lf()]);
    let next = tree_bytes(2, 4, 3, 0);
    assert!(tree.may_grow(&c, next));
    assert!(!tree.may_grow(&c, next - 1));
}

/// A tree's bytes are its structure's, its observers' and, where a split
/// has seeded radii and no row has come, 8 a radius.
#[test]
fn a_tree_counts_its_observers_and_seeded_radii() {
    let c = ArfRegressorCfg {
        max_features: ArfMaxFeatures::All,
        ..plain()
    };
    let mut tree = ArfRegTree::new(&c, c.draw_stream(), 0, &mut 0);
    let bare = tree_bytes(2, 1, 0, 0);
    assert_eq!(tree.state_bytes(&c), bare);
    tree.leaves[0].pending_radii = vec![1.0; 2];
    assert_eq!(tree.state_bytes(&c), bare + 16);
    tree.leaves[0].pending_radii.clear();
    let obs = vec![QoObserver::new_adaptive_provisional(); 2];
    let want: u64 = obs.iter().map(|o| o.bytes_for(true)).sum();
    tree.leaves[0].obs = Some(obs);
    assert!(want > 0);
    assert_eq!(tree.state_bytes(&c), bare + want);
}

/// A leaf noted past the weight its observers hold is brought back to it,
/// and one noted below it keeps its note until a whole grace period is past.
#[test]
fn the_attempt_schedule_follows_the_observers_weight() {
    let c = ArfRegressorCfg {
        grace_period: 1e12,
        radius: Some(0.5),
        ..plain()
    };
    let (mut seq, stream) = (0, c.draw_stream());
    let mut tree = ArfRegTree::new(&c, stream, 0, &mut seq);
    let lf = &mut tree.leaves[0];
    (lf.last_split_attempt, lf.last_split_attempt_w2) = (1e9, 1e9);
    tree.learn(
        &[1.0, 1.0],
        1.0,
        2.0,
        4.0,
        u64::MAX,
        &c,
        stream,
        0,
        &mut seq,
    );
    let noted = |t: &ArfRegTree| {
        (
            t.leaves[0].last_split_attempt,
            t.leaves[0].last_split_attempt_w2,
        )
    };
    assert_eq!(noted(&tree), (2.0, 4.0));
    let mut tree = ArfRegTree::new(&c, stream, 0, &mut seq);
    tree.learn(
        &[1.0, 1.0],
        1.0,
        2.0,
        4.0,
        u64::MAX,
        &c,
        stream,
        0,
        &mut seq,
    );
    assert_eq!(noted(&tree), (0.0, 0.0));
    // The attempt comes at the grace period's weight and is noted there.
    let c = ArfRegressorCfg {
        grace_period: 10.0,
        ..c
    };
    let mut tree = ArfRegTree::new(&c, stream, 0, &mut seq);
    for row in 1..=10 {
        tree.learn(
            &[1.0, 1.0],
            1.0,
            1.0,
            1.0,
            u64::MAX,
            &c,
            stream,
            0,
            &mut seq,
        );
        let want = if row < 10 { 0.0 } else { 10.0 };
        assert_eq!(noted(&tree), (want, want), "row {row}");
    }
    assert!(tree.branches.is_empty());
}

/// Between attempts a row costs no scan of the observers' weights. A change
/// of the first feature's grid makes the next row scan again, and one of
/// another feature's does not.
#[test]
fn a_leaf_scans_its_weight_again_only_where_the_first_grid_changes() {
    let c = ArfRegressorCfg {
        grace_period: 10_000.0,
        ..plain()
    };
    let scans = |x: &dyn Fn(usize) -> [f64; 2]| {
        let (mut seq, stream) = (0, c.draw_stream());
        let mut tree = ArfRegTree::new(&c, stream, 0, &mut seq);
        let before = EXACT_SCANS.with(std::cell::Cell::get);
        for i in 0..300 {
            tree.learn(&x(i), 1.0, 1.0, 1.0, u64::MAX, &c, stream, 0, &mut seq);
        }
        EXACT_SCANS.with(std::cell::Cell::get) - before
    };
    // One feature whose range grows, so that its grid coarsens, and one of a
    // single value, whose grid never changes.
    let first = scans(&|i| [i as f64, 0.0]);
    let second = scans(&|i| [0.0, i as f64]);
    assert!(first > second, "{first} against {second}");
    assert!(first < 100, "{first} scans in 300 rows");
}

/// An active leaf's observers cost a member its budget: one that fits half of
/// it each leaves the active tree the other half.
#[test]
fn a_background_tree_is_spawned_where_the_budget_holds_one() {
    let c = ArfRegressorCfg {
        radius: Some(0.5),
        max_slots: 4,
        ..plain()
    };
    let stream = c.draw_stream();
    let mut base = ArfRegMember::new(&c, stream, 0);
    let reserve = c.obs_reserve();
    let mut lf = base.tree.leaves[0].clone();
    lf.obs = Some(vec![QoObserver::default(); 2]);
    base.tree.leaves = vec![lf.clone(); 4];
    let active = base.tree.struct_bytes(&c);
    let spawn = |budget: u64| {
        let mut x = base.clone();
        x.try_spawn_background(&c, budget, stream, 0);
        let held = x.tree.leaves.iter().filter(|l| l.obs.is_some()).count();
        (x.background.is_some(), held)
    };
    assert_eq!(spawn(2 * (active + 2 * reserve)), (true, 2));
    let min = c.min_tree_bytes();
    assert_eq!(spawn(active + min - 1), (false, 4));
    assert_eq!(spawn(active + min), (true, 0));
    base.tree.leaves = vec![lf];
    let mut x = base.clone();
    x.try_spawn_background(&c, 2 * min - 1, stream, 0);
    assert!(x.background.is_some() && x.tree.leaves[0].obs.is_none());
}

#[test]
fn a_background_tree_past_the_budget_is_dropped() {
    let c = ArfRegressorCfg {
        radius: Some(0.5),
        max_slots: 4,
        ..plain()
    };
    let stream = c.draw_stream();
    let mut member = ArfRegMember::new(&c, stream, 0);
    member.background = Some(ArfRegTree::new(&c, stream, 0, &mut 0));
    let both = member.tree.struct_bytes(&c) * 2;
    let mut kept = member.clone();
    kept.enforce_budget(&c, both);
    assert!(kept.background.is_some());
    member.enforce_budget(&c, both - 1);
    assert!(member.background.is_none());
    let mut lone = ArfRegMember::new(&c, stream, 0);
    lone.tree.leaves[0].obs = Some(vec![QoObserver::default(); 2]);
    lone.enforce_budget(&c, lone.tree.struct_bytes(&c));
    assert!(lone.tree.leaves[0].obs.is_none() && lone.tree.leaves[0].capped);
}

/// A learning row's null is the forest's warm-up before any weight, and a
/// forest not ready after it.
#[test]
fn a_learning_rows_null_is_named_by_whether_a_row_came_before() {
    let c = ArfRegressorCfg {
        min_weight: 100.0,
        ..plain()
    };
    let mut m = ArfRegressor::new(c).unwrap();
    let mut out = Step::default();
    for want in [Reason::WarmRows, Reason::NotIdentified] {
        m.learn_into(&[1.0, 2.0], &[Some(1.0)], 1.0, 1.0, &mut out);
        assert!(out.pred[0].is_nan());
        assert_eq!(out.withheld, want);
    }
}

/// The schedule's pass is there to wake capped leaves. A tree with none
/// capped is left as it is, even where its cap holds no observer: a
/// background tree can be so, its root spawned in more than the half of the
/// budget the later rows give it.
#[test]
fn a_tree_with_no_capped_leaf_is_not_ranked_again_by_the_schedule() {
    let c = ArfRegressorCfg {
        grace_period: 10.0,
        ..plain()
    };
    let stream = c.draw_stream();
    let mut seq = 0;
    let mut tree = ArfRegTree::new(&c, stream, 0, &mut seq);
    let cap = tree.struct_bytes(&c);
    for _ in 0..20 {
        tree.learn(&[1.0, 1.0], 1.0, 1.0, 1.0, cap, &c, stream, 0, &mut seq);
    }
    let lf = &tree.leaves[0];
    assert!(lf.active && !lf.capped && lf.obs.is_some());
}

/// Without a tie rule, the best merit splits where the runner-up's ratio to
/// it is under `1 - sqrt(ln(1/delta) / 2n)`: not at it.
#[test]
fn a_merit_ratio_of_the_bound_itself_does_not_split() {
    let c = ArfRegressorCfg {
        radius: Some(0.5),
        merit_preprune: false,
        tau: 0.0,
        grace_period: 1e12,
        ..plain()
    };
    let (mut seq, stream) = (0, c.draw_stream());
    let mut tree = ArfRegTree::new(&c, stream, 0, &mut seq);
    for i in 0..64_u32 {
        let v = f64::from(i % 8) - 3.5;
        // The second feature is the first under a cyclic disturbance.
        let u = v + (f64::from(i * 7 % 5) - 2.0) / 2.0;
        tree.learn(
            &[v, u],
            step(v),
            1.0,
            1.0,
            u64::MAX,
            &c,
            stream,
            0,
            &mut seq,
        );
    }
    let mut merits: Vec<f64> = tree.leaves[0]
        .obs
        .as_deref()
        .expect("observers")
        .iter()
        .map(|o| {
            o.best_split(c.min_child_weight, false)
                .expect("a cut")
                .merit
        })
        .collect();
    merits.sort_by(f64::total_cmp);
    // Above 1/2, where `1 - bound` steps as finely as the ratio does.
    let ratio = merits[0] / merits[1];
    assert!(ratio > 0.5 && ratio < 1.0, "{merits:?}");
    let bound = |delta: f64| 1.0 - (libm::log(1.0 / delta) / (2.0 * 64.0)).sqrt();
    let near = libm::exp(-128.0 * (1.0 - ratio) * (1.0 - ratio)).to_bits();
    let at = (-20_000..20_000)
        .map(|k| f64::from_bits(near.wrapping_add_signed(k)))
        .find(|&d| bound(d) == ratio)
        .expect("a delta whose bound is the ratio");
    for (delta, splits) in [(at, false), (at * 1.001, true)] {
        let c = ArfRegressorCfg { delta, ..c.clone() };
        assert_eq!(split(&c, &tree), splits, "delta {delta:e}, ratio {ratio}");
    }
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
