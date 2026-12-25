//! The classifier forest's leaf reads (when naive Bayes speaks, which features
//! it scores and what it makes of them), the split bound, the split schedule,
//! and what a saved tree is refused for.

use super::*;
use crate::{Reason, SplitMix64};

/// A leaf over `values.len()` features, `values[si][c]` the values class `c`
/// showed on feature `si`, one row of weight 1 each.
fn leaf(values: &[&[&[f64]]]) -> ArfClfLeaf {
    let nc = values[0].len();
    let counts: Vec<f64> = values[0].iter().map(|v| v.len() as f64).collect();
    let subspace = (0..values.len() as u32).collect();
    let mut lf = ArfClfLeaf::new(0, counts.clone(), subspace, true);
    let mut obs = vec![GaussianObs::default(); values.len() * nc];
    for (si, f) in values.iter().enumerate() {
        for (c, v) in f.iter().enumerate() {
            for &x in *v {
                obs[si * nc + c].update(x, 1.0);
            }
        }
    }
    lf.obs = Some(obs);
    lf.w2 = counts;
    lf
}

fn cfg(n_features: usize, n_classes: usize) -> ArfClassifierCfg {
    ArfClassifierCfg {
        n_features,
        n_classes,
        n_models: 1,
        max_features: ArfMaxFeatures::All,
        adwin_delta: None,
        warning_delta: None,
        leaf_prediction: LeafPrediction::NaiveBayes,
        ..Default::default()
    }
}

/// The log density of `x` under the Gaussian of `values`, its variance the
/// sample's.
fn lp(values: &[f64], x: f64) -> f64 {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
    -0.5 * (2.0 * std::f64::consts::PI * var).ln() - (x - mean) * (x - mean) / (2.0 * var)
}

fn near(got: f64, want: f64) {
    assert!(
        (got - want).abs() <= 1e-12 * want.abs().max(1.0),
        "{got} against {want}"
    );
}

#[test]
fn an_active_leaf_reserves_forty_bytes_an_observer_and_eight_a_class() {
    assert_eq!(arf_clf_obs_reserve(3, 4), 40 * 3 * 4 + 8 * 4);
}

#[test]
fn a_forest_that_just_fits_its_cap_is_built() {
    let mut c = cfg(3, 3);
    let need = c.min_state_bytes();
    c.max_state_bytes = Some(need);
    c.validate().unwrap();
    c.max_state_bytes = Some(need - 1);
    assert!(c.validate().is_err());
}

const VARIED: &[&[f64]] = &[&[1.0, 2.0, 4.0], &[5.0, 7.0, 8.0]];

#[test]
fn naive_bayes_speaks_from_an_active_leaf_past_its_threshold() {
    let mut c = cfg(1, 2);
    c.nb_threshold = 4.0;
    let lf = leaf(&[VARIED]);
    let short = leaf(&[&[&[1.0, 2.0], &[5.0]]]);
    for preprune in [true, false] {
        c.merit_preprune = preprune;
        assert!(ArfClfTree::reaches_nb_threshold(&c, &lf), "{preprune}");
        assert!(!ArfClfTree::reaches_nb_threshold(&c, &short), "{preprune}");
        assert!(ArfClfTree::use_nb(&c, &lf), "{preprune}");
        assert!(!ArfClfTree::use_nb(&c, &short), "{preprune}");
        // Past the threshold by its counts, but holding no more rows.
        let mut off = lf.clone();
        off.active = false;
        assert!(!ArfClfTree::use_nb(&c, &off), "{preprune}");
    }
    // Counted by the leaf's class counts, which outlive its observers.
    c.merit_preprune = false;
    let mut bare = lf.clone();
    bare.drop_obs();
    assert!(!ArfClfTree::use_nb(&c, &bare));
    assert_eq!(ArfClfTree::nb_class(&c, &bare, &[1.0]), None);
}

#[test]
fn a_feature_is_scored_only_where_every_class_with_rows_varies_on_it() {
    let flat: &[&[f64]] = &[&[1.0, 2.0], &[3.0, 3.0]];
    let lf = leaf(&[VARIED, flat, VARIED]);
    let obs = lf.obs.as_deref().unwrap();
    for preprune in [true, false] {
        let scores = |si| ArfClfTree::nb_scores_sub_feature(&lf, obs, 2, si, preprune);
        assert_eq!([scores(0), scores(1), scores(2)], [true, false, true]);
    }
    // A class with no row is not asked.
    let lf = leaf(&[&[&[1.0, 2.0], &[]]]);
    assert!(ArfClfTree::nb_scores_sub_feature(
        &lf,
        lf.obs.as_deref().unwrap(),
        2,
        0,
        true
    ));
}

#[test]
fn a_class_is_scored_at_its_prior_and_each_features_density() {
    let second: &[&[f64]] = &[&[-3.0, -1.0, 0.0], &[2.0, 6.0, 10.0]];
    let flat: &[&[f64]] = &[&[1.0, 2.0, 3.0], &[4.0, 4.0, 4.0]];
    let lf = leaf(&[VARIED, second, flat]);
    let x = [3.0, 0.5, 2.0];
    let mut c = cfg(3, 2);
    for class in 0..2 {
        let prior = 0.5f64.ln();
        let both = prior + lp(VARIED[class], x[0]) + lp(second[class], x[1]);
        c.merit_preprune = true;
        near(ArfClfTree::nb_log_score(&c, &lf, &x, class, 6.0), both);
        // Without the pre-prune each class takes what it varies on.
        c.merit_preprune = false;
        let own = if class == 0 { lp(flat[0], x[2]) } else { 0.0 };
        near(
            ArfClfTree::nb_log_score(&c, &lf, &x, class, 6.0),
            both + own,
        );
    }
    let best = (0..2)
        .max_by(|&a, &b| {
            let s = |k: usize| lp(VARIED[k], x[0]) + lp(second[k], x[1]);
            s(a).total_cmp(&s(b))
        })
        .unwrap();
    c.merit_preprune = true;
    c.nb_threshold = 0.0;
    assert_eq!(ArfClfTree::nb_class(&c, &lf, &x), Some(best));
    // A third class that wins is named too.
    let three = leaf(&[&[&[1.0, 2.0], &[3.0, 4.0], &[9.0, 10.0]]]);
    let c = cfg(1, 3);
    assert_eq!(ArfClfTree::nb_class(&c, &three, &[9.4]), Some(2));
    assert_eq!(ArfClfTree::nb_class(&c, &three, &[1.4]), Some(0));
}

/// Three features over three classes of which the first has no row; the
/// outer features at a scale of `1e-100`, the middle one at 1.
#[test]
fn a_feature_no_class_with_rows_can_score_is_left_out_of_the_fallback() {
    const T: f64 = 1e-100;
    let tiny_a: &[&[f64]] = &[&[], &[1.0 * T, 2.0 * T], &[5.0 * T, 6.0 * T]];
    let mid: &[&[f64]] = &[&[], &[1.0, 3.0], &[2.0, 6.0]];
    let tiny_b: &[&[f64]] = &[&[], &[3.0 * T, 4.0 * T], &[7.0 * T, 9.0 * T]];
    let lf = leaf(&[tiny_a, mid, tiny_b]);
    let c = cfg(3, 3);
    let prior = 0.5f64.ln();
    let far = 1e60;
    for x in [[far, far, far], [1.5 * T, 2.5, 3.5 * T]] {
        for class in 1..3 {
            let want = if x[0] == far {
                prior + lp(mid[class], x[1])
            } else {
                prior + lp(tiny_a[class], x[0]) + lp(mid[class], x[1]) + lp(tiny_b[class], x[2])
            };
            let got = ArfClfTree::nb_log_score_finite_terms(&c, &lf, &x, class, 4.0);
            assert!(want.is_finite());
            near(got, want);
        }
    }
}

/// A tree over two features of which the second repeats the first, three
/// classes in turn.
fn twins(c: &ArfClassifierCfg, rows: usize) -> (ArfClfTree, Vec<(f64, f64)>) {
    let stream = c.draw_stream();
    let mut seq = 0;
    let mut tree = ArfClfTree::new(c, stream, 0, &mut seq);
    let mut g = SplitMix64::new(3);
    let mut schedule = Vec::new();
    for i in 0..rows {
        let class = i % 3;
        let v = class as f64 * 2.0 + g.uniform();
        tree.learn(&[v, v], class, 1.0, 1.0, u64::MAX, c, stream, 0, &mut seq);
        let lf = &tree.leaves[0];
        schedule.push((lf.last_split_attempt, lf.total()));
    }
    (tree, schedule)
}

/// With two features that repeat each other the two best merits tie, so the
/// leaf splits exactly where `tau` is above the Hoeffding bound
/// `sqrt(R^2 ln(1/delta) / 2n)`, `R = log2 3`.
#[test]
fn a_tie_is_split_where_tau_is_above_the_bound() {
    let eps = 3f64.log2() * (1e7f64.ln() / (2.0 * 90.0)).sqrt();
    for (tau, splits) in [(eps * 1.01, 1), (eps * 0.99, 0)] {
        let c = ArfClassifierCfg {
            grace_period: 90.0,
            delta: 1e-7,
            tau,
            merit_preprune: false,
            ..cfg(2, 3)
        };
        assert_eq!(twins(&c, 90).0.branches.len(), splits, "tau {tau}");
    }
}

#[test]
fn without_the_pre_prune_an_attempt_comes_each_grace_period() {
    let c = ArfClassifierCfg {
        grace_period: 30.0,
        tau: 0.0,
        merit_preprune: false,
        ..cfg(2, 3)
    };
    let (tree, schedule) = twins(&c, 65);
    assert_eq!(tree.branches.len(), 0);
    for (i, &(last, total)) in schedule.iter().enumerate() {
        let want = ((i + 1) / 30 * 30) as f64;
        assert_eq!((last, total), (want, (i + 1) as f64), "row {i}");
    }
}

#[test]
fn a_tree_its_settings_could_not_write_is_refused() {
    let c = ArfClassifierCfg {
        grace_period: 1e18,
        ..cfg(1, 3)
    };
    let stream = c.draw_stream();
    let mut seq = 0;
    let mut tree = ArfClfTree::new(&c, stream, 0, &mut seq);
    for i in 0..10 {
        // Classes 0 and 1 alone: class 2 has no row and no squared weight.
        tree.learn(
            &[i as f64],
            i % 2,
            1.0,
            1.0,
            u64::MAX,
            &c,
            stream,
            0,
            &mut seq,
        );
    }
    assert!(tree.has_shape(&c));
    let damaged = |edit: &dyn Fn(&mut ArfClfLeaf)| {
        let mut t = tree.clone();
        edit(&mut t.leaves[0]);
        !t.has_shape(&c)
    };
    assert!(damaged(&|l| l
        .obs
        .as_mut()
        .unwrap()
        .push(GaussianObs::default())));
    assert!(damaged(&|l| l.obs.as_mut().unwrap()[0].mean = f64::NAN));
    assert!(damaged(&|l| l.w2.push(0.0)));
    assert!(damaged(&|l| l.w2[0] = 0.0));
    assert!(damaged(&|l| l.w2[0] = f64::INFINITY));
}

/// A null the forest writes is its warm-up before any row, and afterwards a
/// forest no labelled row has reached.
#[test]
fn a_null_is_named_by_whether_a_row_has_come() {
    let m = ArfClassifier::new(cfg(1, 2)).unwrap();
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

/// The message a configuration's refusal carries, or none where it is taken.
fn refused(c: &ArfClassifierCfg) -> String {
    c.validate().err().unwrap_or_default()
}

#[test]
fn a_setting_is_refused_outside_its_range_and_taken_at_its_ends() {
    let base = cfg(3, 2);
    let held = |name: &str, set: &dyn Fn(&mut ArfClassifierCfg, f64), good: &[f64], bad: &[f64]| {
        for (values, taken) in [(good, true), (bad, false)] {
            for &v in values {
                let mut c = base.clone();
                set(&mut c, v);
                let e = refused(&c);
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
        "nb_threshold",
        &|c, v| c.nb_threshold = v,
        &[0.0, 10.0],
        &[-1.0, inf, f64::NAN],
    );
    held(
        "min_branch_fraction",
        &|c, v| c.min_branch_fraction = v,
        &[0.0, 0.49],
        &[-0.1, 0.5, 1.0, inf, f64::NAN],
    );
    held(
        "max_share_to_split",
        &|c, v| c.max_share_to_split = v,
        &[0.5, 1.0],
        &[0.0, -1.0, 1.5, inf, f64::NAN],
    );
}

#[test]
fn hellinger_is_taken_for_two_classes_alone() {
    let mut c = cfg(2, 2);
    c.split_criterion = SplitCriterion::Hellinger;
    assert_eq!(refused(&c), "");
    c.n_classes = 3;
    assert!(refused(&c).contains("hellinger"), "{}", refused(&c));
}

#[test]
fn a_depth_cap_may_reach_the_depth_a_leaf_can_hold() {
    let mut c = cfg(2, 2);
    for d in [None, Some(0), Some(3), Some(u16::MAX as usize)] {
        c.max_depth = d;
        assert_eq!(refused(&c), "", "{d:?}");
    }
    c.max_depth = Some(u16::MAX as usize + 1);
    assert!(refused(&c).contains("max_depth may be"));
    // The depth a tree is held to is the cap, or all a leaf's depth holds.
    c.max_depth = None;
    assert_eq!(c.effective_max_depth(), u16::MAX as usize);
    c.max_depth = Some(3);
    assert_eq!(c.effective_max_depth(), 3);
}

/// What the forest needs is not said where another setting already refuses it.
#[test]
fn a_cap_is_not_weighed_against_a_forest_that_cannot_exist() {
    for (n_features, n_classes, n_models, cap) in
        [(0, 2, 1, 1), (3, 1, 1, 1), (3, 2, 0, 1), (3, 2, 1, 0)]
    {
        let mut c = cfg(n_features, n_classes);
        c.n_models = n_models;
        c.max_state_bytes = Some(cap);
        let e = refused(&c);
        assert!(!e.is_empty());
        assert!(
            !e.contains("fewer trees"),
            "{n_features} features, {n_classes} classes, {n_models} trees, cap {cap}: {e}"
        );
    }
    // And is, where all else holds.
    let mut c = cfg(3, 2);
    c.max_state_bytes = Some(1);
    assert!(refused(&c).contains("fewer trees"));
}

/// The bytes of a tree of `leaves` leaves and `branches` branches, `c` classes
/// and `m` features a leaf: a 24-byte header, 20 a branch, and a leaf's 35
/// fixed bytes, 8 a class and 4 a feature.
fn tree_bytes(c: u64, m: u64, leaves: u64, branches: u64) -> u64 {
    24 + 20 * branches + (35 + 8 * c + 4 * m) * leaves
}

#[test]
fn a_forest_counts_its_bytes_by_its_parts() {
    assert_eq!(arf_clf_struct_bytes(3, 4, 5, 2), tree_bytes(3, 4, 5, 2));
    // 64 bytes of header, 48 a member and 1,040 a detector at 2,048 rows.
    for (adwin, warning, detectors) in [
        (Some(0.001), Some(0.01), 2),
        (Some(0.001), None, 1),
        (None, None, 0),
    ] {
        let c = ArfClassifierCfg {
            n_features: 9,
            n_classes: 3,
            n_models: 4,
            adwin_delta: adwin,
            warning_delta: warning,
            ..Default::default()
        };
        let fixed = 64 + 4 * (48 + detectors * 1040);
        assert_eq!(c.fixed_overhead_bytes(), fixed, "{detectors}");
        // Three features of nine a leaf, one root leaf a tree, its observers
        // 40 bytes a feature and class and 8 a class.
        let tree = tree_bytes(3, 3, 1, 0);
        let obs = 40 * 3 * 3 + 8 * 3;
        assert_eq!(c.min_tree_bytes(), tree + obs);
        assert_eq!(c.min_state_bytes(), fixed + 4 * (tree + obs));
        // A new forest holds no observers yet but reserves them; after a row
        // each tree that drew it holds them.
        let mut m = ArfClassifier::new(c).unwrap();
        assert_eq!(m.state_bytes(), fixed + 4 * tree);
        assert_eq!(m.reserved_bytes(), fixed + 4 * (tree + obs));
        m.step(&[1.0; 9], &[Some(1.0)], 1.0, 1.0);
        let learned = m
            .members
            .iter()
            .filter(|x| x.tree.rows_learned == 1)
            .count() as u64;
        assert!(learned > 0, "no tree drew the row");
        assert_eq!(m.state_bytes(), fixed + 4 * tree + learned * obs);
        assert_eq!(m.reserved_bytes(), fixed + 4 * (tree + obs));
    }
}

#[test]
fn the_draws_follow_the_seed_the_group_and_the_slot() {
    let subspaces = |seed, group_hash, slot| {
        let c = ArfClassifierCfg {
            n_features: 64,
            n_models: 8,
            seed,
            group_hash,
            slot,
            ..Default::default()
        };
        let m = ArfClassifier::new(c).unwrap();
        m.members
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

/// A cap with room for one observer set leaves it to the leaf with the most
/// rows outside its largest class.
#[test]
fn a_tight_cap_keeps_the_leaf_with_the_most_to_learn() {
    let c = cfg(1, 2);
    let counts = [[60.0, 40.0], [3.0, 3.0], [200.0, 1.0], [50.0, 0.0]];
    let branch = ArfClfBranch {
        feature: 0,
        threshold: 0.0,
        left: NodeRef::Leaf(0),
        right: NodeRef::Leaf(1),
    };
    let mut tree = ArfClfTree {
        root: NodeRef::Branch(0),
        branches: vec![branch; 3],
        leaves: counts
            .iter()
            .map(|n| ArfClfLeaf::new(0, n.to_vec(), vec![0], true))
            .collect(),
        labeled_weight: 1.0,
        rows_learned: 1,
    };
    let cap = tree.struct_bytes(&c) + arf_clf_obs_reserve(1, 2);
    tree.enforce_cap(&c, cap);
    let active: Vec<bool> = tree.leaves.iter().map(|l| l.active).collect();
    assert_eq!(active, [true, false, false, false]);
}

#[test]
fn a_row_at_or_below_the_threshold_goes_left() {
    let c = cfg(1, 2);
    let leaf = |n: f64| ArfClfLeaf::new(1, vec![n, 0.0], vec![0], true);
    let tree = ArfClfTree {
        root: NodeRef::Branch(0),
        branches: vec![ArfClfBranch {
            feature: 0,
            threshold: 2.0,
            left: NodeRef::Leaf(0),
            right: NodeRef::Leaf(1),
        }],
        leaves: vec![leaf(1.0), leaf(2.0)],
        labeled_weight: 1.0,
        rows_learned: 1,
    };
    assert_eq!(tree.struct_bytes(&c), tree_bytes(2, 1, 2, 1));
    assert_eq!(tree.leaf_of(&[1.0]), 0);
    assert_eq!(tree.leaf_of(&[2.0]), 0);
    assert_eq!(tree.leaf_of(&[2.5]), 1);
}

#[test]
fn the_adaptive_leaf_takes_naive_bayes_where_it_is_no_worse() {
    let mut c = cfg(1, 2);
    c.leaf_prediction = LeafPrediction::NaiveBayesAdaptive;
    for (nb, mc, want) in [(2.0, 1.0, true), (1.0, 2.0, false), (1.0, 1.0, true)] {
        let mut lf = leaf(&[VARIED]);
        (lf.nb_correct, lf.mc_correct) = (nb, mc);
        assert_eq!(ArfClfTree::use_nb(&c, &lf), want, "nb {nb}, mc {mc}");
    }
    let lf = leaf(&[VARIED]);
    for (rule, want) in [
        (LeafPrediction::NaiveBayes, true),
        (LeafPrediction::MajorityClass, false),
    ] {
        c.leaf_prediction = rule;
        assert_eq!(ArfClfTree::use_nb(&c, &lf), want);
    }
}

#[test]
fn naive_bayes_names_the_first_of_the_likeliest_classes() {
    // Without the pre-prune there is no second pass over the classes.
    let c = ArfClassifierCfg {
        merit_preprune: false,
        ..cfg(1, 3)
    };
    let same: &[f64] = &[1.0, 2.0];
    let tied = leaf(&[&[&[7.0, 9.0], same, same]]);
    assert_eq!(ArfClfTree::nb_class(&c, &tied, &[1.5]), Some(1));
    assert_eq!(ArfClfTree::nb_class(&c, &tied, &[8.0]), Some(0));
}

/// A tree of one leaf.
fn stump(lf: ArfClfLeaf) -> ArfClfTree {
    ArfClfTree {
        root: NodeRef::Leaf(0),
        branches: Vec::new(),
        leaves: vec![lf],
        labeled_weight: 1.0,
        rows_learned: 1,
    }
}

/// The probabilities and the class a stump names at `x`.
fn answer(c: &ArfClassifierCfg, lf: &ArfClfLeaf, x: &[f64]) -> (Vec<f64>, Option<usize>) {
    let mut probs = vec![f64::NAN; c.n_classes];
    let best = stump(lf.clone()).predict_proba_into(c, x, &mut probs);
    (probs, best)
}

/// The softmax of the log scores, `None` a class that takes none of it.
fn softmax(scores: &[Option<f64>]) -> Vec<f64> {
    let norm: f64 = scores.iter().flatten().map(|v| v.exp()).sum();
    scores
        .iter()
        .map(|s| s.map_or(0.0, |v| v.exp() / norm))
        .collect()
}

fn near_all(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (&g, &w) in got.iter().zip(want) {
        near(g, w);
    }
}

const SKEW: &[&[f64]] = &[&[0.0, 1.0, 2.0, 3.0], &[9.0, 10.0, 11.0], &[]];

#[test]
fn naive_bayes_probabilities_are_the_softmax_of_the_class_scores() {
    for preprune in [true, false] {
        let c = ArfClassifierCfg {
            merit_preprune: preprune,
            ..cfg(1, 3)
        };
        let lf = leaf(&[SKEW]);
        for x in [10.0, 3.5, 5.0] {
            let score = |k: usize, p: f64| Some((p / 7.0).ln() + lp(SKEW[k], x));
            let scores = [score(0, 4.0), score(1, 3.0), None];
            let (probs, best) = answer(&c, &lf, &[x]);
            near_all(&probs, &softmax(&scores));
            let want = usize::from(scores[1] > scores[0]);
            assert_eq!(best, Some(want), "x {x}");
        }
    }
}

#[test]
fn equally_likely_classes_name_the_first() {
    let same: &[f64] = &[1.0, 2.0];
    let lf = leaf(&[&[&[7.0, 9.0], same, same]]);
    let c = ArfClassifierCfg {
        merit_preprune: false,
        ..cfg(1, 3)
    };
    assert_eq!(answer(&c, &lf, &[1.5]).1, Some(1));
    assert_eq!(answer(&c, &lf, &[8.0]).1, Some(0));
}

/// Two features, the first at a scale of `1e-100`, so that a row of `1e60`
/// on it has density 0 for every class: the second, on which two classes
/// hold the same values, decides.
#[test]
fn a_row_no_class_can_score_is_left_to_the_features_it_can() {
    const T: f64 = 1e-100;
    let tiny: &[&[f64]] = &[
        &[1.0 * T, 2.0 * T, 3.0 * T, 4.0 * T],
        &[1.0 * T, 2.0 * T, 3.0 * T],
        &[],
    ];
    let lf = leaf(&[tiny, SKEW]);
    let c = cfg(2, 3);
    let x = [1e60, 10.0];
    let scores = [
        Some((4.0 / 7.0f64).ln() + lp(SKEW[0], 10.0)),
        Some((3.0 / 7.0f64).ln() + lp(SKEW[1], 10.0)),
        None,
    ];
    let (probs, best) = answer(&c, &lf, &x);
    near_all(&probs, &softmax(&scores));
    assert_eq!(best, Some(1));
    assert_eq!(ArfClfTree::nb_class(&c, &lf, &x), Some(1));
    // Without the pre-prune there is no second pass: the class counts answer.
    let off = ArfClassifierCfg {
        merit_preprune: false,
        ..c.clone()
    };
    assert_eq!(
        answer(&off, &lf, &x),
        (vec![4.0 / 7.0, 3.0 / 7.0, 0.0], Some(0))
    );
    assert_eq!(ArfClfTree::nb_class(&off, &lf, &x), None);
    // Two classes that the second pass scores alike: the first of them.
    let even: &[f64] = &[0.0, 1.0, 2.0];
    let lf = leaf(&[
        &[
            &[1.0 * T, 2.0 * T, 3.0 * T],
            &[1.0 * T, 2.0 * T, 3.0 * T],
            &[],
        ],
        &[even, even, &[]],
    ]);
    assert_eq!(answer(&c, &lf, &x).1, Some(0));
    assert_eq!(ArfClfTree::nb_class(&c, &lf, &x), Some(0));
}

/// Without the pre-prune each class is scored on what it varies on, so a flat
/// feature of one class does not drop a sharp one of another.
#[test]
fn a_class_is_not_rescored_once_it_has_a_finite_score() {
    let first: &[&[f64]] = &[&[0.0, 1.0, 2.0], &[2.0, 3.0, 4.0]];
    let second: &[&[f64]] = &[&[5.0, 5.0, 5.0], &[0.0, 1.0, 2.0]];
    let lf = leaf(&[first, second]);
    let c = ArfClassifierCfg {
        merit_preprune: false,
        ..cfg(2, 2)
    };
    let x = [2.2, 20.0];
    let half = 0.5f64.ln();
    let scores = [
        Some(half + lp(first[0], x[0])),
        Some(half + lp(first[1], x[0]) + lp(second[1], x[1])),
    ];
    let (probs, best) = answer(&c, &lf, &x);
    near_all(&probs, &softmax(&scores));
    assert_eq!(best, Some(0));
    assert_eq!(ArfClfTree::nb_class(&c, &lf, &x), Some(0));
}

#[test]
fn a_tree_grows_only_while_the_next_split_fits_the_cap() {
    let c = cfg(2, 3);
    let lf = || ArfClfLeaf::new(1, vec![1.0, 0.0, 0.0], vec![0, 1], true);
    let branch = ArfClfBranch {
        feature: 0,
        threshold: 0.0,
        left: NodeRef::Leaf(0),
        right: NodeRef::Leaf(1),
    };
    let tree = ArfClfTree {
        root: NodeRef::Branch(0),
        branches: vec![branch; 2],
        leaves: vec![lf(), lf(), lf()],
        labeled_weight: 1.0,
        rows_learned: 1,
    };
    let next = tree_bytes(3, 2, 4, 3);
    assert!(tree.may_grow(&c, next));
    assert!(!tree.may_grow(&c, next - 1));
}

/// A feature whose span overflows a double still has its thresholds spaced
/// across it.
#[test]
fn thresholds_of_a_span_past_a_double_are_interpolated() {
    let c = ArfClassifierCfg {
        n_splits: 10,
        ..cfg(1, 2)
    };
    let mut lf = leaf(&[&[&[1.0, 2.0], &[3.0, 4.0]]]);
    let (lo, hi) = (-1e308, 1e308);
    lf.obs = Some(
        [(lo, 5.0), (hi, 5.0)]
            .iter()
            .map(|&(at, n)| GaussianObs {
                n,
                mean: at,
                s: 0.0,
                min: at,
                max: at,
            })
            .collect(),
    );
    lf.w2 = vec![5.0, 5.0];
    let best = stump(lf.clone())
        .best_candidate_of(&c, &lf, 0, &[5.0, 5.0])
        .expect("a split");
    assert_eq!(best.threshold, lo * (10.0 / 11.0) + hi / 11.0);
    assert_eq!((best.left, best.right), (vec![5.0, 0.0], vec![0.0, 5.0]));
}

/// The stump of `values` after one split attempt, and the branches it made.
fn attempt(c: &ArfClassifierCfg, values: &[&[&[f64]]]) -> ArfClfTree {
    let mut tree = stump(leaf(values));
    let (mut seq, stream) = (0, c.draw_stream());
    tree.try_split(0, None, false, u64::MAX, c, stream, 0, &mut seq);
    tree
}

/// Eight rows a class on a feature that parts the classes at 0.
const APART: &[&[f64]] = &[
    &[-3.0, -1.0, -3.0, -1.0, -3.0, -1.0, -3.0, -1.0],
    &[1.0, 3.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0],
];
/// The same values in both classes: a split of it has merit 0 exactly.
const ALIKE: &[&[f64]] = &[
    &[-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0],
    &[-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0],
];

/// With `delta = 1e-20` and 16 rows the Hoeffding bound is 1.2, above the
/// merit of 1 of the feature that parts the classes.
fn strict(n_features: usize) -> ArfClassifierCfg {
    ArfClassifierCfg {
        delta: 1e-20,
        n_splits: 1,
        ..cfg(n_features, 2)
    }
}

/// Under the pre-prune, a runner-up with merit 0 leaves the best merit to
/// stand against the bound alone, without the tie rule; without it, the two
/// merits are held to the bound and the tie rule.
#[test]
fn a_runner_up_without_merit_is_no_tie_to_break() {
    let values = [APART, ALIKE];
    let c = ArfClassifierCfg {
        tau: 2.0,
        ..strict(2)
    };
    assert_eq!(attempt(&c, &values).branches.len(), 0);
    // Without the pre-prune the bound exceeds `tau`, so nothing breaks the tie.
    let c = ArfClassifierCfg {
        merit_preprune: false,
        ..strict(2)
    };
    assert_eq!(attempt(&c, &values).branches.len(), 0);
    let c = ArfClassifierCfg {
        merit_preprune: false,
        tau: 2.0,
        ..strict(2)
    };
    assert_eq!(attempt(&c, &values).branches.len(), 1);
}

#[test]
fn a_lone_candidate_is_split_without_the_pre_prune_alone() {
    let values = [APART];
    for (preprune, delta, splits) in [(false, 1e-20, 1), (true, 1e-20, 0), (true, 0.5, 1)] {
        let c = ArfClassifierCfg {
            merit_preprune: preprune,
            delta,
            ..strict(1)
        };
        assert_eq!(
            attempt(&c, &values).branches.len(),
            splits,
            "preprune {preprune}, delta {delta}"
        );
    }
}

#[test]
fn a_leaf_attempts_no_split_past_the_majority_share_or_the_depth() {
    // Shares of 0.75 and 0.25: an attempt is skipped above the share alone.
    let values: [&[&[f64]]; 1] = [&[
        &[
            -1.0, -1.1, -1.2, -1.3, -1.4, -1.5, -1.0, -1.1, -1.2, -1.3, -1.4, -1.5, -1.0, -1.1,
            -1.2, -1.3, -1.4, -1.5, -1.0, -1.1, -1.2, -1.3, -1.4, -1.5, -1.0, -1.1, -1.2, -1.3,
            -1.4, -1.5,
        ],
        &[1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.0, 1.1, 1.2, 1.3],
    ]];
    let base = ArfClassifierCfg {
        merit_preprune: false,
        ..strict(1)
    };
    for (share, splits) in [(0.75, 1), (0.7, 0)] {
        let c = ArfClassifierCfg {
            max_share_to_split: share,
            ..base.clone()
        };
        assert_eq!(attempt(&c, &values).branches.len(), splits, "share {share}");
    }
    for (depth, splits) in [(0, 0), (1, 1)] {
        let c = ArfClassifierCfg {
            max_depth: Some(depth),
            ..base.clone()
        };
        assert_eq!(attempt(&c, &values).branches.len(), splits, "depth {depth}");
    }
}

/// A tree of one split at 0, its leaves as given.
fn split_tree(leaves: Vec<ArfClfLeaf>) -> ArfClfTree {
    let n = leaves.len();
    let branches = (0..n - 1)
        .map(|i| ArfClfBranch {
            feature: 0,
            threshold: 0.0,
            left: NodeRef::Leaf(i as u32),
            right: NodeRef::Leaf(i as u32 + 1),
        })
        .collect();
    ArfClfTree {
        root: NodeRef::Branch(0),
        branches,
        leaves,
        labeled_weight: 0.0,
        rows_learned: 0,
    }
}

/// A capped leaf wakes at a multiple of the grace period times the active
/// leaves, not before.
#[test]
fn a_capped_leaf_wakes_each_grace_period_for_each_active_leaf() {
    let c = ArfClassifierCfg {
        grace_period: 10.0,
        ..cfg(1, 2)
    };
    let stream = c.draw_stream();
    let lf = || ArfClfLeaf::new(1, vec![0.0, 0.0], vec![0], true);
    for (active, wakes_at) in [(1, 10), (2, 20)] {
        let mut capped = lf();
        (capped.active, capped.capped) = (false, true);
        let mut leaves = vec![lf(); active];
        leaves.push(capped);
        let mut tree = split_tree(leaves);
        let cap = tree.struct_bytes(&c) + 3 * arf_clf_obs_reserve(1, 2);
        let mut seq = 0;
        for row in 1..=wakes_at {
            tree.learn(&[-1.0], 0, 1.0, 1.0, cap, &c, stream, 0, &mut seq);
            let woken = tree.leaves[active].active;
            assert_eq!(woken, row == wakes_at, "{active} active, row {row}");
        }
    }
}

/// A leaf noted past the weight its observers hold is brought back to it.
#[test]
fn a_noted_weight_past_the_observers_is_brought_back() {
    let c = ArfClassifierCfg {
        grace_period: 1e12,
        ..cfg(1, 2)
    };
    let mut lf = ArfClfLeaf::new(0, vec![0.0, 0.0], vec![0], true);
    (lf.last_split_attempt, lf.last_split_attempt_w2) = (1e9, 1e9);
    let mut tree = stump(lf);
    let mut seq = 0;
    tree.learn(
        &[1.0],
        1,
        2.0,
        4.0,
        u64::MAX,
        &c,
        c.draw_stream(),
        0,
        &mut seq,
    );
    let lf = &tree.leaves[0];
    assert_eq!(
        (lf.last_split_attempt, lf.last_split_attempt_w2),
        (2.0, 4.0)
    );
}

#[test]
fn a_tree_of_the_wrong_shape_is_refused() {
    let c = ArfClassifierCfg {
        max_depth: Some(1),
        ..cfg(2, 2)
    };
    let lf = |d| ArfClfLeaf::new(d, vec![1.0, 1.0], vec![0, 1], true);
    let tree = split_tree(vec![lf(1), lf(1)]);
    assert!(tree.has_shape(&c));
    let refused = |edit: &dyn Fn(&mut ArfClfTree)| {
        let mut t = tree.clone();
        edit(&mut t);
        !t.has_shape(&c)
    };
    let inf = f64::INFINITY;
    for bad in [-1.0, inf, f64::NAN] {
        assert!(refused(&|t| t.labeled_weight = bad), "{bad}");
        assert!(refused(&|t| t.leaves[0].counts[0] = bad), "{bad}");
        assert!(refused(&|t| t.leaves[0].last_split_attempt = bad), "{bad}");
        assert!(
            refused(&|t| t.leaves[0].last_split_attempt_w2 = bad),
            "{bad}"
        );
        assert!(refused(&|t| t.leaves[0].mc_correct = bad), "{bad}");
        assert!(refused(&|t| t.leaves[0].nb_correct = bad), "{bad}");
    }
    assert!(refused(&|t| t.leaves[0].counts.push(1.0)));
    assert!(refused(&|t| t.leaves[0].capped = true));
    assert!(refused(&|t| {
        t.leaves[0].subspace.pop();
    }));
    // Links past the nodes there are, a feature past the features and a
    // threshold that is no number.
    assert!(refused(&|t| t.root = NodeRef::Branch(5)));
    assert!(refused(&|t| t.branches[0].left = NodeRef::Leaf(7)));
    assert!(refused(&|t| t.branches[0].feature = 2));
    assert!(refused(&|t| t.branches[0].threshold = f64::NAN));
    // A leaf at another depth than the one it sits at.
    assert!(refused(&|t| t.leaves[0].depth = 2));
}

#[test]
fn a_member_with_no_row_has_accuracy_zero() {
    let c = cfg(2, 2);
    let mut member = ArfClfMember::new(&c, c.draw_stream(), 0);
    assert_eq!(member.accuracy(), 0.0);
    (member.correct_weight, member.total_weight) = (3.0, 4.0);
    assert_eq!(member.accuracy(), 0.75);
}

#[test]
fn a_background_tree_takes_half_the_budget_or_what_the_active_one_leaves() {
    let c = cfg(2, 2);
    let stream = c.draw_stream();
    let mut member = ArfClfMember::new(&c, stream, 0);
    let budget = 100_001;
    assert_eq!(member.split_caps(&c, budget), (budget, 0));
    let mut seq = 0;
    member.background = Some(ArfClfTree::new(&c, stream, 0, &mut seq));
    assert_eq!(member.split_caps(&c, budget), (50_001, 50_000));
    // An active tree past its half leaves the rest to the background one,
    // never less than a root leaf needs.
    let active = member.tree.struct_bytes(&c);
    let tight = active + 10;
    let min = c.min_tree_bytes();
    assert_eq!(member.split_caps(&c, tight), (0, tight));
    let mut wide = member.clone();
    while wide.tree.struct_bytes(&c) <= 3 * min {
        let l = ArfClfLeaf::new(0, vec![0.0, 0.0], vec![0, 1], true);
        wide.tree.leaves.push(l);
    }
    let big = wide.tree.struct_bytes(&c);
    let budget = big + min + 100;
    assert_eq!(wide.split_caps(&c, budget), (big, min + 100));
    let budget = big + min - 100;
    assert_eq!(wide.split_caps(&c, budget), (budget - min, min));
}

#[test]
fn a_background_tree_past_the_budget_is_dropped() {
    let c = cfg(2, 2);
    let stream = c.draw_stream();
    let mut member = ArfClfMember::new(&c, stream, 0);
    let mut seq = 0;
    member.background = Some(ArfClfTree::new(&c, stream, 0, &mut seq));
    let both = member.tree.struct_bytes(&c) * 2;
    let mut kept = member.clone();
    kept.enforce_budget(&c, both);
    assert!(kept.background.is_some());
    member.enforce_budget(&c, both - 1);
    assert!(member.background.is_none());
    // What the budget holds no observer for gives it up.
    let mut lone = ArfClfMember::new(&c, stream, 0);
    let lf = &mut lone.tree.leaves[0];
    lf.obs = Some(vec![GaussianObs::default(); 4]);
    lf.w2 = vec![0.0; 2];
    lone.enforce_budget(&c, lone.tree.struct_bytes(&c));
    assert!(lone.tree.leaves[0].obs.is_none() && lone.tree.leaves[0].capped);
}

/// A forest of three majority-class stumps over three classes, each tree's
/// leaf counting as given and each member's accuracy `correct / 4`.
fn forest(counts: [[f64; 3]; 3], correct: [f64; 3]) -> ArfClassifier {
    let c = ArfClassifierCfg {
        n_models: 3,
        leaf_prediction: LeafPrediction::MajorityClass,
        ..cfg(2, 3)
    };
    let mut m = ArfClassifier::new(c).unwrap();
    for ((member, n), right) in m.members.iter_mut().zip(counts).zip(correct) {
        member.tree = stump(ArfClfLeaf::new(0, n.to_vec(), vec![0, 1], true));
        (member.correct_weight, member.total_weight) = (right, 4.0);
    }
    (m.w_sum, m.labeled_weight) = (5.0, 5.0);
    m
}

fn scored(m: &ArfClassifier) -> Step {
    let mut out = Step::default();
    m.predict_into(&[1.0, 2.0], 1.0, &mut out);
    out
}

#[test]
fn the_forest_votes_by_each_members_accuracy() {
    let counts = [[3.0, 1.0, 0.0], [0.0, 2.0, 2.0], [1.0, 1.0, 2.0]];
    let shares = counts.map(|n| {
        let tot: f64 = n.iter().sum();
        n.map(|v| v / tot)
    });
    let correct = [1.0, 2.0, 4.0];
    let weights = correct.map(|v| v / 4.0);
    let sum: f64 = weights.iter().sum();
    let votes: [f64; 3] =
        std::array::from_fn(|k| (0..3).map(|i| weights[i] * shares[i][k]).sum::<f64>() / sum);
    let out = scored(&forest(counts, correct));
    assert_eq!(out.pred.len(), 4);
    let best = (0..3)
        .max_by(|&a, &b| votes[a].total_cmp(&votes[b]))
        .unwrap();
    assert_eq!(out.pred[0], best as f64);
    near_all(&out.pred[1..], &votes);
    // With no member right yet, each counts alike.
    let even: [f64; 3] = std::array::from_fn(|k| (0..3).map(|i| shares[i][k]).sum::<f64>() / 3.0);
    let out = scored(&forest(counts, [0.0; 3]));
    near_all(&out.pred[1..], &even);
    // A tie names the first of the classes; `weighted_vote` off counts alike.
    let tied = [[1.0, 1.0, 0.0]; 3];
    assert_eq!(scored(&forest(tied, [0.0; 3])).pred[0], 0.0);
    let mut uniform = forest(counts, correct);
    uniform.cfg.weighted_vote = false;
    near_all(&scored(&uniform).pred[1..], &even);
    let late = [[0.0, 0.0, 1.0]; 3];
    assert_eq!(scored(&forest(late, correct)).pred[0], 2.0);
}

#[test]
fn a_forest_below_its_floor_withholds_every_output() {
    let counts = [[3.0, 1.0, 0.0]; 3];
    let mut m = forest(counts, [1.0; 3]);
    m.cfg.min_weight = 5.0;
    assert!(scored(&m).pred[0] == 0.0);
    m.cfg.min_weight = 6.0;
    let out = scored(&m);
    assert_eq!(out.pred.len(), 4);
    assert!(out.pred.iter().all(|v| v.is_nan()));
    assert_eq!(out.withheld, Reason::NotIdentified);
    // Before any weight, it is warming up.
    m.w_sum = 0.0;
    assert_eq!(scored(&m).withheld, Reason::WarmRows);
    // No tree has learned anything to answer with.
    let fresh = ArfClassifier::new(cfg(2, 3)).unwrap();
    let out = scored(&fresh);
    assert_eq!(out.pred.len(), 4);
    assert!(out.pred.iter().all(|v| v.is_nan()));
}

#[test]
fn a_row_the_forest_cannot_read_is_refused() {
    let m = forest([[3.0, 1.0, 0.0]; 3], [1.0; 3]);
    let refused = |x: &[f64], d: f64| {
        let mut out = Step::default();
        m.predict_into(x, d, &mut out);
        assert_eq!(out.pred.len(), 4, "{x:?} {d}");
        out.pred.iter().all(|v| v.is_nan())
    };
    let inf = f64::INFINITY;
    assert!(!refused(&[1.0, 2.0], 0.0));
    assert!(refused(&[1.0], 1.0));
    assert!(refused(&[1.0, f64::NAN], 1.0));
    assert!(refused(&[1.0, 2.0], inf));
    assert!(refused(&[1.0, 2.0], -1.0));
    // A learning row is refused on the same grounds and for its weight or a
    // wrong count of targets, and leaves the forest as it was.
    let refused = |x: &[f64], y: &[Option<f64>], d: f64, w: f64| {
        let mut fed = m.clone();
        let mut out = Step::default();
        fed.learn_into(x, y, d, w, &mut out);
        assert_eq!(out.pred.len(), 4);
        out.pred.iter().all(|v| v.is_nan()) && fed == m
    };
    let y = [Some(1.0)];
    assert!(refused(&[1.0], &y, 1.0, 1.0));
    assert!(refused(&[1.0, 2.0], &[Some(1.0), Some(1.0)], 1.0, 1.0));
    assert!(refused(&[1.0, f64::NAN], &y, 1.0, 1.0));
    assert!(refused(&[1.0, 2.0], &y, inf, 1.0));
    assert!(refused(&[1.0, 2.0], &y, -1.0, 1.0));
    assert!(refused(&[1.0, 2.0], &y, 1.0, inf));
    assert!(refused(&[1.0, 2.0], &y, 1.0, -1.0));
    // A row of weight 0 is predicted and teaches nothing.
    let mut fed = m.clone();
    let mut out = Step::default();
    fed.learn_into(&[1.0, 2.0], &y, 0.0, 0.0, &mut out);
    assert_eq!(out.pred, scored(&m).pred);
    assert_eq!(fed, m);
    // The smallest normal weight is a row.
    fed.w_sum = 0.0;
    fed.learn_into(&[1.0, 2.0], &[None], 1.0, f64::MIN_POSITIVE, &mut out);
    assert_eq!(fed.w_sum, f64::MIN_POSITIVE);
}

#[test]
fn a_label_that_is_no_class_is_not_learned() {
    let m = ArfClassifier::new(cfg(1, 2)).unwrap();
    for y in [None, Some(0.0), Some(1.0)] {
        assert_eq!(m.parse_label(&[y]), y.map(|v| v as usize), "{y:?}");
    }
    let inf = f64::INFINITY;
    for y in [-1.0, -0.5, 0.5, 1.5, 2.0, 1e300, inf, -inf, f64::NAN] {
        assert_eq!(m.parse_label(&[Some(y)]), None, "{y}");
    }
}

#[test]
fn a_member_is_right_for_the_rows_it_named() {
    let c = ArfClassifierCfg {
        n_models: 3,
        ..cfg(1, 2)
    };
    let mut m = ArfClassifier::new(c).unwrap();
    let mut out = Step::default();
    // The first row leaves no member with an answer.
    m.learn_into(&[1.0], &[Some(1.0)], 1.0, 2.0, &mut out);
    assert_eq!((m.w_sum, m.labeled_weight, m.rows_learned), (2.0, 2.0, 1));
    assert!(m.members.iter().all(|x| x.total_weight == 0.0));
    for x in &mut m.members {
        x.tree = stump(ArfClfLeaf::new(0, vec![0.0, 1e9], vec![0], true));
    }
    for y in [1.0, 0.0, 1.0] {
        m.learn_into(&[1.0], &[Some(y)], 1.0, 2.0, &mut out);
    }
    assert_eq!((m.w_sum, m.labeled_weight, m.rows_learned), (8.0, 8.0, 4));
    for x in &m.members {
        assert_eq!((x.correct_weight, x.total_weight), (4.0, 6.0));
    }
}

#[test]
fn a_forest_counts_its_members_trees_and_alarms() {
    let c = ArfClassifierCfg {
        n_models: 3,
        emit_n_replaced: true,
        ..cfg(2, 3)
    };
    let mut m = ArfClassifier::new(c.clone()).unwrap();
    assert_eq!(m.cfg(), &c);
    assert_eq!(
        (m.n_features(), m.n_targets(), m.n_outputs(), m.n_models()),
        (2, 1, 4, 3)
    );
    assert_eq!(
        (
            OnlineModel::n_features(&m),
            OnlineModel::n_targets(&m),
            OnlineModel::n_outputs(&m)
        ),
        (2, 1, 4)
    );
    for (i, (w, d)) in [(2, 1), (0, 0), (5, 4)].into_iter().enumerate() {
        (m.members[i].n_warnings, m.members[i].n_drifts) = (w, d);
    }
    (m.w_sum, m.labeled_weight) = (2.5, 1.5);
    assert_eq!(m.n_eff(), 2.5);
    assert_eq!((m.n_warnings_detected(), m.n_drifts_detected()), (7, 5));
    assert_eq!(
        [
            m.n_warnings_for(0),
            m.n_warnings_for(2),
            m.n_warnings_for(3)
        ],
        [Some(2), Some(5), None]
    );
    assert_eq!(
        [m.n_drifts_for(0), m.n_drifts_for(2), m.n_drifts_for(3)],
        [Some(1), Some(4), None]
    );
    assert_eq!(m.counts_extra(), Some(Extra::Counts { counts: vec![5.0] }));
    m.cfg.emit_n_replaced = false;
    assert_eq!(m.counts_extra(), None);
    let mut out = Vec::new();
    assert!(m.target_n_eff_into(&mut out));
    assert_eq!(out, [1.5]);
    assert_eq!(m.n_background_trees(), 0);
    let stream = m.cfg.draw_stream();
    let mut seq = 0;
    for i in 0..2 {
        m.members[i].background = Some(ArfClfTree::new(&m.cfg, stream, i, &mut seq));
    }
    assert_eq!(m.n_background_trees(), 2);
    assert_eq!((m.total_leaves(), m.total_branches()), (3, 0));
    let lf = ArfClfLeaf::new(1, vec![0.0; 3], vec![0], true);
    m.members[0].tree = split_tree(vec![lf.clone(), lf]);
    assert_eq!((m.total_leaves(), m.total_branches()), (4, 1));
    // A background tree's bytes are counted with its member's.
    let member = &m.members[0];
    let bg = member.background.as_ref().unwrap();
    assert_eq!(
        member.state_bytes(&m.cfg),
        member.tree.state_bytes(&m.cfg) + bg.state_bytes(&m.cfg)
    );
    assert_eq!(
        m.state_bytes(),
        m.cfg.fixed_overhead_bytes() + m.members.iter().map(|x| x.state_bytes(&m.cfg)).sum::<u64>()
    );
}

/// Two members draw their own subspaces, a tree's index keeping them apart.
#[test]
fn each_member_draws_its_own_subspace() {
    let c = ArfClassifierCfg {
        n_features: 64,
        n_models: 8,
        ..Default::default()
    };
    let m = ArfClassifier::new(c).unwrap();
    let first = &m.members[0].tree.leaves[0].subspace;
    assert!(
        m.members[1..]
            .iter()
            .any(|x| &x.tree.leaves[0].subspace != first)
    );
}

#[test]
fn a_cap_can_be_lowered_to_what_the_structure_needs_and_no_further() {
    let c = ArfClassifierCfg {
        n_models: 2,
        grace_period: 10.0,
        adwin_delta: None,
        warning_delta: None,
        ..cfg(2, 2)
    };
    let mut m = ArfClassifier::new(c).unwrap();
    for i in 0..200 {
        let x = [(i % 9) as f64, (i % 4) as f64];
        m.step(&x, &[Some(f64::from(i % 9 > 4))], 1.0, 1.0);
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
fn a_restored_forest_with_a_damaged_weight_or_member_is_refused() {
    let m = forest([[3.0, 1.0, 0.0]; 3], [1.0; 3]);
    let c = m.cfg.clone();
    assert!(m.sound());
    let bad = |edit: &dyn Fn(&mut ArfClassifier)| {
        let mut t = m.clone();
        edit(&mut t);
        !t.sound()
    };
    for v in [-1.0, f64::INFINITY] {
        assert!(bad(&|t| t.w_sum = v), "w_sum {v}");
        assert!(bad(&|t| t.labeled_weight = v), "labeled {v}");
        assert!(bad(&|t| t.members[0].correct_weight = v), "correct {v}");
        assert!(bad(&|t| t.members[0].total_weight = v), "total {v}");
    }
    assert!(bad(&|t| t.members[0].correct_weight = 5.0));
    // A member's detectors are the ones the settings keep.
    let mut both = c.clone();
    (both.adwin_delta, both.warning_delta) = (Some(0.001), Some(0.01));
    let full = ArfClassifier::new(both).unwrap();
    assert!(full.sound());
    let bad = |edit: &dyn Fn(&mut ArfClfMember)| {
        let mut t = full.clone();
        edit(&mut t.members[0]);
        !t.sound()
    };
    assert!(bad(&|x| x.warning_detector = None));
    assert!(bad(&|x| x.drift_detector = None));
    let other = Adwin::new(arf_adwin_cfg(0.5, 2048, AdwinRange::Fixed(1.0)));
    assert!(bad(&|x| x.warning_detector = Some(other.clone())));
    assert!(bad(&|x| x.drift_detector = Some(other.clone())));
}

#[test]
fn a_predict_with_a_floor_answers_and_keeps_the_settings() {
    let mut m = forest([[3.0, 1.0, 0.0]; 3], [1.0; 3]);
    let out = m.predict_with_floor(&[1.0, 2.0], &[Some(1.0)], 1.0, 0.0);
    assert_eq!(out.pred, scored(&m).pred);
    assert_eq!(out.pred.len(), 4);
    let before = m.cfg.min_weight;
    let out = m.predict_with_floor(&[1.0, 2.0], &[Some(1.0)], 1.0, 100.0);
    assert!(out.pred.iter().all(|v| v.is_nan()));
    assert_eq!(m.cfg.min_weight, before);
}

/// An active leaf's observers cost a member its budget: one that fits half of
/// it each leaves the active tree the other half.
#[test]
fn a_background_tree_is_spawned_where_the_budget_holds_one() {
    let c = cfg(2, 2);
    let stream = c.draw_stream();
    let mut base = ArfClfMember::new(&c, stream, 0);
    let reserve = arf_clf_obs_reserve(2, 2);
    // Four leaves with observers.
    let mut lf = ArfClfLeaf::new(0, vec![1.0, 0.0], vec![0, 1], true);
    lf.obs = Some(vec![GaussianObs::default(); 4]);
    lf.w2 = vec![0.0; 2];
    base.tree.leaves = vec![lf.clone(); 4];
    let active = base.tree.struct_bytes(&c);
    let spawn = |budget: u64| {
        let mut x = base.clone();
        x.try_spawn_background(&c, budget, stream, 0);
        let held = x.tree.leaves.iter().filter(|l| l.obs.is_some()).count();
        (x.background.is_some(), held)
    };
    // Half each: the active tree keeps what its half holds.
    assert_eq!(spawn(2 * (active + 2 * reserve)), (true, 2));
    let min = c.min_tree_bytes();
    assert_eq!(spawn(active + min - 1), (false, 4));
    assert_eq!(spawn(active + min), (true, 0));
    // A half too small for a tree leaves the active one only its structure.
    let single = ArfClfLeaf {
        counts: vec![1.0, 0.0],
        ..lf
    };
    base.tree.leaves = vec![single];
    let mut x = base.clone();
    x.try_spawn_background(&c, 2 * min - 1, stream, 0);
    assert!(x.background.is_some() && x.tree.leaves[0].obs.is_none());
}

#[test]
fn a_promotion_takes_the_background_tree_and_starts_the_record_over() {
    let c = ArfClassifierCfg {
        adwin_delta: Some(0.001),
        warning_delta: Some(0.01),
        ..cfg(2, 2)
    };
    let stream = c.draw_stream();
    let mut member = ArfClfMember::new(&c, stream, 0);
    let mut seq = 0;
    let mut bg = ArfClfTree::new(&c, stream, 0, &mut seq);
    bg.rows_learned = 7;
    member.background = Some(bg);
    (member.correct_weight, member.total_weight) = (3.0, 4.0);
    for d in [&mut member.warning_detector, &mut member.drift_detector] {
        d.as_mut().unwrap().update(1.0);
    }
    let budget = 1 << 20;
    member.promote_or_reset(&c, budget, stream, 0);
    assert_eq!(member.tree.rows_learned, 7);
    assert!(member.background.is_none());
    assert_eq!((member.correct_weight, member.total_weight), (0.0, 0.0));
    for d in [&member.warning_detector, &member.drift_detector] {
        assert_eq!(d.as_ref().unwrap().width(), 0.0);
    }
    // With none waiting, a new tree is started.
    let before = member.subspace_seq;
    member.promote_or_reset(&c, budget, stream, 0);
    assert_eq!(member.tree.rows_learned, 0);
    assert!(member.subspace_seq > before);
}

/// Two classes apart, `left` rows at 0 and `right` rows at 6, and the split
/// found at the middle threshold under a least branch share of `share`.
fn parted(left: usize, right: usize, share: f64) -> Option<SplitCand> {
    let c = ArfClassifierCfg {
        n_splits: 1,
        min_branch_fraction: share,
        ..cfg(1, 2)
    };
    let lf = leaf(&[&[&vec![0.0; left], &vec![6.0; right]]]);
    stump(lf.clone()).best_candidate_of(&c, &lf, 0, &[left as f64, right as f64])
}

#[test]
fn a_split_leaves_each_side_more_than_its_least_share() {
    for (left, right) in [(1, 9), (9, 1)] {
        for share in [0.2, 0.1] {
            assert!(
                parted(left, right, share).is_none(),
                "{left}:{right} {share}"
            );
        }
        let best = parted(left, right, 0.099).expect("a split");
        assert_eq!(best.left, [left as f64, 0.0]);
        assert_eq!(best.right, [0.0, right as f64]);
    }
}

/// A threshold on a class's least value splits that class by its Gaussian's
/// share below it, not wholly to the right.
#[test]
fn a_class_whose_least_value_is_the_threshold_is_shared() {
    let c = ArfClassifierCfg {
        n_splits: 1,
        ..cfg(1, 2)
    };
    // Span 0 to 6, the one threshold 3, class 1's least value.
    let lf = leaf(&[&[&[0.0, 2.0], &[3.0, 6.0]]]);
    let best = stump(lf.clone())
        .best_candidate_of(&c, &lf, 0, &[2.0, 2.0])
        .expect("a split");
    assert_eq!(best.threshold, 3.0);
    // Class 1 reads as a Gaussian of mean 4.5 and variance 4.5: twice its
    // cumulative share at 3, `Phi(-0.707...) = 0.2397500611`.
    let below = best.left[1];
    assert!((below - 2.0 * 0.239_750_061_1).abs() < 1e-6, "{below}");
    assert_eq!(best.left, [2.0, below]);
    assert_eq!(best.right, [0.0, 2.0 - below]);
}

/// Two features that part the classes alike tie, and are split where the
/// bound `sqrt(ln(1/delta) / 2n)` is below `tau`: not at it.
#[test]
fn a_tie_is_not_split_at_a_tau_of_the_bound_itself() {
    let delta = 1e-20;
    let eps = (libm::log(1.0 / delta) / (2.0 * 16.0)).sqrt();
    for (tau, splits) in [(eps, 0), (eps.next_up(), 1)] {
        let c = ArfClassifierCfg {
            merit_preprune: false,
            delta,
            tau,
            ..strict(2)
        };
        assert_eq!(attempt(&c, &[APART, APART]).branches.len(), splits);
    }
}

#[test]
fn a_member_that_errs_more_warns_and_drifts() {
    let c = ArfClassifierCfg {
        adwin_delta: Some(0.001),
        warning_delta: Some(0.01),
        grace_period: 1e12,
        ..cfg(1, 2)
    };
    let c = ArfClassifierCfg {
        leaf_prediction: LeafPrediction::MajorityClass,
        ..c
    };
    let mut m = ArfClassifier::new(c).unwrap();
    for x in &mut m.members {
        x.tree = stump(ArfClfLeaf::new(0, vec![1e12, 0.0], vec![0], true));
    }
    let mut out = Step::default();
    for i in 0..400 {
        let y = f64::from(u8::from(i >= 200));
        m.learn_into(&[1.0], &[Some(y)], 1.0, 1.0, &mut out);
    }
    for (mi, x) in m.members.iter().enumerate() {
        assert!(x.n_warnings > 0 && x.n_drifts > 0, "member {mi}");
    }
}

/// The schedule's pass is there to wake capped leaves. A tree with none
/// capped is left as it is, even where its cap holds no observer: a
/// background tree can be so, its root spawned in more than the half of the
/// budget the later rows give it.
#[test]
fn a_tree_with_no_capped_leaf_is_not_ranked_again_by_the_schedule() {
    let c = ArfClassifierCfg {
        grace_period: 10.0,
        ..cfg(1, 2)
    };
    let stream = c.draw_stream();
    let mut seq = 0;
    let mut tree = ArfClfTree::new(&c, stream, 0, &mut seq);
    let cap = tree.struct_bytes(&c);
    for _ in 0..20 {
        tree.learn(&[1.0], 0, 1.0, 1.0, cap, &c, stream, 0, &mut seq);
    }
    let lf = &tree.leaves[0];
    assert!(lf.active && !lf.capped && lf.obs.is_some());
}

/// The `delta` near `exp(-32)` whose bound over 16 rows,
/// `sqrt(ln(1/delta) / 32)`, is 1 to the bit.
fn delta_of_a_bound_of_1() -> f64 {
    let near = libm::exp(-32.0).to_bits();
    (-2000..2000)
        .map(|k| f64::from_bits(near.wrapping_add_signed(k)))
        .find(|&d| (libm::log(1.0 / d) / 32.0).sqrt() == 1.0)
        .expect("a delta whose bound is 1")
}

/// A merit, or a lead of the best over the runner-up, equal to the bound is
/// not past it: the leaf does not split, and does at a smaller bound.
#[test]
fn a_lead_of_the_bound_itself_does_not_split() {
    // With the pre-prune the best merit, 1, stands alone against the bound;
    // without it, its lead of 1 over a runner-up of 0.
    for (preprune, values) in [(true, &[APART][..]), (false, &[APART, ALIKE][..])] {
        for (delta, splits) in [(delta_of_a_bound_of_1(), 0), (1.3e-14, 1)] {
            let c = ArfClassifierCfg {
                merit_preprune: preprune,
                delta,
                tau: 0.0,
                ..strict(values.len())
            };
            assert_eq!(
                attempt(&c, values).branches.len(),
                splits,
                "preprune {preprune}, delta {delta:e}"
            );
        }
    }
}

/// The smallest weight above 0 a model takes is still learned from: each of
/// the bagging's draws multiplies it, so the row's weight in the tree stays a
/// number above 0.
#[test]
fn a_row_of_the_smallest_weight_is_learned() {
    use crate::OnlineModel;
    let mut m = ArfClassifier::new(ArfClassifierCfg {
        lambda_value: 50.0,
        ..cfg(1, 2)
    })
    .unwrap();
    m.step(&[1.0], &[Some(1.0)], 1.0, f64::MIN_POSITIVE);
    assert_eq!(m.predict(&[1.0], 1.0).pred, [1.0, 0.0, 1.0]);
}
