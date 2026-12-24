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
        let learned = m.members.iter().filter(|x| x.tree.rows_learned == 1).count() as u64;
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
