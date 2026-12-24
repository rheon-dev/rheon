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
