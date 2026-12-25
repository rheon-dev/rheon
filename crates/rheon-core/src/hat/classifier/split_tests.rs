//! The adaptive tree classifier's reserve and cap, its restored-state
//! checks, its naive Bayes leaves against the Gaussian density written out,
//! and when it tries a split.

use super::*;

fn cfg(n_features: usize, n_classes: usize) -> HatClassifierCfg {
    HatClassifierCfg {
        n_features,
        n_classes,
        grace_period: 1e9,
        delta: 1e-7,
        bootstrap_sampling: false,
        ..Default::default()
    }
}

/// A tree of one leaf that has learned `rows` of `(x, class)`.
fn leaf_of(cfg: HatClassifierCfg, rows: &[(&[f64], f64)]) -> HatClassifier {
    let mut m = HatClassifier::new(cfg).unwrap();
    for (x, y) in rows {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    assert!(m.branches.is_empty());
    m
}

/// An observer is 40 bytes a feature and class, and each class keeps 8 more.
#[test]
fn the_observer_reserve_is_forty_bytes_a_feature_and_class() {
    assert_eq!(hat_clf_obs_reserve(3, 4), 40 * 3 * 4 + 8 * 4);
}

/// The cap may be exactly what one leaf needs, not a byte less.
#[test]
fn a_cap_of_one_leaf_is_enough() {
    let base = cfg(3, 2);
    let need = base.min_state_bytes();
    let with = |cap| HatClassifierCfg {
        max_state_bytes: Some(cap),
        ..base.clone()
    };
    assert!(with(need).validate().is_ok());
    assert!(with(need - 1).validate().is_err());
}

/// A restored leaf is refused where its observers are not of its shape: each
/// fault alone.
#[test]
fn a_leaf_with_one_fault_is_unsound() {
    let good = leaf_of(cfg(2, 2), &[(&[0.0, 1.0], 0.0), (&[2.0, 3.0], 1.0)]);
    assert!(good.sound());
    type Edit = fn(&mut HatClfLeaf);
    let edits: [(&str, Edit); 5] = [
        ("one observer too many", |l| {
            l.obs.as_mut().unwrap().push(GaussianObs::default())
        }),
        ("one w2 too many", |l| l.w2.push(0.0)),
        ("no squared weight where there are rows", |l| l.w2[0] = 0.0),
        ("a squared weight past any number", |l| {
            l.w2[0] = f64::INFINITY
        }),
        ("a negative observer", |l| {
            l.obs.as_mut().unwrap()[0].n = -1.0
        }),
    ];
    for (what, edit) in edits {
        let mut bad = good.clone();
        edit(&mut bad.leaves[0]);
        assert!(!bad.sound(), "{what}");
    }
}

/// A leaf with counts but no observers yet, as a split leaves its children,
/// is not read by naive Bayes, and gives it no vote.
#[test]
fn a_leaf_without_observers_has_no_naive_bayes_answer() {
    let mut m = leaf_of(
        HatClassifierCfg {
            leaf_prediction: LeafPrediction::NaiveBayes,
            ..cfg(2, 2)
        },
        &[(&[0.0, 1.0], 0.0), (&[2.0, 3.0], 1.0)],
    );
    assert!(m.use_nb(&m.leaves[0]));
    assert!(m.nb_class(&m.leaves[0], &[0.0, 1.0]).is_some());
    m.leaves[0].drop_obs();
    assert!(!m.use_nb(&m.leaves[0]));
    assert_eq!(m.nb_class(&m.leaves[0], &[0.0, 1.0]), None);
}

/// A feature is scored where every class present has a spread in it; a
/// class that has not come says nothing.
#[test]
fn a_feature_is_scored_where_every_class_present_has_spread() {
    let m = leaf_of(
        cfg(2, 3),
        &[
            (&[0.0, 5.0], 0.0),
            (&[1.0, 5.0], 0.0),
            (&[2.0, 6.0], 1.0),
            (&[4.0, 9.0], 1.0),
        ],
    );
    let leaf = &m.leaves[0];
    let obs = leaf.obs.as_deref().unwrap();
    assert!(HatClassifier::nb_scores_feature(leaf, obs, 3, 0, true));
    assert!(!HatClassifier::nb_scores_feature(leaf, obs, 3, 1, true));
}

/// Without pre-pruning, a feature with no spread in a class adds nothing to
/// that class's score.
#[test]
fn a_flat_feature_adds_nothing_without_preprune() {
    let m = leaf_of(
        HatClassifierCfg {
            merit_preprune: false,
            ..cfg(2, 2)
        },
        &[(&[0.0, 5.0], 0.0), (&[2.0, 6.0], 1.0), (&[4.0, 9.0], 1.0)],
    );
    let score = m.nb_log_score(&m.leaves[0], &[1.0, 1.0], 0, 3.0);
    assert_eq!(score, libm::log(1.0 / 3.0));
}

/// The log of the normal density at `x`.
fn log_normal(x: f64, mean: f64, var: f64) -> f64 {
    -(x - mean) * (x - mean) / (2.0 * var) - 0.5 * (2.0 * std::f64::consts::PI * var).ln()
}

/// When every class's score is past any number, the score keeps the features
/// that are scored and that some present class can still answer for: the
/// first is past every class's density, the last is flat in one class.
#[test]
fn the_finite_terms_are_the_features_some_class_answers_for() {
    let tiny = 1e-150;
    let m = leaf_of(
        cfg(4, 2),
        &[
            (&[0.0, 1.0, 0.0, 7.0], 0.0),
            (&[tiny, 2.0, tiny, 7.0], 0.0),
            (&[0.0, 3.0, 4.0, 1.0], 1.0),
            (&[tiny, 5.0, 8.0, 4.0], 1.0),
        ],
    );
    let x = [1e5; 4];
    let want = 0.5f64.ln() + log_normal(1e5, 4.0, 2.0) + log_normal(1e5, 6.0, 8.0);
    let got = m.nb_log_score_finite_terms(&m.leaves[0], &x, 1, 4.0);
    assert!((got - want).abs() <= 1e-12 * want.abs(), "{got} {want}");
}

/// The Hoeffding bound's range is the log of the classes in play: three
/// classes need more rows than the first grace period gives for the gain of
/// one binary split (0.918 bits), and split once they have them.
#[test]
fn the_bounds_range_is_the_log_of_the_classes() {
    let mut m = HatClassifier::new(HatClassifierCfg {
        grace_period: 15.0,
        ..cfg(1, 3)
    })
    .unwrap();
    let mut row = |i: usize| {
        let c = (i % 3) as f64;
        m.step(&[10.0 * c + (i % 5) as f64 * 0.1], &[Some(c)], 1.0, 1.0);
        m.branches.len()
    };
    let at_first = (0..15).map(&mut row).last().unwrap();
    assert_eq!(at_first, 0);
    let later = (15..90).map(&mut row).last().unwrap();
    assert!(later > 0);
}

/// Without pre-pruning a split is tried once every grace period of weight.
#[test]
fn a_split_is_tried_once_a_grace_period() {
    let mut m = HatClassifier::new(HatClassifierCfg {
        grace_period: 10.0,
        merit_preprune: false,
        ..cfg(1, 2)
    })
    .unwrap();
    for i in 0..25 {
        m.step(&[i as f64], &[Some(0.0)], 1.0, 1.0);
    }
    assert_eq!(m.leaves[0].last_split_attempt, 20.0);
}
