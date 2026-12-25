//! The classifier's words, its mixed-feature (hurdle) naive Bayes where a
//! factor overflows, the bytes a mixed feature takes, and what a saved tree
//! keeps.

use super::*;

fn cfg(leaf_prediction: LeafPrediction) -> HoeffdingTreeClassifierCfg {
    HoeffdingTreeClassifierCfg {
        n_features: 2,
        n_classes: 3,
        leaf_prediction,
        // No split: every row reads the root leaf.
        grace_period: 1e18,
        ..Default::default()
    }
}

/// Which columns a stream shows: feature 0 is 0 on half the rows and
/// otherwise a value near its class, feature 1 a value near its class. A
/// column not shown is 0 on every row, so it is neither mixed nor scored.
#[derive(Clone, Copy)]
struct Shown {
    sparse: bool,
    dense: bool,
}

const BOTH: Shown = Shown {
    sparse: true,
    dense: true,
};

fn rows(n: usize, shown: Shown) -> Vec<([f64; 2], f64)> {
    scaled_rows(n, shown, 1.0)
}

/// [`rows`] with every value times `scale`.
fn scaled_rows(n: usize, shown: Shown, scale: f64) -> Vec<([f64; 2], f64)> {
    let mut g = crate::SplitMix64::new(11);
    (0..n)
        .map(|i| {
            let c = i % 3;
            let zero = g.uniform() < 0.3 + 0.2 * c as f64;
            let v = 2.0 + c as f64 + g.uniform();
            let u = -1.0 - c as f64 + 3.0 * g.uniform();
            let x = [
                if shown.sparse && !zero {
                    v * scale
                } else {
                    0.0
                },
                if shown.dense { u * scale } else { 0.0 },
            ];
            (x, c as f64)
        })
        .collect()
}

fn fed(cfg: HoeffdingTreeClassifierCfg, data: &[([f64; 2], f64)]) -> HoeffdingTreeClassifier {
    let k = cfg.n_features;
    let mut m = HoeffdingTreeClassifier::new(cfg).unwrap();
    for (x, y) in data {
        // Any feature past the two is 0 throughout.
        let mut x = x.to_vec();
        x.resize(k, 0.0);
        m.step(&x, &[Some(*y)], 1.0, 1.0);
    }
    m
}

fn close(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(p, q)| (p - q).abs() < 1e-12)
}

/// Each split criterion and leaf prediction is written and read by one word,
/// and another word is refused.
#[test]
fn each_choice_is_read_back_from_its_word() {
    for (v, word) in [
        (SplitCriterion::InfoGain, "info_gain"),
        (SplitCriterion::Gini, "gini"),
        (SplitCriterion::Hellinger, "hellinger"),
    ] {
        assert_eq!(v.name(), word);
        assert_eq!(SplitCriterion::parse(word), Ok(v));
    }
    for (v, word) in [
        (LeafPrediction::MajorityClass, "majority"),
        (LeafPrediction::NaiveBayes, "naive_bayes"),
        (LeafPrediction::NaiveBayesAdaptive, "adaptive"),
    ] {
        assert_eq!(v.name(), word);
        assert_eq!(LeafPrediction::parse(word), Ok(v));
    }
    assert!(SplitCriterion::parse("entropy").is_err());
    assert!(LeafPrediction::parse("bayes").is_err());
}

/// The class naive Bayes picks at a leaf with a mixed feature is the one with
/// the largest of the probabilities the leaf reads.
#[test]
fn the_mixed_leafs_class_is_its_most_probable_one() {
    let m = fed(cfg(LeafPrediction::NaiveBayes), &rows(300, BOTH));
    let leaf = &m.leaves[0];
    assert_eq!(leaf.mixed, vec![0]);
    let mut seen = [false; 3];
    for i in 0..40 {
        let x = [
            if i % 3 == 0 {
                0.0
            } else {
                2.0 + 0.08 * i as f64
            },
            -3.0 + 0.12 * i as f64,
        ];
        let got = m.predict(&x, 1.0).pred;
        assert_eq!(
            m.nb_class(leaf, &x),
            Some(got[0] as usize),
            "{x:?}: {got:?}"
        );
        seen[got[0] as usize] = true;
    }
    assert_eq!(seen, [true; 3], "every class is picked somewhere");
}

/// Where one feature's factor overflows for every class, the read leaves that
/// feature out: it is the read of a tree that never saw it, whether the
/// feature left is the mixed one or the plain one.
#[test]
fn a_factor_that_overflows_for_every_class_is_left_out() {
    // At this scale a value of 1e60 is some 1e160 spreads away: every class's
    // log density overflows.
    const SCALE: f64 = 1e-100;
    const FAR: f64 = 1e60;
    let tree = |sparse: bool, dense: bool| {
        fed(
            cfg(LeafPrediction::NaiveBayes),
            &scaled_rows(300, Shown { sparse, dense }, SCALE),
        )
    };
    let both = tree(true, true);
    let sparse_only = tree(true, false);
    let dense_only = tree(false, true);
    assert!(sparse_only.leaves[0].mixed == [0] && dense_only.leaves[0].mixed.is_empty());
    for v in [0.0, 2.6 * SCALE, 4.4 * SCALE] {
        let got = both.predict(&[v, FAR], 1.0).pred;
        let want = sparse_only.predict(&[v, 0.0], 1.0).pred;
        assert!(close(&got, &want), "{v}: {got:?} against {want:?}");
    }
    let mut leans = 0;
    for u in [-2.5 * SCALE, 0.0, 1.5 * SCALE] {
        let got = both.predict(&[FAR, u], 1.0).pred;
        let want = dense_only.predict(&[0.0, u], 1.0).pred;
        assert!(close(&got, &want), "{u}: {got:?} against {want:?}");
        // Not the majority shares, which a read with no factor would give.
        leans += u32::from((want[1] - want[3]).abs() > 0.01);
    }
    assert_eq!(leans, 3);
}

/// A mixed feature adds its classes' nonzero statistics and its index to the
/// state, under a naive Bayes leaf; a majority leaf keeps none.
#[test]
fn a_mixed_feature_is_charged_only_where_naive_bayes_reads_it() {
    let dense = Shown {
        sparse: false,
        dense: true,
    };
    let mixed_bytes = 24 * 3 + 4;
    assert_eq!(hurdle_feature_bytes(3), mixed_bytes);
    for (prediction, more) in [
        (LeafPrediction::NaiveBayes, mixed_bytes),
        (LeafPrediction::NaiveBayesAdaptive, mixed_bytes),
        (LeafPrediction::MajorityClass, 0),
    ] {
        let without = fed(cfg(prediction), &rows(60, dense));
        let with = fed(cfg(prediction), &rows(60, BOTH));
        assert_eq!(
            with.state_bytes(),
            without.state_bytes() + more,
            "{prediction:?}"
        );
    }
}

/// An `alternate_share` of 1 is refused as a share, not also as one too small
/// for an alternate's first leaf.
#[test]
fn a_share_of_1_is_refused_as_a_share_alone() {
    let c = HoeffdingTreeClassifierCfg {
        alternates: Some(AlternateCfg::with_share(1.0)),
        max_state_bytes: Some(1),
        ..cfg(LeafPrediction::NaiveBayes)
    };
    let why = c.validate().unwrap_err();
    assert!(why.contains("alternate_share must be"), "{why}");
    assert!(!why.contains("an alternate subtree's first leaf"), "{why}");
}

/// A saved tree keeps the legacy split rules' flag and a leaf's plain
/// Gaussian flag.
#[test]
fn a_saved_tree_keeps_its_two_flags() {
    let mut m = fed(
        cfg(LeafPrediction::NaiveBayes),
        &rows(
            60,
            Shown {
                sparse: false,
                dense: true,
            },
        ),
    );
    m.legacy_v210_split_rules = true;
    m.leaves[0].plain_nb = true;
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    let state: crate::State = rmp_serde::from_slice(&bytes).unwrap();
    let back = HoeffdingTreeClassifier::restore(&state).unwrap();
    assert!(back.is_legacy_v210_split_rules());
    assert!(back.leaves[0].plain_nb);
}

fn obs(n: f64, mean: f64, s: f64, min: f64, max: f64) -> GaussianObs {
    GaussianObs {
        n,
        mean,
        s,
        min,
        max,
    }
}

/// A leaf of `k` features and `nc` classes, each observer of 10 rows with a
/// spread, then `edit`ed.
fn leaf_of(
    k: usize,
    nc: usize,
    edit: impl Fn(&mut ClfLeaf),
) -> (HoeffdingTreeClassifierCfg, ClfLeaf) {
    let c = HoeffdingTreeClassifierCfg {
        n_features: k,
        n_classes: nc,
        ..Default::default()
    };
    let mut leaf = ClfLeaf::new(0, vec![10.0; nc], true);
    leaf.obs = Some(vec![obs(10.0, 1.0, 4.0, 0.0, 2.0); k * nc]);
    leaf.w2 = vec![10.0; nc];
    edit(&mut leaf);
    (c, leaf)
}

/// The mask of scored features is each feature on which every class with
/// weight has a positive variance, by either way of reading it.
#[test]
fn the_scored_mask_is_the_features_every_weighted_class_varies_on() {
    for nc in [3, 17] {
        let (c, leaf) = leaf_of(4, nc, |leaf| {
            let o = leaf.obs.as_mut().unwrap();
            // Feature 1: a weighted class that does not vary. Feature 2: one
            // that does not, but has no weight. Feature 3: none varies.
            o[nc + 1].s = 0.0;
            leaf.counts[2] = 0.0;
            o[2 * nc + 2].s = 0.0;
            for class in 0..nc {
                o[3 * nc + class].s = 0.0;
            }
        });
        let got = HoeffdingTreeClassifier::nb_scored(&c, &leaf);
        assert_eq!(got, Some(0b0101), "{nc} classes");
        // A weighted class of one row has no variance on any feature.
        let (c, one_row) = leaf_of(4, nc, |leaf| {
            for f in 0..4 {
                leaf.obs.as_mut().unwrap()[f * nc] = obs(1.0, 1.0, 4.0, 1.0, 1.0);
            }
            leaf.w2[0] = 1.0;
        });
        assert_eq!(HoeffdingTreeClassifier::nb_scored(&c, &one_row), Some(0));
    }
}

/// The mask is one word: up to 64 features, and only under the pre-prune.
#[test]
fn the_scored_mask_holds_64_features_and_no_more() {
    let (c, leaf) = leaf_of(64, 2, |_| {});
    assert_eq!(
        HoeffdingTreeClassifier::nb_scored(&c, &leaf),
        Some(u64::MAX)
    );
    let (c, leaf) = leaf_of(65, 2, |_| {});
    assert_eq!(HoeffdingTreeClassifier::nb_scored(&c, &leaf), None);
    let (mut c, leaf) = leaf_of(3, 2, |_| {});
    c.merit_preprune = false;
    assert_eq!(HoeffdingTreeClassifier::nb_scored(&c, &leaf), None);
}

/// Up to 16 classes the mask is read in one pass over the observers, which
/// divides only where the sums are at the ends of the doubles' range.
#[test]
fn the_scored_mask_divides_only_at_the_ends_of_the_range() {
    let read = |nc: usize, s: f64| {
        let (c, leaf) = leaf_of(3, nc, |leaf| {
            for o in leaf.obs.as_mut().unwrap() {
                o.s = s;
            }
        });
        NB_SCORED_DIRECT.set(0);
        NB_SCORED_DIVIDED.set(0);
        let mask = HoeffdingTreeClassifier::nb_scored(&c, &leaf);
        (mask, NB_SCORED_DIRECT.get(), NB_SCORED_DIVIDED.get())
    };
    assert_eq!(read(16, 4.0), (Some(0b111), 1, 0));
    assert_eq!(read(2, 1e-200), (Some(0b111), 1, 6));
    assert_eq!(read(2, 1e200), (Some(0b111), 1, 6));
    assert_eq!(read(17, 4.0), (Some(0b111), 0, 0));
}

/// A leaf with no labelled weight reads nulls, one a class and one for the
/// class picked.
#[test]
fn an_empty_leaf_reads_nulls() {
    let mut m = fed(cfg(LeafPrediction::NaiveBayesAdaptive), &rows(60, BOTH));
    m.leaves[0].counts = vec![0.0; 3];
    let pred = m.predict(&[1.0, 1.0], 1.0).pred;
    assert_eq!(pred.len(), 4);
    assert!(pred.iter().all(|v| v.is_nan()), "{pred:?}");
    let mut out = Step::default();
    let mut pair = [0.0; 6];
    assert!(!m.predict_pair_into(&[1.0, 1.0], 1.0, &mut out, &mut pair));
    assert_eq!(out.pred.len(), 4);
    assert!(out.pred.iter().all(|v| v.is_nan()), "{:?}", out.pred);
}

/// Classes 0 and 1 see the same values, so their probabilities tie; class 2
/// sees others.
fn tied() -> HoeffdingTreeClassifier {
    let mut m = HoeffdingTreeClassifier::new(cfg(LeafPrediction::NaiveBayesAdaptive)).unwrap();
    for (x, _) in rows(120, BOTH) {
        for c in [0.0, 1.0] {
            m.step(&x, &[Some(c)], 1.0, 1.0);
        }
        m.step(&[x[0] + 0.5, x[1] + 2.0], &[Some(2.0)], 1.0, 1.0);
    }
    m
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The pair an adaptive leaf mixes is its shares and naive Bayes'
/// probabilities, and the read beside them is `predict`'s to the bit at every
/// lean.
#[test]
fn the_read_pair_is_the_leafs_shares_and_naive_bayes() {
    let mut m = tied();
    let mut out = Step::default();
    let mut pair = [0.0; 6];
    let mut leaned = 0;
    for (cov, var, a) in [
        (-1.0, 4.0, 0.0),
        (1.0, 4.0, 0.25),
        (3.0, 4.0, 0.75),
        (9.0, 4.0, 1.0),
    ] {
        (m.leaves[0].mix_cov, m.leaves[0].mix_var) = (cov, var);
        for i in 0..30 {
            let x = [0.2 * i as f64, -4.0 + 0.3 * i as f64];
            assert!(m.predict_pair_into(&x, 1.0, &mut out, &mut pair));
            let want = m.predict(&x, 1.0);
            assert_eq!(bits(&out.pred), bits(&want.pred), "a = {a}, {x:?}");
            assert_eq!(out.n_eff, m.n_eff());
            let tot = m.leaves[0].total();
            let shares: Vec<f64> = m.leaves[0].counts.iter().map(|n| n / tot).collect();
            assert_eq!(&pair[..3], &shares[..]);
            for c in 0..3 {
                let mixed = shares[c] + a * (pair[3 + c] - shares[c]);
                assert!((out.pred[1 + c] - mixed).abs() < 1e-12, "a = {a}, {x:?}");
            }
            // A tie goes to the first class.
            assert_ne!(out.pred[0], 1.0, "{:?}", out.pred);
            leaned += u32::from(out.pred[0] == 2.0);
        }
    }
    assert!(leaned > 0, "class 2 is picked somewhere");
    // A leaf that no longer learns mixes its shares with themselves.
    m.leaves[0].active = false;
    assert!(m.predict_pair_into(&[1.0, 1.0], 1.0, &mut out, &mut pair));
    assert_eq!(pair[..3], pair[3..]);
}

/// The pair is read only from an adaptive leaf under the pre-prune, into two
/// values a class, and not where the read is withheld.
#[test]
fn the_read_pair_is_withheld_with_the_read() {
    let x = [1.0, 1.0];
    let data = rows(60, BOTH);
    let mut out = Step::default();
    for c in [
        cfg(LeafPrediction::NaiveBayes),
        HoeffdingTreeClassifierCfg {
            merit_preprune: false,
            ..cfg(LeafPrediction::NaiveBayesAdaptive)
        },
    ] {
        let m = fed(c, &data);
        let mut pair = [-7.0; 6];
        assert!(!m.predict_pair_into(&x, 1.0, &mut out, &mut pair));
        assert_eq!(pair, [-7.0; 6]);
        assert_eq!(bits(&out.pred), bits(&m.predict(&x, 1.0).pred));
    }
    let adaptive = |min_weight: f64| {
        let c = HoeffdingTreeClassifierCfg {
            min_weight,
            ..cfg(LeafPrediction::NaiveBayesAdaptive)
        };
        fed(c, &data)
    };
    let m = adaptive(0.0);
    assert!(!m.predict_pair_into(&x, 1.0, &mut out, &mut [0.0; 5]));
    assert!(m.predict_pair_into(&x, 1.0, &mut out, &mut [0.0; 6]));
    // At its floor the read is given, below it withheld.
    let mut pair = [0.0; 6];
    assert!(adaptive(60.0).predict_pair_into(&x, 1.0, &mut out, &mut pair));
    assert!(!adaptive(61.0).predict_pair_into(&x, 1.0, &mut out, &mut pair));
    assert_eq!(out.pred.len(), 4);
    assert!(out.pred.iter().all(|v| v.is_nan()), "{:?}", out.pred);
}

/// A cut through a class's smallest value takes the Gaussian's share of the
/// class below it, and a cut that leaves under `min_branch_fraction` of the
/// weight on either side is no candidate.
#[test]
fn a_candidate_cut_shares_a_class_it_touches_and_keeps_both_branches() {
    let tree = |min_branch_fraction: f64| {
        let c = HoeffdingTreeClassifierCfg {
            n_splits: 1,
            min_branch_fraction,
            merit_preprune: false,
            n_classes: 2,
            ..cfg(LeafPrediction::NaiveBayes)
        };
        HoeffdingTreeClassifier::new(c).unwrap()
    };
    let cut = |low: f64, high: f64| {
        let (_, leaf) = leaf_of(1, 2, |leaf| {
            leaf.counts = vec![low, high];
            // One cut at the middle of [0, 10]: the high class's smallest.
            leaf.obs = Some(vec![
                obs(low, 2.0, low, 0.0, 4.0),
                obs(high, 6.0, 4.0 * high, 5.0, 10.0),
            ]);
            leaf.w2 = vec![low, high];
        });
        tree(0.01).best_candidate_of(&leaf, 0, &[low, high])
    };
    let got = cut(100.0, 100.0).unwrap();
    assert_eq!(got.threshold, 5.0);
    // The high class's Gaussian, mean 6 and variance 4 n / (n - 1), at 5.
    let below = 100.0 * gaussian_cdf(5.0, 6.0, (400.0f64 / 99.0).sqrt());
    assert!((got.left[1] - below).abs() < 1e-9, "{}", got.left[1]);
    assert_eq!(got.left[0], 100.0);
    // Some 0.3 of one row in 1000 lands left of the cut, or right of it.
    assert!(cut(1.0, 1000.0).is_some());
    assert!(
        cut(1000.0, 2.0).is_none(),
        "nothing to speak of on the right"
    );
    let (_, lopsided) = leaf_of(1, 2, |leaf| {
        leaf.counts = vec![5.0, 1000.0];
        leaf.obs = Some(vec![
            obs(5.0, 1.0, 5.0, 0.0, 2.0),
            obs(1000.0, 9.0, 1000.0, 8.0, 10.0),
        ]);
        leaf.w2 = vec![5.0, 1000.0];
    });
    assert!(
        tree(0.01)
            .best_candidate_of(&lopsided, 0, &[5.0, 1000.0])
            .is_none(),
        "nothing to speak of on the left"
    );
}

fn gaussian_cdf(x: f64, mean: f64, sd: f64) -> f64 {
    0.5 * libm::erfc((mean - x) / (sd * std::f64::consts::SQRT_2))
}

/// A leaf's lean sums and hurdle statistics are checked on restore, each
/// against what its settings keep.
#[test]
fn a_leaf_its_settings_could_not_write_is_refused() {
    type Edit = fn(&mut ClfLeaf);
    let refused = |c: &HoeffdingTreeClassifierCfg, shown: Shown, edit: Edit| {
        let mut m = fed(c.clone(), &rows(60, shown));
        HoeffdingTreeClassifier::restore(&m.state()).expect("as written");
        edit(&mut m.leaves[0]);
        HoeffdingTreeClassifier::restore(&m.state()).is_err()
    };
    let three = HoeffdingTreeClassifierCfg {
        n_features: 3,
        ..cfg(LeafPrediction::NaiveBayes)
    };
    let preprune = cfg(LeafPrediction::NaiveBayes);
    let river = HoeffdingTreeClassifierCfg {
        merit_preprune: false,
        ..cfg(LeafPrediction::NaiveBayesAdaptive)
    };
    let majority = cfg(LeafPrediction::MajorityClass);
    let dense = Shown {
        sparse: false,
        dense: true,
    };
    let under_preprune: [Edit; 7] = [
        |l| l.mc_correct = 1.0,
        |l| l.nb_correct = 1.0,
        |l| l.mix_cov = f64::INFINITY,
        |l| l.mix_var = -1.0,
        |l| l.mix_var = f64::INFINITY,
        |l| l.nz.truncate(2),
        |l| l.plain_nb = true,
    ];
    for (i, edit) in under_preprune.into_iter().enumerate() {
        assert!(refused(&preprune, BOTH, edit), "edit {i}");
    }
    assert!(refused(&river, dense, |l| l.mix_cov = 1.0));
    assert!(refused(&river, dense, |l| l.mix_var = 1.0));
    // A plain Gaussian flag is a leaf with observers under the hurdle.
    assert!(refused(&preprune, dense, |l| {
        l.plain_nb = true;
        l.obs = None;
        l.w2 = Vec::new();
    }));
    assert!(refused(&majority, dense, |l| l.plain_nb = true));
    // So are mixed features, ascending and in range.
    assert!(refused(&majority, BOTH, |l| {
        l.mixed = vec![0];
        l.nz = vec![NzObs::default(); 3];
    }));
    assert!(refused(&three, BOTH, |l| {
        l.mixed = vec![1, 0];
        l.nz = vec![NzObs::default(); 6];
    }));
    assert!(refused(&preprune, BOTH, |l| l.mixed = vec![2]));
}

/// A state written before the split schedule moved to the observers' weight
/// loads with the last attempt on that scale.
#[test]
fn a_schema_72_leafs_last_attempt_is_read_on_the_observed_weight() {
    let dense = Shown {
        sparse: false,
        dense: true,
    };
    let mut m = fed(cfg(LeafPrediction::NaiveBayes), &rows(60, dense));
    m.leaves[0].last_split_attempt = 30.0;
    let mut s = m.state();
    s.schema_version = 72;
    let back = HoeffdingTreeClassifier::restore(&s).unwrap();
    assert_eq!(back.leaves[0].last_split_attempt, 30.0);
    // Unit weights: `W2 = W`, so the squared weights stand at the same count.
    assert_eq!(back.leaves[0].last_split_attempt_w2, 30.0);
}

/// Where a class's mean row weight is no usable number, its slab rate is its
/// share of nonzero rows; a class with no rows mixes the leaf's rate with a
/// half.
#[test]
fn the_two_part_rate_without_a_row_weight_is_the_share_of_nonzeros() {
    // The leaf's rate: (2 + 1) / (10 + 2) = 1/4.
    let pool = TwoPartPool::new(10.0, 2.0, 1.0, 1.0);
    let near = |(p, q): (f64, f64), want: f64| {
        assert!((p - want).abs() < 1e-15, "{p} against {want}");
        assert!((q - (1.0 - want)).abs() < 1e-15, "{q} against {want}");
    };
    for d in [0.0, f64::INFINITY] {
        near(pool.predictive(4.0, 3.0, d), 0.75);
    }
    // No rows: the two hypotheses at even odds.
    for d in [0.0, 1.0] {
        near(pool.predictive(0.0, 0.0, d), 0.5 * 0.25 + 0.5 * 0.5);
    }
    // `n + 2 d` past the doubles: the slab is 1/2, and the one row counted
    // (`n / d`) a zero, 1.5 times as likely at the leaf's rate as at the slab.
    near(pool.predictive(1e308, 0.0, 1e308), 0.6 * 0.25 + 0.4 * 0.5);
}

/// A sum of squares past the doubles saturates rather than stays behind, and
/// restore takes only nonzero statistics that could have been summed.
#[test]
fn nonzero_statistics_saturate_and_are_checked() {
    let mut z = NzObs::default();
    z.update(1e200, 1.0);
    z.update(-1e200, 1.0);
    assert_eq!((z.n, z.s), (2.0, f64::MAX));
    let good = NzObs {
        n: 2.0,
        mean: -1.0,
        s: 0.0,
    };
    assert!(good.is_valid());
    for bad in [
        NzObs { n: -1.0, ..good },
        NzObs {
            n: f64::INFINITY,
            ..good
        },
        NzObs {
            mean: f64::NAN,
            ..good
        },
        NzObs { s: -1.0, ..good },
        NzObs {
            s: f64::INFINITY,
            ..good
        },
    ] {
        assert!(!bad.is_valid(), "{bad:?}");
    }
}

/// A leaf of classes 1 and 2 (class 0 has no row) over three features: a
/// mixed one and a plain one at a scale of `1e-100`, a plain one at 1.
fn two_of_three_classes() -> HoeffdingTreeClassifier {
    const TINY: f64 = 1e-100;
    let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 3,
        ..cfg(LeafPrediction::NaiveBayes)
    })
    .unwrap();
    let mut g = crate::SplitMix64::new(5);
    for i in 0..200 {
        let c = 1 + i % 2;
        let level = if c == 1 { 1.0 } else { 3.0 };
        let shown = if i % 4 < 2 {
            0.0
        } else {
            (level + 0.01 * g.uniform()) * TINY
        };
        let x = [
            shown,
            level + 4.0 * g.uniform(),
            (level + 4.0 * g.uniform()) * TINY,
        ];
        m.step(&x, &[Some(c as f64)], 1.0, 1.0);
    }
    assert_eq!(m.leaves[0].mixed, vec![0]);
    assert_eq!(m.leaves[0].counts[0], 0.0);
    m
}

/// The probabilities of classes 1 and 2 from their log scores, class 0's 0.
fn over_two(score: impl Fn(usize) -> f64) -> [f64; 3] {
    let (a, b) = (score(1), score(2));
    let top = a.max(b);
    let (a, b) = ((a - top).exp(), (b - top).exp());
    [0.0, a / (a + b), b / (a + b)]
}

/// A mixed feature whose factor overflows for every class with weight is
/// left out, whatever a class without weight would make of it; a plain
/// feature that overflows beside a mixed one is left out too, and the others
/// stay.
#[test]
fn a_mixed_leaf_leaves_out_what_overflows_for_the_classes_with_weight() {
    let m = two_of_three_classes();
    let leaf = &m.leaves[0];
    let obs = leaf.obs.as_deref().unwrap();
    let tot = leaf.total();
    let prior = |c: usize| (leaf.counts[c] / tot).ln();
    let plain = |f: usize, c: usize, v: f64| obs[f * 3 + c].log_pdf_w2(v, leaf.w2[c]);
    let mixed =
        |c: usize, v: f64| HoeffdingTreeClassifier::hurdle_term(&m.cfg, leaf, obs, 3, 0, 0, c, v);

    // Past what either class with weight can hold, within class 0's prior.
    let far = 7e53;
    assert_eq!(mixed(1, far), f64::NEG_INFINITY);
    assert_eq!(mixed(2, far), f64::NEG_INFINITY);
    assert!(mixed(0, far).is_finite());
    let x = [far, 3.5, 3e-100];
    let want = over_two(|c| prior(c) + plain(1, c, x[1]) + plain(2, c, x[2]));
    let got = m.predict(&x, 1.0).pred;
    assert!(close(&got[1..], &want), "{got:?} against {want:?}");

    // The last feature overflows; the mixed and the middle one stay.
    let x = [3e-100, 3.5, 1e60];
    let want = over_two(|c| prior(c) + mixed(c, x[0]) + plain(1, c, x[1]));
    let got = m.predict(&x, 1.0).pred;
    assert!(close(&got[1..], &want), "{got:?} against {want:?}");
    assert!(want[1] > 0.0 && want[2] > 0.0, "{want:?}");
}

/// The mixed pair's class is the largest of its three probabilities, where
/// they rise from the first class to the last.
#[test]
fn the_read_pairs_class_is_the_largest_of_three() {
    let mut m = fed(cfg(LeafPrediction::NaiveBayesAdaptive), &rows(300, BOTH));
    (m.leaves[0].mix_cov, m.leaves[0].mix_var) = (1.0, 2.0);
    let mut out = Step::default();
    let mut pair = [0.0; 6];
    let mut rising = 0;
    for i in 0..40 {
        let x = [2.5 + 0.05 * i as f64, -4.0 + 0.1 * i as f64];
        assert!(m.predict_pair_into(&x, 1.0, &mut out, &mut pair));
        let p = &out.pred[1..];
        if p[0] < p[1] && p[1] < p[2] {
            assert_eq!(out.pred[0], 2.0, "{:?}", out.pred);
            rising += 1;
        }
    }
    assert!(rising > 0, "no query had them rising");
}

/// A damaged state of an earlier schema whose observers are fewer than the
/// classes is refused, not sliced.
#[test]
fn a_schema_72_leaf_with_too_few_observers_is_refused() {
    let dense = Shown {
        sparse: false,
        dense: true,
    };
    let mut m = fed(cfg(LeafPrediction::NaiveBayes), &rows(60, dense));
    assert!(m.cfg.merit_preprune);
    let few = m.leaves[0].obs.as_deref().unwrap()[..2].to_vec();
    m.leaves[0].obs = Some(few);
    let mut s = m.state();
    s.schema_version = 72;
    let why = HoeffdingTreeClassifier::restore(&s).unwrap_err();
    assert!(!matches!(why, StateError::SchemaVersion { .. }), "{why:?}");
}
