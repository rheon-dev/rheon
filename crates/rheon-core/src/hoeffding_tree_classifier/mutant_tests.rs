//! The classifier tree's packed sizes, what `validate` says once, and what a
//! leaf leaves out of its state.

use super::*;
use crate::tree_drift::{ALT_BYTES, AlternateCfg, COUNTER_BYTES, WATCH_BYTES};

fn cfg(k: usize, c: usize) -> HoeffdingTreeClassifierCfg {
    HoeffdingTreeClassifierCfg {
        n_features: k,
        n_classes: c,
        ..Default::default()
    }
}

/// The packed layout: a header of 40 bytes and 8 a class; a branch of a
/// `u32`, an `f64` and two `i32`; a leaf of four `f64`, a `u16` and a byte,
/// with 8 bytes a class.
fn struct_bytes(c: u64, leaves: u64, branches: u64) -> u64 {
    40 + 8 * c + (4 + 8 + 4 + 4) * branches + leaves * (4 * 8 + 2 + 1 + 8 * c)
}

/// An active leaf's observers: five `f64` a feature and class, and each
/// class's squared-weight sum.
fn observers(k: u64, c: u64) -> u64 {
    5 * 8 * k * c + 8 * c
}

#[test]
fn a_trees_packed_bytes_are_its_layouts() {
    for (c, leaves, branches) in [(2, 1, 0), (3, 4, 3), (7, 9, 8)] {
        assert_eq!(
            clf_struct_bytes(c, leaves, branches),
            struct_bytes(c as u64, leaves as u64, branches as u64)
        );
    }
    // A mixed feature: each class's three `f64`, and its index.
    assert_eq!(hurdle_feature_bytes(3), 3 * 3 * 8 + 4);
    // An alternate's first leaf: the leaf, its observers, the alternate's own
    // fields and its watch.
    let (k, c) = (4, 3);
    assert_eq!(
        cfg(k, c).alt_leaf_bytes(),
        (4 * 8 + 2 + 1 + 8 * 3) + observers(4, 3) + ALT_BYTES + WATCH_BYTES
    );
    // The smallest tree: one active leaf, and under `alternates` its watch
    // and the drift counters.
    let plain = struct_bytes(3, 1, 0) + observers(4, 3);
    assert_eq!(cfg(k, c).min_state_bytes(), plain);
    let watched = HoeffdingTreeClassifierCfg {
        alternates: Some(AlternateCfg::with_share(0.5)),
        ..cfg(k, c)
    };
    assert_eq!(
        watched.min_state_bytes(),
        plain + COUNTER_BYTES + WATCH_BYTES
    );
}

fn said(cfg: &HoeffdingTreeClassifierCfg) -> String {
    cfg.validate().err().unwrap_or_default()
}

#[test]
fn max_depth_is_accepted_up_to_its_limit() {
    let at = |d| HoeffdingTreeClassifierCfg {
        max_depth: Some(d),
        ..cfg(2, 2)
    };
    assert_eq!(said(&at(DEFAULT_MAX_DEPTH - 1)), "");
    assert_eq!(said(&at(DEFAULT_MAX_DEPTH)), "");
    assert!(said(&at(DEFAULT_MAX_DEPTH + 1)).contains("max_depth may be at most"));
}

/// A size past the cap is said of a model that has a size and a cap: with no
/// feature, under two classes or with a cap of 0 the refusal of that setting
/// is the one said.
#[test]
fn a_tree_of_no_size_or_no_cap_is_not_told_its_bytes() {
    for alternates in [None, Some(AlternateCfg::with_share(0.5))] {
        for (k, c, cap) in [(0, 2, 1), (2, 1, 1), (2, 2, 0)] {
            let text = said(&HoeffdingTreeClassifierCfg {
                max_state_bytes: Some(cap),
                alternates,
                ..cfg(k, c)
            });
            assert!(!text.is_empty(), "{k} {c} {cap}");
            assert!(!text.contains("one active leaf"), "{text}");
            assert!(!text.contains("alternate subtree's first leaf"), "{text}");
        }
    }
}

/// The alternates' first leaf fits a budget of its own bytes, and no smaller
/// one; a share that is no share is refused as such and no more.
#[test]
fn an_alternates_first_leaf_is_held_to_its_budget() {
    let at = |share, cap| HoeffdingTreeClassifierCfg {
        max_state_bytes: Some(cap),
        alternates: Some(AlternateCfg::with_share(share)),
        ..cfg(4, 3)
    };
    let need = cfg(4, 3).alt_leaf_bytes();
    assert_eq!(said(&at(0.5, 2 * need)), "");
    assert!(said(&at(0.5, 2 * need - 2)).contains("alternate subtree's first leaf"));
    for share in [0.0, 1.0] {
        let text = said(&at(share, need - 1));
        assert!(text.contains("alternate_share must be"), "{text}");
        assert!(!text.contains("alternate subtree's first leaf"), "{text}");
    }
}

/// The hurdle is naive Bayes' under the pre-prune: it needs both.
#[test]
fn the_hurdle_needs_the_pre_prune_and_a_naive_bayes_leaf() {
    for merit_preprune in [false, true] {
        for leaf_prediction in [
            LeafPrediction::MajorityClass,
            LeafPrediction::NaiveBayes,
            LeafPrediction::NaiveBayesAdaptive,
        ] {
            let c = HoeffdingTreeClassifierCfg {
                merit_preprune,
                leaf_prediction,
                ..cfg(2, 2)
            };
            assert_eq!(
                c.hurdle(),
                merit_preprune && leaf_prediction != LeafPrediction::MajorityClass
            );
        }
    }
}

/// A leaf writes a sum it never made and a flag it never set as nothing at
/// all, so its state is the form of the schema before them.
#[test]
fn a_fresh_leaf_leaves_its_unused_fields_out_of_its_state() {
    let mut leaf = ClfLeaf::new(0, vec![0.0, 0.0], true);
    let has = |leaf: &ClfLeaf, name: &str| {
        let bytes = rmp_serde::to_vec_named(leaf).unwrap();
        bytes.windows(name.len()).any(|w| w == name.as_bytes())
    };
    for name in [
        "mc_correct",
        "nb_correct",
        "mix_cov",
        "mix_var",
        "plain_nb",
        "last_split_attempt_w2",
    ] {
        assert!(!has(&leaf, name), "{name}");
    }
    leaf.mc_correct = 1.0;
    leaf.plain_nb = true;
    assert!(has(&leaf, "mc_correct") && has(&leaf, "plain_nb"));
    // A zero with its sign is a value of its own, and is written.
    leaf.mix_cov = -0.0;
    assert!(has(&leaf, "mix_cov"));
}

/// The promise of a leaf is the weight its majority class gets wrong.
#[test]
fn a_leafs_promise_is_the_weight_its_majority_gets_wrong() {
    let leaf = ClfLeaf::new(0, vec![3.0, 5.0, 2.5], false);
    assert_eq!(leaf.promise(), 5.5);
}

/// Where `k w` is not finite the rows stand as one: `(w, w²)`. Where only
/// `k w²` is not, the sum is capped.
#[test]
fn repeated_rows_add_their_weights_or_stand_as_one() {
    assert_eq!(repeated_weights(3.0, 4), (12.0, 36.0));
    assert_eq!(repeated_weights(8e307, 4), (8e307, f64::INFINITY));
    assert_eq!(repeated_weights(1e200, 2), (2e200, f64::MAX));
}

/// The rows of one class at a leaf: the feature's value and the row's weight.
type Rows = [&'static [(f64, f64)]; 3];

/// A leaf of two features whose second mixes zeros and nonzeros, its
/// observers fed `rows`, and the first fed something else.
fn mixed_leaf(rows: Rows) -> (ClfLeaf, Vec<GaussianObs>) {
    let (k, nc) = (2, 3);
    let mut leaf = ClfLeaf::new(1, vec![1.0; nc], true);
    let mut obs = vec![GaussianObs::default(); k * nc];
    leaf.w2 = vec![0.0; nc];
    leaf.mixed = vec![1];
    leaf.nz = vec![NzObs::default(); nc];
    for (c, class) in rows.iter().enumerate() {
        for (i, &(x, w)) in class.iter().enumerate() {
            obs[c].update(7.0 + i as f64, w);
            obs[nc + c].update(x, w);
            leaf.w2[c] += w * w;
            if x != 0.0 {
                leaf.nz[c].update(x, w);
            }
        }
    }
    (leaf, obs)
}

/// The hurdle factor of class `c` at `x`, from its definition and the rows.
fn hurdle_by_definition(rows: Rows, c: usize, x: f64, odds: Option<f64>) -> f64 {
    let sum = |it: &mut dyn Iterator<Item = f64>| it.fold(0.0, |a, b| a + b);
    let all = || rows.iter().flat_map(|class| class.iter());
    let nonzero = || all().filter(|r| r.0 != 0.0);
    let class_nz = || rows[c].iter().filter(|r| r.0 != 0.0);
    let n = sum(&mut rows[c].iter().map(|r| r.1));
    let w = sum(&mut all().map(|r| r.1));
    let d_leaf = sum(&mut all().map(|r| r.1 * r.1)) / w;
    let d = if n > 0.0 {
        sum(&mut rows[c].iter().map(|r| r.1 * r.1)) / n
    } else {
        d_leaf
    };
    let n_nz = sum(&mut class_nz().map(|r| r.1));
    let pooled_n = sum(&mut nonzero().map(|r| r.1));
    let pooled_mean = sum(&mut nonzero().map(|r| r.0 * r.1)) / pooled_n;
    let pooled_s = sum(&mut nonzero().map(|r| r.1 * (r.0 - pooled_mean).powi(2)));
    let (p_nz, p_zero) = match odds {
        None => {
            let den = n + 2.0 * d;
            ((n_nz + d) / den, (n - n_nz + d) / den)
        }
        Some(odds) => TwoPartPool::new(w, pooled_n, d_leaf, odds).predictive(n, n_nz, d),
    };
    if x == 0.0 {
        return libm::log(p_zero);
    }
    let vbar = if pooled_n - d_leaf > 0.0 && pooled_s > 0.0 {
        pooled_s / (pooled_n - d_leaf)
    } else {
        return libm::log(p_nz);
    };
    let (mean, s) = if n_nz > 0.0 {
        let mean = sum(&mut class_nz().map(|r| r.0 * r.1)) / n_nz;
        (
            mean,
            sum(&mut class_nz().map(|r| r.1 * (r.0 - mean).powi(2))),
        )
    } else {
        (pooled_mean, 0.0)
    };
    let var = (s + 5.0 * d * vbar) / (n_nz - d + 5.0 * d);
    let q = (x - mean) / var * (x - mean);
    let log_var = libm::log(2.0 * std::f64::consts::PI) + libm::log(var);
    libm::log(p_nz) - 0.5 * (log_var + q)
}

/// The hurdle's factor is its definition: with two classes' nonzero values
/// pooled, one class's, a single one (no variance to pool, the value's own
/// density is dropped) and a class that has seen no row or no nonzero.
#[test]
fn the_hurdles_factor_is_its_definition() {
    let streams: [Rows; 4] = [
        [
            &[(0.0, 1.0), (2.0, 2.0), (3.5, 0.5)],
            &[(0.0, 1.5), (-1.0, 1.0)],
            &[],
        ],
        [
            &[(0.0, 1.0), (2.0, 2.0), (3.5, 0.5), (8.0, 3.0)],
            &[(0.0, 1.5)],
            &[(0.0, 0.25), (0.0, 4.0)],
        ],
        [&[(0.0, 2.0)], &[(5.0, 1.0)], &[(0.0, 1.0)]],
        [&[(4.0, 1.0), (4.0, 1.0)], &[(4.0, 2.0), (0.0, 1.0)], &[]],
    ];
    for (i, rows) in streams.into_iter().enumerate() {
        let (leaf, obs) = mixed_leaf(rows);
        for (two_part, odds) in [(NbPrior::Laplace, None), (NbPrior::TwoPart, Some(2.5))] {
            let cfg = HoeffdingTreeClassifierCfg {
                nb_prior: two_part,
                nb_prior_odds: odds,
                ..cfg(2, 3)
            };
            for c in 0..3 {
                for x in [0.0, 1.7, -4.0] {
                    let got =
                        HoeffdingTreeClassifier::hurdle_term(&cfg, &leaf, &obs, 3, 0, 1, c, x);
                    let want = hurdle_by_definition(rows, c, x, odds);
                    assert!(
                        (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                        "stream {i}, odds {odds:?}, class {c}, x {x}: {got} {want}"
                    );
                }
                // A value whose density overflows is ruled out, where there
                // is a density.
                let got =
                    HoeffdingTreeClassifier::hurdle_term(&cfg, &leaf, &obs, 3, 0, 1, c, 1e200);
                assert_eq!(
                    got == f64::NEG_INFINITY,
                    i < 2,
                    "stream {i}, class {c}: {got}"
                );
                assert!(!got.is_nan());
            }
        }
    }
}

/// An ordinary value's factor is one logarithm. Where `var / p²` overflows,
/// a wide feature and a class that is nearly always zero, the two are taken
/// apart and the factor is still its definition.
#[test]
fn a_wide_features_factor_is_still_its_definition() {
    const ZEROS: [(f64, f64); 10] = [(0.0, 1.0); 10];
    let rows: Rows = [&[(3e153, 1.0), (-3e153, 1.0)], &ZEROS, &[(0.0, 1.0)]];
    let (leaf, obs) = mixed_leaf(rows);
    let cfg = cfg(2, 3);
    let taken = || fallbacks::TAKEN.with(std::cell::Cell::get);
    let term = |c, x| HoeffdingTreeClassifier::hurdle_term(&cfg, &leaf, &obs, 3, 0, 1, c, x);
    let before = taken();
    let got = term(1, 1.0);
    assert_eq!(taken(), before + 1);
    let want = hurdle_by_definition(rows, 1, 1.0, None);
    assert!(want.is_finite());
    assert!((got - want).abs() <= 1e-12 * want.abs(), "{got} {want}");

    let (leaf, obs) = mixed_leaf([&[(0.0, 1.0), (2.0, 2.0), (3.5, 0.5)], &[(-1.0, 1.0)], &[]]);
    let before = taken();
    for c in 0..3 {
        let got = HoeffdingTreeClassifier::hurdle_term(&cfg, &leaf, &obs, 3, 0, 1, c, 1.7);
        assert!(got.is_finite());
    }
    assert_eq!(taken(), before);
}

/// A class is an integer from 0 up to the number of classes; anything else is
/// no label.
#[test]
fn a_label_is_an_index_of_a_class() {
    let m = HoeffdingTreeClassifier::new(cfg(1, 3)).unwrap();
    for (y, want) in [
        (0.0, Some(0)),
        (-0.0, Some(0)),
        (1.0, Some(1)),
        (2.0, Some(2)),
        (3.0, None),
        (-1.0, None),
        (0.5, None),
        (f64::NAN, None),
        (f64::INFINITY, None),
    ] {
        assert_eq!(m.parse_label(&[Some(y)]), want, "{y}");
    }
    assert_eq!(m.parse_label(&[None]), None);
    assert_eq!(m.parse_label(&[]), None);
    let names = ["a".to_string(), "b".to_string()];
    assert_eq!(
        HoeffdingTreeClassifier::labels(&names),
        ["class", "p_a", "p_b"]
    );
}

fn feed(m: &mut HoeffdingTreeClassifier, x: f64, y: Option<f64>, weight: f64) {
    let mut step = Step::default();
    m.step_row_into(&[x], &[y], 1.0, weight, &mut step);
}

/// The tree counts the weight of every row, and of the labelled ones; its
/// bytes are its nodes' and the observers of the leaves that have some,
/// reserved for every active leaf.
#[test]
fn a_trees_weights_nodes_and_bytes_are_what_it_has_learned() {
    let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        grace_period: 30.0,
        ..cfg(1, 2)
    })
    .unwrap();
    assert_eq!((m.n_eff(), m.labeled_weight()), (0.0, 0.0));
    assert!(!m.is_legacy_v210_split_rules());
    feed(&mut m, 1.0, None, 3.0);
    feed(&mut m, 1.0, Some(7.0), 0.5);
    assert_eq!((m.n_eff(), m.labeled_weight()), (3.5, 0.0));
    assert_eq!(m.state_bytes(), struct_bytes(2, 1, 0));
    assert_eq!(m.reserved_bytes(), struct_bytes(2, 1, 0) + observers(1, 2));

    let mut rows = 0;
    while m.n_nodes() == 1 && rows < 2000 {
        let c = rows % 2;
        let x = if c == 0 { -1.0 } else { 1.0 } * (1.0 + 0.001 * f64::from(rows % 7));
        feed(&mut m, x, Some(f64::from(c)), 1.0);
        rows += 1;
    }
    assert_eq!((m.n_nodes(), m.n_leaves(), m.n_active_leaves()), (3, 2, 2));
    assert_eq!(m.n_eff(), 3.5 + f64::from(rows));
    assert_eq!(m.labeled_weight(), f64::from(rows));
    // Neither child has seen a row, so neither holds an observer.
    assert_eq!(m.state_bytes(), struct_bytes(2, 2, 1));
    assert_eq!(
        m.reserved_bytes(),
        struct_bytes(2, 2, 1) + 2 * observers(1, 2)
    );
    feed(&mut m, -2.0, Some(0.0), 1.0);
    assert_eq!(m.state_bytes(), struct_bytes(2, 2, 1) + observers(1, 2));
    // A zero beside a nonzero in one leaf, whichever side the zero goes: that
    // leaf keeps each class's nonzero statistics, three `f64`, and the
    // feature's index.
    feed(&mut m, 0.0, Some(0.0), 1.0);
    feed(&mut m, -2.0, Some(0.0), 1.0);
    feed(&mut m, 2.0, Some(1.0), 1.0);
    let mixed = 3 * 8 * 2 + 4;
    let want = struct_bytes(2, 2, 1) + 2 * observers(1, 2) + mixed;
    assert_eq!((m.state_bytes(), m.reserved_bytes()), (want, want));
}

/// The classes' nonzero statistics pool to those of their rows taken
/// together, whichever classes have none.
#[test]
fn the_pooled_statistics_are_those_of_the_rows_together() {
    let classes: [&[(f64, f64)]; 4] = [
        &[(2.0, 1.0), (5.0, 3.0)],
        &[],
        &[(-4.0, 0.5)],
        &[(11.0, 2.0), (13.0, 1.0), (7.0, 0.25)],
    ];
    for order in [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 1, 0], [1, 1, 1, 3]] {
        let nz: Vec<NzObs> = order
            .iter()
            .map(|&c| {
                let mut o = NzObs::default();
                for &(x, w) in classes[c] {
                    o.update(x, w);
                }
                o
            })
            .collect();
        let rows = || order.iter().flat_map(|&c| classes[c].iter());
        let n: f64 = rows().map(|r| r.1).sum();
        let mean = rows().map(|r| r.0 * r.1).sum::<f64>() / n;
        let s: f64 = rows().map(|r| r.1 * (r.0 - mean) * (r.0 - mean)).sum();
        let got = pooled(&nz);
        for (got, want) in [(got.0, n), (got.1, mean), (got.2, s)] {
            assert!(
                (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                "{order:?}: {got} {want}"
            );
        }
    }
    assert_eq!(pooled(&[NzObs::default(); 3]), (0.0, 0.0, 0.0));
    assert_eq!(sum_slice(&[1.5, -4.0, 8.0]), 5.5);
    assert_eq!(sum_slice(&[]), 0.0);
}
