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
    let (w, w2) = repeated_weights(8e307, 4);
    assert_eq!(w, 8e307);
    assert!(w2 >= f64::MAX, "{w2}");
    assert_eq!(repeated_weights(1e200, 2), (2e200, f64::MAX));
}

/// The rows of one class at a leaf: the feature's value and the row's weight.
type Rows = [&'static [(f64, f64)]; 3];

/// A leaf of two features whose second mixes zeros and nonzeros, its
/// observers fed `rows`, and the first fed something else.
fn mixed_leaf(rows: Rows) -> (ClfLeaf, Vec<GaussianObs>) {
    mixed_leaf_at(rows, 2, 1)
}

/// A leaf of `k` features whose feature `f` mixes, its observers fed `rows`,
/// and the others fed something else.
fn mixed_leaf_at(rows: Rows, k: usize, f: usize) -> (ClfLeaf, Vec<GaussianObs>) {
    let nc = 3;
    let mut leaf = ClfLeaf::new(1, vec![1.0; nc], true);
    let mut obs = vec![GaussianObs::default(); k * nc];
    leaf.w2 = vec![0.0; nc];
    leaf.mixed = vec![f as u32];
    leaf.nz = vec![NzObs::default(); nc];
    for (c, class) in rows.iter().enumerate() {
        for (i, &(x, w)) in class.iter().enumerate() {
            for other in (0..k).filter(|&o| o != f) {
                obs[other * nc + c].update(7.0 + i as f64, w);
            }
            obs[f * nc + c].update(x, w);
            leaf.w2[c] += w * w;
            if x != 0.0 {
                leaf.nz[c].update(x, w);
            }
        }
    }
    (leaf, obs)
}

/// The hurdle factor of class `c` at `x`, from its definition and the rows.
///
/// The `TwoPartPool` it calls is the code's, held by tests of its own:
/// only the wiring is held here.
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

/// The factor of a mixed feature past the number of classes reads that
/// feature's own observer of the class: the classes' weights differ, so
/// another class's would give another factor.
#[test]
fn the_hurdles_factor_reads_its_own_features_observer() {
    let rows: Rows = [
        &[(0.0, 1.0), (2.0, 2.0), (3.5, 0.5), (8.0, 3.0)],
        &[(0.0, 1.5), (-1.0, 0.25)],
        &[(1.0, 0.125)],
    ];
    let (leaf, obs) = mixed_leaf_at(rows, 4, 3);
    let cfg = cfg(4, 3);
    for c in 0..3 {
        for x in [0.0, 1.7] {
            let got = HoeffdingTreeClassifier::hurdle_term(&cfg, &leaf, &obs, 3, 0, 3, c, x);
            let want = hurdle_by_definition(rows, c, x, None);
            assert!(
                (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                "class {c}, x {x}: {got} {want}"
            );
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
    let taken = || switches::TAKEN.with(std::cell::Cell::get);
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

fn uniform(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*s >> 11) as f64 / (1u64 << 53) as f64
}

fn pick(s: &mut u64, n: usize) -> usize {
    (uniform(s) * n as f64) as usize % n
}

/// A leaf as rows would leave it, with those rows: per class, each a row of
/// feature values and a weight. `counts` also holds what a split handed down,
/// so a class can have weight and no row.
struct Built {
    leaf: ClfLeaf,
    rows: Vec<Vec<(Vec<f64>, f64)>>,
}

fn build(s: &mut u64, k: usize, nc: usize) -> Built {
    // Narrow in every class, wide in every class, or each its own.
    let every = pick(s, 3);
    let rows: Vec<Vec<(Vec<f64>, f64)>> = (0..nc)
        .map(|_| {
            // How far apart this class's values of the narrow feature lie.
            let narrow = [1e-70, 1.0][if every < 2 { every } else { pick(s, 2) }];
            let n = [0, 1, 2, 4, 6][pick(s, 5)];
            (0..n)
                .map(|_| {
                    let x = (0..k)
                        .map(|f| match f % 4 {
                            // Zeros among the values.
                            0 if uniform(s) < 0.4 => 0.0,
                            // A constant feature.
                            2 => 1.5,
                            // Narrow in one class, wide in another: a far
                            // value overflows its density in the first alone.
                            3 => narrow * uniform(s),
                            _ => 4.0 * uniform(s) - 2.0,
                        })
                        .collect();
                    (x, 0.25 + 2.0 * uniform(s))
                })
                .collect()
        })
        .collect();
    let counts = rows
        .iter()
        .map(|r| {
            let seen: f64 = r.iter().map(|r| r.1).sum();
            let handed = [0.0, 0.0, 3.0 * uniform(s)][pick(s, 3)];
            seen + handed
        })
        .collect();
    let mut leaf = ClfLeaf::new(1, counts, true);
    let mut obs = vec![GaussianObs::default(); k * nc];
    leaf.w2 = vec![0.0; nc];
    for (c, class) in rows.iter().enumerate() {
        for (x, w) in class {
            for f in 0..k {
                obs[f * nc + c].update(x[f], *w);
            }
            leaf.w2[c] += w * w;
        }
    }
    leaf.obs = Some(obs);
    Built { leaf, rows }
}

/// Mark the features whose rows hold both zeros and nonzeros, as the hurdle
/// leaf does.
fn mark_mixed(b: &mut Built, k: usize, nc: usize) {
    for f in 0..k {
        let all = || b.rows.iter().flatten().map(|r| r.0[f]);
        if all().any(|v| v == 0.0) && all().any(|v| v != 0.0) {
            b.leaf.mixed.push(f as u32);
            for c in 0..nc {
                let mut o = NzObs::default();
                for (x, w) in &b.rows[c] {
                    if x[f] != 0.0 {
                        o.update(x[f], *w);
                    }
                }
                b.leaf.nz.push(o);
            }
        }
    }
}

/// `ln N(x; mean, var)`, `-inf` where the variance is none or the square
/// overflows.
fn log_density_of(x: f64, mean: f64, var: f64) -> f64 {
    let q = (x - mean) * (x - mean) / var;
    if var > 0.0 && q.is_finite() {
        -0.5 * (libm::log(2.0 * std::f64::consts::PI) + libm::log(var) + q)
    } else {
        f64::NEG_INFINITY
    }
}

/// The observer's variance: reliability weights under the pre-prune,
/// river's `s / (n - 1)` without it.
fn variance(o: &GaussianObs, w2: f64, preprune: bool) -> f64 {
    let d = if preprune {
        if o.n > 0.0 { o.n - w2 / o.n } else { 0.0 }
    } else if o.n > 1.0 {
        o.n - 1.0
    } else {
        0.0
    };
    if d > 0.0 { o.s / d } else { 0.0 }
}

/// Each class's naive Bayes log score at `x` and the softmax of them: `None`
/// where no class has a finite score.
///
/// The `hurdle_term` it calls is the code's, held by tests of its own:
/// only the wiring is held here.
fn naive_bayes_by_definition(
    cfg: &HoeffdingTreeClassifierCfg,
    leaf: &ClfLeaf,
    x: &[f64],
) -> Option<(usize, Vec<f64>)> {
    let (k, nc) = (cfg.n_features, cfg.n_classes);
    let tot: f64 = leaf.counts.iter().sum();
    let seen = |c: usize| leaf.counts[c] > 0.0;
    let obs = leaf.obs.as_deref();
    // One factor: feature `f` for class `c`.
    let factor = |f: usize, c: usize| -> f64 {
        let obs = obs.expect("observers");
        if let Some(j) = leaf.mixed.iter().position(|&m| m as usize == f) {
            return HoeffdingTreeClassifier::hurdle_term(cfg, leaf, obs, nc, j, f, c, x[f]);
        }
        let o = &obs[f * nc + c];
        log_density_of(x[f], o.mean, variance(o, leaf.w2[c], cfg.merit_preprune))
    };
    let scored = |f: usize| {
        leaf.mixed.contains(&(f as u32))
            || (0..nc).all(|c| {
                !seen(c) || variance(&obs.expect("observers")[f * nc + c], leaf.w2[c], true) > 0.0
            })
    };
    let scores = |finite_only: bool| -> Vec<f64> {
        (0..nc)
            .map(|c| {
                if !seen(c) {
                    return f64::NEG_INFINITY;
                }
                let mut v = libm::log(leaf.counts[c] / tot);
                if obs.is_none() {
                    return v;
                }
                let mut sum = 0.0;
                for f in 0..k {
                    if !cfg.merit_preprune {
                        // river's rule: a density that is not finite is left
                        // out of this class's sum alone.
                        let lp = factor(f, c);
                        if lp.is_finite() {
                            sum += lp;
                        }
                    } else if scored(f)
                        && (!finite_only || (0..nc).any(|d| seen(d) && factor(f, d).is_finite()))
                    {
                        sum += factor(f, c);
                    }
                }
                v += sum;
                v
            })
            .collect()
    };
    let softmax = |v: Vec<f64>| -> Option<(usize, Vec<f64>)> {
        let mut best = 0;
        let mut top = f64::NEG_INFINITY;
        for (c, &s) in v.iter().enumerate() {
            if s > top {
                top = s;
                best = c;
            }
        }
        if !top.is_finite() {
            return None;
        }
        let e: Vec<f64> = v
            .iter()
            .map(|&s| {
                if s.is_finite() {
                    libm::exp(s - top)
                } else {
                    0.0
                }
            })
            .collect();
        let norm: f64 = e.iter().sum();
        Some((best, e.iter().map(|p| p / norm).collect()))
    };
    softmax(scores(false)).or_else(|| {
        if cfg.merit_preprune {
            softmax(scores(true))
        } else {
            None
        }
    })
}

fn argmax(v: &[f64]) -> usize {
    (0..v.len()).fold(0, |best, c| if v[c] > v[best] { c } else { best })
}

/// The weight naive Bayes has in the leaf's read.
fn lean_by_definition(cfg: &HoeffdingTreeClassifierCfg, leaf: &ClfLeaf) -> f64 {
    let nc = cfg.n_classes;
    if !leaf.active {
        return 0.0;
    }
    let weight = if cfg.merit_preprune {
        let w: f64 = leaf
            .obs
            .as_ref()
            .map_or(0.0, |o| o[..nc].iter().map(|o| o.n).sum());
        let w2: f64 = if leaf.obs.is_some() {
            leaf.w2.iter().sum()
        } else {
            0.0
        };
        if w2 > 0.0 { w * w / w2 } else { 0.0 }
    } else {
        leaf.counts.iter().sum()
    };
    let on = |b: bool| if b { 1.0 } else { 0.0 };
    match cfg.leaf_prediction {
        LeafPrediction::MajorityClass => 0.0,
        LeafPrediction::NaiveBayes => on(weight >= cfg.nb_threshold),
        LeafPrediction::NaiveBayesAdaptive if cfg.merit_preprune => {
            if leaf.mix_var > 0.0 {
                (leaf.mix_cov / leaf.mix_var).clamp(0.0, 1.0)
            } else {
                0.0
            }
        }
        LeafPrediction::NaiveBayesAdaptive => on(leaf.nb_correct >= leaf.mc_correct),
    }
}

fn close(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-11, "{what}: {got:?} against {want:?}");
    }
}

/// Check the leaf's whole read at `x` against its definition.
fn check_read(m: &mut HoeffdingTreeClassifier, x: &[f64], y: usize, what: &str) {
    let cfg = m.cfg.clone();
    let leaf = m.leaves[0].clone();
    let nc = cfg.n_classes;
    let tot: f64 = leaf.counts.iter().sum();
    let mut out = Step::default();
    let (read, terms) = m.score_into(x, &mut out, Some(y));
    if tot <= 0.0 {
        assert_eq!(out.pred.len(), 1 + nc, "{what}");
        assert!(out.pred.iter().all(|p| p.is_nan()), "{what}");
        assert_eq!((read, terms), (None, None), "{what}");
        assert_eq!(m.nb_class(&leaf, x), None, "{what}");
        return;
    }
    let shares: Vec<f64> = leaf.counts.iter().map(|c| c / tot).collect();
    let majority = argmax(&leaf.counts);
    let nb = naive_bayes_by_definition(&cfg, &leaf, x);
    let (nb_class, b) = match &nb {
        Some((c, b)) => (Some(*c), b.clone()),
        None => (None, shares.clone()),
    };
    // The class alone, which river's adaptive rule counts.
    assert_eq!(m.nb_class(&leaf, x), nb_class, "{what}");
    let a = lean_by_definition(&cfg, &leaf);
    if a <= 0.0 {
        assert_eq!((read, terms), (None, None), "{what}");
        assert_eq!(out.pred[0], majority as f64, "{what}");
        close(&out.pred[1..], &shares, what);
    } else {
        assert_eq!(read, Some(nb_class), "{what}");
        let p: Vec<f64> = shares
            .iter()
            .zip(&b)
            .map(|(s, b)| s + a * (b - s))
            .collect();
        close(&out.pred[1..], &p, what);
        // Where naive Bayes fell back to the shares it is the majority class.
        let want = if a < 1.0 {
            argmax(&p)
        } else {
            nb_class.unwrap_or(majority)
        };
        assert_eq!(out.pred[0], want as f64, "{what}");
        let d: Vec<f64> = b.iter().zip(&shares).map(|(b, s)| b - s).collect();
        let cov: f64 = (0..nc)
            .map(|c| d[c] * (f64::from(u8::from(c == y)) - shares[c]))
            .sum();
        let var: f64 = d.iter().map(|d| d * d).sum();
        let got = terms.expect("the terms of a read of naive Bayes");
        close(&[got.0, got.1], &[cov, var], what);
    }
    // The two forecasts an ensemble pools.
    if cfg.leaf_prediction == LeafPrediction::NaiveBayesAdaptive
        && cfg.merit_preprune
        && crate::model::all_usable(x)
    {
        let mut pair = vec![f64::NAN; 2 * nc];
        let mut pooled = Step::default();
        assert!(
            m.predict_pair_into(x, 1.0, &mut pooled, &mut pair),
            "{what}"
        );
        close(&pair[..nc], &shares, what);
        close(&pair[nc..], if leaf.active { &b } else { &shares }, what);
        close(&pooled.pred, &out.pred, what);
    }
}

/// Every read of a leaf, whatever it holds and however it predicts, is its
/// definition: the shares, naive Bayes over the features every class with
/// weight can score, or the lean between them.
#[test]
fn a_leafs_read_is_its_definition() {
    let mut s = 0x1234_5678u64;
    for trial in 0..4000 {
        // Up to two features with zeros among their values.
        let k = 1 + pick(&mut s, 6);
        let nc = [2, 3, 4, 18][pick(&mut s, 4)];
        let merit_preprune = pick(&mut s, 2) == 0;
        let leaf_prediction = [
            LeafPrediction::MajorityClass,
            LeafPrediction::NaiveBayes,
            LeafPrediction::NaiveBayesAdaptive,
        ][pick(&mut s, 3)];
        let mut built = build(&mut s, k, nc);
        if merit_preprune && leaf_prediction != LeafPrediction::MajorityClass {
            mark_mixed(&mut built, k, nc);
        }
        let mut leaf = built.leaf;
        leaf.active = pick(&mut s, 8) != 0;
        match pick(&mut s, 12) {
            0 => {
                leaf.obs = None;
                leaf.w2 = Vec::new();
                leaf.mixed = Vec::new();
                leaf.nz = Vec::new();
            }
            1 => leaf.counts = vec![0.0; nc],
            _ => {}
        }
        leaf.mix_var = [0.0, 0.5, 1.0][pick(&mut s, 3)];
        leaf.mix_cov = [-0.25, 0.0, 0.25, 0.75, 2.0][pick(&mut s, 5)];
        leaf.mc_correct = [1.0, 2.0][pick(&mut s, 2)];
        leaf.nb_correct = [1.0, 2.0][pick(&mut s, 2)];
        let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            merit_preprune,
            leaf_prediction,
            nb_threshold: [0.0, 4.0, 40.0][pick(&mut s, 3)],
            ..cfg(k, nc)
        })
        .unwrap();
        m.leaves[0] = leaf;
        m.w_sum = 9.0;
        m.labeled_weight = 9.0;
        for q in 0..3 {
            let x: Vec<f64> = (0..k)
                .map(|_| match pick(&mut s, 8) {
                    0 => 0.0,
                    // Far out: past a narrow density's range, or past
                    // every one.
                    1 if q == 1 => 1e100,
                    1 if q == 2 => 1e200,
                    _ => 4.0 * uniform(&mut s) - 2.0,
                })
                .collect();
            let y = pick(&mut s, nc);
            check_read(&mut m, &x, y, &format!("trial {trial} query {q}"));
        }
    }
}

/// A tree is sound while its settings are accepted and its nodes have their
/// shape; either alone failing makes it unsound.
#[test]
fn a_sound_tree_has_settings_and_shape() {
    let m = HoeffdingTreeClassifier::new(cfg(2, 2)).unwrap();
    assert!(m.is_sound());
    let mut bad = m.clone();
    bad.cfg.n_splits = 0;
    assert!(bad.has_shape());
    assert!(!bad.is_sound());
    let mut bad = m;
    bad.leaves[0].counts.pop();
    assert!(bad.cfg.validate().is_ok());
    assert!(!bad.is_sound());
}

/// A leaf of one feature, its rows `(class, value)` at weight `w` each.
fn leaf_of(nc: usize, w: f64, rows: &[(usize, f64)], mixed: bool) -> ClfLeaf {
    let mut built = Built {
        leaf: ClfLeaf::new(1, vec![0.0; nc], true),
        rows: vec![Vec::new(); nc],
    };
    let mut obs = vec![GaussianObs::default(); nc];
    built.leaf.w2 = vec![0.0; nc];
    for &(c, x) in rows {
        built.rows[c].push((vec![x], w));
        obs[c].update(x, w);
        built.leaf.counts[c] += w;
        built.leaf.w2[c] += w * w;
    }
    built.leaf.obs = Some(obs);
    if mixed {
        mark_mixed(&mut built, 1, nc);
        assert_eq!(built.leaf.mixed, [0]);
    }
    built.leaf
}

fn nb_tree(nc: usize, merit_preprune: bool, leaf: &ClfLeaf) -> HoeffdingTreeClassifier {
    let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        merit_preprune,
        leaf_prediction: LeafPrediction::NaiveBayes,
        nb_threshold: 0.0,
        ..cfg(1, nc)
    })
    .unwrap();
    m.leaves[0] = leaf.clone();
    m.labeled_weight = 9.0;
    m
}

/// The naive Bayes class of the leaf and the step's output at `x`, and how
/// often the two reads left their short forms.
fn read_of(m: &mut HoeffdingTreeClassifier, x: f64) -> (Option<usize>, Vec<f64>, usize) {
    let slow = || switches::SLOW.with(std::cell::Cell::get);
    let before = slow();
    let leaf = m.leaves[0].clone();
    let class = m.nb_class(&leaf, &[x]);
    let mut out = Step::default();
    m.score_into(&[x], &mut out, None);
    (class, out.pred, slow() - before)
}

/// A row that gives some class a finite score is read once, whatever the
/// classes' weights: one class alone, several, or weights far under 1. At
/// weights of ordinary size no variance is formed to learn it is above 0.
#[test]
fn an_ordinary_read_takes_no_second_pass() {
    let alone: &[(usize, f64)] = &[(0, 0.0), (0, 2.0), (0, 3.0)];
    let two: &[(usize, f64)] = &[(0, 0.0), (0, 2.0), (0, 3.0), (1, 0.0), (1, 1.0)];
    for (rows, w, merit_preprune, mixed) in [
        (alone, 1.0, true, true),
        (two, 1.0, true, true),
        (alone, 1.0, true, false),
        (two, 1.0, true, false),
        (two, 1e-200, true, true),
        (two, 1e-200, true, false),
        (two, 1e-200, false, false),
    ] {
        let what = format!("{rows:?} {w} {merit_preprune} {mixed}");
        let leaf = leaf_of(3, w, rows, mixed);
        let mut m = nb_tree(3, merit_preprune, &leaf);
        let (class, pred, slow) = read_of(&mut m, 2.0);
        assert_eq!(slow, 0, "{what}");
        assert_eq!(class, Some(0), "{what}");
        assert_eq!(pred[0], 0.0, "{what}");
        let total: f64 = pred[1..].iter().sum();
        assert!((total - 1.0).abs() < 1e-14, "{what}: {pred:?}");
    }
}

/// A row past every class's density leaves its one feature out and is read by
/// the shares of the weight, at weights far under 1 as at 1.
#[test]
fn a_far_row_is_read_by_the_shares_at_any_weight() {
    let rows: &[(usize, f64)] = &[
        (0, 0.0),
        (0, 2.0),
        (0, 3.0),
        (1, 0.0),
        (1, 1.0),
        (1, 2.0),
        (1, 4.0),
    ];
    for w in [1.0, 1e-200] {
        let leaf = leaf_of(2, w, rows, true);
        let mut m = nb_tree(2, true, &leaf);
        let (class, pred, _) = read_of(&mut m, 1e200);
        assert_eq!(class, Some(1), "{w}");
        assert_eq!(pred[0], 1.0, "{w}");
        for (p, want) in pred[1..].iter().zip([3.0 / 7.0, 4.0 / 7.0]) {
            assert!((p - want).abs() < 1e-14, "{w}: {pred:?}");
        }
    }
}

/// Of two classes alike in every way, the first is the leaf's class: by
/// majority, by naive Bayes, and where a far row's feature is left out.
#[test]
fn the_first_of_two_classes_alike_is_read() {
    let rows: &[(usize, f64)] = &[(0, 1.0), (0, 2.0), (0, 4.0), (1, 1.0), (1, 2.0), (1, 4.0)];
    let leaf = leaf_of(2, 1.0, rows, false);
    for x in [2.0, 1e200] {
        let mut m = nb_tree(2, true, &leaf);
        let (class, pred, _) = read_of(&mut m, x);
        assert_eq!(class, Some(0), "{x}");
        assert_eq!(pred, [0.0, 0.5, 0.5], "{x}");
        for prediction in [
            LeafPrediction::MajorityClass,
            // Half naive Bayes, half the shares.
            LeafPrediction::NaiveBayesAdaptive,
        ] {
            m.cfg.leaf_prediction = prediction;
            (m.leaves[0].mix_var, m.leaves[0].mix_cov) = (1.0, 0.5);
            let mut out = Step::default();
            m.score_into(&[x], &mut out, None);
            assert_eq!(out.pred, [0.0, 0.5, 0.5], "{prediction:?} {x}");
        }
    }
}

/// A read is withheld under the least weight asked for, and with none
/// learned; at the least weight itself it is made.
#[test]
fn a_read_waits_for_the_least_weight() {
    let leaf = leaf_of(2, 1.0, &[(0, 1.0), (0, 2.0), (1, 4.0)], false);
    for (least, learned, read) in [
        (3.0, 2.0, false),
        (3.0, 3.0, true),
        (3.0, 4.0, true),
        (0.0, 0.0, false),
    ] {
        let mut m = nb_tree(2, true, &leaf);
        m.cfg.min_weight = least;
        m.labeled_weight = learned;
        let mut out = Step::default();
        m.score_into(&[1.5], &mut out, None);
        assert_eq!(out.pred.len(), 3);
        assert_eq!(
            out.pred.iter().all(|p| p.is_finite()),
            read,
            "{least} {learned}"
        );
    }
}

/// A read of a leaf with a mixed feature pools that feature's statistics
/// once, however many classes it scores.
#[test]
fn a_read_pools_a_mixed_feature_once() {
    let rows: &[(usize, f64)] = &[(0, 0.0), (0, 2.0), (1, 0.0), (1, 1.0), (2, 3.0)];
    let leaf = leaf_of(3, 1.0, rows, true);
    let m = nb_tree(3, true, &leaf);
    let pools = || switches::POOLS.with(std::cell::Cell::get);
    let before = pools();
    let mut out = Step::default();
    m.score_into(&[2.0], &mut out, None);
    assert_eq!(pools() - before, 1);
}

/// A row is the first to mix zeros with other values on a feature by what
/// any observer with rows holds: its own class's where that class has rows.
#[test]
fn a_first_mix_is_told_by_a_class_with_rows() {
    let slow = || switches::SLOW.with(std::cell::Cell::get);
    let mut obs = vec![GaussianObs::default(); 2];
    let mixes = |obs: &[GaussianObs], c: usize, x: f64| {
        let before = slow();
        let mixed = HoeffdingTreeClassifier::first_mix(obs, 2, 0, c, x);
        (mixed, slow() - before)
    };
    assert_eq!(mixes(&obs, 0, 0.0), (false, 1), "no rows to mix with");
    obs[0].update(0.0, 1.0);
    assert_eq!(mixes(&obs, 0, 0.0), (false, 0));
    assert_eq!(mixes(&obs, 0, 2.0), (true, 0));
    assert_eq!(mixes(&obs, 1, 2.0), (true, 1));
    assert_eq!(mixes(&obs, 1, 0.0), (false, 1));
}

/// Feature `f`'s best cut in `leaf` by its definition: `n_splits` cuts
/// equally spaced between the cut bounds, each class's weight below a cut
/// its Gaussian share (all or none past the values it saw), a cut kept when
/// both sides hold more than `min_branch_fraction`, and the first of the
/// greatest merit.
///
/// The `split_merit` and `cut_bounds` it calls are the code's, held by tests of their own:
/// only the wiring is held here.
fn best_cut_by_definition(
    cfg: &HoeffdingTreeClassifierCfg,
    leaf: &ClfLeaf,
    f: usize,
    parent: &[f64],
    legacy: bool,
) -> Option<(f64, f64, Vec<f64>, Vec<f64>)> {
    let nc = cfg.n_classes;
    let obs = &leaf.obs.as_deref()?[f * nc..(f + 1) * nc];
    let seen = || obs.iter().filter(|o| o.n > 0.0);
    let lo = seen().map(|o| o.min).fold(f64::INFINITY, f64::min);
    let hi = seen().map(|o| o.max).fold(f64::NEG_INFINITY, f64::max);
    if seen().count() == 0 || hi <= lo {
        return None;
    }
    let preprune = cfg.merit_preprune;
    let (a, b) = split::cut_bounds(obs, &leaf.w2, lo, hi, preprune && !legacy);
    let cuts = cfg.n_splits;
    let mut best: Option<(f64, f64, Vec<f64>, Vec<f64>)> = None;
    for i in 1..=cuts {
        let step = (b - a) / (cuts + 1) as f64;
        let t = if step.is_finite() {
            a + step * i as f64
        } else {
            let r = i as f64 / (cuts + 1) as f64;
            a * (1.0 - r) + b * r
        };
        let left: Vec<f64> = obs
            .iter()
            .enumerate()
            .map(|(c, o)| {
                if o.n == 0.0 || t < o.min {
                    0.0
                } else if t >= o.max {
                    o.n
                } else {
                    let var = variance(o, if preprune { leaf.w2[c] } else { o.n }, true);
                    let z = (t - o.mean) / var.sqrt() / std::f64::consts::SQRT_2;
                    let share = if var > 0.0 {
                        0.5 * (1.0 + libm::erf(z))
                    } else {
                        0.0
                    };
                    share * o.n
                }
            })
            .collect();
        let right: Vec<f64> = obs.iter().zip(&left).map(|(o, l)| o.n - l).collect();
        let (lw, rw) = (left.iter().sum::<f64>(), right.iter().sum::<f64>());
        let tot = lw + rw;
        let floor = cfg.min_branch_fraction;
        if tot <= 0.0 || lw / tot <= floor || rw / tot <= floor {
            continue;
        }
        let merit = observer::split_merit(parent, &left, &right, lw, rw, cfg.split_criterion);
        if merit.is_finite() && best.as_ref().is_none_or(|b| merit > b.0) {
            best = Some((merit, t, left, right));
        }
    }
    best
}

/// The cut a feature offers is its definition's, whatever the leaf holds:
/// classes without rows, constant features, values all of one sign, values
/// whose range is past the doubles, ties between cuts, and each setting.
#[test]
fn a_features_best_cut_is_its_definition() {
    let mut s = 0x0bad_cafeu64;
    let mut cuts_found = 0usize;
    for trial in 0..3000 {
        let nc = 2 + pick(&mut s, 3);
        let huge = pick(&mut s, 6) == 0;
        let shift = [0.0, 10.0, -10.0][pick(&mut s, 3)];
        let constant = pick(&mut s, 8) == 0;
        let mut obs = vec![GaussianObs::default(); nc];
        let mut w2 = vec![0.0; nc];
        for c in 0..nc {
            if huge {
                // Point masses at values the plumbing would refuse, whose
                // range is past the largest double.
                if pick(&mut s, 4) > 0 {
                    let v = [-1.5e308, -1e308, 0.6e308, 1.5e308][pick(&mut s, 4)];
                    obs[c] = GaussianObs {
                        n: 2.0,
                        mean: v,
                        s: 0.0,
                        min: v,
                        max: v,
                    };
                    w2[c] = 2.0;
                }
                continue;
            }
            for _ in 0..[0, 1, 2, 5, 9][pick(&mut s, 5)] {
                let x = if constant {
                    1.5
                } else {
                    // A few values only, so cuts tie.
                    shift + [-2.0, -1.0, 0.25, 1.0, 2.0][pick(&mut s, 5)] + c as f64 * 0.5
                };
                let w = [0.5, 1.0, 2.0][pick(&mut s, 3)];
                obs[c].update(x, w);
                w2[c] += w * w;
            }
        }
        let mut leaf = ClfLeaf::new(1, vec![1.0; nc], true);
        let parent: Vec<f64> = obs.iter().map(|o| o.n).collect();
        leaf.obs = Some(obs);
        leaf.w2 = w2;
        let merit_preprune = pick(&mut s, 2) == 0;
        let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            merit_preprune,
            n_splits: [1, 2, 3, 10][pick(&mut s, 4)],
            min_branch_fraction: [0.0, 0.01, 0.3, 0.45][pick(&mut s, 4)],
            split_criterion: [SplitCriterion::InfoGain, SplitCriterion::Gini][pick(&mut s, 2)],
            ..cfg(1, nc)
        })
        .unwrap();
        m.legacy_v210_split_rules = pick(&mut s, 2) == 0;
        let want = best_cut_by_definition(&m.cfg, &leaf, 0, &parent, m.legacy_v210_split_rules);
        let got = m.best_candidate_of(&leaf, 0, &parent);
        let what = format!("trial {trial}");
        match (got, want) {
            (None, None) => {}
            (Some(got), Some((merit, t, left, right))) => {
                cuts_found += 1;
                assert_eq!(got.feature, 0, "{what}");
                assert!((got.merit - merit).abs() < 1e-11, "{what}");
                assert!(
                    (got.threshold - t).abs() <= 1e-12 * t.abs().max(1.0),
                    "{what}: {} {t}",
                    got.threshold
                );
                close(&got.left, &left, &what);
                close(&got.right, &right, &what);
            }
            (got, want) => panic!("{what}: {} {}", got.is_some(), want.is_some()),
        }
    }
    assert!(cuts_found > 500, "{cuts_found}");
}

/// A leaf of one feature that two classes' values split cleanly: `n0` rows of
/// the first below `-1`, `n1` of the second above 1.
fn separable_leaf(n0: usize, n1: usize) -> ClfLeaf {
    let mut rows = Vec::new();
    for i in 0..n0 {
        rows.push((0, -2.0 + (i % 7) as f64 / 7.0));
    }
    for i in 0..n1 {
        rows.push((1, 1.0 + (i % 7) as f64 / 7.0));
    }
    leaf_of(2, 1.0, &rows, false)
}

/// A leaf whose largest class holds more than `max_share_to_split` of its
/// weight is not split at this attempt; one under it is.
#[test]
fn a_share_past_the_most_allowed_skips_the_attempt() {
    for (counts, most, split) in [
        ((900, 100), 0.95, true),
        ((900, 100), 0.8, false),
        ((100, 900), 0.8, false),
        ((100, 900), 0.9, true),
    ] {
        let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            max_share_to_split: most,
            ..cfg(1, 2)
        })
        .unwrap();
        m.leaves[0] = separable_leaf(counts.0, counts.1);
        let got = m.attempt_split(0, Link::Root, false);
        assert_eq!(got, split, "{counts:?} {most}");
    }
}

/// A tree grows while a split's leaf and branch fit under the cap, to the
/// byte; with alternates their observers' share counts too.
#[test]
fn a_tree_may_grow_while_the_growth_fits_the_cap() {
    for alternates in [None, Some(AlternateCfg::with_share(0.25))] {
        let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            alternates,
            ..cfg(2, 2)
        })
        .unwrap();
        let mut grown = m.struct_bytes_with(1, 1, 0);
        if m.cfg.alternates.is_some() {
            grown += m.alt_bytes().1;
        }
        for (cap, grows) in [(grown, true), (grown - 1, false)] {
            m.cfg.max_state_bytes = Some(cap);
            assert_eq!(m.may_grow(), grows, "{cap}");
        }
    }
}

/// Leaves stay active while their observers fit under the cap, to the byte.
#[test]
fn leaves_stay_active_while_they_fit_the_cap() {
    let mut m = HoeffdingTreeClassifier::new(cfg(2, 2)).unwrap();
    let leaf = m.leaves[0].clone();
    m.leaves = vec![leaf; 3];
    let fit = m.struct_bytes_with(0, 0, 0) + 3 * clf_obs_reserve(2, 2);
    for (cap, active) in [(fit, 3), (fit - 1, 2)] {
        let mut capped = m.clone();
        capped.cfg.max_state_bytes = Some(cap);
        capped.enforce_cap();
        assert_eq!(
            capped.leaves.iter().filter(|l| l.active).count(),
            active,
            "{cap}"
        );
    }
}

/// A feature's nonzero statistics start from its observers: all of them
/// where the rows so far are nonzero, whichever class has the rows.
#[test]
fn a_mix_starts_from_what_the_observers_hold() {
    for zero_so_far in [false, true] {
        let mut obs = vec![GaussianObs::default(); 2];
        let v = if zero_so_far { 0.0 } else { 3.0 };
        obs[1].update(v, 2.0);
        let (mut mixed, mut nz) = (Vec::new(), Vec::new());
        HoeffdingTreeClassifier::mix(&obs, &mut mixed, &mut nz, 2, 0, 0);
        assert_eq!(mixed, [0]);
        let want = if zero_so_far {
            NzObs::default()
        } else {
            NzObs::of_full(&obs[1])
        };
        assert_eq!(format!("{:?}", nz[1]), format!("{want:?}"), "{zero_so_far}");
        assert_eq!(format!("{:?}", nz[0]), format!("{:?}", NzObs::default()));
    }
}

/// A leaf that splits or not by what its observers saw: under the pre-prune
/// the rows alone, and the bound's range is of the classes among them; under
/// river's rule the leaf's whole weight, what a split handed down included.
#[test]
fn a_split_is_weighed_on_the_rows_its_rule_reads() {
    let attempt = |nc: usize, leaf: &ClfLeaf, merit_preprune: bool| {
        let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            merit_preprune,
            split_test: SplitTest::Hoeffding,
            ..cfg(1, nc)
        })
        .unwrap();
        m.leaves[0] = leaf.clone();
        m.attempt_split(0, Link::Root, false)
    };
    // Every row seen is of one class; the other's weight was handed down.
    let rows: Vec<(usize, f64)> = (0..100).map(|i| (0, f64::from(i % 7))).collect();
    let mut handed = leaf_of(2, 1.0, &rows, false);
    handed.counts = vec![100.0, 100.0];
    assert!(!attempt(2, &handed, true));
    assert!(attempt(2, &handed, false));
    // Two of three classes, twelve rows cleanly apart: a gain of 1 bit is
    // past the bound for two classes, 0.82, and short of it for three, 1.3.
    let rows: Vec<(usize, f64)> = (0..12)
        .map(|i| {
            (
                i % 2,
                f64::from(i as u32 % 2) * 4.0 + f64::from(i as u32) / 24.0,
            )
        })
        .collect();
    let apart = leaf_of(3, 1.0, &rows, false);
    assert!(attempt(3, &apart, true));
}

/// The bound a gain must pass is `sqrt(R^2 ln(1/delta) / 2n)`: with three
/// classes apart on one feature the best cut gains 0.918 bits, `R` is
/// `log2 3` and `delta` `1e-7`, so 18 rows (a bound of 1.06) do not split
/// and 27 (0.866) do.
#[test]
fn a_gain_is_held_to_the_hoeffding_bound() {
    for (each, split) in [(6, false), (9, true)] {
        let rows: Vec<(usize, f64)> = (0..3 * each)
            .map(|i| {
                let c = i % 3;
                (c, [-4.0, 1.0, 3.0][c] + f64::from(i as u32) / 64.0)
            })
            .collect();
        let leaf = leaf_of(3, 1.0, &rows, false);
        let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            split_test: SplitTest::Hoeffding,
            ..cfg(1, 3)
        })
        .unwrap();
        m.leaves[0] = leaf;
        assert_eq!(m.attempt_split(0, Link::Root, false), split, "{each}");
    }
}

/// Two features alike, each past the null by its class means and short of the
/// Hoeffding bound, tie and do not split while the bound is over `tau`; one
/// alone does.
#[test]
fn a_tie_of_two_features_past_the_null_does_not_split() {
    for (k, split) in [(1, true), (2, false)] {
        let mut m = HoeffdingTreeClassifier::new(cfg(k, 2)).unwrap();
        let mut obs = vec![GaussianObs::default(); k * 2];
        let mut w2 = vec![0.0; 2];
        for i in 0..8 {
            let c = i % 2;
            let x = f64::from(c as u32) * 4.0 - 2.0 + f64::from(i as u32 / 2) / 1024.0;
            for f in 0..k {
                obs[f * 2 + c].update(x, 1.0);
            }
            w2[c] += 1.0;
        }
        m.leaves[0] = ClfLeaf::new(1, vec![4.0, 4.0], true);
        m.leaves[0].obs = Some(obs);
        m.leaves[0].w2 = w2;
        assert_eq!(m.attempt_split(0, Link::Root, false), split, "{k} features");
    }
}

fn tree(c: HoeffdingTreeClassifierCfg) -> HoeffdingTreeClassifier {
    HoeffdingTreeClassifier::new(c).unwrap()
}

fn learn(m: &mut HoeffdingTreeClassifier, x: &[f64], c: usize, w: f64) {
    m.step(x, &[Some(c as f64)], 1.0, w);
}

/// Without the pre-prune the adaptive leaf counts, of each row, whether the
/// majority class before it (the first of a tie, any at an empty leaf) and
/// naive Bayes before it named its class.
#[test]
fn the_adaptive_leaf_counts_what_each_rule_got_right() {
    let mut s = 0x00c0_ffeeu64;
    let mut m = tree(HoeffdingTreeClassifierCfg {
        merit_preprune: false,
        leaf_prediction: LeafPrediction::NaiveBayesAdaptive,
        grace_period: 1e12,
        ..cfg(1, 3)
    });
    let mut ties = 0;
    for i in 0..400 {
        let c = [0, 1, 1, 2, 0, 2][pick(&mut s, 6)];
        let x = [c as f64 * 1.5 + uniform(&mut s)];
        let leaf = m.leaves[0].clone();
        let majority = argmax(&leaf.counts);
        let empty = leaf.counts.iter().all(|&v| v == 0.0);
        ties += usize::from(
            leaf.counts
                .iter()
                .filter(|&&v| v == leaf.counts[majority])
                .count()
                > 1,
        );
        let nb = m.nb_class(&leaf, &x);
        learn(&mut m, &x, c, 1.0);
        let now = &m.leaves[0];
        let right = |b: bool| if b { 1.0 } else { 0.0 };
        assert_eq!(
            now.mc_correct - leaf.mc_correct,
            right(empty || majority == c),
            "row {i}"
        );
        assert_eq!(
            now.nb_correct - leaf.nb_correct,
            right(nb == Some(c)),
            "row {i}"
        );
    }
    assert!(ties > 5, "{ties}");
}

/// Under the pre-prune an observer learns each value clipped to its own
/// feature's pooled span, as it stood before the row.
#[test]
fn an_observer_learns_its_features_value_clipped() {
    let mut s = 0xfeed_u64;
    let mut m = tree(HoeffdingTreeClassifierCfg {
        leaf_prediction: LeafPrediction::MajorityClass,
        grace_period: 1e12,
        ..cfg(3, 2)
    });
    let mut clipped = 0;
    for i in 0..300 {
        let c = pick(&mut s, 2);
        // Features of unlike scales, a far value now and then.
        let x: Vec<f64> = [1.0, 100.0, 0.01]
            .iter()
            .map(|scale| {
                let far = if pick(&mut s, 10) == 0 { 1e3 } else { 1.0 };
                scale * far * (uniform(&mut s) - 0.5 + c as f64)
            })
            .collect();
        let before = m.leaves[0].obs.clone();
        let w2: f64 = m.leaves[0].w2.iter().sum();
        learn(&mut m, &x, c, 1.0);
        let Some(before) = before else { continue };
        let w: f64 = before[..2].iter().map(|o| o.n).sum();
        let span = crate::hoeffding_tree_regressor::qo::kish_n(w, w2);
        let span = split::clip_span_sd(span);
        for f in 0..3 {
            let mut want = before[f * 2 + c];
            let v = span.map_or(x[f], |sd| {
                split::clip_to_pooled_span(&before[f * 2..f * 2 + 2], w2, sd, x[f])
            });
            clipped += usize::from(v != x[f]);
            want.update(v, 1.0);
            let got = m.leaves[0].obs.as_ref().expect("observers")[f * 2 + c];
            assert!(
                (got.mean - want.mean).abs() <= 1e-9 * want.mean.abs(),
                "row {i} feature {f}: {} {}",
                got.mean,
                want.mean
            );
            assert_eq!(
                (got.min, got.max),
                (want.min, want.max),
                "row {i} feature {f}"
            );
        }
    }
    assert!(clipped > 20, "{clipped}");
}

/// A leaf whose observed weight fell below what its last attempt recorded
/// waits for a grace period from the weight it has now.
#[test]
fn a_stale_record_of_the_last_attempt_is_lowered() {
    let mut m = tree(cfg(1, 2));
    learn(&mut m, &[1.0], 0, 1.0);
    m.leaves[0].last_split_attempt = 1e6;
    m.leaves[0].last_split_attempt_w2 = 1e6;
    learn(&mut m, &[2.0], 1, 2.0);
    assert_eq!(m.leaves[0].last_split_attempt, 3.0);
    assert_eq!(m.leaves[0].last_split_attempt_w2, 5.0);
}

/// Without the pre-prune a split is tried once a grace period of weight has
/// arrived since the last try that failed.
#[test]
fn a_failed_try_waits_a_grace_period_again() {
    let mut m = tree(HoeffdingTreeClassifierCfg {
        merit_preprune: false,
        grace_period: 10.0,
        ..cfg(1, 2)
    });
    for row in 1..=35 {
        // One value alone: no cut to try, so every attempt fails.
        learn(&mut m, &[5.0], row % 2, 1.0);
        let tried = f64::from(row as u32 / 10) * 10.0;
        assert_eq!(m.leaves[0].last_split_attempt, tried, "row {row}");
    }
}

/// Under the pre-prune the first split is tried at the row that completes the
/// grace period.
#[test]
fn the_first_try_is_at_the_grace_period() {
    let mut m = tree(HoeffdingTreeClassifierCfg {
        grace_period: 20.0,
        ..cfg(1, 2)
    });
    for row in 0..20 {
        assert_eq!(m.n_nodes(), 1, "row {row}");
        learn(
            &mut m,
            &[f64::from(row % 2) * 4.0 + f64::from(row) / 64.0],
            row as usize % 2,
            1.0,
        );
    }
    assert_eq!(m.n_nodes(), 3);
}

/// A leaf that stops fitting, or is held back by the cap, is looked at again
/// only when a leaf's growth carries the tree past the cap.
#[test]
fn the_cap_is_enforced_when_growth_passes_it() {
    // A feature's first zero among nonzeros grows the leaf.
    let grow = |m: &mut HoeffdingTreeClassifier| {
        let mut out = Step {
            pred: vec![0.0; 3],
            ..Step::default()
        };
        for (x, c) in [(1.0, 0), (0.0, 1)] {
            m.learn_leaf(
                0,
                Link::Root,
                false,
                &[x],
                c,
                1.0,
                1.0,
                None,
                None,
                &mut out,
            );
        }
    };
    let mut m = tree(cfg(1, 2));
    // A second leaf, more promising than the first, held back.
    let mut held = ClfLeaf::new(1, vec![100.0, 100.0], true);
    held.active = false;
    held.capped = true;
    m.leaves.push(held);
    let mut free = m.clone();
    grow(&mut free);
    assert_eq!(free.leaves[0].mixed, [0], "the leaf grew");
    assert!(free.leaves[1].capped, "room to spare: nothing is looked at");
    // A cap the grown tree fills to the byte.
    let full = free.reserved_bytes();
    let mut tight = m.clone();
    tight.cfg.max_state_bytes = Some(full);
    grow(&mut tight);
    assert!(tight.leaves[0].active && tight.leaves[1].capped, "it fits");
    let mut over = m;
    over.cfg.max_state_bytes = Some(full - 1);
    grow(&mut over);
    assert!(
        over.leaves[1].active && !over.leaves[0].active,
        "it does not"
    );
}

/// An alternate's leaf is held to the alternates' share when it grows, and at
/// no other row.
#[test]
fn an_alternates_leaf_is_held_to_its_share_when_it_grows() {
    let mut m = tree(HoeffdingTreeClassifierCfg {
        alternates: Some(AlternateCfg::with_share(0.25)),
        ..cfg(1, 2)
    });
    // A share no leaf fits, which the settings would refuse from the start.
    m.cfg.alternates = Some(AlternateCfg::with_share(1e-12));
    m.leaves.push(ClfLeaf::new(1, vec![0.0; 2], true));
    m.leaf_watches.push(ClfWatch::default());
    m.leaf_watches[0].alt = Some(ClfAlt {
        root: NodeRef::Leaf(1),
        race: Default::default(),
    });
    let mut out = Step {
        pred: vec![0.0; 3],
        ..Step::default()
    };
    m.learn_leaf(
        1,
        Link::LeafAlt(0),
        true,
        &[1.0],
        0,
        1.0,
        1.0,
        None,
        None,
        &mut out,
    );
    assert!(m.leaves[1].active, "no growth at this row");
    m.learn_leaf(
        1,
        Link::LeafAlt(0),
        true,
        &[0.0],
        1,
        1.0,
        1.0,
        None,
        None,
        &mut out,
    );
    assert!(!m.leaves[1].active, "grown past its share");
}

/// A state's mixed features ascend, each class's nonzero statistics are
/// statistics and hold no more weight than its observer, and every node of a
/// tree with alternates has one watch.
#[test]
fn a_damaged_state_is_not_sound() {
    let rows: &[(usize, f64)] = &[(0, 0.0), (0, 2.0), (1, 0.0), (1, 1.0)];
    let mut good = tree(cfg(1, 2));
    good.leaves[0] = leaf_of(2, 1.0, rows, true);
    good.leaves[0].depth = 0;
    assert!(good.is_sound());
    let damaged: [fn(&mut ClfLeaf); 3] = [
        |l| {
            l.mixed = vec![0, 0];
            l.nz = [l.nz.clone(), l.nz.clone()].concat();
        },
        |l| l.nz[0].n = 5.0,
        |l| l.nz[0].n = -1.0,
    ];
    for (i, damage) in damaged.iter().enumerate() {
        let mut bad = good.clone();
        if i == 0 {
            // Two features, so that only the order refuses a repeated one.
            bad.cfg.n_features = 2;
            bad.leaves[0].obs.as_mut().unwrap().extend_from_within(..);
            assert!(bad.is_sound());
        }
        damage(&mut bad.leaves[0]);
        assert!(!bad.is_sound(), "damage {i}");
    }
    let good = tree(HoeffdingTreeClassifierCfg {
        alternates: Some(AlternateCfg::with_share(0.25)),
        ..cfg(1, 2)
    });
    assert!(good.is_sound());
    let mut bad = good.clone();
    bad.watches.push(ClfWatch::default());
    assert!(!bad.is_sound(), "a watch for no branch");
    let mut bad = good;
    bad.leaf_watches.push(ClfWatch::default());
    assert!(!bad.is_sound(), "a watch for no leaf");
}

/// Past the bound the best feature is still held while a second, within the
/// bound of it and past the null by its class means, ties it; alone it splits.
#[test]
fn a_clear_best_is_held_by_a_second_past_the_null() {
    for (k, split) in [(1, true), (2, false)] {
        let mut m = HoeffdingTreeClassifier::new(cfg(k, 2)).unwrap();
        let mut obs = vec![GaussianObs::default(); k * 2];
        let mut w2 = vec![0.0; 2];
        // Each class spread evenly over (0, 1), the second class moved along:
        // by 1.6 standard deviations on the first feature, 0.9 on the second.
        for i in 0..200 {
            let c = i % 2;
            let spread = (f64::from(i as u32 / 2) + 0.5) / 100.0;
            let x = [1.6, 0.9].map(|d| spread + f64::from(c as u32) * d / 12.0_f64.sqrt());
            for f in 0..k {
                obs[f * 2 + c].update(x[f], 1.0);
            }
            w2[c] += 1.0;
        }
        m.leaves[0] = ClfLeaf::new(1, vec![100.0, 100.0], true);
        m.leaves[0].obs = Some(obs);
        m.leaves[0].w2 = w2;
        assert_eq!(m.attempt_split(0, Link::Root, false), split, "{k} features");
    }
}

fn unpacked<T: serde::de::DeserializeOwned>(v: impl serde::Serialize) -> T {
    rmp_serde::from_slice(&rmp_serde::to_vec(&v).unwrap()).unwrap()
}

/// A watch or a race whose sums are not sums, a watch or a count of the drift
/// without alternates to have it, and a leaf that hangs nowhere, are refused.
#[test]
fn a_damaged_watch_or_count_is_not_sound() {
    let none = (0.0, 0.0, 0.0);
    let rise: ErrorRise = unpacked(((-1.0, 0.0, 0.0), none, none));
    let race: AltRace = unpacked((-1.0, 0.0, 0.0, 0.0));

    let plain = tree(cfg(1, 2));
    assert!(plain.is_sound());
    let damaged: [fn(&mut HoeffdingTreeClassifier); 4] = [
        |m| m.watches.push(ClfWatch::default()),
        |m| m.leaf_watches.push(ClfWatch::default()),
        |m| m.drift_counts.grown = 1,
        |m| m.leaves.push(ClfLeaf::new(1, vec![0.0; 2], true)),
    ];
    for (i, damage) in damaged.iter().enumerate() {
        let mut bad = plain.clone();
        damage(&mut bad);
        assert!(!bad.is_sound(), "damage {i}");
    }

    let mut watched = tree(HoeffdingTreeClassifierCfg {
        alternates: Some(AlternateCfg::with_share(0.25)),
        ..cfg(1, 2)
    });
    let mut bad = watched.clone();
    bad.leaf_watches[0].rise = rise;
    assert!(!bad.is_sound(), "a watch with no alternate");
    watched.leaves.push(ClfLeaf::new(0, vec![0.0; 2], true));
    watched.leaf_watches.push(ClfWatch::default());
    watched.leaf_watches[0].alt = Some(ClfAlt {
        root: NodeRef::Leaf(1),
        race: Default::default(),
    });
    assert!(watched.is_sound());
    watched.leaf_watches[0].alt = Some(ClfAlt {
        root: NodeRef::Leaf(1),
        race,
    });
    assert!(!watched.is_sound(), "a race");
}

/// A state of schema 72 with one leaf, its observers as `m` has them.
fn as_72(m: &HoeffdingTreeClassifier) -> Result<HoeffdingTreeClassifier, StateError> {
    HoeffdingTreeClassifier::restore(&State {
        schema_version: 72,
        model: m.state().model,
    })
}

/// A tree of one leaf that saw `rows`, a list of values a class.
fn saw(rows: [&[f64]; 2]) -> HoeffdingTreeClassifier {
    let mut m = tree(cfg(1, 2));
    let mut obs = vec![GaussianObs::default(); 2];
    for (o, values) in obs.iter_mut().zip(rows) {
        for &v in values {
            o.update(v, 1.0);
        }
    }
    let counts = rows.map(|r| r.len() as f64).to_vec();
    m.leaves[0] = ClfLeaf::new(0, counts, true);
    m.leaves[0].obs = Some(obs);
    m
}

/// A leaf of schema 72 kept no record of where a feature's rows mixed zeros
/// and nonzeros. It may have, and keeps the plain Gaussian, where a class's
/// values span 0, or one class's are all 0 and another's are not.
#[test]
fn an_older_leaf_keeps_the_plain_gaussian_where_its_rows_may_have_mixed() {
    let cases: [([&[f64]; 2], bool); 8] = [
        ([&[0.0, 5.0], &[]], true),
        ([&[-5.0, 0.0], &[]], true),
        ([&[-2.0, 3.0], &[]], true),
        ([&[0.0, 0.0], &[1.0, 2.0]], true),
        ([&[0.0, 0.0], &[0.0]], false),
        ([&[1.0, 2.0], &[]], false),
        ([&[-2.0, -1.0], &[]], false),
        ([&[1.0, 2.0], &[-3.0]], false),
    ];
    for (rows, plain) in cases {
        let back = as_72(&saw(rows)).unwrap();
        assert_eq!(back.leaves[0].plain_nb, plain, "{rows:?}");
    }
}

/// An older leaf's last split attempt, held on the scale of its total
/// weight, moves to the scale of the rows it observed, what a split handed
/// down taken off; its squared weights keep the rows' ratio.
#[test]
fn an_older_leafs_last_attempt_moves_to_its_observed_rows() {
    let six = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut m = saw([&six, &six[..4]]);
    // 20 handed down on top of the 10 rows observed.
    m.leaves[0].counts = vec![18.0, 12.0];
    for (last, at) in [(23.0, 3.0), (19.0, 0.0), (45.0, 10.0)] {
        m.leaves[0].last_split_attempt = last;
        let leaf = &as_72(&m).unwrap().leaves[0];
        assert_eq!(leaf.last_split_attempt, at, "{last}");
        assert_eq!(leaf.last_split_attempt_w2, at, "{last}");
    }
    // A leaf that has observed nothing yet.
    let mut m = saw([&[], &[]]);
    m.leaves[0].counts = vec![18.0, 12.0];
    m.leaves[0].last_split_attempt = 23.0;
    let leaf = &as_72(&m).expect("sound").leaves[0];
    assert_eq!(
        (leaf.last_split_attempt, leaf.last_split_attempt_w2),
        (0.0, 0.0)
    );
}

/// A null read is one of warm-up before any row is learned, and one of a
/// leaf its rows do not identify after.
#[test]
fn a_null_read_is_named() {
    let m = tree(cfg(1, 2));
    for (n_eff, reason) in [
        (0.0, crate::Reason::WarmRows),
        (1.0, crate::Reason::NotIdentified),
    ] {
        let mut out = Step {
            pred: vec![f64::NAN],
            n_eff,
            ..Step::default()
        };
        m.name_nulls(&mut out);
        assert_eq!(out.withheld, reason, "{n_eff}");
    }
}

/// The trait's numbers: one target, the features, a class and a probability a
/// class out; the targets' weight is that of the labelled rows; the cap set
/// is the cap held; and a floor given for one row stands in for `min_weight`
/// on that row alone.
#[test]
fn the_trait_answers_for_the_tree() {
    let mut m = tree(HoeffdingTreeClassifierCfg {
        min_weight: 1e9,
        ..cfg(3, 3)
    });
    assert_eq!((m.n_targets(), m.n_features(), m.n_outputs()), (1, 3, 4));
    for t in 0..6 {
        let y = (t != 2).then(|| f64::from(t % 3));
        m.step(&[f64::from(t), 1.0, 2.0], &[y], 1.0, 2.0);
    }
    let mut n = vec![9.0];
    assert!(m.target_n_eff_into(&mut n));
    assert_eq!(n, [10.0]);
    assert_eq!(m.rows_learned, 5);
    let out = m.predict_with_floor(&[1.0, 1.0, 2.0], &[None], 1.0, 0.0);
    assert_eq!(out.pred.len(), 4);
    assert!(out.pred.iter().all(|v| v.is_finite()), "{:?}", out.pred);
    assert_eq!(m.cfg.min_weight, 1e9);
    assert!(m.predict(&[1.0, 1.0, 2.0], 1.0).pred[1].is_nan());
    m.set_state_cap(Some(123_456));
    assert_eq!(m.cfg.cap(), 123_456);
}

/// A row of the least weight a model is handed is learned.
#[test]
fn a_row_of_the_least_normal_weight_is_learned() {
    let mut m = tree(cfg(1, 2));
    m.step(&[1.0], &[Some(1.0)], 1.0, f64::MIN_POSITIVE);
    assert_eq!(m.labeled_weight, f64::MIN_POSITIVE);
    assert_eq!(m.rows_learned, 1);
}

/// A leaf the cap held back is looked at again after a grace period of rows
/// for each active leaf, and at no other row.
#[test]
fn a_held_leaf_is_looked_at_again_on_schedule() {
    let mut m = tree(HoeffdingTreeClassifierCfg {
        grace_period: 5.0,
        ..cfg(1, 2)
    });
    // A second active leaf and a held one, off the tree.
    m.leaves.push(ClfLeaf::new(1, vec![0.0; 2], true));
    let mut held = ClfLeaf::new(1, vec![100.0, 100.0], true);
    held.active = false;
    held.capped = true;
    m.leaves.push(held);
    for row in 1..=10 {
        m.step(&[f64::from(row)], &[Some(0.0)], 1.0, 1.0);
        assert_eq!(m.leaves[2].capped, row < 10, "row {row}");
    }
}

/// A restored tree is refused where its walk meets a node that is not there,
/// a leaf the walk does not reach, or one deeper than `max_depth`; where a
/// leaf's sums are not sums; and where its observers are not the leaf's shape.
#[test]
fn a_damaged_tree_or_leaf_is_not_sound() {
    let good = saw([&[1.0, 2.0], &[3.0]]);
    let mut good = good;
    good.leaves[0].w2 = vec![2.0, 1.0];
    assert!(good.is_sound());
    let damaged: [fn(&mut HoeffdingTreeClassifier); 14] = [
        |m| m.root = NodeRef::Branch(7),
        |m| m.root = NodeRef::Leaf(7),
        |m| m.leaves[0].counts = vec![1.0],
        |m| m.leaves[0].counts[0] = -1.0,
        |m| m.leaves[0].counts[0] = f64::INFINITY,
        |m| m.leaves[0].last_split_attempt = -1.0,
        |m| m.leaves[0].last_split_attempt = f64::INFINITY,
        |m| m.leaves[0].last_split_attempt_w2 = -1.0,
        |m| m.leaves[0].last_split_attempt_w2 = f64::INFINITY,
        |m| m.leaves[0].capped = true,
        |m| m.leaves[0].w2[0] = 0.0,
        |m| {
            m.leaves[0]
                .obs
                .as_mut()
                .unwrap()
                .push(GaussianObs::default())
        },
        |m| m.leaves[0].obs.as_mut().unwrap()[0].mean = f64::NAN,
        |m| m.leaves[0].w2[0] = f64::INFINITY,
    ];
    for (i, damage) in damaged.iter().enumerate() {
        let mut bad = good.clone();
        damage(&mut bad);
        assert!(!bad.is_sound(), "damage {i}");
    }
    // What each rule got right is counted without the pre-prune alone.
    let mut river = good.clone();
    river.cfg.merit_preprune = false;
    assert!(river.is_sound());
    let damaged: [fn(&mut ClfLeaf); 4] = [
        |l| l.mc_correct = -1.0,
        |l| l.mc_correct = f64::INFINITY,
        |l| l.nb_correct = -1.0,
        |l| l.nb_correct = f64::INFINITY,
    ];
    for (i, damage) in damaged.iter().enumerate() {
        let mut bad = river.clone();
        damage(&mut bad.leaves[0]);
        assert!(!bad.is_sound(), "count {i}");
    }
    // A class that has seen no row has no squared weight.
    let mut empty = saw([&[1.0], &[]]);
    empty.leaves[0].w2 = vec![1.0, 0.0];
    assert!(empty.is_sound());
}

/// A leaf that stands only as its own alternate is never reached.
#[test]
fn a_leaf_that_is_its_own_alternate_is_not_reached() {
    let mut m = tree(HoeffdingTreeClassifierCfg {
        alternates: Some(AlternateCfg::with_share(0.25)),
        ..cfg(1, 2)
    });
    m.leaves.push(ClfLeaf::new(0, vec![0.0; 2], true));
    m.leaf_watches.push(ClfWatch::default());
    m.leaf_watches[1].alt = Some(ClfAlt {
        root: NodeRef::Leaf(1),
        race: Default::default(),
    });
    assert!(!m.is_sound());
}

/// A tree as deep as `max_depth` is sound, and the alternates may fill their
/// share to the byte.
#[test]
fn a_tree_at_its_limits_is_sound() {
    let mut m = tree(HoeffdingTreeClassifierCfg {
        max_depth: Some(1),
        merit_preprune: false,
        grace_period: 10.0,
        ..cfg(1, 2)
    });
    for row in 0..40 {
        m.step(&[f64::from(row % 2)], &[Some(f64::from(row % 2))], 1.0, 1.0);
    }
    assert_eq!(m.n_nodes(), 3, "split once");
    assert!(m.is_sound());
    let mut shallow = m;
    shallow.cfg.max_depth = Some(0);
    assert!(!shallow.has_shape());

    let mut m = tree(HoeffdingTreeClassifierCfg {
        alternates: Some(AlternateCfg::with_share(0.25)),
        ..cfg(1, 2)
    });
    m.leaves.push(ClfLeaf::new(0, vec![0.0; 2], true));
    m.leaf_watches.push(ClfWatch::default());
    m.leaf_watches[0].alt = Some(ClfAlt {
        root: NodeRef::Leaf(1),
        race: Default::default(),
    });
    let bytes = m.alternate_bytes();
    for (cap, sound) in [(4 * bytes, true), (4 * bytes - 4, false)] {
        m.cfg.max_state_bytes = Some(cap);
        assert_eq!(m.has_shape(), sound, "{cap}");
    }
}

/// A class that has seen no row, and has no mean row weight, is read at the
/// prior: half on the point mass at the pooled share, half on the slab's even
/// odds.
#[test]
fn a_class_with_no_row_is_read_at_the_prior() {
    // 1 nonzero row of 8: the pooled share is (1 + 1) / (8 + 2).
    let pool = TwoPartPool::new(8.0, 1.0, 1.0, 1.0);
    let (p, q) = pool.predictive(0.0, 0.0, 0.0);
    assert!((p - 0.35).abs() < 1e-15, "{p}");
    assert!((q - 0.65).abs() < 1e-15, "{q}");
}

/// An observer holds its rows' weight, weighted mean, weighted sum of squared
/// deviations from that mean, and least and most value.
#[test]
fn an_observer_is_the_weighted_moments_of_its_rows() {
    let mut s = 0xabc_u64;
    let rows: Vec<(f64, f64)> = (0..50)
        .map(|_| (uniform(&mut s) * 20.0 - 5.0, uniform(&mut s) * 3.0 + 0.1))
        .collect();
    let mut o = GaussianObs::default();
    for &(x, w) in &rows {
        o.update(x, w);
    }
    let n: f64 = rows.iter().map(|r| r.1).sum();
    let mean: f64 = rows.iter().map(|r| r.0 * r.1).sum::<f64>() / n;
    let squares: f64 = rows.iter().map(|r| r.1 * (r.0 - mean) * (r.0 - mean)).sum();
    let near = |got: f64, want: f64| (got - want).abs() <= 1e-12 * want.abs();
    assert!(near(o.n, n), "{} {n}", o.n);
    assert!(near(o.mean, mean), "{} {mean}", o.mean);
    assert!(near(o.s, squares), "{} {squares}", o.s);
    let values = rows.iter().map(|r| r.0);
    assert_eq!(o.min, values.clone().fold(f64::INFINITY, f64::min));
    assert_eq!(o.max, values.fold(f64::NEG_INFINITY, f64::max));
}

/// A variance past the number range is 0, and there is no variance over a
/// denominator without squared weights.
#[test]
fn a_variance_with_no_finite_value_is_zero() {
    let o = |n, s| GaussianObs {
        n,
        s,
        ..Default::default()
    };
    assert_eq!(o(1.5, f64::MAX).var(), 0.0);
    assert_eq!(o(2.0, f64::MAX).var_at_denom(0.5), 0.0);
    assert_eq!(o(2.0, 4.0).var_denom(0.0), 0.0);
    assert_eq!(o(2.0, 4.0).var_denom(2.0), 1.0);
}

/// Rows further apart than the number range still have their weighted mean:
/// `1e308` at weight 1 and `-1e308` at weight 3 make `-5e307`.
#[test]
fn the_mean_of_rows_past_the_range_apart_is_taken_by_shares() {
    let mut o = GaussianObs::default();
    o.update(1e308, 1.0);
    o.update(-1e308, 3.0);
    assert!((o.mean / -5e307 - 1.0).abs() < 1e-15, "{}", o.mean);
}

/// An observer's sums are finite, its weight and squares not negative, and
/// while it has rows its least value is not past its most.
#[test]
fn an_observers_damaged_field_is_not_valid() {
    let good = GaussianObs {
        n: 2.0,
        mean: 1.0,
        s: 2.0,
        min: 0.0,
        max: 2.0,
    };
    assert!(good.is_valid());
    let damaged: [fn(&mut GaussianObs); 9] = [
        |o| o.n = f64::INFINITY,
        |o| o.n = -1.0,
        |o| o.mean = f64::NAN,
        |o| o.s = f64::INFINITY,
        |o| o.s = -1.0,
        |o| o.min = f64::NEG_INFINITY,
        |o| o.max = f64::INFINITY,
        |o| o.min = 3.0,
        |o| o.n = f64::NAN,
    ];
    for (i, damage) in damaged.iter().enumerate() {
        let mut bad = good;
        damage(&mut bad);
        assert!(!bad.is_valid(), "damage {i}");
    }
}

/// An observer whose rows are all one value has no spread to read a share
/// from, and puts none of its weight below a point. That is river's
/// convention: the true share of rows all at 1 below 2 is 1.
#[test]
fn an_observer_without_spread_has_no_share_below_a_point() {
    let mut o = GaussianObs::default();
    o.update(1.0, 1.0);
    o.update(1.0, 1.0);
    assert_eq!(o.cdf_w2(2.0, 2.0), 0.0);
}

/// Under Gini a split's merit is the fall in impurity, `1 − Σ p²`: from
/// 1/2 at four rows a class to 3/8 on each side of a 3 to 1 split.
#[test]
fn a_gini_merit_is_the_fall_in_impurity() {
    let merit = split_merit(
        &[4.0, 4.0],
        &[3.0, 1.0],
        &[1.0, 3.0],
        4.0,
        4.0,
        SplitCriterion::Gini,
    );
    assert_eq!(merit, 0.125);
}

/// Under Hellinger a split's merit is the distance between the two classes'
/// shares over the sides, `√Σ_side (√p(side | 0) − √p(side | 1))²`.
#[test]
fn a_hellinger_merit_is_the_distance_between_the_classes() {
    let merit = split_merit(
        &[8.0, 4.0],
        &[6.0, 1.0],
        &[2.0, 3.0],
        7.0,
        5.0,
        SplitCriterion::Hellinger,
    );
    let left = (6.0_f64 / 8.0).sqrt() - (1.0_f64 / 4.0).sqrt();
    let right = (2.0_f64 / 8.0).sqrt() - (3.0_f64 / 4.0).sqrt();
    assert!(
        (merit - (left * left + right * right).sqrt()).abs() < 1e-15,
        "{merit}"
    );
    // A class with no row on either side has no shares to part.
    let one = split_merit(
        &[0.0, 4.0],
        &[0.0, 1.0],
        &[0.0, 3.0],
        1.0,
        3.0,
        SplitCriterion::Hellinger,
    );
    assert_eq!(one, 0.0);
}

/// The split tests go by their words, and no other word is one.
#[test]
fn a_split_test_goes_by_its_word() {
    for (test, word) in [
        (SplitTest::ClassMeans, "class_means"),
        (SplitTest::Hoeffding, "hoeffding"),
    ] {
        assert_eq!(test.name(), word);
        assert_eq!(SplitTest::parse(word), Ok(test));
    }
    assert!(SplitTest::parse("class means").is_err());
}

/// A feature's observers pooled over the classes hold the moments of all
/// their rows, and their spread is read with `W − W2 / W` as its denominator.
#[test]
fn pooled_observers_hold_the_moments_of_all_their_rows() {
    let mut s = 0x1234_u64;
    let mut obs = vec![GaussianObs::default(); 4];
    let mut rows = Vec::new();
    let mut w2 = 0.0;
    for i in 0..60 {
        // The third class sees nothing.
        let c = [0, 1, 3][i % 3];
        let x = uniform(&mut s) * 8.0 + 3.0 * c as f64;
        let w = uniform(&mut s) * 2.0 + 0.1;
        obs[c].update(x, w);
        rows.push((x, w));
        w2 += w * w;
    }
    let n: f64 = rows.iter().map(|r| r.1).sum();
    let mean: f64 = rows.iter().map(|r| r.0 * r.1).sum::<f64>() / n;
    let squares: f64 = rows.iter().map(|r| r.1 * (r.0 - mean) * (r.0 - mean)).sum();
    let near = |got: f64, want: f64| (got - want).abs() <= 1e-12 * want.abs();
    let got = split::pooled_obs(&obs);
    assert!(
        near(got.0, n) && near(got.1, mean) && near(got.2, squares),
        "{got:?} against {n} {mean} {squares}"
    );
    let sd = (squares / (n - w2 / n)).sqrt();
    let got = split::pooled_mean_sd(&obs, w2).expect("a spread");
    assert!(near(got.0, mean) && near(got.1, sd), "{got:?}");
    assert_eq!(split::pooled_mean_sd(&obs, 0.0), None, "no squared weights");
    assert_eq!(split::pooled_mean_sd(&[], 1.0), None, "no rows");
    let mut same = GaussianObs::default();
    same.update(2.0, 1.0);
    same.update(2.0, 1.0);
    assert_eq!(split::pooled_mean_sd(&[same], 2.0), None, "no spread");
    let one = GaussianObs {
        n: 1.0,
        s: 1.0,
        ..Default::default()
    };
    assert_eq!(
        split::pooled_mean_sd(&[one], 1.0 - f64::EPSILON),
        None,
        "a denominator at the rounding"
    );
    // The rounding is of the weight: at 4 the denominator `4 ε` is under
    // it, `16 ε`.
    let four = GaussianObs { n: 4.0, ..one };
    assert_eq!(
        split::pooled_mean_sd(&[four], 16.0 * (1.0 - f64::EPSILON)),
        None
    );
}

/// The clip's half-width over `n` rows is the Student quantile at `Φ(4)` on
/// `n − 1` degrees of freedom, by the Cornish-Fisher series (Abramowitz and
/// Stegun 26.7.5), times `√(1 + 1/n)` for a new row, and at most 8. Three
/// rows or fewer, or no count, give none.
#[test]
fn the_clips_half_width_is_the_prediction_quantile() {
    let z = 4.0_f64;
    let terms = [
        (z.powi(3) + z) / 4.0,
        (5.0 * z.powi(5) + 16.0 * z.powi(3) + 3.0 * z) / 96.0,
        (3.0 * z.powi(7) + 19.0 * z.powi(5) + 17.0 * z.powi(3) - 15.0 * z) / 384.0,
        (79.0 * z.powi(9) + 776.0 * z.powi(7) + 1482.0 * z.powi(5)
            - 1920.0 * z.powi(3)
            - 945.0 * z)
            / 92_160.0,
    ];
    for n in [4.0_f64, 7.0, 12.0, 30.0, 100.0, 1e4] {
        let nu = n - 1.0;
        let t: f64 = z + terms
            .iter()
            .zip(1..)
            .map(|(g, i)| g / nu.powi(i))
            .sum::<f64>();
        let want = (t * (1.0 + 1.0 / n).sqrt()).min(8.0);
        let got = split::clip_span_sd(n).expect("a width");
        assert!((got - want).abs() < 1e-12 * want, "{n}: {got} {want}");
    }
    for n in [0.0, 3.0, f64::INFINITY, f64::NAN] {
        assert_eq!(split::clip_span_sd(n), None, "{n}");
    }
}

/// A pooled mean past the number range has no spread to clip by.
#[test]
fn a_pooled_mean_past_the_range_has_no_spread() {
    let far = GaussianObs {
        n: 2.0,
        mean: f64::INFINITY,
        s: 1.0,
        ..Default::default()
    };
    assert_eq!(split::pooled_mean_sd(&[far], 2.0), None);
}

/// A value is clipped to the pooled mean plus or minus `span_sd` pooled
/// standard deviations, and left as it is inside that or before a second
/// class has a row. A row's plan clips as the plain clip does, over two to
/// five classes.
#[test]
fn a_value_is_clipped_to_the_pooled_span() {
    let mut s = 0x77_u64;
    for classes in [1_usize, 2, 3, 4, 5] {
        // Every other class of twice as many stays unseen.
        let mut obs = vec![GaussianObs::default(); 2 * classes];
        let (mut rows, mut w2) = (Vec::new(), 0.0);
        for i in 0..40 * classes {
            let c = i % classes;
            let x = uniform(&mut s) * 4.0 + 5.0 * c as f64 + 2.0;
            let w = uniform(&mut s) + 0.5;
            obs[2 * c + 1].update(x, w);
            rows.push((x, w));
            w2 += w * w;
        }
        let n: f64 = rows.iter().map(|r| r.1).sum();
        let mean: f64 = rows.iter().map(|r| r.0 * r.1).sum::<f64>() / n;
        let squares: f64 = rows.iter().map(|r| r.1 * (r.0 - mean) * (r.0 - mean)).sum();
        let half = 1.5 * (squares / (n - w2 / n)).sqrt();
        let plan = split::PooledClipPlan::prepare(&obs, w2, 1.5);
        assert_eq!(plan.is_some(), classes > 1, "{classes}");
        // Without squared weights there is no spread to plan a clip by.
        assert!(split::PooledClipPlan::prepare(&obs, 0.0, 1.5).is_none());
        for (x, clipped) in [
            (mean, false),
            (mean + half * (1.0 - 1e-9), false),
            (mean - half * (1.0 - 1e-9), false),
            (mean + half * 1.01, true),
            (mean - half * 1.01, true),
            (mean + 1e9, true),
            (mean - 1e9, true),
        ] {
            let want = if clipped && classes > 1 {
                mean + half.copysign(x - mean)
            } else {
                x
            };
            let near = |got: f64| (got - want).abs() <= 1e-12 * half;
            let got = split::clip_to_pooled_span(&obs, w2, 1.5, x);
            assert!(near(got), "{classes} {x}: {got} {want}");
            if let Some(plan) = &plan {
                let got = plan.clip(&obs, x);
                assert!(near(got), "{classes} {x}: {got} {want}");
            }
        }
    }
}

/// An envelope that is a point at this rounding, or that has one end past the
/// number range, clips nothing.
#[test]
fn an_envelope_without_two_ends_clips_nothing() {
    for (mean, s, w2, span_sd) in [(1e20, 1.75, 2.0, 1.0), (1.7e308, 5e307, 4.0, 2e153)] {
        let o = GaussianObs {
            n: 2.0,
            mean,
            s,
            ..Default::default()
        };
        let obs = [o, o];
        assert_eq!(split::clip_to_pooled_span(&obs, w2, span_sd, 0.0), 0.0);
        let plan = split::PooledClipPlan::prepare(&obs, w2, span_sd).expect("a plan");
        assert_eq!(plan.clip(&obs, 0.0), 0.0);
    }
}

/// A row's plan holds two or three seen classes in itself and reads more from
/// the observers, and it gives the plain clip's value to the bit, at the
/// envelope's ends and one step past them.
#[test]
fn a_clip_plan_is_the_plain_clip_to_the_bit() {
    let mut s = 0x5a_u64;
    for (classes, span_sd) in [(2_usize, 4.0), (2, 0.5), (3, 4.0), (3, 0.5), (4, 2.0)] {
        for trial in 0..40 {
            let mut obs = vec![GaussianObs::default(); classes + 1];
            let mut w2 = 0.0;
            for i in 0..12 * classes {
                let c = 1 + i % classes;
                let x = uniform(&mut s) * 7.0 - 3.0 + c as f64;
                let w = uniform(&mut s) + 0.2;
                obs[c].update(x, w);
                w2 += w * w;
            }
            let plan = split::PooledClipPlan::prepare(&obs, w2, span_sd).expect("a plan");
            let kind = match plan {
                split::PooledClipPlan::Clip2 { .. } => 2,
                split::PooledClipPlan::Clip3 { .. } => 3,
                split::PooledClipPlan::Generic { .. } => 4,
            };
            assert_eq!(kind, classes);
            let plain = |x| split::clip_to_pooled_span(&obs, w2, span_sd, x);
            let (lo, hi) = (plain(-1e9), plain(1e9));
            assert!(lo < hi);
            let mid = lo / 2.0 + hi / 2.0;
            for x in [
                lo,
                hi,
                lo.next_down(),
                hi.next_up(),
                mid,
                mid + 0.75 * (hi - mid),
                -1e9,
                1e9,
            ] {
                assert_eq!(
                    plan.clip(&obs, x).to_bits(),
                    plain(x).to_bits(),
                    "{classes} classes, trial {trial}, {x}"
                );
            }
        }
    }
}

/// There is no plan where the pooled variance's denominator is at the
/// rounding of the weight: of two classes of weight 2, at `4 ε` of 4, under
/// its `16 ε`.
#[test]
fn a_clip_plan_needs_a_denominator_above_the_rounding() {
    let two = GaussianObs {
        n: 2.0,
        mean: 1.0,
        s: 1.0,
        ..Default::default()
    };
    let w2 = 16.0 * (1.0 - f64::EPSILON);
    assert!(split::PooledClipPlan::prepare(&[two, two], w2, 4.0).is_none());
    // A small denominator well above the rounding has its plan.
    let one = GaussianObs { n: 1.0, ..two };
    assert!(split::PooledClipPlan::prepare(&[one, one], 2.0, 4.0).is_some());
    assert!(split::PooledClipPlan::prepare(&[one, one, one], 3.0, 4.0).is_some());
    let none = GaussianObs::default();
    assert!(
        split::PooledClipPlan::prepare(&[two, none, two, two], 36.0_f64.next_down(), 4.0).is_none()
    );
}

/// Per-class observers of weighted rows: `values[c]` are class `c`'s rows as
/// `(x, w)`, and the second vector holds each class's squared weights.
fn class_obs(values: &[Vec<(f64, f64)>]) -> (Vec<GaussianObs>, Vec<f64>) {
    values
        .iter()
        .map(|rows| {
            let mut o = GaussianObs::default();
            rows.iter().for_each(|&(x, w)| o.update(x, w));
            (o, rows.iter().map(|r| r.1 * r.1).sum::<f64>())
        })
        .unzip()
}

/// The class-means statistic is the one-way ANOVA F with each class's Kish
/// size `n_c = W² / W2` for its count and `W / W2` for its rows' weight. A
/// class with no row, or one alone, adds no degree of freedom for the spread.
#[test]
fn the_class_means_statistic_is_the_weighted_anova() {
    let mut s = 0x99_u64;
    let mut values: Vec<Vec<(f64, f64)>> = (0..3)
        .map(|c| {
            (0..6 + 5 * c)
                .map(|_| (uniform(&mut s) * 4.0 + c as f64, uniform(&mut s) + 0.3))
                .collect()
        })
        .collect();
    values.push(Vec::new());
    values.push(vec![(9.0, 2.0)]);
    let (mut counts, mut sizes, mut means, mut ss_w, mut d2) =
        (0, Vec::new(), Vec::new(), 0.0, 0.0);
    for rows in values.iter().filter(|r| !r.is_empty()) {
        let w: f64 = rows.iter().map(|r| r.1).sum();
        let w2: f64 = rows.iter().map(|r| r.1 * r.1).sum();
        let mean: f64 = rows.iter().map(|r| r.0 * r.1).sum::<f64>() / w;
        let squares: f64 = rows.iter().map(|r| r.1 * (r.0 - mean) * (r.0 - mean)).sum();
        counts += 1;
        sizes.push(w * w / w2);
        means.push(mean);
        ss_w += w / w2 * squares;
        if rows.len() > 1 {
            d2 += w * w / w2 - 1.0;
        }
    }
    let total: f64 = sizes.iter().sum();
    let grand: f64 = sizes.iter().zip(&means).map(|(n, m)| n * m).sum::<f64>() / total;
    let ss_b: f64 = sizes
        .iter()
        .zip(&means)
        .map(|(n, m)| n * (m - grand) * (m - grand))
        .sum();
    let d1 = (counts - 1) as f64;
    let want = (ss_b / d1) / (ss_w / d2);
    let (obs, w2) = class_obs(&values);
    let got = split::class_means_f_stat(&obs, &w2).expect("a statistic");
    let near = |got: f64, want: f64| (got - want).abs() <= 1e-12 * want.abs();
    assert!(near(got.0, want), "{} {want}", got.0);
    assert_eq!(got.1, d1);
    assert!(near(got.2, d2), "{} {d2}", got.2);
    // A class without weight, or whose squares a decay has taken to 0, is
    // left out.
    let (mut more, mut squares) = (obs.clone(), w2.clone());
    more.extend([
        GaussianObs::default(),
        GaussianObs {
            n: 1.0,
            mean: 50.0,
            ..Default::default()
        },
    ]);
    squares.extend([1.0, 0.0]);
    assert_eq!(split::class_means_f_stat(&more, &squares), Some(got));
}

/// A class whose effective size underflows to 0 leaves no statistic, and a
/// degree of freedom at the rounding of its class's weight counts for none:
/// `16 ε` of a weight of 4.
#[test]
fn the_class_means_statistic_stops_at_the_rounding() {
    let class = |n, mean| GaussianObs {
        n,
        mean,
        s: 1.0,
        ..Default::default()
    };
    let pair = [class(2.0, 0.0), class(2.0, 1.0)];
    assert!(split::class_means_f_stat(&pair, &[2.0, 2.0]).is_some());
    let gone = [pair[0], pair[1], class(1e-200, 0.0)];
    assert_eq!(split::class_means_f_stat(&gone, &[2.0, 2.0, 1.0]), None);
    let single = [class(4.0, 0.0), class(4.0, 1.0)];
    let w2 = 16.0 - 64.0 * f64::EPSILON;
    assert_eq!(split::class_means_f_stat(&single, &[w2, w2]), None);
    // One class has no other to differ from, whatever its spread.
    let flat = GaussianObs { s: 0.0, ..pair[0] };
    assert_eq!(split::class_means_f_stat(&[flat], &[2.0]), None);
    // A spread past the number range.
    let wide = GaussianObs {
        s: 1e308,
        ..pair[0]
    };
    assert_eq!(split::class_means_f_stat(&[wide, wide], &[2.0, 2.0]), None);
}

/// Without spread inside the classes the statistic is infinite where the means
/// differ and 0 where they do not; one class, or single rows alone, give none.
#[test]
fn the_class_means_statistic_without_spread_or_rows() {
    let stat = |values: &[Vec<(f64, f64)>]| {
        let (obs, w2) = class_obs(values);
        split::class_means_f_stat(&obs, &w2)
    };
    let two = |x: f64| vec![(x, 1.0), (x, 1.0)];
    assert_eq!(stat(&[two(1.0), two(2.0)]), Some((f64::INFINITY, 1.0, 2.0)));
    assert_eq!(stat(&[two(1.0), two(1.0)]), Some((0.0, 1.0, 2.0)));
    let spread = vec![(0.0, 1.0), (2.0, 1.0)];
    assert_eq!(
        stat(&[spread.clone(), spread.clone()]),
        Some((0.0, 1.0, 2.0))
    );
    assert_eq!(stat(std::slice::from_ref(&spread)), None, "one class");
    assert_eq!(stat(&[spread, Vec::new()]), None, "one class seen");
    assert_eq!(
        stat(&[vec![(0.0, 1.0)], vec![(1.0, 1.0)]]),
        None,
        "single rows"
    );
    // Means further apart than the number range are infinitely far.
    let far = |x: f64| vec![(x, 1.0), (x, 1.0)];
    assert_eq!(
        stat(&[far(1.7e308), far(-1.7e308)]),
        Some((f64::INFINITY, 1.0, 2.0))
    );
    let wide = |x: f64| vec![(x - 1e150, 1.0), (x + 1e150, 1.0)];
    assert_eq!(
        stat(&[wide(1e160), wide(-1e160)]),
        Some((f64::INFINITY, 1.0, 2.0)),
        "with spread inside them"
    );
}

/// The class means pass where the F test's tail, times the number of
/// features, is below `delta`.
#[test]
fn the_class_means_pass_below_the_shared_level() {
    let values = [
        vec![(0.0, 1.0), (1.0, 1.0), (2.0, 1.0)],
        vec![(2.0, 1.0), (3.0, 1.0), (4.0, 1.0)],
    ];
    let (obs, w2) = class_obs(&values);
    // F = 6 on 1 and 4 degrees of freedom.
    let p = crate::special::f_sf(6.0, 1.0, 4.0);
    assert!(split::anova_passes(&obs, &w2, p * 3.0 * (1.0 + 1e-9), 3));
    assert!(!split::anova_passes(&obs, &w2, p * 3.0 * (1.0 - 1e-9), 3));
    assert!(split::anova_passes(&obs, &w2, p * (1.0 + 1e-9), 0));
    assert!(!split::anova_passes(&obs, &w2, p, 1), "the level itself");
    assert!(
        !split::anova_passes(&obs[..1], &w2[..1], 1.0, 1),
        "one class"
    );
    let same = [vec![(1.0, 1.0); 2], vec![(1.0, 1.0); 2]];
    let (obs, w2) = class_obs(&same);
    assert!(!split::anova_passes(&obs, &w2, 1.0, 1), "a statistic of 0");
    let apart = [vec![(1.0, 1.0); 2], vec![(2.0, 1.0); 2]];
    let (obs, w2) = class_obs(&apart);
    assert!(split::anova_passes(&obs, &w2, 1e-12, 1000));
}

/// Hoeffding's range is the criterion's largest merit.
#[test]
fn a_split_criterions_range_is_its_largest_merit() {
    use split::split_range;
    for (classes, c) in [(1_usize, 2.0_f64), (2, 2.0), (5, 5.0)] {
        for (river, legacy) in [(false, false), (true, false), (false, true)] {
            let gini = if river || legacy { 1.0 } else { 1.0 - 1.0 / c };
            assert_eq!(
                split_range(SplitCriterion::Gini, classes, river, legacy),
                gini
            );
            let bits = split_range(SplitCriterion::InfoGain, classes, river, legacy);
            assert!((bits - c.log2()).abs() < 1e-15, "{bits} {c}");
            let hellinger = if river { 1.0 } else { 2.0_f64.sqrt() };
            assert_eq!(
                split_range(SplitCriterion::Hellinger, classes, river, legacy),
                hellinger
            );
        }
    }
}

/// A leaf splits where its best merit beats no split (the bound, or the class
/// means' test) and beats a runner-up that itself beats no split, by the bound
/// or in a tie (`eps < tau`).
#[test]
fn a_split_beats_no_split_and_the_runner_up() {
    // (best, second, eps, tau, best's test, second's test, split)
    let now = |b, s, eps, tau, a, a2| split::should_split(b, s, eps, tau, true, false, a, a2);
    assert!(now(0.5, None, 0.25, 0.05, false, false));
    assert!(!now(0.25, None, 0.25, 0.05, false, false), "at the bound");
    assert!(now(0.2, None, 0.25, 0.05, true, false), "by the test");
    assert!(!now(0.0, None, 0.25, 0.05, true, false), "no merit");
    assert!(!now(0.2, None, 0.25, 0.05, false, true));
    assert!(now(0.75, Some(0.25), 0.25, 0.05, false, false));
    assert!(
        !now(0.75, Some(0.5), 0.25, 0.05, false, false),
        "by the bound"
    );
    assert!(now(0.75, Some(0.7), 0.25, 0.3, false, false), "a tie");
    assert!(!now(0.75, Some(0.7), 0.25, 0.25, false, false));
    // A runner-up that does not beat no split is no rival.
    assert!(now(0.3, Some(0.25), 0.25, 0.05, false, false));
    assert!(!now(0.3, Some(0.25), 0.25, 0.05, false, true));
    assert!(now(0.3, Some(0.0), 0.25, 0.05, false, true));
    assert!(
        now(0.2, Some(0.0), 0.25, 0.05, true, true),
        "no merit at all"
    );
    // The rule of 2.1.0: a runner-up with any merit is a rival, and without
    // one the best must pass the bound.
    let old = |b, s| split::should_split(b, s, 0.25, 0.05, true, true, true, true);
    assert!(old(0.75, Some(0.25)));
    assert!(!old(0.75, Some(0.5)));
    assert!(!split::should_split(
        0.75,
        Some(0.7),
        0.25,
        0.25,
        true,
        true,
        false,
        false
    ));
    assert!(old(0.3, Some(0.0)));
    assert!(!old(0.25, Some(0.0)));
    assert!(!old(0.2, None));
    assert!(split::should_split(
        0.75,
        Some(0.7),
        0.25,
        0.3,
        true,
        true,
        false,
        false
    ));
    // River's rule has no comparison with no split.
    let river = |b, s, tau| split::should_split(b, s, 0.25, tau, false, false, false, false);
    assert!(river(0.0, None, 0.05));
    assert!(river(0.75, Some(0.25), 0.05));
    assert!(!river(0.75, Some(0.5), 0.05));
    assert!(river(0.75, Some(0.7), 0.3));
    assert!(!river(0.75, Some(0.7), 0.25));
}

/// Under the pre-prune a feature's cuts lie within the pooled mean ± 3 pooled
/// standard deviations, inside its observed range; where that leaves no span,
/// and in river's mode, they lie over the whole range.
#[test]
fn a_features_cuts_lie_within_three_pooled_deviations() {
    let (obs, w2) = class_obs(&[vec![(0.0, 1.0), (2.0, 1.0)], vec![(4.0, 1.0), (6.0, 1.0)]]);
    // Mean 3, squares 20, over `4 − 4/4`.
    let half = 3.0 * (20.0_f64 / 3.0).sqrt();
    let near = |got: (f64, f64), want: (f64, f64)| {
        assert!(
            (got.0 - want.0).abs() < 1e-12 && (got.1 - want.1).abs() < 1e-12,
            "{got:?} {want:?}"
        );
    };
    let cuts = |lo, hi| split::cut_bounds(&obs, &w2, lo, hi, true);
    near(cuts(-100.0, 100.0), (3.0 - half, 3.0 + half));
    near(cuts(0.0, 100.0), (0.0, 3.0 + half));
    near(cuts(-100.0, 6.0), (3.0 - half, 6.0));
    assert_eq!(cuts(20.0, 21.0), (20.0, 21.0), "a range past the span");
    assert_eq!(
        split::cut_bounds(&obs, &w2, -100.0, 100.0, false),
        (-100.0, 100.0)
    );
    // A class with no row adds no squares to the spread's denominator.
    let mut with_unseen = obs.clone();
    with_unseen.push(GaussianObs::default());
    let squares = [w2[0], w2[1], 1.0];
    near(
        split::cut_bounds(&with_unseen, &squares, -100.0, 100.0, true),
        (3.0 - half, 3.0 + half),
    );
    // A span that is a point at this rounding.
    let at = GaussianObs {
        n: 2.0,
        mean: 1e20,
        s: 1.5,
        ..Default::default()
    };
    assert_eq!(
        split::cut_bounds(&[at, at], &[1.0, 1.0], 0.0, 2e20, true),
        (0.0, 2e20)
    );
}

/// A value well inside its plan's envelope is kept without the exact clamp,
/// and one outside takes it.
#[test]
fn a_clip_plan_takes_the_exact_clamp_only_past_its_bound() {
    let cold = || switches::COLD_CLIPS.with(std::cell::Cell::get);
    for classes in [2_usize, 3] {
        let (obs, w2) = class_obs(&vec![vec![(0.0, 1.0), (2.0, 1.0)]; classes]);
        let w2: f64 = w2.iter().sum();
        let plan = split::PooledClipPlan::prepare(&obs, w2, 4.0).expect("a plan");
        let was = cold();
        assert_eq!(plan.clip(&obs, 3.0), 3.0);
        assert_eq!(cold(), was, "{classes}");
        assert!(plan.clip(&obs, 100.0) < 10.0);
        assert_eq!(cold(), was + 1, "{classes}");
    }
}
