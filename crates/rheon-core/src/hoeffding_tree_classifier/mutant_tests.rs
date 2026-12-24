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
