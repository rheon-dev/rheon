//! Core state fixture case for the opt-in two-part (spike-and-slab) Bernoulli
//! prior (`nb_prior = TwoPart`, `nb_prior_odds = Some(1.5)`) on
//! `HoeffdingTreeClassifier`. Kept apart from `cases/mod.rs` to hold that file
//! under the repository's source-size cap.

use super::*;

pub(super) fn case() -> Case {
    Case {
        name: "hoeffding_tree_classifier_two_part",
        variant: "HoeffdingTreeClassifier",
        build: || {
            Box::new(Sparse(
                HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
                    n_features: 3,
                    nb_prior: rheon_core::NbPrior::TwoPart,
                    nb_prior_odds: Some(1.5),
                    ..hoeffding_tree_classifier_cfg(None)
                })
                .unwrap(),
            ))
        },
        restore: restore_sparse,
        n_features: 3,
        targets: Targets::Class(3),
        before: 200,
    }
}

/// Core state fixture case freezing `split_test = SplitTest::Hoeffding` on
/// `HoeffdingTreeClassifier` (review 2026-12-11, TREE-04), so both variants
/// (`class_means` and `hoeffding`) are frozen in schema 74.
pub(super) fn hoeffding_case() -> Case {
    Case {
        name: "hoeffding_tree_classifier_hoeffding",
        variant: "HoeffdingTreeClassifier",
        build: || {
            Box::new(Model(
                HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
                    split_test: rheon_core::SplitTest::Hoeffding,
                    ..hoeffding_tree_classifier_cfg(None)
                })
                .unwrap(),
            ))
        },
        restore: |s| {
            HoeffdingTreeClassifier::restore(s)
                .map(|m| Box::new(Model(m)) as Box<dyn Run>)
                .map_err(|e| e.to_string())
        },
        n_features: K,
        targets: Targets::Class(3),
        before: 200,
    }
}
