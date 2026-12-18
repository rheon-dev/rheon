//! The Hoeffding trees' kept states under the importance reading of a
//! weight: a part of `state_fixtures.rs`, kept apart to hold that file
//! under the repository's size cap for a source file.

use super::*;

/// The Hoeffding trees' cases of schema 72 (PLAN 606, DECISIONS A6; the
/// user adopted option A, "Kish, loader seeds w2 = w", 2026-12-09; rule 5's
/// fifty-sixth exception, the user's, 2026-12-09): from
/// schema 73 the trees read a weight as an importance under the pre-prune,
/// the split's bound at Kish's `n = W^2 / W2` and the variances at `S / (W -
/// W2 / W)`, which needs each class's (classifier) and each slot's
/// (regressor) squared-weight sum. A kept state has none and its rows are
/// gone: it loads with `w2 = W`, every row's weight read as one count,
/// exact for a stream of unit weights. These cases' rows weigh 2.5, 1, 0.5
/// and 0, so the rows before the save were split and scored under the
/// frequency reading, and the current fixture's state, under Kish's from
/// the first row, is another: a kept state is held to loading, to each
/// `w2` being its `W`, to saving bytes that load back the same, to
/// `weight_sum` to the bit, and to its continuation within the bound
/// beside it, by [`agree`]'s measure (relative to `1 + |pred|`).
///
/// The classifiers' naive Bayes reads each class's variance at `S / (W -
/// W2 / W)`, which the rows after the load move off `S / (W - 1)`: on these
/// rows the largest gap was 2.1e-6 (`hoeffding_tree_classifier`, 21 of 64
/// numbers) and 1.09e-4 (`_capped`, 3 of 64), no class flipped, measured
/// 2026-12-09 on macOS arm64; the bound is 2.8 times the larger. The
/// regressors predict leaf means, which no split moved within these rows:
/// they continue to the bit. `hoeffding_tree_classifier_sparse` is 2.1.0's
/// own file of that case, kept since task 793 under the classifiers' bound
/// (and the fifty-ninth exception's mixture, `brier`).
pub(super) const W2_SEEDED: &[(&str, f64)] = &[
    ("hoeffding_tree_classifier", 3e-4),
    ("hoeffding_tree_classifier_capped", 3e-4),
    ("hoeffding_tree_classifier_sparse", 3e-4),
    ("hoeffding_tree_regressor", 0.0),
    ("hoeffding_tree_regressor_capped", 0.0),
];

/// The [`W2_SEEDED`] case `name`'s bound, if it is one.
pub(super) fn w2_seeded_bound(name: &str) -> Option<f64> {
    W2_SEEDED.iter().find(|(n, _)| *n == name).map(|&(_, b)| b)
}

/// Every `w2` a tree's state keeps is its `W` ([`W2_SEEDED`]): a leaf's per
/// class, its observers' weight of that class; a slot's, its `y_var.n`.
/// Returns how many it checked.
pub(super) fn w2_seeded_rule(v: &rmpv::Value, what: &str) -> usize {
    let mut seen = 0;
    match v {
        rmpv::Value::Map(m) => {
            let get = |k: &str| {
                m.iter()
                    .find(|(key, _)| key.as_str() == Some(k))
                    .map(|e| &e.1)
            };
            if let Some(w2) = get("w2") {
                if let Some(y) = get("y_var") {
                    let n = at(y, &["n"]).and_then(rmpv::Value::as_f64).unwrap();
                    assert_eq!(
                        w2.as_f64().unwrap().to_bits(),
                        n.to_bits(),
                        "{what}: a slot"
                    );
                    seen += 1;
                } else if let Some(obs) = get("obs").and_then(rmpv::Value::as_array) {
                    for (c, w) in w2.as_array().unwrap().iter().enumerate() {
                        let n = at(&obs[c], &["n"]).and_then(rmpv::Value::as_f64).unwrap();
                        assert_eq!(w.as_f64().unwrap().to_bits(), n.to_bits(), "{what}: a leaf");
                        seen += 1;
                    }
                }
            }
            for (_, x) in m {
                seen += w2_seeded_rule(x, what);
            }
        }
        rmpv::Value::Array(a) => {
            for x in a {
                seen += w2_seeded_rule(x, what);
            }
        }
        _ => {}
    }
    seen
}

/// Whether any map in `v` keeps observers (a non-null `obs`).
pub(super) fn holds_observers(v: &rmpv::Value) -> bool {
    match v {
        rmpv::Value::Map(m) => m
            .iter()
            .any(|(k, x)| (k.as_str() == Some("obs") && !x.is_nil()) || holds_observers(x)),
        rmpv::Value::Array(a) => a.iter().any(holds_observers),
        _ => false,
    }
}

/// The Hoeffding trees' cases of schema 73 (PLAN 695; rule 5's sixty-fourth
/// exception, the user's, 2026-12-12): from schema
/// 74 under `merit_preprune` the trees read `grace_period` (and the
/// classifier's `nb_threshold`) at Kish's effective size of each leaf's
/// observed rows, `W^2 / sum w^2`, not their weight `W`; the regressor's
/// leaf variances (`predict_scales`, a linear leaf's residual scale) at the
/// reliability form `S / (W - sum w^2 / W)`, which needs a leaf's and a
/// linear leaf's squared-weight sums (`stats_w2`, `resid_w2`). A kept state
/// has none and its rows are gone: it loads with each seeded to its `W`, and
/// `last_split_attempt` moved onto the observed rows' weight. These cases'
/// rows weigh 2.5, 1, 0.5 and 0, so the rows before the save were split
/// under the weight's reading, and the current fixture's state, under
/// Kish's from the first row, is another: a kept state is held to loading,
/// to saving bytes that load back the same, and to its continuation to the
/// bit (every output of these rows; measured on macOS arm64, 2026-12-12),
/// not to the current fixture's bytes.
const KISH_73: &[&str] = &[
    "hoeffding_tree_classifier",
    "hoeffding_tree_classifier_capped",
    "hoeffding_tree_classifier_sparse",
    "hoeffding_tree_regressor",
    "hoeffding_tree_regressor_capped",
    "hoeffding_tree_regressor_linear",
    "hoeffding_tree_regressor_perceptron",
];

/// Whether `name` of schema `schema` is a [`KISH_73`] kept case.
pub(super) fn kept_73(schema: u32, name: &str) -> bool {
    schema == 73 && KISH_73.contains(&name)
}

/// Tier (a) of a [`KISH_73`] state re-saved as `saved`: it loads back the
/// same, and is not the current fixture's state.
pub(super) fn tier_a(case: &Case, saved: &[u8], current: &[u8], what: &str) {
    let again = load(case, saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
    assert!(saved != current, "{what}: now converts exactly");
}
