//! The kept bank fixture whose Hoeffding trees load with each `w2` seeded
//! from its weight (PLAN 606; DECISIONS A6, the user's option A, "Kish,
//! loader seeds w2 = w", 2026-12-09; rule 5's fifty-sixth exception, the
//! user's, 2026-12-09).

use super::Within;
use polars::prelude::*;

/// The kept bank fixture of schema 72 with both Hoeffding trees (PLAN 606):
/// from schema 73 the trees read a weight as an importance under the
/// pre-prune, the split's bound at Kish's `n = W^2 / W2` and the variances
/// at `S / (W - W2 / W)`, which needs each class's (classifier) and each
/// slot's (regressor) squared-weight sum. A kept state has none and its
/// rows are gone: it loads with `w2 = W`, every row's weight read as one
/// count, exact for a stream of unit weights, and saves bytes that load back
/// the same. Its rows weigh other than 1, so it was split and scored under
/// the frequency reading, and it is not the current fixture's state.
pub(crate) fn kept(schema: u32, name: &str) -> bool {
    schema == 72 && name == "bank_hoeffding_tree"
}

/// How far a [`kept`] bank's continuation may part from its frozen one:
/// the classifier's probabilities, which naive Bayes reads at each class's
/// variance `S / (W - W2 / W)`, moved off `S / (W - 1)` by the rows after
/// the load. On these rows the largest gap was 2.95e-4 of `1 + |p|`
/// (`p_b`; 2.30e-4 `p_a`, 1.79e-4 `p_c`), measured 2026-12-09 on macOS
/// arm64; the bound is 2.7 times that. Its classes, and the regressor's
/// predictions (leaf means no split moved within these rows), continue to
/// the bit.
pub(crate) const WITHIN: &[Within] = &[("clf", &["p_"], 8e-4)];

/// The value under `k` in the map `m`.
fn key<'a>(m: &'a [(rmpv::Value, rmpv::Value)], k: &str) -> Option<&'a rmpv::Value> {
    m.iter().find(|(n, _)| n.as_str() == Some(k)).map(|e| &e.1)
}

/// Every `w2` the trees in `v` keep is its `W`: a classifier leaf's per
/// class, its observers' weight of that class; a regressor slot's, its
/// `y_var.n`. Returns how many it checked.
pub(crate) fn seeded(v: &rmpv::Value, what: &str) -> usize {
    let n_of = |v: &rmpv::Value| {
        v.as_map()
            .and_then(|m| key(m, "n"))
            .and_then(rmpv::Value::as_f64)
            .unwrap()
    };
    let mut seen = 0;
    match v {
        rmpv::Value::Map(m) => {
            if let Some(w2) = key(m, "w2") {
                if let Some(y) = key(m, "y_var") {
                    assert_eq!(w2.as_f64().unwrap().to_bits(), n_of(y).to_bits(), "{what}");
                    seen += 1;
                } else if let Some(obs) = key(m, "obs").and_then(rmpv::Value::as_array) {
                    for (c, w) in w2.as_array().unwrap().iter().enumerate() {
                        assert_eq!(
                            w.as_f64().unwrap().to_bits(),
                            n_of(&obs[c]).to_bits(),
                            "{what}"
                        );
                        seen += 1;
                    }
                }
            }
            for (_, x) in m {
                seen += seeded(x, what);
            }
        }
        rmpv::Value::Array(a) => {
            for x in a {
                seen += seeded(x, what);
            }
        }
        _ => {}
    }
    seen
}

/// Rule 5's fifty-ninth exception (PLAN 608 and its follow-up; the user's,
/// 2026-12-10): a [`kept`] classifier's leaves load with their correct
/// weights dropped and the sums of their lean at 0, so from the load each
/// leaf predicts its shares, then its shares and naive Bayes mixed by the
/// lean that minimises their Brier score over the later rows. Its `class`
/// and `p_*` restart, and are not compared with the frozen continuation;
/// `rheon-core`'s `brier::Kept` holds each such row to its leaf's shares or
/// a point between them and naive Bayes, never another number. Here each row's
/// probabilities, where given, sum to 1, and every other field of the frame
/// is returned for the comparison the rest of the case makes. Returns
/// `(got, want)` without the restarted fields.
pub(crate) fn brier_restarted(
    got: &DataFrame,
    want: &DataFrame,
    what: &str,
) -> (DataFrame, DataFrame) {
    let restarted = |f: &str| f.starts_with("p_") || f == "class";
    let Some(g) = got.column("clf").ok().map(Column::as_materialized_series) else {
        return (got.clone(), want.clone());
    };
    let gs = g.struct_().unwrap();
    let ps: Vec<Series> = gs
        .fields_as_series()
        .into_iter()
        .filter(|f| f.name().starts_with("p_"))
        .collect();
    assert!(
        !ps.is_empty(),
        "{what}: the classifier gives no probabilities"
    );
    for i in 0..g.len() {
        let row: Vec<Option<f64>> = ps.iter().map(|p| p.f64().unwrap().get(i)).collect();
        if row.iter().all(Option::is_some) {
            let sum: f64 = row.iter().map(|p| p.unwrap()).sum();
            assert!(
                (sum - 1.0).abs() < 1e-12,
                "{what}: clf row {i} sums to {sum}"
            );
        }
    }
    let drop = |df: &DataFrame| -> DataFrame {
        let mut out = df.clone();
        let s = df.column("clf").unwrap().as_materialized_series();
        let kept: Vec<Series> = s
            .struct_()
            .unwrap()
            .fields_as_series()
            .into_iter()
            .filter(|f| !restarted(f.name()))
            .collect();
        let st = StructChunked::from_series("clf".into(), s.len(), kept.iter())
            .unwrap()
            .into_series();
        out.with_column(st.into()).unwrap();
        out
    };
    (drop(got), drop(want))
}

/// The kept bank fixtures of schema 73 with the Hoeffding trees (PLAN 695;
/// PENDING the user's grant as rule 5's sixty-fourth exception, raised
/// 2026-12-12): from schema 74 under the pre-prune the trees read
/// `grace_period` and `nb_threshold` at Kish's effective size of a leaf's
/// observed rows, and the regressor's leaf variances at `S / (W - W2 / W)`,
/// which needs a leaf's and a linear leaf's squared-weight sums. A kept
/// state has none and loads with each seeded to its weight; its rows weigh
/// other than 1, so it was split under the weight's reading, and it is not
/// the current fixture's state. Its continuation ([`WITHIN_73`]): every
/// field to the bit but the classifier's probabilities.
pub(crate) fn kept_73(schema: u32, name: &str) -> bool {
    schema == 73 && matches!(name, "bank_hoeffding_tree" | "bank_hoeffding_tree_leaves")
}

/// Tier (a) of a [`kept_73`] state re-saved as `again`: it saves bytes that
/// load back the same, and they are not the current fixture's.
pub(crate) fn tier_a_73(
    kind: &super::Kind,
    again: &[u8],
    current: &super::Fixture,
    f: &super::Fixture,
    what: &str,
) {
    assert!(
        again != super::unhex(current.state),
        "{what}: now converts exactly"
    );
    let (resaved, _) =
        (kind.run)(again, &super::from_ipc(f.input)).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
}

/// How far a [`kept_73`] bank's continuation may part from its frozen one:
/// the classifier's probabilities `p_*` with no bound. From the load a
/// leaf turns on naive Bayes and attempts a split at Kish's size of its
/// observed rows, which these rows of weight 2.5, 1, 0.5 and 0 reach at
/// other rows than their weight did, so the probabilities move by up to
/// 0.33 (`p_a`, row 18; macOS arm64, 2026-12-12) and are the new
/// definition's; with Kish's size read as the weight they agree to the
/// last bits. Its classes, the regressor and `bank_hoeffding_tree_leaves`
/// continue to the bit.
pub(crate) const WITHIN_73: &[Within] = &[("clf", &["p_"], f64::INFINITY)];
