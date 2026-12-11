//! The classifiers' kept states under the adaptive leaf's Brier switch: a
//! part of `state_fixtures.rs`, kept apart to hold that file under the
//! repository's size cap for a source file.

use super::*;
use crate::cases::{Row, Run};

/// The classifiers' cases of schema 72 under the adaptive leaf's Brier
/// switch (PLAN 608; rule 5's fifty-ninth exception, the user's,
/// 2026-12-10): from schema 73 the pre-prune's adaptive leaf predicts with
/// naive Bayes once its Brier score is below the majority shares', where 72
/// compared their correct weights. A kept leaf's correct weights are not
/// read again and its Brier sums start at 0, so after the load each row
/// reads either its leaf's majority shares (to the bit: the same state run
/// under `leaf_prediction = "majority"` gives them) or naive Bayes as the
/// kept state read it (within its `W2_SEEDED` bound), never another
/// number; `weight_sum` goes on to the bit.
pub(super) const RESTARTED: &[&str] = &[
    "hoeffding_tree_classifier",
    "hoeffding_tree_classifier_capped",
];

/// A classifier state's bytes with its leaf prediction set to the majority
/// shares ([`RESTARTED`]).
pub(super) fn as_majority(bytes: &[u8]) -> Vec<u8> {
    let mut v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    fn set(v: &mut rmpv::Value, path: &[&str], to: rmpv::Value) {
        let rmpv::Value::Map(m) = v else {
            panic!("not a map at {path:?}")
        };
        let slot = m
            .iter_mut()
            .find(|(k, _)| k.as_str() == Some(path[0]))
            .map(|(_, x)| x)
            .unwrap_or_else(|| panic!("no {}", path[0]));
        if path.len() == 1 {
            *slot = to;
        } else {
            set(slot, &path[1..], to);
        }
    }
    set(
        &mut v,
        &["model", "HoeffdingTreeClassifier", "cfg", "leaf_prediction"],
        rmpv::Value::from("majority"),
    );
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &v).unwrap();
    out
}

/// A [`RESTARTED`] case's continuation: the same state under the majority
/// leaf beside it, and how many rows read each of the two predictions.
pub(super) struct Kept {
    shares: Box<dyn Run>,
    bound: Option<f64>,
    shares_rows: usize,
    nb_rows: usize,
}

impl Kept {
    /// The check for fixture `f` of `schema`, if it is a [`RESTARTED`] case.
    pub(super) fn of(schema: u32, f: &Fixture, case: &Case, what: &str) -> Option<Self> {
        (schema == 72 && RESTARTED.contains(&f.name)).then(|| Self {
            shares: load(case, &as_majority(&f.bytes())).unwrap_or_else(|e| panic!("{what}: {e}")),
            bound: w2_seeded_bound(f.name),
            shares_rows: 0,
            nb_rows: 0,
        })
    }

    /// One continued row: `got` from the kept state, `want` the frozen
    /// one. `weight_sum` goes on to the bit; the row is the leaf's shares
    /// to the bit or naive Bayes within the case's `W2_SEEDED` bound.
    pub(super) fn row(&mut self, got: &Out, row: &Row, want: &Out, what: &str) {
        let shares = self.shares.step(row);
        assert_eq!(
            got.n_eff.to_bits(),
            want.n_eff.to_bits(),
            "{what}: weight_sum"
        );
        let bits = |o: &Out| o.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        if bits(got) == bits(&shares) {
            self.shares_rows += 1;
            return;
        }
        let b = self.bound.expect("a W2_SEEDED case");
        for (g, w) in got.pred.iter().zip(&want.pred) {
            assert!(
                agree(*g, *w, b),
                "{what}: {g} is neither the leaf's shares nor naive Bayes ({w})"
            );
        }
        self.nb_rows += 1;
    }

    /// A kept leaf with no Brier evidence reads its shares first.
    pub(super) fn done(self, what: &str) {
        assert!(
            self.shares_rows > 0,
            "{what}: no row read the leaf's shares ({} read naive Bayes)",
            self.nb_rows
        );
    }
}
