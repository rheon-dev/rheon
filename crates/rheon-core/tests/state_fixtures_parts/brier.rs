//! The classifiers' kept states under the adaptive leaf's mixture: a part
//! of `state_fixtures.rs`, kept apart to hold that file under the
//! repository's size cap for a source file.

use super::*;
use crate::cases::{Row, Run};

/// The classifiers' cases of schema 72 under the adaptive leaf's mixture
/// (PLAN 608 and its follow-up; rule 5's fifty-ninth exception, the
/// user's, 2026-12-10): from schema 73 the pre-prune's adaptive leaf reads
/// its majority shares `s` and naive Bayes `b` mixed, `s + a (b - s)`, with
/// the lean `a` in `[0, 1]` that minimises their prequential Brier score
/// over the leaf's rows, where 72 chose one of the two by their correct
/// weights. A kept leaf's correct weights are not read again and its lean's
/// sums start at 0 (`a = 0`), so after the load each row reads its leaf's
/// shares (to the bit: the same state run under `leaf_prediction =
/// "majority"` gives them) or a point between them and naive Bayes as the
/// same kept state reads it (`leaf_prediction = "naive_bayes"`,
/// `nb_threshold = 0`), never another number; `weight_sum` goes on to the
/// bit. `hoeffding_tree_classifier_sparse` is 2.1.0's own file of that case,
/// kept since task 793 under this rule and [`super::kish::W2_SEEDED`]'s.
pub(super) const RESTARTED: &[&str] = &[
    "hoeffding_tree_classifier",
    "hoeffding_tree_classifier_capped",
    "hoeffding_tree_classifier_sparse",
];

/// A classifier state's bytes with its leaf prediction set to `to`, and
/// naive Bayes' weight threshold to 0 ([`RESTARTED`]).
pub(super) fn with_leaf(bytes: &[u8], to: &str) -> Vec<u8> {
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
    let cfg = ["model", "HoeffdingTreeClassifier", "cfg"];
    set(
        &mut v,
        &[cfg[0], cfg[1], cfg[2], "leaf_prediction"],
        rmpv::Value::from(to),
    );
    set(
        &mut v,
        &[cfg[0], cfg[1], cfg[2], "nb_threshold"],
        rmpv::Value::F64(0.0),
    );
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &v).unwrap();
    out
}

/// A [`RESTARTED`] case's continuation: the same state under the majority
/// and the naive Bayes leaf beside it, and how many rows read the shares
/// and how many a mixture.
pub(super) struct Kept {
    shares: Box<dyn Run>,
    nb: Box<dyn Run>,
    shares_rows: usize,
    mixed_rows: usize,
}

impl Kept {
    /// The check for fixture `f` of `schema`, if it is a [`RESTARTED`] case.
    pub(super) fn of(schema: u32, f: &Fixture, case: &Case, what: &str) -> Option<Self> {
        (schema == 72 && RESTARTED.contains(&f.name)).then(|| {
            let run = |to| {
                load(case, &with_leaf(&f.bytes(), to)).unwrap_or_else(|e| panic!("{what}: {e}"))
            };
            Self {
                shares: run("majority"),
                nb: run("naive_bayes"),
                shares_rows: 0,
                mixed_rows: 0,
            }
        })
    }

    /// One continued row: `got` from the kept state, `want` the frozen
    /// one. `weight_sum` goes on to the bit; the row is the leaf's shares
    /// to the bit, or `s + a (b - s)` for one `a` in `[0, 1]` (to 1e-12,
    /// the mixture's rounding), its class the argmax.
    pub(super) fn row(&mut self, got: &Out, row: &Row, want: &Out, what: &str) {
        let s = self.shares.step(row);
        let b = self.nb.step(row);
        assert_eq!(
            got.n_eff.to_bits(),
            want.n_eff.to_bits(),
            "{what}: weight_sum"
        );
        let bits = |o: &Out| o.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        if bits(got) == bits(&s) {
            self.shares_rows += 1;
            return;
        }
        let (g, s, b) = (&got.pred[1..], &s.pred[1..], &b.pred[1..]);
        let far = (0..s.len())
            .max_by(|&i, &j| (b[i] - s[i]).abs().total_cmp(&(b[j] - s[j]).abs()))
            .unwrap();
        let a = (g[far] - s[far]) / (b[far] - s[far]);
        assert!(
            (-1e-12..=1.0 + 1e-12).contains(&a),
            "{what}: {g:?} is not between the shares {s:?} and naive Bayes {b:?}"
        );
        for i in 0..s.len() {
            assert!(
                (g[i] - (s[i] + a * (b[i] - s[i]))).abs() <= 1e-12,
                "{what}: {g:?} is not a mixture of the shares {s:?} and naive Bayes {b:?}"
            );
        }
        let best = (0..g.len()).fold(0, |m, c| if g[c] > g[m] { c } else { m });
        assert_eq!(got.pred[0], best as f64, "{what}: the class");
        self.mixed_rows += 1;
    }

    /// A kept leaf with no evidence reads its shares first.
    pub(super) fn done(self, what: &str) {
        assert!(
            self.shares_rows > 0,
            "{what}: no row read the leaf's shares ({} read a mixture)",
            self.mixed_rows
        );
    }
}
