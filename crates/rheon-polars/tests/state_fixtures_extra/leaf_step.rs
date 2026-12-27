//! The kept `v75/bank_hoeffding_tree_leaves`, a 2.2.0 bank whose trees name
//! their linear leaves: a perceptron leaf's step no longer carries its
//! prediction past the row's own target (PLAN 982; rule 5's
//! hundred-and-eighth exception, the user's, 2026-12-25), and every linear
//! leaf (`PerceptronLeaf` and `RidgeLeaf`) now normalizes its step, L2/ridge
//! penalty, and standardization by its running mean row weight (`own_size`,
//! rule 5's hundred-and-sixteenth exception, the user's, 2026-12-26).
//!
//! What is held: the bank loads and saves bytes that load back the same (tier
//! (a)); those bytes part from the current fixture's, which learned the rows
//! before the save under the new step and `own_size`, only in the fields of
//! [`READ_FROM_THE_FIT`] (each leaf's fit, `own_size`, or fields read from its
//! errors), while every tree split, feature observer, config, and weight sum
//! stays to the bit; and every continued prediction, interval, residual, and
//! scale stays within [`BOUND`] of `1 + |frozen|`.

use super::*;

pub(crate) fn kept(schema: u32, name: &str) -> bool {
    schema == 75 && name == "bank_hoeffding_tree_leaves"
}

/// Largest allowed move of a continued leaf-model output from its frozen
/// continuation, against `1 + |frozen|`.
const BOUND: f64 = 1e-2;

/// What the step bound and `own_size` normalization move in the bank's linear
/// leaf specs (`.states.0.` adaptive perceptron, `.states.1.` unstandardized
/// perceptron, `.states.2.` ridge): each leaf's fit, `own_size`, its errors'
/// mean, spread and quantiles, and what the stream keeps of its last row.
const READ_FROM_THE_FIT: &[&str] = &[
    ".Perceptron.bias",
    ".Perceptron.weights.",
    ".Perceptron.own_size",
    ".Ridge.intercept",
    ".Ridge.coef.",
    ".Ridge.prior_coef.",
    ".Ridge.own_size",
    ".fmse_model",
    ".resid_stats.",
    ".resid_w2",
    ".leaf_quantiles.",
    ".last_row.pred.",
    ".last_row.resid.",
    ".last_row.lam_selected.",
    ".resid_var.",
];

pub(crate) fn within(schema: u32, name: &str) -> Vec<Within> {
    if !kept(schema, name) {
        return Vec::new();
    }
    let moving: &'static [&'static str] = &["pred_", "resid_", "leaf_lo_", "leaf_hi_", "sigma_"];
    ["adaptive", "model", "ridge"]
        .iter()
        .map(|&s| (s, moving, BOUND))
        .collect()
}

pub(crate) fn tier_a(kind: &Kind, again: &[u8], current: &Fixture, f: &Fixture, what: &str) {
    assert!(
        again != unhex(current.state),
        "{what}: now converts exactly"
    );
    let (resaved, _) =
        (kind.run)(again, &from_ipc(f.input)).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
    let rest = |bytes: &[u8]| {
        let mut out = Vec::new();
        let v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
        leaves(&v, "", &mut out);
        out.retain(|(path, _)| {
            let moved = READ_FROM_THE_FIT.iter().any(|f| path.contains(f));
            path != ".checksum" && !moved
        });
        out
    };
    let (ours, now) = (rest(again), rest(&unhex(current.state)));
    assert_eq!(ours.len(), now.len(), "{what}: the other fields");
    for ((path, a), (other, b)) in ours.iter().zip(&now) {
        assert_eq!(path, other, "{what}");
        let same = match (a, b) {
            (rmpv::Value::F64(a), rmpv::Value::F64(b)) => a.to_bits() == b.to_bits(),
            _ => a == b,
        };
        assert!(same, "{what}: {path} is {a}, the current fixture's {b}");
    }
}
