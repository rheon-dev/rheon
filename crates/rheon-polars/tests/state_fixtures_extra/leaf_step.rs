//! The kept `v75/bank_hoeffding_tree_leaves`, a 2.2.0 bank whose tree names
//! its linear leaves: a perceptron leaf's step no longer carries its
//! prediction past the row's own target (PLAN 982; rule 5's
//! hundred-and-eighth exception, the user's, 2026-12-25).
//!
//! What is held: the bank loads and goes on to the bit against its own frozen
//! frames, as every kept bank does (the caller compares them, and no bound is
//! given here); it saves bytes that load back the same; and those bytes part
//! from the current fixture's, which learned the rows before the save under
//! the new step, only in the fields of [`READ_FROM_THE_FIT`], each the leaf's
//! fit or read from its errors. Every other field is the same to the bit.

use super::*;

pub(crate) fn kept(schema: u32, name: &str) -> bool {
    schema == 75 && name == "bank_hoeffding_tree_leaves"
}

/// What the step moves in the bank's first spec, the one of standardized
/// perceptron leaves: a leaf's fit, its errors' mean, spread and quantiles,
/// and what the stream keeps of its last row, the leaf's intervals under
/// `lam_selected`.
const READ_FROM_THE_FIT: &[&str] = &[
    ".Perceptron.bias",
    ".Perceptron.weights.",
    ".fmse_model",
    ".resid_stats.",
    ".leaf_quantiles.",
    ".last_row.pred.",
    ".last_row.resid.",
    ".last_row.lam_selected.",
    ".resid_var.",
];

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
            path != ".checksum" && !(moved && path.starts_with(".states.0."))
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
