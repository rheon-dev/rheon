//! Kept bank fixtures with a `pa`, `ftrl` or `sgd` spec (PLAN 788; rule 5's
//! eighty-seventh exception, the user's, 2026-12-18: "Switch"). Their steps
//! read a row's weight over the weights' own size `u = Σλ^a w² / Σλ^a w`,
//! where they read the weight itself. A kept state holds no `u`; it loads
//! with `u` at 1 for its history and goes on under the new reading (tier
//! (c)), so it does not convert to the current fixture's bytes, whose
//! history was fitted under the new reading.
//!
//! What is held: the state re-saves bytes that load back the same (tier
//! (a)); it differs from the current fixture's state only in the stepping
//! specs' fits (`beta`, the averaged and elastic-net sums, `own_size`), the
//! last row and residual variance they persist, the checksum, and Kish's
//! sums where the seventy-sixth exception starts them from the weights
//! ([`kish_floor`]): every weight, clock and setting is the current
//! fixture's to the bit. Their continued `pred_*`, `resid_*` and `coef`
//! are within [`BOUND`] of `1 + |frozen|` and every other field to the bit,
//! `weight_sum` and `withheld_reason` among them. Measured on macOS arm64,
//! 2026-12-18: at most 2.4e-3 (`v72/` and `v75/`).

use super::*;

/// The kept bank fixtures whose specs step by a row's weight.
const KEPT: &[&str] = &["bank_regression_variants"];

/// The largest move of a continued output from its frozen continuation,
/// against `1 + |frozen|`.
const BOUND: f64 = 3e-3;

pub(crate) fn kept(_schema: u32, name: &str) -> bool {
    KEPT.contains(&name)
}

/// Whether a leaf of a kept bank's state may differ from the current
/// fixture's: a stepping spec's fit, or what its last row persists.
fn may_differ(path: &str, kish_started: bool) -> bool {
    if path == ".checksum" {
        return true;
    }
    let fit = [".model.Pa.", ".model.Sgd.", ".model.Ftrl."]
        .iter()
        .find_map(|m| path.split_once(m).map(|(_, rest)| rest));
    if let Some(rest) = fit {
        let field = rest.split('.').next().unwrap_or("");
        return matches!(
            field,
            "beta" | "avg" | "extras" | "own_size" | "coef" | "zz" | "n"
        ) || (field == "kish" && kish_started);
    }
    [
        ".persisted.last_row.coef.",
        ".persisted.last_row.pred.",
        ".persisted.last_row.resid.",
        ".persisted.resid_var.",
    ]
    .iter()
    .any(|p| path.contains(p))
}

pub(crate) fn tier_a(kind: &Kind, again: &[u8], current: &Fixture, f: &Fixture, what: &str) {
    let (resaved, _) =
        (kind.run)(again, &from_ipc(f.input)).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
    if again == unhex(current.state) {
        return;
    }
    let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
    let kish_started = kish_floor::sums(&decode(&unhex(f.state)))
        < kish_floor::sums(&decode(&unhex(current.state)));
    let (mut a, mut b) = (Vec::new(), Vec::new());
    leaves(&decode(again), "", &mut a);
    leaves(&decode(&unhex(current.state)), "", &mut b);
    let bits = |v: &rmpv::Value| {
        let mut out = Vec::new();
        rmpv::encode::write_value(&mut out, v).unwrap();
        out
    };
    let theirs: std::collections::HashMap<_, _> = b.iter().map(|(p, v)| (p, bits(v))).collect();
    let ours: std::collections::HashSet<_> = a.iter().map(|(p, _)| p).collect();
    let wrong: Vec<&str> = a
        .iter()
        .filter(|(p, v)| theirs.get(p) != Some(&bits(v)))
        .map(|(p, _)| p.as_str())
        .chain(
            b.iter()
                .filter(|(p, _)| !ours.contains(p))
                .map(|(p, _)| p.as_str()),
        )
        .filter(|p| !may_differ(p, kish_started))
        .collect();
    assert!(
        wrong.is_empty(),
        "{what}: leaves outside the stepping specs' fits differ from the current fixture's: \
         {wrong:?}"
    );
}

/// The continued outputs of a [`kept`] bank's stepping specs: their
/// predictions, residuals and coefficients within [`BOUND`].
pub(crate) fn within(schema: u32, name: &str) -> Vec<Within> {
    if !kept(schema, name) {
        return Vec::new();
    }
    let moving: &'static [&'static str] = &["pred_", "resid_", "coef"];
    vec![("pa_avg", moving, BOUND), ("sgd_var", moving, BOUND)]
}
