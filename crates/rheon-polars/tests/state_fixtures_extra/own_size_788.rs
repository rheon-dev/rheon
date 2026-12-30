//! Kept bank fixtures with a spec PLAN 788 moved (rule 5's eighty-seventh
//! exception, the user's, 2026-12-18: "Switch"). `pa`, `ftrl` and `sgd` read
//! a row's weight in their steps over the rows' decayed mean weight `u =
//! Σλ^a w / Σλ^a`, where they read the weight itself; `rls`'s prior and
//! `krls`'s ridge are `delta` and `ridge` rows of that mean, where they were
//! rows of weight 1. A kept state holds no mean; it loads with it at 1 for
//! its history and goes on under the new reading (tier (c)), so it does not
//! convert to the current fixture's bytes, whose history was fitted under
//! the new reading.
//!
//! What is held: the state re-saves bytes that load back the same (tier
//! (a)); it differs from the current fixture's state only in the moved
//! specs' fits (`beta`, the averaged and elastic-net sums, `own_size`;
//! `rls`'s factor, solve and `prior_unit`; `krls`'s factor, solve, `unit`
//! and `sized`), the last row and residual variance they persist, the
//! checksum, and Kish's sums where the seventy-sixth exception starts them
//! from the weights ([`kish_floor`]): every weight, clock and setting is the
//! current fixture's to the bit. The stepping specs' continued `pred_*`,
//! `resid_*` and `coef` are within [`BOUND`] of `1 + |frozen|`, `krls`'s
//! `pred_*`, `resid_*` and `sigma_*` within [`KRLS_BOUND`], and every other
//! field to the bit, `weight_sum` and `withheld_reason` among them; the
//! `rls` specs' outputs continue to the bit (`bank_constrained`,
//! `bank_label_clock`, `bank_robust_se_warming`: no row of their
//! continuations is due a re-size of the prior). Measured on macOS arm64,
//! 2026-12-19: the stepping specs at most 5.4e-4 (`sgd_var`'s residual),
//! `krls` at most 4.5e-2 (`win_clock`'s prediction; `ald` 2.0e-3,
//! `ald_decayed` 1.7e-2, `win_rows` 1.8e-2), `v72/` and `v75/`.

use super::*;

/// The kept bank fixtures with a spec whose reading of the weights moved.
const KEPT: &[&str] = &[
    "bank_regression_variants",
    "bank_krls",
    "bank_label_clock",
    "bank_constrained",
    "bank_robust_se_warming",
];

/// The largest move of a continued output from its frozen continuation,
/// against `1 + |frozen|`.
const BOUND: f64 = 3e-3;

/// The same for `krls`, whose ridge is `ridge` rows of the rows' mean
/// weight where it was `ridge` rows of weight 1.
const KRLS_BOUND: f64 = 5e-2;

pub(crate) fn kept(schema: u32, name: &str) -> bool {
    schema < 76 && KEPT.contains(&name)
}

/// Whether a leaf of a kept bank's state may differ from the current
/// fixture's: a stepping spec's fit, or what its last row persists.
fn may_differ(path: &str, kish_started: bool) -> bool {
    if path == ".checksum" {
        return true;
    }
    let fit = [
        ".model.Pa.",
        ".model.Sgd.",
        ".model.Ftrl.",
        ".model.Rls.",
        ".model.Krls.",
    ]
    .iter()
    .find_map(|m| path.split_once(m).map(|(_, rest)| rest));
    if let Some(rest) = fit {
        let mut parts = rest.split('.');
        let field = parts.next().unwrap_or("");
        if field == "mode" {
            // `krls`'s fit under its ridge: the dictionary's or the
            // window's factor and solve, and the ridge's unit.
            let inner = parts.nth(1).unwrap_or("");
            return matches!(inner, "mat" | "rhs" | "l_w" | "unit" | "sized");
        }
        return matches!(
            field,
            "beta" | "avg" | "extras" | "own_size" | "coef" | "zz" | "n" | "prior_unit"
        ) || (field == "kish" && kish_started);
    }
    [
        ".persisted.last_row.coef.",
        ".persisted.last_row.pred.",
        ".persisted.last_row.resid.",
        ".persisted.last_row.sigma.",
        ".persisted.last_row.zscore.",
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
    let wrong: Vec<String> = a
        .iter()
        .filter(|(p, v)| theirs.get(p) != Some(&bits(v)))
        .map(|(p, _)| p.as_str())
        .chain(
            b.iter()
                .filter(|(p, _)| !ours.contains(p))
                .map(|(p, _)| p.as_str()),
        )
        .filter(|p| !may_differ(p, kish_started))
        .map(|p| {
            p.split('.')
                .map(|s| if s.parse::<u64>().is_ok() { "#" } else { s })
                .collect::<Vec<_>>()
                .join(".")
        })
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    assert!(
        wrong.is_empty(),
        "{what}: leaves outside the stepping specs' fits differ from the current fixture's: \
         {wrong:?}"
    );
}

/// The continued outputs of a [`kept`] bank's moved specs: the stepping
/// specs' predictions, residuals and coefficients within [`BOUND`], and
/// `krls`'s predictions, residuals and `sigma` within [`KRLS_BOUND`]. The
/// `rls` specs' outputs continue to the bit.
pub(crate) fn within(schema: u32, name: &str) -> Vec<Within> {
    if !kept(schema, name) {
        return Vec::new();
    }
    let moving: &'static [&'static str] = &["pred_", "resid_", "coef"];
    let kernel: &'static [&'static str] = &["pred_", "resid_", "sigma_"];
    match name {
        "bank_regression_variants" => vec![("pa_avg", moving, BOUND), ("sgd_var", moving, BOUND)],
        "bank_krls" => ["ald", "ald_decayed", "win_rows", "win_clock"]
            .iter()
            .map(|&s| (s, kernel, KRLS_BOUND))
            .collect(),
        _ => Vec::new(),
    }
}
