//! Kept `pa`, `ftrl`, `sgd`, `rls`, `krls` and sum-scale `huber` states
//! (every kept set) under the rows' mean weight (PLAN 788, rule 5's
//! eighty-seventh exception, the user's, 2026-12-18: "Switch", and "Yes
//! both" for the mean weight).
//!
//! `pa` reads its step's weight over the rows' decayed mean weight `u =
//! Σλ^a w / Σλ^a` ([`rheon_core`]'s `own_size`), `min(w/u, 1)`, and `ftrl`
//! and `sgd` their gradient's, `d·z·w/u` (`sgd` its rate's cap, level and
//! inverse-scaling rate too; a state saved before `sgd`'s step cap keeps
//! the weight in its own units). `rls`'s prior and `krls`'s ridge are
//! `delta` rows of that mean, held in the factor and re-sized lazily, and
//! sum-scale `huber`'s ridge is `ridge` rows of it at the solve. A state
//! saved before keeps no mean: it loads with the mean at 1 for its history
//! (`rls` and `krls` with their factor's prior sized at 1, as written) and
//! goes on under the new reading from its fit as saved (tier (c)). Every
//! kept case's stream weighs rows 0.5, 1 and 2.5 (and 0), so each
//! continuation of a stepping model moves from its first such row after
//! the load, and the state no longer converts to the current fixture's
//! bytes, whose history was fitted under the new reading. A kept `rls`
//! state goes on to the bit on these streams: no row of the continuation
//! is due a re-size of its prior (the current fixture's differs from its
//! first learned row, where the prior is sized at that row's weight).
//!
//! What is held: the state re-saves bytes that load back the same (tier
//! (a)); its configuration, and the weights where the model keeps them
//! apart from its fit, are the current fixture's to the bit, as is `n_eff`
//! on every row of the continuation; no prediction changes between withheld
//! and served; and every prediction (and `sgd`'s Huber scale) is within
//! [`bound`] of `1 + |frozen|` of the frozen continuation's. Measured on
//! macOS arm64, 2026-12-18, the largest move of each: `pa` 0.0919
//! (`v61/pa_warming`), `ftrl` 0.1487 (`v72/ftrl_standardized`), `sgd`
//! 3.12e-2 (`v61/sgd_warming`), `krls` 2.78e-2 (`v72/krls_decayed_waiting`),
//! `huber` 6.8e-4, `rls` 0.

use super::*;
use crate::cases::Run;

pub(super) fn kept(schema: u32, name: &str) -> bool {
    let _ = schema;
    model(name).is_some()
}

/// The model a kept case is of, by its name.
fn model(name: &str) -> Option<&'static str> {
    if name == "huber_sum" {
        return Some("Robust");
    }
    [
        ("pa", "Pa"),
        ("ftrl", "Ftrl"),
        ("sgd", "Sgd"),
        ("rls", "Rls"),
        ("krls", "Krls"),
    ]
    .into_iter()
    .find(|(m, _)| name == *m || name.starts_with(&format!("{m}_")))
    .map(|(_, tag)| tag)
}

/// The fields a kept state's continuation leaves the current fixture's to
/// the bit: its configuration, and the weights where the model keeps them
/// apart from the fit.
fn same_fields(tag: &str) -> &'static [&'static str] {
    match tag {
        "Pa" | "Ftrl" | "Sgd" => &["cfg", "w_sum", "w_target", "kish"],
        "Rls" => &["cfg", "w_sum", "w_target"],
        _ => &["cfg"],
    }
}

/// The largest move of a prediction from its frozen continuation, against
/// `1 + |frozen|`, just above each model's measured largest. Three states
/// whose rows all weigh under the rounding of 1 had a mean that never moved,
/// and learn again (rule 5's hundred-and-thirteenth exception).
fn bound(tag: &str, what: &str) -> f64 {
    match what {
        "v72/sgd_tiny_weights" | "v75/sgd_tiny_weights" => return 0.28,
        "v75/rls_tiny_weights" => return 1.04e-2,
        _ => {}
    }
    match tag {
        "Pa" => 0.1,
        "Ftrl" => 0.15,
        "Krls" => 3e-2,
        "Robust" => 1e-3,
        "Rls" => 0.0,
        _ => 3.2e-2,
    }
}

pub(super) fn check(case: &Case, m: &mut Box<dyn Run>, f: &Fixture, current: &Fixture, what: &str) {
    let tag = model(f.name).unwrap();
    let saved = named(&m.state());
    let again = load(case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
    let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
    let (ours, theirs) = (decode(&saved), decode(&current.bytes()));
    for &key in same_fields(tag) {
        assert_eq!(
            at(&ours, &["model", tag, key]),
            at(&theirs, &["model", tag, key]),
            "{what}: {key} is the current fixture's"
        );
    }
    let limit = bound(tag, what);
    let (mut moved, mut largest) = (0, 0.0f64);
    for (i, (row, frozen)) in f.rows().iter().zip(f.outs()).enumerate() {
        let got = m.step(row);
        assert_eq!(
            got.n_eff.to_bits(),
            frozen.n_eff.to_bits(),
            "{what}, row {i}: n_eff {} against {}",
            got.n_eff,
            frozen.n_eff
        );
        assert_eq!(got.pred.len(), frozen.pred.len(), "{what}, row {i}");
        assert_eq!(got.extra.len(), frozen.extra.len(), "{what}, row {i}");
        let pairs = got.pred.iter().zip(&frozen.pred);
        for (g, w) in pairs.chain(got.extra.iter().zip(&frozen.extra)) {
            assert_eq!(
                g.is_nan(),
                w.is_nan(),
                "{what}, row {i}: withheld or served anew ({g:e} against {w:e})"
            );
            if g.is_nan() || g.to_bits() == w.to_bits() {
                continue;
            }
            moved += 1;
            let gap = (g - w).abs() / (1.0 + w.abs());
            assert!(
                gap <= limit,
                "{what}, row {i}: {g:e} against the frozen {w:e}, {gap:e} of 1 + |frozen|"
            );
            largest = largest.max(gap);
        }
    }
    if std::env::var_os("RHEON_PRINT_MOVES").is_some() {
        eprintln!("{what}: {moved} values moved, at most {largest:e} of 1 + |frozen|");
    }
}
