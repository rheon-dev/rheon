//! Kept `ewridge_parent_prior` and `bandit_scale_free` states (every kept
//! set) under the rows' mean weight (PLAN 802, rule 5's ninety-seventh
//! exception, the user's, 2026-12-22).
//!
//! `ewridge`'s `prior_weight` and a `scale_free` `bandit`'s `ridge` count
//! pseudo-rows of the rows' decayed mean weight `Σλ^a w / Σλ^a`, where they
//! were a weight of that size. A state saved before keeps no mean: it loads
//! with it at 1 for its history, its kept solves with the prior they were
//! solved at, and goes on under the new reading from the sums it holds
//! (tier (c)). The kept streams weigh rows 0.5, 1, 2.5 and 0, so each
//! continuation moves from its first weighted row after the load, and the
//! state no longer converts to the current fixture's bytes, whose history
//! kept its mean. The legacy `bandit` forms, whose ridge stays a weight,
//! convert to the byte as they did, and are not here. A `v72/`
//! `ewridge_parent_prior` was also saved before the prior's solve waited for
//! the next read and decayed the data to it (`fit_age` and `prior_clock`
//! absent), and goes on under that too.
//!
//! What is held: the state re-saves bytes that load back the same (tier
//! (a)); its configuration, running sums and weights are the current
//! fixture's to the bit, as is `n_eff` on every row of the continuation; no
//! output changes between withheld and served; and every output is within
//! [`bound`] of `1 + |frozen|` of the frozen continuation's.

use super::*;
use crate::cases::Run;

pub(super) fn kept(schema: u32, name: &str) -> bool {
    schema < 76 && matches!(name, "ewridge_parent_prior" | "bandit_scale_free")
}

/// The fields a kept state's history leaves the current fixture's to the
/// bit: everything the fit is read from.
fn same_fields(name: &str) -> &'static [&'static str] {
    match name {
        "bandit_scale_free" => &["cfg", "arms", "w_sum", "w_learned", "n_scored"],
        _ => &["cfg", "acc", "dynamic_prior"],
    }
}

/// The largest move of an output from its frozen continuation, against
/// `1 + |frozen|`, just above the measured largest.
fn bound(schema: u32, name: &str) -> f64 {
    match (name, schema) {
        ("bandit_scale_free", _) => 0.15,
        // The seventy-fourth exception's bound: its move is the larger.
        (_, 72) => 1e-2,
        _ => 5e-3,
    }
}

pub(super) fn check(
    case: &Case,
    m: &mut Box<dyn Run>,
    f: &Fixture,
    current: &Fixture,
    schema: u32,
    what: &str,
) {
    let saved = named(&m.state());
    let again = load(case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
    let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
    let (ours, theirs) = (decode(&saved), decode(&current.bytes()));
    if f.writer == current.writer {
        for &key in same_fields(f.name) {
            assert_eq!(
                at(&ours, &["model", f.variant, key]),
                at(&theirs, &["model", f.variant, key]),
                "{what}: {key} is the current fixture's"
            );
        }
    }
    // To the bit only on the platform that wrote the fixture.
    let tol = if f.writer == writer() { 0.0 } else { TOL };
    let limit = bound(schema, f.name);
    let mut largest = 0.0f64;
    for (i, (row, frozen)) in f.rows().iter().zip(f.outs()).enumerate() {
        let got = m.step(row);
        assert!(
            agree(got.n_eff, frozen.n_eff, tol),
            "{what}, row {i}: n_eff {} against {}",
            got.n_eff,
            frozen.n_eff
        );
        assert_eq!(got.pred.len(), frozen.pred.len(), "{what}, row {i}");
        for (g, w) in got.pred.iter().zip(&frozen.pred) {
            assert_eq!(
                g.is_nan(),
                w.is_nan(),
                "{what}, row {i}: withheld or served anew ({g:e} against {w:e})"
            );
            if !g.is_nan() {
                largest = largest.max((g - w).abs() / (1.0 + w.abs()));
            }
        }
    }
    if std::env::var_os("RHEON_PRINT_MOVES").is_some() {
        eprintln!("{what}: at most {largest:e} of 1 + |frozen|");
    }
    assert!(
        largest > 0.0,
        "{what}: goes on as it was; no exception needed"
    );
    assert!(
        largest <= limit,
        "{what}: moved {largest:e} of 1 + |frozen|, past {limit:e}"
    );
}
