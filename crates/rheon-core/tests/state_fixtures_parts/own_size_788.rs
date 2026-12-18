//! Kept states (every kept set) of the models PLAN 788 moves to the
//! weights' own size: **pending the user's decision** (rule 5: each
//! relaxation of the frozen fixtures' checks is the user's).
//!
//! `pa` reads its step's weight over the stream's own size, `min(w/u, 1)`,
//! `u = Σλ^a w² / Σλ^a w` ([`rheon_core`]'s `own_size`), and `ftrl` and
//! `sgd` their gradient's, `d·z·w/u` (`sgd` its rate's cap, level and
//! inverse-scaling rate too; a state saved before `sgd`'s step cap keeps
//! the weight in its own units). A state saved before
//! keeps no `u`: it loads with `u` at 1 for its history and goes on under
//! the new reading from its fit as saved (tier (c)). Every kept case's
//! stream weighs rows 0.5, 1 and 2.5 (and 0), so each continuation moves
//! from its first such row after the load. The alternative the rule names
//! -- a state saved before keeps the old reading -- needs no relaxation.
//! Until the user chooses, this check measures each kept state's move from
//! its frozen continuation and fails, naming them (`RHEON_PRINT_MOVES=1`
//! prints every case's and gives no verdict).

use super::*;
use crate::cases::Run;

pub(super) fn kept(schema: u32, name: &str) -> bool {
    let _ = schema;
    ["pa", "ftrl", "sgd"]
        .iter()
        .any(|m| name == *m || name.starts_with(&format!("{m}_")))
}

pub(super) fn check(case: &Case, m: &mut Box<dyn Run>, f: &Fixture, what: &str) {
    let saved = named(&m.state());
    let again = load(case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
    let (mut moved, mut flips, mut largest, mut first) = (0, 0, 0.0f64, None);
    for (i, (row, frozen)) in f.rows().iter().zip(f.outs()).enumerate() {
        let got = m.step(row);
        assert_eq!(
            got.n_eff.to_bits(),
            frozen.n_eff.to_bits(),
            "{what}, row {i}: n_eff"
        );
        for (g, w) in got.pred.iter().zip(&frozen.pred) {
            if g.is_nan() != w.is_nan() {
                flips += 1;
                continue;
            }
            if g.is_nan() || g.to_bits() == w.to_bits() {
                continue;
            }
            moved += 1;
            first.get_or_insert(i);
            largest = largest.max((g - w).abs() / (1.0 + w.abs()));
        }
    }
    let line = format!(
        "{what}: {moved} predictions moved (first on row {first:?}), at most {largest:e} of \
         1 + |frozen|; {flips} withheld or served anew"
    );
    if std::env::var_os("RHEON_PRINT_MOVES").is_some() {
        // Measuring: every case's line, and no verdict.
        eprintln!("{line}");
        return;
    }
    assert!(
        moved == 0 && flips == 0,
        "{line}. PLAN 788 moves kept states of the weights' own size; the relaxation (or \
         keeping the old reading for them) is the user's"
    );
}
