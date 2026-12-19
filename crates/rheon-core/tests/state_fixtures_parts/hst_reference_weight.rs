//! Kept `v72/` to `v74/` `half_space_trees` states under the reference
//! profile's weight (hard rule 8; PLAN 780, rule 5's eightieth exception,
//! the user's, 2026-12-17).
//!
//! A row's `n_eff` (emitted as `weight_sum`) and its `min_weight` floor
//! read the root mass of the profile it is scored against, not every
//! learned row's weight since the start; in the first window, before any
//! reference, the weight learned. No field of the state changes: `w_sum`
//! is still kept (the first window's weight, the buffer's replay scale),
//! so each kept state loads, re-saves the current fixture's bytes of its
//! case, and continues every score to the bit on the writer's platform
//! (within the fixtures' tolerance on another). Its `n_eff` goes on under
//! the new definition (tier (c)): the current fixture's, not the frozen
//! continuation's, once the first window has closed.

use super::*;
use crate::cases::Run;

pub(super) fn kept(schema: u32, name: &str) -> bool {
    (72..=74).contains(&schema) && name.starts_with("half_space_trees")
}

pub(super) fn check(
    case: &Case,
    m: &mut Box<dyn Run>,
    f: &Fixture,
    current: &Fixture,
    same_writer: bool,
    what: &str,
) {
    let saved = named(&m.state());
    let again = load(case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
    if same_writer {
        assert!(
            saved == current.bytes(),
            "{what}: no field changed, so the state converts to the current bytes"
        );
    }
    // To the bit only on the platform that wrote both fixtures: the
    // continuation's last bits are its math library's.
    let tol = if same_writer && f.writer == writer() {
        0.0
    } else {
        TOL
    };
    let mut moved = 0;
    for (i, ((row, frozen), now)) in f
        .rows()
        .iter()
        .zip(f.outs())
        .zip(current.outs())
        .enumerate()
    {
        let got = m.step(row);
        // Every score to the bit against the frozen continuation (its case
        // sets no floor), and every number to the current fixture's.
        let scores = Out {
            pred: got.pred.clone(),
            n_eff: frozen.n_eff,
            extra: got.extra.clone(),
        };
        same_out(
            &format!("{what}, row {i}: the scores"),
            &scores,
            &frozen,
            tol,
        );
        same_out(&format!("{what}, row {i} against current"), &got, &now, tol);
        if got.n_eff.to_bits() != frozen.n_eff.to_bits() {
            moved += 1;
        }
    }
    if std::env::var_os("RHEON_PRINT_MOVES").is_some() {
        eprintln!("{what}: weight_sum read anew on {moved} rows");
    }
}
