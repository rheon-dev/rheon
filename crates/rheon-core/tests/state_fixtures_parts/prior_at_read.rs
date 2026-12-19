//! Kept `v72/` and `v73/` `ewridge_parent_prior` states under read-time
//! settling for non-decaying `prior_weight` beside finite decay (review
//! 2026-12-11, FABLE-A F5 / GAP-02; rule 5's NN-th exception).
//!
//! Before this change, `ewridge` with `prior_weight` solved after each learned
//! row at un-decayed `W` and served that fit after the next clock step without
//! decaying `W` relative to the non-decaying `tau`. Now due solves defer to
//! the next read (`fit_age`), `prior_clock` tracks the newest learned stamp
//! and last-solved per-target decayed weights, and reads decay `W` to the
//! predicted row's clock while leaving `weight_sum` (rule 8) untouched.
//!
//! Kept `v72/` and `v73/` `ewridge_parent_prior` states were saved without
//! `fit_age` or `prior_clock`. Each loads cleanly, saves bytes that load back
//! the same (tier (a)), continues with `weight_sum` bit-identical to the
//! frozen and current fixtures, and matches the current schema-74 fixture's
//! continuation predictions to the bit, on the writer's platform (within
//! the fixtures' tolerance on another; moving from the frozen un-decayed
//! continuation by a bounded amount).

use super::*;
use crate::cases::Run;

pub(super) fn kept(schema: u32, name: &str) -> bool {
    matches!(schema, 72 | 73) && name == "ewridge_parent_prior"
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
    assert!(saved != current.bytes(), "{what}: now converts exactly");

    // To the bit only on the platform that wrote both fixtures: the
    // continuation's last bits are its math library's.
    let tol = if same_writer && f.writer == writer() {
        0.0
    } else {
        TOL
    };
    let mut moved = 0.0f64;
    for (i, ((row, frozen), now)) in f
        .rows()
        .iter()
        .zip(f.outs())
        .zip(current.outs())
        .enumerate()
    {
        let got = m.step(row);
        assert!(
            agree(got.n_eff, frozen.n_eff, tol) && agree(got.n_eff, now.n_eff, tol),
            "{what}, row {i} after the save: weight_sum {} against frozen {} / current {}",
            got.n_eff,
            frozen.n_eff,
            now.n_eff,
        );
        same_out(&format!("{what}, row {i} against current"), &got, &now, tol);
        for (g, w) in got.pred.iter().zip(&frozen.pred) {
            if g.is_finite() && w.is_finite() {
                moved = moved.max((g - w).abs() / (1.0 + w.abs()));
            }
        }
    }
    if std::env::var_os("RHEON_PRINT_MOVES").is_some() {
        eprintln!("{what}: prior at read, moved from frozen by at most {moved:.6e}");
    }
    assert!(
        moved <= 0.01,
        "{what}: prior at read moved by {moved:.6e} past bound 0.01"
    );
}
