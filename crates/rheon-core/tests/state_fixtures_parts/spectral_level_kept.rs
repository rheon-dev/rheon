//! Kept `v72/spectral_ls_level` and `v72/spectral_window_level`: 2.1.0's
//! own files of the two `spectral` cases at a level (PLAN 798, rule 5's
//! eighty-sixth exception, the user's, 2026-12-18, numbered 86th at merge
//! (granted as the 87th): "Exception granted, follow your reco").
//!
//! Both series sit at a level (`1e6`, `2e6`) with a spread of a few units.
//! 2.1.0 kept raw sums, whose `S − B²/A` the guard read as no spread, so it
//! withheld every read; its own doubles still hold the spread. Since PLAN
//! 796 the sums are anchored at their first learned row and read the
//! spread, a change of definition (tier (c)): what 2.1.0 read as null is
//! the power of the rows, the current fixture's continuation of the same
//! case but for the rounding 2.1.0's raw sums carried. What is held: the
//! state loads and re-saves bytes that load back the same (tier (a)); a
//! slot is null where the current fixture's continuation is null, and a
//! number elsewhere but on the rows before the first one whose read has a
//! number, where 2.1.0's state has learned no row it can read about an
//! anchor (`spectral_ls_level`'s rows 0 and 1, 8 slots, null as 2.1.0's
//! frozen continuation); each number within [`bound`] of `1 + |current|`
//! of the current fixture's (measured 1.14e-7 and 3.89e-4, the second on
//! the rows before the loaded blocks leave the window); and `weight_sum` to
//! the bit of the current fixture's on the writer's platform (within the
//! fixtures' tolerance on another), which is 2.1.0's frozen continuation's
//! without a window and, under one, the weight of the window cut at the
//! row read (the fifty-seventh exception's rule).

use super::*;
use crate::cases::Run;

pub(super) fn kept(schema: u32, name: &str) -> bool {
    schema == 72 && matches!(name, "spectral_ls_level" | "spectral_window_level")
}

/// The largest move of a number from the current fixture's, against
/// `1 + |current|`: just above the measured one.
fn bound(name: &str) -> f64 {
    if name == "spectral_ls_level" {
        2e-7
    } else {
        5e-4
    }
}

/// The slots that are null before the first read with a number, where the
/// current fixture's continuation has numbers.
fn leading_nulls(name: &str) -> usize {
    if name == "spectral_ls_level" { 8 } else { 0 }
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
    // To the bit only on the platform that wrote both fixtures: the
    // continuation's last bits are its math library's.
    let tol = if same_writer && f.writer == writer() {
        0.0
    } else {
        TOL
    };
    let (mut moved, mut leading, mut read) = (0.0f64, 0, false);
    for (i, ((row, frozen), now)) in f
        .rows()
        .iter()
        .zip(f.outs())
        .zip(current.outs())
        .enumerate()
    {
        let got = m.step(row);
        assert!(
            agree(got.n_eff, now.n_eff, tol),
            "{what}, row {i}: weight_sum {} against the current fixture's {}",
            got.n_eff,
            now.n_eff
        );
        assert_eq!(got.pred.len(), now.pred.len(), "{what}, row {i}");
        read |= got.pred.iter().any(|g| !g.is_nan());
        for (j, ((&g, &w), &old)) in got.pred.iter().zip(&now.pred).zip(&frozen.pred).enumerate() {
            if w.is_nan() {
                assert!(
                    g.is_nan(),
                    "{what}, row {i}, slot {j}: {g} where the current is null"
                );
            } else if g.is_nan() {
                assert!(
                    !read && old.is_nan(),
                    "{what}, row {i}, slot {j}: null where the current is {w}"
                );
                leading += 1;
            } else {
                moved = moved.max((g - w).abs() / (1.0 + w.abs()));
            }
        }
    }
    if std::env::var_os("RHEON_PRINT_MOVES").is_some() {
        eprintln!("{what}: moved {moved:e} from the current fixture's; {leading} leading nulls");
    }
    assert_eq!(leading, leading_nulls(f.name), "{what}: leading nulls");
    assert!(
        moved <= bound(f.name),
        "{what}: {moved:e} of 1 + |current| from the current fixture's"
    );
}
