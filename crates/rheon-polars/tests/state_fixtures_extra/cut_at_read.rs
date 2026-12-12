//! Rule 5's fifty-seventh exception in the bank's fixtures (PLAN 688):
//! the windowed specs' columns of the kept sets held to a measured bound.
//! Kept apart from `state_fixtures.rs`, which is near the size a source
//! file may reach.

use super::*;

/// Rule 5's sixty-first exception, checked before this one on the same
/// frames (`spread_window`).
#[path = "identified.rs"]
pub(super) mod identified;

/// [`identified::of`], then [`split`]: the frame `name` of a kept fixture,
/// `now` and `input` its IPC text.
#[allow(clippy::too_many_arguments)]
pub(super) fn split_identified(
    schema: u32,
    fixture: &str,
    name: &str,
    got: &DataFrame,
    want: DataFrame,
    now: &str,
    input: &str,
    what: &str,
) -> (DataFrame, DataFrame) {
    // The sixty-first exception is of the states saved before the rule,
    // schema 72 and earlier; a later kept set took it from its first row.
    let want = if schema <= 72 {
        identified::of(fixture, name, got, want, now, input, what)
    } else {
        want
    };
    split(fixture, got, &want, &format!("{what}: {name}"))
}

/// The specs whose window is cut from a model's running sums, in the bank
/// fixtures that hold one, whose kept states of schema 72 and before go on
/// with the window cut at the row read and a due solve run at the next read
/// (PLAN 688; rule 5's fifty-seventh exception, the user's, 2026-12-09).
/// No layout changed: such a state loads and saves bytes that load back the
/// same (a windowed state is not held to the current fixture's bytes, the
/// doc above `previous`), every other spec goes on as its own rule says,
/// and each of these parts from its frozen column by no more than the bound
/// beside it, of `1 + |frozen|`, in no other cell (a null, a flag): the
/// figure measured on macOS arm64 on 2026-12-10, every kept schema alike,
/// rounded up (`RHEON_PRINT_MOVES=1` prints it).
pub(super) const CUT_AT_READ: &[(&str, &str, f64)] = &[
    // `ew_cov` under a window of 12, every row a snapshot: 3.16e-1.
    ("bank", "windowed", 0.32),
    // `ewridge` under a window of 12, its `sigma` cut where its fit is:
    // 2.27e-1.
    ("bank", "spread_window", 0.23),
    // `ew_cov`'s component under a window of 12, a snapshot every 3, a
    // component every 5 rows: 6.55e-1.
    ("bank_diagnosed", "components", 0.66),
];

/// [`CUT_AT_READ`]'s hold on fixture `fixture`'s frame `got` against its
/// frozen `want`: each column it lists checked against its bound, and the
/// frames without them, for the rest of the checks.
pub(super) fn split(
    fixture: &str,
    got: &DataFrame,
    want: &DataFrame,
    what: &str,
) -> (DataFrame, DataFrame) {
    let (mut got, mut want) = (got.clone(), want.clone());
    for &(_, col, bound) in CUT_AT_READ.iter().filter(|c| c.0 == fixture) {
        let (Ok(g), Ok(w)) = (got.column(col), want.column(col)) else {
            continue;
        };
        let (m, o) = parted_by(g.as_materialized_series(), w.as_materialized_series());
        if std::env::var_os("RHEON_PRINT_MOVES").is_some() {
            eprintln!("{what}.{col}: cut at the read, {m:.3e} of 1 + |frozen|, {o} other cells");
        }
        assert!(
            m <= bound && o == 0,
            "{what}.{col}: cut at the read, parts from its frozen column by {m:.3e} of \
             1 + |frozen| (bound {bound}) and in {o} other cells (bound 0)"
        );
        got = got.drop(col).unwrap();
        want = want.drop(col).unwrap();
    }
    (got, want)
}
