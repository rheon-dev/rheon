//! The kept bank fixtures whose rows of weight 0 an older build counted in
//! its clock (PLAN 539; rule 5's twenty-fifth and forty-second
//! exceptions), moved out of `state_fixtures.rs`, which is near the size a
//! source file may reach.

use super::*;

/// The kinds whose frames hold rows of weight 0, which a build before PLAN
/// 539 counted in the clock (a step of every clock, a row of the row clock,
/// a gap of its own under `gap_cap`, a session's and a step back's rule,
/// and held under `label_clock`), and which this build counts in none (hard
/// rule 9; the user, 2026-11-21: "the next row should decay as if they
/// were not present"). Whether a state saved by such a build continues
/// under the new rule is the user's decision (PLAN 539, step 4), so the
/// kept states are held to what was measured, not to a rule: each loads,
/// saves bytes that load back the same, and its continuation parts from
/// its frozen one, which the old rule wrote, by no more than the bound
/// beside its kind, relative to `1 + |frozen|` over every number of every
/// frame (`RHEON_PRINT_MOVES=1` prints each set's figure), and in no more
/// than the count of other cells -- a null, a flag, a count -- beside it.
/// Measured 2026-11-21 on macOS arm64. The moves are those of the
/// continued rows' own zero-weight rows as much as the saved clock's: the
/// old build counted both. The current fixtures were regenerated.
///
/// Widened 2026-11-23 (rule 5's twenty-fifth exception, the user: "Widen
/// exception 25"): a row of weight 0 under `embargo` or `label_clock` is now
/// scored as `predict` scores it and releases no held row (review
/// 2026-11-23, STRM-1), so a kept state whose saved rows wait on such a row
/// continues further from its frozen frame. Each bound is the figure
/// measured on macOS arm64 that day, rounded up, and `bank_gated` parts in
/// two other cells of its `gated` frame. The schema-71 set, written by the build
/// that counted such rows in no clock but released at them, still converts
/// to the current bytes; its frozen frames were rewritten to what its
/// unchanged state now continues to.
pub(super) const ZERO_WEIGHT_CLOCK: &[(&str, f64, usize)] = &[
    // 3.77e-2, `int_clock`'s `pred_y`; `dated` 2.28e-3.
    ("bank", 0.04, 0),
    // 1.67e-1, and 2 other cells (was 1.67e-1 and none). Review STR-03
    // (schema 74): 14 other cells, the grid's selection and average read
    // among the slots that predict, where the slot `min_weight` withholds
    // had won and they were null (macOS arm64, 2026-12-12, `v64/` to `v70/`).
    ("bank_gated", 0.17, 14),
    // 4.11e-2 for `v67/` and `v68/` (was 2.86e-3), 1.64e-1 for `v69/` and
    // `v70/`. Review 584, P4a-11, a late label's row dated by its arrival
    // (rule 5's forty-second exception; macOS arm64, 2026-12-01): 1.21e-1
    // for `v67/` and `v68/`, 2.08e-1 for `v69/` to `v71/`.
    ("bank_label_clock", 0.21, 0),
    // 1.79e-2 for `v67/` and `v68/` (was 2.86e-3), 1.17e-1 for `v69/` and
    // `v70/` (was 4.53e-2). P4a-11: 1.88e-1 for `v67/` to `v71/`, and 5
    // other cells of `waiting`.
    ("bank_conformal_auto", 0.19, 5),
];

/// The label kinds whose kept states of schema 71 continue by the arrival
/// dating of review 584, P4a-11, and are held to [`ZERO_WEIGHT_CLOCK`]'s
/// bound rather than converted to the current bytes (rule 5's forty-second
/// exception, the user's, 2026-12-02).
pub(super) const LATE_LABEL_DATED: &[&str] = &["bank_label_clock", "bank_conformal_auto"];

/// [`ZERO_WEIGHT_CLOCK`]'s hold on the kept fixture `f` of `kind`.
pub(super) fn zero_weight_clock_rule(kind: &Kind, f: &Fixture, what: &str) {
    let input = from_ipc(f.input);
    let (again, frames) =
        (kind.run)(&unhex(f.state), &input).unwrap_or_else(|e| panic!("{what}: {e}"));
    let (resaved, _) = (kind.run)(&again, &input).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
    let &(_, bound, cells) = ZERO_WEIGHT_CLOCK
        .iter()
        .find(|z| z.0 == f.name)
        .expect("listed");
    assert_eq!(frames.len(), f.output.len(), "{what}");
    let (mut most, mut other, mut moved) = (0.0f64, 0usize, Vec::new());
    // This build's own continuation, for rule 5's sixty-first exception.
    let (first, own_input) = (kind.first)();
    let (_, own) = (kind.run)(&first, &own_input).unwrap_or_else(|e| panic!("{what}: {e}"));
    for (((name, got), (frozen_name, want)), (_, now)) in frames.iter().zip(f.output).zip(&own) {
        assert_eq!(name, frozen_name, "{what}");
        let want = if name == "fit_predict" {
            cut_at_read::identified::split(
                f.name,
                got,
                &from_ipc(want),
                now,
                &input,
                &format!("{what}: {name}"),
            )
        } else {
            from_ipc(want)
        };
        let (got, want) = cut_at_read::split(f.name, got, &want, &format!("{what}: {name}"));
        for c in want.columns() {
            let g = got
                .column(c.name())
                .unwrap_or_else(|_| panic!("{what}: {name}.{} is gone", c.name()));
            let (m, o) = parted_by(g.as_materialized_series(), c.as_materialized_series());
            if m > 0.0 || o > 0 {
                moved.push(format!("{name}.{}: {m:.2e}, {o} other", c.name()));
            }
            most = most.max(m);
            other += o;
        }
    }
    if std::env::var_os("RHEON_PRINT_MOVES").is_some() {
        eprintln!(
            "{what}: at most {most:.3e} of 1 + |frozen|, {other} other cells: {}",
            moved.join("; ")
        );
    }
    assert!(
        most <= bound && other <= cells,
        "{what}: the continuation parts from its frozen one by {most:.3e} of 1 + |frozen| \
         (bound {bound}) and in {other} other cells (bound {cells}): {}",
        moved.join("; ")
    );
}
