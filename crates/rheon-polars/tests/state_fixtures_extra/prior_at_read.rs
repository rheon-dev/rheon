//! Kept `bank_parent_prior` states under two changes to how `ewridge` reads
//! `prior_weight`.
//!
//! `v72/` was saved before a prior beside a finite decay was settled at the
//! read (review 2026-12-11, FABLE-A F5 / GAP-02; rule 5's seventy-fourth
//! exception), without `fit_age` and `prior_clock`. Every kept set was saved
//! before the prior counted rows of the rows' decayed mean weight (PLAN 802;
//! the ninety-seventh), and keeps no mean: it loads with it at 1 for its
//! history and goes on under the new reading from its sums.
//!
//! Each loads, saves bytes that load back the same (tier (a)), leaves every
//! column of the spec without a prior bit-identical, leaves `weight_sum`,
//! `settled_frac`, and `withheld_reason` bit-identical on every prior spec,
//! and moves the prior specs' predictions, residuals and coefficients within
//! the measured bounds.

use super::*;

pub(crate) fn kept(schema: u32, name: &str) -> bool {
    schema < 76 && name == "bank_parent_prior"
}

pub(crate) fn tier_a(kind: &Kind, again: &[u8], current: &Fixture, f: &Fixture, what: &str) {
    assert!(
        again != unhex(current.state),
        "{what}: now converts exactly"
    );
    let (resaved, _) =
        (kind.run)(again, &from_ipc(f.input)).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
}

/// The specs of a kept fixture with a prior, with the largest move of an
/// output from its frozen continuation, against `1 + |frozen|`, just above
/// the measured one (macOS arm64, 2026-12-22): 1.73e-2 in `child_all` and
/// 4.60e-2 in `child_slopes` from either set, and in `child_col` 4.71e-2
/// from `v72/` and 4.29e-2 from `v75/`.
const PRIOR_SPECS: &[(&str, &str, f64)] = &[
    ("bank_parent_prior", "child_all", 2e-2),
    ("bank_parent_prior", "child_slopes", 5e-2),
    ("bank_parent_prior", "child_col", 5e-2),
];

/// On a [`kept`] bank frame, hold invariant fields (`weight_sum`,
/// `settled_frac`, `withheld_reason`) of every moved prior spec to the bit,
/// bound the moved prediction/residual/coef fields against `want`, and leave
/// every non-prior spec (e.g. `parent`) untouched for exact bit comparison.
pub(crate) fn split(
    schema: u32,
    fixture: &str,
    frame: &str,
    got: &DataFrame,
    want: &DataFrame,
    tol: f64,
    what: &str,
) -> (DataFrame, DataFrame) {
    if !kept(schema, fixture) {
        return (got.clone(), want.clone());
    }
    let (mut got, mut want) = (got.clone(), want.clone());
    // `coef` / `summary` frames carry a `spec` column rather than one struct
    // column per spec; check moved prior rows by bound and keep non-prior rows
    // exact.
    if matches!(frame, "coef" | "summary")
        && let (Ok(gs), Ok(ws)) = (got.column("spec"), want.column("spec"))
    {
        let prior_names: Vec<&str> = PRIOR_SPECS
            .iter()
            .filter(|(f, _, _)| *f == fixture)
            .map(|(_, s, _)| *s)
            .collect();
        let is_prior = |col: &Column| -> BooleanChunked {
            col.as_materialized_series()
                .str()
                .unwrap()
                .iter()
                .map(|s| Some(s.is_some_and(|n| prior_names.contains(&n))))
                .collect()
        };
        let mg = is_prior(gs);
        let mw = is_prior(ws);
        assert!(mg.iter().eq(mw.iter()), "{what}: spec column order changed");
        let gp = got.filter(&mg).unwrap();
        let wp = want.filter(&mw).unwrap();
        let mut max_m = 0.0f64;
        let mut other = 0usize;
        for (gc, wc) in gp.columns().iter().zip(wp.columns()) {
            let (m, o) = parted_by(gc.as_materialized_series(), wc.as_materialized_series());
            max_m = max_m.max(m);
            other += o;
        }
        if std::env::var_os("RHEON_PRINT_MOVES").is_some() {
            eprintln!(
                "{what} ({frame}): prior at read, {max_m:.6e} of 1 + |frozen|, {other} other cells"
            );
        }
        assert!(
            max_m <= 0.5 && other == 0,
            "{what} ({frame}): prior at read moved by {max_m:.6e}, {other} other cells"
        );
        let keep = !mg;
        return (got.filter(&keep).unwrap(), want.filter(&keep).unwrap());
    }
    for &(_, col, bound) in PRIOR_SPECS.iter().filter(|c| c.0 == fixture) {
        let (Ok(g), Ok(w)) = (got.column(col), want.column(col)) else {
            continue;
        };
        let gs = g.as_materialized_series();
        let ws = w.as_materialized_series();
        // Rule 8: weight_sum, settled_frac, and withheld_reason must stay exact.
        if let (DataType::Struct(_), DataType::Struct(_)) = (gs.dtype(), ws.dtype()) {
            let (gst, wst) = (gs.struct_().unwrap(), ws.struct_().unwrap());
            for keep_field in ["weight_sum", "settled_frac", "withheld_reason"] {
                if let (Ok(gf), Ok(wf)) =
                    (gst.field_by_name(keep_field), wst.field_by_name(keep_field))
                {
                    same_series(&format!("{what}.{col}.{keep_field}"), &gf, &wf, tol);
                }
            }
        }
        let (m, o) = parted_by(gs, ws);
        if std::env::var_os("RHEON_PRINT_MOVES").is_some() {
            eprintln!("{what}.{col}: prior at read, {m:.6e} of 1 + |frozen|, {o} other cells");
        }
        assert!(
            m <= bound && o == 0,
            "{what}.{col}: prior at read moved by {m:.6e} of 1 + |frozen| (bound {bound}) \
             and in {o} other cells (bound 0)"
        );
        got = got.drop(col).unwrap();
        want = want.drop(col).unwrap();
    }
    (got, want)
}
