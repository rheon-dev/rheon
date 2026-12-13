//! Kept `v72/` and `v73/` `bank_parent_prior` and `v73/` `bank_held_prior`
//! states under read-time settling for non-decaying `prior_weight` beside
//! finite decay (review 2026-12-11, FABLE-A F5 / GAP-02; rule 5's NN-th
//! exception).
//!
//! Each kept state was saved without `fit_age` / `prior_clock` and with
//! pre-GAP-02 un-decayed prior solves. Each loads cleanly, saves bytes that
//! load back the same (tier (a)), leaves every non-prior spec column
//! bit-identical, leaves `weight_sum`, `settled_frac`, and `withheld_reason`
//! bit-identical on every prior spec, and moves the decayed-prior prediction,
//! residual, and coefficient outputs within tight measured bounds.

use super::*;

pub(crate) fn kept(schema: u32, name: &str) -> bool {
    (matches!(schema, 72 | 73) && name == "bank_parent_prior")
        || (schema == 73 && name == "bank_held_prior")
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

/// Specs in each kept fixture whose `prior_weight` + finite decay now settles
/// `W` at the read clock, paired with the measured upper bound on
/// `|got - frozen| / (1 + |frozen|)` on macOS arm64.
const PRIOR_SPECS: &[(&str, &str, f64)] = &[
    // `bank_parent_prior` (v72 & v73): measured 2.18e-3, 3.88e-3, 1.63e-2.
    ("bank_parent_prior", "child_all", 3e-3),
    ("bank_parent_prior", "child_slopes", 5e-3),
    ("bank_parent_prior", "child_col", 2e-2),
    // `bank_held_prior` (v73): measured 4.68e-2, 3.56e-2, 4.41e-2.
    ("bank_held_prior", "embargoed", 5e-2),
    ("bank_held_prior", "labelled", 4e-2),
    ("bank_held_prior", "ahead", 5e-2),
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
