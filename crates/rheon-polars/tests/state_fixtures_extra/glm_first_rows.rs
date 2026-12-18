//! Mid-buffer `glm` bank fixture (`bank_refit_span`) under F13 (`GATE-01`;
//! review 2026-12-11, FABLE-A F13; rule 5's seventy-second exception): while a refit is
//! pending on a log or logit link beside an intercept, the waiting recursion
//! starts from `g(ȳ)` once the level's SE meets `max_se`, and a row after a
//! `WAITING_CAP`-cut step is withheld as `not_identified`.
//!
//! Kept `v72/` `bank_refit_span` states (and `v73/`'s, until task 791) were saved before F13
//! (no waiting level), so their bytes differ from the current fixture's.
//! Each loads with `cut_step = false`, saves bytes that load back the same
//! (tier (a)), and continues to the bit on every row and field except rows
//! immediately after a `WAITING_CAP`-cut step before commit, where
//! `withheld_reason` becomes `"not_identified"` and `pred_*` / `resid_*`
//! become null while learning continues to the bit.

use super::*;

pub(crate) fn kept(schema: u32, name: &str) -> bool {
    schema == 72 && name == "bank_refit_span"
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

/// On a [`kept`] bank frame:
/// - Group `"e"` (first seen after the load at row 47 of the continuation)
///   starts fresh under F13, so its `counts` cells are held to the current
///   fixture's `now` to the bit.
/// - On existing groups' rows where `got`'s `withheld_reason` is
///   `"not_identified"` and `want`'s was null (immediately following a
///   `WAITING_CAP`-cut step while `!refit.done`), verify `pred_*` and
///   `resid_*` are null in `got` and take those cells into `want` so every
///   other row and column is held to the bit.
pub(crate) fn cut_withheld(
    schema: u32,
    f: &Fixture,
    frame: &str,
    got: &DataFrame,
    want: DataFrame,
    now: &str,
) -> DataFrame {
    let name = f.name;
    if !kept(schema, name) {
        return want;
    }
    let want = if matches!(frame, "fit_predict" | "summary") {
        let now_df = from_ipc(now);
        let inp = from_ipc(f.input);
        let keys = if frame == "fit_predict" {
            inp.column("g").unwrap().str().unwrap().clone()
        } else {
            want.column("group").unwrap().str().unwrap().clone()
        };
        let is_new: BooleanChunked = keys.iter().map(|g| Some(g == Some("e"))).collect();
        let cols: Vec<Column> = want
            .columns()
            .iter()
            .map(|w| {
                let n = now_df.column(w.name()).unwrap();
                let ws = w.as_materialized_series().cast(n.dtype()).unwrap();
                n.as_materialized_series()
                    .zip_with(&is_new, &ws)
                    .unwrap()
                    .into_column()
            })
            .collect();
        DataFrame::new(want.height(), cols).unwrap()
    } else {
        want
    };
    let columns: Vec<Column> = want
        .columns()
        .iter()
        .map(|w| {
            let ws = w.as_materialized_series();
            let (DataType::Struct(_), Ok(g)) = (ws.dtype(), got.column(w.name())) else {
                return w.clone();
            };
            let (wst, gst) = (
                ws.struct_().unwrap(),
                g.as_materialized_series().struct_().unwrap().clone(),
            );
            let (Ok(gr), Ok(wr)) = (
                gst.field_by_name("withheld_reason")
                    .and_then(|s| s.cast(&DataType::String)),
                wst.field_by_name("withheld_reason")
                    .and_then(|s| s.cast(&DataType::String)),
            ) else {
                return w.clone();
            };
            let (Ok(grs), Ok(wrs)) = (gr.str(), wr.str()) else {
                return w.clone();
            };
            let mask: BooleanChunked = (0..grs.len())
                .map(|i| grs.get(i) == Some("not_identified") && wrs.get(i).is_none())
                .collect();
            if !mask.any() {
                return w.clone();
            }
            let fields: Vec<Series> = wst
                .fields_as_series()
                .into_iter()
                .map(|f| {
                    let fname = f.name().as_str();
                    let is_cut_field = fname == "withheld_reason"
                        || fname.starts_with("pred_")
                        || fname.starts_with("resid_");
                    if !is_cut_field {
                        return f;
                    }
                    let gf = gst.field_by_name(fname).unwrap();
                    if fname != "withheld_reason" {
                        // Every cut-withheld row must leave pred/resid null.
                        for i in 0..mask.len() {
                            if mask.get(i) == Some(true) {
                                assert!(
                                    gf.is_null().get(i).unwrap_or(false),
                                    "v{schema}/{name} {}.{fname} row {i}: expected null on cut row",
                                    w.name()
                                );
                            }
                        }
                    }
                    gf.zip_with(&mask, &f).unwrap()
                })
                .collect();
            StructChunked::from_series(ws.name().clone(), ws.len(), fields.iter())
                .unwrap()
                .with_outer_validity(wst.rechunk_validity())
                .into_series()
                .into_column()
        })
        .collect();
    DataFrame::new(want.height(), columns).unwrap()
}
