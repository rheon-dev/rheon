//! The breaks' long-run factor (PLAN 596, the long-run factor, schema 74; rule 5's sixty-third
//! exception, the user's, 2026-12-11): under a horizon the factor is kept
//! as the ratio of the terms less their projection on the CUSUM's weights,
//! at four times the breaks' memory, read through its own degrees of
//! freedom. A kept state of schema 61 to 73 with `emit_breaks` under a
//! horizon held lag products of the raw terms, which are not read under the
//! new meaning: its factor restarts at the load, every other sum going on.
//!
//! `bank_breaks_factor` freezes the one form no other fixture writes: a
//! quantile fit's factor on the clock, whose ring entries are five wide
//! (the indicators' weight and score, the studentized residuals' weight,
//! `ω (z² − 1)` and `ω z`). And a robust sandwich under `horizon_rows`
//! with no lags written, the one fixture whose sandwich keeps the window
//! truncated at the horizon (`kernel`; review 1211, HSP-04, schema 74).
use super::*;
use rheon_codec::BankFiles;

/// The specs of `bank_breaks_factor`: a quantile fit's breaks under a
/// horizon on the clock (the embargo's), with uneven weights, and an
/// `ewridge`'s robust sandwich under a horizon of rows.
fn specs() -> Vec<Spec> {
    [
        r#"{"name": "qs_clock", "model": {"type": "quantile", "quantile": 0.8}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 6.0, "gap_cap": 50.0, "weight": "w", "min_weight": 0.0, "min_settled_frac": 0.0, "embargo": 1.5, "emit_breaks": true, "coef_every": 0}"#,
        r#"{"name": "rows_sandwich", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 30.0, "weight": "w", "min_weight": 0.0, "horizon_rows": 3, "emit_robust_se": true, "coef_every": 0}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

pub(crate) fn first() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = crate::kept_bank(specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        crate::kept_warmup(bank.save_bytes().unwrap()),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

pub(crate) fn run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&specs(), bytes, input)
}

/// The kept bank fixtures whose breaks read a horizon: `bank_diagnosed`
/// (both its specs under `horizon_rows`, the rows form, plain and quantile)
/// from schema 61, and `bank_horizon_span` (the clock form) at 73.
pub(crate) fn kept(schema: u32, name: &str) -> bool {
    (61..=73).contains(&schema) && matches!(name, "bank_diagnosed" | "bank_horizon_span")
}

/// What a [`kept`] bank's continuation may part from its frozen one by,
/// with no bound: `cusum_*` (and so `cusum_sq_*`) and `break_wald_*`, the
/// three fields the factor scales, on every row after the load, in every
/// spec with a horizon. `studentized_*` and every other field go on to the
/// bit.
pub(crate) const WITHIN: &[Within] = &[
    ("diagnosed", &["cusum_", "break_wald_"], f64::INFINITY),
    ("quantiled", &["cusum_", "break_wald_"], f64::INFINITY),
    ("hs_num", &["cusum_", "break_wald_"], f64::INFINITY),
    ("hs_ts", &["cusum_", "break_wald_"], f64::INFINITY),
    ("hs_span", &["cusum_", "break_wald_"], f64::INFINITY),
];

/// How many breaks slots in `v` keep the factor's group sums `fw`.
fn factors(v: &rmpv::Value) -> usize {
    match v {
        rmpv::Value::Map(m) => m
            .iter()
            .map(|(k, x)| usize::from(k.as_str() == Some("fw")) + factors(x))
            .sum(),
        rmpv::Value::Array(a) => a.iter().map(factors).sum(),
        _ => 0,
    }
}

/// Tier (a) for a [`kept`] state: `again`, the state this build saves on
/// loading the kept one and going on, is not the current fixture's (its
/// factor restarted at the load), holds a factor in every breaks slot the
/// current fixture does, and saves bytes that load back the same.
pub(crate) fn tier_a(kind: &Kind, again: &[u8], current: &Fixture, f: &Fixture, what: &str) {
    assert!(
        again != unhex(current.state),
        "{what}: the state converts to the current bytes exactly: take it out of factor_restarted"
    );
    let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
    let (ours, theirs) = (decode(again), decode(&unhex(current.state)));
    let want = factors(&theirs);
    assert!(want > 0, "{what}: the current fixture keeps no factor");
    assert_eq!(factors(&ours), want, "{what}: a slot without its factor");
    assert_eq!(
        factors(&decode(&unhex(f.state))),
        0,
        "{what}: a kept factor"
    );
    let (resaved, _) =
        (kind.run)(again, &from_ipc(f.input)).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
}

/// `want` with a [`WITHIN`] field's frozen number taken as null where
/// `got`'s is null and every earlier row of it is too: a factor restarted
/// at the load has no centred lag 0 to read on the first row after it, so
/// the three fields read nothing there, as a fresh stream's first row does.
/// `want` itself for a state that is not [`kept`].
pub(crate) fn leading_nulls(
    schema: u32,
    name: &str,
    got: &DataFrame,
    want: DataFrame,
) -> DataFrame {
    if !kept(schema, name) {
        return want;
    }
    let columns: Vec<Column> = want
        .columns()
        .iter()
        .map(|w| {
            let ws = w.as_materialized_series();
            let prefixes: Vec<&str> = WITHIN
                .iter()
                .filter(|(n, _, _)| *n == w.name().as_str())
                .flat_map(|(_, p, _)| p.iter().copied())
                .collect();
            let (DataType::Struct(_), Ok(g), false) =
                (ws.dtype(), got.column(w.name()), prefixes.is_empty())
            else {
                return w.clone();
            };
            let (wst, gst) = (
                ws.struct_().unwrap(),
                g.as_materialized_series().struct_().unwrap().clone(),
            );
            let fields: Vec<Series> = wst
                .fields_as_series()
                .into_iter()
                .map(|f| {
                    let Some(gf) = gst.field_by_name(f.name()).ok() else {
                        return f;
                    };
                    if !prefixes.iter().any(|p| f.name().starts_with(p)) || gf.len() != f.len() {
                        return f;
                    }
                    let lead = gf
                        .is_null()
                        .iter()
                        .take_while(|n| n.unwrap_or(false))
                        .count();
                    let take: BooleanChunked = (0..f.len()).map(|i| i < lead).collect();
                    gf.zip_with(&take, &f).unwrap()
                })
                .collect();
            StructChunked::from_series(ws.name().clone(), ws.len(), fields.iter())
                .unwrap()
                .with_outer_validity(wst.rechunk_validity())
                .into_series()
                .into_column()
        })
        .collect();
    let want = DataFrame::new(want.height(), columns).unwrap();
    if std::env::var_os("RHEON_PRINT_MOVES").is_some() {
        for (spec, prefixes, _) in WITHIN {
            let (Ok(g), Ok(w)) = (got.column(spec), want.column(spec)) else {
                continue;
            };
            let (g, w) = (
                g.as_materialized_series().struct_().unwrap().clone(),
                w.as_materialized_series().struct_().unwrap().clone(),
            );
            for f in w.fields_as_series() {
                if prefixes.iter().any(|p| f.name().starts_with(p)) {
                    let (by, other) = parted_by(&g.field_by_name(f.name()).unwrap(), &f);
                    eprintln!(
                        "factor_restarted v{schema}/{name} {spec}.{}: {by:.3e}, {other} other",
                        f.name()
                    );
                }
            }
        }
    }
    want
}
