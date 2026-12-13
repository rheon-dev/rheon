//! The warm-up rules (review EWR-01, RUN-02, RUN-03 and STR-01, schema
//! 74): the noise statistic of a row the fit has not seen, the first solve
//! at Kish's size, `sigma` folded over each row's deflator, and a grid
//! ranked on a score of its own. A state of schema 73 or before keeps the
//! rules it was written under, by its streams' and models' flags, so the
//! bank fixtures are written in that form ([`kept_bank`], [`kept_warmup`])
//! and convert from the kept ones exactly; `bank_bound` freezes the form
//! since.
use super::*;

/// A bank of `specs` under the warm-up rules of the kept schemas, 73 and
/// before (review EWR-01, RUN-02 and STR-01): `ewridge`'s, `ar`'s,
/// `vector_ar`'s and `hawkes`' noise statistic in-sample, with `min_weight`
/// a weight floor, `sigma` the raw residuals' fold, and a grid ranked on
/// each slot's own `sigma` at `average_eta = 1`. Built by naming the old
/// rules in the specs (`error_inflation_form = "in_sample"`,
/// `selection_half_life = "own"`), which [`kept_warmup`] takes out of the
/// file again: so each stream holds the old rule by its own flags, as a
/// kept state loads, and the kept fixtures, which go on under those flags,
/// convert to these fixtures' bytes. A stream made after the save takes
/// the current rules, in both. The current rules are frozen by `bank_bound`.
pub(crate) fn kept_bank(specs: Vec<Spec>) -> Result<Bank, String> {
    let old = specs
        .into_iter()
        .map(|s| {
            let mut v = serde_json::to_value(&s).unwrap();
            let reads = matches!(
                v["model"]["type"].as_str(),
                Some("ewridge" | "ar" | "vector_ar" | "hawkes")
            );
            if reads && v.get("error_inflation_form").is_none() {
                v["error_inflation_form"] = "in_sample".into();
            }
            let ranks = v["emit_selected"] == true || v["emit_averaged"] == true;
            if ranks && v.get("selection_half_life").is_none() {
                v["selection_half_life"] = "own".into();
            }
            serde_json::from_value(v).unwrap()
        })
        .collect();
    Bank::new(old)
}

/// `bytes` with the keys [`kept_bank`] named taken out of its specs, so it
/// loads under the specs that do not name them; resealed where it held one.
pub(crate) fn kept_warmup(bytes: Vec<u8>) -> Vec<u8> {
    use rmpv::Value;
    fn walk(v: &mut Value, found: &mut usize) {
        match v {
            Value::Map(m) => {
                let before = m.len();
                m.retain(|(k, _)| {
                    !matches!(
                        k.as_str(),
                        Some("error_inflation_form" | "selection_half_life")
                    )
                });
                *found += before - m.len();
                m.iter_mut().for_each(|(_, v)| walk(v, found));
            }
            Value::Array(a) => a.iter_mut().for_each(|v| walk(v, found)),
            _ => {}
        }
    }
    let mut v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    let mut found = 0;
    walk(&mut v, &mut found);
    if found == 0 {
        return bytes;
    }
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &v).unwrap();
    rheon_polars::reseal(&out)
}

/// A bank of `specs` whose streams are in the form a state written before
/// schema 64 holds, set before its first row ([`kept_rules`]): an empty
/// chunk makes each ungrouped stream, its models unfed.
pub(crate) fn kept_rules_bank(specs: Vec<Spec>, df: &DataFrame) -> Bank {
    let mut fresh = kept_bank(specs.clone()).unwrap();
    fresh.fit_predict(&df.slice(0, 0)).unwrap();
    Bank::load_bytes(
        &kept_rules(&kept_warmup(fresh.save_bytes().unwrap())),
        Some(&specs),
    )
    .unwrap()
}

/// The specs of `bank_bound`, under the current warm-up rules: an `ewridge`
/// grid of two half-lives with its selection and average ranked on the
/// grid's score, `sigma` folded over each row's deflator, an `embargo`
/// holding rows across the save -- each held row's record carrying its
/// deflator -- and `ar`, whose fits read the bound.
fn bound_specs() -> Vec<Spec> {
    [
        r#"{"name": "bound_grid", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": [8.0, 40.0], "gap_cap": 50.0, "embargo": 2.0, "weight": "w", "emit_selected": true, "emit_averaged": true, "emit_sigma": true}"#,
        r#"{"name": "bound_ar", "model": {"type": "ar", "lags": 2}, "targets": ["y"], "features": [], "half_life": 30.0, "emit_sigma": true}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

pub(crate) fn bound_first() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = Bank::new(bound_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

pub(crate) fn bound_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&bound_specs(), bytes, input)
}

/// `hawkes` under the bound, on `bank_since_2_0`'s events.
fn bound_events_specs() -> Vec<Spec> {
    let text = r#"{"name": "events", "model": {"type": "hawkes", "kernel_decays": [0.8, 4.0]}, "targets": ["e0", "e1"], "features": [], "clock": "t", "half_life": 200.0, "gap_cap": 1e9}"#;
    vec![serde_json::from_str(text).unwrap()]
}

pub(crate) fn bound_events_first() -> (Vec<u8>, DataFrame) {
    let df = since_2_0_frame();
    let mut bank = Bank::new(bound_events_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SINCE_SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SINCE_SPLIT as i64, SINCE_N - SINCE_SPLIT),
    )
}

pub(crate) fn bound_events_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&bound_events_specs(), bytes, input)
}

/// The current form, frozen non-empty: each stream's flag, the grid's
/// scores, a held row's deflators and each model's form.
#[test]
fn the_bound_fixtures_freeze_the_current_form() {
    if regenerating() {
        return;
    }
    for (name, want) in [
        (
            "bank_bound",
            &[".bound_warmup", ".selection.", "inflation_form"][..],
        ),
        (
            "bank_bound_events",
            &[".bound_warmup", "inflation_form", ".q2"][..],
        ),
    ] {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("the {name} fixture"));
        let v = rmpv::decode::read_value(&mut unhex(f.state).as_slice()).unwrap();
        let mut all = Vec::new();
        leaves(&v, "", &mut all);
        for key in want {
            assert!(
                all.iter().any(|(p, _)| p.contains(key)),
                "{name}: no {key} in the file"
            );
        }
        assert!(
            all.iter()
                .filter(|(p, _)| p.ends_with(".bound_warmup"))
                .all(|(_, v)| v.as_bool() == Some(true)),
            "{name}: a stream in the kept form"
        );
    }
}

/// The kept kinds whose continuation makes a stream of a reading model in
/// a group new after the load, by the group column and the new groups'
/// keys: `frame()`'s groups are 25 rows each, so group 4 starts after the
/// save at row 80. Such a stream takes the current warm-up rules, in a kept
/// state as in the current fixture, whose rows it is held to; the streams
/// the kept state holds go on under their own rules, to the bit.
const NEW_AFTER_LOAD: &[(&str, &str, i64)] = &[
    ("bank_formula", "g", 4),
    ("bank_parent_prior", "g", 4),
    ("bank_plan525", "g", 4),
    ("checkpoint", "g", 4),
];

/// `want`, a kept fixture's frame of schema 73 or before, with the rows of
/// a group [`NEW_AFTER_LOAD`] names taken from `now`, the current
/// fixture's frame; `input` is the continuation's input, whose rows a
/// row-aligned frame's are.
pub(crate) fn new_after_load(
    schema: u32,
    kind: &str,
    input: &DataFrame,
    want: &DataFrame,
    now: &DataFrame,
) -> DataFrame {
    let Some(&(_, col, from)) = NEW_AFTER_LOAD.iter().find(|(k, _, _)| *k == kind) else {
        return want.clone();
    };
    if schema > 73 || want.height() != input.height() {
        return want.clone();
    }
    let new: BooleanChunked = input
        .column(col)
        .unwrap()
        .i64()
        .unwrap()
        .iter()
        .map(|g| Some(g.is_some_and(|g| g >= from)))
        .collect();
    assert!(new.any(), "{kind}: a group new after the load");
    let columns: Vec<Column> = want
        .columns()
        .iter()
        .map(|k| {
            let n = now.column(k.name()).unwrap();
            let k = k.as_materialized_series().cast(n.dtype()).unwrap();
            n.as_materialized_series()
                .zip_with(&new, &k)
                .unwrap()
                .into_column()
        })
        .collect();
    DataFrame::new(want.height(), columns).unwrap()
}

/// `bytes`, held to every stream having stayed in the kept form: no stream
/// a later row made sets either flag ([`kept_rules`]).
pub(crate) fn kept_throughout(bytes: Vec<u8>) -> Vec<u8> {
    let mut all = Vec::new();
    leaves(
        &rmpv::decode::read_value(&mut &bytes[..]).unwrap(),
        "",
        &mut all,
    );
    let set: Vec<&String> = all
        .iter()
        .filter(|(p, v)| {
            [
                ".ungated_spread",
                ".weighted_autocorr",
                ".ungated_drift",
                ".min_weight_output_only",
            ]
            .iter()
            .any(|flag| p.ends_with(flag))
                && v.as_bool() == Some(true)
        })
        .map(|(p, _)| p)
        .collect();
    assert!(set.is_empty(), "streams in the current form: {set:?}");
    bytes
}
