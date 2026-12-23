//! The robust sandwiches' coverage sums (task 622, schema 73): a fit's
//! robust sandwich folds every row the fit learns into its bread and, from
//! readiness, a row with a residual into its meat, each meat read over its
//! share of the squared weight (`Cover`, `rheon_core::sandwich`).
//! `bank_robust_se_warming` is a bank saved before readiness, its bread
//! folded and its meat empty, continued past readiness; the current
//! `bank_robust_se_types`, saved after it, holds a bread folded from before
//! it. A kept bank of schema 72 with a robust sandwich is held to rule 5's
//! forty-seventh exception ([`rule`]).
use super::*;
use rheon_codec::BankFiles;

/// The specs of `bank_robust_se_warming` (schema 73, PLAN 622): each fit's
/// robust sandwich saved before readiness, its bread folded from the
/// fit's first row and its meat empty (`Cover`'s `all` above 0, `ready`
/// 0, no standard error), and continued past readiness: `rls` with HAC
/// lags, `ewridge` with `hc2`, `quantile` with the cluster member and its
/// density folded before readiness, and `huber`, whose bread folds a row
/// once the row is scored with a cut.
fn specs() -> Vec<Spec> {
    [
        r#"{"name": "warm_rls", "model": {"type": "rls"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 25.0, "gap_cap": 50.0, "weight": "w", "coef_every": 0.0, "emit_robust_se": true, "robust_se_lags": 2}"#,
        r#"{"name": "warm_ew", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 25.0, "gap_cap": 50.0, "weight": "w", "min_weight": 0.0, "max_error_inflation": "inf", "coef_every": 0.0, "emit_robust_se": true, "robust_se_types": ["hc0", "hc2"]}"#,
        r#"{"name": "warm_quantile", "model": {"type": "quantile", "quantile": 0.4}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 25.0, "gap_cap": 50.0, "session": "s", "session_gap": 1.0, "coef_every": 0.0, "emit_robust_se": true, "robust_se_types": ["hc0", "cluster"]}"#,
        r#"{"name": "warm_huber", "model": {"type": "huber"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 25.0, "gap_cap": 50.0, "coef_every": 0.0, "emit_robust_se": true}"#,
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

/// Every robust sandwich's coverage sums in a state file, `(all, ready,
/// hc2)` each, by its path.
fn covers(bytes: &[u8]) -> Vec<(String, [f64; 3])> {
    let v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    let mut out: Vec<(String, [f64; 3])> = Vec::new();
    for (p, v) in &all {
        let Some(at) = p.find(".cover.") else {
            continue;
        };
        let (head, field) = (&p[..at], &p[at + ".cover.".len()..]);
        let i = match field {
            "all" => 0,
            "ready" => 1,
            "hc2" => 2,
            _ => continue,
        };
        if out.last().is_none_or(|(h, _)| h != head) {
            out.push((head.to_owned(), [f64::NAN; 3]));
        }
        out.last_mut().unwrap().1[i] = v.as_f64().expect("a float");
    }
    out
}

/// The robust sandwiches' coverage forms (schema 73, PLAN 622; rule 5:
/// each form held non-empty): `bank_robust_se_types`, saved after
/// readiness, holds a bread folded from before it (`all` above `ready`
/// above 0, and `hc2` above 0); `bank_robust_se_warming`, saved before it,
/// a bread with no meat (`all` above 0, `ready` 0), for each of its four
/// fits.
#[test]
fn the_robust_sandwiches_freeze_their_coverage_forms() {
    if regenerating() {
        return;
    }
    let state = |name: &str| {
        unhex(
            frozen::ALL
                .iter()
                .find(|f| f.name == name)
                .unwrap_or_else(|| panic!("the {name} fixture"))
                .state,
        )
    };
    let after = covers(&state("bank_robust_se_types"));
    assert_eq!(after.len(), 2, "{after:?}");
    for (p, [all, ready, _]) in &after {
        assert!(*all > *ready && *ready > 0.0, "{p}: {all} {ready}");
    }
    assert!(
        after.iter().any(|(_, c)| c[2] > 0.0),
        "no hc2 coverage: {after:?}"
    );
    let before = covers(&state("bank_robust_se_warming"));
    assert_eq!(before.len(), 4, "{before:?}");
    for (p, [all, ready, _]) in &before {
        assert!(*all > 0.0 && *ready == 0.0, "{p}: {all} {ready}");
    }
    // Its continuation passes readiness: each fit's standard errors are
    // withheld at its first rows and read on its last.
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "bank_robust_se_warming")
        .unwrap();
    let out = from_ipc(f.output[0].1);
    for spec in ["warm_rls", "warm_ew", "warm_quantile", "warm_huber"] {
        let se = out
            .column(spec)
            .unwrap()
            .struct_()
            .unwrap()
            .field_by_name("se_coef_hc0")
            .unwrap();
        assert!(se.get(0).unwrap().is_null(), "{spec}: read at the load");
        assert!(
            !se.get(se.len() - 1).unwrap().is_null(),
            "{spec}: never read"
        );
    }
}

/// The kept bank fixtures whose banks hold a robust sandwich
/// (`emit_robust_se`) folded under 2.1.0's rule (rule 5's forty-seventh
/// exception, the user's, 2026-12-05; PLAN 622). From schema 73 a robust
/// sandwich's bread folds every row the fit learns and its meat, folded from
/// readiness as before, is read over the share of the squared weight it
/// folded (`Cover`, `rheon_core::sandwich`). A state of 72 or earlier kept
/// a bread of the meat's rows alone and no such sums, and the rows before
/// its save are gone, so no loader can build the bread this build reaches
/// from the same stream: it loads with the sums seeded at 0, a scale of 1,
/// its standard errors at the load the ones it was saved with. Each such
/// state loads, saves bytes that load back the same, and converts to the
/// current fixture's bytes but for its robust sandwiches and the robust
/// standard errors its last row keeps ([`without_robust_sandwich`]). Its
/// frames go on to the bit of its frozen ones: every row learned after the
/// load folds into both the bread and the meat, so the scale stays at
/// exactly one. `bank_diagnosed`, the other kept kind with a robust
/// sandwich, holds a window, so no kept schema of it is held to the current
/// bytes (the windowed states above); its frames go on to the bit as these
/// do. Its `quantile` instance, saved before the squared weights a
/// quantile fit's warm-up reads Kish's size from (rule 5's forty-ninth
/// exception, the user's, 2026-12-06), loads without them and keeps
/// reading its rows' count, which on its rows ends the warm-up where Kish's
/// size does (every other field converts): the comparison leaves the
/// squares out too.
pub(crate) const COVER_SEEDED: &[&str] = &["bank_robust_se_types"];

pub(crate) fn seeded(schema: u32, name: &str) -> bool {
    schema == 72 && COVER_SEEDED.contains(&name)
}

/// `v` with each robust sandwich, the robust standard errors a last row
/// keeps, a quantile fit's squared weights and the file's checksum taken
/// out of every map ([`COVER_SEEDED`]).
fn without_robust_sandwich(v: &rmpv::Value) -> rmpv::Value {
    match v {
        rmpv::Value::Map(m) => rmpv::Value::Map(
            m.iter()
                .filter(|(k, _)| {
                    !matches!(
                        k.as_str(),
                        Some(
                            "sandwich"
                                | "checksum"
                                | "se_coef_hc0"
                                | "se_coef_hc2"
                                | "se_coef_hac"
                                | "se_coef_cluster"
                                | "wsq"
                        )
                    )
                })
                .map(|(k, v)| (k.clone(), without_robust_sandwich(v)))
                .collect(),
        ),
        rmpv::Value::Array(a) => {
            rmpv::Value::Array(a.iter().map(without_robust_sandwich).collect())
        }
        v => v.clone(),
    }
}

/// [`COVER_SEEDED`]'s rule: the kept state, loaded and saved (`again`),
/// saves bytes that load back the same and is the current fixture's state
/// but for its robust sandwiches.
pub(crate) fn rule(kind: &Kind, again: &[u8], current: &Fixture, f: &Fixture, what: &str) {
    let (resaved, _) =
        (kind.run)(again, &from_ipc(f.input)).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
    // Compared as bytes, so a NaN is its own bits.
    let decode = |b: &[u8]| {
        let v = without_robust_sandwich(&rmpv::decode::read_value(&mut &b[..]).unwrap());
        let mut out = Vec::new();
        rmpv::encode::write_value(&mut out, &v).unwrap();
        out
    };
    assert!(
        decode(again) == decode(&unhex(current.state)),
        "{what}: loaded, the state is not the current fixture's but for its robust sandwiches"
    );
    assert!(
        again != unhex(current.state),
        "{what}: the state converts to the current bytes exactly: take it out of COVER_SEEDED"
    );
}

/// Whether `name` of `schema` is 2.1.0's own file of
/// `bank_robust_se_warming`, saved before readiness with no row in either
/// matrix of its sandwiches (2.1.0's bread took the meat's rows alone).
fn before_readiness(schema: u32, name: &str) -> bool {
    schema == 72 && name == "bank_robust_se_warming"
}

/// The largest move of each spec's `se_coef_*` from this build's own
/// continuation, against `1 + |own|`: measured on macOS arm64,
/// 2026-12-22, at 1.61e-2 (`warm_rls`), 1.59e-2 (`warm_ew`), 8.02e-2
/// (`warm_quantile`) and 1.30e-2 (`warm_huber`), each plus about a tenth.
const FROM_OWN: &[Within] = &[
    ("warm_rls", &["se_coef_"], 0.018),
    ("warm_ew", &["se_coef_"], 0.018),
    ("warm_quantile", &["se_coef_"], 0.089),
    ("warm_huber", &["se_coef_"], 0.0145),
];

/// The bounds [`own_standard_errors`]' fields are held to.
pub(crate) fn within(schema: u32, name: &str) -> Vec<Within> {
    if before_readiness(schema, name) {
        FROM_OWN.to_vec()
    } else {
        Vec::new()
    }
}

/// `want`, a [`before_readiness`] file's frozen frame, with each spec's
/// `se_coef_*` taken from `own`, the current fixture's (rule 5's
/// forty-seventh exception). 2.1.0's standard errors are of a bread of the
/// meat's rows alone, from readiness; this build's bread folds every row
/// the fit learns from the load, so a kept state gives them at the rows
/// this build's own continuation does, earlier than 2.1.0 did, and its
/// values are held to this build's own, whose bread holds the rows before
/// the save too. Its standard errors at the load are null, as saved.
pub(crate) fn own_standard_errors(
    schema: u32,
    name: &str,
    want: DataFrame,
    own: &DataFrame,
) -> DataFrame {
    if !before_readiness(schema, name) {
        return want;
    }
    let columns: Vec<Column> = want
        .columns()
        .iter()
        .map(|c| {
            let kst = c.struct_().unwrap();
            let ost = own.column(c.name()).unwrap().struct_().unwrap();
            let fields: Vec<Series> = kst
                .fields_as_series()
                .into_iter()
                .map(|f| {
                    if f.name().starts_with("se_coef_") {
                        ost.field_by_name(f.name()).unwrap()
                    } else {
                        f
                    }
                })
                .collect();
            StructChunked::from_series(c.name().clone(), want.height(), fields.iter())
                .unwrap()
                .with_outer_validity(kst.rechunk_validity())
                .into_series()
                .into_column()
        })
        .collect();
    DataFrame::new(want.height(), columns).unwrap()
}
