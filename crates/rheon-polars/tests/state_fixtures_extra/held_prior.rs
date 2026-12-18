//! `bank_held_prior` (task 626, schema 73): rows held for their labels
//! under a column `coef_prior`, each keeping its own row's prior after its
//! features, under an `embargo`, a `label_clock` (two targets, the prior
//! broadcast to both) and a formula target. The current set freezes that
//! form non-empty, and its continuation learns the rows held at the save
//! with their own priors. Schema 72's set holds the file rheon 2.1.0 wrote
//! from the same stream, whose held rows keep no prior: the loader gives
//! each NaN, what a null in the column gives, and the file is held to rule
//! 5's forty-fifth exception ([`kept_rows_given_no_prior`]).
//! `tests/held_prior_loader.rs` holds the same loader on a 72 file made
//! from this build's. `bank_stale_prior` (schema 74) is `labelled` under
//! a label time per row, whose held rows include ones learned with the
//! prior in place (review 2026-12-11, GAP-01).
use super::*;
use rheon_codec::BankFiles;

pub(crate) fn specs() -> Vec<Spec> {
    [
        r#"{"name": "embargoed", "model": {"type": "ewridge", "coef_prior": "pc", "prior_weight": 3.0, "solve_every": 0.0, "max_rows_between_solves": 1}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "embargo": 3.0, "coef_every": 0.0}"#,
        r#"{"name": "labelled", "model": {"type": "ewridge", "coef_prior": "pc", "prior_weight": 3.0, "solve_every": 0.0, "max_rows_between_solves": 1}, "targets": ["y", "z"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "label_clock": "lt", "coef_every": 0.0}"#,
        r#"{"name": "ahead", "model": {"type": "ewridge", "coef_prior": "pc", "prior_weight": 3.0}, "features": ["x0", "x1"],
            "targets": [{"name": "fwd", "formula": ["-", ["rewm_mean", ["col", "mid"],
                {"half_life": 2.0, "window_size": 4.0}], ["col", "mid"]]}],
            "clock": "t", "gap_cap": 50.0, "half_life": 20.0, "embargo": 4.0}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

/// The bank's stream with a second target `z`, a label time `lt` 2.5
/// units after each row, and a column prior `pc` of three floats a row,
/// drifting, null on every eleventh row from the fourth.
fn frame_with_prior() -> DataFrame {
    let mut df = frame();
    let t: Vec<f64> = df
        .column("t")
        .unwrap()
        .f64()
        .unwrap()
        .into_no_null_iter()
        .collect();
    let y: Vec<f64> = df
        .column("y")
        .unwrap()
        .f64()
        .unwrap()
        .into_no_null_iter()
        .collect();
    let z: Vec<f64> = y
        .iter()
        .zip(&t)
        .map(|(y, t)| 0.5 * y + (0.3 * t).sin())
        .collect();
    let lt: Vec<f64> = t.iter().map(|t| t + 2.5).collect();
    let pc: Vec<Option<Series>> = (0..N)
        .map(|i| {
            let d = 0.01 * i as f64;
            (i % 11 != 3).then(|| Series::new("".into(), &[0.2 + d, 1.5 - d, -0.8 + 0.5 * d]))
        })
        .collect();
    let pc: ListChunked = pc.into_iter().collect();
    for c in [
        Series::new("z".into(), z),
        Series::new("lt".into(), lt),
        pc.into_series().with_name("pc".into()),
    ] {
        df.with_column(c.into()).unwrap();
    }
    df
}

pub(crate) fn first() -> (Vec<u8>, DataFrame) {
    let df = frame_with_prior();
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

/// `bank_stale_prior` (review 2026-12-11, GAP-01; new at 74, so no kept
/// file): `labelled` under a label time that differs by row, 6 units
/// after every fifth row and 0.5 after the rest. The rows after a row of
/// the long delay have earlier labels than its own, so each is held
/// flagged `stale_prior` and learned with the prior in place; the bank
/// keeps the newest label time it has seen (`latest_label`).
fn stale_specs() -> Vec<Spec> {
    specs()
        .into_iter()
        .filter(|s| s.name == "labelled")
        .collect()
}

fn frame_with_label_per_row() -> DataFrame {
    let mut df = frame_with_prior();
    let t: Vec<f64> = df
        .column("t")
        .unwrap()
        .f64()
        .unwrap()
        .into_no_null_iter()
        .collect();
    let lt: Vec<f64> = t
        .iter()
        .enumerate()
        .map(|(i, t)| t + if i % 5 == 0 { 6.0 } else { 0.5 })
        .collect();
    df.with_column(Series::new("lt".into(), lt).into()).unwrap();
    df
}

pub(crate) fn stale_first() -> (Vec<u8>, DataFrame) {
    let df = frame_with_label_per_row();
    let mut bank = Bank::new(stale_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

pub(crate) fn stale_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&stale_specs(), bytes, input)
}

/// The current `bank_stale_prior` freezes both new forms non-empty: held
/// rows flagged `stale_prior` beside ones that are not, and the bank's
/// `latest_label` (rule 5; review 5, B1 and D3).
#[test]
fn the_stale_prior_fixture_freezes_its_forms() {
    if regenerating() {
        return;
    }
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "bank_stale_prior")
        .expect("the bank_stale_prior fixture");
    let v = rmpv::decode::read_value(&mut &unhex(f.state)[..]).unwrap();
    fn flags(v: &rmpv::Value, out: &mut Vec<bool>) {
        match v {
            rmpv::Value::Map(m) => {
                if m.iter().any(|(k, _)| k.as_str() == Some("arrived")) {
                    out.push(m.iter().any(|(k, v)| {
                        k.as_str() == Some("stale_prior") && v.as_bool() == Some(true)
                    }));
                    return;
                }
                m.iter().for_each(|(_, v)| flags(v, out));
            }
            rmpv::Value::Array(a) => a.iter().for_each(|v| flags(v, out)),
            _ => {}
        }
    }
    let mut held = Vec::new();
    flags(&v, &mut held);
    assert!(held.iter().any(|s| *s), "no held row is stale: {held:?}");
    assert!(
        held.iter().any(|s| !*s),
        "every held row is stale: {held:?}"
    );
    let latest = v
        .as_map()
        .and_then(|m| m.iter().find(|(k, _)| k.as_str() == Some("latest_label")))
        .map(|(_, l)| l.as_array().map_or(0, Vec::len));
    assert_eq!(latest, Some(1), "the bank keeps no latest_label");
}

/// Each held row's `xs` in a state file, by its spec's index: every map
/// that is a held row (it has `xs` and `arrived`) under that spec's
/// groups.
fn held_xs(bytes: &[u8]) -> Vec<Vec<Vec<f64>>> {
    fn walk(v: &rmpv::Value, out: &mut Vec<Vec<f64>>) {
        match v {
            rmpv::Value::Map(m) => {
                let get = |k: &str| m.iter().find(|(key, _)| key.as_str() == Some(k));
                if let (Some((_, xs)), Some(_)) = (get("xs"), get("arrived")) {
                    let xs = xs.as_array().expect("xs is an array");
                    out.push(xs.iter().map(|x| x.as_f64().expect("a float")).collect());
                    return;
                }
                m.iter().for_each(|(_, v)| walk(v, out));
            }
            rmpv::Value::Array(a) => a.iter().for_each(|v| walk(v, out)),
            _ => {}
        }
    }
    let v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    let states = v
        .as_map()
        .and_then(|m| m.iter().find(|(k, _)| k.as_str() == Some("states")))
        .map(|(_, s)| s.as_array().expect("a list a spec").clone())
        .expect("the file's states");
    states
        .iter()
        .map(|groups| {
            let mut out = Vec::new();
            walk(groups, &mut out);
            out
        })
        .collect()
}

/// The floats each spec's held row keeps: its features and its prior.
const WIDTHS: [(usize, usize); 3] = [(2, 3), (2, 6), (2, 3)];

/// The current file freezes the new form non-empty: every spec holds rows,
/// each its features and then its own prior, finite where its row's
/// column was not null (rule 5; review 5, B1 and D3).
#[test]
fn the_held_prior_fixture_freezes_its_forms() {
    if regenerating() {
        return;
    }
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "bank_held_prior")
        .expect("the bank_held_prior fixture");
    for (si, rows) in held_xs(&unhex(f.state)).iter().enumerate() {
        let (nf, width) = WIDTHS[si];
        assert!(!rows.is_empty(), "spec {si} holds no row");
        assert!(rows.iter().all(|xs| xs.len() == nf + width), "spec {si}");
        assert!(
            rows.iter().any(|xs| xs[nf..].iter().all(|p| p.is_finite())),
            "spec {si}: no held row keeps a prior"
        );
    }
}

/// Whether `name` of `schema` is the file rheon 2.1.0 wrote, whose held
/// rows keep no prior of their own (rule 5's forty-fifth exception).
pub(crate) fn given_none(schema: u32, name: &str) -> bool {
    schema < 73 && name == "bank_held_prior"
}

/// `kept` as the loader is to read it: each held row given a prior of NaN
/// after its features, and the file's version set to 73, sealed again.
fn with_nan_priors(kept: &[u8]) -> Vec<u8> {
    fn walk(v: &mut rmpv::Value, width: usize, held: &mut usize) {
        match v {
            rmpv::Value::Map(m) => {
                let is_held = m.iter().any(|(k, _)| k.as_str() == Some("arrived"));
                for (k, v) in m.iter_mut() {
                    match (is_held, k.as_str(), v) {
                        (true, Some("xs"), rmpv::Value::Array(xs)) => {
                            xs.extend((0..width).map(|_| rmpv::Value::F64(f64::NAN)));
                            *held += 1;
                        }
                        (_, _, v) => walk(v, width, held),
                    }
                }
            }
            rmpv::Value::Array(a) => a.iter_mut().for_each(|v| walk(v, width, held)),
            _ => {}
        }
    }
    let mut v = rmpv::decode::read_value(&mut &kept[..]).unwrap();
    let rmpv::Value::Map(m) = &mut v else {
        panic!("a bank file is a map")
    };
    let mut held = 0;
    for (k, val) in m.iter_mut() {
        match (k.as_str(), val) {
            (Some("version"), val) => *val = rmpv::Value::from(73u32),
            (Some("states"), rmpv::Value::Array(specs)) => {
                for (si, groups) in specs.iter_mut().enumerate() {
                    walk(groups, WIDTHS[si].1, &mut held);
                }
            }
            _ => {}
        }
    }
    assert!(held > 0, "the kept file holds rows");
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &v).unwrap();
    rheon_polars::reseal(&out)
}

/// A kept file of [`given_none`] (rule 5's forty-fifth exception, the
/// user's, 2026-12-05): it loads through this build's loader, its held rows
/// keep their features alone and are each given a prior of NaN, and it goes
/// on to the bit as the same state written at 73 with those NaN priors
/// does -- in the bytes it saves at once and in every frame of its
/// continuation; and what it saves loads back to the same bytes. It is not
/// held to its own frozen frames, which 2.1.0 wrote by learning each
/// released row with the releasing row's prior, nor to the current
/// fixture's bytes, whose rows before the save were learned with their own.
pub(crate) fn kept_rows_given_no_prior(f: &Fixture, what: &str) {
    let kept = unhex(f.state);
    let input = from_ipc(f.input);
    let (again, frames) = run(&kept, &input).unwrap_or_else(|e| panic!("{what}: {e}"));
    let old = held_xs(&kept);
    let new = held_xs(&again);
    assert_eq!(old.len(), WIDTHS.len(), "{what}");
    for (si, (old, new)) in old.iter().zip(&new).enumerate() {
        let (nf, width) = WIDTHS[si];
        assert!(!old.is_empty(), "{what}: spec {si} holds no row");
        assert_eq!(old.len(), new.len(), "{what}: spec {si}");
        for (o, n) in old.iter().zip(new) {
            assert_eq!(o.len(), nf, "{what}: spec {si} kept a prior of its own");
            assert_eq!(&n[..nf], &o[..], "{what}: spec {si}");
            assert!(
                n.len() == nf + width && n[nf..].iter().all(|p| p.is_nan()),
                "{what}: spec {si}: {n:?}"
            );
        }
    }
    let (want_again, want_frames) =
        run(&with_nan_priors(&kept), &input).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        again == want_again,
        "{what}: the loaded state is not the NaN form's"
    );
    assert_eq!(frames.len(), want_frames.len(), "{what}");
    for ((name, got), (_, want)) in frames.iter().zip(&want_frames) {
        same(&format!("{what}: {name}"), got, want, 0.0);
    }
    let (resaved, _) = run(&again, &input).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
}
