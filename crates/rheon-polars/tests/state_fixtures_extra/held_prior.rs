//! `bank_held_prior` (task 626, schema 73): rows held for their labels
//! under a column `coef_prior`, each keeping its own row's prior after its
//! features, under an `embargo`, a `label_clock` (two targets, the prior
//! broadcast to both) and a formula target. The current set freezes that
//! form non-empty, and its continuation learns the rows held at the save
//! with their own priors. Schema 72's set holds the files rheon 2.1.0 wrote
//! from the same streams (this one's, and `bank_stale_prior`'s), whose held
//! rows keep no prior: the loader gives each NaN, what a null in the column
//! gives, and each file is held to rule 5's forty-fifth exception
//! ([`kept_rows_given_no_prior`]).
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

/// `bank_stale_prior` (review 2026-12-11, GAP-01; new at 74, so its kept
/// file, 2.1.0's, holds no flag and no prior): `labelled` under a label time that differs by row, 6 units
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

/// Whether `name` of `schema` holds a residual spread folded unscaled on the
/// rows its column gave no prior for, as 2.2.0 folded it (rule 5's
/// hundred-and-fourth exception, PLAN 888).
pub(crate) fn unscaled_spread(schema: u32, name: &str) -> bool {
    schema == 75 && name == "bank_stale_prior"
}

/// The most such a spread may lie above the current fixture's: just over the
/// largest of the four, 0.43% (macOS arm64, 2026-12-24).
const SPREAD_ABOVE: f64 = 5e-3;

/// Walk two states of one shape and collect each leaf that differs, under the
/// key it is in: its two numbers, or `None` where either is no float.
fn parted(
    a: &rmpv::Value,
    b: &rmpv::Value,
    key: &str,
    out: &mut Vec<(String, Option<(f64, f64)>)>,
) {
    use rmpv::Value;
    let bits = |v: &Value| {
        let mut out = Vec::new();
        rmpv::encode::write_value(&mut out, v).unwrap();
        out
    };
    if bits(a) == bits(b) {
        return;
    }
    match (a, b) {
        (Value::Map(x), Value::Map(y))
            if x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.0 == q.0) =>
        {
            for ((k, v), (_, w)) in x.iter().zip(y) {
                parted(v, w, k.as_str().unwrap_or("?"), out);
            }
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
            for (v, w) in x.iter().zip(y) {
                parted(v, w, key, out);
            }
        }
        (Value::F64(x), Value::F64(y)) => out.push((key.into(), Some((*x, *y)))),
        _ => out.push((key.into(), None)),
    }
}

/// What parts `again` from `current` beyond the exception: nothing, where
/// `sig2` and `resid_var` alone differ, each above the current by at most
/// [`SPREAD_ABOVE`] for both targets, and the checksum with them.
fn beyond_the_spread(again: &[u8], current: &[u8]) -> Result<(), String> {
    let read = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
    let mut out = Vec::new();
    parted(&read(again), &read(current), "", &mut out);
    let mut keys = Vec::new();
    for (key, pair) in &out {
        match pair {
            None if key == "checksum" => continue,
            Some((x, y))
                if (key == "sig2" || key == "resid_var")
                    && x > y
                    && x / y - 1.0 <= SPREAD_ABOVE =>
            {
                keys.push(key.as_str());
            }
            _ => return Err(format!("{key}: {pair:?}")),
        }
    }
    keys.sort_unstable();
    if keys == ["resid_var", "resid_var", "sig2", "sig2"] {
        Ok(())
    } else {
        Err(format!("the spreads that differ: {keys:?}"))
    }
}

/// A kept file of [`unscaled_spread`]: loaded and saved, it is the current
/// fixture but for the four spreads, and it saves bytes that load back the
/// same. Its frames are held to the bit as every kept file's are.
pub(crate) fn spread_tier_a(kind: &Kind, again: &[u8], current: &Fixture, f: &Fixture, what: &str) {
    beyond_the_spread(again, &unhex(current.state)).unwrap_or_else(|e| panic!("{what}: {e}"));
    let (resaved, _) =
        (kind.run)(again, &from_ipc(f.input)).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
}

/// The relaxation is one kept file's, and of it the four spreads alone: any
/// other field changed, a spread too far off, below the current one or not
/// moved, is refused.
#[test]
fn the_unscaled_spread_is_one_files_and_nothing_else_in_it() {
    let files: Vec<_> = previous_sets()
        .into_iter()
        .flat_map(|(schema, set)| set.iter().map(move |f| (schema, f.name)))
        .filter(|(schema, name)| unscaled_spread(*schema, name))
        .collect();
    assert_eq!(files, [(75, "bank_stale_prior")]);
    if regenerating() {
        return;
    }

    /// Multiply the first float at or under every `keys` field by `by`.
    fn scale(v: &mut rmpv::Value, keys: &[&str], by: f64, n: &mut usize) {
        fn first(v: &mut rmpv::Value, by: f64) -> bool {
            match v {
                rmpv::Value::F64(x) => {
                    *x *= by;
                    true
                }
                rmpv::Value::Array(a) => a.iter_mut().any(|v| first(v, by)),
                _ => false,
            }
        }
        match v {
            rmpv::Value::Map(m) => {
                for (k, v) in m {
                    if k.as_str().is_some_and(|k| keys.contains(&k)) {
                        *n += usize::from(first(v, by));
                    } else {
                        scale(v, keys, by, n);
                    }
                }
            }
            rmpv::Value::Array(a) => a.iter_mut().for_each(|v| scale(v, keys, by, n)),
            _ => {}
        }
    }
    let current = frozen::ALL
        .iter()
        .find(|f| f.name == "bank_stale_prior")
        .unwrap();
    let current = unhex(current.state);
    let sets = previous_sets();
    let kept = sets.iter().find(|(schema, _)| *schema == 75).unwrap().1;
    let kept = kept.iter().find(|f| f.name == "bank_stale_prior").unwrap();
    let (again, _) = stale_run(&unhex(kept.state), &from_ipc(kept.input)).unwrap();
    beyond_the_spread(&again, &current).unwrap();
    assert!(beyond_the_spread(&current, &current).is_err(), "not moved");
    for (keys, by) in [
        (["sig2", "sig2"], 1.01),
        (["resid_var", "resid_var"], 0.99),
        (["wsig", "resid_w"], 1.0 + 1e-9),
        (["beta", "beta"], 1.0 + 1e-9),
    ] {
        let mut v = rmpv::decode::read_value(&mut &again[..]).unwrap();
        let mut n = 0;
        scale(&mut v, &keys, by, &mut n);
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &v).unwrap();
        assert!(n > 0, "{keys:?}: no such field");
        assert!(beyond_the_spread(&bytes, &current).is_err(), "{keys:?}");
    }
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

/// A case's loader and continuation, [`run`] or [`stale_run`].
type Run = fn(&[u8], &DataFrame) -> Ran;

/// [`WIDTHS`] of `bank_stale_prior`'s one spec, `labelled`.
const STALE_WIDTHS: [(usize, usize); 1] = [(2, 6)];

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

/// Whether `name` of `schema` is a file rheon 2.1.0 wrote, whose held
/// rows keep no prior of their own (rule 5's forty-fifth exception).
pub(crate) fn given_none(schema: u32, name: &str) -> bool {
    schema < 73 && (name == "bank_held_prior" || name == "bank_stale_prior")
}

/// A kept file of [`given_none`] (rule 5's forty-fifth exception, the
/// user's, 2026-12-05): it loads through this build's loader, its held rows
/// keep their features alone and are each given a prior of NaN, and what it
/// saves loads back to the same bytes. That such a state goes on to the bit
/// as one written with those NaN priors does is held by
/// `held_prior_loader.rs` against a file of the current schema; until task
/// 791 it was held here too, against the kept file restamped at 73, a
/// schema no release carried, which is refused since. It is not
/// held to its own frozen frames, which 2.1.0 wrote by learning each
/// released row with the releasing row's prior, nor to the current
/// fixture's bytes, whose rows before the save were learned with their own.
pub(crate) fn kept_rows_given_no_prior(f: &Fixture, what: &str) {
    let kept = unhex(f.state);
    let input = from_ipc(f.input);
    let (run, widths): (Run, &[(usize, usize)]) = if f.name == "bank_stale_prior" {
        (stale_run, &STALE_WIDTHS)
    } else {
        (run, &WIDTHS)
    };
    let (again, frames) = run(&kept, &input).unwrap_or_else(|e| panic!("{what}: {e}"));
    let old = held_xs(&kept);
    let new = held_xs(&again);
    assert_eq!(old.len(), widths.len(), "{what}");
    for (si, (old, new)) in old.iter().zip(&new).enumerate() {
        let (nf, width) = widths[si];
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
    assert!(!frames.is_empty(), "{what}: no frame");
    let (resaved, _) = run(&again, &input).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
}
