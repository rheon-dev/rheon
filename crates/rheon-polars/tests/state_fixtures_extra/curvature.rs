//! `bank_curvature` and `bank_curvature_bag`: a bank whose `huber` and `quantile` leave the ridge to
//! the default of schema 78 (PLAN 1088 and 1089), which counts the features'
//! scales in the rows' own curvature. One feature is wild now and then, in
//! groups of which one is met only after the save; labels come late; a
//! `quantile` holds rows for its refit; and in the second bank a wrapper's
//! members take it too.

use super::*;
use rmpv::Value;

const ROWS: usize = 220;
const FIRST: usize = 180;

const SPECS: [&str; 4] = [
    r#"{"name": "q", "model": {"type": "quantile", "quantile": 0.8, "quantile_refit_rows": 0}, "targets": ["y", "z"], "features": ["x", "v"], "half_life": 60.0, "group": "g", "weight": "w"}"#,
    r#"{"name": "q_origin", "model": {"type": "quantile", "quantile": 0.5, "quantile_refit_rows": 190}, "targets": ["y"], "features": ["x", "v"], "clock": "t", "label_clock": "known", "half_life": "inf", "gap_cap": 9.0, "group": "g", "weight": "w", "fit_intercept": false}"#,
    r#"{"name": "h", "model": {"type": "huber", "huber_refit_rows": 60}, "targets": ["y"], "features": ["x", "v"], "half_life": 60.0, "group": "g", "weight": "w"}"#,
    r#"{"name": "h_rms", "model": {"type": "huber", "huber_scale": "rms"}, "targets": ["y", "z"], "features": ["x", "v"], "clock": "t", "embargo": 2.0, "half_life": "inf", "gap_cap": 9.0, "group": "g"}"#,
];
const BAG: [&str; 1] = [
    r#"{"name": "bag", "model": {"type": "online_bagging_regressor", "n_models": 2, "seed": 3, "base": {"type": "quantile", "quantile": 0.5, "quantile_refit_rows": 0}}, "targets": ["y"], "features": ["x", "v"], "half_life": 60.0, "group": "g"}"#,
];
/// The wrapper's models of a group: its two members and the base it copies.
const BAGGED: usize = 3;

fn specs(texts: &[&str]) -> Vec<Spec> {
    texts
        .iter()
        .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
        .collect()
}

fn frame() -> DataFrame {
    let mut r = lcg(1089);
    let (mut t, mut known, mut g) = (vec![], vec![], vec![]);
    let (mut x, mut v, mut y, mut z, mut w) = (vec![], vec![], vec![], vec![], vec![]);
    for i in 0..ROWS {
        let clock = 0.5 * i as f64;
        t.push(clock);
        known.push(clock + 0.5 * (1 + (i * 7) % 5) as f64);
        g.push(if i >= FIRST && i % 3 == 0 { "b" } else { "a" });
        let (a, b, noise) = (r(), r(), r() + r());
        x.push(if i % 41 == 27 { 1e5 } else { a });
        v.push(b);
        let line = 2.0 * a - b + 0.5;
        y.push((i % 19 != 3).then_some(line + noise));
        z.push(if i % 37 == 11 {
            50.0
        } else {
            line * (1.0 + noise)
        });
        w.push(if i % 23 == 9 { 0.0 } else { 1.0 + 0.25 * r() });
    }
    df!("t" => t, "known" => known, "g" => g, "x" => x, "v" => v, "y" => y, "z" => z, "w" => w)
        .unwrap()
}

fn first_of(texts: &[&str]) -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = Bank::new(specs(texts)).unwrap();
    bank.fit_predict(&df.slice(0, FIRST)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(FIRST as i64, ROWS - FIRST),
    )
}

pub(super) fn first() -> (Vec<u8>, DataFrame) {
    first_of(&SPECS)
}

pub(super) fn run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&specs(&SPECS), bytes, input)
}

pub(super) fn first_bag() -> (Vec<u8>, DataFrame) {
    first_of(&BAG)
}

pub(super) fn run_bag(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&specs(&BAG), bytes, input)
}

/// Every value under `v` that `key` names.
fn under<'a>(v: &'a Value, key: &str, out: &mut Vec<&'a Value>) {
    match v {
        Value::Map(m) => {
            for (k, x) in m {
                if k.as_str() == Some(key) {
                    out.push(x);
                }
                under(x, key, out);
            }
        }
        Value::Array(a) => a.iter().for_each(|x| under(x, key, out)),
        _ => {}
    }
}

/// Each spec saves the default it was built with, and each model that it
/// counts by the curvature; a group met after the load does too.
#[test]
fn a_bank_saves_the_ridge_its_models_take() {
    if regenerating() {
        return;
    }
    for (name, specs, models) in [
        ("bank_curvature", SPECS.len(), SPECS.len()),
        ("bank_curvature_bag", BAG.len(), BAGGED),
    ] {
        let f = frozen::ALL.iter().find(|f| f.name == name);
        let f = f.expect("the fixture");
        let mut bank = Bank::load_bytes(&unhex(f.state), None).unwrap();
        bank.fit_predict(&from_ipc(f.input)).unwrap();
        let after = bank.save_bytes().unwrap();
        for (bytes, groups) in [(unhex(f.state), 1), (after, 2)] {
            let v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
            let (mut pins, mut flags) = (vec![], vec![]);
            under(&v, "ridge", &mut pins);
            under(&v, "ridge_by_curvature", &mut flags);
            let pinned = Value::Map(vec![("curvature".into(), 1e-6.into())]);
            let pinned = pins.iter().filter(|p| **p == &pinned).count();
            assert_eq!(pinned, specs, "{pins:?}");
            assert_eq!(flags.len(), groups * models);
            assert!(flags.iter().all(|f| f.as_bool() == Some(true)));
        }
    }
}

/// A wrapper over `quantile` is new in schema 76, and a file of 76 or 77 holds
/// no pin of its members' ridge: its members, and those of a group met after
/// the load, go on as they were built, relative to every row's variance.
#[test]
fn a_wrapper_of_schema_77_goes_on_with_its_members_ridge() {
    fn unpin(v: &mut Value) {
        match v {
            Value::Map(m) => {
                m.iter_mut().for_each(|(k, x)| match k.as_str() {
                    Some("pinned") => {
                        let Value::Map(p) = x else { panic!("{x}") };
                        p.retain(|(k, _)| k.as_str() != Some("ridge"));
                    }
                    Some("version" | "schema_version") if x.as_u64() == Some(78) => {
                        *x = 77.into();
                    }
                    _ => unpin(x),
                });
            }
            Value::Array(a) => a.iter_mut().for_each(unpin),
            _ => {}
        }
    }
    let df = frame();
    let old = BAG[0].replace(
        r#""half_life""#,
        r#""pinned": {"ridge": {"relative": 1e-6}}, "half_life""#,
    );
    let mut bank = Bank::new(vec![serde_json::from_str(&old).unwrap()]).unwrap();
    bank.fit_predict(&df.slice(0, FIRST)).unwrap();
    let mut v = rmpv::decode::read_value(&mut &bank.save_bytes().unwrap()[..]).unwrap();
    unpin(&mut v);
    let mut file = Vec::new();
    rmpv::encode::write_value(&mut file, &v).unwrap();
    let file = rheon_polars::reseal(&file);
    let rest = df.slice(FIRST as i64, ROWS - FIRST);
    let want = bank.fit_predict(&rest).unwrap();
    let plain = [serde_json::from_str(BAG[0]).unwrap()];
    for specs in [None, Some(&plain[..])] {
        let mut loaded = Bank::load_bytes(&file, specs).unwrap();
        let got = loaded.fit_predict(&rest).unwrap();
        assert!(got[0].equals_missing(&want[0]));
    }
    // Built new, the wrapper does not.
    let mut new = Bank::new(plain.to_vec()).unwrap();
    new.fit_predict(&df.slice(0, FIRST)).unwrap();
    assert!(!new.fit_predict(&rest).unwrap()[0].equals_missing(&want[0]));
}
