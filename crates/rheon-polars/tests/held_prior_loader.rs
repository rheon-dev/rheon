//! The loader of a schema-72 bank file whose rows held for their labels sat
//! beside a column `coef_prior` (task 626, rule 5). From 73 each held row
//! keeps its own row's prior after its features, and is learned with it at
//! its release; 72 kept no prior a row and learned a released row with the
//! releasing row's value, which could hold that row's target before its
//! prediction. A 72 held row is given no prior (NaN, a null in the
//! column): its own was never saved, and the releasing row's is the leak.
//!
//! A 72 file is this build's file with each held row's prior cut off and
//! its version set to 72, the one difference between the two layouts.

use polars::prelude::*;
use rheon_codec::BankFiles;
use rheon_polars::{Bank, Spec};

fn specs() -> Vec<Spec> {
    [
        r#"{"name": "embargoed", "model": {"type": "ewridge", "coef_prior": "pc", "prior_weight": 3.0, "solve_every": 0.0, "max_rows_between_solves": 1}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "embargo": 3.0, "coef_every": 0.0}"#,
        r#"{"name": "labelled", "model": {"type": "ewridge", "coef_prior": "pc", "prior_weight": 3.0, "solve_every": 0.0, "max_rows_between_solves": 1}, "targets": ["y", "z"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "label_clock": "lt", "coef_every": 0.0}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap())
    .collect()
}

/// Features, two targets, a label time 2.5 units after each row and a
/// column prior of three floats a row, broadcast to both of `labelled`'s
/// targets.
fn frame(n: usize) -> DataFrame {
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let x0: Vec<f64> = t.iter().map(|v| (v * 0.37).sin()).collect();
    let x1: Vec<f64> = t.iter().map(|v| (v * 0.11).cos()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 + 2.0 * x0[i] - x1[i] + 0.3 * (t[i] * 1.7).sin())
        .collect();
    let z: Vec<f64> = y.iter().zip(&x0).map(|(a, b)| 0.5 * a + b).collect();
    let lt: Vec<f64> = t.iter().map(|v| v + 2.5).collect();
    let pc: ListChunked = (0..n)
        .map(|i| {
            let d = 0.05 * i as f64;
            Some(Series::new("".into(), &[1.0 + d, 2.0 - d, -1.0 + d]))
        })
        .collect();
    let mut df = df!("t" => t, "x0" => x0, "x1" => x1, "y" => y, "z" => z, "lt" => lt).unwrap();
    df.with_column(pc.into_series().with_name("pc".into()).into())
        .unwrap();
    df
}

const N: usize = 80;
const SPLIT: usize = 40;
const FEATURES: usize = 2;

/// `bytes` with each held row's `xs` passed to `edit` and the file's
/// version set to `version` where given, sealed again.
fn edited(bytes: &[u8], version: Option<u64>, edit: &dyn Fn(&mut Vec<rmpv::Value>)) -> Vec<u8> {
    fn walk(v: &mut rmpv::Value, edit: &dyn Fn(&mut Vec<rmpv::Value>), held: &mut usize) {
        match v {
            rmpv::Value::Map(m) => {
                let is_held = m.iter().any(|(k, _)| k.as_str() == Some("arrived"));
                for (k, v) in m.iter_mut() {
                    match (is_held, k.as_str(), v) {
                        (true, Some("xs"), rmpv::Value::Array(xs)) => {
                            edit(xs);
                            *held += 1;
                        }
                        (_, _, v) => walk(v, edit, held),
                    }
                }
            }
            rmpv::Value::Array(a) => a.iter_mut().for_each(|v| walk(v, edit, held)),
            _ => {}
        }
    }
    let mut v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    let mut held = 0;
    walk(&mut v, edit, &mut held);
    assert!(held > 0, "the file holds rows");
    if let (Some(version), rmpv::Value::Map(m)) = (version, &mut v) {
        let (_, at) = m
            .iter_mut()
            .find(|(k, _)| k.as_str() == Some("version"))
            .expect("the envelope's version");
        *at = rmpv::Value::from(version);
    }
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &v).unwrap();
    rheon_polars::reseal(&out)
}

/// The bank `bytes` hold, its bytes saved again at once, and what it gives
/// on the rest of the stream.
fn continued(bytes: &[u8]) -> (Vec<u8>, DataFrame) {
    let mut bank = Bank::load_bytes(bytes, Some(&specs())).unwrap();
    let again = bank.save_bytes().unwrap();
    let rest = frame(N).slice(SPLIT as i64, N - SPLIT);
    let cols = bank.fit_predict(&rest).unwrap();
    (again, DataFrame::new(rest.height(), cols).unwrap())
}

fn saved() -> Vec<u8> {
    let mut bank = Bank::new(specs()).unwrap();
    bank.fit_predict(&frame(N).slice(0, SPLIT)).unwrap();
    bank.save_bytes().unwrap()
}

#[test]
fn a_schema_72_held_row_is_learned_with_no_prior() {
    let now = saved();
    let cut = |xs: &mut Vec<rmpv::Value>| xs.truncate(FEATURES);
    let nan = |xs: &mut Vec<rmpv::Value>| {
        for p in &mut xs[FEATURES..] {
            *p = rmpv::Value::F64(f64::NAN);
        }
    };
    let old = edited(&now, Some(72), &cut);
    let none = edited(&now, None, &nan);
    let (old_again, old_out) = continued(&old);
    let (none_again, none_out) = continued(&none);
    // Loaded, the 72 file is the 73 file whose held rows' priors are NaN,
    // in what it saves and in how it goes on, to the bit.
    assert_eq!(old_again, none_again);
    assert!(old_out.equals_missing(&none_out));
    // And that is not what the rows' own priors give: those are learned.
    let (_, own_out) = continued(&now);
    assert!(!own_out.equals_missing(&none_out));
}

#[test]
fn a_schema_73_held_row_without_its_prior_is_damage() {
    let now = saved();
    let cut = edited(&now, None, &|xs| xs.truncate(FEATURES));
    let e = Bank::load_bytes(&cut, Some(&specs()))
        .err()
        .expect("refused");
    assert!(
        e.contains("the rows it holds to learn later do not match this spec"),
        "{e}"
    );
}
