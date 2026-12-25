//! `hmm`'s `init_metric` (PLAN 906): `"raw"`, the default, seeds the states
//! by distances in the features' own units, as every release did, and
//! `"spread"` by distances in units of each feature's spread.
use crate::{Bank, Spec};
use polars::prelude::*;

const SAVED_AT: usize = 100;
const ROWS: usize = 700;

fn spec(metric: Option<&str>) -> Spec {
    let word = metric.map_or(String::new(), |m| format!(r#", "init_metric": "{m}""#));
    let text = format!(
        r#"{{"name": "h", "model": {{"type": "hmm", "n_components": 2, "precision_prior": 0.1, "warm_rows": 60{word}}}, "features": ["a", "b"], "half_life": 400.0, "group": "g"}}"#
    );
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

/// Two regimes of 20 rows apart in `a`, and noise in `b`, in a unit 50 times
/// as large. Group 1 starts before row [`SAVED_AT`], group 2 holds its first
/// rows there, and group 3 comes after it.
fn rows(from: usize, to: usize) -> DataFrame {
    let u = |i: usize, k: u64| {
        let mut z = (i as u64)
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(k.wrapping_mul(1_442_695_040_888_963_407));
        z ^= z >> 33;
        z = z.wrapping_mul(0xff51_afd7_ed55_8ccd);
        z ^= z >> 33;
        (z >> 11) as f64 / (1u64 << 53) as f64
    };
    let at: Vec<usize> = (from..to).collect();
    let a: Vec<f64> = (at.iter())
        .map(|&i| 3.0 * ((i / 20) % 2) as f64 + u(i, 1))
        .collect();
    let b: Vec<f64> = at.iter().map(|&i| 50.0 * u(i, 2)).collect();
    let g: Vec<i64> = (at.iter())
        .map(|&i| match i {
            _ if i >= SAVED_AT && i % 3 == 0 => 3,
            _ if i % 4 == 0 => 2,
            _ => 1,
        })
        .collect();
    df!("a" => &a, "b" => &b, "g" => &g).unwrap()
}

fn fit(bank: &mut Bank, df: &DataFrame) -> DataFrame {
    let cols = bank.fit_predict(df).unwrap();
    DataFrame::new(df.height(), cols).unwrap()
}

fn run(metric: Option<&str>) -> (Vec<u8>, DataFrame, Vec<u8>) {
    let mut bank = Bank::new(vec![spec(metric)]).unwrap();
    fit(&mut bank, &rows(0, SAVED_AT));
    let bytes = bank.save_bytes().unwrap();
    let went_on = fit(&mut bank, &rows(SAVED_AT, ROWS));
    (bytes, went_on, bank.save_bytes().unwrap())
}

/// How many times the state's maps hold `key`.
fn count(v: &rmpv::Value, key: &str) -> usize {
    match v {
        rmpv::Value::Map(m) => (m.iter())
            .map(|(k, v)| usize::from(k.as_str() == Some(key)) + count(v, key))
            .sum(),
        rmpv::Value::Array(a) => a.iter().map(|v| count(v, key)).sum(),
        _ => 0,
    }
}

fn held(bytes: &[u8], key: &str) -> usize {
    count(&rmpv::decode::read_value(&mut &bytes[..]).unwrap(), key)
}

/// Left out, the metric is `"raw"`, which the spec alone records; `"spread"`
/// starts every group otherwise, the one that holds its first rows at a save
/// and the one first met after it included, and goes on to the bit from the
/// file. Only a group that has not started holds the setting.
#[test]
fn the_metric_is_raw_unless_spread_is_given() {
    let (left_out, by_default, end) = run(None);
    let (raw_file, raw, raw_end) = run(Some("raw"));
    assert!(raw.equals_missing(&by_default));
    for bytes in [&left_out, &end, &raw_file, &raw_end] {
        assert_eq!(held(bytes, "seed_spread"), 0);
    }
    assert_eq!(held(&left_out, "init_metric"), 0);

    let (file, spread, end) = run(Some("spread"));
    let more = rows(SAVED_AT, ROWS);
    for g in [1, 2, 3] {
        let of = |df: &DataFrame| {
            let keep = more.column("g").unwrap().i64().unwrap().equal(g);
            df.filter(&keep).unwrap()
        };
        assert!(!of(&raw).equals_missing(&of(&spread)), "group {g}");
    }
    assert_eq!(held(&file, "seed_spread"), 1, "group 2 alone waits");
    assert_eq!(held(&end, "seed_spread"), 0, "every group has started");
    let given = spec(Some("spread"));
    let mut loaded = Bank::load_bytes(&file, Some(std::slice::from_ref(&given))).unwrap();
    assert!(fit(&mut loaded, &more).equals_missing(&spread));
    assert_eq!(loaded.save_bytes().unwrap(), end);
}
