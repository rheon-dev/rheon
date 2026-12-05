//! `bank_held_prior` (task 626, schema 73): rows held for their labels
//! under a column `coef_prior`, each keeping its own row's prior after its
//! features, under an `embargo`, a `label_clock` (two targets, the prior
//! broadcast to both) and a formula target. The current set freezes that
//! form non-empty, and its continuation learns the rows held at the save
//! with their own priors. A kind new at 73, it has no kept file: the
//! loader that gives a schema-72 held row no prior (NaN, what a null in the
//! column gives) is held by `tests/held_prior_loader.rs`.
use super::*;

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
    let mut bank = Bank::new(specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

pub(crate) fn run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&specs(), bytes, input)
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
