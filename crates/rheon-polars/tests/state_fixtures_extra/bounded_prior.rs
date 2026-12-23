//! `bank_bounded_prior`: `ewridge` fits under `coef_min` and `coef_max`
//! beside a prior, over a noise gate that opens on some rows and not on
//! others: a parent's prior plain, in a window, under a rare `solve_every`,
//! unstandardized and on the slopes alone, and a column's prior under the
//! rare schedule.
//!
//! Schema 75's file is rheon 2.2.0's own, written by its released wheel from
//! these specs and this stream (PLAN 886). 2.2.0 kept no readiness for such a
//! fit, and served every row of one under `prior_from` ungated; one under a
//! `coef_prior` column it withheld. The file is held to rule 5's
//! ninety-eighth exception ([`held`]).

use super::*;
use rheon_polars::rheon_core::ClockValue;

const G: usize = 2;
const TICKS: usize = 40;
/// The rows before the save: 24 clocks of the two groups.
const FIRST: usize = 24 * G;

/// The children under `prior_from`, served by 2.2.0 whatever their gate.
const FROM_PARENT: [&str; 5] = ["plain", "window", "rare", "raw", "slopes"];

/// Each spec's JSON, which the script that ran 2.2.0's wheel read from here.
const SPECS: [&str; 7] = [
    r#"{"name": "parent", "model": {"type": "ewridge", "ridge": 0.05}, "targets": ["y"], "features": ["x0", "x1", "x2", "x3"], "clock": "t", "half_life": 4.0, "gap_cap": 1000.0, "weight": "w"}"#,
    r#"{"name": "plain", "model": {"type": "ewridge", "ridge": 0.05, "prior_from": "parent", "prior_weight": 1.0, "coef_min": -0.3, "coef_max": 0.4}, "targets": ["y"], "features": ["x0", "x1", "x2", "x3"], "clock": "t", "half_life": 4.0, "gap_cap": 1000.0, "weight": "w", "group": "g", "max_error_inflation": 1.2}"#,
    r#"{"name": "window", "model": {"type": "ewridge", "ridge": 0.05, "prior_from": "parent", "prior_weight": 1.0, "coef_min": -0.3, "coef_max": 0.4, "window_size": 12.0}, "targets": ["y"], "features": ["x0", "x1", "x2", "x3"], "clock": "t", "half_life": 4.0, "gap_cap": 1000.0, "weight": "w", "group": "g", "max_error_inflation": 1.2}"#,
    r#"{"name": "rare", "model": {"type": "ewridge", "ridge": 0.05, "prior_from": "parent", "prior_weight": 1.0, "coef_min": -0.3, "coef_max": 0.4, "solve_every": 5.0, "max_rows_between_solves": 1000}, "targets": ["y"], "features": ["x0", "x1", "x2", "x3"], "clock": "t", "half_life": 4.0, "gap_cap": 1000.0, "weight": "w", "group": "g", "max_error_inflation": 1.2}"#,
    r#"{"name": "raw", "model": {"type": "ewridge", "ridge": 0.05, "standardize": false, "prior_from": "parent", "prior_weight": 1.0, "coef_min": -0.3, "coef_max": 0.4}, "targets": ["y"], "features": ["x0", "x1", "x2", "x3"], "clock": "t", "half_life": 4.0, "gap_cap": 1000.0, "weight": "w", "group": "g", "max_error_inflation": 1.2}"#,
    r#"{"name": "slopes", "model": {"type": "ewridge", "ridge": 0.05, "prior_from": "parent", "prior_weight": 1.0, "prior_include_intercept": false, "coef_min": -0.3, "coef_max": 0.4}, "targets": ["y"], "features": ["x0", "x1", "x2", "x3"], "clock": "t", "half_life": 4.0, "gap_cap": 1000.0, "weight": "w", "group": "g", "max_error_inflation": 1.2}"#,
    r#"{"name": "column", "model": {"type": "ewridge", "ridge": 0.05, "coef_prior": "p_col", "prior_weight": 1.0, "coef_min": -0.3, "coef_max": 0.4, "solve_every": 5.0, "max_rows_between_solves": 1000}, "targets": ["y"], "features": ["x0", "x1", "x2", "x3"], "clock": "t", "half_life": 4.0, "gap_cap": 1000.0, "weight": "w", "group": "g", "max_error_inflation": 1.2}"#,
];

fn specs() -> Vec<Spec> {
    SPECS
        .iter()
        .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
        .collect()
}

/// Two groups, a row of each at every clock, around a pooled truth, with
/// weights over two decades: a group's Kish size crosses the gate's floor
/// back and forth.
fn frame() -> DataFrame {
    const B: [[f64; 4]; G] = [[0.4, 0.7, -0.5, 0.2], [0.1, 0.5, -0.2, 0.6]];
    let mut r = lcg(886);
    let (mut t, mut g, mut y, mut w) = (vec![], vec![], vec![], vec![]);
    let mut x: [Vec<f64>; 4] = Default::default();
    for tick in 0..TICKS {
        for (group, b) in B.iter().enumerate() {
            let row = [r(), r(), r(), r()];
            let mut target = 0.5;
            for (b, v) in b.iter().zip(row) {
                target += b * v;
            }
            target += 0.5 * r();
            let u = (r() + 1.0) * 0.5;
            t.push(tick as f64);
            g.push(group as i64);
            y.push(target);
            w.push(0.05 + 5.0 * u * u * u * u);
            for (col, v) in x.iter_mut().zip(row) {
                col.push(v);
            }
        }
    }
    let prior: Vec<Series> = (0..G * TICKS)
        .map(|_| Series::new("".into(), &[0.5, 0.4, 0.4, -0.4, 0.3]))
        .collect();
    let [x0, x1, x2, x3] = x;
    df!("t" => t, "g" => g, "x0" => x0, "x1" => x1, "x2" => x2, "x3" => x3, "y" => y, "w" => w,
        "p_col" => prior)
    .unwrap()
}

pub(crate) fn first() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = kept_bank(specs()).unwrap();
    bank.fit_predict(&df.slice(0, FIRST)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(FIRST as i64, G * TICKS - FIRST),
    )
}

/// The loaded bank's `predict` of the first clock, then its `fit_predict`.
pub(crate) fn run(bytes: &[u8], input: &DataFrame) -> Ran {
    let bank = Bank::load_bytes(bytes, Some(&specs()))?;
    let head = input.slice(0, G);
    let read = DataFrame::new(G, bank.predict(&head).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let (again, mut frames) = bank_run_of(&specs(), bytes, input)?;
    frames.insert(0, ("predict".into(), read));
    Ok((again, frames))
}

pub(crate) fn kept(schema: u32, name: &str) -> bool {
    schema == 75 && name == "bank_bounded_prior"
}

fn get<'a>(v: &'a rmpv::Value, key: &str) -> Option<&'a rmpv::Value> {
    v.as_map()?
        .iter()
        .find(|(k, _)| k.as_str() == Some(key))
        .map(|(_, v)| v)
}

/// Every `ewridge` state under a prior in the file, in file order.
fn prior_fits<'a>(v: &'a rmpv::Value, out: &mut Vec<&'a rmpv::Value>) {
    if get(v, "beta").is_some()
        && get(v, "ready").is_some()
        && get(v, "cfg")
            .and_then(|c| get(c, "prior_weight"))
            .is_some_and(|w| !w.is_nil())
    {
        out.push(v);
    }
    match v {
        rmpv::Value::Map(m) => m.iter().for_each(|(_, v)| prior_fits(v, out)),
        rmpv::Value::Array(a) => a.iter().for_each(|v| prior_fits(v, out)),
        _ => {}
    }
}

/// For each child spec and group, whether the file holds its fit with no
/// readiness: finite coefficients, no `edf` and no system.
fn unread(bytes: &[u8]) -> Vec<Vec<bool>> {
    let v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    let mut fits = Vec::new();
    prior_fits(&v, &mut fits);
    assert_eq!(fits.len(), (SPECS.len() - 1) * G, "a fit a child and group");
    let of = |m: &rmpv::Value| {
        let ready = get(m, "ready").unwrap();
        let slot = |k: &str| ready_first(get(ready, k).unwrap());
        let beta = get(m, "beta").unwrap();
        let fit = beta.as_array().is_some_and(|b| {
            b[0].as_array()
                .unwrap()
                .iter()
                .all(|c| c.as_f64().is_some_and(f64::is_finite))
        });
        fit && !slot("edf").as_f64().is_some_and(f64::is_finite)
            && slot("system_of").as_u64() == Some(u64::MAX)
    };
    fits.chunks(G)
        .map(|c| c.iter().map(|m| of(m)).collect())
        .collect()
}

fn ready_first(v: &rmpv::Value) -> &rmpv::Value {
    &v.as_array().expect("a list over the slots")[0]
}

fn field(df: &DataFrame, spec: &str, name: &str) -> Series {
    df.column(spec)
        .unwrap()
        .struct_()
        .unwrap()
        .field_by_name(name)
        .unwrap()
}

fn served(df: &DataFrame, spec: &str) -> Vec<bool> {
    let p = field(df, spec, "pred_y");
    p.f64()
        .unwrap()
        .iter()
        .map(|v| v.is_some_and(f64::is_finite))
        .collect()
}

/// `bytes` with every bound taken out, of the specs and of the fits alike:
/// the same rows' sums and the same prior, read by the unbounded solve, whose
/// gate the bounded one is held to.
fn unbounded(bytes: &[u8]) -> Vec<u8> {
    fn strip(v: &mut rmpv::Value) {
        match v {
            rmpv::Value::Map(m) => {
                for (k, v) in m {
                    if matches!(k.as_str(), Some("coef_min" | "coef_max" | "constraint")) {
                        *v = rmpv::Value::Nil;
                    } else {
                        strip(v);
                    }
                }
            }
            rmpv::Value::Array(a) => a.iter_mut().for_each(strip),
            _ => {}
        }
    }
    let mut v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    strip(&mut v);
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &v).unwrap();
    rheon_polars::reseal(&out)
}

/// 2.2.0's file, fed one clock at a time through a save and a load at each.
///
/// At every clock and in every child under `prior_from`: a group whose saved
/// fit has no readiness is served, as 2.2.0 served it, and one whose fit this
/// build has solved is served exactly where the same state without its bounds
/// is. The child under a `coef_prior` column is never served for want of a
/// readiness, and waits for its solve as 2.2.0 had it wait. `predict` and `groups(at)` agree with `fit_predict`
/// throughout, one chunk gives what the clocks one at a time gave, and
/// `predict` alone, which keeps no solve, serves for good.
pub(crate) fn held(f: &Fixture, what: &str) {
    let (bytes, input) = (unhex(f.state), from_ipc(f.input));
    let current = frozen::ALL.iter().find(|c| c.name == f.name).unwrap();
    assert!(
        input.equals_missing(&from_ipc(current.input)),
        "{what}: another stream"
    );
    let old = from_ipc(f.output[1].1);
    let old_read = from_ipc(f.output[0].1);
    for (name, n) in FROM_PARENT
        .map(|n| (n, true))
        .into_iter()
        .chain([("column", false)])
    {
        assert!(served(&old, name).iter().all(|s| *s == n), "{what}: {name}");
        assert!(
            served(&old_read, name).iter().all(|s| *s == n),
            "{what}: {name}"
        );
    }
    assert!(
        unread(&bytes).iter().flatten().all(|u| *u),
        "{what}: a fit of 2.2.0's with a readiness"
    );

    let children: Vec<&str> = FROM_PARENT.into_iter().chain(["column"]).collect();
    let bare: Vec<Spec> = SPECS
        .iter()
        .map(|t| t.replace(r#", "coef_min": -0.3, "coef_max": 0.4"#, ""))
        .map(|t| serde_json::from_str(&t).unwrap())
        .collect();
    let (again, whole) = run(&bytes, &input).unwrap_or_else(|e| panic!("{what}: {e}"));
    let (resaved, _) = run(&again, &input).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
    let whole = &whole[1].1;

    let load = |b: &[u8]| Bank::load_bytes(b, Some(&specs())).unwrap();
    let frame_of = |cols: Vec<Column>| DataFrame::new(G, cols).unwrap();
    let mut state = bytes.clone();
    let mut free = unbounded(&bytes);
    let mut spans = vec![[0usize; G]; children.len()];
    let (mut gated, mut opened) = (0, 0);
    for tick in 0..input.height() / G {
        let rows = input.slice((tick * G) as i64, G);
        let was = unread(&state);
        let mut bank = load(&state);
        let ready = bank
            .groups_table_at(
                &(0..SPECS.len()).collect::<Vec<_>>(),
                Some(ClockValue::F64((FIRST / G + tick) as f64)),
            )
            .unwrap();
        let read = frame_of(bank.predict(&rows).unwrap());
        // Reading keeps no solve: the state is the one it was.
        assert!(
            bank.save_bytes().unwrap() == state || tick == 0,
            "{what}: {tick}"
        );
        let got = frame_of(bank.fit_predict(&rows).unwrap());
        state = bank.save_bytes().unwrap();
        let mut twin = Bank::load_bytes(&free, Some(&bare)).unwrap();
        let unbounded = frame_of(twin.fit_predict(&rows).unwrap());
        free = twin.save_bytes().unwrap();

        for (c, name) in children.iter().enumerate() {
            let what = format!("{what}: {name} at clock {}", FIRST / G + tick);
            let rows_got = served(&got, name);
            let own = served(&unbounded, name);
            let said: Vec<bool> = {
                let mask: BooleanChunked = ready
                    .column("spec")
                    .unwrap()
                    .str()
                    .unwrap()
                    .iter()
                    .map(|s| Some(s == Some(*name)))
                    .collect();
                let r = ready.filter(&mask).unwrap();
                r.column("ready")
                    .unwrap()
                    .bool()
                    .unwrap()
                    .iter()
                    .map(|b| b == Some(true))
                    .collect()
            };
            for g in 0..G {
                let want = if was[c][g] && *name != "column" {
                    spans[c][g] += 1;
                    true
                } else {
                    gated += usize::from(!own[g]);
                    opened += usize::from(own[g]);
                    own[g]
                };
                assert_eq!(rows_got[g], want, "{what}, group {g}");
                assert_eq!(said[g], want, "{what}, group {g}: groups(at)");
            }
            for f in ["pred_y", "withheld_reason"] {
                let at = field(&got, name, f);
                same_series(&what, &field(&read, name, f), &at, 0.0);
                let part = field(whole, name, f).slice((tick * G) as i64, G);
                same_series(&what, &part, &at, 0.0);
            }
        }
    }
    assert!(gated > 50 && opened > 25, "{what}: {gated} and {opened}");
    // The rows served whatever their gate: up to and with the one whose own
    // read runs the slot's next solve, the first after the load but where
    // the schedule is rare.
    assert_eq!(
        spans,
        [[1; G], [1; G], [3; G], [1; G], [1; G], [0; G]],
        "{what}"
    );
    // A column's prior: withheld until that solve, as 2.2.0 withheld it.
    assert_eq!(served(whole, "column")[..2 * G], [false; 2 * G], "{what}");
    assert!(!unread(&state).iter().flatten().any(|u| *u), "{what}");

    // `predict` alone, at any later clock the window still holds a row of.
    let bank = load(&bytes);
    for tick in 0..8 {
        let read = frame_of(bank.predict(&input.slice((tick * G) as i64, G)).unwrap());
        for name in FROM_PARENT {
            assert_eq!(served(&read, name), [true; G], "{what}: {name}, {tick} on");
        }
    }
}

/// No fit this build saves is taken for one of 2.2.0's, at any row of the
/// stream.
#[test]
fn no_fit_of_this_build_lacks_its_readiness() {
    let df = frame();
    let mut bank = kept_bank(specs()).unwrap();
    for tick in 0..TICKS {
        bank.fit_predict(&df.slice((tick * G) as i64, G)).unwrap();
        let bytes = bank.save_bytes().unwrap();
        assert!(!unread(&bytes).iter().flatten().any(|u| *u), "clock {tick}");
    }
}
