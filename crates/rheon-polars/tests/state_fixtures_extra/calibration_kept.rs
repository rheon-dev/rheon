//! A state saved before the diagnostics read a clocked `embargo` as the
//! target's horizon, whose calibration read it then (review 2026-12-11,
//! HSP-01; rule 5's sixty-fifth exception). Such a state keeps the horizon its
//! calibration reads, and the readers the horizon moved -- the breaks'
//! long-run factor, Breusch and Pagan's and RESET's sandwiches with Ljung
//! and Box's lag sums, the robust sandwich's lags on the clock -- start
//! their forms on the clock empty at the load; every other sum goes on.
//!
//! No build of the old layout can be run here, so the old file is put
//! together from two this build writes of the same rows, which share the
//! model (the diagnostics do not feed it): `P`, the moved readers with no
//! horizon (`horizon_span = 0`, as every release read a clocked embargo),
//! and `C`, the calibration alone under the embargo's horizon on the clock.
//! The old file is `F`'s, this build's of the full spec, with `P`'s
//! accumulators of the moved readers in each slot, at schema 72 (2.1.0's,
//! the first release whose calibration read the clock).
use super::*;
use rheon_codec::BankFiles;

/// One spec of each clock: the full one, as the old file's.
const FULL: &[&str] = &[
    r#"{"name": "ck_num", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 6.0, "gap_cap": 50.0, "weight": "w", "min_weight": 0.0, "min_settled_frac": 0.0, "max_error_inflation": "inf", "embargo": 1.5, "emit_calibration": true, "emit_breaks": true, "emit_specification": true, "emit_robust_se": true, "coef_every": 0}"#,
    r#"{"name": "ck_ts", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "ts", "half_life": "6s", "gap_cap": "1m", "weight": "w", "min_weight": 0.0, "min_settled_frac": 0.0, "max_error_inflation": "inf", "embargo": "1500ms", "emit_calibration": true, "emit_breaks": true, "emit_specification": true, "emit_robust_se": true, "coef_every": 0}"#,
];

/// The fields of the readers that restart, by prefix.
const RESTARTED: &[&str] = &[
    "cusum_",
    "break_wald_",
    "breusch_pagan_",
    "ramsey_reset_",
    "ljung_box_",
    "se_coef_hac",
];

fn full() -> Vec<Spec> {
    FULL.iter()
        .map(|t| serde_json::from_str(t).unwrap())
        .collect()
}

/// `P`: the moved readers, with no horizon and no calibration.
fn readers() -> Vec<Spec> {
    full()
        .into_iter()
        .map(|mut s| {
            s.emit_calibration = false;
            let zero = if s.clock.as_deref() == Some("ts") {
                r#""0s""#
            } else {
                "0.0"
            };
            s.horizon_span = Some(serde_json::from_str(zero).unwrap());
            s
        })
        .collect()
}

/// `C`: the calibration alone, under the embargo's horizon on the clock.
fn calibration() -> Vec<Spec> {
    full()
        .into_iter()
        .map(|mut s| {
            s.emit_breaks = false;
            s.emit_specification = false;
            s.emit_robust_se = false;
            s
        })
        .collect()
}

fn saved(specs: Vec<Spec>, df: &DataFrame) -> Vec<u8> {
    let mut bank = Bank::new(specs).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    bank.save_bytes().unwrap()
}

fn entry<'a>(m: &'a mut [(rmpv::Value, rmpv::Value)], key: &str) -> &'a mut rmpv::Value {
    &mut m
        .iter_mut()
        .find(|(k, _)| k.as_str() == Some(key))
        .unwrap_or_else(|| panic!("no {key:?}"))
        .1
}

/// Set `key` in a map, or add it.
fn set(m: &mut Vec<(rmpv::Value, rmpv::Value)>, key: &str, val: rmpv::Value) {
    match m.iter_mut().find(|(k, _)| k.as_str() == Some(key)) {
        Some((_, v)) => *v = val,
        None => m.push((key.into(), val)),
    }
}

fn map(v: &mut rmpv::Value) -> &mut Vec<(rmpv::Value, rmpv::Value)> {
    match v {
        rmpv::Value::Map(m) => m,
        other => panic!("not a map: {other:?}"),
    }
}

fn array(v: &mut rmpv::Value) -> &mut Vec<rmpv::Value> {
    match v {
        rmpv::Value::Array(a) => a,
        other => panic!("not an array: {other:?}"),
    }
}

/// Each spec's groups' `checks` lists, in order.
fn checks_of(file: &mut rmpv::Value) -> Vec<&mut Vec<rmpv::Value>> {
    let states = array(entry(map(file), "states"));
    let mut out = Vec::new();
    for groups in states.iter_mut() {
        for pair in array(groups).iter_mut() {
            let state = &mut array(pair)[1];
            let persisted = entry(map(state), "persisted");
            out.push(array(entry(map(persisted), "checks")));
        }
    }
    out
}

/// The old file: `F`'s, this build's of the full spec, with `P`'s breaks,
/// specification sets and robust sandwiches in each slot, at schema 72.
fn old_file(f: &[u8], p: &[u8]) -> Vec<u8> {
    const MOVED: [&str; 3] = ["breaks", "specification", "sandwich"];
    let mut v = rmpv::decode::read_value(&mut &f[..]).unwrap();
    let mut pv = rmpv::decode::read_value(&mut &p[..]).unwrap();
    let theirs: Vec<Vec<Vec<rmpv::Value>>> = checks_of(&mut pv)
        .into_iter()
        .map(|list| {
            list.iter_mut()
                .map(|c| MOVED.iter().map(|k| entry(map(c), k).clone()).collect())
                .collect()
        })
        .collect();
    let lists = checks_of(&mut v);
    assert_eq!(lists.len(), theirs.len(), "the same groups");
    let mut grafted = 0;
    for (list, theirs) in lists.into_iter().zip(theirs) {
        assert_eq!(list.len(), theirs.len());
        for (c, theirs) in list.iter_mut().zip(theirs) {
            for (k, val) in MOVED.iter().zip(theirs) {
                set(map(c), k, val);
            }
            grafted += 1;
        }
    }
    assert!(grafted > 0);
    *entry(map(&mut v), "version") = rmpv::Value::from(72u32);
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &v).unwrap();
    rheon_polars::reseal(&out)
}

fn continued(bytes: &[u8], specs: &[Spec], rest: &DataFrame) -> (Bank, DataFrame) {
    let mut bank = Bank::load_bytes(bytes, Some(specs)).unwrap();
    let cols = bank.fit_predict(rest).unwrap();
    (bank, DataFrame::new(rest.height(), cols).unwrap())
}

fn fields(df: &DataFrame, name: &str) -> Vec<Series> {
    df.column(name)
        .unwrap()
        .as_materialized_series()
        .struct_()
        .unwrap()
        .fields_as_series()
}

/// The old file loads under its spec and says what restarted, once a spec.
/// From the load the calibration and the fit go on to the bit as `C`'s
/// own continuation; every field but the restarted readers' as `P`'s; the
/// restarted readers' forms on the clock are held in what it saves, and
/// the state re-saves stably. (Each group's restarted forms equal a fresh
/// group's at the load: `bank::old_horizon`'s unit tests.)
#[test]
fn a_calibration_on_the_clock_keeps_its_horizon_and_the_readers_restart() {
    let df = frame();
    let rest = df.slice(SPLIT as i64, N - SPLIT);
    let (p, c) = (saved(readers(), &df), saved(calibration(), &df));
    let old = old_file(&saved(full(), &df), &p);
    // Before: it did not load.
    let mut bank = Bank::load_bytes(&old, Some(&full()))
        .unwrap_or_else(|e| panic!("the old file is refused: {e}"));
    let said: Vec<String> = bank
        .take_notices()
        .into_iter()
        .filter(|n| n.contains("start from the load, empty, on the clock"))
        .collect();
    assert_eq!(said.len(), FULL.len(), "{said:?}");
    assert!(bank.specs().iter().all(|s| s.horizon_span.is_none()));
    let cols = bank.fit_predict(&rest).unwrap();
    let got = DataFrame::new(rest.height(), cols).unwrap();
    let (_, by_c) = continued(&c, &calibration(), &rest);
    let (_, by_p) = continued(&p, &readers(), &rest);
    for s in full() {
        let mine = fields(&got, &s.name);
        let find = |name: &str| mine.iter().find(|f| f.name().as_str() == name).unwrap();
        let mut held = 0;
        for want in fields(&by_c, &s.name) {
            same_series(
                &format!("{}.{} as C's", s.name, want.name()),
                find(want.name()),
                &want,
                0.0,
            );
            held += 1;
        }
        let mut moved = 0;
        for want in fields(&by_p, &s.name) {
            if RESTARTED.iter().any(|p| want.name().starts_with(p)) {
                moved += 1;
                continue;
            }
            same_series(
                &format!("{}.{} as P's", s.name, want.name()),
                find(want.name()),
                &want,
                0.0,
            );
            held += 1;
        }
        assert!(
            held > 0 && moved > 0,
            "{}: {held} held, {moved} restarted",
            s.name
        );
        // The restarted readers read: a number on a row after the load.
        for f in mine.iter().filter(|f| f.name().starts_with("break_wald_")) {
            assert!(
                f.f64().unwrap().iter().flatten().any(f64::is_finite),
                "{}.{}: never read after the load",
                s.name,
                f.name()
            );
        }
    }
    // What it saves holds the forms on the clock, and loads back, under
    // the spec and under none, to the same bytes.
    let again = bank.save_bytes().unwrap();
    let mut v = rmpv::decode::read_value(&mut &again[..]).unwrap();
    for list in checks_of(&mut v) {
        for c in list.iter_mut() {
            let breaks = array(entry(map(c), "breaks"));
            assert!(
                breaks
                    .iter_mut()
                    .all(|b| map(b).iter().any(|(k, _)| k.as_str() == Some("clock")))
            );
        }
    }
    for given in [None, Some(full())] {
        let mut back = Bank::load_bytes(&again, given.as_deref()).unwrap();
        assert!(
            back.take_notices()
                .iter()
                .all(|n| !n.contains("empty, on the clock"))
        );
        assert!(back.save_bytes().unwrap() == again, "not stable");
    }
}

/// ARCH LM beside the calibration on the clock has no form under the
/// horizon the calibration keeps: the state is refused saying so, and not
/// as damage.
#[test]
fn arch_lm_beside_a_calibration_on_the_clock_is_refused_with_its_cause() {
    let df = frame();
    let old = old_file(&saved(full(), &df), &saved(readers(), &df));
    let mut v = rmpv::decode::read_value(&mut &old[..]).unwrap();
    for spec in array(entry(map(&mut v), "specs")).iter_mut() {
        set(map(spec), "emit_arch_lm", rmpv::Value::Boolean(true));
    }
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &v).unwrap();
    let e = Bank::load_bytes(&rheon_polars::reseal(&out), None)
        .err()
        .expect("loads");
    assert!(
        e.contains("emit_arch_lm") && e.contains("Build the bank again"),
        "{e}"
    );
    assert!(!e.contains("damaged"), "{e}");
}
