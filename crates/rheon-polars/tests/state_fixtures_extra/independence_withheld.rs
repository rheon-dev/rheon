//! `bank_independence_withheld`: `emit_calibration` under a clocked
//! `embargo` beside ARCH LM, White's and Spiegelhalter's tests, which no
//! horizon on the clock carries. 2.1.0 (schema 72) took the combination, the
//! calibration reading the embargo as the target's horizon and the tests
//! none. Such a file loads, keeps the horizon its calibration reads and
//! withholds the three tests from the load on (rule 5's sixty-fifth
//! exception, as amended).
//!
//! Schema 72's file is 2.1.0's own, written by its released wheel from these
//! specs and this stream. 2.2.0 and this build refuse the specs for a new
//! bank, so no `v75/` file has the case, and the current file is what this
//! build saves of 2.1.0's.

use super::*;

pub(crate) const NAME: &str = "bank_independence_withheld";
const ROWS: usize = 120;
/// The rows before the save, some of them held under the embargo.
const FIRST: usize = 80;

/// Each spec's JSON, which the script that ran 2.1.0's wheel read from here.
/// `sgd` runs unweighted, since the weights' own size moves its steps (the
/// eighty-seventh exception).
const SPECS: [&str; 3] = [
    r#"{"name": "ind_num", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 10.0, "gap_cap": 50.0, "weight": "w", "min_weight": 0.0, "min_settled_frac": 0.0, "max_error_inflation": "inf", "embargo": 3.0, "emit_calibration": true, "emit_breaks": true, "emit_arch_lm": true, "emit_white": true}"#,
    r#"{"name": "ind_ts", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "ts", "half_life": "10s", "gap_cap": "1m", "weight": "w", "min_weight": 0.0, "min_settled_frac": 0.0, "max_error_inflation": "inf", "embargo": "3s", "emit_calibration": true, "emit_white": true, "emit_tails": true}"#,
    r#"{"name": "ind_bin", "model": {"type": "sgd", "loss": "logistic"}, "targets": ["b"], "features": ["x0", "x1"], "clock": "t", "half_life": 10.0, "gap_cap": 50.0, "min_weight": 0.0, "min_settled_frac": 0.0, "embargo": 3.0, "emit_calibration": true, "emit_spiegelhalter": true}"#,
];

/// Each spec's withheld fields.
const WITHHELD: [(&str, &[&str]); 3] = [
    ("ind_num", &["arch_lm_y", "white_y"]),
    ("ind_ts", &["white_y"]),
    ("ind_bin", &["spiegelhalter_b"]),
];

/// The breaks' fields, whose long-run factor restarts on the clock (the
/// sixty-fifth) and whose reading the sixty-second moves.
const RESTARTED: &[&str] = &["cusum_", "break_wald_", "studentized_"];

fn specs() -> Vec<Spec> {
    SPECS
        .iter()
        .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
        .collect()
}

fn frame() -> DataFrame {
    let mut r = lcg(1060);
    let (mut t, mut ts, mut x0, mut x1) = (vec![], vec![], vec![], vec![]);
    let (mut y, mut b, mut w) = (vec![], vec![], vec![]);
    let mut clock = 0.0f64;
    for i in 0..ROWS {
        if i > 0 {
            clock += 0.25 * (1.0 + (4.0 * (r() + 1.0)).floor());
        }
        t.push(clock);
        ts.push(T0_NS + (clock * 1e9) as i64);
        let (p, q) = (r(), r());
        x0.push(p);
        x1.push(q);
        y.push(2.0 * p - q + 0.1 * r());
        b.push(f64::from(p + r() > 0.0));
        w.push(1.0 + 0.5 * r());
    }
    let ts = Series::new("ts".into(), ts)
        .cast(&DataType::Datetime(TimeUnit::Nanoseconds, None))
        .unwrap();
    df!("t" => t, "ts" => ts, "x0" => x0, "x1" => x1, "y" => y, "b" => b, "w" => w).unwrap()
}

/// 2.1.0's file.
fn released() -> &'static Fixture {
    previous_sets()
        .into_iter()
        .find(|(schema, _)| *schema == 72)
        .and_then(|(_, set)| set.iter().find(|f| f.name == NAME).copied())
        .expect("2.1.0's file")
}

/// What this build saves of 2.1.0's file, since no new bank has the specs.
pub(crate) fn first() -> (Vec<u8>, DataFrame) {
    let bank = Bank::load_bytes(&unhex(released().state), Some(&specs())).unwrap();
    (
        bank.save_bytes().unwrap(),
        frame().slice(FIRST as i64, ROWS - FIRST),
    )
}

pub(crate) fn run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&specs(), bytes, input)
}

pub(crate) fn kept(schema: u32, name: &str) -> bool {
    schema == 72 && name == NAME
}

fn fields(df: &DataFrame, name: &str) -> Vec<Series> {
    let s = df.column(name).unwrap().as_materialized_series().clone();
    s.struct_().unwrap().fields_as_series()
}

fn numbers(s: &Series) -> usize {
    s.f64()
        .unwrap()
        .iter()
        .flatten()
        .filter(|v| v.is_finite())
        .count()
}

/// The lists of the three tests' sums that a state holds, anywhere in it.
fn test_sums(v: &rmpv::Value) -> usize {
    match v {
        rmpv::Value::Map(m) => m
            .iter()
            .map(|(k, v)| {
                let sums = matches!(k.as_str(), Some("arch_lm" | "white" | "spiegelhalter"));
                usize::from(sums && v.as_array().is_some_and(|a| !a.is_empty())) + test_sums(v)
            })
            .sum(),
        rmpv::Value::Array(a) => a.iter().map(test_sums).sum(),
        _ => 0,
    }
}

/// 2.1.0's file loads under its specs and under none, saying once a spec
/// what it withholds and how to have it; it goes on as 2.1.0 did, to the
/// bit on the platform that wrote it and within [`TOL`] on another, whose
/// decay may be another's last bit, but for the three tests, null on every row
/// where 2.1.0 read them, and the breaks; and it saves the current file's bytes, without the
/// tests' sums, which load back the same.
pub(crate) fn held(f: &Fixture, what: &str) {
    let (bytes, input) = (unhex(f.state), from_ipc(f.input));
    assert!(
        frame()
            .slice(FIRST as i64, ROWS - FIRST)
            .equals_missing(&input)
    );
    let kept = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    assert_eq!(test_sums(&kept), 4, "{what}: the sums 2.1.0 kept");
    let current = frozen::ALL.iter().find(|c| c.name == NAME).unwrap();
    for given in [Some(specs()), None] {
        let mut bank = Bank::load_bytes(&bytes, given.as_deref())
            .unwrap_or_else(|e| panic!("{what}: refused: {e}"));
        let said = bank.take_notices();
        for (name, withheld) in WITHHELD {
            let of: Vec<&String> = said
                .iter()
                .filter(|n| n.contains(&format!("spec {name:?}")))
                .collect();
            // What is withheld and why, and the way out.
            for text in [
                "null from the load on",
                "horizon_span=0 where the target does not look ahead. A state saved with it \
                 still loads",
            ] {
                let these: Vec<_> = of.iter().filter(|n| n.contains(text)).collect();
                assert_eq!(these.len(), 1, "{what}: {text}: {of:?}");
                for field in withheld {
                    let kind = field.rsplit_once('_').unwrap().0;
                    assert!(these[0].contains(kind), "{what}: {these:?}");
                }
            }
        }
        assert!(bank.specs().iter().all(|s| s.horizon_span.is_none()));
        let again = bank.save_bytes().unwrap();
        assert!(again == unhex(current.state), "{what}: the current bytes");
        let saved = rmpv::decode::read_value(&mut &again[..]).unwrap();
        assert_eq!(test_sums(&saved), 0, "{what}: the sums are dropped");
        for given in [Some(specs()), None] {
            let back = Bank::load_bytes(&again, given.as_deref()).unwrap();
            assert!(back.save_bytes().unwrap() == again, "{what}: not stable");
        }
    }
    let tol = if f.writer == writer() { 0.0 } else { TOL };
    let (_, frames) = run(&bytes, &input).unwrap();
    let (got, want) = (&frames[0].1, from_ipc(f.output[0].1));
    for (name, withheld) in WITHHELD {
        let (mine, theirs) = (fields(got, name), fields(&want, name));
        let names = |f: &[Series]| f.iter().map(|s| s.name().to_string()).collect::<Vec<_>>();
        assert_eq!(names(&mine), names(&theirs), "{what}: {name}");
        let mut null = Vec::new();
        for (g, w) in mine.iter().zip(&theirs) {
            let field = g.name().as_str();
            if withheld.contains(&field) {
                assert!(numbers(w) > 0, "{what}: {name}.{field}: 2.1.0 read it");
                assert_eq!(numbers(g), 0, "{what}: {name}.{field}");
                null.push(field);
            } else if RESTARTED.iter().any(|p| field.starts_with(p)) {
                assert!(numbers(g) > 0, "{what}: {name}.{field}: read again");
            } else {
                same_series(&format!("{what}: {name}.{field}"), g, w, tol);
            }
        }
        assert_eq!(null, withheld, "{what}: {name}");
    }
}

/// The other side: a new bank refuses each test under the horizon, naming
/// the field it would leave null, and takes it at `horizon_span = 0`.
#[test]
fn a_new_bank_refuses_the_tests_and_takes_them_without_a_horizon() {
    for (spec, (_, withheld)) in specs().into_iter().zip(WITHHELD) {
        let e = Bank::new(vec![spec.clone()]).err().expect("taken");
        for field in withheld {
            let kind = field.rsplit_once('_').unwrap().0;
            assert!(e.contains(&format!("{kind} is null on every row")), "{e}");
        }
        let mut free = spec;
        let zero = if free.name == "ind_ts" {
            r#""0s""#
        } else {
            "0.0"
        };
        free.horizon_span = Some(serde_json::from_str(zero).unwrap());
        let mut bank = Bank::new(vec![free.clone()]).unwrap();
        let cols = bank.fit_predict(&frame()).unwrap();
        let out = DataFrame::new(ROWS, cols).unwrap();
        for f in fields(&out, &free.name) {
            if withheld.contains(&f.name().as_str()) {
                assert!(numbers(&f) > 0, "{}.{}", free.name, f.name());
            }
        }
    }
}
