//! `bank_window_within_embargo`: a `window_size` no longer than the
//! `embargo`. 2.1.0 (schema 72) took one and predicted from it, since its
//! window dropped a row that long after it was learned: from rows already
//! older than the window. A window now holds a row by its own time, and a row
//! has left such a window by the time it is learned, so a 2.1.0 file loads,
//! says so, and predicts no more once the rows it holds have left (the
//! user, 2026-12-25; rule 5's hundred-and-thirteenth exception).
//!
//! Schema 72's file is 2.1.0's own, written by its released wheel from these
//! specs and this stream. 2.2.0 refuses the file and the specs, and this
//! build the specs of a new bank, so no `v75/` file has the case, and the
//! current file is what this build saves of 2.1.0's.

use super::*;

pub(crate) const NAME: &str = "bank_window_within_embargo";
const ROWS: usize = 120;
/// The rows before the save.
const FIRST: usize = 80;
/// The longer of the two windows below, on the clock.
const WINDOW: f64 = 8.0;

/// Each spec's JSON, which the script that ran 2.1.0's wheel read from here:
/// a window shorter than its embargo, and one of the same length.
const SPECS: [&str; 2] = [
    r#"{"name": "win_ridge", "model": {"type": "ewridge", "window_size": 8.0}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "min_weight": 0.0, "min_settled_frac": 0.0, "max_error_inflation": "inf", "embargo": 10.0}"#,
    r#"{"name": "win_cov", "model": {"type": "ew_cov", "stats": ["mean", "var"], "window_size": 8.0}, "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "min_weight": 0.0, "min_settled_frac": 0.0, "embargo": 8.0}"#,
];

fn specs() -> Vec<Spec> {
    SPECS
        .iter()
        .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
        .collect()
}

fn frame() -> DataFrame {
    let mut r = lcg(687);
    let (mut t, mut x0, mut x1, mut y) = (vec![], vec![], vec![], vec![]);
    let mut clock = 0.0f64;
    for i in 0..ROWS {
        if i > 0 {
            clock += 0.25 * (1.0 + (4.0 * (r() + 1.0)).floor());
        }
        t.push(clock);
        let (p, q) = (r(), r());
        x0.push(p);
        x1.push(q);
        y.push(2.0 * p - q + 0.1 * r());
    }
    df!("t" => t, "x0" => x0, "x1" => x1, "y" => y).unwrap()
}

fn rest() -> DataFrame {
    frame().slice(FIRST as i64, ROWS - FIRST)
}

/// What this build saves of 2.1.0's file, since no new bank has the specs.
pub(crate) fn first() -> (Vec<u8>, DataFrame) {
    let released = previous_sets()
        .into_iter()
        .find(|(schema, _)| *schema == 72)
        .and_then(|(_, set)| set.iter().find(|f| f.name == NAME).copied())
        .expect("2.1.0's file");
    let bank = Bank::load_bytes(&unhex(released.state), Some(&specs())).unwrap();
    (bank.save_bytes().unwrap(), rest())
}

pub(crate) fn run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&specs(), bytes, input)
}

pub(crate) fn kept(schema: u32, name: &str) -> bool {
    schema == 72 && name == NAME
}

/// The fields of `name` read from the window, by row: how many are numbers.
fn numbers(df: &DataFrame, name: &str) -> Vec<usize> {
    let s = df.column(name).unwrap().as_materialized_series().clone();
    let mut out = vec![0; df.height()];
    let mut fields = 0;
    for f in s.struct_().unwrap().fields_as_series() {
        if !["pred_", "resid_", "mean_", "var_"]
            .iter()
            .any(|p| f.name().starts_with(p))
        {
            continue;
        }
        fields += 1;
        for (n, v) in out.iter_mut().zip(f.f64().unwrap().iter()) {
            *n += usize::from(v.is_some_and(f64::is_finite));
        }
    }
    assert!(fields > 1, "{name}");
    out
}

/// The first row of the continuation whose window holds no row arrived
/// before the save, so none the state held.
fn emptied(input: &DataFrame) -> usize {
    let whole = frame();
    let last = whole.column("t").unwrap().f64().unwrap().get(FIRST - 1);
    let t = input.column("t").unwrap().f64().unwrap();
    let at = (0..input.height()).find(|&i| t.get(i).unwrap() - last.unwrap() >= WINDOW);
    at.expect("the stream outlasts the window")
}

/// 2.1.0's file loads under its specs and under none, saying once a spec
/// that its predictions stop and what to do; it saves the current file's
/// bytes, which load back the same; and no row reads a number once the rows
/// it held have left the window, where 2.1.0 went on.
pub(crate) fn held(f: &Fixture, what: &str) {
    let (bytes, input) = (unhex(f.state), from_ipc(f.input));
    assert!(rest().equals_missing(&input), "{what}");
    let current = frozen::ALL.iter().find(|c| c.name == NAME).unwrap();
    for given in [Some(specs()), None] {
        let mut bank = Bank::load_bytes(&bytes, given.as_deref())
            .unwrap_or_else(|e| panic!("{what}: refused: {e}"));
        let said = bank.take_notices();
        for spec in specs() {
            let of = said.iter().filter(|n| {
                n.starts_with(&format!(
                    "spec {:?}: no prediction will come once",
                    spec.name
                )) && n.contains("build the bank again with window_size longer than embargo")
            });
            assert_eq!(of.count(), 1, "{what}: {}: {said:?}", spec.name);
        }
        let again = bank.save_bytes().unwrap();
        assert!(again == unhex(current.state), "{what}: the current bytes");
        for given in [Some(specs()), None] {
            let back = Bank::load_bytes(&again, given.as_deref()).unwrap();
            assert!(back.save_bytes().unwrap() == again, "{what}: not stable");
        }
    }
    let (_, frames) = run(&bytes, &input).unwrap();
    let (got, want) = (&frames[0].1, from_ipc(f.output[0].1));
    let from = emptied(&input);
    assert!(from + 10 < input.height(), "{what}: {from}");
    for spec in specs() {
        let (mine, theirs) = (numbers(got, &spec.name), numbers(&want, &spec.name));
        assert!(mine[from..].iter().all(|n| *n == 0), "{what}: {mine:?}");
        assert!(theirs[from..].iter().all(|n| *n > 0), "{what}: {theirs:?}");
    }
}

/// The other side: a new bank refuses both, and with the window longer than
/// the embargo it is built, loads with no such notice and predicts on.
#[test]
fn a_window_past_its_embargo_predicts_on() {
    for (text, name) in SPECS.iter().zip(["win_ridge", "win_cov"]) {
        let e = Bank::new(vec![serde_json::from_str(text).unwrap()]).err();
        assert!(e.expect("taken").contains("no longer than embargo"));
        let longer = text.replace(r#""window_size": 8.0"#, r#""window_size": 16.0"#);
        let spec: Spec = serde_json::from_str(&longer).unwrap();
        let mut bank = Bank::new(vec![spec]).unwrap();
        bank.fit_predict(&frame().slice(0, FIRST)).unwrap();
        let mut bank = Bank::load_bytes(&bank.save_bytes().unwrap(), None).unwrap();
        let said = bank.take_notices();
        assert!(
            !said.iter().any(|n| n.contains("no prediction")),
            "{said:?}"
        );
        let out = DataFrame::new(ROWS - FIRST, bank.fit_predict(&rest()).unwrap()).unwrap();
        assert!(numbers(&out, name).iter().all(|n| *n > 0), "{name}");
    }
}
