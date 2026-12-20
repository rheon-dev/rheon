//! The `tobit` bank's fixture (PLAN 812): its kind and the test that the
//! saved bank holds each form.
use super::*;

/// `tobit` (PLAN 812) on a clock: left censored at 0 under a half-life and
/// row weights, and with its lower limit and an offset read from columns
/// beside a fixed upper limit; and a target recorded as a bracket (PLAN
/// 853) beside a plain one, whose ends the data summary counts under their
/// own roles.
fn specs() -> Vec<Spec> {
    [
        r#"{"name": "tobit_fixed", "model": {"type": "tobit", "left": 0.0}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0, "half_life": 40.0, "weight": "w"}"#,
        r#"{"name": "tobit_columns", "model": {"type": "tobit", "left_column": "xi", "right": 1.5, "offset": "x1"}, "targets": ["y"], "features": ["x0"], "clock": "t", "gap_cap": 50.0, "half_life": 200.0}"#,
        r#"{"name": "tobit_brackets", "model": {"type": "tobit", "left": -1.0}, "targets": ["y", {"name": "yb", "lower_bound": "lo", "upper_bound": "hi"}], "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0, "half_life": 200.0}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

/// The shared frame with a bracket's ends: the half-unit band holding `y`,
/// `y` itself on every fifth row, open below on every seventh.
fn with_ends(df: DataFrame) -> DataFrame {
    let y: Vec<Option<f64>> = df.column("y").unwrap().f64().unwrap().iter().collect();
    let (mut lo, mut hi) = (Vec::new(), Vec::new());
    for (i, v) in y.iter().enumerate() {
        let band = v.map(|v| (2.0 * v).floor() / 2.0);
        let (l, h) = if i % 5 == 0 {
            (*v, *v)
        } else {
            (band, band.map(|b| b + 0.5))
        };
        lo.push(l.filter(|_| i % 7 != 3));
        hi.push(h);
    }
    let mut df = df;
    df.with_column(Column::new("lo".into(), lo)).unwrap();
    df.with_column(Column::new("hi".into(), hi)).unwrap();
    df
}

pub(crate) fn first() -> (Vec<u8>, DataFrame) {
    let df = with_ends(frame());
    let mut bank = kept_bank(specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

pub(crate) fn run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&specs(), bytes, input)
}

/// The saved `tobit` bank holds each spec's limit, column and bracket keys,
/// a fit past the start (its `ψ` written), and a model reading a bracket.
#[test]
fn the_tobit_bank_holds_each_form_when_saved() {
    let (bytes, _) = first();
    let v = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    let ours = |p: &str| p.contains(".Tobit.");
    assert!(
        all.iter().any(|(p, v)| ours(p)
            && p.contains(".psi.")
            && v.as_f64().is_some_and(|x| x.is_finite() && x != 0.0)),
        "no fit past its start"
    );
    // The bracket's target flag and the rows by kind, in the model.
    for key in [".brackets.", ".kinds."] {
        assert!(
            all.iter().any(|(p, _)| ours(p) && p.contains(key)),
            "no model writes {key}"
        );
    }
    for key in ["left_column", "offset", "right", "lower_bound"] {
        assert!(
            all.iter()
                .any(|(p, _)| p.contains(&format!(".{key}")) && !p.contains(".Tobit.")),
            "no spec writes {key}"
        );
    }
}
