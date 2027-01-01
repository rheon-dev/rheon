//! `bocpd`'s runs kept for a break in a bank (PLAN 987, schema 78): the
//! default tolerance pinned, one given, and runs marked as kept too light.
//! The banks of the kept schemas hold `inf`, which every release to 2.4.0
//! read ([`released`]), so they convert to the bit.

use super::*;

/// `spec` with the tolerance a file of 2.4.0 or earlier is given at its load.
pub(super) fn released(spec: Spec) -> Spec {
    let mut v = serde_json::to_value(&spec).unwrap();
    if v["model"]["type"] == "bocpd" && v["model"].get("max_break_date_error").is_none() {
        v["pinned"] = serde_json::json!({"max_break_date_error": "inf"});
    }
    serde_json::from_value(v).unwrap()
}

fn specs() -> Vec<Spec> {
    [
        r#"{"name": "default", "model": {"type": "bocpd", "prune_below": 0.01}, "features": ["x0", "x1"]}"#,
        r#"{"name": "finer", "model": {"type": "bocpd", "prune_below": 0.01, "max_break_date_error": 0.25, "covariance_type": "full"}, "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0}"#,
        r#"{"name": "off", "model": {"type": "bocpd", "prune_below": 0.01, "max_break_date_error": "inf"}, "features": ["x0", "x1"]}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

pub(super) fn first() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = Bank::new(specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

pub(super) fn run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&specs(), bytes, input)
}

/// The file holds the pin, each configuration's tolerance, and light runs
/// under both tolerances and none without one.
#[test]
fn the_break_fixture_holds_every_form() {
    if regenerating() {
        return;
    }
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "bank_bocpd_breaks")
        .expect("bank_bocpd_breaks fixture");
    let v = rmpv::decode::read_value(&mut unhex(f.state).as_slice()).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    let ends = |tail: &str| -> Vec<Option<f64>> {
        all.iter()
            .filter(|(p, _)| p.ends_with(tail))
            .map(|(_, v)| v.as_f64())
            .collect()
    };
    assert_eq!(ends(".pinned.max_break_date_error"), [Some(0.5)]);
    assert_eq!(
        ends(".cfg.extras.max_break_date_error"),
        [Some(0.5), Some(0.25)]
    );
    let marked: std::collections::BTreeSet<&str> = all
        .iter()
        .filter(|(p, v)| p.ends_with(".was_light") && v.as_bool() == Some(true))
        .map(|(p, _)| p.split(".Bocpd.").next().unwrap())
        .collect();
    assert_eq!(marked.len(), 2, "{marked:?}");
}
