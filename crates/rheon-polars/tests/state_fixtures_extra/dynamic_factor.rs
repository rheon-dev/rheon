//! The `dynamic_factor` bank's fixture (PLAN 811): its kind and the test
//! that the saved bank holds each form.
use super::*;

/// `dynamic_factor` (PLAN 811) on a clock: given parameters with a smoother,
/// whose ring holds each slot's clock, and an estimate under a half-life.
fn specs() -> Vec<Spec> {
    [
        r#"{"name": "dfm_given", "model": {"type": "dynamic_factor", "factors": 1, "smooth_lag": 3, "params": [0.8, -0.5, 0.4, 0.1, -0.2, 0.0, 0.3, 0.4, 0.5, 0.6]}, "targets": ["y", "x0", "x1"], "features": [], "clock": "t", "gap_cap": 50.0, "weight": "w"}"#,
        r#"{"name": "dfm_estimated", "model": {"type": "dynamic_factor", "factors": 1, "smooth_lag": 2}, "targets": ["y", "x0", "x1"], "features": [], "clock": "t", "gap_cap": 50.0, "half_life": 40.0}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

pub(crate) fn first() -> (Vec<u8>, DataFrame) {
    let df = frame();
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

/// The saved `dynamic_factor` bank holds the smoother's slots with their
/// clocks, and the estimate's statistics past its start.
#[test]
fn the_dynamic_factor_bank_holds_each_form_when_saved() {
    let (bytes, _) = first();
    let v = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    let ours = |p: &str| p.contains(".DynamicFactor.");
    assert!(
        all.iter().any(|(p, v)| ours(p)
            && p.contains(".ring.slots.")
            && p.ends_with(".F64")
            && v.as_f64().is_some()),
        "no smoother slot holds its clock"
    );
    assert!(
        all.iter().any(|(p, v)| ours(p)
            && p.contains(".stats.")
            && v.as_f64().is_some_and(|x| x.is_finite() && x != 0.0)),
        "no estimate's statistics past its start"
    );
}
