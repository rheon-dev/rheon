//! A windowed `marginal` with `lags` that 2.2.0 or a release before it saved
//! under a `max_state_bytes`: the pin that keeps the origin of its lagged
//! moments out of the count (docs/PLAN.md task 1062), beside rows held for
//! their labels, whose share of the cap it decides.

use super::*;

/// The spec as its caller gives it: a new bank of it pins nothing.
fn spec() -> Spec {
    serde_json::from_str(
        r#"{"name": "lagged", "model": {"type": "marginal", "lags": [1, 3], "window_size": 60.0, "window_lags": true}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0, "half_life": "inf", "embargo": 5.0, "max_state_bytes": 65536}"#,
    )
    .unwrap()
}

/// As a load from schema 75 leaves it.
fn kept() -> Spec {
    let mut s = spec();
    s.pinned = serde_json::from_str(r#"{"window_lags_origin": "uncounted"}"#).unwrap();
    s
}

pub(super) fn first() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = Bank::new(vec![kept()]).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

pub(super) fn run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&[spec()], bytes, input)
}
