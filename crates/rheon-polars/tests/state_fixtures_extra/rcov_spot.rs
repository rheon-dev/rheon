//! `rcov`'s covariance at each row in a bank (docs/PLAN.md task 789): the
//! clock of the row before in each of its forms, after a row that was
//! learned and after one that was skipped, and beside an open block.

use super::*;

fn specs() -> Vec<Spec> {
    [
        // Saved after a learned row: the return the next one pairs with.
        r#"{"name": "number", "model": {"type": "rcov", "spot_bandwidth": 12.0}, "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0}"#,
        r#"{"name": "dated", "model": {"type": "rcov", "spot_bandwidth": "12s", "spot_kind": "plain"}, "features": ["x0", "x1"], "clock": "ts", "gap_cap": "50s"}"#,
        // Saved after a skipped one: its clock, and nothing to pair with.
        r#"{"name": "whole", "model": {"type": "rcov", "spot_bandwidth": 50.0, "spot_kind": "lag1", "psd": false}, "features": ["x0", "xi"], "clock": "ti", "gap_cap": 200.0}"#,
        // No clock column, and the block's own sums beside it.
        r#"{"name": "beside", "model": {"type": "rcov", "bandwidth": 2, "spot_bandwidth": 8.0}, "features": ["x0", "x1"], "group": "g", "group_close": "monotone"}"#,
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

/// Every form the state takes is in the file: the last clock as a float, an
/// integer and nanoseconds, and the paired return held and dropped.
#[test]
fn the_spot_fixture_holds_every_form() {
    if regenerating() {
        return;
    }
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "bank_rcov_spot")
        .expect("bank_rcov_spot fixture");
    let v = rmpv::decode::read_value(&mut unhex(f.state).as_slice()).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    let holds = |tail: &str| all.iter().any(|(p, _)| p.contains(tail));
    for form in ["last.F64", "last.I64", "last.Ns", "prev.0", "prev.1"] {
        assert!(holds(&format!(".Rcov.spot.{form}")), "no {form}");
    }
    // `number` and `beside` pair the next return; `whole` was cut off by the
    // skipped row, and `dated` pairs none.
    let paired = all
        .iter()
        .filter(|(p, _)| p.ends_with(".Rcov.spot.prev.0"))
        .count();
    assert_eq!(paired, 2, "a paired return in each of two specs");
}
