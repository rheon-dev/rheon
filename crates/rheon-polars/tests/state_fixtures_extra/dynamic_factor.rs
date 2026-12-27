//! The `dynamic_factor` bank's fixture (PLAN 811): its kind and the test
//! that the saved bank holds each form.
use super::*;

/// `dynamic_factor` (PLAN 811) on a clock: given parameters with a smoother,
/// whose ring holds each slot's clock, and an estimate under a half-life.
fn specs() -> Vec<Spec> {
    [
        r#"{"name": "dfm_given", "model": {"type": "dynamic_factor", "n_factors": 1, "smooth_lag": 3, "params": [0.8, -0.5, 0.4, 0.1, -0.2, 0.0, 0.3, 0.4, 0.5, 0.6]}, "targets": ["y", "x0", "x1"], "features": [], "clock": "t", "gap_cap": 50.0, "weight": "w"}"#,
        r#"{"name": "dfm_estimated", "model": {"type": "dynamic_factor", "n_factors": 1, "smooth_lag": 2}, "targets": ["f0", "f1", "f2"], "features": [], "clock": "t", "gap_cap": 50.0, "half_life": 40.0}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

/// `n` rows of three series on one factor, an autoregression at 0.6, from a
/// generator of their own (the other columns keep their draws), with nulls.
/// `y` is a line of `x0` and `x1`, which are independent: one factor fits it
/// exactly, its variance keeps no degrees of freedom, and `dynamic_factor`'s
/// start waits on every row.
fn one_factor(n: usize) -> [Vec<Option<f64>>; 3] {
    let mut r = lcg(905);
    let mut f = 0.0;
    let mut out: [Vec<Option<f64>>; 3] = Default::default();
    for i in 0..n {
        f = 0.6 * f + r();
        for (j, (col, loading)) in out.iter_mut().zip([1.0, -0.8, 1.2]).enumerate() {
            let v = loading * f + 0.6 * r();
            col.push(((i + 5 * j) % 19 != 7).then_some(v));
        }
    }
    out
}

pub(crate) fn first() -> (Vec<u8>, DataFrame) {
    let mut df = frame();
    for (name, col) in ["f0", "f1", "f2"].into_iter().zip(one_factor(N)) {
        df.with_column(Series::new(name.into(), col).into())
            .unwrap();
    }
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
    assert!(
        !all.iter()
            .any(|(p, _)| ours(p) && p.contains(".start.trial.")),
        "the estimate is still on trial"
    );
}
