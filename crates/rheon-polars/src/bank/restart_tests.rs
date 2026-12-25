//! A fit that starts again (`rls` and `krls` whose prior hides their rows'
//! last digits) is a new one from that row, and what the bank sums beside it
//! starts over with it: a bank loaded with such a state reads, from that
//! row on, what a new bank fed the same rows reads.
//!
//! The state is the core's own case of a restart: rows of weight `10⁻¹⁷`
//! under a prior saved at a weight of 1, made by saving under a prior of
//! `1/w` rows and putting the prior's setting back to 1.

use super::*;

const W: f64 = 1e-17;

fn spec(model: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "s", "model": {model}, "targets": ["y"], "features": ["x"],
            "half_life": "inf", "weight": "w", "emit_tails": true, "emit_sigma": true,
            "emit_zscore": true, "emit_metrics": true, "emit_drift": true, "resid_quantiles": [0.5]}}"#
    ))
    .unwrap()
}

fn rows(from: u32, to: u32) -> DataFrame {
    let x = |i: u32| (f64::from(i) * 0.618_033_988_75).fract() * 2.0 - 1.0;
    let z = |i: u32| (f64::from(i) * 0.754_877_666_25).fract() * 2.0 - 1.0;
    df!(
        "x" => (from..to).map(x).collect::<Vec<_>>(),
        "y" => (from..to).map(|i| 2.0 * x(i) + 0.3 * z(i)).collect::<Vec<_>>(),
        "w" => vec![W; (to - from) as usize]
    )
    .unwrap()
}

/// `bytes` with each map key in `put` given its value, wherever it stands.
fn edited(bytes: &[u8], put: &[(&str, rmpv::Value)]) -> Vec<u8> {
    crate::checksum::crafted(bytes, |v| {
        fn walk(v: &mut rmpv::Value, put: &[(&str, rmpv::Value)]) {
            match v {
                rmpv::Value::Map(m) => {
                    // The drift detector's `delta` is a setting of its own.
                    if m.iter().any(|(k, _)| k.as_str() == Some("threshold")) {
                        return;
                    }
                    for (k, v) in m {
                        match put.iter().find(|(key, _)| k.as_str() == Some(key)) {
                            Some((_, new)) => *v = new.clone(),
                            None => walk(v, put),
                        }
                    }
                }
                rmpv::Value::Array(a) => a.iter_mut().for_each(|v| walk(v, put)),
                _ => {}
            }
        }
        walk(v, put);
    })
}

fn frame(out: &[Column]) -> DataFrame {
    out[0].struct_().unwrap().clone().unnest()
}

fn goes_on_as_new(old: &str, new: &str, put: &[(&str, rmpv::Value)]) {
    let mut bank = Bank::new(vec![spec(old)]).unwrap();
    bank.fit_predict(&rows(0, 40)).unwrap();
    let bytes = edited(&bank.save_bytes().unwrap(), put);
    let mut back = Bank::load_bytes(&bytes, None).unwrap();
    let mut fresh = Bank::new(vec![spec(new)]).unwrap();
    let got = frame(&back.fit_predict(&rows(40, 100)).unwrap());
    let want = frame(&fresh.fit_predict(&rows(40, 100)).unwrap());
    // The first row is served by the rows before it; it started the fit
    // again, so the rows after it are the new one's.
    let (got, want) = (got.slice(1, 59), want.slice(1, 59));
    assert!(got.equals_missing(&want), "{got:?}\n{want:?}");
    // The tails are read by the end, of the new fit's rows.
    let tails = want
        .columns()
        .iter()
        .find(|c| c.name().contains("jarque"))
        .unwrap();
    assert!(tails.null_count() < tails.len(), "{want:?}");
}

#[test]
fn an_rls_that_starts_again_keeps_nothing_beside_its_old_fit() {
    goes_on_as_new(
        r#"{"type": "rls", "delta": 1e17}"#,
        r#"{"type": "rls", "delta": 1.0}"#,
        &[("delta", 1.0.into()), ("prior_unit", rmpv::Value::Nil)],
    );
}

#[test]
fn a_krls_that_starts_again_keeps_nothing_beside_its_old_fit() {
    let of = |ridge: &str| {
        format!(
            r#"{{"type": "krls", "kernel": "rbf", "gamma": 1.0, "ridge": {ridge},
                "max_atoms": 8, "ald_threshold": 0.01}}"#
        )
    };
    goes_on_as_new(
        &of("1e17"),
        &of("1.0"),
        &[
            ("ridge", 1.0.into()),
            ("unit", 1.0.into()),
            ("sized", 1.0.into()),
        ],
    );
}
