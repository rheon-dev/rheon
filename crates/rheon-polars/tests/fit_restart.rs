//! A model that starts its own fit again takes everything the bank sums
//! beside it along (docs/PLAN.md task 1039). `rls`, and `krls` without
//! decay, do so on a row whose weight the prior held in their factor had
//! hidden: from the next row on, every field is a fresh bank's fed that row
//! first, to the bit -- `weight_sum`, the floors and the noise gate read
//! from it, `settled_frac`, `sigma` and the diagnostics.

use polars::prelude::*;
use rheon_codec::BankFiles;
use rheon_polars::{Bank, Spec};

/// A seeded generator in `[-1, 1)`.
fn lcg(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// One row of weight 1, then after `gap` rows near `light`, a tenth of a
/// clock unit apart.
fn frame(rows: usize, gap: f64, light: f64) -> DataFrame {
    let mut r = lcg(1039);
    let (mut t, mut x0, mut x1) = (vec![], vec![], vec![]);
    let (mut y, mut w) = (vec![], vec![]);
    for i in 0..rows {
        t.push(if i == 0 { 0.0 } else { gap + 0.125 * i as f64 });
        let (a, b) = (r(), r());
        x0.push(a);
        x1.push(b);
        y.push(2.0 * a - b + 0.1 * r());
        w.push(if i == 0 {
            1.0
        } else {
            light * (1.0 + 0.5 * r())
        });
    }
    df!("t" => t, "x0" => x0, "x1" => x1, "y" => y, "w" => w).unwrap()
}

fn spec(model: &str, more: &str) -> Spec {
    let text = format!(
        r#"{{"name": "m", "model": {model}, "targets": ["y"], "features": ["x0", "x1"],
            "fit_intercept": false, "weight": "w", "emit_sigma": true, "emit_clocks": true,
            "emit_metrics": true, "emit_drift": true, "drift_threshold": 1e6, "emit_autocorr": true,
            "resid_quantiles": [0.1, 0.9], "emit_calibration": true{more}}}"#
    );
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

fn out(bank: &mut Bank, df: &DataFrame) -> DataFrame {
    DataFrame::new(df.height(), bank.fit_predict(df).unwrap())
        .unwrap()
        .unnest(["m"], None)
        .unwrap()
}

/// The fields of `a` that are not `b`'s to the bit.
fn moved(a: &DataFrame, b: &DataFrame) -> Vec<String> {
    assert_eq!(a.schema(), b.schema());
    a.columns()
        .iter()
        .zip(b.columns())
        .filter(|(a, b)| !a.equals_missing(b))
        .map(|(a, _)| a.name().to_string())
        .collect()
}

/// A row after a gap that decayed the one row of weight 1 held below every
/// digit of the prior beside it. The rows after it are a fresh bank's, in
/// one chunk, at a boundary on that row, and through a save; and under the
/// default floors and a floor given.
#[test]
fn rls_goes_on_as_a_fresh_bank_from_the_row_it_starts_again_on() {
    let df = frame(80, 55.0, 1e-18);
    for floor in [
        "",
        r#", "min_weight": 8e-18"#,
        r#", "min_weight": 0.0, "min_settled_frac": 0.0"#,
    ] {
        let more = format!(
            r#", "clock": "t", "gap_cap": 1e6, "half_life": 1.0,
            "coef_every": 1, "emit_breaks": true, "emit_robust_se": true{floor}"#
        );
        let spec = spec(r#"{"type": "rls", "delta": 1.0}"#, &more);
        let mut fresh = Bank::new(vec![spec.clone()]).unwrap();
        let want = out(&mut fresh, &df.slice(1, 79));
        let n = want.column("weight_sum").unwrap().f64().unwrap().clone();
        assert_eq!(n.get(0), Some(0.0));
        assert!(n.get(1).unwrap() < 2e-18, "the row's own weight");
        let served = want.column("pred_y").unwrap().null_count();
        assert!(served < 60, "{floor}: {served} rows withheld");

        let mut whole = Bank::new(vec![spec.clone()]).unwrap();
        let got = out(&mut whole, &df);
        assert_eq!(
            moved(&got.slice(2, 78), &want.slice(1, 78)),
            [""; 0],
            "{floor}"
        );

        let mut cut = Bank::new(vec![spec.clone()]).unwrap();
        out(&mut cut, &df.slice(0, 2));
        let bytes = cut.save_bytes().unwrap();
        for mut bank in [cut, Bank::load_bytes(&bytes, Some(&[spec])).unwrap()] {
            let rest = out(&mut bank, &df.slice(2, 78));
            assert_eq!(moved(&rest, &want.slice(1, 78)), [""; 0], "{floor}");
        }
    }
}

/// Under `outlier_threshold` the ranges a row is judged by start again with
/// the fit: they drop the rows before, and take the row it starts on, so the
/// rows after it are judged as a fresh bank fed that row first judges them.
/// The threshold is low, so that rows are capped by both kinds of range.
#[test]
fn the_outlier_ranges_start_again_with_the_fit() {
    let df = frame(80, 55.0, 1e-18);
    for more in ["", r#", "outlier_features": false"#] {
        let of = |option: &str| {
            let more = format!(
                r#", "clock": "t", "gap_cap": 1e6, "half_life": 1.0, "min_weight": 0.0{option}"#
            );
            spec(r#"{"type": "rls", "delta": 1.0}"#, &more)
        };
        let judged = of(&format!(r#", "outlier_threshold": 1.5{more}"#));
        let tail = df.slice(1, 79);
        let want = out(&mut Bank::new(vec![judged.clone()]).unwrap(), &tail);
        let got = out(&mut Bank::new(vec![judged]).unwrap(), &df);
        assert_eq!(
            moved(&got.slice(2, 78), &want.slice(1, 78)),
            [""; 0],
            "{more}"
        );
        // The ranges have a say in those rows.
        let plain = out(&mut Bank::new(vec![of("")]).unwrap(), &tail);
        assert!(moved(&want, &plain).iter().any(|m| m == "pred_y"), "{more}");
    }
}

/// The other side: a row the factor resolves goes on from the rows before,
/// whose weight it reports.
#[test]
fn rls_goes_on_from_its_rows_where_the_factor_reads_them() {
    let df = frame(80, 5.0, 1e-3);
    let more = r#", "clock": "t", "gap_cap": 1e6, "half_life": 1.0, "min_weight": 0.0"#;
    let spec = spec(r#"{"type": "rls", "delta": 1.0}"#, more);
    let got = out(&mut Bank::new(vec![spec.clone()]).unwrap(), &df);
    let want = out(&mut Bank::new(vec![spec]).unwrap(), &df.slice(1, 79));
    let moved = moved(&got.slice(2, 78), &want.slice(1, 78));
    for field in ["pred_y", "weight_sum", "settled_frac", "sigma_y"] {
        assert!(moved.iter().any(|m| m == field), "{field}: {moved:?}");
    }
    let held = got.column("weight_sum").unwrap().f64().unwrap().get(2);
    assert!(
        held.unwrap() > 0.02,
        "{held:?}: the row of weight 1, decayed"
    );
}

/// The bytes of a `krls` bank with its rows hidden as a release before the
/// weights' own size saved them: the ridge alone in the factor, and no size.
fn hidden(bytes: &[u8]) -> Vec<u8> {
    fn walk(v: &mut rmpv::Value, seen: &mut usize) {
        match v {
            rmpv::Value::Map(m) => {
                if let Some((_, rmpv::Value::Array(mat))) =
                    m.iter_mut().find(|(k, _)| k.as_str() == Some("mat"))
                {
                    let (mut row, mut at) = (0, 0);
                    for (i, x) in mat.iter_mut().enumerate() {
                        let diagonal = i == at;
                        *x = rmpv::Value::F64(f64::from(u8::from(diagonal)));
                        if diagonal {
                            row += 1;
                            at += row + 1;
                        }
                    }
                    m.retain(|(k, _)| !matches!(k.as_str(), Some("unit" | "sized")));
                    *seen += 1;
                }
                m.iter_mut().for_each(|(_, v)| walk(v, seen));
            }
            rmpv::Value::Array(a) => a.iter_mut().for_each(|v| walk(v, seen)),
            _ => {}
        }
    }
    let mut v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    let mut seen = 0;
    walk(&mut v, &mut seen);
    assert_eq!(seen, 1, "one factor");
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &v).unwrap();
    rheon_polars::reseal(&out)
}

/// `krls` without decay, from a state whose rows its ridge hid, and the same
/// state as this build saves it, whose fit goes on.
#[test]
fn krls_goes_on_as_a_fresh_bank_from_the_row_it_starts_again_on() {
    let df = frame(80, 0.0, 1e-18).slice(1, 79);
    let model = r#"{"type": "krls", "kernel": "rbf", "gamma": 0.5, "ridge": 1.0, "max_atoms": 8}"#;
    let spec = spec(model, r#", "min_weight": 0.0"#);
    let mut bank = Bank::new(vec![spec.clone()]).unwrap();
    out(&mut bank, &df.slice(0, 30));
    let bytes = bank.save_bytes().unwrap();
    let want = out(
        &mut Bank::new(vec![spec.clone()]).unwrap(),
        &df.slice(30, 49),
    );
    for (bytes, again) in [(hidden(&bytes), true), (bytes, false)] {
        let mut bank = Bank::load_bytes(&bytes, Some(std::slice::from_ref(&spec))).unwrap();
        let got = out(&mut bank, &df.slice(30, 49));
        let mut moved = moved(&got.slice(1, 48), &want.slice(1, 48));
        // Without a clock column a stamp is the count of the stream's rows.
        moved.retain(|m| !m.ends_with("_clock"));
        assert_eq!(moved.is_empty(), again, "{moved:?}");
    }
}
