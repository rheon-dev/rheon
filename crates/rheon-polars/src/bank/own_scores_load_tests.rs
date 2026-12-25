//! A bank loads every state it saves (a saved diagnostic is held to a range
//! only where no row it takes can leave it): the streams that once took one
//! out of its range -- a label outside `[0, 1]` under the log loss, scores
//! that cancel within a stamp under a clocked calibration, and a stale fit's
//! run of huge predictions under the metrics -- saved after every row,
//! loaded, and carried on as if they had not been.
use super::BankFile;
use crate::{Bank, Spec};
use polars::prelude::*;

fn spec(json: &str) -> Spec {
    serde_json::from_str(json).unwrap()
}

/// `df` fed a row at a time, the bank saved and loaded after each, against
/// the same rows fed to a bank never saved; the outputs of the last.
fn saved_at_every_row(s: &Spec, df: &DataFrame) -> DataFrame {
    let mut whole = Bank::new(vec![s.clone()]).unwrap();
    let mut parts = Bank::new(vec![s.clone()]).unwrap();
    let mut out: Option<DataFrame> = None;
    for i in 0..df.height() {
        let row = df.slice(i as i64, 1);
        let want = whole.fit_predict(&row).unwrap()[0].clone();
        let got = parts.fit_predict(&row).unwrap()[0].clone();
        assert!(got.equals_missing(&want), "row {i}: {got:?} {want:?}");
        let bytes = parts.save_bytes().unwrap();
        parts = Bank::load_bytes(&bytes, None).unwrap_or_else(|e| panic!("row {i}: {e}"));
        assert_eq!(parts.save_bytes().unwrap(), bytes, "row {i}: saved again");
        let row = got.struct_().unwrap().clone().unnest();
        match &mut out {
            None => out = Some(row),
            Some(o) => {
                o.vstack_mut(&row).unwrap();
            }
        }
    }
    out.unwrap()
}

fn floats(out: &DataFrame, name: &str) -> Vec<Option<f64>> {
    let s = out.column(name).unwrap().as_materialized_series();
    s.f64().unwrap().iter().collect()
}

/// `n` rows whose label follows the sign of `x`, 1 written as `one` and 0 as
/// `zero`: past the first rows the fit is sure of itself.
fn labels(n: usize, one: f64, zero: f64) -> DataFrame {
    let x: Vec<f64> = (0..n).map(|i| [2.0, -2.0, 3.0][i % 3]).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&x| if x > 0.0 { one } else { zero })
        .collect();
    df!("x" => x, "y" => y).unwrap()
}

/// Labels of 2 and -1 are learned as 1 and 0 by `fm`, and by `sgd` and `ftrl` without
/// `strict_binary`, and scored as learned: every output is the 0/1 stream's
/// but the residual, which is the target's own, the running log loss is the
/// mean of `-ln p` of the class learned, and no state it leaves is refused.
/// Scored as they came, they read below 0 once `p` passed 0.62.
#[test]
fn a_label_outside_0_and_1_is_scored_as_it_is_learned() {
    for (model, rate) in [
        ("sgd", r#", "learning_rate": 0.5"#),
        ("ftrl", ""),
        ("fm", ""),
    ] {
        let s = spec(&format!(
            r#"{{"name": "m", "model": {{"type": "{model}", "loss": "logistic"{rate}}},
                "targets": ["y"], "features": ["x"], "half_life": "inf",
                "min_weight": 0.0, "emit_metrics": ["log_loss"]}}"#
        ));
        let df = labels(60, 2.0, -1.0);
        let out = saved_at_every_row(&s, &df);
        let plain = saved_at_every_row(&s, &labels(60, 1.0, 0.0));
        for name in ["pred_y", "log_loss_y"] {
            assert_eq!(floats(&out, name), floats(&plain, name), "{model} {name}");
        }
        let (mut sum, mut n) = (0.0, 0.0);
        let x = floats(&df, "x");
        let mut sure = 0.0f64;
        for ((p, l), x) in floats(&out, "pred_y")
            .into_iter()
            .zip(floats(&out, "log_loss_y"))
            .zip(x)
        {
            assert_eq!(l.is_some(), n > 0.0);
            if let Some(l) = l {
                assert!((l - sum / n).abs() < 1e-12, "{model}: {l} {}", sum / n);
            }
            if let Some(p) = p {
                let of_class = if x.unwrap() > 0.0 { p } else { 1.0 - p };
                sum -= of_class.ln();
                n += 1.0;
                sure = sure.max(of_class);
            }
        }
        assert!(n > 40.0 && sure > 0.62, "{model}: {n} scored, {sure}");
    }
}

/// A file of an older build, whose running log loss is below 0, loads and
/// goes on: the mean moves toward the losses of the rows after it. One that
/// holds no number is damage.
#[test]
fn an_older_files_negative_log_loss_loads_and_goes_on() {
    let s = spec(
        r#"{"name": "m", "model": {"type": "sgd", "loss": "logistic"}, "targets": ["y"],
            "features": ["x"], "half_life": 5.0, "min_weight": 0.0,
            "emit_metrics": ["log_loss", "mae"]}"#,
    );
    let mut bank = Bank::new(vec![s]).unwrap();
    bank.fit_predict(&labels(30, 1.0, 0.0)).unwrap();
    let with = |key: &str, v: f64| {
        let mut file: BankFile = rmp_serde::from_slice(&bank.save_bytes().unwrap()).unwrap();
        let slot = &mut file.states[0][0].1.persisted.scores[0][0];
        let packed = rmp_serde::to_vec_named(&*slot).unwrap();
        let mut tree = rmpv::decode::read_value(&mut packed.as_slice()).unwrap();
        let rmpv::Value::Map(fields) = &mut tree else {
            panic!("a slot is a map of its fields: {tree:?}")
        };
        let field = fields.iter_mut().find(|(k, _)| k.as_str() == Some(key));
        field.expect("the score is kept").1 = rmpv::Value::F64(v);
        let mut edited = Vec::new();
        rmpv::encode::write_value(&mut edited, &tree).unwrap();
        *slot = rmp_serde::from_slice(&edited).unwrap();
        Bank::load_bytes(
            &crate::reseal(&rmp_serde::to_vec_named(&file).unwrap()),
            None,
        )
    };
    let mut old = with("log_loss", -0.4).unwrap_or_else(|e| panic!("{e}"));
    let out = old.fit_predict(&labels(60, 1.0, 0.0)).unwrap()[0].clone();
    let ll = floats(&out.struct_().unwrap().clone().unnest(), "log_loss_y");
    assert_eq!(ll[0], Some(-0.4), "what the file holds");
    // No row's loss is below 0, so the mean rises while it is.
    let below = ll.iter().take_while(|l| **l < Some(0.0)).count();
    assert!((2..40).contains(&below), "{ll:?}");
    assert!(ll[..=below].windows(2).all(|l| l[1] > l[0]), "{ll:?}");
    assert!(ll[below..].iter().all(|l| *l >= Some(0.0)), "{ll:?}");
    for (key, v) in [
        ("log_loss", f64::NAN),
        ("log_loss", f64::INFINITY),
        ("mae", -0.4),
    ] {
        let e = with(key, v)
            .err()
            .unwrap_or_else(|| panic!("{key} {v}: loaded"));
        assert!(e.contains("its scores do not match"), "{key} {v}: {e}");
    }
}

/// Four rows of one stamp whose residuals, 0.1, 0.1, 0.1 and -0.3, cancel:
/// the clocked calibration's long-run variance is 0, and the sum it is built
/// of lands a rounding below. The state loads, and no Wald is read off it.
#[test]
fn a_calibration_whose_scores_cancel_within_a_stamp_loads() {
    for span in [r#""horizon_span": 1.5"#, r#""embargo": 1.5"#] {
        let s = spec(&format!(
            r#"{{"name": "m", "model": {{"type": "sgd", "learning_rate": 1e-300}},
                "targets": ["y"], "features": ["x"], "clock": "t", "gap_cap": 1e9,
                "half_life": "inf", "min_weight": 0.0, "fit_intercept": false,
                "emit_calibration": true, {span}}}"#
        ));
        let (mut t, mut x, mut y) = (vec![], vec![], vec![]);
        for i in 0..40 {
            t.push(f64::from(i));
            x.push(f64::from(i % 3 - 1));
            y.push(0.0);
        }
        for r in [0.1, 0.1, 0.1, -0.3] {
            t.push(60.0);
            x.push(0.0);
            y.push(r);
        }
        for i in 0..4 {
            t.push(90.0 + f64::from(i));
            x.push(1.0);
            y.push(0.5);
        }
        let out = saved_at_every_row(&s, &df!("t" => t, "x" => x, "y" => y).unwrap());
        let wald = floats(&out, "calibration_wald_y");
        assert!(wald[43..45].iter().all(Option::is_none), "{span}: {wald:?}");
    }
}

/// A fit learned at `x` near 1e-55 and read at 5e98 predicts 5e153, on every
/// row until a label of the new scale comes. Their squared errors, each a
/// double, sum past the largest: the mean is formed without that sum, so the
/// state holds one it can load.
#[test]
fn a_run_of_huge_predictions_leaves_metrics_a_load_takes() {
    let s = spec(
        r#"{"name": "m", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x"],
            "clock": "t", "gap_cap": 1e9, "half_life": "inf", "min_weight": 0.0,
            "fit_intercept": false, "embargo": 12.0, "emit_metrics": true}"#,
    );
    let t: Vec<f64> = (0..60)
        .map(|i| f64::from(i) + if i < 4 { 0.0 } else { 20.0 })
        .collect();
    let x: Vec<f64> = (0..60).map(|i| if i < 4 { 1e-55 } else { 5e98 }).collect();
    let y: Vec<f64> = (0..60).map(|i| 1.0 + 0.1 * f64::from(i % 3)).collect();
    let out = saved_at_every_row(&s, &df!("t" => t, "x" => x, "y" => y).unwrap());
    let huge = floats(&out, "pred_y")
        .into_iter()
        .flatten()
        .filter(|p| *p > 1e153)
        .count();
    assert!(huge >= 8, "{huge} rows at the stale fit");
}
