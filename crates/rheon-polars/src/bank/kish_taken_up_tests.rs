//! A bank saved while a wrapper's default `min_weight` read the weight takes
//! the count of rows up as it loads, so a model that a drift resets inside a
//! chunk is held to the floor the chunk was opened under.
//!
//! The bank reads once a chunk whether its floor is a count
//! (`run_instance`), and a reset rebuilds the model with the count on. A
//! loaded wrapper that went on by the weight was gated by the weight from
//! the reset to the end of the chunk and by the count from the next one: the
//! rows served turned on where the chunks fell (hard rule 3).

use super::*;

/// Rows before the save, and after it.
const SAVED: usize = 100;
const MORE: usize = 400;
/// The first row at which the slope and the level turn, and from which each
/// row weighs `LIGHT`: the count reaches the floor in a few rows, the weight
/// not in all that are left.
const TURN: usize = 200;
const LIGHT: f64 = 0.001;

fn spec(min_weight: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "m", "targets": ["y"], "features": ["x"], "weight": "w", "half_life": "inf",
            "model": {{"type": "online_bagging_regressor", "base": {{"type": "sgd"}},
                       "n_models": 3, "seed": 5}},
            "emit_drift": true, "drift_threshold": 8.0, "drift_action": "reset"{min_weight}}}"#
    ))
    .unwrap()
}

fn rows() -> DataFrame {
    let u = |i: usize, by: f64| (i as f64 * by).fract() * 2.0 - 1.0;
    let x: Vec<f64> = (0..SAVED + MORE).map(|i| u(i, 0.618_033_988_75)).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let noise = 0.1 * u(i, 0.754_877_666_25);
            if i < TURN {
                2.0 * x + noise
            } else {
                9.0 - 2.0 * x + noise
            }
        })
        .collect();
    let w: Vec<f64> = (0..SAVED + MORE)
        .map(|i| if i < TURN { 1.0 } else { LIGHT })
        .collect();
    df!("x" => x, "y" => y, "w" => w).unwrap()
}

/// A bank under the default floor whose model holds its rows' weight and no
/// squares: saved under a floor given, which keeps none, with that floor
/// then taken out of the file's spec.
fn saved_by_weight(df: &DataFrame) -> Vec<u8> {
    let mut bank = Bank::new(vec![spec(r#", "min_weight": 3.0"#)]).unwrap();
    bank.fit_predict(&df.slice(0, SAVED)).unwrap();
    crate::checksum::crafted(&bank.save_bytes().unwrap(), |v| {
        let rmpv::Value::Map(file) = v else { panic!() };
        let specs = file.iter_mut().find(|(k, _)| k.as_str() == Some("specs"));
        let rmpv::Value::Array(specs) = &mut specs.unwrap().1 else {
            panic!()
        };
        let rmpv::Value::Map(one) = &mut specs[0] else {
            panic!()
        };
        let floor = one
            .iter_mut()
            .find(|(k, _)| k.as_str() == Some("min_weight"));
        floor.unwrap().1 = rmpv::Value::Nil;
    })
}

/// The rows after the save through the loaded bank, a chunk to each cut.
fn goes_on(bytes: &[u8], df: &DataFrame, cuts: &[usize]) -> DataFrame {
    let mut bank = Bank::load_bytes(bytes, Some(&[spec("")])).unwrap();
    let mut out: Option<DataFrame> = None;
    let ends = cuts.iter().copied().chain([MORE]);
    let mut from = 0;
    for to in ends {
        let chunk = df.slice((SAVED + from) as i64, to - from);
        let got = bank.fit_predict(&chunk).unwrap()[0]
            .struct_()
            .unwrap()
            .clone()
            .unnest();
        match out.as_mut() {
            None => out = Some(got),
            Some(o) => {
                o.vstack_mut(&got).unwrap();
            }
        }
        from = to;
    }
    out.unwrap()
}

#[test]
fn a_reset_after_a_load_reads_the_same_floor_wherever_the_chunks_fall() {
    let df = rows();
    let bytes = saved_by_weight(&df);
    let whole = goes_on(&bytes, &df, &[]);
    let fired = (0..MORE)
        .find(|&i| {
            whole
                .columns()
                .iter()
                .filter(|c| c.name().starts_with("drift_"))
                .any(|c| c.bool().unwrap().get(i) == Some(true))
        })
        .expect("the detector never fired: no model was reset");
    assert!((TURN - SAVED..MORE / 2).contains(&fired), "{fired}");
    for cuts in [
        vec![fired],
        vec![fired + 1],
        vec![fired + 10],
        (1..MORE).collect(),
    ] {
        let cut = goes_on(&bytes, &df, &cuts);
        assert!(cut.equals_missing(&whole), "cut at {:?}", &cuts[..1]);
    }
    let pred = whole
        .columns()
        .iter()
        .find(|c| c.name().starts_with("pred"))
        .unwrap()
        .f64()
        .unwrap()
        .clone();
    // The row after the reset is withheld, and the count opens the floor
    // long before the light rows' weight could.
    assert_eq!(pred.get(fired + 1), None);
    assert!(pred.get(fired + 20).is_some());
}
