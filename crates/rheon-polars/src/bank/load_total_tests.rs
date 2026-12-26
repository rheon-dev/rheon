//! What a bank built or loaded here keeps beside its groups: its closed
//! rows' instance labels under the spec it is loaded with, and the notice of
//! the rows its groups hold.

use crate::{Bank, Spec};
use polars::prelude::*;

fn spec(half_lives: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "c", "model": {{"type": "ewridge", "ridge": 0.1}},
            "targets": ["y"], "features": ["x0"], "clock": "t",
            "half_life": {half_lives}, "gap_cap": "1h", "group": "g",
            "group_close": "monotone"}}"#
    ))
    .unwrap()
}

/// Ten rows of group `g`, a second apart.
fn rows(g: i64) -> DataFrame {
    let t = Series::new(
        "t".into(),
        (0..10_i64)
            .map(|i| (g * 100 + i) * 1_000_000)
            .collect::<Vec<_>>(),
    )
    .cast(&DataType::Datetime(TimeUnit::Microseconds, None))
    .unwrap();
    let x: Vec<f64> = (0..10).map(|i| f64::from(i % 3) - 1.0).collect();
    let y: Vec<f64> = x.iter().map(|x| 2.0 * x + 0.5).collect();
    let mut df = df!("g" => vec![g; 10], "x0" => &x, "y" => &y).unwrap();
    df.with_column(t.into_column()).unwrap();
    df
}

/// A half-life written another way is the same instance under another label.
/// The closed rows a saved bank had queued take the label of the spec it is
/// loaded with.
#[test]
fn queued_closed_rows_take_the_loading_specs_instance_labels() {
    let mut bank = Bank::new(vec![spec(r#"["600s", "1200s"]"#)]).unwrap();
    bank.fit_predict(&rows(1)).unwrap();
    bank.fit_predict(&rows(2)).unwrap();
    let saved = bank.save_bytes().unwrap();
    let load = |half_lives: &str| {
        let mut b = Bank::load_bytes(&saved, Some(&[spec(half_lives)])).unwrap();
        let f = b.closed_groups(None, true).unwrap();
        let instances = f.column("instance").unwrap().str().unwrap().clone();
        let mut got: Vec<String> = instances.iter().flatten().map(String::from).collect();
        got.sort();
        got
    };
    assert_eq!(load(r#"["600s", "1200s"]"#), ["@h1200s", "@h600s"]);
    assert_eq!(load(r#"["10m", "20m"]"#), ["@h10m", "@h20m"]);
}

/// Rows held for their labels have no cap where `max_state_bytes` is not
/// given: past a group's default they are said, once for a spec.
#[test]
fn rows_held_past_a_groups_default_are_said_once() {
    let holds: Spec = serde_json::from_str(
        r#"{"name": "h", "model": {"type": "ewridge", "ridge": 0.1},
            "targets": ["y"], "features": ["x0"], "half_life": 100.0,
            "embargo": 1e12}"#,
    )
    .unwrap();
    let chunk = |from: usize, n: usize| {
        let x: Vec<f64> = (from..from + n).map(|i| (i % 7) as f64).collect();
        df!("x0" => &x, "y" => &x).unwrap()
    };
    let mut bank = Bank::new(vec![holds]).unwrap();
    let said = |b: &mut Bank| {
        b.take_notices()
            .iter()
            .filter(|n| n.contains("rows until their labels"))
            .count()
    };
    // A few rows are within the default.
    bank.fit_predict(&chunk(0, 100)).unwrap();
    assert_eq!(said(&mut bank), 0);
    // Far past it: a held row is at least its values, 16 bytes.
    let many = (rheon_core::DEFAULT_STATE_BYTES / 16) as usize;
    bank.fit_predict(&chunk(100, many)).unwrap();
    assert_eq!(said(&mut bank), 1);
    bank.fit_predict(&chunk(100 + many, 100)).unwrap();
    assert_eq!(said(&mut bank), 0, "once a spec");
}
