//! A load whose caps hold what was saved asks for no cap to be raised.

use super::cap_grown::{ASKED, Need, TRIED, raised};
use super::*;

#[test]
fn a_load_that_fits_its_caps_looks_for_no_other() {
    let spec: Spec = serde_json::from_str(
        r#"{"name": "s", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x"],
            "half_life": 20.0, "emit_robust_se": true, "max_state_bytes": 1048576}"#,
    )
    .unwrap();
    let bytes = Bank::new(vec![spec]).unwrap().save_bytes().unwrap();
    ASKED.set(0);
    Bank::load_bytes(&bytes, None).unwrap();
    assert_eq!(ASKED.get(), 0);
}

/// A refusal that is not of the cap ends the search for a cap at the first
/// one tried: the spec as given, and under twice its cap.
#[test]
fn a_refusal_of_something_else_ends_the_search_at_once() {
    let spec: Spec = serde_json::from_str(
        r#"{"name": "s", "model": {"type": "expectile", "expectile": 0.9, "ridge": -1.0},
            "targets": ["y"], "features": ["x"], "half_life": 10.0}"#,
    )
    .unwrap();
    TRIED.set(0);
    let specs = std::slice::from_ref(&spec);
    assert!(raised(specs, specs, &[Need::default()]).is_none());
    assert_eq!(TRIED.get(), 2);
}

/// Rows held past a smaller `max_held_rows` given at the load are refused
/// by that setting, which sizes their part: no `max_state_bytes` would hold
/// them.
#[test]
fn held_rows_past_a_smaller_count_are_refused_by_the_count() {
    let spec = |rows: u64| -> Spec {
        serde_json::from_str(&format!(
            r#"{{"name": "s", "model": {{"type": "ewridge"}}, "targets": ["y"], "features": ["x"],
                "clock": "t", "gap_cap": 10.0, "half_life": 20.0, "label_clock": "k",
                "max_held_rows": {rows}, "max_state_bytes": 262144}}"#
        ))
        .unwrap()
    };
    let t: Vec<f64> = (0..200).map(f64::from).collect();
    let k: Vec<f64> = t.iter().map(|t| t + 100.0).collect();
    let x: Vec<f64> = (0..200).map(|i| f64::from(i % 7) - 3.0).collect();
    let y: Vec<f64> = x.iter().map(|x| 2.0 * x).collect();
    let mut bank = Bank::new(vec![spec(300)]).unwrap();
    bank.fit_predict(&df!("t" => t, "k" => k, "x" => x, "y" => y).unwrap())
        .unwrap();
    let bytes = bank.save_bytes().unwrap();
    let e = Bank::load_bytes(&bytes, Some(&[spec(10)])).err().unwrap();
    assert!(e.contains("above max_held_rows = 10"), "{e}");
    assert!(!e.contains("max_state_bytes of at least"), "{e}");
}
