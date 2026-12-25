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
