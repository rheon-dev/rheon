//! A load whose caps hold what was saved asks for no cap to be raised.

use super::cap_grown::ASKED;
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
