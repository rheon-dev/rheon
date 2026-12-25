//! What the detectors' confidences are refused for.

use super::*;

fn why(adwin: f64, warning: f64) -> Result<(), String> {
    ArfRegressorCfg {
        adwin_delta: Some(adwin),
        warning_delta: Some(warning),
        ..Default::default()
    }
    .validate()
}

#[test]
fn a_confidence_of_one_is_refused_for_itself_alone() {
    why(0.001, 0.999).unwrap();
    let e = why(0.001, 1.0).unwrap_err();
    assert!(e.contains("warning_delta must be"), "{e}");
    // A drift confidence of 1 is past its own range; that warnings would
    // fire after it is not a second fault.
    let e = why(1.0, 0.5).unwrap_err();
    assert!(e.contains("adwin_delta must be"), "{e}");
    assert!(!e.contains("at least adwin_delta"), "{e}");
    let e = why(0.5, 0.25).unwrap_err();
    assert!(e.contains("at least adwin_delta"), "{e}");
}
