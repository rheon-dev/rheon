//! Scoring with a bank whose spec carries `label_clock`: live inference
//! frames may omit the label-clock column, while `fit_predict` still requires
//! it.

use super::*;

fn label_spec() -> Spec {
    serde_json::from_str(
        r#"{"name": "lbl", "model": {"type": "ewridge", "ridge": 0.1},
            "targets": ["y"], "features": ["x"], "clock": "t",
            "label_clock": "tl", "half_life": 20.0, "gap_cap": 100.0}"#,
    )
    .unwrap()
}

#[test]
fn bank_predict_accepts_live_frame_without_label_clock_while_fit_predict_refuses_it() {
    let train = df!(
        "t" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "tl" => [2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        "x" => [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
        "y" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    )
    .unwrap();
    let mut bank = Bank::new(vec![label_spec()]).unwrap();
    bank.fit_predict(&train).unwrap();

    // Live frame omitting both `y` and `tl` (`label_clock`).
    let live_no_tl = df!(
        "t" => [8.0, 9.0],
        "x" => [4.0, 5.0],
    )
    .unwrap();
    let live_with_tl = df!(
        "t" => [8.0, 9.0],
        "tl" => [10.0, 11.0],
        "x" => [4.0, 5.0],
    )
    .unwrap();

    let out_no_tl = bank.predict(&live_no_tl).unwrap();
    let out_with_tl = bank.predict(&live_with_tl).unwrap();
    assert!(out_no_tl[0].equals_missing(&out_with_tl[0]));

    // `fit_predict` must still refuse a frame that omits `label_clock`.
    let missing_tl_train = df!(
        "t" => [8.0, 9.0],
        "x" => [4.0, 5.0],
        "y" => [8.0, 10.0],
    )
    .unwrap();
    let err = bank.fit_predict(&missing_tl_train).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("tl"),
        "expected missing label_clock error, got: {msg}"
    );
}
