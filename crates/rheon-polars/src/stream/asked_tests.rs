//! Only a model that can start its fit again is asked whether it did, row by
//! row ([`any_model::AnyModel::may_start_again`]).

use super::any_model::ASKED_IN_VAIN;
use crate::Bank;
use crate::spec::Spec;
use polars::prelude::*;
use std::sync::atomic::Ordering;

#[test]
fn a_model_that_never_starts_again_is_not_asked() {
    let spec: Spec = serde_json::from_str(
        r#"{"name": "s", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x"],
            "half_life": 20.0, "emit_tails": true}"#,
    )
    .unwrap();
    let df = df!(
        "x" => [1.0, -1.0, 0.5, 2.0, -0.5, 1.5],
        "y" => [1.0, 0.0, 0.5, 2.0, -1.0, 1.0]
    )
    .unwrap();
    let mut bank = Bank::new(vec![spec]).unwrap();
    bank.fit_predict(&df).unwrap();
    assert_eq!(ASKED_IN_VAIN.load(Ordering::Relaxed), 0);
}
