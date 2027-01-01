//! The warm-up rules (review EWR-01, RUN-02, RUN-03 and STR-01, schema
//! 74): the noise statistic of a row the fit has not seen, the first solve
//! at Kish's size, `sigma` folded over each row's deflator, and a grid
//! ranked on a score of its own. A state of schema 73 or before keeps the
//! rules it was written under, by its streams' and models' flags, so the
//! bank fixtures are written in that form ([`kept_bank`], [`kept_warmup`])
//! and convert from the kept ones exactly; `bank_bound` freezes the form
//! since.
use super::*;
use rheon_codec::BankFiles;

/// A bank of `specs` under the warm-up rules of the kept schemas, 73 and
/// before (review EWR-01, RUN-02 and STR-01): `ewridge`'s, `ar`'s,
/// `vector_ar`'s and `hawkes`' noise statistic in-sample, with `min_weight`
/// a weight floor, `sigma` the raw residuals' fold, and a grid ranked on
/// each slot's own `sigma` at `average_eta = 1`. Built by pinning those
/// three released defaults in `spec.pinned`, as `pin_released` does when
/// loading a schema-73-or-older file: so every stream -- both saved and new
/// after the load -- keeps the released rules and converts from the kept
/// fixtures to the bit. The current rules are frozen by `bank_bound` and
/// `bank_bound_events`.
pub(crate) fn kept_bank(specs: Vec<Spec>) -> Result<Bank, String> {
    let old = specs
        .into_iter()
        .map(|s| {
            let mut v = serde_json::to_value(&s).unwrap();
            let mut pinned = serde_json::Map::new();
            let reads = matches!(
                v["model"]["type"].as_str(),
                Some("ewridge" | "ar" | "vector_ar" | "hawkes")
            );
            if reads && v.get("error_inflation_form").is_none() {
                pinned.insert("error_inflation_form".into(), "in_sample".into());
            }
            let ranks = v["emit_selected"] == true || v["emit_averaged"] == true;
            if ranks && v.get("selection_half_life").is_none() {
                pinned.insert("selection_half_life".into(), "own".into());
            }
            if v["emit_averaged"] == true && v.get("average_eta").is_none() {
                pinned.insert("average_eta".into(), serde_json::json!(1.0));
            }
            let model = &v["model"];
            let rel_default_kind = matches!(
                model["type"].as_str(),
                Some("ewridge" | "huber" | "quantile")
            );
            if rel_default_kind
                && model.get("ridge").is_none_or(serde_json::Value::is_null)
                && model
                    .get("ridge_factor")
                    .is_none_or(serde_json::Value::is_null)
                && model["standardize"] != true
                && model["evidence"] != true
                && model["ridge_scale"].as_str() != Some("sum")
            {
                pinned.insert("ridge".into(), serde_json::json!(1e-6));
            }
            if v["emit_drift"] == true {
                let kind = v
                    .get("drift_kind")
                    .and_then(|k| k.as_str())
                    .unwrap_or("page_hinkley");
                match kind {
                    "page_hinkley" => {
                        if v.get("clock").is_none() && v.get("drift_threshold").is_none() {
                            pinned.insert("drift_threshold".into(), serde_json::json!(20.0));
                        }
                        if v.get("drift_options").and_then(|o| o.get("cap")).is_none() {
                            pinned
                                .insert("drift_options".into(), serde_json::json!({"cap": "inf"}));
                        }
                    }
                    "cusum" => {
                        if v.get("clock").is_none() && v.get("drift_threshold").is_none() {
                            pinned.insert("drift_threshold".into(), serde_json::json!(5.0));
                        }
                    }
                    "kswin"
                        if v.get("drift_options")
                            .and_then(|o| o.get("alpha"))
                            .is_none() =>
                    {
                        pinned.insert("drift_options".into(), serde_json::json!({"alpha": 0.005}));
                    }
                    _ => {}
                }
            }
            if model["type"].as_str() == Some("bandit") {
                pinned.insert("bandit_scale".into(), "absolute".into());
                if model["policy"].as_str() != Some("epsilon_greedy")
                    && model.get("alpha").is_none_or(serde_json::Value::is_null)
                {
                    pinned.insert("alpha".into(), serde_json::json!(1.0));
                }
            }
            if model["type"].as_str() == Some("krls")
                && model["kernel"].as_str() != Some("linear")
                && model.get("gamma").is_none_or(serde_json::Value::is_null)
                && model
                    .get("scale_precision")
                    .is_none_or(serde_json::Value::is_null)
            {
                let k = v["features"].as_array().map_or(1, Vec::len).max(1);
                pinned.insert("gamma".into(), serde_json::json!(1.0 / k as f64));
            }
            if model["type"].as_str() == Some("hoeffding_tree_regressor")
                && model.get("radius").is_none_or(serde_json::Value::is_null)
            {
                pinned.insert("radius".into(), serde_json::json!(0.25));
            }
            if model["type"].as_str() == Some("bocpd") {
                if model
                    .get("prior_level")
                    .is_none_or(serde_json::Value::is_null)
                {
                    pinned.insert("prior_level".into(), "fixed".into());
                }
                pinned.insert("max_break_date_error".into(), "inf".into());
                let left_out = |key: &str| model.get(key).is_none_or(serde_json::Value::is_null);
                if left_out("covariance_prior") && left_out("obs_var") {
                    pinned.insert("warm_outlier_threshold".into(), "inf".into());
                }
                if model["covariance_type"] == "full"
                    && v["features"].as_array().is_some_and(|f| f.len() > 1)
                    && (left_out("covariance_prior") || left_out("degrees_of_freedom_prior"))
                {
                    pinned.insert("bocpd_start".into(), "sample".into());
                }
                if model
                    .get("mean_precision_prior")
                    .is_none_or(serde_json::Value::is_null)
                {
                    pinned.insert("mean_precision_prior".into(), serde_json::json!(1.0));
                }
            }
            if model["type"].as_str() == Some("gmm")
                && model
                    .get("reg_covar")
                    .is_none_or(serde_json::Value::is_null)
            {
                pinned.insert("reg_covar".into(), serde_json::json!(1e-6));
            }
            if !pinned.is_empty() {
                v["pinned"] = serde_json::Value::Object(pinned);
            }
            serde_json::from_value(v).unwrap()
        })
        .collect();
    Bank::new(old)
}

/// Legacy pass-through kept for callers; [`kept_bank`] pins the released
/// defaults directly in `spec.pinned`, so no spec keys need stripping.
pub(crate) fn kept_warmup(bytes: Vec<u8>) -> Vec<u8> {
    bytes
}

/// A bank of `specs` whose streams are in the form a state written before
/// schema 64 holds, set before its first row ([`kept_rules`]): an empty
/// chunk makes each ungrouped stream, its models unfed.
pub(crate) fn kept_rules_bank(specs: Vec<Spec>, df: &DataFrame) -> Bank {
    let mut fresh = kept_bank(specs.clone()).unwrap();
    fresh.fit_predict(&df.slice(0, 0)).unwrap();
    Bank::load_bytes(
        &kept_rules(&kept_warmup(fresh.save_bytes().unwrap())),
        Some(&specs),
    )
    .unwrap()
}

/// The specs of `bank_bound`, under the current warm-up rules: an `ewridge`
/// grid of two half-lives with its selection and average ranked on the
/// grid's score, `sigma` folded over each row's deflator, an `embargo`
/// holding rows across the save -- each held row's record carrying its
/// deflator -- and `ar`, whose fits read the bound.
fn bound_specs() -> Vec<Spec> {
    [
        r#"{"name": "bound_grid", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": [8.0, 40.0], "gap_cap": 50.0, "embargo": 2.0, "weight": "w", "emit_selected": true, "emit_averaged": true, "emit_sigma": true}"#,
        r#"{"name": "bound_ar", "model": {"type": "ar", "lags": 2}, "targets": ["y"], "features": [], "half_life": 30.0, "emit_sigma": true}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

pub(crate) fn bound_first() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = Bank::new(bound_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

pub(crate) fn bound_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&bound_specs(), bytes, input)
}

/// `hawkes` under the bound, on `bank_since_2_0`'s events.
fn bound_events_specs() -> Vec<Spec> {
    let text = r#"{"name": "events", "model": {"type": "hawkes", "kernel_decays": [0.8, 4.0]}, "targets": ["e0", "e1"], "features": [], "clock": "t", "half_life": 200.0, "gap_cap": 1e9}"#;
    vec![serde_json::from_str(text).unwrap()]
}

pub(crate) fn bound_events_first() -> (Vec<u8>, DataFrame) {
    let df = since_2_0_frame();
    let mut bank = Bank::new(bound_events_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SINCE_SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SINCE_SPLIT as i64, SINCE_N - SINCE_SPLIT),
    )
}

pub(crate) fn bound_events_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&bound_events_specs(), bytes, input)
}

/// The current form, frozen non-empty: each stream's flag, the grid's
/// scores, a held row's deflators and each model's form.
#[test]
fn the_bound_fixtures_freeze_the_current_form() {
    if regenerating() {
        return;
    }
    for (name, want) in [
        (
            "bank_bound",
            &[
                ".bound_warmup",
                ".selection.",
                "inflation_form",
                "ridge_relative",
            ][..],
        ),
        (
            "bank_bound_events",
            &[".bound_warmup", "inflation_form", ".q2"][..],
        ),
    ] {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("the {name} fixture"));
        let v = rmpv::decode::read_value(&mut unhex(f.state).as_slice()).unwrap();
        let mut all = Vec::new();
        leaves(&v, "", &mut all);
        for key in want {
            assert!(
                all.iter().any(|(p, _)| p.contains(key)),
                "{name}: no {key} in the file"
            );
        }
        assert!(
            all.iter()
                .filter(|(p, _)| p.ends_with(".bound_warmup"))
                .all(|(_, v)| v.as_bool() == Some(true)),
            "{name}: a stream in the kept form"
        );
    }
}

/// `bytes`, held to every stream having stayed in the kept form: no stream
/// a later row made sets either flag ([`kept_rules`]).
pub(crate) fn kept_throughout(bytes: Vec<u8>) -> Vec<u8> {
    let mut all = Vec::new();
    leaves(
        &rmpv::decode::read_value(&mut &bytes[..]).unwrap(),
        "",
        &mut all,
    );
    let set: Vec<&String> = all
        .iter()
        .filter(|(p, v)| {
            [
                ".ungated_spread",
                ".weighted_autocorr",
                ".ungated_drift",
                ".min_weight_output_only",
            ]
            .iter()
            .any(|flag| p.ends_with(flag))
                && v.as_bool() == Some(true)
        })
        .map(|(p, _)| p)
        .collect();
    assert!(set.is_empty(), "streams in the current form: {set:?}");
    bytes
}
