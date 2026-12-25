//! A saved bank keeps the defaults it was built under (review 2026-12-11,
//! BANK-04): a default the code later moves moves new banks only, and the
//! load accepts a spec that spells a default out, or leaves out what the
//! file gave, while one that gives another value is refused.
use crate::spec::pinned::with_code_defaults;
use crate::{Bank, Spec};
use polars::prelude::*;

fn spec(text: &str) -> Spec {
    serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

/// Rows `from..from + n` of one stream: two features, a target that breaks
/// its relation at row 150 (so a drift detector has something to see), a
/// 0/1 target, an arm and features in `[0, 1)`.
fn rows(from: usize, n: usize) -> DataFrame {
    let u = |i: usize, k: u64| {
        let mut z = (i as u64)
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(k.wrapping_mul(1_442_695_040_888_963_407));
        z ^= z >> 33;
        z = z.wrapping_mul(0xff51_afd7_ed55_8ccd);
        z ^= z >> 33;
        (z >> 11) as f64 / (1u64 << 53) as f64
    };
    let idx: Vec<usize> = (from..from + n).collect();
    let x0: Vec<f64> = idx.iter().map(|&i| 2.0 * u(i, 1) - 1.0).collect();
    let x1: Vec<f64> = idx.iter().map(|&i| 2.0 * u(i, 2) - 1.0).collect();
    let y: Vec<f64> = idx
        .iter()
        .zip(x0.iter().zip(&x1))
        .map(|(&i, (a, b))| {
            let slope = if i < 150 { 1.0 } else { -2.0 };
            slope * a + 0.5 * b + 0.3 * (u(i, 3) - 0.5)
        })
        .collect();
    let yb: Vec<f64> = idx
        .iter()
        .zip(&x0)
        .map(|(&i, a)| f64::from(u(i, 4) < 0.5 + 0.4 * a))
        .collect();
    let arm: Vec<&str> = idx
        .iter()
        .map(|&i| if u(i, 5) < 0.5 { "a" } else { "b" })
        .collect();
    let p0: Vec<f64> = idx.iter().map(|&i| u(i, 6)).collect();
    let p1: Vec<f64> = idx.iter().map(|&i| u(i, 7)).collect();
    let t: Vec<f64> = idx.iter().map(|&i| i as f64).collect();
    // A second group from the save on, which the saved bank builds fresh.
    let g: Vec<i64> = idx
        .iter()
        .map(|&i| if i >= SAVED_AT && i % 3 == 0 { 2 } else { 1 })
        .collect();
    df!("g" => &g, "t" => &t, "x0" => &x0, "x1" => &x1, "y" => &y, "yb" => &yb, "arm" => &arm,
        "p0" => &p0, "p1" => &p1)
    .unwrap()
}

const SAVED_AT: usize = 120;
const MORE: usize = 120;

fn fit(bank: &mut Bank, df: &DataFrame) -> DataFrame {
    let cols = bank.fit_predict(df).unwrap();
    DataFrame::new(df.height(), cols).unwrap()
}

/// `a`'s bytes saved at [`SAVED_AT`], and what a bank that never stopped
/// gives on the rows after.
fn saved(specs: &[Spec]) -> (Vec<u8>, DataFrame) {
    let mut bank = Bank::new(specs.to_vec()).unwrap();
    fit(&mut bank, &rows(0, SAVED_AT));
    let bytes = bank.save_bytes().unwrap();
    (bytes, fit(&mut bank, &rows(SAVED_AT, MORE)))
}

fn same(a: &DataFrame, b: &DataFrame) -> bool {
    a.equals_missing(b)
}

const RIDGE_DRIFT: &str = r#"{"name": "p", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 40.0, "emit_drift": true, "emit_sigma": true, "coef_every": 1}"#;

/// Test (1): the code's defaults move -- the ridge `ewridge` takes, the
/// drift detector's tolerance and the noise gate -- as a later release
/// might move them. A bank saved before goes on to the bit under the values
/// it was built with, in the group it held and in one it meets after the
/// load; a bank built after takes the new ones, as one given them outright
/// does.
#[test]
fn a_saved_bank_goes_on_under_the_defaults_it_was_built_with() {
    let grouped = RIDGE_DRIFT.replace(r#""coef_every": 1"#, r#""coef_every": 1, "group": "g""#);
    let specs = vec![spec(&grouped)];
    let (bytes, went_on) = saved(&specs);
    let moved = [
        ("ridge", 10.0),
        ("drift_delta", 0.05),
        ("max_error_inflation", 1.02),
    ];
    let (resumed, fresh) = with_code_defaults(&moved, || {
        let mut loaded = Bank::load_bytes(&bytes, Some(&specs)).unwrap();
        let resumed = fit(&mut loaded, &rows(SAVED_AT, MORE));
        let mut fresh = Bank::new(specs.clone()).unwrap();
        fit(&mut fresh, &rows(0, SAVED_AT));
        (resumed, fit(&mut fresh, &rows(SAVED_AT, MORE)))
    });
    assert!(
        same(&resumed, &went_on),
        "the saved bank moved with the code"
    );
    let given = spec(
        &grouped
            .replace(r#""ewridge"}"#, r#""ewridge", "ridge_factor": 10.0}"#)
            .replace(
                r#""emit_drift": true"#,
                r#""emit_drift": true, "drift_delta": 0.05, "max_error_inflation": 1.02"#,
            ),
    );
    let mut outright = Bank::new(vec![given]).unwrap();
    fit(&mut outright, &rows(0, SAVED_AT));
    let outright = fit(&mut outright, &rows(SAVED_AT, MORE));
    assert!(same(&fresh, &outright), "a new bank takes the new defaults");
    assert!(
        !same(&fresh, &went_on),
        "the moved defaults move the output"
    );
}

/// One default of a spec, its value spelled out, and another value.
struct Case {
    base: &'static str,
    /// The spec with the default spelled out.
    spelled: (&'static str, &'static str),
    /// The spec with another value, and the key the refusal names.
    other: (&'static str, &'static str),
    key: &'static str,
}

fn cases() -> Vec<Case> {
    let ew = RIDGE_DRIFT;
    vec![
        Case {
            base: ew,
            spelled: (r#""ewridge"}"#, r#""ewridge", "ridge_factor": 1e-6}"#),
            other: (r#""ewridge"}"#, r#""ewridge", "ridge_factor": 1e-3}"#),
            key: "ridge_factor",
        },
        Case {
            base: ew,
            spelled: (r#""ewridge"}"#, r#""ewridge", "ridge_factor": 1e-6}"#),
            other: (r#""ewridge"}"#, r#""ewridge", "ridge": 1e-6}"#),
            key: "ridge",
        },
        Case {
            base: ew,
            spelled: (
                r#""coef_every": 1"#,
                r#""coef_every": 1, "min_settled_frac": 0.0"#,
            ),
            other: (
                r#""coef_every": 1"#,
                r#""coef_every": 1, "min_settled_frac": 0.5"#,
            ),
            key: "min_settled_frac",
        },
        Case {
            base: ew,
            spelled: (
                r#""coef_every": 1"#,
                r#""coef_every": 1, "drift_delta": 0.5"#,
            ),
            other: (
                r#""coef_every": 1"#,
                r#""coef_every": 1, "drift_delta": 0.6"#,
            ),
            key: "drift_delta",
        },
        Case {
            base: ew,
            spelled: (
                r#""coef_every": 1"#,
                r#""coef_every": 1, "drift_threshold": 8.0, "drift_options": {"cap": 4.0}"#,
            ),
            other: (
                r#""coef_every": 1"#,
                r#""coef_every": 1, "drift_threshold": 20.0"#,
            ),
            key: "drift_threshold",
        },
        Case {
            base: ew,
            spelled: (
                r#""coef_every": 1"#,
                r#""coef_every": 1, "drift_options": {"cap": 4.0}"#,
            ),
            other: (
                r#""coef_every": 1"#,
                r#""coef_every": 1, "drift_options": {"cap": "inf"}"#,
            ),
            key: "drift_options",
        },
        Case {
            base: ew,
            spelled: (
                r#""coef_every": 1"#,
                r#""coef_every": 1, "max_error_inflation": 1.4142135623730951"#,
            ),
            other: (
                r#""coef_every": 1"#,
                r#""coef_every": 1, "max_error_inflation": 2.0"#,
            ),
            key: "max_error_inflation",
        },
        Case {
            base: r#"{"name": "a", "model": {"type": "rls"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 40.0, "emit_autocorr": true, "conformal": 0.9, "emit_specification": true, "emit_arch_lm": true, "emit_white": true}"#,
            spelled: (
                r#""emit_white": true"#,
                r#""emit_white": true, "resid_autocorr_lag": 1, "conformal_rate": 0.05, "ljung_box_lags": 10, "arch_lm_lags": 10, "white_interaction_terms": true"#,
            ),
            other: (
                r#""emit_white": true"#,
                r#""emit_white": true, "resid_autocorr_lag": 2"#,
            ),
            key: "resid_autocorr_lag",
        },
        Case {
            base: ew,
            spelled: (
                r#""coef_every": 1"#,
                r#""coef_every": 1, "error_inflation_form": "bound""#,
            ),
            other: (
                r#""coef_every": 1"#,
                r#""coef_every": 1, "error_inflation_form": "in_sample""#,
            ),
            key: "error_inflation_form",
        },
        Case {
            base: r#"{"name": "grid", "model": {"type": "ewridge", "ridge": [0.1, 1.0]}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 40.0, "emit_averaged": true}"#,
            spelled: (
                r#""emit_averaged": true"#,
                r#""emit_averaged": true, "selection_half_life": 40.0"#,
            ),
            other: (
                r#""emit_averaged": true"#,
                r#""emit_averaged": true, "selection_half_life": "own""#,
            ),
            key: "selection_half_life",
        },
        Case {
            base: r#"{"name": "grid", "model": {"type": "ewridge", "ridge": [0.1, 1.0]}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 40.0, "emit_averaged": true, "selection_half_life": "own"}"#,
            spelled: (
                r#""emit_averaged": true"#,
                r#""emit_averaged": true, "average_eta": 1.0"#,
            ),
            other: (
                r#""emit_averaged": true"#,
                r#""emit_averaged": true, "average_eta": 2.0"#,
            ),
            key: "average_eta",
        },
        Case {
            base: r#"{"name": "f", "model": {"type": "ftrl"}, "targets": ["yb"], "features": ["x0", "x1"], "half_life": 40.0}"#,
            spelled: (r#""ftrl"}"#, r#""ftrl", "l2": 0.0, "standardize": true}"#),
            other: (r#""ftrl"}"#, r#""ftrl", "l2": 0.5}"#),
            key: "l2",
        },
        Case {
            base: r#"{"name": "s", "model": {"type": "sgd"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 40.0}"#,
            spelled: (
                r#""sgd"}"#,
                r#""sgd", "schedule": "inv_scaling", "learning_rate": 1.0, "power": 1.0}"#,
            ),
            other: (r#""sgd"}"#, r#""sgd", "schedule": "constant"}"#),
            key: "schedule",
        },
        Case {
            base: r#"{"name": "k", "model": {"type": "krls", "max_atoms": 20}, "targets": ["y"], "features": ["x0", "x1"]}"#,
            spelled: (
                r#""max_atoms": 20}"#,
                r#""max_atoms": 20, "scale_precision": 0.25}"#,
            ),
            other: (
                r#""max_atoms": 20}"#,
                r#""max_atoms": 20, "scale_precision": 0.125}"#,
            ),
            key: "scale_precision",
        },
        Case {
            base: r#"{"name": "k", "model": {"type": "krls", "max_atoms": 20}, "targets": ["y"], "features": ["x0", "x1"]}"#,
            spelled: (
                r#""max_atoms": 20}"#,
                r#""max_atoms": 20, "scale_precision": 0.25}"#,
            ),
            other: (r#""max_atoms": 20}"#, r#""max_atoms": 20, "gamma": 0.5}"#),
            key: "gamma",
        },
        Case {
            base: r#"{"name": "m", "model": {"type": "gmm", "n_components": 2}, "features": ["x0", "x1"], "half_life": 100.0}"#,
            spelled: (
                r#""n_components": 2}"#,
                r#""n_components": 2, "reg_covar": "scale"}"#,
            ),
            other: (
                r#""n_components": 2}"#,
                r#""n_components": 2, "reg_covar": 1e-6}"#,
            ),
            key: "reg_covar",
        },
        Case {
            base: r#"{"name": "b", "model": {"type": "bandit", "arms": ["a", "b"], "policy": "linucb", "seed": 7}, "targets": ["y", "arm"], "features": ["x0", "x1"], "half_life": 20.0}"#,
            spelled: (r#""seed": 7}"#, r#""seed": 7, "alpha": "auto"}"#),
            other: (r#""seed": 7}"#, r#""seed": 7, "alpha": 2.0}"#),
            key: "alpha",
        },
        Case {
            base: r#"{"name": "h", "model": {"type": "half_space_trees", "n_trees": 3, "height": 3, "window_rows": 10, "seed": 5}, "targets": ["p0"], "features": ["p0", "p1"]}"#,
            spelled: (r#""seed": 5}"#, r#""seed": 5, "limits": {}}"#),
            other: (
                r#""seed": 5}"#,
                r#""seed": 5, "limits": {"p0": [0.0, 1.0]}}"#,
            ),
            key: "limits",
        },
        Case {
            base: r#"{"name": "c", "model": {"type": "bocpd", "max_run": 40}, "targets": ["x0"], "features": ["x0", "x1"]}"#,
            spelled: (
                r#""max_run": 40}"#,
                r#""max_run": 40, "mean_precision_prior": 0.01, "prior_level": "birth"}"#,
            ),
            other: (
                r#""max_run": 40}"#,
                r#""max_run": 40, "mean_precision_prior": 1.0}"#,
            ),
            key: "mean_precision_prior",
        },
        Case {
            base: r#"{"name": "cov", "model": {"type": "ew_cov", "stats": ["cov", "shrinkage"], "shrinkage": "ledoit_wolf"}, "features": ["x0", "x1"], "half_life": 40.0}"#,
            spelled: (
                r#""ledoit_wolf"}"#,
                r#""ledoit_wolf", "shrinkage_target": "diagonal"}"#,
            ),
            other: (
                r#""ledoit_wolf"}"#,
                r#""ledoit_wolf", "shrinkage_target": "identity"}"#,
            ),
            key: "shrinkage_target",
        },
        Case {
            base: r#"{"name": "cls", "model": {"type": "ew_class", "classes": ["a", "b"], "precision_prior": 1e-6, "shrinkage": "oas"}, "targets": ["arm"], "features": ["x0", "x1"], "half_life": 40.0}"#,
            spelled: (r#""oas"}"#, r#""oas", "shrinkage_target": "diagonal"}"#),
            other: (r#""oas"}"#, r#""oas", "shrinkage_target": "identity"}"#),
            key: "shrinkage_target",
        },
        Case {
            base: r#"{"name": "dep", "model": {"type": "dependence"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 40.0}"#,
            spelled: (
                r#""dependence"}"#,
                r#""dependence", "measures": ["mi_mm"]}"#,
            ),
            other: (r#""dependence"}"#, r#""dependence", "measures": ["mi"]}"#),
            key: "measures",
        },
        Case {
            base: r#"{"name": "htc", "model": {"type": "hoeffding_tree_classifier", "classes": ["a", "b"], "grace_period": 20.0, "delta": 0.01}, "targets": ["arm"], "features": ["x0", "x1"]}"#,
            spelled: (
                r#""delta": 0.01}"#,
                r#""delta": 0.01, "split_test": "class_means"}"#,
            ),
            other: (
                r#""delta": 0.01}"#,
                r#""delta": 0.01, "split_test": "hoeffding"}"#,
            ),
            key: "split_test",
        },
        Case {
            base: r#"{"name": "c", "model": {"type": "bocpd", "max_run": 40}, "targets": ["x0"], "features": ["x0", "x1"]}"#,
            spelled: (
                r#""max_run": 40}"#,
                r#""max_run": 40, "prior_level": "birth"}"#,
            ),
            other: (
                r#""max_run": 40}"#,
                r#""max_run": 40, "prior_level": "fixed"}"#,
            ),
            key: "prior_level",
        },
    ]
}

/// Test (4), both sides: a state saved under a spec at its defaults loads
/// under the same spec with the defaults spelled out and goes on to the
/// bit; under another value it is refused, naming the setting.
#[test]
fn a_default_spelled_out_loads_and_another_value_is_refused() {
    for c in cases() {
        let specs = vec![spec(c.base)];
        let (bytes, went_on) = saved(&specs);
        let spelled = vec![spec(&c.base.replacen(c.spelled.0, c.spelled.1, 1))];
        assert_ne!(spelled, specs, "{}: the case spells nothing out", c.key);
        let mut loaded = Bank::load_bytes(&bytes, Some(&spelled))
            .unwrap_or_else(|e| panic!("{}: spelled out, refused: {e}", c.key));
        let resumed = fit(&mut loaded, &rows(SAVED_AT, MORE));
        assert!(same(&resumed, &went_on), "{}: spelled out, it moved", c.key);
        let other = vec![spec(&c.base.replacen(c.other.0, c.other.1, 1))];
        let err = match Bank::load_bytes(&bytes, Some(&other)) {
            Ok(_) => panic!("{}: another value, accepted", c.key),
            Err(e) => e,
        };
        assert!(
            err.contains("do not match") && err.contains(c.key),
            "{}: {err}",
            c.key
        );
    }
}

/// The other side of test (4): a spec that leaves out what the file gave
/// goes on with the file's value -- what a bank saved before a default
/// moved holds -- and says so; a new bank of that spec takes the code's.
#[test]
fn a_spec_that_leaves_out_what_the_file_gave_takes_the_files_value() {
    let given = vec![spec(&RIDGE_DRIFT.replace(
        r#""emit_drift": true"#,
        r#""emit_drift": true, "drift_delta": 3.0"#,
    ))];
    let (bytes, went_on) = saved(&given);
    let left_out = vec![spec(RIDGE_DRIFT)];
    let mut loaded = Bank::load_bytes(&bytes, Some(&left_out)).unwrap();
    let said = loaded.take_notices();
    assert!(
        said.iter()
            .any(|n| n.contains("drift_delta") && n.contains("3.0") && n.contains("0.5")),
        "{said:#?}"
    );
    let resumed = fit(&mut loaded, &rows(SAVED_AT, MORE));
    assert!(same(&resumed, &went_on));
    // Re-saved and loaded again under the same spec, it goes on alike.
    let again = loaded.save_bytes().unwrap();
    assert!(Bank::load_bytes(&again, Some(&left_out)).is_ok());
    let (_, plain) = saved(&left_out);
    assert!(
        !same(&plain, &went_on),
        "the file's value is not the code's"
    );
}

/// `bytes`, a current bank file, as 2.1.0 (schema 72) wrote it: the same
/// layout here, with no pins in its specs. (Schema 73, which these tests
/// stamped until task 791, was carried by no release and is refused.)
fn as_schema_72(bytes: &[u8]) -> Vec<u8> {
    let mut v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    let rmpv::Value::Map(m) = &mut v else {
        panic!("a state file is a map")
    };
    let mut unpinned = 0;
    for (k, val) in m.iter_mut() {
        match k.as_str() {
            Some("version") => *val = 72.into(),
            Some("specs") => {
                let rmpv::Value::Array(all) = val else {
                    panic!("specs are a list")
                };
                for s in all {
                    let rmpv::Value::Map(s) = s else {
                        panic!("a spec is a map")
                    };
                    let before = s.len();
                    s.retain(|(k, _)| k.as_str() != Some("pinned"));
                    unpinned += before - s.len();
                }
            }
            _ => {}
        }
    }
    assert!(unpinned > 0, "the current file pins its defaults");
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &v).unwrap();
    crate::reseal(&out)
}

/// Test (2)'s loader: a state saved before schema 74 holds no pins, and is
/// given 2.1.0's defaults at its load, so it goes on as it was saved -- in
/// a group met after the load too -- whatever the code's defaults have
/// become; and it re-saves with them pinned, as the current file does.
#[test]
fn a_state_saved_before_its_specs_held_defaults_goes_on_under_2_1_0s() {
    // Give `error_inflation_form: "in_sample"`, `ridge: 1e-6`,
    // `drift_threshold: 20.0` and `drift_options: {"cap": "inf"}` explicitly
    // so the baseline bank matches 2.1.0's moved rules while leaving
    // `drift_delta` and `max_error_inflation` unset for `pin_released` to pin.
    let grouped = RIDGE_DRIFT
        .replace(r#""ewridge"}"#, r#""ewridge", "ridge": 1e-6}"#)
        .replace(
            r#""coef_every": 1"#,
            r#""coef_every": 1, "group": "g", "error_inflation_form": "in_sample", "drift_threshold": 20.0, "drift_options": {"cap": "inf"}"#,
        );
    let specs = vec![spec(&grouped)];
    let (bytes, went_on) = saved(&specs);
    let old = as_schema_72(&bytes);
    let moved = [
        ("ridge", 10.0),
        ("drift_delta", 0.05),
        ("max_error_inflation", 1.02),
    ];
    let (resumed, resaved) = with_code_defaults(&moved, || {
        let mut loaded = Bank::load_bytes(&old, Some(&specs)).unwrap();
        let resaved = loaded.save_bytes().unwrap();
        (fit(&mut loaded, &rows(SAVED_AT, MORE)), resaved)
    });
    assert!(
        same(&resumed, &went_on),
        "a schema-72 state moved with the code"
    );
    assert_eq!(
        resaved, bytes,
        "it re-saves as the current file of the same bank"
    );
    // Leaving `error_inflation_form`, `ridge`, `drift_threshold` and
    // `drift_options` out on a schema-72 file pins 2.1.0's `"in_sample"`,
    // absolute `1e-6`, `threshold = 20.0` and uncapped `cap = "inf"`, so a
    // group new after the load stays on 2.1.0.
    let unset = vec![spec(
        &RIDGE_DRIFT.replace(r#""coef_every": 1"#, r#""coef_every": 1, "group": "g""#),
    )];
    let mut old_unset = as_schema_72(&bytes);
    let mut v = rmpv::decode::read_value(&mut &old_unset[..]).unwrap();
    if let rmpv::Value::Map(m) = &mut v {
        for (k, val) in m.iter_mut() {
            if k.as_str() == Some("specs")
                && let rmpv::Value::Array(all) = val
            {
                for s in all {
                    if let rmpv::Value::Map(sm) = s {
                        sm.retain(|(sk, _)| {
                            !matches!(
                                sk.as_str(),
                                Some("error_inflation_form" | "drift_threshold" | "drift_options")
                            )
                        });
                        for (mk, mv) in sm.iter_mut() {
                            if mk.as_str() == Some("model")
                                && let rmpv::Value::Map(mm) = mv
                            {
                                mm.retain(|(fk, _)| fk.as_str() != Some("ridge"));
                            }
                        }
                    }
                }
            }
        }
    }
    old_unset.clear();
    rmpv::encode::write_value(&mut old_unset, &v).unwrap();
    let old_unset = crate::reseal(&old_unset);
    let mut loaded_unset = Bank::load_bytes(&old_unset, Some(&unset)).unwrap();
    let resumed_unset = fit(&mut loaded_unset, &rows(SAVED_AT, MORE));
    assert!(
        same(&resumed_unset, &went_on),
        "a schema-72 ewridge without error_inflation_form/ridge/drift defaults did not stay on 2.1.0"
    );
}

/// Review 2026-12-11 (GLM-01, GLM-03): schema-72 `sgd` and `ftrl` files
/// saved with unset defaults take 2.1.0's defaults (`schedule="constant"`,
/// `learning_rate=0.01` for `sgd`; `l2=1.0`, `standardize=false` for `ftrl`)
/// on load, while a fresh bank of the same spec takes the new defaults.
#[test]
fn schema_72_sgd_and_ftrl_keep_released_defaults_on_load() {
    // 1. SGD with finite half-life and unset schedule/learning_rate.
    let sgd_unset = spec(
        r#"{"name": "s", "model": {"type": "sgd"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 40.0, "group": "g"}"#,
    );
    let sgd_210 = spec(
        r#"{"name": "s", "model": {"type": "sgd", "schedule": "constant", "learning_rate": 0.01}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 40.0, "group": "g"}"#,
    );
    let (bytes_210, went_on_210) = saved(&[sgd_210]);
    // Strip pins & set version=72, and drop explicit `schedule`/`learning_rate`
    // from the saved spec so it looks like a 2.1.0 file that left them unset.
    let old_sgd = {
        let mut v = rmpv::decode::read_value(&mut &as_schema_72(&bytes_210)[..]).unwrap();
        let rmpv::Value::Map(m) = &mut v else {
            panic!()
        };
        for (k, val) in m.iter_mut() {
            if k.as_str() == Some("specs") {
                let rmpv::Value::Array(all) = val else {
                    panic!()
                };
                let rmpv::Value::Map(sm) = &mut all[0] else {
                    panic!()
                };
                for (sk, sv) in sm.iter_mut() {
                    if sk.as_str() == Some("model") {
                        let rmpv::Value::Map(mm) = sv else { panic!() };
                        mm.retain(|(mk, _)| {
                            !matches!(mk.as_str(), Some("schedule") | Some("learning_rate"))
                        });
                    }
                }
            }
        }
        let mut out = Vec::new();
        rmpv::encode::write_value(&mut out, &v).unwrap();
        crate::reseal(&out)
    };
    let mut loaded_sgd =
        Bank::load_bytes(&old_sgd, Some(std::slice::from_ref(&sgd_unset))).unwrap();
    let resumed_sgd = fit(&mut loaded_sgd, &rows(SAVED_AT, MORE));
    assert!(
        same(&resumed_sgd, &went_on_210),
        "schema-72 sgd moved off 2.1.0 defaults"
    );
    let (_, fresh_sgd) = saved(&[sgd_unset]);
    assert!(
        !same(&fresh_sgd, &went_on_210),
        "fresh sgd should use decay-matched inv_scaling, not 2.1.0 constant"
    );

    // 2. FTRL with finite half-life and unset l2/standardize.
    let ftrl_unset = spec(
        r#"{"name": "f", "model": {"type": "ftrl"}, "targets": ["yb"], "features": ["x0", "x1"], "half_life": 40.0, "group": "g"}"#,
    );
    let ftrl_210 = spec(
        r#"{"name": "f", "model": {"type": "ftrl", "l2": 1.0, "standardize": false}, "targets": ["yb"], "features": ["x0", "x1"], "half_life": 40.0, "group": "g"}"#,
    );
    let (fbytes_210, fwent_210) = saved(&[ftrl_210]);
    let old_ftrl = {
        let mut v = rmpv::decode::read_value(&mut &as_schema_72(&fbytes_210)[..]).unwrap();
        let rmpv::Value::Map(m) = &mut v else {
            panic!()
        };
        for (k, val) in m.iter_mut() {
            if k.as_str() == Some("specs") {
                let rmpv::Value::Array(all) = val else {
                    panic!()
                };
                let rmpv::Value::Map(sm) = &mut all[0] else {
                    panic!()
                };
                for (sk, sv) in sm.iter_mut() {
                    if sk.as_str() == Some("model") {
                        let rmpv::Value::Map(mm) = sv else { panic!() };
                        mm.retain(|(mk, _)| {
                            !matches!(mk.as_str(), Some("l2") | Some("standardize"))
                        });
                    }
                }
            }
        }
        let mut out = Vec::new();
        rmpv::encode::write_value(&mut out, &v).unwrap();
        crate::reseal(&out)
    };
    let mut loaded_ftrl =
        Bank::load_bytes(&old_ftrl, Some(std::slice::from_ref(&ftrl_unset))).unwrap();
    let resumed_ftrl = fit(&mut loaded_ftrl, &rows(SAVED_AT, MORE));
    assert!(
        same(&resumed_ftrl, &fwent_210),
        "schema-72 ftrl moved off 2.1.0 l2=1.0/standardize=false pins"
    );
    let (_, fresh_ftrl) = saved(&[ftrl_unset]);
    assert!(
        !same(&fresh_ftrl, &fwent_210),
        "fresh ftrl should use l2=0.0/standardize=true, not 2.1.0 defaults"
    );

    // 3. KRLS with unset gamma keeps 2.1.0's absolute 1/k on load, while a fresh
    // bank uses automatic per-feature standardized scaling (`scale_precision=0.25`).
    let krls_unset = spec(
        r#"{"name": "k", "model": {"type": "krls", "max_atoms": 20}, "targets": ["y"], "features": ["x0", "x1"], "group": "g"}"#,
    );
    let krls_210 = spec(
        r#"{"name": "k", "model": {"type": "krls", "max_atoms": 20, "gamma": 0.5}, "targets": ["y"], "features": ["x0", "x1"], "group": "g"}"#,
    );
    let (kbytes_210, kwent_210) = saved(&[krls_210]);
    let old_krls = {
        let mut v = rmpv::decode::read_value(&mut &as_schema_72(&kbytes_210)[..]).unwrap();
        let rmpv::Value::Map(m) = &mut v else {
            panic!()
        };
        for (k, val) in m.iter_mut() {
            if k.as_str() == Some("specs") {
                let rmpv::Value::Array(all) = val else {
                    panic!()
                };
                let rmpv::Value::Map(sm) = &mut all[0] else {
                    panic!()
                };
                for (sk, sv) in sm.iter_mut() {
                    if sk.as_str() == Some("model") {
                        let rmpv::Value::Map(mm) = sv else { panic!() };
                        mm.retain(|(mk, _)| mk.as_str() != Some("gamma"));
                    }
                }
            }
        }
        let mut out = Vec::new();
        rmpv::encode::write_value(&mut out, &v).unwrap();
        crate::reseal(&out)
    };
    let mut loaded_krls =
        Bank::load_bytes(&old_krls, Some(std::slice::from_ref(&krls_unset))).unwrap();
    let resumed_krls = fit(&mut loaded_krls, &rows(SAVED_AT, MORE));
    assert!(
        same(&resumed_krls, &kwent_210),
        "schema-72 krls moved off 2.1.0 absolute gamma=1/k pin"
    );
    let (_, fresh_krls) = saved(&[krls_unset]);
    assert!(
        !same(&fresh_krls, &kwent_210),
        "fresh krls should use per-feature standardized scaling, not 2.1.0 absolute gamma"
    );
}

/// Strip `model_keys` from `specs[0].model` in a schema-72 copy of `bytes`.
fn as_schema_72_without_model_keys(bytes: &[u8], model_keys: &[&str]) -> Vec<u8> {
    let mut v = rmpv::decode::read_value(&mut &as_schema_72(bytes)[..]).unwrap();
    let rmpv::Value::Map(m) = &mut v else {
        panic!()
    };
    for (k, val) in m.iter_mut() {
        if k.as_str() == Some("specs") {
            let rmpv::Value::Array(all) = val else {
                panic!()
            };
            let rmpv::Value::Map(sm) = &mut all[0] else {
                panic!()
            };
            for (sk, sv) in sm.iter_mut() {
                if sk.as_str() == Some("model") {
                    let rmpv::Value::Map(mm) = sv else { panic!() };
                    mm.retain(|(mk, _)| !mk.as_str().is_some_and(|s| model_keys.contains(&s)));
                }
            }
        }
    }
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &v).unwrap();
    crate::reseal(&out)
}

/// Review 2026-12-11 (COV-01, COV-02): schema-72 `ew_cov`, `ew_class`, and
/// `dependence` files saved with unset `shrinkage_target` / `measures` take
/// 2.1.0's defaults (`"identity"` and `["mi"]`) on load and continue to the
/// bit (including groups first seen after the load), while fresh banks take
/// the new defaults (`"diagonal"` and `["mi_mm"]`).
#[test]
fn schema_72_shrinkage_target_and_dependence_measures_keep_released_defaults_on_load() {
    // 1. ew_cov with ledoit_wolf shrinkage and unset shrinkage_target.
    let cov_unset = spec(
        r#"{"name": "cov", "model": {"type": "ew_cov", "stats": ["cov", "corr", "shrinkage"], "shrinkage": "ledoit_wolf"}, "features": ["x0", "x1"], "half_life": 40.0, "group": "g"}"#,
    );
    let cov_210 = spec(
        r#"{"name": "cov", "model": {"type": "ew_cov", "stats": ["cov", "corr", "shrinkage"], "shrinkage": "ledoit_wolf", "shrinkage_target": "identity"}, "features": ["x0", "x1"], "half_life": 40.0, "group": "g"}"#,
    );
    let cov_diag = spec(
        r#"{"name": "cov", "model": {"type": "ew_cov", "stats": ["cov", "corr", "shrinkage"], "shrinkage": "ledoit_wolf", "shrinkage_target": "diagonal"}, "features": ["x0", "x1"], "half_life": 40.0, "group": "g"}"#,
    );
    let (cbytes_210, cwent_210) = saved(std::slice::from_ref(&cov_210));
    let old_cov = as_schema_72_without_model_keys(&cbytes_210, &["shrinkage_target"]);
    let mut loaded_cov =
        Bank::load_bytes(&old_cov, Some(std::slice::from_ref(&cov_unset))).unwrap();
    let resumed_cov = fit(&mut loaded_cov, &rows(SAVED_AT, MORE));
    assert!(
        same(&resumed_cov, &cwent_210),
        "schema-72 ew_cov moved off 2.1.0 identity target"
    );
    assert!(Bank::load_bytes(&old_cov, Some(&[cov_210])).is_ok());
    let err = Bank::load_bytes(&old_cov, Some(&[cov_diag]))
        .err()
        .expect("explicit diagonal on schema-72 identity file must be refused");
    assert!(err.contains("shrinkage_target"), "{err}");
    let (_, fresh_cov) = saved(&[cov_unset]);
    assert!(
        !same(&fresh_cov, &cwent_210),
        "fresh ew_cov should use diagonal target, not 2.1.0 identity"
    );

    // 2. ew_class with oas shrinkage and unset shrinkage_target.
    let cls_unset = spec(
        r#"{"name": "cls", "model": {"type": "ew_class", "classes": ["a", "b"], "precision_prior": 1e-6, "shrinkage": "oas"}, "targets": ["arm"], "features": ["x0", "x1"], "half_life": 40.0, "group": "g"}"#,
    );
    let cls_210 = spec(
        r#"{"name": "cls", "model": {"type": "ew_class", "classes": ["a", "b"], "precision_prior": 1e-6, "shrinkage": "oas", "shrinkage_target": "identity"}, "targets": ["arm"], "features": ["x0", "x1"], "half_life": 40.0, "group": "g"}"#,
    );
    let cls_diag = spec(
        r#"{"name": "cls", "model": {"type": "ew_class", "classes": ["a", "b"], "precision_prior": 1e-6, "shrinkage": "oas", "shrinkage_target": "diagonal"}, "targets": ["arm"], "features": ["x0", "x1"], "half_life": 40.0, "group": "g"}"#,
    );
    let (clbytes_210, clwent_210) = saved(std::slice::from_ref(&cls_210));
    let old_cls = as_schema_72_without_model_keys(&clbytes_210, &["shrinkage_target"]);
    let mut loaded_cls =
        Bank::load_bytes(&old_cls, Some(std::slice::from_ref(&cls_unset))).unwrap();
    let resumed_cls = fit(&mut loaded_cls, &rows(SAVED_AT, MORE));
    assert!(
        same(&resumed_cls, &clwent_210),
        "schema-72 ew_class moved off 2.1.0 identity target"
    );
    assert!(Bank::load_bytes(&old_cls, Some(&[cls_210])).is_ok());
    let err = Bank::load_bytes(&old_cls, Some(&[cls_diag]))
        .err()
        .expect("explicit diagonal on schema-72 ew_class file must be refused");
    assert!(err.contains("shrinkage_target"), "{err}");
    let (_, fresh_cls) = saved(&[cls_unset]);
    assert!(
        !same(&fresh_cls, &clwent_210),
        "fresh ew_class should use diagonal target, not 2.1.0 identity"
    );

    // 3. dependence with unset measures.
    let dep_unset = spec(
        r#"{"name": "dep", "model": {"type": "dependence"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 40.0, "group": "g"}"#,
    );
    let dep_210 = spec(
        r#"{"name": "dep", "model": {"type": "dependence", "measures": ["mi"]}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 40.0, "group": "g"}"#,
    );
    let dep_new = spec(
        r#"{"name": "dep", "model": {"type": "dependence", "measures": ["mi_mm"]}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 40.0, "group": "g"}"#,
    );
    let (dbytes_210, dwent_210) = saved(std::slice::from_ref(&dep_210));
    let old_dep = as_schema_72_without_model_keys(&dbytes_210, &["measures"]);
    let mut loaded_dep =
        Bank::load_bytes(&old_dep, Some(std::slice::from_ref(&dep_unset))).unwrap();
    let resumed_dep = fit(&mut loaded_dep, &rows(SAVED_AT, MORE));
    assert!(
        same(&resumed_dep, &dwent_210),
        "schema-72 dependence moved off 2.1.0 [\"mi\"] default"
    );
    assert!(Bank::load_bytes(&old_dep, Some(&[dep_210])).is_ok());
    let err = Bank::load_bytes(&old_dep, Some(&[dep_new]))
        .err()
        .expect("explicit [\"mi_mm\"] on schema-72 [\"mi\"] file must be refused");
    assert!(err.contains("measures"), "{err}");
    let (_, fresh_dep) = saved(&[dep_unset]);
    assert!(
        !same(&fresh_dep, &dwent_210),
        "fresh dependence should use [\"mi_mm\"], not 2.1.0 [\"mi\"]"
    );
}

/// Review 2026-12-11 (TREE-08/RUN-09): a schema-72 `half_space_trees` file
/// saved with unset `limits` pins 2.1.0's `[0.0, 1.0]` per feature on load and
/// continues to the bit (including on a group new after load), while a fresh
/// bank of the same spec learns limits from the first window.
#[test]
fn schema_72_hst_keeps_released_limits_on_load() {
    let hst_unset = spec(
        r#"{"name": "h", "model": {"type": "half_space_trees", "n_trees": 4, "height": 4, "window_rows": 10, "seed": 5}, "targets": ["x0"], "features": ["x0", "x1"], "group": "g"}"#,
    );
    let hst_210 = spec(
        r#"{"name": "h", "model": {"type": "half_space_trees", "n_trees": 4, "height": 4, "window_rows": 10, "limits": {"x0": [0.0, 1.0], "x1": [0.0, 1.0]}, "seed": 5}, "targets": ["x0"], "features": ["x0", "x1"], "group": "g"}"#,
    );
    let (bytes_210, went_on_210) = saved(&[hst_210]);
    // Strip pins, downgrade version to 72, and remove explicit `limits` from
    // the saved spec so it matches a 2.1.0 file built with unset `limits`.
    let old_hst = {
        let mut v = rmpv::decode::read_value(&mut &as_schema_72(&bytes_210)[..]).unwrap();
        let rmpv::Value::Map(m) = &mut v else {
            panic!()
        };
        for (k, val) in m.iter_mut() {
            if k.as_str() == Some("specs") {
                let rmpv::Value::Array(all) = val else {
                    panic!()
                };
                let rmpv::Value::Map(sm) = &mut all[0] else {
                    panic!()
                };
                for (sk, sv) in sm.iter_mut() {
                    if sk.as_str() == Some("model") {
                        let rmpv::Value::Map(mm) = sv else { panic!() };
                        mm.retain(|(mk, _)| mk.as_str() != Some("limits"));
                    }
                }
            }
        }
        let mut out = Vec::new();
        rmpv::encode::write_value(&mut out, &v).unwrap();
        crate::reseal(&out)
    };
    let mut loaded = Bank::load_bytes(&old_hst, Some(std::slice::from_ref(&hst_unset))).unwrap();
    let said = loaded.take_notices();
    assert!(
        said.iter()
            .any(|n| n.contains("limits") && n.contains("learned")),
        "{said:#?}"
    );
    let resumed = fit(&mut loaded, &rows(SAVED_AT, MORE));
    assert!(
        same(&resumed, &went_on_210),
        "schema-72 hst moved off 2.1.0 [0.0, 1.0] limits"
    );
    let (_, fresh) = saved(&[hst_unset]);
    assert!(
        !same(&fresh, &went_on_210),
        "fresh hst should use learned limits, not 2.1.0 [0.0, 1.0]"
    );
}

/// Review 2026-12-11 (TREE-02, CEN-01): schema-72 `bandit` banks (`linucb`,
/// `lints`, `epsilon_greedy`) continue under 2.1.0's absolute prior, zero
/// reward centre, unscaled width, and `alpha = 1.0` on load — both in groups
/// saved in the file and in new groups met after the load — while fresh banks
/// take the standardized prior, pooled reward centring, `sigma_hat`-scaled
/// width, and `alpha = "auto"` for `linucb`.
#[test]
fn schema_72_bandit_keeps_released_defaults_on_load() {
    use crate::spec::pinned::Era;

    for (label, text) in [
        (
            "linucb",
            r#"{"name": "b", "model": {"type": "bandit", "arms": ["a", "b"], "policy": "linucb", "seed": 7}, "targets": ["y", "arm"], "features": ["x0", "x1"], "half_life": 20.0, "group": "g"}"#,
        ),
        (
            "lints",
            r#"{"name": "b", "model": {"type": "bandit", "arms": ["a", "b"], "policy": "lints", "seed": 7}, "targets": ["y", "arm"], "features": ["x0", "x1"], "half_life": 20.0, "group": "g"}"#,
        ),
        (
            "epsilon_greedy",
            r#"{"name": "b", "model": {"type": "bandit", "arms": ["a", "b"], "policy": "epsilon_greedy", "seed": 7}, "targets": ["y", "arm"], "features": ["x0", "x1"], "half_life": 20.0, "group": "g"}"#,
        ),
    ] {
        let unset = spec(text);
        let mut s_210 = unset.clone();
        s_210.pin(Era::Released);
        let (bytes_210, went_on_210) = saved(&[s_210]);
        let old_bytes = as_schema_72(&bytes_210);
        let mut loaded = Bank::load_bytes(&old_bytes, Some(std::slice::from_ref(&unset))).unwrap();
        let resumed = fit(&mut loaded, &rows(SAVED_AT, MORE));
        assert!(
            same(&resumed, &went_on_210),
            "schema-72 {label} moved off 2.1.0 defaults"
        );
        let (_, fresh) = saved(&[unset]);
        assert!(
            !same(&fresh, &went_on_210),
            "fresh {label} should use scale-free prior/width, not 2.1.0 absolute"
        );
    }
}

/// Review 2026-12-11 (TREE-03): schema-72 `hoeffding_tree_regressor` files
/// saved with unset `radius` pin 2.1.0's absolute `0.25` on load (in saved
/// groups and new groups alike), emit a notice naming `radius`, and continue
/// to the bit; a fresh bank takes the adaptive default and refuses an
/// explicit fixed `radius` mismatch.
#[test]
fn schema_72_hoeffding_tree_regressor_keeps_released_radius_on_load() {
    let htr_unset = spec(
        r#"{"name": "htr", "model": {"type": "hoeffding_tree_regressor", "grace_period": 20.0, "delta": 0.01, "max_slots": 16}, "targets": ["y"], "features": ["x0", "x1"], "group": "g"}"#,
    );
    let htr_210 = spec(
        r#"{"name": "htr", "model": {"type": "hoeffding_tree_regressor", "grace_period": 20.0, "delta": 0.01, "max_slots": 16, "radius": 0.25, "leaf_prediction": "mean"}, "targets": ["y"], "features": ["x0", "x1"], "group": "g"}"#,
    );
    // Scale features down by 1e-3 so adaptive and fixed radius=0.25 diverge sharply.
    let scaled_rows = |from: usize, n: usize| -> DataFrame {
        let mut df = rows(from, n);
        for col in ["x0", "x1"] {
            let s = df.column(col).unwrap().f64().unwrap() * 1e-3;
            df.replace(col, s.into_series().into()).unwrap();
        }
        df
    };
    let mut b210 = Bank::new(vec![htr_210.clone()]).unwrap();
    fit(&mut b210, &scaled_rows(0, SAVED_AT));
    let bytes_210 = b210.save_bytes().unwrap();
    let went_on_210 = fit(&mut b210, &scaled_rows(SAVED_AT, MORE));

    // Strip pins, set version=72, and drop explicit `radius` and
    // `leaf_prediction` (2.1.0's mean leaves) from the saved spec so it
    // matches a 2.1.0 file saved with both left to the default.
    let old_htr = {
        let mut v = rmpv::decode::read_value(&mut &as_schema_72(&bytes_210)[..]).unwrap();
        let rmpv::Value::Map(m) = &mut v else {
            panic!()
        };
        for (k, val) in m.iter_mut() {
            if k.as_str() == Some("specs") {
                let rmpv::Value::Array(all) = val else {
                    panic!()
                };
                let rmpv::Value::Map(sm) = &mut all[0] else {
                    panic!()
                };
                for (sk, sv) in sm.iter_mut() {
                    if sk.as_str() == Some("model") {
                        let rmpv::Value::Map(mm) = sv else { panic!() };
                        mm.retain(|(mk, _)| {
                            !matches!(mk.as_str(), Some("radius" | "leaf_prediction"))
                        });
                    }
                }
            }
        }
        let mut out = Vec::new();
        rmpv::encode::write_value(&mut out, &v).unwrap();
        crate::reseal(&out)
    };
    let mut loaded_unset =
        Bank::load_bytes(&old_htr, Some(std::slice::from_ref(&htr_unset))).unwrap();
    let notices = loaded_unset.take_notices();
    assert!(
        notices
            .iter()
            .any(|n| n.contains("radius") && n.contains("0.25") && n.contains("\"auto\"")),
        "expected radius notice on schema-72 load, got {notices:#?}"
    );
    let resumed = fit(&mut loaded_unset, &scaled_rows(SAVED_AT, MORE));
    assert!(
        same(&resumed, &went_on_210),
        "schema-72 hoeffding_tree_regressor moved off 2.1.0 radius=0.25"
    );

    // Explicitly passing `radius=0.25` loads silently; another value is refused.
    let mut loaded_210 = Bank::load_bytes(&old_htr, Some(&[htr_210])).unwrap();
    assert!(
        !loaded_210
            .take_notices()
            .iter()
            .any(|n| n.contains("radius")),
        "explicit radius=0.25 should not emit a radius notice"
    );
    let htr_other = spec(
        r#"{"name": "htr", "model": {"type": "hoeffding_tree_regressor", "grace_period": 20.0, "delta": 0.01, "max_slots": 16, "radius": 0.5}, "targets": ["y"], "features": ["x0", "x1"], "group": "g"}"#,
    );
    let err = match Bank::load_bytes(&old_htr, Some(&[htr_other])) {
        Ok(_) => panic!("mismatched radius accepted on schema-72 file"),
        Err(e) => e,
    };
    assert!(
        err.contains("do not match") && err.contains("radius"),
        "{err}"
    );

    // A fresh bank takes adaptive radius (distinct from fixed 0.25 on 1e-3 features)
    // and refuses an explicit `radius=0.25` at reload.
    let mut b_fresh = Bank::new(vec![htr_unset.clone()]).unwrap();
    fit(&mut b_fresh, &scaled_rows(0, SAVED_AT));
    let fresh_bytes = b_fresh.save_bytes().unwrap();
    let fresh_out = fit(&mut b_fresh, &scaled_rows(SAVED_AT, MORE));
    assert!(
        !same(&fresh_out, &went_on_210),
        "fresh hoeffding_tree_regressor should use adaptive radius, not fixed 0.25"
    );
    let htr_fixed = spec(
        r#"{"name": "htr", "model": {"type": "hoeffding_tree_regressor", "grace_period": 20.0, "delta": 0.01, "max_slots": 16, "radius": 0.25}, "targets": ["y"], "features": ["x0", "x1"], "group": "g"}"#,
    );
    let err = match Bank::load_bytes(&fresh_bytes, Some(&[htr_fixed])) {
        Ok(_) => panic!("explicit fixed radius accepted on adaptive schema-74 file"),
        Err(e) => e,
    };
    assert!(
        err.contains("do not match") && err.contains("radius"),
        "{err}"
    );
}

/// Review 2026-12-11 (REG-01, REG-05): schema-72 `bocpd` and `gmm` files saved
/// with unset defaults take 2.1.0's defaults (`prior_level="fixed"`,
/// `mean_precision_prior=1.0` for `bocpd`; `reg_covar=1e-6` for `gmm`) on load,
/// including in a group met after load, while fresh banks take the new defaults.
#[test]
fn schema_72_bocpd_and_gmm_keep_released_defaults_on_load() {
    // 1. BOCPD with unset prior_level and mean_precision_prior.
    let bocpd_unset = spec(
        r#"{"name": "c", "model": {"type": "bocpd", "max_run": 40}, "targets": ["x0"], "features": ["x0", "x1"], "group": "g"}"#,
    );
    let bocpd_210 = spec(
        r#"{"name": "c", "model": {"type": "bocpd", "max_run": 40, "prior_level": "fixed", "mean_precision_prior": 1.0}, "targets": ["x0"], "features": ["x0", "x1"], "group": "g"}"#,
    );
    let (bbytes_210, bwent_210) = saved(&[bocpd_210]);
    let old_bocpd = {
        let mut v = rmpv::decode::read_value(&mut &as_schema_72(&bbytes_210)[..]).unwrap();
        let rmpv::Value::Map(m) = &mut v else {
            panic!()
        };
        for (k, val) in m.iter_mut() {
            if k.as_str() == Some("specs") {
                let rmpv::Value::Array(all) = val else {
                    panic!()
                };
                let rmpv::Value::Map(sm) = &mut all[0] else {
                    panic!()
                };
                for (sk, sv) in sm.iter_mut() {
                    if sk.as_str() == Some("model") {
                        let rmpv::Value::Map(mm) = sv else { panic!() };
                        mm.retain(|(mk, _)| {
                            !matches!(
                                mk.as_str(),
                                Some("prior_level") | Some("mean_precision_prior")
                            )
                        });
                    }
                }
            }
        }
        let mut out = Vec::new();
        rmpv::encode::write_value(&mut out, &v).unwrap();
        crate::reseal(&out)
    };
    let mut loaded_bocpd =
        Bank::load_bytes(&old_bocpd, Some(std::slice::from_ref(&bocpd_unset))).unwrap();
    let resumed_bocpd = fit(&mut loaded_bocpd, &rows(SAVED_AT, MORE));
    assert!(
        same(&resumed_bocpd, &bwent_210),
        "schema-72 bocpd moved off 2.1.0 fixed/kappa=1 defaults"
    );
    let (_, fresh_bocpd) = saved(&[bocpd_unset]);
    assert!(
        !same(&fresh_bocpd, &bwent_210),
        "fresh bocpd should use birth/kappa=0.01, not 2.1.0 defaults"
    );

    // 2. GMM with unset reg_covar.
    let gmm_unset = spec(
        r#"{"name": "gm", "model": {"type": "gmm", "n_components": 1}, "features": ["x0", "x1"], "half_life": 100.0, "group": "g"}"#,
    );
    let gmm_210 = spec(
        r#"{"name": "gm", "model": {"type": "gmm", "n_components": 1, "reg_covar": 1e-6}, "features": ["x0", "x1"], "half_life": 100.0, "group": "g"}"#,
    );
    let (gbytes_210, gwent_210) = saved(&[gmm_210]);
    let old_gmm = {
        let mut v = rmpv::decode::read_value(&mut &as_schema_72(&gbytes_210)[..]).unwrap();
        let rmpv::Value::Map(m) = &mut v else {
            panic!()
        };
        for (k, val) in m.iter_mut() {
            if k.as_str() == Some("specs") {
                let rmpv::Value::Array(all) = val else {
                    panic!()
                };
                let rmpv::Value::Map(sm) = &mut all[0] else {
                    panic!()
                };
                for (sk, sv) in sm.iter_mut() {
                    if sk.as_str() == Some("model") {
                        let rmpv::Value::Map(mm) = sv else { panic!() };
                        mm.retain(|(mk, _)| mk.as_str() != Some("reg_covar"));
                    }
                }
            }
        }
        let mut out = Vec::new();
        rmpv::encode::write_value(&mut out, &v).unwrap();
        crate::reseal(&out)
    };
    let mut loaded_gmm =
        Bank::load_bytes(&old_gmm, Some(std::slice::from_ref(&gmm_unset))).unwrap();
    let resumed_gmm = fit(&mut loaded_gmm, &rows(SAVED_AT, MORE));
    assert!(
        same(&resumed_gmm, &gwent_210),
        "schema-72 gmm moved off 2.1.0 reg_covar=1e-6 default"
    );
    let (_, fresh_gmm) = saved(&[gmm_unset]);
    assert!(
        !same(&fresh_gmm, &gwent_210),
        "fresh gmm should use reg_covar=\"scale\", not 2.1.0 absolute 1e-6"
    );
}

/// `bytes` as 2.2.0 (schema 75) wrote it: the same layout, without the one
/// key its pins lacked, `hmm_seed_metric`, and without the mark the current
/// state's settings hold.
fn as_schema_75_hmm(bytes: &[u8]) -> Vec<u8> {
    fn without(v: &mut rmpv::Value, key: &str) -> usize {
        match v {
            rmpv::Value::Map(m) => {
                let before = m.len();
                m.retain(|(k, _)| k.as_str() != Some(key));
                before - m.len() + m.iter_mut().map(|(_, v)| without(v, key)).sum::<usize>()
            }
            rmpv::Value::Array(a) => a.iter_mut().map(|v| without(v, key)).sum(),
            _ => 0,
        }
    }
    let mut v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    assert_eq!(without(&mut v, "hmm_seed_metric"), 1, "the file pins it");
    without(&mut v, "seed_spread");
    let rmpv::Value::Map(m) = &mut v else {
        panic!("a state file is a map")
    };
    for (k, val) in m.iter_mut() {
        if k.as_str() == Some("version") {
            *val = 75.into();
        }
    }
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &v).unwrap();
    crate::reseal(&out)
}

/// PLAN 906: an `hmm` that 2.2.0 saved while it still held its first rows
/// seeds on the features as they are, as 2.2.0 would have, in the group the
/// file holds and in one met after the load; it saves its pin, and a second
/// load goes on alike. A bank built now parts the same rows in units of
/// each feature's spread. Here `x1` is in a unit 50 times `x0`'s, so the
/// two metrics part the rows by different features.
#[test]
fn a_schema_75_hmm_saved_before_its_start_seeds_on_the_raw_metric() {
    const TEXT: &str = r#"{"name": "h", "model": {"type": "hmm", "n_components": 2, "precision_prior": 0.1, "warm_rows": 150}, "features": ["x0", "x1"], "half_life": 400.0, "group": "g"}"#;
    let stream = |from: usize, n: usize| {
        let mut df = rows(from, n);
        let x1 = df.column("x1").unwrap() * 50.0;
        df.with_column(x1).unwrap();
        df
    };
    // Enough rows after the save for the second group's own start.
    let (more, rest) = (stream(SAVED_AT, 900), stream(SAVED_AT + 900, 60));
    let now = spec(TEXT);
    let raw = spec(&TEXT.replacen('{', r#"{"pinned": {"hmm_seed_metric": "raw"}, "#, 1));
    let run = |s: &Spec| {
        let mut bank = Bank::new(vec![s.clone()]).unwrap();
        let first = fit(&mut bank, &stream(0, SAVED_AT));
        let bytes = bank.save_bytes().unwrap();
        (first, bytes, fit(&mut bank, &more), fit(&mut bank, &rest))
    };
    let (_, bytes, went_on, went_last) = run(&raw);
    let (_, new_bytes, new_on, _) = run(&now);
    let of = |df: &DataFrame, g: i64| {
        let keep = more.column("g").unwrap().i64().unwrap().equal(g);
        df.filter(&keep).unwrap()
    };
    for g in [1, 2] {
        assert!(
            !same(&of(&went_on, g), &of(&new_on, g)),
            "the two metrics part group {g}'s rows alike"
        );
    }
    // The file as 2.2.0 wrote it, made from either bank: before the start
    // the two hold the same rows.
    for bytes in [&bytes, &new_bytes] {
        let old = as_schema_75_hmm(bytes);
        let mut loaded = Bank::load_bytes(&old, Some(std::slice::from_ref(&now))).unwrap();
        assert!(same(&fit(&mut loaded, &more), &went_on), "the start moved");
        let again = loaded.save_bytes().unwrap();
        let mut loaded = Bank::load_bytes(&again, Some(std::slice::from_ref(&now))).unwrap();
        assert!(same(&fit(&mut loaded, &rest), &went_last));
    }
    // The current file goes on under its own.
    let mut loaded = Bank::load_bytes(&new_bytes, Some(std::slice::from_ref(&now))).unwrap();
    assert!(same(&fit(&mut loaded, &more), &new_on));
}
