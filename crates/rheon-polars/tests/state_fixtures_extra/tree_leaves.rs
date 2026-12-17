//! The regressor's leaf forms in the bank fixture (PLAN 621).

use super::*;
use rheon_codec::BankFiles;

/// The specs of `bank_hoeffding_tree_leaves` (schema 73, PLAN 621): the
/// regressor's leaf models and leaf intervals. `adaptive` reads a
/// standardized perceptron leaf and two leaf-interval levels, `model` an
/// unstandardized one with a penalty and one level, and `ridge` a ridge
/// leaf under its own selector decay and sketch settings: each form a
/// leaf's model and sketch take, and the extras' fields both ways.
fn hoeffding_tree_leaves_specs() -> Vec<Spec> {
    [
        r#"{"name": "adaptive", "model": {"type": "hoeffding_tree_regressor", "grace_period": 15.0, "delta": 0.01, "max_slots": 16, "leaf_prediction": "adaptive", "leaf_interval": [0.5, 0.9]}, "targets": ["y"], "features": ["x0", "x1"], "group": "g", "weight": "w"}"#,
        r#"{"name": "model", "model": {"type": "hoeffding_tree_regressor", "grace_period": 15.0, "delta": 0.01, "max_slots": 16, "leaf_prediction": "model", "leaf_standardize": false, "leaf_learning_rate": 0.05, "leaf_l2": 0.01, "leaf_interval": 0.8}, "targets": ["y"], "features": ["x0", "x1"], "group": "g", "weight": "w"}"#,
        r#"{"name": "ridge", "model": {"type": "hoeffding_tree_regressor", "grace_period": 15.0, "delta": 0.01, "max_slots": 16, "leaf_prediction": "adaptive", "leaf_model": "ridge", "leaf_ridge": 0.5, "leaf_selector_decay": 0.9, "leaf_interval": 0.9, "leaf_relative_accuracy": 0.02, "leaf_max_bins": 16}, "targets": ["y"], "features": ["x0", "x1"], "group": "g", "weight": "w"}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

pub(crate) fn first() -> (Vec<u8>, DataFrame) {
    let df = super::hoeffding_tree_frame();
    let split = 180usize;
    let mut bank = crate::kept_bank(hoeffding_tree_leaves_specs()).unwrap();
    bank.fit_predict(&df.slice(0, split)).unwrap();
    (
        crate::kept_warmup(bank.save_bytes().unwrap()),
        df.slice(split as i64, df.height() - split),
    )
}

pub(crate) fn run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut bank = Bank::load_bytes(bytes, Some(&hoeffding_tree_leaves_specs()))?;
    let again = bank.save_bytes()?;
    let cols = bank.fit_predict(input).map_err(|e| e.to_string())?;
    let out = DataFrame::new(input.height(), cols).map_err(|e| e.to_string())?;
    Ok((again, vec![("fit_predict".into(), out)]))
}

/// Hard rule 5: `bank_hoeffding_tree_leaves` writes each form the leaf
/// keywords add, non-empty: the specs' leaf keywords, a standardized and an
/// unstandardized perceptron leaf, a ridge leaf, each leaf's sketch, and the
/// tree config's coverages.
#[test]
fn the_tree_leaf_fixture_freezes_its_forms() {
    if regenerating() {
        return;
    }
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "bank_hoeffding_tree_leaves")
        .expect("missing fixture bank_hoeffding_tree_leaves");
    let v = rmpv::decode::read_value(&mut unhex(f.state).as_slice()).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    let has = |what: &str, pred: &dyn Fn(&str, &rmpv::Value) -> bool| {
        assert!(all.iter().any(|(p, v)| pred(p, v)), "no {what}");
    };
    for key in [
        "leaf_prediction",
        "leaf_model",
        "leaf_learning_rate",
        "leaf_l2",
        "leaf_ridge",
        "leaf_standardize",
        "leaf_selector_decay",
        "leaf_relative_accuracy",
        "leaf_max_bins",
    ] {
        has(key, &|p, _| p.ends_with(&format!(".model.{key}")));
    }
    has("a spec's leaf_interval list", &|p, _| {
        p.ends_with(".model.leaf_interval.1")
    });
    has("a spec's leaf_interval level", &|p, v| {
        p.ends_with(".model.leaf_interval") && v.as_f64() == Some(0.8)
    });
    has("the config's coverages", &|p, _| {
        p.ends_with(".cfg.leaf_interval.1")
    });
    has("a standardized perceptron leaf", &|p, _| {
        p.contains(".leaf_models.") && p.contains(".Perceptron.x_s.")
    });
    // A leaf whose perceptron keeps weights and no running moments.
    let raw = all.iter().any(|(p, _)| {
        p.contains(".leaf_models.")
            && p.split_once(".Perceptron.weights.")
                .is_some_and(|(leaf, _)| {
                    !all.iter()
                        .any(|(q, _)| q.starts_with(&format!("{leaf}.Perceptron.x_s.")))
                })
    });
    assert!(raw, "no unstandardized perceptron leaf");
    has("a ridge leaf", &|p, _| {
        p.contains(".leaf_models.") && p.contains(".Ridge.c_xx.")
    });
    has("a leaf sketch's bucket", &|p, _| {
        p.contains(".leaf_quantiles.") && p.contains(".sketch.")
    });
}
