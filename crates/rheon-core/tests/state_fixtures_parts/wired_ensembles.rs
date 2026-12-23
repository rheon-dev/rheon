//! The forms of the online bagging and boosting wrappers at schema 76
//! (PLAN 618), each frozen non-empty by some fixture of its variant: each
//! bagging method, boosting's order permuted with its vote sums held, a
//! base that reads a pair (the pool's lean holds evidence), a base that
//! emits one probability, a regressor of two targets, a decaying base
//! saved with its members' steps carried to their next update, a state
//! after a replacement, and the calibration on and off. A member's own bytes are its kind's,
//! frozen by that kind's fixtures. Kept apart from `state_fixtures.rs` to
//! hold that file under the repository's source-size cap.

use super::*;

fn decoded(name: &str) -> rmpv::Value {
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("no fixture {name}"));
    rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
}

/// The wrapper's own map in fixture `name`, of variant `variant`.
fn wrapper(name: &str, variant: &str) -> rmpv::Value {
    at(&decoded(name), &["model", variant])
        .unwrap_or_else(|| panic!("{name}: no {variant}"))
        .clone()
}

fn num(v: &rmpv::Value, key: &str) -> f64 {
    at(v, &[key])
        .and_then(rmpv::Value::as_f64)
        .unwrap_or(f64::NAN)
}

fn count(v: &rmpv::Value, key: &str) -> u64 {
    at(v, &[key]).and_then(rmpv::Value::as_u64).unwrap_or(0)
}

fn len(v: &rmpv::Value, key: &str) -> usize {
    at(v, &[key])
        .and_then(rmpv::Value::as_array)
        .map_or(0, Vec::len)
}

/// The weight of the rows the calibration learned: 0 where it is off, its
/// prior uniform as the wrapper began.
fn calibrated(w: &rmpv::Value) -> f64 {
    at(w, &["pool_calibrator", "n"])
        .and_then(rmpv::Value::as_f64)
        .unwrap_or(f64::NAN)
}

/// Each member's draw stream, as its settings name it.
fn streams(w: &rmpv::Value, base: &str) -> Vec<u64> {
    at(w, &["members"])
        .and_then(rmpv::Value::as_array)
        .into_iter()
        .flatten()
        .map(|m| {
            at(m, &[base, "cfg", "stream"])
                .and_then(rmpv::Value::as_u64)
                .unwrap_or(0)
        })
        .collect()
}

#[test]
fn the_ensemble_forms_are_written() {
    if regenerating() {
        return;
    }
    // Oza: no detectors; a base that reads a pair, so the pool's lean
    // holds evidence; the calibration on and fitted.
    let oza = wrapper("online_bagging_oza", "OnlineBaggingClassifier");
    assert_eq!(len(&oza, "detectors"), 0, "oza: no detectors");
    assert!(
        held(at(&oza, &["pool_lean"]).unwrap()) > 0,
        "oza: the lean's evidence"
    );
    assert!(calibrated(&oza) > 0.0, "oza: a fitted calibration");
    // ADWIN: a detector a member, and members replaced.
    let adwin = wrapper("online_bagging_adwin_replaced", "OnlineBaggingClassifier");
    assert_eq!(
        len(&adwin, "detectors"),
        len(&adwin, "members"),
        "adwin: its detectors"
    );
    assert!(count(&adwin, "n_drifts") > 0, "adwin: a member replaced");
    // Leveraging under a rule other than the default, the calibration off,
    // over a decaying base.
    let lev = wrapper("online_bagging_leveraging_me", "OnlineBaggingClassifier");
    let method = at(&lev, &["cfg", "method"])
        .map(ToString::to_string)
        .unwrap_or_default();
    assert!(
        method.contains("\"me\""),
        "leveraging: the me rule, not {method}"
    );
    assert_eq!(calibrated(&lev), 0.0, "leveraging: no calibration learned");
    // A base of one probability: two classes over logistic `sgd`.
    let one = wrapper("online_bagging_one_probability", "OnlineBaggingClassifier");
    assert!(
        at(&one, &["template", "Sgd"]).is_some(),
        "one probability: an sgd base"
    );
    assert!(num(&one, "w_sum") > 0.0, "one probability: weight learned");
    // Two targets over a decaying base, saved after a row of weight 0: each
    // target's weight, and the step each member carries to its next update.
    let reg = wrapper("online_bagging_regressor", "OnlineBaggingRegressor");
    assert_eq!(len(&reg, "target_weights"), 2, "regressor: two targets");
    assert!(num(&reg, "w_sum") > 0.0, "regressor: weight learned");
    assert!(
        held(at(&reg, &["pending_d_clock"]).unwrap()) > 0,
        "regressor: the members' carried steps"
    );
    // BOLE: the order permuted, the vote sums held, members replaced.
    let bole = wrapper("online_boosting_bole", "OnlineBoostingClassifier");
    let order: Vec<u64> = at(&bole, &["order_position"])
        .and_then(rmpv::Value::as_array)
        .map(|a| a.iter().filter_map(rmpv::Value::as_u64).collect())
        .unwrap_or_default();
    assert!(
        order.windows(2).any(|w| w[0] > w[1]),
        "bole: the members' order permuted, not {order:?}"
    );
    assert!(
        held(at(&bole, &["correct_weight"]).unwrap()) > 0,
        "bole: correct weights"
    );
    assert!(
        held(at(&bole, &["wrong_weight"]).unwrap()) > 0,
        "bole: wrong weights"
    );
    assert!(count(&bole, "n_drifts") > 0, "bole: a member replaced");
    // Oza's boosting over `hat_classifier` with its bootstrap off, the
    // calibration off.
    let hat = wrapper("online_boosting_oza_hat", "OnlineBoostingClassifier");
    assert!(
        at(&hat, &["template", "HatClassifier"]).is_some(),
        "oza_hat: a hat base"
    );
    assert_eq!(calibrated(&hat), 0.0, "oza_hat: no calibration learned");
    // A base that draws: a stream a member, a replaced member's past the
    // first; and none written for a base that does not draw.
    let draws = wrapper("online_bagging_hat_draws", "OnlineBaggingClassifier");
    let ids = streams(&draws, "HatClassifier");
    assert!(
        count(&draws, "n_drifts") > 0 && ids.iter().any(|&s| s > ids.len() as u64),
        "hat_draws: a replaced member's stream, not {ids:?}"
    );
    let reg = wrapper(
        "online_bagging_regressor_hat_draws",
        "OnlineBaggingRegressor",
    );
    assert_eq!(
        streams(&reg, "HatRegressor"),
        [1, 2, 3],
        "regressor_hat_draws"
    );
    assert_eq!(streams(&hat, "HatClassifier"), [0; 4], "oza_hat: no stream");
}

/// The wrappers over the bases of PLAN 826: the members of each kind, with
/// what their rows grow held -- a refit's buffer part full (`glm`) and given
/// back (`huber`, `quantile`, `expectile`), a residual sketch, a pooled
/// step's points, a split tree and a grown rule set.
#[test]
fn the_new_bases_forms_are_written() {
    if regenerating() {
        return;
    }
    let members = |name: &str, variant: &str, base: &str| -> Vec<rmpv::Value> {
        let w = wrapper(name, variant);
        let m = at(&w, &["members"])
            .and_then(rmpv::Value::as_array)
            .unwrap();
        assert_eq!(m.len(), 2, "{name}: two members");
        m.iter()
            .map(|m| {
                at(m, &[base])
                    .unwrap_or_else(|| panic!("{name}: a {base} base"))
                    .clone()
            })
            .collect()
    };
    let (bag, clf) = ("OnlineBaggingRegressor", "OnlineBaggingClassifier");
    // Every target's refit of a member, by whether it ran and the rows held.
    let refits = |m: &rmpv::Value| -> Vec<(bool, usize)> {
        at(m, &["refit"])
            .and_then(rmpv::Value::as_array)
            .into_iter()
            .flatten()
            .map(|r| {
                let done = at(r, &["done"]).and_then(rmpv::Value::as_bool).unwrap();
                (done, len(r, "rows"))
            })
            .collect()
    };
    let filling = |m: &rmpv::Value| {
        let r = refits(m);
        !r.is_empty() && r.iter().all(|&(done, rows)| !done && rows > 0)
    };
    let ran = |m: &rmpv::Value| {
        let r = refits(m);
        !r.is_empty() && r.iter().all(|&(done, rows)| done && rows == 0)
    };
    for m in members("online_bagging_glm", bag, "Glm") {
        assert!(filling(&m), "glm: {:?}", refits(&m));
    }
    for (name, variant, base) in [
        ("online_bagging_glm_binomial", clf, "Glm"),
        ("online_bagging_huber", bag, "Robust"),
        ("online_bagging_quantile", bag, "Robust"),
        ("online_bagging_expectile", bag, "Expectile"),
    ] {
        for m in members(name, variant, base) {
            assert!(ran(&m), "{name}: {:?}", refits(&m));
        }
    }
    for (name, sketch) in [
        ("online_bagging_huber", "mad"),
        ("online_bagging_quantile", "iqr"),
    ] {
        for m in members(name, bag, "Robust") {
            assert_eq!(len(&m, sketch), 2, "{name}: a sketch a target");
            assert!(held(at(&m, &[sketch]).unwrap()) > 10, "{name}: its buckets");
        }
    }
    for m in members("online_bagging_lasso", bag, "Lasso") {
        assert!(held(at(&m, &["coef"]).unwrap_or(&m)) > 0, "lasso: a fit");
    }
    for m in members("online_bagging_isotonic", bag, "Isotonic") {
        assert!(
            held(at(&m, &["targets"]).unwrap()) > 20,
            "isotonic: its points"
        );
    }
    for (name, variant, base) in [
        (
            "online_boosting_sgt",
            "OnlineBoostingClassifier",
            "SgtClassifier",
        ),
        ("online_bagging_sgt", bag, "SgtRegressor"),
    ] {
        for m in members(name, variant, base) {
            let trees = at(&m, &["trees"])
                .or_else(|| at(&m, &["targets"]))
                .and_then(rmpv::Value::as_array);
            assert!(
                trees
                    .unwrap()
                    .iter()
                    .any(|t| t.to_string().contains("\"branch_feature\": [0")
                        || t.to_string().contains("\"branch_feature\": [1")),
                "{name}: a split"
            );
        }
    }
    for m in members("online_bagging_amrules", bag, "AmRules") {
        let targets = at(&m, &["targets"]).and_then(rmpv::Value::as_array);
        for t in targets.unwrap() {
            assert!(held(at(t, &["rules"]).unwrap()) > 10, "amrules: a rule");
        }
    }
}
