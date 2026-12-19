//! The forms of the trees and ensembles wired at schema 76 (PLAN 615, 616,
//! 618, 619, 620): each optional part of a layout, frozen non-empty by
//! some fixture of its variant. Kept apart from `state_fixtures.rs` to hold
//! that file under the repository's source-size cap.

use super::*;

fn decoded(name: &str) -> rmpv::Value {
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("no fixture {name}"));
    rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
}

/// The elements of the array at `path`, empty where it is none.
fn items<'a>(v: &'a rmpv::Value, path: &[&str]) -> Vec<&'a rmpv::Value> {
    at(v, path)
        .and_then(rmpv::Value::as_array)
        .map(|a| a.iter().collect())
        .unwrap_or_default()
}

/// Whether some element of the array at `path` holds `key` with a value
/// held non-empty, and some other lacks it, where `absent_too` asks it.
fn some_hold(v: &rmpv::Value, path: &[&str], key: &str) -> (bool, bool) {
    let all = items(v, path);
    let has = all
        .iter()
        .any(|e| at(e, &[key]).is_some_and(|x| held(x) > 0 || x.as_bool() == Some(true)));
    let lacks = all.iter().any(|e| at(e, &[key]).is_none());
    (has, lacks)
}

/// `hat_classifier`: a branch's live alternate (`alternate`, written only
/// when set), a leaf with observers and squared weights and one without
/// (a capped leaf), across the variant's fixtures.
#[test]
fn the_hat_forms_are_written() {
    if regenerating() {
        return;
    }
    let c = decoded("hat_classifier_capped");
    let (alt, no_alt) = some_hold(&c, &["model", "HatClassifier", "branches"], "alternate");
    assert!(
        alt && no_alt,
        "hat_classifier_capped: a live alternate and a branch without"
    );
    let (obs, no_obs) = some_hold(&c, &["model", "HatClassifier", "leaves"], "obs");
    assert!(
        obs && no_obs,
        "hat_classifier_capped: a leaf with observers and one without"
    );
    let (w2, _) = some_hold(&c, &["model", "HatClassifier", "leaves"], "w2");
    assert!(
        w2,
        "hat_classifier_capped: an active leaf's squared weights"
    );
    let (capped, _) = some_hold(&c, &["model", "HatClassifier", "leaves"], "capped");
    assert!(capped, "hat_classifier_capped: a capped leaf");
    for (name, key, both) in [("hat_regressor_mean", "alternate", true)] {
        let r = decoded(name);
        for t in 0..2 {
            let path = ["model", "HatRegressor", "trees", &t.to_string(), "branches"];
            let (has, lacks) = some_hold(&r, &path, key);
            assert!(has && (lacks || !both), "{name} tree {t}: {key}");
        }
    }
    // A leaf's linear model (the adaptive and model leaves), and none (the
    // mean leaf); observers held and given up; radii pending on a new leaf.
    let leaves = |name: &str, t: usize| {
        let r = decoded(name);
        let (lin, _) = some_hold(
            &r,
            &["model", "HatRegressor", "trees", &t.to_string(), "leaves"],
            "linear",
        );
        let (obs, no_obs) = some_hold(
            &r,
            &["model", "HatRegressor", "trees", &t.to_string(), "leaves"],
            "obs",
        );
        let (pend, _) = some_hold(
            &r,
            &["model", "HatRegressor", "trees", &t.to_string(), "leaves"],
            "pending_radii",
        );
        (lin, obs, no_obs, pend)
    };
    assert!(leaves("hat_regressor", 0).0 && leaves("hat_regressor_ridge", 1).0);
    assert!(!leaves("hat_regressor_mean", 0).0);
    let (_, obs, no_obs, _) = leaves("hat_regressor_ridge", 0);
    assert!(
        obs && no_obs,
        "hat_regressor_ridge: a leaf with observers and one without"
    );
    assert!(
        leaves("hat_regressor_mean", 0).3,
        "hat_regressor_mean: radii pending"
    );
    let ridge = decoded("hat_regressor_ridge");
    assert_eq!(
        at(&ridge, &["model", "HatRegressor", "cfg", "radius"]).and_then(rmpv::Value::as_f64),
        Some(0.25)
    );
}
