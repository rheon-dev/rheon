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

/// The path of each tree of an SGT fixture, with `tail` appended.
fn sgt_trees(v: &rmpv::Value, name: &str, tail: &str) -> Vec<Vec<String>> {
    let (kind, list, inner) = if name.starts_with("sgt_classifier") {
        ("SgtClassifier", "trees", None)
    } else {
        ("SgtRegressor", "targets", Some("tree"))
    };
    let n = items(v, &["model", kind, list]).len();
    (0..n)
        .map(|t| {
            let mut p = vec!["model".to_string(), kind.into(), list.into(), t.to_string()];
            p.extend(inner.map(String::from));
            p.push(tail.into());
            p
        })
        .collect()
}

fn strs(p: &[String]) -> Vec<&str> {
    p.iter().map(String::as_str).collect()
}

/// `sgt_classifier` and `sgt_regressor`: branches grown, a leaf with
/// observers and one without (capped or split), an observer still
/// provisional (the adaptive root's first grid) and one settled, the cfg's
/// fixed `radius` and its `None`, a `max_depth`, and the softmax
/// classifier's tree a class.
#[test]
fn the_sgt_forms_are_written() {
    if regenerating() {
        return;
    }
    let names = [
        "sgt_classifier",
        "sgt_classifier_softmax",
        "sgt_regressor",
        "sgt_regressor_capped",
    ];
    let (mut prov, mut settled) = (false, false);
    for name in names {
        let v = decoded(name);
        let branches = sgt_trees(&v, name, "branches");
        assert!(!branches.is_empty(), "{name}: no trees");
        assert!(
            branches.iter().any(|p| !items(&v, &strs(p)).is_empty()),
            "{name}: no tree grew a branch"
        );
        let (mut obs, mut no_obs) = (false, false);
        for p in sgt_trees(&v, name, "leaves") {
            let (h, l) = some_hold(&v, &strs(&p), "observers");
            obs |= h;
            no_obs |= l;
            for leaf in items(&v, &strs(&p)) {
                for o in items(leaf, &["observers"]) {
                    match at(o, &["provisional"]).and_then(rmpv::Value::as_bool) {
                        Some(true) => prov = true,
                        _ => settled = true,
                    }
                }
            }
        }
        if name.ends_with("softmax") || name.ends_with("capped") {
            assert!(
                obs && no_obs,
                "{name}: a leaf with observers and one without"
            );
        }
    }
    assert!(prov && settled, "an observer provisional and one settled");
    let softmax = decoded("sgt_classifier_softmax");
    assert_eq!(
        items(&softmax, &["model", "SgtClassifier", "trees"]).len(),
        3
    );
    let binary = decoded("sgt_classifier");
    assert_eq!(
        items(&binary, &["model", "SgtClassifier", "trees"]).len(),
        1
    );
    let cfg = |v: &rmpv::Value, kind: &str, key: &str| {
        at(v, &["model", kind, "cfg", key]).and_then(rmpv::Value::as_f64)
    };
    assert_eq!(cfg(&softmax, "SgtClassifier", "radius"), Some(0.25));
    assert_eq!(cfg(&binary, "SgtClassifier", "radius"), None);
    let capped = decoded("sgt_regressor_capped");
    assert_eq!(cfg(&capped, "SgtRegressor", "radius"), Some(0.5));
    assert_eq!(
        cfg(&decoded("sgt_regressor"), "SgtRegressor", "radius"),
        None
    );
    let depth = at(&softmax, &["model", "SgtClassifier", "cfg", "max_depth"]);
    assert_eq!(depth.and_then(rmpv::Value::as_u64), Some(4));
}
