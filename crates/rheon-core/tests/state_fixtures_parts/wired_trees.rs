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

/// The entries of the column at `path`.
fn col<'a>(v: &'a rmpv::Value, path: &[&str]) -> Vec<&'a rmpv::Value> {
    items(v, path)
}

/// Whether some entry of the column at `path` is `true`, and some `false`.
fn bools(v: &rmpv::Value, path: &[&str]) -> (bool, bool) {
    let c = col(v, path);
    (
        c.iter().any(|x| x.as_bool() == Some(true)),
        c.iter().any(|x| x.as_bool() == Some(false)),
    )
}

/// Whether some entry of the column at `path` is held (a non-zero number
/// or a non-empty list), and some is null, zero or empty.
fn some_set(v: &rmpv::Value, path: &[&str]) -> (bool, bool) {
    let c = col(v, path);
    (
        c.iter().any(|x| held(x) > 0),
        c.iter().any(|x| held(x) == 0),
    )
}

/// `sgt_classifier` and `sgt_regressor`, written as columns: branches
/// grown, a leaf with observers and one without (capped or split), an
/// observer still provisional (the adaptive root's first grid) and one
/// settled, the cfg's fixed `radius` and its `None`, a `max_depth`, and the
/// softmax classifier's tree a class.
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
        let trees = sgt_trees(&v, name, "branch_feature");
        assert!(!trees.is_empty(), "{name}: no trees");
        assert!(
            trees.iter().any(|p| !col(&v, &strs(p)).is_empty()),
            "{name}: no tree grew a branch"
        );
        let (mut obs, mut no_obs) = (false, false);
        for p in sgt_trees(&v, name, "observers") {
            let (h, l) = some_set(&v, &strs(&p));
            obs |= h;
            no_obs |= l;
        }
        for p in sgt_trees(&v, name, "obs_provisional") {
            let (t, f) = bools(&v, &strs(&p));
            prov |= t;
            settled |= f;
        }
        if name.ends_with("softmax") || name.ends_with("capped") {
            assert!(
                obs && no_obs,
                "{name}: a leaf with observers and one without"
            );
        }
    }
    // Weights that are no counts, in the rows of either side of the last
    // attempt; bins with their rows' Hessians (softmax) and without.
    for name in names {
        let v = decoded(name);
        let floats = |tail: &[&str]| -> Vec<f64> {
            sgt_trees(&v, name, tail[0])
                .iter()
                .flat_map(|p| {
                    let path: Vec<&str> = strs(p)
                        .into_iter()
                        .chain(tail[1..].iter().copied())
                        .collect();
                    col(&v, &path)
                        .iter()
                        .filter_map(|x| x.as_f64())
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        for part in ["stats", "since", "slot_gh"] {
            let (n, w2) = (floats(&[part, "n"]), floats(&[part, "w2"]));
            assert!(
                n.iter().zip(&w2).any(|(n, w2)| *n > 0.0 && n != w2),
                "{name}: {part} of weights other than 1"
            );
            assert_eq!(n.len(), floats(&[part, "g_var2"]).len(), "{name}: {part}");
            let hessians = part != "slot_gh" || name.ends_with("softmax");
            let want = if hessians { n.len() } else { 0 };
            for f in ["h_mean", "h_mean2", "h_var2", "gh_cov2"] {
                assert_eq!(floats(&[part, f]).len(), want, "{name}: {part}.{f}");
            }
            // What a step up and a step down ask, where a row asks for more
            // than its Hessian: under softmax alone.
            let h = floats(&[part, "h_mean"]);
            for f in ["up", "down"] {
                let asks = floats(&[part, f]);
                let more = asks.iter().zip(&h).any(|(a, h)| a > h);
                assert_eq!(more, name.ends_with("softmax"), "{name}: {part}.{f}");
                assert_eq!(
                    asks.len(),
                    if more { n.len() } else { 0 },
                    "{name}: {part}.{f}"
                );
            }
        }
        for p in sgt_trees(&v, name, "hessians") {
            let got = at(&v, &strs(&p)).and_then(rmpv::Value::as_bool);
            assert_eq!(got, Some(name.ends_with("softmax")), "{name}");
        }
    }
    let first = decoded("sgt_regressor_first_grid");
    for p in sgt_trees(&first, "sgt_regressor_first_grid", "obs_provisional") {
        let (t, f) = bools(&first, &strs(&p));
        assert!(t && !f, "the first grid is provisional");
        prov = true;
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
    // A given start, and the rows' mean until the root splits.
    assert_eq!(cfg(&capped, "SgtRegressor", "init_pred"), Some(0.5));
    assert_eq!(
        cfg(&decoded("sgt_regressor"), "SgtRegressor", "init_pred"),
        None
    );
    let depth = at(&softmax, &["model", "SgtClassifier", "cfg", "max_depth"]);
    assert_eq!(depth.and_then(rmpv::Value::as_u64), Some(4));
}

/// Every target's rules of an `amrules` fixture, and its default rule,
/// each a set of columns.
fn amrules_rules(v: &rmpv::Value) -> Vec<&rmpv::Value> {
    let mut out = Vec::new();
    for t in items(v, &["model", "AmRules", "targets"]) {
        out.extend(at(t, &["rules"]));
        out.extend(at(t, &["default_rule"]));
    }
    out
}

/// `amrules`, written as columns: rules grown with literals, each rule's
/// optional linear model (a perceptron and a ridge one), drift detector
/// and bins written where set and null where not (the mean consequent,
/// `adwin_delta=0`, a capped rule), bins of an adaptive width provisional
/// and settled and of a fixed one; the cfg's off forms (`adwin_delta` and
/// `anomaly_threshold` absent), a fixed radius and a rule cap.
#[test]
fn the_amrules_forms_are_written() {
    if regenerating() {
        return;
    }
    let names = ["amrules", "amrules_mean_unordered", "amrules_ridge_capped"];
    let (mut prov, mut settled) = (false, false);
    let (mut active, mut inactive, mut fixed) = (false, false, false);
    let mut families = std::collections::BTreeSet::new();
    for name in names {
        let v = decoded(name);
        let rules = amrules_rules(&v);
        assert!(
            rules
                .iter()
                .any(|r| held(at(r, &["literals_len"]).unwrap()) > 0),
            "{name}: no rule grew a literal"
        );
        let set = |key: &[&str]| {
            rules
                .iter()
                .any(|r| col(r, key).iter().any(|x| !x.is_nil()))
        };
        let linear = set(&["linear", "kind"]);
        let detector = set(&["drift_detector"]);
        assert_eq!(linear, name != "amrules_mean_unordered", "{name}: linear");
        assert_eq!(
            detector,
            name != "amrules_mean_unordered",
            "{name}: detector"
        );
        for r in &rules {
            families.extend(
                col(r, &["linear", "kind"])
                    .iter()
                    .filter_map(|x| x.as_u64()),
            );
            let (t, f) = bools(r, &["active_splitter"]);
            active |= t;
            inactive |= f;
            let (p, s) = bools(r, &["splitters", "provisional"]);
            prov |= p;
            settled |= s;
            fixed |= col(r, &["splitters", "radius"]).iter().any(|x| x.is_nil());
        }
    }
    assert_eq!(families.len(), 2, "a perceptron rule and a ridge one");
    assert!(active && inactive, "a rule with bins and one without");
    assert!(
        prov && settled && fixed,
        "bins of an adaptive width provisional and settled, and of a fixed one"
    );
    let cfg = |name: &str, key: &str| {
        let v = decoded(name);
        at(&v, &["model", "AmRules", "cfg", key]).cloned()
    };
    let num = |name: &str, key: &str| cfg(name, key).and_then(|x| x.as_f64());
    assert!(num("amrules", "adwin_delta").is_some());
    assert!(num("amrules", "anomaly_threshold").is_some());
    assert_eq!(num("amrules", "radius"), None);
    let off = "amrules_mean_unordered";
    assert!(matches!(
        cfg(off, "adwin_delta"),
        None | Some(rmpv::Value::Nil)
    ));
    assert!(matches!(
        cfg(off, "anomaly_threshold"),
        None | Some(rmpv::Value::Nil)
    ));
    assert_eq!(num(off, "radius"), Some(0.25));
    assert_eq!(cfg(off, "max_rules").and_then(|x| x.as_u64()), Some(3));
    assert_eq!(
        cfg(off, "ordered_rule_set").and_then(|x| x.as_bool()),
        Some(false)
    );
    let capped = decoded("amrules_ridge_capped");
    assert!(
        at(&capped, &["model", "AmRules", "cfg", "max_state_bytes"])
            .is_some_and(|x| x.as_u64().is_some())
    );
}

/// Every member of an ARF fixture: the classifier's, or each target's.
fn arf_members(v: &rmpv::Value) -> Vec<&rmpv::Value> {
    let clf = items(v, &["model", "ArfClassifier", "members"]);
    if !clf.is_empty() {
        return clf;
    }
    items(v, &["model", "ArfRegressor", "targets"])
        .into_iter()
        .flat_map(|t| items(t, &["members"]))
        .collect()
}

/// Whether some member holds `key` and some member lacks it, across `names`.
fn arf_member_forms(names: &[&str], key: &str) -> (bool, bool) {
    let (mut has, mut lacks) = (false, false);
    for name in names {
        for m in arf_members(&decoded(name)) {
            match at(m, &[key]) {
                Some(x) if held(x) > 0 => has = true,
                Some(_) => {}
                None => lacks = true,
            }
        }
    }
    (has, lacks)
}

/// Across `names`, whether some entry of a member tree's leaf column
/// `path` is held, and some is null, zero or empty.
fn arf_leaf_forms(names: &[&str], path: &[&str]) -> (bool, bool) {
    let (mut has, mut lacks) = (false, false);
    for name in names {
        for m in arf_members(&decoded(name)) {
            let p: Vec<&str> = ["tree", "leaves"].iter().chain(path).copied().collect();
            let (h, l) = some_set(m, &p);
            has |= h;
            lacks |= l;
        }
    }
    (has, lacks)
}

/// `arf_classifier`, `arf_regressor`, their trees written as columns: a
/// member's background tree and its warning and drift detectors, each
/// written only when set, and a leaf's observers, squared weights, linear
/// model (a perceptron and a ridge one) and pending radii, each held and
/// not, with capped leaves; the settings' forms.
#[test]
fn the_arf_forms_are_written() {
    if regenerating() {
        return;
    }
    let clf = [
        "arf_classifier",
        "arf_classifier_capped",
        "arf_classifier_no_detectors",
    ];
    let reg = [
        "arf_regressor",
        "arf_regressor_mean",
        "arf_regressor_ridge_capped",
    ];
    for names in [&clf[..], &reg[..]] {
        for key in ["background", "warning_detector", "drift_detector"] {
            let (has, lacks) = arf_member_forms(names, key);
            assert!(
                has && lacks,
                "{names:?}: a member with {key} and one without"
            );
        }
        let (obs, no_obs) = arf_leaf_forms(names, &["obs", "per"]);
        assert!(
            obs && no_obs,
            "{names:?}: a leaf with observers and one without"
        );
        let capped = names.iter().any(|name| {
            arf_members(&decoded(name))
                .iter()
                .any(|m| bools(m, &["tree", "leaves", "capped"]).0)
        });
        assert!(capped, "{names:?}: a capped leaf");
        let (w2, no_w2) = arf_leaf_forms(names, &["last_split_attempt_w2"]);
        assert!(w2 && no_w2, "{names:?}: last_split_attempt_w2 set and zero");
    }
    let (w2, _) = arf_leaf_forms(&clf, &["w2_len"]);
    assert!(w2, "a classifier leaf's squared weights");
    let (lin, no_lin) = arf_leaf_forms(&reg, &["linear", "kind"]);
    assert!(
        lin && no_lin,
        "a regressor leaf with a linear model and one without"
    );
    let mut families = std::collections::BTreeSet::new();
    for name in reg {
        for m in arf_members(&decoded(name)) {
            families.extend(
                col(m, &["tree", "leaves", "linear", "kind"])
                    .iter()
                    .filter_map(|x| x.as_u64()),
            );
        }
    }
    assert_eq!(families.len(), 2, "a perceptron leaf and a ridge one");
    let (pend, _) = arf_leaf_forms(&reg, &["pending_radii_len"]);
    assert!(pend, "a regressor leaf's pending radii");
    let cfg = |name: &str, variant: &str, key: &str| {
        at(&decoded(name), &["model", variant, "cfg", key]).cloned()
    };
    let words =
        |name: &str, variant: &str, key: &str| cfg(name, variant, key).map(|v| v.to_string());
    // Each form of the subspace size: the word forms, a count, a share.
    let forms: Vec<String> = clf
        .iter()
        .filter_map(|n| words(n, "ArfClassifier", "max_features"))
        .chain(
            reg.iter()
                .filter_map(|n| words(n, "ArfRegressor", "max_features")),
        )
        .collect();
    for want in ["count", "fraction", "\"log2\"", "\"sqrt\"", "\"all\""] {
        assert!(
            forms.iter().any(|f| f.contains(want)),
            "max_features {want}: {forms:?}"
        );
    }
    assert_eq!(
        words("arf_regressor_mean", "ArfRegressor", "aggregation").as_deref(),
        Some("\"mean\"")
    );
    assert_eq!(
        cfg("arf_regressor_mean", "ArfRegressor", "radius").and_then(|v| v.as_f64()),
        Some(0.25)
    );
    for (name, variant) in [
        ("arf_classifier_capped", "ArfClassifier"),
        ("arf_regressor_ridge_capped", "ArfRegressor"),
    ] {
        assert!(
            cfg(name, variant, "max_state_bytes").is_some_and(|v| v.as_u64().is_some()),
            "{name}: a capped max_state_bytes"
        );
    }
}

/// The switch of the trees' and the rules' drift counts (`emit_n_replaced`,
/// `amrules`' `emit_n_dropped`), on in one fixture of each variant and off
/// in another.
#[test]
fn the_drift_count_switches_are_written() {
    if regenerating() {
        return;
    }
    for (variant, key, on, off) in [
        (
            "ArfClassifier",
            "emit_n_replaced",
            "arf_classifier_capped",
            "arf_classifier",
        ),
        (
            "ArfRegressor",
            "emit_n_replaced",
            "arf_regressor_mean",
            "arf_regressor",
        ),
        (
            "HatClassifier",
            "emit_n_replaced",
            "hat_classifier_capped",
            "hat_classifier",
        ),
        (
            "HatRegressor",
            "emit_n_replaced",
            "hat_regressor_mean",
            "hat_regressor",
        ),
        (
            "AmRules",
            "emit_n_dropped",
            "amrules_mean_unordered",
            "amrules",
        ),
    ] {
        let switch = |name: &str| {
            at(&decoded(name), &["model", variant, "cfg", key]).and_then(rmpv::Value::as_bool)
        };
        assert_eq!(switch(on), Some(true), "{on}: {key} on");
        assert_eq!(switch(off), Some(false), "{off}: {key} off");
    }
}
