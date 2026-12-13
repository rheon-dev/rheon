//! The tree regressor's leaf forms, each written by a fixture: a part of
//! `state_fixtures.rs`, kept apart to hold that file under the repository's
//! size cap for a source file.

use super::*;

/// The tree regressor's leaf forms: `hoeffding_tree_regressor_linear`
/// writes the config's `leaf_prediction`, `leaf_model`, `leaf_quantiles`
/// and `leaf_interval`, and each tree's `leaf_models` and `leaf_quantiles`,
/// non-empty; the mean-leaf case writes none of them, the bytes it wrote
/// before they existed.
#[test]
fn the_tree_regressors_leaf_forms_are_written() {
    if regenerating() {
        return;
    }
    let model = |name: &str| -> rmpv::Value {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        at(&v, &["model", f.variant])
            .cloned()
            .unwrap_or_else(|| panic!("{name}: no model"))
    };
    let linear = model("hoeffding_tree_regressor_linear");
    for key in [
        "leaf_prediction",
        "leaf_model",
        "leaf_quantiles",
        "leaf_interval",
    ] {
        assert!(
            at(&linear, &["cfg", key]).is_some(),
            "no cfg.{key}: {linear}"
        );
    }
    let trees = at(&linear, &["trees"])
        .and_then(rmpv::Value::as_array)
        .expect("trees");
    for t in trees {
        for key in ["leaf_models", "leaf_quantiles"] {
            let n = at(t, &[key]).and_then(|a| a.as_array().map(Vec::len));
            assert!(n.is_some_and(|n| n > 1), "{key}: {n:?}");
        }
    }
    let perceptron = model("hoeffding_tree_regressor_perceptron");
    for key in ["leaf_prediction", "leaf_model"] {
        assert!(
            at(&perceptron, &["cfg", key]).is_some(),
            "no cfg.{key}: {perceptron}"
        );
    }
    for t in at(&perceptron, &["trees"])
        .and_then(rmpv::Value::as_array)
        .expect("trees")
    {
        let leaves = at(t, &["leaf_models"])
            .and_then(rmpv::Value::as_array)
            .expect("leaf_models");
        assert!(leaves.len() > 1, "{t}");
        for leaf in leaves {
            for key in ["weights", "x_mean", "x_s"] {
                let n = at(leaf, &["inner", "Perceptron", key])
                    .and_then(|a| a.as_array().map(Vec::len));
                assert!(n.is_some_and(|n| n > 0), "{key}: {leaf}");
            }
        }
    }
    let mean = model("hoeffding_tree_regressor");
    for key in [
        "leaf_prediction",
        "leaf_model",
        "leaf_quantiles",
        "leaf_interval",
        "leaf_interval_kind",
        "leaf_conformal_window_rows",
    ] {
        assert!(at(&mean, &["cfg", key]).is_none(), "cfg.{key}: {mean}");
    }
    for t in at(&mean, &["trees"])
        .and_then(rmpv::Value::as_array)
        .unwrap()
    {
        assert!(at(t, &["leaf_models"]).is_none());
        assert!(at(t, &["leaf_quantiles"]).is_none());
        assert!(at(t, &["leaf_conformal"]).is_none());
    }
    for key in ["leaf_interval_kind", "leaf_conformal_window_rows"] {
        assert!(at(&linear, &["cfg", key]).is_none(), "linear cfg.{key}");
        assert!(
            at(&perceptron, &["cfg", key]).is_none(),
            "perceptron cfg.{key}"
        );
    }
    let local_conf = model("hoeffding_tree_regressor_local_conformal");
    assert_eq!(
        at(&local_conf, &["cfg", "leaf_interval_kind"]).and_then(rmpv::Value::as_str),
        Some("conformal")
    );
    assert_eq!(
        at(&local_conf, &["cfg", "leaf_conformal_window_rows"]).and_then(rmpv::Value::as_u64),
        Some(64)
    );
    assert!(at(&local_conf, &["cfg", "leaf_quantiles"]).is_none());
    for t in at(&local_conf, &["trees"])
        .and_then(rmpv::Value::as_array)
        .expect("trees")
    {
        assert!(at(t, &["leaf_quantiles"]).is_none());
        assert_eq!(
            at(t, &["leaf_conformal", "window_rows"]).and_then(rmpv::Value::as_u64),
            Some(64)
        );
        let n_entries =
            at(t, &["leaf_conformal", "entries"]).and_then(|a| a.as_array().map(Vec::len));
        assert_eq!(n_entries, Some(64), "expected full ring of 64 scores: {t}");
    }
    // Fixed-radius mean-leaf fixture writes an explicit `cfg.radius` and
    // neither per-observer `adaptive` metadata nor leaf `pending_radii`.
    assert_eq!(
        at(&mean, &["cfg", "radius"]).and_then(rmpv::Value::as_f64),
        Some(0.25),
        "fixed-radius fixture must keep explicit cfg.radius=0.25"
    );
    for t in at(&mean, &["trees"])
        .and_then(rmpv::Value::as_array)
        .expect("trees")
    {
        for leaf in at(t, &["leaves"])
            .and_then(rmpv::Value::as_array)
            .expect("leaves")
        {
            assert!(
                at(leaf, &["pending_radii"]).is_none(),
                "fixed-radius leaf wrote pending_radii: {leaf}"
            );
            if let Some(obs) = at(leaf, &["obs"]).and_then(rmpv::Value::as_array) {
                for o in obs {
                    assert!(
                        at(o, &["adaptive"]).is_none(),
                        "fixed-radius observer wrote adaptive: {o}"
                    );
                }
            }
        }
    }
    // Adaptive-radius fixture writes `cfg.radius = Nil` and non-empty
    // per-observer adaptive radii on active leaves.
    let adaptive = model("hoeffding_tree_regressor_adaptive_radius");
    assert_eq!(
        at(&adaptive, &["cfg", "radius"]),
        Some(&rmpv::Value::Nil),
        "adaptive fixture must serialize cfg.radius as Nil: {adaptive}"
    );
    let mut saw_adaptive_obs = false;
    for t in at(&adaptive, &["trees"])
        .and_then(rmpv::Value::as_array)
        .expect("trees")
    {
        for leaf in at(t, &["leaves"])
            .and_then(rmpv::Value::as_array)
            .expect("leaves")
        {
            if let Some(obs) = at(leaf, &["obs"]).and_then(rmpv::Value::as_array) {
                for o in obs {
                    if let Some(r) = at(o, &["adaptive", "radius"]).and_then(rmpv::Value::as_f64) {
                        assert!(r.is_finite() && r >= 0.0, "bad adaptive radius: {o}");
                        if r > 0.0 {
                            saw_adaptive_obs = true;
                        }
                    }
                }
            }
        }
    }
    assert!(
        saw_adaptive_obs,
        "adaptive-radius fixture must freeze at least one observer with positive adaptive radius"
    );
}
