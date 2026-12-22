//! The forms PLAN 788's rows' mean weight writes, out of `state_fixtures.rs`
//! to keep it under the repository's size limit.

use super::*;

/// The rows' mean weight (PLAN 788): a case whose rows weigh other than 0
/// and 1 keeps each target's `u`, one finite size above 0 a target, which a
/// stream of weights 0 and 1 writes none of (`model_contract`'s
/// `weights_of_zero_and_one_keep_no_unit`). `glm` and sum-scale `ewridge`
/// keep it beside their ridge.
#[test]
fn the_weights_own_size_is_written() {
    if regenerating() {
        return;
    }
    for name in [
        "pa",
        "pa_average",
        "pa_kish",
        "pa_warming",
        "ftrl",
        "ftrl_kish",
        "ftrl_standardized",
        "ftrl_standardized_warming",
        "sgd",
        "sgd_kish",
        "sgd_warming",
        "sgd_variants",
        "sgd_huber_refit",
        "glm_kish",
        "glm_refit",
        "ewridge_sum",
    ] {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let u = at(&v, &["model", f.variant, "own_size"])
            .and_then(rmpv::Value::as_array)
            .unwrap_or_else(|| panic!("{name}: no own_size"));
        assert!(
            !u.is_empty()
                && u.iter().all(|u| u
                    .as_f64()
                    .is_some_and(|u| u.is_finite() && u > 0.0 && u != 1.0)),
            "{name}: {u:?}"
        );
    }
}

/// The priors held in a factor (PLAN 788): `rls`'s `prior_unit`, the mean
/// weight and the one the factor's prior was sized at, written apart where
/// the prior lags the mean; `krls`'s dictionary's `unit` and `sized`
/// without decay, its `unit` alone under decay (where the ridge is added
/// at the solve), and its window's `sized`. Each finite, above 0 and off 1.
#[test]
fn the_priors_sized_in_a_factor_are_written() {
    if regenerating() {
        return;
    }
    let read = |name: &str, path: &[&str]| -> f64 {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let x = at(&v, path)
            .and_then(rmpv::Value::as_f64)
            .unwrap_or_else(|| panic!("{name}: no {path:?}"));
        assert!(x.is_finite() && x > 0.0 && x != 1.0, "{name}: {path:?} {x}");
        x
    };
    let mean = read("rls", &["model", "Rls", "prior_unit", "mean"]);
    let sized = read("rls", &["model", "Rls", "prior_unit", "sized"]);
    assert_ne!(mean, sized, "rls: a prior that lags its mean");
    read("rls_tiny_weights", &["model", "Rls", "prior_unit", "sized"]);
    for name in ["krls", "krls_auto_frozen"] {
        read(name, &["model", "Krls", "mode", "Ald", "unit"]);
        read(name, &["model", "Krls", "mode", "Ald", "sized"]);
    }
    read("krls_decayed", &["model", "Krls", "mode", "Ald", "unit"]);
    for name in ["krls_rows", "krls_clock"] {
        read(name, &["model", "Krls", "mode", "Window", "sized"]);
    }
}

/// The mean weight behind `prior_weight` and a `scale_free` `bandit`'s
/// `ridge` (PLAN 802): each target's in the model and on a window's
/// snapshots, the prior a kept system was solved at, off
/// `prior_weight`, and the bandit's pooled mean.
#[test]
fn the_priors_mean_weights_are_written() {
    if regenerating() {
        return;
    }
    let decoded = |name: &str| {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
    };
    let sized = |u: &rmpv::Value| {
        u.as_f64()
            .is_some_and(|u| u.is_finite() && u > 0.0 && u != 1.0)
    };
    for (name, tau) in [("ewridge_parent_prior", 5.0), ("ewridge_prior_window", 3.0)] {
        let v = decoded(name);
        let means = at(&v, &["model", "EwRidge", "own_size"])
            .and_then(rmpv::Value::as_array)
            .unwrap_or_else(|| panic!("{name}: no own_size"));
        assert!(means.len() == 2 && means.iter().all(sized), "{name}");
        let systems = at(&v, &["model", "EwRidge", "ready", "systems"])
            .and_then(rmpv::Value::as_array)
            .unwrap();
        let solved: Vec<f64> = systems
            .iter()
            .filter_map(|s| at(s, &["prior_tau"]).and_then(rmpv::Value::as_f64))
            .collect();
        assert!(!solved.is_empty(), "{name}: no prior_tau");
        assert!(solved.iter().all(|t| *t > 0.0 && *t != tau), "{name}");
        if name == "ewridge_prior_window" {
            let ring = at(&v, &["model", "EwRidge", "win", "snaps", "ring"])
                .and_then(rmpv::Value::as_array)
                .unwrap();
            let held = format!("{ring:?}").matches("own_size").count();
            assert!(held > 3, "{name}: {held} snapshots with a mean weight");
        }
    }
    let v = decoded("bandit_scale_free");
    let m = at(&v, &["model", "Bandit", "equi", "own_size"]);
    assert!(m.is_some_and(sized), "bandit_scale_free: {m:?}");
}
