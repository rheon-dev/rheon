//! Settings no stream can use: a new bank refuses each, naming what is wrong,
//! and a loaded one is spared, since an earlier release took it.

use super::*;

fn refused(json: &str, words: &str) {
    let spec: Spec = serde_json::from_str(json).unwrap();
    let why = Bank::new(vec![spec.clone()]).err().expect(words);
    assert!(why.contains(words), "{words}: {why}");
    let spared = Bank::built(vec![spec]);
    assert!(spared.is_ok(), "{words}: {:?}", spared.err());
}

#[test]
fn a_ukf_beta_below_zero_is_refused() {
    refused(
        r#"{"name": "s", "model": {"type": "kalman", "family": "binomial", "filter": "ukf",
                "ukf_rule": "merwe", "ukf_beta": -1.0, "q": [0.1, 0.1]},
            "targets": ["y"], "features": ["x"], "half_life": 20.0}"#,
        "ukf_beta is -1",
    );
    let zero: Spec = serde_json::from_str(
        r#"{"name": "s", "model": {"type": "kalman", "family": "binomial", "filter": "ukf",
                "ukf_rule": "merwe", "ukf_beta": 0.0, "q": [0.1, 0.1]},
            "targets": ["y"], "features": ["x"], "half_life": 20.0}"#,
    )
    .unwrap();
    let got = Bank::new(vec![zero]);
    assert!(got.is_ok(), "{:?}", got.err());
}

#[test]
fn each_models_unusable_settings_are_refused() {
    refused(
        r#"{"name": "s", "model": {"type": "bocpd", "obs_var": [1e-200], "hazard": 100.0},
            "targets": [], "features": ["y"]}"#,
        "not a normal double",
    );
    refused(
        r#"{"name": "s", "model": {"type": "corrchange", "kind": "window", "window_rows": 20,
                "n_perm": 10, "alpha": 0.01},
            "targets": [], "features": ["a", "b"]}"#,
        "too few for the permutation test",
    );
    refused(
        r#"{"name": "s", "model": {"type": "dist_fit", "quantiles": [1e-320]},
            "targets": ["y"], "features": [], "half_life": 20.0}"#,
        "too near 0",
    );
    refused(
        r#"{"name": "s", "model": {"type": "hmm", "n_components": 2, "precision_prior": 1.0,
                "covariance_type": "full",
                "covariance_prior": [1.0, 1e-7, 1e-7, 0.0]},
            "targets": [], "features": ["a", "b"], "half_life": "inf"}"#,
        "where the variance of one of the two features is 0",
    );
    refused(
        r#"{"name": "s", "model": {"type": "rcov", "kind": "kernel", "noise_stride": 4, "block_rows": 100,
                "iv_stride": 2},
            "targets": [], "features": ["a", "b"], "group": "g", "group_close": "monotone"}"#,
        "iv_stride must be greater than noise_stride",
    );
}
