//! Cross-platform state test (docs/PLAN.md §9 class 7; hard rule 5).
//!
//! A state written on one OS must load on another and go on. The release
//! does the real hand-off: `release.yml`'s write-state leg runs this test on
//! macOS with `RHEON_WRITE_STATE`, uploads the file, and the read-state legs
//! run it on Windows and Linux with `RHEON_FOREIGN_STATE`. That is the
//! interface, and it is unchanged. One file carries three states, framed
//! (`pack`):
//!
//! - a bank of every kind `tests/test_model_registry.py`'s `MINIMAL` builds,
//!   on a row-count clock, beside a spec on a `Datetime` clock with
//!   duration parameters and a weight column, a windowed one, one under an
//!   `embargo` with rows held across the save, a `group_close` one, and a
//!   formula target with a window open across the save;
//! - a `refresh_time` state, part-way through an interval;
//! - a `with_windows` state, with rows held for a window that looks ahead.
//!
//! The read leg loads each, feeds the rest of its stream, and compares the
//! output with the run that never left this machine, to the golden
//! pipeline's tolerance: the numbers are computed on the writer's OS, whose
//! libm may differ in a last bit (`tests/test_golden_pipeline.py`). Bytes are
//! compared where the format promises them: a state re-saved after a load is
//! the bytes it was loaded from, on any OS, and two runs of one input save
//! the same bytes. It held one `ewridge` spec on a number clock (review
//! 2026-10-06, TA2 and PC12).
//!
//! Locally, and whenever the variables are absent, every check runs on a
//! file this process wrote: the same code path, with only the writer
//! differing.

use rheon_codec::{BankFiles, WindowsFiles};
use std::path::PathBuf;

use polars::prelude::*;
use rheon_polars::{Bank, RefreshCols, RefreshTime, Spec, WindowsConfig, WindowsRun};

/// Each kind as `MINIMAL` builds it (generated from the Python builders and
/// compacted), then the settings the hand-off needs beside them: `(name,
/// model, the rest of the spec)`. `test_model_registry.py` holds this list to
/// the registry.
const SPECS: &[(&str, &str, &str)] = &[
    (
        "dynamic_factor",
        r#"{"type": "dynamic_factor", "n_factors": 1, "factor_order": 2, "smooth_lag": 3}"#,
        r#""targets": ["f0", "f1", "f2"], "features": [], "half_life": 200.0"#,
    ),
    (
        "spectral",
        r#"{"type": "spectral", "periods": [8.0, 3.0], "scaling": "spectrum"}"#,
        r#""targets": ["y", "x1"], "features": [], "half_life": 50.0"#,
    ),
    (
        "ar",
        r#"{"type": "ar", "lags": [1, 2, 4]}"#,
        r#""targets": ["y", "x1"], "features": ["x0"], "half_life": 50.0"#,
    ),
    (
        "vector_ar",
        r#"{"type": "vector_ar", "lags": 3, "select": "aic", "causality": [{"caused": ["y"]}]}"#,
        r#""targets": ["y", "x1"], "features": ["x0"], "half_life": 50.0, "emit_se_coef": true"#,
    ),
    (
        "sarima",
        // The bound loose: this checks the plumbing, not the accuracy, which the oracle tests hold
        // at the default max_se.
        r#"{"type": "sarima", "order": [1, 0, 1], "seasonal_order": [1, 0, 0, 4], "max_se": 1000.0}"#,
        r#""targets": ["y", "x1"], "features": ["x0"]"#,
    ),
    (
        "audit",
        r#"{"type": "audit", "pairs": true}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"]"#,
    ),
    (
        "bocpd",
        r#"{"type": "bocpd", "hazard_rows": 250.0, "covariance_type": "diag"}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"]"#,
    ),
    (
        "corrchange",
        r#"{"type": "corrchange", "kind": "monitor", "window_rows": 20, "alpha": 0.05, "alpha_adjust": "bonferroni", "scalar": false, "norm": "l1", "change_action": "flag"}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"]"#,
    ),
    (
        "deco",
        r#"{"type": "deco", "dynamics": "ew"}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "half_life": 50.0"#,
    ),
    (
        "ew_class",
        r#"{"type": "ew_class", "classes": ["a", "b"], "precision_prior": 1.0}"#,
        r#""targets": ["lab"], "features": ["x0"], "half_life": 50.0"#,
    ),
    (
        "hoeffding_tree_classifier",
        r#"{"type": "hoeffding_tree_classifier", "classes": ["a", "b"], "grace_period": 20.0, "delta": 0.01}"#,
        r#""targets": ["lab"], "features": ["x0", "x1"]"#,
    ),
    (
        "hoeffding_tree_regressor",
        r#"{"type": "hoeffding_tree_regressor", "grace_period": 20.0, "delta": 0.01}"#,
        r#""targets": ["y", "x1"], "features": ["x0"]"#,
    ),
    (
        "amf_classifier",
        r#"{"type": "amf_classifier", "classes": ["a", "b"], "n_estimators": 3, "seed": 7}"#,
        r#""targets": ["lab"], "features": ["x0", "x1"]"#,
    ),
    (
        "amf_regressor",
        r#"{"type": "amf_regressor", "n_estimators": 3, "seed": 7}"#,
        r#""targets": ["y", "x1"], "features": ["x0"]"#,
    ),
    (
        "hat_classifier",
        r#"{"type": "hat_classifier", "classes": ["a", "b"], "grace_period": 20.0, "delta": 0.01, "seed": 7}"#,
        r#""targets": ["lab"], "features": ["x0", "x1"]"#,
    ),
    (
        "hat_regressor",
        r#"{"type": "hat_regressor", "grace_period": 20.0, "delta": 0.01, "seed": 7}"#,
        r#""targets": ["y", "x1"], "features": ["x0"]"#,
    ),
    (
        "sgt_classifier",
        r#"{"type": "sgt_classifier", "classes": ["a", "b"], "grace_period": 20.0, "delta": 0.01}"#,
        r#""targets": ["lab"], "features": ["x0", "x1"]"#,
    ),
    (
        "sgt_regressor",
        r#"{"type": "sgt_regressor", "grace_period": 20.0, "delta": 0.01}"#,
        r#""targets": ["y", "x1"], "features": ["x0"]"#,
    ),
    (
        "amrules",
        r#"{"type": "amrules", "n_min": 20.0, "delta": 0.01}"#,
        r#""targets": ["y", "x1"], "features": ["x0"]"#,
    ),
    (
        "arf_classifier",
        r#"{"type": "arf_classifier", "classes": ["a", "b"], "n_models": 3, "grace_period": 20.0}"#,
        r#""targets": ["lab"], "features": ["x0", "x1"]"#,
    ),
    (
        "arf_regressor",
        r#"{"type": "arf_regressor", "n_models": 3, "grace_period": 20.0}"#,
        r#""targets": ["y", "x1"], "features": ["x0"]"#,
    ),
    (
        "online_bagging_classifier",
        r#"{"type": "online_bagging_classifier", "classes": ["a", "b"], "base": {"type": "ew_class", "precision_prior": 0.001}, "method": "leveraging", "n_models": 3}"#,
        r#""targets": ["lab"], "features": ["x0", "x1"], "half_life": 50.0"#,
    ),
    (
        "online_bagging_regressor",
        r#"{"type": "online_bagging_regressor", "base": {"type": "hoeffding_tree_regressor", "grace_period": 20.0}, "method": "adwin", "n_models": 3}"#,
        r#""targets": ["y", "x1"], "features": ["x0"]"#,
    ),
    (
        "online_boosting_classifier",
        r#"{"type": "online_boosting_classifier", "classes": ["a", "b"], "base": {"type": "hoeffding_tree_classifier", "grace_period": 20.0}, "method": "bole", "n_models": 3}"#,
        r#""targets": ["lab"], "features": ["x0", "x1"]"#,
    ),
    (
        "knn_regressor",
        r#"{"type": "knn_regressor", "window_rows": 50}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": 50.0"#,
    ),
    (
        "knn_classifier",
        r#"{"type": "knn_classifier", "classes": ["a", "b"], "window_rows": 50}"#,
        r#""targets": ["lab"], "features": ["x0"], "half_life": 50.0"#,
    ),
    (
        "multinomial",
        r#"{"type": "multinomial", "classes": ["a", "b"], "ridge": 2.0}"#,
        r#""targets": ["lab"], "features": ["x0", "x1"], "half_life": 50.0"#,
    ),
    (
        "ordinal",
        r#"{"type": "ordinal", "classes": ["a", "b"], "link": "probit"}"#,
        r#""targets": ["lab"], "features": ["x0", "x1"], "half_life": 50.0"#,
    ),
    (
        "bandit",
        r#"{"type": "bandit", "arms": ["a", "b"], "policy": "linucb", "alpha": 1.0, "ridge": 1.0, "seed": 7}"#,
        r#""targets": ["y", "lab"], "features": ["x0", "x1"], "half_life": 50.0"#,
    ),
    (
        "half_space_trees",
        r#"{"type": "half_space_trees", "n_trees": 8, "height": 4, "window_rows": 40, "seed": 7}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"]"#,
    ),
    (
        "random_cut_forest",
        r#"{"type": "random_cut_forest", "n_trees": 8, "tree_size": 32, "shingle_size": 2, "seed": 7}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"]"#,
    ),
    (
        "ew_cov",
        r#"{"type": "ew_cov"}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "half_life": 50.0"#,
    ),
    (
        "ewm_moments",
        r#"{"type": "ewm_moments", "terms": {"skew": {"x0": 3}, "ac": {"x0": 1, "x0@2": 1}, "co": {"x0": 1, "x1": 2}}, "kind": {"skew": "standardized", "ac": "standardized"}, "emit_se": true, "window_size": 40.0}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "clock": "t", "half_life": 50.0, "gap_cap": 50.0"#,
    ),
    (
        "ewridge",
        r#"{"type": "ewridge", "standardize": false, "ridge_scale": "mean", "target_gaps": "own_rows"}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": 50.0"#,
    ),
    (
        "ftrl",
        r#"{"type": "ftrl", "strict_binary": false, "loss": "logistic"}"#,
        r#""targets": ["yb"], "features": ["x0"], "half_life": 50.0"#,
    ),
    (
        "expectile",
        r#"{"type": "expectile", "expectile": 0.8, "refit_rows": 60}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": 50.0"#,
    ),
    (
        "glm",
        r#"{"type": "glm", "refit_rows": 60}"#,
        r#""targets": ["yb"], "features": ["x0", "x1"], "half_life": 50.0"#,
    ),
    (
        "dist_fit",
        r#"{"type": "dist_fit", "quantiles": [0.1, 0.9], "es_levels": [0.05]}"#,
        r#""targets": ["y", "x0"], "features": [], "half_life": 50.0"#,
    ),
    (
        "garch",
        r#"{"type": "garch", "vol": "gjr", "dist": "t", "warm_rows": 50, "forecast_rows": [3, ["week", 5]]}"#,
        r#""targets": ["yg", "x0"], "features": []"#,
    ),
    (
        "dcc",
        r#"{"type": "dcc", "asymmetric": true, "margin_warm_rows": 50, "warm_rows": 50}"#,
        r#""targets": ["y", "x0"], "features": [], "half_life": 50.0"#,
    ),
    (
        "tdigest",
        r#"{"type": "tdigest", "compression": 10, "quantiles": [0.05, 0.25, 0.95]}"#,
        r#""targets": ["y", "x0"], "features": []"#,
    ),
    (
        "isotonic",
        r#"{"type": "isotonic", "out_of_bounds": "clip", "window_size": 30.0}"#,
        r#""targets": ["y", "x1"], "features": ["x0"], "half_life": 50.0"#,
    ),
    (
        "krls",
        r#"{"type": "krls", "max_atoms": 20, "emit_n_atoms": true}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": 50.0"#,
    ),
    (
        "dependence",
        r#"{"type": "dependence", "measures": ["mi", "spearman", "kendall", "xi"], "bins": 6, "bin_warm_rows": 12, "window_size": 30.0}"#,
        r#""targets": ["y", "x1"], "features": ["x0"]"#,
    ),
    (
        "ddsketch",
        r#"{"type": "ddsketch", "quantiles": [0.05, 0.25, 0.95], "window_rows": 50}"#,
        r#""targets": ["y", "x0"], "features": []"#,
    ),
    (
        "hawkes",
        r#"{"type": "hawkes", "kernel_decays": [0.5, 2.0]}"#,
        r#""targets": ["y", "x0"], "features": [], "half_life": 50.0"#,
    ),
    (
        "pca",
        r#"{"type": "pca", "method": "ccipca", "n_components": 1}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "half_life": 50.0"#,
    ),
    (
        "hmm",
        r#"{"type": "hmm", "n_components": 2, "covariance_type": "full", "precision_prior": 0.1, "learn": true}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "half_life": 50.0"#,
    ),
    (
        "realized",
        r#"{"type": "realized", "window_rows": 30, "lm_window_rows": 20}"#,
        r#""targets": ["y", "x0"], "features": [], "half_life": "inf""#,
    ),
    (
        "power_variation",
        r#"{"type": "power_variation", "terms": [{"name": "rv", "powers": [2.0]}, {"name": "bv", "powers": [1.0, 1.0], "normalize": true}, {"name": "lrv", "kernel": "parzen", "bandwidth": 4, "center": true}, {"name": "sub", "powers": [2.0], "scale": 3}], "window_rows": 30}"#,
        r#""targets": ["y", "x0"], "features": [], "half_life": "inf""#,
    ),
    (
        "holt",
        r#"{"type": "holt"}"#,
        r#""targets": ["y"], "features": [], "half_life": 50.0"#,
    ),
    (
        "huber",
        r#"{"type": "huber", "standardize": false}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": 50.0"#,
    ),
    (
        "kalman",
        r#"{"type": "kalman", "coef_half_life": 50.0, "share_p": false, "standardize": true}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": 50.0"#,
    ),
    (
        "kmeans",
        r#"{"type": "kmeans", "n_clusters": 2}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "half_life": 50.0"#,
    ),
    (
        "gmm",
        r#"{"type": "gmm", "n_components": 1}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "half_life": 50.0"#,
    ),
    (
        "lasso",
        r#"{"type": "lasso", "penalties": [0.1, 0.0], "target_gaps": "own_rows"}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": 50.0"#,
    ),
    (
        "marginal",
        r#"{"type": "marginal"}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": 50.0"#,
    ),
    (
        "micro",
        r#"{"type": "micro", "eps": 0.3}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "half_life": 50.0"#,
    ),
    (
        "pa",
        r#"{"type": "pa", "mode": "pa1"}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": 50.0"#,
    ),
    (
        "quantile",
        r#"{"type": "quantile", "quantile": 0.5, "standardize": false}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": 50.0"#,
    ),
    (
        "rcov",
        r#"{"type": "rcov", "kind": "kernel", "kernel": "parzen", "jitter": 2, "psd": true, "block_rows": 100}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "group": "g", "group_close": "monotone""#,
    ),
    (
        "rcov_spot",
        r#"{"type": "rcov", "spot_bandwidth": 50.0}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"]"#,
    ),
    (
        "rls",
        r#"{"type": "rls"}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": 50.0"#,
    ),
    (
        "seqtest",
        r#"{"type": "seqtest"}"#,
        r#""targets": ["y"], "features": []"#,
    ),
    (
        "sgd",
        r#"{"type": "sgd", "loss": "squared", "learning_rate": 0.01, "schedule": "constant", "standardize": false}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": 50.0"#,
    ),
    // `sgd`'s per-loss state (review round 5, D3): the residual scale under
    // the Huber loss, the target's spread under the epsilon-insensitive one,
    // and the logistic link.
    (
        "sgd_huber",
        r#"{"type": "sgd", "loss": "huber", "huber_delta": 1.5, "learning_rate": 0.01, "schedule": "constant", "standardize": false}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": 50.0"#,
    ),
    (
        "sgd_eps",
        r#"{"type": "sgd", "loss": "epsilon_insensitive", "eps": 0.5, "learning_rate": 0.01, "schedule": "constant", "standardize": false}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": 50.0"#,
    ),
    (
        "sgd_logistic",
        r#"{"type": "sgd", "loss": "logistic", "learning_rate": 0.01, "schedule": "constant", "standardize": false}"#,
        r#""targets": ["yb"], "features": ["x0"], "half_life": 50.0"#,
    ),
    // `fm`'s Philox latents, its features' moments and the field-aware layout.
    (
        "fm",
        r#"{"type": "fm", "n_factors": 3, "seed": 7}"#,
        r#""targets": ["y", "yb"], "features": ["x0", "x1"], "half_life": 50.0"#,
    ),
    // `tobit`'s start, its fit and its information.
    (
        "tobit",
        r#"{"type": "tobit", "left": 0.0}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": 50.0"#,
    ),
    (
        "fm_ffm",
        r#"{"type": "fm", "n_factors": 3, "fields": ["a", "b"], "loss": "logistic"}"#,
        r#""targets": ["yb"], "features": ["x0", "x1"], "half_life": 50.0"#,
    ),
    (
        "on_a_datetime",
        r#"{"type": "ewridge"}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "clock": "ts", "half_life": "10m", "gap_cap": "1h", "weight": "w""#,
    ),
    (
        "windowed",
        r#"{"type": "ew_cov", "window_size": 30.0}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0"#,
    ),
    (
        "embargoed",
        r#"{"type": "ewridge"}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 40.0, "gap_cap": 50.0, "embargo": 3.0"#,
    ),
    (
        "closing",
        r#"{"type": "ew_cov"}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "group": "g", "group_close": "monotone""#,
    ),
    (
        "formula",
        r#"{"type": "ewridge"}"#,
        r#""targets": [{"name": "fwd", "formula": ["-", ["rewm_mean", ["col", "mid"], {"half_life": 5.0, "window_size": 10.0}], ["col", "mid"]]}], "features": ["x0"], "clock": "t", "half_life": 40.0, "gap_cap": 50.0, "embargo": 12.0"#,
    ),
    // The integer clock (task 200; review round 5, B1): an `Int64` clock
    // under a fractional `gap_cap` and `embargo`, saved right after a
    // skipped row; a `UInt32` clock starting over at each session, under a
    // `session_gap`; and a group closed on session, whose PCA continuity
    // is kept per group.
    (
        "on_an_int64",
        r#"{"type": "ewridge"}"#,
        r#""targets": ["y"], "features": ["x0", "xi"], "clock": "ti", "half_life": 160.0, "gap_cap": 6.5, "embargo": 12.5, "weight": "w""#,
    ),
    (
        "on_a_uint32",
        r#"{"type": "ew_cov"}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "clock": "tu", "half_life": 80.0, "gap_cap": 6.5, "session": "s", "session_gap": 3.5"#,
    ),
    (
        "sessioned",
        r#"{"type": "ew_cov", "pca": 1}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "group": "g", "session": "s", "group_close": "session""#,
    ),
];

/// The specs that close groups, whose estimates `closed_groups` reports.
const CLOSING: [&str; 3] = ["rcov", "closing", "sessioned"];

/// The rows of the stream, and the row it is saved at.
const N: usize = 500;
const SPLIT: usize = 200;

/// How far two platforms' numbers may part, relative: the golden pipeline's.
const TOL: f64 = 1e-12;

fn specs() -> Vec<Spec> {
    SPECS
        .iter()
        .map(|(name, model, rest)| {
            let text = format!(r#"{{"name": "{name}", "model": {model}, {rest}}}"#);
            serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text}: {e}"))
        })
        .collect()
}

/// A seeded generator in `[-1, 1)`.
fn lcg(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// Nanoseconds since the Unix epoch of 2024-01-01T00:00:00.
const T0_NS: i64 = 1_704_067_200_000_000_000;

/// The bank's stream: features `x0`, `x1` (null now and then), a target
/// `y`, a 0/1 target `yb`, a label `lab`, weights `w` with zeros among
/// them, a drifting level `mid`, a number clock `t` in quarter steps with
/// one gap past every cap, the same instants as a `Datetime` in
/// nanoseconds `ts`, and a group key `g` that only grows, blocks of 50.
/// For the integer clock (task 200): the same clock in whole units, `ti =
/// 4t` as `Int64`; a session `s` of 40 rows, and `tu` as `UInt32`, `ti`
/// since the session began, so it steps back at each session change; and
/// `xi`, `x1`'s value null on the last row of each session, so the row
/// before the save is skipped. None of them draws on the generator.
fn frame() -> DataFrame {
    let mut r = lcg(7);
    let (mut t, mut ts, mut g, mut x0, mut x1) = (vec![], vec![], vec![], vec![], vec![]);
    let (mut y, mut yb, mut lab, mut w, mut mid) = (vec![], vec![], vec![], vec![], vec![]);
    let (mut ti, mut tu, mut s, mut xi) = (vec![], vec![], vec![], vec![]);
    let (mut clock, mut level) = (0.0f64, 100.0f64);
    let mut session_start = 0i64;
    for i in 0..N {
        if i > 0 {
            // Quarter steps, exact in nanoseconds; one gap past every cap.
            clock += if i == 260 {
                7200.0
            } else {
                0.25 * (1.0 + (4.0 * (r() + 1.0)).floor())
            };
        }
        t.push(clock);
        ts.push(T0_NS + (clock * 1e9) as i64);
        g.push((i / 50) as i64);
        let (a, b) = (r(), r());
        x0.push((i % 17 != 5).then_some(a));
        x1.push((i % 23 != 9).then_some(b));
        let target = 2.0 * a - b + 0.1 * r();
        y.push(target);
        yb.push(if target > 0.0 { 1.0 } else { 0.0 });
        lab.push(if target > 0.0 { "a" } else { "b" });
        w.push(if i % 13 == 6 { 0.0 } else { 1.0 + 0.5 * r() });
        level += 0.1 * r();
        mid.push(level);
        let whole = (clock * 4.0) as i64;
        if i % 40 == 0 {
            session_start = whole;
        }
        ti.push(whole);
        tu.push((whole - session_start) as u32);
        s.push((i / 40) as i64);
        xi.push((i % 40 != 39).then_some(b));
    }
    assert!(
        xi[SPLIT - 1].is_none(),
        "the row before the save is skipped"
    );
    let ts = Series::new("ts".into(), ts)
        .cast(&DataType::Datetime(TimeUnit::Nanoseconds, None))
        .unwrap();
    let [f0, f1, f2] = one_factor(N);
    df!("t" => t, "ts" => ts, "g" => g, "x0" => x0, "x1" => x1, "y" => y, "yb" => yb,
        "lab" => lab, "w" => w, "mid" => mid, "ti" => ti, "tu" => tu, "s" => s, "xi" => xi,
        "yg" => gjr_returns(N), "f0" => f0, "f1" => f1, "f2" => f2)
    .unwrap()
}

/// `n` rows of three series on one factor, an autoregression at 0.6, from a
/// generator of their own (the other columns keep their draws), with nulls.
/// `y` is a line of `x0` and `x1`, which are independent: one factor fits it
/// exactly, its variance keeps no degrees of freedom, and `dynamic_factor`'s
/// start waits on every row, so its state would hold no fit.
fn one_factor(n: usize) -> [Vec<Option<f64>>; 3] {
    let mut r = lcg(905);
    let mut f = 0.0;
    let mut out: [Vec<Option<f64>>; 3] = Default::default();
    for i in 0..n {
        f = 0.6 * f + r();
        for (j, (col, loading)) in out.iter_mut().zip([1.0, -0.8, 1.2]).enumerate() {
            let v = loading * f + 0.6 * r();
            col.push(((i + 5 * j) % 19 != 7).then_some(v));
        }
    }
    out
}

/// `n` returns of a GJR-GARCH(1,1) with Student-t(8) innovations scaled to
/// unit variance, from a generator of their own: `σ²ₜ = ω + (α + γ·1[rₜ₋₁ <
/// 0]) r²ₜ₋₁ + β σ²ₜ₋₁`, persistence `α + γ/2 + β = 0.995`. A linear target
/// such as `y` has no conditional variance, so `garch`'s start, which waits
/// until a likelihood-ratio test tells the process from a constant variance,
/// never comes and its state holds no fit to carry across the save.
///
/// The normal draws take `ln` and `cos` from the `libm` crate, so the
/// returns are the same bits on every OS. The read leg compares a state
/// written from the writer's stream with one built here from this OS's, and
/// the platforms' own `ln` and `cos` differ in their last bits (Apple's
/// from the crate's on 51 of these 500 rows): `garch`'s fit, flat in the t's
/// shape, carried those bits to a shape 2e-11 apart, relative, 300 rows on
/// (release run of 2026-12-03, Windows). `garch` itself calls no platform
/// math, so with the same rows in, its state is the same bits on every OS.
fn gjr_returns(n: usize) -> Vec<f64> {
    let mut r = lcg(4);
    let mut normal = move || {
        // Box-Muller from two uniforms in (0, 1].
        let (u, v) = ((r() + 1.0) / 2.0, (r() + 1.0) / 2.0);
        (-2.0 * libm::log(1.0 - u)).sqrt() * libm::cos(std::f64::consts::TAU * v)
    };
    let (omega, alpha, gamma, beta) = (0.05, 0.35, 0.25, 0.30);
    let (mut var, mut prev) = (omega / (1.0 - alpha - gamma / 2.0 - beta), 0.0f64);
    (0..n)
        .map(|_| {
            var = omega + (alpha + if prev < 0.0 { gamma } else { 0.0 }) * prev * prev + beta * var;
            prev = var.sqrt() * normal();
            prev
        })
        .collect()
}

/// The `refresh_time` stream: three series ticking at their own pace on a
/// number clock, in the long form, `(series, t, v)`.
fn ticks() -> DataFrame {
    let mut r = lcg(11);
    let (mut series, mut t, mut v) = (vec![], vec![], vec![]);
    let mut clock = 0.0;
    for _ in 0..300 {
        clock += 0.5 * (1.0 + (2.0 * (r() + 1.0)).floor());
        let pick = r();
        series.push(if pick < -0.2 {
            "a"
        } else if pick < 0.5 {
            "b"
        } else {
            "c"
        });
        t.push(clock);
        v.push(100.0 + r());
    }
    df!("series" => series, "t" => t, "v" => v).unwrap()
}

/// The streams are the same bits on every OS: their numbers are arithmetic
/// on a seeded integer generator, `sqrt` and the `libm` crate, and no
/// platform math library, whose last bits differ between OSes. The read leg
/// rebuilds the stream on its own OS and compares a state written on
/// another, so a column drawn through the platform's `ln` would part the two
/// by more than the hand-off's tolerance however exactly each model carried
/// its state. The pin is the FNV-1a hash of every number's bits, a null as
/// `u64::MAX`, column by column, and it is checked on every OS CI runs.
#[test]
fn the_streams_are_the_same_bits_on_every_os() {
    fn fnv(df: &DataFrame) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for c in df.columns() {
            for v in c.as_materialized_series().f64().unwrap().iter() {
                for b in v.map_or(u64::MAX, f64::to_bits).to_le_bytes() {
                    h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
                }
            }
        }
        h
    }
    let numbers = |df: DataFrame| {
        let keep: Vec<_> = df
            .columns()
            .iter()
            .filter(|c| c.dtype() == &DataType::Float64)
            .map(|c| c.name().clone())
            .collect();
        df.select(keep).unwrap()
    };
    assert_eq!(
        format!("{:016x}", fnv(&numbers(frame()))),
        "469f73b32c9959ad",
        "the bank's stream"
    );
    assert_eq!(
        format!("{:016x}", fnv(&numbers(ticks()))),
        "2b3b44c8ab37129f",
        "the refresh_time stream"
    );
}

fn refresh_cols() -> RefreshCols<'static> {
    RefreshCols {
        series: "series",
        clock: "t",
        value: "v",
        group: None,
        keep: &[],
    }
}

fn refresh_names() -> Vec<String> {
    ["a", "b", "c"].map(str::to_string).to_vec()
}

/// A `with_windows` run over the bank's stream: a backward mean and a mean
/// that looks ahead, so rows are held across the save.
fn windows_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "level", "tree": ["ewm_mean", ["col", "mid"], {"half_life": 5.0, "window_size": 10.0}]},
               {"name": "ahead", "tree": ["-", ["rewm_mean", ["col", "mid"], {"half_life": 5.0, "window_size": 10.0}], ["col", "mid"]]}
             ],
             "clock": "t", "gap_cap": 50.0}"#,
    )
    .unwrap()
}

fn window_input(df: &DataFrame) -> DataFrame {
    df.select(["t", "mid"]).unwrap()
}

/// Every state the hand-off carries, as it stands after the first part of
/// its stream.
struct Saved {
    bank: Bank,
    refresh: RefreshTime,
    windows: WindowsRun,
}

fn first_part() -> Saved {
    let df = frame();
    let mut bank = Bank::new(specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    let mut refresh = RefreshTime::new(refresh_names(), false).unwrap();
    let ticks = ticks();
    refresh
        .feed(&ticks.slice(0, ticks.height() / 2), &refresh_cols())
        .unwrap();
    let input = window_input(&df);
    let mut windows = WindowsRun::new(windows_config(), input.schema()).unwrap();
    windows.feed(&input.slice(0, SPLIT), None).unwrap();
    assert!(
        windows.held() > 0,
        "the window looking ahead holds rows across the save"
    );
    Saved {
        bank,
        refresh,
        windows,
    }
}

const MAGIC: &[u8] = b"polars-online state hand-off\n";

/// The parts, each as its name's length, its name, its length and its bytes.
fn pack(parts: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    for (name, bytes) in parts {
        out.extend_from_slice(&(name.len() as u32).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(bytes);
    }
    out
}

fn unpack(file: &[u8]) -> Vec<(String, Vec<u8>)> {
    assert!(file.starts_with(MAGIC), "not a hand-off file");
    fn take<'a>(file: &'a [u8], at: &mut usize, len: usize) -> &'a [u8] {
        let piece = &file[*at..*at + len];
        *at += len;
        piece
    }
    let mut at = MAGIC.len();
    let mut parts = Vec::new();
    while at < file.len() {
        let name_len = u32::from_le_bytes(take(file, &mut at, 4).try_into().unwrap()) as usize;
        let name = String::from_utf8(take(file, &mut at, name_len).to_vec()).unwrap();
        let len = u64::from_le_bytes(take(file, &mut at, 8).try_into().unwrap()) as usize;
        parts.push((name, take(file, &mut at, len).to_vec()));
    }
    parts
}

fn save_all(saved: &Saved) -> Vec<u8> {
    pack(&[
        ("bank", saved.bank.save_bytes().unwrap()),
        ("refresh_time", saved.refresh.save_bytes().unwrap()),
        ("with_windows", saved.windows.save_bytes().unwrap()),
    ])
}

/// What each state gives over the rest of its stream: the bank's output and
/// its closing specs' `closed_groups`, the grid's points, and the windows'
/// rows with what `finish` releases.
struct Rest {
    bank: DataFrame,
    closed: Vec<DataFrame>,
    refresh: DataFrame,
    windows: DataFrame,
}

fn the_rest(mut saved: Saved) -> Rest {
    let df = frame();
    let second = df.slice(SPLIT as i64, N - SPLIT);
    let bank = DataFrame::new(second.height(), saved.bank.fit_predict(&second).unwrap()).unwrap();
    let closed = CLOSING
        .iter()
        .map(|name| {
            let at = SPECS.iter().position(|(n, _, _)| n == name).unwrap();
            saved.bank.closed_groups(Some(at), false).unwrap()
        })
        .collect();
    let ticks = ticks();
    let half = ticks.height() / 2;
    let refresh = saved
        .refresh
        .feed(
            &ticks.slice(half as i64, ticks.height() - half),
            &refresh_cols(),
        )
        .unwrap();
    let input = window_input(&df).slice(SPLIT as i64, N - SPLIT);
    let mut windows = saved.windows.feed(&input, None).unwrap();
    windows
        .vstack_mut(&saved.windows.finish().unwrap())
        .unwrap();
    Rest {
        bank,
        closed,
        refresh,
        windows,
    }
}

/// `file`'s states, loaded as a read leg loads them.
fn load_all(file: &[u8]) -> (Saved, Vec<(String, Vec<u8>)>) {
    let parts = unpack(file);
    let names: Vec<&str> = parts.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["bank", "refresh_time", "with_windows"]);
    let df = frame();
    let saved = Saved {
        bank: Bank::load_bytes(&parts[0].1, Some(&specs()))
            .unwrap_or_else(|e| panic!("the bank: {e}")),
        refresh: RefreshTime::load_bytes(&parts[1].1, refresh_names(), false, false)
            .unwrap_or_else(|e| panic!("refresh_time: {e}")),
        windows: WindowsRun::load_bytes(&parts[2].1, windows_config(), window_input(&df).schema())
            .unwrap_or_else(|e| panic!("with_windows: {e}")),
    };
    (saved, parts)
}

/// Every column of `got` against `want`: the nulls in the same rows, the
/// numbers within `tol` of each other relative to `1 + |want|`, and every
/// other value equal.
fn same(what: &str, got: &DataFrame, want: &DataFrame, tol: f64) {
    assert_eq!(got.shape(), want.shape(), "{what}: shape");
    for (g, w) in got.columns().iter().zip(want.columns()) {
        same_series(
            &format!("{what}.{}", w.name()),
            g.as_materialized_series(),
            w.as_materialized_series(),
            tol,
        );
    }
}

fn same_series(what: &str, got: &Series, want: &Series, tol: f64) {
    assert_eq!(got.dtype(), want.dtype(), "{what}: dtype");
    assert_eq!(got.len(), want.len(), "{what}: length");
    match want.dtype() {
        DataType::Struct(_) => {
            let (g, w) = (got.struct_().unwrap(), want.struct_().unwrap());
            for (gf, wf) in g.fields_as_series().iter().zip(w.fields_as_series()) {
                same_series(&format!("{what}.{}", wf.name()), gf, &wf, tol);
            }
        }
        DataType::List(inner) if **inner == DataType::Float64 => {
            let (g, w) = (got.list().unwrap(), want.list().unwrap());
            for i in 0..want.len() {
                match (g.get_as_series(i), w.get_as_series(i)) {
                    (Some(a), Some(b)) => same_series(&format!("{what}[{i}]"), &a, &b, tol),
                    (None, None) => {}
                    (a, b) => panic!("{what}, row {i}: {a:?} against {b:?}"),
                }
            }
        }
        DataType::Float64 => {
            let (g, w) = (got.f64().unwrap(), want.f64().unwrap());
            for (i, (a, b)) in g.iter().zip(w.iter()).enumerate() {
                let ok = match (a, b) {
                    (None, None) => true,
                    (Some(a), Some(b)) if a.is_nan() || b.is_nan() => a.is_nan() && b.is_nan(),
                    (Some(a), Some(b)) => (a - b).abs() <= tol * (1.0 + b.abs()),
                    _ => false,
                };
                assert!(ok, "{what}, row {i}: {a:?} against {b:?}");
            }
        }
        _ => assert!(got.equals_missing(want), "{what}: {got:?} against {want:?}"),
    }
}

fn same_rest(what: &str, got: &Rest, want: &Rest, tol: f64) {
    same(&format!("{what}: the bank"), &got.bank, &want.bank, tol);
    for ((name, g), w) in CLOSING.iter().zip(&got.closed).zip(&want.closed) {
        assert!(w.height() > 0, "{name}: a group closes in the second part");
        same(&format!("{what}: {name}'s closed groups"), g, w, tol);
    }
    assert!(want.refresh.height() > 10, "the grid has points to compare");
    same(
        &format!("{what}: refresh_time"),
        &got.refresh,
        &want.refresh,
        tol,
    );
    same(
        &format!("{what}: with_windows"),
        &got.windows,
        &want.windows,
        tol,
    );
}

/// A state written now loads now and goes on as the run that never stopped,
/// to the bit: the code path the cross-OS hand-off runs, with only the
/// writer differing. And a loaded state saves the bytes it was loaded from.
#[test]
fn state_round_trips_through_bytes() {
    let file = save_all(&first_part());
    let (loaded, parts) = load_all(&file);
    for ((name, bytes), again) in parts.iter().zip(unpack(&save_all(&loaded))) {
        assert!(
            *bytes == again.1,
            "{name}: a loaded state re-saves other bytes"
        );
    }
    same_rest(
        "in process",
        &the_rest(loaded),
        &the_rest(first_part()),
        0.0,
    );
}

/// Every state saves the same bytes for the same input, which is what makes
/// the artifact hand-off between OSes meaningful.
#[test]
fn state_bytes_are_deterministic() {
    let (a, b) = (save_all(&first_part()), save_all(&first_part()));
    for ((name, x), (_, y)) in unpack(&a).iter().zip(unpack(&b)) {
        assert!(*x == y, "{name}: two runs of one input saved other bytes");
    }
}

/// When CI hands over a file written on the other OS
/// (`RHEON_FOREIGN_STATE`), load each state and go on: the output is the
/// run that never left this machine, to the golden pipeline's tolerance,
/// and each state re-saves the bytes it came in.
#[test]
fn loads_a_state_written_on_another_os() {
    let Some(path) = std::env::var_os("RHEON_FOREIGN_STATE") else {
        eprintln!("RHEON_FOREIGN_STATE not set; skipping the cross-OS hand-off");
        return;
    };
    let path = PathBuf::from(path);
    let file = std::fs::read(&path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
    let (loaded, parts) = load_all(&file);
    for ((name, bytes), again) in parts.iter().zip(unpack(&save_all(&loaded))) {
        assert!(
            *bytes == again.1,
            "{name}: a state written on another OS re-saves other bytes here"
        );
    }
    same_rest(
        "a state written on another OS",
        &the_rest(loaded),
        &the_rest(first_part()),
        TOL,
    );
}

/// A `garch` fit that has started carries across a save to the bit: the
/// parameters, their curvature, the lags and the forecast, not the rows of
/// a start still waiting. The save point is found by the condition, not by
/// a row count: the start waits on a likelihood-ratio test against a
/// constant variance and its Newton decrement, so the row it comes at is
/// the data's to say. The stream is run once to find the first row with a
/// variance; the save comes halfway from there to the end, so the saved
/// fit has stepped on rows of its own. Saved there, loaded, and fed the
/// rest, the loaded bank gives what the bank that was never saved gives,
/// bit for bit, and a variance on every row. On `y`, a linear target, the
/// start never came (PLAN 578j, TEST-2); on `yg` it came at row 200 after
/// the start was redesigned, the save's row in the shared hand-off, so a
/// test tied to that row tested a fit that had not yet read a row
/// (W14-15).
#[test]
fn garch_carries_a_started_fit_across_the_save() {
    let df = frame();
    let at = SPECS.iter().position(|(n, _, _)| *n == "garch").unwrap();
    let spec = vec![specs().swap_remove(at)];
    let variances = |cols: &[Column]| -> Vec<Option<f64>> {
        let s = cols[0].as_materialized_series().struct_().unwrap().clone();
        let v = s.field_by_name("var_yg").unwrap();
        v.f64().unwrap().iter().collect()
    };
    let started = |v: &Option<f64>| v.is_some_and(|x| x.is_finite() && x > 0.0);
    let whole = variances(&Bank::new(spec.clone()).unwrap().fit_predict(&df).unwrap());
    let first = whole
        .iter()
        .position(started)
        .expect("garch starts on the GJR returns");
    let cut = first + (N - first) / 2;
    assert!(first < cut && cut < N, "a row on each side: {first}, {cut}");
    let (head, tail) = (df.slice(0, cut), df.slice(cut as i64, N - cut));
    let mut kept = Bank::new(spec.clone()).unwrap();
    let before = variances(&kept.fit_predict(&head).unwrap());
    assert!(
        before[first..].iter().all(started),
        "garch predicts every row from its start to the save"
    );
    let bytes = kept.save_bytes().unwrap();
    let mut loaded = Bank::load_bytes(&bytes, Some(&spec)).unwrap();
    assert!(
        loaded.save_bytes().unwrap() == bytes,
        "a loaded state re-saves other bytes"
    );
    let want = DataFrame::new(tail.height(), kept.fit_predict(&tail).unwrap()).unwrap();
    let got = DataFrame::new(tail.height(), loaded.fit_predict(&tail).unwrap()).unwrap();
    same("garch across the save", &got, &want, 0.0);
    assert!(
        variances(got.columns()).iter().all(started),
        "garch predicts every row after the save"
    );
}

/// The hand-off's `dynamic_factor` has started before the save, so the state
/// the other OS loads holds its statistics, its filter and its smoother.
#[test]
fn dynamic_factor_has_started_at_the_save() {
    let at = SPECS
        .iter()
        .position(|(n, _, _)| *n == "dynamic_factor")
        .unwrap();
    let mut bank = Bank::new(vec![specs().swap_remove(at)]).unwrap();
    let out = bank.fit_predict(&frame().slice(0, SPLIT)).unwrap();
    let out = out[0].as_materialized_series().struct_().unwrap().clone();
    for field in ["pred_f0", "factor0", "smoothed_factor0"] {
        let col = out.field_by_name(field).unwrap();
        let last = col.f64().unwrap().get(SPLIT - 1);
        assert!(last.is_some_and(f64::is_finite), "{field}: {last:?}");
    }
}

/// Writes the file CI hands to the other OS. Run with
/// `RHEON_WRITE_STATE=<path> cargo test -p rheon-polars --test state_portability`.
#[test]
fn writes_the_handoff_state_when_asked() {
    let Some(path) = std::env::var_os("RHEON_WRITE_STATE") else {
        return;
    };
    std::fs::write(PathBuf::from(path), save_all(&first_part())).unwrap();
}
