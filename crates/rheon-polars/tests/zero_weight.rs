//! Hard rule 9 at the bank, for every kind (docs/PLAN.md task 539; the user,
//! 2026-11-21: "Zero weight rows should not count in the clock the next row
//! should decay as if they were not present. This is always true on every
//! model."). A stream with rows of weight 0 scattered through it -- the
//! first row, a run of several, rows at a session change, after a gap past
//! `gap_cap`, at a refit boundary, with a step back, with a feature null --
//! gives every row of positive weight the outputs, to the bit, of the same
//! stream with those rows taken out, and leaves the same state, on a row
//! clock, a number clock and a temporal one. And every clock works the same
//! way: a number clock in seconds and a `Datetime` clock at the same
//! instants, the spans given as numbers on one and durations on the other,
//! give the same outputs to the bit.
//!
//! `audit` and `seqtest` are not here: a bank refuses a weight column for
//! either, so neither reads a row of weight 0 (`audit`'s core rule is in
//! `rheon-core`'s audit tests). Nor are the window formula kinds: they mirror Polars'
//! `ewm_mean_by` and `rolling_*_by`, which take no weights, so every row of
//! the frame is a row of their window (docs/records/ZERO-WEIGHT-AUDIT.md).

use polars::prelude::*;
use rheon_codec::BankFiles;
use rheon_polars::{Bank, Spec};
use rmpv::Value;

/// Rows of the stream.
const N: usize = 450;
/// Rows per chunk.
const CHUNK: usize = 37;
/// Nanoseconds since the Unix epoch of 2024-01-01T00:00:00.
const T0_NS: i64 = 1_704_067_200_000_000_000;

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

/// Whether row `i` weighs 0: the first row, a scatter, a run of four, the
/// rows about the gap past every cap (260), about `glm`'s refit (its 60th
/// learned row) and at each session change (every 40 rows), and one row of
/// a step back (300).
fn zero(i: usize) -> bool {
    i == 0
        || i % 11 == 4
        || (100..104).contains(&i)
        || (259..262).contains(&i)
        || (63..67).contains(&i)
        || (i.is_multiple_of(40) && i > 0)
        || i == 300
}

/// The stream: features `x0`, `x1` (null now and then, a zero row among
/// them), a target `y`, a 0/1 target `yb`, a label `lab`, weights `w` (0 on
/// the rows [`zero`] names) and `wb` (the same, 1 elsewhere, for `rcov`),
/// a number clock `t` in quarter steps with one gap past every cap at row
/// 260, the same instants as a `Datetime` `ts`, a clock `tb` that steps back
/// on a zero row (300) and on a weighted one (340), each as a `Datetime`
/// too (`tbs`), a session `s` of 40 rows, the same session on the weighted
/// rows but another on the zero rows inside one (`sz`), label times `lt` and `lts` a
/// quarter step to three steps after each row, and a block key `g` for
/// `rcov`. And `tn`, a number clock whose steps are not sums a double holds
/// exactly (tenths, and a third), with `tbn` its step back and `ltn` its
/// label times: a row of weight 0 whose time were carried into the next
/// row's step as a sum would part from the stream without it in the last
/// bits there, where the gap read once from the last row that counts does
/// not.
fn frame() -> DataFrame {
    let mut r = lcg(7);
    let mut cols: [Vec<f64>; 12] = Default::default();
    let [t, tb, x0w, x1w, y, yb, w, wb, lt, tn, tbn, ltn] = &mut cols;
    let (mut x0, mut x1, mut lab, mut g) = (vec![], vec![], vec![], vec![]);
    let (mut s, mut sz) = (vec![], vec![]);
    let (mut clock, mut odd) = (0.0f64, 0.0f64);
    for i in 0..N {
        if i > 0 {
            clock += if i == 260 {
                7200.0
            } else {
                0.25 * (1.0 + (4.0 * (r() + 1.0)).floor())
            };
        }
        t.push(clock);
        if i > 0 {
            odd += if i == 260 {
                7200.1
            } else {
                // No draw: the other columns keep theirs.
                0.1 * ((i * 7919 % 7) + 1) as f64 + 1.0 / 3.0
            };
        }
        tn.push(odd);
        tbn.push(match i {
            300 => odd - 2.5,
            340 => odd - 3.0,
            _ => odd,
        });
        ltn.push(odd + 0.7);
        // Steps back: 2.5 units at the zero row 300, 3 at the weighted 340.
        tb.push(match i {
            300 => clock - 2.5,
            340 => clock - 3.0,
            _ => clock,
        });
        let (a, b) = (r(), r());
        x0w.push(a);
        x1w.push(b);
        x0.push((i % 17 != 5).then_some(a));
        x1.push((i % 23 != 9 && i != 103).then_some(b));
        let target = 2.0 * a - b + 0.1 * r();
        y.push(target);
        yb.push(if target > 0.0 { 1.0 } else { 0.0 });
        lab.push(if target > 0.0 { "a" } else { "b" });
        let z = zero(i);
        w.push(if z { 0.0 } else { 1.0 + 0.5 * r() });
        wb.push(if z { 0.0 } else { 1.0 });
        lt.push(clock + 0.25 * (1.0 + (12.0 * (r() + 1.0) / 2.0).floor()));
        g.push((i / 50) as i64);
        s.push((i / 40) as i64);
        sz.push(if z && i % 40 != 0 {
            -1
        } else {
            (i / 40) as i64
        });
    }
    let ns = |v: &[f64]| {
        Series::new(
            "".into(),
            v.iter()
                .map(|c| T0_NS + (c * 1e9) as i64)
                .collect::<Vec<_>>(),
        )
        .cast(&DataType::Datetime(TimeUnit::Nanoseconds, None))
        .unwrap()
    };
    let (ts, tbs, lts) = (ns(t), ns(tb), ns(lt));
    let [f0, f1, f2] = one_factor(N);
    df!("t" => t.clone(), "ts" => ts, "tb" => tb.clone(), "tbs" => tbs, "x0" => x0,
        "x1" => x1, "y" => y.clone(), "yb" => yb.clone(), "lab" => lab, "w" => w.clone(),
        "wb" => wb.clone(), "lt" => lt.clone(), "lts" => lts, "g" => g, "s" => s, "sz" => sz,
        "tn" => tn.clone(), "tbn" => tbn.clone(), "ltn" => ltn.clone(),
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

/// `n` returns of a stationary GARCH(1,1) with standard normal innovations
/// from a generator of their own (the other columns keep their draws):
/// `σ²ₜ = ω + α r²ₜ₋₁ + β σ²ₜ₋₁`, `(ω, α, β) = (0.05, 0.25, 0.60)`. `garch`'s
/// start waits until its kurtosis-scaled likelihood-ratio and finite-sample SE
/// identification tests separate the process from a constant variance, which on
/// a linear target such as `y` it never does: there every output was null, on
/// the stream with zero-weight rows and without.
///
/// The normal draws take `ln` and `cos` from the `libm` crate, as
/// `state_portability`'s do, so the stream is the same bits on every OS
/// rather than the platform math library's, whose last bits differ.
fn gjr_returns(n: usize) -> Vec<f64> {
    let mut r = lcg(6);
    let mut normal = move || {
        // Box-Muller from two uniforms in (0, 1].
        let (u, v) = ((r() + 1.0) / 2.0, (r() + 1.0) / 2.0);
        (-2.0 * libm::log(1.0 - u)).sqrt() * libm::cos(std::f64::consts::TAU * v)
    };
    let (omega, alpha, beta) = (0.05, 0.25, 0.60);
    let (mut var, mut prev) = (omega / (1.0 - alpha - beta), 0.0f64);
    (0..n)
        .map(|_| {
            var = omega + alpha * prev * prev + beta * var;
            prev = var.sqrt() * normal();
            prev
        })
        .collect()
}

/// A clock the specs run on.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Clock {
    /// No clock column: the row's number.
    Rows,
    /// `t`, a number of seconds.
    Number,
    /// `ts`, the same instants as a `Datetime`.
    Temporal,
    /// `tn`, a number clock whose steps no double sums exactly.
    Irregular,
}

impl Clock {
    /// The clock column's entry, the text after the spec's other fields.
    fn entry(self, number: &str, temporal: &str) -> String {
        match self {
            Clock::Rows => String::new(),
            Clock::Number => format!(r#", "clock": "{number}""#),
            Clock::Temporal => format!(r#", "clock": "{temporal}""#),
            Clock::Irregular => format!(r#", "clock": "{number}n""#),
        }
    }

    /// A span of `v` clock units: a number, or on a temporal clock the
    /// duration of `v` seconds, in whole milliseconds.
    fn span(self, v: f64) -> String {
        match self {
            Clock::Temporal => format!(r#""{}ms""#, (v * 1000.0).round() as i64),
            _ => format!("{v}"),
        }
    }
}

/// Every kind a bank takes a weight for, and the options that keep a
/// clock, a row count, a window or a diagnostic of their own: `(name,
/// model, the rest, the clocks it runs on)`. In the text, `@v` is a span of
/// `v` clock units ([`Clock::span`]), `#clock` the clock entry on `t` /
/// `ts`, and `#back` the one on the clock that steps back.
const SPECS: &[(&str, &str, &str, &[Clock])] = &[
    // Its transform takes no row of weight 0, and its rotation no step of one.
    (
        "spectral",
        r#"{"type": "spectral", "periods": [@8, @3]}"#,
        r#""targets": ["y"], "features": [], "half_life": @50"#,
        ALL,
    ),
    // Its lags count learned rows: a row of weight 0 is none of them.
    (
        "ar",
        r#"{"type": "ar", "lags": [1, 3], "ridge": 0.01}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": @50"#,
        ALL,
    ),
    // Likewise, every target's at once, its tests read at each solve.
    (
        "vector_ar",
        r#"{"type": "vector_ar", "lags": 2, "causality": [{"caused": ["y"]}]}"#,
        r#""targets": ["y", "x1"], "features": ["x0"], "half_life": @50"#,
        ALL,
    ),
    // Its slots are the clock's: a row of weight 0 counts in no clock, so
    // it takes no slot. A slot is a row, or a quarter step of a clock, the
    // stream's own; the bound loose, so the start opens in the stream: this
    // checks the plumbing, not the accuracy, which the oracle tests hold at
    // the default max_se.
    (
        "sarima",
        r#"{"type": "sarima", "order": [1, 0, 1], "seasonal_order": [1, 0, 0, 4], "max_se": 1000.0}"#,
        r#""targets": ["y"], "features": ["x0"]"#,
        &[Clock::Rows],
    ),
    (
        "sarima",
        r#"{"type": "sarima", "order": [1, 0, 1], "seasonal_order": [1, 0, 0, 4], "spacing": @0.25, "max_se": 1000.0}"#,
        r#""targets": ["y"], "features": ["x0"]"#,
        CLOCKED,
    ),
    // decayed (PLAN 767): the start's forward weights, the decayed `V`
    (
        "sarima_decayed",
        r#"{"type": "sarima", "order": [1, 0, 1], "seasonal_order": [1, 0, 0, 4], "spacing": @0.25, "max_se": 1000.0}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": @200"#,
        CLOCKED,
    ),
    // Its factors step once a learned row and its statistics decay on the
    // clock: a row of weight 0 steps neither, nor fills the smoother's ring.
    (
        "dynamic_factor",
        r#"{"type": "dynamic_factor", "n_factors": 1, "smooth_lag": 2}"#,
        r#""targets": ["f0", "f1", "f2"], "features": [], "half_life": @50"#,
        ALL,
    ),
    // `hazard_rows`, a count of rows on every clock; `hazard`, the clock
    // time between changepoints on every clock, rows without one (task 547).
    (
        "bocpd",
        r#"{"type": "bocpd", "hazard_rows": 250, "covariance_type": "diag"}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"]"#,
        ALL,
    ),
    (
        "bocpd_timed",
        r#"{"type": "bocpd", "hazard": @250, "covariance_type": "diag"}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"]"#,
        ALL,
    ),
    (
        "corrchange",
        r#"{"type": "corrchange", "kind": "monitor", "window_rows": 20, "alpha": 0.05, "alpha_adjust": "bonferroni", "scalar": false, "norm": "l1", "change_action": "flag"}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"]"#,
        ALL,
    ),
    (
        "deco",
        r#"{"type": "deco", "dynamics": "ew"}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "half_life": @50"#,
        ALL,
    ),
    (
        "ew_class",
        r#"{"type": "ew_class", "classes": ["a", "b"], "precision_prior": 1.0}"#,
        r#""targets": ["lab"], "features": ["x0"], "half_life": @50"#,
        ALL,
    ),
    (
        "ew_class_window",
        r#"{"type": "ew_class", "classes": ["a", "b"], "precision_prior": 1.0, "window_size": @30}"#,
        r#""targets": ["lab"], "features": ["x0"], "half_life": @50"#,
        ALL,
    ),
    // A discrete naive Bayes likelihood (PLAN 808): Bernoulli reads any
    // real feature, as its indicator above `binarize`.
    (
        "ew_class_bernoulli",
        r#"{"type": "ew_class", "classes": ["a", "b"], "covariance_type": "diag", "precision_prior": 0.0, "likelihood": "bernoulli", "alpha": 0.5}"#,
        r#""targets": ["lab"], "features": ["x0", "x1"], "half_life": @50"#,
        ALL,
    ),
    (
        "ew_class_bernoulli_window",
        r#"{"type": "ew_class", "classes": ["a", "b"], "covariance_type": "diag", "precision_prior": 0.0, "likelihood": "bernoulli", "window_size": @30}"#,
        r#""targets": ["lab"], "features": ["x0", "x1"], "half_life": @50"#,
        ALL,
    ),
    (
        "hoeffding_tree_classifier",
        r#"{"type": "hoeffding_tree_classifier", "classes": ["a", "b"], "grace_period": 15.0, "delta": 0.01}"#,
        r#""targets": ["lab"], "features": ["x0", "x1"]"#,
        ALL,
    ),
    (
        "hoeffding_tree_regressor",
        r#"{"type": "hoeffding_tree_regressor", "grace_period": 15.0, "delta": 0.01}"#,
        r#""targets": ["y", "x1"], "features": ["x0"]"#,
        ALL,
    ),
    (
        "amf_classifier",
        r#"{"type": "amf_classifier", "classes": ["a", "b"], "n_estimators": 3, "seed": 7}"#,
        r#""targets": ["lab"], "features": ["x0", "x1"]"#,
        ALL,
    ),
    (
        "amf_regressor",
        r#"{"type": "amf_regressor", "n_estimators": 3, "seed": 7}"#,
        r#""targets": ["y", "x1"], "features": ["x0"]"#,
        ALL,
    ),
    (
        "hat_classifier",
        r#"{"type": "hat_classifier", "classes": ["a", "b"], "grace_period": 15.0, "delta": 0.01, "seed": 7, "emit_n_replaced": true}"#,
        r#""targets": ["lab"], "features": ["x0", "x1"]"#,
        ALL,
    ),
    (
        "hat_regressor",
        r#"{"type": "hat_regressor", "grace_period": 15.0, "delta": 0.01, "seed": 7, "emit_n_replaced": true}"#,
        r#""targets": ["y", "x1"], "features": ["x0"]"#,
        ALL,
    ),
    (
        "sgt_classifier",
        r#"{"type": "sgt_classifier", "classes": ["a", "b"], "grace_period": 15.0, "delta": 0.01}"#,
        r#""targets": ["lab"], "features": ["x0", "x1"]"#,
        ALL,
    ),
    (
        "sgt_regressor",
        r#"{"type": "sgt_regressor", "grace_period": 15.0, "delta": 0.01}"#,
        r#""targets": ["y", "x1"], "features": ["x0"]"#,
        ALL,
    ),
    (
        "amrules",
        r#"{"type": "amrules", "n_min": 15.0, "delta": 0.01, "emit_n_dropped": true}"#,
        r#""targets": ["y", "x1"], "features": ["x0"]"#,
        ALL,
    ),
    (
        "arf_classifier",
        r#"{"type": "arf_classifier", "classes": ["a", "b"], "n_models": 3, "grace_period": 15.0, "emit_n_replaced": true}"#,
        r#""targets": ["lab"], "features": ["x0", "x1"]"#,
        ALL,
    ),
    (
        "arf_regressor",
        r#"{"type": "arf_regressor", "n_models": 3, "grace_period": 15.0, "emit_n_replaced": true}"#,
        r#""targets": ["y", "x1"], "features": ["x0"]"#,
        ALL,
    ),
    (
        "online_bagging_classifier",
        r#"{"type": "online_bagging_classifier", "classes": ["a", "b"], "base": {"type": "hoeffding_tree_classifier", "grace_period": 15.0}, "method": "adwin", "n_models": 3, "emit_n_replaced": true}"#,
        r#""targets": ["lab"], "features": ["x0", "x1"]"#,
        ALL,
    ),
    (
        "online_bagging_regressor",
        r#"{"type": "online_bagging_regressor", "base": {"type": "ewridge"}, "method": "leveraging", "n_models": 3, "emit_n_replaced": true}"#,
        r#""targets": ["y", "x1"], "features": ["x0"], "half_life": @50"#,
        ALL,
    ),
    (
        "online_boosting_classifier",
        r#"{"type": "online_boosting_classifier", "classes": ["a", "b"], "base": {"type": "ew_class", "precision_prior": 0.001}, "method": "bole", "n_models": 3, "emit_n_replaced": true}"#,
        r#""targets": ["lab"], "features": ["x0", "x1"], "half_life": @50"#,
        ALL,
    ),
    (
        "ew_cov",
        r#"{"type": "ew_cov"}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "half_life": @50"#,
        ALL,
    ),
    (
        "ew_cov_window",
        r#"{"type": "ew_cov", "window_size": @30, "pca": 1}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "half_life": @20, "gap_cap": @50"#,
        ALL,
    ),
    // A lag is written on its leg, `x0@1`, whose `@` the span rule above
    // would read: `\u0040` is the same key to JSON.
    (
        "ewm_moments",
        r#"{"type": "ewm_moments", "emit_se": true, "kind": {"kurt": "standardized"},
            "terms": {"m3": {"x0": 3}, "kurt": {"x0": 4}, "ac": {"x0": 1, "x1\u00401": 1}}}"#,
        r#""targets": [], "features": ["x0", "x1"], "half_life": @50"#,
        UNTIMED,
    ),
    (
        "ewm_moments_timed",
        r#"{"type": "ewm_moments", "kind": "standardized",
            "terms": {"rho": {"x0": 1, "x1\u00401500ms": 1}}}"#,
        r#""targets": [], "features": ["x0", "x1"], "half_life": @50"#,
        &[Clock::Temporal],
    ),
    (
        "ewm_moments_rows",
        r#"{"type": "ewm_moments", "window_rows": 40,
            "terms": {"m2": {"x0": 2}, "ac2": {"x0": 1, "x0\u00402": 1}}}"#,
        r#""targets": [], "features": ["x0", "x1"], "half_life": "inf""#,
        UNTIMED,
    ),
    (
        "ewm_moments_clock",
        r#"{"type": "ewm_moments", "window_size": @20, "bias": false,
            "terms": {"m2": {"x0": 2}, "m4": {"x1": 4}}}"#,
        r#""targets": [], "features": ["x0", "x1"], "half_life": @50"#,
        CLOCKED,
    ),
    (
        "ewridge",
        r#"{"type": "ewridge", "standardize": false, "ridge_scale": "mean", "target_gaps": "own_rows"}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": @50"#,
        ALL,
    ),
    (
        "ewridge_window",
        r#"{"type": "ewridge", "window_size": @30}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": @50, "gap_cap": @20"#,
        ALL,
    ),
    // Every diagnostic, the coefficients on a cadence, a gap past the cap
    // and drift resets: each keeps a memory of its own.
    (
        "ewridge_diagnosed",
        r#"{"type": "ewridge"}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": @40, "gap_cap": @20,
           "emit_sigma": true, "emit_zscore": true, "emit_metrics": true,
           "conformal": 0.9, "resid_quantiles": [0.5, 0.9], "emit_autocorr": true,
           "emit_drift": true, "drift_action": "reset", "drift_threshold": @8,
           "emit_calibration": true, "emit_breaks": true, "emit_robust_se": true,
           "emit_specification": true, "emit_tails": true, "emit_influence": true,
           "emit_feature_health": true, "emit_se_coef": true, "emit_error_inflation": true,
           "emit_clocks": true, "coef_every": @3, "min_weight": 3.0"#,
        ALL,
    ),
    // Each other drift detector, resetting the model on a flag: each
    // counts rows of positive weight, ADWIN its scan cadence and KSWIN its
    // draw among them (PLAN 508). The settings make each flag on this
    // stream (`every_drift_kind_flags_here`); ADWIN watches a slow `sgd`,
    // whose errors fall as it learns, so its window has a change to cut.
    (
        "drift_cusum",
        r#"{"type": "ewridge"}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": @40, "emit_sigma": true,
           "emit_drift": true, "drift_kind": "cusum", "drift_delta": 0.25,
           "drift_threshold": @2, "drift_action": "reset""#,
        ALL,
    ),
    (
        "drift_adwin",
        r#"{"type": "sgd", "loss": "squared", "learning_rate": 0.005, "schedule": "constant", "standardize": false}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": @40,
           "emit_drift": true, "drift_kind": "adwin", "drift_action": "reset",
           "drift_options": {"delta": 0.1, "scan_every_rows": 3, "grace_period": 5, "max_width": 200, "range": 1.0}"#,
        ALL,
    ),
    (
        "drift_adwin_kept",
        r#"{"type": "sgd", "loss": "squared", "learning_rate": 0.005, "schedule": "constant", "standardize": false}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": @40,
           "emit_drift": true, "drift_kind": "adwin",
           "drift_options": {"delta": 0.1, "scan_every_rows": 2, "restart": false, "max_buckets": 2, "range": 1.0}"#,
        ALL,
    ),
    (
        "drift_ddm",
        r#"{"type": "ewridge"}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": @40,
           "emit_drift": true, "drift_kind": "ddm", "drift_action": "reset",
           "drift_options": {"error_above": 0.04, "warm_start": 10, "drift_sigmas": 1.5}"#,
        ALL,
    ),
    (
        "drift_eddm",
        r#"{"type": "ewridge"}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": @40,
           "emit_drift": true, "drift_kind": "eddm", "drift_action": "reset",
           "drift_options": {"error_above": 0.04, "warm_start": 5, "beta": 0.95}"#,
        ALL,
    ),
    (
        "drift_kswin",
        r#"{"type": "ewridge"}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": @40,
           "emit_drift": true, "drift_kind": "kswin", "drift_action": "reset",
           "drift_options": {"alpha": 0.3, "window_rows": 24, "stat_size": 8, "seed": 3}"#,
        ALL,
    ),
    (
        "drift_kswin_kept",
        r#"{"type": "ewridge"}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": @40,
           "emit_drift": true, "drift_kind": "kswin",
           "drift_options": {"alpha": 0.3, "window_rows": 24, "stat_size": 8, "restart": false}"#,
        ALL,
    ),
    (
        "ewridge_grid",
        r#"{"type": "ewridge"}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": [@10, @80],
           "emit_averaged": true, "emit_selected": true, "emit_sigma": true"#,
        ALL,
    ),
    (
        "ewridge_session",
        r#"{"type": "ewridge"}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": @40, "session": "s",
           "session_gap": @2"#,
        ALL,
    ),
    (
        "ewridge_session_reset",
        r#"{"type": "ewridge"}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": @40, "session": "s",
           "session_gap": "reset""#,
        ALL,
    ),
    // A row of weight 0 that begins a session is scored by a fresh instance,
    // the stream's own set aside for it: with everything an instance keeps
    // beside its model, so that whatever is not put back parts the states.
    // On `sz`, whose session goes on after the row: a restart hides the loss.
    (
        "ewridge_session_reset_grid",
        r#"{"type": "ewridge"}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": [@10, @80],
           "emit_averaged": true, "emit_selected": true, "session": "sz",
           "session_gap": "reset""#,
        ALL,
    ),
    (
        "ewridge_session_reset_diagnostics",
        r#"{"type": "ewridge"}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": @40, "session": "sz",
           "session_gap": "reset", "embargo": @3, "gap_cap": @20, "emit_sigma": true,
           "emit_zscore": true, "emit_metrics": true, "emit_autocorr": true,
           "emit_calibration": true, "emit_breaks": true, "emit_specification": true,
           "emit_tails": true, "resid_quantiles": [0.1, 0.9], "conformal": 0.8,
           "conformal_rate": "auto", "emit_conformal_p": true, "emit_drift": true,
           "drift_threshold": @20, "drift_action": "reset""#,
        ALL,
    ),
    (
        "ewridge_session_reset_levels",
        r#"{"type": "ewridge", "window_size": @30}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": @40, "session": "sz",
           "session_gap": "reset", "emit_sigma": true,
           "conformal": [0.5, 0.8], "conformal_symmetric": false, "emit_metrics": true"#,
        ALL,
    ),
    (
        "ewridge_embargo",
        r#"{"type": "ewridge"}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": @40, "gap_cap": @20,
           "embargo": @3, "emit_sigma": true, "conformal": 0.8"#,
        ALL,
    ),
    (
        "ewridge_label_clock",
        r#"{"type": "ewridge"}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": @40, "gap_cap": @20,
           "emit_sigma": true #label"#,
        CLOCKED,
    ),
    (
        "ewridge_step_back",
        r#"{"type": "ewridge"}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": @40,
           "restart_after_step_back": @1 #back"#,
        CLOCKED,
    ),
    (
        "expectile",
        r#"{"type": "expectile", "expectile": 0.8, "refit_rows": 60}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": @50"#,
        ALL,
    ),
    (
        "expectile_rows",
        r#"{"type": "expectile", "expectile": 0.8, "window_rows": 40}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": "inf""#,
        UNTIMED,
    ),
    (
        "expectile_clock",
        r#"{"type": "expectile", "expectile": 0.3, "window_size": @20, "closed": "both"}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": "inf""#,
        ALL,
    ),
    (
        "ftrl",
        r#"{"type": "ftrl", "strict_binary": false, "loss": "logistic"}"#,
        r#""targets": ["yb"], "features": ["x0"], "half_life": @50"#,
        ALL,
    ),
    (
        "dist_fit",
        r#"{"type": "dist_fit", "quantiles": [0.1], "es_levels": [0.05]}"#,
        r#""targets": ["y", "x0"], "features": [], "half_life": @50"#,
        ALL,
    ),
    (
        "garch",
        r#"{"type": "garch", "warm_rows": 50, "forecast_rows": [2, 1]}"#,
        r#""targets": ["yg"], "features": []"#,
        ALL,
    ),
    (
        "garch_span",
        r#"{"type": "garch", "warm_span": @20}"#,
        r#""targets": ["yg"], "features": []"#,
        ALL,
    ),
    // decayed (PLAN 768): the start's forward weights and the running gate
    (
        "garch_decayed",
        r#"{"type": "garch", "warm_rows": 50, "forecast_rows": [2, 1]}"#,
        r#""targets": ["yg"], "features": [], "half_life": @1000"#,
        ALL,
    ),
    (
        "dcc",
        r#"{"type": "dcc", "asymmetric": true, "margins": "none", "warm_rows": 50}"#,
        r#""targets": ["y", "x0"], "features": [], "half_life": @50"#,
        ALL,
    ),
    (
        "dcc_margins",
        r#"{"type": "dcc", "margin_warm_rows": 50, "warm_rows": 50}"#,
        r#""targets": ["y", "x0"], "features": [], "half_life": "inf""#,
        ALL,
    ),
    (
        "dcc_span",
        r#"{"type": "dcc", "margins": "none", "warm_span": @20}"#,
        r#""targets": ["y", "x0"], "features": [], "half_life": @80"#,
        ALL,
    ),
    (
        "pca",
        r#"{"type": "pca", "n_components": 1}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "half_life": @50"#,
        ALL,
    ),
    (
        "pca_oja",
        r#"{"type": "pca", "method": "oja", "n_components": 2}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "half_life": @50"#,
        ALL,
    ),
    (
        "tdigest",
        r#"{"type": "tdigest", "compression": 10, "quantiles": [0.05, 0.25, 0.95]}"#,
        r#""targets": ["y", "x0"], "features": []"#,
        ALL,
    ),
    (
        "tdigest_decayed",
        r#"{"type": "tdigest", "compression": 10, "quantiles": [0.25, 0.75]}"#,
        r#""targets": ["y", "x0"], "features": [], "half_life": @50"#,
        ALL,
    ),
    (
        "ddsketch",
        r#"{"type": "ddsketch", "relative_accuracy": 0.02, "quantiles": [0.05, 0.25, 0.95]}"#,
        r#""targets": ["y", "x0"], "features": []"#,
        ALL,
    ),
    (
        "ddsketch_decayed",
        r#"{"type": "ddsketch", "quantiles": [0.25, 0.75]}"#,
        r#""targets": ["y", "x0"], "features": [], "half_life": @50"#,
        ALL,
    ),
    (
        "ddsketch_rows",
        r#"{"type": "ddsketch", "quantiles": [0.25, 0.75], "window_rows": 30}"#,
        r#""targets": ["y", "x0"], "features": []"#,
        UNTIMED,
    ),
    (
        "isotonic",
        r#"{"type": "isotonic", "out_of_bounds": "clip"}"#,
        r#""targets": ["y", "x1"], "features": ["x0"]"#,
        ALL,
    ),
    (
        "isotonic_decayed",
        r#"{"type": "isotonic", "y_min": -1.0}"#,
        r#""targets": ["y", "x1"], "features": ["x0"], "half_life": @50"#,
        ALL,
    ),
    (
        "isotonic_rows",
        r#"{"type": "isotonic", "window_rows": 30, "increasing": false}"#,
        r#""targets": ["y", "x1"], "features": ["x0"]"#,
        UNTIMED,
    ),
    (
        "isotonic_clock",
        r#"{"type": "isotonic", "window_size": @30, "closed": "both", "out_of_bounds": "clip"}"#,
        r#""targets": ["y", "x1"], "features": ["x0"], "half_life": @50"#,
        ALL,
    ),
    (
        "knn_regressor_rows",
        r#"{"type": "knn_regressor", "window_rows": 30, "weights": "distance"}"#,
        r#""targets": ["y", "x1"], "features": ["x0"]"#,
        UNTIMED,
    ),
    (
        "knn_regressor_clock",
        r#"{"type": "knn_regressor", "window_size": @30, "closed": "both", "n_neighbors": 6, "aggregation": "rbf", "smoothing": 0.01}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": @50"#,
        ALL,
    ),
    (
        "knn_classifier",
        r#"{"type": "knn_classifier", "classes": ["a", "b"], "window_size": @30, "n_neighbors": 3}"#,
        r#""targets": ["lab"], "features": ["x0", "x1"]"#,
        ALL,
    ),
    (
        "multinomial",
        r#"{"type": "multinomial", "classes": ["a", "b"]}"#,
        r#""targets": ["lab"], "features": ["x0", "x1"], "half_life": @50"#,
        ALL,
    ),
    (
        "ordinal",
        r#"{"type": "ordinal", "classes": ["a", "b"], "link": "cloglog"}"#,
        r#""targets": ["lab"], "features": ["x0", "x1"], "half_life": @50"#,
        ALL,
    ),
    (
        "krls",
        r#"{"type": "krls", "max_atoms": 25, "emit_n_atoms": true}"#,
        r#""targets": ["y"], "features": ["x0", "x1"]"#,
        ALL,
    ),
    (
        "krls_decayed",
        r#"{"type": "krls", "kernel": "laplacian", "max_atoms": 25}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": @50"#,
        ALL,
    ),
    (
        "krls_rows",
        r#"{"type": "krls", "window_rows": 20, "emit_n_atoms": true}"#,
        r#""targets": ["y"], "features": ["x0", "x1"]"#,
        UNTIMED,
    ),
    (
        "krls_clock",
        r#"{"type": "krls", "window_size": @20, "closed": "both", "emit_n_atoms": true}"#,
        r#""targets": ["y"], "features": ["x0", "x1"]"#,
        ALL,
    ),
    (
        "dependence_decayed",
        r#"{"type": "dependence", "measures": ["mi"], "bins": 6, "bin_warm_rows": 15}"#,
        r#""targets": ["y", "x1"], "features": ["x0"], "half_life": @50"#,
        ALL,
    ),
    (
        "dependence_rows",
        r#"{"type": "dependence", "measures": ["mi", "mi_mm", "spearman", "kendall", "xi"], "bins": 6, "bin_warm_rows": 12, "window_rows": 30, "rank_every_rows": 3}"#,
        r#""targets": ["y", "x1"], "features": ["x0"]"#,
        UNTIMED,
    ),
    (
        "dependence_clock",
        r#"{"type": "dependence", "measures": ["mi", "spearman", "kendall", "xi"], "bins": 6, "bin_warm_rows": 12, "window_size": @30, "closed": "both", "rank_every": @5}"#,
        r#""targets": ["y", "x1"], "features": ["x0"]"#,
        ALL,
    ),
    (
        "ddsketch_clock",
        r#"{"type": "ddsketch", "quantiles": [0.25, 0.75], "window_size": @30, "closed": "both"}"#,
        r#""targets": ["y", "x0"], "features": []"#,
        ALL,
    ),
    (
        "glm",
        r#"{"type": "glm", "refit_rows": 60}"#,
        r#""targets": ["yb"], "features": ["x0", "x1"], "half_life": @50"#,
        ALL,
    ),
    (
        "gmm",
        r#"{"type": "gmm", "n_components": 1}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "half_life": @50"#,
        ALL,
    ),
    (
        "hawkes_rows",
        r#"{"type": "hawkes", "kernel_decays": [0.5, 2.0], "window_events": 25}"#,
        r#""targets": ["y", "x0"], "features": [], "half_life": "inf""#,
        UNTIMED,
    ),
    (
        "hawkes_clock",
        r#"{"type": "hawkes", "kernel_half_lives": [@1.5, @0.25], "window_size": @20}"#,
        r#""targets": ["y", "x0"], "features": [], "half_life": "inf""#,
        ALL,
    ),
    (
        "hawkes_clock_both",
        r#"{"type": "hawkes", "kernel_half_lives": [@1.5, @0.25], "window_size": @20, "closed": "both"}"#,
        r#""targets": ["y", "x0"], "features": [], "half_life": "inf""#,
        ALL,
    ),
    (
        "hawkes",
        r#"{"type": "hawkes", "kernel_half_lives": [@1.5, @0.25]}"#,
        r#""targets": ["y", "x0"], "features": [], "half_life": @50"#,
        ALL,
    ),
    (
        "hmm",
        r#"{"type": "hmm", "n_components": 2, "covariance_type": "full", "precision_prior": 0.1, "learn": true}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "half_life": @50"#,
        ALL,
    ),
    (
        "hmm_switching",
        r#"{"type": "hmm", "n_components": 2, "precision_prior": 0.1, "targets": ["y"], "order": 2, "switching_variance": true, "warm_rows": 30}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": @50"#,
        ALL,
    ),
    (
        "realized",
        r#"{"type": "realized", "lm_window_rows": 30}"#,
        r#""targets": ["y", "x0"], "features": [], "half_life": @50"#,
        ALL,
    ),
    (
        "realized_rows",
        r#"{"type": "realized", "window_rows": 40}"#,
        r#""targets": ["y", "x0"], "features": [], "half_life": "inf""#,
        UNTIMED,
    ),
    (
        "realized_clock",
        r#"{"type": "realized", "window_size": @20, "lm_window_rows": 12}"#,
        r#""targets": ["y", "x0"], "features": [], "half_life": "inf""#,
        ALL,
    ),
    (
        "realized_clock_both",
        r#"{"type": "realized", "window_size": @20, "closed": "both"}"#,
        r#""targets": ["y", "x0"], "features": [], "half_life": "inf""#,
        ALL,
    ),
    (
        "power_variation",
        r#"{"type": "power_variation", "terms": [{"name": "rv", "powers": [2.0]}, {"name": "bv", "powers": [1.0, 1.0], "normalize": true}, {"name": "lrv", "kernel": "parzen", "bandwidth": 4, "center": true}, {"name": "sub", "powers": [2.0], "scale": 3}]}"#,
        r#""targets": ["y", "x0"], "features": [], "half_life": @50"#,
        ALL,
    ),
    (
        "power_variation_rows",
        r#"{"type": "power_variation", "terms": [{"name": "rv", "powers": [2.0]}, {"name": "bv", "powers": [1.0, 1.0], "normalize": true}, {"name": "lrv", "kernel": "parzen", "bandwidth": 4, "center": true}, {"name": "sub", "powers": [2.0], "scale": 3}], "window_rows": 40}"#,
        r#""targets": ["y", "x0"], "features": [], "half_life": "inf""#,
        UNTIMED,
    ),
    (
        "power_variation_clock",
        r#"{"type": "power_variation", "terms": [{"name": "rv", "powers": [2.0]}, {"name": "bv", "powers": [1.0, 1.0], "normalize": true}, {"name": "lrv", "kernel": "parzen", "bandwidth": 4, "center": true}, {"name": "sub", "powers": [2.0], "scale": 3}], "window_size": @20}"#,
        r#""targets": ["y", "x0"], "features": [], "half_life": "inf""#,
        ALL,
    ),
    (
        "power_variation_clock_both",
        r#"{"type": "power_variation", "terms": [{"name": "rv", "powers": [2.0]}, {"name": "bv", "powers": [1.0, 1.0], "normalize": true}, {"name": "lrv", "kernel": "parzen", "bandwidth": 4, "center": true}, {"name": "sub", "powers": [2.0], "scale": 3}], "window_size": @20, "closed": "both"}"#,
        r#""targets": ["y", "x0"], "features": [], "half_life": "inf""#,
        ALL,
    ),
    (
        "holt",
        r#"{"type": "holt"}"#,
        r#""targets": ["y"], "features": [], "half_life": @50"#,
        ALL,
    ),
    (
        "huber",
        r#"{"type": "huber", "standardize": false}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": @50"#,
        ALL,
    ),
    (
        "kalman",
        r#"{"type": "kalman", "coef_half_life": @50, "share_p": false, "standardize": true}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": @50"#,
        ALL,
    ),
    (
        "kalman_extras",
        r#"{"type": "kalman", "coef_half_life": @50, "obs_var": 0.25, "standardize": false, "coef_prior": [[0.2, 1.5]], "emit_loglik": true, "emit_mahal": true}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": @50"#,
        ALL,
    ),
    (
        "kmeans",
        r#"{"type": "kmeans", "n_clusters": 2}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "half_life": @50"#,
        ALL,
    ),
    (
        "lasso",
        r#"{"type": "lasso", "penalties": [0.1, 0.0], "target_gaps": "own_rows"}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": @50"#,
        ALL,
    ),
    (
        "marginal",
        r#"{"type": "marginal"}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": @50"#,
        ALL,
    ),
    (
        "micro",
        r#"{"type": "micro", "eps": 0.3}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "half_life": @50"#,
        ALL,
    ),
    (
        "pa",
        r#"{"type": "pa", "mode": "pa1"}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": @50"#,
        ALL,
    ),
    (
        "quantile",
        r#"{"type": "quantile", "quantile": 0.5, "standardize": false}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": @50"#,
        ALL,
    ),
    (
        "rcov",
        r#"{"type": "rcov", "kind": "kernel", "kernel": "parzen", "jitter": 2, "psd": true, "block_rows": 100}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "group": "g", "group_close": "monotone", "weight": "wb""#,
        ALL,
    ),
    // Its covariance at each row pairs each return with the one before and
    // counts the clock it covers: a row of weight 0 is no neighbour and
    // leaves its step to the next.
    (
        "rcov_spot",
        r#"{"type": "rcov", "spot_bandwidth": @50}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "weight": "wb""#,
        ALL,
    ),
    (
        "rls",
        r#"{"type": "rls"}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": @50"#,
        ALL,
    ),
    (
        "sgd",
        r#"{"type": "sgd", "loss": "squared", "learning_rate": 0.01, "schedule": "constant", "standardize": false}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": @50"#,
        ALL,
    ),
    (
        "sgd_logistic",
        r#"{"type": "sgd", "loss": "logistic", "learning_rate": 0.01, "schedule": "constant", "standardize": false}"#,
        r#""targets": ["yb"], "features": ["x0"], "half_life": @50"#,
        ALL,
    ),
    (
        "fm",
        r#"{"type": "fm", "n_factors": 3, "seed": 7}"#,
        r#""targets": ["y", "yb"], "features": ["x0", "x1"], "half_life": @50"#,
        ALL,
    ),
    // A start that buffers and fits by Newton's method, then one step a
    // row; limits and an offset read from columns.
    (
        "tobit",
        r#"{"type": "tobit", "left": 0.0}"#,
        r#""targets": ["y"], "features": ["x0", "x1"], "half_life": @50"#,
        ALL,
    ),
    (
        "tobit_columns",
        r#"{"type": "tobit", "left_column": "x1", "right": 3.0, "offset": "x1"}"#,
        r#""targets": ["y"], "features": ["x0"], "half_life": @50"#,
        ALL,
    ),
    (
        "fm_ffm_logistic",
        r#"{"type": "fm", "n_factors": 3, "fields": ["a", "b"], "loss": "logistic", "schedule": "constant", "learning_rate": 0.05}"#,
        r#""targets": ["yb"], "features": ["x0", "x1"], "half_life": @50"#,
        ALL,
    ),
    (
        "bandit_linucb",
        r#"{"type": "bandit", "arms": ["a", "b"], "policy": "linucb", "alpha": 1.0, "ridge": 1.0, "seed": 7}"#,
        r#""targets": ["y", "lab"], "features": ["x0", "x1"], "half_life": @50"#,
        ALL,
    ),
    (
        "bandit_lints",
        r#"{"type": "bandit", "arms": ["a", "b"], "policy": "lints", "alpha": 0.5, "ridge": 1.0, "seed": 7}"#,
        r#""targets": ["y", "lab"], "features": ["x0", "x1"], "half_life": @50"#,
        ALL,
    ),
    (
        "bandit_eps_greedy",
        r#"{"type": "bandit", "arms": ["a", "b"], "policy": "epsilon_greedy", "epsilon": 0.2, "ridge": 1.0, "seed": 7}"#,
        r#""targets": ["y", "lab"], "features": ["x0", "x1"], "half_life": @50"#,
        ALL,
    ),
    (
        "half_space_trees",
        r#"{"type": "half_space_trees", "n_trees": 5, "height": 4, "window_rows": 40, "limits": {"x0": [-2.0, 2.0], "x1": [-2.0, 2.0]}, "seed": 7}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"]"#,
        ALL,
    ),
    (
        "random_cut_forest",
        r#"{"type": "random_cut_forest", "n_trees": 6, "tree_size": 32, "shingle_size": 1, "seed": 7}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "weight": "wb""#,
        ALL,
    ),
    (
        "random_cut_forest_shingle",
        r#"{"type": "random_cut_forest", "n_trees": 6, "tree_size": 32, "shingle_size": 3, "seed": 7}"#,
        r#""targets": ["x0"], "features": ["x0", "x1"], "weight": "wb""#,
        ALL,
    ),
];

const ALL: &[Clock] = &[Clock::Rows, Clock::Number, Clock::Temporal];
const CLOCKED: &[Clock] = &[Clock::Number, Clock::Temporal];
/// `kernel_decays` is a rate per clock unit, which a temporal clock refuses
/// for its duration form, `kernel_half_lives` (`hawkes_clock`).
const UNTIMED: &[Clock] = &[Clock::Rows, Clock::Number];

/// The spec's text on `clock`, weighted by `w` unless it names a weight.
fn spec_text(name: &str, model: &str, rest: &str, clock: Clock) -> String {
    let mut text = format!(r#"{{"name": "{name}", "model": {model}, {rest}"#);
    // A clock needs a `gap_cap`, and the row clock takes none.
    match (clock, text.find(r#", "gap_cap": @"#)) {
        (Clock::Rows, Some(at)) => {
            let end = text[at + 14..]
                .find(|c: char| !(c.is_ascii_digit() || c == '.'))
                .map_or(text.len(), |e| at + 14 + e);
            text.replace_range(at..end, "");
        }
        (Clock::Number | Clock::Temporal | Clock::Irregular, None) => {
            text.push_str(r#", "gap_cap": @100"#)
        }
        _ => {}
    }
    // `@v`: a span of `v` clock units.
    while let Some(at) = text.find('@') {
        let end = text[at + 1..]
            .find(|c: char| !(c.is_ascii_digit() || c == '.'))
            .map_or(text.len(), |e| at + 1 + e);
        let v: f64 = text[at + 1..end].parse().unwrap();
        text.replace_range(at..end, &clock.span(v));
    }
    let label = match clock {
        Clock::Rows => String::new(),
        Clock::Number => r#", "label_clock": "lt""#.into(),
        Clock::Irregular => r#", "label_clock": "ltn""#.into(),
        Clock::Temporal => r#", "label_clock": "lts""#.into(),
    };
    text = text.replace(" #label", &label);
    let back = clock.entry("tb", "tbs");
    let uses_back = text.contains(" #back");
    text = text.replace(" #back", &back);
    if !uses_back {
        text.push_str(&clock.entry("t", "ts"));
    }
    if !text.contains(r#""weight""#) {
        text.push_str(r#", "weight": "w""#);
    }
    text.push('}');
    text
}

fn spec_of(text: &str) -> Spec {
    serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

/// The bank's output over `df` fed in chunks of [`CHUNK`], and its state,
/// decoded.
fn run(spec: &Spec, df: &DataFrame) -> (DataFrame, Value) {
    let lens = vec![CHUNK; df.height().div_ceil(CHUNK)];
    try_run(spec, df, &lens).unwrap_or_else(|e| panic!("{e}"))
}

/// [`run`], in chunks of `lens` rows (the last cut to the frame), or the
/// bank's refusal.
fn try_run(spec: &Spec, df: &DataFrame, lens: &[usize]) -> Result<(DataFrame, Value), String> {
    let mut bank = Bank::new(vec![spec.clone()]).map_err(|e| e.to_string())?;
    let mut parts: Vec<DataFrame> = Vec::new();
    let mut at = 0;
    for &len in lens {
        let len = len.min(df.height() - at);
        if len == 0 {
            continue;
        }
        let cols = bank
            .fit_predict_from(&df.slice(at as i64, len), at)
            .map_err(|e| format!("{}: {e}", spec.name))?;
        parts.push(DataFrame::new(len, cols).unwrap());
        at += len;
    }
    let mut out = parts.remove(0);
    for p in &parts {
        out.vstack_mut(p).unwrap();
    }
    // The spec's struct, one column a field.
    let out = out.unnest([spec.name.as_str()], None).unwrap();
    let bytes = bank.save_bytes().unwrap();
    let state = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    Ok((out, state))
}

/// Every column of `out` by [`cells`], with its name.
fn cells_of(out: &DataFrame) -> Vec<(String, Vec<String>)> {
    out.columns()
        .iter()
        .map(|c| (c.name().to_string(), cells(c)))
        .collect()
}

/// One row of a column as text. A struct row prints its fields' values: its
/// `AnyValue`'s debug form carries the whole `StructArray`, so printing it
/// per row is quadratic in the rows.
fn row_text(s: &Series, i: usize) -> String {
    match s.dtype() {
        DataType::Struct(_) => {
            let fields = s.struct_().unwrap().fields_as_series();
            let parts: Vec<String> = fields
                .iter()
                .map(|f| format!("{}={}", f.name(), row_text(f, i)))
                .collect();
            format!("{{{}}}", parts.join(","))
        }
        _ => format!("{:?}", s.get(i).unwrap()),
    }
}

/// Every value of a column, as bits where it is a number and as text
/// otherwise, so that two columns compare to the bit, nulls included. A
/// reason (`Categorical`) is read by its word: its `AnyValue`'s debug form
/// carries the process-wide mapping's size, which other rows and tests grow
/// between two reads of the same word.
fn cells(c: &Column) -> Vec<String> {
    let s = c.as_materialized_series();
    match s.dtype() {
        DataType::Categorical(..) => s
            .cast(&DataType::String)
            .unwrap()
            .str()
            .unwrap()
            .iter()
            .map(|v| v.map_or("null".into(), |v| format!("{v:?}")))
            .collect(),
        DataType::Float64 => s
            .f64()
            .unwrap()
            .iter()
            .map(|v| v.map_or("null".into(), |v| format!("{:016x}", v.to_bits())))
            .collect(),
        DataType::List(inner) if **inner == DataType::Float64 => (0..s.len())
            .map(|i| s.list().unwrap().get_as_series(i))
            .map(|v| {
                v.map_or("null".into(), |v| {
                    v.f64()
                        .unwrap()
                        .iter()
                        .map(|x| x.map_or("null".into(), |x| format!("{:016x}", x.to_bits())))
                        .collect::<Vec<String>>()
                        .join(",")
                })
            })
            .collect(),
        _ => (0..s.len()).map(|i| row_text(s, i)).collect(),
    }
}

/// The parts of a bank's state that describe the rows fed, which a row of
/// weight 0 is: what `rows_processed`, `rows_zero_weight` and the data
/// summary report (a closed group's among them, with the range of its clock
/// column), and the checksum over them. No model reads them.
const COUNTS: &[&str] = &[
    "rows_seen",
    "rows_fed",
    "summary",
    "clock_min",
    "clock_max",
    "checksum",
];

/// The state with the row counts taken out, wherever they sit.
fn without_counts(v: &Value) -> Value {
    match v {
        Value::Map(m) => Value::Map(
            m.iter()
                .filter(|(k, _)| !k.as_str().is_some_and(|k| COUNTS.contains(&k)))
                .map(|(k, v)| (k.clone(), without_counts(v)))
                .collect(),
        ),
        Value::Array(a) => Value::Array(a.iter().map(without_counts).collect()),
        other => other.clone(),
    }
}

/// The first place two states part, as a path; a double compared by its
/// bits.
fn first_difference(a: &Value, b: &Value, path: &str) -> Option<String> {
    match (a, b) {
        (Value::Map(x), Value::Map(y)) if x.len() == y.len() => {
            x.iter().zip(y).find_map(|((ka, va), (kb, vb))| {
                if ka != kb {
                    return Some(format!("{path}: key {ka} against {kb}"));
                }
                first_difference(va, vb, &format!("{path}.{ka}"))
            })
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => x
            .iter()
            .zip(y)
            .enumerate()
            .find_map(|(i, (v, w))| first_difference(v, w, &format!("{path}[{i}]"))),
        (Value::F64(x), Value::F64(y)) if x.to_bits() == y.to_bits() => None,
        (Value::F32(x), Value::F32(y)) if x.to_bits() == y.to_bits() => None,
        (Value::F64(_), _) | (Value::F32(_), _) => Some(format!("{path}: {a} against {b}")),
        _ if a == b => None,
        _ => Some(format!(
            "{path}: {} against {}",
            short(a.to_string()),
            short(b.to_string())
        )),
    }
}

fn short(s: String) -> String {
    if s.len() > 120 {
        format!("{}...", &s[..120])
    } else {
        s
    }
}

/// What parts between the two streams, by field: the rows of positive
/// weight that differ, and the first of them.
fn parted(with: &DataFrame, weights: &[f64], without: &DataFrame) -> Vec<String> {
    let kept: Vec<usize> = (0..weights.len()).filter(|&i| weights[i] != 0.0).collect();
    let mut found = Vec::new();
    for c in without.columns() {
        let name = c.name().as_str();
        let Ok(other) = with.column(name) else {
            found.push(format!("{name}: missing"));
            continue;
        };
        let (a, b) = (cells(other), cells(c));
        let differ: Vec<usize> = kept
            .iter()
            .enumerate()
            .filter(|(k, i)| a[**i] != b[*k])
            .map(|(k, _)| k)
            .collect();
        if let Some(&k) = differ.first() {
            // The largest move in ulps, where both are numbers.
            let ulps = differ
                .iter()
                .filter_map(|&k| ulps(&a[kept[k]], &b[k]))
                .max()
                .map_or(String::new(), |u| format!(", at most {u} ulps"));
            found.push(format!(
                "{name}: {} rows{ulps}, the first at weighted row {k} (input row {}): {} \
                 against {}",
                differ.len(),
                kept[k],
                a[kept[k]],
                b[k]
            ));
        }
    }
    found
}

/// The doubles between two cells that each hold one number's bits.
fn ulps(a: &str, b: &str) -> Option<u64> {
    let bits = |s: &str| u64::from_str_radix(s, 16).ok().filter(|_| s.len() == 16);
    let order = |b: u64| {
        if b >> 63 == 1 {
            -((b & !(1 << 63)) as i128)
        } else {
            b as i128
        }
    };
    let (x, y) = (bits(a)?, bits(b)?);
    Some(order(x).abs_diff(order(y)) as u64)
}

/// The stream with its zero-weight rows, and without them (`rcov`'s 0/1
/// weight is 0 on the same rows).
fn streams() -> (DataFrame, DataFrame, Vec<f64>) {
    let df = frame();
    let w: Vec<f64> = df
        .column("w")
        .unwrap()
        .f64()
        .unwrap()
        .into_no_null_iter()
        .collect();
    let mask = BooleanChunked::from_iter_values("m".into(), w.iter().map(|&v| v != 0.0));
    let without = df.filter(&mask).unwrap();
    (df, without, w)
}

/// Every kind a bank weights is here: a new kind fails until it joins.
#[test]
fn every_kind_but_the_two_that_take_no_weight_is_here() {
    let mut have: Vec<String> = SPECS
        .iter()
        .map(|(name, model, rest, clocks)| {
            spec_of(&spec_text(name, model, rest, clocks[0]))
                .model
                .kind_name()
                .to_string()
        })
        .chain(["audit", "seqtest"].map(String::from))
        .collect();
    have.sort();
    have.dedup();
    let mut want: Vec<String> = rheon_polars::ModelKind::KINDS
        .iter()
        .map(|k| k.to_string())
        .collect();
    want.sort();
    assert_eq!(have, want);
}

/// The drift detectors' cases above flag on this stream, on every clock,
/// so the comparison reads their resets and restarts, not only their quiet
/// rows.
#[test]
fn every_drift_kind_flags_here() {
    let (with_df, _, _) = streams();
    for (name, model, rest, clocks) in SPECS.iter().filter(|s| s.0.starts_with("drift_")) {
        for clock in clocks.iter().copied() {
            let (out, _) = run(&spec_of(&spec_text(name, model, rest, clock)), &with_df);
            let flags = out
                .column("drift_y")
                .unwrap()
                .bool()
                .unwrap()
                .sum()
                .unwrap_or(0);
            assert!(flags > 0, "{name} on {clock:?}: no flag");
        }
    }
}

/// Where `spec`'s run over the stream with its zero-weight rows parts from
/// its run over the stream without them, on the weighted rows and in the
/// state it leaves; or the bank's refusal.
fn parts(
    spec: &Spec,
    with_df: &DataFrame,
    without_df: &DataFrame,
    weights: &[f64],
) -> Result<Vec<String>, String> {
    // The same chunks: those of the stream without the zero-weight
    // rows end at the same rows of positive weight, so the last such
    // row of each, which carries `coef`, is the same row.
    let ends: Vec<usize> = (0..with_df.height()).step_by(CHUNK).collect();
    let with_lens = vec![CHUNK; ends.len()];
    let without_lens: Vec<usize> = ends
        .iter()
        .map(|&a| {
            let b = (a + CHUNK).min(weights.len());
            weights[a..b].iter().filter(|w| **w != 0.0).count()
        })
        .collect();
    let (with, state_with) = try_run(spec, with_df, &with_lens)?;
    let (without, state_without) = try_run(spec, without_df, &without_lens)?;
    let mut found = parted(&with, weights, &without);
    found.extend(first_difference(
        &without_counts(&state_with),
        &without_counts(&state_without),
        "state",
    ));
    Ok(found)
}

/// Every kind, every clock: the weighted rows' outputs and the final state
/// of the stream with zero-weight rows are those of the stream without them.
/// `RHEON_ZERO_WEIGHT_AUDIT=1` reports every case that parts instead of
/// failing at the first, which is how docs/records/ZERO-WEIGHT-AUDIT.md
/// was written.
#[test]
fn a_zero_weight_row_counts_in_no_clock_on_every_kind() {
    let (with_df, without_df, weights) = streams();
    assert!(weights.iter().filter(|w| **w == 0.0).count() > 40);
    let audit = std::env::var_os("RHEON_ZERO_WEIGHT_AUDIT").is_some();
    let mut failures = Vec::new();
    let mut cases = 0;
    for (name, model, rest, clocks) in SPECS {
        let irregular = clocks.contains(&Clock::Number).then_some(Clock::Irregular);
        for clock in clocks.iter().copied().chain(irregular) {
            let text = spec_text(name, model, rest, clock);
            let spec = spec_of(&text);
            cases += 1;
            let found = match parts(&spec, &with_df, &without_df, &weights) {
                Ok(found) => found,
                Err(e) => {
                    let line = format!("{name} on {clock:?}: refused: {e}");
                    assert!(audit, "{line}");
                    failures.push(line);
                    continue;
                }
            };
            if !found.is_empty() {
                let line = format!("{name} on {clock:?}:\n  {}", found.join("\n  "));
                if !audit {
                    panic!("{line}");
                }
                failures.push(line);
            }
        }
    }
    if audit {
        eprintln!(
            "{} of {cases} cases part:\n{}",
            failures.len(),
            failures.join("\n")
        );
    }
    assert!(failures.is_empty() || audit);
    assert!(cases > 130, "{cases} cases");
}

/// Each `garch` spec starts on `yg` on every clock they run on, so the
/// sweep above compares a fitted variance process with and without the
/// rows of weight 0, not two runs that never start (PLAN 578j, TEST-2).
#[test]
fn the_garch_specs_start_on_every_clock() {
    let (with_df, _, _) = streams();
    for (name, model, rest, clocks) in SPECS.iter().filter(|(n, ..)| n.starts_with("garch")) {
        for &clock in *clocks {
            let spec = spec_of(&spec_text(name, model, rest, clock));
            let (out, _) = run(&spec, &with_df);
            let v = out
                .column("var_yg")
                .unwrap()
                .as_materialized_series()
                .clone();
            let started = v
                .f64()
                .unwrap()
                .iter()
                .flatten()
                .filter(|x| *x > 0.0)
                .count();
            assert!(
                started > 100,
                "{name} on {clock:?}: {started} rows with a variance"
            );
        }
    }
}

/// `dynamic_factor` starts on its panel on every clock, as the `garch` specs
/// do on theirs: the sweep compares fitted factors, not two held starts.
#[test]
fn the_dynamic_factor_spec_starts_on_every_clock() {
    let (with_df, _, _) = streams();
    let (name, model, rest, clocks) = SPECS.iter().find(|(n, ..)| *n == "dynamic_factor").unwrap();
    for &clock in *clocks {
        let spec = spec_of(&spec_text(name, model, rest, clock));
        let (out, _) = run(&spec, &with_df);
        let predicted = N - out.column("pred_f0").unwrap().null_count();
        assert!(predicted > 100, "on {clock:?}: {predicted} rows predicted");
    }
}

/// Every clock works the same way (the user, 2026-11-21: "All clocks should
/// work the same way, if the clock is a time then 5m should work"): each
/// kind on the number clock `t`, in seconds, and on `ts`, the same instants
/// as a `Datetime`, with every span a number on the first and a duration
/// on the second, gives the same outputs to the bit, zero-weight rows and
/// all. The steps are quarter seconds, so both clocks hold them exactly.
#[test]
fn a_number_clock_and_a_temporal_one_agree_on_every_kind() {
    let (df, _, _) = streams();
    let mut failures = Vec::new();
    let mut cases = 0;
    for (name, model, rest, clocks) in SPECS {
        if !(clocks.contains(&Clock::Temporal) && clocks.contains(&Clock::Number)) {
            continue;
        }
        let number = spec_of(&spec_text(name, model, rest, Clock::Number));
        let temporal = spec_of(&spec_text(name, model, rest, Clock::Temporal));
        let (a, _) = run(&number, &df);
        let (b, _) = run(&temporal, &df);
        cases += 1;
        let all: Vec<f64> = vec![1.0; df.height()];
        // The clocks a row shows are the clock column's own values; a grid's
        // fields are named by the span as written, so they are read by
        // place.
        let a = a.drop_many(clock_fields(&a));
        let mut b = b.drop_many(clock_fields(&b));
        b.set_column_names(&a.get_column_names_owned()).unwrap();
        let found = parted(&a, &all, &b);
        if !found.is_empty() {
            failures.push(format!("{name}:\n  {}", found.join("\n  ")));
        }
    }
    assert!(cases > 30, "{cases} cases");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The fields that show a row's clock, which a temporal clock shows as a
/// `Datetime`.
fn clock_fields(df: &DataFrame) -> Vec<String> {
    df.get_column_names()
        .iter()
        .filter(|n| {
            n.ends_with("_clock") || n.ends_with("learned_clock") || n.starts_with("smoothed_for")
        })
        .map(|n| n.to_string())
        .collect()
}

/// A row of weight 0 is scored as `predict` scores the row against the
/// state the rows before it left: on each clock, at every zero row of the
/// stream, the prediction the bank wrote is the one a bank fed the rows
/// before it gives the row by `predict`. Under an `embargo` and under
/// `label_clock` too, where such a row released the held rows its clock had
/// seen out into the live models before it was scored (the user,
/// 2026-11-23: "Score as predict"; review 2026-11-23, STRM-1): it releases
/// none, as `predict` releases none.
#[test]
fn a_zero_weight_row_is_scored_as_predict_scores_it() {
    let (df, _, weights) = streams();
    let cases: [(&str, &[Clock]); 3] =
        [("", ALL), (r#", "embargo": @3"#, ALL), (" #label", CLOCKED)];
    for (clock, extra) in cases
        .iter()
        .flat_map(|(extra, clocks)| clocks.iter().map(move |c| (c, *extra)))
    {
        let spec = spec_of(&spec_text(
            "m",
            r#"{"type": "ewridge"}"#,
            &format!(
                r#""targets": ["y"], "features": ["x0", "x1"], "half_life": @40, "gap_cap": @20,
               "emit_sigma": true{extra}"#
            ),
            *clock,
        ));
        let (out, _) = run(&spec, &df);
        let pred = cells(out.column("pred_y").unwrap());
        let sigma = cells(out.column("sigma_y").unwrap());
        let mut bank = Bank::new(vec![spec.clone()]).unwrap();
        let mut fed = 0;
        let mut checked = 0;
        for i in (0..df.height()).filter(|&i| weights[i] == 0.0) {
            if i > fed {
                bank.fit_predict_from(&df.slice(fed as i64, i - fed), fed)
                    .unwrap();
                fed = i;
            }
            let row = df.slice(i as i64, 1);
            let scored = DataFrame::new(1, bank.predict(&row).unwrap())
                .unwrap()
                .unnest(["m"], None)
                .unwrap();
            assert_eq!(
                cells(scored.column("pred_y").unwrap())[0],
                pred[i],
                "{clock:?}{extra}: row {i}"
            );
            assert_eq!(
                cells(scored.column("sigma_y").unwrap())[0],
                sigma[i],
                "{clock:?}{extra}: row {i}: sigma"
            );
            checked += 1;
        }
        assert!(checked > 40);
    }
}

// --- what a chunk's refusal and a session close read (W9) ---
//
// The property test drew a stream whose rows of weight 0 sat between a step
// back and the row it is measured from. These hold the outcome to every
// cutting of a short stream: the same refusal at the same input row, or the
// same outputs and state.

/// Every cutting of `n` rows worth a look: chunks of each length, and each
/// single cut.
fn cuttings(n: usize) -> Vec<Vec<usize>> {
    let mut all: Vec<Vec<usize>> = (1..=n).map(|k| vec![k; n.div_ceil(k)]).collect();
    all.extend((1..n).map(|cut| vec![cut, n - cut]));
    all
}

/// The outcome of `spec` over `df` under every cutting: they all agree, and
/// this is it.
fn under_every_cutting(spec: &Spec, df: &DataFrame) -> Result<(DataFrame, Value), String> {
    let whole = try_run(spec, df, &[df.height()]);
    for lens in cuttings(df.height()) {
        let cut = try_run(spec, df, &lens);
        match (&whole, &cut) {
            (Err(a), Err(b)) => assert_eq!(a, b, "{lens:?}"),
            (Ok((a, sa)), Ok((b, sb))) => {
                let (a, b) = (
                    a.drop_many(["coef", "support_coef"]),
                    b.drop_many(["coef", "support_coef"]),
                );
                for c in a.columns() {
                    let (x, y) = (cells(c), cells(b.column(c.name()).unwrap()));
                    assert_eq!(x, y, "{lens:?}: {}", c.name());
                }
                assert_eq!(a.width(), b.width(), "{lens:?}");
                assert_eq!(first_difference(sa, sb, ""), None, "{lens:?}");
            }
            _ => panic!("{lens:?}: {:?} against {:?}", whole.is_ok(), cut.is_ok()),
        }
    }
    whole
}

fn small_spec(rest: &str) -> Spec {
    spec_of(&format!(
        r#"{{"name": "m", "model": {{"type": "ewridge"}}, "targets": ["y"], "features": ["x"],
            "clock": "t", "gap_cap": 100.0, "half_life": 5.0, "weight": "w" {rest}}}"#
    ))
}

/// The falsifying stream, cut down: the clock steps 0, 1, 2 and back to -5,
/// the rows at 1 and 2 of weight 0. The step back is 5 from row 1, the last
/// that counts, not 7 from the row before: no more than the minimum, so
/// every cutting refuses at row 4. A null weight skips its row, and a
/// skipped row still moves the clock, so row 1 counts and row 4 steps.
#[test]
fn a_step_back_past_zero_weight_rows_is_measured_from_the_last_row_that_counts() {
    let df = df!(
        "t" => [0.0, 0.0, 1.0, 2.0, -5.0, -5.0],
        "x" => [1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
        "y" => [1.0, 2.0, 1.0, 3.0, 2.0, 1.0],
        "w" => [Some(1.0), None, Some(0.0), Some(0.0), None, Some(1.0)],
    )
    .unwrap();
    let spec = small_spec(r#", "restart_after_step_back": 5.0"#);
    let err = under_every_cutting(&spec, &df).unwrap_err();
    assert!(err.contains("steps back by 5 at row 4 "), "{err}");
    // One unit further back the step is past the minimum, and every
    // cutting restarts the stream there alike.
    let df = df
        .lazy()
        .with_column(
            when(col("t").lt(lit(0.0)))
                .then(lit(-6.0))
                .otherwise(col("t"))
                .alias("t"),
        )
        .collect()
        .unwrap();
    under_every_cutting(&spec, &df).unwrap();
}

/// A step that is not a number of clock units is read from the last row
/// that counts, too: a row of weight 0 at 0 between -1e308 and 1e308 does
/// not halve it. Every cutting refuses at row 2 as a step too large for a
/// float, where one chunk let it through to the step-back check, which
/// named a step of infinity a step back. A row of weight 0 is still scored
/// over its own step, so that step is refused on it (row 1 of the second
/// stream). Since task 657 those clocks are refused as they are read
/// (past `1e100`), at the first such row whatever its weight, and the
/// range's widest steps run.
#[test]
fn a_step_too_large_for_a_float_is_read_past_zero_weight_rows() {
    let spec = small_spec("");
    // Since task 657 a float clock past `1e100` is refused as it is read,
    // the first such row by name, whatever its weight: no two clocks read
    // are further apart than `2e100`, so no step is too large.
    for (t, w, row) in [
        ([-1e308, 0.0, 1e308], [1.0, 0.0, 1.0], 0),
        ([0.0, 1e308, -1e308], [1.0, 0.0, 1.0], 1),
    ] {
        let df = df!("t" => t, "x" => [1.0, 2.0, 3.0], "y" => [1.0, 2.0, 1.0], "w" => w).unwrap();
        let err = under_every_cutting(&spec, &df).unwrap_err();
        assert!(err.contains(&format!("at row {row} ")), "{err}");
        assert!(err.contains("past 1e100 in magnitude"), "{err}");
    }
    // The widest steps inside the range, across a row of weight 0, run.
    for t in [[-1e100, 0.0, 1e100], [-1e100, 1e100, 1e100]] {
        let df =
            df!("t" => t, "x" => [1.0, 2.0, 3.0], "y" => [1.0, 2.0, 1.0], "w" => [1.0, 0.0, 1.0])
                .unwrap();
        under_every_cutting(&spec, &df).unwrap();
    }
}

/// Two groups that each step back: the chunk is refused at the first such
/// row in the input, whichever group's check ran first. The longer group,
/// `b`, steps back at row 7, the shorter, `a`, at row 4 behind its row of
/// weight 0 at row 2, and a cut anywhere before row 7 names row 4, so one
/// chunk does too.
#[test]
fn a_chunk_is_refused_at_its_first_refused_row() {
    let df = df!(
        "g" => ["a", "b", "a", "b", "a", "b", "b", "b"],
        "t" => [0.0, 0.0, 3.0, 1.0, -2.0, 2.0, 3.0, 1.0],
        "x" => [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0],
        "y" => [1.0, 2.0, 1.0, 3.0, 2.0, 1.0, 2.0, 1.0],
        "w" => [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    )
    .unwrap();
    let spec = small_spec(r#", "group": "g", "restart_after_step_back": 5.0"#);
    let err = under_every_cutting(&spec, &df).unwrap_err();
    assert!(err.contains("steps back by 2 at row 4 "), "{err}");
}

/// Under `label_clock`, a label time before its row is refused at its row
/// though the clock steps back later in the chunk: the label check reads
/// the rows before the refused step, where it once read none.
#[test]
fn a_label_refused_before_a_step_back_is_the_one_named() {
    let df = df!(
        "t" => [0.0, 1.0, 2.0, 3.0, 1.0],
        "lt" => [0.5, 0.5, 2.5, 3.5, 1.5],
        "x" => [1.0, 2.0, 3.0, 1.0, 2.0],
        "y" => [1.0, 2.0, 1.0, 3.0, 2.0],
        "w" => [1.0, 1.0, 0.0, 1.0, 1.0],
    )
    .unwrap();
    let spec = small_spec(r#", "label_clock": "lt""#);
    let err = under_every_cutting(&spec, &df).unwrap_err();
    assert!(err.contains("before clock column \"t\" at row 1 "), "{err}");
}

/// Under `group_close = "session"`, a row of weight 0 of another session is
/// no session boundary (hard rule 9: it counts in no session rule): the
/// span goes on past it, and the row after it, of the span's session, is
/// learned on the span's state. It once closed the span twice in one chunk
/// and once where a chunk ended after it, so the closed groups and the
/// group's row count parted with the cutting. A row of weight 0 opens no
/// span either: alone in a new session at a chunk's end, it closes nothing.
#[test]
fn a_zero_weight_row_of_another_session_closes_no_span() {
    let df = df!(
        "g" => [0i64; 7],
        "s" => [0i64, 0, 1, 0, 0, 2, 2],
        "t" => [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "x" => [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0],
        "y" => [1.0, 2.0, 1.0, 3.0, 2.0, 1.0, 2.0],
        "w" => [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0],
    )
    .unwrap();
    let spec = small_spec(r#", "group": "g", "session": "s", "group_close": "session""#);
    let (out, _) = under_every_cutting(&spec, &df).unwrap();
    // Row 3 is learned on the span rows 0 and 1 began: its weight before
    // the row is theirs, decayed, and not a fresh stream's 0.
    let w = out.column("weight_sum").unwrap().f64().unwrap();
    assert!(w.get(3).unwrap() > 1.0, "{out}");
    // Row 5 opens session 2, a fresh span; row 6, of weight 0, ends it.
    assert_eq!(w.get(5), Some(0.0), "{out}");
    let closed = |lens: &[usize]| {
        let mut bank = Bank::new(vec![spec.clone()]).unwrap();
        let mut at = 0;
        for &len in lens {
            let len = len.min(df.height() - at);
            bank.fit_predict_from(&df.slice(at as i64, len), at)
                .unwrap();
            at += len;
        }
        bank.closed_groups(None, true).unwrap()
    };
    let one = closed(&[df.height()]);
    // One span closed, session 0's, at row 5.
    assert_eq!(one.height(), 1, "{one}");
    for lens in cuttings(df.height()) {
        assert!(closed(&lens).equals_missing(&one), "{lens:?}");
    }
}

/// A stream that ends on rows of weight 0 under an `embargo` or
/// `label_clock` saves the state the stream without them saves, the counts
/// of rows fed aside (hard rule 9): such a row released the held rows its
/// clock had seen out into the live models, so the saved state had learned
/// what the stream without it still held (review 2026-11-23, STRM-1; the
/// user, 2026-11-23: "Score as predict"). On every clock that takes each,
/// ending on the run of four rows of weight 0 at 63-66 and on the one at
/// 100-103.
#[test]
fn a_stream_ending_on_zero_weight_rows_saves_what_it_would_without_them() {
    let (df, _, weights) = streams();
    let cases: [(&str, &[Clock]); 2] = [(r#", "embargo": @3"#, ALL), (" #label", CLOCKED)];
    for (clock, extra) in cases
        .iter()
        .flat_map(|(extra, clocks)| clocks.iter().map(move |c| (c, *extra)))
    {
        let spec = spec_of(&spec_text(
            "m",
            r#"{"type": "ewridge"}"#,
            &format!(
                r#""targets": ["y"], "features": ["x0", "x1"], "half_life": @40, "gap_cap": @20,
               "emit_sigma": true{extra}"#
            ),
            *clock,
        ));
        for end in [67usize, 104] {
            assert!(weights[end - 4..end].iter().all(|&w| w == 0.0), "{end}");
            let head = df.slice(0, end);
            let mask = BooleanChunked::from_iter_values(
                "m".into(),
                weights[..end].iter().map(|&v| v != 0.0),
            );
            let (_, with) = run(&spec, &head);
            let (_, without) = run(&spec, &head.filter(&mask).unwrap());
            // `last_row` is the last row the model predicted, a row of weight
            // 0 among them (`ModelBank.last_row`'s rule), and is left out.
            let strip = |v: &Value| without_key(&without_counts(v), "last_row");
            let diff = first_difference(&strip(&with), &strip(&without), "");
            assert!(
                diff.is_none(),
                "{clock:?}{extra}, ending at {end}: {diff:?}"
            );
        }
    }
}

/// `v` with every map entry under `key` taken out, wherever it sits.
fn without_key(v: &Value, key: &str) -> Value {
    match v {
        Value::Map(m) => Value::Map(
            m.iter()
                .filter(|(k, _)| k.as_str() != Some(key))
                .map(|(k, v)| (k.clone(), without_key(v, key)))
                .collect(),
        ),
        Value::Array(a) => Value::Array(a.iter().map(|v| without_key(v, key)).collect()),
        other => other.clone(),
    }
}

/// The fields laid out like `coef`, placed by the chunk's end or their
/// cadence and not by the row.
const AFTER_THE_UPDATE: &[&str] = &[
    "coef",
    "support_coef",
    "se_coef",
    "se_coef_hc0",
    "se_coef_hc1",
    "se_coef_hc2",
    "se_coef_hc3",
    "se_coef_hac",
];

/// Review 584, P4a-1 and P4a-13: a row of weight 0 is scored as `predict`
/// scores it on every kind, field for field: the rows about the gap past
/// every cap (259 to 261, a gap `predict` reads with the lags cleared) and
/// at each session change (every 40 rows, where a session spec blends or
/// starts fresh) among them. The zero-weight path had three of `predict`'s
/// four classes and cleared no lag ring, so a lag model scored the row
/// after a capped gap from lags `predict` and the next weighted row both
/// drop.
#[test]
#[ignore = "extended: every kind and clock through predict at every zero row"]
fn every_kinds_zero_weight_row_is_scored_as_predict_scores_it() {
    let (df, _, weights) = streams();
    let zeros: Vec<usize> = (1..df.height()).filter(|&i| weights[i] == 0.0).collect();
    let mut failures = Vec::new();
    for (name, model, rest, clocks) in SPECS {
        for clock in *clocks {
            // A kind on both the number clock and the temporal one writes the
            // same outputs to the bit on each (the test beside, `a_number_
            // clock_and_a_temporal_one_agree_on_every_kind`), so the temporal
            // clock is left to the kinds that have no number clock.
            if *clock == Clock::Temporal && clocks.contains(&Clock::Number) {
                continue;
            }
            let spec = spec_of(&spec_text(name, model, rest, *clock));
            // A delay releases held rows on the stream's own rows, which
            // `predict` never does; the existing test holds that case.
            if spec.learns_late().is_some() {
                continue;
            }
            let (out, _) = run(&spec, &df);
            let mut bank = Bank::new(vec![spec.clone()]).unwrap();
            let mut fed = 0;
            for &i in &zeros {
                if i > fed {
                    bank.fit_predict_from(&df.slice(fed as i64, i - fed), fed)
                        .unwrap();
                    fed = i;
                }
                // A group's first row (`g` steps every 50 rows) is one the
                // bank has not seen, which `predict` reads as no group at
                // all, where a learning stream starts the group.
                if spec.group.is_some() && i % 50 == 0 {
                    continue;
                }
                let row = df.slice(i as i64, 1);
                let scored = DataFrame::new(1, bank.predict(&row).unwrap())
                    .unwrap()
                    .unnest([spec.name.as_str()], None)
                    .unwrap();
                for col in scored.columns() {
                    let field = col.name().as_str();
                    // `coef` and its kin are placed by the chunk's end or
                    // their cadence, not by the row (rule 3's one exception).
                    // `kalman`'s likelihood and distance read the row's
                    // weight, under which a row of weight 0 has none;
                    // `predict` reads no weight column.
                    if field.ends_with("_clock")
                        || field.starts_with("drift")
                        || field.starts_with("loglik_")
                        || field.starts_with("mahal_")
                        || AFTER_THE_UPDATE
                            .iter()
                            .any(|c| field == *c || field.starts_with(&format!("{c}@")))
                    {
                        continue;
                    }
                    let Ok(written) = out.column(field) else {
                        continue;
                    };
                    let (got, want) = (cells(col)[0].clone(), cells(written)[i].clone());
                    if got != want {
                        failures.push(format!(
                            "{name} {clock:?} row {i} {field}: predict {got}, fit_predict {want}"
                        ));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Hard rule 9's cut is at exactly 0, so a test stands on both sides of it
/// (review 584, X1-11 and X1-12). One row, row 50, at weight 0 and at the
/// least weight above 0 a stream takes, `WEIGHT_FLOOR` (`1e-100`; task 657),
/// beside the stream without it. At 0 the other
/// rows read as the stream without row 50 does, to the bit, on a row clock
/// and on a clock of time. Above 0, however little, row 50 is a row. On the
/// row clock it takes a step: row 52 reads the history before row 50
/// decayed by one step more than at 0 (`weight_sum`), and row 51 reads row
/// 50's target as its first lag (`ar`). On a clock of time it takes no
/// step of its own: the decay over its two steps is the decay over their
/// sum, so row 52 reads as at 0 within rounding. Below the floor, at the
/// smallest positive double, the weight is missing, as one past `1e100`
/// is: the stream at `5e-324` is the stream at `2e100`, to the bit, and
/// row 50's own outputs are null.
#[test]
fn rule_9s_cut_is_at_exactly_zero() {
    const AT: usize = 50;
    let n = 120;
    let mut r = lcg(29);
    let (mut x0, mut y) = (Vec::with_capacity(n), Vec::with_capacity(n));
    let mut prev = 0.0;
    for _ in 0..n {
        let x = r();
        prev = 0.6 * prev + x + 0.1 * r();
        x0.push(x);
        y.push(prev);
    }
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let weighted = |w_at: f64| {
        let w: Vec<f64> = (0..n).map(|i| if i == AT { w_at } else { 1.0 }).collect();
        df!("t" => t.clone(), "x0" => x0.clone(), "y" => y.clone(), "w" => w).unwrap()
    };
    let (zero, tiny) = (weighted(0.0), weighted(rheon_core::WEIGHT_FLOOR));
    let mask = BooleanChunked::from_iter_values("m".into(), (0..n).map(|i| i != AT));
    let without = zero.filter(&mask).unwrap();
    let weights: Vec<f64> = (0..n).map(|i| if i == AT { 0.0 } else { 1.0 }).collect();
    let f = |out: &DataFrame, field: &str, i: usize| {
        out.column(field).unwrap().f64().unwrap().get(i).unwrap()
    };
    let lam = 0.5f64.powf(1.0 / 10.0);
    // One chunk each, so `coef`, placed at a chunk's end, is on the same row.
    let run = |spec: &Spec, df: &DataFrame| try_run(spec, df, &[df.height()]).unwrap();
    for (clock, entry) in [
        ("rows", ""),
        ("number", r#", "clock": "t", "gap_cap": 100"#),
    ] {
        let ridge = spec_of(&format!(
            r#"{{"name": "r", "model": {{"type": "ewridge"}}, "targets": ["y"], "features": ["x0"], "half_life": 10, "weight": "w"{entry}}}"#
        ));
        let ar = spec_of(&format!(
            r#"{{"name": "a", "model": {{"type": "ar", "lags": [1], "ridge": 0.01}}, "targets": ["y"], "features": ["x0"], "half_life": 10, "weight": "w"{entry}}}"#
        ));
        for spec in [&ridge, &ar] {
            let (at_zero, _) = run(spec, &zero);
            let (gone, _) = run(spec, &without);
            let parts = parted(&at_zero, &weights, &gone);
            assert!(
                parts.is_empty(),
                "{} on {clock}, weight 0: {parts:?}",
                spec.name
            );
        }
        for spec in [&ridge, &ar] {
            let (below, below_state) = run(spec, &weighted(f64::from_bits(1)));
            let (past, past_state) = run(spec, &weighted(2e100));
            assert_eq!(
                cells_of(&below),
                cells_of(&past),
                "{} on {clock}: a weight below the floor is not one past the bound",
                spec.name
            );
            // By their text, which shows each float by its value and
            // takes a NaN for itself, where `Value`'s `==` does not.
            assert_eq!(
                format!("{below_state:?}"),
                format!("{past_state:?}"),
                "{} on {clock}: the states part",
                spec.name
            );
            let pred = below.column("pred_y").unwrap().f64().unwrap().get(AT);
            assert_eq!(
                pred, None,
                "{} on {clock}: row 50 was not skipped",
                spec.name
            );
        }
        let (at_zero, _) = run(&ridge, &zero);
        let (at_tiny, _) = run(&ridge, &tiny);
        let (w0, wt) = (
            f(&at_zero, "weight_sum", AT + 2),
            f(&at_tiny, "weight_sum", AT + 2),
        );
        let want = if clock == "rows" {
            // At 0, row 52 reads `λ·S + w₅₁`, with `S` what row 51 reads;
            // above 0, `λ²·S + w₅₁`.
            w0 - lam * (1.0 - lam) * f(&at_zero, "weight_sum", AT + 1)
        } else {
            w0
        };
        assert!(
            (wt - want).abs() <= 1e-12 * want,
            "ewridge on {clock}, the smallest weight: row 52's weight_sum {wt}, want {want} (at 0: {w0})"
        );
        if clock == "rows" {
            assert!(
                (wt - w0).abs() > 1e-3 * w0,
                "a row of the smallest weight took no step"
            );
        }
        let (at_zero, _) = run(&ar, &zero);
        let (at_tiny, _) = run(&ar, &tiny);
        let (p0, pt) = (f(&at_zero, "pred_y", AT + 1), f(&at_tiny, "pred_y", AT + 1));
        if clock == "rows" {
            assert!(
                (p0 - pt).abs() > 1e-6,
                "ar on rows: row 51 predicts {pt} with row 50 at the smallest weight and {p0} \
                 at 0, so row 50 took no lag slot"
            );
        }
    }
}

/// A bandit draws an arm for each row, the rows held unlearned ahead of it
/// counted. A row of weight 0 that begins a session under `session_gap =
/// "reset"` is a fresh stream's first row, which has none ahead: it drew past
/// the rows the closed session held, so its arm was not the one `predict` and
/// a fresh bank draw.
#[test]
fn a_weight_zero_row_that_begins_a_session_draws_a_fresh_banks_arm() {
    let n = 12;
    let df = df!(
        "x" => (0..n).map(|i| (i as f64).sin()).collect::<Vec<_>>(),
        "y" => (0..n).map(|i| (i as f64).cos()).collect::<Vec<_>>(),
        "a" => (0..n).map(|i| if i % 2 == 0 { "a" } else { "b" }).collect::<Vec<_>>(),
        "t" => (0..n).map(f64::from).collect::<Vec<_>>(),
        "s" => (0..n).map(|i| i64::from(i == n - 1)).collect::<Vec<_>>(),
        "w" => (0..n).map(|i| f64::from(i < n - 1)).collect::<Vec<_>>(),
    )
    .unwrap();
    let (before, row) = (df.slice(0, n as usize - 1), df.slice(i64::from(n) - 1, 1));
    let arm = |cols: Vec<Column>| {
        let out = DataFrame::new(1, cols)
            .unwrap()
            .unnest(["m"], None)
            .unwrap();
        cells(out.column("arm").unwrap())[0].clone()
    };
    let mut arms = std::collections::BTreeSet::new();
    for seed in 0..20 {
        let spec = spec_of(&format!(
            r#"{{"name": "m", "model": {{"type": "bandit", "arms": ["a", "b"],
                "policy": "epsilon_greedy", "epsilon": 1.0, "ridge": 1.0, "seed": {seed}}},
                "targets": ["y", "a"], "features": ["x"], "half_life": 50.0, "clock": "t",
                "gap_cap": 100.0, "session": "s", "session_gap": "reset", "weight": "w",
                "embargo": 4.0}}"#
        ));
        let bank = || Bank::new(vec![spec.clone()]).unwrap();
        let mut held = bank();
        held.fit_predict(&before).unwrap();
        let predicted = arm(held.predict(&row).unwrap());
        let drawn = arm(held.fit_predict(&row).unwrap());
        let fresh = arm(bank().fit_predict(&row).unwrap());
        let whole = bank().fit_predict(&df).unwrap();
        let whole = arm(whole.iter().map(|c| c.slice(i64::from(n) - 1, 1)).collect());
        assert_eq!(drawn, fresh, "seed {seed}: a fresh bank's");
        assert_eq!(drawn, predicted, "seed {seed}: predict's");
        assert_eq!(drawn, whole, "seed {seed}: in one chunk");
        arms.insert(drawn);
    }
    assert_eq!(arms.len(), 2, "both arms drawn");
}

/// [`frame`] with values far outside their columns' ranges: on the rows of
/// weight 0, and on a scatter of weighted ones.
fn wild_streams() -> (DataFrame, DataFrame, Vec<f64>) {
    let (mut df, _, w) = streams();
    for (at, name) in ["x0", "x1", "y", "f0", "f1", "f2"].iter().enumerate() {
        let col = df.column(name).unwrap().f64().unwrap().clone();
        let wild: Vec<Option<f64>> = col
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let by = match (w[i] == 0.0, i % 53 == 11 + at) {
                    (true, _) => 1e9,
                    (_, true) => 1e3,
                    _ => 1.0,
                };
                v.map(|v| v * by)
            })
            .collect();
        df.replace(name, Column::new((*name).into(), wild)).unwrap();
    }
    let mask = BooleanChunked::from_iter_values("m".into(), w.iter().map(|&v| v != 0.0));
    let without = df.filter(&mask).unwrap();
    (df, without, w)
}

/// The rows a state's outlier ranges count, both parts'.
fn reduced_rows(v: &Value) -> u64 {
    match v {
        Value::Map(m) => m
            .iter()
            .map(|(k, x)| match k.as_str() {
                Some("by_feature" | "by_target") => x["rows"].as_u64().expect("a count of rows"),
                _ => reduced_rows(x),
            })
            .sum(),
        Value::Array(a) => a.iter().map(reduced_rows).sum(),
        _ => 0,
    }
}

/// `spec` with `outlier_threshold` at 3, judging what its kind takes; `None`
/// where the kind takes no part.
fn judged(spec: &Spec) -> Option<Spec> {
    let mut spec = spec.clone();
    spec.outlier_threshold = Some(3.0);
    if Bank::new(vec![spec.clone()]).is_err() {
        spec.outlier_features = false;
    }
    Bank::new(vec![spec.clone()]).is_ok().then_some(spec)
}

/// With `outlier_threshold` on, a row of weight 0 whose values are wild
/// moves no range, no count and no fit; and one chunk, or rows of one, two
/// and three hundred, give what chunks of [`CHUNK`] give, the state
/// included. On every kind with a part, on every clock.
#[test]
fn a_wild_row_of_weight_zero_moves_nothing_while_outliers_are_judged() {
    let (with_df, without_df, weights) = wild_streams();
    let mut kinds = std::collections::BTreeSet::new();
    let mut failures = Vec::new();
    for (name, model, rest, clocks) in SPECS {
        for clock in clocks.iter().copied() {
            let text = spec_text(name, model, rest, clock);
            let Some(spec) = judged(&spec_of(&text)) else {
                continue;
            };
            kinds.insert(spec.model.kind_name());
            let mut found =
                parts(&spec, &with_df, &without_df, &weights).unwrap_or_else(|e| panic!("{e}"));
            let (a, state_a) = run(&spec, &with_df);
            let (b, state_b) = try_run(&spec, &with_df, &[1, 2, 300, N]).unwrap();
            // `coef` and what rides with it are on a chunk's last row.
            for ((col, x), (_, y)) in cells_of(&a).iter().zip(&cells_of(&b)) {
                if !col.contains("coef") && x != y {
                    found.push(format!("chunks: {col}"));
                }
            }
            found.extend(first_difference(&state_a, &state_b, "chunks"));
            if reduced_rows(&state_a) == 0 {
                found.push("no row learned at less than its weight".into());
            }
            if !found.is_empty() {
                failures.push(format!("{name} on {clock:?}:\n  {}", found.join("\n  ")));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(kinds.len() > 30, "{kinds:?}");
}
