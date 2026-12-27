//! Primary prediction slots vs trailing forecast and factor slots:
//! - Residual, spread, drift, conformal, check, and held-prediction arrays
//!   track only `0..n_preds`, never trailing forecast/factor slots.
//! - Per-target `min_weight` and `max_error_inflation` gates withhold each
//!   target's own trailing forecast slots (`holt`, `kalman`), while
//!   `dynamic_factor` gates its joint panel factors on `step.n_eff < min_floor`.
//! - Pre-76 persisted states with trailing forecast/factor diagnostic entries
//!   trim cleanly on load, while schema-76 states with oversized vectors are
//!   refused.
//! - Row-counted k-NN windows under `label_clock` key and evict rows by
//!   feature-time stamp end-to-end.

use super::*;
use crate::Bank;
use crate::spec::Spec;
use polars::prelude::*;

fn f64_col(st: &StructChunked, name: &str) -> Vec<Option<f64>> {
    st.field_by_name(name)
        .unwrap_or_else(|e| panic!("missing field {name}: {e}"))
        .f64()
        .unwrap()
        .iter()
        .collect()
}

fn bool_col(st: &StructChunked, name: &str) -> Vec<Option<bool>> {
    st.field_by_name(name)
        .unwrap_or_else(|e| panic!("missing field {name}: {e}"))
        .bool()
        .unwrap()
        .iter()
        .collect()
}

/// 1-target `holt` and `kalman` with `forecast_spans` + `drift_action = "reset"`
/// on a noiseless linear trend never trigger a false drift reset and match
/// `pred`, `resid`, `sigma`, and `weight_sum` identically against the same
/// spec without `forecast_spans`. A real step break still triggers a clean
/// `Instance::reset` (including `Checks` sized to `n_preds`).
#[test]
fn forecast_spans_with_drift_reset_never_false_reset_on_linear_trend() {
    let n = 80usize;
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let x: Vec<f64> = (0..n).map(|i| (i % 7) as f64 * 0.5).collect();
    let y: Vec<f64> = t.iter().map(|&ti| 10.0 + 0.5 * ti).collect();
    let y_lin: Vec<f64> = x.iter().map(|&xi| 10.0 + 2.0 * xi).collect();
    let df_holt = df!("t" => &t, "y" => &y).unwrap();
    let df_kal = df!("t" => &t, "x" => &x, "y" => &y_lin).unwrap();

    for (model_plain, model_fcast, features, df) in [
        (
            r#"{"type": "holt"}"#,
            r#"{"type": "holt", "forecast_spans": [100.0]}"#,
            "[]",
            &df_holt,
        ),
        (
            r#"{"type": "kalman", "q": [1e-4, 1e-4], "obs_var": 1e-2}"#,
            r#"{"type": "kalman", "q": [1e-4, 1e-4], "obs_var": 1e-2, "forecast_spans": [100.0]}"#,
            r#"["x"]"#,
            &df_kal,
        ),
    ] {
        for (detector, extra_drift) in [
            ("adwin", ""),
            ("cusum", r#", "drift_threshold": 5.0"#),
            ("page_hinkley", r#", "drift_threshold": 20.0"#),
        ] {
            let mk = |model: &str| -> Spec {
                serde_json::from_str(&format!(
                    r#"{{"name": "m", "model": {model}, "targets": ["y"], "features": {features},
                        "clock": "t", "gap_cap": 10.0, "half_life": 20.0, "min_weight": 0.0,
                        "emit_sigma": true, "emit_drift": true, "drift_kind": "{detector}",
                        "drift_action": "reset"{extra_drift}}}"#
                ))
                .unwrap()
            };
            let mut b_plain = Bank::new(vec![mk(model_plain)]).unwrap();
            let mut b_fcast = Bank::new(vec![mk(model_fcast)]).unwrap();
            let o_plain = b_plain.fit_predict(df).unwrap()[0]
                .struct_()
                .unwrap()
                .clone();
            let o_fcast = b_fcast.fit_predict(df).unwrap()[0]
                .struct_()
                .unwrap()
                .clone();

            // Zero drift flags on the noiseless linear trend.
            let flags = bool_col(&o_fcast, "drift_y");
            assert!(
                flags.iter().all(|&f| f != Some(true)),
                "{model_fcast} {detector}: unexpected drift flag"
            );
            for col in ["pred_y", "resid_y", "sigma_y", "weight_sum"] {
                let a = o_plain.field_by_name(col).unwrap();
                let b = o_fcast.field_by_name(col).unwrap();
                assert!(
                    a.equals_missing(&b),
                    "{model_fcast} {detector} col {col} diverged"
                );
            }
            // Persisted diagnostic vectors hold 1 primary slot, not 1 + forecast_slots.
            let fresh_stream = Stream::new(&mk(model_fcast)).unwrap();
            assert_eq!(fresh_stream.persisted.resid_var[0].len(), 1);
            assert_eq!(fresh_stream.persisted.drift[0].len(), 1);
        }
    }

    // Forced step break triggers `Instance::reset` cleanly with `emit_breaks = true`
    // and keeps `Checks::breaks` sized to `n_preds == 1`.
    let mut y_step = y.clone();
    for v in &mut y_step[40..] {
        *v += 500.0;
    }
    let df_step = df!("t" => &t, "y" => &y_step).unwrap();
    let spec_step: Spec = serde_json::from_str(
        r#"{"name": "m", "model": {"type": "holt", "forecast_spans": [100.0]},
            "targets": ["y"], "features": [], "clock": "t", "gap_cap": 10.0,
            "half_life": 10.0, "min_weight": 0.0, "emit_drift": true,
            "drift_kind": "cusum", "drift_threshold": 5.0,
            "drift_action": "reset", "emit_breaks": true}"#,
    )
    .unwrap();
    let mut b_step = Bank::new(vec![spec_step]).unwrap();
    let o_step = b_step.fit_predict(&df_step).unwrap()[0]
        .struct_()
        .unwrap()
        .clone();
    let flags = bool_col(&o_step, "drift_y");
    assert!(
        flags[40..].contains(&Some(true)),
        "expected step break to trigger drift reset"
    );
}

/// Multi-target `holt` (`forecast_spans = [1, 2, 3]` -> 6 forecast slots per
/// target) and `kalman` (`forecast_spans = [1, 2]` -> 6 forecast slots per
/// target):
/// - `resid_y0` and `resid_y1` match `y - pred` exactly (zero cross-target
///   corruption).
/// - Per-target `min_weight` withholds only the unready target's primary
///   prediction AND its 6 trailing forecast slots.
/// - Per-target `max_error_inflation` on `kalman` withholds only the inflated
///   target's primary prediction AND its 6 trailing forecast slots.
#[test]
fn multi_target_holt_and_kalman_residuals_and_per_target_gates() {
    let n = 30usize;
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let x: Vec<f64> = (0..n).map(|i| (i % 5) as f64 - 2.0).collect();
    // Row 0 has y0 = None so both targets are below min_weight on row 1;
    // y1 stays None for rows 0..12 so rows 4..12 have y0 open and y1 withheld.
    let y0: Vec<Option<f64>> = (0..n)
        .map(|i| (i >= 1).then_some(10.0 + 2.0 * i as f64))
        .collect();
    let y1: Vec<Option<f64>> = (0..n)
        .map(|i| (i >= 12).then_some(1000.0 - 3.0 * i as f64))
        .collect();
    let df = df!("t" => &t, "x" => &x, "y0" => &y0, "y1" => &y1).unwrap();

    // Multi-target holt with 3 horizons (fcast_per_target = 2 * 3 = 6).
    let holt_spec: Spec = serde_json::from_str(
        r#"{"name": "h", "model": {"type": "holt", "forecast_spans": [1.0, 2.0, 3.0]},
            "targets": ["y0", "y1"], "features": [], "clock": "t", "gap_cap": 10.0,
            "half_life": 20.0, "min_weight": [2.0, 2.0],
            "emit_sigma": true, "emit_zscore": true, "emit_metrics": ["mae"],
            "conformal": 0.9, "emit_conformal_p": true, "emit_breaks": true}"#,
    )
    .unwrap();
    let mut bh = Bank::new(vec![holt_spec]).unwrap();
    let oh = bh.fit_predict(&df).unwrap()[0].struct_().unwrap().clone();

    let py0 = f64_col(&oh, "pred_y0");
    let py1 = f64_col(&oh, "pred_y1");
    let ry0 = f64_col(&oh, "resid_y0");
    let ry1 = f64_col(&oh, "resid_y1");
    let fy0 = [
        f64_col(&oh, "forecast_h1_y0"),
        f64_col(&oh, "forecast_h2_y0"),
        f64_col(&oh, "forecast_h3_y0"),
        f64_col(&oh, "forecast_sum_h1_y0"),
        f64_col(&oh, "forecast_sum_h2_y0"),
        f64_col(&oh, "forecast_sum_h3_y0"),
    ];
    let fy1 = [
        f64_col(&oh, "forecast_h1_y1"),
        f64_col(&oh, "forecast_h2_y1"),
        f64_col(&oh, "forecast_h3_y1"),
        f64_col(&oh, "forecast_sum_h1_y1"),
        f64_col(&oh, "forecast_sum_h2_y1"),
        f64_col(&oh, "forecast_sum_h3_y1"),
    ];

    // Row 1: target 0 has weight 0 < 2.0 -> primary and all 6 forecast slots withheld.
    assert!(py0[1].is_none());
    for (k, col) in fy0.iter().enumerate() {
        assert!(col[1].is_none(), "holt row 1 y0 fcast {k} must be null");
    }
    // Rows 5..14: y0 open (all 6 forecasts finite), y1 withheld (primary + all 6 null).
    // Crucially, row 13 follows y1's first observation at row 12 (0 < target_n_eff[1] < 2.0),
    // so `Holt` emits finite forecasts for y1 that `stream.rs` must wipe.
    for row in 5..14 {
        assert!(py0[row].is_some(), "holt row {row} pred_y0 must be open");
        for (k, col) in fy0.iter().enumerate() {
            assert!(
                col[row].is_some(),
                "holt row {row} y0 fcast {k} must be open"
            );
        }
        assert!(
            py1[row].is_none(),
            "holt row {row} pred_y1 must be withheld"
        );
        for (k, col) in fy1.iter().enumerate() {
            assert!(
                col[row].is_none(),
                "holt row {row} y1 fcast {k} must be withheld"
            );
        }
    }
    // Symmetric tj = 0 check with 0 < target_n_eff[0] < min_weight[0] while tj = 1 is open:
    // y0 has 1 observation (row 0) so `Holt` emits finite forecasts for y0 on row 3.
    let holt_tj0_spec: Spec = serde_json::from_str(
        r#"{"name": "h0", "model": {"type": "holt", "forecast_spans": [1.0, 2.0, 3.0]},
            "targets": ["y0", "y1"], "features": [], "clock": "t", "gap_cap": 10.0,
            "half_life": 20.0, "min_weight": [4.0, 2.0]}"#,
    )
    .unwrap();
    let df_tj0 = df!(
        "t" => [0.0, 1.0, 2.0, 3.0, 4.0],
        "x" => [0.0, 1.0, -1.0, 0.5, -0.5],
        "y0" => [Some(10.0), None, None, None, None],
        "y1" => [Some(50.0), Some(51.0), Some(52.0), Some(53.0), Some(54.0)],
    )
    .unwrap();
    let mut bh0 = Bank::new(vec![holt_tj0_spec]).unwrap();
    let oh0 = bh0.fit_predict(&df_tj0).unwrap()[0]
        .struct_()
        .unwrap()
        .clone();
    assert!(f64_col(&oh0, "pred_y0")[3].is_none());
    assert!(f64_col(&oh0, "pred_y1")[3].is_some());
    for name in [
        "forecast_h1_y0",
        "forecast_h2_y0",
        "forecast_h3_y0",
        "forecast_sum_h1_y0",
        "forecast_sum_h2_y0",
        "forecast_sum_h3_y0",
    ] {
        assert!(
            f64_col(&oh0, name)[3].is_none(),
            "holt tj=0 {name} must be wiped"
        );
    }
    for name in [
        "forecast_h1_y1",
        "forecast_h2_y1",
        "forecast_h3_y1",
        "forecast_sum_h1_y1",
        "forecast_sum_h2_y1",
        "forecast_sum_h3_y1",
    ] {
        assert!(
            f64_col(&oh0, name)[3].is_some(),
            "holt tj=0 {name} must stay open"
        );
    }
    // Rows 16..n: both open, exact residuals (no cross-target y0 - pred_y1).
    for row in 16..n {
        let p0 = py0[row].unwrap();
        let p1 = py1[row].unwrap();
        assert!((ry0[row].unwrap() - (y0[row].unwrap() - p0)).abs() < 1e-12);
        assert!((ry1[row].unwrap() - (y1[row].unwrap() - p1)).abs() < 1e-12);
        for col in &fy1 {
            assert!(col[row].is_some());
        }
    }

    // Multi-target kalman with 2 horizons (fcast_per_target = 3 * 2 = 6).
    let kal_spec: Spec = serde_json::from_str(
        r#"{"name": "k", "model": {"type": "kalman", "q": [0.05, 0.05], "obs_var": 0.5,
            "forecast_spans": [1.0, 2.0]},
            "targets": ["y0", "y1"], "features": ["x"], "clock": "t", "gap_cap": 10.0,
            "half_life": "inf", "min_weight": [2.0, 2.0], "max_error_inflation": "inf"}"#,
    )
    .unwrap();
    let mut bk = Bank::new(vec![kal_spec]).unwrap();
    let ok = bk.fit_predict(&df).unwrap()[0].struct_().unwrap().clone();
    let kpy0 = f64_col(&ok, "pred_y0");
    let kpy1 = f64_col(&ok, "pred_y1");
    let kry0 = f64_col(&ok, "resid_y0");
    let kry1 = f64_col(&ok, "resid_y1");
    let kfy0 = [
        f64_col(&ok, "forecast_h1_y0"),
        f64_col(&ok, "forecast_h2_y0"),
        f64_col(&ok, "forecast_sum_h1_y0"),
        f64_col(&ok, "forecast_sum_h2_y0"),
        f64_col(&ok, "forecast_var_h1_y0"),
        f64_col(&ok, "forecast_var_h2_y0"),
    ];
    let kfy1 = [
        f64_col(&ok, "forecast_h1_y1"),
        f64_col(&ok, "forecast_h2_y1"),
        f64_col(&ok, "forecast_sum_h1_y1"),
        f64_col(&ok, "forecast_sum_h2_y1"),
        f64_col(&ok, "forecast_var_h1_y1"),
        f64_col(&ok, "forecast_var_h2_y1"),
    ];
    assert!(kpy0[1].is_none());
    for (k, col) in kfy0.iter().enumerate() {
        assert!(col[1].is_none(), "kalman row 1 y0 fcast {k} must be null");
    }
    // Rows 5..14 include row 13 where y1 has 1 observation (finite forecasts from Kalman).
    for row in 5..14 {
        assert!(kpy0[row].is_some());
        for (k, col) in kfy0.iter().enumerate() {
            assert!(
                col[row].is_some(),
                "kalman row {row} y0 fcast {k} must be open"
            );
        }
        assert!(kpy1[row].is_none());
        for (k, col) in kfy1.iter().enumerate() {
            assert!(
                col[row].is_none(),
                "kalman row {row} y1 fcast {k} must be withheld"
            );
        }
    }
    for row in 16..n {
        assert!((kry0[row].unwrap() - (y0[row].unwrap() - kpy0[row].unwrap())).abs() < 1e-12);
        assert!((kry1[row].unwrap() - (y1[row].unwrap() - kpy1[row].unwrap())).abs() < 1e-12);
    }

    // Per-target `max_error_inflation` on 2-target kalman with forecast_spans=[1, 2]:
    // With p0=10.0 and 2 parameters [1, x], after 1 observation of a target (row 13,
    // one step after its first observation at row 12), `Kalman::write_forecasts`
    // emits FINITE forecasts while `error_inflation[slot] > 1.5`, so `stream.rs`
    // must wipe all 6 trailing forecast slots for the inflated target alone.
    let infl_spec: Spec = serde_json::from_str(
        r#"{"name": "ki", "model": {"type": "kalman", "p0": 10.0, "q": [0.01, 0.01], "obs_var": 1.0,
            "forecast_spans": [1.0, 2.0]},
            "targets": ["y0", "y1"], "features": ["x"], "clock": "t", "gap_cap": 10.0,
            "half_life": "inf", "min_weight": 0.0, "max_error_inflation": 1.5,
            "emit_error_inflation": true}"#,
    )
    .unwrap();
    // Case A: row 13 has y1 observed once (finite Kalman forecast, inflation > 1.5 -> wiped)
    // while y0 has 12 observations (inflation < 1.5 -> open). Tests slot = 1.
    let mut bi_a = Bank::new(vec![infl_spec.clone()]).unwrap();
    let oi_a = bi_a.fit_predict(&df).unwrap()[0].struct_().unwrap().clone();
    let a_p0 = f64_col(&oi_a, "pred_y0");
    let a_p1 = f64_col(&oi_a, "pred_y1");
    let a_infl0 = f64_col(&oi_a, "error_inflation_y0");
    let a_infl1 = f64_col(&oi_a, "error_inflation_y1");
    let a_f0_all = [
        f64_col(&oi_a, "forecast_h1_y0"),
        f64_col(&oi_a, "forecast_h2_y0"),
        f64_col(&oi_a, "forecast_sum_h1_y0"),
        f64_col(&oi_a, "forecast_sum_h2_y0"),
        f64_col(&oi_a, "forecast_var_h1_y0"),
        f64_col(&oi_a, "forecast_var_h2_y0"),
    ];
    let a_f1_all = [
        f64_col(&oi_a, "forecast_h1_y1"),
        f64_col(&oi_a, "forecast_h2_y1"),
        f64_col(&oi_a, "forecast_sum_h1_y1"),
        f64_col(&oi_a, "forecast_sum_h2_y1"),
        f64_col(&oi_a, "forecast_var_h1_y1"),
        f64_col(&oi_a, "forecast_var_h2_y1"),
    ];
    assert!(a_infl0[13].unwrap() < 1.5);
    assert!(a_infl1[13].unwrap().is_finite() && a_infl1[13].unwrap() > 1.5);
    assert!(a_p0[13].is_some());
    for (k, col) in a_f0_all.iter().enumerate() {
        assert!(
            col[13].is_some(),
            "inflation case A y0 fcast {k} must stay open"
        );
    }
    assert!(a_p1[13].is_none());
    for (k, col) in a_f1_all.iter().enumerate() {
        assert!(
            col[13].is_none(),
            "inflation case A row 13 y1 fcast {k} must be wiped"
        );
    }

    // Case B: swap y0 and y1 so row 13 has y0 observed once (finite Kalman forecast,
    // inflation > 1.5 -> wiped) while y1 has 12 observations (open). Tests slot = 0.
    let df_swap = df!("t" => &t, "x" => &x, "y0" => &y1, "y1" => &y0).unwrap();
    let mut bi_b = Bank::new(vec![infl_spec]).unwrap();
    let oi_b = bi_b.fit_predict(&df_swap).unwrap()[0]
        .struct_()
        .unwrap()
        .clone();
    let b_p0 = f64_col(&oi_b, "pred_y0");
    let b_p1 = f64_col(&oi_b, "pred_y1");
    let b_infl0 = f64_col(&oi_b, "error_inflation_y0");
    let b_infl1 = f64_col(&oi_b, "error_inflation_y1");
    let b_f1_all = [
        f64_col(&oi_b, "forecast_h1_y1"),
        f64_col(&oi_b, "forecast_h2_y1"),
        f64_col(&oi_b, "forecast_sum_h1_y1"),
        f64_col(&oi_b, "forecast_sum_h2_y1"),
        f64_col(&oi_b, "forecast_var_h1_y1"),
        f64_col(&oi_b, "forecast_var_h2_y1"),
    ];
    let b_f0_all = [
        f64_col(&oi_b, "forecast_h1_y0"),
        f64_col(&oi_b, "forecast_h2_y0"),
        f64_col(&oi_b, "forecast_sum_h1_y0"),
        f64_col(&oi_b, "forecast_sum_h2_y0"),
        f64_col(&oi_b, "forecast_var_h1_y0"),
        f64_col(&oi_b, "forecast_var_h2_y0"),
    ];
    assert!(b_infl1[13].unwrap() < 1.5);
    assert!(b_infl0[13].unwrap().is_finite() && b_infl0[13].unwrap() > 1.5);
    assert!(b_p1[13].is_some());
    for (k, col) in b_f1_all.iter().enumerate() {
        assert!(
            col[13].is_some(),
            "inflation case B y1 fcast {k} must stay open"
        );
    }
    assert!(b_p0[13].is_none());
    for (k, col) in b_f0_all.iter().enumerate() {
        assert!(
            col[13].is_none(),
            "inflation case B row 13 y0 fcast {k} must be wiped"
        );
    }
}

/// Multi-target `dynamic_factor` (`n_factors = 1, smooth_lag = 2`):
/// - Residuals match `y0 - pred_y0` and `y1 - pred_y1` (no cross-target shift).
/// - Trailing factor/smoothed_factor slots gate on `step.n_eff < min_floor`
///   (joint panel weight), NOT single-target weight: withheld at `n_eff < 2.0`,
///   open at the exact boundary `n_eff == 2.0` even when `y1` is still null,
///   and `smoothed_for` is emitted once smoothed factors are finite even while
///   `y1` is withheld.
#[test]
fn dynamic_factor_residuals_and_joint_panel_min_weight_gating() {
    let n = 12usize;
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let y0: Vec<Option<f64>> = (0..n).map(|i| Some(1.0 + 0.3 * i as f64)).collect();
    // y1 is absent on rows 0..7 so rows 2..7 have step.n_eff >= 2.0 while target_n_eff[1] == 0.
    let y1: Vec<Option<f64>> = (0..n)
        .map(|i| (i >= 7).then_some(50.0 - 0.5 * i as f64))
        .collect();
    let df = df!("t" => &t, "y0" => &y0, "y1" => &y1).unwrap();

    // 2 series, 1 factor, factor_order 1 -> 2 loadings + 2 intercepts + 2 obs vars + 1 AR = 7 params.
    let spec: Spec = serde_json::from_str(
        r#"{"name": "dfm", "model": {"type": "dynamic_factor", "n_factors": 1,
            "smooth_lag": 2, "params": [0.8, -0.5, 0.1, 0.2, 0.3, 0.4, 0.6]},
            "targets": ["y0", "y1"], "features": [], "clock": "t", "gap_cap": 10.0,
            "min_weight": [2.0, 2.0], "emit_sigma": true}"#,
    )
    .unwrap();
    let mut bank = Bank::new(vec![spec]).unwrap();
    let out = bank.fit_predict(&df).unwrap()[0].struct_().unwrap().clone();

    let py0 = f64_col(&out, "pred_y0");
    let py1 = f64_col(&out, "pred_y1");
    let ry0 = f64_col(&out, "resid_y0");
    let ry1 = f64_col(&out, "resid_y1");
    let fac = f64_col(&out, "factor0");
    let sm_fac = f64_col(&out, "smoothed_factor0");
    let sm_for = f64_col(&out, "smoothed_for");

    // Rows 0..2: step.n_eff < 2.0 -> primary preds, factor0, smoothed_factor0, smoothed_for all null.
    for row in 0..2 {
        assert!(py0[row].is_none());
        assert!(py1[row].is_none());
        assert!(fac[row].is_none(), "row {row} factor0 must be withheld");
        assert!(sm_fac[row].is_none());
        assert!(sm_for[row].is_none());
    }
    // Row 2: exact boundary step.n_eff == 2.0 == min_floor!
    // y0 is open, factor0 + smoothed_factor0 + smoothed_for are open even though y1 is null!
    assert!(py0[2].is_some());
    assert!(py1[2].is_none());
    assert!(
        fac[2].is_some(),
        "row 2 exact min_floor boundary must open factor0"
    );
    assert!(sm_fac[2].is_some(), "row 2 smoothed_factor0 must open");
    assert_eq!(
        sm_for[2],
        Some(0.0),
        "row 2 smoothed_for must be emitted even with y1 withheld"
    );
    // Rows 3..7: y0 + joint factors remain open while y1 stays withheld.
    for row in 3..7 {
        assert!(py0[row].is_some());
        assert!(py1[row].is_none());
        assert!(fac[row].is_some());
        assert!(sm_fac[row].is_some());
        assert_eq!(sm_for[row], Some((row - 2) as f64));
    }
    // Rows 9..n: both targets open -> exact per-target residuals.
    for row in 9..n {
        assert!((ry0[row].unwrap() - (y0[row].unwrap() - py0[row].unwrap())).abs() < 1e-12);
        assert!((ry1[row].unwrap() - (y1[row].unwrap() - py1[row].unwrap())).abs() < 1e-12);
    }
}

/// Under `embargo` + `min_weight` (both plain and with multi-level conformal),
/// `holt` with `forecast_spans` packs and unpacks only the `n_preds` primary
/// slots in `score_pred` and matches the non-forecast run identically.
#[test]
fn holt_forecast_spans_under_embargo_matches_non_forecast_diagnostics() {
    let n = 40usize;
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let y0: Vec<f64> = (0..n)
        .map(|i| 5.0 + 0.4 * i as f64 + (i % 3) as f64 * 0.2)
        .collect();
    let y1: Vec<f64> = (0..n)
        .map(|i| 50.0 - 0.3 * i as f64 - (i % 4) as f64 * 0.1)
        .collect();
    let df = df!("t" => &t, "y0" => &y0, "y1" => &y1).unwrap();

    for extra in ["", r#", "conformal": [0.5, 0.8, 0.9]"#] {
        let mk = |fcast: &str| -> Spec {
            serde_json::from_str(&format!(
                r#"{{"name": "e", "model": {{"type": "holt"{fcast}}},
                    "targets": ["y0", "y1"], "features": [], "clock": "t", "gap_cap": 10.0,
                    "half_life": 15.0, "min_weight": 3.0, "embargo": 2.0,
                    "emit_sigma": true{extra}}}"#
            ))
            .unwrap()
        };
        let mut b0 = Bank::new(vec![mk("")]).unwrap();
        let mut b1 = Bank::new(vec![mk(r#", "forecast_spans": [1.0, 5.0]"#)]).unwrap();
        let o0 = b0.fit_predict(&df).unwrap()[0].struct_().unwrap().clone();
        let o1 = b1.fit_predict(&df).unwrap()[0].struct_().unwrap().clone();
        for col in [
            "pred_y0", "pred_y1", "resid_y0", "resid_y1", "sigma_y0", "sigma_y1",
        ] {
            assert!(
                o0.field_by_name(col)
                    .unwrap()
                    .equals_missing(&o1.field_by_name(col).unwrap()),
                "embargo col {col} diverged ({extra})"
            );
        }
    }
}

/// Direct unit tests for `restore_slots::trim_pre76_forecast_slots` covering
/// every `Persisted` vector, every `Checks` vector, `score_pred` (both
/// `multi == 0` and 3-level `conformal_multi` with trailing parts), guard
/// boundaries, and end-to-end schema-75 accept vs schema-76 refusal.
#[test]
fn trim_pre76_forecast_slots_covers_all_vecs_score_pred_and_schema_boundary() {
    let n_preds = 2usize;
    let fcast = 3usize;
    let n_slots = n_preds + fcast; // 5

    let drift_spec: Spec = serde_json::from_str(
        r#"{"name": "d", "model": {"type": "holt"}, "targets": ["y"], "features": [],
            "half_life": 10.0, "emit_drift": true}"#,
    )
    .unwrap();
    let empty_persisted = || -> Persisted {
        let mut p = Stream::new(&drift_spec).unwrap().persisted;
        p.resid_var.clear();
        p.resid_w.clear();
        p.drift.clear();
        p
    };
    let drift_proto = drift_spec.drift_detector().unwrap();
    let slot_cm = ConformalSlot::new(&[0.5, 0.8, 0.9], 0.05, true).unwrap(); // 3 levels -> multi = 6

    let all_checks_spec = |with_white: bool| -> Spec {
        serde_json::from_str(&format!(
            r#"{{"name": "c", "model": {{"type": "ewridge", "ridge": 0.1}},
                "targets": ["y0", "y1"], "features": ["x"], "half_life": 20.0,
                "emit_calibration": true, "emit_breaks": true, "emit_robust_se": true,
                "emit_specification": true, "emit_tails": true, "emit_influence": true,
                "emit_arch_lm": true, "emit_white": {with_white},
                "emit_spiegelhalter": true, "emit_cooks_distance": true}}"#
        ))
        .unwrap()
    };
    let cov_spec: Spec = serde_json::from_str(
        r#"{"name": "q", "model": {"type": "quantile", "quantile": 0.5},
            "targets": ["y0", "y1"], "features": ["x"], "half_life": 20.0,
            "emit_calibration": true}"#,
    )
    .unwrap();
    let mk_checks = |n: usize, with_white: bool| -> Checks {
        let mut c = Checks::new(&all_checks_spec(with_white), n);
        c.coverage = Checks::new(&cov_spec, n).coverage;
        c
    };
    let fresh = Persisted {
        resid_var: vec![vec![0.0; n_preds]],
        resid_w: vec![vec![0.0; n_preds]],
        drift: vec![vec![drift_proto.clone(); n_preds]],
        resid_q: vec![vec![EwQuantile::new(&[0.5]).unwrap(); n_preds]],
        autocorr: vec![vec![EwAutoCorr::new(1).unwrap(); n_preds]],
        metrics: vec![vec![SlotMetrics::new(); n_preds]],
        scores: vec![vec![SlotScores::new(true, &[], false); n_preds]],
        interval_scores: vec![vec![SlotIntervalScores::new(&[0.9], true, true); n_preds]],
        conformal: vec![vec![Conformal::new(0.9, 0.05).unwrap(); n_preds]],
        conformal_multi: vec![vec![slot_cm.clone(); n_preds]],
        conformal_p: vec![vec![
            ConformalPRing::new(
                rheon_core::ConformalPWindow::Rows(10),
                100
            );
            n_preds
        ]],
        selection: Some(Box::new(vec![vec![selection::Score::default(); n_preds]])),
        checks: vec![mk_checks(n_preds, false)],
        ..empty_persisted()
    };

    // Build a pre-76 `Persisted` with `n_slots = 5` entries per diagnostic vec,
    // plus a `score_pred` containing:
    // - valid multi-level record: (1 + 6 + 1) * 5 = 40 floats
    // - short damaged record: 6 * 5 = 30 floats (< (1+6)*5 = 35 -> must NOT be trimmed)
    // - short damaged record: 12 floats (not multiple of 5 -> must NOT be trimmed)
    // - bad length 41 (> 35, not multiple of 5 -> must NOT be trimmed)
    // - empty record: 0 floats (must NOT panic or trim)
    let mut valid_rec = Vec::new();
    // Part 0: pred (5 slots: primary [10, 11], trailing [90, 91, 92])
    valid_rec.extend_from_slice(&[10.0, 11.0, 90.0, 91.0, 92.0]);
    // Part 1..7: conformal_multi slot-major (5 slots * 6 values = 30 floats; primary are first 12)
    for s in 0..n_slots {
        for k in 0..6 {
            valid_rec.push((s * 10 + k) as f64);
        }
    }
    // Trailing part (e.g. ungated, 5 slots: primary [200, 201], trailing [990, 991, 992])
    valid_rec.extend_from_slice(&[200.0, 201.0, 990.0, 991.0, 992.0]);
    assert_eq!(valid_rec.len(), 40);

    let short_30 = vec![1.0; 30];
    let bad_12 = vec![2.0; 12];
    let bad_41 = vec![3.0; 41];
    let empty_0: Vec<f64> = Vec::new();

    // Note: `white` is disabled in `fresh` (target == 0), so put `fcast` damaged entries
    // in `saved.checks[0].white` and verify `trim_vec` leaves them untouched!
    let mut saved_checks = mk_checks(n_slots, false);
    saved_checks.white = mk_checks(fcast, true).white;

    let mut saved = Persisted {
        resid_var: vec![vec![1.0; n_slots]],
        resid_w: vec![vec![1.0; n_slots]],
        drift: vec![vec![drift_proto; n_slots]],
        resid_q: vec![vec![EwQuantile::new(&[0.5]).unwrap(); n_slots]],
        autocorr: vec![vec![EwAutoCorr::new(1).unwrap(); n_slots]],
        metrics: vec![vec![SlotMetrics::new(); n_slots]],
        scores: vec![vec![SlotScores::new(true, &[], false); n_slots]],
        interval_scores: vec![vec![SlotIntervalScores::new(&[0.9], true, true); n_slots]],
        conformal: vec![vec![Conformal::new(0.9, 0.05).unwrap(); n_slots]],
        conformal_multi: vec![vec![slot_cm; n_slots]],
        conformal_p: vec![vec![
            ConformalPRing::new(
                rheon_core::ConformalPWindow::Rows(10),
                100
            );
            n_slots
        ]],
        selection: Some(Box::new(vec![vec![selection::Score::default(); n_slots]])),
        checks: vec![saved_checks],
        score_pred: vec![HeldPreds::from(VecDeque::from(vec![
            valid_rec,
            short_30.clone(),
            bad_12.clone(),
            bad_41.clone(),
            empty_0.clone(),
        ]))],
        // Pre-76 `last_row.dfbetas`: k_total = 3 -> 3 * n_slots (15) trims to 3 * n_preds (6),
        // while a non-multiple length (7) is untouched.
        last_row: Some(LastRow {
            dfbetas: vec![Some(vec![1.0; 15]), Some(vec![2.0; 7]), None],
            ..LastRow::default()
        }),
        ..empty_persisted()
    };

    restore_slots::trim_pre76_forecast_slots(&mut saved, &fresh, n_slots, fcast);

    assert_eq!(saved.resid_var[0].len(), n_preds);
    assert_eq!(
        saved.last_row.as_ref().unwrap().dfbetas,
        vec![Some(vec![1.0; 6]), Some(vec![2.0; 7]), None]
    );
    assert_eq!(saved.resid_w[0].len(), n_preds);
    assert_eq!(saved.drift[0].len(), n_preds);
    assert_eq!(saved.resid_q[0].len(), n_preds);
    assert_eq!(saved.autocorr[0].len(), n_preds);
    assert_eq!(saved.metrics[0].len(), n_preds);
    assert_eq!(saved.scores[0].len(), n_preds);
    assert_eq!(saved.interval_scores[0].len(), n_preds);
    assert_eq!(saved.conformal[0].len(), n_preds);
    assert_eq!(saved.conformal_multi[0].len(), n_preds);
    assert_eq!(saved.conformal_p[0].len(), n_preds);
    assert_eq!(saved.selection.as_ref().unwrap()[0].len(), n_preds);
    let c = &saved.checks[0];
    assert_eq!(c.calibration.len(), n_preds);
    assert_eq!(c.coverage.len(), n_preds);
    assert_eq!(c.breaks.len(), n_preds);
    assert_eq!(c.sandwich.len(), n_preds);
    assert_eq!(c.specification.len(), n_preds);
    assert_eq!(c.tails.len(), n_preds);
    assert_eq!(c.influence.len(), n_preds);
    assert_eq!(c.arch_lm.len(), n_preds);
    assert_eq!(c.spiegelhalter.len(), n_preds);
    assert_eq!(c.influence_w.len(), n_preds);
    // Disabled check (`target == 0`) with `fcast` damaged items must NOT be truncated!
    assert_eq!(c.white.len(), fcast);

    let recs = saved.score_pred[0].take_records();
    // Expected trimmed multi-level record: [10, 11] + slot0(0..6) + slot1(10..16) + [200, 201]
    let mut want = vec![10.0, 11.0];
    for s in 0..n_preds {
        for k in 0..6 {
            want.push((s * 10 + k) as f64);
        }
    }
    want.extend_from_slice(&[200.0, 201.0]);
    assert_eq!(recs[0], want);
    assert_eq!(recs[1], short_30);
    assert_eq!(recs[2], bad_12);
    assert_eq!(recs[3], bad_41);
    assert_eq!(recs[4], empty_0);

    // Also test `multi == 0` (2 parts: pred + ungated -> 10 floats trimmed to 4)
    // and mismatched outer length guard (`saved.len() != fresh.len()`).
    let fresh_plain = Persisted {
        resid_var: vec![vec![0.0; n_preds]],
        checks: vec![mk_checks(n_preds, true)],
        ..empty_persisted()
    };
    let mut saved_plain = Persisted {
        resid_var: vec![vec![1.0; n_slots], vec![1.0; n_slots]], // outer len 2 != 1
        checks: vec![mk_checks(n_slots, true), mk_checks(n_slots, true)], // outer len 2 != 1
        score_pred: vec![HeldPreds::from(VecDeque::from(vec![vec![
            1.0, 2.0, 9.0, 9.0, 9.0, 3.0, 4.0, 8.0, 8.0, 8.0,
        ]]))],
        ..empty_persisted()
    };
    restore_slots::trim_pre76_forecast_slots(&mut saved_plain, &fresh_plain, n_slots, fcast);
    // Mismatched outer lengths must NOT be trimmed.
    assert_eq!(saved_plain.resid_var[0].len(), n_slots);
    assert_eq!(saved_plain.checks[0].white.len(), n_slots);
    // `multi == 0` score_pred trimmed to `[1, 2, 3, 4]`.
    assert_eq!(
        saved_plain.score_pred[0].take_records()[0],
        vec![1.0, 2.0, 3.0, 4.0]
    );

    // End-to-end schema boundary test: oversized `resid_var` loads under
    // `schema_version = 75` and is REFUSED under `schema_version = 76`.
    let holt_spec: Spec = serde_json::from_str(
        r#"{"name": "h", "model": {"type": "holt", "forecast_spans": [5.0]},
            "targets": ["y"], "features": [], "clock": "t", "gap_cap": 10.0,
            "half_life": 10.0, "min_weight": 0.0}"#,
    )
    .unwrap();
    let stream = Stream::new(&holt_spec).unwrap();
    let mut state = stream.save();
    // Pad `resid_var` and `resid_w` from 1 primary slot to 3 (`1 + 2` forecast slots).
    state.persisted.resid_var[0].extend([0.0, 0.0]);
    state.persisted.resid_w[0].extend([0.0, 0.0]);

    // Under schema 76, oversized vectors are damaged and MUST be refused.
    assert!(
        Stream::restore_owned_for(&holt_spec, 0, state.clone()).is_err(),
        "schema 76 must refuse oversized diagnostic vectors"
    );

    // Under schema 75, pre-76 trimming accepts and restores cleanly.
    state.models[0].schema_version = 75;
    let loaded = Stream::restore_owned_for(&holt_spec, 0, state).unwrap();
    assert_eq!(loaded.persisted.resid_var[0].len(), 1);
    assert_eq!(loaded.persisted.resid_w[0].len(), 1);
}

/// End-to-end `Bank` regression for k-NN `window_rows` + `label_clock` and
/// `window_size` + `label_clock`: late-maturing Row B (`t=6, tl=15`) neither
/// evicts newer Row C (`t=14, tl=14`) in `window_rows = 1`, nor moves a clock
/// window's frontier backwards for subsequent `Bank::predict`.
#[test]
fn knn_label_clock_orders_window_rows_and_preserves_clock_window_frontier() {
    let df_reg = df!(
        "t" => [5.0, 6.0, 14.0, 16.0],
        "tl" => [5.0, 15.0, 14.0, 16.0],
        "x" => [0.0, 0.0, 0.0, 0.0],
        "y" => [10.0, 20.0, 30.0, 40.0],
    )
    .unwrap();
    let spec_rows: Spec = serde_json::from_str(
        r#"{"name": "kr", "model": {"type": "knn_regressor", "n_neighbors": 1,
            "window_rows": 1, "scale": [1.0]},
            "targets": ["y"], "features": ["x"], "clock": "t",
            "label_clock": "tl", "gap_cap": 100.0, "min_weight": 0.0}"#,
    )
    .unwrap();
    let mut br = Bank::new(vec![spec_rows]).unwrap();
    let or = br.fit_predict(&df_reg).unwrap()[0]
        .struct_()
        .unwrap()
        .clone();
    let pr = f64_col(&or, "pred_y");
    // Row 3 (t=16) sees Row C (t=14, y=30), NOT late-maturing Row B (t=6, y=20).
    assert_eq!(pr[3], Some(30.0));

    let df_clf = df!(
        "t" => [5.0, 6.0, 14.0, 16.0],
        "tl" => [5.0, 15.0, 14.0, 16.0],
        "x" => [0.0, 0.0, 0.0, 0.0],
        "y" => ["a", "b", "c", "a"],
    )
    .unwrap();
    let spec_clf: Spec = serde_json::from_str(
        r#"{"name": "kc", "model": {"type": "knn_classifier", "n_neighbors": 1,
            "classes": ["a", "b", "c"], "window_rows": 1, "scale": [1.0]},
            "targets": ["y"], "features": ["x"], "clock": "t",
            "label_clock": "tl", "gap_cap": 100.0, "min_weight": 0.0}"#,
    )
    .unwrap();
    let mut bc = Bank::new(vec![spec_clf]).unwrap();
    let oc = bc.fit_predict(&df_clf).unwrap()[0]
        .struct_()
        .unwrap()
        .clone();
    assert_eq!(f64_col(&oc, "p_c")[3], Some(1.0));
    assert_eq!(f64_col(&oc, "p_b")[3], Some(0.0));

    // Clock-window k-NN: after Row B (t=6, tl=15) releases behind Row C (t=14, tl=14),
    // live `bank.predict` at t=16 (without `tl`!) expires Row B (width 10, (6, 16]).
    let df_win = df!(
        "t" => [6.0, 14.0, 15.0],
        "tl" => [15.0, 14.0, 20.0],
        "x" => [0.0, 10.0, 5.0],
        "y" => [20.0, 30.0, 40.0],
    )
    .unwrap();
    let spec_win: Spec = serde_json::from_str(
        r#"{"name": "kw", "model": {"type": "knn_regressor", "n_neighbors": 1,
            "window_size": 10.0, "scale": [1.0]},
            "targets": ["y"], "features": ["x"], "clock": "t",
            "label_clock": "tl", "gap_cap": 100.0, "min_weight": 0.0}"#,
    )
    .unwrap();
    let mut bw = Bank::new(vec![spec_win]).unwrap();
    bw.fit_predict(&df_win).unwrap();
    let live = df!("t" => [16.0], "x" => [0.0]).unwrap();
    let ol = bw.predict(&live).unwrap()[0].struct_().unwrap().clone();
    assert_eq!(f64_col(&ol, "pred_y")[0], Some(30.0));

    // Unstamped `window_rows` k-NN (no `label_clock`) keeps `ring.stamp` empty
    // for both regressor and classifier (zero extra state bytes).
    for (spec_json, df) in [
        (
            r#"{"name": "ur", "model": {"type": "knn_regressor", "n_neighbors": 1,
                "window_rows": 4, "scale": [1.0]},
                "targets": ["y"], "features": ["x"], "clock": "t",
                "gap_cap": 100.0, "min_weight": 0.0}"#,
            df!("t" => [1.0, 2.0], "x" => [0.0, 1.0], "y" => [10.0, 20.0]).unwrap(),
        ),
        (
            r#"{"name": "uc", "model": {"type": "knn_classifier", "n_neighbors": 1,
                "classes": ["a", "b"], "window_rows": 4, "scale": [1.0]},
                "targets": ["y"], "features": ["x"], "clock": "t",
                "gap_cap": 100.0, "min_weight": 0.0}"#,
            df!("t" => [1.0, 2.0], "x" => [0.0, 1.0], "y" => ["a", "b"]).unwrap(),
        ),
    ] {
        let s: Spec = serde_json::from_str(spec_json).unwrap();
        let mut b = Bank::new(vec![s]).unwrap();
        b.fit_predict(&df).unwrap();
        let json: serde_json::Value =
            serde_json::from_str(&b.save_json_string(false).unwrap()).unwrap();
        // Verify serialized ring stamps array is empty (no `Stamp` entries stored).
        let text = json.to_string();
        assert!(
            text.contains(r#""stamp":[]"#),
            "expected empty ring.stamp for unstamped window_rows: {text}"
        );
    }
}

/// `kalman` with `forecast_spans` and `emit_dfbetas = true` emits `dfbetas`
/// sized to `n_preds * k_total` (matching `coef`), with zero trailing nulls
/// for forecast slots.
#[test]
fn kalman_dfbetas_excludes_trailing_forecast_slots() {
    let n = 25usize;
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let x: Vec<f64> = (0..n).map(|i| (i as f64) * 0.3 - 2.0).collect();
    let y0: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| 2.0 + 3.0 * xi + (i % 3) as f64 * 0.05)
        .collect();
    let y1: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| -1.0 + 0.5 * xi - (i % 4) as f64 * 0.04)
        .collect();
    let df = df!("t" => &t, "x" => &x, "y0" => &y0, "y1" => &y1).unwrap();

    for (targets, expected_len) in [(r#"["y0"]"#, 2usize), (r#"["y0", "y1"]"#, 4usize)] {
        let spec: Spec = serde_json::from_str(&format!(
            r#"{{"name": "k", "model": {{"type": "kalman", "q": [1e-4, 1e-4], "obs_var": 1e-2,
                "forecast_spans": [1.0, 5.0]}},
                "targets": {targets}, "features": ["x"], "clock": "t", "gap_cap": 10.0,
                "half_life": "inf", "coef_every": 1, "emit_dfbetas": true}}"#
        ))
        .unwrap();
        let mut bank = Bank::new(vec![spec]).unwrap();
        let out = bank.fit_predict(&df).unwrap()[0].struct_().unwrap().clone();
        let coef = out.field_by_name("coef").unwrap().list().unwrap().clone();
        let dfb = out
            .field_by_name("dfbetas")
            .unwrap()
            .list()
            .unwrap()
            .clone();
        let last_coef = coef.get_as_series(n - 1).unwrap();
        let last_dfb = dfb.get_as_series(n - 1).unwrap();
        assert_eq!(last_coef.len(), expected_len);
        assert_eq!(last_dfb.len(), expected_len);
        assert_eq!(last_dfb.null_count(), 0);
    }
}

/// `Spec::slots_per_instance`, `held_row_bytes_bound`, `Stream::held_row_bound`,
/// `Stream::held_rows_cap`, and `conformal_p` ring caps count only primary
/// prediction slots (`n_preds`), not trailing forecast slots.
#[test]
fn forecast_slots_do_not_inflate_conformal_p_or_held_row_caps() {
    let spans: Vec<f64> = (1..=64).map(f64::from).collect();
    let spans_json = serde_json::to_string(&spans).unwrap();

    // 64 forecast_spans + emit_conformal_p under the default 256 KiB cap must build and run.
    let holt_cp: Spec = serde_json::from_str(&format!(
        r#"{{"name": "h", "model": {{"type": "holt", "forecast_spans": {spans_json}}},
            "targets": ["y"], "features": [], "half_life": 20.0,
            "emit_conformal_p": true}}"#
    ))
    .unwrap();
    let holt_plain_cp: Spec = serde_json::from_str(
        r#"{"name": "h", "model": {"type": "holt"},
            "targets": ["y"], "features": [], "half_life": 20.0,
            "emit_conformal_p": true}"#,
    )
    .unwrap();
    assert_eq!(
        holt_cp.conformal_p_per_ring_cap(),
        holt_plain_cp.conformal_p_per_ring_cap()
    );
    let df = df!("y" => (0..20).map(|i| i as f64).collect::<Vec<_>>()).unwrap();
    let mut bank = Bank::new(vec![holt_cp]).unwrap();
    bank.fit_predict(&df).unwrap();

    // Multi-target multi-combo ewridge pins `self.m().max(1) * nc` (2 * 3 = 6 != 2 + 3 != 2 / 3).
    let grid: Spec = serde_json::from_str(
        r#"{"name": "g", "model": {"type": "ewridge", "ridge": [0.1, 1.0, 10.0]},
            "targets": ["y0", "y1"], "features": ["x"], "half_life": 20.0,
            "emit_conformal_p": true}"#,
    )
    .unwrap();
    assert_eq!(grid.calibration_clock_slot_count(), 6);

    // Held-row byte bounds and `max_held_rows` caps are identical with and without 64 forecast_spans.
    let holt_held_fcast: Spec = serde_json::from_str(&format!(
        r#"{{"name": "hf", "model": {{"type": "holt", "forecast_spans": {spans_json}}},
            "targets": ["y"], "features": [], "clock": "t", "gap_cap": 10.0,
            "half_life": 20.0, "embargo": 2.0, "max_held_rows": 10,
            "max_state_bytes": 1000000}}"#
    ))
    .unwrap();
    let holt_held_plain: Spec = serde_json::from_str(
        r#"{"name": "hp", "model": {"type": "holt"},
            "targets": ["y"], "features": [], "clock": "t", "gap_cap": 10.0,
            "half_life": 20.0, "embargo": 2.0, "max_held_rows": 10,
            "max_state_bytes": 1000000}"#,
    )
    .unwrap();
    assert_eq!(
        holt_held_fcast.held_row_bytes_bound(),
        holt_held_plain.held_row_bytes_bound()
    );
    let sf = Stream::new(&holt_held_fcast).unwrap();
    let sp = Stream::new(&holt_held_plain).unwrap();
    assert_eq!(
        sf.held_row_bound(&holt_held_fcast),
        sp.held_row_bound(&holt_held_plain)
    );
    assert_eq!(
        sf.held_rows_cap(&holt_held_fcast),
        sp.held_rows_cap(&holt_held_plain)
    );
}
