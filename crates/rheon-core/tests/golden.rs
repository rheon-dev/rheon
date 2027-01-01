//! Golden-value regression tests: one fixed stream per model, with the exact
//! expected outputs embedded.
//!
//! Why these exist. `rheon-core` is meant to be exhaustively unit-tested
//! (CLAUDE.md), but a `cargo mutants` pass showed 517 of 1645 mutations
//! surviving — the arithmetic inside the recursions is largely pinned by the
//! *Python* oracle suite (`tests/reference.py`, agreement to ~1e-13), which
//! `cargo test` cannot see. A single golden run per model closes that gap
//! cheaply: any change to a coefficient, a decay factor, an accumulator update
//! or a solve moves these numbers.
//!
//! The constants are not arbitrary. They are the current implementation's
//! output, and that implementation is independently verified elsewhere: the
//! numpy references in `tests/reference.py` for `ewridge`, `rls`, `kalman`,
//! `huber`/`quantile` and `ftrl`; the lasso's KKT conditions in
//! `tests/test_oracles.py`; and, for `sgd`, `pa`, `holt` and `ew_cov`, the
//! recursion written out longhand in each module's own unit tests. This file
//! locks in numbers that have already been checked against something else.
//!
//! Every model has a signature here, and
//! `tests/test_model_registry.py::test_the_core_golden_file_pins_every_model`
//! fails when one is missing.
//!
//! Regenerate with `PRINT_GOLDEN=1 cargo test -p rheon-core --test golden --
//! --nocapture`, and only after confirming a change is intended.

use rheon_core::*;

#[path = "garch_series/mod.rs"]
mod garch_series;
use garch_series::Innovations;

/// Deterministic pseudo-random stream, no external rng dependency.
fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

/// One row of the fixed stream: features, targets, clock delta, row weight.
type Row = ([f64; 2], [Option<f64>; 1], f64, f64);

/// 60 rows: two features, one null target and one clock gap, so the null
/// policy and the decay both participate.
fn stream() -> Vec<Row> {
    let mut s = 20240830u64;
    (0..60)
        .map(|i| {
            let x = [lcg(&mut s), lcg(&mut s)];
            let y = 1.5 * x[0] - 0.75 * x[1] + 0.25 + 0.1 * lcg(&mut s);
            let target = if i == 31 { None } else { Some(y) };
            let d = if i == 0 {
                0.0
            } else if i == 40 {
                25.0
            } else {
                1.0
            };
            (x, [target], d, 0.5 + 0.5 * (i % 3) as f64)
        })
        .collect()
}

/// Predictions at rows 20, 45 and 59 for one output slot.
fn signature<M: OnlineModel>(model: &mut M, pick: usize) -> Vec<f64> {
    signature_of(model, pick, true)
}

/// The same three rows, with the features withheld for the model that
/// takes none (`holt`).
fn signature_of<M: OnlineModel>(model: &mut M, pick: usize, features: bool) -> Vec<f64> {
    let mut out = Vec::new();
    for (i, (x, y, d, w)) in stream().into_iter().enumerate() {
        let x: &[f64] = if features { &x } else { &[] };
        let step = model.step(x, &y, d, w);
        if matches!(i, 20 | 45 | 59) {
            out.push(step.pred[pick]);
        }
    }
    out
}

fn check(name: &str, got: &[f64], want: &[f64]) {
    // `1` and nothing else: any value, the empty string included, turned
    // every golden off with only stdout to say so (review 2026-10-06, CF9).
    if std::env::var("PRINT_GOLDEN").is_ok_and(|v| v == "1") {
        // `{v:?}` prints the shortest representation that round-trips, which
        // avoids clippy's excessive-precision lint on the embedded constants.
        let vals: Vec<String> = got
            .iter()
            .map(|v| {
                if v.is_nan() {
                    "f64::NAN".to_owned()
                } else {
                    format!("{v:?}")
                }
            })
            .collect();
        println!("GOLDEN {name}: &[{}];", vals.join(", "));
        // A printing run compared nothing: it fails, so it never stands for
        // a test run (review S20).
        panic!("PRINT_GOLDEN=1 printed {name} and compared nothing; run again without it");
    }
    assert_eq!(got.len(), want.len(), "{name}: wrong signature length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        // a number withheld is pinned as withheld
        assert!(
            (g.is_nan() && w.is_nan()) || (g - w).abs() <= 1e-12 * (1.0 + w.abs()),
            "{name}[{i}]: got {g:.17e}, want {w:.17e}"
        );
    }
}

/// [`check`] to the bit: for a model that calls no platform math library
/// (`garch` reads `ln`, `exp` and `ln_1p` from the `libm` crate), whose
/// numbers are therefore the same bits on every platform, so a platform
/// whose library crept back into it fails here on that platform's CI.
fn check_bits(name: &str, got: &[f64], want: &[f64]) {
    check(name, got, want);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{name}[{i}]: got {g:.17e}, want {w:.17e}, the same bits on every platform"
        );
    }
}

fn ewridge_cfg(standardize: bool, ridge: f64) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        ridge: vec![ridge],
        feature_sets: vec![],
        standardize,
        ridge_scale: false,
        session_shrink: None,
        long_half_life: None,
        coef_prior: None,
        min_weight: 3.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        gram_block_rows: 0,
        target_gaps: rheon_core::TargetGaps::OwnRows,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        constraint: None,
        prior_weight: None,
        prior_include_intercept: true,
    }
}

fn robust_cfg(loss: RobustLoss, standardize: bool) -> RobustCfg {
    RobustCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        loss,
        ridge: 1e-4,
        standardize,
        min_weight: 3.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        quantile_eps: 1e-3,
        huber_scale: rheon_core::HuberScale::Rms,
        huber_scale_decay: None,
        feature_sets: Vec::new(),
        ridge_scale: false,
        emit_scale: false,
        refit_rows: 0,
        mad_anchor: false,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        norm: rheon_core::HuberNorm::Huber,
    }
}

#[test]
fn ewridge_golden() {
    let mut m = EwRidge::new(ewridge_cfg(false, 1e-4)).unwrap();
    check("ewridge", &signature(&mut m, 0), GOLDEN_EW_RIDGE);
}

#[test]
fn ewridge_standardized_golden() {
    let mut m = EwRidge::new(ewridge_cfg(true, 0.01)).unwrap();
    check("ewridge_std", &signature(&mut m, 0), GOLDEN_EW_RIDGE_STD);
}

#[test]
fn ewridge_windowed_golden() {
    // A hard window with `window_every = 3`: the fit reads only the rows
    // inside the window, and a snapshot is kept every third row. This pins it
    // so P1's move of the snapshot build into the `offer` closure -- built
    // only when it is kept, not on every row -- cannot move a number (review
    // 2026-09-18, P1).
    let mut c = ewridge_cfg(false, 1e-4);
    c.window = Some(30.0);
    c.max_rows_between_snapshots = Some(3);
    let mut m = EwRidge::new(c).unwrap();
    // Under `closed = "both"`, as `lasso_windowed_golden` says why (this
    // stream's cadence puts no snapshot exactly one window old, so the two
    // edges agree here).
    m.set_window_closed(WindowClosed::Both);
    check(
        "ewridge_windowed",
        &signature(&mut m, 0),
        GOLDEN_EW_RIDGE_WINDOWED,
    );
}

/// The through-origin fits move no number above (every signature there has
/// an intercept), so the branches that only they take -- `ewridge`'s
/// standardized solve through the origin, with the warm prior it dropped
/// until the review of 2026-09-18 (B2, T1), `robust`'s raw-scaled one, and
/// `kalman` without the standardizer -- are pinned here.
#[test]
fn ewridge_origin_standardized_golden() {
    let mut c = ewridge_cfg(true, 0.05);
    c.fit_intercept = false;
    c.coef_prior = Some(vec![vec![1.0, -0.5]]);
    let mut m = EwRidge::new(c).unwrap();
    check(
        "ewridge_origin_std",
        &signature(&mut m, 0),
        GOLDEN_EW_RIDGE_ORIGIN_STD,
    );
}

#[test]
fn huber_origin_standardized_golden() {
    let mut c = robust_cfg(RobustLoss::Huber { delta: 1.5 }, true);
    c.fit_intercept = false;
    let mut m = Robust::new(c).unwrap();
    check(
        "huber_origin_std",
        &signature(&mut m, 0),
        GOLDEN_HUBER_ORIGIN_STD,
    );
}

#[test]
fn kalman_plain_golden() {
    let mut m = Kalman::new(KalmanCfg {
        horizons: Vec::new(),
        // The form a state saved before schema 64 goes on in: `P` absolute
        // and `min_weight` holding learning back, as `tests/reference.py`'s
        // `kalman_ref` has it (task 278, D10).
        min_weight_holds_learning: true,
        noise_units: false,
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(50.0),
        half_life: vec![f64::INFINITY, 30.0, 100.0],
        q: None,
        obs_var: None,
        p0: 1.0,
        share_p: false,
        min_weight: 3.0,
        revert_half_life: vec![f64::INFINITY],
        standardize: false,
        obs: Default::default(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: false,
    })
    .unwrap();
    check("kalman_plain", &signature(&mut m, 0), GOLDEN_KALMAN_PLAIN);
}

#[test]
fn rls_golden() {
    let mut m = Rls::new(RlsCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        delta: 0.5,
        coef_prior: None,
        min_weight: 3.0,
        constraints: None,
    })
    .unwrap();
    check("rls", &signature(&mut m, 0), GOLDEN_RLS);
}

#[test]
fn kalman_golden() {
    let mut m = Kalman::new(KalmanCfg {
        horizons: Vec::new(),
        // The form a state saved before schema 64 goes on in: `P` absolute
        // and `min_weight` holding learning back, as `tests/reference.py`'s
        // `kalman_ref` has it (task 278, D10).
        min_weight_holds_learning: true,
        noise_units: false,
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(50.0),
        half_life: vec![f64::INFINITY, 30.0, 100.0],
        q: None,
        obs_var: None,
        p0: 1.0,
        share_p: false,
        min_weight: 3.0,
        revert_half_life: vec![f64::INFINITY],
        standardize: true,
        obs: Default::default(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: false,
    })
    .unwrap();
    check("kalman", &signature(&mut m, 0), GOLDEN_KALMAN);
}

/// E41: the intercept a random walk, both slopes reverting, one of them
/// fast, on the same stream as `kalman_golden`.
#[test]
fn kalman_revert_golden() {
    let mut m = Kalman::new(KalmanCfg {
        horizons: Vec::new(),
        // The form a state saved before schema 64 goes on in: `P` absolute
        // and `min_weight` holding learning back, as `tests/reference.py`'s
        // `kalman_ref` has it (task 278, D10).
        min_weight_holds_learning: true,
        noise_units: false,
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(50.0),
        half_life: vec![f64::INFINITY, 30.0, 100.0],
        q: None,
        obs_var: None,
        p0: 1.0,
        share_p: false,
        min_weight: 3.0,
        revert_half_life: vec![f64::INFINITY, 40.0, 8.0],
        standardize: true,
        obs: Default::default(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: false,
    })
    .unwrap();
    check("kalman_revert", &signature(&mut m, 0), GOLDEN_KALMAN_REVERT);
}

#[test]
fn lasso_golden() {
    let mut m = Lasso::new(LassoCfg {
        min_weight_holds_learning: false,
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        lasso_path: vec![0.2, 0.02, 0.0],
        l1_ratio: 1.0,
        select_half_life: None,
        min_weight: 3.0,
        target_min_weight: Vec::new(),
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        max_iter: 200,
        tol: 1e-12,
        target_gaps: rheon_core::TargetGaps::OwnRows,
        positive: false,
    })
    .unwrap();
    check("lasso", &signature(&mut m, 1), GOLDEN_LASSO);
}

#[test]
fn huber_golden() {
    let mut m = Robust::new(robust_cfg(RobustLoss::Huber { delta: 1.5 }, false)).unwrap();
    check("huber", &signature(&mut m, 0), GOLDEN_HUBER);
}

#[test]
fn quantile_golden() {
    let mut m = Robust::new(robust_cfg(RobustLoss::Quantile { tau: 0.7 }, true)).unwrap();
    check("quantile", &signature(&mut m, 0), GOLDEN_QUANTILE);
}

#[test]
fn ftrl_golden() {
    let mut m = Ftrl::new(FtrlCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(40.0),
        alpha: 0.1,
        beta: 1.0,
        l1: 0.05,
        l2: 1.0,
        min_weight: 3.0,
        strict_binary: false,
        loss: FtrlLoss::Logistic,
        standardize: false,
        max_step: None,
    })
    .unwrap();
    check("ftrl", &signature(&mut m, 0), GOLDEN_FTRL);
}

#[test]
fn ftrl_squared_golden() {
    let mut m = Ftrl::new(FtrlCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(40.0),
        alpha: 0.5,
        beta: 1.0,
        l1: 0.05,
        l2: 0.01,
        min_weight: 3.0,
        strict_binary: false,
        loss: FtrlLoss::Squared,
        standardize: false,
        max_step: None,
    })
    .unwrap();
    check("ftrl_squared", &signature(&mut m, 0), GOLDEN_FTRL_SQUARED);
}

/// The busier path: a robust loss, an annealed rate, a penalty and the
/// running standardization all take part, so each has a number to move.
#[test]
fn sgd_golden() {
    let mut m = Sgd::new(SgdCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        loss: SgdLoss::Huber { delta: 0.5 },
        learning_rate: 0.05,
        schedule: LearningRate::InvScaling { power: 0.25 },
        l2: 0.01,
        clip_gradient: 1e3,
        constraint: None,
        standardize: true,
        strict_binary: false,
        min_weight: 3.0,
        huber_scale: rheon_core::HuberScale::Rms,
        huber_scale_decay: None,
        refit_rows: 0,
        min_weight_holds_learning: false,
        target_spread: false,
        mad_anchor: false,
        refit_clock: None,
        max_state_bytes: None,
        average: false,
        invariant: false,
        l1: 0.0,
        start_outlier_threshold: rheon_core::SGD_START_OUTLIER_THRESHOLD,
        eps_outlier_threshold: rheon_core::EPS_OUTLIER_THRESHOLD,
    })
    .unwrap();
    check("sgd", &signature(&mut m, 0), GOLDEN_SGD);
}

/// The plain path: squared loss, constant rate, no penalty, raw features.
#[test]
fn sgd_squared_golden() {
    let mut m = Sgd::new(SgdCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        loss: SgdLoss::Squared,
        learning_rate: 0.05,
        schedule: LearningRate::Constant,
        l2: 0.0,
        clip_gradient: 1e3,
        constraint: None,
        standardize: false,
        strict_binary: false,
        min_weight: 3.0,
        huber_scale: rheon_core::HuberScale::Rms,
        huber_scale_decay: None,
        refit_rows: 0,
        min_weight_holds_learning: false,
        target_spread: false,
        mad_anchor: false,
        refit_clock: None,
        max_state_bytes: None,
        average: false,
        invariant: false,
        l1: 0.0,
        start_outlier_threshold: rheon_core::SGD_START_OUTLIER_THRESHOLD,
        eps_outlier_threshold: rheon_core::EPS_OUTLIER_THRESHOLD,
    })
    .unwrap();
    check("sgd_squared", &signature(&mut m, 0), GOLDEN_SGD_SQUARED);
}

fn fm_golden_cfg() -> FmCfg {
    FmCfg {
        n_features: 2,
        decay: Decay::Halflife(20.0),
        n_factors: 3,
        schedule: LearningRate::InvScaling { power: 0.75 },
        l2: 0.01,
        l2_latent: 0.02,
        init_scale: 0.3,
        seed: 5,
        min_weight: 3.0,
        ..FmCfg::default()
    }
}

/// `fm` on the busier paths: the plain machine under inverse scaling with
/// both ridges, and the field-aware one at a constant rate with the logistic loss
/// (its label the target's sign).
/// `multinomial` of the stream's target cut at 0 and 1 into three classes:
/// with an intercept under a half-life of 20 and no gate (`max_se` of
/// `inf`, so the fit is read where its levels place), and without one, with
/// no decay and the default gate, each with a start's room of 20 rows, so it
/// commits within the stream; each class's probability at the three rows.
#[test]
fn multinomial_golden() {
    let rows: Vec<Row> = stream()
        .into_iter()
        .map(|(x, y, d, w)| {
            let c = y[0].map(|v| f64::from(u8::from(v > 0.0) + u8::from(v > 1.0)));
            (x, [c], d, w)
        })
        .collect();
    let mut got = Vec::new();
    for (fit_intercept, decay, max_se) in [
        (true, Decay::Halflife(20.0), f64::INFINITY),
        (
            false,
            Decay::Halflife(f64::INFINITY),
            DEFAULT_MULTINOMIAL_MAX_SE,
        ),
    ] {
        for pick in 1..4 {
            let mut m = Multinomial::new(MultinomialCfg {
                n_features: 2,
                n_classes: 3,
                fit_intercept,
                decay,
                max_se,
                max_state_bytes: Some(8 * 5 * 20),
                ..MultinomialCfg::default()
            })
            .unwrap();
            got.extend(signature_on(&mut m, pick, rows.clone()));
        }
    }
    check("multinomial", &got, GOLDEN_MULTINOMIAL);
}

#[test]
fn fm_golden() {
    let mut m = Fm::new(fm_golden_cfg()).unwrap();
    check("fm", &signature(&mut m, 0), GOLDEN_FM);
}

#[test]
fn fm_ffm_logistic_golden() {
    let mut m = Fm::new(FmCfg {
        fields: Some(vec![0, 1]),
        schedule: LearningRate::Constant,
        loss: FmLoss::Logistic,
        learning_rate: 0.1,
        ..fm_golden_cfg()
    })
    .unwrap();
    let rows = stream()
        .into_iter()
        .map(|(x, y, d, w)| (x, [y[0].map(|v| f64::from(v > 0.0))], d, w))
        .collect();
    check(
        "fm_ffm_logistic",
        &signature_on(&mut m, 0, rows),
        GOLDEN_FM_FFM_LOGISTIC,
    );
}

/// `tobit` censored at 0 and 1.5 (about a third of the rows on each side
/// of the band), under a half-life of 20: each signature row's censored
/// mean (`pred`), latent mean, chance of censoring and `σ`.
#[test]
fn tobit_golden() {
    let mut m = Tobit::new(TobitCfg {
        n_features: 2,
        decay: Decay::Halflife(20.0),
        left: Some(0.0),
        right: Some(1.5),
        ..TobitCfg::default()
    })
    .unwrap();
    let mut out = Vec::new();
    for (i, (x, y, d, w)) in stream().into_iter().enumerate() {
        let step = m.step(&x, &y, d, w);
        if matches!(i, 20 | 45 | 59) {
            let Some(Extra::Tobit { values }) = step.extra else {
                panic!("tobit reports its latent mean")
            };
            out.extend([step.pred[0], values[0], values[1], values[2]]);
        }
    }
    check("tobit", &out, GOLDEN_TOBIT);
}

/// `ordinal` of the stream's target cut at 0 and 1 into three classes:
/// the logit and the complementary log-log (whose rows take the exact
/// step) under a half-life of 20, each with a start's room of 20 rows, so
/// it slides at 20 rows and commits on its replay at the try at 32; each
/// class's probability at the three rows, the first served from the first
/// try's fit. The gate reads every row and withholds none, so each
/// probability is pinned. (The
/// probit's replay does not pass at 32 rows on this stream.)
#[test]
fn ordinal_golden() {
    let rows: Vec<Row> = stream()
        .into_iter()
        .map(|(x, y, d, w)| {
            let c = y[0].map(|v| f64::from(u8::from(v > 0.0) + u8::from(v > 1.0)));
            (x, [c], d, w)
        })
        .collect();
    let mut got = Vec::new();
    for (link, decay) in [
        (OrdinalLink::Logit, Decay::Halflife(20.0)),
        (OrdinalLink::Cloglog, Decay::Halflife(20.0)),
    ] {
        for pick in 1..4 {
            let mut m = Ordinal::new(OrdinalCfg {
                n_features: 2,
                n_classes: 3,
                link,
                decay,
                max_state_bytes: Some(8 * 5 * 20),
                max_se: 1e3,
                ..OrdinalCfg::default()
            })
            .unwrap();
            got.extend(signature_on(&mut m, pick, rows.clone()));
        }
    }
    check("ordinal", &got, GOLDEN_ORDINAL);
    // The default gate serves the last of these rows under the logit, at the
    // same numbers, and withholds the others.
    let by_default: Vec<f64> = [OrdinalLink::Logit, OrdinalLink::Cloglog]
        .into_iter()
        .flat_map(|link| (1..4).map(move |pick| (link, pick)))
        .flat_map(|(link, pick)| {
            let mut m = Ordinal::new(OrdinalCfg {
                n_features: 2,
                n_classes: 3,
                link,
                decay: Decay::Halflife(20.0),
                max_state_bytes: Some(8 * 5 * 20),
                ..OrdinalCfg::default()
            })
            .unwrap();
            signature_on(&mut m, pick, rows.clone())
        })
        .collect();
    let served: Vec<usize> = (0..got.len())
        .filter(|i| !by_default[*i].is_nan())
        .collect();
    assert_eq!(served, [2, 5, 8]);
    for (d, v) in by_default.iter().zip(&got) {
        assert!(d.is_nan() || d.to_bits() == v.to_bits(), "{d} against {v}");
    }
}

#[test]
fn pa_golden() {
    let mut m = Pa::new(PaCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        mode: PaMode::Pa2,
        c: 0.5,
        eps: 0.05,
        min_weight: 3.0,
        constraint: None,
        standardize: false,
        average: false,
        eps_outlier_threshold: rheon_core::EPS_OUTLIER_THRESHOLD,
    })
    .unwrap();
    check("pa", &signature(&mut m, 0), GOLDEN_PA);
}

/// The positive target `glm` reads: the stream's `y` squared plus 0.1, so
/// a Gamma or Tweedie amount, with the same null row.
fn glm_signature(m: &mut Glm) -> Vec<f64> {
    let mut out = Vec::new();
    for (i, (x, y, d, w)) in stream().into_iter().enumerate() {
        let y = [y[0].map(|v| v * v + 0.1)];
        let step = m.step(&x, &y, d, w);
        if matches!(i, 20 | 45 | 59) {
            out.push(step.pred[0]);
        }
    }
    out
}

/// A Gamma `glm` under decay whose first 15 learned rows are refit, so the
/// signature's rows read the refit's fit and the recursion after it.
#[test]
fn glm_golden() {
    let mut m = Glm::new(GlmCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        family: GlmFamily::Gamma,
        link: GlmLink::Log,
        var_power: 1.5,
        ridge: 1.0,
        min_weight: 3.0,
        refit_rows: 15,
        refit_clock: None,
        max_step: f64::INFINITY,
        max_state_bytes: None,
        adaptive_refit: false,
        standardize: None,
        solve_every: None,
        max_rows_between_solves: None,
        dispersion_confidence: 0.95,
        max_se: 1.0,
        emit_se_eta: false,
        se_gate: Default::default(),
        offset: false,
        exposure: false,
    })
    .unwrap();
    check("glm", &glm_signature(&mut m), GOLDEN_GLM);
}

/// A Tweedie `glm` at `p = 1.5` with no refit, every row held to the step
/// cap. Its level waits until the rows identify it, which the stream's
/// sixty rows under a half-life of 20 do not (its targets' spread is
/// mostly the features'), so it reads the stream once to start and is
/// signed on the second reading, whose row 20 still waits.
#[test]
fn glm_cap_golden() {
    let mut m = Glm::new(GlmCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        family: GlmFamily::Tweedie,
        link: GlmLink::Log,
        var_power: 1.5,
        ridge: 1.0,
        min_weight: 3.0,
        refit_rows: 0,
        refit_clock: None,
        max_step: 0.5,
        max_state_bytes: None,
        adaptive_refit: false,
        standardize: None,
        solve_every: None,
        max_rows_between_solves: None,
        dispersion_confidence: 0.95,
        max_se: 1.0,
        emit_se_eta: false,
        se_gate: Default::default(),
        offset: false,
        exposure: false,
    })
    .unwrap();
    glm_signature(&mut m);
    check("glm_cap", &glm_signature(&mut m), GOLDEN_GLM_CAP);
}

/// The default a bank spec gets: the Gamma `glm` above with the adaptive
/// refit in place of a count.
#[test]
fn glm_adaptive_golden() {
    let mut m = Glm::new(GlmCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        family: GlmFamily::Gamma,
        link: GlmLink::Log,
        var_power: 1.5,
        ridge: 1.0,
        min_weight: 3.0,
        refit_rows: 0,
        refit_clock: None,
        max_step: f64::INFINITY,
        max_state_bytes: None,
        adaptive_refit: true,
        standardize: None,
        solve_every: None,
        max_rows_between_solves: None,
        dispersion_confidence: 0.95,
        max_se: 1.0,
        emit_se_eta: false,
        se_gate: Default::default(),
        offset: false,
        exposure: false,
    })
    .unwrap();
    check("glm_adaptive", &glm_signature(&mut m), GOLDEN_GLM_ADAPTIVE);
}

/// The constrained path (ENHANCEMENTS E40): slopes on the simplex, so the
/// projection with a sum and a wall both take part; the truth (1.5, -0.75)
/// lies outside the set.
#[test]
fn sgd_simplex_golden() {
    let mut m = Sgd::new(SgdCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        loss: SgdLoss::Squared,
        learning_rate: 0.05,
        schedule: LearningRate::Constant,
        l2: 0.0,
        clip_gradient: 1e3,
        constraint: Some(Constraint {
            lo: vec![0.0, 0.0],
            hi: vec![f64::INFINITY, f64::INFINITY],
            sum: Some(1.0),
        }),
        standardize: false,
        strict_binary: false,
        min_weight: 3.0,
        huber_scale: rheon_core::HuberScale::Rms,
        huber_scale_decay: None,
        refit_rows: 0,
        min_weight_holds_learning: false,
        target_spread: false,
        mad_anchor: false,
        refit_clock: None,
        max_state_bytes: None,
        average: false,
        invariant: false,
        l1: 0.0,
        start_outlier_threshold: rheon_core::SGD_START_OUTLIER_THRESHOLD,
        eps_outlier_threshold: rheon_core::EPS_OUTLIER_THRESHOLD,
    })
    .unwrap();
    check("sgd_simplex", &signature(&mut m, 0), GOLDEN_SGD_SIMPLEX);
}

/// A box with one wall the truth crosses (`x1`'s slope capped at 0) and a
/// sum below what the free fit would give.
#[test]
fn pa_box_golden() {
    let mut m = Pa::new(PaCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        mode: PaMode::Pa1,
        c: 0.5,
        eps: 0.05,
        min_weight: 3.0,
        constraint: Some(Constraint {
            lo: vec![-1.0, -1.0],
            hi: vec![1.0, 0.0],
            sum: Some(0.5),
        }),
        standardize: false,
        average: false,
        eps_outlier_threshold: rheon_core::EPS_OUTLIER_THRESHOLD,
    })
    .unwrap();
    check("pa_box", &signature(&mut m, 0), GOLDEN_PA_BOX);
}

#[test]
fn holt_golden() {
    let mut m = Holt::new(HoltCfg {
        horizons: Vec::new(),
        n_targets: 1,
        level_half_life: 10.0,
        trend_half_life: 40.0,
        min_weight: 3.0,
        trend: true,
        ..Default::default()
    })
    .unwrap();
    check("holt", &signature_of(&mut m, 0, false), GOLDEN_HOLT);
}

#[test]
fn seqtest_golden() {
    // Slot 0 is the log e-value for "the target is positive", slot 1 the one
    // for "negative": together they pin the stake, the wealth update and the
    // counts (a wrong count moves the next stake).
    let mut m = SeqTest::new(SeqTestCfg {
        n_targets: 1,
        min_weight: 0.0,
    })
    .unwrap();
    check("seqtest", &signature_of(&mut m, 0, false), GOLDEN_SEQTEST);
    let mut m = SeqTest::new(SeqTestCfg {
        n_targets: 1,
        min_weight: 0.0,
    })
    .unwrap();
    check(
        "seqtest_neg",
        &signature_of(&mut m, 1, false),
        GOLDEN_SEQTEST_NEG,
    );
}

/// Slot 0 is `p_change`, which reads the whole run-length posterior and
/// every run's predictive at once.
#[test]
fn bocpd_golden() {
    let mut m = Bocpd::new(BocpdCfg {
        n_features: 2,
        hazard: 30.0,
        hazard_from_row: false,
        emission: BocpdEmission::Diag,
        prior_mean: Some(vec![0.0, 0.0]),
        prior_kappa: 1.0,
        prior_nu: Some(2.0),
        prior_scale: Some(vec![1.0]),
        robust_beta: 0.0,
        prune_below: 1e-8,
        max_run: 100,
        min_weight: 0.0,
        warm_rows: None,
        hazard_on_clock: false,
        warm_clock: None,
        extras: None,
    })
    .unwrap();
    check("bocpd", &signature(&mut m, 0), GOLDEN_BOCPD);
}

/// `bocpd_golden` with the hazard on the clock, `τ = 30` clock units
/// between changepoints (docs/PLAN.md task 179): the stream's steps of 1
/// carry a chance of 0.033 each and its gap of 25 one of 0.565, applied
/// before the row each leads into. Checked against the definition by the
/// enumeration in `tests/test_bocpd.py`, and against the per-row hazard on
/// regular steps by `bocpd.rs`'s tests.
#[test]
fn bocpd_on_the_clock_golden() {
    let mut m = Bocpd::new(BocpdCfg {
        n_features: 2,
        hazard: 30.0,
        hazard_from_row: false,
        emission: BocpdEmission::Diag,
        prior_mean: Some(vec![0.0, 0.0]),
        prior_kappa: 1.0,
        prior_nu: Some(2.0),
        prior_scale: Some(vec![1.0]),
        robust_beta: 0.0,
        prune_below: 1e-8,
        max_run: 100,
        min_weight: 0.0,
        warm_rows: None,
        hazard_on_clock: true,
        warm_clock: None,
        extras: None,
    })
    .unwrap();
    check(
        "bocpd_on_the_clock",
        &signature(&mut m, 0),
        GOLDEN_BOCPD_ON_THE_CLOCK,
    );
}

/// `corrchange` reports only where a span closes, so its signature is the
/// statistic at the three span ends a 60-row stream at `horizon = 20` has.
#[test]
fn corrchange_golden() {
    let mut m = CorrChange::new(CorrChangeCfg {
        n_features: 2,
        kind: CorrChangeKind::Monitor,
        span_rows: 20,
        alpha: 0.05,
        alpha_adjust: "bonferroni".into(),
        bandwidth: None,
        scalar: false,
        decay: Decay::Halflife(20.0),
        crit: None,
        n_perm: 20,
        permute_every_rows: 10,
        perm_block: 1,
        norm: ChangeNorm::L1,
        seed: 5,
        reset: false,
        monitor_rows: 0,
        boundary_gamma: 0.0,
        permute_every: None,
        span_clock: None,
        monitor_clock: None,
        max_state_bytes: None,
        emit_n_flagged: false,
    })
    .unwrap();
    let mut out = Vec::new();
    for (x, y, d, w) in stream() {
        let step = m.step(&x, &y, d, w);
        if step.pred[0].is_finite() {
            out.push(step.pred[0]);
        }
    }
    check("corrchange", &out, GOLDEN_CORRCHANGE);
}

/// A correlated pair whose correlation moves from 0.3 to 0.85 at row 350 of
/// 600, each column an Irwin-Hall draw (twelve uniforms less 6), so the
/// stream is the same bits on every platform: the realistic case (PLAN 550)
/// beside `stream()`'s independent columns.
fn correlated_pair() -> Vec<[f64; 2]> {
    let mut s = 553u64;
    let mut normal = || (0..12).map(|_| lcg(&mut s) / 2.0 + 0.5).sum::<f64>() - 6.0;
    (0..600)
        .map(|i| {
            let rho: f64 = if i < 350 { 0.3 } else { 0.85 };
            let (a, b) = (normal(), normal());
            [a, rho * a + (1.0 - rho * rho).sqrt() * b]
        })
        .collect()
}

/// `corrchange`'s monitor and sequential detector on [`correlated_pair`]:
/// every report's statistic, critical value and flag, and a flag's date
/// (PLAN 553). The monitor's spans of 100 rows flag the one the change
/// falls in; the sequential detector's history of 100 rows flags inside the
/// period the change falls in.
#[test]
fn corrchange_realistic_golden() {
    let base = |kind, span_rows, monitor_rows| CorrChangeCfg {
        n_features: 2,
        kind,
        span_rows,
        alpha: 0.05,
        alpha_adjust: "bonferroni".into(),
        bandwidth: None,
        scalar: false,
        decay: Decay::Halflife(f64::INFINITY),
        crit: None,
        n_perm: 20,
        permute_every_rows: 10,
        perm_block: 1,
        norm: ChangeNorm::L1,
        seed: 5,
        reset: false,
        monitor_rows,
        boundary_gamma: 0.25,
        permute_every: None,
        span_clock: None,
        monitor_clock: None,
        max_state_bytes: None,
        emit_n_flagged: false,
    };
    for (name, cfg, want) in [
        (
            "corrchange_monitor_realistic",
            base(CorrChangeKind::Monitor, 100, 0),
            GOLDEN_CORRCHANGE_MONITOR_REALISTIC,
        ),
        (
            "corrchange_sequential_realistic",
            base(CorrChangeKind::Sequential, 100, 150),
            GOLDEN_CORRCHANGE_SEQUENTIAL_REALISTIC,
        ),
    ] {
        let mut m = CorrChange::new(cfg).unwrap();
        let mut out = Vec::new();
        let mut flags = 0;
        for x in correlated_pair() {
            let step = m.step(&x, &[], 1.0, 1.0);
            if step.pred[0].is_finite() {
                out.extend([step.pred[0], step.pred[1], step.pred[2]]);
            }
            if step.pred[2] == 1.0 {
                out.push(step.pred[4]);
                flags += 1;
            }
        }
        assert!(flags >= 1, "{name}: the change is found");
        check(name, &out, want);
    }
}

/// Slot 5 is `loglik`, which reads the transition matrix, both densities
/// and the softmax at once -- the whole filter in one number.
#[test]
fn hmm_golden() {
    let mut m = Hmm::new(HmmCfg {
        n_features: 2,
        k: 2,
        decay: Decay::Halflife(20.0),
        covariance: rheon_core::HmmCovariance::Full,
        precision_prior: 1e-2,
        min_weight: 3.0,
        learn: true,
        transition_prior: 1.0,
        transition: Some(vec![0.9, 0.1, 0.2, 0.8]),
        means: Some(vec![-0.5, -0.5, 0.5, 0.5]),
        covs: Some(vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]),
        warm_rows: 10,
        seed_rule: SeedRule::First,
        seed: 1,
        tvtp: None,
        prior_rows: None,
        warm_clock: None,
        extras: None,
    })
    .unwrap();
    check("hmm", &signature(&mut m, 5), GOLDEN_HMM);
}

/// `rcov` reports nothing per row, so its signature is the block: the
/// kernel estimate's three distinct entries after the whole stream.
#[test]
fn rcov_golden() {
    let mut m = Rcov::new(RcovCfg {
        n_features: 2,
        kind: RcovKind::Kernel,
        kernel: "parzen".into(),
        bandwidth: Some(3),
        jitter: 2,
        theta: 1.0,
        psd: false,
        block_rows: Some(60),
        max_bandwidth: None,
        preavg_rows: None,
        noise_stride: 1,
        iv_stride: 20,
        iv_floor: None,
        spot: None,
    })
    .unwrap();
    for (x, y, d, w) in stream() {
        m.step(&x, &y, d, w);
    }
    let cov = m.estimate().rcov.expect("a block");
    check("rcov", &[cov[0], cov[1], cov[3]], GOLDEN_RCOV);
}

/// `audit` on the same stream, its first feature null on one row and
/// infinite on another, past a cap of 16 counters: every statistic of the
/// first column that is not a count, the pair's correlation and the clock's
/// spread of regular steps (docs/PLAN.md task 223 (b)).
#[test]
fn audit_golden() {
    let mut m = Audit::new(AuditCfg {
        n_columns: 2,
        pairs: true,
        distinct_cap: 16,
        // Past the stream's one long step, so it is a regular step.
        gap_cap: Some(30.0),
        has_clock: true,
        distinct: None,
    })
    .unwrap();
    for (i, (mut x, y, d, w)) in stream().into_iter().enumerate() {
        match i {
            5 => x[0] = NULL,
            6 => x[0] = f64::INFINITY,
            // A run of three, for the frozen counts.
            11..=13 => x[0] = 0.25,
            _ => {}
        }
        m.step(&x, &y, d, w);
    }
    let c = m.column(0);
    let k = m.clock().unwrap();
    let got = [
        c.mean,
        c.std,
        c.skew,
        c.kurtosis,
        c.median,
        c.mad,
        c.robust_z,
        c.autocorr,
        c.unit_root_t,
        c.equal_by_chance,
        m.pair(0, 1).unwrap().corr,
        k.step_cv,
        (c.null + 10 * c.pos_inf + 100 * c.longest_run + 1000 * c.count_error) as f64,
    ];
    check("audit", &got, GOLDEN_AUDIT);
}

/// `hawkes` on the same stream: its one target an event of that mark on
/// every row where it is above 0, two kernels, decayed and in a window of
/// eight rows. The three rows' intensities, then the fit at the end: the
/// recursion, the read of `G` from `b`, the window's removal and its
/// rebuild all move these.
#[test]
fn hawkes_golden() {
    let cfg = HawkesCfg {
        n_targets: 1,
        kernel_decays: vec![0.8, 3.0],
        decay: Decay::Halflife(15.0),
        min_weight: 0.0,
        window_events: None,
        window_clock: None,
        closed: WindowClosed::Right,
        max_state_bytes: None,
    };
    let mut m = Hawkes::new(cfg.clone()).unwrap();
    let mut got = signature_of(&mut m, 0, false);
    got.extend(&m.coefficients()[0]);
    check("hawkes", &got, GOLDEN_HAWKES);
    let mut m = Hawkes::new(HawkesCfg {
        decay: Decay::Halflife(f64::INFINITY),
        window_events: Some(8),
        ..cfg
    })
    .unwrap();
    let mut got = signature_of(&mut m, 0, false);
    got.extend(&m.coefficients()[0]);
    check("hawkes_window", &got, GOLDEN_HAWKES_WINDOW);
}

/// `realized` on the same stream, its one target read as a return series:
/// every output (`rv`, `bv`, `tv`, `tq`, `bns`, `lm`, `lm_jump`) at the
/// three rows, under a decay with Lee and Mykland's own window of 10, then
/// in a window of 12 rows; the null target and the gap move both. The window
/// calls no platform math library (its cube roots and logarithms are the
/// `libm` crate's, and nothing decays), so it is pinned to the bit.
#[test]
fn realized_golden() {
    let all = |m: &mut Realized| {
        let mut out = Vec::new();
        for (i, (_, y, d, w)) in stream().into_iter().enumerate() {
            let step = m.step(&[], &y, d, w);
            if matches!(i, 20 | 45 | 59) {
                out.extend(&step.pred);
            }
        }
        out
    };
    let cfg = RealizedCfg {
        n_targets: 1,
        decay: Decay::Halflife(15.0),
        min_weight: 0.0,
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        lm_window_rows: Some(10),
        lm_alpha: 0.01,
        max_state_bytes: None,
    };
    let got = all(&mut Realized::new(cfg.clone()).unwrap());
    check("realized", &got, GOLDEN_REALIZED);
    let got = all(&mut Realized::new(RealizedCfg {
        decay: Decay::Halflife(f64::INFINITY),
        window_rows: Some(12),
        lm_window_rows: None,
        ..cfg
    })
    .unwrap());
    check_bits("realized_window", &got, GOLDEN_REALIZED_WINDOW);
}

/// `power_variation` on the same stream: a term of each form (a sum of
/// squares, normalized bipower and tripower quarticity, unequal powers, a
/// centered Parzen sum, a flat-top Bartlett sum, a Tukey-Hanning sum and the
/// squares of three-step returns) and `n`, at the three rows, under a
/// decay; the null target and the gap move them.
#[test]
fn power_variation_golden() {
    let got = power_variation_rows(Decay::Halflife(15.0), None);
    check("power_variation", &got, GOLDEN_POWER_VARIATION);
}

/// The same in a window of 12 rows. Nothing decays and its powers, cosines
/// and gammas are the `libm` crate's, so it is pinned to the bit.
#[test]
fn power_variation_window_golden() {
    let got = power_variation_rows(Decay::Halflife(f64::INFINITY), Some(12));
    check_bits(
        "power_variation_window",
        &got,
        GOLDEN_POWER_VARIATION_WINDOW,
    );
}

fn power_variation_rows(decay: Decay, window_rows: Option<usize>) -> Vec<f64> {
    let mp = |powers: &[f64], normalize: bool, scale: usize| PvTerm {
        kind: PvTermKind::Multipower {
            powers: powers.to_vec(),
            normalize,
        },
        scale,
    };
    let ker = |kernel, bandwidth, flat_top, center| PvTerm {
        kind: PvTermKind::Kernel {
            kernel,
            bandwidth,
            flat_top,
            center,
        },
        scale: 1,
    };
    let q = 4.0 / 3.0;
    let mut m = PowerVariation::new(PowerVariationCfg {
        n_targets: 1,
        terms: vec![
            mp(&[2.0], false, 1),
            mp(&[1.0, 1.0], true, 1),
            mp(&[q, q, q], true, 1),
            mp(&[1.0, 0.5], false, 1),
            ker(PvKernel::Parzen, 4, false, true),
            ker(PvKernel::Bartlett, 3, true, false),
            ker(PvKernel::TukeyHanning, 2, false, false),
            mp(&[2.0], false, 3),
        ],
        decay,
        min_weight: 0.0,
        window_rows,
        window_clock: None,
        closed: WindowClosed::Right,
        max_state_bytes: None,
    })
    .unwrap();
    let mut out = Vec::new();
    for (i, (_, y, d, w)) in stream().into_iter().enumerate() {
        let step = m.step(&[], &y, d, w);
        if matches!(i, 20 | 45 | 59) {
            out.extend(&step.pred);
        }
    }
    out
}

/// `ar` on the same stream: an AR(2) under decay with the two features as
/// exogenous regressors, then its coefficients at the end. The ring (its
/// null target and its gap), the design read from it and the fit all move
/// these.
#[test]
fn ar_golden() {
    let mut m = Ar::new(ArCfg {
        n_targets: 1,
        n_features: 2,
        lags: vec![1, 2],
        fit_intercept: true,
        decay: Decay::Halflife(15.0),
        ridge: 1e-6,
        min_weight: 2.0,
        max_state_bytes: None,
        select: None,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        spacing: None,
    })
    .unwrap();
    let mut got = signature(&mut m, 0);
    got.extend(&m.coefficients().unwrap()[0]);
    check("ar", &got, GOLDEN_AR);
}

/// `vector_ar` on the same stream: a VAR(2) of the target and the first
/// feature under decay, the second feature exogenous, with a Granger test
/// and the coefficients' variances: both predictions and the test's
/// statistic and p-value at the three rows, then the
/// coefficients and their variances at the end. The ring (the null target
/// is an incomplete row, the gap ages it), the moments' Gram and the
/// tails all move these.
#[test]
fn vector_ar_golden() {
    let mut m = VectorAr::new(VectorArCfg {
        n_targets: 2,
        n_features: 1,
        lags: 2,
        fit_intercept: true,
        decay: Decay::Halflife(15.0),
        ridge: 0.0,
        min_weight: 2.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        max_state_bytes: None,
        select: None,
        causality: vec![VectorArTest {
            caused: vec![0],
            causing: vec![1],
        }],
        causality_kind: CausalityKind::F,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
    })
    .unwrap();
    m.set_keep_factor(true);
    let mut got = Vec::new();
    for (i, (x, y, d, w)) in stream().into_iter().enumerate() {
        let step = m.step(&x[1..], &[y[0], Some(x[0])], d, w);
        if matches!(i, 20 | 45 | 59) {
            got.extend(&step.pred);
            if let Some(Extra::VectorAr { values }) = &step.extra {
                got.extend(values);
            }
        }
    }
    for c in m.coefficients().unwrap() {
        got.extend(c);
    }
    if let Some(CoefVariance::Absolute(v)) = m.coef_variance() {
        for c in v {
            got.extend(c);
        }
    }
    check("vector_ar", &got, GOLDEN_VECTOR_AR);
}

/// `gmm` on the same stream's two features, one full component under decay:
/// the row's log-density and Mahalanobis distance at the signature's rows,
/// then the fitted mean and covariance. The stream's features are
/// independent noise, so one component is what it holds; two would never
/// start (`cluster/gmm_tests.rs` holds two on separated rows).
#[test]
fn gmm_golden() {
    let mut m = Gmm::new(GmmCfg {
        decay: Decay::Halflife(40.0),
        ..GmmCfg::new(2, 1, GmmCovariance::Full)
    })
    .unwrap();
    let mut got = signature(&mut m, 1);
    let p = m.parameters().unwrap();
    got.extend(&p.means);
    got.extend(&p.covs);
    let mut d = Gmm::new(GmmCfg {
        decay: Decay::Halflife(40.0),
        ..GmmCfg::new(2, 1, GmmCovariance::Diag)
    })
    .unwrap();
    got.extend(signature(&mut d, 2));
    check("gmm", &got, GOLDEN_GMM);
}

/// `spectral` on the same stream's target: its power at three frequencies
/// under decay, its null target and its gap among the rows. Held to the
/// golden tolerance, not the bit: the decay factor is the platform's
/// `exp2`, whose last bit differs between platforms (Windows Server 2022's
/// `ucrtbase.dll` against Apple's and glibc's), and the power at 0.1 moves
/// 84 ulps for one ulp of `λ` (measured on aarch64 by moving the half-life:
/// `d ln P / d ln λ ≈ 105`, the ages of the rows it weighs, a property of
/// the estimate rather than of its arithmetic), so Server 2022 read it 7
/// ulps away.
#[test]
fn spectral_golden() {
    let got = spectral_rows(Decay::Halflife(15.0));
    check("spectral", &got, GOLDEN_SPECTRAL);
}

/// The same without a decay. Its trigonometry is the `libm` crate's and
/// nothing decays, so no platform library is called: the same bits on
/// every platform.
#[test]
fn spectral_undecayed_golden() {
    let got = spectral_rows(Decay::Halflife(f64::INFINITY));
    check_bits("spectral_undecayed", &got, GOLDEN_SPECTRAL_UNDECAYED);
}

fn spectral_rows(decay: Decay) -> Vec<f64> {
    let mut m = Spectral::new(SpectralCfg {
        n_targets: 1,
        frequencies: vec![0.0, 0.1, 0.5],
        spacing: 1.0,
        decay,
        method: rheon_core::SpectralMethod::Dft,
        scaling: SpectralScaling::Density,
        detrend: true,
        min_weight: 0.0,
        max_state_bytes: None,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
    })
    .unwrap();
    let mut got = signature_of(&mut m, 1, false);
    got.extend(&m.powers()[0]);
    got
}

/// `sarima` on the same stream, its two paths: the exact filter at given
/// parameters, an ARIMA(1,1,1) with a seasonal autoregression at a season
/// of 4 and the two features as regressors; and the estimator, an AR(1)
/// with the regressors whose start is gated at a loose bound so it opens
/// inside the stream, then its fit at the end. The null target is a slot
/// not observed, and the gap of 25 clock units is 25 slots predicted
/// through.
#[test]
fn sarima_golden() {
    let cfg = |order, seasonal_order, params, estimate| SarimaCfg {
        n_targets: 1,
        n_features: 2,
        order,
        seasonal_order,
        params,
        spacing: 1.0,
        min_weight: 0.0,
        max_state_bytes: None,
        decay: rheon_core::Decay::Halflife(f64::INFINITY),
        estimate,
    };
    let given = SarimaParams {
        exog: vec![1.5, -0.75],
        ar: vec![0.3],
        ma: vec![0.2],
        seasonal_ar: vec![0.1],
        seasonal_ma: vec![],
        sigma2: 0.01,
    };
    let mut m = Sarima::new(cfg([1, 1, 1], [1, 0, 0, 4], vec![given], None)).unwrap();
    let mut got = signature(&mut m, 0);
    let estimate = SarimaEstimate {
        // The bound loose: this checks the plumbing, not the accuracy, which the oracle tests hold
        // at the default max_se. The stationarity transform off: the series' level, with no
        // constant, is read by an AR(1) near 1, which with the transform on is never inside
        // the region by two standard errors (PLAN 584 M12-6).
        max_se: 1e3,
        enforce_stationarity: false,
        ..SarimaEstimate::default()
    };
    let mut m = Sarima::new(cfg([1, 0, 0], [0, 0, 0, 0], vec![], Some(estimate))).unwrap();
    got.extend(signature(&mut m, 0));
    let fit = m.params(0).expect("the start opens inside the stream");
    got.extend(fit.exog.iter().chain(&fit.ar).chain([&fit.sigma2]));
    check("sarima", &got, GOLDEN_SARIMA);
}

/// `expectile` on the same stream: an upper expectile under decay whose
/// first 15 learned rows are refit, then the fit at the end.
#[test]
fn expectile_golden() {
    let cfg = ExpectileCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        expectile: 0.85,
        ridge: 1e-6,
        min_weight: 3.0,
        refit_rows: 15,
        refit_clock: None,
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        max_state_bytes: None,
        adaptive_refit: false,
        solve_every: None,
        max_rows_between_solves: None,
        standardize: true,
    };
    let mut m = Expectile::new(cfg).unwrap();
    let mut got = signature(&mut m, 0);
    got.extend(&m.coefficients()[0]);
    check("expectile", &got, GOLDEN_EXPECTILE);
}

/// The default a bank spec gets: the upper expectile above with the
/// adaptive refit in place of a count.
#[test]
fn expectile_adaptive_golden() {
    let cfg = ExpectileCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        expectile: 0.85,
        ridge: 1e-6,
        min_weight: 3.0,
        refit_rows: 0,
        refit_clock: None,
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        max_state_bytes: None,
        adaptive_refit: true,
        solve_every: None,
        max_rows_between_solves: None,
        standardize: true,
    };
    let mut m = Expectile::new(cfg).unwrap();
    let mut got = signature(&mut m, 0);
    got.extend(&m.coefficients()[0]);
    check("expectile_adaptive", &got, GOLDEN_EXPECTILE_ADAPTIVE);
}

/// A window of twelve rows at a lower level, refit exactly on every row.
#[test]
fn expectile_window_golden() {
    let mut m = Expectile::new(ExpectileCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        min_weight: 3.0,
        window_clock: None,
        closed: WindowClosed::Right,
        max_state_bytes: None,
        decay: Decay::Halflife(f64::INFINITY),
        expectile: 0.2,
        ridge: 1e-6,
        refit_rows: 0,
        refit_clock: None,
        window_rows: Some(12),
        adaptive_refit: false,
        solve_every: None,
        max_rows_between_solves: None,
        standardize: true,
    })
    .unwrap();
    let mut got = signature(&mut m, 0);
    got.extend(&m.coefficients()[0]);
    check("expectile_window", &got, GOLDEN_EXPECTILE_WINDOW);
}

/// `garch` on the stream run over and over (its start buffers 50 rows,
/// FIGARCH's 2,000, so the 60 alone would leave it a few): the variance,
/// the standardized residual and the forecast on three rows after the
/// start, then the fit at the end. Each with a cap too small to double its
/// start. A degenerate case, kept as an edge test (PLAN 550): the stream is
/// a linear target with no conditional variance, so the start's
/// likelihood-ratio statistic against constant variance is under its cut,
/// every start is withheld and buffered afresh, and every number is
/// withheld (PLAN 548). The realistic cases below pin the start's
/// optimizer, the step and its projection.
fn garch_signature(vol: GarchVol, dist: GarchDist, targeting: bool) -> Vec<f64> {
    let fig = vol == GarchVol::Figarch;
    let mut m = Garch::new(GarchCfg {
        n_inputs: 0,
        n_targets: 1,
        vol,
        dist,
        truncation: fig.then_some(20),
        variance_targeting: targeting,
        warm_rows: if fig { 2000 } else { 50 },
        warm_span: None,
        horizons: if vol == GarchVol::Egarch {
            Vec::new()
        } else {
            vec![4]
        },
        max_forecast_work: None,
        min_weight: 0.0,
        max_state_bytes: Some(if fig { 40_000 } else { 1700 }),
        adaptive_start: false,
        decay: rheon_core::Decay::Halflife(f64::INFINITY),
    })
    .unwrap();
    let rows = stream();
    let n = if fig { 2700 } else { 180 };
    let mut got = Vec::new();
    for i in 0..n {
        let (_, y, d, w) = rows[i % 60];
        let step = m.step(&[], &y, d, w);
        if [n - 110, n - 50, n - 1].contains(&i) {
            got.extend(&step.pred);
        }
    }
    got.extend(&m.coefficients()[0]);
    got
}

/// `tdigest` on the stream run five times at the smallest compression,
/// whose buffer merges every 80 rows: the three levels and their tail means
/// on three rows, each past a merge, one with a full buffer's merge just
/// made. The merge's limit, its centroid means, the read's interpolation and
/// the tail's partial mass move every one;
/// no libm call is in it, so it is held to the bit.
#[test]
fn tdigest_golden() {
    let mut m = TDigestModel::new(TDigestModelCfg {
        n_targets: 1,
        compression: 10.0,
        levels: vec![0.05, 0.25, 0.95],
        max_state_bytes: None,
        decay: Decay::Halflife(f64::INFINITY),
    })
    .unwrap();
    let rows = stream();
    let mut got = Vec::new();
    for i in 0..300 {
        let (_, y, d, w) = rows[i % 60];
        let step = m.step(&[], &y, d, w);
        if [150, 170, 299].contains(&i) {
            got.extend(&step.pred);
        }
    }
    check_bits("tdigest", &got, GOLDEN_TDIGEST);
}

/// `tdigest`'s decayed form, a half-life of 20 clock units, on the same
/// rows: the levels, tail means and `n_eff` on three rows past merges. The
/// factor is the `libm` crate's, and the forward scale passes its ceiling
/// and is brought down by a power of two on the way, so it is held to the
/// bit.
#[test]
fn tdigest_decayed_golden() {
    let mut m = TDigestModel::new(TDigestModelCfg {
        n_targets: 1,
        compression: 10.0,
        levels: vec![0.05, 0.25, 0.95],
        max_state_bytes: None,
        decay: Decay::Halflife(20.0),
    })
    .unwrap();
    let rows = stream();
    let mut got = Vec::new();
    for i in 0..1_500 {
        let (_, y, d, w) = rows[i % 60];
        let step = m.step(&[], &y, d, w);
        if [150, 170, 1_499].contains(&i) {
            got.extend(&step.pred);
            got.push(step.n_eff);
        }
    }
    check_bits("tdigest_decayed", &got, GOLDEN_TDIGEST_DECAYED);
}

/// `ddsketch` on the stream run five times: plain, under a row window of
/// 40 and under a clock window of 80 units, the three levels and their tail
/// means on three rows each. The key's logarithm, the representative's
/// power and the partial-mass walk move every one; no libm call is in it,
/// so it is held to the bit.
#[test]
fn ddsketch_golden() {
    let mut got = Vec::new();
    for (rows, clock) in [(None, None), (Some(40), None), (None, Some(80.0))] {
        let mut m = DdSketchModel::new(DdSketchModelCfg {
            n_targets: 1,
            relative_accuracy: 0.01,
            levels: vec![0.05, 0.25, 0.95],
            window_rows: rows,
            window_clock: clock,
            closed: WindowClosed::Right,
            decay: Decay::Halflife(f64::INFINITY),
            max_state_bytes: None,
        })
        .unwrap();
        let stream = stream();
        for i in 0..300 {
            let (_, y, d, w) = stream[i % 60];
            let step = m.step(&[], &y, d, w);
            if [150, 170, 299].contains(&i) {
                got.extend(&step.pred);
            }
        }
    }
    check_bits("ddsketch", &got, GOLDEN_DDSKETCH);
}

/// `isotonic` of the stream's target on its first feature, over the 60
/// rows five times (so every `x` is tied five times by the end), pooled,
/// under a row window and under a clock window, increasing and
/// decreasing: no decay, so no `libm`, and the same bits everywhere.
#[test]
fn isotonic_golden() {
    let mut got = Vec::new();
    for (rows, clock, increasing) in [
        (None, None, true),
        (Some(40), None, false),
        (None, Some(80.0), true),
    ] {
        let mut m = Isotonic::new(IsotonicCfg {
            n_targets: 1,
            increasing,
            y_min: None,
            y_max: Some(2.0),
            out_of_bounds: IsotonicOutOfBounds::Clip,
            min_weight: 0.0,
            window_rows: rows,
            window_clock: clock,
            closed: WindowClosed::Right,
            decay: Decay::Halflife(f64::INFINITY),
            max_state_bytes: None,
        })
        .unwrap();
        let stream = stream();
        for i in 0..300 {
            let (x, y, d, w) = &stream[i % 60];
            let step = m.step(&x[..1], y, *d, *w);
            if [20, 150, 170, 299].contains(&i) {
                got.extend(&step.pred);
            }
        }
    }
    check_bits("isotonic", &got, GOLDEN_ISOTONIC);
}

/// `knn_regressor` over the 60 rows five times: uniform Euclidean
/// neighbors on the window's own scale in a row window, distance weights
/// on the Manhattan metric at given scales, and a clock window whose rows
/// repeat (a neighbor at distance 0). No decay and no kernel: square
/// roots and quotients alone, so the same bits everywhere.
#[test]
fn knn_regressor_golden() {
    let mut got = Vec::new();
    for (k, weights, metric, scale, rows, clock) in [
        (
            5,
            KnnWeights::Uniform,
            KnnMetric::Euclidean,
            None,
            Some(40),
            None,
        ),
        (
            3,
            KnnWeights::Distance,
            KnnMetric::Manhattan,
            Some(vec![0.5, 2.0]),
            Some(25),
            None,
        ),
        (
            4,
            KnnWeights::Distance,
            KnnMetric::Euclidean,
            None,
            None,
            Some(80.0),
        ),
    ] {
        let mut m = KnnRegressor::new(KnnRegressorCfg {
            knn: KnnCfg {
                n_features: 2,
                n_neighbors: k,
                weights,
                metric,
                scale,
                window_rows: rows,
                window_clock: clock,
                ..KnnCfg::default()
            },
            n_targets: 1,
            aggregation: KnnAggregation::Mean,
        })
        .unwrap();
        let stream = stream();
        for i in 0..300 {
            let (x, y, d, w) = &stream[i % 60];
            let step = m.step(x, y, *d, *w);
            if [20, 150, 170, 299].contains(&i) {
                got.extend(&step.pred);
                got.push(step.n_eff);
            }
        }
    }
    check_bits("knn_regressor", &got, GOLDEN_KNN_REGRESSOR);
}

/// The neighbor-only RBF of `knn_regressor`: a thin-plate spline at its
/// least degree in a row window, and a Gaussian of degree 0 with smoothing
/// under a decay in a clock window. The kernels and the decay are the
/// platform's `ln`, `exp` and `exp2`, so held to the golden files'
/// tolerance.
#[test]
fn knn_regressor_rbf_golden() {
    let mut got = Vec::new();
    for (k, rbf, rows, clock, decay) in [
        (8, RbfCfg::default(), Some(40), None, f64::INFINITY),
        (
            10,
            RbfCfg {
                kernel: RbfKernel::Gaussian,
                epsilon: Some(1.5),
                degree: Some(0),
                smoothing: 0.1,
            },
            None,
            Some(30.0),
            20.0,
        ),
    ] {
        let mut m = KnnRegressor::new(KnnRegressorCfg {
            knn: KnnCfg {
                n_features: 2,
                n_neighbors: k,
                window_rows: rows,
                window_clock: clock,
                decay: Decay::Halflife(decay),
                ..KnnCfg::default()
            },
            n_targets: 1,
            aggregation: KnnAggregation::Rbf(rbf),
        })
        .unwrap();
        let stream = stream();
        for i in 0..120 {
            let (x, y, d, w) = &stream[i % 60];
            let step = m.step(x, y, *d, *w);
            if [20, 45, 59, 119].contains(&i) {
                got.extend(&step.pred);
                got.push(step.n_eff);
            }
        }
    }
    check("knn_regressor_rbf", &got, GOLDEN_KNN_REGRESSOR_RBF);
}

/// `knn_classifier` of the sign of the stream's target, and of a third
/// class past 1, by uniform and by distance votes in a row window.
#[test]
fn knn_classifier_golden() {
    let mut got = Vec::new();
    for weights in [KnnWeights::Uniform, KnnWeights::Distance] {
        let mut m = KnnClassifier::new(KnnClassifierCfg {
            knn: KnnCfg {
                n_features: 2,
                n_neighbors: 5,
                weights,
                window_rows: Some(30),
                ..KnnCfg::default()
            },
            n_classes: 3,
        })
        .unwrap();
        let stream = stream();
        for i in 0..120 {
            let (x, y, d, w) = &stream[i % 60];
            let c = y[0].map(|v| f64::from(u8::from(v > 0.0)) + f64::from(u8::from(v > 1.0)));
            let step = m.step(x, &[c], *d, *w);
            if [20, 45, 59, 119].contains(&i) {
                got.extend(&step.pred);
            }
        }
    }
    check_bits("knn_classifier", &got, GOLDEN_KNN_CLASSIFIER);
}

/// `hoeffding_tree_classifier` over a 3-class stream under info gain + NBA
/// and gini + majority: pure `libm`, so held to the bit everywhere.
#[test]
fn hoeffding_tree_classifier_golden() {
    let mut got = Vec::new();
    for (criterion, leaf_pred) in [
        (SplitCriterion::InfoGain, LeafPrediction::NaiveBayesAdaptive),
        (SplitCriterion::Gini, LeafPrediction::MajorityClass),
    ] {
        let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            n_features: 2,
            n_classes: 3,
            grace_period: 20.0,
            delta: 1e-2,
            tau: 0.05,
            split_criterion: criterion,
            leaf_prediction: leaf_pred,
            nb_threshold: 0.0,
            n_splits: 10,
            min_branch_fraction: 0.01,
            max_share_to_split: 0.99,
            merit_preprune: true,
            max_depth: None,
            min_weight: 0.0,
            max_state_bytes: None,
            ..HoeffdingTreeClassifierCfg::default()
        })
        .unwrap();
        let mut s = 20261127u64;
        for i in 0..300 {
            let x = [lcg(&mut s) * 2.0, lcg(&mut s) * 2.0];
            let signal = 1.5 * x[0] - 0.8 * x[1] + 0.1 * lcg(&mut s);
            let cls = if signal < -0.5 {
                0.0
            } else if signal < 0.5 {
                1.0
            } else {
                2.0
            };
            let y = if i == 31 { None } else { Some(cls) };
            let w = if i % 13 == 4 {
                0.0
            } else {
                0.5 + 0.5 * (i % 3) as f64
            };
            let step = m.step(&x, &[y], 1.0, w);
            if [20, 120, 299].contains(&i) {
                got.extend(&step.pred);
            }
        }
        assert!(m.n_leaves() > 1, "classifier golden should split");
    }
    check_bits(
        "hoeffding_tree_classifier",
        &got,
        GOLDEN_HOEFFDING_TREE_CLASSIFIER,
    );
}

/// `hoeffding_tree_regressor` over a 2-target stream with QO splits:
/// pure `libm`, so held to the bit everywhere.
#[test]
fn hoeffding_tree_regressor_golden() {
    let mut m = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
        n_features: 2,
        n_targets: 2,
        grace_period: 20.0,
        delta: 1e-2,
        tau: 0.05,
        radius: Some(0.25),
        max_slots: 32,
        min_child_weight: 5.0,
        merit_preprune: true,
        max_depth: None,
        min_weight: 0.0,
        max_state_bytes: None,
        leaf_prediction: rheon_core::RegLeafPrediction::Mean,
        ..Default::default()
    })
    .unwrap();
    let mut got = Vec::new();
    let mut s = 20261128u64;
    for i in 0..300 {
        let x = [lcg(&mut s) * 2.0, lcg(&mut s) * 2.0];
        let y0 = 2.0 * x[0] - x[1] + 0.1 * lcg(&mut s);
        let y1 = -1.5 * x[1] + 0.5 * x[0] + 0.1 * lcg(&mut s);
        let y = [(i != 31).then_some(y0), (i != 47).then_some(y1)];
        let w = if i % 13 == 4 {
            0.0
        } else {
            0.5 + 0.5 * (i % 3) as f64
        };
        let step = m.step(&x, &y, 1.0, w);
        if [20, 120, 299].contains(&i) {
            got.extend(&step.pred);
        }
    }
    assert!(
        m.n_leaves(0) > 1 && m.n_leaves(1) > 1,
        "regressor golden should split"
    );
    check_bits(
        "hoeffding_tree_regressor",
        &got,
        GOLDEN_HOEFFDING_TREE_REGRESSOR,
    );
}

/// `amf_classifier` over a 3-class stream, aggregated and not, with a
/// missing label and rows of weight 0: CTW's weights are `libm`'s, so held
/// to the bit everywhere.
#[test]
fn amf_classifier_golden() {
    let mut got = Vec::new();
    for agg in [true, false] {
        let mut m = AmfClassifier::new(AmfClassifierCfg {
            n_features: 2,
            n_classes: 3,
            n_estimators: 4,
            use_aggregation: agg,
            seed: 11,
            ..Default::default()
        })
        .unwrap();
        let mut s = 20261210u64;
        for i in 0..300 {
            let x = [lcg(&mut s) * 2.0, lcg(&mut s) * 2.0];
            let signal = 1.5 * x[0] - 0.8 * x[1] + 0.1 * lcg(&mut s);
            let cls = if signal < -0.5 {
                0.0
            } else if signal < 0.5 {
                1.0
            } else {
                2.0
            };
            let y = if i == 31 { None } else { Some(cls) };
            let w = if i % 13 == 4 {
                0.0
            } else {
                0.5 + 0.5 * (i % 3) as f64
            };
            let step = m.step(&x, &[y], 1.0, w);
            if [20, 120, 299].contains(&i) {
                got.extend(&step.pred);
            }
        }
        assert!(m.total_nodes() > 4, "classifier golden should split");
    }
    check_bits("amf_classifier", &got, GOLDEN_AMF_CLASSIFIER);
}

/// `amf_regressor` over a 2-target stream under each step scale, with
/// missing targets and rows of weight 0: CTW's weights are `libm`'s and the
/// scales a square root, so held to the bit everywhere. The stream's `sin` is
/// `libm`'s too: the platforms' own `sin` differ in the last bit on 14 of these
/// 300 rows (macOS against `libm`), so a stream built from it is not the same
/// stream on every platform, and a bit-held golden is then a different test on
/// each (CI at 47f024631: 1 ulp at `amf_regressor[8]` on Linux and Windows).
#[test]
fn amf_regressor_golden() {
    let mut got = Vec::new();
    for step_scale in [
        AmfStepScale::Residual,
        AmfStepScale::Target,
        AmfStepScale::Absolute,
    ] {
        let mut m = AmfRegressor::new(AmfRegressorCfg {
            n_features: 2,
            n_targets: 2,
            n_estimators: 4,
            step_scale,
            // The forest's default rose to 64 MiB (PLAN 694); the golden
            // was frozen at 256 KiB, where its trees reach the cap, and
            // keeps it so the capped path stays held to the bit.
            max_state_bytes: Some(262_144),
            seed: 11,
            ..Default::default()
        })
        .unwrap();
        let mut s = 20261211u64;
        for i in 0..300 {
            let x = [lcg(&mut s) * 2.0, lcg(&mut s) * 2.0];
            let y0 = libm::sin(2.0 * x[0]) - x[1] + 0.1 * lcg(&mut s);
            let y1 = -1.5 * x[1] * x[0] + 0.5 * x[0] + 0.1 * lcg(&mut s);
            let y = [(i != 31).then_some(y0), (i != 47).then_some(y1)];
            let w = if i % 13 == 4 {
                0.0
            } else {
                0.5 + 0.5 * (i % 3) as f64
            };
            let step = m.step(&x, &y, 1.0, w);
            if [20, 120, 299].contains(&i) {
                got.extend(&step.pred);
            }
        }
        assert!(m.total_nodes() > 8, "regressor golden should split");
    }
    check_bits("amf_regressor", &got, GOLDEN_AMF_REGRESSOR);
}

/// `hat_classifier` over a 3-class stream whose classes move on by one at
/// row 200, with a missing label and rows of weight 0, with and without
/// bootstrap weights: the split bounds and draws are `libm`'s and the
/// Philox stream's, so held to the bit everywhere.
#[test]
fn hat_classifier_golden() {
    let mut got = Vec::new();
    for bootstrap_sampling in [true, false] {
        let mut m = HatClassifier::new(HatClassifierCfg {
            n_features: 2,
            n_classes: 3,
            grace_period: 25.0,
            delta: 1e-3,
            drift_window_threshold: 40,
            adwin_max_width: 128,
            bootstrap_sampling,
            seed: 11,
            ..Default::default()
        })
        .unwrap();
        let mut s = 20261219u64;
        for i in 0..400 {
            let x = [lcg(&mut s) * 2.0, lcg(&mut s) * 2.0];
            let signal = 1.5 * x[0] - 0.8 * x[1] + 0.1 * lcg(&mut s);
            let cls = if signal < -0.5 {
                0.0
            } else if signal < 0.5 {
                1.0
            } else {
                2.0
            };
            let cls = if i >= 200 { (cls + 1.0) % 3.0 } else { cls };
            let y = if i == 31 { None } else { Some(cls) };
            let w = if i % 13 == 4 {
                0.0
            } else {
                0.5 + 0.5 * (i % 3) as f64
            };
            let step = m.step(&x, &[y], 1.0, w);
            if [20, 150, 260, 399].contains(&i) {
                got.extend(&step.pred);
            }
        }
        assert!(
            m.n_alternate_trees() > 0,
            "classifier golden should grow an alternate"
        );
    }
    check_bits("hat_classifier", &got, GOLDEN_HAT_CLASSIFIER);
}

/// `hat_regressor` over a 2-target stream whose targets change sign at
/// row 200, with missing targets and rows of weight 0, under each leaf
/// prediction: held to the bit everywhere, as `hat_classifier` is.
#[test]
fn hat_regressor_golden() {
    let mut got = Vec::new();
    for leaf_prediction in [
        RegLeafPrediction::Mean,
        RegLeafPrediction::Model,
        RegLeafPrediction::Adaptive,
    ] {
        let mut m = HatRegressor::new(HatRegressorCfg {
            n_features: 2,
            n_targets: 2,
            grace_period: 25.0,
            delta: 1e-3,
            drift_window_threshold: 40,
            adwin_max_width: 128,
            adwin_delta: 0.05,
            leaf_prediction,
            seed: 11,
            ..Default::default()
        })
        .unwrap();
        let mut s = 20261220u64;
        for i in 0..400 {
            let x = [lcg(&mut s) * 2.0, lcg(&mut s) * 2.0];
            let sign = if i >= 200 { -1.0 } else { 1.0 };
            let y0 = sign * (if x[0] > 0.0 { 2.0 + x[1] } else { -1.0 - x[1] }) + 0.1 * lcg(&mut s);
            let y1 = sign * (0.5 * x[0] - x[1]) + 0.1 * lcg(&mut s);
            let y = [(i != 31).then_some(y0), (i != 47).then_some(y1)];
            let w = if i % 13 == 4 {
                0.0
            } else {
                0.5 + 0.5 * (i % 3) as f64
            };
            let step = m.step(&x, &y, 1.0, w);
            if [20, 150, 260, 399].contains(&i) {
                got.extend(&step.pred);
            }
        }
        assert!(
            m.n_alternate_trees() > 0,
            "regressor golden should grow an alternate"
        );
    }
    check_bits("hat_regressor", &got, GOLDEN_HAT_REGRESSOR);
}

/// `sgt_classifier` over a stream of three classes, with a missing label
/// and rows of weight 0, as one tree of logits (the first two classes) and
/// as softmax trees: the sigmoid and softmax are `libm`'s and the split
/// test's survival function is the crate's own, so held to the bit
/// everywhere.
#[test]
fn sgt_classifier_golden() {
    let mut got = Vec::new();
    for n_classes in [2usize, 3] {
        let mut m = SgtClassifier::new(SgtClassifierCfg {
            n_features: 2,
            n_classes,
            grace_period: 25.0,
            delta: 1e-3,
            gamma: 0.1,
            max_bins: 16,
            ..Default::default()
        })
        .unwrap();
        let mut s = 20261221u64;
        for i in 0..400 {
            let x = [lcg(&mut s) * 2.0, lcg(&mut s) * 2.0];
            let signal = 1.5 * x[0] - 0.8 * x[1] * x[0] + 0.1 * lcg(&mut s);
            let cls = if signal < -0.3 {
                0.0
            } else if signal < 0.3 || n_classes == 2 {
                1.0
            } else {
                2.0
            };
            let y = if i == 31 { None } else { Some(cls) };
            let w = if i % 13 == 4 {
                0.0
            } else {
                0.5 + 0.5 * (i % 3) as f64
            };
            let step = m.step(&x, &[y], 1.0, w);
            if [20, 150, 260, 399].contains(&i) {
                got.extend(&step.pred);
            }
        }
        assert!(m.n_splits() > 0, "classifier golden should split");
    }
    check_bits("sgt_classifier", &got, GOLDEN_SGT_CLASSIFIER);
}

/// `sgt_regressor` over a 2-target stream with missing targets and rows of
/// weight 0, its bins sized by each feature's spread and fixed: held to
/// the bit everywhere, as `sgt_classifier` is.
#[test]
fn sgt_regressor_golden() {
    let mut got = Vec::new();
    for radius in [None, Some(0.25)] {
        let mut m = SgtRegressor::new(SgtRegressorCfg {
            n_features: 2,
            n_targets: 2,
            grace_period: 25.0,
            delta: 1e-3,
            gamma: 0.1,
            max_bins: 16,
            radius,
            ..Default::default()
        })
        .unwrap();
        let mut s = 20261222u64;
        for i in 0..400 {
            let x = [lcg(&mut s) * 2.0, lcg(&mut s) * 2.0];
            let y0 = (if x[0] > 0.0 { 2.0 + x[1] } else { -1.0 - x[1] }) + 0.1 * lcg(&mut s);
            let y1 = 0.5 * x[0] - x[1] + 0.1 * lcg(&mut s);
            let y = [(i != 31).then_some(y0), (i != 47).then_some(y1)];
            let w = if i % 13 == 4 {
                0.0
            } else {
                0.5 + 0.5 * (i % 3) as f64
            };
            let step = m.step(&x, &y, 1.0, w);
            if [20, 150, 260, 399].contains(&i) {
                got.extend(&step.pred);
            }
        }
        assert!(m.n_splits() > 0, "regressor golden should split");
    }
    check_bits("sgt_regressor", &got, GOLDEN_SGT_REGRESSOR);
}

/// `amrules` over a 2-target stream with missing targets and rows of
/// weight 0: ordered with adaptive consequents, drift detectors and the
/// anomaly filter, then unordered with the mean consequent and bins of a
/// fixed width. Its Hoeffding bound and anomaly score read `libm::log`, so
/// it is held to the bit everywhere.
#[test]
fn amrules_golden() {
    let mut got = Vec::new();
    for (ordered, mean, radius) in [(true, false, None), (false, true, Some(0.25))] {
        let mut m = AmRules::new(AmRulesCfg {
            n_features: 2,
            n_targets: 2,
            n_min: 25.0,
            delta: 1e-3,
            m_min: 10.0,
            max_slots: 16,
            ordered_rule_set: ordered,
            pred_type: if mean {
                RegLeafPrediction::Mean
            } else {
                RegLeafPrediction::Adaptive
            },
            radius,
            ..Default::default()
        })
        .unwrap();
        let mut s = 20261219u64;
        for i in 0..400 {
            let x = [lcg(&mut s) * 2.0, lcg(&mut s) * 2.0];
            let y0 = (if x[0] > 0.0 { 2.0 + x[1] } else { -1.0 - x[1] }) + 0.1 * lcg(&mut s);
            let y1 = 0.5 * x[0] - x[1] + 0.1 * lcg(&mut s);
            let y = [(i != 31).then_some(y0), (i != 47).then_some(y1)];
            let w = if i % 13 == 4 {
                0.0
            } else {
                0.5 + 0.5 * (i % 3) as f64
            };
            let step = m.step(&x, &y, 1.0, w);
            if [20, 150, 260, 399].contains(&i) {
                got.extend(&step.pred);
            }
        }
        assert!(m.total_rules() > 0, "the golden should grow a rule");
    }
    check_bits("amrules", &got, GOLDEN_AMRULES);
}

/// `arf_classifier` over a 3-class stream whose classes turn halfway, with
/// missing labels and rows of weight 0: the adaptive naive Bayes leaf and a
/// weighted vote, then the majority leaf, Gini and an unweighted vote. Its
/// subspace size and Hoeffding bound read `libm`, so it is held to the bit
/// everywhere.
#[test]
fn arf_classifier_golden() {
    let mut got = Vec::new();
    for (adaptive, weighted) in [(true, true), (false, false)] {
        let mut m = ArfClassifier::new(ArfClassifierCfg {
            n_features: 3,
            n_classes: 3,
            n_models: 5,
            grace_period: 20.0,
            weighted_vote: weighted,
            split_criterion: if adaptive {
                SplitCriterion::InfoGain
            } else {
                SplitCriterion::Gini
            },
            leaf_prediction: if adaptive {
                LeafPrediction::NaiveBayesAdaptive
            } else {
                LeafPrediction::MajorityClass
            },
            seed: 7,
            ..Default::default()
        })
        .unwrap();
        let mut s = 20261219u64;
        for i in 0..600 {
            let x = [lcg(&mut s) * 2.0, lcg(&mut s) * 2.0, lcg(&mut s)];
            let c = f64::from(u8::from(x[0] > x[1])) + f64::from(u8::from(x[0] + x[1] > 0.0));
            let c = if i < 300 { c } else { (c + 1.0) % 3.0 };
            let y = [(i % 29 != 5).then_some(c)];
            let w = if i % 13 == 4 {
                0.0
            } else {
                0.5 + 0.5 * (i % 3) as f64
            };
            let step = m.step(&x, &y, 1.0, w);
            if [40, 250, 420, 599].contains(&i) {
                got.extend(&step.pred);
            }
        }
        assert!(m.total_branches() > 0, "the golden should split");
        assert!(m.n_drifts_detected() > 0, "the turn should be detected");
    }
    check_bits("arf_classifier", &got, GOLDEN_ARF_CLASSIFIER);
}

/// `arf_regressor` over a 2-target stream whose sign turns halfway, with
/// missing targets and rows of weight 0: the median over adaptive leaves,
/// then the error-weighted mean over the leaves' means at a fixed radius.
/// Held to the bit everywhere, as the classifier is.
#[test]
fn arf_regressor_golden() {
    let mut got = Vec::new();
    for (median, radius) in [(true, None), (false, Some(0.25))] {
        let mut m = ArfRegressor::new(ArfRegressorCfg {
            n_features: 3,
            n_targets: 2,
            n_models: 5,
            grace_period: 30.0,
            max_slots: 16,
            aggregation: if median {
                ArfAggregation::Median
            } else {
                ArfAggregation::Mean
            },
            weighted_vote: !median,
            leaf_prediction: if median {
                RegLeafPrediction::Adaptive
            } else {
                RegLeafPrediction::Mean
            },
            radius,
            seed: 7,
            ..Default::default()
        })
        .unwrap();
        let mut s = 20261219u64;
        for i in 0..600 {
            let x = [lcg(&mut s) * 2.0, lcg(&mut s) * 2.0, lcg(&mut s)];
            let sign = if i < 300 { 1.0 } else { -1.0 };
            let y0 = sign * (if x[0] > 0.0 { 2.0 + x[1] } else { -1.0 - x[1] }) + 0.1 * lcg(&mut s);
            let y1 = sign * (0.5 * x[0] - x[1]) + 0.1 * lcg(&mut s);
            let y = [(i != 31).then_some(y0), (i != 47).then_some(y1)];
            let w = if i % 13 == 4 {
                0.0
            } else {
                0.5 + 0.5 * (i % 3) as f64
            };
            let step = m.step(&x, &y, 1.0, w);
            if [40, 250, 420, 599].contains(&i) {
                got.extend(&step.pred);
            }
        }
        assert!(m.total_branches() > 0, "the golden should split");
        assert!(m.n_drifts_detected() > 0, "the turn should be detected");
    }
    check_bits("arf_regressor", &got, GOLDEN_ARF_REGRESSOR);
}

/// A 3-class stream for the online wrappers' goldens: the classes turn
/// halfway, every 29th label is missing, every 13th row weighs 0, and the
/// weights cycle 0.5, 1, 1.5, so the calibration reads a likelihood to a
/// power below 1. The pooled read is pinned at four rows.
fn ensemble_classes<M: OnlineModel>(m: &mut M) -> Vec<f64> {
    let mut got = Vec::new();
    let mut s = 20261219u64;
    for i in 0..600 {
        let x = [lcg(&mut s) * 2.0, lcg(&mut s) * 2.0];
        let c = f64::from(u8::from(x[0] > x[1])) + f64::from(u8::from(x[0] + x[1] > 0.0));
        let c = if i < 300 { c } else { (c + 1.0) % 3.0 };
        let y = [(i % 29 != 5).then_some(c)];
        let w = if i % 13 == 4 {
            0.0
        } else {
            0.5 + 0.5 * (i % 3) as f64
        };
        let d = if i % 17 == 9 { 3.0 } else { 1.0 };
        let step = m.step(&x, &y, d, w);
        if [40, 250, 420, 599].contains(&i) {
            got.extend(&step.pred);
            got.push(step.n_eff);
        }
    }
    got
}

fn ensemble_ew_class(h: f64) -> EnsembleBase {
    EnsembleBase::EwClass(Box::new(
        EwClass::new(EwClassCfg {
            n_features: 2,
            n_classes: 3,
            decay: Decay::Halflife(h),
            min_weight: 0.0,
            covariance: Covariance::Diagonal,
            precision_prior: 0.1,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            shrinkage: None,
        })
        .unwrap(),
    ))
}

fn ensemble_tree_classifier() -> EnsembleBase {
    EnsembleBase::HoeffdingTreeClassifier(Box::new(
        HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            n_features: 2,
            n_classes: 3,
            grace_period: 20.0,
            min_weight: 0.0,
            ..Default::default()
        })
        .unwrap(),
    ))
}

/// `online_bagging_classifier`: leveraging bagging's `me` rule over a
/// decaying `ew_class`, calibrated; then ADWIN bagging over trees, the
/// calibration off.
#[test]
fn online_bagging_classifier_golden() {
    let mut m = BaggingClassifierModel::over(
        OnlineBaggingClassifierCfg {
            n_classes: 3,
            n_models: 4,
            method: BaggingMethod::Leveraging(LeveragingRule::Me),
            lambda_value: 3.0,
            seed: 7,
            decay: Decay::Halflife(50.0),
            ..Default::default()
        },
        ensemble_ew_class(50.0),
    )
    .unwrap();
    let mut got = ensemble_classes(&mut m);
    let mut m = BaggingClassifierModel::over(
        OnlineBaggingClassifierCfg {
            n_classes: 3,
            n_models: 4,
            method: BaggingMethod::Adwin,
            seed: 7,
            calibration: false,
            ..Default::default()
        },
        ensemble_tree_classifier(),
    )
    .unwrap();
    got.extend(ensemble_classes(&mut m));
    assert!(m.n_drifts_detected() > 0, "the turn should be detected");
    check(
        "online_bagging_classifier",
        &got,
        GOLDEN_ONLINE_BAGGING_CLASSIFIER,
    );
}

/// `online_boosting_classifier`: BOLE over trees, calibrated; then Oza and
/// Russell's boosting over a decaying `ew_class`.
#[test]
fn online_boosting_classifier_golden() {
    let mut m = BoostingClassifierModel::over(
        OnlineBoostingClassifierCfg {
            n_classes: 3,
            n_models: 4,
            method: BoostingMethod::Bole,
            seed: 7,
            ..Default::default()
        },
        ensemble_tree_classifier(),
    )
    .unwrap();
    let mut got = ensemble_classes(&mut m);
    let mut m = BoostingClassifierModel::over(
        OnlineBoostingClassifierCfg {
            n_classes: 3,
            n_models: 4,
            seed: 7,
            decay: Decay::Halflife(50.0),
            ..Default::default()
        },
        ensemble_ew_class(50.0),
    )
    .unwrap();
    got.extend(ensemble_classes(&mut m));
    check(
        "online_boosting_classifier",
        &got,
        GOLDEN_ONLINE_BOOSTING_CLASSIFIER,
    );
}

/// An `ewridge` member as a spec builds a wrapper's base: the bound form,
/// whose first solve waits for a row a coefficient by Kish's size, and
/// `min_weight` on the output alone, which the wrapper holds. Under the
/// in-sample form a `min_weight` of 0 would let a member solve on its first
/// row, a near-singular read that carries a platform's last bit of `exp2`
/// far into its prediction.
fn spec_built_member(cfg: EwRidgeCfg) -> EwRidge {
    let n_targets = cfg.n_targets;
    let mut m = EwRidge::new(cfg).unwrap();
    OnlineModel::set_first_period_by_share(&mut m, true);
    m.set_inflation_form(InflationForm::Bound);
    m.set_target_min_weight(vec![0.0; n_targets]).unwrap();
    m.set_min_weight_output_only(true);
    m
}

/// `online_bagging_regressor` over two targets whose sign turns halfway,
/// with missing targets and rows of weight 0: Oza and Russell's bagging of
/// a decaying `ewridge`, the median; then leveraging bagging of trees.
#[test]
fn online_bagging_regressor_golden() {
    let run = |m: &mut BaggingRegressorModel| {
        let mut got = Vec::new();
        let mut s = 20261219u64;
        for i in 0..600 {
            let x = [lcg(&mut s), lcg(&mut s)];
            let sign = if i < 300 { 1.0 } else { -1.0 };
            let y = [
                (i % 23 != 5).then_some(sign * (2.0 * x[0] - x[1]) + 0.1 * lcg(&mut s)),
                (i % 31 != 7).then_some(x[0] * x[1] + 0.1 * lcg(&mut s)),
            ];
            let w = if i % 13 == 4 {
                0.0
            } else {
                0.5 + 0.5 * (i % 3) as f64
            };
            let d = if i % 17 == 9 { 3.0 } else { 1.0 };
            let step = m.step(&x, &y, d, w);
            if [40, 250, 420, 599].contains(&i) {
                got.extend(&step.pred);
                got.push(step.n_eff);
            }
        }
        got
    };
    let mut m = BaggingRegressorModel::over(
        OnlineBaggingRegressorCfg {
            n_targets: 2,
            n_models: 4,
            aggregation: EnsembleAggregation::Median,
            seed: 7,
            decay: Decay::Halflife(50.0),
            ..Default::default()
        },
        EnsembleBase::EwRidge(Box::new(spec_built_member(EwRidgeCfg {
            n_targets: 2,
            decay: Decay::Halflife(50.0),
            min_weight: 0.0,
            ..ewridge_cfg(true, 1e-3)
        }))),
    )
    .unwrap();
    let mut got = run(&mut m);
    let mut m = BaggingRegressorModel::over(
        OnlineBaggingRegressorCfg {
            n_targets: 2,
            n_models: 4,
            method: BaggingMethod::Leveraging(LeveragingRule::Bag),
            seed: 7,
            ..Default::default()
        },
        EnsembleBase::HoeffdingTreeRegressor(Box::new(
            HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
                n_features: 2,
                n_targets: 2,
                grace_period: 20.0,
                min_weight: 0.0,
                leaf_prediction: rheon_core::RegLeafPrediction::Mean,
                ..Default::default()
            })
            .unwrap(),
        )),
    )
    .unwrap();
    got.extend(run(&mut m));
    check(
        "online_bagging_regressor",
        &got,
        GOLDEN_ONLINE_BAGGING_REGRESSOR,
    );
}

/// `dynamic_factor` on four series of two common factors of a VAR(1), with
/// missing values and rows of weight 0: at given parameters with a smoother,
/// then estimated without a decay, its start accepted. Its logarithms are
/// the `libm` crate's and the rest is arithmetic and `sqrt`, so it is held
/// to the bit everywhere.
#[test]
fn dynamic_factor_golden() {
    let flat = [
        0.9, 0.2, -0.6, 0.7, 0.4, -0.5, 0.8, 0.3, // loadings
        0.5, -1.0, 0.25, 2.0, // intercepts
        0.3, 0.4, 0.5, 0.6, // variances
        0.6, 0.1, -0.1, 0.5, // the VAR
    ];
    let mut got = Vec::new();
    for given in [true, false] {
        let params = given.then(|| DynamicFactorParams::from_flat(&flat, 4, 2, 1, true).unwrap());
        let mut m = DynamicFactor::new(DynamicFactorCfg {
            n_targets: 4,
            n_factors: 2,
            factor_order: 1,
            fit_intercept: true,
            params,
            smooth_lag: given.then_some(3),
            decay: Decay::Lam(1.0),
            min_weight: 0.0,
            max_state_bytes: None,
        })
        .unwrap();
        let mut s = 20261219u64;
        let mut f = [0.0f64; 2];
        let loadings = [[0.9, 0.2], [-0.6, 0.7], [0.4, -0.5], [0.8, 0.3]];
        let means = [0.5, -1.0, 0.25, 2.0];
        for i in 0..400 {
            f = [
                0.6 * f[0] + 0.1 * f[1] + 2.0 * lcg(&mut s),
                -0.1 * f[0] + 0.5 * f[1] + 2.0 * lcg(&mut s),
            ];
            let y: Vec<Option<f64>> = (0..4)
                .map(|j| {
                    let v = means[j] + loadings[j][0] * f[0] + loadings[j][1] * f[1] + lcg(&mut s);
                    (i % 17 != 3 + j).then_some(v)
                })
                .collect();
            let w = if i % 13 == 4 { 0.0 } else { 1.0 };
            let step = m.step(&[], &y, 1.0, w);
            if [20, 150, 260, 399].contains(&i) {
                got.extend(&step.pred);
            }
        }
        assert!(m.started(), "the golden's start should be accepted");
    }
    check_bits("dynamic_factor", &got, GOLDEN_DYNAMIC_FACTOR);
}

/// `isotonic` under a decay of 20 rows: the weights are the platform's
/// `exp2`, so it is held to the golden files' tolerance, not to the bit.
#[test]
fn isotonic_decayed_golden() {
    let mut m = Isotonic::new(IsotonicCfg {
        n_targets: 1,
        increasing: true,
        y_min: None,
        y_max: None,
        out_of_bounds: IsotonicOutOfBounds::Nan,
        min_weight: 0.0,
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        decay: Decay::Halflife(20.0),
        max_state_bytes: None,
    })
    .unwrap();
    let mut got = Vec::new();
    let stream = stream();
    for i in 0..300 {
        let (x, y, d, w) = &stream[i % 60];
        let step = m.step(&x[..1], y, *d, *w);
        if [20, 150, 170, 299].contains(&i) {
            got.extend(&step.pred);
            got.push(step.n_eff);
        }
    }
    check("isotonic_decayed", &got, GOLDEN_ISOTONIC_DECAYED);
}

/// `krls` over the 60-row stream: ALD (RBF, intercept, `emit_n_atoms`),
/// row window (Poly) and clock window (Laplacian). Uses `libm::exp` alone, so
/// bit-exact across platforms.
#[test]
fn krls_golden() {
    let mut got = Vec::new();
    let cfgs = [
        KrlsCfg {
            n_features: 2,
            n_targets: 1,
            fit_intercept: true,
            kernel: KernelKind::Rbf,
            gamma: None,
            scale_precision: None,
            scale_drift_factor: None,
            degree: None,
            coef0: None,
            ridge: 0.5,
            max_atoms: Some(20),
            ald_threshold: Some(1e-3),
            window_rows: None,
            window_clock: None,
            closed: WindowClosed::Right,
            decay: Decay::Halflife(f64::INFINITY),
            min_weight: 0.0,
            emit_n_atoms: true,
            max_state_bytes: None,
        },
        KrlsCfg {
            n_features: 2,
            n_targets: 1,
            fit_intercept: false,
            kernel: KernelKind::Poly,
            gamma: None,
            scale_precision: None,
            scale_drift_factor: None,
            degree: Some(2),
            coef0: Some(1.0),
            ridge: 1.0,
            max_atoms: None,
            ald_threshold: None,
            window_rows: Some(15),
            window_clock: None,
            closed: WindowClosed::Right,
            decay: Decay::Halflife(f64::INFINITY),
            min_weight: 0.0,
            emit_n_atoms: false,
            max_state_bytes: None,
        },
        KrlsCfg {
            n_features: 2,
            n_targets: 1,
            fit_intercept: true,
            kernel: KernelKind::Laplacian,
            gamma: None,
            scale_precision: None,
            scale_drift_factor: None,
            degree: None,
            coef0: None,
            ridge: 0.5,
            max_atoms: None,
            ald_threshold: None,
            window_rows: None,
            window_clock: Some(15.0),
            closed: WindowClosed::Both,
            decay: Decay::Halflife(f64::INFINITY),
            min_weight: 0.0,
            emit_n_atoms: true,
            max_state_bytes: None,
        },
    ];
    let stream = stream();
    for cfg in cfgs {
        let mut m = Krls::new(cfg).unwrap();
        for (i, (x, y, d, w)) in stream.iter().enumerate() {
            let step = m.step(&x[..2], y, *d, *w);
            if matches!(i, 10 | 30 | 59) {
                got.extend(&step.pred);
                if let Some(Extra::Krls { n_atoms }) = step.extra {
                    got.push(n_atoms);
                }
            }
        }
    }
    check_bits("krls", &got, GOLDEN_KRLS);
}

/// `krls` under a decay of 20 rows (platform `exp2` in `Decay`).
#[test]
fn krls_decayed_golden() {
    let mut m = Krls::new(KrlsCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        kernel: KernelKind::Rbf,
        gamma: None,
        scale_precision: None,
        scale_drift_factor: None,
        degree: None,
        coef0: None,
        ridge: 0.5,
        max_atoms: Some(20),
        ald_threshold: Some(1e-3),
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        decay: Decay::Halflife(20.0),
        min_weight: 0.0,
        emit_n_atoms: true,
        max_state_bytes: None,
    })
    .unwrap();
    let mut got = Vec::new();
    for (i, (x, y, d, w)) in stream().into_iter().enumerate() {
        let step = m.step(&x[..2], &y, d, w);
        if matches!(i, 10 | 30 | 59) {
            got.extend(&step.pred);
            got.push(step.n_eff);
        }
    }
    check("krls_decayed", &got, GOLDEN_KRLS_DECAYED);
}

/// `dependence` over the stream's features and targets: row-windowed MI,
/// Miller-Madow, Spearman, Kendall tau-b and Chatterjee xi (pure arithmetic
/// plus `libm::log`, bit-exact across platforms), and decayed MI.
#[test]
fn dependence_golden() {
    let mut got = Vec::new();
    let stream = stream();
    let mut m = Dependence::new(DependenceCfg {
        n_features: 2,
        n_targets: 1,
        measures: vec![
            DependenceMeasure::Mi,
            DependenceMeasure::MiMm,
            DependenceMeasure::Spearman,
            DependenceMeasure::Kendall,
            DependenceMeasure::Xi,
        ],
        bins: 6,
        target_bins: 6,
        bin_warm_rows: Some(25),
        window_rows: Some(40),
        rank_every_rows: Some(5),
        ..Default::default()
    })
    .unwrap();
    for i in 0..300 {
        let (x, y, d, _) = &stream[i % 60];
        let step = m.step(&x[..2], y, *d, 1.0);
        if [40, 150, 299].contains(&i) {
            got.extend(&step.pred);
            got.push(step.n_eff);
        }
    }
    check_bits("dependence", &got, GOLDEN_DEPENDENCE);
}

#[test]
fn dependence_decayed_golden() {
    let mut got = Vec::new();
    let stream = stream();
    let mut m = Dependence::new(DependenceCfg {
        n_features: 2,
        n_targets: 1,
        measures: vec![DependenceMeasure::Mi],
        decay: Decay::Halflife(20.0),
        bins: 6,
        target_bins: 6,
        bin_warm_rows: Some(25),
        ..Default::default()
    })
    .unwrap();
    for i in 0..300 {
        let (x, y, d, w) = &stream[i % 60];
        let step = m.step(&x[..2], y, *d, *w);
        if [40, 150, 299].contains(&i) {
            got.extend(&step.pred);
            got.push(step.n_eff);
        }
    }
    check("dependence_decayed", &got, GOLDEN_DEPENDENCE_DECAYED);
}

/// `ddsketch`'s decayed form, a half-life of 20 rows: the factor is the
/// platform's `exp2`, so it is held to the golden files' tolerance, not to
/// the bit.
#[test]
fn ddsketch_decayed_golden() {
    let mut m = DdSketchModel::new(DdSketchModelCfg {
        n_targets: 1,
        relative_accuracy: 0.01,
        levels: vec![0.05, 0.25, 0.95],
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        decay: Decay::Halflife(20.0),
        max_state_bytes: None,
    })
    .unwrap();
    let stream = stream();
    let mut got = Vec::new();
    for i in 0..300 {
        let (_, y, d, w) = stream[i % 60];
        let step = m.step(&[], &y, d, w);
        if [150, 170, 299].contains(&i) {
            got.extend(&step.pred);
            got.push(step.n_eff);
        }
    }
    check("ddsketch_decayed", &got, GOLDEN_DDSKETCH_DECAYED);
}

/// The free GARCH(1,1).
#[test]
fn garch_golden() {
    let got = garch_signature(GarchVol::Garch, GarchDist::Normal, false);
    check_bits("garch", &got, GOLDEN_GARCH);
}

/// The variance-targeted GARCH(1,1) and its Huber score.
#[test]
fn garch_targeted_golden() {
    let got = garch_signature(GarchVol::Garch, GarchDist::Normal, true);
    check_bits("garch_targeted", &got, GOLDEN_GARCH_TARGETED);
}

/// A GJR with a Student t: the shape's step and the Schur metric.
#[test]
fn garch_gjr_t_golden() {
    let got = garch_signature(GarchVol::Gjr, GarchDist::T, false);
    check_bits("garch_gjr_t", &got, GOLDEN_GARCH_GJR_T);
}

/// A GARCH with a skewed t.
#[test]
fn garch_skewt_golden() {
    let got = garch_signature(GarchVol::Garch, GarchDist::Skewt, false);
    check_bits("garch_skewt", &got, GOLDEN_GARCH_SKEWT);
}

/// An EGARCH: its bounds and its invertibility guard.
#[test]
fn garch_egarch_golden() {
    let got = garch_signature(GarchVol::Egarch, GarchDist::Normal, false);
    check_bits("garch_egarch", &got, GOLDEN_GARCH_EGARCH);
}

/// A FIGARCH of 20 lags after a start of 2,000 rows.
#[test]
fn garch_figarch_golden() {
    let got = garch_signature(GarchVol::Figarch, GarchDist::Normal, false);
    check_bits("garch_figarch", &got, GOLDEN_GARCH_FIGARCH);
}

/// `garch` on a series of the process it models, at the truth `arch` is
/// held to (`tests/test_second_opinion_garch.py`): 2,500 rows, the default
/// start of 2,000 rows, unit weights (PLAN 550's realistic case beside the
/// degenerate one above, whose start has no conditional variance to find
/// and now waits). The variance, the standardized residual and the forecast
/// (four rows past, but EGARCH's one) on rows 2,100, 2,300 and 2,499, then
/// the parameters at the end. The series calls no platform math library
/// (`garch_series`), so these are the same bits on every platform.
fn garch_realistic(vol: GarchVol, dist: GarchDist, targeting: bool, ys: &[f64]) -> Vec<f64> {
    let mut m = Garch::new(GarchCfg {
        n_inputs: 0,
        n_targets: 1,
        vol,
        dist,
        truncation: None,
        variance_targeting: targeting,
        warm_rows: 2000,
        warm_span: None,
        horizons: vec![5, 1],
        max_forecast_work: None,
        min_weight: 0.0,
        max_state_bytes: None,
        adaptive_start: false,
        decay: rheon_core::Decay::Halflife(f64::INFINITY),
    })
    .unwrap();
    let mut got = Vec::new();
    for (i, y) in ys.iter().enumerate() {
        let step = m.step(&[], &[Some(*y)], 1.0, 1.0);
        if [2100, 2300, 2499].contains(&i) {
            got.extend(&step.pred);
        }
    }
    assert!(m.started()[0], "the start's rows identify the process");
    got.extend(&m.coefficients()[0]);
    got
}

const GARCH_TRUTH: [f64; 4] = [0.05, 0.08, 0.0, 0.90];
const GJR_TRUTH: [f64; 4] = [0.03, 0.05, 0.10, 0.87];

#[test]
fn garch_realistic_golden() {
    let ys = garch_series::gjr(GARCH_TRUTH, Innovations::Normal, 2500, 1);
    let got = garch_realistic(GarchVol::Garch, GarchDist::Normal, false, &ys);
    check_bits("garch_realistic", &got, GOLDEN_GARCH_REALISTIC);
}

#[test]
fn garch_targeted_realistic_golden() {
    let ys = garch_series::gjr([0.02, 0.08, 0.0, 0.90], Innovations::Normal, 2500, 2);
    let got = garch_realistic(GarchVol::Garch, GarchDist::Normal, true, &ys);
    check_bits(
        "garch_targeted_realistic",
        &got,
        GOLDEN_GARCH_TARGETED_REALISTIC,
    );
}

#[test]
fn garch_gjr_realistic_golden() {
    let ys = garch_series::gjr(GJR_TRUTH, Innovations::Normal, 2500, 3);
    let got = garch_realistic(GarchVol::Gjr, GarchDist::Normal, false, &ys);
    check_bits("garch_gjr_realistic", &got, GOLDEN_GARCH_GJR_REALISTIC);
}

#[test]
fn garch_egarch_realistic_golden() {
    let ys = garch_series::egarch([0.0, 0.15, -0.08, 0.97], 2500, 4);
    let got = garch_realistic(GarchVol::Egarch, GarchDist::Normal, false, &ys);
    check_bits(
        "garch_egarch_realistic",
        &got,
        GOLDEN_GARCH_EGARCH_REALISTIC,
    );
}

#[test]
fn garch_figarch_realistic_golden() {
    let ys = garch_series::figarch([0.03, 0.2, 0.4, 0.5], 1000, 2500, 5);
    let got = garch_realistic(GarchVol::Figarch, GarchDist::Normal, false, &ys);
    check_bits(
        "garch_figarch_realistic",
        &got,
        GOLDEN_GARCH_FIGARCH_REALISTIC,
    );
}

#[test]
fn garch_t_realistic_golden() {
    let ys = garch_series::gjr(GARCH_TRUTH, Innovations::T6, 2500, 6);
    let got = garch_realistic(GarchVol::Garch, GarchDist::T, false, &ys);
    check_bits("garch_t_realistic", &got, GOLDEN_GARCH_T_REALISTIC);
}

/// The t at persistence 0.90, `(0.1, 0.1, 0.8)`.
#[test]
fn garch_t_low_persistence_golden() {
    let ys = garch_series::gjr([0.1, 0.1, 0.0, 0.8], Innovations::T6, 2500, 7);
    let got = garch_realistic(GarchVol::Garch, GarchDist::T, false, &ys);
    check_bits(
        "garch_t_low_persistence",
        &got,
        GOLDEN_GARCH_T_LOW_PERSISTENCE,
    );
}

#[test]
fn garch_skewt_realistic_golden() {
    let ys = garch_series::gjr(GARCH_TRUTH, Innovations::SkewT6(-0.2), 2500, 8);
    let got = garch_realistic(GarchVol::Garch, GarchDist::Skewt, false, &ys);
    check_bits("garch_skewt_realistic", &got, GOLDEN_GARCH_SKEWT_REALISTIC);
}

#[test]
fn garch_gjr_t_realistic_golden() {
    let ys = garch_series::gjr(GJR_TRUTH, Innovations::T6, 2500, 9);
    let got = garch_realistic(GarchVol::Gjr, GarchDist::T, false, &ys);
    check_bits("garch_gjr_t_realistic", &got, GOLDEN_GARCH_GJR_T_REALISTIC);
}

/// A realistic asymmetric DCC stream for `dcc` (`(a, b, g) = (0.04, 0.92,
/// 0.03)`, every target correlation 0.5), each series scaled by its own
/// GARCH(1,1) volatility where asked: arithmetic and `sqrt` alone,
/// innovations by Irwin and Hall's sum of twelve uniforms, so the same bits
/// on every platform. Every 97th row has its second series absent, every
/// 89th weighs 0.
fn dcc_stream(k: usize, n: usize, garch: bool) -> Vec<(Vec<Option<f64>>, f64)> {
    let mut s = 20261122u64;
    let kk = k * k;
    let mut qbar = vec![0.5_f64; kk];
    for i in 0..k {
        qbar[i * k + i] = 1.0;
    }
    let (a, b, g) = (0.04, 0.92, 0.03);
    let mut q = qbar.clone();
    let mut v = vec![1.0_f64; k];
    let mut e = vec![0.0_f64; k];
    let mut out = Vec::with_capacity(n);
    for t in 0..n + 200 {
        let mut l = vec![0.0_f64; kk];
        for i in 0..k {
            for j in 0..=i {
                let r: f64 = q[i * k + j] / (q[i * k + i] * q[j * k + j]).sqrt();
                let mut acc: f64 = if i == j { 1.0 } else { r };
                for m in 0..j {
                    acc -= l[i * k + m] * l[j * k + m];
                }
                l[i * k + j] = if i == j {
                    acc.sqrt()
                } else {
                    acc / l[j * k + j]
                };
            }
        }
        let x: Vec<f64> = (0..k)
            .map(|_| (0..12).map(|_| 0.5 * (lcg(&mut s) + 1.0)).sum::<f64>() - 6.0)
            .collect();
        let z: Vec<f64> = (0..k)
            .map(|i| (0..=i).map(|j| l[i * k + j] * x[j]).sum())
            .collect();
        for i in 0..k {
            for j in 0..k {
                let ij = i * k + j;
                q[ij] = (1.0 - a - b) * qbar[ij] - g * 0.5 * qbar[ij]
                    + a * z[i] * z[j]
                    + g * z[i].min(0.0) * z[j].min(0.0)
                    + b * q[ij];
            }
        }
        for i in 0..k {
            v[i] = 0.05 + 0.08 * e[i] * e[i] + 0.9 * v[i];
            e[i] = if garch { v[i].sqrt() * z[i] } else { z[i] };
        }
        if t >= 200 {
            let row = t - 200;
            let y = (0..k)
                .map(|i| (!(i == 1 && row % 97 == 50)).then_some(e[i]))
                .collect();
            out.push((y, if row % 89 == 40 { 0.0 } else { 1.0 }));
        }
    }
    out
}

/// `dcc` on [`dcc_stream`]: every slot on three rows after the start, and
/// the parameters at the end. It calls no platform math library (`ln` is
/// the `libm` crate's, and a decay by `lam` at unit steps takes no power),
/// so its numbers are the same bits everywhere.
fn dcc_signature(
    asymmetric: bool,
    params: Option<Vec<f64>>,
    margins: bool,
    decay: Decay,
) -> Vec<f64> {
    let k = 3;
    let mut m = Dcc::new(DccCfg {
        n_targets: k,
        asymmetric,
        margins: margins.then_some(GarchCfg {
            n_targets: k,
            vol: GarchVol::Garch,
            dist: GarchDist::Normal,
            truncation: None,
            variance_targeting: false,
            warm_rows: 300,
            warm_span: None,
            horizons: Vec::new(),
            max_forecast_work: None,
            min_weight: 0.0,
            max_state_bytes: None,
            n_inputs: 0,
            adaptive_start: false,
            decay: rheon_core::Decay::Halflife(f64::INFINITY),
        }),
        params,
        decay,
        warm_rows: 200,
        warm_span: None,
        min_weight: 0.0,
        max_state_bytes: None,
        adaptive_start: false,
    })
    .unwrap();
    let n = 1500;
    let mut got = Vec::new();
    for (i, (y, w)) in dcc_stream(k, n, margins).iter().enumerate() {
        let step = m.step(&[], y, 1.0, *w);
        if [n - 700, n - 300, n - 1].contains(&i) {
            got.extend(&step.pred);
        }
    }
    got.extend(m.coefficients());
    got
}

/// DCC(1,1), estimated, on standardized residuals.
#[test]
fn dcc_golden() {
    let got = dcc_signature(false, None, false, Decay::Halflife(f64::INFINITY));
    check_bits("dcc", &got, GOLDEN_DCC);
}

/// ADCC, estimated: `g`, `N̄` and `δ`'s projection.
#[test]
fn dcc_adcc_golden() {
    let got = dcc_signature(true, None, false, Decay::Halflife(f64::INFINITY));
    check_bits("dcc_adcc", &got, GOLDEN_DCC_ADCC);
}

/// ADCC with its parameters given.
#[test]
fn dcc_given_golden() {
    let got = dcc_signature(
        true,
        Some(vec![0.04, 0.92, 0.03]),
        false,
        Decay::Halflife(f64::INFINITY),
    );
    check_bits("dcc_given", &got, GOLDEN_DCC_GIVEN);
}

/// DCC on returns, through GARCH margins.
#[test]
fn dcc_margins_golden() {
    let got = dcc_signature(false, None, true, Decay::Halflife(f64::INFINITY));
    check_bits("dcc_margins", &got, GOLDEN_DCC_MARGINS);
}

/// ADCC under a decay: the targets', the weight's and the gain's.
#[test]
fn dcc_decayed_golden() {
    let got = dcc_signature(true, None, false, Decay::Lam(0.999));
    check_bits("dcc_decayed", &got, GOLDEN_DCC_DECAYED);
}

/// The pre-averaged estimate on the same stream: the other arithmetic.
#[test]
fn rcov_preavg_golden() {
    let mut m = Rcov::new(RcovCfg {
        n_features: 2,
        kind: RcovKind::Preavg,
        kernel: "parzen".into(),
        bandwidth: None,
        jitter: 2,
        theta: 1.0,
        psd: false,
        block_rows: Some(60),
        max_bandwidth: None,
        preavg_rows: Some(6),
        noise_stride: 1,
        iv_stride: 20,
        iv_floor: None,
        spot: None,
    })
    .unwrap();
    for (x, y, d, w) in stream() {
        m.step(&x, &y, d, w);
    }
    let cov = m.estimate().rcov.expect("a block");
    check("rcov_preavg", &[cov[0], cov[1], cov[3]], GOLDEN_RCOV_PREAVG);
}

#[test]
fn deco_golden() {
    // Slot 1 is `rho`, the level the whole model is for: it reads the
    // standardiser, the row estimate and the recursion at once. The
    // `"linear"` dynamics is the busier path -- it runs the `"ew"` recursion
    // alongside as its target -- so that is the one pinned.
    let mut m = Deco::new(DecoCfg {
        n_features: 2,
        decay: Decay::Halflife(20.0),
        dynamics: DecoDynamics::Linear,
        alpha: Some(0.05),
        beta: Some(0.9),
        blocks: Vec::new(),
        min_weight: 3.0,
        level: Default::default(),
    })
    .unwrap();
    check("deco", &signature(&mut m, 1), GOLDEN_DECO);
}

#[test]
fn deco_loglik_golden() {
    // Slot 2 is `loglik`, which is the only consumer of the block algebra.
    let mut m = Deco::new(DecoCfg {
        n_features: 2,
        decay: Decay::Halflife(20.0),
        dynamics: DecoDynamics::Ew,
        alpha: None,
        beta: None,
        blocks: Vec::new(),
        min_weight: 3.0,
        level: Default::default(),
    })
    .unwrap();
    check("deco_loglik", &signature(&mut m, 2), GOLDEN_DECO_LOGLIK);
}

#[test]
fn ew_cov_golden() {
    // Slots in emission order: mean x0, mean x1, var x0, var x1, corr x0x1.
    // The correlation is the one that reads every accumulator at once.
    let mut m = EwCovModel::new(EwCovCfg {
        bias: true,
        n_features: 2,
        decay: Decay::Halflife(20.0),
        stats: vec![EwCovStat::Mean, EwCovStat::Var, EwCovStat::Corr],
        min_weight: 3.0,
        precision_prior: None,
        mahal_quantiles: Vec::new(),
        pca: 0,
        pca_every: 0.0,
        max_rows_between_pca: u32::MAX,
        lags: Vec::new(),
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        shrinkage: None,
    })
    .unwrap();
    check("ew_cov", &signature(&mut m, 4), GOLDEN_EW_COV);
}

/// `marginal` predicts nothing per row, so its signature is read from the
/// state: the pair `(x1, y)`'s correlation, slope and Kish size after rows
/// 20, 45 and 59 -- together they touch every accumulator (both means, both
/// variances, the covariance, `W_t` and `Q_t`).
fn marginal_signature(model: &mut Marginal) -> Vec<f64> {
    let mut out = Vec::new();
    for (i, (x, y, d, w)) in stream().into_iter().enumerate() {
        let step = model.step(&x, &y, d, w);
        assert!(step.pred.is_empty());
        if matches!(i, 20 | 45 | 59) {
            let p = model.pair(0, 1);
            out.extend([p.corr, p.beta, p.n_kish]);
        }
    }
    out
}

#[test]
fn marginal_golden() {
    let mut m = Marginal::new(MarginalCfg {
        n_features: 2,
        n_targets: 1,
        decay: Decay::Halflife(20.0),
        min_weight: vec![3.0],
        lags: Vec::new(),
        serial_rule: None,
        cross_lags: None,
        bins: None,
        feature_moments: rheon_core::FeatureMomentLayout::PerTarget,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
    })
    .unwrap();
    check("marginal", &marginal_signature(&mut m), GOLDEN_MARGINAL);
}

fn kmeans_cfg(rule: SeedRule) -> KMeansCfg {
    KMeansCfg {
        n_features: 2,
        k: 3,
        decay: Decay::Halflife(20.0),
        min_weight: 3.0,
        warm_rows: 12,
        seed_rule: rule,
        seed: 0,
        update_every_rows: 1,
        split_merge: 0.5,
        split_merge_every_rows: 10,
        dead_frac: 0.05,
        standardize: true,
        scale_floor: 0.0,
        warm_clock: None,
        update_every: None,
        split_merge_every: None,
        centers: None,
        learn: true,
        emit_distances: false,
        emit_inertia: false,
        emit_radius: false,
        max_state_bytes: None,
    }
}

#[test]
fn kmeans_golden() {
    // Slot 1 is the distance to the assigned centre under the standardized
    // metric: it reads the centres, the feature moments and the assignment
    // at once. Slot 0 pins the assignment itself, seeded by the generator.
    let mut m = KMeans::new(kmeans_cfg(SeedRule::Lloyd)).unwrap();
    check("kmeans", &signature(&mut m, 1), GOLDEN_KMEANS);
    let mut m = KMeans::new(kmeans_cfg(SeedRule::Lloyd)).unwrap();
    check(
        "kmeans_cluster",
        &signature(&mut m, 0),
        GOLDEN_KMEANS_CLUSTER,
    );
    // The `first` rule with a checkpoint every seven rows: the batch path.
    let mut m = KMeans::new(KMeansCfg {
        update_every_rows: 7,
        ..kmeans_cfg(SeedRule::First)
    })
    .unwrap();
    check("kmeans_first", &signature(&mut m, 2), GOLDEN_KMEANS_FIRST);
}

fn micro_cfg() -> MicroCfg {
    MicroCfg {
        n_features: 2,
        decay: Decay::Halflife(20.0),
        min_weight: 3.0,
        eps: 0.35,
        beta_mu: 2.0,
        max_clusters: 8,
        prune_every: f64::INFINITY,
        max_rows_between_prunes: 7,
        macro_link: None,
        standardize: true,
        scale_floor: 0.0,
    }
}

#[test]
fn micro_golden() {
    // Slot 1 is the distance to the nearest potential summary under the
    // standardized metric: it reads the centres, the moments and the
    // promotion rule at once. Slot 0 pins the labels the linkage assigns
    // with the derived threshold; slot 2 the ids, which read the cap and
    // the pruning.
    let mut m = Micro::new(micro_cfg()).unwrap();
    check("micro", &signature(&mut m, 1), GOLDEN_MICRO);
    let mut m = Micro::new(micro_cfg()).unwrap();
    check("micro_cluster", &signature(&mut m, 0), GOLDEN_MICRO_CLUSTER);
    let mut m = Micro::new(MicroCfg {
        macro_link: Some(0.0),
        standardize: false,
        ..micro_cfg()
    })
    .unwrap();
    check("micro_id", &signature(&mut m, 2), GOLDEN_MICRO_ID);
}

fn ew_class_cfg(covariance: Covariance) -> EwClassCfg {
    EwClassCfg {
        n_features: 2,
        n_classes: 2,
        decay: Decay::Halflife(20.0),
        min_weight: 3.0,
        covariance,
        precision_prior: 0.1,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        shrinkage: None,
    }
}

/// The three rows' outputs with the stream's target turned into a label:
/// class 1 where `y > 0.25`, else class 0; the null stays null.
fn labelled_signature<M: OnlineModel>(model: &mut M, pick: usize) -> Vec<f64> {
    let mut out = Vec::new();
    for (i, (x, y, d, w)) in stream().into_iter().enumerate() {
        let label = y[0].map(|v| if v > 0.25 { 1.0 } else { 0.0 });
        let step = model.step(&x, &[label], d, w);
        if matches!(i, 20 | 45 | 59) {
            out.push(step.pred[pick]);
        }
    }
    out
}

#[test]
fn ew_class_golden() {
    // Slot 1 is the posterior of class 0: it reads both classes' means,
    // co-moments, decaying ridges and priors at once, through the solve.
    // Slot 0 pins the assignment.
    let mut m = EwClass::new(ew_class_cfg(Covariance::Full)).unwrap();
    check("ew_class", &labelled_signature(&mut m, 1), GOLDEN_EW_CLASS);
    let mut m = EwClass::new(ew_class_cfg(Covariance::Full)).unwrap();
    check(
        "ew_class_class",
        &labelled_signature(&mut m, 0),
        GOLDEN_EW_CLASS_CLASS,
    );
    let mut m = EwClass::new(ew_class_cfg(Covariance::Shared)).unwrap();
    check(
        "ew_class_shared",
        &labelled_signature(&mut m, 2),
        GOLDEN_EW_CLASS_SHARED,
    );
    let mut m = EwClass::new(ew_class_cfg(Covariance::Diagonal)).unwrap();
    check(
        "ew_class_diagonal",
        &labelled_signature(&mut m, 1),
        GOLDEN_EW_CLASS_DIAGONAL,
    );
}

// --- second signatures: the settings the first never runs ---
//
// One per model, each over what its golden above leaves at a default, so a
// mutant in those branches moves a number `cargo mutants` sees: the Python
// golden pipeline pins most of them, which `cargo test` cannot see (review
// 2026-10-06, CF10). Clear of what task 186 moves: no target that starts
// late in a solving model, no windowed `ew_class` coefficient (its
// posteriors only), no `share_p`, no `rcov` across a break.

/// The fixed stream with `x1` held still from row 30 on: a feature gone
/// quiet, where a clusterer's `scale_floor` binds.
fn quiet_stream() -> Vec<Row> {
    stream()
        .into_iter()
        .enumerate()
        .map(|(i, (x, y, d, w))| (if i >= 30 { [x[0], 0.3] } else { x }, y, d, w))
        .collect()
}

/// [`signature`] on `rows`.
fn signature_on<M: OnlineModel>(model: &mut M, pick: usize, rows: Vec<Row>) -> Vec<f64> {
    let mut out = Vec::new();
    for (i, (x, y, d, w)) in rows.into_iter().enumerate() {
        let step = model.step(&x, &y, d, w);
        if matches!(i, 20 | 45 | 59) {
            out.push(step.pred[pick]);
        }
    }
    out
}

/// [`signature`] with a call between rows: `between(model, i)` runs before
/// row `i`.
fn signature_between<M: OnlineModel>(
    model: &mut M,
    pick: usize,
    mut between: impl FnMut(&mut M, usize),
) -> Vec<f64> {
    let mut out = Vec::new();
    for (i, (x, y, d, w)) in stream().into_iter().enumerate() {
        between(model, i);
        let step = model.step(&x, &y, d, w);
        if matches!(i, 20 | 45 | 59) {
            out.push(step.pred[pick]);
        }
    }
    out
}

/// `kmeans` seeded by farthest-first and by k-means++, on the raw metric,
/// and on the standardized one with a scale floor, where a feature has gone
/// quiet (`quiet_stream`): the floor moves the distances there.
#[test]
fn kmeans_seeding_and_metric_golden() {
    let mut m = KMeans::new(kmeans_cfg(SeedRule::Farthest)).unwrap();
    check(
        "kmeans_farthest",
        &signature(&mut m, 1),
        GOLDEN_KMEANS_FARTHEST,
    );
    let mut m = KMeans::new(kmeans_cfg(SeedRule::Kmeanspp)).unwrap();
    check(
        "kmeans_kmeanspp",
        &signature(&mut m, 1),
        GOLDEN_KMEANS_KMEANSPP,
    );
    let mut m = KMeans::new(KMeansCfg {
        standardize: false,
        ..kmeans_cfg(SeedRule::Lloyd)
    })
    .unwrap();
    check("kmeans_raw", &signature(&mut m, 1), GOLDEN_KMEANS_RAW);
    let floored = |scale_floor| {
        let mut m = KMeans::new(KMeansCfg {
            scale_floor,
            ..kmeans_cfg(SeedRule::Lloyd)
        })
        .unwrap();
        signature_on(&mut m, 1, quiet_stream())
    };
    let got = floored(0.5);
    assert_ne!(got, floored(0.0), "the floor binds on the quiet feature");
    check("kmeans_floor", &got, GOLDEN_KMEANS_FLOOR);
}

/// `micro` pruned on the clock, every 5 units (the gap of 25 is one prune),
/// and with a scale floor where a feature has gone quiet.
#[test]
fn micro_on_the_clock_golden() {
    let mut m = Micro::new(MicroCfg {
        prune_every: 5.0,
        max_rows_between_prunes: u32::MAX,
        ..micro_cfg()
    })
    .unwrap();
    check("micro_clock", &signature(&mut m, 1), GOLDEN_MICRO_CLOCK);
    let floored = |scale_floor| {
        let mut m = Micro::new(MicroCfg {
            scale_floor,
            ..micro_cfg()
        })
        .unwrap();
        signature_on(&mut m, 1, quiet_stream())
    };
    let got = floored(0.5);
    assert_ne!(got, floored(0.0), "the floor binds on the quiet feature");
    check("micro_floor", &got, GOLDEN_MICRO_FLOOR);
}

/// `ewridge` over feature sets, under `session_shrink` with a session
/// boundary at row 30, with pairwise gaps, with the Gram blocked, and on
/// the solve schedules: the clock, and the default share of the weight.
#[test]
fn ewridge_paths_golden() {
    let mut c = ewridge_cfg(false, 1e-4);
    c.feature_sets = vec![("one".into(), vec![0]), ("both".into(), vec![0, 1])];
    let mut m = EwRidge::new(c.clone()).unwrap();
    check(
        "ewridge_set_one",
        &signature(&mut m, 0),
        GOLDEN_EW_RIDGE_SET_ONE,
    );
    let mut m = EwRidge::new(c).unwrap();
    check(
        "ewridge_set_both",
        &signature(&mut m, 1),
        GOLDEN_EW_RIDGE_SET_BOTH,
    );

    let mut c = ewridge_cfg(false, 1e-4);
    c.session_shrink = Some(0.5);
    c.long_half_life = Some(80.0);
    let mut m = EwRidge::new(c).unwrap();
    let got = signature_between(&mut m, 0, |m, i| {
        if i == 30 {
            m.blend_toward_long_run();
        }
    });
    check(
        "ewridge_session_shrink",
        &got,
        GOLDEN_EW_RIDGE_SESSION_SHRINK,
    );

    let mut c = ewridge_cfg(false, 1e-4);
    c.target_gaps = rheon_core::TargetGaps::Pairwise;
    let mut m = EwRidge::new(c).unwrap();
    check(
        "ewridge_pairwise",
        &signature(&mut m, 0),
        GOLDEN_EW_RIDGE_PAIRWISE,
    );

    let mut c = ewridge_cfg(false, 1e-4);
    c.gram_block_rows = 5;
    c.solve_every = 4.0;
    c.max_rows_between_solves = 8;
    let mut m = EwRidge::new(c).unwrap();
    check(
        "ewridge_blocked",
        &signature(&mut m, 0),
        GOLDEN_EW_RIDGE_BLOCKED,
    );

    let mut c = ewridge_cfg(false, 1e-4);
    c.solve_every = 3.0;
    c.max_rows_between_solves = u32::MAX;
    let mut m = EwRidge::new(c).unwrap();
    check(
        "ewridge_on_the_clock",
        &signature(&mut m, 0),
        GOLDEN_EW_RIDGE_ON_THE_CLOCK,
    );

    // A fifth of the fit's weight between solves: the default share, ln 2 /
    // 50, solves after every row on a stream this short.
    let mut c = ewridge_cfg(false, 1e-4);
    c.max_rows_between_solves = u32::MAX;
    c.solve_share = Some(0.2);
    let mut m = EwRidge::new(c).unwrap();
    check(
        "ewridge_by_weight",
        &signature(&mut m, 0),
        GOLDEN_EW_RIDGE_BY_WEIGHT,
    );
}

/// The lasso under a window, and selecting on its own half-life.
#[test]
fn lasso_windowed_golden() {
    let cfg = || LassoCfg {
        min_weight_holds_learning: false,
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        lasso_path: vec![0.2, 0.02, 0.0],
        l1_ratio: 1.0,
        select_half_life: None,
        min_weight: 3.0,
        target_min_weight: Vec::new(),
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        max_iter: 200,
        tol: 1e-12,
        target_gaps: rheon_core::TargetGaps::OwnRows,
        positive: false,
    };
    let mut m = Lasso::new(LassoCfg {
        window: Some(30.0),
        ..cfg()
    })
    .unwrap();
    // Pinned under `closed = "both"`, the edge every window had before task
    // 196, so the numbers are the old ones to the bit; `"right"`, the
    // default, is held to the definition in each model's unit tests.
    m.set_window_closed(WindowClosed::Both);
    check(
        "lasso_windowed",
        &signature(&mut m, 1),
        GOLDEN_LASSO_WINDOWED,
    );
    // The selection, read every fifth row from row 10: the penalty whose EW
    // mean squared error, at `select_half_life`, is the least.
    let selected = |select_half_life| {
        let mut m = Lasso::new(LassoCfg {
            select_half_life,
            ..cfg()
        })
        .unwrap();
        let mut out = Vec::new();
        for (i, (x, y, d, w)) in stream().into_iter().enumerate() {
            m.step(&x, &y, d, w);
            if i >= 10 && i % 5 == 0 {
                out.push(m.lam_selected()[0]);
            }
        }
        out
    };
    let got = selected(Some(3.0));
    assert_ne!(
        got,
        selected(None),
        "the selection's own half-life moves it"
    );
    check("lasso_select", &got, GOLDEN_LASSO_SELECT);
}

/// `kalman` with an explicit process noise, and with a fixed observation
/// noise and its prior.
#[test]
fn kalman_noise_golden() {
    let cfg = || KalmanCfg {
        horizons: Vec::new(),
        // The form a state saved before schema 64 goes on in: `P` absolute
        // and `min_weight` holding learning back, as `tests/reference.py`'s
        // `kalman_ref` has it (task 278, D10).
        min_weight_holds_learning: true,
        noise_units: false,
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(50.0),
        half_life: vec![f64::INFINITY, 30.0, 100.0],
        q: None,
        obs_var: None,
        p0: 1.0,
        share_p: false,
        min_weight: 3.0,
        revert_half_life: vec![f64::INFINITY],
        standardize: false,
        obs: Default::default(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: false,
    };
    let mut m = Kalman::new(KalmanCfg {
        q: Some(vec![0.0, 0.01, 0.02]),
        ..cfg()
    })
    .unwrap();
    check("kalman_q", &signature(&mut m, 0), GOLDEN_KALMAN_Q);
    let mut m = Kalman::new(KalmanCfg {
        obs_var: Some(0.25),
        p0: 4.0,
        ..cfg()
    })
    .unwrap();
    check(
        "kalman_obs_var",
        &signature(&mut m, 0),
        GOLDEN_KALMAN_OBS_VAR,
    );
}

/// `hmm` with a transition that moves with an exogenous column, the
/// stream's target in the target slot.
#[test]
fn hmm_tvtp_golden() {
    let mut m = Hmm::new(HmmCfg {
        n_features: 2,
        k: 2,
        decay: Decay::Halflife(20.0),
        covariance: rheon_core::HmmCovariance::Full,
        precision_prior: 1e-2,
        min_weight: 3.0,
        learn: true,
        transition_prior: 1.0,
        transition: None,
        means: Some(vec![-0.5, -0.5, 0.5, 0.5]),
        covs: Some(vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]),
        warm_rows: 10,
        seed_rule: SeedRule::First,
        seed: 1,
        tvtp: Some((vec![2.0, 0.0, 0.0, 2.0], vec![0.0, 1.5, -1.0, 0.0])),
        prior_rows: None,
        warm_clock: None,
        extras: None,
    })
    .unwrap();
    check("hmm_tvtp", &signature(&mut m, 5), GOLDEN_HMM_TVTP);
}

/// `bocpd` with the full Gaussian emission, and the robust one at a
/// `robust_beta` above 0.
#[test]
fn bocpd_emissions_golden() {
    let cfg = |emission, robust_beta| BocpdCfg {
        n_features: 2,
        hazard: 30.0,
        hazard_from_row: false,
        emission,
        prior_mean: Some(vec![0.0, 0.0]),
        prior_kappa: 1.0,
        prior_nu: Some(4.0),
        prior_scale: Some(vec![1.0]),
        robust_beta,
        prune_below: 1e-8,
        max_run: 100,
        min_weight: 0.0,
        warm_rows: None,
        hazard_on_clock: false,
        warm_clock: None,
        extras: None,
    };
    let mut m = Bocpd::new(cfg(BocpdEmission::Gaussian, 0.0)).unwrap();
    check(
        "bocpd_gaussian",
        &signature(&mut m, 0),
        GOLDEN_BOCPD_GAUSSIAN,
    );
    let mut m = Bocpd::new(cfg(BocpdEmission::Robust, 0.2)).unwrap();
    check("bocpd_robust", &signature(&mut m, 0), GOLDEN_BOCPD_ROBUST);
}

/// `corrchange`'s sequential monitor: a history of 20 rows, then 20
/// monitored against W&G's boundary at `γ = 0.25`. Its signature is the
/// statistic on every row it reports.
#[test]
fn corrchange_sequential_golden() {
    let mut m = CorrChange::new(CorrChangeCfg {
        n_features: 2,
        kind: CorrChangeKind::Sequential,
        span_rows: 20,
        alpha: 0.05,
        alpha_adjust: "bonferroni".into(),
        bandwidth: None,
        scalar: false,
        decay: Decay::Halflife(20.0),
        crit: None,
        n_perm: 20,
        permute_every_rows: 10,
        perm_block: 1,
        norm: ChangeNorm::L1,
        seed: 5,
        reset: false,
        monitor_rows: 20,
        boundary_gamma: 0.25,
        permute_every: None,
        span_clock: None,
        monitor_clock: None,
        max_state_bytes: None,
        emit_n_flagged: false,
    })
    .unwrap();
    let mut out = Vec::new();
    for (x, y, d, w) in stream() {
        let step = m.step(&x, &y, d, w);
        if step.pred[0].is_finite() {
            out.push(step.pred[0]);
        }
    }
    assert!(out.len() >= 10, "the monitor reports: {}", out.len());
    check("corrchange_sequential", &out, GOLDEN_CORRCHANGE_SEQUENTIAL);
}

/// `rcov`'s pre-averaged estimate in its PSD form: the longer window, and
/// no bias term. (The kernel's PSD form clips a negative eigenvalue, which
/// this stream's estimate does not have: it repeats `GOLDEN_RCOV`. The clip
/// is held in `tests/test_rcov.py`.)
#[test]
fn rcov_psd_golden() {
    let cfg = |kind, bandwidth, preavg_rows| RcovCfg {
        n_features: 2,
        kind,
        kernel: "parzen".into(),
        bandwidth,
        jitter: 2,
        theta: 1.0,
        psd: true,
        block_rows: Some(60),
        max_bandwidth: None,
        preavg_rows,
        noise_stride: 1,
        iv_stride: 20,
        iv_floor: None,
        spot: None,
    };
    for (name, c, want) in [(
        "rcov_preavg_psd",
        cfg(RcovKind::Preavg, None, None),
        GOLDEN_RCOV_PREAVG_PSD,
    )] {
        let mut m = Rcov::new(c).unwrap();
        for (x, y, d, w) in stream() {
            m.step(&x, &y, d, w);
        }
        let cov = m.estimate().rcov.expect("a block");
        check(name, &[cov[0], cov[1], cov[3]], want);
    }
}

/// `ew_cov` with lagged moments, with a principal component refreshed on
/// every row, and under a window.
#[test]
fn ew_cov_paths_golden() {
    let cfg = || EwCovCfg {
        bias: true,
        n_features: 2,
        decay: Decay::Halflife(20.0),
        stats: vec![EwCovStat::Corr],
        min_weight: 3.0,
        precision_prior: None,
        mahal_quantiles: Vec::new(),
        pca: 0,
        pca_every: 0.0,
        max_rows_between_pca: u32::MAX,
        lags: Vec::new(),
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        shrinkage: None,
    };
    // Slots: corr, then lag_corr per lag and ordered pair; slot 3 is lag 1's
    // (x0, x1).
    let mut m = EwCovModel::new(EwCovCfg {
        stats: vec![EwCovStat::Corr, EwCovStat::LagCorr],
        lags: vec![1, 2],
        ..cfg()
    })
    .unwrap();
    check("ew_cov_lags", &signature(&mut m, 2), GOLDEN_EW_COV_LAGS);
    // Slots: corr, then pc0's variance, share, two loadings and score; the
    // score reads the eigenvectors and the means at once.
    let mut m = EwCovModel::new(EwCovCfg { pca: 1, ..cfg() }).unwrap();
    check("ew_cov_pca", &signature(&mut m, 5), GOLDEN_EW_COV_PCA);
    let mut m = EwCovModel::new(EwCovCfg {
        window: Some(30.0),
        ..cfg()
    })
    .unwrap();
    // Under `closed = "both"`, as `lasso_windowed_golden` says why.
    m.set_window_closed(WindowClosed::Both);
    check(
        "ew_cov_windowed",
        &signature(&mut m, 0),
        GOLDEN_EW_COV_WINDOWED,
    );
}

/// `marginal` with lags and the serial count they feed, with bins and the
/// best split, and under a window.
#[test]
fn marginal_paths_golden() {
    let cfg = || MarginalCfg {
        n_features: 2,
        n_targets: 1,
        decay: Decay::Halflife(20.0),
        min_weight: vec![3.0],
        lags: Vec::new(),
        serial_rule: None,
        cross_lags: None,
        bins: None,
        feature_moments: rheon_core::FeatureMomentLayout::PerTarget,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
    };
    let read = |m: &mut Marginal, f: &dyn Fn(&MarginalPair) -> [f64; 3]| {
        let mut out = Vec::new();
        for (i, (x, y, d, w)) in stream().into_iter().enumerate() {
            m.step(&x, &y, d, w);
            if matches!(i, 20 | 45 | 59) {
                out.extend(f(&m.pair(0, 1)));
            }
        }
        out
    };
    let mut m = Marginal::new(MarginalCfg {
        lags: vec![1, 2],
        serial_rule: Some(rheon_core::SerialRule::Truncated),
        ..cfg()
    })
    .unwrap();
    let got = read(&mut m, &|p| [p.n_serial, p.t_serial, p.lag_corr_xy[0]]);
    check("marginal_lags", &got, GOLDEN_MARGINAL_LAGS);
    let mut m = Marginal::new(MarginalCfg {
        bins: Some(Box::new(rheon_core::BinCfg {
            n_bins: 4,
            edges: None,
            rule: rheon_core::BinRule::Quantile,
            warm_rows: 10,
            stat: rheon_core::BinStat::Mean,
            refit_rows: 0,
            budget_mib: None,
            warm_clock: None,
            refit_clock: None,
            mad_anchor: false,
        })),
        ..cfg()
    })
    .unwrap();
    let got = read(&mut m, &|p| [p.split_gain, p.split_at, p.bin_mean_y[1]]);
    check("marginal_bins", &got, GOLDEN_MARGINAL_BINS);
    let mut m = Marginal::new(MarginalCfg {
        window: Some(30.0),
        ..cfg()
    })
    .unwrap();
    // Under `closed = "both"`, as `lasso_windowed_golden` says why.
    m.set_window_closed(WindowClosed::Both);
    let got = read(&mut m, &|p| [p.corr, p.beta, p.n_kish]);
    check("marginal_windowed", &got, GOLDEN_MARGINAL_WINDOWED);
}

/// `ew_class` under a window: the posterior, which reads the window's
/// class moments (its `coef` is task 186's).
#[test]
fn ew_class_windowed_golden() {
    let mut m = EwClass::new(EwClassCfg {
        window: Some(30.0),
        ..ew_class_cfg(Covariance::Full)
    })
    .unwrap();
    // Under `closed = "both"`, as `lasso_windowed_golden` says why.
    m.set_window_closed(WindowClosed::Both);
    check(
        "ew_class_windowed",
        &labelled_signature(&mut m, 1),
        GOLDEN_EW_CLASS_WINDOWED,
    );
}

/// `pca` on the golden stream's two columns mixed, `(3 x0 + x1, x0 - 0.5
/// x1)`, so its components differ (the columns alone are of one spread, a
/// tie `pca` withholds): component 0's variance, first loading and score at
/// rows 20, 45 and 59.
fn pca_signature(method: PcaMethod) -> Vec<f64> {
    let mut m = StreamPca::new(StreamPcaCfg {
        n_features: 2,
        n_components: 1,
        method,
        decay: Decay::Halflife(20.0),
        min_weight: 0.0,
        learning_rate: None,
        max_state_bytes: None,
    })
    .unwrap();
    let mut out = Vec::new();
    for (i, (x, _, d, w)) in stream().into_iter().enumerate() {
        let x = [3.0 * x[0] + x[1], x[0] - 0.5 * x[1]];
        let step = m.step(&x, &[], d, w);
        if matches!(i, 20 | 45 | 59) {
            out.extend([step.pred[0], step.pred[2], step.pred[4]]);
        }
    }
    out
}

#[test]
fn pca_golden() {
    check("pca", &pca_signature(PcaMethod::Svd), GOLDEN_PCA);
}

#[test]
fn pca_ccipca_golden() {
    check(
        "pca_ccipca",
        &pca_signature(PcaMethod::Ccipca),
        GOLDEN_PCA_CCIPCA,
    );
}

#[test]
fn pca_oja_golden() {
    check("pca_oja", &pca_signature(PcaMethod::Oja), GOLDEN_PCA_OJA);
}

/// A realistic stream for `ewm_moments`: a skewed column at a level of
/// about 6 (a shifted exponential of mean 3), an AR(1) column at 0.6, a
/// clock of uneven steps with a gap of 25, uneven weights with two rows of
/// weight 0 (the first among them). 400 rows.
fn moments_stream() -> Vec<([f64; 2], f64, f64)> {
    let mut s = 554_u64;
    let mut ar = 0.0;
    (0..400)
        .map(|i| {
            let u = 0.5 * (lcg(&mut s) + 1.0);
            let g = 3.0 - 3.0 * (1.0 - u).max(1e-12).ln();
            ar = 0.6 * ar + lcg(&mut s);
            let d = match i {
                0 => 0.0,
                200 => 25.0,
                _ => 0.6 + 0.4 * lcg(&mut s),
            };
            let w = if i == 0 || i == 57 {
                0.0
            } else {
                0.75 + 0.5 * lcg(&mut s)
            };
            ([g, ar], d, w)
        })
        .collect()
}

/// `ewm_moments`: a skew, an unbiased kurtosis, a fourth cumulant, a
/// co-moment of order (1, 2), a raw second moment and an autocorrelation at
/// a clock lag of 1.5, each with its standard error, read before rows 150,
/// 260 and 399; then the same terms over a window of 40 clock units. The
/// structure is held (two outputs a term, every one defined by row 150, a
/// positive skew of the skewed column, a positive autocorrelation of the
/// AR(1) one) and the numbers pinned.
#[test]
fn ewm_moments_golden() {
    let col = |c, p| (MomentLeg::of(c), p);
    let term = |name: &str, powers, kind, bias| MomentTerm {
        name: name.into(),
        powers,
        kind,
        bias,
    };
    let terms = vec![
        term("skew", vec![col(0, 3)], MomentKind::Standardized, true),
        term("kurt", vec![col(0, 4)], MomentKind::Standardized, false),
        term("k4", vec![col(0, 4)], MomentKind::Cumulant, true),
        term("co", vec![col(0, 1), col(1, 2)], MomentKind::Central, true),
        term("raw2", vec![col(1, 2)], MomentKind::Raw, true),
        term(
            "ac",
            vec![col(1, 1), (MomentLeg::lagged(1, 1.5), 1)],
            MomentKind::Standardized,
            true,
        ),
    ];
    let mut cfg = EwmMomentsCfg::new(Decay::Halflife(80.0), terms);
    cfg.clocked = true;
    cfg.emit_se = true;
    for (name, window, want) in [
        ("ewm_moments", None, GOLDEN_EWM_MOMENTS),
        ("ewm_moments_window", Some(40.0), GOLDEN_EWM_MOMENTS_WINDOW),
    ] {
        let mut m = EwmMoments::new(EwmMomentsCfg {
            window_clock: window,
            ..cfg.clone()
        })
        .unwrap();
        assert_eq!(
            m.n_outputs(),
            12,
            "{name}: a term and its standard error each"
        );
        let mut got = Vec::new();
        for (i, (x, d, w)) in moments_stream().into_iter().enumerate() {
            let step = m.step(&x, &[], d, w);
            if [150, 260, 399].contains(&i) {
                assert!(step.pred.iter().all(|v| v.is_finite()), "{name}: row {i}");
                assert!(step.pred[0] > 0.0 && step.pred[5] > 0.0, "{name}: row {i}");
                got.extend(&step.pred);
                got.push(step.n_eff);
            }
        }
        check(name, &got, want);
    }
}

fn bandit_signature(policy: BanditPolicy) -> Vec<f64> {
    let mut m = Bandit::new(BanditCfg {
        n_features: 2,
        n_arms: 3,
        policy,
        alpha: 1.0,
        epsilon: 0.2,
        ridge: 1.0,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        min_weight: 2.0,
        seed: 7,
        group_hash: 0,
        slot: 0,
        max_state_bytes: None,
        alpha_auto: false,
        scale_free: false,
        confidence: None,
    })
    .unwrap();
    let mut got = Vec::new();
    for (i, (x, y, d, w)) in stream().into_iter().enumerate() {
        let arm = Some((i % 3) as f64);
        let step = m.step(&x, &[y[0], arm], d, w);
        if matches!(i, 20 | 45 | 59) {
            got.extend(&step.pred);
        }
    }
    got
}

#[test]
fn bandit_golden() {
    check(
        "bandit_linucb",
        &bandit_signature(BanditPolicy::Linucb),
        GOLDEN_BANDIT_LINUCB,
    );
}

#[test]
fn bandit_lints_golden() {
    check(
        "bandit_lints",
        &bandit_signature(BanditPolicy::Lints),
        GOLDEN_BANDIT_LINTS,
    );
}

#[test]
fn bandit_eps_greedy_golden() {
    check(
        "bandit_eps_greedy",
        &bandit_signature(BanditPolicy::EpsilonGreedy),
        GOLDEN_BANDIT_EPS_GREEDY,
    );
}

#[test]
fn half_space_trees_golden() {
    let mut m = HalfSpaceTrees::new(HalfSpaceTreesCfg {
        n_features: 2,
        n_trees: 8,
        height: 5,
        window_rows: Some(15),
        limits: vec![Some((-3.0, 3.0)); 2],
        min_weight: 0.0,
        seed: 11,
        group_hash: 0,
        slot: 0,
        max_state_bytes: None,
        window_clock: None,
    })
    .unwrap();
    let mut got = Vec::new();
    for (i, (x, _, d, w)) in stream().into_iter().enumerate() {
        let step = m.step(&x, &[], d, w);
        if matches!(i, 20 | 45 | 59) {
            got.push(step.pred[0]);
        }
    }
    check("half_space_trees", &got, GOLDEN_HALF_SPACE_TREES);
}

fn rcf_signature(shingle_size: usize) -> Vec<f64> {
    let mut m = RandomCutForest::new(RandomCutForestCfg {
        n_features: 2,
        n_trees: 8,
        tree_size: 24,
        shingle_size,
        min_weight: 0.0,
        seed: 13,
        group_hash: 0,
        slot: 0,
        max_state_bytes: None,
    })
    .unwrap();
    let mut got = Vec::new();
    for (i, (x, _, d, w)) in stream().into_iter().enumerate() {
        let step = m.step(&x, &[], d, w);
        if matches!(i, 20 | 45 | 59) {
            got.push(step.pred[0]);
        }
    }
    got
}

#[test]
fn random_cut_forest_golden() {
    check(
        "random_cut_forest",
        &rcf_signature(1),
        GOLDEN_RANDOM_CUT_FOREST,
    );
}

#[test]
fn random_cut_forest_shingle_golden() {
    check(
        "random_cut_forest_shingle",
        &rcf_signature(2),
        GOLDEN_RANDOM_CUT_FOREST_SHINGLE,
    );
}

// --- generated; see the module docs ---
const GOLDEN_MULTINOMIAL: &[f64] = &[
    0.4332373837356859,
    0.000679527053850029,
    0.5661812265469003,
    0.27881221045323984,
    0.0213830226720053,
    0.3732040926596283,
    0.28795040581107423,
    0.9779374502741447,
    0.06061468079347152,
    0.2797813716603885,
    f64::NAN,
    0.586291380935684,
    0.44985164760868523,
    f64::NAN,
    0.26970668215385446,
    0.27036698073092613,
    f64::NAN,
    0.1440019369104616,
];
const GOLDEN_TOBIT: &[f64] = &[
    0.1515462881515997,
    0.15124075898164702,
    0.01291699136884633,
    0.06786057862325068,
    1.5,
    2.1763148947950057,
    1.0,
    0.0492475511816066,
    0.005883428929581998,
    -0.04808982441001455,
    0.8075333546892288,
    0.05534930108421014,
];
const GOLDEN_ORDINAL: &[f64] = &[
    0.409702840864944,
    0.015211482224003226,
    0.4851752041931385,
    0.3088252096006926,
    0.04385477706422536,
    0.4226209475002487,
    0.2814719495343634,
    0.9409337407117714,
    0.09220384830661277,
    0.41488479870170175,
    0.014317608230884267,
    0.5243251780190021,
    0.44274072386549745,
    0.03914907725786416,
    0.4734351500125946,
    0.14237447743280085,
    0.9465333145112516,
    0.0022396719684032707,
];
const GOLDEN_FM: &[f64] = &[
    -0.21972417023239793,
    2.1668027732636603,
    -0.06960891840903462,
];
const GOLDEN_FM_FFM_LOGISTIC: &[f64] =
    &[0.45082464103772624, 0.9926705787636015, 0.43611366397793333];
const GOLDEN_AMF_CLASSIFIER: &[f64] = &[
    0.0,
    0.7754864271283488,
    0.11626597134519104,
    0.1082476015264602,
    1.0,
    0.40794211695871024,
    0.41562660209377966,
    0.17643128094751004,
    2.0,
    0.032947530864197515,
    0.03294753086419761,
    0.9341049382716049,
    0.0,
    0.7821067821067822,
    0.10894660894660896,
    0.10894660894660896,
    1.0,
    0.40595238095238095,
    0.430952380952381,
    0.16309523809523807,
    2.0,
    0.03294753086419753,
    0.03294753086419753,
    0.934104938271605,
];
const GOLDEN_AMF_REGRESSOR: &[f64] = &[
    -0.9370782805741694,
    -0.6318022258647977,
    0.22315243183525602,
    -0.2671366378963194,
    0.028153719300630237,
    -1.21051134673791,
    -0.9377765926146773,
    -0.5745342201729596,
    0.15812310723270773,
    -0.19277349166946248,
    -0.012395528436732473,
    -1.046524681722054,
    -0.8356449886138129,
    -0.4551731562758442,
    0.13293156670827624,
    -0.29883528705458423,
    -0.005407814426325527,
    -1.199424794800926,
];
const GOLDEN_HOEFFDING_TREE_CLASSIFIER: &[f64] = &[
    2.0,
    0.2585451952453688,
    0.1553191660650839,
    0.5861356386895473,
    0.0,
    0.825098013950132,
    0.15376095616161528,
    0.02114102988825263,
    2.0,
    0.0,
    0.06670355510550383,
    0.9332964448944963,
    2.0,
    0.29411764705882354,
    0.14705882352941177,
    0.5588235294117647,
    0.0,
    0.825098013950132,
    0.15376095616161528,
    0.02114102988825263,
    2.0,
    0.0,
    0.06670355510550383,
    0.9332964448944963,
];
const GOLDEN_HOEFFDING_TREE_REGRESSOR: &[f64] = &[
    0.12519846580697713,
    -0.5001812325251223,
    -1.509861744230559,
    2.0221151894300027,
    -1.4738034047344724,
    -3.0716899130543776,
];
const GOLDEN_BANDIT_LINUCB: &[f64] = &[
    2.0,
    0.8648044978685303,
    0.7442035668399357,
    0.6680472431863496,
    0.8648044978685303,
    2.0,
    2.372881038924643,
    2.0250247455692296,
    2.0215735934476253,
    2.372881038924643,
    0.0,
    0.5868900036342566,
    0.5868900036342566,
    0.2727728153642416,
    0.3690478307768925,
];
const GOLDEN_BANDIT_LINTS: &[f64] = &[
    0.0,
    1.1487430280308764,
    1.1487430280308764,
    0.44469119795254314,
    0.3438313831289912,
    1.0,
    2.3825753393773024,
    0.6203404885258577,
    2.3825753393773024,
    2.3478174085998678,
    1.0,
    0.7065477069448141,
    0.3240927661703457,
    0.7065477069448141,
    0.1984459950920925,
];
const GOLDEN_BANDIT_EPS_GREEDY: &[f64] = &[
    2.0,
    0.2992195456662808,
    0.17036191334231351,
    0.17644795775892538,
    0.2992195456662808,
    0.8666666666666667,
    1.0,
    0.9525031908501337,
    0.8260804516386098,
    0.9525031908501337,
    1.6993221142816068,
    0.06666666666666667,
    0.0,
    0.038816960283708374,
    0.038816960283708374,
    -0.09908647517274956,
    0.009427740587513694,
    0.8666666666666667,
];
const GOLDEN_HALF_SPACE_TREES: &[f64] =
    &[0.5571428571428572, 0.7564814814814815, 0.5842592592592593];
const GOLDEN_RANDOM_CUT_FOREST: &[f64] =
    &[2.3333333333333335, 4.191220238095237, 1.6577380952380951];
const GOLDEN_RANDOM_CUT_FOREST_SHINGLE: &[f64] =
    &[1.9479166666666665, 5.003472222222222, 2.3839285714285716];
const GOLDEN_ISOTONIC: &[f64] = &[
    0.058108255205977066,
    -1.1322602444563972,
    0.7026314179645919,
    -0.14824593943839737,
    0.5234052159619503,
    0.29246475639087166,
    0.2366208367723027,
    0.09857297030304095,
    0.058108255205977066,
    -1.2452224788841555,
    1.2824141151347344,
    -0.3156758345391851,
];
const GOLDEN_ISOTONIC_DECAYED: &[f64] = &[
    0.060139151477943076,
    14.342256954981341,
    -0.9887640434617117,
    26.867539807603332,
    0.7998676929930724,
    16.92073916656056,
    -0.18039268640178485,
    20.212303545600623,
];
// Moved for PLAN 788 (2026-12-19): the ridge counts rows of the learned
// rows' mean weight. Before, at the predictions (the counts did not move):
// `GOLDEN_KRLS` entries 0, 2, 6, 9 and 13 -0.46165572600355265,
// -0.6253749583958156, -0.4366939401633355, -0.44643390571134856,
// -0.015921320833547664; `GOLDEN_KRLS_DECAYED`
// -0.44607306028888305, -0.611127977922333, -0.11897200792284321.
const GOLDEN_KRLS: &[f64] = &[
    -0.46718400730257514,
    10.0,
    -0.6253749583958162,
    15.0,
    -0.12996024879564588,
    19.0,
    -0.4418668373721928,
    -0.6205755187028339,
    -0.036576778121862163,
    -0.45331904973562887,
    10.0,
    -0.5353209579385729,
    15.0,
    -0.015921320833547525,
    15.0,
];
const GOLDEN_KRLS_DECAYED: &[f64] = &[
    -0.4519724590216845,
    8.186167028692243,
    -0.6100586248826181,
    19.19679054593763,
    -0.1192664421969497,
    18.98632160451895,
];
const GOLDEN_DEPENDENCE: &[f64] = &[
    0.9061060810559106,
    0.6365932440892251,
    0.8420035169533465,
    0.5083881158840969,
    0.9055341055341055,
    -0.5467181467181467,
    0.7435897435897436,
    -0.38461538461538464,
    0.6015444015444016,
    0.2355212355212355,
    40.0,
    0.851382750390518,
    0.546278483501774,
    0.788882750390518,
    0.408778483501774,
    0.8960600375234522,
    -0.4669793621013133,
    0.7128205128205128,
    -0.32051282051282054,
    0.5572232645403377,
    0.07879924953095685,
    40.0,
    0.8167931246378947,
    0.5429614996033829,
    0.7398700477148177,
    0.4147563713982547,
    0.9,
    -0.5587044534412956,
    0.7139001349527665,
    -0.3576248313090418,
    0.6171052631578947,
    0.20065789473684215,
    40.0,
];
const GOLDEN_DEPENDENCE_DECAYED: &[f64] = &[
    0.9096562134610542,
    0.9110460417196918,
    21.760347800742558,
    0.8068912741344788,
    0.7698545777081839,
    26.867539807603332,
    0.7138081812140171,
    0.5746220714995371,
    20.212303545600623,
];
const GOLDEN_VECTOR_AR: &[f64] = &[
    -1.3624877009041483,
    -0.9575397923672513,
    4.019499860327604,
    0.036369402723589045,
    0.9687422818435274,
    0.08427699341969125,
    0.9564241304563953,
    0.4050506123572182,
    0.2886185659752348,
    0.07171773421404884,
    1.149538522967612,
    0.3298855295951798,
    0.3028569888145593,
    -0.7970503019968946,
    0.29853169370911875,
    -0.9264161892058684,
    -0.47459807771903295,
    0.12083085452706616,
    0.03000634382120534,
    -0.012386755073765372,
    0.21709604100211385,
    -0.6487106982354279,
    -0.3270051728436947,
    0.10028670733886154,
    0.044148855113590235,
    0.11470926180842712,
    0.16294745594249044,
    0.47932882407435745,
    0.16757931012775473,
    0.47658459629346495,
    0.018570353601847583,
    0.04825021051414922,
    0.06854066470326302,
    0.2016203077456145,
    0.0704889636983615,
    0.20046600192898417,
];
const GOLDEN_REALIZED: &[f64] = &[
    20.301763088150093,
    14.759940068702221,
    15.210767597581253,
    152.5427122837151,
    1.402318388804083,
    0.26175973848626405,
    0.0,
    10.459155766645733,
    10.666641708919796,
    11.845985890132823,
    97.82724355929129,
    -0.0959290453578188,
    2.354413313024124,
    0.0,
    15.904128496397625,
    18.076509676161184,
    19.541166883965733,
    266.2749803565534,
    -0.814198695809355,
    -0.18028949568691144,
    0.0,
];
const GOLDEN_REALIZED_WINDOW: &[f64] = &[
    23.20165621168584,
    15.272184745405498,
    14.77767677736757,
    146.95773760815013,
    1.404546307462129,
    0.2768024645607887,
    0.0,
    12.833685109912663,
    14.059823810764128,
    13.546309083923113,
    188.87998695368736,
    -0.3926440586734898,
    2.6349174735544527,
    0.0,
    11.7484856053016,
    14.979828661622616,
    12.579384454213699,
    131.7993766981005,
    -1.1303475241381273,
    -0.1662952885840179,
    0.0,
];

const GOLDEN_PCA: &[f64] = &[
    3.111731224759684,
    0.9381509032059694,
    0.3805052170124993,
    3.5709325086051242,
    0.9585947766729436,
    2.0614940695355655,
    3.993684243361783,
    0.9648635656349285,
    -0.6711049564076937,
];
const GOLDEN_PCA_CCIPCA: &[f64] = &[
    3.0947140108359883,
    0.9392450889119539,
    0.381798733276914,
    3.5578435679969886,
    0.9579038842355805,
    2.063278804381221,
    3.984871387572133,
    0.9643292688869347,
    -0.6710734268145182,
];
const GOLDEN_PCA_OJA: &[f64] = &[
    3.0407400810474576,
    0.9162070213751425,
    0.35588819104155783,
    3.519191553423375,
    0.9638677378816289,
    2.0469372985484084,
    3.954591836341751,
    0.9755719093513584,
    -0.6711043772119846,
];
const GOLDEN_EWM_MOMENTS: &[f64] = &[
    2.8329964637774814,
    16.02475808583336,
    1342.4260623665018,
    0.19749780915523601,
    0.45361175689062017,
    0.08653074498767489,
    0.6227033929036353,
    4.424843520682192,
    1088.4487593316915,
    0.15013223770551765,
    0.0528104410605394,
    0.1039648761186183,
    75.16866030031775,
    2.3011944298525524,
    11.644114135119917,
    941.9942065251553,
    0.08280406423595192,
    0.5782095311811001,
    0.20838520778454261,
    0.46604866892042085,
    2.9573294573236737,
    643.2681080958494,
    0.13376235812053172,
    0.054581904025623545,
    0.07441600775973262,
    86.00883395894138,
    1.839216837975061,
    8.407160392465022,
    397.6953053029218,
    0.33907848144993424,
    0.7133314202793511,
    0.393455614799461,
    0.5006575162868554,
    3.7577927563274716,
    378.69849162898095,
    0.18538010107369973,
    0.05306375077557374,
    0.05573958304140239,
    120.41184145309974,
];
const GOLDEN_EWM_MOMENTS_WINDOW: &[f64] = &[
    0.9302446287947042,
    3.4345051986135253,
    9.71287769945026,
    0.16988343024479924,
    0.5582423507347112,
    0.13058435201476315,
    0.19183122137139663,
    0.6066857489249887,
    16.83390768274169,
    0.17041953387867434,
    0.08487785071546758,
    0.14374730188285947,
    42.84779336144839,
    1.9567292633956257,
    9.476294398981619,
    865.7713801823895,
    -0.12223676107434481,
    0.8094345047851008,
    0.23519325716714704,
    0.5372767949758197,
    2.0912773835351843,
    786.3941580315961,
    0.3167673565461328,
    0.1270772046877625,
    0.12535619396484723,
    35.608016459273706,
    1.4778260868020379,
    4.575808230696152,
    98.92582037975185,
    0.3087690477889771,
    0.8932579053788221,
    0.4522764808837566,
    0.27975225011452476,
    1.1735985002288558,
    51.75962935810329,
    0.39093203611902083,
    0.12480108077550034,
    0.10613107986933701,
    46.13394192468252,
];
// Moved for PLAN 788 (2026-12-19), with `GOLDEN_GLM` and `GOLDEN_GLM_CAP`:
// the ridge is `R` rows of the learned rows' decayed mean weight, where it
// was `R` rows of Kish's weight-weighted mean `Q/d`. Before: adaptive
// 0.7953348077052967, 1.6184007883575389, 1.3216637189324592; plain
// 0.7957062093874411, 1.7698912768909034, 1.1296752707284978; cap NaN,
// 2.515427594840121, 1.1371381530316689.
// Moved for PLAN 873 (2026-12-21): `rescale` scales by decayed `rows_share`.
// Before: 0.7943571935772296, 1.6220142946515659, 1.3227465497405495.
// Moved for PLAN 915 (2026-12-23): under raw squares the scales' second row
// weighs the first as itself, not aged by the step. Before:
// 0.7935192172965594, 1.6203243213869818, 1.3225856873797874.
const GOLDEN_GLM_ADAPTIVE: &[f64] = &[0.793433256669243, 1.620318381415907, 1.3225622161354764];
const GOLDEN_EXPECTILE_ADAPTIVE: &[f64] = &[
    0.2872272027783371,
    2.238386374921915,
    -0.02533444695469364,
    0.2974836141401697,
    1.5010145670327595,
    -0.7626981494934905,
];
// Moved for PLAN 873 (2026-12-21): `rescale` scales by decayed `rows_share`.
// Before: 0.7950205620810123, 1.7737619307083567, 1.129789580663503.
// Moved for PLAN 915, as `GOLDEN_GLM_ADAPTIVE`. Before: 0.7947601393525301,
// 1.7737948419127687, 1.129377734533311.
const GOLDEN_GLM: &[f64] = &[0.7947694932868139, 1.7739312630560127, 1.1293726164540157];
// Moved for PLAN 871 (2026-12-20): the Tweedie's past curvature re-read at
// each step's fit under the log link; and PLAN 873 (2026-12-21): `rescale`
// scales by decayed `rows_share`. Before 873: NaN, 2.5257853462175284,
// 1.1391028364104263.
// Moved for PLAN 915, as `GOLDEN_GLM_ADAPTIVE`. Before: NaN,
// 2.529561532260608, 1.138443800508129.
const GOLDEN_GLM_CAP: &[f64] = &[f64::NAN, 2.5295606151236885, 1.1384439912213327];
const GOLDEN_EXPECTILE: &[f64] = &[
    0.2872272027783377,
    2.2382814276574305,
    -0.025375137779422796,
    0.2974279049902375,
    1.5009375214145098,
    -0.7627746382539174,
];
const GOLDEN_EXPECTILE_WINDOW: &[f64] = &[
    0.17140230333420894,
    2.1597897765029037,
    -0.09429148958664912,
    0.21494535870088397,
    1.5275121622468841,
    -0.7810027335106366,
];
const GOLDEN_HAWKES: &[f64] = &[
    0.5698035355306798,
    0.3189638413584075,
    0.4443771726681645,
    0.4067008349412284,
    0.17274161174942407,
    -0.25623622092507065,
];
const GOLDEN_HAWKES_WINDOW: &[f64] = &[
    0.6869138969117743,
    0.28538342803512085,
    0.4593991977177034,
    0.5920678320322507,
    -0.30485849466826326,
    -0.18213030070959965,
];
// Frozen 2026-10-09 (docs/PLAN.md task 223 (b)); the moments, the lag
// pairs and the median are held to their definitions in `audit/tests.rs`.
const GOLDEN_AUDIT: &[f64] = &[
    0.007351359111987893,
    0.6172135907442536,
    -0.21888805190556487,
    -1.297830470011374,
    0.10337402765025028,
    0.5182677744840106,
    1.4146505816120811,
    -0.10763359428819168,
    -8.230048359338621,
    0.002080856123662307,
    -0.11940372649057979,
    2.202151259526913,
    3311.0,
];
const GOLDEN_BOCPD: &[f64] = &[
    0.04617202802926437,
    0.05977980779859338,
    0.04295639028471272,
];
// Frozen 2026-10-06 (task 179), after a longhand of the clock form in plain
// probabilities -- weighted runs two-pass, the step's chance moved to the
// empty run before each row, pruned at 1e-8 -- gave the same three numbers
// to 4e-14.
const GOLDEN_BOCPD_ON_THE_CLOCK: &[f64] = &[
    0.01304148203335747,
    0.026769829077477554,
    0.009878006501232724,
];
// Re-frozen 2026-09-19 for the review's S3: the delta-method gradient of `ρ`
// carried the wrong powers of `σ_x` and `σ_y`, so `D̂` and every `Q` moved
// where the two columns' variances differ, as this stream's do. The
// finite-difference check in `corrchange.rs` is what the new numbers rest on.
// Regenerated 2026-09-28 (docs/PLAN.md task 114): the long-run variance's
// kernel is WKD's `1 − l/γ`, where it was Newey–West's `1 − l/(γ+1)`
// (0.8418929529846794, 0.7933802263147072, 0.787701333637405).
const GOLDEN_CORRCHANGE: &[f64] = &[0.6469993250907099, 0.6637003325160533, 0.5067551764605898];
// Re-frozen 2026-09-06: `hmm`'s `min_weight` used to withhold a row from
// the *update* as well as from the report, so the first rows of this stream
// (`min_weight = 3`) never reached the filter. It now gates the report
// alone, as it does in every other model.
// Re-pinned 2026-10-08 (docs/PLAN.md task 214): a row reads the transition
// matrix from counts its clock has aged, `(λA + τ)/Σ`, where it read `(A +
// τ)/Σ`, so a zero-weight row is clock alone (hard rule 9). A replica written
// from the module docs gives these to 2.5e-16, and the old ones, under the old
// reading, to 1.2e-16 (-1.1511065244639265, -2.6218190023816343,
// -0.875789289803333).
// Re-pinned 2026-11-20 (schema 70, rule 5's twenty-second exception): the
// states' covariances forget toward a stabilized prior worth `d` rows, `Σ =
// (W·M + d·diag(ψ))/(W + d)`, where they kept a decaying ridge; `hmm`'s
// `tests_stabilized` holds that recursion against one carried in 512 bits,
// and `tests/test_second_opinion.py` against scikit-learn's QDA at no decay.
// Before: -1.1509510476558056, -2.6217067703865613, -0.8756632595908331.
// Re-pinned 2026-12-01 (review 584, M2-2 and M2-3): under `full` the prior's
// target is the pooled within-state covariance, `diag(√ψ)·R·diag(√ψ)`, and
// each row's squared deviations are winsorized at `c·ψ` before `ψ` takes
// them; `hmm`'s `tests_584` holds both. Before: -1.1938166867425974,
// -2.6918303565613972, -0.8942115051164505.
const GOLDEN_HMM: &[f64] = &[
    -1.1942011775144614,
    -2.5894938752790817,
    -0.9008344505090158,
];
const GOLDEN_RCOV: &[f64] = &[15.118271471980519, -2.2219191583655915, 22.721761773534745];
// Re-pinned 2026-10-05 (docs/PLAN.md task 158): the stream runs `preavg_rows
// = 6` at the default `theta`, and the bias term now reads θ from that window,
// `k_n/√n`, as CKP's Eq. 7 defines it, where it read the configured `theta`.
// Re-pinned 2026-10-05 (task 159, D1): the pre-averaged estimate now forms
// CKP's first term, `Ȳ₀`, so a block has `n − k_n + 2` terms and the scale
// counts the terms summed; the entries moved by 4e-4 to 3e-3.
// Re-pinned 2026-10-06 (review CE1): the estimate is rescaled by `1/(1 −
// ψ₁/(2ψ₂k_n²))`, CKP's footnote 1, which at `k_n = 6` is exactly 19/16
// (`ψ₁ = 1`, `ψ₂ = 19/216`); each entry is the last pin times 19/16, to an ulp
// (7.978660961271573, -1.6354544255766184, 20.275069787152503).
const GOLDEN_RCOV_PREAVG: &[f64] = &[9.474659891509994, -1.9421021303722343, 24.0766453722436];
// `deco` and `deco_loglik` re-pinned 2026-11-22 (PLAN 551): `rho` is the
// ratio of the EW means of the row's numerator and denominator, and the
// linear form their averaged DCC recursion, learning once the standardiser's
// Kish size passes 5, where it was the EW mean of `u` and the recursion on
// it; `loglik` moves with the level it is read at. The pins were
// (-0.05328065158114557, -0.10464551302436545, -0.036211528292942816) and
// (-2.2831901919538913, -3.7586606055778677, -1.896095909765855).
// `deco.rs`'s `the_ratio_level_is_its_definition` holds the recursion to
// its longhand sums.
const GOLDEN_DECO: &[f64] = &[
    0.03481957260969185,
    -0.18599722774742422,
    -0.05901327009183074,
];
const GOLDEN_DECO_LOGLIK: &[f64] = &[-2.2843768890798684, -3.654894485613948, -1.897177036587538];
// `ewridge`, `ewridge_std` and `lasso` re-frozen 2026-09-14 (docs/PLAN.md
// task 81): the target is null on row 31, and under `target_gaps =
// "own_rows"` its Gram no longer learns that row's features, so rows 45 and
// 59 moved; row 20, before it, moved in the last bits only (`lasso` keeps
// its cross-moments centred now, N2).
const GOLDEN_EW_RIDGE: &[f64] = &[0.23958810892448573, 2.20363868480897, -0.06755913936964057];
const GOLDEN_EW_RIDGE_WINDOWED: &[f64] =
    &[0.23958810892448573, 2.192008777608849, -0.07602329017942382];
const GOLDEN_EW_RIDGE_STD: &[f64] = &[
    0.24074332641726603,
    2.1866449169182474,
    -0.06533729995816817,
];
// The three through-origin signatures, frozen 2026-09-19 (the review's T1)
// on the build with B2 fixed: `ewridge_origin_std` reads the prior.
const GOLDEN_EW_RIDGE_ORIGIN_STD: &[f64] = &[
    -0.06496193224777927,
    1.900894045241888,
    -0.31464368574465446,
];
const GOLDEN_HUBER_ORIGIN_STD: &[f64] = &[
    -0.06606160896249036,
    1.9278207732957797,
    -0.3195028239242011,
];
// The three `kalman` signatures, regenerated 2026-10-06 (review 2026-10-05,
// CC4): before a target's first residual its noise is the row's innovation
// squared, where it was the literal 1, and its prior variance is `p0` times
// that first noise, where it was `p0` in the target's units. Each matches
// `tests/reference.py`'s `kalman_ref`, with the same rules, on this stream to
// 1.3e-14; the old values matched the old `kalman_ref` to 6.3e-16.
//
// Every `kalman` signature again for task 211 (2026-10-08): the process noise
// is charged once on each row that observes the target, for the whole clock
// since the last, `Q D²`, so the null target on row 31 takes its clock into
// row 32's charge (`Q 2²`, where two rows charged `Q 1²` each); and a
// standardizing filter sizes each coefficient's prior once its feature's
// scale is usable, from the mean squared innovation over three rows, and
// follows the moments from its first row, with no warm-up. Rows 45 and 59
// moved for all five; row 20, before the null, for the standardizing two
// alone. Before: `kalman_plain` 2.226426987212936 and -0.05944106082324331,
// `kalman_q` 2.1635957406955013 and -0.08050613330500465, `kalman_obs_var`
// 2.2123547676208344 and -0.06081942698886093 (rows 45 and 59). The new
// values match `tests/reference.py`'s `kalman_ref`, rewritten from the module
// doc with the state re-mapped on every row, to 1.8e-15 (the scratchpad's
// `replica_rust_pins.py`).
// Regenerated 2026-12-13 (review 2026-12-11, TS-01 / RUN-10): discount-factor
// ageing for `coef_half_life`, linear `q * D` with exact OU reversion variance
// for explicit `q`, and clock-only ageing across null targets. Verified
// against `tests/reference.py`'s `kalman_ref` and `tests/test_kalman_discount.py`.
const GOLDEN_KALMAN_PLAIN: &[f64] = &[0.2516139242267409, 2.218027123352833, -0.05808144968669307];
// Moved for PLAN 788 (2026-12-19): `delta` counts rows of the learned
// rows' decayed mean weight `m = Σλ^a w/Σλ^a` (this stream's weights are
// 0.5, 1 and 1.5), the prior in the factor re-sized when the rule asks.
// Before: 0.24355619170018697, 2.1844587322364037, -0.06708586579330882.
const GOLDEN_RLS: &[f64] = &[0.24345856770750665, 2.18422500435128, -0.06707947898647933];
// `kalman` and `kalman_revert` again for task 206 (2026-10-08): past the
// standardizer's warm-up, 22 rows by Kish's count of the weights, `b` and `P`
// follow every move of the moments (review round 5, G1). Row 20 is inside the
// warm-up and kept its bits; rows 45 and 59 were 1.9517466851899055 and
// 0.026207278510925018 (`kalman`), 1.153918160782199 and 0.028098479936384025
// (`kalman_revert`). `tests/reference.py`'s `kalman_ref`, with the warm-up and
// the change of coordinates by matrix products, gives the new ones to 1.4e-14.
// Task 211 (above): `kalman` was 0.08051708612823805, 1.9812568625118254 and
// -0.06615560201475972, `kalman_revert` 0.3098186122738434, 1.1519113095475324
// and 0.009601088217273672. `kalman_revert` again for task 214 (2026-10-08):
// a reverting slot's process noise for a gap `D` is `q ((1 − 2^(−D/r)) /
// θ)²`, bounded, where it was `q D²`; row 40's gap of 25 is three of slope
// 2's half-lives of 8. `kalman_ref`, rewritten from the module doc, gives
// the new ones to 8.4e-16, and the old ones, 0.4810076582323497,
// 1.2730031757113542 and 0.13848333209268554, under the old charge to 1.8e-15.
// Both again for task 214's prior: `R` is the weighted median of the first
// three rows' squared innovations over the median of a χ²₁, where it was
// the mean over the rows so far. `kalman_ref` with the median gives the new
// ones to 1.0e-16; they were 0.22526048935963278, 2.2330040098824835 and
// -0.06612869061558382 (`kalman`), and 0.4810352559516703,
// 1.1575926629367428 and 0.16244017811259087 (`kalman_revert`).
// Regenerated 2026-12-13 (review 2026-12-11, TS-01 / RUN-10; see
// `GOLDEN_KALMAN_PLAIN`'s note).
const GOLDEN_KALMAN: &[f64] = &[0.2243626731597682, 2.206199091536815, -0.06481065712365339];
const GOLDEN_KALMAN_REVERT: &[f64] = &[0.4020849200945511, 1.075126106086344, 0.12972067131413076];
const GOLDEN_LASSO: &[f64] = &[
    0.25359037757905656,
    2.1511829817060866,
    -0.06380197762074491,
];
const GOLDEN_HUBER: &[f64] = &[0.2431909931355622, 2.2046451423295514, -0.06491242691901175];
// Regenerated 2026-09-26 (review, G2): the quantile nudge is bounded by the
// row's leverage, which binds on this stream's early rows; the three values
// moved by 1.4e-3, 1.3e-3 and 4e-4 of themselves, and the QuantReg oracles
// in `robust.rs` hold. Regenerated again 2026-10-05 (review, TC1b): the
// leverage is the row's full one against the band system, where it was the
// Gram's diagonal; the early rows' band Gram is not diagonal, so the bound
// they bind moved, and the three values by 5.1e-4, 4.6e-4 and 1.5e-3 of
// themselves. The QuantReg oracles hold. Regenerated again 2026-12-06
// (PLAN 651; review 2026-12-05, THY-25): the warm-up reads Kish's size of
// the rows' weights, which this stream's 0.5, 1 and 1.5 hold below their
// count, so the fit leaves least squares later; the three values moved by
// 9.8e-3, 5.0e-5 and 5.6e-3 of themselves. The QuantReg oracles hold, and
// statsmodels' WLS holds the warm-up (`tests/test_second_opinion_quantile_
// warmup.py`).
// Regenerated again 2026-12-22 (PLAN 821): quantile now tracks a centered
// MAD residual scale via `SignedEwQuantile(32, 6)` and uses the vanishing
// conquer bandwidth `((k + ln max(n, 1)) / n)^0.4` over true Kish size `n`
// (numerical floor 1e-6) unless an explicit `quantile_eps` overrides the
// floor. Here the explicit `quantile_eps = 0.2` sits below the early conquer
// bandwidth while the centered MAD replaces uncentered `MAD(|r|)`; the three
// values moved by 9.2e-3, 6.7e-4 and 1.4e-2 of themselves. The QuantReg
// oracles hold.
const GOLDEN_QUANTILE: &[f64] = &[0.272640507932147, 2.236229655925667, -0.019114424525142823];
// Regenerated for the code review's C24 (2026-09-15), this and the next:
// under a half-life the proximal term is a decayed sum of its own, where `n`
// was decayed inside its square root and every coefficient shrank.
// Both moved on 2026-09-29 (docs/PLAN.md task 115 (d)): under a half-life the
// penalties now age with the sums, so the fit no longer shrinks between rows.
// Both moved again on 2026-10-08 (task 215), at rows 45 and 59, after the
// null target at row 31: the penalties keep their size, and the first row to
// teach after it meets the sums aged by two rows (-0.093% and +0.032% for the
// logistic loss, -0.17% and +0.18% for the squared). `ftrl_ref`, rewritten
// from the module docs, gives them to 1.2e-15 (and the old ones, under the
// old scale, to 1.6e-15).
// Both moved again on 2026-12-13 (review 2026-12-11, GLM-01): round 0's
// proximal prior `beta/alpha` starts in `prox` and ages with the sums, `n`
// ages by `owed^2` so `sqrt(n)` ages alongside `prox`, and the intercept is
// outside `l1`/`l2` at every half-life. `ftrl_ref`, rewritten from the module
// docs, matches both to 1e-12. The three were 0.30033934813632857,
// 2.1737716010750496, -0.05003225711626444 and 0.4905719577455938,
// 0.6355286615357303, 0.43021936090127355.
// Moved again for PLAN 788 (2026-12-19): the step reads a row's weight
// over the rows' decayed mean weight `u = Σλ^a w/Σλ^a` (this stream's
// weights are 0.5, 1 and 1.5), where it read the weight itself.
// `tests/reference.py`'s `ftrl_ref`, `tests/reference_paths.py`'s `pa_ref`
// and `sgd_ref`, each with `u`, give the new values to 9.1e-17 (`.claude/coord/prior-units-788/
// golden_check.py`).
const GOLDEN_FTRL_SQUARED: &[f64] = &[
    0.29897955734164594,
    2.1716435677976125,
    -0.052272110828319354,
];
const GOLDEN_FTRL: &[f64] = &[0.4923867017972356, 0.6385761736398194, 0.4316175615544335];
// Regenerated for docs/PLAN.md task 74 (2026-09-08): `standardize`
// standardises against the moments with the row admitted, so every
// prediction of this scaled fit moved. Again for task 195 (2026-10-07):
// `huber_delta` is in units of the residual's EW std (U1), so the cut of 0.5
// is 0.5·s where it was 0.5 of the target; a replica of the docstring's
// recursion -- the scaler with the row admitted, `s²` the EW mean of the
// squared out-of-sample residuals -- gave those three to 1e-15. Again for
// task 206 (2026-10-08): past the scaler's warm-up, 22 rows by Kish's count of
// the weights, the coefficients are held in the caller's units and each step
// mapped into them by its own row's scaler (review round 5, G1). Row 20 is
// inside the warm-up and kept its bits; rows 45 and 59 were
// 0.8740905120546256 and -0.026418737010923815. `tests/reference_paths.py`'s
// `sgd_ref` under `standardize`, the moments by their definition, gives the
// new ones to 1.3e-17. Again for task 270 (h)-B (2026-10-24): `inv_scaling`'s
// rate reads the weight decayed to the row, `lam·W`, where it read `W`, so a
// zero-weight row in between moves nothing; the three were
// -9.140859901712872e-5, 0.9626546015542387 and -0.09404195296589056, and
// `sgd_ref` with the new rate gives the new ones to 1.2e-16. Again for review
// C1 (2026-11-20): the scaler reads a row in the stream's own unit of weight,
// `Σw²/Σw` of the warm-up's rows (here 1.147 at the switch), while it warms
// up and `min` of it and the row's weight once the fit is held, where it read
// every row at 1, and keeps that weight of history into a row; this stream's
// weights are 0.5, 1 and 1.5, so every row from the second moved. The three
// were -0.038104258384859244, 0.9538283159665557 and -0.1118003974730884;
// `sgd_ref` with the new read gives the new ones to 2.3e-16. Again for
// review 584 (M6-1, M6-2, M6-3, M6-5): one row's weight is the scaler's
// weight over its weighted rows, the warm-up switches once each feature's
// variance is known to 0.3, the level compares its gains as gains, and the
// shared rate is capped where a step would overshoot its row; the three
// were -0.042084949526490584, 0.9624471778471987 and -0.11215033114181669.
// Then -0.04487749837390256, 0.9572153318533523, -0.1333693329363017, and
// `GOLDEN_SGD_SQUARED`'s 0.31727038792368356, 1.429415537069254,
// -0.007974524370910653, `GOLDEN_SGD_SIMPLEX`'s 0.5169094734826561,
// 1.109247996359838, -0.020146022626397198.
// Moved again for PLAN 788 (2026-12-19): the step reads a row's weight
// over the rows' decayed mean weight `u = Σλ^a w/Σλ^a` (this stream's
// weights are 0.5, 1 and 1.5), where it read the weight itself.
// `tests/reference.py`'s `ftrl_ref`, `tests/reference_paths.py`'s `pa_ref`
// and `sgd_ref`, each with `u`, give the new values to 9.1e-17 (`.claude/coord/prior-units-788/
// golden_check.py`).
const GOLDEN_SGD: &[f64] = &[
    -0.02560679301576077,
    1.0001845362554627,
    -0.12041149921153399,
];
const GOLDEN_SGD_SQUARED: &[f64] = &[0.3233931898671366, 1.452463746265087, -0.009191000747465317];
// Regenerated for task 195 (2026-10-07): `eps` is in units of the residual's
// EW std (U1), the tube 0.05·σ where it was 0.05 of the target. Again for
// task 202 (the same day): `eps` is in units of the target's own EW std, the
// tube 0.05·σ_y. `tests/reference_paths.py::pa_ref`, written from the
// docstring with `σ_y²` the EW variance of `y` from its definition, gives
// these to the bit on this stream, and the same recursion with the box and
// the sum projected gives `GOLDEN_PA_BOX`'s to 8e-17. They were
// 0.3512828551618081, 2.136865004465535, -0.062000906653408974 and
// 0.5262123538733023, 1.6796740252199436, 0.1566262229378625.
// Moved again for PLAN 788 (2026-12-19): the step reads a row's weight
// over the rows' decayed mean weight `u = Σλ^a w/Σλ^a` (this stream's
// weights are 0.5, 1 and 1.5), where it read the weight itself.
// `tests/reference.py`'s `ftrl_ref`, `tests/reference_paths.py`'s `pa_ref`
// and `sgd_ref`, each with `u`, give the new values to 9.1e-17 (`.claude/coord/prior-units-788/
// golden_check.py`).
const GOLDEN_PA: &[f64] = &[0.32022234597920873, 2.152364052093567, -0.06228312600601707];
const GOLDEN_SGD_SIMPLEX: &[f64] = &[
    0.5200710854121312,
    1.1118564331145147,
    -0.018214840921628533,
];
const GOLDEN_PA_BOX: &[f64] = &[0.5253240453429076, 1.679639593744923, 0.15671143827066913];
// Re-frozen 2026-09-13: a null target is transparent to `holt` now -- the
// next observed row forecasts over the clock since the last one -- where the
// level stood still across it (review 2026-09-12, C22). Row 20 comes before
// the stream's null at row 31 and did not move.
// Regenerated for the code review's S29/S30 (2026-09-15): level and trend
// are weighted means, whose gains start at 1 where the textbook's were fixed.
// Regenerated for task 278 (D-H, 2026-10-26): a row takes the larger of the
// weighted line fit's gains and the textbook's, so the warm-up is the line
// fit, where the weighted means pinned the trend to the first observation.
const GOLDEN_SARIMA: &[f64] = &[
    0.12945123562839456,
    2.201818698115,
    -0.0006974711280243184,
    0.14302028747465642,
    2.154944359573551,
    0.006811043478409273,
    1.5203396784632055,
    -0.7377726715462971,
    0.9422522656121541,
    0.00945266645893074,
];

const GOLDEN_AR: &[f64] = &[
    0.20651737786601188,
    2.183823230103924,
    -0.061890170712155385,
    0.2507806385801581,
    0.0023940696647469463,
    0.006207809809043063,
    1.5217126158114949,
    -0.7726238396515506,
];
const GOLDEN_SPECTRAL: &[f64] = &[
    0.6649015871575261,
    0.09516153180377941,
    0.9749530137841262,
    0.0,
    0.9737255863944811,
    2.9174867193629694,
];

// Moved by PLAN 801's owed turn (1 to 3 ulps): the stream's null rows,
// without a decay, no longer turn the sums one step at a time; one turn by
// the clock owed at the next learned row rounds fewer times.
const GOLDEN_SPECTRAL_UNDECAYED: &[f64] = &[
    0.6776738003578449,
    0.21105135494550742,
    1.1460205332362978,
    0.0,
    1.2172479193873467,
    3.7411947465245143,
];
const GOLDEN_HOLT: &[f64] = &[1.466004998081769, 0.14767337816736847, 0.11081235559374888];
const GOLDEN_SEQTEST: &[f64] = &[-0.6443570163905132, -1.086393303225433, -0.9577414997686987];
const GOLDEN_SEQTEST_NEG: &[f64] = &[
    -0.9917118216489557,
    -0.9917118216489557,
    -0.9917118216489557,
];
const GOLDEN_EW_COV: &[f64] = &[
    -0.3469363807058677,
    -0.1331528573613194,
    -0.013968574548668105,
];
const GOLDEN_MARGINAL: &[f64] = &[
    -0.658828097450141,
    -1.2763707481988686,
    16.974118022314695,
    -0.575404661163831,
    -1.0280783998000982,
    21.444816431035854,
    -0.4441310076916231,
    -0.7754079187908046,
    26.59144641744387,
];
const GOLDEN_KMEANS: &[f64] = &[0.5834101526098997, 0.8292779994915372, 0.923506490724854];
const GOLDEN_KMEANS_CLUSTER: &[f64] = &[2.0, 0.0, 2.0];
const GOLDEN_KMEANS_FIRST: &[f64] = &[1.8013837727258295, 2.935845007414875, 1.351429916256865];
const GOLDEN_MICRO: &[f64] = &[0.3004267420269594, 0.8769688913202295, 1.4153400286799591];
const GOLDEN_MICRO_CLUSTER: &[f64] = &[1.0, 6.0, 6.0];
const GOLDEN_MICRO_ID: &[f64] = &[0.0, 3.0, 0.0];
const GOLDEN_EW_CLASS: &[f64] = &[
    0.7295356282667927,
    0.0013553754692404404,
    0.8013099180015066,
];
const GOLDEN_EW_CLASS_CLASS: &[f64] = &[0.0, 1.0, 0.0];
const GOLDEN_EW_CLASS_SHARED: &[f64] =
    &[0.23050853479172737, 0.9991647131534499, 0.2727500701205397];
const GOLDEN_EW_CLASS_DIAGONAL: &[f64] =
    &[0.7797127977354575, 0.017227405538685906, 0.7720755525024604];
const GOLDEN_BOCPD_GAUSSIAN: &[f64] = &[
    0.056219033365587236,
    0.05468567337937875,
    0.050622861481265845,
];
const GOLDEN_BOCPD_ROBUST: &[f64] = &[0.05647515197223256, 0.05942243315748, 0.05285901703185968];
const GOLDEN_CORRCHANGE_SEQUENTIAL: &[f64] = &[
    0.3663439187532306,
    0.6601961848545856,
    0.7527240217915303,
    0.5964408520602379,
    0.668359219377599,
    0.7693904870187113,
    0.23340666969463195,
    0.05660314280354549,
    0.15253830048919717,
    0.23499428203823033,
    0.39691726319211196,
    0.41229137065047156,
    0.40580687756817413,
    0.6214204895283739,
    0.6752478945005721,
    0.9027760137815511,
    0.593611316757761,
];
const GOLDEN_EW_CLASS_WINDOWED: &[f64] =
    &[0.7295356282667927, 0.03356545231820762, 0.7230341437010829];
const GOLDEN_EW_COV_LAGS: &[f64] = &[
    0.42675674146655357,
    -0.2941126260468523,
    -0.23312910489114877,
];
const GOLDEN_EW_COV_PCA: &[f64] = &[
    -0.31399435832348843,
    1.2149616979919209,
    -0.17449357703751237,
];
const GOLDEN_EW_COV_WINDOWED: &[f64] = &[
    -0.3469363807058677,
    0.24477784632936023,
    0.08994146165989296,
];
const GOLDEN_EW_RIDGE_BLOCKED: &[f64] =
    &[0.23958810892448573, 2.20363868480897, -0.07344251215567098];
const GOLDEN_EW_RIDGE_BY_WEIGHT: &[f64] =
    &[0.23728591098765225, 2.20363868480897, -0.06946714940555972];
const GOLDEN_EW_RIDGE_ON_THE_CLOCK: &[f64] =
    &[0.2424004251925553, 2.2241093236471907, -0.06755913936964053];
const GOLDEN_EW_RIDGE_PAIRWISE: &[f64] =
    &[0.23958810892448573, 2.1830039922943563, -0.0678454894530192];
const GOLDEN_EW_RIDGE_SESSION_SHRINK: &[f64] = &[
    0.23958810892448573,
    2.2036034970611253,
    -0.06773477106376563,
];
const GOLDEN_EW_RIDGE_SET_BOTH: &[f64] =
    &[0.23958810892448573, 2.20363868480897, -0.06755913936964053];
const GOLDEN_EW_RIDGE_SET_ONE: &[f64] =
    &[0.6226036377649254, 1.6401144565737151, -0.12394041898406416];
// Re-pinned 2026-11-20 as `GOLDEN_HMM` was (schema 70). Before:
// -1.0643298399245595, -1.8091334719187875, -1.0356264682715979.
// Again 2026-12-01, as `GOLDEN_HMM` was (review 584). Before:
// -1.1218784704483222, -1.9440536711070382, -1.0190379841570159.
const GOLDEN_HMM_TVTP: &[f64] = &[
    -1.1238077478570656,
    -1.9189329441830392,
    -1.0165612102662813,
];
// Regenerated 2026-12-13 (review 2026-12-11, TS-01 / RUN-10; see
// `GOLDEN_KALMAN_PLAIN`'s note).
const GOLDEN_KALMAN_OBS_VAR: &[f64] =
    &[0.24424784984797443, 2.20313376280836, -0.058726695526266845];
const GOLDEN_KALMAN_Q: &[f64] = &[0.2624940862221372, 2.1625679652381864, -0.08045838850382711];
const GOLDEN_KMEANS_FARTHEST: &[f64] =
    &[0.5834101526098997, 0.8292779994915372, 1.0040104663998375];
const GOLDEN_KMEANS_FLOOR: &[f64] = &[0.5834101526098997, 1.1754072514037952, 0.7869506375655098];
const GOLDEN_KMEANS_KMEANSPP: &[f64] =
    &[0.5834101526098997, 0.8292779994915372, 1.0040104663998377];
const GOLDEN_KMEANS_RAW: &[f64] = &[0.3137395740537139, 0.48742765492297646, 0.5466642991217668];
const GOLDEN_LASSO_SELECT: &[f64] = &[0.0, 0.0, 0.0, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0, 0.0];
const GOLDEN_LASSO_WINDOWED: &[f64] = &[
    0.25359037757905656,
    2.1150180335819817,
    -0.07423130166085753,
];
const GOLDEN_MARGINAL_BINS: &[f64] = &[
    0.2835419144684436,
    -0.14863035120403767,
    0.8850728014130631,
    0.27125897159512596,
    -0.5516946583900888,
    0.37497034342253555,
    0.2335678702944847,
    -0.5516946583900888,
    0.21387162829564357,
];
const GOLDEN_MARGINAL_LAGS: &[f64] = &[
    16.268396176259806,
    -3.308052338372048,
    -0.043937176942903604,
    19.5919219948599,
    -2.9508446537440984,
    0.10989778139661917,
    26.18686633083888,
    -2.437874678623021,
    -0.012455077577307155,
];
const GOLDEN_MARGINAL_WINDOWED: &[f64] = &[
    -0.658828097450141,
    -1.2763707481988686,
    16.974118022314695,
    -0.4279581919553364,
    -0.6817858147667967,
    5.45319450047077,
    -0.3564749745323196,
    -0.6156300333085452,
    16.500104235927783,
];
const GOLDEN_MICRO_CLOCK: &[f64] = &[0.3004267420269594, 0.8769688913202294, 1.4507685900691734];
const GOLDEN_MICRO_FLOOR: &[f64] = &[0.3004267420269594, 1.161118351411367, 0.8126582237424175];
const GOLDEN_RCOV_PREAVG_PSD: &[f64] =
    &[11.307541539663788, -0.7389071190718174, 18.691806669414845];
const GOLDEN_GARCH: &[f64] = &[
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
];
const GOLDEN_GARCH_TARGETED: &[f64] = &[
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
];
const GOLDEN_GARCH_GJR_T: &[f64] = &[
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
];
const GOLDEN_GARCH_SKEWT: &[f64] = &[
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
];
const GOLDEN_GARCH_EGARCH: &[f64] = &[
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
];
const GOLDEN_GARCH_FIGARCH: &[f64] = &[
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
];
const GOLDEN_GARCH_REALISTIC: &[f64] = &[
    2.2399589474984163,
    -0.727664650290237,
    2.2219621790100286,
    11.154139420457081,
    2.2399589474984163,
    2.2399589474984163,
    1.6963910313546728,
    0.03311181645164273,
    1.7450322055127563,
    8.60531059604579,
    1.6963910313546728,
    1.6963910313546728,
    1.6821436824777916,
    1.3101133530662716,
    1.7283180776263207,
    8.527892739666806,
    1.6821436824777916,
    1.6821436824777916,
    0.06204666892870737,
    0.06647116055943113,
    0.9038518417965252,
];
const GOLDEN_GARCH_TARGETED_REALISTIC: &[f64] = &[
    0.9949557097392965,
    0.6697869730267316,
    0.9869391845608312,
    4.954533901106475,
    0.9949557097392965,
    0.9949557097392965,
    0.5845801290178484,
    1.4824140245744857,
    0.6076356166942833,
    2.981118394500516,
    0.5845801290178484,
    0.5845801290178484,
    1.5989122167611232,
    0.1674656286367991,
    1.546284265907806,
    7.861694389456653,
    1.5989122167611232,
    1.5989122167611232,
    0.017697936123760687,
    0.07901947063002264,
    0.9014151625116107,
];
const GOLDEN_GARCH_GJR_REALISTIC: &[f64] = &[
    0.6957581299499292,
    -0.7765016170142898,
    0.7440189323922475,
    3.6015736076780795,
    0.6957581299499292,
    0.6957581299499292,
    1.6647155976298975,
    -0.34741537159647373,
    1.5891310258171312,
    8.13135232341462,
    1.6647155976298975,
    1.6647155976298975,
    1.329196214346552,
    0.5278220056374964,
    1.2914196310249186,
    6.549780223959964,
    1.329196214346552,
    1.329196214346552,
    0.03867863132859658,
    0.07031250265564645,
    0.09628848609412849,
    0.8448664387362972,
];
const GOLDEN_GARCH_EGARCH_REALISTIC: &[f64] = &[
    0.533504831575675,
    -0.09451405602767131,
    0.5793074546162522,
    2.78336885676449,
    0.533504831575675,
    0.533504831575675,
    1.3526435148288884,
    -1.429720522621776,
    1.3139557657490422,
    6.66648066506256,
    1.3526435148288884,
    1.3526435148288884,
    2.6581900669492153,
    0.44762947637609196,
    2.3925263107377246,
    12.610906903711404,
    2.6581900669492153,
    2.6581900669492153,
    -0.00526373192516157,
    0.14292607726452702,
    -0.09394030945738706,
    0.9685660216164436,
];
const GOLDEN_GARCH_FIGARCH_REALISTIC: &[f64] = &[
    0.39857348364694856,
    -1.026908584366157,
    0.3999136067672373,
    2.01803673349308,
    0.39857348364694856,
    0.39857348364694856,
    0.428903421965956,
    -0.5086366140567313,
    0.44168157307532596,
    2.1772076422068976,
    0.428903421965956,
    0.428903421965956,
    0.24858950048201273,
    0.06590265675494203,
    0.29325100332608156,
    1.36228522242274,
    0.24858950048201273,
    0.24858950048201273,
    0.0323399409875803,
    0.2393473448668678,
    0.3265372342419699,
    0.4587686140715305,
];
const GOLDEN_GARCH_T_REALISTIC: &[f64] = &[
    2.2885496942968775,
    0.1603749979725027,
    2.297274104176434,
    11.464866689975453,
    2.2885496942968775,
    2.2885496942968775,
    1.0120613568512764,
    0.19068359152910785,
    1.156773710662873,
    5.427604918985226,
    1.0120613568512764,
    1.0120613568512764,
    2.6129661337355947,
    0.4844816887283076,
    2.56087583115259,
    12.932513414717125,
    2.6129661337355947,
    2.6129661337355947,
    0.06900346251738707,
    0.088405421257835,
    0.8798915769497312,
    7.3123446077751915,
];
const GOLDEN_GARCH_T_LOW_PERSISTENCE: &[f64] = &[
    0.7759270295334134,
    -0.4709311869580696,
    0.8559123344287154,
    4.089434673550422,
    0.7759270295334134,
    0.7759270295334134,
    0.6851240521286311,
    -0.5758610993529932,
    0.782619621277854,
    3.681110872448417,
    0.6851240521286311,
    0.6851240521286311,
    1.0028983182918356,
    -0.23741988745156573,
    0.9828288037937298,
    4.961950124338716,
    1.0028983182918356,
    1.0028983182918356,
    0.08466421653019822,
    0.10798964854289916,
    0.8016825284821371,
    6.774316512544334,
];
const GOLDEN_GARCH_SKEWT_REALISTIC: &[f64] = &[
    2.8167569753019492,
    -0.6190502808173738,
    2.6825102611870455,
    13.742825525638576,
    2.8167569753019492,
    2.8167569753019492,
    1.2468102828207452,
    -0.3600732663796168,
    1.2983459614253783,
    6.364812235775348,
    1.2468102828207452,
    1.2468102828207452,
    1.3185241083003951,
    -1.79375181690488,
    1.3637097264676832,
    6.706994262873854,
    1.3185241083003951,
    1.3185241083003951,
    0.04402310635217727,
    0.06254476813741976,
    0.9129694209409008,
    6.926672507282499,
    -0.20847350554841632,
];
const GOLDEN_GARCH_GJR_T_REALISTIC: &[f64] = &[
    1.2758366452078276,
    -0.9848155860088434,
    1.2192427614221337,
    6.2355746555305185,
    1.2758366452078276,
    1.2758366452078276,
    0.7389351386485398,
    0.9455510641880728,
    0.7401976431214408,
    3.697884285971264,
    0.7389351386485398,
    0.7389351386485398,
    0.3534741623503383,
    -3.315999459195701,
    0.4015018694337203,
    1.8894553358710924,
    0.3534741623503383,
    0.3534741623503383,
    0.024661551390733224,
    0.035612763820360764,
    0.12241777500356756,
    0.8699205611467933,
    7.114105652321648,
];

const GOLDEN_DCC: &[f64] = &[
    0.4235966473744679,
    0.6031760321276809,
    0.3027091519596326,
    -3.794013674519368,
    0.26708833514569535,
    0.486841844378243,
    0.38410018784932287,
    -2.8396861315938375,
    0.55330438795163,
    0.6788582582778027,
    0.627134753655765,
    -4.418521207829423,
    0.05184281030720079,
    0.9209945595510746,
];
const GOLDEN_DCC_ADCC: &[f64] = &[
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    0.2543260483587673,
    0.4390980820657455,
    0.33479085643152656,
    -2.8920859409247544,
    0.5911817745075623,
    0.6951431297687111,
    0.6549624725937887,
    -4.450927252264124,
    0.033552148846709554,
    0.929572490236306,
    0.038659301218023676,
];
const GOLDEN_DCC_GIVEN: &[f64] = &[
    0.45993520774557745,
    0.6023139356915606,
    0.2741706822578032,
    -3.8370129133266566,
    0.27395386337185373,
    0.46173822016843463,
    0.3474341578277121,
    -2.8728544091338266,
    0.5769915893060064,
    0.6921182452910445,
    0.6510327833777574,
    -4.424814565121372,
    0.04,
    0.92,
    0.03,
];
const GOLDEN_DCC_MARGINS: &[f64] = &[
    1.632449472378928,
    1.5867663410239468,
    3.204568498211836,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    1.1868143509543494,
    1.607516917924964,
    0.9457751262872705,
    0.28809671179576496,
    0.5129425397384361,
    0.3251695943904109,
    -2.8456287039638135,
    2.2035151422767525,
    1.936256271082423,
    5.009392834437608,
    0.5689125452561811,
    0.6978399006569402,
    0.6306375454597388,
    -4.420934329122026,
    0.06384549627360549,
    0.9024482053497436,
];
const GOLDEN_DCC_DECAYED: &[f64] = &[
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    0.26151520828580854,
    0.45440386659020005,
    0.3261652823976016,
    -2.8893789715075338,
    0.5937145014222287,
    0.6965136751749094,
    0.655855362172089,
    -4.454913129392892,
    0.03913123241440981,
    0.9223353489496887,
    0.03443060796083971,
];
const GOLDEN_CORRCHANGE_MONITOR_REALISTIC: &[f64] = &[
    0.5175388423443728,
    1.2438161528349676,
    0.0,
    0.927267384651194,
    1.2438161528349676,
    0.0,
    1.06354656443545,
    1.2438161528349676,
    0.0,
    1.5776864934719674,
    1.2438161528349676,
    1.0,
    52.0,
    0.6103982837661497,
    1.2438161528349676,
    0.0,
    0.6761447573653405,
    1.2438161528349676,
    0.0,
];
const GOLDEN_CORRCHANGE_SEQUENTIAL_REALISTIC: &[f64] = &[
    0.32621974419152133,
    2.0995546966895327,
    0.0,
    0.4130293600833677,
    2.0995546966895327,
    0.0,
    0.39184522125533516,
    2.0995546966895327,
    0.0,
    0.35097555725460744,
    2.0995546966895327,
    0.0,
    0.41559373803218586,
    2.0995546966895327,
    0.0,
    0.8549627650883717,
    2.0995546966895327,
    0.0,
    0.651841949398234,
    2.0995546966895327,
    0.0,
    0.4742773850031185,
    2.0995546966895327,
    0.0,
    0.4850628274147879,
    2.0995546966895327,
    0.0,
    0.3257847857550618,
    2.0995546966895327,
    0.0,
    0.402656369363355,
    2.0995546966895327,
    0.0,
    0.4849381045216029,
    2.0995546966895327,
    0.0,
    0.6986919227869669,
    2.0995546966895327,
    0.0,
    0.6419354076937337,
    2.0995546966895327,
    0.0,
    0.6052837635053031,
    2.0995546966895327,
    0.0,
    0.3704940552916408,
    2.0995546966895327,
    0.0,
    0.4425678922463904,
    2.0995546966895327,
    0.0,
    0.4110992732662724,
    2.0995546966895327,
    0.0,
    0.4147222765047203,
    2.0995546966895327,
    0.0,
    0.42248177237416545,
    2.0995546966895327,
    0.0,
    0.39550803704007587,
    2.0995546966895327,
    0.0,
    0.4169529283932073,
    2.0995546966895327,
    0.0,
    0.4187477768550075,
    2.0995546966895327,
    0.0,
    0.4776001762190416,
    2.0995546966895327,
    0.0,
    0.5046977380381178,
    2.0995546966895327,
    0.0,
    0.5083541722332162,
    2.0995546966895327,
    0.0,
    0.6403031844034122,
    2.0995546966895327,
    0.0,
    0.6776190991244331,
    2.0995546966895327,
    0.0,
    0.7012306190223253,
    2.0995546966895327,
    0.0,
    0.7034106768868942,
    2.0995546966895327,
    0.0,
    0.7492791191532154,
    2.0995546966895327,
    0.0,
    0.8149559775823537,
    2.0995546966895327,
    0.0,
    0.8296587562834328,
    2.0995546966895327,
    0.0,
    0.844065980234582,
    2.0995546966895327,
    0.0,
    0.5297549276672276,
    2.0995546966895327,
    0.0,
    0.82243257109536,
    2.0995546966895327,
    0.0,
    0.8579413155137392,
    2.0995546966895327,
    0.0,
    0.9180028868646972,
    2.0995546966895327,
    0.0,
    0.9215781271184882,
    2.0995546966895327,
    0.0,
    0.926565975937557,
    2.0995546966895327,
    0.0,
    0.9272681668440984,
    2.0995546966895327,
    0.0,
    0.9532047594821287,
    2.0995546966895327,
    0.0,
    0.6289533845275237,
    2.0995546966895327,
    0.0,
    0.6732039657145893,
    2.0995546966895327,
    0.0,
    0.6837172376448913,
    2.0995546966895327,
    0.0,
    0.7094960559424387,
    2.0995546966895327,
    0.0,
    0.6547941374900179,
    2.0995546966895327,
    0.0,
    0.5901273304123676,
    2.0995546966895327,
    0.0,
    0.5994517209259563,
    2.0995546966895327,
    0.0,
    0.5655710980497922,
    2.0995546966895327,
    0.0,
    0.553621631092459,
    2.0995546966895327,
    0.0,
    0.45961375207298766,
    2.0995546966895327,
    0.0,
    0.507407484651297,
    2.0995546966895327,
    0.0,
    0.5253193206990674,
    2.0995546966895327,
    0.0,
    0.6378897221983497,
    2.0995546966895327,
    0.0,
    0.6200800869554493,
    2.0995546966895327,
    0.0,
    0.6331924642131722,
    2.0995546966895327,
    0.0,
    0.582181349439066,
    2.0995546966895327,
    0.0,
    0.5940335544419245,
    2.0995546966895327,
    0.0,
    0.5539996260823407,
    2.0995546966895327,
    0.0,
    0.5847459855581133,
    2.0995546966895327,
    0.0,
    0.484372328557172,
    2.0995546966895327,
    0.0,
    0.4767125530291965,
    2.0995546966895327,
    0.0,
    0.41394397884200845,
    2.0995546966895327,
    0.0,
    0.39406133143841904,
    2.0995546966895327,
    0.0,
    0.4202569817376616,
    2.0995546966895327,
    0.0,
    0.42847916614217985,
    2.0995546966895327,
    0.0,
    0.4024647013154929,
    2.0995546966895327,
    0.0,
    0.4081632471300886,
    2.0995546966895327,
    0.0,
    0.4228731639109794,
    2.0995546966895327,
    0.0,
    0.37452456714339605,
    2.0995546966895327,
    0.0,
    0.605412062188537,
    2.0995546966895327,
    0.0,
    0.6472854940927512,
    2.0995546966895327,
    0.0,
    0.7182986343814977,
    2.0995546966895327,
    0.0,
    0.7515130677369901,
    2.0995546966895327,
    0.0,
    0.8114068524791189,
    2.0995546966895327,
    0.0,
    0.7353328840201604,
    2.0995546966895327,
    0.0,
    0.7119856749671993,
    2.0995546966895327,
    0.0,
    0.6986645586887882,
    2.0995546966895327,
    0.0,
    0.7611052857490573,
    2.0995546966895327,
    0.0,
    0.7409380309174953,
    2.0995546966895327,
    0.0,
    0.6867457930466689,
    2.0995546966895327,
    0.0,
    0.7532748632407303,
    2.0995546966895327,
    0.0,
    0.7815104441241223,
    2.0995546966895327,
    0.0,
    0.8627823363514581,
    2.0995546966895327,
    0.0,
    0.8864261564991364,
    2.0995546966895327,
    0.0,
    0.8186431729923703,
    2.0995546966895327,
    0.0,
    0.8453961295275398,
    2.0995546966895327,
    0.0,
    0.8417322892721137,
    2.0995546966895327,
    0.0,
    0.8155592221712114,
    2.0995546966895327,
    0.0,
    0.841248053794598,
    2.0995546966895327,
    0.0,
    1.0449467942201613,
    2.0995546966895327,
    0.0,
    1.132312569510295,
    2.0995546966895327,
    0.0,
    1.14434968794812,
    2.0995546966895327,
    0.0,
    1.1273189485012374,
    2.0995546966895327,
    0.0,
    1.190461961533634,
    2.0995546966895327,
    0.0,
    1.1696780634290664,
    2.0995546966895327,
    0.0,
    1.1263969982771396,
    2.0995546966895327,
    0.0,
    1.0899331547431945,
    2.0995546966895327,
    0.0,
    0.926922266726026,
    2.0995546966895327,
    0.0,
    1.0398697998859943,
    2.0995546966895327,
    0.0,
    1.0536252809504612,
    2.0995546966895327,
    0.0,
    1.0062544935477373,
    2.0995546966895327,
    0.0,
    0.9062452979969999,
    2.0995546966895327,
    0.0,
    0.8910278135532818,
    2.0995546966895327,
    0.0,
    0.8897993411174002,
    2.0995546966895327,
    0.0,
    0.9950216590616233,
    2.0995546966895327,
    0.0,
    0.9830494760302099,
    2.0995546966895327,
    0.0,
    0.9728689150231603,
    2.0995546966895327,
    0.0,
    0.9625424715195275,
    2.0995546966895327,
    0.0,
    1.0069268999058185,
    2.0995546966895327,
    0.0,
    1.0102548033823782,
    2.0995546966895327,
    0.0,
    0.9994545018570072,
    2.0995546966895327,
    0.0,
    0.9975357601443465,
    2.0995546966895327,
    0.0,
    0.933136261104418,
    2.0995546966895327,
    0.0,
    0.9337100465113408,
    2.0995546966895327,
    0.0,
    0.9342702046371559,
    2.0995546966895327,
    0.0,
    0.9519963003581053,
    2.0995546966895327,
    0.0,
    0.9396252758842143,
    2.0995546966895327,
    0.0,
    0.8530994484342588,
    2.0995546966895327,
    0.0,
    0.8259746708647888,
    2.0995546966895327,
    0.0,
    0.8252615967584229,
    2.0995546966895327,
    0.0,
    0.8250872225651887,
    2.0995546966895327,
    0.0,
    0.8261927468362491,
    2.0995546966895327,
    0.0,
    0.8295938281976178,
    2.0995546966895327,
    0.0,
    0.7792427485643375,
    2.0995546966895327,
    0.0,
    0.8259288297851262,
    2.0995546966895327,
    0.0,
    0.8172190889787837,
    2.0995546966895327,
    0.0,
    0.7649118260903257,
    2.0995546966895327,
    0.0,
    0.7251313086744858,
    2.0995546966895327,
    0.0,
    0.7500151457888804,
    2.0995546966895327,
    0.0,
    0.7740781091200843,
    2.0995546966895327,
    0.0,
    0.684346296487351,
    2.0995546966895327,
    0.0,
    0.8401945169160997,
    2.0995546966895327,
    0.0,
    0.8403526095531997,
    2.0995546966895327,
    0.0,
    0.8407536001871416,
    2.0995546966895327,
    0.0,
    0.8278666550755817,
    2.0995546966895327,
    0.0,
    0.7910120269098612,
    2.0995546966895327,
    0.0,
    0.8127453264480398,
    2.0995546966895327,
    0.0,
    0.8360782878106596,
    2.0995546966895327,
    0.0,
    0.8445306831775953,
    2.0995546966895327,
    0.0,
    0.6800493028693928,
    2.0995546966895327,
    0.0,
    0.6617699844846177,
    2.0995546966895327,
    0.0,
    0.659338753085369,
    2.0995546966895327,
    0.0,
    0.6756521798229733,
    2.0995546966895327,
    0.0,
    0.6729985169180435,
    2.0995546966895327,
    0.0,
    0.6620145935188876,
    2.0995546966895327,
    0.0,
    0.2845516023753205,
    2.0995546966895327,
    0.0,
    0.4842706727724519,
    2.0995546966895327,
    0.0,
    0.5924177683025527,
    2.0995546966895327,
    0.0,
    0.7306324311494597,
    2.0995546966895327,
    0.0,
    0.48238374631579106,
    2.0995546966895327,
    0.0,
    0.5516120520166446,
    2.0995546966895327,
    0.0,
    0.678004654453673,
    2.0995546966895327,
    0.0,
    0.3613198956174772,
    2.0995546966895327,
    0.0,
    0.6262637957271764,
    2.0995546966895327,
    0.0,
    0.5648446145009903,
    2.0995546966895327,
    0.0,
    0.9960433485527587,
    2.0995546966895327,
    0.0,
    0.9499000020576186,
    2.0995546966895327,
    0.0,
    1.4406159095459956,
    2.0995546966895327,
    0.0,
    1.578176965939427,
    2.0995546966895327,
    0.0,
    1.6915385764693014,
    2.0995546966895327,
    0.0,
    1.909644704026898,
    2.0995546966895327,
    0.0,
    2.2364354835659737,
    2.0995546966895327,
    1.0,
    9.0,
    0.2306201668372085,
    2.0995546966895327,
    0.0,
    0.479315519191201,
    2.0995546966895327,
    0.0,
    0.5592729462413392,
    2.0995546966895327,
    0.0,
    0.6847653995294919,
    2.0995546966895327,
    0.0,
    0.5670667791523553,
    2.0995546966895327,
    0.0,
    0.6516233770232402,
    2.0995546966895327,
    0.0,
    0.4349465908953347,
    2.0995546966895327,
    0.0,
    0.44570695663023363,
    2.0995546966895327,
    0.0,
    0.5388578025349144,
    2.0995546966895327,
    0.0,
    0.4545064255337722,
    2.0995546966895327,
    0.0,
    0.49565291116956584,
    2.0995546966895327,
    0.0,
    0.41869025340414373,
    2.0995546966895327,
    0.0,
    0.5085371518294068,
    2.0995546966895327,
    0.0,
    0.04129125380471414,
    2.0995546966895327,
    0.0,
    0.007101568725770476,
    2.0995546966895327,
    0.0,
    0.01270074961584391,
    2.0995546966895327,
    0.0,
    0.24153855717711775,
    2.0995546966895327,
    0.0,
    0.16172207922631968,
    2.0995546966895327,
    0.0,
    0.021881853198744448,
    2.0995546966895327,
    0.0,
    0.03591485119868986,
    2.0995546966895327,
    0.0,
    0.019517842613160908,
    2.0995546966895327,
    0.0,
    0.05085938244664308,
    2.0995546966895327,
    0.0,
    0.06555938914066708,
    2.0995546966895327,
    0.0,
    0.05852661799137923,
    2.0995546966895327,
    0.0,
    0.05956719907367082,
    2.0995546966895327,
    0.0,
    0.07572732502059569,
    2.0995546966895327,
    0.0,
    0.05567864533076635,
    2.0995546966895327,
    0.0,
    0.04154594143805473,
    2.0995546966895327,
    0.0,
    0.0893505306116885,
    2.0995546966895327,
    0.0,
    0.17264914218385885,
    2.0995546966895327,
    0.0,
    0.1734793413606951,
    2.0995546966895327,
    0.0,
    0.028787553475356605,
    2.0995546966895327,
    0.0,
    0.011005795750063125,
    2.0995546966895327,
    0.0,
    0.17724780527871692,
    2.0995546966895327,
    0.0,
    0.22048002441185705,
    2.0995546966895327,
    0.0,
    0.2336240129390911,
    2.0995546966895327,
    0.0,
    0.24803833447270354,
    2.0995546966895327,
    0.0,
    0.4931570133824639,
    2.0995546966895327,
    0.0,
    0.5389255162827118,
    2.0995546966895327,
    0.0,
    0.5438332190739823,
    2.0995546966895327,
    0.0,
    0.2670362426903048,
    2.0995546966895327,
    0.0,
    0.29249353566138603,
    2.0995546966895327,
    0.0,
    0.35165846798321165,
    2.0995546966895327,
    0.0,
    0.32213994055759654,
    2.0995546966895327,
    0.0,
    0.3493051944558982,
    2.0995546966895327,
    0.0,
    0.2839856529713285,
    2.0995546966895327,
    0.0,
    0.25053833668969466,
    2.0995546966895327,
    0.0,
    0.3743374831171341,
    2.0995546966895327,
    0.0,
    0.354985216373958,
    2.0995546966895327,
    0.0,
    0.35552379539200435,
    2.0995546966895327,
    0.0,
    0.36797523887758415,
    2.0995546966895327,
    0.0,
    0.5181881092658791,
    2.0995546966895327,
    0.0,
    0.4177768186953521,
    2.0995546966895327,
    0.0,
    0.5153384099340795,
    2.0995546966895327,
    0.0,
    0.6611506161894053,
    2.0995546966895327,
    0.0,
    0.43109537497160993,
    2.0995546966895327,
    0.0,
    0.4198516534435462,
    2.0995546966895327,
    0.0,
    0.5115180970942433,
    2.0995546966895327,
    0.0,
    0.5352554018365143,
    2.0995546966895327,
    0.0,
    0.5200465886015057,
    2.0995546966895327,
    0.0,
    0.3639045706980282,
    2.0995546966895327,
    0.0,
    0.35415919301212856,
    2.0995546966895327,
    0.0,
    0.2373243471140282,
    2.0995546966895327,
    0.0,
    0.17139335008764547,
    2.0995546966895327,
    0.0,
    0.18948520203288172,
    2.0995546966895327,
    0.0,
    0.17037242474698383,
    2.0995546966895327,
    0.0,
    0.16311408622969198,
    2.0995546966895327,
    0.0,
    0.5404567117102819,
    2.0995546966895327,
    0.0,
    0.5797223902291802,
    2.0995546966895327,
    0.0,
    0.5528199025962449,
    2.0995546966895327,
    0.0,
    0.4053705302149428,
    2.0995546966895327,
    0.0,
    0.35015623381709027,
    2.0995546966895327,
    0.0,
    0.354475642724436,
    2.0995546966895327,
    0.0,
    0.3381027065697298,
    2.0995546966895327,
    0.0,
    0.23531136696019697,
    2.0995546966895327,
    0.0,
    0.24800213292966475,
    2.0995546966895327,
    0.0,
    0.34619391858726584,
    2.0995546966895327,
    0.0,
    0.31411443190998733,
    2.0995546966895327,
    0.0,
    0.31300359142575174,
    2.0995546966895327,
    0.0,
    0.38223750125475275,
    2.0995546966895327,
    0.0,
    0.31583040332037604,
    2.0995546966895327,
    0.0,
    0.11456792992157355,
    2.0995546966895327,
    0.0,
    0.1632518874413722,
    2.0995546966895327,
    0.0,
    0.49376507352045357,
    2.0995546966895327,
    0.0,
    0.3923701079959105,
    2.0995546966895327,
    0.0,
    0.3996814852241828,
    2.0995546966895327,
    0.0,
    0.48678138168437307,
    2.0995546966895327,
    0.0,
    0.48186206252397024,
    2.0995546966895327,
    0.0,
    0.4543458309655653,
    2.0995546966895327,
    0.0,
    0.4023729714988125,
    2.0995546966895327,
    0.0,
    0.4499733196614577,
    2.0995546966895327,
    0.0,
    0.45553733571485533,
    2.0995546966895327,
    0.0,
    0.5230515942889281,
    2.0995546966895327,
    0.0,
    0.5441923141883385,
    2.0995546966895327,
    0.0,
    0.6258294347583281,
    2.0995546966895327,
    0.0,
    0.5101294789385429,
    2.0995546966895327,
    0.0,
    0.5182174275499193,
    2.0995546966895327,
    0.0,
    0.5624489117007845,
    2.0995546966895327,
    0.0,
    0.6662762495770513,
    2.0995546966895327,
    0.0,
    0.5968504719127848,
    2.0995546966895327,
    0.0,
    0.6226002355758501,
    2.0995546966895327,
    0.0,
    0.6033180667079274,
    2.0995546966895327,
    0.0,
    0.6568760789157646,
    2.0995546966895327,
    0.0,
    0.6270332758980033,
    2.0995546966895327,
    0.0,
    0.65348384650299,
    2.0995546966895327,
    0.0,
    0.6317825436901942,
    2.0995546966895327,
    0.0,
    0.3430871561930877,
    2.0995546966895327,
    0.0,
    0.32819107695970823,
    2.0995546966895327,
    0.0,
    0.4010979334816727,
    2.0995546966895327,
    0.0,
    0.3855047139068137,
    2.0995546966895327,
    0.0,
    0.3830530688799646,
    2.0995546966895327,
    0.0,
    0.3773244169761828,
    2.0995546966895327,
    0.0,
    0.38094765790025104,
    2.0995546966895327,
    0.0,
    0.3884029369758096,
    2.0995546966895327,
    0.0,
    0.3537517833009932,
    2.0995546966895327,
    0.0,
    0.3586319624248236,
    2.0995546966895327,
    0.0,
    0.3762900135279139,
    2.0995546966895327,
    0.0,
    0.3731095823565906,
    2.0995546966895327,
    0.0,
    0.4052329299062108,
    2.0995546966895327,
    0.0,
    0.4750072906633323,
    2.0995546966895327,
    0.0,
    0.4726133640682927,
    2.0995546966895327,
    0.0,
    0.42921783648005074,
    2.0995546966895327,
    0.0,
    0.3573230408581774,
    2.0995546966895327,
    0.0,
    0.37416787274775376,
    2.0995546966895327,
    0.0,
    0.4363161701757695,
    2.0995546966895327,
    0.0,
    0.24191102306834628,
    2.0995546966895327,
    0.0,
    0.24033658388598042,
    2.0995546966895327,
    0.0,
];

const GOLDEN_POWER_VARIATION: &[f64] = &[
    20.301763088150093,
    14.524981482223351,
    152.54271228371493,
    9.302374921594874,
    11.002419458319203,
    29.464292253703377,
    20.847172608307673,
    14.276477863287328,
    16.071940011962074,
    10.459155766645733,
    10.642877740344339,
    97.82724355929126,
    7.025526342384912,
    2.778344739613954,
    -0.0030414029344230124,
    4.580167185467167,
    5.553668494365291,
    14.240623039921394,
    15.904128496397625,
    18.06313225979898,
    266.2749803565534,
    12.028522824449905,
    5.811766800865598,
    1.317485386565981,
    9.772659335199275,
    10.58332018400874,
    21.63821001394927,
];

const GOLDEN_POWER_VARIATION_WINDOW: &[f64] = &[
    23.20165621168584,
    13.363161652229811,
    146.95773760814996,
    8.459800999631693,
    8.726110417548869,
    36.34337751793883,
    25.735361329750464,
    14.509426922427343,
    10.285714285714286,
    12.833685109912663,
    13.473997818648956,
    188.8799869536873,
    8.860895137388496,
    2.0477315215519623,
    -2.7628090527922424,
    4.898316695965254,
    6.419299085112919,
    10.285714285714286,
    11.7484856053016,
    13.10735007891979,
    131.79937669810045,
    8.662419548382553,
    5.47306623704143,
    1.7445983458686738,
    7.5394428256191475,
    5.381814193807589,
    10.285714285714286,
];

const GOLDEN_TDIGEST: &[f64] = &[
    -1.4506754991295818,
    -0.6153938389536291,
    1.9669305121855334,
    -1.4626009005582017,
    -0.9992829396489874,
    2.068837873991107,
    -1.4889104278521395,
    -0.63596345124358,
    1.948147518472067,
    -1.5045266365995258,
    -1.0229911855131937,
    2.042116163268637,
    -1.5012510796384302,
    -0.6234457757321644,
    1.9185853898662055,
    -1.5199855742701565,
    -1.0211641212789853,
    1.9749146682880272,
];

const GOLDEN_TDIGEST_DECAYED: &[f64] = &[
    -1.4093789054691663,
    -0.6245711823210651,
    1.665188711258531,
    -1.4289444805567872,
    -1.0090927977448043,
    2.200579308651185,
    26.867539807603332,
    -1.4719670315978943,
    -0.8543477667550776,
    1.6588217551343702,
    -1.7252682390318113,
    -1.1482658686542468,
    1.8476186276109865,
    16.92073916656056,
    -1.4413447469593064,
    -0.6440515417760899,
    1.3848244403459737,
    -1.680389605034751,
    -1.1412795697264022,
    1.8221482233532278,
    20.21231588774201,
];

const GOLDEN_DDSKETCH: &[f64] = &[
    -1.476926144063773,
    -0.624961225664581,
    1.7331981299642243,
    -1.6254534993405247,
    -1.071237747864269,
    2.290251881689183,
    -1.537202693153204,
    -0.624961225664581,
    1.7331981299642243,
    -1.6592146905265275,
    -1.0996546789342858,
    2.27294307536278,
    -1.537202693153204,
    -0.600455344842521,
    1.7331981299642243,
    -1.6525632698860737,
    -1.0992880578758688,
    2.2435191601110698,
    -1.3099107407241846,
    -0.5220083628371914,
    1.6652362387784885,
    -1.4633920513902652,
    -0.9858309127376075,
    2.288711348987963,
    -1.6322612637531722,
    -0.7334027039711133,
    2.2932675214577865,
    -1.6840237592460194,
    -1.18135595786429,
    2.4401953309769513,
    -1.6322612637531722,
    -0.7334027039711133,
    1.4476800818050848,
    -1.6840237592460194,
    -1.274658337302112,
    1.8153649851088371,
    -1.537202693153204,
    -0.600455344842521,
    1.7331981299642243,
    -1.6570551861482388,
    -1.0879553281795669,
    2.2633900674796195,
    -1.537202693153204,
    -0.624961225664581,
    1.7331981299642243,
    -1.6614534427719094,
    -1.1197345743729152,
    2.28284665234257,
    -1.537202693153204,
    -0.7334027039711133,
    1.6652362387784885,
    -1.6626039126757866,
    -1.136873377715784,
    2.2829017763508332,
];

const GOLDEN_DDSKETCH_DECAYED: &[f64] = &[
    -1.3099107407241846,
    -0.7633344539546297,
    1.6652362387784885,
    -1.5388589569648967,
    -1.0710360328115065,
    2.315423616777208,
    26.867539807603332,
    -1.7331981299642243,
    -0.7334027039711133,
    1.7331981299642243,
    -1.7331981299642243,
    -1.2098232667812512,
    2.260432223073342,
    16.92073916656056,
    -1.6322612637531722,
    -0.600455344842521,
    1.4476800818050848,
    -1.7104392927357428,
    -1.1778803166775635,
    1.988277768204018,
    20.212303545600623,
];

/// FNV-1a over a run: every output's bits (NaN folded to one pattern), the
/// weight's, and the state's encoding after each row.
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn bytes(&mut self, b: &[u8]) {
        for &byte in b {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn step<M: OnlineModel>(&mut self, m: &M, out: &Step) {
        for p in out.pred.iter().copied().chain([out.n_eff]) {
            let b = if p.is_nan() {
                f64::NAN.to_bits()
            } else {
                p.to_bits()
            };
            self.bytes(&b.to_le_bytes());
        }
        self.bytes(&rmp_serde::to_vec_named(&m.state()).unwrap());
    }
}

/// Two series of GJR-GARCH returns with Student-t(6) innovations, 3,000
/// rows: heavy tails and volatility clusters, the stream these models are
/// for, with a level that wanders far from 0 (a price) and irregular
/// weights, a zero weight every 31 rows and a missing value every 47.
fn heavy_tailed_rows() -> Vec<(Vec<f64>, f64)> {
    let n = 3000;
    let a = garch_series::gjr([0.05, 0.08, 0.04, 0.88], Innovations::T6, n, 71);
    let b = garch_series::gjr([0.02, 0.1, 0.0, 0.85], Innovations::T6, n, 72);
    let mut level = 4000.0;
    (0..n)
        .map(|i| {
            level += a[i];
            let x1 = if i % 47 == 11 { f64::NAN } else { b[i] };
            let w = match i % 31 {
                5 => 0.0,
                k => 0.5 + f64::from(k as u32 % 4) * 0.25,
            };
            (vec![a[i], x1, level], w)
        })
        .collect()
}

/// Below the largest double the scale `ewm_moments` holds its moments at,
/// and the bound `realized` and `power_variation` hold a term and a sum at,
/// move nothing: on heavy-tailed returns every output and every state, row
/// by row, are the build's before them, to the bit (digests taken on
/// `2366c9ff`). Under a literal decay at unit steps, and in windows, so no
/// platform's `exp` is on the path; `ewm_moments`' terms are those whose
/// reads take no `powf` (a standardized or raw term's does), its states
/// every term's (PLAN 578j, TEST-10's two defects and `power_variation`'s).
#[test]
fn moments_and_variations_below_the_bound_did_not_move() {
    let rows = heavy_tailed_rows();
    let lam = Decay::Lam(0.97);
    let col = |c, p| (MomentLeg::of(c), p);
    let term = |name: &str, powers, kind, bias| MomentTerm {
        name: name.into(),
        powers,
        kind,
        bias,
    };
    let terms = vec![
        term("var", vec![col(0, 2)], MomentKind::Central, false),
        term("m3", vec![col(0, 3)], MomentKind::Central, false),
        term("m4", vec![col(0, 4)], MomentKind::Central, false),
        term("m6", vec![col(0, 6)], MomentKind::Central, true),
        term("k4", vec![col(0, 4)], MomentKind::Cumulant, false),
        term("k5", vec![col(0, 5)], MomentKind::Cumulant, true),
        term("co", vec![col(0, 2), col(1, 1)], MomentKind::Central, true),
        term("lv", vec![col(2, 4)], MomentKind::Central, true),
        term(
            "ac",
            vec![col(0, 1), (MomentLeg::lagged(0, 2.0), 1)],
            MomentKind::Central,
            true,
        ),
    ];
    let mut ewm = EwmMomentsCfg::new(lam, terms);
    ewm.emit_se = true;
    let ewm_forms = [
        ewm.clone(),
        EwmMomentsCfg {
            decay: Decay::Halflife(f64::INFINITY),
            window_rows: Some(50),
            ..ewm.clone()
        },
        EwmMomentsCfg {
            decay: Decay::Halflife(f64::INFINITY),
            clocked: true,
            window_clock: Some(64.5),
            ..ewm
        },
    ];
    let mut got = Vec::new();
    for cfg in ewm_forms {
        let mut m = EwmMoments::new(cfg).unwrap();
        let mut h = Fnv::new();
        for (i, (x, w)) in rows.iter().enumerate() {
            let out = m.step(x, &[], if i == 0 { 0.0 } else { 1.0 }, *w);
            h.step(&m, &out);
        }
        got.push(h.0);
    }
    let realized = RealizedCfg {
        n_targets: 2,
        decay: lam,
        min_weight: 3.0,
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        lm_window_rows: Some(30),
        lm_alpha: 0.01,
        max_state_bytes: None,
    };
    let realized_forms = [
        realized.clone(),
        RealizedCfg {
            decay: Decay::Halflife(f64::INFINITY),
            window_rows: Some(40),
            ..realized.clone()
        },
        RealizedCfg {
            decay: Decay::Halflife(f64::INFINITY),
            window_clock: Some(40.5),
            lm_window_rows: None,
            ..realized
        },
    ];
    for cfg in realized_forms {
        let mut m = Realized::new(cfg).unwrap();
        let mut h = Fnv::new();
        for (i, (x, w)) in rows.iter().enumerate() {
            let y = [Some(x[0]), x[1].is_finite().then_some(x[1])];
            let out = m.step(&[], &y, if i == 0 { 0.0 } else { 1.0 }, *w);
            h.step(&m, &out);
        }
        got.push(h.0);
    }
    let mp = |powers: &[f64], normalize: bool, scale: usize| PvTerm {
        kind: PvTermKind::Multipower {
            powers: powers.to_vec(),
            normalize,
        },
        scale,
    };
    let ker = |kernel, bandwidth, center, scale| PvTerm {
        kind: PvTermKind::Kernel {
            kernel,
            bandwidth,
            flat_top: false,
            center,
        },
        scale,
    };
    let q = 4.0 / 3.0;
    let pv = PowerVariationCfg {
        n_targets: 2,
        terms: vec![
            mp(&[2.0], false, 1),
            mp(&[4.0], false, 1),
            mp(&[q, q, q], true, 1),
            mp(&[2.0, 2.0], false, 2),
            ker(PvKernel::Parzen, 4, true, 1),
            ker(PvKernel::Bartlett, 3, false, 20),
        ],
        decay: lam,
        min_weight: 3.0,
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        max_state_bytes: None,
    };
    let pv_forms = [
        pv.clone(),
        PowerVariationCfg {
            decay: Decay::Halflife(f64::INFINITY),
            window_rows: Some(60),
            ..pv.clone()
        },
        PowerVariationCfg {
            decay: Decay::Halflife(f64::INFINITY),
            window_clock: Some(60.5),
            ..pv
        },
    ];
    for cfg in pv_forms {
        let mut m = PowerVariation::new(cfg).unwrap();
        let mut h = Fnv::new();
        for (i, (x, w)) in rows.iter().enumerate() {
            let y = [Some(x[0]), x[1].is_finite().then_some(x[1])];
            let out = m.step(&[], &y, if i == 0 { 0.0 } else { 1.0 }, *w);
            h.step(&m, &out);
        }
        got.push(h.0);
    }
    // Named-msgpack state digests for ewm_moments (first 3) and realized
    // (next 3) reflect renamed config fields (`emit_se`, `lm_window_rows`,
    // `lm_alpha`); realized's moved again with the products' squared weights
    // its jump flag reads (review 584, M4-1), and power_variation's (last 3)
    // with its centered term read in double-double (M4-9). Each one's clock
    // window (the third of each three) moved again with its read at the
    // row's own stamp, the rows that have left by then out (review 584, CC1).
    // Every one moved with schema 73 (tasks 626 and 633), the version each state
    // carries; no byte of a model's own state moved. And again with schema 74
    // (PLAN 596, the long-run factor), as with 73. The three `realized`
    // digests moved again with `BV * NW / PW` (review 2026-12-11, VOL-03 /
    // FABLE-B F6); `ewm_moments` and `power_variation` stayed to the bit.
    // Every one moved again with schema 75 (PLAN 707, the bank's idle
    // closes; PLAN 753, the Kish floor's sums; PLAN 712, window state 16),
    // the version each state carries, no byte of a model's own. And again
    // with schema 76 (PLAN 763, the noise gate's bound on rls and kalman),
    // as with 75. And again with schema 77 (PLAN 976, a stream's outlier
    // ranges), as with 75: at 76 in this build the old nine return.
    // And again with schema 78 (PLAN 985, sgd's start, and PLAN 987, bocpd's
    // runs kept), as with 75: at 77 in this build the old nine return.
    let want: [u64; 9] = [
        0x775d_d837_b80a_e917,
        0xe61f_d515_46e7_2842,
        0xd044_64ea_26f5_b957,
        0xa928_d876_69c2_4300,
        0x638d_ca07_57dd_03a9,
        0x1d5f_57da_1f32_3aa5,
        0x92ce_ce72_7b00_c91a,
        0xed3e_eca5_43a0_c18d,
        0x5ff7_993e_4310_0a51,
    ];
    assert_eq!(
        got.iter().map(|h| format!("{h:#018x}")).collect::<Vec<_>>(),
        want.iter()
            .map(|h| format!("{h:#018x}"))
            .collect::<Vec<_>>(),
    );
}

#[test]
fn dist_fit_golden() {
    // A normal fit: slot 5 is the PIT of the row's own target, which reads
    // `loc`, `scale` and `erfc`.
    check(
        "dist_fit",
        &signature_of(&mut dist_fit_model(), 5, false),
        GOLDEN_DIST_FIT,
    );
}

#[test]
fn dist_fit_log_score_golden() {
    // Slot 6, the log score of the row's own target (`ln scale`).
    check(
        "dist_fit_log_score",
        &signature_of(&mut dist_fit_model(), 6, false),
        GOLDEN_DIST_FIT_LOG_SCORE,
    );
}

#[test]
fn dist_fit_t_golden() {
    // Student's t: slot 1 is the scale, which reads the start's maximum and
    // each row's Newton step on its log density; it reports from the row the
    // fit is converged, once the rows learned since the start hold half the
    // weight (the tail's slots wait for the tail to be told from the
    // normal's, which 60 rows do not).
    let mut m = DistFit::new(DistFitCfg {
        family: DistFamily::StudentT,
        min_weight: 0.0,
        ..dist_fit_model().cfg().clone()
    })
    .unwrap();
    // The three reads are withheld on 60 rows at a half-life of 20; the
    // fit's own scale after the last row, read whether or not it would be,
    // pins its numbers.
    let mut got = signature_of(&mut m, 1, false);
    got.push(m.params(0).1);
    check("dist_fit_t", &got, GOLDEN_DIST_FIT_T);
}

#[test]
fn dist_fit_skewt_golden() {
    // Hansen's skewed t: slot 1 is the scale, which reads the start's
    // maximum and each row's Newton step on its log density; it reports from the row
    // the fit is converged, once the rows learned since the start hold half
    // the weight, which 60 rows do not reach: the three reads are withheld,
    // and the fit's own scale after the last row, read whether or not it
    // would be withheld, pins its numbers.
    // A half-life of 200: the start's precision asks for about 35 rows of
    // equal weight, more than the normal's half-life of 20 holds.
    let mut m = DistFit::new(DistFitCfg {
        family: DistFamily::SkewT,
        decay: Decay::Halflife(200.0),
        min_weight: 0.0,
        ..dist_fit_model().cfg().clone()
    })
    .unwrap();
    let mut got = signature_of(&mut m, 1, false);
    got.push(m.params(0).1);
    check("dist_fit_skewt", &got, GOLDEN_DIST_FIT_SKEWT);
}

/// A heavy, skewed stream a family fitted by likelihood starts on and
/// reports from: 1,000 rows of `1 + 2 t₄ + 0.6 |t₄|` (a seeded LCG, the
/// t's chi-square as a sum of four squared normals), unit weights, no
/// decay. Reads the fit's shape slot (slot 2) and its 5% quantile (the
/// first slot after the shape) at rows 300, 600 and 999.
fn heavy_signature(family: DistFamily) -> Vec<f64> {
    let mut m = DistFit::new(DistFitCfg {
        family,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        ..dist_fit_model().cfg().clone()
    })
    .unwrap();
    let shape = m.cfg().shape_slots();
    let mut s = 0x2545_f491_4f6c_dd1du64;
    let mut u = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut normal = || libm::sqrt(-2.0 * libm::log(u())) * libm::cos(std::f64::consts::TAU * u());
    let mut out = Vec::new();
    for i in 0..1_000 {
        let z = normal();
        // A square as a product: `powi` is the C library's `pow` on
        // Windows, whose last bits are the platform's.
        let chi: f64 = (0..4)
            .map(|_| {
                let n = normal();
                n * n
            })
            .sum();
        let t = z / libm::sqrt(chi / 4.0);
        let step = m.step(&[], &[Some(1.0 + 2.0 * t + 0.6 * t.abs())], 1.0, 1.0);
        if matches!(i, 300 | 600 | 999) {
            out.push(step.pred[2]);
            out.push(step.pred[2 + shape]);
        }
    }
    out
}

#[test]
fn dist_fit_ged_golden() {
    check(
        "dist_fit_ged",
        &heavy_signature(DistFamily::Ged),
        GOLDEN_DIST_FIT_GED,
    );
}

#[test]
fn dist_fit_johnsonsu_golden() {
    check(
        "dist_fit_johnsonsu",
        &heavy_signature(DistFamily::JohnsonSu),
        GOLDEN_DIST_FIT_JOHNSONSU,
    );
}

#[test]
fn dist_fit_nig_golden() {
    check(
        "dist_fit_nig",
        &heavy_signature(DistFamily::Nig),
        GOLDEN_DIST_FIT_NIG,
    );
}

#[test]
fn dist_fit_t_heavy_golden() {
    check(
        "dist_fit_t_heavy",
        &heavy_signature(DistFamily::StudentT),
        GOLDEN_DIST_FIT_T_HEAVY,
    );
}

#[test]
fn dist_fit_skewt_heavy_golden() {
    check(
        "dist_fit_skewt_heavy",
        &heavy_signature(DistFamily::SkewT),
        GOLDEN_DIST_FIT_SKEWT_HEAVY,
    );
}

fn dist_fit_model() -> DistFit {
    {
        DistFit::new(DistFitCfg {
            n_targets: 1,
            family: DistFamily::Normal,
            decay: Decay::Halflife(20.0),
            min_weight: 3.0,
            quantiles: vec![0.05, 0.95],
            es_levels: vec![0.05],
            floc: None,
            max_state_bytes: None,
            resolution: None,
        })
        .unwrap()
    }
}

const GOLDEN_DIST_FIT: &[f64] = &[0.36222178080062084, 0.9761973474842893, 0.3801994266194362];
const GOLDEN_DIST_FIT_LOG_SCORE: &[f64] =
    &[-1.042467858404618, -2.9111721140088753, -0.9865599151673602];
const GOLDEN_DIST_FIT_T: &[f64] = &[f64::NAN, f64::NAN, f64::NAN, 0.9851148488990953];
const GOLDEN_DIST_FIT_SKEWT: &[f64] = &[f64::NAN, f64::NAN, f64::NAN, 1.0565809227586476];
const GOLDEN_DIST_FIT_GED: &[f64] = &[
    f64::NAN,
    f64::NAN,
    0.8884281100394026,
    -3.6533045835258284,
    0.9046578713983651,
    -3.847567745608655,
];
const GOLDEN_DIST_FIT_JOHNSONSU: &[f64] = &[
    -0.7043844331223381,
    -1.9821977820019991,
    -0.6366222111719235,
    -1.9027755383583633,
    -0.6652192238153156,
    -1.9546758225217553,
];
const GOLDEN_DIST_FIT_NIG: &[f64] = &[
    0.9219872311120795,
    -1.996847107706422,
    0.8291834157062877,
    -1.9290681655999593,
    0.8818231113735137,
    -1.9886909588409276,
];
const GOLDEN_DIST_FIT_T_HEAVY: &[f64] = &[
    3.0772440708473128,
    -3.1928055797441837,
    3.2057429314743833,
    -3.003349560389026,
    3.0810290047226574,
    -3.146618103910579,
];
const GOLDEN_DIST_FIT_SKEWT_HEAVY: &[f64] = &[
    3.344675406695477,
    -2.01717395731634,
    3.3888007380129492,
    -1.9344824367370077,
    3.4239729175567324,
    -1.976462916161758,
];
const GOLDEN_GMM: &[f64] = &[
    f64::NAN,
    -2.483557496137404,
    -0.8356428661512121,
    0.0020349675498298296,
    0.10258104401329234,
    0.34414167410449376,
    -0.032364053365856064,
    -0.032364053365856064,
    0.3297009617536046,
    f64::NAN,
    2.0703429137350344,
    0.29201814894707856,
];

const GOLDEN_HAT_CLASSIFIER: &[f64] = &[
    0.0,
    0.49379104120645206,
    0.26412038533510246,
    0.24208857345844542,
    2.0,
    7.62786469150754e-21,
    0.0006557705219468675,
    0.9993442294780531,
    0.0,
    0.774219114736848,
    0.16547834393593946,
    0.06030254132721249,
    0.0,
    0.7235509235238289,
    0.05980283710057733,
    0.216646239375594,
    0.0,
    0.47058823529411764,
    0.20588235294117643,
    0.3235294117647059,
    2.0,
    7.320969883783055e-22,
    9.57114929550485e-5,
    0.9999042885070449,
    0.0,
    0.4892858392630843,
    0.45835986291011466,
    0.05235429782680097,
    0.0,
    0.7093851234348147,
    0.07658378237502976,
    0.21403109419015537,
];

const GOLDEN_HAT_REGRESSOR: &[f64] = &[
    0.25917178415947617,
    -0.3349661751033593,
    0.09294136848264549,
    1.0811220014299292,
    -0.8344988415083627,
    0.6362176324894845,
    2.2623811041802724,
    0.3680335354078919,
    -0.5797229912787072,
    -0.619669740753882,
    0.05458190497948645,
    0.6574507639118541,
    -0.4334748502047678,
    -0.6356369947067806,
    1.0062429187556177,
    1.0231132749924507,
    0.25917178415947617,
    -0.619669740753882,
    0.05458190497948645,
    0.6574507639118541,
    -0.4334748502047678,
    -0.6356369947067806,
    1.0062429187556177,
    1.0231132749924507,
];

const GOLDEN_SGT_CLASSIFIER: &[f64] = &[
    0.0,
    0.5,
    0.5,
    0.0,
    0.8622486837285968,
    0.13775131627140325,
    0.0,
    0.8622486837285968,
    0.13775131627140325,
    1.0,
    0.05516276907206563,
    0.9448372309279344,
    0.0,
    0.3333333333333333,
    0.3333333333333333,
    0.3333333333333333,
    0.0,
    0.914004592502547,
    0.0501094484933174,
    0.03588595900413587,
    0.0,
    0.934585048993225,
    0.028720955124083757,
    0.036693995882691066,
    1.0,
    0.008843592172519312,
    0.5781073934289044,
    0.4130490143985763,
];

const GOLDEN_SGT_REGRESSOR: &[f64] = &[
    0.7757037546146571,
    -0.3469522863914459,
    -2.3215903988264017,
    -1.2850256170599363,
    0.37800033370898656,
    1.1223967534362465,
    0.49614252968884315,
    2.2109871366919873,
    0.7757037546146571,
    -0.3469522863914459,
    -2.3215903988264017,
    -1.704795408469562,
    0.3897216661261429,
    1.1145922739483705,
    0.4961425296888431,
    2.203182657204111,
];

const GOLDEN_AMRULES: &[f64] = &[
    1.0284917000369351,
    1.559856896804719,
    3.4857359108052615,
    -1.3238582910412977,
    3.020910989807104,
    -1.7329797113456011,
    -2.96089860608056,
    -0.9177139873260652,
    0.27824209675613215,
    0.46041901370432686,
    1.5916004327235884,
    -0.8920187459162511,
    1.1610305048587348,
    -0.8555215592922444,
    -1.542197847245568,
    0.7681504910883746,
];

const GOLDEN_ARF_CLASSIFIER: &[f64] = &[
    1.0,
    0.043720190779014304,
    0.7174502084517269,
    0.2388296007692587,
    1.0,
    0.20633828517834027,
    0.6113921533224503,
    0.18226956149920948,
    2.0,
    0.25731143509644006,
    0.3644051723349178,
    0.37828339256864224,
    2.0,
    0.4319324242238237,
    0.10479650636973771,
    0.46327106940643853,
    1.0,
    0.13656500227092408,
    0.5661498385247166,
    0.2972851592043594,
    1.0,
    0.1542541755531479,
    0.5440076399713634,
    0.3017381844754888,
    1.0,
    0.21675566795688056,
    0.4372325820943339,
    0.34601174994878553,
    2.0,
    0.3244075741143573,
    0.08857145065994328,
    0.5870209752256994,
];

const GOLDEN_ARF_REGRESSOR: &[f64] = &[
    1.109144888011478,
    2.548493143153398,
    2.1806357152575235,
    0.3984947767576207,
    -0.5792669953282298,
    -1.1637552991780602,
    1.6196699134920585,
    1.1402508493899186,
    1.2837827386114977,
    1.117824218993141,
    1.6229808141288602,
    0.24761210808459,
    -0.6189749194848004,
    -0.860458885829955,
    1.3533953902921343,
    0.8860243575341578,
];

const GOLDEN_ONLINE_BAGGING_CLASSIFIER: &[f64] = &[
    2.0,
    0.04045921065031775,
    0.22063314042201537,
    0.7389076489276665,
    27.822436505247715,
    1.0,
    0.37676466649108686,
    0.6058369004529535,
    0.017398433055959703,
    58.56454895353706,
    1.0,
    0.031160138860154726,
    0.8892113850500466,
    0.07962847608979869,
    59.839424615229525,
    0.0,
    0.9103176020000529,
    0.014911190086344481,
    0.07477120791360187,
    60.54491400876392,
    1.0,
    0.01094263128978118,
    0.5265346385032567,
    0.46252273020696233,
    36.5,
    1.0,
    0.2635087112047175,
    0.7179832943107759,
    0.01850799448450656,
    230.5,
    1.0,
    0.2986124597630831,
    0.38577803128524,
    0.3156095089516769,
    387.5,
    0.0,
    0.7797224191647336,
    0.03238583094189455,
    0.18789174989337187,
    552.5,
];

const GOLDEN_ONLINE_BOOSTING_CLASSIFIER: &[f64] = &[
    2.0,
    0.07718297528041523,
    0.20850812510580397,
    0.7143088996137809,
    36.5,
    1.0,
    0.34726813791166133,
    0.6404411709945553,
    0.012290691093782724,
    230.5,
    1.0,
    0.1685437496981349,
    0.6442307323327698,
    0.18722551796909495,
    387.5,
    0.0,
    0.8616004443281742,
    0.014620989692117692,
    0.12377856597970807,
    552.5,
    2.0,
    0.04364588255738895,
    0.46583658971506053,
    0.4905175277275503,
    27.822436505247715,
    1.0,
    0.394586916127656,
    0.5891228615083559,
    0.016290222363987944,
    58.56454895353706,
    1.0,
    0.027298405595911065,
    0.91318174128117,
    0.05951985312291955,
    59.839424615229525,
    0.0,
    0.9520418014747313,
    0.010437599733183025,
    0.037520598792085774,
    60.54491400876392,
];

const GOLDEN_ONLINE_BAGGING_REGRESSOR: &[f64] = &[
    -0.6590198140515563,
    0.1820982583840676,
    27.822436505247715,
    0.9099158416571813,
    -0.0020413872582361985,
    58.56454895353706,
    0.8667805082272451,
    -0.10636327542437243,
    59.839424615229525,
    -0.7993832909683107,
    -0.06970252398434369,
    60.54491400876392,
    0.34983572509771843,
    -0.022055522117276447,
    36.5,
    -0.33226570608113276,
    -0.026594222130513316,
    230.5,
    -0.32394947259931883,
    -0.003940933053944774,
    387.5,
    -0.41847595327355386,
    -0.0031933420952328173,
    552.5,
];

const GOLDEN_KNN_REGRESSOR: &[f64] = &[
    0.34366647828343366,
    19.5,
    -0.6735778885872924,
    40.5,
    -0.007509508886933751,
    40.0,
    0.0764824704069962,
    40.0,
    0.23351411051358723,
    19.5,
    -0.7461757875131093,
    25.5,
    0.31826362991443713,
    25.0,
    -0.10703551236011934,
    25.0,
    0.05070240122181814,
    19.5,
    -0.7350705170781072,
    56.5,
    0.17305831673540645,
    55.5,
    0.20723131530398675,
    55.0,
];
const GOLDEN_KNN_REGRESSOR_RBF: &[f64] = &[
    0.1650850367159271,
    19.5,
    2.226623101299727,
    40.5,
    -0.05414339463760491,
    40.0,
    -0.05414339463760491,
    40.0,
    0.1009117152030137,
    14.342256954981341,
    f64::NAN,
    5.154879081905626,
    0.023524035819386224,
    14.083440724021,
    0.02352403581938628,
    14.083440724021001,
];
const GOLDEN_KNN_CLASSIFIER: &[f64] = &[
    1.0,
    0.3,
    0.39999999999999997,
    0.3,
    2.0,
    0.0,
    0.0,
    1.0,
    0.0,
    0.5,
    0.5,
    0.0,
    0.0,
    0.5,
    0.5,
    0.0,
    1.0,
    0.301378047093541,
    0.5341648216183418,
    0.16445713128811731,
    2.0,
    0.0,
    0.0,
    1.0,
    0.0,
    0.5276046622064685,
    0.4723953377935314,
    0.0,
    0.0,
    0.5276046622064685,
    0.4723953377935314,
    0.0,
];
const GOLDEN_DYNAMIC_FACTOR: &[f64] = &[
    0.4396611013205841,
    -0.9558797390996958,
    0.22043071959523616,
    1.9469365915683543,
    0.7261042774182392,
    -0.5876739272434152,
    -0.46792374586834623,
    -1.3498790832894285,
    0.10786118409170942,
    -1.3811723711267845,
    0.5298188440204821,
    1.557184420538558,
    -0.4265489531736304,
    -1.8253301051988169,
    0.48158904706624245,
    -0.6698058181611903,
    1.1744236745664085,
    -1.8797033689551794,
    0.8536724160732226,
    2.53640819812543,
    0.984559123344942,
    -1.9412891276953141,
    -0.7572076526804358,
    -0.6259284511702206,
    1.41660888203143,
    -1.8938439409876962,
    0.8572068147771339,
    2.773290318926149,
    0.7695142645777029,
    -0.9080567261306067,
    -0.7316717310686084,
    0.25679831833167005,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    f64::NAN,
    0.27278868158163827,
    -1.5763833355783337,
    0.6448277161972262,
    1.7233129952503812,
    -0.25389027366266126,
    -1.9249019294608738,
    1.353542379067428,
    -2.011049489695589,
    0.9359668712760247,
    2.455646025679342,
    1.0736028118989984,
    -1.9093417856494495,
    1.6343691529566655,
    -1.9830908351316594,
    0.8681133069495441,
    2.741136514024915,
    0.7390073885820454,
    -0.684150195857814,
];
