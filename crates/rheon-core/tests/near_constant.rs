//! A feature that sits at one value give or take a few rounding steps of it,
//! and then moves (docs/PLAN.md task 602).
//!
//! A deviation no larger than the rounding of the values it is taken between
//! carries no digit of spread: `x` read at `1 ± 1e-15` is one value, written
//! in the few doubles nearest it. Fed to a variance, such deviations made one
//! of about `1e-31`, and a model that standardizes divided the feature by
//! its root: when the feature then moved by 1, it read a move of `1e15`
//! standard deviations, and the fit's slope on it went to `1e12` or more.
//! A deviation within `8 ε` of the larger of the value and the mean is now
//! read as none in every second moment (`rheon_core::comp::resolved`), so
//! the jitter leaves a variance of exactly 0, the feature reads as having no
//! spread, and the first real move is read for what it is.

use rheon_core::*;

const H: f64 = 20.0;
/// Rows the feature jitters for, and rows after it moves.
const STILL: usize = 500;
const AFTER: usize = 200;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
}

fn decay() -> Decay {
    Decay::Halflife(H)
}

fn d(i: usize) -> f64 {
    if i == 0 { 0.0 } else { 1.0 }
}

/// `x0` sits at `level · (1 ± jitter)` for [`STILL`] rows and then at
/// `2·level` (a jump of `level`); `x1` and `x2` move on every row. The
/// target is `1 + 2 x0 / level - x1 + 0.5 x2` and noise.
fn stream(level: f64, jitter: f64) -> Vec<([f64; 3], f64)> {
    let mut s = 11u64;
    (0..STILL + AFTER)
        .map(|i| {
            let (x1, x2) = (lcg(&mut s), lcg(&mut s));
            let x0 = if i < STILL {
                level * (1.0 + jitter * lcg(&mut s))
            } else {
                2.0 * level
            };
            let y = 1.0 + 2.0 * x0 / level - x1 + 0.5 * x2 + 0.1 * lcg(&mut s);
            ([x0, x1, x2], y)
        })
        .collect()
}

/// The largest prediction, in absolute value, from the row the feature
/// moves on to the end.
fn worst_after<M: OnlineModel>(mut m: M, rows: &[([f64; 3], f64)]) -> f64 {
    let mut worst = 0.0f64;
    for (i, (x, y)) in rows.iter().enumerate() {
        let out = m.step(x, &[Some(*y)], d(i), 1.0);
        if i >= STILL {
            for p in out.pred {
                if !p.is_nan() {
                    worst = worst.max(p.abs());
                }
            }
        }
    }
    worst
}

fn ridge(standardize: bool) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: 3,
        n_targets: 1,
        fit_intercept: true,
        decay: decay(),
        ridge: vec![1e-6],
        feature_sets: vec![],
        standardize,
        ridge_scale: false,
        coef_prior: None,
        session_shrink: None,
        long_half_life: None,
        min_weight: 10.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        gram_block_rows: 0,
        target_gaps: TargetGaps::OwnRows,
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

fn quantile_cfg() -> RobustCfg {
    RobustCfg {
        n_features: 3,
        n_targets: 1,
        fit_intercept: true,
        decay: decay(),
        loss: RobustLoss::Quantile { tau: 0.5 },
        ridge: 1e-6,
        standardize: true,
        min_weight: 10.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        quantile_eps: 0.2,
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

fn pa_cfg() -> PaCfg {
    PaCfg {
        n_features: 3,
        n_targets: 1,
        fit_intercept: true,
        decay: decay(),
        mode: PaMode::Pa1,
        c: 1.0,
        eps: 0.01,
        min_weight: 10.0,
        constraint: None,
        standardize: true,
        average: false,
        eps_outlier_threshold: rheon_core::EPS_OUTLIER_THRESHOLD,
    }
}

fn ftrl_cfg(loss: FtrlLoss) -> FtrlCfg {
    FtrlCfg {
        n_features: 3,
        n_targets: 1,
        fit_intercept: true,
        decay: decay(),
        alpha: 0.1,
        beta: 1.0,
        l1: 0.0,
        l2: 1.0,
        min_weight: 10.0,
        strict_binary: false,
        loss,
        standardize: false,
        max_step: None,
    }
}

fn kmeans_cfg() -> KMeansCfg {
    KMeansCfg {
        n_features: 3,
        k: 3,
        decay: decay(),
        min_weight: 10.0,
        warm_rows: 40,
        seed_rule: SeedRule::Lloyd,
        seed: 0,
        update_every_rows: 1,
        split_merge: 0.5,
        split_merge_every_rows: 50,
        dead_frac: 0.05,
        standardize: true,
        scale_floor: 0.1,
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

fn micro_cfg() -> MicroCfg {
    MicroCfg {
        n_features: 3,
        decay: decay(),
        min_weight: 3.0,
        eps: 0.6,
        beta_mu: 2.0,
        max_clusters: 50,
        prune_every: f64::INFINITY,
        max_rows_between_prunes: 10,
        macro_link: None,
        standardize: true,
        scale_floor: 0.1,
    }
}

fn lasso_cfg() -> LassoCfg {
    LassoCfg {
        min_weight_holds_learning: false,
        n_features: 3,
        n_targets: 1,
        fit_intercept: true,
        decay: decay(),
        lasso_path: vec![0.05, 0.0],
        l1_ratio: 1.0,
        select_half_life: None,
        min_weight: 10.0,
        target_min_weight: Vec::new(),
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        max_iter: 1000,
        tol: 1e-12,
        target_gaps: TargetGaps::OwnRows,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        positive: false,
    }
}

fn huber_cfg() -> RobustCfg {
    let mut c = quantile_cfg();
    c.loss = RobustLoss::Huber { delta: 1.345 };
    c.quantile_eps = 0.05;
    c
}

fn sgd_cfg() -> SgdCfg {
    SgdCfg {
        n_features: 3,
        n_targets: 1,
        fit_intercept: true,
        decay: decay(),
        loss: SgdLoss::Squared,
        learning_rate: 0.01,
        schedule: LearningRate::Constant,
        l2: 0.0,
        min_weight: 10.0,
        standardize: true,
        strict_binary: false,
        clip_gradient: f64::INFINITY,
        constraint: None,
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
    }
}

fn kalman_cfg() -> KalmanCfg {
    KalmanCfg {
        horizons: Vec::new(),
        min_weight_holds_learning: false,
        noise_units: false,
        n_features: 3,
        n_targets: 1,
        fit_intercept: true,
        decay: decay(),
        half_life: vec![200.0],
        q: None,
        obs_var: None,
        p0: 1.0,
        share_p: false,
        min_weight: 10.0,
        revert_half_life: vec![f64::INFINITY],
        standardize: true,
        obs: Default::default(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: false,
    }
}

fn deco_cfg() -> DecoCfg {
    DecoCfg {
        n_features: 3,
        decay: decay(),
        dynamics: DecoDynamics::Ew,
        alpha: None,
        beta: None,
        blocks: Vec::new(),
        min_weight: 3.0,
        level: Default::default(),
    }
}

fn blocked() -> EwRidgeCfg {
    let mut c = ridge(true);
    c.gram_block_rows = 16;
    c.solve_every = 16.0;
    c.max_rows_between_solves = 16;
    c
}

/// The 12 models that standardize a feature, each at its settings above.
fn every_model(rows: &[([f64; 3], f64)]) -> Vec<(&'static str, f64)> {
    let mut ftrl = ftrl_cfg(FtrlLoss::Squared);
    ftrl.standardize = true;
    let mut kmeans = kmeans_cfg();
    kmeans.emit_distances = true;
    vec![
        (
            "ewridge",
            worst_after(EwRidge::new(ridge(true)).unwrap(), rows),
        ),
        (
            "ewridge, blocked",
            worst_after(EwRidge::new(blocked()).unwrap(), rows),
        ),
        ("lasso", worst_after(Lasso::new(lasso_cfg()).unwrap(), rows)),
        (
            "huber",
            worst_after(Robust::new(huber_cfg()).unwrap(), rows),
        ),
        (
            "quantile",
            worst_after(Robust::new(quantile_cfg()).unwrap(), rows),
        ),
        ("sgd", worst_after(Sgd::new(sgd_cfg()).unwrap(), rows)),
        ("pa", worst_after(Pa::new(pa_cfg()).unwrap(), rows)),
        ("ftrl", worst_after(Ftrl::new(ftrl).unwrap(), rows)),
        (
            "kalman",
            worst_after(Kalman::new(kalman_cfg()).unwrap(), rows),
        ),
        ("deco", worst_after(Deco::new(deco_cfg()).unwrap(), rows)),
        ("kmeans", worst_after(KMeans::new(kmeans).unwrap(), rows)),
        ("micro", worst_after(Micro::new(micro_cfg()).unwrap(), rows)),
    ]
}

/// A feature that jitters within a few rounding steps of its level is read
/// as one held exactly: from the row it moves on, each of the 12 models
/// predicts (or reports) what it does when the feature held one value, at
/// 1, 1e8 and 1e12. Before, the jitter left a variance of about `1e-31` of
/// the level squared, and the move read as `1e15` standard deviations: the
/// predictions reached 1e11 (`quantile` at 1e8) to 1e30 (`deco`).
#[test]
fn a_jittering_feature_is_read_as_one_held_exactly() {
    for (level, jitter) in [(1.0, 1e-15), (1e8, 1e-15), (1e12, 4e-16)] {
        let held = every_model(&stream(level, 0.0));
        let jittered = every_model(&stream(level, jitter));
        for ((name, h), (_, j)) in held.iter().zip(&jittered) {
            assert!(
                h.is_finite() && j.is_finite(),
                "{name} at {level}: {j} against {h}"
            );
            assert!(
                (j - h).abs() <= 1e-9 * (1.0 + h.abs()),
                "{name} at {level}: {j:e} jittered against {h:e} held"
            );
        }
    }
}

/// The other side of the resolution: a spread of a few hundred rounding
/// steps (`1 ± 1e-13`) is a spread the fit reads, so the feature is
/// standardized by it and a move of 1 reads as one of about `1e13`
/// standard deviations, as before. The rule reads the resolution of the
/// values; it does not clip a small spread.
#[test]
fn a_spread_above_the_resolution_is_read_as_one() {
    let rows = stream(1.0, 1e-13);
    let held = every_model(&stream(1.0, 0.0));
    let ridge_jittered = worst_after(EwRidge::new(ridge(true)).unwrap(), &rows);
    assert!(
        ridge_jittered > 1e6 * held[0].1,
        "ewridge: {ridge_jittered:e} against {:e} held",
        held[0].1
    );
}

/// `sgd`'s step reads a feature with no spread as no information, `z = 0`:
/// over the rows a feature jitters below the resolution its slope is not
/// learned (it stays 0 to the bit), and from the first row it moves, its
/// spread is real and its slope is learned toward the 2 it has.
#[test]
fn sgd_learns_nothing_from_a_feature_without_spread_and_resumes_when_it_moves() {
    let mut s = 5u64;
    let rows: Vec<([f64; 3], f64)> = (0..STILL + 2_000)
        .map(|i| {
            let (x1, x2) = (lcg(&mut s), lcg(&mut s));
            let x0 = if i < STILL {
                1.0 + 1e-15 * lcg(&mut s)
            } else {
                1.0 + lcg(&mut s)
            };
            let y = 1.0 + 2.0 * x0 - x1 + 0.5 * x2 + 0.1 * lcg(&mut s);
            ([x0, x1, x2], y)
        })
        .collect();
    let mut m = Sgd::new(sgd_cfg()).unwrap();
    for (i, (x, y)) in rows.iter().enumerate() {
        m.step(x, &[Some(*y)], d(i), 1.0);
        let slope = m.coefficients()[0][1];
        if i < STILL {
            assert_eq!(
                slope, 0.0,
                "row {i}: slope {slope} on a feature without spread"
            );
        }
    }
    let slope = m.coefficients()[0][1];
    assert!(
        (slope - 2.0).abs() < 0.2,
        "slope {slope} after the feature moved"
    );
}
