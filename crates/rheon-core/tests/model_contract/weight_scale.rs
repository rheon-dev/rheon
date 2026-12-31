// A factor on every weight moves no fit (PLAN 788, after `glm`'s 782).
//
// A weight says how much a row counts against the others: weights times `c`
// are the same rows in other units. A prior or a ridge stated in rows, and a
// learning rate, are read in the stream's own unit of weight -- the rows'
// decayed mean weight `m = Σλ^a w / Σλ^a`, exactly 1 at weights of 0 and 1
// -- so the stream at weights times `c` gives the same predictions and the
// same nulls. At a power of two every sum, ratio and step scales by that
// power exactly, so the doubles are the same to the bit; at `1e-3` and `1e3`
// they move by roundings, within 1e-9, and no row's null moves. A prior held
// in a factor and re-sized when it is off by a share of the prediction's
// standard error (`rls`, `krls` without decay or in a window) decides each
// re-size by a comparison: at a scale that is not a power of two a tie at
// the rounding can fall the other way, which moves the rows after it by up
// to that share, so there it is held within 1e-4 of the prediction. Each model's floor is the
// default one, Kish's size, which is free of the weights' unit; a
// `min_weight` given is a weight, compared with `n_eff` (hard rule 8), and
// moves with them by design.

/// Uneven weights from 0.1 to about 6.7, a zero every 13th row.
fn scale_weight(i: usize) -> f64 {
    if i % 13 == 5 {
        0.0
    } else {
        0.1 * (1.0 + (i as f64 * 0.618_033_988_749_895).fract() * 4.2).exp()
    }
}

/// Two features, two targets (the second null every seventh row), a
/// linear signal with noise: `n` rows.
fn scale_rows(n: usize) -> Vec<(Vec<f64>, Vec<Option<f64>>)> {
    let mut s = 788_u64;
    (0..n)
        .map(|i| {
            let x = vec![lcg(&mut s) * 2.0, lcg(&mut s) + 0.5];
            let e = 0.3 * lcg(&mut s);
            let y0 = 1.0 + 0.8 * x[0] - 0.5 * x[1] + e;
            let y1 = (i % 7 != 3).then_some(-0.4 + 0.3 * x[0] + x[1] - e);
            (x, vec![Some(y0), y1])
        })
        .collect()
}

/// Each row's predictions from `build()` at the weights times `c` (or at
/// weights of 0 and 1 where `unit`), its `min_weight` floor reading Kish's
/// size, as the default floor does.
fn scaled_preds<M: OnlineModel>(build: &dyn Fn() -> M, c: f64, unit: bool) -> Vec<Vec<f64>> {
    let mut m = build();
    m.set_min_weight_kish(true);
    let targets = m.n_targets();
    scale_rows(400)
        .iter()
        .enumerate()
        .map(|(i, (x, y))| {
            let w = if unit {
                f64::from(i % 13 != 5)
            } else {
                scale_weight(i)
            };
            m.step(x, &y[..targets], 1.0, w * c).pred
        })
        .collect()
}

/// `build()`'s predictions at weights times `2^±10` are those at weights
/// times 1 to the bit; at `1e-3` and `1e3` they are served on the same rows
/// and agree within 1e-9. `None` where they do, else the first row that
/// parts, and how.
fn scale_free<M: OnlineModel>(build: &dyn Fn() -> M) -> Option<String> {
    scale_free_within(build, 1e-9)
}

/// [`scale_free`], at a scale that is not a power of two within `tol` of
/// the prediction.
fn scale_free_within<M: OnlineModel>(build: &dyn Fn() -> M, tol: f64) -> Option<String> {
    let one = scaled_preds(build, 1.0, false);
    let served = one.iter().flatten().filter(|p| p.is_finite()).count();
    assert!(served > 300, "only {served} predictions served");
    for c in [2f64.powi(-10), 2f64.powi(10), 1e-3, 1e3] {
        let exact = c.log2().fract() == 0.0;
        for (i, (a, b)) in one.iter().zip(scaled_preds(build, c, false)).enumerate() {
            for (j, (&a, &b)) in a.iter().zip(&b).enumerate() {
                let same = if exact {
                    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
                } else {
                    a.is_finite() == b.is_finite()
                        && (!a.is_finite() || (a - b).abs() <= tol * a.abs().max(1.0))
                };
                if !same {
                    return Some(format!("x{c} row {i} target {j}: {a} against {b}"));
                }
            }
        }
    }
    None
}

fn assert_scale_free<M: OnlineModel>(what: &str, build: &dyn Fn() -> M) {
    if let Some(e) = scale_free(build) {
        panic!("{what}: a factor on every weight moved the fit: {e}");
    }
}

/// [`assert_scale_free`] for a prior held lazily: tolerant of a re-size
/// decided a row apart at a scale that is not a power of two.
fn assert_scale_free_lazily<M: OnlineModel>(what: &str, build: &dyn Fn() -> M) {
    if let Some(e) = scale_free_within(build, 1e-4) {
        panic!("{what}: a factor on every weight moved the fit: {e}");
    }
}

fn pa_scaled(mode: PaMode, standardize: bool, average: bool) -> Pa {
    Pa::new(PaCfg {
        mode,
        standardize,
        average,
        eps: 0.01,
        ..pa_cfg()
    })
    .unwrap()
}

/// **`pa`'s step reads a row's weight over the stream's own unit**,
/// `min(w/u, 1)`: a row of the stream's own size takes the whole projection,
/// a lighter one its share. In the weight's own units a stream at weights
/// times `1e-3` took a thousandth of each step.
#[test]
fn pa_is_free_of_the_weights_unit() {
    for mode in [PaMode::Pa, PaMode::Pa1, PaMode::Pa2] {
        for standardize in [false, true] {
            for average in [false, true] {
                assert_scale_free(&format!("pa {mode:?} {standardize} {average}"), &|| {
                    pa_scaled(mode, standardize, average)
                });
            }
        }
    }
}

/// Models already free of the weights' unit, held so: `ewridge`'s default
/// ridge (a penalty on the means), `lasso`, `huber` and `quantile` at their
/// default ridge. Their floors here are none (`min_weight` 0) where a model's
/// floor reads no Kish size.
#[test]
fn the_mean_form_models_are_free_of_the_weights_unit() {
    assert_scale_free("ewridge", &|| {
        EwRidge::new(EwRidgeCfg {
            ridge: vec![0.1],
            min_weight: 0.0,
            ..ewridge_cfg()
        })
        .unwrap()
    });
    assert_scale_free("lasso", &|| {
        Lasso::new(LassoCfg {
            min_weight: 0.0,
            ..lasso_cfg()
        })
        .unwrap()
    });
    for loss in ROBUST_LOSSES {
        assert_scale_free(&format!("{loss:?}"), &|| Robust::new(robust_cfg(loss)).unwrap());
    }
}

/// The weights' own unit is 1 to the bit at weights of 0 and 1, so such a
/// stream keeps none and writes none: its state's bytes are the bytes a
/// build before PLAN 788 wrote, and every number it reports is the same.
#[test]
fn weights_of_zero_and_one_keep_no_unit() {
    let mut m = pa_scaled(PaMode::Pa1, true, true);
    for (i, (x, y)) in scale_rows(200).iter().enumerate() {
        m.step(x, y, 1.0, f64::from(i % 13 != 5));
    }
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    assert!(
        !bytes.windows(8).any(|w| w == b"own_size"),
        "a stream of weights 0 and 1 wrote its unit"
    );
}

/// **`ftrl`'s gradient reads a row's weight over the stream's own unit**,
/// `(p − y)·z·w/u`, so `beta/alpha`, `l1` and `l2` weigh against sums in
/// rows of the stream's own size. In the weight's own units they were a
/// prior of fixed mass: at weights times `1e-3` a thousand times stronger.
#[test]
fn ftrl_is_free_of_the_weights_unit() {
    for (loss, l1, l2) in [
        (FtrlLoss::Squared, 0.0, 1.0),
        (FtrlLoss::Squared, 0.05, 0.0),
        (FtrlLoss::Logistic, 0.0, 1.0),
    ] {
        for standardize in [false, true] {
            for decay in [decay(), Decay::Halflife(f64::INFINITY)] {
                assert_scale_free(&format!("ftrl {loss:?} {l1} {l2} {standardize}"), &|| {
                    Ftrl::new(FtrlCfg {
                        loss,
                        l1,
                        l2,
                        standardize,
                        decay,
                        ..ftrl_cfg()
                    })
                    .unwrap()
                });
            }
        }
    }
}

/// **`sgd`'s step reads a row's weight over the stream's own unit**: the
/// gradient's `w` is `w/u`, the rate's cap reads the row's curvature at it,
/// the level's running mean hands over when `lr·W/u` reaches 1, and the
/// inverse-scaling rate anneals with the weight in rows of that size,
/// `lr / (1 + λW/u)^p`. In the weight's own units a stream at weights times
/// `1e-3` took a thousandth of every step under a constant rate.
#[test]
fn sgd_is_free_of_the_weights_unit() {
    let schedules = [
        (LearningRate::Constant, 0.02),
        (LearningRate::InvScaling { power: 0.25 }, 0.05),
        (LearningRate::AdaGrad, 0.1),
        (LearningRate::Optimal, 1e-3),
    ];
    let losses = [
        SgdLoss::Squared,
        SgdLoss::Huber { delta: 1.0 },
        SgdLoss::EpsilonInsensitive { eps: 0.1 },
        SgdLoss::Logistic,
    ];
    for (schedule, learning_rate) in schedules {
        for loss in losses {
            for standardize in [false, true] {
                let what = format!("sgd {schedule:?} {loss:?} {standardize}");
                assert_scale_free(&what, &|| {
                    Sgd::new(SgdCfg {
                        schedule,
                        learning_rate,
                        loss,
                        standardize,
                        l2: if matches!(schedule, LearningRate::Optimal) {
                            0.1
                        } else {
                            0.0
                        },
                        ..sgd_cfg()
                    })
                    .unwrap()
                });
            }
        }
    }
    for (what, cfg) in [
        ("l1", SgdCfg { l1: 0.01, ..sgd_cfg() }),
        ("average", SgdCfg { average: true, ..sgd_cfg() }),
        ("invariant", SgdCfg { invariant: true, ..sgd_cfg() }),
        ("target_spread", SgdCfg { target_spread: true, ..sgd_cfg() }),
        ("l2", SgdCfg { l2: 0.05, ..sgd_cfg() }),
    ] {
        assert_scale_free(&format!("sgd {what}"), &|| Sgd::new(cfg.clone()).unwrap());
    }
}

/// **`rls`'s prior is `delta` rows of the stream's mean weight**, `δ T m`,
/// held in the factor at the mean it was last sized at and re-sized when it
/// is off by `1e-3` of the prediction's standard error. In the weight's own
/// units it was `δ` of weight: at weights times `1e-3` a thousand rows'
/// worth.
#[test]
fn rls_is_free_of_the_weights_unit() {
    for decay in [decay(), Decay::Halflife(f64::INFINITY)] {
        for delta in [1.0, 25.0] {
            for prior in [None, Some(vec![vec![0.5, 0.2, -0.1], vec![-0.3, 0.0, 0.4]])] {
                assert_scale_free_lazily(&format!("rls {decay:?} {delta} {}", prior.is_some()), &|| {
                    Rls::new(RlsCfg {
                        decay,
                        delta,
                        coef_prior: prior.clone(),
                        min_weight: 0.0,
                        ..rls_cfg()
                    })
                    .unwrap()
                });
            }
        }
    }
}

/// **`krls`'s ridge is `r` rows of the stream's mean weight**: at the solve
/// under decay, held in the factor and re-sized lazily without it and in a
/// window.
#[test]
fn krls_is_free_of_the_weights_unit() {
    for fit_intercept in [false, true] {
        for decay in [Decay::Halflife(HALFLIFE), Decay::Halflife(f64::INFINITY)] {
            assert_scale_free_lazily(&format!("krls {decay:?} {fit_intercept}"), &|| {
                Krls::new(KrlsCfg {
                    fit_intercept,
                    decay,
                    n_targets: 1,
                    ..krls_cfg()
                })
                .unwrap()
            });
        }
        assert_scale_free_lazily(&format!("krls window {fit_intercept}"), &|| {
            Krls::new(KrlsCfg {
                fit_intercept,
                decay: Decay::Halflife(f64::INFINITY),
                window_rows: Some(40),
                max_atoms: None,
                ald_threshold: None,
                n_targets: 1,
                ..krls_cfg()
            })
            .unwrap()
        });
    }
}

/// **The sum-scale ridge of `ewridge` and `huber` is `ridge` rows of the
/// stream's mean weight**, added at the solve.
#[test]
fn the_sum_scale_ridges_are_free_of_the_weights_unit() {
    for decay in [decay(), Decay::Halflife(f64::INFINITY)] {
        assert_scale_free(&format!("ewridge sum {decay:?}"), &|| {
            EwRidge::new(EwRidgeCfg {
                ridge: vec![2.0],
                ridge_scale: true,
                decay,
                min_weight: 0.0,
                ..ewridge_cfg()
            })
            .unwrap()
        });
        assert_scale_free(&format!("huber sum {decay:?}"), &|| {
            Robust::new(RobustCfg {
                ridge: 2.0,
                ridge_scale: true,
                decay,
                min_weight: 0.0,
                ..robust_cfg(ROBUST_LOSSES[0])
            })
            .unwrap()
        });
    }
}

/// **`kalman` under `calibrated_noise` reads a weight against the rows' mean
/// weight**, so it is free of the weights' unit; the legacy form a state of
/// it saved before keeps (`calibrated_noise` off) is not.
#[test]
fn kalman_calibrated_is_free_of_the_weights_unit() {
    assert_scale_free("kalman calibrated", &|| {
        Kalman::new(KalmanCfg {
            calibrated_noise: true,
            min_weight: 0.0,
            ..kalman_cfg()
        })
        .unwrap()
    });
}

/// `ewridge` under `prior_weight`, its parent's coefficients set for both
/// targets, `edit` on the configuration.
fn with_a_dynamic_prior(edit: &dyn Fn(&mut EwRidgeCfg)) -> EwRidge {
    let mut cfg = EwRidgeCfg {
        ridge: vec![1e-3],
        min_weight: 0.0,
        prior_weight: Some(20.0),
        ..ewridge_cfg()
    };
    edit(&mut cfg);
    let k = cfg.n_features + usize::from(cfg.fit_intercept);
    let mut m = EwRidge::new(cfg).unwrap();
    m.set_dynamic_prior(Some(vec![vec![0.4; k], vec![-0.2; k]]))
        .unwrap();
    m
}

/// **`ewridge`'s `prior_weight` is `prior_weight` rows of the stream's mean
/// weight** (PLAN 802), in every form its solve takes: centred with the
/// intercept pooled or not, standardized or not, through the origin, on the
/// sum scale; free, under an equality constraint and under bounds; decayed
/// and not; solved on every row and by the weight's share; in a window; and
/// with a target that is missing on some rows under either `target_gaps`. In
/// the weight's own units it was a weight of `prior_weight`: at weights times
/// `1e-3` a prior a thousand times stronger.
#[test]
fn the_dynamic_prior_is_free_of_the_weights_unit() {
    let forms = [
        (true, false, false, true),
        (true, false, false, false),
        (true, true, false, true),
        (true, true, false, false),
        (false, false, false, true),
        (false, true, false, true),
        (true, false, true, true),
        (true, false, true, false),
    ];
    for (fit_intercept, standardize, ridge_scale, pooled) in forms {
        for decay in [decay(), Decay::Halflife(f64::INFINITY)] {
            for hold in ["free", "sum", "bounds"] {
                for gaps in [rheon_core::TargetGaps::OwnRows, rheon_core::TargetGaps::Pairwise] {
                    for (share, window) in [(None, None), (Some(0.05), None), (None, Some(40.0))] {
                        if ridge_scale && window.is_some() {
                            continue;
                        }
                        let what = format!(
                            "prior: intercept {fit_intercept} std {standardize} sum-scale \
                             {ridge_scale} pooled {pooled} {decay:?} {hold} {gaps:?} share \
                             {share:?} window {window:?}"
                        );
                        assert_scale_free(&what, &|| {
                            with_a_dynamic_prior(&|c| {
                                c.fit_intercept = fit_intercept;
                                c.standardize = standardize;
                                c.ridge_scale = ridge_scale;
                                c.prior_include_intercept = pooled;
                                c.decay = decay;
                                c.target_gaps = gaps;
                                c.solve_share = share;
                                if share.is_some() {
                                    c.max_rows_between_solves = u32::MAX;
                                }
                                c.window = window;
                                match hold {
                                    "sum" => {
                                        c.constraints = Some(LinearConstraints {
                                            matrix: vec![vec![1.0, 1.0]],
                                            rhs: vec![0.3],
                                        });
                                    }
                                    "bounds" => {
                                        c.constraint = Some(rheon_core::Constraint {
                                            lo: vec![0.0; K],
                                            hi: vec![0.5; K],
                                            sum: None,
                                        });
                                    }
                                    _ => {}
                                }
                            })
                        });
                    }
                }
            }
        }
    }
}

/// A stream of weights 0 and 1 keeps no mean weight under `prior_weight`
/// either in its sums, so its state's bytes and every number are the build's
/// before PLAN 802. A window's blocks each hold it, 1 a target, so that one
/// is of the same size whatever its rows weigh.
#[test]
fn a_dynamic_prior_at_weights_of_zero_and_one_keeps_no_unit() {
    for window in [None, Some(40.0)] {
        let mut m = with_a_dynamic_prior(&|c| c.window = window);
        m.set_keep_factor(true);
        for (i, (x, y)) in scale_rows(200).iter().enumerate() {
            m.step(x, y, 1.0, f64::from(i % 13 != 5 && i > 0));
        }
        let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
        let wrote = |key: &[u8]| bytes.windows(key.len()).any(|w| w == key);
        assert!(!wrote(b"prior_tau"), "window {window:?}");
        assert_eq!(wrote(b"own_size"), window.is_some(), "window {window:?}");
        let v = serde_json::to_value(m.state()).unwrap();
        let v = &v["model"]["EwRidge"];
        assert!(v.get("own_size").is_none(), "window {window:?}: its own");
        if window.is_some() {
            let ring = v["win"]["snaps"]["ring"].as_array().unwrap();
            assert!(ring.len() > 30, "{}", ring.len());
            let ones = serde_json::json!([1.0, 1.0]);
            assert!(ring.iter().all(|e| e[2]["own_size"] == ones), "{ring:?}");
        }
    }
}

/// A bandit's outputs over a logged stream of three arms at the weights
/// times `c`, and its state's bytes at the end; `unit` for weights 0 and 1.
fn bandit_scaled(cfg: &BanditCfg, c: f64, unit: bool) -> (Vec<Vec<f64>>, Vec<u8>) {
    let mut m = Bandit::new(cfg.clone()).unwrap();
    m.set_min_weight_kish(true);
    let preds = scale_rows(400)
        .iter()
        .enumerate()
        .map(|(i, (x, y))| {
            let w = if unit {
                f64::from(i % 13 != 5 && i > 0)
            } else if i == 0 {
                0.0
            } else {
                scale_weight(i)
            };
            // Arm 2 is logged early and then not; a reward is missing now
            // and then.
            let arm = if i < 90 { i % 3 } else { i % 2 };
            let reward = (i % 17 != 4).then(|| y[0].unwrap() + 0.5 * arm as f64 * x[1]);
            m.step(x, &[reward, Some(arm as f64)], 1.0, w * c).pred
        })
        .collect();
    (preds, rmp_serde::to_vec_named(&m.state()).unwrap())
}

/// **`bandit`'s `ridge` counts pseudo-rows of the rows' mean weight** under
/// `scale_free` (PLAN 802): a factor on every weight moves no score, no
/// noise scale's degrees of freedom, and so no arm chosen. In the weight's
/// own units the prior was a weight of `ridge`, and `sigma_hat` divided by a
/// weight less a count of coefficients.
#[test]
fn bandit_is_free_of_the_weights_unit() {
    for (policy, alpha_auto) in [
        (BanditPolicy::Linucb, true),
        (BanditPolicy::Linucb, false),
        (BanditPolicy::Lints, false),
        (BanditPolicy::EpsilonGreedy, false),
    ] {
        for fit_intercept in [true, false] {
            for decay in [decay(), Decay::Halflife(f64::INFINITY)] {
                let cfg = BanditCfg {
                    n_arms: 3,
                    policy,
                    alpha: if alpha_auto { 0.0 } else { 1.0 },
                    alpha_auto,
                    fit_intercept,
                    decay,
                    min_weight: 0.0,
                    ..bandit_cfg()
                };
                let what = format!("{policy:?} auto {alpha_auto} icpt {fit_intercept} {decay:?}");
                let (one, _) = bandit_scaled(&cfg, 1.0, false);
                assert!(one.iter().flatten().filter(|p| p.is_finite()).count() > 1500);
                for c in [2f64.powi(-10), 2f64.powi(10), 1e-3, 1e3] {
                    let exact = c.log2().fract() == 0.0;
                    let (at, _) = bandit_scaled(&cfg, c, false);
                    for (i, (a, b)) in one.iter().zip(&at).enumerate() {
                        for (j, (a, b)) in a.iter().zip(b).enumerate() {
                            let same = a.to_bits() == b.to_bits()
                                || (a.is_nan() && b.is_nan())
                                || (!exact && (a - b).abs() <= 1e-9 * a.abs().max(1.0));
                            assert!(same, "{what}: x{c} row {i} output {j}: {a} against {b}");
                        }
                    }
                }
            }
        }
    }
}

/// A `bandit` on weights 0 and 1 saves no mean weight, so its state's bytes
/// are the build's before PLAN 802; on others it does, and goes on to the
/// bit.
#[test]
fn a_bandit_at_weights_of_zero_and_one_keeps_no_unit() {
    let has = |bytes: &[u8]| bytes.windows(8).any(|w| w == b"own_size");
    let cfg = BanditCfg {
        n_arms: 3,
        ..bandit_cfg()
    };
    assert!(!has(&bandit_scaled(&cfg, 1.0, true).1));
    assert!(has(&bandit_scaled(&cfg, 1.0, false).1));
}
