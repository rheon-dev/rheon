// The online bagging and boosting wrappers (PLAN 618): their probes, and
// the contract their `weight_sum` keeps with their base's.

/// A stream of `n` rows of two features: weights of 0, 2.5 and 0.5 among
/// the 1s, a null label every 7th row, a clock gap of 9 every 13th, and the
/// label the class (of three) the features fall in.
fn ensemble_rows(n: usize) -> Vec<(Vec<f64>, Option<f64>, f64, f64)> {
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut u = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    (0..n)
        .map(|i| {
            let x = vec![u(), u()];
            let c = f64::from(u8::from(x[0] > x[1])) + f64::from(u8::from(x[0] + x[1] > 0.0));
            let y = (i % 7 != 3).then_some(c);
            let d = match i {
                0 => 0.0,
                _ if i % 13 == 5 => 9.0,
                _ => 1.0,
            };
            let w = match i % 9 {
                4 => 0.0,
                2 => 2.5,
                6 => 0.5,
                _ => 1.0,
            };
            (x, y, d, w)
        })
        .collect()
}

/// The `n_eff` a model reports on each row of [`ensemble_rows`], its label
/// read as `label(y)`.
fn reported_n_eff<M: OnlineModel>(mut m: M, label: impl Fn(Option<f64>) -> Vec<Option<f64>>) -> Vec<f64> {
    ensemble_rows(400)
        .into_iter()
        .map(|(x, y, d, w)| m.step(&x, &label(y), d, w).n_eff)
        .collect()
}

fn same_n_eff_bits(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(a.len(), b.len());
    for (i, (p, q)) in a.iter().zip(b).enumerate() {
        assert_eq!(p.to_bits(), q.to_bits(), "{what}: row {i}: {p} against {q}");
    }
}

fn ensemble_ewclass(decay: Decay) -> EwClass {
    EwClass::new(EwClassCfg {
        n_classes: 3,
        decay,
        min_weight: 0.0,
        covariance: Covariance::Diagonal,
        ..ew_class_cfg()
    })
    .unwrap()
}

fn ensemble_tree() -> HoeffdingTreeClassifier {
    HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_classes: 3,
        min_weight: 0.0,
        ..hoeffding_tree_classifier_cfg()
    })
    .unwrap()
}

/// One ridge: a wrapper reads one output a target, and refuses a grid.
fn ensemble_ewridge(decay: Decay) -> EwRidge {
    EwRidge::new(EwRidgeCfg {
        decay,
        min_weight: 0.0,
        ridge: vec![1e-6],
        ..ewridge_cfg()
    })
    .unwrap()
}

/// Rule 8 for a wrapper: `weight_sum` is the stream's weight decayed as the
/// base decays it, with no resampling count in it, read before the row --
/// the base's own `n_eff` on the same rows, to the bit, through rows of
/// weight 0, null labels and gaps, under each method.
#[test]
fn a_wrappers_weight_sum_is_its_bases_own() {
    let class = |y: Option<f64>| vec![y];
    for decay in [Decay::Halflife(f64::INFINITY), Decay::Halflife(10.0), Decay::Lam(0.97)] {
        let alone = reported_n_eff(ensemble_ewclass(decay), class);
        for method in [
            BaggingMethod::Oza,
            BaggingMethod::Adwin,
            BaggingMethod::Leveraging(LeveragingRule::Me),
        ] {
            let bag = BaggingClassifierModel::over(
                OnlineBaggingClassifierCfg {
                    n_classes: 3,
                    n_models: 3,
                    method,
                    decay,
                    ..Default::default()
                },
                EnsembleBase::EwClass(Box::new(ensemble_ewclass(decay))),
            )
            .unwrap();
            same_n_eff_bits(&reported_n_eff(bag, class), &alone, &format!("{method:?} {decay:?}"));
        }
        for method in [BoostingMethod::Oza, BoostingMethod::Adwin, BoostingMethod::Bole] {
            let boost = BoostingClassifierModel::over(
                OnlineBoostingClassifierCfg {
                    n_classes: 3,
                    n_models: 3,
                    method,
                    decay,
                    ..Default::default()
                },
                EnsembleBase::EwClass(Box::new(ensemble_ewclass(decay))),
            )
            .unwrap();
            same_n_eff_bits(&reported_n_eff(boost, class), &alone, &format!("{method:?} {decay:?}"));
        }
        // A regressor of two targets, each the class number.
        let pair = |y: Option<f64>| vec![y, y];
        let alone = reported_n_eff(ensemble_ewridge(decay), pair);
        let bag = BaggingRegressorModel::over(
            OnlineBaggingRegressorCfg {
                n_targets: 2,
                n_models: 3,
                decay,
                ..Default::default()
            },
            EnsembleBase::EwRidge(Box::new(ensemble_ewridge(decay))),
        )
        .unwrap();
        same_n_eff_bits(&reported_n_eff(bag, pair), &alone, &format!("regressor {decay:?}"));
    }
    // A tree, which decays nothing.
    let alone = reported_n_eff(ensemble_tree(), class);
    let bag = BaggingClassifierModel::over(
        OnlineBaggingClassifierCfg {
            n_classes: 3,
            n_models: 3,
            ..Default::default()
        },
        EnsembleBase::HoeffdingTreeClassifier(Box::new(ensemble_tree())),
    )
    .unwrap();
    same_n_eff_bits(&reported_n_eff(bag, class), &alone, "tree");
}

/// A Poisson draw of 0 is no rule-9 row: a member that skips a row ages
/// by its step all the same, so a member's own `n_eff` after any run is
/// its own draws' weight decayed on the stream's clock -- never more than
/// the stream's, and the wrapper's never moves with the draws.
#[test]
fn a_wrappers_weight_sum_does_not_move_with_its_seed() {
    let class = |y: Option<f64>| vec![y];
    let runs: Vec<Vec<f64>> = [0u64, 1, 2]
        .into_iter()
        .map(|seed| {
            let bag = BaggingClassifierModel::over(
                OnlineBaggingClassifierCfg {
                    n_classes: 3,
                    n_models: 4,
                    seed,
                    decay: Decay::Halflife(10.0),
                    ..Default::default()
                },
                EnsembleBase::EwClass(Box::new(ensemble_ewclass(Decay::Halflife(10.0)))),
            )
            .unwrap();
            reported_n_eff(bag, class)
        })
        .collect();
    same_n_eff_bits(&runs[0], &runs[1], "seed 0 against 1");
    same_n_eff_bits(&runs[0], &runs[2], "seed 0 against 2");
}

/// A member's saved form is its kind's own: `EnsembleBase` writes the
/// bytes `ModelState` writes for the same model, for every kind it holds,
/// and reads them back as the same member.
#[test]
fn a_members_bytes_are_its_kinds_own() {
    let unstepped = [
        EnsembleBase::EwRidge(Box::new(EwRidge::new(ewridge_cfg()).unwrap())),
        EnsembleBase::Rls(Box::new(Rls::new(rls_cfg()).unwrap())),
        EnsembleBase::Ftrl(Box::new(Ftrl::new(ftrl_cfg()).unwrap())),
        EnsembleBase::Sgd(Box::new(Sgd::new(sgd_cfg()).unwrap())),
        EnsembleBase::Pa(Box::new(Pa::new(pa_cfg()).unwrap())),
        EnsembleBase::EwClass(Box::new(EwClass::new(ew_class_cfg()).unwrap())),
        EnsembleBase::Krls(Box::new(Krls::new(krls_cfg()).unwrap())),
        EnsembleBase::HoeffdingTreeClassifier(Box::new(
            HoeffdingTreeClassifier::new(hoeffding_tree_classifier_cfg()).unwrap(),
        )),
        EnsembleBase::HoeffdingTreeRegressor(Box::new(
            HoeffdingTreeRegressor::new(hoeffding_tree_regressor_cfg()).unwrap(),
        )),
        EnsembleBase::HatClassifier(Box::new(HatClassifier::new(hat_classifier_cfg()).unwrap())),
        EnsembleBase::HatRegressor(Box::new(HatRegressor::new(hat_regressor_cfg()).unwrap())),
        EnsembleBase::Lasso(Box::new(Lasso::new(lasso_cfg()).unwrap())),
        EnsembleBase::Glm(Box::new(Glm::new(glm_cfg()).unwrap())),
        EnsembleBase::Robust(Box::new(
            Robust::new(robust_cfg(RobustLoss::Huber { delta: 1.345 })).unwrap(),
        )),
        EnsembleBase::Robust(Box::new(
            Robust::new(robust_cfg(RobustLoss::Quantile { tau: 0.7 })).unwrap(),
        )),
        EnsembleBase::Expectile(Box::new(Expectile::new(expectile_cfg()).unwrap())),
        EnsembleBase::Isotonic(Box::new(Isotonic::new(isotonic_cfg()).unwrap())),
        EnsembleBase::SgtClassifier(Box::new(SgtClassifier::new(sgt_classifier_cfg()).unwrap())),
        EnsembleBase::SgtRegressor(Box::new(SgtRegressor::new(sgt_regressor_cfg()).unwrap())),
        EnsembleBase::AmRules(Box::new(AmRules::new(amrules_cfg()).unwrap())),
    ];
    let kinds: Vec<&str> = unstepped.iter().map(EnsembleBase::kind).collect();
    assert_eq!(kinds, EnsembleBase::KINDS, "a member of every kind");
    // Each also after rows, so its grown parts are in the bytes compared.
    let bases = unstepped.into_iter().map(|mut b| {
        let rows = ensemble_rows(120);
        let n_t = b.member_n_targets();
        for (x, y, d, w) in rows {
            let x: Vec<f64> = x.into_iter().chain(std::iter::repeat(0.25)).take(b.member_n_features()).collect();
            let y = vec![y.map(|c| c.min(1.0)); n_t];
            let mut out = Step::default();
            b.member_step_into(&x, &y, d, w, &mut out);
        }
        b
    });
    for b in bases {
        let own = rmp_serde::to_vec_named(&b).unwrap();
        let theirs = rmp_serde::to_vec_named(&b.clone().into_model_state()).unwrap();
        assert_eq!(own, theirs, "{}", b.kind());
        let back: EnsembleBase = rmp_serde::from_slice(&theirs).unwrap();
        assert_eq!(rmp_serde::to_vec_named(&back).unwrap(), own, "{} read back", b.kind());
    }
}


/// Online bagging of three trees under ADWIN, the contract's probes'
/// classifier wrapper: a base that decays nothing, two classes.
fn online_bagging_classifier_model() -> BaggingClassifierModel {
    BaggingClassifierModel::over(
        OnlineBaggingClassifierCfg {
            n_classes: 2,
            n_models: 3,
            method: BaggingMethod::Adwin,
            ..Default::default()
        },
        EnsembleBase::HoeffdingTreeClassifier(Box::new(
            HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
                min_weight: 0.0,
                ..hoeffding_tree_classifier_cfg()
            })
            .unwrap(),
        )),
    )
    .unwrap()
}

/// Online bagging of three regression trees under ADWIN, two targets.
fn online_bagging_regressor_model() -> BaggingRegressorModel {
    BaggingRegressorModel::over(
        OnlineBaggingRegressorCfg {
            n_targets: 2,
            n_models: 3,
            method: BaggingMethod::Adwin,
            ..Default::default()
        },
        EnsembleBase::HoeffdingTreeRegressor(Box::new(
            HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
                n_targets: 2,
                min_weight: 0.0,
                leaf_prediction: rheon_core::RegLeafPrediction::Mean,
                ..hoeffding_tree_regressor_cfg()
            })
            .unwrap(),
        )),
    )
    .unwrap()
}

/// Online boosting of three trees, two classes.
fn online_boosting_classifier_model() -> BoostingClassifierModel {
    BoostingClassifierModel::over(
        OnlineBoostingClassifierCfg {
            n_classes: 2,
            n_models: 3,
            ..Default::default()
        },
        EnsembleBase::HoeffdingTreeClassifier(Box::new(
            HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
                min_weight: 0.0,
                ..hoeffding_tree_classifier_cfg()
            })
            .unwrap(),
        )),
    )
    .unwrap()
}

#[test]
fn online_bagging_classifier() {
    let m = online_bagging_classifier_model();
    assert_eq!(m.n_targets(), 1);
    assert_eq!(m.n_features(), K);
    assert_eq!(m.n_outputs(), 3);
    let r = probe_with(m, 1, Some(&BaggingClassifierModel::n_eff));
    assert_eq!(r.kind, "online_bagging_classifier");
    assert_eq!(r.pred_len, 3);
    assert_eq!(r.n_eff, vec![0.0, 1.0, 2.0, 40.0]);
    assert_eq!(r.after_gap, r.before_gap + 1.0);
    assert!(r.roundtrips);
}

#[test]
fn online_bagging_classifier_predict_is_the_step() {
    predict_is_the_step_without_the_step(online_bagging_classifier_model, 1, true);
}

#[test]
fn online_bagging_regressor() {
    let m = online_bagging_regressor_model();
    assert_eq!(m.n_targets(), 2);
    assert_eq!(m.n_features(), K);
    assert_eq!(m.n_outputs(), 2);
    let r = probe_with(m, 2, Some(&BaggingRegressorModel::n_eff));
    assert_eq!(r.kind, "online_bagging_regressor");
    assert_eq!(r.pred_len, 2);
    assert_eq!(r.n_eff, vec![0.0, 1.0, 2.0, 40.0]);
    assert_eq!(r.after_gap, r.before_gap + 1.0);
    assert!(r.roundtrips);
}

#[test]
fn online_bagging_regressor_predict_is_the_step() {
    predict_is_the_step_without_the_step(online_bagging_regressor_model, 2, false);
}

#[test]
fn online_boosting_classifier() {
    let m = online_boosting_classifier_model();
    assert_eq!(m.n_targets(), 1);
    assert_eq!(m.n_features(), K);
    assert_eq!(m.n_outputs(), 3);
    let r = probe_with(m, 1, Some(&BoostingClassifierModel::n_eff));
    assert_eq!(r.kind, "online_boosting_classifier");
    assert_eq!(r.pred_len, 3);
    assert_eq!(r.n_eff, vec![0.0, 1.0, 2.0, 40.0]);
    assert_eq!(r.after_gap, r.before_gap + 1.0);
    assert!(r.roundtrips);
}

#[test]
fn online_boosting_classifier_predict_is_the_step() {
    predict_is_the_step_without_the_step(online_boosting_classifier_model, 1, true);
}

#[test]
fn online_bagging_classifier_recovers_from_bounded_extremes() {
    let mut rows = bounded_script(1);
    for r in &mut rows {
        r.y = vec![Some(f64::from(r.y[0].unwrap() > 0.0))];
    }
    stays_finite_over(&rows, online_bagging_classifier_model);
}

#[test]
fn online_bagging_regressor_recovers_from_bounded_extremes() {
    stays_finite_over(&bounded_script(2), online_bagging_regressor_model);
}

#[test]
fn online_boosting_classifier_recovers_from_bounded_extremes() {
    let mut rows = bounded_script(1);
    for r in &mut rows {
        r.y = vec![Some(f64::from(r.y[0].unwrap() > 0.0))];
    }
    stays_finite_over(&rows, online_boosting_classifier_model);
}
