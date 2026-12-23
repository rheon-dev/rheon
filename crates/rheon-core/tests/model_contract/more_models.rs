/// `ew_class` under a discrete naive Bayes likelihood (PLAN 808), with a
/// window of `window` clock units where given.
fn ew_class_nb(likelihood: Likelihood, window: Option<f64>) -> EwClass {
    EwClass::with_opts(
        EwClassCfg {
            covariance: Covariance::Diagonal,
            precision_prior: 0.0,
            window,
            ..ew_class_cfg()
        },
        EwClassOpts {
            naive_bayes: Some(NaiveBayes {
                likelihood,
                alpha: 0.7,
                binarize: (likelihood == Likelihood::Bernoulli).then_some(0.25),
                norm: false,
                n_categories: if likelihood == Likelihood::Categorical {
                    vec![3; K]
                } else {
                    Vec::new()
                },
                max_state_bytes: None,
            }),
            ..EwClassOpts::default()
        },
    )
    .unwrap()
}

fn ew_class_cfg() -> EwClassCfg {
    EwClassCfg {
        n_features: K,
        n_classes: 2,
        decay: decay(),
        min_weight: 3.0,
        covariance: Covariance::Full,
        precision_prior: 0.1,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        shrinkage: None,
    }
}

/// 60 rows a clock unit apart, each model's `n_eff` accessor read before
/// every row against the `n_eff` that row's step reports; the last row's.
fn accessor_is_the_step<M: OnlineModel>(
    mut m: M,
    targets: usize,
    n_eff_of: &dyn Fn(&M) -> f64,
) -> f64 {
    let kind = m.state().model.kind();
    let mut s = 20261121u64;
    let mut last = 0.0;
    for i in 0..60 {
        let x: Vec<f64> = (0..K).map(|_| lcg(&mut s)).collect();
        let y: Vec<Option<f64>> = (0..targets)
            .map(|j| Some(j as f64 + x[0] - 0.5 * x[1]))
            .collect();
        // Stamped as a stream stamps it, at the clock the steps sum to: a
        // window read at the row's own stamp reads its weight there, in the
        // accessor as in the step (review 584, P3-12).
        m.stamp_next(Stamp::Raw(i as f64, 0.0));
        let before = n_eff_of(&m);
        let d = if i == 0 { 0.0 } else { 1.0 };
        // A window of clock units drops, at the row's stamp, the rows that
        // have left it, and the row reads the rows left (hard rule 8): its
        // weight is the accessor's as a read at the row has it.
        let at_row = m.predict_reported(&x, &y, d).n_eff;
        let step = m.step(&x, &y, d, 1.0);
        assert!(
            (at_row - step.n_eff).abs() < 1e-12 && step.n_eff <= before + 1e-12,
            "{kind}, row {i}: the accessor said {before}, a read at the row {at_row}, the step \
             reported {}",
            step.n_eff
        );
        last = step.n_eff;
    }
    last
}

/// Rule 8 under a window, for every model that keeps one: `n_eff` is the
/// weight inside the window in the accessor as in the field the step
/// emits (review S10: `Lasso::n_eff` reading the whole decayed weight
/// passed every test, the contract running `lasso` unwindowed only). Each
/// windowed run's weight is under the unwindowed run's, so the window acts.
#[test]
fn the_n_eff_accessor_is_the_steps_under_a_window() {
    const WINDOW: f64 = 10.0;
    let pair = |name: &str, windowed: f64, whole: f64| {
        assert!(
            windowed < whole - 1.0,
            "{name}: the window held {windowed}, the whole stream {whole}: no window acted"
        );
    };
    let ewridge = |window| {
        EwRidge::new(EwRidgeCfg {
            window,
            ..ewridge_cfg()
        })
        .unwrap()
    };
    pair(
        "ewridge",
        accessor_is_the_step(ewridge(Some(WINDOW)), 2, &EwRidge::n_eff),
        accessor_is_the_step(ewridge(None), 2, &EwRidge::n_eff),
    );
    let lasso = |window| {
        Lasso::new(LassoCfg {
            window,
            ..lasso_cfg()
        })
        .unwrap()
    };
    pair(
        "lasso",
        accessor_is_the_step(lasso(Some(WINDOW)), 1, &Lasso::n_eff),
        accessor_is_the_step(lasso(None), 1, &Lasso::n_eff),
    );
    let ew_class = |window| {
        EwClass::new(EwClassCfg {
            window,
            ..ew_class_cfg()
        })
        .unwrap()
    };
    pair(
        "ew_class",
        accessor_is_the_step(ew_class(Some(WINDOW)), 0, &EwClass::n_eff),
        accessor_is_the_step(ew_class(None), 0, &EwClass::n_eff),
    );
    // Each discrete naive Bayes likelihood keeps its classes in the
    // diagonal shape's accumulators (PLAN 808): the same weight.
    for lk in [
        Likelihood::Multinomial,
        Likelihood::Bernoulli,
        Likelihood::Complement,
    ] {
        pair(
            "ew_class naive Bayes",
            accessor_is_the_step(ew_class_nb(lk, Some(WINDOW)), 0, &EwClass::n_eff),
            accessor_is_the_step(ew_class_nb(lk, None), 0, &EwClass::n_eff),
        );
    }
    let ew_cov = |window| {
        // A hard window cuts no lagged co-moments, so it runs without lags.
        EwCovModel::new(EwCovCfg {
            window,
            stats: vec![EwCovStat::Mean, EwCovStat::Var, EwCovStat::Corr],
            lags: vec![],
            ..ew_cov_model_cfg()
        })
        .unwrap()
    };
    pair(
        "ew_cov",
        accessor_is_the_step(ew_cov(Some(WINDOW)), 0, &EwCovModel::n_eff),
        accessor_is_the_step(ew_cov(None), 0, &EwCovModel::n_eff),
    );
    let marginal = |window| {
        Marginal::new(MarginalCfg {
            window,
            ..marginal_cfg()
        })
        .unwrap()
    };
    pair(
        "marginal",
        accessor_is_the_step(marginal(Some(WINDOW)), 2, &Marginal::n_eff),
        accessor_is_the_step(marginal(None), 2, &Marginal::n_eff),
    );
    // `hawkes` keeps two windows, of rows with an event and of clock units;
    // each against its decayed run.
    let whole = accessor_is_the_step(Hawkes::new(hawkes_cfg()).unwrap(), 2, &Hawkes::n_eff);
    pair(
        "hawkes, window_events",
        accessor_is_the_step(
            Hawkes::new(hawkes_windowed_cfg()).unwrap(),
            2,
            &Hawkes::n_eff,
        ),
        whole,
    );
    pair(
        "hawkes, window_size",
        accessor_is_the_step(Hawkes::new(hawkes_clock_cfg()).unwrap(), 2, &Hawkes::n_eff),
        whole,
    );
    // `realized` keeps a window of rows and one of clock units.
    let whole = accessor_is_the_step(Realized::new(realized_cfg()).unwrap(), 2, &Realized::n_eff);
    pair(
        "realized, window_rows",
        accessor_is_the_step(
            Realized::new(realized_rows_cfg()).unwrap(),
            2,
            &Realized::n_eff,
        ),
        whole,
    );
    pair(
        "realized, window_size",
        accessor_is_the_step(
            Realized::new(realized_clock_cfg()).unwrap(),
            2,
            &Realized::n_eff,
        ),
        whole,
    );
    // `power_variation` keeps a window of rows and one of clock units.
    let whole = accessor_is_the_step(
        PowerVariation::new(power_variation_cfg()).unwrap(),
        2,
        &PowerVariation::n_eff,
    );
    pair(
        "power_variation, window_rows",
        accessor_is_the_step(
            PowerVariation::new(power_variation_rows_cfg()).unwrap(),
            2,
            &PowerVariation::n_eff,
        ),
        whole,
    );
    pair(
        "power_variation, window_size",
        accessor_is_the_step(
            PowerVariation::new(power_variation_clock_cfg()).unwrap(),
            2,
            &PowerVariation::n_eff,
        ),
        whole,
    );
    // `expectile` keeps a window of rows and one of clock units.
    let whole = accessor_is_the_step(
        Expectile::new(expectile_cfg()).unwrap(),
        2,
        &Expectile::n_eff,
    );
    pair(
        "expectile, window_rows",
        accessor_is_the_step(
            Expectile::new(expectile_rows_cfg()).unwrap(),
            2,
            &Expectile::n_eff,
        ),
        whole,
    );
    pair(
        "expectile, window_size",
        accessor_is_the_step(
            Expectile::new(expectile_clock_cfg()).unwrap(),
            2,
            &Expectile::n_eff,
        ),
        whole,
    );
    // `isotonic` keeps a window of rows and one of clock units, each with
    // or without a decay.
    let whole = accessor_is_the_step(
        Isotonic::new(isotonic_cfg()).unwrap(),
        2,
        &Isotonic::n_eff,
    );
    for (what, c) in isotonic_windows() {
        pair(
            what,
            accessor_is_the_step(Isotonic::new(c).unwrap(), 2, &Isotonic::n_eff),
            whole,
        );
    }
    let whole = accessor_is_the_step(Krls::new(krls_cfg()).unwrap(), 2, &Krls::n_eff);
    pair(
        "krls, window_rows",
        accessor_is_the_step(Krls::new(krls_window_rows_cfg()).unwrap(), 2, &Krls::n_eff),
        whole,
    );
    // `dependence` keeps row windows over MI and ranks.
    let whole = accessor_is_the_step(
        Dependence::new(dependence_cfg()).unwrap(),
        2,
        &Dependence::n_eff,
    );
    for (what, c) in dependence_windows() {
        pair(
            what,
            accessor_is_the_step(Dependence::new(c).unwrap(), 2, &Dependence::n_eff),
            whole,
        );
    }
}

/// 40 rows, the last target absent on every third row: each target's
/// weight from `target_n_eff_into` after each row, against its recursion
/// over the rows it learned, `w_j <- lam * w_j + [learned]`. A model that
/// fits its targets on one shared solve (`joint`, `rls`) learns a row only
/// where every target is present, so both targets' weights skip those
/// rows; any other learns each target on the rows that carry it. Either
/// way a weight with gaps ends under the shared weight of every row, so a
/// model that reported the shared weight fails. Whether the model keeps a
/// weight per target at all. The row's features are the model's own count
/// of draws, and its targets the linear ones of [`linear_targets`].
fn each_target_weight_is_its_own<M: OnlineModel>(m: M, joint: bool) -> bool {
    each_target_weight_is_its_own_with(m, joint, HALF, 0, linear_targets)
}

/// The probes' decay a unit step, `0.5^(1/HALFLIFE)`; `1.0` for a model
/// that does not decay (`garch`'s likelihood).
const HALF: f64 = -1.0;

/// Target `j` of row `i` from its features `x` and a draw `u`: a linear
/// function of the features where there are any, the draw otherwise.
fn linear_targets(_i: usize, j: usize, x: &[f64], u: f64) -> f64 {
    match (j, x) {
        (0, [x0, x1, ..]) => 0.5 + x0 - 0.5 * x1,
        (_, [_, x1, ..]) => 1.0 + x1,
        _ => 0.5 * j as f64 + u,
    }
}

/// [`each_target_weight_is_its_own`] at the decay `lam` a unit step
/// ([`HALF`] for the probes' half-life), each target learned once `warm`
/// rows carrying it have come (an autoregression's lags, which count the
/// rows a target was learned on), with the targets from `target(i, j, x,
/// u)`: a count for a log link, a class for a classifier.
fn each_target_weight_is_its_own_with<M: OnlineModel>(
    mut m: M,
    joint: bool,
    lam: f64,
    warm: usize,
    target: impl Fn(usize, usize, &[f64], f64) -> f64,
) -> bool {
    let kind = m.state().model.kind();
    let lam = if lam == HALF {
        0.5f64.powf(1.0 / HALFLIFE)
    } else {
        lam
    };
    // `ew_class` reads its label where a target would be, and keeps the
    // labelled rows' weight as the one target's.
    let (k, t) = (m.n_features(), m.n_targets().max(1));
    let mut s = 20261122u64;
    let mut want = vec![0.0f64; t];
    let mut carried = vec![0usize; t];
    let mut every = 0.0f64;
    let mut got = Vec::new();
    for i in 0..40 {
        let x: Vec<f64> = (0..k).map(|_| lcg(&mut s)).collect();
        let y: Vec<Option<f64>> = (0..t)
            .map(|j| {
                let v = target(i, j, &x, lcg(&mut s));
                (j + 1 < t || i % 3 != 2).then_some(v)
            })
            .collect();
        let d = if i == 0 { 0.0 } else { 1.0 };
        m.step(&x, &y, d, 1.0);
        let lam = if i == 0 { 1.0 } else { lam };
        let all = y.iter().all(Option::is_some);
        for ((w, y), c) in want.iter_mut().zip(&y).zip(&mut carried) {
            let present = if joint { all } else { y.is_some() };
            let learned = present && *c >= warm;
            *c += usize::from(present);
            *w = lam * *w + f64::from(u8::from(learned));
        }
        every = lam * every + 1.0;
        if !m.target_n_eff_into(&mut got) {
            return false;
        }
        assert_eq!(got.len(), t, "{kind}: one weight a target");
        for j in 0..t {
            assert!(
                (got[j] - want[j]).abs() <= 1e-12 * want[j].max(1.0),
                "{kind}, row {i}, target {j}: weight {} where the rows it learned give {}",
                got[j],
                want[j]
            );
        }
    }
    assert!(
        want[t - 1] < every - 1.0,
        "{kind}: the absent rows took nothing off"
    );
    true
}

/// Every model that keeps a weight per target reports each target's own
/// (review S11: `Rls::target_n_eff_into` returning the shared weight for
/// every target passed every test). The list is held to the models that
/// say they keep one, so a new one is not left out.
#[test]
fn every_per_target_weight_is_the_rows_that_carried_that_target() {
    let kept: Vec<&str> = [
        (
            "ewridge",
            each_target_weight_is_its_own(EwRidge::new(ewridge_cfg()).unwrap(), false),
        ),
        (
            "rls",
            each_target_weight_is_its_own(Rls::new(rls_cfg()).unwrap(), true),
        ),
        (
            "lasso",
            each_target_weight_is_its_own(
                Lasso::new(LassoCfg {
                    n_targets: 2,
                    ..lasso_cfg()
                })
                .unwrap(),
                false,
            ),
        ),
        (
            "kalman",
            each_target_weight_is_its_own(Kalman::new(kalman_cfg()).unwrap(), false),
        ),
        (
            "robust",
            each_target_weight_is_its_own(Robust::new(huber_mad_cfg()).unwrap(), false),
        ),
        (
            "ftrl",
            each_target_weight_is_its_own(Ftrl::new(ftrl_cfg()).unwrap(), false),
        ),
        (
            "sgd",
            each_target_weight_is_its_own(Sgd::new(sgd_cfg()).unwrap(), false),
        ),
        (
            "pa",
            each_target_weight_is_its_own(Pa::new(pa_cfg()).unwrap(), false),
        ),
        (
            "fm",
            each_target_weight_is_its_own(Fm::new(fm_cfg()).unwrap(), false),
        ),
        (
            "tobit",
            each_target_weight_is_its_own(Tobit::new(tobit_cfg()).unwrap(), false),
        ),
        (
            "ordinal",
            each_target_weight_is_its_own_with(
                Ordinal::new(ordinal_cfg()).unwrap(),
                false,
                HALF,
                0,
                |i, _, _, _| (i % 2) as f64,
            ),
        ),
        (
            "holt",
            each_target_weight_is_its_own(Holt::new(holt_cfg()).unwrap(), false),
        ),
        (
            "isotonic",
            each_target_weight_is_its_own(Isotonic::new(isotonic_cfg()).unwrap(), false),
        ),
        (
            "krls",
            each_target_weight_is_its_own(Krls::new(krls_cfg()).unwrap(), true),
        ),
        (
            "dependence",
            each_target_weight_is_its_own(Dependence::new(dependence_cfg()).unwrap(), false),
        ),
        // Review 584 M22-9: the models since, each with the targets its
        // kind reads (a count under a log link, a class for a classifier).
        (
            "glm",
            each_target_weight_is_its_own_with(
                Glm::new(glm_cfg()).unwrap(),
                false,
                HALF,
                0,
                |i, j, _, _| ((i + j) % 4) as f64,
            ),
        ),
        (
            "expectile",
            each_target_weight_is_its_own(Expectile::new(expectile_cfg()).unwrap(), false),
        ),
        (
            "garch",
            each_target_weight_is_its_own_with(
                Garch::new(GarchCfg {
                    n_targets: 2,
                    max_state_bytes: None,
                    ..garch_cfg()
                })
                .unwrap(),
                false,
                1.0,
                0,
                linear_targets,
            ),
        ),
        (
            "realized",
            each_target_weight_is_its_own(Realized::new(realized_cfg()).unwrap(), false),
        ),
        (
            "power_variation",
            each_target_weight_is_its_own(
                PowerVariation::new(power_variation_cfg()).unwrap(),
                false,
            ),
        ),
        (
            "tdigest",
            // Undecayed: a sketch cannot take a row out.
            each_target_weight_is_its_own_with(
                TDigestModel::new(tdigest_cfg()).unwrap(),
                false,
                1.0,
                0,
                linear_targets,
            ),
        ),
        (
            "ddsketch",
            // Undecayed: a sketch cannot take a row out.
            each_target_weight_is_its_own_with(
                DdSketchModel::new(ddsketch_cfg()).unwrap(),
                false,
                1.0,
                0,
                linear_targets,
            ),
        ),
        (
            "spectral",
            each_target_weight_is_its_own(Spectral::new(spectral_cfg()).unwrap(), false),
        ),
        (
            "hoeffding_tree_classifier",
            each_target_weight_is_its_own_with(
                HoeffdingTreeClassifier::new(hoeffding_tree_classifier_cfg()).unwrap(),
                false,
                1.0,
                0,
                |i, _, _, _| (i % 2) as f64,
            ),
        ),
        (
            "hoeffding_tree_regressor",
            // The trees do not decay.
            each_target_weight_is_its_own_with(
                HoeffdingTreeRegressor::new(hoeffding_tree_regressor_cfg()).unwrap(),
                false,
                1.0,
                0,
                linear_targets,
            ),
        ),
        (
            "amf_classifier",
            each_target_weight_is_its_own_with(
                AmfClassifier::new(amf_classifier_cfg()).unwrap(),
                false,
                1.0,
                0,
                |i, _, _, _| (i % 2) as f64,
            ),
        ),
        (
            "amf_regressor",
            // The forests do not decay.
            each_target_weight_is_its_own_with(
                AmfRegressor::new(amf_regressor_cfg()).unwrap(),
                false,
                1.0,
                0,
                linear_targets,
            ),
        ),
        (
            "hat_classifier",
            each_target_weight_is_its_own_with(
                HatClassifier::new(hat_classifier_cfg()).unwrap(),
                false,
                1.0,
                0,
                |i, _, _, _| (i % 2) as f64,
            ),
        ),
        (
            "hat_regressor",
            // The adaptive trees do not decay.
            each_target_weight_is_its_own_with(
                HatRegressor::new(hat_regressor_cfg()).unwrap(),
                false,
                1.0,
                0,
                linear_targets,
            ),
        ),
        (
            "sgt_classifier",
            each_target_weight_is_its_own_with(
                SgtClassifier::new(sgt_classifier_cfg()).unwrap(),
                false,
                1.0,
                0,
                |i, _, _, _| (i % 2) as f64,
            ),
        ),
        (
            "sgt_regressor",
            // The stochastic gradient trees do not decay.
            each_target_weight_is_its_own_with(
                SgtRegressor::new(sgt_regressor_cfg()).unwrap(),
                false,
                1.0,
                0,
                linear_targets,
            ),
        ),
        (
            "amrules",
            // The rules do not decay.
            each_target_weight_is_its_own_with(
                AmRules::new(amrules_cfg()).unwrap(),
                false,
                1.0,
                0,
                linear_targets,
            ),
        ),
        (
            "arf_classifier",
            each_target_weight_is_its_own_with(
                ArfClassifier::new(arf_classifier_cfg()).unwrap(),
                false,
                1.0,
                0,
                |i, _, _, _| (i % 2) as f64,
            ),
        ),
        (
            "arf_regressor",
            // The forests do not decay.
            each_target_weight_is_its_own_with(
                ArfRegressor::new(arf_regressor_cfg()).unwrap(),
                false,
                1.0,
                0,
                linear_targets,
            ),
        ),
        (
            "online_bagging_classifier",
            // Over trees, which do not decay.
            each_target_weight_is_its_own_with(
                online_bagging_classifier_model(),
                false,
                1.0,
                0,
                |i, _, _, _| (i % 2) as f64,
            ),
        ),
        (
            "online_bagging_regressor",
            each_target_weight_is_its_own_with(
                online_bagging_regressor_model(),
                false,
                1.0,
                0,
                linear_targets,
            ),
        ),
        (
            "knn_regressor",
            each_target_weight_is_its_own_with(
                KnnRegressor::new(knn_regressor_cfg()).unwrap(),
                false,
                HALF,
                0,
                linear_targets,
            ),
        ),
        (
            "online_boosting_classifier",
            each_target_weight_is_its_own_with(
                online_boosting_classifier_model(),
                false,
                1.0,
                0,
                |i, _, _, _| (i % 2) as f64,
            ),
        ),
        (
            "knn_classifier",
            each_target_weight_is_its_own_with(
                KnnClassifier::new(knn_classifier_cfg()).unwrap(),
                false,
                HALF,
                0,
                |i, _, _, _| (i % 2) as f64,
            ),
        ),
        (
            "multinomial",
            each_target_weight_is_its_own_with(
                Multinomial::new(multinomial_cfg()).unwrap(),
                false,
                HALF,
                0,
                |i, _, _, _| (i % 2) as f64,
            ),
        ),
        (
            "dynamic_factor",
            each_target_weight_is_its_own(
                DynamicFactor::new(dynamic_factor_cfg()).unwrap(),
                false,
            ),
        ),
        (
            "dist_fit",
            each_target_weight_is_its_own(
                DistFit::new(DistFitCfg {
                    n_targets: 2,
                    ..dist_fit_cfg()
                })
                .unwrap(),
                false,
            ),
        ),
        (
            "ar",
            // Learned once its two lags are values it learned.
            each_target_weight_is_its_own_with(
                Ar::new(ar_cfg()).unwrap(),
                false,
                HALF,
                2,
                linear_targets,
            ),
        ),
        (
            // One fit over every series: each learned on the rows that
            // carry them all.
            "vector_ar",
            each_target_weight_is_its_own_with(
                VectorAr::new(vector_ar_cfg()).unwrap(),
                true,
                HALF,
                2,
                linear_targets,
            ),
        ),
        (
            "ew_class",
            each_target_weight_is_its_own_with(
                EwClass::new(ew_class_cfg()).unwrap(),
                false,
                HALF,
                0,
                |i, _, _, _| (i % 2) as f64,
            ),
        ),
        (
            "sarima",
            // A filter's likelihood, undecayed.
            each_target_weight_is_its_own_with(
                Sarima::new(sarima_cfg()).unwrap(),
                false,
                1.0,
                0,
                linear_targets,
            ),
        ),
    ]
    .into_iter()
    .filter_map(|(k, kept)| kept.then_some(k))
    .collect();
    // Driven from every kind, not written by hand: a kind whose accessor
    // says it keeps a weight per target and is not held above fails here.
    let mut keeping = keeps_a_weight_per_target();
    keeping.sort_unstable();
    let mut held = kept.clone();
    held.sort_unstable();
    assert_eq!(held, keeping, "the models that keep a weight per target");
    // `ew_class` under a discrete likelihood keeps the same label weight
    // (PLAN 808).
    assert!(each_target_weight_is_its_own_with(
        ew_class_nb(Likelihood::Bernoulli, None),
        false,
        HALF,
        0,
        |i, _, _, _| (i % 2) as f64,
    ));
}

/// The kind of `m` where its accessor says it keeps a weight per target.
fn keeping_kind<M: OnlineModel>(m: M) -> Option<&'static str> {
    m.target_n_eff_into(&mut Vec::new())
        .then(|| m.state().model.kind())
}

/// Every model kind whose accessor says it keeps a weight per target, read
/// off one model of each kind (the roll call `every_state_kind_is_distinct_
/// and_named` holds to `PROBED`).
fn keeps_a_weight_per_target() -> Vec<&'static str> {
    let kinds = [
        keeping_kind(EwRidge::new(ewridge_cfg()).unwrap()),
        keeping_kind(Rls::new(rls_cfg()).unwrap()),
        keeping_kind(Lasso::new(lasso_cfg()).unwrap()),
        keeping_kind(Kalman::new(kalman_cfg()).unwrap()),
        keeping_kind(Robust::new(robust_cfg(ROBUST_LOSSES[0])).unwrap()),
        keeping_kind(Ftrl::new(ftrl_cfg()).unwrap()),
        keeping_kind(Sgd::new(sgd_cfg()).unwrap()),
        keeping_kind(Pa::new(pa_cfg()).unwrap()),
        keeping_kind(Holt::new(holt_cfg()).unwrap()),
        keeping_kind(EwCovModel::new(ew_cov_model_cfg()).unwrap()),
        keeping_kind(KMeans::new(kmeans_cfg()).unwrap()),
        keeping_kind(Micro::new(micro_cfg()).unwrap()),
        keeping_kind(EwClass::new(ew_class_cfg()).unwrap()),
        keeping_kind(SeqTest::new(seqtest_cfg()).unwrap()),
        keeping_kind(Marginal::new(marginal_cfg()).unwrap()),
        keeping_kind(Deco::new(deco_cfg()).unwrap()),
        keeping_kind(Rcov::new(rcov_cfg()).unwrap()),
        keeping_kind(Hmm::new(hmm_cfg()).unwrap()),
        keeping_kind(CorrChange::new(corrchange_cfg()).unwrap()),
        keeping_kind(Bocpd::new(bocpd_cfg()).unwrap()),
        keeping_kind(Audit::new(audit_cfg()).unwrap()),
        keeping_kind(Glm::new(glm_cfg()).unwrap()),
        keeping_kind(Hawkes::new(hawkes_cfg()).unwrap()),
        keeping_kind(Expectile::new(expectile_cfg()).unwrap()),
        keeping_kind(Garch::new(garch_cfg()).unwrap()),
        keeping_kind(Dcc::new(dcc_cfg()).unwrap()),
        keeping_kind(Realized::new(realized_cfg()).unwrap()),
        keeping_kind(StreamPca::new(pca_cfg()).unwrap()),
        keeping_kind(PowerVariation::new(power_variation_cfg()).unwrap()),
        keeping_kind(TDigestModel::new(tdigest_cfg()).unwrap()),
        keeping_kind(DdSketchModel::new(ddsketch_cfg()).unwrap()),
        keeping_kind(EwmMoments::new(ewm_moments_cfg()).unwrap()),
        keeping_kind(Ar::new(ar_cfg()).unwrap()),
        keeping_kind(Spectral::new(spectral_cfg()).unwrap()),
        keeping_kind(Isotonic::new(isotonic_cfg()).unwrap()),
        keeping_kind(VectorAr::new(vector_ar_cfg()).unwrap()),
        keeping_kind(Krls::new(krls_cfg()).unwrap()),
        keeping_kind(Dependence::new(dependence_cfg()).unwrap()),
        keeping_kind(HoeffdingTreeClassifier::new(hoeffding_tree_classifier_cfg()).unwrap()),
        keeping_kind(HoeffdingTreeRegressor::new(hoeffding_tree_regressor_cfg()).unwrap()),
        keeping_kind(Bandit::new(bandit_cfg()).unwrap()),
        keeping_kind(HalfSpaceTrees::new(half_space_trees_cfg()).unwrap()),
        keeping_kind(RandomCutForest::new(random_cut_forest_cfg()).unwrap()),
        keeping_kind(DistFit::new(dist_fit_cfg()).unwrap()),
        keeping_kind(Sarima::new(sarima_cfg()).unwrap()),
        keeping_kind(Gmm::new(gmm_cfg()).unwrap()),
        keeping_kind(AmfClassifier::new(amf_classifier_cfg()).unwrap()),
        keeping_kind(AmfRegressor::new(amf_regressor_cfg()).unwrap()),
        keeping_kind(HatClassifier::new(hat_classifier_cfg()).unwrap()),
        keeping_kind(HatRegressor::new(hat_regressor_cfg()).unwrap()),
        keeping_kind(SgtClassifier::new(sgt_classifier_cfg()).unwrap()),
        keeping_kind(SgtRegressor::new(sgt_regressor_cfg()).unwrap()),
        keeping_kind(AmRules::new(amrules_cfg()).unwrap()),
        keeping_kind(ArfClassifier::new(arf_classifier_cfg()).unwrap()),
        keeping_kind(ArfRegressor::new(arf_regressor_cfg()).unwrap()),
        keeping_kind(online_bagging_classifier_model()),
        keeping_kind(online_bagging_regressor_model()),
        keeping_kind(online_boosting_classifier_model()),
        keeping_kind(KnnRegressor::new(knn_regressor_cfg()).unwrap()),
        keeping_kind(KnnClassifier::new(knn_classifier_cfg()).unwrap()),
        keeping_kind(Fm::new(fm_cfg()).unwrap()),
        keeping_kind(DynamicFactor::new(dynamic_factor_cfg()).unwrap()),
        keeping_kind(Multinomial::new(multinomial_cfg()).unwrap()),
        keeping_kind(Tobit::new(tobit_cfg()).unwrap()),
        keeping_kind(Ordinal::new(ordinal_cfg()).unwrap()),
    ];
    // One model of every kind `PROBED` names but the bare accumulator.
    assert_eq!(
        kinds.len(),
        PROBED.len() - 1,
        "a kind left out of the roll call"
    );
    kinds.into_iter().flatten().collect()
}

#[test]
fn ew_class() {
    for covariance in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
        let cfg = EwClassCfg {
            covariance,
            ..ew_class_cfg()
        };
        // The label is learned from, not predicted as a number: no targets,
        // and the outputs are the class and one posterior per class.
        let m = EwClass::new(cfg).unwrap();
        assert_eq!(m.n_targets(), 0, "ew_class has no targets");
        assert_eq!(m.n_features(), K);
        assert_eq!(m.n_outputs(), 3, "class, p_0, p_1");
        // Probed without labels: n_eff counts every accepted row, so
        // `min_weight` means the same number of rows as everywhere else.
        let r = probe_with(m, 0, Some(&EwClass::n_eff));
        assert_eq!(r.kind, "ew_class");
        assert_eq!(r.pred_len, r.n_outputs);
        assert_eq!(r.n_eff[0], 0.0);
        assert_eq!(r.n_eff[1], 1.0);
        assert!((r.n_eff[2] - (0.5f64.powf(1.0 / HALFLIFE) + 1.0)).abs() < 1e-12);
        assert!((r.after_gap - (r.before_gap * 0.5f64.powi(10) + 1.0)).abs() < 1e-9);
        assert!(r.roundtrips);
    }
}

fn seqtest_cfg() -> SeqTestCfg {
    SeqTestCfg {
        n_targets: 2,
        min_weight: 3.0,
    }
}

#[test]
fn seqtest() {
    // A test of the sign of each target: no features, four slots per target
    // (the two log e-values and the two counts), and no decay at all -- an
    // e-process that forgot would not be one -- so `n_eff` is the plain
    // weight sum and a clock gap changes nothing.
    let m = SeqTest::new(seqtest_cfg()).unwrap();
    assert_eq!(m.n_targets(), 2);
    assert_eq!(m.n_features(), 0, "seqtest reads no features");
    assert_eq!(m.n_outputs(), 2 * SEQTEST_SLOTS);
    let r = probe_with(m, 2, Some(&SeqTest::n_eff));
    assert_eq!(r.kind, "seqtest");
    assert_eq!(r.pred_len, 2 * SEQTEST_SLOTS);
    assert_eq!(r.n_eff, vec![0.0, 1.0, 2.0, 40.0]);
    assert_eq!(r.after_gap, r.before_gap + 1.0, "no decay over a gap");
    assert!(r.roundtrips);
}

fn marginal_cfg() -> MarginalCfg {
    MarginalCfg {
        n_features: K,
        n_targets: 2,
        decay: decay(),
        min_weight: vec![3.0; 2],
        // A lag, so the contract exercises marginal's `clear_lags` arm (it
        // keeps a lag ring; review 2026-09-18, T2) -- which is why marginal is
        // in KEEPS_LAGS above.
        lags: vec![1],
        serial_rule: None,
        cross_lags: None,
        bins: None,
        feature_moments: rheon_core::FeatureMomentLayout::PerTarget,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
    }
}

#[test]
fn marginal() {
    // Per-pair moments read from the state, nothing per row: targets and
    // features both counted, zero output slots, and `n_eff` -- every learned
    // row's weight -- on the same recursion as every other model.
    let m = Marginal::new(marginal_cfg()).unwrap();
    assert_eq!(m.n_targets(), 2);
    assert_eq!(m.n_features(), K);
    assert_eq!(m.n_outputs(), 0, "marginal predicts nothing per row");
    let r = probe_with(m, 2, Some(&Marginal::n_eff));
    check(&r, "marginal", 2, 0);
    assert_eq!(r.pred_len, 0);
}

fn deco_cfg() -> DecoCfg {
    DecoCfg {
        n_features: K,
        decay: decay(),
        dynamics: DecoDynamics::Ew,
        alpha: None,
        beta: None,
        blocks: Vec::new(),
        min_weight: 3.0,
        level: Default::default(),
    }
}

#[test]
fn deco() {
    // One number for the whole correlation matrix: no targets, three slots
    // (`u`, `rho`, `loglik`), and `n_eff` -- the standardiser's accumulated
    // weight -- on the same recursion as every other model.
    let m = Deco::new(deco_cfg()).unwrap();
    assert_eq!(m.n_targets(), 0, "deco has no targets");
    assert_eq!(m.n_features(), K);
    assert_eq!(m.n_outputs(), 3, "u, rho, loglik");
    let r = probe_with(m, 0, Some(&Deco::n_eff));
    assert_eq!(r.kind, "deco");
    assert_eq!(r.pred_len, r.n_outputs);
    assert_eq!(r.n_eff[0], 0.0);
    assert_eq!(r.n_eff[1], 1.0);
    assert!((r.n_eff[2] - (0.5f64.powf(1.0 / HALFLIFE) + 1.0)).abs() < 1e-12);
    assert!((r.after_gap - (r.before_gap * 0.5f64.powi(10) + 1.0)).abs() < 1e-9);
    assert!(r.roundtrips);
}

fn rcov_cfg() -> RcovCfg {
    RcovCfg {
        n_features: K,
        kind: RcovKind::Kernel,
        kernel: "parzen".into(),
        bandwidth: Some(3),
        jitter: 2,
        theta: 1.0,
        psd: false,
        block_rows: Some(100),
        max_bandwidth: None,
        preavg_rows: None,
        noise_stride: 1,
        iv_stride: 20,
        iv_floor: None,
        spot: None,
    }
}

#[test]
fn rcov() {
    // A block estimator: no targets, no output slots, and no decay -- the
    // block is the value, read at the group's close. `n_eff` is the plain
    // count of returns, so a clock gap changes nothing.
    let m = Rcov::new(rcov_cfg()).unwrap();
    assert_eq!(m.n_targets(), 0);
    assert_eq!(m.n_features(), K);
    assert_eq!(m.n_outputs(), 0, "rcov reports nothing per row");
    let r = probe_with(m, 0, Some(&Rcov::n_eff));
    assert_eq!(r.kind, "rcov");
    assert_eq!(r.pred_len, 0);
    assert_eq!(r.n_eff, vec![0.0, 1.0, 2.0, 40.0]);
    assert_eq!(r.after_gap, r.before_gap + 1.0, "no decay over a gap");
    assert!(r.roundtrips);
}

/// [`rcov_cfg`] with a covariance at each row in place of the block.
fn rcov_spot_cfg(kind: RcovSpotKind) -> RcovCfg {
    RcovCfg {
        psd: true,
        spot: Some(RcovSpotCfg {
            bandwidth: HALFLIFE / std::f64::consts::LN_2,
            kind,
            block: false,
        }),
        ..rcov_cfg()
    }
}

#[test]
fn rcov_spot() {
    // Its weight is the returns in its sums, decayed: rule 8's recursion
    // from the second row on, the first return covering no known clock.
    for kind in [RcovSpotKind::Plain, RcovSpotKind::Lag1] {
        let mut m = Rcov::new(rcov_spot_cfg(kind)).unwrap();
        let lag1 = usize::from(kind == RcovSpotKind::Lag1);
        assert_eq!((m.n_targets(), m.n_outputs()), (0, K * (K + 1) / 2 + lag1));
        let mut w = 0.0;
        for i in 0..60 {
            let d = [1.0, 0.0, 2.5][i % 3];
            let x = [(i as f64).sin(), (1.7 * i as f64).cos()];
            let s = m.step(&x, &[], d, 1.0);
            assert!((s.n_eff - w).abs() < 1e-12 * (1.0 + w), "row {i}");
            w = w * 0.5f64.powf(d / HALFLIFE) + f64::from(i > 0);
        }
        assert!((m.n_eff() - w).abs() < 1e-12 * w);
    }
}

fn hmm_cfg() -> HmmCfg {
    HmmCfg {
        n_features: K,
        k: 2,
        decay: decay(),
        covariance: rheon_core::HmmCovariance::Full,
        precision_prior: 1e-2,
        min_weight: 0.0,
        learn: true,
        transition_prior: 1.0,
        transition: None,
        means: Some(vec![-1.0, -1.0, 1.0, 1.0]),
        covs: Some(vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]),
        warm_rows: 10,
        seed_rule: SeedRule::First,
        seed: 1,
        tvtp: None,
        prior_rows: None,
        warm_clock: None,
        extras: None,
    }
}

#[test]
fn hmm() {
    // A hidden state, not a label: no targets, `2K + 2` slots (the filtered
    // and predicted posteriors, the state and the row's log-likelihood),
    // and `n_eff` on the shared recursion -- the responsibilities sum to
    // the row's weight, so it is unchanged.
    let m = Hmm::new(hmm_cfg()).unwrap();
    assert_eq!(m.n_targets(), 0, "hmm has no targets");
    assert_eq!(m.n_features(), K);
    assert_eq!(m.n_outputs(), 6, "p_0, p_1, p1_0, p1_1, state, loglik");
    let r = probe_with(m, 0, Some(&Hmm::n_eff));
    assert_eq!(r.kind, "hmm");
    assert_eq!(r.pred_len, r.n_outputs);
    assert_eq!(r.n_eff[0], 0.0);
    assert_eq!(r.n_eff[1], 1.0);
    assert!((r.n_eff[2] - (0.5f64.powf(1.0 / HALFLIFE) + 1.0)).abs() < 1e-12);
    assert!((r.after_gap - (r.before_gap * 0.5f64.powi(10) + 1.0)).abs() < 1e-9);
    assert!(r.roundtrips);
}

fn corrchange_cfg() -> CorrChangeCfg {
    CorrChangeCfg {
        n_features: K,
        kind: CorrChangeKind::Monitor,
        span_rows: 20,
        alpha: 0.05,
        alpha_adjust: "bonferroni".into(),
        bandwidth: None,
        scalar: false,
        decay: decay(),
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
    }
}

#[test]
fn corrchange() {
    // A test, not a model of the data: no targets, five slots (the
    // statistic, its critical value, the flag, the rows since the last one
    // and since the change it dates), and `n_eff` on the shared recursion.
    // The sequential kind (Wied & Galeano) keeps the same contract.
    for kind in [CorrChangeKind::Monitor, CorrChangeKind::Sequential] {
        let m = CorrChange::new(CorrChangeCfg {
            kind,
            monitor_rows: 15,
            ..corrchange_cfg()
        })
        .unwrap();
        assert_eq!(m.n_targets(), 0);
        assert_eq!(m.n_features(), K);
        assert_eq!(
            m.n_outputs(),
            5,
            "stat, crit, flag, since_flag, since_change"
        );
        let r = probe_with(m, 0, Some(&CorrChange::n_eff));
        assert_eq!(r.kind, "corrchange");
        assert_eq!(r.pred_len, r.n_outputs);
        assert_eq!(r.n_eff[0], 0.0);
        assert_eq!(r.n_eff[1], 1.0);
        assert!((r.n_eff[2] - (0.5f64.powf(1.0 / HALFLIFE) + 1.0)).abs() < 1e-12);
        assert!((r.after_gap - (r.before_gap * 0.5f64.powi(10) + 1.0)).abs() < 1e-9);
        assert!(r.roundtrips, "{kind:?}");
    }
}

fn bocpd_cfg() -> BocpdCfg {
    BocpdCfg {
        n_features: K,
        hazard: 50.0,
        hazard_from_row: false,
        emission: BocpdEmission::Diag,
        prior_mean: Some(vec![0.0; K]),
        prior_kappa: 1.0,
        prior_nu: Some(2.0),
        prior_scale: Some(vec![1.0]),
        robust_beta: 0.0,
        prune_below: 1e-6,
        max_run: 200,
        min_weight: 0.0,
        warm_rows: None,
        hazard_on_clock: false,
        warm_clock: None,
        extras: None,
    }
}

/// [`bocpd_cfg`] with its hazard on the clock: `τ = 20` clock units between
/// changepoints, each step's chance of a break applied before the row it
/// leads into (docs/PLAN.md task 179).
fn bocpd_on_the_clock_cfg() -> BocpdCfg {
    BocpdCfg {
        hazard: 20.0,
        hazard_on_clock: true,
        ..bocpd_cfg()
    }
}

#[test]
fn bocpd() {
    // A posterior over run lengths, not a fit: no targets, `4 + d` slots,
    // and `n_eff` the plain weight sum -- the recursion does not decay, so
    // a clock gap changes nothing.
    let m = Bocpd::new(bocpd_cfg()).unwrap();
    assert_eq!(m.n_targets(), 0);
    assert_eq!(m.n_features(), K);
    assert_eq!(m.n_outputs(), 4 + K);
    let r = probe_with(m, 0, Some(&Bocpd::n_eff));
    assert_eq!(r.kind, "bocpd");
    assert_eq!(r.pred_len, r.n_outputs);
    assert_eq!(r.n_eff, vec![0.0, 1.0, 2.0, 40.0]);
    assert_eq!(r.after_gap, r.before_gap + 1.0, "no decay over a gap");
    assert!(r.roundtrips);
}
