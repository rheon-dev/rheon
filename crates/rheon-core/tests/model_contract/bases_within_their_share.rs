// Every base of a wrapper at the least cap the wrapper is built under: the
// state is inside the cap at every row, and loads at every row (PLAN 887).
// A base whose own state can grow past what its member was counted at fails
// here at the row it does.

/// The Huber loss of `sgd`, in every form its state takes: a refit over
/// each scale, and the MAD's sketch with no refit before it.
fn sgd_huber_forms(decay: Decay) -> Vec<(&'static str, SgdCfg)> {
    let at = |huber_scale, refit_rows| SgdCfg {
        n_targets: 2,
        decay,
        min_weight: 0.0,
        loss: SgdLoss::Huber { delta: 1.345 },
        huber_scale,
        refit_rows,
        mad_anchor: true,
        target_spread: true,
        standardize: true,
        ..sgd_cfg()
    };
    vec![
        ("sgd huber mad", at(HuberScale::Mad, 60)),
        ("sgd huber rms", at(HuberScale::Rms, 60)),
        ("sgd huber mad, no refit", at(HuberScale::Mad, 0)),
        ("sgd huber rms, no refit", at(HuberScale::Rms, 0)),
    ]
}

/// `krls` in each form its dictionary's state takes: with and without the
/// scale sketches it warms up from.
fn krls_forms(decay: Decay) -> Vec<(&'static str, KrlsCfg)> {
    let at = |gamma, scale_precision, max_atoms| KrlsCfg {
        decay,
        gamma,
        scale_precision,
        max_atoms: Some(max_atoms),
        emit_n_atoms: false,
        ..krls_cfg()
    };
    vec![
        ("krls", at(Some(2.0), None, 30)),
        ("krls standardized", at(None, Some(0.25), 60)),
        // The sketches, not the dictionary, are the most it holds.
        ("krls sketches", at(None, Some(0.25), 3)),
    ]
}

/// Every regressor base, two targets of two features, and every option of
/// `sgd`, `pa` and `ewridge` that adds to the state.
fn every_regressor(decay: Decay) -> Vec<(String, EnsembleBase)> {
    let forever = decay == Decay::Halflife(f64::INFINITY);
    let mut out: Vec<(String, EnsembleBase)> = Vec::new();
    let mut add = |name: &str, b: EnsembleBase| out.push((name.into(), b));
    add("ewridge", EnsembleBase::EwRidge(Box::new(EwRidge::new(EwRidgeCfg { decay, min_weight: 0.0, ridge: vec![1e-6], ..ewridge_cfg() }).unwrap())));
    add("rls", EnsembleBase::Rls(Box::new(Rls::new(RlsCfg { decay, min_weight: 0.0, ..rls_cfg() }).unwrap())));
    add("ftrl", EnsembleBase::Ftrl(Box::new(Ftrl::new(FtrlCfg { decay, min_weight: 0.0, loss: FtrlLoss::Squared, ..ftrl_cfg() }).unwrap())));
    for average in [false, true] {
        add("pa", EnsembleBase::Pa(Box::new(Pa::new(PaCfg { decay, min_weight: 0.0, average, standardize: true, ..pa_cfg() }).unwrap())));
    }
    let plain = SgdCfg { decay, min_weight: 0.0, standardize: true, target_spread: true, ..sgd_cfg() };
    for (name, cfg) in [
        ("sgd", plain.clone()),
        ("sgd adagrad l1", SgdCfg { schedule: LearningRate::AdaGrad, l1: 0.01, ..plain.clone() }),
        ("sgd optimal average", SgdCfg { schedule: LearningRate::Optimal, l2: 0.01, average: true, ..plain.clone() }),
        ("sgd eps", SgdCfg { loss: SgdLoss::EpsilonInsensitive { eps: 0.1 }, ..plain.clone() }),
        ("sgd quantile", SgdCfg { loss: SgdLoss::Quantile { tau: 0.3 }, ..plain }),
    ]
    .into_iter()
    .chain(sgd_huber_forms(decay))
    {
        add(name, EnsembleBase::Sgd(Box::new(Sgd::new(cfg).unwrap())));
    }
    for (name, cfg) in krls_forms(decay) {
        add(name, EnsembleBase::Krls(Box::new(Krls::new(cfg).unwrap())));
    }
    for b in more_regressors(decay) {
        add(b.kind(), b);
    }
    // The residual sketches with no refit before them.
    for loss in [RobustLoss::Huber { delta: 1.345 }, RobustLoss::Quantile { tau: 0.7 }] {
        let cfg = RobustCfg { decay, min_weight: 0.0, refit_rows: 0, huber_scale: HuberScale::Mad, ..robust_cfg(loss) };
        add("robust, no refit", EnsembleBase::Robust(Box::new(Robust::new(cfg).unwrap())));
    }
    if forever {
        for b in more_trees() {
            add(b.kind(), b);
        }
        add("hoeffding_tree_regressor", EnsembleBase::HoeffdingTreeRegressor(Box::new(HoeffdingTreeRegressor::new(hoeffding_tree_regressor_cfg()).unwrap())));
        add("hat_regressor", EnsembleBase::HatRegressor(Box::new(HatRegressor::new(hat_regressor_cfg()).unwrap())));
    }
    out
}

/// Every classifier base on two classes.
fn every_classifier() -> Vec<(String, EnsembleBase)> {
    let decay = Decay::Halflife(f64::INFINITY);
    let mut out = vec![
        EnsembleBase::EwClass(Box::new(EwClass::new(EwClassCfg { n_classes: 2, decay, min_weight: 0.0, ..ew_class_cfg() }).unwrap())),
        EnsembleBase::Sgd(Box::new(
            Sgd::new(SgdCfg { n_targets: 1, decay, min_weight: 0.0, loss: SgdLoss::Logistic, standardize: true, ..sgd_cfg() }).unwrap(),
        )),
        EnsembleBase::Ftrl(Box::new(Ftrl::new(FtrlCfg { n_targets: 1, decay, min_weight: 0.0, loss: FtrlLoss::Logistic, ..ftrl_cfg() }).unwrap())),
        EnsembleBase::HoeffdingTreeClassifier(Box::new(
            HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg { n_classes: 2, min_weight: 0.0, ..hoeffding_tree_classifier_cfg() }).unwrap(),
        )),
        EnsembleBase::HatClassifier(Box::new(HatClassifier::new(HatClassifierCfg { n_classes: 2, min_weight: 0.0, ..hat_classifier_cfg() }).unwrap())),
    ];
    out.extend(more_classifiers());
    out.into_iter().map(|b| (b.kind().to_string(), b)).collect()
}

/// The least cap `build` takes, or 4 MB for a base its rows size, which no
/// count at the build bounds and whose run is refused at its share.
fn least_cap_of<M>(base: &EnsembleBase, build: impl Fn(u64) -> Result<M, String>) -> u64 {
    if base.member_row_bytes().is_some() {
        return 4 << 20;
    }
    let (mut low, mut high) = (1u64, 4u64 << 20);
    while high - low > 1 {
        let mid = low + (high - low) / 2;
        if build(mid).is_ok() {
            high = mid;
        } else {
            low = mid;
        }
    }
    high
}

/// Whether `base` counts its state in packed numbers.
fn packed(base: &EnsembleBase) -> bool {
    use EnsembleBase as B;
    matches!(
        base,
        B::HoeffdingTreeClassifier(_)
            | B::HoeffdingTreeRegressor(_)
            | B::HatClassifier(_)
            | B::HatRegressor(_)
            | B::SgtClassifier(_)
            | B::SgtRegressor(_)
            | B::AmRules(_)
    )
}

/// Row `i`'s weight: 1 at first, `w`, then `w` over the range a weight may
/// take.
fn sized(i: usize, w: f64) -> f64 {
    match i {
        0..=20 => 1.0,
        200.. => w * 10f64.powi((i as i32 * 37) % 190 - 95),
        _ => w,
    }
}

/// A row to learn: its features, its targets and its weight.
type Fed = (Vec<f64>, Vec<Option<f64>>, f64);

/// `m` over `rows`: inside `cap` at every row, by its own count and in the
/// encoding the count is in, and loaded at every row as it stands. The
/// replacements it made are returned.
fn inside_and_loads<M: OnlineModel>(
    what: &str,
    packed: bool,
    mut m: M,
    cap: u64,
    rows: &[Fed],
) {
    for (row, (x, y, w)) in rows.iter().enumerate() {
        m.step(x, y, 1.0, *w);
        let (held, at) = m.held_state().unwrap();
        assert_eq!(at, cap, "{what} row {row}");
        let bytes = encoded(&m);
        // The trees and rules count packed numbers, 8 bytes each, and a
        // wrapper's settings in its 64 bytes of header; the rest count the
        // encoding itself.
        let bytes = if packed { (bytes - 700.min(bytes)) * 8 / 9 } else { bytes };
        assert!(bytes <= held && held <= cap, "{what} row {row}: {bytes} bytes, {held} held, of {cap}");
        let mut back = M::restore(&m.state()).unwrap_or_else(|e| panic!("{what} row {row}: {e:?}"));
        // As a bank does on a load: the spec's cap, which the state has.
        back.set_state_cap(Some(cap));
        // By its bytes: a sum not yet read is a NaN, equal to none.
        let save = |s: &State| rmp_serde::to_vec_named(s).unwrap();
        assert!(save(&back.state()) == save(&m.state()), "{what} row {row}: loads as another state");
    }
}

#[test]
#[ignore = "extended: a second or more: every base saved and loaded at each of 260 rows; tests/test_ensemble_base_state.py loads each at the default cap"]
fn a_regressor_wrapper_loads_at_every_row_at_its_least_cap() {
    let decays = [Decay::Halflife(f64::INFINITY), Decay::Halflife(200.0)];
    for (decay, (name, base)) in decays.into_iter().flat_map(|d| every_regressor(d).into_iter().map(move |b| (d, b))) {
        // Residuals over forty octaves, a level that turns half way, so the
        // sketches fill their bands and a detector fires; weights of 1, then
        // of every size, whose squares need a power of two of their own.
        let rows: Vec<_> = wide_rows(260)
            .into_iter()
            .enumerate()
            .map(|(i, (x, y, w))| {
                let y = if i < 130 { y } else { y + 5.0 };
                let y = [Some(y.abs().max(1e-3)), Some(1.0 + x[1].abs())];
                (own_x(&base, &x).to_vec(), y.to_vec(), sized(i, w))
            })
            .collect();
        for method in [BaggingMethod::Oza, BaggingMethod::Adwin, BaggingMethod::Leveraging(LeveragingRule::Bag)] {
            let build = |cap: u64| {
                BaggingRegressorModel::over(
                    OnlineBaggingRegressorCfg {
                        n_targets: 2,
                        n_models: 3,
                        method,
                        adwin_delta: 0.3,
                        decay,
                        max_state_bytes: Some(cap),
                        ..Default::default()
                    },
                    base.clone(),
                )
            };
            let cap = least_cap_of(&base, build);
            inside_and_loads(&format!("{name} {method:?} {decay:?}"), packed(&base), build(cap).unwrap(), cap, &rows);
        }
    }
}

#[test]
#[ignore = "extended: a second or more: every base saved and loaded at each of 260 rows; tests/test_ensemble_base_state.py loads each at the default cap"]
fn a_classifier_wrapper_loads_at_every_row_at_its_least_cap() {
    let rows: Vec<_> = turning_rows(260, 130)
        .into_iter()
        .enumerate()
        .map(|(i, (x, c, w))| (x.to_vec(), vec![Some(c)], sized(i, w)))
        .collect();
    let decay = Decay::Halflife(f64::INFINITY);
    for (name, base) in every_classifier() {
        for method in [BaggingMethod::Oza, BaggingMethod::Adwin, BaggingMethod::Leveraging(LeveragingRule::Me)] {
            let build = |cap: u64| {
                BaggingClassifierModel::over(
                    OnlineBaggingClassifierCfg {
                        n_models: 3,
                        method,
                        adwin_delta: 0.3,
                        decay,
                        max_state_bytes: Some(cap),
                        ..Default::default()
                    },
                    base.clone(),
                )
            };
            let cap = least_cap_of(&base, build);
            inside_and_loads(&format!("bagging {name} {method:?}"), packed(&base), build(cap).unwrap(), cap, &rows);
        }
        for method in [BoostingMethod::Oza, BoostingMethod::Adwin, BoostingMethod::Bole] {
            let build = |cap: u64| {
                BoostingClassifierModel::over(
                    OnlineBoostingClassifierCfg {
                        n_models: 3,
                        method,
                        adwin_delta: Some(0.3),
                        decay,
                        max_state_bytes: Some(cap),
                        ..Default::default()
                    },
                    base.clone(),
                )
            };
            let cap = least_cap_of(&base, build);
            inside_and_loads(&format!("boosting {name} {method:?}"), packed(&base), build(cap).unwrap(), cap, &rows);
        }
    }
}

/// The dictionary a share gives a `krls` base is the most atoms whose full
/// state fits it, on both sides of the count, and never above the default.
#[test]
fn a_krls_dictionary_is_the_most_its_share_holds() {
    let base = |atoms| {
        EnsembleBase::Krls(Box::new(
            Krls::new(KrlsCfg { max_atoms: Some(atoms), ..krls_cfg() }).unwrap(),
        ))
    };
    let least = base(1).member_reserved_bytes();
    let mut seen = std::collections::BTreeSet::new();
    for share in (0..200_000u64).step_by(997) {
        let atoms = base(7).default_atoms(share).unwrap();
        seen.insert(atoms);
        // The setting's own 9 bytes are the template's, outside the share.
        let fits = |a: usize| base(a).member_reserved_bytes() + 9 <= share;
        assert!(fits(atoms) || (atoms == 1 && share < least + 9), "{atoms} in {share}");
        assert!(atoms == 100 || !fits(atoms + 1), "{atoms} in {share}, and one more");
    }
    assert!(seen.contains(&1) && seen.contains(&100) && seen.len() > 50, "{seen:?}");
    let window = Krls::new(KrlsCfg {
        window_rows: Some(5),
        max_atoms: None,
        ald_threshold: None,
        decay: Decay::Halflife(f64::INFINITY),
        ..krls_cfg()
    });
    assert_eq!(EnsembleBase::Krls(Box::new(window.unwrap())).default_atoms(1 << 20), None);
}

/// A share that holds the observers of a few leaves puts the least promising
/// to sleep at a tree's grace tests. A load under the same cap ranks them no
/// sooner, so the stream goes on to the bit.
#[test]
fn a_load_under_the_same_cap_wakes_no_leaf() {
    let trees: Vec<_> = every_regressor(Decay::Halflife(f64::INFINITY))
        .into_iter()
        .filter(|(_, b)| packed(b))
        .collect();
    let rows: Vec<_> = wide_rows(300)
        .into_iter()
        .map(|(x, y, w)| (x.to_vec(), vec![Some(y), Some(1.0 + x[1])], 6.0 * w))
        .collect();
    for (name, base) in trees {
        for share in [2, 3, 4] {
            let build = |cap: u64| {
                BaggingRegressorModel::over(
                    OnlineBaggingRegressorCfg {
                        n_targets: 2,
                        n_models: 3,
                        max_state_bytes: Some(cap),
                        ..Default::default()
                    },
                    base.clone(),
                )
            };
            let cap = share * least_cap_of(&base, build);
            let what = format!("{name} at {share} times its least cap");
            inside_and_loads(&what, true, build(cap).unwrap(), cap, &rows);
        }
    }
}
