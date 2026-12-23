// A row learned late, in the members of an online wrapper and in the
// calibration of its pool (PLAN 890): the wrapper hands each member the row's
// age with its weight, so a member learns the row as the same model on its
// own does.

/// [`late_rows`] for a model that ages by `decay`.
fn late_rows_at(decay: Decay, weight: &dyn Fn(usize) -> f64) -> Vec<LateRow> {
    let mut rows = late_rows(weight);
    for r in &mut rows {
        r.age = r.age.map(|_| decay.factor(r.late_by));
        r.w = r.own * r.age.unwrap_or(1.0);
    }
    rows
}

/// A member's weight as it stands, its resampling counts in it.
fn member_weight(m: &EnsembleBase) -> f64 {
    let mut out = Step::default();
    m.member_predict_into(&[0.0; K], 0.0, &mut out);
    out.n_eff
}

/// `Σ λ^a k w / Σ λ^a` over what a member learned: each row's own time, its
/// own weight times its resampling count `k`, and whether it carried target
/// `j`.
fn members_mean(learned: &[(f64, f64, Vec<bool>)], newest: f64, j: usize) -> f64 {
    let of = |g: &dyn Fn(f64) -> f64| -> f64 {
        learned
            .iter()
            .filter(|(_, _, on)| on[j])
            .map(|(p, kw, _)| decay().factor(newest - p) * g(*kw))
            .sum()
    };
    of(&|kw| kw) / of(&|_| 1.0)
}

/// **A wrapper's member learns a late row as the model on its own does.**
/// Each member is held to a copy of itself stepped alone at the row's age, on
/// the counts its weight says it drew, byte for byte; and the mean weight it
/// saves under `mean` to its definition, where it saves one.
fn members_learn_late<M: OnlineModel>(
    what: &str,
    decay: Decay,
    mut wrapper: M,
    members: &dyn Fn(&M) -> &[EnsembleBase],
    target: &dyn Fn(f64) -> f64,
    mean: Option<&str>,
) {
    let rows = late_rows_at(decay, &scale_weight);
    let targets = wrapper.n_targets();
    let mut alone = members(&wrapper).to_vec();
    let n = alone.len();
    let (mut pending, mut learned) = (vec![0.0; n], vec![Vec::new(); n]);
    let (mut newest, mut skipped, mut repeated, mut late) = (0.0f64, 0, 0, 0);
    for r in &rows {
        let y: Vec<_> = r.y[..targets].iter().map(|y| y.map(target)).collect();
        let before: Vec<f64> = members(&wrapper).iter().map(member_weight).collect();
        if let Some(age) = r.age {
            wrapper.hold_row_age(age, r.late_by);
        }
        wrapper.step(&r.x, &y, r.d, r.w);
        if r.own > 0.0 {
            newest = newest.max(r.p);
        }
        for i in 0..n {
            pending[i] += r.d;
            let after = member_weight(&members(&wrapper)[i]);
            if r.own == 0.0 || after == before[i] {
                skipped += usize::from(r.own > 0.0);
                continue;
            }
            let k = ((after - decay.factor(pending[i]) * before[i]) / r.w).round();
            assert!(k >= 1.0, "{what}: member {i} drew {k}");
            repeated += usize::from(k > 1.0);
            late += usize::from(r.age.is_some());
            if let Some(age) = r.age {
                alone[i].member_hold_row_age(age, r.late_by);
            }
            let mut out = Step::default();
            alone[i].member_step_repeated_into(&r.x, &y, pending[i], r.w, k as u64, &mut out);
            pending[i] = 0.0;
            learned[i].push((r.p, k * r.own, y.iter().map(Option::is_some).collect()));
        }
    }
    assert!(
        skipped > 50 && repeated > 50 && late > 100,
        "{what}: {skipped} {repeated} {late}"
    );
    for (i, (alone, member)) in alone.iter().zip(members(&wrapper)).enumerate() {
        let bytes = rmp_serde::to_vec_named(member).unwrap();
        assert!(
            rmp_serde::to_vec_named(alone).unwrap() == bytes,
            "{what}: member {i} is not the model on its own"
        );
        let Some(key) = mean else { continue };
        let v = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
        let got = saved(&v, key);
        assert!(!got.is_empty(), "{what}: no {key}");
        for (j, got) in got.into_iter().enumerate() {
            near(got, members_mean(&learned[i], newest, j), what);
        }
    }
}

fn late_bag(base: EnsembleBase, decay: Decay) -> BaggingRegressorModel {
    BaggingRegressorModel::over(
        OnlineBaggingRegressorCfg {
            n_targets: base.member_n_targets(),
            n_models: 3,
            decay,
            max_state_bytes: Some(4 << 20),
            ..Default::default()
        },
        base,
    )
    .unwrap()
}

/// A `lasso` whose selection has a memory of its own, one penalty.
fn late_lasso(decay: Decay) -> Lasso {
    Lasso::new(LassoCfg {
        decay,
        lasso_path: vec![0.1],
        select_half_life: Some(3.0 * HALFLIFE),
        ..lasso_cfg()
    })
    .unwrap()
}

/// A member, the key of the mean weight it saves, and its targets' map.
type MemberCase<'a> = (EnsembleBase, &'a str, &'a dyn Fn(f64) -> f64);

#[test]
fn a_late_row_counts_as_one_row_in_a_bags_members() {
    let counts = |y: f64| y.abs().round();
    let bases: Vec<MemberCase<'_>> = vec![
        (
            EnsembleBase::Pa(Box::new(pa_scaled(PaMode::Pa1, true, false))),
            "own_size",
            &plain,
        ),
        (
            EnsembleBase::Sgd(Box::new(
                Sgd::new(SgdCfg {
                    standardize: true,
                    ..sgd_cfg()
                })
                .unwrap(),
            )),
            "own_size",
            &plain,
        ),
        (
            EnsembleBase::Ftrl(Box::new(Ftrl::new(ftrl_cfg()).unwrap())),
            "own_size",
            &plain,
        ),
        (
            EnsembleBase::EwRidge(Box::new(
                EwRidge::new(EwRidgeCfg {
                    ridge: vec![2.0],
                    ridge_scale: true,
                    target_gaps: rheon_core::TargetGaps::OwnRows,
                    ..ewridge_cfg()
                })
                .unwrap(),
            )),
            "own_size",
            &plain,
        ),
        (
            EnsembleBase::Glm(Box::new(Glm::new(glm_cfg()).unwrap())),
            "own_size",
            &counts,
        ),
    ];
    for (base, mean, target) in bases {
        let what = base.kind();
        members_learn_late(
            what,
            decay(),
            late_bag(base, decay()),
            &|m| m.inner().members(),
            target,
            Some(mean),
        );
    }
    // A memory of its own is aged over the row's clock units, which the
    // model's decay does not say where it decays nothing.
    for decay in [decay(), Decay::Halflife(f64::INFINITY)] {
        members_learn_late(
            "lasso",
            decay,
            late_bag(EnsembleBase::Lasso(Box::new(late_lasso(decay))), decay),
            &|m| m.inner().members(),
            &plain,
            None,
        );
    }
}

fn late_class(y: f64) -> f64 {
    f64::from(y > 0.6)
}

fn late_classifier() -> EnsembleBase {
    EnsembleBase::Ftrl(Box::new(
        Ftrl::new(FtrlCfg {
            n_targets: 1,
            loss: FtrlLoss::Logistic,
            ..ftrl_cfg()
        })
        .unwrap(),
    ))
}

fn late_class_bag() -> BaggingClassifierModel {
    BaggingClassifierModel::over(
        OnlineBaggingClassifierCfg {
            n_models: 3,
            decay: decay(),
            max_state_bytes: Some(4 << 20),
            ..Default::default()
        },
        late_classifier(),
    )
    .unwrap()
}

fn late_boost() -> BoostingClassifierModel {
    BoostingClassifierModel::over(
        OnlineBoostingClassifierCfg {
            n_models: 3,
            decay: decay(),
            max_state_bytes: Some(4 << 20),
            ..Default::default()
        },
        late_classifier(),
    )
    .unwrap()
}

#[test]
fn a_late_row_counts_as_one_row_in_a_classifying_wrappers_members() {
    members_learn_late(
        "bagging",
        decay(),
        late_class_bag(),
        &|m| m.inner().members(),
        &late_class,
        Some("own_size"),
    );
    members_learn_late(
        "boosting",
        decay(),
        late_boost(),
        &|m| m.inner().members(),
        &late_class,
        Some("own_size"),
    );
}

/// The pool's calibration reads a row's weight over the stream's typical
/// one, `W2 / W1` with `W1 = Σ λ^a w` and `W2 = Σ λ^a w²`, and counts its rows
/// as `N = Σ λ^a η`, `η = min(1, w W1 / W2)` as each was learned: a late row
/// is in all three at its own weight and age, and one row at weights of 1.
#[test]
fn a_late_row_counts_as_one_row_in_the_pools_calibration() {
    fn holds<M: OnlineModel>(what: &str, build: &dyn Fn() -> M) {
        for (unit, weight) in [(true, &(|_| 1.0) as &dyn Fn(usize) -> f64), (false, &scale_weight)]
        {
            let mut m = build();
            let mut learned: Vec<(f64, f64, f64)> = Vec::new();
            let mut newest = 0.0f64;
            for r in &late_rows(weight) {
                if let Some(age) = r.age {
                    m.hold_row_age(age, r.late_by);
                }
                let out = m.step(&r.x, &[r.y[0].map(late_class)], r.d, r.w);
                if r.own > 0.0 {
                    newest = newest.max(r.p);
                }
                if r.own > 0.0 && out.pred[1].is_finite() {
                    learned.push((r.p, r.own, 0.0));
                    let w1 = decayed_over(&learned, newest, &|(_, w, _)| w);
                    let w2 = decayed_over(&learned, newest, &|(_, w, _)| w * w);
                    learned.last_mut().unwrap().2 = (r.own * w1 / w2).min(1.0);
                }
            }
            assert!(learned.len() > 150, "{what}");
            let v = state_value(&m);
            let cal = part(&v, "pool_calibrator").expect(what);
            near(one(cal, "w1"), decayed_over(&learned, newest, &|(_, w, _)| w), what);
            near(one(cal, "w2"), decayed_over(&learned, newest, &|(_, w, _)| w * w), what);
            near(one(cal, "n"), decayed_over(&learned, newest, &|(_, _, eta)| eta), what);
            if unit {
                near(one(cal, "n"), decayed_over(&learned, newest, &|_| 1.0), what);
            }
        }
    }
    holds("bagging", &late_class_bag);
    holds("boosting", &late_boost);
}

/// `Σ λ^a g(row)` over rows given as `(own time, own weight, η)`.
fn decayed_over(
    rows: &[(f64, f64, f64)],
    newest: f64,
    g: &dyn Fn((f64, f64, f64)) -> f64,
) -> f64 {
    rows.iter()
        .map(|r| decay().factor(newest - r.0) * g(*r))
        .sum()
}

/// The age is the next step's alone in a wrapper, and in a `lasso` with a
/// memory of its own, whatever that step does with the row.
#[test]
fn a_held_age_reaches_no_later_row_of_a_wrapper_or_a_lasso() {
    fn holds<M: OnlineModel>(what: &str, build: &dyn Fn() -> M, target: &dyn Fn(f64) -> f64) {
        let rows = late_rows(&scale_weight);
        let targets = build().n_targets();
        let y_of = |r: &LateRow| -> Vec<_> { r.y[..targets].iter().map(|y| y.map(target)).collect() };
        let bad = vec![f64::NAN; K];
        let (full, none) = (y_of(&rows[0]), vec![None; targets]);
        let spent: [Handed<'_>; 4] = [
            ("refused", &bad, &full, 0.5),
            ("weightless", &rows[0].x, &full, 0.0),
            ("weight not a number", &rows[0].x, &full, f64::NAN),
            ("no target", &rows[0].x, &none, 0.5),
        ];
        for (how, x, y, w) in spent {
            let run = |hold: bool| {
                let mut m = build();
                for (i, r) in rows.iter().filter(|r| r.age.is_none()).enumerate() {
                    if i == 40 {
                        if hold {
                            m.hold_row_age(0.5, HALFLIFE);
                        }
                        m.step(x, y, 0.0, w);
                    }
                    m.step(&r.x, &y_of(r), r.d, r.own);
                }
                rmp_serde::to_vec_named(&m.state()).unwrap()
            };
            assert!(run(true) == run(false), "{what}: the age of a row that was {how}");
        }
    }
    let base = || EnsembleBase::Lasso(Box::new(late_lasso(decay())));
    holds("lasso", &|| late_lasso(decay()), &plain);
    holds("bagging_regressor", &|| late_bag(base(), decay()), &plain);
    holds("bagging_classifier", &late_class_bag, &late_class);
    holds("boosting_classifier", &late_boost, &late_class);
}
