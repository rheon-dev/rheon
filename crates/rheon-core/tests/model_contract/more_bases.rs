// The bases of PLAN 826 as members of a wrapper: `lasso`, `glm`, `huber`,
// `quantile`, `expectile`, `isotonic`, `sgt_classifier`, `sgt_regressor` and
// `amrules`. The refits of the first rows are inside the wrapper's cap, and
// a fit the rows size is held to its member's share.

/// Every regressor base of the task, two targets of two features (one for
/// `isotonic`), at the members' `min_weight` 0; a refit where the model has
/// one, run within the rows of [`ensemble_rows`].
fn more_regressors(decay: Decay) -> Vec<EnsembleBase> {
    let refit = |loss| RobustCfg {
        decay,
        min_weight: 0.0,
        refit_rows: 60,
        huber_scale: HuberScale::Mad,
        ..robust_cfg(loss)
    };
    vec![
        EnsembleBase::Lasso(Box::new(
            Lasso::new(LassoCfg {
                n_targets: 2,
                decay,
                min_weight: 0.0,
                lasso_path: vec![0.01],
                ..lasso_cfg()
            })
            .unwrap(),
        )),
        EnsembleBase::Glm(Box::new(
            Glm::new(GlmCfg {
                decay,
                min_weight: 0.0,
                refit_rows: 60,
                ..glm_cfg()
            })
            .unwrap(),
        )),
        EnsembleBase::Robust(Box::new(
            Robust::new(refit(RobustLoss::Huber { delta: 1.345 })).unwrap(),
        )),
        EnsembleBase::Robust(Box::new(
            Robust::new(refit(RobustLoss::Quantile { tau: 0.7 })).unwrap(),
        )),
        EnsembleBase::Expectile(Box::new(
            Expectile::new(ExpectileCfg {
                decay,
                min_weight: 0.0,
                refit_rows: 60,
                ..expectile_cfg()
            })
            .unwrap(),
        )),
        EnsembleBase::Isotonic(Box::new(
            Isotonic::new(IsotonicCfg {
                decay,
                ..isotonic_cfg()
            })
            .unwrap(),
        )),
    ]
}

/// The bases that decay nothing.
fn more_trees() -> Vec<EnsembleBase> {
    vec![
        EnsembleBase::SgtRegressor(Box::new(
            SgtRegressor::new(SgtRegressorCfg {
                min_weight: 0.0,
                ..sgt_regressor_cfg()
            })
            .unwrap(),
        )),
        EnsembleBase::AmRules(Box::new(
            AmRules::new(AmRulesCfg {
                min_weight: 0.0,
                ..amrules_cfg()
            })
            .unwrap(),
        )),
    ]
}

fn more_classifiers() -> Vec<EnsembleBase> {
    vec![
        EnsembleBase::SgtClassifier(Box::new(
            SgtClassifier::new(SgtClassifierCfg {
                min_weight: 0.0,
                ..sgt_classifier_cfg()
            })
            .unwrap(),
        )),
        EnsembleBase::Glm(Box::new(
            Glm::new(GlmCfg {
                n_targets: 1,
                decay: Decay::Halflife(f64::INFINITY),
                family: GlmFamily::Binomial,
                link: GlmLink::Logit,
                min_weight: 0.0,
                refit_rows: 60,
                ..glm_cfg()
            })
            .unwrap(),
        )),
    ]
}

/// [`ensemble_rows`] as a bank hands them on a clock of rows: a row of
/// weight 0 moves no clock (hard rule 9), which `expectile` also takes off
/// by itself where the others are handed it.
fn counted_rows(n: usize) -> Vec<(Vec<f64>, Option<f64>, f64, f64)> {
    let mut rows = ensemble_rows(n);
    for r in &mut rows {
        if r.3 == 0.0 {
            r.2 = 0.0;
        }
    }
    rows
}

/// A lone member, stepped as a model is, and its `n_eff` and prediction.
fn lone_step(m: &mut EnsembleBase, x: &[f64], y: &[Option<f64>], d: f64, w: f64) -> Step {
    let mut out = Step::default();
    m.member_step_into(x, y, d, w, &mut out);
    out
}

/// A base's own columns of a row: the first alone for `isotonic`.
fn own_x<'a>(m: &EnsembleBase, x: &'a [f64]) -> &'a [f64] {
    &x[..m.member_n_features()]
}

/// Rule 8 for the new bases: the wrapper's `weight_sum` is the base's own
/// on the same rows, to the bit ([`a_wrappers_weight_sum_is_its_bases_own`]).
#[test]
fn a_wrappers_weight_sum_is_its_new_bases_own() {
    let own = |base: &EnsembleBase, label: &dyn Fn(Option<f64>) -> Vec<Option<f64>>| -> Vec<f64> {
        let mut m = base.clone();
        counted_rows(400)
            .into_iter()
            .map(|(x, y, d, w)| lone_step(&mut m, own_x(base, &x), &label(y), d, w).n_eff)
            .collect()
    };
    let pair = |y: Option<f64>| vec![y, y];
    for decay in [Decay::Halflife(f64::INFINITY), Decay::Halflife(10.0), Decay::Lam(0.97)] {
        let mut bases = more_regressors(decay);
        if decay == Decay::Halflife(f64::INFINITY) {
            bases.extend(more_trees());
        }
        for base in bases {
            let alone = own(&base, &pair);
            for method in [BaggingMethod::Oza, BaggingMethod::Adwin] {
                let mut bag = BaggingRegressorModel::over(
                    OnlineBaggingRegressorCfg {
                        n_targets: 2,
                        n_models: 3,
                        method,
                        decay,
                        max_state_bytes: Some(4 << 20),
                        ..Default::default()
                    },
                    base.clone(),
                )
                .unwrap();
                let got: Vec<f64> = counted_rows(400)
                    .into_iter()
                    .map(|(x, y, d, w)| bag.step(own_x(&base, &x), &pair(y), d, w).n_eff)
                    .collect();
                same_n_eff_bits(&got, &alone, &format!("{} {method:?} {decay:?}", base.kind()));
            }
        }
    }
    let class = |y: Option<f64>| vec![y.map(|c| c.min(1.0))];
    fn counted<M: OnlineModel>(mut m: M) -> Vec<f64> {
        counted_rows(400)
            .into_iter()
            .map(|(x, y, d, w)| m.step(&x, &[y.map(|c| c.min(1.0))], d, w).n_eff)
            .collect()
    }
    for base in more_classifiers() {
        let alone = own(&base, &class);
        let bag = BaggingClassifierModel::over(
            OnlineBaggingClassifierCfg {
                n_models: 3,
                max_state_bytes: Some(4 << 20),
                ..Default::default()
            },
            base.clone(),
        )
        .unwrap();
        same_n_eff_bits(&counted(bag), &alone, base.kind());
        let boost = BoostingClassifierModel::over(
            OnlineBoostingClassifierCfg {
                n_models: 3,
                max_state_bytes: Some(4 << 20),
                ..Default::default()
            },
            base.clone(),
        )
        .unwrap();
        same_n_eff_bits(&counted(boost), &alone, base.kind());
    }
}

/// The stated aggregation: a wrapper's prediction is the mean (or the
/// median) of the lone models', each run apart on the counts the wrapper's
/// lane gives, on the steps between its own rows; the members are those
/// models to the bit. For `quantile` and `expectile` that is the mean of the
/// members' levels, not a level of their pooled distribution.
#[test]
fn a_bag_of_the_new_regressors_is_their_mean_or_median() {
    let decay = Decay::Halflife(80.0);
    for base in more_regressors(decay)
        .into_iter()
        .map(|b| (b, decay))
        .chain(more_trees().into_iter().map(|b| (b, Decay::Halflife(f64::INFINITY))))
    {
        let (base, decay) = base;
        for aggregation in [EnsembleAggregation::Mean, EnsembleAggregation::Median] {
            let mut bag = BaggingRegressorModel::over(
                OnlineBaggingRegressorCfg {
                    n_targets: 2,
                    n_models: 4,
                    aggregation,
                    decay,
                    seed: 8,
                    group_id: 4,
                    slot_id: 6,
                    max_state_bytes: Some(4 << 20),
                    ..Default::default()
                },
                base.clone(),
            )
            .unwrap();
            let mut alone = bag.inner().members().to_vec();
            let lane = DrawStream::new(8, 4, 6);
            let (mut owed, mut n, mut read) = (vec![0.0; 4], 0u64, 0usize);
            for (row, (x, y, d, w)) in ensemble_rows(500).into_iter().enumerate() {
                let y = [y.map(|c| c + 0.5 * x[0] + 1.0), y.map(|c| 3.0 - c)];
                let x = own_x(&base, &x);
                let got = bag.step(x, &y, d, w).pred;
                let mut each = [Vec::new(), Vec::new()];
                for (m, owed) in alone.iter().zip(&owed) {
                    let mut out = Step::default();
                    m.member_predict_into(x, owed + d, &mut out);
                    for (t, v) in out.pred.iter().enumerate() {
                        if v.is_finite() {
                            each[t].push(*v);
                        }
                    }
                }
                for (t, v) in each.iter_mut().enumerate() {
                    v.sort_by(f64::total_cmp);
                    let h = v.len() / 2;
                    let want = match (v.len(), aggregation) {
                        (0, _) => f64::NAN,
                        (_, EnsembleAggregation::Mean) => v.iter().sum::<f64>() / v.len() as f64,
                        (l, EnsembleAggregation::Median) if l % 2 == 1 => v[h],
                        _ => 0.5 * (v[h - 1] + v[h]),
                    };
                    let what = format!("{} {aggregation:?} row {row} target {t}", base.kind());
                    assert_eq!(got[t].is_nan(), want.is_nan(), "{what}: {} for {want}", got[t]);
                    if want.is_finite() {
                        assert!((got[t] - want).abs() <= 1e-12 * want.abs().max(1.0), "{what}");
                        read += 1;
                    }
                }
                // A row that teaches nothing takes no draw; its step is the
                // members' at their next update.
                if w == 0.0 || y[0].is_none() {
                    owed.iter_mut().for_each(|o| *o += d);
                    continue;
                }
                let mut reader = lane.reader(LANE_ENSEMBLE_DRAW, n, 0);
                n += 1;
                for (m, owed) in alone.iter_mut().zip(&mut owed) {
                    *owed += d;
                    let k = reader.next_poisson(1.0);
                    if k > 0 {
                        lone_step(m, x, &y, *owed, w * k as f64);
                        *owed = 0.0;
                    }
                }
                for (i, (a, m)) in alone.iter().zip(bag.inner().members()).enumerate() {
                    assert!(a == m, "{} row {row}: member {i}", base.kind());
                }
            }
            assert!(read > 900, "{}: {read} predictions compared", base.kind());
        }
    }
}

/// Residuals over forty octaves, so a sketch fills its band; two features.
fn wide_rows(n: usize) -> Vec<([f64; 2], f64, f64)> {
    turning_rows(n, n)
        .into_iter()
        .enumerate()
        .map(|(i, (x, c, w))| {
            let size = 2f64.powi((i * 7 % 41) as i32 - 20);
            (x, 1.0 + x[0] + (c - 0.5) * size, w)
        })
        .collect()
}

/// The state's bytes in the compact encoding, the one a cap counts.
fn encoded(m: &impl OnlineModel) -> u64 {
    rmp_serde::to_vec(&m.state()).unwrap().len() as u64
}

/// The bases with a refit of their first rows hold its buffer inside the
/// wrapper's cap: the least cap a wrapper is built under holds its state at
/// every row, while the buffers fill, once they are given back, and where a
/// drift puts a fresh copy in a member's place; one byte less is refused,
/// at the build and on a set cap.
#[test]
fn a_refits_buffer_is_inside_the_wrappers_cap() {
    for base in more_regressors(Decay::Halflife(500.0)).into_iter().filter(|b| b.member_refit_bytes() > 0) {
        let kind = base.kind();
        for method in [BaggingMethod::Oza, BaggingMethod::Adwin] {
            let build = |cap: u64| {
                BaggingRegressorModel::over(
                    OnlineBaggingRegressorCfg {
                        n_targets: 2,
                        n_models: 3,
                        method,
                        adwin_delta: 0.3,
                        decay: Decay::Halflife(500.0),
                        max_state_bytes: Some(cap),
                        ..Default::default()
                    },
                    base.clone(),
                )
            };
            // The least cap that builds.
            let (mut low, mut high) = (1u64, 1u64 << 22);
            while high - low > 1 {
                let mid = low + (high - low) / 2;
                if build(mid).is_ok() {
                    high = mid;
                } else {
                    low = mid;
                }
            }
            let mut bag = build(high).unwrap();
            assert!(build(high - 1).unwrap_err().contains(&high.to_string()), "{kind}: names its least cap");
            assert_eq!(bag.held_state(), Some((high, high)), "{kind} {method:?}: at its cap as built");
            let mut small = bag.clone();
            small.set_state_cap(Some(high - 1));
            assert_eq!(small.held_state(), Some((high, high - 1)), "{kind} {method:?}: past a smaller cap");
            let (mut most, mut settled) = (0, 0);
            for (row, (x, y, w)) in wide_rows(1_500).into_iter().enumerate() {
                let y = [Some(y.abs().max(1e-3)), Some(1.0 + x[1].abs())];
                bag.step(&x, &y, 1.0, w);
                if row % 20 == 0 || row < 80 {
                    let (held, _) = bag.held_state().unwrap();
                    assert!(held <= high, "{kind} {method:?} row {row}: {held} of {high}");
                    let bytes = encoded(&bag);
                    assert!(bytes <= held, "{kind} {method:?} row {row}: {bytes} bytes in {held}");
                    most = most.max(bytes);
                    settled = held;
                }
            }
            let waits = bag.inner().members().iter().any(|m| m.member_refit_waits());
            assert!(!waits, "{kind}: every refit ran");
            match method {
                BaggingMethod::Oza => assert!(settled < high, "{kind}: the buffers given back"),
                _ => assert_eq!(settled, high, "{kind}: a fresh copy may refit at any row"),
            }
            assert!(most > high / 8, "{kind}: the buffers filled ({most} of {high})");
        }
    }
}

/// A base's refit room fits a member's share, on both sides of the share
/// that holds none: the state a room makes is counted inside the share.
#[test]
fn a_refits_room_fits_a_members_share() {
    let adaptive = |cap: u64| {
        let robust = |loss| {
            let mut m = Robust::new(RobustCfg {
                min_weight: 0.0,
                huber_scale: HuberScale::Mad,
                max_state_bytes: Some(cap),
                refit_rows: adaptive_refit_cap_rows(K, 2, true, cap),
                ..robust_cfg(loss)
            })?;
            m.adapt_refit();
            Ok::<_, String>(EnsembleBase::Robust(Box::new(m)))
        };
        vec![
            Glm::new(GlmCfg {
                min_weight: 0.0,
                refit_rows: 0,
                adaptive_refit: default_glm_adaptive_refit(K, 2, true, cap),
                max_state_bytes: Some(cap),
                ..glm_cfg()
            })
            .map(|m| EnsembleBase::Glm(Box::new(m))),
            robust(RobustLoss::Huber { delta: 1.345 }),
            Expectile::new(ExpectileCfg {
                min_weight: 0.0,
                refit_rows: 0,
                adaptive_refit: default_expectile_adaptive_refit(K, 2, true, false, cap, 0.8, 1e-6),
                max_state_bytes: Some(cap),
                ..expectile_cfg()
            })
            .map(|m| EnsembleBase::Expectile(Box::new(m))),
        ]
    };
    for i in 0..3 {
        let whole = adaptive(256 << 10).swap_remove(i).unwrap();
        // The bytes with no room at all, then shares either side.
        for share in [24_000u64, 40_000, 100_000, 256 << 10] {
            let cap = whole.refit_room(share).unwrap();
            let fitted = adaptive(cap).swap_remove(i).unwrap();
            let full = fitted.member_refit_bytes();
            assert!(full <= share, "{} at {share}: {full}", whole.kind());
            assert!(full > share / 2, "{} at {share}: {full} uses the share", whole.kind());
        }
        assert!(whole.member_refit_bytes() > 256 << 10, "{}: a group's room alone", whole.kind());
    }
}

/// `isotonic` keeps a point a distinct `x`, so its rows size it: a member
/// past its share stops, and the wrapper says so as the base alone does --
/// warned once past half, over the cap from the row that passes it, and its
/// held bytes past the cap from that row on and no earlier.
#[test]
fn a_wrapper_over_a_fit_its_rows_size_says_when_a_member_is_full() {
    let build = |cap: u64| {
        BaggingRegressorModel::over(
            OnlineBaggingRegressorCfg {
                n_targets: 1,
                n_models: 3,
                max_state_bytes: Some(cap),
                ..Default::default()
            },
            EnsembleBase::Isotonic(Box::new(
                Isotonic::new(IsotonicCfg {
                    n_targets: 1,
                    decay: Decay::Halflife(f64::INFINITY),
                    ..isotonic_cfg()
                })
                .unwrap(),
            )),
        )
        .unwrap()
    };
    let mut bag = build(24_000);
    let row_bytes = bag.state_row_bytes().unwrap();
    let (mut warned, mut full) = (0, None);
    let mut before = bag.held_state().unwrap().0;
    for i in 0..4_000u32 {
        let x = f64::from(i.wrapping_mul(2_654_435_761) >> 8) / 1e6;
        bag.step(&[x], &[Some(x + f64::from(i % 5))], 1.0, 1.0);
        let (held, cap) = bag.held_state().unwrap();
        assert!(held <= before + row_bytes, "row {i}: a row adds at most {row_bytes}");
        before = held;
        if let Some((bytes, cap)) = bag.take_state_warning() {
            warned += 1;
            assert!(full.is_none() && bytes <= cap && bag.state_warned());
        }
        match bag.state_over_cap() {
            Some((bytes, c)) => {
                assert!(bytes > c && c == cap, "row {i}: {bytes} of {c}");
                full = full.or(Some(i));
            }
            None => assert!(full.is_none() && held <= cap, "row {i}"),
        }
    }
    assert_eq!(warned, 1, "said once");
    assert!(full.is_some_and(|i| i > 100), "a member filled: {full:?}");
    // The same rows under a cap that holds them: neither, and the encoded
    // state inside what is held.
    let mut wide = build(1 << 20);
    for i in 0..1_000u32 {
        let x = f64::from(i.wrapping_mul(2_654_435_761) >> 8) / 1e6;
        wide.step(&[x], &[Some(x)], 1.0, 1.0);
    }
    assert!(wide.state_over_cap().is_none() && wide.take_state_warning().is_none());
    assert!(encoded(&wide) <= wide.held_state().unwrap().0);
    // A base whose settings fix its state says none of it.
    let mut fixed = online_bagging_regressor_model();
    assert!(fixed.state_row_bytes().is_none() && fixed.take_state_warning().is_none());
}
