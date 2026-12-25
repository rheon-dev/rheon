// ---------------------------------------------------------------------------
// The default `min_weight` floor reads Kish's size (PLAN 753).
// ---------------------------------------------------------------------------

/// Which rows a model's Kish size counts: each target's own rows (a row
/// that carries the target), the rows that carry every target (`rls`),
/// every row (the clustering models, `ew_cov`), or the rows that carry the
/// label (`ew_class`).
#[derive(Clone, Copy, PartialEq)]
enum KishRows {
    PerTarget,
    /// Each target's own rows, from where it last started again: `glm`
    /// starts a target again on a row that teaches it once its rows, aged
    /// by the row's decay, weigh less than one of their own (`λ Σλᵃ < 1`
    /// in rows), so its fit, and its size, are of the rows since.
    PerTargetSinceRestart,
    AllTargets,
    Every,
}

/// One row of the floor's streams: features, targets, the clock's step and
/// the weight.
type KishRow = (Vec<f64>, Vec<Option<f64>>, f64, f64);

/// A stream of uneven weights -- 0 (rule 9), small, large -- with targets
/// that go missing and a long gap, each target from `y_of`.
fn kish_stream(targets: usize, y_of: fn(&[f64], usize) -> f64, scale: f64) -> Vec<KishRow> {
    let mut s = 20261215u64;
    (0..160)
        .map(|i| {
            let x: Vec<f64> = (0..K).map(|_| lcg(&mut s)).collect();
            let y = (0..targets)
                .map(|j| (lcg(&mut s) > -0.6).then(|| y_of(&x, j)))
                .collect();
            let u = lcg(&mut s);
            let w = if u < -0.85 {
                0.0
            } else if u < -0.4 {
                0.3
            } else if u > 0.8 {
                4.5
            } else {
                1.0
            };
            let d = match i {
                0 => 0.0,
                90 => 6.0 * HALFLIFE,
                _ => 1.0,
            };
            (x, y, d, w * scale)
        })
        .collect()
}

fn kish_line(x: &[f64], j: usize) -> f64 {
    0.5 * (j as f64 + 1.0) + x[0] - 0.5 * x[1]
}

fn kish_count(x: &[f64], j: usize) -> f64 {
    (3.0 * (kish_line(x, j)).abs()).floor()
}

fn kish_label(x: &[f64], _: usize) -> f64 {
    f64::from(x[0] > 0.0)
}

/// Each model's Kish size before each row, as the floor reads it
/// ([`OnlineModel::target_kish_into`]), on `rows`; and the step's
/// predictions.
fn kish_run<M: OnlineModel>(m: &mut M, rows: &[KishRow]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let (mut sizes, mut preds) = (Vec::new(), Vec::new());
    let mut t = 0.0;
    let mut step = Step::default();
    for (x, y, d, w) in rows {
        t += d;
        m.stamp_next(Stamp::Raw(t, 0.0));
        let mut size = Vec::new();
        assert!(m.target_kish_into(&mut size), "the floor reads Kish's size");
        m.step_into(x, y, *d, *w, &mut step);
        assert_eq!(step.target_kish, size, "the step reports the size it read");
        sizes.push(size);
        preds.push(step.pred.clone());
    }
    (sizes, preds)
}

/// Kish's size `(Σλᵃw)² / Σλ²ᵃw²` of the rows each tracker counts, by the
/// recursion `W ← λW + w`, `Q ← λ²Q + w²`, with a row of weight 0 in no
/// clock: its step is carried to the next row of weight (rule 9).
fn kish_reference(rows: &[KishRow], trackers: usize, which: KishRows) -> Vec<Vec<f64>> {
    let (mut w_sum, mut q_sum) = (vec![0.0; trackers], vec![0.0; trackers]);
    let (mut count, mut gapped) = (vec![0.0; trackers], vec![false; trackers]);
    let mut carry = 0.0;
    let mut out = Vec::new();
    for (_, y, d, w) in rows {
        out.push(
            w_sum
                .iter()
                .zip(&q_sum)
                .map(|(&w, &q)| if q > 0.0 { w * w / q } else { 0.0 })
                .collect::<Vec<f64>>(),
        );
        if *w <= 0.0 {
            carry += d;
            continue;
        }
        let lam = 0.5f64.powf((carry + d) / HALFLIFE);
        carry = 0.0;
        let all = y.iter().all(Option::is_some);
        for j in 0..trackers {
            let counts = match which {
                KishRows::PerTarget | KishRows::PerTargetSinceRestart => y[j].is_some(),
                KishRows::AllTargets => all,
                KishRows::Every => true,
            };
            let add = if counts { *w } else { 0.0 };
            // `glm` reads the line only once a target's start is over (its
            // level found, its refit run), which on this stream is long
            // before its one gap; at the start's own rows (the second row
            // holds one row aged a step) it is not read. So here: on the
            // target's first row since the gap.
            gapped[j] |= lam < 0.5;
            if which == KishRows::PerTargetSinceRestart
                && counts
                && gapped[j]
                && lam * count[j] < 1.0
            {
                (w_sum[j], q_sum[j], count[j]) = (0.0, 0.0, 0.0);
            }
            gapped[j] &= !counts;
            count[j] = lam * count[j] + if counts { 1.0 } else { 0.0 };
            w_sum[j] = lam * w_sum[j] + add;
            q_sum[j] = lam * lam * q_sum[j] + add * add;
        }
    }
    out
}

/// The floor's contract on one model: its sizes are the recursion's
/// (where `which` names one), are the same at every scale of the weights,
/// continue through a saved state, and with unit weights and no decay the
/// model reads exactly as it does with the floor on the weight.
fn kish_floor_holds<M: OnlineModel>(
    build: impl Fn(Decay) -> M,
    targets: usize,
    y_of: fn(&[f64], usize) -> f64,
    which: Option<KishRows>,
) {
    let on = |decay: Decay| {
        let mut m = build(decay);
        assert!(!m.min_weight_kish(), "the floor reads the weight unless told");
        m.set_min_weight_kish(true);
        assert!(m.min_weight_kish());
        m
    };
    let kind = build(decay()).state().model.kind();
    let rows = kish_stream(targets, y_of, 1.0);
    let (sizes, _) = kish_run(&mut on(decay()), &rows);
    if let Some(which) = which {
        let want = kish_reference(&rows, sizes[0].len(), which);
        for (i, (got, want)) in sizes.iter().zip(&want).enumerate() {
            for (g, w) in got.iter().zip(want) {
                assert!(
                    (g - w).abs() <= 1e-12 * w.max(1.0),
                    "{kind}: row {i}: Kish's size {g}, the recursion's {w}"
                );
            }
        }
    }
    // Kish's size does not move when every weight is multiplied by one
    // constant, so the floor opens on the same rows: the model withholds
    // (a NaN) on the same rows and slots at every scale, where its own
    // step reads the floor.
    let (_, preds) = kish_run(&mut on(decay()), &rows);
    for scale in [1e-3, 1e3] {
        let (scaled, scaled_preds) =
            kish_run(&mut on(decay()), &kish_stream(targets, y_of, scale));
        // `glm`'s identification gate reads the weights as precisions, so
        // its unit still moves that gate (not the floor).
        for (i, (a, b)) in preds.iter().zip(&scaled_preds).enumerate() {
            let nan = |p: &[f64]| p.iter().map(|v| v.is_nan()).collect::<Vec<_>>();
            if kind != "glm" {
                assert_eq!(nan(a), nan(b), "{kind}: row {i}: weights times {scale} withhold otherwise");
            }
        }
        for (i, (a, b)) in sizes.iter().zip(&scaled).enumerate() {
            for (a, b) in a.iter().zip(b) {
                assert!(
                    (a - b).abs() <= 1e-9 * a.max(1.0),
                    "{kind}: row {i}: weights times {scale} read {b}, not {a}"
                );
            }
        }
    }
    // A saved state goes on: the sums travel with it, and the floor is set
    // again on the loaded model as the bank sets it.
    let mut m = on(decay());
    kish_run(&mut m, &rows[..70]);
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    let mut back = M::restore(&rheon_testkit::decode_state(&bytes).unwrap()).unwrap();
    back.set_min_weight_kish(true);
    let (a, pa) = kish_run(&mut m, &rows[70..]);
    let (b, pb) = kish_run(&mut back, &rows[70..]);
    assert_eq!(a, b, "{kind}: the sizes go on through a saved state");
    assert!(
        pa.iter().flatten().zip(pb.iter().flatten()).all(|(x, y)| x.to_bits() == y.to_bits()),
        "{kind}: the predictions go on through a saved state"
    );
    // Unit weights and no decay: Kish's size is the weight, the count of
    // rows, so the floor opens on the row it always did and every output is
    // the same to the bit, rows of weight 0 among them. Turned on midway,
    // from the weight held (a state saved before the floor read Kish's
    // size), it reads the same again.
    let flat = Decay::Halflife(f64::INFINITY);
    let unit: Vec<KishRow> = kish_stream(targets, y_of, 1.0)
        .into_iter()
        .map(|(x, y, d, w)| (x, y, d, if w > 0.0 { 1.0 } else { 0.0 }))
        .collect();
    let preds_of = |m: &mut M, rows: &[KishRow], from: f64| {
        let mut t = from;
        rows.iter()
            .map(|(x, y, d, w)| {
                t += d;
                m.stamp_next(Stamp::Raw(t, 0.0));
                m.step(x, y, *d, *w).pred
            })
            .collect::<Vec<_>>()
    };
    let mut weight = build(flat);
    let mut kish = on(flat);
    let mut late = build(flat);
    let want = preds_of(&mut weight, &unit, 0.0);
    let got = preds_of(&mut kish, &unit, 0.0);
    let t40: f64 = unit[..40].iter().map(|r| r.2).sum();
    let mut early = preds_of(&mut late, &unit[..40], 0.0);
    late.set_min_weight_kish(true);
    early.extend(preds_of(&mut late, &unit[40..], t40));
    for (i, ((w, g), e)) in want.iter().zip(&got).zip(&early).enumerate() {
        let same = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        assert!(same(w, g), "{kind}: row {i}: unit weights read {g:?}, not {w:?}");
        assert!(same(w, e), "{kind}: row {i}: turned on midway, {e:?}, not {w:?}");
    }
    assert!(
        want.iter().all(Vec::is_empty)
            || (want.iter().flatten().any(|v| v.is_nan())
                && want.iter().flatten().any(|v| !v.is_nan())),
        "{kind}: the stream crosses the floor"
    );
}

#[test]
fn the_default_floor_reads_kish_size_pa() {
    let build = |decay| Pa::new(PaCfg { decay, ..pa_cfg() }).unwrap();
    kish_floor_holds(build, 2, kish_line, Some(KishRows::PerTarget));
}

#[test]
fn the_default_floor_reads_kish_size_ftrl() {
    let build = |decay| Ftrl::new(FtrlCfg { decay, ..ftrl_cfg() }).unwrap();
    kish_floor_holds(build, 2, kish_line, Some(KishRows::PerTarget));
}

#[test]
fn the_default_floor_reads_kish_size_sgd() {
    let build = |decay| Sgd::new(SgdCfg { decay, ..sgd_cfg() }).unwrap();
    kish_floor_holds(build, 2, kish_line, Some(KishRows::PerTarget));
}

#[test]
fn the_default_floor_reads_kish_size_glm() {
    let build = |decay| Glm::new(GlmCfg { decay, ..glm_cfg() }).unwrap();
    kish_floor_holds(build, 2, kish_count, Some(KishRows::PerTargetSinceRestart));
}

#[test]
fn the_default_floor_reads_kish_size_expectile() {
    let build = |decay| Expectile::new(ExpectileCfg { decay, ..expectile_cfg() }).unwrap();
    kish_floor_holds(build, 2, kish_line, Some(KishRows::PerTarget));
}

#[test]
fn the_default_floor_reads_kish_size_kalman() {
    let build = |decay| Kalman::new(KalmanCfg { decay, ..kalman_cfg() }).unwrap();
    kish_floor_holds(build, 2, kish_line, Some(KishRows::PerTarget));
}

#[test]
fn the_default_floor_reads_kish_size_rls() {
    let build = |decay| Rls::new(RlsCfg { decay, ..rls_cfg() }).unwrap();
    kish_floor_holds(build, 2, kish_line, Some(KishRows::AllTargets));
}

#[test]
fn the_default_floor_reads_kish_size_huber() {
    let build = |decay| {
        Robust::new(RobustCfg {
            decay,
            ..robust_cfg(RobustLoss::Huber { delta: 1.5 })
        })
        .unwrap()
    };
    // `huber` reads the Kish size of its Gram, whose rows weigh `w` times
    // each row's Huber weight: not the raw weights' recursion, and as free
    // of the weights' scale.
    kish_floor_holds(build, 2, kish_line, None);
}

#[test]
fn the_default_floor_reads_kish_size_lasso() {
    let build = |decay| Lasso::new(LassoCfg { decay, ..lasso_cfg() }).unwrap();
    kish_floor_holds(build, 1, kish_line, Some(KishRows::PerTarget));
}

/// Two targets, each present on its own rows: each target's prediction is
/// gated on its own Kish size, in the model's step as in the bank's gate,
/// so the row the floor passes is served, at every scale of the weights.
/// It gated on the weight inside the model, so at small weights a target
/// the floor passed was nulled with no reason.
#[test]
fn the_default_floor_reads_kish_size_lasso_on_two_targets() {
    let build = |decay| {
        // The default floor, one row a coefficient, which is also the
        // first solve's floor on each target's Kish size.
        Lasso::new(LassoCfg {
            decay,
            n_targets: 2,
            min_weight: (K + 1) as f64,
            ..lasso_cfg()
        })
        .unwrap()
    };
    // Not `kish_floor_holds`: under the weight's floor `lasso` gates on the
    // shared weight inside the model and leaves each target's own to the
    // bank's gate, so the model's own output under the two floors is not
    // one at unit weights; the bank's is.
    let on = |scale: f64| {
        let mut m = build(decay());
        m.set_min_weight_kish(true);
        kish_run(&mut m, &kish_stream(2, kish_line, scale))
    };
    let (sizes, preds) = on(1.0);
    let want = kish_reference(&kish_stream(2, kish_line, 1.0), 2, KishRows::PerTarget);
    for (i, (got, want)) in sizes.iter().zip(&want).enumerate() {
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-12 * w.max(1.0), "row {i}: {g} against {w}");
        }
    }
    let nan = |p: &[Vec<f64>]| p.iter().map(|r| r.iter().map(|v| v.is_nan()).collect::<Vec<_>>()).collect::<Vec<_>>();
    for scale in [1e-3, 1e3] {
        assert_eq!(nan(&on(scale).1), nan(&preds), "weights times {scale}");
    }
    // Served exactly where the size meets the floor.
    let (sizes, preds) = on(1e-3);
    let mut served = 0;
    for (i, (size, pred)) in sizes.iter().zip(&preds).enumerate() {
        // Each target's predictions, one a penalty of the path.
        let np = pred.len() / size.len();
        for (j, (&n, p)) in size.iter().zip(pred.chunks(np)).enumerate() {
            let meets = rheon_core::kish_meets(n, (K + 1) as f64);
            for v in p {
                assert_eq!(v.is_nan(), !meets, "row {i} target {j}: size {n}, pred {p:?}");
            }
            served += usize::from(meets);
        }
    }
    assert!(served > 100, "{served}");
}

#[test]
fn the_default_floor_reads_kish_size_marginal() {
    // `marginal` predicts nothing a row; its pairs are read from the state,
    // each withheld below the floor (`corr` NaN) by the target's own size.
    let build = |decay| Marginal::new(MarginalCfg { decay, ..marginal_cfg() }).unwrap();
    kish_floor_holds(build, 2, kish_line, Some(KishRows::PerTarget));
    let corr_pattern = |scale: f64| {
        let mut m = build(decay());
        m.set_min_weight_kish(true);
        let mut t = 0.0;
        kish_stream(2, kish_line, scale)
            .iter()
            .map(|(x, y, d, w)| {
                t += d;
                m.stamp_next(Stamp::Raw(t, 0.0));
                m.step(x, y, *d, *w);
                (0..2).map(|j| m.pair(j, 0).corr.is_nan()).collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    let base = corr_pattern(1.0);
    assert!(base.iter().flatten().any(|&v| v) && base.iter().flatten().any(|&v| !v));
    for scale in [1e-3, 1e3] {
        assert_eq!(corr_pattern(scale), base, "weights times {scale}");
    }
}

#[test]
fn the_default_floor_reads_kish_size_deco() {
    // Its standardiser's size, aged as its weight is: free of the weights'
    // scale; no reference recursion here (a value's rows are its own).
    let build = |decay| Deco::new(DecoCfg { decay, ..deco_cfg() }).unwrap();
    kish_floor_holds(build, 0, kish_line, None);
}

#[test]
fn the_default_floor_reads_kish_size_bocpd() {
    // `bocpd` does not decay: its size is the run's `(Σw)² / Σw²`.
    let build = |_decay| {
        Bocpd::new(BocpdCfg {
            min_weight: 3.0,
            ..bocpd_cfg()
        })
        .unwrap()
    };
    kish_floor_holds(build, 0, kish_line, None);
}

#[test]
fn the_default_floor_reads_kish_size_ew_cov() {
    let build = |decay| EwCovModel::new(EwCovCfg { decay, ..ew_cov_model_cfg() }).unwrap();
    kish_floor_holds(build, 0, kish_line, Some(KishRows::Every));
}

#[test]
fn the_default_floor_reads_kish_size_ew_class() {
    let build = |decay| EwClass::new(EwClassCfg { decay, ..ew_class_cfg() }).unwrap();
    kish_floor_holds(build, 1, kish_label, Some(KishRows::PerTarget));
}

#[test]
fn the_default_floor_reads_kish_size_kmeans() {
    let build = |decay| KMeans::new(KMeansCfg { decay, ..kmeans_cfg() }).unwrap();
    kish_floor_holds(build, 0, kish_line, Some(KishRows::Every));
}

#[test]
fn the_default_floor_reads_kish_size_micro() {
    let build = |decay| Micro::new(MicroCfg { decay, ..micro_cfg() }).unwrap();
    kish_floor_holds(build, 0, kish_line, Some(KishRows::Every));
}

#[test]
fn the_default_floor_reads_kish_size_quantile() {
    let build = |decay| {
        Robust::new(RobustCfg {
            decay,
            ..robust_cfg(RobustLoss::Quantile { tau: 0.5 })
        })
        .unwrap()
    };
    // `quantile` counts its rows at their decay, as a weight: its own size,
    // free of the weights' scale too.
    kish_floor_holds(build, 2, kish_line, None);
}

/// An online wrapper's classification base, whose own floor is off.
fn kish_tree() -> EnsembleBase {
    let cfg = HoeffdingTreeClassifierCfg {
        n_features: K,
        n_classes: 2,
        ..Default::default()
    };
    EnsembleBase::HoeffdingTreeClassifier(Box::new(HoeffdingTreeClassifier::new(cfg).unwrap()))
}

#[test]
fn the_default_floor_reads_kish_size_online_bagging_classifier() {
    let build = |decay| {
        let cfg = OnlineBaggingClassifierCfg {
            n_classes: 2,
            min_weight: 3.0,
            decay,
            ..Default::default()
        };
        BaggingClassifierModel::over(cfg, kish_tree()).unwrap()
    };
    kish_floor_holds(build, 1, kish_label, Some(KishRows::PerTarget));
}

#[test]
fn the_default_floor_reads_kish_size_online_boosting_classifier() {
    let build = |decay| {
        let cfg = OnlineBoostingClassifierCfg {
            n_classes: 2,
            min_weight: 3.0,
            decay,
            ..Default::default()
        };
        BoostingClassifierModel::over(cfg, kish_tree()).unwrap()
    };
    kish_floor_holds(build, 1, kish_label, Some(KishRows::PerTarget));
}

#[test]
fn the_default_floor_reads_kish_size_online_bagging_regressor() {
    let build = |decay| {
        let base = PaCfg {
            decay,
            min_weight: 0.0,
            ..pa_cfg()
        };
        let cfg = OnlineBaggingRegressorCfg {
            n_targets: 2,
            min_weight: 3.0,
            decay,
            ..Default::default()
        };
        BaggingRegressorModel::over(cfg, EnsembleBase::Pa(Box::new(Pa::new(base).unwrap())))
            .unwrap()
    };
    kish_floor_holds(build, 2, kish_line, Some(KishRows::PerTarget));
}
