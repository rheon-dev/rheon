// ---------------------------------------------------------------------------
// Bounded input, the kinds and forms added since 2.0 (PLAN 578j, TEST-10)
// ---------------------------------------------------------------------------
//
// The roll call held every model with a recovery test to a predict parity
// test, and not every model to a recovery test: thirteen kinds and four
// forms had none. Each is here, against the clean twin where the model
// forgets, and held to a finite state that goes on learning where it keeps
// every row (a digest, a count).

/// The script with `d` features: the two it has, and `d - 2` more drawn
/// from them, a bound where the row's first feature is one.
fn widened(rows: Vec<Row>, d: usize) -> Vec<Row> {
    rows.into_iter()
        .map(|mut r| {
            let (a, b) = (r.x[0], r.x[1]);
            r.x = (0..d)
                .map(|j| match j {
                    0 => a,
                    1 => b,
                    _ if a.abs() >= BOUND => a,
                    _ => a * (j as f64).sin() + b * (j as f64).cos() + 0.01 * j as f64,
                })
                .collect();
            r
        })
        .collect()
}

/// A model that keeps every row, or a count, where a row at the bound, or
/// of weight at the bound, stays in what it holds for good (a digest's
/// weight, a count, a start's buffer): through the script its `n_eff` stays
/// finite, no prediction is infinite, a withheld one is NaN, and its state
/// restores as itself at the end, the soundness a load holds it to.
fn stays_finite_over<M: OnlineModel>(rows: &[Row], build: impl Fn() -> M) {
    let mut model = build();
    let kind = model.state().model.kind();
    for (i, r) in rows.iter().enumerate() {
        let d = if i == 0 { 0.0 } else { 1.0 };
        let a = model.step(&r.x, &r.y, d, r.w);
        assert!(a.n_eff.is_finite(), "{kind}: n_eff is {} at row {i}", a.n_eff);
        for (slot, p) in a.pred.iter().enumerate() {
            assert!(!p.is_infinite(), "{kind}: slot {slot} predicts {p} at row {i}");
        }
    }
    // Compared as written, so a NaN a state holds by design (a statistic
    // not yet computed) compares as itself.
    let state = model.state();
    let back = M::restore(&state).unwrap_or_else(|e| panic!("{kind}: its state does not restore: {e}"));
    assert_eq!(
        format!("{:?}", back.state()),
        format!("{state:?}"),
        "{kind}: a restore moved the state"
    );
}

#[test]
fn expectile_recovers_from_bounded_extremes() {
    for cfg in [expectile_cfg(), expectile_rows_cfg(), expectile_clock_cfg()] {
        recovers_from_bounded_extremes(
            move || Expectile::new(cfg.clone()).unwrap(),
            2,
            Recovery::Twin(1e-6),
        );
    }
}

#[test]
fn garch_recovers_from_bounded_extremes() {
    stays_finite_over(&bounded_script(1), || Garch::new(garch_cfg()).unwrap());
}

#[test]
fn dcc_recovers_from_bounded_extremes() {
    stays_finite_over(&bounded_script(2), || Dcc::new(dcc_cfg()).unwrap());
}

/// `dist_fit` forgets under its half-life, so it owes the clean twin's fit
/// once the rows at the bound have decayed, every family (PLAN 584
/// M5-12c): a fourth moment held as `d⁴`, which overflowed for good past
/// about `10⁷⁷`, passed the weaker form, finite and learning. Over the
/// script's last 1,000 rows the fit as it stands (`loc`, `scale` and the
/// family's shape, read whether or not the row reports them) is the twin's
/// to a part in a million (Johnson's SU's and the NIG's own fit aside: while
/// their shape test does not reject the normal they report the normal's,
/// and a fit the bound's rows drove to the edges of their shape stays there
/// meanwhile), and a slot both report agrees as closely. A verdict read
/// from a statistic at its bound can fall either side on two fits a
/// rounding apart, so a slot one withholds and the other reports is not
/// held, but it is rare.
#[test]
fn dist_fit_recovers_from_bounded_extremes() {
    // Johnson's SU's and the NIG's shape test reads the fourth moment, which
    // a row at the bound at a weight at the bound holds for as long as its
    // fourth power takes to decay (`bounded_script_for_order`). No other
    // family keeps one (only `fit4`'s two families do), so they run the
    // script whose tail washes out the second moment, and the two that need
    // the longer tail get it.
    let (short, long) = (bounded_script(1), bounded_script_for_order(1, 4));
    for family in DistFamily::ALL {
        let rows = if matches!(family, DistFamily::JohnsonSu | DistFamily::Nig) {
            &long
        } else {
            &short
        };
        let n = rows.len();
        let build = || {
            DistFit::new(DistFitCfg {
                family,
                ..dist_fit_cfg()
            })
            .unwrap()
        };
        let (mut model, mut twin) = (build(), build());
        let (mut seen, mut split) = ([false, false], 0);
        for (i, r) in rows.iter().enumerate() {
            let d = if seen[0] { 1.0 } else { 0.0 };
            seen[0] = true;
            let a = model.step(&r.x, &r.y, d, r.w);
            assert!(a.n_eff.is_finite(), "{family:?}: n_eff at row {i}");
            assert!(a.pred.iter().all(|p| !p.is_infinite()), "{family:?}: row {i}");
            if r.extreme {
                continue;
            }
            let d = if seen[1] { 1.0 } else { 0.0 };
            seen[1] = true;
            let b = twin.step(&r.x, &r.y, d, r.w);
            if i + 1000 < n {
                continue;
            }
            let rel = |a: f64, b: f64| (a - b).abs() / (1.0 + b.abs());
            // The shape in coordinates bounded at the normal's end: the t's
            // `1/df`, Johnson's SU's `γ/δ` and `1/δ`, the NIG's `b/a` and
            // `1/a` (`df`, `δ` and `a` run to infinity there).
            let shape = |m: &DistFit| {
                m.df(0)
                    .map(|v| (1.0 / v, m.lambda(0).unwrap_or(0.0)))
                    .or(m.nu(0).map(|v| (v, 0.0)))
                    .or(m.johnson_su_shape(0).map(|(g, d)| (g / d, 1.0 / d)))
                    .or(m.nig_shape(0).map(|(a, b)| (b / a, 1.0 / a)))
            };
            // Johnson's SU and the NIG read the normal's fit while their
            // shape test does not reject it, whatever their own fit holds.
            let own = !matches!(family, DistFamily::JohnsonSu | DistFamily::Nig);
            if own {
                let ((la, sa), (lb, sb)) = (model.params(0), twin.params(0));
                assert!(
                    rel(la, lb) <= 1e-6 && rel(sa, sb) <= 1e-6,
                    "{family:?} row {i}: ({la}, {sa}) vs ({lb}, {sb}), shapes {:?} {:?}",
                    shape(&model),
                    shape(&twin)
                );
                match (shape(&model), shape(&twin)) {
                    (Some((a0, a1)), Some((b0, b1))) => {
                        assert!(rel(a0, b0) <= 1e-6 && rel(a1, b1) <= 1e-6, "{family:?} row {i}");
                    }
                    (None, None) => {}
                    other => panic!("{family:?} row {i}: one started, one not: {other:?}"),
                }
            }
            for (pa, pb) in a.pred.iter().zip(&b.pred) {
                if pa.is_finite() && pb.is_finite() {
                    assert!(rel(*pa, *pb) <= 1e-6, "{family:?} row {i}: {pa} vs {pb}");
                } else if pa.is_nan() != pb.is_nan() {
                    split += 1;
                }
            }
        }
        assert!(split < 200, "{family:?}: {split} slots split over 1,000 rows");
    }
}

#[test]
fn pca_recovers_from_bounded_extremes() {
    recovers_from_bounded_extremes(
        || StreamPca::new(pca_cfg()).unwrap(),
        0,
        Recovery::TwinWithheld(1e-6),
    );
}

#[test]
fn power_variation_recovers_from_bounded_extremes() {
    recovers_from_bounded_extremes(
        || PowerVariation::new(power_variation_cfg()).unwrap(),
        2,
        Recovery::Twin(1e-6),
    );
}

#[test]
fn tdigest_recovers_from_bounded_extremes() {
    stays_finite_over(&bounded_script(2), || TDigestModel::new(tdigest_cfg()).unwrap());
    // The decayed form (PLAN 766) forgets the extremes by its decay: the
    // bound rows' weight goes. Its reads come back to the twin's in rank,
    // not to the bit: the extreme rows moved when the buffer merged, and a
    // merging digest's centroids keep the boundaries of the merges that
    // made them, so two digests of the same weighted rows part by the
    // digest's error (at compression 20 and a half-life of 20 rows, about
    // 58 effective rows, 0.1 apart in value at the worst row).
    tdigest_decayed_reads_in_rank_as_its_twin();
}

/// The decayed digest after the bounded script, and its clean twin, read
/// in rank under the exact decay-weighted distribution of the clean rows
/// before each row: each read's mid-rank is within the twin's own worst
/// distance from its level, with a margin of 1.5, and finite.
fn tdigest_decayed_reads_in_rank_as_its_twin() {
    let cfg = TDigestModelCfg {
        decay: Decay::Halflife(HALFLIFE),
        ..tdigest_cfg()
    };
    let rows = bounded_script(2);
    let (mut model, mut twin) = (
        TDigestModel::new(cfg.clone()).unwrap(),
        TDigestModel::new(cfg.clone()).unwrap(),
    );
    let n = rows.len();
    let mut clean: Vec<f64> = Vec::new();
    let (mut seen, mut worst) = ([false, false], [0.0f64, 0.0]);
    for (i, r) in rows.iter().enumerate() {
        let a = model.step(&r.x, &r.y, if seen[0] { 1.0 } else { 0.0 }, r.w);
        seen[0] = true;
        if r.extreme {
            continue;
        }
        let b = twin.step(&r.x, &r.y, if seen[1] { 1.0 } else { 0.0 }, r.w);
        seen[1] = true;
        if i + 1000 >= n {
            // The last 2,000 clean rows, all in the tail: those before
            // weigh under 2^-100 of a new one.
            let held = &clean[clean.len() - 2000..];
            let w: Vec<f64> = (0..held.len())
                .map(|k| 0.5f64.powf((held.len() - 1 - k) as f64 / HALFLIFE))
                .collect();
            let total: f64 = w.iter().sum();
            let mid_rank = |q: f64| {
                let (mut below, mut at) = (0.0, 0.0);
                for (y, w) in held.iter().zip(&w) {
                    if *y < q {
                        below += w;
                    } else if *y == q {
                        at += w;
                    }
                }
                (below + at / 2.0) / total
            };
            // Target 0's quantile at each level is slot `l`.
            for (l, &p) in cfg.levels.iter().enumerate() {
                let (pa, pb) = (a.pred[l], b.pred[l]);
                assert!(pa.is_finite() && pb.is_finite(), "row {i}: {pa} {pb}");
                worst[0] = worst[0].max((mid_rank(pa) - p).abs());
                worst[1] = worst[1].max((mid_rank(pb) - p).abs());
            }
        }
        clean.push(r.y[0].unwrap());
    }
    eprintln!("tdigest decayed: worst rank error {:.2e}, the twin's {:.2e}", worst[0], worst[1]);
    assert!(worst[0] <= 1.5 * worst[1], "{worst:?}");
}

#[test]
fn ddsketch_recovers_from_bounded_extremes() {
    stays_finite_over(&bounded_script(2), || DdSketchModel::new(ddsketch_cfg()).unwrap());
    // The forms that forget are the ones this contract is about: a row
    // window and a clock window take the extremes out row by row (a weight
    // that dominated its window took the others' low bits with it until the
    // window's sums were taken again from its ring; review 584, M21-1 and
    // M21-13), and the decayed form rounds them away.
    for cfg in [
        DdSketchModelCfg {
            window_rows: Some(20),
            ..ddsketch_cfg()
        },
        DdSketchModelCfg {
            window_clock: Some(12.5),
            ..ddsketch_cfg()
        },
        DdSketchModelCfg {
            decay: Decay::Halflife(20.0),
            ..ddsketch_cfg()
        },
    ] {
        recovers_from_bounded_extremes(
            move || DdSketchModel::new(cfg.clone()).unwrap(),
            2,
            Recovery::TwinWithheld(1e-6),
        );
    }
}

#[test]
fn ar_recovers_from_bounded_extremes() {
    recovers_from_bounded_extremes(|| Ar::new(ar_cfg()).unwrap(), 2, Recovery::Twin(1e-6));
}

/// `sarima` decays nothing, so a bound row stays in what it keeps (its
/// rings and its filter's state): held to finite predictions and an `n_eff`,
/// and a state that restores as itself, at fixed parameters and estimated.
#[test]
fn sarima_recovers_from_bounded_extremes() {
    stays_finite_over(&bounded_script(2), || Sarima::new(sarima_cfg()).unwrap());
    stays_finite_over(&bounded_script(2), || Sarima::new(sarima_estimated_cfg()).unwrap());
}

/// `gmm` forgets by its decay, so a bound row washes out of its components
/// and the tail is fitted as the twin's is, by the fit's own measure (the
/// mean squared distance to the most responsible component). Under the
/// default `reg_covar="scale"`, the floor is fixed once from the start
/// buffer: a `1e100` row on row 0 fixes a `~1e192` floor that stays finite
/// over the whole script, while bounded extremes after the start (or under
/// an explicit absolute `reg_covar`) wash out to the twin's fit. One
/// component: the probes' independent columns hold no two clusters, so a
/// mixture of two never starts on them, by design.
#[test]
fn gmm_recovers_from_bounded_extremes() {
    stays_finite_over(&bounded_script(0), || {
        Gmm::new(GmmCfg {
            n_components: 1,
            ..gmm_cfg()
        })
        .unwrap()
    });
    // Extremes after the start buffer wash out to the twin's fit under `"scale"`.
    let mut after_start = bounded_script(0);
    after_start.drain(..2);
    recovers_over(
        &after_start,
        || {
            Gmm::new(GmmCfg {
                n_components: 1,
                ..gmm_cfg()
            })
            .unwrap()
        },
        Recovery::Fit(1e-6),
    );
    // Explicit absolute floor recovers even when row 0 is at the bound.
    recovers_from_bounded_extremes(
        || {
            Gmm::new(GmmCfg {
                n_components: 1,
                reg_covar: rheon_core::GmmRegCovar::Absolute(1e-6),
                ..gmm_cfg()
            })
            .unwrap()
        },
        0,
        Recovery::Fit(1e-6),
    );
}

#[test]
fn spectral_recovers_from_bounded_extremes() {
    recovers_from_bounded_extremes(|| Spectral::new(spectral_cfg()).unwrap(), 2, Recovery::Twin(1e-6));
}

#[test]
fn vector_ar_recovers_from_bounded_extremes() {
    recovers_from_bounded_extremes(
        || VectorAr::new(vector_ar_cfg()).unwrap(),
        2,
        Recovery::Twin(1e-6),
    );
}

/// `isotonic` keeps every distinct feature value, with its weight and its
/// weighted sum: a row at the bound stays among them (a point at `1e100`
/// beside the ordinary ones), so it is held to a finite state that goes on
/// learning, as a digest is.
#[test]
fn isotonic_recovers_from_bounded_extremes() {
    stays_finite_over(&bounded_script(2), || Isotonic::new(isotonic_cfg()).unwrap());
}

#[test]
fn krls_recovers_from_bounded_extremes() {
    stays_finite_over(&bounded_script(2), || Krls::new(krls_cfg()).unwrap());
    for cfg in [krls_window_rows_cfg(), krls_window_clock_cfg()] {
        recovers_from_bounded_extremes(
            move || Krls::new(cfg.clone()).unwrap(),
            2,
            Recovery::Twin(1e-6),
        );
    }
}

#[test]
fn dependence_recovers_from_bounded_extremes() {
    // Fixed-edge MI under decay, row window, and clock window (with ranks) all recover
    // to the clean twin once the bounded extreme washes out or leaves the window.
    recovers_from_bounded_extremes(
        || Dependence::new(dependence_cfg()).unwrap(),
        2,
        Recovery::Twin(1e-6),
    );
    // Under `rank_every_rows = 1`, row-windowed and clock-windowed MI + ranks recover
    // identically to the clean twin once the extreme row leaves the window.
    for (_, cfg) in dependence_windows() {
        let cfg = DependenceCfg {
            rank_every_rows: None,
            ..cfg
        };
        recovers_from_bounded_extremes(
            move || Dependence::new(cfg.clone()).unwrap(),
            2,
            Recovery::Twin(1e-6),
        );
    }
    recovers_from_bounded_extremes(
        || {
            Dependence::new(DependenceCfg {
                rank_every_clock: None,
                ..dependence_clock_cfg()
            })
            .unwrap()
        },
        2,
        Recovery::Twin(1e-6),
    );
    // Periodic clock cadence and learned edges stay finite and restore cleanly.
    stays_finite_over(&bounded_script(2), || {
        Dependence::new(dependence_clock_cfg()).unwrap()
    });
    stays_finite_over(&bounded_script(2), || {
        Dependence::new(DependenceCfg {
            bin_edges: None,
            target_bin_edges: None,
            bin_warm_rows: Some(12),
            ..dependence_cfg()
        })
        .unwrap()
    });
}

#[test]
fn hoeffding_tree_classifier_recovers_from_bounded_extremes() {
    let mut rows = bounded_script(1);
    for r in &mut rows {
        r.y = vec![Some(f64::from(r.y[0].unwrap() > 0.0))];
    }
    stays_finite_over(&rows, || {
        HoeffdingTreeClassifier::new(hoeffding_tree_classifier_cfg()).unwrap()
    });
}

#[test]
fn hoeffding_tree_regressor_recovers_from_bounded_extremes() {
    stays_finite_over(&bounded_script(2), || {
        HoeffdingTreeRegressor::new(hoeffding_tree_regressor_cfg()).unwrap()
    });
}

#[test]
fn amf_classifier_recovers_from_bounded_extremes() {
    let mut rows = bounded_script(1);
    for r in &mut rows {
        r.y = vec![Some(f64::from(r.y[0].unwrap() > 0.0))];
    }
    stays_finite_over(&rows, || AmfClassifier::new(amf_classifier_cfg()).unwrap());
}

#[test]
fn amf_regressor_recovers_from_bounded_extremes() {
    stays_finite_over(&bounded_script(2), || {
        AmfRegressor::new(amf_regressor_cfg()).unwrap()
    });
}

#[test]
fn audit_recovers_from_bounded_extremes() {
    stays_finite_over(&bounded_script(0), || Audit::new(audit_cfg()).unwrap());
}

/// In square-root form the factor `C` holds `sqrt(P)` and never loses
/// definiteness at the input bound, so `C Cᵀ` keeps variances past the
/// smallest normal double (`~1e-463` after the bound's `w = 1e100, x = 1e100`
/// rows and the standardizer's refused re-map). Under pure exponential
/// discounting (`P⁻ = F P F`) that takes ~1,540 half-lives to wash out — just
/// past [`bounded_script`]'s 1,500 — so it runs the fourth-order tail
/// (`bounded_script_for_order(2, 4)`, 2,179 half-lives), as `dist_fit` and
/// `ewm_moments` do for moments held past `f64`'s normal range.
#[test]
fn kalman_recovers_from_bounded_extremes_in_square_root_form() {
    let cfg = KalmanCfg {
        half_life: vec![HALFLIFE],
        ..kalman_cfg()
    };
    recovers_over(
        &bounded_script_for_order(2, 4),
        move || {
            Kalman::new(cfg.clone())
                .unwrap()
                .with_covariance_form(CovarianceForm::SquareRoot)
                .unwrap()
        },
        Recovery::Twin(1e-9),
    );
}

/// `hmm`'s factor form, from 13 features: as `hmm_recovers_from_bounded_extremes`
/// holds the two-feature form, the state stays finite through the script,
/// `p` is a distribution wherever it is reported, and the filter goes on to
/// follow a clean two-blob stream (a filter's `p` is path-dependent, so no
/// twin agrees with it).
#[test]
fn hmm_recovers_from_bounded_extremes_in_factor_form() {
    let d = 13;
    let mut covs = vec![0.0; 2 * d * d];
    for k in 0..2 {
        for j in 0..d {
            covs[k * d * d + j * d + j] = 1.0;
        }
    }
    let cfg = HmmCfg {
        n_features: d,
        means: Some([vec![-1.0; d], vec![1.0; d]].concat()),
        covs: Some(covs),
        ..hmm_cfg()
    };
    let mut m = Hmm::new(cfg).unwrap();
    for (i, r) in widened(bounded_script(0), d).iter().enumerate() {
        let step = m.step(&r.x, &r.y, 1.0, r.w);
        assert!(step.n_eff.is_finite(), "row {i}");
        let p = &step.pred[..2];
        if p.iter().all(|v| v.is_finite()) {
            assert!(p.iter().all(|v| (0.0..=1.0).contains(v)), "row {i}: {p:?}");
            assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12, "row {i}: {p:?}");
        } else {
            assert!(step.pred.iter().all(|v| v.is_nan()), "row {i}");
        }
    }
    for s in 0..2 {
        assert!(m.state_means(s).iter().all(|v| v.is_finite()), "state {s}'s mean");
    }
    let mut seed = 991u64;
    let mut reported = 0;
    for i in 0..2000 {
        let c = if (i / 50) % 2 == 0 { -6.0 } else { 6.0 };
        let x: Vec<f64> = (0..d).map(|_| c + lcg(&mut seed)).collect();
        let step = m.step(&x, &[], 1.0, 1.0);
        reported += usize::from(i > 1000 && step.pred[2 * 2].is_finite());
    }
    assert!(reported > 0, "the filter reports a state on a clean stream");
}

#[test]
fn hawkes_recovers_from_bounded_extremes_in_a_window() {
    for cfg in [hawkes_windowed_cfg(), hawkes_clock_cfg()] {
        recovers_from_bounded_extremes(move || Hawkes::new(cfg.clone()).unwrap(), 2, Recovery::Twin(1e-6));
    }
}

/// Its moments are kept exactly past the largest double, at a scale of a
/// power of two, so a moment of order 5 of a row at the bound of weight at
/// the bound (`1e600` on the sum scale) washes out as the stream's own
/// does: over the 2,012 half-lives the order asks for, where its square
/// (`1e300`) needs [`bounded_script`]'s 1,000 (PLAN 578j, TEST-10).
#[test]
fn ewm_moments_recovers_from_bounded_extremes() {
    recovers_over(
        &bounded_script_for_order(0, 5),
        || EwmMoments::new(ewm_moments_cfg()).unwrap(),
        Recovery::Twin(1e-6),
    );
}

/// In a window the row at the bound leaves: the window's summaries are
/// merged at the larger of their scales, and once it has left every
/// output is the twin's, a window of the same rows.
#[test]
fn ewm_moments_recovers_from_bounded_extremes_in_a_window() {
    let rows = EwmMomentsCfg {
        decay: Decay::Halflife(f64::INFINITY),
        window_rows: Some(12),
        ..ewm_moments_cfg()
    };
    let clock = EwmMomentsCfg {
        clocked: true,
        window_rows: None,
        window_clock: Some(12.5),
        ..rows.clone()
    };
    for cfg in [rows, clock] {
        recovers_from_bounded_extremes(
            move || EwmMoments::new(cfg.clone()).unwrap(),
            0,
            Recovery::Twin(1e-6),
        );
    }
}

#[test]
fn realized_recovers_from_bounded_extremes() {
    recovers_from_bounded_extremes(|| Realized::new(realized_cfg()).unwrap(), 2, Recovery::Twin(1e-6));
}

/// The windows take each term back as its row leaves: a quarticity past the
/// largest double, held at it, and a return near the bound leaving a window
/// of ordinary ones, whose compensated sums kept only rounding of what was
/// left (PLAN 578j, found beside TEST-10's `realized`).
#[test]
fn realized_recovers_from_bounded_extremes_in_a_window() {
    for cfg in [realized_rows_cfg(), realized_clock_cfg()] {
        recovers_from_bounded_extremes(move || Realized::new(cfg.clone()).unwrap(), 2, Recovery::Twin(1e-6));
    }
}

/// The kinds with no recovery test here, each with why. Every other kind
/// the contract probes (`PROBED`) has `<kind>_recovers_from_bounded_extremes`
/// or, where a bound row is no evidence at all, `<kind>_is_indifferent_to_bounded_extremes`.
/// Each kind below fails its test on this build; the test is the owning
/// fix's to land (PLAN 578j, TEST-10).
const RECOVERY_PENDING: &[(&str, &str)] = &[
    (
        "glm",
        "a target at the bound freezes a coefficient for good (the review's GLM-5, PLAN 578b): \
         30,000 rows on its slot 0 predicts 1.1e13 where the twin predicts 0.29",
    ),
];

#[test]
fn every_model_has_a_recovery_test_or_a_reason() {
    // The roll call that held a recovery test to its predict parity held no
    // model to a recovery test: thirteen kinds had none (TEST-10).
    let source = contract_source();
    let src = source.as_str();
    let mut missing = Vec::new();
    for (_, kind) in PROBED.iter().filter(|(_, k)| *k != "ew_cov_accumulator") {
        let tested = src.contains(&format!("fn {kind}_recovers_from_bounded_extremes()"))
            || src.contains(&format!("fn {kind}_is_indifferent_to_bounded_extremes()"));
        let pending = RECOVERY_PENDING.iter().any(|(k, _)| k == kind);
        assert!(!(tested && pending), "{kind}: tested, so out of RECOVERY_PENDING");
        if !tested && !pending {
            missing.push(*kind);
        }
    }
    assert!(missing.is_empty(), "no recovery test: {missing:?}");
}

/// Fourth powers, a tripower quarticity and a kernel over returns of twenty
/// steps, under a decay and in both windows: `|r|⁴` of a return near the
/// bound, and the square of a twenty-step return of them, pass the largest
/// double. The probes' powers are squares, which never do, so the sums'
/// overflow to `inf`, which no decay washes out, went unseen (PLAN 578j,
/// found beside TEST-10's `ewm_moments` and `realized`).
#[test]
fn power_variation_recovers_from_bounded_extremes_at_higher_powers() {
    let mp = |powers: &[f64], normalize: bool| PvTerm {
        kind: PvTermKind::Multipower {
            powers: powers.to_vec(),
            normalize,
        },
        scale: 1,
    };
    let wide = PvTerm {
        kind: PvTermKind::Kernel {
            kernel: PvKernel::Parzen,
            bandwidth: 2,
            flat_top: false,
            center: true,
        },
        scale: 20,
    };
    let quartic = |base: PowerVariationCfg| PowerVariationCfg {
        terms: vec![
            mp(&[4.0], false),
            mp(&[2.0], false),
            mp(&[4.0 / 3.0; 3], true),
            mp(&[2.0, 2.0], true),
            wide.clone(),
        ],
        ..base
    };
    for cfg in [
        quartic(power_variation_cfg()),
        quartic(power_variation_rows_cfg()),
        quartic(power_variation_clock_cfg()),
    ] {
        recovers_from_bounded_extremes(
            move || PowerVariation::new(cfg.clone()).unwrap(),
            2,
            Recovery::Twin(1e-6),
        );
    }
}

#[test]
fn bandit_recovers_from_bounded_extremes() {
    // Turn slot 1 into an alternating logged arm index so both arms are
    // pulled across the extreme burst and the 30,000-row tail.
    let mut rows = bounded_script(2);
    for (i, r) in rows.iter_mut().enumerate() {
        r.y[1] = Some((i % 2) as f64);
    }
    recovers_over(
        &rows,
        || Bandit::new(bandit_cfg()).unwrap(),
        Recovery::Twin(1e-9),
    );
    for policy in [BanditPolicy::Lints, BanditPolicy::EpsilonGreedy] {
        stays_finite_over(&rows, || {
            Bandit::new(BanditCfg {
                policy,
                ..bandit_cfg()
            })
            .unwrap()
        });
    }
}

#[test]
fn half_space_trees_recovers_from_bounded_extremes() {
    // Half-space trees sum weights across every row in `n_eff` (no decay) and
    // swap tumbling mass windows every `window_rows` rows, so extreme values
    // and weights leave the reference window on the next pivot.
    stays_finite_over(&bounded_script(0), || {
        HalfSpaceTrees::new(half_space_trees_cfg()).unwrap()
    });
}

#[test]
fn random_cut_forest_recovers_from_bounded_extremes() {
    // Random cut forest keeps a FIFO ring of `tree_size` points and sums
    // weights in `n_eff` (no decay), so extreme points evict after `tree_size`
    // clean rows while the state stays finite and restorable.
    stays_finite_over(&bounded_script(0), || {
        RandomCutForest::new(random_cut_forest_cfg()).unwrap()
    });
}

