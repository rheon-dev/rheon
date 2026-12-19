// The k-nearest-neighbour models (PLAN 810): their configurations, probes,
// predict parity and recovery; their proptests are in `generated.rs`'s
// block, which `every_model_has_a_proptest` reads.

/// Two targets on the two features, at the probes' half-life, under a row
/// window wider than the probe's stream, so its weight is rule 8's
/// decayed recursion; the window's own scale.
fn knn_regressor_cfg() -> KnnRegressorCfg {
    KnnRegressorCfg {
        knn: KnnCfg {
            n_features: K,
            n_neighbors: 3,
            window_rows: Some(100),
            decay: Decay::Halflife(HALFLIFE),
            ..KnnCfg::default()
        },
        n_targets: 2,
        aggregation: KnnAggregation::Mean,
    }
}

/// The neighbour-only RBF under a clock window, its edge holding a row
/// exactly its span old, distance weights left out as the RBF requires.
fn knn_regressor_rbf_clock() -> KnnRegressorCfg {
    KnnRegressorCfg {
        knn: KnnCfg {
            n_neighbors: 6,
            window_rows: None,
            window_clock: Some(12.0),
            closed: WindowClosed::Both,
            ..knn_regressor_cfg().knn
        },
        aggregation: KnnAggregation::Rbf(RbfCfg {
            smoothing: 0.01,
            ..RbfCfg::default()
        }),
        ..knn_regressor_cfg()
    }
}

/// Distance weights, the Manhattan metric and given scales in a row window
/// that the probe's stream overruns.
fn knn_regressor_rows() -> KnnRegressorCfg {
    KnnRegressorCfg {
        knn: KnnCfg {
            weights: KnnWeights::Distance,
            metric: KnnMetric::Manhattan,
            scale: Some(vec![0.5, 2.0]),
            window_rows: Some(9),
            ..knn_regressor_cfg().knn
        },
        ..knn_regressor_cfg()
    }
}

fn knn_classifier_cfg() -> KnnClassifierCfg {
    KnnClassifierCfg {
        knn: KnnCfg {
            weights: KnnWeights::Distance,
            ..knn_regressor_cfg().knn
        },
        n_classes: 2,
    }
}

fn knn_classifier_clock() -> KnnClassifierCfg {
    KnnClassifierCfg {
        knn: KnnCfg {
            window_rows: None,
            window_clock: Some(12.0),
            ..knn_classifier_cfg().knn
        },
        n_classes: 3,
    }
}

#[test]
fn knn_regressor() {
    let m = KnnRegressor::new(knn_regressor_cfg()).unwrap();
    assert_eq!(m.n_features(), K);
    let r = probe_with(m, 2, Some(&KnnRegressor::n_eff));
    assert_eq!(r.kind, "knn_regressor");
    assert_eq!((r.n_targets, r.n_outputs, r.pred_len), (2, 2, 2));
    assert!(r.roundtrips);
    // A window of clock units is held by the step and by predict parity:
    // the probe reads its accessor unstamped, as `isotonic`'s and `krls`'s.
    let rbf = KnnRegressorCfg {
        knn: KnnCfg { n_neighbors: 6, ..knn_regressor_cfg().knn },
        aggregation: knn_regressor_rbf_clock().aggregation,
        ..knn_regressor_cfg()
    };
    for c in [rbf, knn_regressor_rows()] {
        let r = probe_windowed(KnnRegressor::new(c).unwrap(), 2, Some(&KnnRegressor::n_eff));
        assert!(r.roundtrips);
        assert_eq!(r.pred_len, 2);
    }
}

#[test]
fn knn_regressor_predict_is_the_step() {
    for c in [knn_regressor_cfg(), knn_regressor_rbf_clock(), knn_regressor_rows()] {
        predict_is_the_step_without_the_step(move || KnnRegressor::new(c.clone()).unwrap(), 2, false);
    }
}

#[test]
fn knn_classifier() {
    let m = KnnClassifier::new(knn_classifier_cfg()).unwrap();
    assert_eq!((m.n_targets(), m.n_features(), m.n_outputs()), (1, K, 3));
    let r = probe_with(m, 1, Some(&KnnClassifier::n_eff));
    assert_eq!(r.kind, "knn_classifier");
    assert_eq!(r.pred_len, 3);
    assert!(r.roundtrips);
    let three = KnnClassifierCfg {
        knn: KnnCfg { window_rows: Some(9), ..knn_classifier_cfg().knn },
        n_classes: 3,
    };
    let r = probe_windowed(KnnClassifier::new(three).unwrap(), 1, Some(&KnnClassifier::n_eff));
    assert!(r.roundtrips);
    assert_eq!(r.pred_len, 4);
}

#[test]
fn knn_classifier_predict_is_the_step() {
    for c in [knn_classifier_cfg(), knn_classifier_clock()] {
        predict_is_the_step_without_the_step(move || KnnClassifier::new(c.clone()).unwrap(), 1, true);
    }
}

/// A row at the bound leaves the window with its rows: the model then
/// reads as a twin that never saw it.
#[test]
fn knn_regressor_recovers_from_bounded_extremes() {
    for c in [knn_regressor_rows(), knn_regressor_rbf_clock()] {
        recovers_from_bounded_extremes(move || KnnRegressor::new(c.clone()).unwrap(), 2, Recovery::Twin(1e-6));
    }
}

#[test]
fn knn_classifier_recovers_from_bounded_extremes() {
    let mut rows = bounded_script(1);
    for r in &mut rows {
        r.y = vec![Some(f64::from(r.y[0].unwrap() > 0.0))];
    }
    stays_finite_over(&rows, || KnnClassifier::new(knn_classifier_clock()).unwrap());
}
