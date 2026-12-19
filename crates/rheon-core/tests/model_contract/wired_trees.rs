// The trees and ensembles wired at schema 76 (PLAN 615, 616, 618, 619,
// 620): their configurations, probes, predict parity and recovery, kept
// in a section of their own; their proptests are in `generated.rs`'s block,
// which `every_model_has_a_proptest` reads.

fn hat_classifier_cfg() -> HatClassifierCfg {
    HatClassifierCfg {
        n_features: K,
        n_classes: 2,
        grace_period: 30.0,
        delta: 1e-5,
        drift_window_threshold: 30,
        adwin_max_width: 64,
        seed: 7,
        ..Default::default()
    }
}

fn hat_regressor_cfg() -> HatRegressorCfg {
    HatRegressorCfg {
        n_features: K,
        n_targets: 2,
        grace_period: 30.0,
        delta: 1e-5,
        drift_window_threshold: 30,
        adwin_max_width: 64,
        seed: 7,
        ..Default::default()
    }
}

#[test]
fn hat_classifier() {
    let m = HatClassifier::new(hat_classifier_cfg()).unwrap();
    assert_eq!(m.n_targets(), 1);
    assert_eq!(m.n_features(), K);
    assert_eq!(m.n_outputs(), 3);
    let r = probe_with(m, 1, Some(&HatClassifier::n_eff));
    assert_eq!(r.kind, "hat_classifier");
    assert_eq!(r.pred_len, 3);
    assert_eq!(r.n_eff, vec![0.0, 1.0, 2.0, 40.0]);
    assert_eq!(r.after_gap, r.before_gap + 1.0);
    assert!(r.roundtrips);
}

#[test]
fn hat_classifier_predict_is_the_step() {
    for bootstrap_sampling in [true, false] {
        let cfg = HatClassifierCfg {
            bootstrap_sampling,
            ..hat_classifier_cfg()
        };
        predict_is_the_step_without_the_step(move || HatClassifier::new(cfg.clone()).unwrap(), 1, true);
    }
}

#[test]
fn hat_regressor() {
    let m = HatRegressor::new(hat_regressor_cfg()).unwrap();
    assert_eq!(m.n_targets(), 2);
    assert_eq!(m.n_features(), K);
    assert_eq!(m.n_outputs(), 2);
    let r = probe_with(m, 2, Some(&HatRegressor::n_eff));
    assert_eq!(r.kind, "hat_regressor");
    assert_eq!(r.pred_len, 2);
    assert_eq!(r.n_eff, vec![0.0, 1.0, 2.0, 40.0]);
    assert_eq!(r.after_gap, r.before_gap + 1.0);
    assert!(r.roundtrips);
}

#[test]
fn hat_regressor_predict_is_the_step() {
    for leaf_prediction in [
        RegLeafPrediction::Mean,
        RegLeafPrediction::Model,
        RegLeafPrediction::Adaptive,
    ] {
        let cfg = HatRegressorCfg {
            leaf_prediction,
            ..hat_regressor_cfg()
        };
        predict_is_the_step_without_the_step(move || HatRegressor::new(cfg.clone()).unwrap(), 2, false);
    }
}

#[test]
fn hat_classifier_recovers_from_bounded_extremes() {
    let mut rows = bounded_script(1);
    for r in &mut rows {
        r.y = vec![Some(f64::from(r.y[0].unwrap() > 0.0))];
    }
    stays_finite_over(&rows, || HatClassifier::new(hat_classifier_cfg()).unwrap());
}

#[test]
fn hat_regressor_recovers_from_bounded_extremes() {
    stays_finite_over(&bounded_script(2), || {
        HatRegressor::new(hat_regressor_cfg()).unwrap()
    });
}

fn sgt_classifier_cfg() -> SgtClassifierCfg {
    SgtClassifierCfg {
        n_features: K,
        n_classes: 2,
        grace_period: 30.0,
        delta: 1e-3,
        gamma: 0.1,
        max_bins: 8,
        ..Default::default()
    }
}

fn sgt_regressor_cfg() -> SgtRegressorCfg {
    SgtRegressorCfg {
        n_features: K,
        n_targets: 2,
        grace_period: 30.0,
        delta: 1e-3,
        gamma: 0.1,
        max_bins: 8,
        ..Default::default()
    }
}

fn arf_classifier_cfg() -> ArfClassifierCfg {
    ArfClassifierCfg {
        n_features: K,
        n_classes: 2,
        n_models: 3,
        grace_period: 30.0,
        delta: 1e-3,
        adwin_max_width: 64,
        seed: 7,
        ..Default::default()
    }
}

fn arf_regressor_cfg() -> ArfRegressorCfg {
    ArfRegressorCfg {
        n_features: K,
        n_targets: 2,
        n_models: 3,
        grace_period: 30.0,
        delta: 1e-3,
        max_slots: 8,
        adwin_max_width: 64,
        seed: 7,
        ..Default::default()
    }
}

fn amrules_cfg() -> AmRulesCfg {
    AmRulesCfg {
        n_features: K,
        n_targets: 2,
        n_min: 30.0,
        delta: 1e-3,
        max_slots: 8,
        ..Default::default()
    }
}

#[test]
fn sgt_classifier() {
    let m = SgtClassifier::new(sgt_classifier_cfg()).unwrap();
    assert_eq!(m.n_targets(), 1);
    assert_eq!(m.n_features(), K);
    assert_eq!(m.n_outputs(), 3);
    let r = probe_with(m, 1, Some(&SgtClassifier::n_eff));
    assert_eq!(r.kind, "sgt_classifier");
    assert_eq!(r.pred_len, 3);
    assert_eq!(r.n_eff, vec![0.0, 1.0, 2.0, 40.0]);
    assert_eq!(r.after_gap, r.before_gap + 1.0);
    assert!(r.roundtrips);
}

#[test]
fn sgt_classifier_predict_is_the_step() {
    for n_classes in [2, 3] {
        let cfg = SgtClassifierCfg {
            n_classes,
            ..sgt_classifier_cfg()
        };
        predict_is_the_step_without_the_step(move || SgtClassifier::new(cfg.clone()).unwrap(), 1, true);
    }
}

#[test]
fn sgt_regressor() {
    let m = SgtRegressor::new(sgt_regressor_cfg()).unwrap();
    assert_eq!(m.n_targets(), 2);
    assert_eq!(m.n_features(), K);
    assert_eq!(m.n_outputs(), 2);
    let r = probe_with(m, 2, Some(&SgtRegressor::n_eff));
    assert_eq!(r.kind, "sgt_regressor");
    assert_eq!(r.pred_len, 2);
    assert_eq!(r.n_eff, vec![0.0, 1.0, 2.0, 40.0]);
    assert_eq!(r.after_gap, r.before_gap + 1.0);
    assert!(r.roundtrips);
}

#[test]
fn sgt_regressor_predict_is_the_step() {
    for radius in [None, Some(0.5)] {
        let cfg = SgtRegressorCfg {
            radius,
            ..sgt_regressor_cfg()
        };
        predict_is_the_step_without_the_step(move || SgtRegressor::new(cfg.clone()).unwrap(), 2, false);
    }
}

#[test]
fn sgt_classifier_recovers_from_bounded_extremes() {
    let mut rows = bounded_script(1);
    for r in &mut rows {
        r.y = vec![Some(f64::from(r.y[0].unwrap() > 0.0))];
    }
    stays_finite_over(&rows, || SgtClassifier::new(sgt_classifier_cfg()).unwrap());
}

#[test]
fn sgt_regressor_recovers_from_bounded_extremes() {
    stays_finite_over(&bounded_script(2), || {
        SgtRegressor::new(sgt_regressor_cfg()).unwrap()
    });
}

#[test]
fn amrules() {
    let m = AmRules::new(amrules_cfg()).unwrap();
    assert_eq!(m.n_targets(), 2);
    assert_eq!(m.n_features(), K);
    assert_eq!(m.n_outputs(), 2);
    let r = probe_with(m, 2, Some(&AmRules::n_eff));
    assert_eq!(r.kind, "amrules");
    assert_eq!(r.pred_len, 2);
    assert_eq!(r.n_eff, vec![0.0, 1.0, 2.0, 40.0]);
    assert_eq!(r.after_gap, r.before_gap + 1.0);
    assert!(r.roundtrips);
}

#[test]
fn amrules_predict_is_the_step() {
    for (ordered, radius) in [(true, None), (false, Some(0.5))] {
        let cfg = AmRulesCfg {
            ordered_rule_set: ordered,
            radius,
            ..amrules_cfg()
        };
        predict_is_the_step_without_the_step(move || AmRules::new(cfg.clone()).unwrap(), 2, false);
    }
}

#[test]
fn amrules_recovers_from_bounded_extremes() {
    stays_finite_over(&bounded_script(2), || AmRules::new(amrules_cfg()).unwrap());
}

#[test]
fn arf_classifier() {
    let m = ArfClassifier::new(arf_classifier_cfg()).unwrap();
    assert_eq!(m.n_targets(), 1);
    assert_eq!(m.n_features(), K);
    assert_eq!(m.n_outputs(), 3);
    let r = probe_with(m, 1, Some(&ArfClassifier::n_eff));
    assert_eq!(r.kind, "arf_classifier");
    assert_eq!(r.pred_len, 3);
    assert_eq!(r.n_eff, vec![0.0, 1.0, 2.0, 40.0]);
    assert_eq!(r.after_gap, r.before_gap + 1.0);
    assert!(r.roundtrips);
}

#[test]
fn arf_classifier_predict_is_the_step() {
    for (n_classes, weighted_vote) in [(2, true), (3, false)] {
        let cfg = ArfClassifierCfg {
            n_classes,
            weighted_vote,
            ..arf_classifier_cfg()
        };
        predict_is_the_step_without_the_step(move || ArfClassifier::new(cfg.clone()).unwrap(), 1, true);
    }
}

#[test]
fn arf_regressor() {
    let m = ArfRegressor::new(arf_regressor_cfg()).unwrap();
    assert_eq!(m.n_targets(), 2);
    assert_eq!(m.n_features(), K);
    assert_eq!(m.n_outputs(), 2);
    let r = probe_with(m, 2, Some(&ArfRegressor::n_eff));
    assert_eq!(r.kind, "arf_regressor");
    assert_eq!(r.pred_len, 2);
    assert_eq!(r.n_eff, vec![0.0, 1.0, 2.0, 40.0]);
    assert_eq!(r.after_gap, r.before_gap + 1.0);
    assert!(r.roundtrips);
}

#[test]
fn arf_regressor_predict_is_the_step() {
    for (aggregation, radius) in [(ArfAggregation::Median, None), (ArfAggregation::Mean, Some(0.5))] {
        let cfg = ArfRegressorCfg {
            aggregation,
            radius,
            ..arf_regressor_cfg()
        };
        predict_is_the_step_without_the_step(move || ArfRegressor::new(cfg.clone()).unwrap(), 2, false);
    }
}

#[test]
fn arf_classifier_recovers_from_bounded_extremes() {
    let mut rows = bounded_script(1);
    for r in &mut rows {
        r.y = vec![Some(f64::from(r.y[0].unwrap() > 0.0))];
    }
    stays_finite_over(&rows, || ArfClassifier::new(arf_classifier_cfg()).unwrap());
}

#[test]
fn arf_regressor_recovers_from_bounded_extremes() {
    stays_finite_over(&bounded_script(2), || {
        ArfRegressor::new(arf_regressor_cfg()).unwrap()
    });
}
