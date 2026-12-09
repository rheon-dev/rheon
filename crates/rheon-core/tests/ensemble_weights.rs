//! The ensembles' weights and clock, as every model keeps them.
//!
//! - `min_weight` gates each target on its own labelled weight, the weight
//!   its members learned from, and the row reports that weight
//!   (`Step::target_weight`); a row without a label adds to the shared
//!   weight only. A null the ensemble writes for a cause of its own (no
//!   member reads yet) names it in `withheld`.
//! - A zero-weight row learns nothing and its clock step carries into the
//!   next row's, as a row with no label does: the stream is the same as one
//!   without the row whose next step is the sum of the two.

use rheon_core::{
    BaggingMethod, BoostingMethod, Covariance, Decay, EwClass, EwClassCfg, EwRidge, EwRidgeCfg,
    OnlineBaggingClassifier, OnlineBaggingClassifierCfg, OnlineBaggingRegressor,
    OnlineBaggingRegressorCfg, OnlineBoostingClassifier, OnlineBoostingClassifierCfg, Reason, Step,
    TargetGaps,
};

struct Lcg(u64);

impl Lcg {
    fn u(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn x(&mut self) -> [f64; 3] {
        [
            self.u() * 2.0 - 1.0,
            self.u() * 2.0 - 1.0,
            self.u() * 2.0 - 1.0,
        ]
    }
}

fn ewclass() -> EwClass {
    EwClass::new(EwClassCfg {
        n_features: 3,
        n_classes: 2,
        decay: Decay::Halflife(8.0),
        min_weight: 0.0,
        covariance: Covariance::Diagonal,
        precision_prior: 1e-2,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        shrinkage: None,
    })
    .unwrap()
}

fn ewridge(n_targets: usize) -> EwRidge {
    EwRidge::new(EwRidgeCfg {
        n_features: 3,
        n_targets,
        fit_intercept: true,
        decay: Decay::Halflife(8.0),
        ridge: vec![1e-2],
        feature_sets: vec![],
        standardize: false,
        ridge_scale: false,
        coef_prior: None,
        session_shrink: None,
        long_half_life: None,
        min_weight: 0.0,
        solve_every: 0.0,
        solve_share: None,
        max_rows_between_solves: 1,
        gram_block_rows: 0,
        target_gaps: TargetGaps::OwnRows,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        constraint: None,
        prior_weight: None,
        prior_include_intercept: true,
    })
    .unwrap()
}

fn clf_label(x: &[f64; 3], rng: &mut Lcg) -> f64 {
    f64::from(u8::from((x[0] + 0.5 * x[1] > 0.0) ^ (rng.u() < 0.1)))
}

/// A classifier stream, every other row unlabelled: the gate opens at the
/// 40th labelled row, not at the 40th row.
fn check_clf_gate(name: &str, mut step: impl FnMut(&[f64], &[Option<f64>]) -> Step) {
    let mut rng = Lcg(0x6a7e);
    let mut labelled = 0.0;
    let mut predicted = false;
    for i in 0..300 {
        let x = rng.x();
        let c = clf_label(&x, &mut rng);
        let y = if i % 2 == 0 { Some(c) } else { None };
        let s = step(&x, &[y]);
        assert_eq!(s.n_eff, i as f64, "{name} row {i}: shared weight");
        assert_eq!(
            s.target_weight(0),
            labelled,
            "{name} row {i}: labelled weight"
        );
        if labelled < 40.0 {
            assert!(
                s.pred.iter().all(|p| p.is_nan()),
                "{name} row {i}: predicted at labelled weight {labelled} under min_weight 40"
            );
        } else if labelled >= 60.0 {
            predicted |= s.pred[0].is_finite();
        }
        if i == 0 {
            assert_eq!(s.withheld, Reason::WarmRows, "{name}: no member reads yet");
        }
        if y.is_some() {
            labelled += 1.0;
        }
    }
    assert!(predicted, "{name}: never predicted past the gate");
}

#[test]
fn classifier_ensembles_gate_min_weight_on_the_labelled_weight() {
    let mut bag = OnlineBaggingClassifier::new(
        OnlineBaggingClassifierCfg {
            n_models: 4,
            min_weight: 40.0,
            ..OnlineBaggingClassifierCfg::adwin(2)
        },
        ewclass(),
    )
    .unwrap();
    check_clf_gate("bagging", |x, y| bag.step(x, y, 1.0, 1.0));
    let mut boost = OnlineBoostingClassifier::new(
        OnlineBoostingClassifierCfg {
            n_models: 4,
            min_weight: 40.0,
            method: BoostingMethod::Adwin,
            ..Default::default()
        },
        ewclass(),
    )
    .unwrap();
    check_clf_gate("boosting", |x, y| boost.step(x, y, 1.0, 1.0));
}

/// Two targets, the second labelled one row in three: each target's gate
/// opens at its own 30th labelled row.
#[test]
fn regressor_ensemble_gates_each_target_on_its_own_weight() {
    let mut bag = OnlineBaggingRegressor::new(
        OnlineBaggingRegressorCfg {
            n_targets: 2,
            n_models: 4,
            min_weight: 30.0,
            ..Default::default()
        },
        ewridge(2),
    )
    .unwrap();
    let mut rng = Lcg(0x7a46);
    let mut w = [0.0f64; 2];
    let mut opened = [false; 2];
    for i in 0..300 {
        let x = rng.x();
        let y0 = 2.0 * x[0] - x[1] + 0.1 * rng.u();
        let y1 = -x[2] + 0.5 + 0.1 * rng.u();
        let y = [Some(y0), (i % 3 == 0).then_some(y1)];
        let s = bag.step(&x, &y, 1.0, 1.0);
        for t in 0..2 {
            assert_eq!(s.target_weight(t), w[t], "row {i} target {t}");
            if w[t] < 30.0 {
                assert!(s.pred[t].is_nan(), "row {i} target {t} at weight {}", w[t]);
            } else {
                opened[t] |= s.pred[t].is_finite();
            }
        }
        if w[0] >= 30.0 && w[1] < 30.0 {
            assert!(
                s.pred[0].is_finite(),
                "row {i}: target 0 held back by target 1"
            );
        }
        for t in 0..2 {
            if y[t].is_some() {
                w[t] += 1.0;
            }
        }
    }
    assert!(opened[0] && opened[1]);
}

/// Each ensemble over clock-decayed members: a stream with zero-weight rows
/// (clock step 1 each) against the same stream without them, the next row's
/// step the sum. The two must be the same model, row for row and at the end.
#[test]
fn a_zero_weight_rows_clock_step_carries_into_the_next_row() {
    fn run<S: PartialEq + std::fmt::Debug>(
        name: &str,
        mut with: S,
        mut without: S,
        step: impl Fn(&mut S, &[f64], &[Option<f64>], f64, f64) -> Step,
        label: impl Fn(&[f64; 3], &mut Lcg) -> Vec<Option<f64>>,
    ) {
        let mut rng = Lcg(0x2e60);
        let mut carried = 0.0;
        for i in 0..400 {
            let x = rng.x();
            let y = label(&x, &mut rng);
            if i % 5 == 3 {
                // Its prediction is read; it learns nothing.
                let a = step(&mut with, &x, &y, 1.0, 0.0);
                assert!(a.pred.iter().all(|p| !p.is_infinite()), "{name}");
                carried += 1.0;
                continue;
            }
            let a = step(&mut with, &x, &y, 1.0, 1.0);
            let b = step(&mut without, &x, &y, 1.0 + carried, 1.0);
            carried = 0.0;
            for (p, q) in a.pred.iter().zip(&b.pred) {
                assert_eq!(p.to_bits(), q.to_bits(), "{name} row {i}: {p} != {q}");
            }
        }
        assert_eq!(with, without, "{name}");
    }
    let clf_y = |x: &[f64; 3], r: &mut Lcg| vec![Some(clf_label(x, r))];
    let reg_y = |x: &[f64; 3], r: &mut Lcg| vec![Some(x[0] - 2.0 * x[2] + 0.1 * r.u())];
    for method in [BaggingMethod::Oza, BaggingMethod::Adwin] {
        let cfg = OnlineBaggingClassifierCfg {
            n_models: 4,
            method,
            ..Default::default()
        };
        let m = OnlineBaggingClassifier::new(cfg, ewclass()).unwrap();
        run(
            "bagging classifier",
            m.clone(),
            m,
            |m, x, y, d, w| m.step(x, y, d, w),
            clf_y,
        );
        let cfg = OnlineBaggingRegressorCfg {
            n_models: 4,
            method,
            ..Default::default()
        };
        let m = OnlineBaggingRegressor::new(cfg, ewridge(1)).unwrap();
        run(
            "bagging regressor",
            m.clone(),
            m,
            |m, x, y, d, w| m.step(x, y, d, w),
            reg_y,
        );
    }
    for method in [
        BoostingMethod::Oza,
        BoostingMethod::Adwin,
        BoostingMethod::Bole,
    ] {
        let cfg = OnlineBoostingClassifierCfg {
            n_models: 4,
            method,
            ..Default::default()
        };
        let m = OnlineBoostingClassifier::new(cfg, ewclass()).unwrap();
        run(
            "boosting",
            m.clone(),
            m,
            |m, x, y, d, w| m.step(x, y, d, w),
            clf_y,
        );
    }
}
