//! The closed set of bases: two of a kind hold the same settings only where
//! their configurations do, and a base as a member is the model inside it.

use super::*;
use crate::{
    Covariance, Decay, EwClass, EwClassCfg, EwRidge, EwRidgeCfg, Ftrl, FtrlCfg, FtrlLoss,
    HoeffdingTreeClassifier, HoeffdingTreeClassifierCfg, HoeffdingTreeRegressor,
    HoeffdingTreeRegressorCfg, HuberScale, KernelKind, Krls, KrlsCfg, LearningRate, Pa, PaCfg,
    PaMode, RegLeafPrediction, Rls, RlsCfg, Sgd, SgdCfg, SgdLoss, TargetGaps, WindowClosed,
};

fn decay() -> Decay {
    Decay::Halflife(20.0)
}

fn ridge(alpha: f64, n_targets: usize) -> EnsembleBase {
    EnsembleBase::EwRidge(Box::new(
        EwRidge::new(EwRidgeCfg {
            n_features: 3,
            n_targets,
            fit_intercept: true,
            decay: decay(),
            ridge: vec![alpha],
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
        .unwrap(),
    ))
}

fn rls(delta: f64) -> EnsembleBase {
    EnsembleBase::Rls(Box::new(
        Rls::new(RlsCfg {
            n_features: 3,
            n_targets: 1,
            fit_intercept: true,
            decay: decay(),
            delta,
            coef_prior: None,
            min_weight: 0.0,
            constraints: None,
        })
        .unwrap(),
    ))
}

fn ftrl(alpha: f64) -> EnsembleBase {
    EnsembleBase::Ftrl(Box::new(
        Ftrl::new(FtrlCfg {
            n_features: 3,
            n_targets: 1,
            fit_intercept: true,
            decay: decay(),
            alpha,
            beta: 1.0,
            l1: 0.0,
            l2: 0.1,
            min_weight: 0.0,
            strict_binary: false,
            loss: FtrlLoss::Squared,
            standardize: false,
            max_step: None,
        })
        .unwrap(),
    ))
}

fn sgd(rate: f64) -> EnsembleBase {
    EnsembleBase::Sgd(Box::new(
        Sgd::new(SgdCfg {
            n_features: 3,
            n_targets: 1,
            fit_intercept: true,
            decay: decay(),
            loss: SgdLoss::Squared,
            learning_rate: rate,
            schedule: LearningRate::AdaGrad,
            l2: 0.0,
            min_weight: 0.0,
            clip_gradient: 1e3,
            constraint: None,
            standardize: true,
            strict_binary: false,
            huber_scale: HuberScale::Rms,
            huber_scale_decay: None,
            refit_rows: 0,
            min_weight_holds_learning: false,
            target_spread: true,
            mad_anchor: false,
            refit_clock: None,
            max_state_bytes: None,
            average: false,
            invariant: false,
            l1: 0.0,
            start_outlier_threshold: crate::SGD_START_OUTLIER_THRESHOLD,
            eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
        })
        .unwrap(),
    ))
}

fn pa(c: f64) -> EnsembleBase {
    EnsembleBase::Pa(Box::new(
        Pa::new(PaCfg {
            n_features: 3,
            n_targets: 1,
            fit_intercept: true,
            decay: decay(),
            mode: PaMode::Pa1,
            c,
            eps: 0.1,
            min_weight: 0.0,
            constraint: None,
            standardize: true,
            average: false,
            eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
        })
        .unwrap(),
    ))
}

fn ew_class(prior: f64) -> EnsembleBase {
    EnsembleBase::EwClass(Box::new(
        EwClass::new(EwClassCfg {
            n_features: 3,
            n_classes: 3,
            decay: decay(),
            min_weight: 0.0,
            covariance: Covariance::Diagonal,
            precision_prior: prior,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            shrinkage: None,
        })
        .unwrap(),
    ))
}

fn krls(ridge: f64) -> EnsembleBase {
    EnsembleBase::Krls(Box::new(
        Krls::new(KrlsCfg {
            n_features: 3,
            n_targets: 1,
            fit_intercept: true,
            kernel: KernelKind::Rbf,
            gamma: Some(0.5),
            scale_precision: None,
            scale_drift_factor: None,
            degree: None,
            coef0: None,
            ridge,
            max_atoms: Some(5),
            ald_threshold: Some(1e-3),
            window_rows: None,
            window_clock: None,
            closed: WindowClosed::Right,
            decay: decay(),
            min_weight: 0.0,
            emit_n_atoms: false,
            max_state_bytes: None,
        })
        .unwrap(),
    ))
}

fn clf_tree(grace: f64) -> EnsembleBase {
    EnsembleBase::HoeffdingTreeClassifier(Box::new(
        HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            n_features: 3,
            n_classes: 3,
            grace_period: grace,
            min_weight: 0.0,
            ..Default::default()
        })
        .unwrap(),
    ))
}

fn reg_tree(grace: f64) -> EnsembleBase {
    EnsembleBase::HoeffdingTreeRegressor(Box::new(
        HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
            n_features: 3,
            n_targets: 2,
            grace_period: grace,
            leaf_prediction: RegLeafPrediction::Mean,
            ..Default::default()
        })
        .unwrap(),
    ))
}

#[test]
fn a_base_holds_its_own_settings_and_no_other() {
    type Make = fn(f64) -> EnsembleBase;
    let kinds: [(Make, f64, f64); 8] = [
        (|a| ridge(a, 2), 0.1, 0.2),
        (rls, 100.0, 200.0),
        (ftrl, 0.1, 0.2),
        (sgd, 0.05, 0.1),
        (pa, 1.0, 2.0),
        (ew_class, 1e-2, 1e-1),
        (krls, 0.5, 1.0),
        (clf_tree, 100.0, 200.0),
    ];
    for (i, (make, a, b)) in kinds.iter().enumerate() {
        assert!(make(*a).same_settings(&make(*a)), "kind {i}");
        assert!(!make(*a).same_settings(&make(*b)), "kind {i}");
    }
    assert!(reg_tree(100.0).same_settings(&reg_tree(100.0)));
    assert!(!reg_tree(100.0).same_settings(&reg_tree(200.0)));
    assert!(!ridge(0.1, 2).same_settings(&rls(100.0)));
}

fn row(i: usize) -> [f64; 3] {
    let t = i as f64;
    [(0.3 * t).sin(), (0.7 * t).cos(), (0.11 * t).sin()]
}

/// What a learner answers, as a member.
fn read<M: EnsembleMember>(m: &M, x: &[f64]) -> (usize, usize, usize, Vec<f64>) {
    let mut s = Step::default();
    m.member_predict_into(x, 1.0, &mut s);
    (
        m.member_n_features(),
        m.member_n_targets(),
        m.member_n_outputs(),
        s.pred,
    )
}

/// A base is the model inside it: its counts, its read, its pair, its
/// learning by rows and by counts, and its bytes.
#[test]
fn a_base_is_the_model_inside_it() {
    let trees = [clf_tree(40.0), reg_tree(40.0), ridge(0.1, 2)];
    for mut base in trees {
        let mut inner = base.clone();
        for i in 0..150 {
            let x = row(i);
            let y: Vec<Option<f64>> = match &base {
                EnsembleBase::HoeffdingTreeClassifier(_) => vec![Some((i % 3) as f64)],
                _ => vec![Some(x[0] + x[1]), Some(x[2])],
            };
            let k = 1 + (i % 3) as u64;
            let mut s = Step::default();
            if i % 2 == 0 {
                base.member_step_into(&x, &y, 1.0, 1.0, &mut s);
            } else {
                base.member_step_repeated_into(&x, &y, 1.0, 1.0, k, &mut s);
            }
            macro_rules! learn {
                ($m:expr) => {
                    if i % 2 == 0 {
                        $m.member_step_into(&x, &y, 1.0, 1.0, &mut s);
                    } else {
                        $m.member_step_repeated_into(&x, &y, 1.0, 1.0, k, &mut s);
                    }
                };
            }
            match &mut inner {
                EnsembleBase::HoeffdingTreeClassifier(m) => learn!(**m),
                EnsembleBase::HoeffdingTreeRegressor(m) => learn!(**m),
                EnsembleBase::EwRidge(m) => learn!(**m),
                _ => unreachable!(),
            }
        }
        assert_eq!(base, inner);
        let x = row(151);
        macro_rules! same {
            ($m:expr) => {{
                assert_eq!(read(&base, &x), read(&$m, &x));
                assert_eq!(base.member_state_bytes(), $m.member_state_bytes());
                assert!(base.member_state_bytes() > 1);
                assert_eq!(base.member_reserved_bytes(), $m.member_reserved_bytes());
                assert!(base.member_reserved_bytes() > 1);
                assert_eq!(base.member_sound(), $m.member_sound());
                assert!(base.member_sound());
                let (mut a, mut b) = (Step::default(), Step::default());
                let (mut p, mut q) = ([0.0; 6], [0.0; 6]);
                let got = base.member_predict_pair_into(&x, 1.0, &mut a, &mut p);
                let want = $m.member_predict_pair_into(&x, 1.0, &mut b, &mut q);
                assert_eq!((got, p), (want, q));
                got
            }};
        }
        let paired = match &inner {
            EnsembleBase::HoeffdingTreeClassifier(m) => same!(**m),
            EnsembleBase::HoeffdingTreeRegressor(m) => same!(**m),
            EnsembleBase::EwRidge(m) => same!(**m),
            _ => unreachable!(),
        };
        assert_eq!(
            paired,
            matches!(base, EnsembleBase::HoeffdingTreeClassifier(_))
        );
    }
}

/// A base refuses a cap its model does, and an unsound model is told through
/// it.
#[test]
fn a_base_passes_on_its_models_refusals() {
    let mut base = clf_tree(40.0);
    assert!(base.member_set_state_cap(Some(1)).is_err());
    assert_eq!(base.member_set_state_cap(Some(1 << 20)), Ok(()));
    let EnsembleBase::HoeffdingTreeClassifier(tree) = &base else {
        unreachable!()
    };
    let damaged = EnsembleBase::HoeffdingTreeClassifier(Box::new(
        crate::ensemble::mutant_q_tests::without_features(&**tree),
    ));
    assert!(!damaged.member_sound());
}
