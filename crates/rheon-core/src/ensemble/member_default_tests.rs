//! What an [`EnsembleMember`] says of itself where its kind has no first rows
//! to refit, no state the rows size and no setting to lower: nothing to wait
//! for, nothing past a cap, no warning and no way to hold less. The
//! wrappers read these answers, so a member that claimed otherwise would
//! change a wrapper's cap, warnings and refusals.

use super::{
    BaggingRegressorModel, EnsembleBase, EnsembleMember, OnlineBaggingRegressor,
    OnlineBaggingRegressorCfg, OnlineModelMember,
};
use crate::model::OnlineModel;
use crate::{Decay, HoeffdingTreeClassifier, HoeffdingTreeClassifierCfg, Pa, PaCfg, PaMode};

fn pa() -> Pa {
    Pa::new(PaCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        mode: PaMode::Pa1,
        c: 1.0,
        eps: 0.1,
        min_weight: 0.0,
        constraint: None,
        standardize: false,
        average: false,
        eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
    })
    .unwrap()
}

fn says_nothing<M: EnsembleMember>(mut m: M, what: &str) {
    assert!(!m.member_refit_waits(), "{what}: no refit to wait for");
    assert_eq!(m.member_over_cap(), None, "{what}: no row past a cap");
    assert!(!m.member_take_warning(), "{what}: no warning to take");
    assert!(!m.member_warned(), "{what}: no warning said");
    for share in [0, 1 << 20, u64::MAX] {
        assert_eq!(m.member_lower(share), None, "{what}: no setting to lower");
    }
}

#[test]
fn a_learner_with_no_refit_no_row_sized_state_and_nothing_to_lower_says_so() {
    let tree = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 2,
        n_classes: 2,
        ..Default::default()
    })
    .unwrap();
    says_nothing(pa(), "pa");
    says_nothing(OnlineModelMember(pa()), "pa as a plain model");
    says_nothing(tree, "hoeffding tree");
}

/// A wrapper over such a base has no member that has warned, and its refusal
/// of a cap too small for its members names raising the cap or reducing
/// `n_models`, with no setting of the base to lower.
#[test]
fn a_wrapper_over_such_a_base_reports_no_warning_and_names_no_setting_to_lower() {
    let base = || EnsembleBase::Pa(Box::new(pa()));
    let cfg = OnlineBaggingRegressorCfg {
        n_models: 3,
        ..Default::default()
    };
    let mut bag = BaggingRegressorModel::over(cfg.clone(), base()).unwrap();
    for i in 0..5 {
        let x = [f64::from(i), 1.0];
        bag.step_row_into(&x, &[Some(1.0)], 1.0, 1.0, &mut Default::default());
    }
    assert!(!bag.state_warned());
    assert_eq!(bag.take_state_warning(), None);

    let small = OnlineBaggingRegressorCfg {
        max_state_bytes: Some(512),
        ..cfg
    };
    let refusal = OnlineBaggingRegressor::new(small, base()).unwrap_err();
    assert!(refusal.contains(" or reduce n_models."), "{refusal}");
    assert!(!refusal.contains(", or reduce"), "{refusal}");
}
