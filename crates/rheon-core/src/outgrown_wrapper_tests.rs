//! An online wrapper whose reserve this version counts past the cap it
//! carries: the cap is raised to what holds it, and the wrapper restores.

use crate::hoeffding_tree_classifier::HoeffdingTreeClassifierCfg;
use crate::hoeffding_tree_regressor::HoeffdingTreeRegressorCfg;
use crate::{
    BaggingClassifierModel, BaggingRegressorModel, BoostingClassifierModel, EnsembleBase,
    HoeffdingTreeClassifier, HoeffdingTreeRegressor, ModelState, OnlineBaggingClassifierCfg,
    OnlineBaggingRegressorCfg, OnlineBoostingClassifierCfg, OnlineModel, SCHEMA_VERSION, State,
};

fn classifier() -> EnsembleBase {
    let cfg = HoeffdingTreeClassifierCfg {
        n_features: 2,
        n_classes: 2,
        ..Default::default()
    };
    EnsembleBase::HoeffdingTreeClassifier(Box::new(HoeffdingTreeClassifier::new(cfg).unwrap()))
}

fn regressor() -> EnsembleBase {
    let cfg = HoeffdingTreeRegressorCfg {
        n_features: 2,
        ..Default::default()
    };
    EnsembleBase::HoeffdingTreeRegressor(Box::new(HoeffdingTreeRegressor::new(cfg).unwrap()))
}

/// Each wrapper over two trees, after 300 rows.
fn wrappers() -> Vec<State> {
    let bag = OnlineBaggingClassifierCfg {
        n_models: 2,
        ..Default::default()
    };
    let bag_r = OnlineBaggingRegressorCfg {
        n_models: 2,
        ..Default::default()
    };
    let boost = OnlineBoostingClassifierCfg {
        n_models: 2,
        ..Default::default()
    };
    let mut bag = BaggingClassifierModel::over(bag, classifier()).unwrap();
    let mut bag_r = BaggingRegressorModel::over(bag_r, regressor()).unwrap();
    let mut boost = BoostingClassifierModel::over(boost, classifier()).unwrap();
    for i in 0..300 {
        let u = (f64::from(i) * 0.618_033_988_75).fract() * 2.0 - 1.0;
        let v = (f64::from(i) * 0.754_877_666_25).fract() * 2.0 - 1.0;
        let y = [Some(f64::from(u > 0.1 * v))];
        bag.step(&[u, v], &y, 1.0, 1.0);
        bag_r.step(&[u, v], &y, 1.0, 1.0);
        boost.step(&[u, v], &y, 1.0, 1.0);
    }
    vec![bag.state(), bag_r.state(), boost.state()]
}

/// The bytes the wrapper reserves, and the cap it carries.
fn reserve(s: &State) -> (u64, u64) {
    match &s.model {
        ModelState::OnlineBaggingClassifier(m) => m.reserve_at(s.schema_version),
        ModelState::OnlineBaggingRegressor(m) => m.reserve_at(s.schema_version),
        ModelState::OnlineBoostingClassifier(m) => m.reserve_at(s.schema_version),
        _ => unreachable!(),
    }
    .unwrap()
}

/// `s` carrying `cap`, its members as they are.
fn carrying(s: &State, cap: u64) -> State {
    let mut s = s.clone();
    match &mut s.model {
        ModelState::OnlineBaggingClassifier(m) => m.lift_cap(cap),
        ModelState::OnlineBaggingRegressor(m) => m.lift_cap(cap),
        ModelState::OnlineBoostingClassifier(m) => m.lift_cap(cap),
        _ => unreachable!(),
    }
    s
}

fn restores(s: &State) -> bool {
    match &s.model {
        ModelState::OnlineBaggingClassifier(_) => BaggingClassifierModel::restore(s).is_ok(),
        ModelState::OnlineBaggingRegressor(_) => BaggingRegressorModel::restore(s).is_ok(),
        ModelState::OnlineBoostingClassifier(_) => BoostingClassifierModel::restore(s).is_ok(),
        _ => unreachable!(),
    }
}

/// A byte short of the reserve is refused as it stands, asks for the
/// reserve, and restores once lifted to it, in this schema's file and in the
/// first a wrapper was released in. At the reserve nothing is asked, and the
/// lift, even to a larger cap of the run's, changes nothing.
#[test]
fn a_wrapper_past_its_cap_is_lifted_to_what_it_reserves() {
    for s in wrappers() {
        let what = s.model.kind();
        for schema_version in [76, SCHEMA_VERSION] {
            let s = State {
                schema_version,
                ..s.clone()
            };
            let (need, _) = reserve(&s);
            let holds = carrying(&s, need);
            assert!(restores(&holds), "{what}");
            assert_eq!(holds.outgrown_bytes(), None, "{what}");
            let mut kept = holds.clone();
            kept.lift_outgrown(4 * need);
            assert_eq!(kept, holds, "{what}");

            let mut short = carrying(&s, need - 1);
            assert!(!restores(&short), "{what}");
            assert_eq!(short.outgrown_bytes(), Some(need), "{what}");
            short.lift_outgrown(1);
            assert_eq!(reserve(&short), (need, need), "{what}");
            assert_eq!(short, holds, "{what}");
            assert!(restores(&short), "{what}");
        }
    }
}

/// A wrapper whose bases do not restore asks for nothing: no cap is its cure.
#[test]
fn a_wrapper_whose_bases_do_not_restore_is_left_to_its_refusal() {
    for s in wrappers() {
        let (need, _) = reserve(&s);
        let mut old = carrying(&s, need - 1);
        old.schema_version = 0;
        assert_eq!(old.outgrown_bytes(), None);
        let before = old.clone();
        old.lift_outgrown(4 * need);
        assert_eq!(old, before);
    }
}
