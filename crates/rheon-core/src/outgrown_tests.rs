use crate::hoeffding_tree_classifier::HoeffdingTreeClassifierCfg;
use crate::hoeffding_tree_regressor::HoeffdingTreeRegressorCfg;
use crate::{HoeffdingTreeClassifier, HoeffdingTreeRegressor, ModelState, OnlineModel, State};

/// A step in `x` on each side of 0, so a tree splits, over `n` rows.
fn rows(n: usize) -> impl Iterator<Item = ([f64; 2], f64)> {
    (0..n).map(|i| {
        let u = (i as f64 * 0.618_033_988_75).fract() * 2.0 - 1.0;
        let v = (i as f64 * 0.754_877_666_25).fract() * 2.0 - 1.0;
        ([u, v], f64::from((u > 0.0) != (v > 0.2)))
    })
}

fn regressor(cap: Option<u64>) -> HoeffdingTreeRegressor {
    let cfg = HoeffdingTreeRegressorCfg {
        n_features: 2,
        n_targets: 2,
        max_state_bytes: cap,
        ..Default::default()
    };
    let mut m = HoeffdingTreeRegressor::new(cfg).unwrap();
    for (x, y) in rows(6000) {
        m.step(&x, &[Some(y), Some(3.0 * x[0])], 1.0, 1.0);
    }
    m
}

fn classifier(cap: Option<u64>) -> HoeffdingTreeClassifier {
    let cfg = HoeffdingTreeClassifierCfg {
        n_features: 2,
        n_classes: 2,
        max_state_bytes: cap,
        ..Default::default()
    };
    let mut m = HoeffdingTreeClassifier::new(cfg).unwrap();
    for (x, y) in rows(6000) {
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    m
}

/// `model`'s state as schema 72 wrote it, under the cap it carries.
fn at(schema_version: u32, model: ModelState) -> State {
    State {
        schema_version,
        model,
    }
}

/// The bytes asked for are the least cap a tree restores under: a byte less
/// is refused, and a state saved since the count is not asked.
#[test]
fn a_trees_bytes_are_the_least_cap_it_restores_under() {
    let r = ModelState::HoeffdingTreeRegressor(Box::new(regressor(None)));
    let c = ModelState::HoeffdingTreeClassifier(Box::new(classifier(None)));
    for model in [r, c] {
        assert_eq!(at(73, model.clone()).outgrown_bytes(), None);
        let need = at(72, model.clone()).outgrown_bytes().unwrap();
        for (cap, loads) in [(need, true), (need - 1, false)] {
            let mut s = at(crate::SCHEMA_VERSION, model.clone());
            let restores = |s: &State| match &s.model {
                ModelState::HoeffdingTreeRegressor(_) => HoeffdingTreeRegressor::restore(s).is_ok(),
                _ => HoeffdingTreeClassifier::restore(s).is_ok(),
            };
            match &mut s.model {
                ModelState::HoeffdingTreeRegressor(m) => m.cfg.max_state_bytes = Some(cap),
                ModelState::HoeffdingTreeClassifier(m) => m.cfg.max_state_bytes = Some(cap),
                _ => unreachable!(),
            }
            assert_eq!(restores(&s), loads, "{cap} of {need}");
            s.lift_cap(need);
            assert!(restores(&s), "lifted");
        }
    }
}

/// A cap is lifted and never lowered, and a default that holds is left
/// unwritten.
#[test]
fn a_cap_is_only_ever_raised() {
    let cap = |s: &State| match &s.model {
        ModelState::HoeffdingTreeClassifier(m) => m.cfg.max_state_bytes,
        _ => unreachable!(),
    };
    let state = |c| {
        let m = classifier(c);
        at(72, ModelState::HoeffdingTreeClassifier(Box::new(m)))
    };
    let mut s = state(Some(5000));
    s.lift_cap(4999);
    assert_eq!(cap(&s), Some(5000));
    s.lift_cap(5001);
    assert_eq!(cap(&s), Some(5001));
    let mut s = state(None);
    s.lift_cap(crate::DEFAULT_STATE_BYTES);
    assert_eq!(cap(&s), None);
    s.lift_cap(crate::DEFAULT_STATE_BYTES + 1);
    assert_eq!(cap(&s), Some(crate::DEFAULT_STATE_BYTES + 1));
}
