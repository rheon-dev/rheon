//! A model that keeps [`OnlineModel`]'s own answer says no snapshot of its
//! outgrows anything.

use crate::{Decay, OnlineModel, Rls, RlsCfg, WindowGrowth};

#[test]
fn the_default_outgrows_nothing() {
    let m = Rls::new(RlsCfg {
        n_features: 1,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(30.0),
        delta: 1.0,
        coef_prior: None,
        min_weight: 0.0,
        constraints: None,
    })
    .unwrap();
    let parts = WindowGrowth {
        parts: true,
        weighs: true,
    };
    assert_eq!(m.window_could_outgrow(1 << 40, parts), None);
}
