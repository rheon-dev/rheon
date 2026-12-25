//! A state's shape, the older floor a load fills, what a row of no positive
//! weight learns, and what the model reports of its own size.

use super::*;
use crate::{EwCovDiag, ModelState, OnlineModel};

use GmmCovariance::{Full, Spherical};

/// A started spherical mixture of two components of three features.
fn started() -> Gmm {
    let mut g = Gmm::new(GmmCfg::new(3, 2, Spherical)).unwrap();
    let e = |m: f64| EwCovDiag::at_moments(3, 4.0, &[m; 3], &[1.0; 3]);
    g.comps = Some(Comps::Spherical(vec![e(0.0), e(1.0)]));
    g.reg_floor = vec![0.5; 3];
    g.n = 8.0;
    g
}

/// A spherical mixture's state is held to its components, their width and one
/// floor for every feature.
#[test]
fn a_spherical_state_of_the_wrong_shape_is_refused() {
    assert!(started().has_shape());
    let e = |k: usize| EwCovDiag::at_moments(k, 4.0, &vec![0.0; k], &vec![1.0; k]);
    for comps in [vec![e(3)], vec![e(2), e(2)], vec![e(3), e(2)]] {
        let mut bad = started();
        bad.comps = Some(Comps::Spherical(comps));
        assert!(!bad.has_shape());
    }
    let mut bad = started();
    bad.comps = Some(Comps::Diag(vec![e(3), e(3)]));
    assert!(!bad.has_shape(), "another covariance's components");
    let mut bad = started();
    bad.reg_floor = vec![0.5, 0.5, 0.25];
    assert!(!bad.has_shape(), "unequal floors");
}

/// The last try's full fits hold `k × k` numbers a component.
#[test]
fn a_full_fit_of_the_wrong_width_is_refused() {
    let fit = |c: usize, n: usize| Fit {
        weights: vec![0.5; c],
        means: vec![0.0; c * 3],
        covs: vec![0.0; n],
        mass: vec![1.0; c],
        eff: vec![1.0; c],
    };
    let mut g = Gmm::new(GmmCfg::new(3, 2, Full)).unwrap();
    g.buf_x = vec![0.0; 6];
    g.buf_w = vec![1.0; 2];
    g.last_fit = Some((fit(2, 18), 2));
    g.last_fewer = Some(fit(1, 9));
    assert!(g.has_shape());
    g.last_fit = Some((fit(2, 11), 2));
    assert!(!g.has_shape());
}

/// A state of a release before schema 74 (72 the last) holds no floor vector
/// and is read with its absolute `reg_covar` in every entry; a later one
/// without a floor is damaged.
#[test]
fn only_an_older_state_has_its_floor_filled_from_reg_covar() {
    let mut g = started();
    g.cfg.reg_covar = GmmRegCovar::Absolute(0.5);
    g.reg_floor.clear();
    for (version, ok) in [(72, true), (75, false), (crate::SCHEMA_VERSION, false)] {
        let mut s = g.state();
        s.schema_version = version;
        match Gmm::restore(&s) {
            Ok(m) => {
                assert!(ok, "{version}");
                assert_eq!(m.reg_floor, [0.5; 3]);
            }
            Err(e) => assert!(!ok, "{version}: {e}"),
        }
    }
    assert!(matches!(g.state().model, ModelState::Gmm(_)));
}

/// A row of a weight that is not above 0 ages the model and learns nothing.
#[test]
fn a_row_of_no_positive_weight_learns_nothing() {
    for weight in [0.0, -1.0] {
        let mut g = started();
        g.cfg.decay = Decay::Halflife(1.0);
        g.step(&[0.0; 3], &[], 1.0, weight);
        assert_eq!(g.n, 4.0, "{weight}");
    }
}

/// What the model reports of its size: its slots, features and no targets; a
/// cap as set, the default without one.
#[test]
fn the_model_reports_its_slots_and_takes_its_cap() {
    let mut g = Gmm::new(GmmCfg::new(3, 2, Full)).unwrap();
    assert_eq!((g.n_targets(), g.n_features(), g.n_outputs()), (0, 3, 5));
    assert_eq!(Gmm::labels(2), ["cluster", "loglik", "dist", "p_0", "p_1"]);
    g.set_state_cap(Some(1234));
    assert_eq!(g.cfg.max_state_bytes, 1234);
    g.set_state_cap(None);
    assert_eq!(
        g.cfg.max_state_bytes,
        crate::clock_span::DEFAULT_STATE_BYTES
    );
}
