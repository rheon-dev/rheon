//! A state under `smooth_span` holds its smoother: one without it would run
//! on and write fewer outputs a row than the model declares.

use super::tests_522::given_cfg;
use super::*;
use crate::OnlineModel;

fn cfg(extras: Option<HmmCfgExtras>) -> HmmCfg {
    let mut cfg = given_cfg(2, 2, HmmCovariance::Spherical, f64::INFINITY);
    cfg.extras = extras.map(Box::new);
    cfg
}

fn span() -> HmmCfgExtras {
    HmmCfgExtras {
        smooth_span: Some(3.0),
        ..Default::default()
    }
}

/// The Markov-switching regression, which loads by a check of its own.
fn switching(smooth_span: Option<f64>) -> HmmCfg {
    let mut cfg = given_cfg(1, 2, HmmCovariance::Full, f64::INFINITY);
    (cfg.means, cfg.covs) = (None, None);
    cfg.extras = Some(Box::new(HmmCfgExtras {
        smooth_span,
        switching: Some(Box::new(SwitchingCfg {
            intercept: true,
            order: 0,
            switching: vec![true; 2],
            switching_variance: true,
            coefs: None,
            variances: None,
        })),
        ..Default::default()
    }));
    cfg
}

/// Without its smoother, the state's own load.
fn without_its_smoother(mut m: Hmm) -> bool {
    m.extras.as_mut().expect("a smoother is kept").smoother = None;
    Hmm::restore(&m.state()).is_ok()
}

#[test]
fn a_state_under_a_span_without_its_smoother_is_refused() {
    for cfg in [cfg(Some(span())), switching(Some(3.0))] {
        let m = Hmm::new(cfg).unwrap();
        assert!(Hmm::restore(&m.state()).is_ok(), "as saved");
        assert!(!without_its_smoother(m));
    }
}

#[test]
fn a_state_with_no_smoothing_needs_none() {
    for cfg in [cfg(None), switching(None)] {
        let m = Hmm::new(cfg).unwrap();
        assert!(m.smoother().is_none());
        assert!(Hmm::restore(&m.state()).is_ok());
    }
}
