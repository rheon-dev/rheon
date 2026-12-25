//! The byte counts a model reports and is held to, its smoothed read, and the
//! cap a caller sets.

use super::*;
use crate::OnlineModel;
use crate::hmm::options::HmmCfgExtras;
use crate::hmm::smooth::HmmSmoother;
use crate::hmm::switching::SwitchingCfg;

fn cfg(k: usize, d: usize) -> HmmCfg {
    HmmCfg {
        n_features: d,
        k,
        decay: Decay::Halflife(100.0),
        covariance: HmmCovariance::Full,
        precision_prior: 1e-3,
        min_weight: 0.0,
        learn: true,
        transition_prior: 1.0,
        transition: None,
        means: None,
        covs: None,
        warm_rows: 40,
        seed_rule: SeedRule::First,
        seed: 7,
        tvtp: None,
        prior_rows: None,
        warm_clock: None,
        extras: None,
    }
}

/// `24 K² + 8 K (d (d + 1)/2 + 2 d)`, and a smoother's and a regression's
/// counts as their checked forms give them.
#[test]
fn the_byte_counts_are_their_parts() {
    assert_eq!(
        Hmm::checked_chain_bytes(3, 4),
        Some(24 * 9 + 8 * 3 * (10 + 8))
    );
    assert_eq!(Hmm::chain_bytes(3, 4), 24 * 9 + 8 * 3 * (10 + 8));
    assert_eq!(
        Hmm::smoother_bytes(3, 5, true),
        HmmSmoother::bytes(3, 5, true)
    );
    assert!(Hmm::smoother_bytes(3, 5, true) > Hmm::smoother_bytes(3, 5, false));
    let checked = Hmm::checked_regression_bytes(2, 3, 1, true, true);
    assert_eq!(Hmm::regression_bytes(2, 3, 1, true, true), checked.unwrap());
    assert!(checked.unwrap() > 1);
    assert_eq!(
        Hmm::regression_bytes(1 << 28, 1 << 20, 0, true, true),
        u64::MAX
    );
}

/// A warm-up's row is its features; under a target, its regressors, the
/// target and the exogenous value.
#[test]
fn a_warm_up_row_is_counted_by_its_width() {
    let row = |width: u64| 24 + 8 * (width + 1);
    let plain = Hmm::new(cfg(2, 3)).unwrap();
    assert_eq!(plain.warm_bytes(10), 10 * row(3));
    let mut c = cfg(2, 2);
    c.extras = Some(Box::new(HmmCfgExtras {
        switching: Some(Box::new(SwitchingCfg {
            intercept: true,
            order: 0,
            switching: vec![true; 3],
            switching_variance: true,
            coefs: None,
            variances: None,
        })),
        ..Default::default()
    }));
    let target = Hmm::new(c.clone()).unwrap();
    assert_eq!(target.warm_bytes(10), 10 * row(3));
    c.tvtp = Some((vec![0.0; 4], vec![0.0; 4]));
    let exog = Hmm::new(c).unwrap();
    assert_eq!(exog.warm_bytes(10), 10 * row(4));
}

/// A read gave a smoothed posterior where its last `k` outputs are all
/// numbers.
#[test]
fn a_smoothed_read_is_its_last_k_outputs() {
    let m = Hmm::new(cfg(2, 1)).unwrap();
    let nan = f64::NAN;
    assert!(m.smoothed_read(&[nan, 0.5, 0.5]));
    assert!(m.smoothed_read(&[0.5, 0.5]));
    assert!(!m.smoothed_read(&[0.5, 0.5, nan]));
    assert!(!m.smoothed_read(&[0.5, nan, 0.5]));
    assert!(!m.smoothed_read(&[0.5]));
    assert!(!m.smoothed_read(&[]));
}

/// A cap set by a caller is written into the settings, extensions or none.
#[test]
fn a_cap_set_is_the_model_s() {
    let mut m = Hmm::new(cfg(2, 1)).unwrap();
    assert!(m.cfg.extras.is_none());
    m.set_state_cap(None);
    assert!(m.cfg.extras.is_none());
    m.set_state_cap(Some(77_000));
    assert_eq!(m.cfg.max_state_bytes(), Some(77_000));
    m.set_state_cap(Some(88_000));
    assert_eq!(m.cfg.max_state_bytes(), Some(88_000));
    m.set_state_cap(None);
    assert_eq!(m.cfg.max_state_bytes(), None);
}
