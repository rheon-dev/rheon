//! Which settings count as given states, so that no warm-up is held.

use super::*;

fn cfg(means: Option<Vec<f64>>, covs: Option<Vec<f64>>) -> HmmCfg {
    HmmCfg {
        n_features: 1,
        k: 2,
        decay: Decay::Halflife(100.0),
        covariance: HmmCovariance::Full,
        precision_prior: 1e-3,
        min_weight: 0.0,
        learn: true,
        transition_prior: 1.0,
        transition: None,
        means,
        covs,
        // Far past the warm-up's budget.
        warm_rows: 1 << 40,
        seed_rule: SeedRule::First,
        seed: 7,
        tvtp: None,
        prior_rows: None,
        warm_clock: None,
        extras: None,
    }
}

/// With means and covs both given no row is held for seeding, whatever
/// `warm_rows` says. With one of them alone the states are not given, and the
/// rows are held to their budget.
#[test]
fn only_means_and_covs_together_are_given_states() {
    let (means, covs) = (vec![0.0, 1.0], vec![1.0, 1.0]);
    assert_eq!(
        cfg(Some(means.clone()), Some(covs.clone())).refuse_warm_rows(),
        Ok(())
    );
    for alone in [
        cfg(Some(means), None),
        cfg(None, Some(covs)),
        cfg(None, None),
    ] {
        let why = alone.refuse_warm_rows().unwrap_err();
        assert!(why.contains("seed the states"), "{why}");
    }
}
