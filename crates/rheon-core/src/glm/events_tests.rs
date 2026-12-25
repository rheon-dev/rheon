//! Which models count each target's events, and that a loaded state's counts
//! are of the settings' shape.

use super::*;
use crate::OnlineModel;

fn cfg(family: GlmFamily, link: GlmLink, standardize: bool) -> GlmCfg {
    GlmCfg {
        n_targets: 2,
        link,
        standardize: Some(standardize),
        ..super::tests::cfg_of(family, 2, 0)
    }
}

/// A target's events are counted under the gate for the two links whose
/// information in the intercept is the counts' own: Poisson's log and the
/// binomial's logit.
#[test]
fn events_are_counted_under_the_gate_for_the_poisson_log_and_the_binomial_logit() {
    use GlmFamily as F;
    use GlmLink as L;
    for (family, link, standardize, want) in [
        (F::Poisson, L::Log, true, true),
        (F::Binomial, L::Logit, true, true),
        (F::Binomial, L::Probit, true, false),
        (F::Binomial, L::CLogLog, true, false),
        (F::Gamma, L::Log, true, false),
        (F::Poisson, L::Identity, true, false),
        (F::Poisson, L::Log, false, false),
        (F::Binomial, L::Logit, false, false),
    ] {
        let c = cfg(family, link, standardize);
        assert_eq!(c.counts_events(), want, "{family:?} {link:?} {standardize}");
    }
}

/// A state whose counts of events are not one a target, or are kept by a
/// model that counts none, is damaged.
#[test]
fn a_state_with_the_wrong_counts_of_events_is_refused() {
    let restored = |family, link, counts: Vec<f64>| {
        let mut m = Glm::new(cfg(family, link, true)).unwrap();
        m.step(&[0.5, -1.0], &[Some(1.0), Some(0.0)], 1.0, 1.0);
        m.obs_events = counts;
        Glm::restore(&m.state()).map(|_| ())
    };
    let (poisson, gamma) = (
        (GlmFamily::Poisson, GlmLink::Log),
        (GlmFamily::Gamma, GlmLink::Log),
    );
    assert!(restored(poisson.0, poisson.1, vec![1.0; 2]).is_ok());
    assert!(restored(poisson.0, poisson.1, Vec::new()).is_ok());
    assert!(restored(poisson.0, poisson.1, vec![1.0; 3]).is_err());
    assert!(restored(gamma.0, gamma.1, Vec::new()).is_ok());
    assert!(restored(gamma.0, gamma.1, vec![1.0; 2]).is_err());
}
