//! Review 584's `hmm` findings (M2), each test written before its fix: it
//! failed on the build before it, for the review's reason.

use super::*;
use crate::OnlineModel;

fn cfg(d: usize) -> HmmCfg {
    HmmCfg {
        n_features: d,
        k: 2,
        decay: Decay::Halflife(50.0),
        covariance: Covariance::Full,
        precision_prior: 1e-3,
        min_weight: 0.0,
        learn: true,
        transition_prior: 1.0,
        transition: None,
        means: None,
        covs: None,
        warm_rows: 10,
        seed_rule: SeedRule::First,
        seed: 7,
        tvtp: None,
        prior_rows: None,
        warm_clock: None,
        extras: None,
    }
}

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64) / ((1u64 << 53) as f64)
}

/// M2-4: at `means_weight = 0` the given means weigh nothing, so the
/// first learned row's step has `a = 0, b = 1` and every state with any
/// posterior took that row as its mean: after one row all the means were
/// equal. A weight of 0 is refused, by name and with the reason, in every
/// shape; the default weight keeps the states apart.
#[test]
fn a_means_weight_of_zero_is_refused() {
    for covariance in [Covariance::Full, Covariance::Diagonal, Covariance::Spherical] {
        let with = |mw: Option<f64>| HmmCfg {
            covariance,
            means: Some(vec![-1.0, 1.0]),
            covs: Some(vec![1.0, 1.0]),
            extras: mw.map(|mw| {
                Box::new(HmmCfgExtras {
                    means_weight: Some(mw),
                    ..Default::default()
                })
            }),
            ..cfg(1)
        };
        let e = Hmm::new(with(Some(0.0))).unwrap_err();
        assert!(e.contains("means_weight must be finite and above 0"), "{e}");
        let mut m = Hmm::new(with(None)).unwrap();
        m.step(&[0.3], &[], 1.0, 1.0);
        let (a, b) = (m.state_means(0)[0], m.state_means(1)[0]);
        assert!((a - b).abs() > 0.5, "{covariance:?}: {a} {b}");
    }
}

/// M2-5: `warm_rows` sized a buffer nothing held, where `kmeans` holds
/// its own to [`crate::KMeans::WARM_BUDGET_MIB`] when the spec is built. A
/// `warm_rows` past it is refused in `kmeans`' words; the largest that fits
/// is taken.
#[test]
fn warm_rows_past_the_warm_up_budget_is_refused() {
    let d = 50;
    let row = crate::KMeans::warm_mib(1, d);
    let most = (crate::KMeans::WARM_BUDGET_MIB / row).floor() as usize;
    let e = Hmm::new(HmmCfg {
        warm_rows: 1_000_000_000,
        ..cfg(d)
    })
    .unwrap_err();
    assert!(e.contains("which seed the states, would take"), "{e}");
    assert!(e.contains(&format!("Set warm_rows to {most} or below")), "{e}");
    assert!(
        Hmm::new(HmmCfg {
            warm_rows: most + 1,
            ..cfg(d)
        })
        .is_err()
    );
    assert!(
        Hmm::new(HmmCfg {
            warm_rows: most,
            ..cfg(d)
        })
        .is_ok()
    );
    // A warm-up over a span is held as the rows come, not here.
    assert!(
        Hmm::new(HmmCfg {
            warm_rows: 1_000_000_000,
            warm_clock: Some(5.0),
            ..cfg(d)
        })
        .is_ok()
    );
}
