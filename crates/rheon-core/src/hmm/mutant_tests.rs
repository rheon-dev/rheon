//! The HMM's edges: its output count, the state matrix under the diagonal
//! prior, the data weights of a conjugate covariance prior, and a switching
//! model's refusals.

use super::*;
use crate::OnlineModel;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

/// Two regimes at `−1` and `1` in runs of 7 rows.
fn rows(d: usize, n: usize) -> Vec<Vec<f64>> {
    let mut s = 5;
    (0..n)
        .map(|i| {
            let at = if (i / 7) % 2 == 0 { -1.0 } else { 1.0 };
            (0..d).map(|_| at + lcg(&mut s)).collect()
        })
        .collect()
}

fn cfg(d: usize, decay: Decay) -> HmmCfg {
    HmmCfg {
        decay,
        warm_rows: 20,
        ..tests_stabilized::cfg(d, 20.0, HmmCovariance::Full)
    }
}

/// The count of output slots is that of their names.
#[test]
fn every_output_slot_is_counted() {
    for k in [2, 3, 5] {
        for smooth in [false, true] {
            assert_eq!(
                Hmm::n_outputs_with(k, smooth),
                Hmm::labels_with(k, smooth).len(),
                "{k} {smooth}"
            );
        }
    }
    assert_eq!(Hmm::n_outputs_with(3, true), 11);
}

/// A state loaded from a build before the pooled target reads `(W·C +
/// P₀Ψ)/(W + P₀)` with `Ψ` diagonal.
#[test]
fn the_state_matrix_under_the_diagonal_prior_adds_it_to_the_diagonal() {
    let d = 3;
    let m = tests_584::diagonal_target(|| {
        let mut m = Hmm::new(cfg(d, Decay::Halflife(20.0))).unwrap();
        for x in rows(d, 60) {
            m.step(&x, &[], 1.0, 1.0);
        }
        m
    });
    let st = m.stabilized().unwrap();
    assert!(!st.pooled() && st.shape().is_none());
    for s in 0..2 {
        let cov = &m.states[s];
        let (c, w) = (cov.comoments().to_full(), cov.n_eff());
        let got = m.state_matrix(s);
        for i in 0..d {
            for j in 0..=i {
                let prior = if i == j {
                    st.prior_rows * st.psi()[i]
                } else {
                    0.0
                };
                let want = (w * c[i * d + j] + prior) / (w + st.prior_rows);
                assert!(
                    (got[i * d + j] - want).abs() <= 1e-12 * want.abs().max(1.0),
                    "state {s} ({i}, {j}): {} against {want}",
                    got[i * d + j]
                );
            }
        }
    }
}

fn conjugate(d: usize, decay: Decay) -> HmmCfg {
    HmmCfg {
        extras: Some(Box::new(HmmCfgExtras {
            covariance_prior: Some(vec![0.5]),
            covariance_weight: Some(4.0),
            ..Default::default()
        })),
        ..cfg(d, decay)
    }
}

/// Under a conjugate covariance prior the states seeded from the warm-up hold
/// its weight between them.
#[test]
fn the_seeded_states_hold_the_warm_ups_weight() {
    let mut m = Hmm::new(conjugate(2, Decay::Halflife(f64::INFINITY))).unwrap();
    for x in rows(2, 20) {
        m.step(&x, &[], 1.0, 1.0);
    }
    assert!(m.seeded && m.uses_conjugate_covars());
    let held = m.data_w();
    assert!(held.iter().all(|&g| g > 0.0), "{held:?}");
    assert_eq!(held.iter().sum::<f64>(), 20.0);
}

/// Under a conjugate covariance prior a prediction across a gap is the read
/// the step over it gives.
#[test]
fn a_conjugate_priors_prediction_is_the_steps_read() {
    let mut m = Hmm::new(conjugate(2, Decay::Halflife(10.0))).unwrap();
    let data = rows(2, 80);
    for x in &data[..60] {
        m.step(x, &[], 1.0, 1.0);
    }
    for (x, gap) in data[60..].iter().zip([1.0, 7.0, 40.0].iter().cycle()) {
        let want = m.clone().step(x, &[], *gap, 1.0).pred;
        let got = m.predict(x, *gap).pred;
        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(&want) {
            assert!(
                (a - b).abs() <= 1e-12 * b.abs().max(1.0),
                "{got:?} {want:?}"
            );
        }
        m.step(x, &[], *gap, 1.0);
    }
}

/// A model with a target takes no Gaussian state's means or covariances,
/// either alone.
#[test]
fn a_switching_model_refuses_means_or_covs_alone() {
    let switching = || HmmCfg {
        precision_prior: 1e-6,
        warm_rows: 30,
        extras: Some(Box::new(HmmCfgExtras {
            switching: Some(Box::new(SwitchingCfg {
                intercept: true,
                order: 0,
                switching: vec![true; 2],
                switching_variance: true,
                coefs: None,
                variances: None,
            })),
            ..Default::default()
        })),
        ..cfg(1, Decay::Halflife(f64::INFINITY))
    };
    switching().validate().unwrap();
    for (means, covs) in [(Some(vec![-1.0, 1.0]), None), (None, Some(vec![1.0, 1.0]))] {
        let why = HmmCfg {
            means,
            covs,
            ..switching()
        }
        .validate()
        .unwrap_err();
        assert!(why.contains("a Gaussian state's"), "{why}");
    }
}

/// PLAN 1044: with no features and no target the refusal is the missing
/// feature's, and the check ends there: a `covariance_prior`'s size is not
/// read, which divides by the number of features. With one it is read.
#[test]
fn a_covariance_prior_with_no_features_is_refused_for_the_features() {
    let with = |d: usize, prior: Vec<f64>| {
        let mut c = conjugate(d, Decay::Halflife(20.0));
        c.extras.as_deref_mut().unwrap().covariance_prior = Some(prior);
        c.validate()
    };
    for prior in [vec![1.0], vec![]] {
        let why = with(0, prior).unwrap_err();
        assert!(why.contains("needs at least one feature"), "{why}");
        assert!(!why.contains("covariance_prior"), "{why}");
    }
    with(1, vec![1.0]).unwrap();
    let why = with(1, vec![]).unwrap_err();
    assert!(why.contains("covariance_prior must hold 1"), "{why}");
}
