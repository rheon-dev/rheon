//! Each state's share of a row under partial learning, a factored state that
//! will not rotate, the output labels, and a spherical state's density.

use super::tests_stabilized::before_the_prior;
use super::*;
use crate::OnlineModel;
use crate::hmm::options::HmmCfgExtras;

fn cfg(covariance: HmmCovariance, params: Option<&str>) -> HmmCfg {
    HmmCfg {
        n_features: 2,
        k: 2,
        decay: Decay::Halflife(f64::INFINITY),
        covariance,
        precision_prior: 0.5,
        min_weight: 0.0,
        learn: true,
        transition_prior: 1.0,
        transition: None,
        means: Some(vec![-1.0, -1.0, 1.0, 1.0]),
        covs: Some(match covariance {
            HmmCovariance::Spherical => vec![2.0, 3.0],
            _ => vec![2.0, 0.0, 0.0, 2.0, 3.0, 0.0, 0.0, 3.0],
        }),
        warm_rows: 4,
        seed_rule: SeedRule::First,
        seed: 1,
        tvtp: None,
        prior_rows: None,
        warm_clock: None,
        extras: params.map(|p| {
            Box::new(HmmCfgExtras {
                params: Some(p.into()),
                ..Default::default()
            })
        }),
    }
}

/// State `s`'s weight, whichever shape keeps it.
fn n_eff(m: &Hmm, s: usize) -> f64 {
    if let Some(c) = m.states.get(s) {
        return c.n_eff();
    }
    match m.diag_states.get(s) {
        Some(c) => c.n_eff(),
        None => m.spherical_states()[s].n_eff(),
    }
}

/// A learned row adds its weight to the states, each its posterior's share,
/// whatever parameters learn.
#[test]
fn each_state_takes_its_share_of_a_row_under_partial_learning() {
    use HmmCovariance::{Diagonal, Full, Spherical};
    for covariance in [Full, Diagonal, Spherical] {
        for params in [None, Some("m"), Some("c"), Some("tm"), Some("tc")] {
            let mut m = Hmm::new(cfg(covariance, params)).unwrap();
            for (i, w) in [1.0, 2.0, 0.5, 3.0].into_iter().enumerate() {
                let before: Vec<f64> = (0..2).map(|s| n_eff(&m, s)).collect();
                let x = [f64::from(i as u8) - 1.5, 0.25];
                m.step(&x, &[], 1.0, w);
                for (s, b) in before.iter().enumerate() {
                    let got = n_eff(&m, s) - b;
                    let want = w * m.p[s];
                    assert!(
                        (got - want).abs() < 1e-12,
                        "{covariance:?} {params:?} row {i} state {s}: {got} {want}"
                    );
                }
            }
        }
    }
}

/// A factored state a row leaves no factor is started again and counted, one
/// that learns it is not.
#[test]
fn a_row_that_leaves_a_factored_state_no_factor_is_counted() {
    #[derive(serde::Serialize)]
    struct Raw {
        w_sum: f64,
        m: Vec<f64>,
        m_lo: Vec<f64>,
        precision_scale: f64,
        sigma: f64,
        l: Vec<f64>,
    }
    let d = 13;
    let mut m = before_the_prior(|| {
        let mut m = Hmm::new(super::tests_factor::wide(d, Decay::Halflife(50.0))).unwrap();
        for (x, dt) in &super::tests_factor::blobs(d, 200, 17) {
            m.step(x, &[], *dt, 1.0);
        }
        m
    });
    assert!(m.factored() && m.stabilized().is_none());
    let mut work = RowWork {
        post: vec![0.5, 0.5],
        ..Default::default()
    };
    let x = m.factor_states[0].means().to_vec();
    let before = m.solve_failures;
    m.update_states(&x, 1.0, 1.0, &mut work);
    assert_eq!(m.solve_failures, before);
    // A pivot of 1e-300 over an entry and a pivot of the largest double:
    // rotating a row through the first leaves the second no finite pivot.
    let real = &m.factor_states[0];
    let mut l = Vec::new();
    for j in 0..d {
        for i in j..d {
            l.push(match (i, j) {
                (0, 0) => 1e-300,
                (1, 0) | (1, 1) => f64::MAX,
                (a, b) if a == b => 1.0,
                _ => 0.0,
            });
        }
    }
    let raw = Raw {
        w_sum: real.n_eff(),
        m: real.means().to_vec(),
        m_lo: vec![0.0; d],
        precision_scale: 1.0,
        sigma: 1.0,
        l,
    };
    let bytes = rmp_serde::to_vec_named(&raw).unwrap();
    m.factor_states[0] = rmp_serde::from_slice(&bytes).unwrap();
    let x: Vec<f64> = m.factor_states[0].means().iter().map(|v| v + 1.0).collect();
    m.update_states(&x, 1.0, 1.0, &mut work);
    assert_eq!(m.solve_failures, before + 1);
}

/// The labels are the states' probabilities, the log-likelihood, a target's
/// prediction and then the smoothed probabilities.
#[test]
fn the_output_labels_are_in_their_order() {
    let base = Hmm::labels_with(2, false);
    let mut want = base.clone();
    assert_eq!(Hmm::labels_full(2, false, false), want);
    want.push("pred".into());
    assert_eq!(Hmm::labels_full(2, false, true), want);
    want.extend(["smoothed_state0".to_string(), "smoothed_state1".to_string()]);
    assert_eq!(Hmm::labels_full(2, true, true), want);
    let mut smoothed = base;
    smoothed.extend(["smoothed_state0".to_string(), "smoothed_state1".to_string()]);
    assert_eq!(Hmm::labels_full(2, true, false), smoothed);
}

/// A spherical state's density is the isotropic Gaussian's at its variance
/// and ridge.
#[test]
fn a_spherical_state_s_density_is_the_isotropic_gaussian_s() {
    let c = HmmCfg {
        learn: false,
        ..cfg(HmmCovariance::Spherical, None)
    };
    let m = Hmm::new(c).unwrap();
    let x = [0.3, -0.2];
    let got = m.log_densities(&x).unwrap();
    for (s, (mean, var)) in [(-1.0, 2.0), (1.0, 3.0)].into_iter().enumerate() {
        let v: f64 = var + 0.5;
        let sq: f64 = x.iter().map(|xi| (xi - mean) * (xi - mean)).sum();
        let want = -std::f64::consts::TAU.ln() - v.ln() - 0.5 * sq / v;
        assert!((got[s] - want).abs() < 1e-12, "{s}: {} {want}", got[s]);
    }
}
