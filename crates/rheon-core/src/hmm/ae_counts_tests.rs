//! The transition counts a learned row adds, and the conjugate weights,
//! against the filtered joint of the two states written out.

use super::*;
use crate::OnlineModel;
use crate::hmm::options::HmmCfgExtras;

const PI: [f64; 4] = [0.8, 0.2, 0.3, 0.7];

fn cfg(means: [f64; 2], transition: [f64; 4]) -> HmmCfg {
    HmmCfg {
        n_features: 1,
        k: 2,
        decay: Decay::Halflife(f64::INFINITY),
        covariance: HmmCovariance::Full,
        precision_prior: 0.25,
        min_weight: 0.0,
        learn: true,
        transition_prior: 1.0,
        transition: Some(transition.to_vec()),
        means: Some(means.to_vec()),
        covs: Some(vec![1.0, 2.0]),
        warm_rows: 4,
        seed_rule: SeedRule::First,
        seed: 1,
        tvtp: None,
        prior_rows: None,
        warm_clock: None,
        extras: Some(Box::new(HmmCfgExtras {
            params: Some("t".into()),
            ..Default::default()
        })),
    }
}

/// On the first row the previous state is uniform and `Π` the given matrix, so
/// the joint of the two states is `Π[r][c] f_c(x) / 2`, normalised; the counts
/// take it times the row's weight.
#[test]
fn a_row_adds_the_joint_of_its_two_states_times_its_weight() {
    for x in [-1.4, 0.3, 2.0, 40.0] {
        let mut m = Hmm::new(cfg([-1.0, 1.0], PI)).unwrap();
        let logf = m.log_densities(&[x]).unwrap();
        let top = logf.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut joint: Vec<f64> = (0..4).map(|i| PI[i] * (logf[i % 2] - top).exp()).collect();
        let z: f64 = joint.iter().sum();
        joint.iter_mut().for_each(|v| *v *= 2.5 / z);
        m.step(&[x], &[], 1.0, 2.5);
        for (i, (got, want)) in m.a.iter().zip(&joint).enumerate() {
            assert!((got - want).abs() < 1e-12, "x {x}, cell {i}: {got} {want}");
        }
    }
}

/// Where no state the chain can reach gives the row any density, it adds no
/// count.
#[test]
fn a_row_no_reachable_state_explains_adds_no_count() {
    // Both rows of Π lead to state 0, and the row sits on state 1.
    let mut m = Hmm::new(cfg([-100.0, 100.0], [1.0, 0.0, 1.0, 0.0])).unwrap();
    m.step(&[100.0], &[], 1.0, 1.0);
    assert_eq!(m.a, [0.0; 4]);
}

/// Under a conjugate covariance prior each state's data weight takes its
/// posterior's share of the row's weight.
#[test]
fn a_row_adds_its_share_to_each_state_s_data_weight() {
    let mut c = cfg([-1.0, 1.0], PI);
    c.extras = Some(Box::new(HmmCfgExtras {
        covariance_prior: Some(vec![1.0]),
        ..Default::default()
    }));
    let mut m = Hmm::new(c).unwrap();
    for (x, w) in [(0.4, 2.0), (-1.1, 0.5), (1.3, 3.0)] {
        let before = m.data_w().to_vec();
        m.step(&[x], &[], 1.0, w);
        for (s, &b) in before.iter().enumerate() {
            let got = m.data_w()[s] - b;
            assert!((got - w * m.p[s]).abs() < 1e-12, "x {x}, state {s}: {got}");
        }
    }
}
