//! A row that a state out of the chain's reach fits best: what the counts
//! take from it is the row's own transitions among the states in reach, as
//! the posterior and the states do.

use super::*;
use crate::OnlineModel;

const COVARIANCES: [Covariance; 4] = [
    Covariance::Full,
    Covariance::Shared,
    Covariance::Diagonal,
    Covariance::Spherical,
];

/// One feature, unit variances at `means`, every row of `Π₀` `from_any`.
fn chain(covariance: Covariance, means: [f64; 3], from_any: [f64; 3]) -> HmmCfg {
    HmmCfg {
        n_features: 1,
        k: 3,
        decay: Decay::Halflife(f64::INFINITY),
        covariance,
        precision_prior: 1e-3,
        min_weight: 0.0,
        learn: true,
        transition_prior: 1.0,
        transition: Some([from_any; 3].concat()),
        means: Some(means.to_vec()),
        covs: Some(vec![1.0; 3]),
        warm_rows: 10,
        seed_rule: SeedRule::First,
        seed: 7,
        tvtp: None,
        prior_rows: None,
        warm_clock: None,
        extras: None,
    }
}

/// `P(from k, to l | the row)`, each joint in logs and scaled by the largest
/// of the joints themselves, so no state's density hides another's.
fn joint(m: &Hmm, x: f64) -> Vec<f64> {
    let (pi, logf) = (m.transition(), m.log_densities(&[x]).unwrap());
    let ln = |from: usize, to: usize| (m.filtered()[from] * pi[from * 3 + to]).ln() + logf[to];
    let all: Vec<f64> = (0..9).map(|at| ln(at / 3, at % 3)).collect();
    let top = all.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let z: f64 = all.iter().map(|v| (v - top).exp()).sum();
    all.iter().map(|v| (v - top).exp() / z).collect()
}

/// The counts gain `weight` times the joint, whichever state fits best and by
/// however much: a state out of reach (`Π₀` gives it 0) ahead by under 745
/// nats and by over, one in reach only just (a chance of 1e-6 and of 1e-300),
/// and none ahead of the rest.
#[test]
fn the_counts_take_the_rows_transitions_among_the_states_in_reach() {
    let mut checked = 0;
    for covariance in COVARIANCES {
        for third in [0.0, 1e-300, 1e-6, 0.2] {
            for x in [0.4, 20.0, 60.0, 1000.0] {
                let rest = 0.5 * (1.0 - third);
                let mut m =
                    Hmm::new(chain(covariance, [0.0, 1.0, x], [rest, rest, third])).unwrap();
                let (want, before) = (joint(&m, x), m.a.clone());
                let out = m.step(&[x], &[], 1.0, 0.7).pred;
                let at = format!("{covariance:?} third={third:e} x={x}: {out:?} {:?}", m.a);
                for ((after, before), want) in m.a.iter().zip(&before).zip(&want) {
                    let got = (after - before) / 0.7;
                    assert!((got - want).abs() < 1e-12, "{at} want {want}");
                    checked += 1;
                }
                assert!((want.iter().sum::<f64>() - 1.0).abs() < 1e-12);
                // The posterior is the joint's own.
                for (to, p) in m.filtered().iter().enumerate() {
                    let sum: f64 = (0..3).map(|from| want[from * 3 + to]).sum();
                    assert!((p - sum).abs() < 1e-12, "{at}");
                }
                if third == 0.0 {
                    let to_it: f64 = (0..3).map(|from| m.a[from * 3 + 2]).sum();
                    assert_eq!(to_it, 0.0, "{at}");
                }
            }
        }
    }
    assert_eq!(checked, 4 * 4 * 4 * 9);
}

/// A row so far from every state in reach that none gives it a density is not
/// read, whether the state out of reach gives it one (`third` at the row, with
/// a variance of 1 where theirs are 1e-150) or not: it teaches the counts and
/// the chain nothing, and the next row is read as ever.
#[test]
fn a_row_with_no_density_in_reach_teaches_nothing() {
    for covariance in COVARIANCES {
        for (third, var, params) in [(1e100, 1.0, "t"), (5.0, 1e-150, "t"), (5.0, 1e-150, "tmc")] {
            // One covariance for all has no state that alone is wide.
            if covariance == Covariance::Shared && var == 1.0 {
                continue;
            }
            let mut cfg = chain(covariance, [0.0, 1.0, third], [0.5, 0.5, 0.0]);
            cfg.precision_prior = 1e-150;
            cfg.covs = Some(vec![1e-150, 1e-150, var]);
            cfg.extras = Some(Box::new(HmmCfgExtras {
                params: Some(params.to_string()),
                ..Default::default()
            }));
            let mut m = Hmm::new(cfg).unwrap();
            let (a, p) = (m.a.clone(), m.filtered().to_vec());
            let out = m.step(&[1e100], &[], 1.0, 1.0).pred;
            let at = format!("{covariance:?} third={third:e} {params}: {out:?}");
            assert!(out.iter().all(|v| v.is_nan()), "{at}");
            assert_eq!((&m.a, m.filtered(), m.n_eff()), (&a, &p[..], 0.0), "{at}");
            assert_eq!(m.solve_failures, 1, "{at}");
            let next = m.step(&[0.8], &[], 1.0, 1.0).pred;
            assert!(next.iter().all(|v| v.is_finite()), "{at} {next:?}");
            let learned = m.a.iter().sum::<f64>() - a.iter().sum::<f64>();
            assert!((learned - 1.0).abs() < 1e-12, "{at}: {learned}");
        }
    }
}

/// The same where the states forget toward a prior, whose step reads the row
/// after they age: each state's column of the counts is its posterior, and a
/// column's rows go as `p_k Π_kl`. The state out of reach is ahead of the
/// others, by under 745 nats and over, and behind them.
#[test]
fn the_counts_under_stabilized_forgetting_are_the_posteriors() {
    for covariance in [Covariance::Full, Covariance::Diagonal] {
        for (third, x) in [(20.0, 20.0), (60.0, 60.0), (1000.0, 1000.0), (-60.0, 0.4)] {
            let mut cfg = chain(covariance, [0.0, 1.0, third], [0.5, 0.5, 0.0]);
            cfg.decay = Decay::Halflife(50.0);
            let mut m = Hmm::new(cfg).unwrap();
            assert!(m.stabilized().is_some());
            let (p, pi) = (m.filtered().to_vec(), m.transition());
            let out = m.step(&[x], &[], 1.0, 0.7).pred;
            let at = format!("{covariance:?} third={third} x={x}: {out:?} {:?}", m.a);
            for to in 0..3 {
                let reach: f64 = (0..3).map(|k| p[k] * pi[k * 3 + to]).sum();
                for from in 0..3 {
                    let share = match reach > 0.0 {
                        true => p[from] * pi[from * 3 + to] / reach,
                        false => 0.0,
                    };
                    let want = 0.7 * m.filtered()[to] * share;
                    assert!((m.a[from * 3 + to] - want).abs() < 1e-12, "{at}: {want}");
                }
            }
            assert!((m.a.iter().sum::<f64>() - 0.7).abs() < 1e-12, "{at}");
            assert_eq!(m.filtered()[2], 0.0, "{at}");
        }
    }
}
