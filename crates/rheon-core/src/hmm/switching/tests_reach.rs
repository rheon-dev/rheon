//! The seeding's forward-backward pass over a row that a regime out of the
//! chain's reach fits best.

use super::tests::NO_ORIGIN;
use super::*;
use crate::hmm::{HmmCfg, HmmCfgExtras};
use crate::{Decay, HmmCovariance, SeedRule};

/// Three regimes of a level alone; every row of `Π₀` is `from_any`.
fn model(from_any: [f64; 3]) -> Hmm {
    Hmm::new(HmmCfg {
        n_features: 1,
        k: 3,
        decay: Decay::Halflife(f64::INFINITY),
        covariance: HmmCovariance::Full,
        precision_prior: 1e-6,
        min_weight: 0.0,
        learn: true,
        transition_prior: 1.0,
        transition: Some([from_any; 3].concat()),
        means: None,
        covs: None,
        warm_rows: 30,
        seed_rule: SeedRule::First,
        seed: 0,
        tvtp: None,
        prior_rows: None,
        warm_clock: None,
        extras: Some(Box::new(HmmCfgExtras {
            switching: Some(Box::new(SwitchingCfg {
                intercept: true,
                order: 0,
                switching: vec![true, true],
                switching_variance: true,
                coefs: None,
                variances: None,
            })),
            ..Default::default()
        })),
    })
    .unwrap()
}

/// The pass over the rows `ys` with unit variances at `levels`, the feature
/// at 0: the log-likelihood, the statistics and the transitions.
fn pass(m: &Hmm, levels: [f64; 3], ys: &[f64]) -> Option<(f64, Vec<f64>, Vec<f64>)> {
    let held: Vec<HeldRow<'_>> = (ys.iter().enumerate())
        .map(|(t, &y)| HeldRow {
            z: &[1.0, 0.0],
            y,
            exog: None,
            w: 1.0 + 0.5 * t as f64,
        })
        .collect();
    let coef: Vec<f64> = levels.iter().flat_map(|&a| [a, 0.0]).collect();
    let mut stats = vec![0.0; 3 * SwitchingCfg::stat_len(2)];
    let mut trans = vec![0.0; 9];
    let ll = m.sw_forward_backward(
        &held,
        &coef,
        &[1.0; 3],
        (0.0, &NO_ORIGIN),
        &mut stats,
        &mut trans,
    )?;
    Some((ll, stats, trans))
}

/// Where every row of `Π` is the same the regimes are drawn afresh at each
/// row, so a row's posterior is its own, written here in logs about the
/// largest regime in reach, and a pair's the product. The pass gives them
/// whether the regime out of reach fits a row best by under 745 nats or over.
#[test]
fn a_row_an_unreachable_regime_fits_best_keeps_its_place_in_the_start() {
    let stat = SwitchingCfg::stat_len(2);
    for third in [0.0, 1e-6, 0.2] {
        for far in [2.0, 20.0, 60.0, 1000.0] {
            let rest = 0.5 * (1.0 - third);
            let (pi, levels) = ([rest, rest, third], [0.0, 1.0, far]);
            let ys = [0.3, far, 0.8, far, -0.5];
            let at = format!("third={third:e} far={far}");
            let (ll, stats, trans) = pass(&model(pi), levels, &ys).expect(&at);
            let (mut want_ll, mut want_w, mut want_t) = (0.0, [0.0; 3], [0.0; 9]);
            let mut before = [1.0 / 3.0; 3];
            for (t, y) in ys.iter().enumerate() {
                let logs = [0, 1, 2].map(|l| {
                    let norm = 0.5 * std::f64::consts::TAU.ln();
                    pi[l].ln() - norm - 0.5 * (y - levels[l]) * (y - levels[l])
                });
                let top = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let z: f64 = logs.iter().map(|v| (v - top).exp()).sum();
                let gamma = logs.map(|v| (v - top).exp() / z);
                want_ll += top + z.ln();
                let w = 1.0 + 0.5 * t as f64;
                for i in 0..3 {
                    want_w[i] += w * gamma[i];
                    for j in 0..3 {
                        want_t[i * 3 + j] += w * before[i] * gamma[j];
                    }
                }
                before = gamma;
            }
            assert!(
                (ll - want_ll).abs() <= 1e-12 * want_ll.abs(),
                "{at}: {ll} {want_ll}"
            );
            for l in 0..3 {
                // A statistic's last entry is the regime's weight.
                let got = stats[(l + 1) * stat - 1];
                assert!((got - want_w[l]).abs() < 1e-11, "{at}: {got} {want_w:?}");
            }
            for (got, want) in trans.iter().zip(&want_t) {
                assert!((got - want).abs() < 1e-11, "{at}: {trans:?} {want_t:?}");
            }
        }
    }
}

/// A row that no regime in reach gives a density is refused, whether the
/// regime out of reach gives it one or not, and so is one that is not a
/// number.
#[test]
fn a_row_with_no_density_in_reach_is_refused() {
    let m = model([0.5, 0.5, 0.0]);
    for third in [1e154, 5.0] {
        assert!(pass(&m, [0.0, 1.0, third], &[0.3, 0.8]).is_some());
        assert!(pass(&m, [0.0, 1.0, third], &[0.3, 1.4e154]).is_none());
    }
    assert!(pass(&m, [0.0, f64::NAN, 5.0], &[0.3]).is_none());
}
