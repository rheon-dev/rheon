//! The start in units of each feature's spread ([`spread_metric`]): which
//! row it puts in which state does not depend on a feature's unit.

use super::*;
use crate::OnlineModel;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(state: &mut u64) -> f64 {
    let (u, v) = (lcg(state), lcg(state));
    (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
}

fn cfg(d: usize, rule: SeedRule, warm: usize, spread: bool) -> HmmCfg {
    HmmCfg {
        n_features: d,
        k: 2,
        decay: Decay::Halflife(f64::INFINITY),
        covariance: HmmCovariance::Full,
        precision_prior: 1e-3,
        min_weight: 0.0,
        learn: true,
        transition_prior: 1.0,
        transition: None,
        means: None,
        covs: None,
        warm_rows: warm,
        seed_rule: rule,
        seed: 3,
        tvtp: None,
        prior_rows: None,
        warm_clock: None,
        extras: Some(Box::new(HmmCfgExtras {
            seed_spread: spread,
            ..Default::default()
        })),
    }
}

/// Runs of 20 rows of each state: the first feature at 0 or 3 with unit
/// spread, the second the same noise in both, `unit` times over.
fn regimes(n: usize, unit: f64) -> Vec<([f64; 2], usize)> {
    let mut st = 11;
    (0..n)
        .map(|t| {
            let s = t / 20 % 2;
            (
                [3.0 * s as f64 + normal(&mut st), unit * normal(&mut st)],
                s,
            )
        })
        .collect()
}

/// The share of the last three quarters of the rows the filter puts in
/// their own state, the states' names free.
fn accuracy(rows: &[([f64; 2], usize)], c: HmmCfg) -> f64 {
    let mut m = Hmm::new(c).unwrap();
    let from = rows.len() / 4;
    let mut right = 0;
    for (t, (x, s)) in rows.iter().enumerate() {
        m.step(x, &[], 1.0, 1.0);
        if t >= from {
            right += usize::from((m.filtered()[1] > 0.5) == (*s == 1));
        }
    }
    let share = right as f64 / (rows.len() - from) as f64;
    share.max(1.0 - share)
}

/// Noise in a unit three or a thousand times the states' feature's took the
/// partition, and the filter never left it.
#[test]
fn a_features_unit_does_not_decide_the_states() {
    let c = || cfg(2, SeedRule::Lloyd, 400, true);
    let want = accuracy(&regimes(4000, 1.0), c());
    assert!(want > 0.95, "{want}");
    for unit in [3.0, 1e3, 1e-3] {
        let got = accuracy(&regimes(4000, unit), c());
        assert!((got - want).abs() <= 0.01, "unit {unit}: {got} for {want}");
    }
    let raw = accuracy(&regimes(4000, 1e3), cfg(2, SeedRule::Lloyd, 400, false));
    assert!(raw < 0.6, "the features' own units: {raw}");
}

/// The states' weights and means after the start, a mean in its feature's
/// unit.
fn started(rows: &[Vec<f64>], w: &[f64], units: &[f64], rule: SeedRule) -> Vec<(f64, Vec<f64>)> {
    let mut m = Hmm::new(cfg(units.len(), rule, rows.len(), true)).unwrap();
    for (x, w) in rows.iter().zip(w) {
        let x: Vec<f64> = x.iter().zip(units).map(|(x, u)| x * u).collect();
        m.step(&x, &[], 1.0, *w);
    }
    assert!(m.seeded());
    let of = |s: &EwCov| {
        let mean = units.iter().enumerate().map(|(i, u)| s.mean(i) / u);
        (s.n_eff(), mean.collect())
    };
    m.states.iter().map(of).collect()
}

/// Under every rule a power of two on a feature leaves the partition, and
/// so the states' weights and scaled means, to the bit.
#[test]
fn a_power_of_two_leaves_the_start_to_the_bit() {
    let rows: Vec<Vec<f64>> = regimes(120, 4.0).iter().map(|r| r.0.to_vec()).collect();
    let mut st = 5;
    let w: Vec<f64> = rows.iter().map(|_| 0.2 + lcg(&mut st)).collect();
    for rule in [
        SeedRule::First,
        SeedRule::Farthest,
        SeedRule::Kmeanspp,
        SeedRule::Lloyd,
    ] {
        let want = started(&rows, &w, &[1.0, 1.0], rule);
        assert!(want.iter().all(|s| s.0 > 0.0), "{rule:?}: {want:?}");
        for units in [[1024.0, 1.0], [1.0, 1024.0], [1.0 / 1024.0, 1.0]] {
            assert_eq!(started(&rows, &w, &units, rule), want, "{rule:?} {units:?}");
        }
    }
}

/// A feature that is one number over the rows parts none of them: the start
/// is the one without it.
#[test]
fn a_constant_feature_is_left_out_of_the_start() {
    let rows: Vec<Vec<f64>> = regimes(120, 4.0).iter().map(|r| r.0.to_vec()).collect();
    let w = vec![0.7; rows.len()];
    let want = started(&rows, &w, &[1.0, 1.0], SeedRule::Lloyd);
    let with: Vec<Vec<f64>> = rows.iter().map(|x| vec![x[0], 0.1, x[1]]).collect();
    let got = started(&with, &w, &[1.0; 3], SeedRule::Lloyd);
    for (g, (weight, mean)) in got.iter().zip(&want) {
        assert_eq!((g.0, g.1[0], g.1[2]), (*weight, mean[0], mean[1]));
    }
}

/// `1/v` by hand, a row of weight 0 no part of it, and 0 where there is no
/// spread a double holds the inverse of.
#[test]
fn the_metric_is_the_inverse_of_the_weighted_variance() {
    let x = |v: [f64; 4]| v.iter().map(|v| vec![*v]).collect::<Vec<_>>();
    let of = |v: [f64; 4], w: [f64; 4]| spread_metric(&x(v), &w, 1)[0];
    // Weights 1 and 3 at 0 and 4: a mean of 3 and a variance of 3.
    assert_eq!(of([0.0, 4.0, 4.0, 4.0], [1.0; 4]), 1.0 / 3.0);
    assert_eq!(of([0.0, 4.0, 9e9, 7.0], [1.0, 3.0, 0.0, 0.0]), 1.0 / 3.0);
    assert_eq!(of([0.1; 4], [0.3, 0.7, 0.9, 1.1]), 0.0);
    assert_eq!(of([9e9, 0.1, 0.1, 0.1], [0.0, 0.7, 0.9, 1.1]), 0.0);
    // Variances of 1e-308 and 1e-310, and one past the largest double.
    assert!(of([0.0, 2e-154, 0.0, 2e-154], [1.0; 4]) > 1e307);
    assert_eq!(of([0.0, 2e-155, 0.0, 2e-155], [1.0; 4]), 0.0);
    assert_eq!(of([0.0, 1e200, 0.0, 1e200], [1.0; 4]), 0.0);
    // Two rows of weight are enough.
    assert_eq!(of([1.0, 3.0, 5.0, 5.0], [1.0, 1.0, 0.0, 0.0]), 1.0);
}

/// A configuration without the setting, as every release wrote it, reads as
/// the features' own units and writes the bytes it had.
#[test]
fn a_configuration_without_the_setting_is_the_raw_metric() {
    let raw = cfg(2, SeedRule::First, 20, false);
    let bytes = rmp_serde::to_vec_named(&raw).unwrap();
    let text = String::from_utf8_lossy(&bytes);
    assert!(!text.contains("seed_spread"));
    let back: HmmCfg = rmp_serde::from_slice(&bytes).unwrap();
    assert!(!back.seed_spread());
    let spread = rmp_serde::to_vec_named(&cfg(2, SeedRule::First, 20, true)).unwrap();
    let back: HmmCfg = rmp_serde::from_slice(&spread).unwrap();
    assert!(back.seed_spread());
}

/// A shift of a feature's origin moves no row to another regime, under
/// each rule: the regimes' weights are the same to the bit, and their means
/// move by the shift, within the rounding of the shifted rows.
#[test]
fn a_shift_leaves_the_partition() {
    let rows: Vec<Vec<f64>> = regimes(400, 4.0).iter().map(|r| r.0.to_vec()).collect();
    let mut st = 5;
    let w: Vec<f64> = rows.iter().map(|_| 0.2 + lcg(&mut st)).collect();
    for rule in [
        SeedRule::First,
        SeedRule::Farthest,
        SeedRule::Kmeanspp,
        SeedRule::Lloyd,
    ] {
        let want = started(&rows, &w, &[1.0, 1.0], rule);
        for shift in [[1024.0, 0.0], [0.0, -3.0e6], [1.0e9, 1.0e9], [0.1, 0.7]] {
            let moved: Vec<Vec<f64>> = rows
                .iter()
                .map(|x| vec![x[0] + shift[0], x[1] + shift[1]])
                .collect();
            let got = started(&moved, &w, &[1.0, 1.0], rule);
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(g.0, w.0, "{rule:?} {shift:?}");
                for j in 0..2 {
                    let off = (g.1[j] - shift[j] - w.1[j]).abs();
                    assert!(
                        off <= 4e-15 * shift[j].abs().max(1.0),
                        "{rule:?} {shift:?}: {off}"
                    );
                }
            }
        }
    }
}
