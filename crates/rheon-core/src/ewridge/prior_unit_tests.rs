//! `prior_weight` counts pseudo-rows of the mean weight of the rows the fit
//! is read from (PLAN 802): over a target's own rows, over a window's rows,
//! over a row learned late, and across a save at any row.

use super::*;
use crate::{OnlineModel, Stamp};

const HALF_LIFE: f64 = 12.0;

fn cfg(n_targets: usize) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: 2,
        n_targets,
        fit_intercept: true,
        decay: Decay::Halflife(HALF_LIFE),
        ridge: vec![0.0],
        feature_sets: vec![],
        standardize: true,
        ridge_scale: false,
        coef_prior: None,
        session_shrink: None,
        long_half_life: None,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        gram_block_rows: 0,
        target_gaps: TargetGaps::OwnRows,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        constraint: None,
        prior_weight: Some(6.0),
        prior_include_intercept: true,
    }
}

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

/// Noisy rows of two related features and two targets.
fn rows(n: usize, seed: u64) -> Vec<([f64; 2], [f64; 2])> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let a = 3.0 * lcg(&mut s) - 1.0;
            let x = [a, 0.4 * a + 2.0 * lcg(&mut s)];
            let y = 0.5 + 1.2 * x[0] - 0.7 * x[1];
            (x, [y + lcg(&mut s) - 0.5, 1.0 - y + 2.0 * lcg(&mut s)])
        })
        .collect()
}

fn model(c: &EwRidgeCfg) -> EwRidge {
    let mut m = EwRidge::new(c.clone()).unwrap();
    m.set_dynamic_prior(Some(vec![vec![0.2, 0.6, -0.1]; c.n_targets]))
        .unwrap();
    m
}

fn reload(m: &EwRidge) -> EwRidge {
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    EwRidge::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap()
}

/// The decayed mean weight of `(age, weight)` pairs, the definition.
fn mean_weight(rows: impl Iterator<Item = (f64, f64)>) -> f64 {
    let (mut num, mut den) = (0.0, 0.0);
    for (age, w) in rows.filter(|r| r.1 > 0.0) {
        let share = 0.5f64.powf(age / HALF_LIFE);
        num += share * w;
        den += share;
    }
    num / den
}

/// A stream of weights over three decades, its first row and others of 0,
/// saved and loaded after every row, between solves among them: the next
/// rows' predictions, and the leverage a kept system gives, are the unbroken
/// model's to the bit.
#[test]
fn a_save_at_any_row_goes_on_to_the_bit() {
    let mut between = 0;
    for (window, share, ridge_scale) in [
        (None, Some(0.2), false),
        (None, Some(0.2), true),
        (None, None, false),
        (Some(15.0), None, false),
        (Some(15.0), Some(0.2), false),
    ] {
        let mut c = cfg(2);
        c.window = window;
        c.solve_share = share;
        c.ridge_scale = ridge_scale;
        c.standardize = !ridge_scale;
        if share.is_some() {
            c.solve_every = 1e9;
            c.max_rows_between_solves = 9;
        }
        let what = format!("window {window:?} share {share:?} ridge_scale {ridge_scale}");
        let mut m = model(&c);
        m.set_keep_factor(true);
        let mut s = 5;
        let data = rows(70, 11);
        let weights: Vec<f64> = (0..70)
            .map(|i| match i % 9 {
                0 => 0.0,
                _ => 10f64.powf(3.0 * lcg(&mut s) - 1.5),
            })
            .collect();
        let step = |m: &mut EwRidge, i: usize| {
            let (x, y) = &data[i];
            // Target 1 is absent on every fourth row.
            let y1 = (i % 4 != 2).then_some(y[1]);
            m.step(x, &[Some(y[0]), y1], f64::from(u8::from(i > 0)), weights[i])
        };
        for i in 0..60 {
            step(&mut m, i);
            let (mut a, mut b) = (m.clone(), reload(&m));
            assert_eq!(
                rmp_serde::to_vec_named(&m.state()).unwrap(),
                rmp_serde::to_vec_named(&b.state()).unwrap(),
                "{what}: re-saved after row {i}"
            );
            between += usize::from(
                m.ready
                    .systems
                    .iter()
                    .flatten()
                    .any(|sys| sys.prior_tau.is_some() && sys.prior_tau != m.prior_tau(0)),
            );
            for (j, (x, _)) in data.iter().enumerate().skip(i + 1).take(9) {
                let read = |m: &EwRidge| {
                    let (mut h, mut g, mut d) = (Vec::new(), Vec::new(), Vec::new());
                    m.row_gram_leverage_into(x, 0.9, true, &mut h, &mut g, &mut d);
                    h.extend(g);
                    h.extend(d);
                    h.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                };
                assert_eq!(read(&a), read(&b), "{what}: saved after {i}, leverage {j}");
                let (sa, sb) = (step(&mut a, j), step(&mut b, j));
                for (p, q) in sa.pred.iter().zip(&sb.pred) {
                    assert_eq!(p.to_bits(), q.to_bits(), "{what}: saved after {i}, row {j}");
                }
            }
            assert_eq!(
                rmp_serde::to_vec_named(&a.state()).unwrap(),
                rmp_serde::to_vec_named(&b.state()).unwrap(),
                "{what}: saved after row {i}"
            );
        }
    }
    assert!(between > 40, "saves between solves: {between}");
}

/// Under a window the prior is `prior_weight` rows of the window's own mean
/// weight: weights that fall from 1000 to 1 leave, once the heavy rows are
/// out, the fit of a model fed the window's rows alone, and rising ones too.
/// The mean over every row would size the prior by rows no longer there.
#[test]
fn a_windows_prior_counts_rows_of_the_window() {
    for (before, after) in [(1000.0, 1.0), (1.0, 1000.0)] {
        let mut c = cfg(1);
        c.window = Some(15.0);
        let mut m = model(&c);
        let data = rows(60, 3);
        let mut s = 9;
        let weights: Vec<f64> = (0..60)
            .map(|i| (0.5 + lcg(&mut s)) * if i < 25 { before } else { after })
            .collect();
        let mut seen = 0;
        for i in 0..60usize {
            let at = i as f64;
            m.stamp_next(Stamp::from(at));
            let d = f64::from(u8::from(i > 0));
            m.step(&data[i].0, &[Some(data[i].1[0])], d, weights[i]);
            // As the next row reads it: rows of age under 15.
            m.settle(Stamp::from(at + 1.0));
            let first = (i + 1).saturating_sub(14);
            let want = mean_weight((first..=i).map(|r| ((i - r) as f64, weights[r])));
            let got = m.prior_unit(0);
            assert!(
                (got - want).abs() < 1e-9 * want,
                "{before} then {after}, row {i}: {got} against {want}"
            );
            if first > 25 {
                let mut c = c.clone();
                c.window = None;
                let mut own = model(&c);
                for r in first..=i {
                    let d = f64::from(u8::from(r > first));
                    own.step(&data[r].0, &[Some(data[r].1[0])], d, weights[r]);
                }
                let x = [0.7, 1.3];
                let (a, b) = (m.predict(&x, 0.0).pred[0], own.predict(&x, 0.0).pred[0]);
                assert!((a - b).abs() < 1e-8, "row {i}: {a} against {b}");
                seen += 1;
            }
        }
        assert!(seen > 15);
    }
}

/// Targets on different rows each have a prior of their own rows' mean
/// weight, under `own_rows` and `pairwise`; under `own_rows` each target's
/// fit is that of a model fed its rows alone.
#[test]
fn each_targets_prior_counts_its_own_rows() {
    for gaps in [TargetGaps::OwnRows, TargetGaps::Pairwise] {
        let mut c = cfg(2);
        c.target_gaps = gaps;
        let mut m = model(&c);
        let mut alone = [model(&cfg(1)), model(&cfg(1))];
        let data = rows(50, 21);
        let mut held: [Vec<(f64, f64)>; 2] = Default::default();
        for (i, (x, y)) in data.iter().enumerate() {
            // Target 0's rows are light, target 1's heavy, some shared.
            let there = [i % 3 != 1, i % 3 != 0];
            let w = [0.3, 40.0, 5.0][i % 3];
            let ys = [there[0].then_some(y[0]), there[1].then_some(y[1])];
            let d = f64::from(u8::from(i > 0));
            m.step(x, &ys, d, w);
            for j in 0..2 {
                alone[j].step(x, &ys[j..=j], d, w);
                if there[j] {
                    held[j].push((i as f64, w));
                }
                if held[j].is_empty() {
                    continue;
                }
                let want = mean_weight(held[j].iter().map(|r| (i as f64 - r.0, r.1)));
                let got = m.prior_unit(j);
                assert!((got - want).abs() < 1e-12 * want, "{gaps:?} row {i} {j}");
                if gaps == TargetGaps::OwnRows {
                    let x = [0.7, 1.3];
                    let (a, b) = (
                        m.predict(&x, 0.0).pred[j],
                        alone[j].predict(&x, 0.0).pred[0],
                    );
                    assert!((a - b).abs() < 1e-10, "row {i} target {j}: {a} against {b}");
                }
            }
        }
    }
}

/// A row learned behind newer ones comes at its weight times its age. The
/// prior counts it as the row it is: at weights of 1 the mean stays 1 and no
/// unit is saved, and at others it is the mean of the rows in their places,
/// in a window too. Counted as a light row, it shrank the prior on a stream
/// of equal weights.
#[test]
fn a_late_row_keeps_the_prior_its_size() {
    for window in [None, Some(20.0)] {
        for unit in [true, false] {
            let mut c = cfg(1);
            c.window = window;
            let mut m = model(&c);
            let data = rows(60, 8);
            let mut s = 2;
            let mut newest = f64::NEG_INFINITY;
            let mut learned: Vec<(f64, f64)> = Vec::new();
            for i in 0..60usize {
                // Every pair of rows from the fifth on is learned in the
                // other order.
                let r = if i < 4 { i } else { i ^ 1 };
                let at = r as f64;
                let w = if unit { 1.0 } else { 0.2 + 3.0 * lcg(&mut s) };
                m.stamp_next(Stamp::from(at));
                if at < newest {
                    let age = c.decay.factor(newest - at);
                    m.hold_row_age(age, newest - at);
                    m.step(&data[r].0, &[Some(data[r].1[0])], 0.0, w * age);
                } else {
                    let d = if newest.is_finite() { at - newest } else { 0.0 };
                    m.step(&data[r].0, &[Some(data[r].1[0])], d, w);
                    newest = at;
                }
                learned.push((at, w));
                if window.is_some() {
                    m.settle(Stamp::from(newest + 1.0));
                }
                let inside = learned
                    .iter()
                    .filter(|r| window.is_none_or(|len| newest + 1.0 - r.0 < len));
                let want = mean_weight(inside.map(|r| (newest - r.0, r.1)));
                let got = m.prior_unit(0);
                if unit {
                    assert_eq!(got, 1.0, "window {window:?} row {i}");
                    assert!(m.own_size.is_none());
                }
                assert!(
                    (got - want).abs() < 1e-12 * want,
                    "window {window:?} row {i}: {got} against {want}"
                );
            }
        }
    }
}
