//! When `sgd`'s Huber refit hands its fit over (mutation testing of
//! `Sgd::refit_target`). `huber` ([`crate::Robust`]) refits the same rows
//! under the same cut, scale and tries with code of its own, so the learned
//! rows at which the two hand over are each other's check.

use super::*;
use crate::{HuberScale, Robust, RobustCfg, RobustLoss};

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

/// One feature, one target near 1,000, `+size` on a share of the rows with
/// `x > 0`, and a slope that turns from -2 to 2 at row `turn`.
fn stream(n: usize, seed: u64, share: f64, size: f64, turn: usize) -> Vec<([f64; 1], f64)> {
    let mut s = seed;
    (0..n)
        .map(|i| {
            let x = (0..12).map(|_| lcg(&mut s)).sum::<f64>() * 0.5;
            let e = (0..12).map(|_| lcg(&mut s)).sum::<f64>() * 0.25;
            let out = if x > 0.0 && (lcg(&mut s) + 1.0) / 2.0 < share {
                size
            } else {
                0.0
            };
            let slope = if i < turn { -2.0 } else { 2.0 };
            ([x], 1000.0 + slope * x + e + out)
        })
        .collect()
}

fn sgd(scale: HuberScale, refit_rows: u32, refit_clock: Option<f64>) -> Sgd {
    Sgd::new(SgdCfg {
        n_features: 1,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Lam(1.0),
        loss: SgdLoss::Huber { delta: 1.345 },
        learning_rate: 0.05,
        schedule: LearningRate::AdaGrad,
        l2: 0.0,
        min_weight: 3.0,
        clip_gradient: 1e3,
        constraint: None,
        standardize: false,
        strict_binary: false,
        huber_scale: scale,
        huber_scale_decay: None,
        refit_rows,
        min_weight_holds_learning: false,
        target_spread: false,
        mad_anchor: true,
        refit_clock,
        max_state_bytes: None,
        average: false,
        invariant: false,
        l1: 0.0,
    })
    .unwrap()
}

fn huber(scale: HuberScale, refit_rows: u32, refit_clock: Option<f64>) -> Robust {
    Robust::new(RobustCfg {
        n_features: 1,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Lam(1.0),
        loss: RobustLoss::Huber { delta: 1.345 },
        ridge: 1e-6,
        standardize: false,
        min_weight: 3.0,
        solve_every: 0.0,
        max_rows_between_solves: u32::MAX,
        solve_share: None,
        quantile_eps: 0.2,
        huber_scale: scale,
        huber_scale_decay: None,
        feature_sets: Vec::new(),
        ridge_scale: false,
        emit_scale: false,
        refit_rows,
        mad_anchor: true,
        min_weight_holds_learning: false,
        refit_clock,
        max_state_bytes: None,
        norm: crate::HuberNorm::Huber,
    })
    .unwrap()
}

/// The first learned row on which each model's refit is done.
fn done_rows(a: &mut Sgd, b: &mut Robust, data: &[([f64; 1], f64)]) -> [Option<usize>; 2] {
    let mut done = [None, None];
    for (i, (x, y)) in data.iter().enumerate() {
        a.step(x, &[Some(*y)], 1.0, 1.0);
        b.step(x, &[Some(*y)], 1.0, 1.0);
        for (d, now) in done
            .iter_mut()
            .zip([a.refit_status()[0], b.refit_status()[0]])
        {
            if d.is_none() && now.done {
                *d = Some(i + 1);
            }
        }
        if done.iter().all(Option::is_some) {
            break;
        }
    }
    done
}

/// The adaptive refit hands over at the same try as `huber`'s, on clean,
/// contaminated and turning streams, under either residual scale.
#[test]
fn the_adaptive_refit_hands_over_on_the_rows_hubers_does() {
    let mut rows = std::collections::BTreeSet::new();
    for scale in [HuberScale::Mad, HuberScale::Rms] {
        for (share, size, turn) in [
            (0.0, 0.0, 0),
            (0.3, 50.0, 0),
            (0.5, 50.0, 0),
            (0.1, 20.0, 0),
            (0.0, 0.0, 12),
            (0.3, 50.0, 24),
        ] {
            for seed in 0..5u64 {
                let data = stream(1100, seed, share, size, turn);
                let (mut a, mut b) = (sgd(scale, 1000, None), huber(scale, 1000, None));
                a.adapt_refit();
                b.adapt_refit();
                let [s, h] = done_rows(&mut a, &mut b, &data);
                assert_eq!(s, h, "{scale:?} share {share} turn {turn} seed {seed}");
                rows.insert(s.expect("the refit is done by its cap"));
            }
        }
    }
    // The streams reach several tries, the first and the cap among them.
    assert!(rows.len() >= 4, "{rows:?}");
}

/// Under a span of the clock the refit hands over once its residual scale is
/// identified: not on a target the fit meets exactly, as `huber`'s does.
#[test]
fn a_span_refit_waits_while_its_residual_scale_is_only_rounding() {
    let mut s = 3u64;
    let xs: Vec<f64> = (0..200).map(|_| lcg(&mut s)).collect();
    let flat = |xs: &[f64], y: f64| xs.iter().map(|&x| ([x], y)).collect::<Vec<_>>();
    let zeros = vec![([0.0], 0.0); 200];
    let (level, level_odd) = (flat(&xs, 1000.0), flat(&xs, 1000.1));
    let noisy = stream(200, 1, 0.0, 0.0, 0);
    for (what, data, waits) in [
        ("zeros", &zeros, true),
        ("a level", &level, true),
        ("an inexact level", &level_odd, true),
        ("noise", &noisy, false),
    ] {
        for scale in [HuberScale::Mad, HuberScale::Rms] {
            let (mut a, mut b) = (sgd(scale, 0, Some(20.0)), huber(scale, 0, Some(20.0)));
            let [s, h] = done_rows(&mut a, &mut b, data);
            assert_eq!(s, h, "{what} {scale:?}");
            assert_eq!(s.is_none(), waits, "{what} {scale:?}: {s:?}");
        }
    }
}

/// The learned row on which `sgd`'s adaptive refit hands over, under an L2
/// penalty `l2` and every row weighted `w`.
fn done_row(l2: f64, w: f64, data: &[([f64; 1], f64)]) -> usize {
    let mut m = sgd(HuberScale::Mad, 1000, None);
    m.cfg.l2 = l2;
    m.adapt_refit();
    for (i, (x, y)) in data.iter().enumerate() {
        m.step(x, &[Some(*y)], 1.0, w);
        if m.refit_status()[0].done {
            return i + 1;
        }
    }
    panic!("the refit is done by its cap");
}

/// Each half of a try is fitted under the step's L2 penalty, counted once a
/// row: a penalty that dominates both halves makes them agree, so a stream
/// whose slope turns hands over at an early try, where with no penalty its
/// halves disagree until the cap.
#[test]
fn a_dominant_penalty_settles_a_turning_streams_halves_early() {
    for turn in [48, 64, 100] {
        for seed in 0..3u64 {
            let data = stream(1100, seed, 0.0, 0.0, turn);
            assert_eq!(done_row(0.0, 1.0, &data), 1000, "turn {turn} seed {seed}");
            let held = done_row(100.0, 1.0, &data);
            assert!(held <= 256, "turn {turn} seed {seed}: {held}");
        }
    }
}

/// The penalty counts rows, not weight: four times every weight and four
/// times the penalty is the same fit, and the same try hands it over.
#[test]
fn the_halves_penalty_scales_with_the_weights() {
    for turn in [48, 64, 100] {
        for seed in 0..3u64 {
            let data = stream(1100, seed, 0.0, 0.0, turn);
            assert_eq!(
                done_row(1.0, 1.0, &data),
                done_row(4.0, 4.0, &data),
                "turn {turn} seed {seed}"
            );
        }
    }
}

/// A feature that is always 0 has no slope its rows can determine: it takes
/// the penalty alone, and the tries hand over on the rows `huber`'s do.
#[test]
fn a_dead_feature_leaves_the_tries_on_hubers_rows() {
    for (share, size, turn) in [(0.0, 0.0, 0), (0.3, 50.0, 0), (0.1, 20.0, 0)] {
        for seed in 0..5u64 {
            let data = stream(1100, seed, share, size, turn);
            let mut a = sgd(HuberScale::Mad, 1000, None).cfg;
            a.n_features = 2;
            let mut a = Sgd::new(a).unwrap();
            let mut b = huber(HuberScale::Mad, 1000, None).cfg().clone();
            b.n_features = 2;
            let mut b = Robust::new(b).unwrap();
            a.adapt_refit();
            b.adapt_refit();
            let mut done = [None, None];
            for (i, (x, y)) in data.iter().enumerate() {
                a.step(&[x[0], 0.0], &[Some(*y)], 1.0, 1.0);
                b.step(&[x[0], 0.0], &[Some(*y)], 1.0, 1.0);
                for (d, now) in done
                    .iter_mut()
                    .zip([a.refit_status()[0], b.refit_status()[0]])
                {
                    if d.is_none() && now.done {
                        *d = Some(i + 1);
                    }
                }
                if done.iter().all(Option::is_some) {
                    break;
                }
            }
            assert_eq!(done[0], done[1], "share {share} seed {seed}");
        }
    }
}
