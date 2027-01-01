//! When `sgd`'s Huber refit hands its fit over (mutation testing of
//! `Sgd::refit_target`). `huber` ([`crate::Robust`]) refits the same rows
//! under the same cut, scale and tries, so the learned rows at which the two
//! hand over are each other's check. The two share `irls` and `try_settled`:
//! what is held here is `sgd`'s own wiring of them, not the shared rule.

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
        start_outlier_threshold: crate::SGD_START_OUTLIER_THRESHOLD,
        eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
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
    // A target of 1 ± 2^-44 by turns on a feature of 0: over an even count of
    // rows the fit is 1 and the Rms scale 2^-44, which is 256 eps times the
    // fitted values' terms to the bit: rounding, not yet past it.
    let at_bound: Vec<([f64; 1], f64)> = (0..200)
        .map(|i| {
            (
                [0.0],
                1.0 + if i % 2 == 0 { 1.0 } else { -1.0 } * 2f64.powi(-44),
            )
        })
        .collect();
    let both = [HuberScale::Mad, HuberScale::Rms];
    for (what, data, waits, scales, span) in [
        ("zeros", &zeros, true, &both[..], 20.0),
        ("a level", &level, true, &both[..], 20.0),
        ("an inexact level", &level_odd, true, &both[..], 20.0),
        ("noise", &noisy, false, &both[..], 20.0),
        // A span of 21 closes on the 22nd row, and the retries double it.
        (
            "noise at the rounding bound",
            &at_bound,
            true,
            &both[1..],
            21.0,
        ),
    ] {
        for &scale in scales {
            let (mut a, mut b) = (sgd(scale, 0, Some(span)), huber(scale, 0, Some(span)));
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

/// A span refit that waits tries again at each doubling of its rows, not on
/// every row: a target flat for its first rows and noisy after hands over on
/// the doubling `huber` does.
#[test]
fn a_waiting_span_refit_retries_at_the_doublings_hubers_does() {
    let mut s = 3u64;
    for flat in [50, 100, 130] {
        let data: Vec<([f64; 1], f64)> = stream(400, 2, 0.0, 0.0, 0)
            .into_iter()
            .enumerate()
            .map(|(i, (x, y))| {
                let x = [x[0] + lcg(&mut s)];
                (x, if i < flat { 1000.0 } else { y })
            })
            .collect();
        for scale in [HuberScale::Mad, HuberScale::Rms] {
            let (mut a, mut b) = (sgd(scale, 0, Some(20.0)), huber(scale, 0, Some(20.0)));
            let [done, hubers] = done_rows(&mut a, &mut b, &data);
            assert_eq!(done, hubers, "flat {flat} {scale:?}");
            assert!(
                done.is_some_and(|d| d > flat),
                "flat {flat} {scale:?}: {done:?}"
            );
        }
    }
}

/// A try whose residuals all sit at the cut has no finite variance -- `psi'`
/// is 0 at `|r| = delta s` -- so it waits, and the fit hands over at the cap.
/// A target of 1 on a feature of 0 without an intercept: every residual is 1,
/// the Rms scale 1, and at `delta = 1` the cut 1. The decay is short enough
/// that a try past its first would settle by its plateau if it had a finite
/// variance.
#[test]
fn a_try_with_every_residual_at_the_cut_waits_for_the_cap() {
    let mut c = sgd(HuberScale::Rms, 100, None).cfg;
    c.fit_intercept = false;
    c.loss = SgdLoss::Huber { delta: 1.0 };
    c.decay = Decay::Halflife(3.0);
    let mut m = Sgd::new(c).unwrap();
    m.adapt_refit();
    let done = (1..=100).find(|_| {
        m.step(&[0.0], &[Some(1.0)], 1.0, 1.0);
        m.refit_status()[0].done
    });
    assert_eq!(done, Some(100));
}
