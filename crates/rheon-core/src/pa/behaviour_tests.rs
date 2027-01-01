//! `Pa`'s reads against what they are said to be: a prediction against the
//! read before the step, the coefficients against the moments and the average
//! of the iterates, the step mapped into the caller's units against the
//! constraint it satisfies, and the states a load refuses.

use super::*;
use crate::{OnlineModel, State};

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

fn cfg(k: usize, m: usize) -> PaCfg {
    PaCfg {
        n_features: k,
        n_targets: m,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        mode: PaMode::Pa1,
        c: 1.0,
        eps: 0.01,
        min_weight: 0.0,
        constraint: None,
        standardize: false,
        average: false,
        eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
    }
}

/// A row of `k` features at scales and levels that differ, and a target of
/// them with noise.
fn row(seed: &mut u64, k: usize) -> (Vec<f64>, f64) {
    let x: Vec<f64> = (0..k)
        .map(|i| 3.0 * (i as f64 + 1.0) + (1.0 + i as f64) * lcg(seed))
        .collect();
    let y = x
        .iter()
        .enumerate()
        .map(|(i, v)| v * (0.5 - 0.1 * i as f64))
        .sum::<f64>()
        + 0.1 * lcg(seed);
    (x, y)
}

/// The step's prediction is the one `predict` gave before it, to the bit, with
/// and without a scaler, warming and held, with and without an intercept and
/// an average, at a few features and at many.
#[test]
fn the_step_predicts_what_predict_gave() {
    for k in [2, 9] {
        for standardize in [false, true] {
            for average in [false, true] {
                for fit_intercept in [false, true] {
                    let mut c = cfg(k, 1);
                    c.standardize = standardize;
                    c.average = average;
                    c.fit_intercept = fit_intercept;
                    let mut m = Pa::new(c).unwrap();
                    let mut seed = 11u64;
                    let mut held = 0;
                    for t in 0..150 {
                        let (x, y) = row(&mut seed, k);
                        let before = m.predict(&x, 1.0).pred[0];
                        let got = m.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
                        assert_eq!(
                            got.to_bits(),
                            before.to_bits(),
                            "row {t} k {k} {standardize} {average} {fit_intercept}: {got} {before}"
                        );
                        held += usize::from(standardize && !m.scaler_warming());
                    }
                    assert_eq!(standardize, held > 50, "both phases are read");
                }
            }
        }
    }
}

/// Once the fit is held in the caller's units, an uncapped step at the
/// stream's own weight and a tube of no width puts the row on its target:
/// the step mapped by the row's map moves the prediction as the step in the
/// row's coordinates would.
#[test]
fn a_held_step_puts_the_row_on_its_target() {
    for fit_intercept in [false, true] {
        let mut c = cfg(3, 1);
        c.standardize = true;
        c.fit_intercept = fit_intercept;
        c.mode = PaMode::Pa;
        c.eps = 0.0;
        let mut m = Pa::new(c).unwrap();
        let mut seed = 23u64;
        let mut checked = 0;
        for t in 0..300 {
            let (x, y) = row(&mut seed, 3);
            let held = !m.scaler_warming();
            m.step(&x, &[Some(y)], 1.0, 1.0);
            if held {
                let after = m.predict(&x, 1.0).pred[0];
                assert!((after - y).abs() < 1e-8, "row {t}: {after} {y}");
                checked += 1;
            }
        }
        assert!(checked > 100, "{checked}");
    }
}

/// While the scaler warms up the coefficients are read out through the
/// moments of every row so far, `b_i / s_i` and `b_0 − Σ b_i m_i / s_i`;
/// held, they are the state.
#[test]
fn coefficients_are_read_in_the_callers_units() {
    let mut c = cfg(2, 1);
    c.standardize = true;
    let mut m = Pa::new(c).unwrap();
    let mut seed = 5u64;
    let mut seen: Vec<Vec<f64>> = Vec::new();
    let (mut warming, mut held) = (0, 0);
    for t in 0..120 {
        let (x, y) = row(&mut seed, 2);
        m.step(&x, &[Some(y)], 1.0, 1.0);
        seen.push(x);
        let got = m.coefficients();
        if !m.scaler_warming() {
            assert_eq!(got, m.beta, "row {t}");
            held += 1;
            continue;
        }
        if seen.len() < 2 {
            continue;
        }
        let n = seen.len() as f64;
        let mut want = vec![m.beta[0][0], 0.0, 0.0];
        for i in 0..2 {
            let mean = seen.iter().map(|x| x[i]).sum::<f64>() / n;
            let var = seen.iter().map(|x| (x[i] - mean).powi(2)).sum::<f64>() / n;
            want[i + 1] = m.beta[0][i + 1] / var.sqrt();
            want[0] -= want[i + 1] * mean;
        }
        for (a, b) in got[0].iter().zip(&want) {
            assert!(
                (a - b).abs() < 1e-9 * b.abs().max(1.0),
                "row {t}: {got:?} {want:?}"
            );
        }
        warming += 1;
    }
    assert!(warming > 3 && held > 50, "{warming} {held}");
}

/// One row of the coefficients is the row of all of them, to the bit; a row
/// that is not there, or a buffer of the wrong length, is refused and left.
#[test]
fn a_coefficient_row_is_the_row_of_the_coefficients() {
    for standardize in [false, true] {
        for average in [false, true] {
            let mut c = cfg(2, 2);
            c.standardize = standardize;
            c.average = average;
            let mut m = Pa::new(c).unwrap();
            let mut seed = 7u64;
            for t in 0..100 {
                let (x, y) = row(&mut seed, 2);
                m.step(&x, &[Some(y), Some(-y)], 1.0, 1.0);
                let all = m.coefficients();
                assert_eq!(all.len(), 2);
                for (j, want) in all.iter().enumerate() {
                    let mut dst = [f64::NAN; 3];
                    assert!(m.coefficient_row_into(j, &mut dst), "row {t} {j}");
                    assert_eq!(dst.map(f64::to_bits).to_vec(), {
                        want.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    });
                }
                for len in [2, 4] {
                    let mut dst = vec![7.0; len];
                    assert!(!m.coefficient_row_into(0, &mut dst), "row {t} {len}");
                    assert_eq!(dst, vec![7.0; len]);
                }
                let mut dst = [7.0; 3];
                assert!(!m.coefficient_row_into(2, &mut dst));
                assert_eq!(dst, [7.0; 3]);
            }
        }
    }
}

/// Under `average` the coefficients are the mean of the iterates after each
/// row, and the prediction is read off them.
#[test]
fn an_average_is_the_mean_of_the_iterates_and_serves_the_prediction() {
    for k in [2, 6] {
        let mut c = cfg(k, 1);
        c.average = true;
        let mut m = Pa::new(c).unwrap();
        let mut seed = 31u64;
        let mut sum = vec![0.0; k + 1];
        for t in 0..60 {
            let (x, y) = row(&mut seed, k);
            let got = m.coefficients();
            let pred = m.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            if t > 0 {
                let want: f64 =
                    got[0][0] + x.iter().zip(&got[0][1..]).map(|(x, b)| x * b).sum::<f64>();
                assert!((pred - want).abs() < 1e-9, "row {t}: {pred} {want}");
            }
            for (s, b) in sum.iter_mut().zip(&m.beta[0]) {
                *s += b;
            }
            for (a, s) in m.coefficients()[0].iter().zip(&sum) {
                let mean = s / f64::from(t + 1);
                assert!((a - mean).abs() < 1e-9, "row {t}: {a} {mean}");
            }
        }
    }
}

/// Under a box, the slopes read out stay inside it on every row, the averaged
/// ones too, for a target that stopped coming while the scales went on moving.
#[test]
fn a_box_holds_a_target_that_stopped_coming() {
    for average in [false, true] {
        let mut c = cfg(2, 2);
        c.standardize = true;
        c.average = average;
        c.constraint = Some(Constraint {
            lo: vec![-0.25; 2],
            hi: vec![0.25; 2],
            sum: None,
        });
        let mut m = Pa::new(c).unwrap();
        let mut seed = 41u64;
        for t in 0..80 {
            let (mut x, y) = row(&mut seed, 2);
            // The features spread as the stream goes on.
            x.iter_mut().for_each(|v| *v *= 1.0 + 0.2 * f64::from(t));
            let second = (t < 6).then_some(-y);
            m.step(&x, &[Some(y), second], 1.0, 1.0);
            for row in m.coefficients() {
                assert!(
                    row[1..].iter().all(|v| v.abs() <= 0.25 + 1e-12),
                    "row {t} {average}: {row:?}"
                );
            }
        }
    }
}

/// The default floor reads Kish's size only while asked to, and the counts it
/// gives are those of the rows that carried each target.
#[test]
fn kish_counts_are_kept_only_while_asked_for() {
    let mut m = Pa::new(cfg(2, 2)).unwrap();
    let mut out = Vec::new();
    assert!(!m.min_weight_kish());
    assert!(!m.target_kish_into(&mut out));
    m.set_min_weight_kish(true);
    assert!(m.min_weight_kish());
    let mut seed = 3u64;
    for t in 0..5 {
        let (x, y) = row(&mut seed, 2);
        m.step(&x, &[Some(y), (t < 3).then_some(y)], 1.0, 2.0);
    }
    assert!(m.target_kish_into(&mut out));
    assert!(
        (out[0] - 5.0).abs() < 1e-12 && (out[1] - 3.0).abs() < 1e-12,
        "{out:?}"
    );
    m.set_min_weight_kish(false);
    assert!(!m.min_weight_kish());
}

/// A cfg writes `average` only when it is on, and reads back what it was.
#[test]
fn average_is_written_only_when_on() {
    for average in [false, true] {
        let mut c = cfg(2, 1);
        c.average = average;
        let bytes = rmp_serde::to_vec_named(&c).unwrap();
        let written = bytes.windows(7).any(|w| w == b"average");
        assert_eq!(written, average);
        assert_eq!(rmp_serde::from_slice::<PaCfg>(&bytes).unwrap(), c);
    }
}

/// A saved state is loaded only with each part at the cfg's shape and each sum
/// one a stream could have written.
#[test]
fn a_damaged_state_is_refused() {
    let fed = |c: PaCfg| {
        let mut m = Pa::new(c).unwrap();
        m.set_min_weight_kish(true);
        let mut seed = 17u64;
        for _ in 0..40 {
            let (x, y) = row(&mut seed, 2);
            m.step(&x, &[Some(y), Some(y)], 1.0, 1.0);
        }
        m
    };
    let load = |m: Pa| Pa::restore(&State::new(ModelState::Pa(Box::new(m))));
    let plain = fed(cfg(2, 2));
    let mut scaled_cfg = cfg(2, 2);
    scaled_cfg.standardize = true;
    let scaled = fed(scaled_cfg);
    let mut avg_cfg = cfg(2, 2);
    avg_cfg.average = true;
    let averaged = fed(avg_cfg);
    for good in [&plain, &scaled, &averaged] {
        assert!(load(good.clone()).is_ok());
    }
    fn repeats(saved: &str) -> Repeats {
        serde_json::from_str(saved).unwrap()
    }
    type Damage = fn(&mut Pa);
    let plain_damage: [(&str, Damage); 15] = [
        ("young rows for three targets", |m| {
            let (mut spread, mut young) = (TargetSpread::new(3), YoungSpreads::default());
            spread.learn(
                0,
                Some(1.0),
                1.0,
                1.0,
                Hold::usual(&mut young, &mut Repeats::default()),
            );
            m.young_spread = young;
        }),
        ("repeats for one target", |m| m.repeats = repeats("[[1.0]]")),
        ("a last value and no weight of its repeats", |m| {
            m.repeats = repeats("[[1.0, null], []]");
        }),
        ("a coefficient row short of one", |m| {
            m.beta.pop();
        }),
        ("a coefficient row too narrow", |m| {
            m.beta[1].pop();
        }),
        ("a target weight short", |m| {
            m.w_target.pop();
        }),
        ("squares for three targets", |m| {
            m.kish.set_on(false, &[]);
            m.kish.set_on(true, &[1.0; 3]);
        }),
        ("sizes for three targets", |m| m.own_size = vec![2.0; 3]),
        ("spreads for three targets", |m| {
            m.spread = TargetSpread::new(3);
        }),
        ("a scaler without standardize", |m| {
            m.scaler = Some(EwDiag::new(3));
        }),
        ("a weight sum that is no number", |m| m.w_sum = f64::NAN),
        ("a weight sum below 0", |m| m.w_sum = -1.0),
        ("a target weight that is no number", |m| {
            m.w_target[1] = f64::NAN;
        }),
        ("a target weight below 0", |m| m.w_target[1] = -1.0),
        ("an average the cfg does not ask for", |m| {
            m.avg = Some(crate::sgd::variants::AvgState::new(&m.beta));
        }),
    ];
    for (what, damage) in plain_damage {
        let mut m = plain.clone();
        damage(&mut m);
        assert!(load(m).is_err(), "{what}");
    }
    let scaled_damage: [(&str, Damage); 2] = [
        ("standardize without a scaler", |m| m.scaler = None),
        ("a scaler of another width", |m| {
            m.scaler = Some(EwDiag::new(4));
        }),
    ];
    for (what, damage) in scaled_damage {
        let mut m = scaled.clone();
        damage(&mut m);
        assert!(load(m).is_err(), "{what}");
    }
    let mut warmed = plain.clone();
    assert_ne!(scaled.warmup, Warmup::default());
    warmed.warmup = scaled.warmup.clone();
    assert!(load(warmed).is_err(), "a warm-up without a scaler");
    let mut none = averaged.clone();
    none.avg = None;
    assert!(load(none).is_err(), "average without an average");
    let mut narrow = averaged.clone();
    narrow.avg.as_mut().unwrap().beta.pop();
    assert!(load(narrow).is_err(), "an average of the wrong shape");
}

/// Once held, a row of the stream's own weight or lighter is learned by the
/// scaler as it is read; a heavier one is read at one row's weight and learned
/// afterwards at its own.
#[test]
fn a_held_row_is_learned_by_its_read_unless_it_is_heavy() {
    let mut c = cfg(2, 1);
    c.standardize = true;
    let mut m = Pa::new(c).unwrap();
    let mut seed = 43u64;
    let (mut light, mut heavy) = (0, 0);
    for t in 0..200 {
        let (x, y) = row(&mut seed, 2);
        let held = !m.scaler_warming();
        let weight = if held && t % 7 == 0 { 5.0 } else { 1.0 };
        let before = LEARNED_BY_READ.get();
        m.step(&x, &[Some(y)], 1.0, weight);
        let by_read = LEARNED_BY_READ.get() - before;
        assert_eq!(by_read, usize::from(held && weight <= 1.0), "row {t}");
        light += usize::from(held && weight <= 1.0);
        heavy += usize::from(weight > 1.0);
    }
    assert!(light > 50 && heavy > 5, "{light} {heavy}");
}
