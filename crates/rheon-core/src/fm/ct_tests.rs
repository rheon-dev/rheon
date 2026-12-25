//! What two states must agree on to be equal, and which shape a config is
//! sized at.

use super::tests::{cfg, planted};
use super::*;

/// A change to a `T`, by the name of what it changes.
type Edit<T> = (&'static str, fn(&mut T));

fn fitted() -> Fm {
    let mut m = Fm::new(FmCfg {
        n_targets: 2,
        decay: Decay::Halflife(20.0),
        ..cfg(3, 2)
    })
    .unwrap();
    for (x, y) in planted(3, 40, 5) {
        m.step(&x, &[Some(y), Some(-y)], 1.0, 1.5);
    }
    m
}

/// Two states are equal where every number the fit reads is: each one alone
/// that differs tells them apart, and a held age, which is no part of a
/// state, does not.
#[test]
fn states_that_differ_in_one_part_are_not_equal() {
    let m = fitted();
    assert_eq!(m, m.clone());
    let mut held = m.clone();
    held.row_age.hold(3.0, 1.0);
    assert_eq!(m, held);
    let edits: [Edit<Fm>; 9] = [
        ("cfg", |m| m.cfg.min_weight = 1.0),
        ("beta", |m| m.beta[0][0] += 1.0),
        ("latent", |m| m.latent[1][0] += 1.0),
        ("scaler", |m| m.scaler.passed += 1),
        ("target", |m| m.target[0].mean += 1.0),
        ("w_sum", |m| m.w_sum += 1.0),
        ("w_target", |m| m.w_target[1] += 1.0),
        ("kish", |m| {
            let w = m.w_target.clone();
            m.kish.set_on(true, &w);
        }),
        ("own_size", |m| m.own_size = vec![2.0, 2.0]),
    ];
    for (part, edit) in edits {
        let mut other = m.clone();
        edit(&mut other);
        assert!(other != m, "{part} differs");
        assert!(m != other, "{part} differs");
    }
}

/// The state's size is held against the cap only where the model has targets,
/// features and factors: a setting of 0 is refused by its own name, and no
/// size is reported for a model that has no shape.
#[test]
fn a_setting_of_0_is_refused_without_a_size_of_the_state() {
    let edits: [Edit<FmCfg>; 3] = [
        ("target", |c| c.n_targets = 0),
        ("feature", |c| c.n_features = 0),
        ("n_factors", |c| c.n_factors = 0),
    ];
    for (name, edit) in edits {
        let mut c = FmCfg {
            max_state_bytes: Some(1),
            ..cfg(2, 2)
        };
        edit(&mut c);
        let e = Fm::new(c).unwrap_err();
        assert!(e.contains(name), "{name}: {e}");
        assert!(!e.contains("the state takes"), "{name}: {e}");
    }
    // With the shape in hand, the size is what a cap of one byte refuses.
    let e = Fm::new(FmCfg {
        max_state_bytes: Some(1),
        ..cfg(2, 2)
    })
    .unwrap_err();
    assert!(e.contains("the state takes"), "{e}");
}

/// The logistic link is `σ(r) = 1/(1 + e^-r)` on both sides of 0, to rounding,
/// with `σ(0) = ½` and `σ(−r) = 1 − σ(r)`; far from 0 it is 0 or 1 with no
/// overflow on the way, and keeps the smallest doubles before it is 0.
#[test]
fn the_logistic_link_is_the_logistic_function_without_overflow() {
    assert_eq!(sigmoid(0.0), 0.5);
    for r in [1e-9f64, 0.3, 1.0, 2.5, 20.0, 36.0] {
        let want = 1.0 / (1.0 + (-r).exp());
        assert!((sigmoid(r) - want).abs() <= 2.0 * f64::EPSILON, "{r}");
        assert!(
            (sigmoid(-r) - (1.0 - want)).abs() <= 2.0 * f64::EPSILON,
            "{r}"
        );
    }
    assert_eq!(sigmoid(800.0), 1.0);
    assert_eq!(sigmoid(-800.0), 0.0);
    // e^-740 is a subnormal, and its own link there, to within one step of
    // the subnormals: a platform's `exp` may round its last bit either way.
    let tiny = sigmoid(-740.0);
    let want = (-740.0f64).exp();
    assert!(
        tiny > 0.0 && (tiny - want).abs() <= f64::from_bits(1),
        "{tiny:e}"
    );
}

/// `n_eff` is the decayed weight of every row, `Σ wᵢ·0.5^(age/h)`, and
/// `target_weights` each target's over the rows that carried it: the second
/// target here is absent every third row.
#[test]
fn the_weights_are_the_rows_decayed_by_their_age() {
    let h = 10.0;
    let mut m = Fm::new(FmCfg {
        n_targets: 2,
        decay: Decay::Halflife(h),
        ..cfg(3, 2)
    })
    .unwrap();
    let rows: Vec<(f64, bool)> = (0..30)
        .map(|i| ([1.0, 0.5, 2.0][i % 3], i % 3 != 2))
        .collect();
    for ((x, y), &(w, both)) in planted(3, 30, 9).iter().zip(&rows) {
        m.step(x, &[Some(*y), both.then_some(-y)], 1.0, w);
    }
    let decayed = |carried: fn(bool) -> bool| -> f64 {
        rows.iter()
            .enumerate()
            .filter(|(_, r)| carried(r.1))
            .map(|(i, r)| r.0 * 0.5f64.powf((rows.len() - 1 - i) as f64 / h))
            .sum()
    };
    let (all, both) = (decayed(|_| true), decayed(|b| b));
    assert!((m.n_eff() - all).abs() <= 1e-12 * all, "{}", m.n_eff());
    let t = m.target_weights();
    assert_eq!(t.len(), 2);
    assert!((t[0] - all).abs() <= 1e-12 * all, "{t:?}");
    assert!((t[1] - both).abs() <= 1e-12 * both, "{t:?}");
}

/// What the bank reads of a fit's weights: each target's decayed weight
/// written over the buffer handed, the number of targets, and, under the floor
/// of one row, each target's Kish size `(Σ wᵢ)² / Σ wᵢ²` of its rows decayed
/// to now; without that floor there is none.
#[test]
fn the_banks_reads_are_the_targets_weights_and_kish_sizes() {
    let h = 10.0;
    for n_targets in [2, 3] {
        let m = Fm::new(FmCfg {
            n_targets,
            ..cfg(2, 2)
        })
        .unwrap();
        assert_eq!(m.n_targets(), n_targets);
    }
    let mut m = Fm::new(FmCfg {
        n_targets: 2,
        decay: Decay::Halflife(h),
        ..cfg(2, 2)
    })
    .unwrap();
    let mut out = vec![5.0];
    assert!(!m.min_weight_kish());
    assert!(!m.target_kish_into(&mut out));
    assert!(out.is_empty(), "{out:?}");
    m.set_min_weight_kish(true);
    assert!(m.min_weight_kish());
    let weights = [2.0, 0.5, 3.0, 1.0, 4.0];
    for (i, (x, y)) in planted(2, weights.len(), 3).iter().enumerate() {
        m.step(x, &[Some(*y), (i != 2).then_some(-y)], 1.0, weights[i]);
    }
    let sums = |skip: Option<usize>| -> (f64, f64) {
        weights
            .iter()
            .enumerate()
            .filter(|(i, _)| Some(*i) != skip)
            .map(|(i, w)| w * 0.5f64.powf((weights.len() - 1 - i) as f64 / h))
            .fold((0.0, 0.0), |(s, q), w| (s + w, q + w * w))
    };
    let mut got = vec![7.0];
    assert!(m.target_n_eff_into(&mut got));
    let mut kish = vec![7.0];
    assert!(m.target_kish_into(&mut kish));
    assert_eq!((got.len(), kish.len()), (2, 2));
    for (j, skip) in [None, Some(2)].into_iter().enumerate() {
        let (s, q) = sums(skip);
        assert!((got[j] - s).abs() <= 1e-12 * s, "{got:?}");
        assert!((kish[j] - s * s / q).abs() <= 1e-12 * s * s / q, "{kish:?}");
    }
    m.set_min_weight_kish(false);
    assert!(!m.min_weight_kish());
    assert!(!m.target_kish_into(&mut kish));
}

/// The read at another floor is the twin's built with that floor, and leaves
/// the model at its own.
#[test]
fn a_read_at_another_floor_is_the_models_own_prediction() {
    let at = |min_weight| {
        let mut m = Fm::new(FmCfg {
            n_targets: 2,
            min_weight,
            ..cfg(3, 2)
        })
        .unwrap();
        for (x, y) in planted(3, 20, 4) {
            m.step(&x, &[Some(y), Some(-y)], 1.0, 1.0);
        }
        m
    };
    let (mut held, twin) = (at(100.0), at(0.0));
    let x = [0.3, -0.4, 0.7];
    let want = twin.predict(&x, 1.0);
    let got = held.predict_with_floor(&x, &[None, None], 1.0, 0.0);
    assert_eq!(got.pred, want.pred);
    assert_eq!(got.n_eff, want.n_eff);
    assert!(got.pred.iter().all(|p| p.is_finite()));
    assert!(held.predict(&x, 1.0).pred.iter().all(|p| p.is_nan()));
}
