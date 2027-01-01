//! Tests that hold the scaler's floor and the lanes' choices at their edges
//! (mutation testing of `sgd.rs`): the floor against a history, the small
//! share's choice of the deviation's form, and the scale's choice at zero.

use super::*;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

/// The floor raises the scaler's decay only where the history's decayed
/// weight is strictly below it and there is a history: at the tie, where
/// `floor / W` can round a bit above `lam`, and with no history at all,
/// where `floor / 0` is infinite, the decay is `lam`, to the bit.
#[test]
fn the_floor_binds_only_below_it_and_only_over_a_history() {
    // No history, a floor above `lam · 0`: the decay is `lam`.
    let empty = EwDiag::new(1);
    for lam in [0.9, 0.5, 1.0] {
        assert_eq!(scaler_decay(&empty, lam, 1.0, 1.0).to_bits(), lam.to_bits());
    }
    // The tie `lam · W == floor`, found where dividing back rounds up.
    let mut found = 0;
    for h in [1.5, 2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0, 19.0, 23.0] {
        let mut sc = EwDiag::new(1);
        sc.update(&[1.0], 1.0, h);
        assert_eq!(sc.n_eff(), h);
        for i in 1..200 {
            let lam = 0.5 + f64::from(i) * 0.0025;
            let floor = lam * h;
            if floor / h > lam {
                found += 1;
                assert_eq!(
                    scaler_decay(&sc, lam, 1.0, floor).to_bits(),
                    lam.to_bits(),
                    "lam {lam} h {h}"
                );
            }
        }
    }
    assert!(found > 0, "no tie where the division rounds up");
    // Above the tie it binds: the history keeps its share, `floor / W`.
    let mut sc = EwDiag::new(1);
    sc.update(&[1.0], 1.0, 4.0);
    assert_eq!(scaler_decay(&sc, 0.25, 1.0, 2.0), 0.5);
    assert_eq!(scaler_decay(&sc, 0.25, 1.0, 100.0), 1.0);
    assert_eq!(scaler_decay(&sc, 0.25, 1.0, 1.0), 0.25);
}

/// The lanes choose the deviation's form as `Including::deviation_of`
/// does, and where the choice is made: `a·d` for a history's share `a`
/// in `(0, 2⁻¹⁰)` -- strictly -- and the pair's otherwise, including at
/// `a = 2⁻¹⁰` itself and at `a = 0`, an empty history, where `a·d` would
/// give `-0` for a negative `d`. Widths from `LANES_FROM` with every
/// remainder, with and without the intercept's slot, each held to the
/// loop's bits.
#[test]
fn the_small_share_is_chosen_alike_by_the_lanes_and_the_loop() {
    let same = |a: f64, b: f64| a.to_bits() == b.to_bits();
    let mut checked = 0usize;
    // Per share: the cases in which the two forms of the deviation part
    // in a bit of `z`, at a lane and at a feature past the last one.
    let mut told_apart = std::collections::BTreeMap::<u64, (usize, usize)>::new();
    // (history weight, row weight admitted): the share is
    // `lam·W / (lam·W + w)`, `lam` 1: 0, 1e-6, 1/1024 exactly, a hair
    // above it, and ordinary.
    for (hist, admit) in [
        (0.0, 1.0),
        (1.0, 1e6),
        (1.0, 1023.0),
        (1.0, 1022.0),
        (1.0, 1.0),
    ] {
        for k in [12usize, 13, 15, 16, 19, 24] {
            for off in [0usize, 1] {
                let slots = k + off;
                let mut sc = EwDiag::new(slots);
                let mut st = 11u64 + k as u64;
                if hist > 0.0 {
                    let seed_row: Vec<f64> = (0..slots)
                        .map(|j| 0.3 + 0.7 * lcg(&mut st) + j as f64)
                        .collect();
                    sc.update(&seed_row, 1.0, hist);
                }
                // Negative values among them, for the sign of a zero.
                let x: Vec<f64> = (0..k)
                    .map(|j| {
                        let v = (0.2 + lcg(&mut st).abs()) * 3.0;
                        if j % 2 == 0 { -v } else { v }
                    })
                    .collect();
                let lam = 1.0;
                let (mut z1, mut m1, mut s1) = (vec![0.0; k], vec![0.0; k], vec![0.0; k]);
                standardize_row(&sc, off, &x, lam, admit, 0.0, &mut z1, &mut m1, &mut s1);
                let inc = sc.including_at(scaler_decay(&sc, lam, admit, 0.0), admit);
                let (hi, lo, c) = sc.parts();
                let (mut z2, mut m2, mut s2) = (vec![0.0; k], vec![0.0; k], vec![0.0; k]);
                standardize_scalar(
                    &inc,
                    off,
                    &x,
                    &hi[off..off + k],
                    &lo[off..off + k],
                    &c[off..off + k],
                    &mut z2,
                    &mut m2,
                    &mut s2,
                );
                let a = hist / (hist + admit);
                for i in 0..k {
                    assert!(
                        same(z1[i], z2[i]) && same(m1[i], m2[i]) && same(s1[i], s2[i]),
                        "hist {hist} admit {admit} k {k} off {off} i {i}: z {:?}/{:?}",
                        z1[i],
                        z2[i]
                    );
                    checked += 1;
                    // Where the two forms of the deviation differ in a
                    // bit, which the lanes could mistake for each other.
                    if off == 1 {
                        let d = crate::comp::dev(x[i], hi[off + i], lo[off + i]);
                        let b = admit / (hist + admit);
                        let (mut h2, mut l2) = (hi[off + i], lo[off + i]);
                        crate::comp::add(&mut h2, &mut l2, b * d);
                        let pair = crate::comp::dev(x[i], h2, l2);
                        if !same(a * d, pair) {
                            let e = told_apart.entry(a.to_bits()).or_default();
                            if i >= k - k % 4 {
                                e.1 += 1;
                            } else {
                                e.0 += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(checked, 5 * 2 * (12 + 13 + 15 + 16 + 19 + 24));
    // Each share that decides the form is one the forms part at, in a lane
    // and past the last, so that the lanes' choice is held at each.
    for share in [0.0f64, 1.0 / 1024.0, 1.0 / (1.0 + 1e6)] {
        let (lane, tail) = told_apart
            .get(&share.to_bits())
            .copied()
            .unwrap_or_default();
        assert!(
            lane > 0 && tail > 0,
            "share {share:e}: {lane} lanes, {tail} tails"
        );
    }
}

/// The scale's choice at its edges, held on every platform through
/// `standardize_row` (the lanes, and the features past the last full
/// vector, on an x86-64 CPU with AVX2 from `LANES_FROM` features; the
/// loop elsewhere) and through the loop itself. Four kinds of feature,
/// each at every position mod 4 so that each is once a lane and once
/// past the last: constant 0 (raw second moment exactly 0 through the
/// origin, variance exactly 0 with it), constant 2, constant 1e-150 (a
/// raw moment of 1e-300, positive and small), and one with spread.
/// Through the origin `raw > 0` decides the root against 1; with the
/// intercept `v > 0` does, and `v` of exactly 0 gives scale 1 and a
/// `z` of 0, where a scale of 0 would give 0/0.
#[test]
fn the_scale_choice_holds_at_zero_and_just_above_it_in_lanes_and_tail() {
    let hist = |kind: usize, r: usize| match kind {
        0 => 0.0,
        1 => 2.0,
        2 => 1e-150,
        _ => {
            if r.is_multiple_of(2) {
                1.0
            } else {
                3.0
            }
        }
    };
    let mut checked = 0usize;
    for k in 12..=19usize {
        for shift in 0..4usize {
            for off in [0usize, 1] {
                let slots = k + off;
                let mut sc = EwDiag::new(slots);
                for r in 0..6 {
                    // Slot 0 is the intercept's column when `off` is 1.
                    let x: Vec<f64> = (0..slots)
                        .map(|j| {
                            if j < off {
                                1.0
                            } else {
                                hist((j - off + shift) % 4, r)
                            }
                        })
                        .collect();
                    sc.update(&x, 0.9, 1.0);
                }
                // The row is each constant feature's own value, so that
                // it adds no deviation; the feature with spread gets 2.
                let x: Vec<f64> = (0..k)
                    .map(|j| match (j + shift) % 4 {
                        0 => 0.0,
                        1 => 2.0,
                        2 => 1e-150,
                        _ => 2.0,
                    })
                    .collect();
                let (mut z1, mut m1, mut s1) = (vec![9.0; k], vec![9.0; k], vec![9.0; k]);
                standardize_row(&sc, off, &x, 0.95, 1.0, 1.0, &mut z1, &mut m1, &mut s1);
                let inc = sc.including(scaler_decay(&sc, 0.95, 1.0, 1.0));
                let (hi, lo, c) = sc.parts();
                let (mut z2, mut m2, mut s2) = (vec![9.0; k], vec![9.0; k], vec![9.0; k]);
                standardize_scalar(
                    &inc,
                    off,
                    &x,
                    &hi[off..off + k],
                    &lo[off..off + k],
                    &c[off..off + k],
                    &mut z2,
                    &mut m2,
                    &mut s2,
                );
                for (z, m, s) in [(&z1, &m1, &s1), (&z2, &m2, &s2)] {
                    for i in 0..k {
                        let kind = (i + shift) % 4;
                        let ctx = format!("k={k} shift={shift} off={off} i={i} kind={kind}");
                        let near = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs();
                        match (off, kind) {
                            // Raw second moment exactly 0: scale 1, z the
                            // row's own 0, not 0/0.
                            (0, 0) => assert_eq!((z[i], m[i], s[i]), (0.0, 0.0, 1.0), "{ctx}"),
                            (0, 1) => assert_eq!((z[i], m[i], s[i]), (1.0, 0.0, 2.0), "{ctx}"),
                            // 1e-300 is positive: the root 1e-150 is the
                            // scale, not 1, and z is about 1.
                            (0, 2) => {
                                assert!(near(s[i], 1e-150) && near(z[i], 1.0), "{ctx}");
                                assert_eq!(m[i], 0.0, "{ctx}");
                            }
                            (0, _) => assert!(s[i] > 1.0 && z[i].is_finite(), "{ctx}"),
                            // No spread: scale 1, dev 0, mean the constant.
                            (_, 0) => assert_eq!((z[i], m[i], s[i]), (0.0, 0.0, 1.0), "{ctx}"),
                            (_, 1) => assert_eq!((z[i], m[i], s[i]), (0.0, 2.0, 1.0), "{ctx}"),
                            (_, 2) => {
                                assert_eq!((z[i], m[i], s[i]), (0.0, 1e-150, 1.0), "{ctx}")
                            }
                            // Spread: the sd, below 2 here and not 1.
                            (_, _) => assert!(
                                s[i] > 0.0 && s[i] != 1.0 && s[i] < 2.0 && z[i].is_finite(),
                                "{ctx}: s {}",
                                s[i]
                            ),
                        }
                        checked += 1;
                    }
                }
            }
        }
    }
    assert_eq!(checked, 2 * 2 * 4 * (12 + 13 + 14 + 15 + 16 + 17 + 18 + 19));
}

#[allow(clippy::too_many_arguments)]
fn span_sgd_cfg(
    n_features: usize,
    fit_intercept: bool,
    standardize: bool,
    loss: SgdLoss,
    schedule: LearningRate,
    learning_rate: f64,
    l2: f64,
    clip_gradient: f64,
    target_spread: bool,
) -> SgdCfg {
    SgdCfg {
        n_features,
        n_targets: 1,
        fit_intercept,
        decay: Decay::Halflife(f64::INFINITY),
        loss,
        learning_rate,
        schedule,
        l2,
        min_weight: 0.0,
        clip_gradient,
        constraint: None,
        standardize,
        strict_binary: false,
        huber_scale: crate::HuberScale::Rms,
        huber_scale_decay: None,
        refit_rows: 0,
        min_weight_holds_learning: false,
        target_spread,
        mad_anchor: false,
        refit_clock: None,
        max_state_bytes: None,
        average: false,
        invariant: false,
        l1: 0.0,
        start_outlier_threshold: crate::SGD_START_OUTLIER_THRESHOLD,
        eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
    }
}

/// A span refit's cap is checked before the row moves anything: the first
/// row's growth past it is refused whole, and the model says by how much.
#[test]
fn a_span_refit_refuses_the_first_row_past_its_cap() {
    // Exact first-row cap breach (`held = 32` stamp + `one_row = 40` => `72 > 71`).
    let mut m_cap = Sgd::new(SgdCfg {
        refit_clock: Some(10.0),
        ..span_sgd_cfg(
            1,
            true,
            false,
            SgdLoss::Huber { delta: 1.345 },
            LearningRate::AdaGrad,
            0.05,
            0.0,
            1e3,
            false,
        )
    })
    .unwrap();
    let held0 = m_cap.refit[0].held_bytes();
    let one_row = 8 * (1 + 4) as u64; // Rms scale (`mad` empty) => 40 bytes
    let cap = held0 + one_row - 1;
    m_cap.set_cap_for_test(cap);
    m_cap.step(&[1.0], &[Some(2.0)], 1.0, 1.0);
    assert_eq!(m_cap.state_over_cap(), Some((held0 + one_row, cap)));
}

/// A row of [`LANES_FROM`] features or more, over a history that keeps a
/// share of the weight, is standardized across lanes where the CPU has
/// them, and a shorter one by the loop. The two give the same bits, so the
/// count of rows taken is the only thing that tells them apart.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_wide_row_is_standardized_across_lanes() {
    let lanes = |k: usize| {
        let mut sc = EwDiag::new(k);
        let row: Vec<f64> = (0..k).map(|j| 1.0 + j as f64).collect();
        sc.update(&row, 1.0, 1.0);
        let before = ROWS_IN_LANES.with(std::cell::Cell::get);
        let (mut z, mut mean, mut scale) = (vec![0.0; k], vec![0.0; k], vec![0.0; k]);
        standardize_row(&sc, 0, &row, 1.0, 1.0, 0.0, &mut z, &mut mean, &mut scale);
        ROWS_IN_LANES.with(std::cell::Cell::get) - before
    };
    let has = usize::from(pulp::x86::V3::try_new().is_some());
    assert_eq!(lanes(LANES_FROM), has);
    assert_eq!(lanes(LANES_FROM + 3), has);
    assert_eq!(lanes(LANES_FROM - 1), 0);
}

fn one_target(loss: SgdLoss) -> SgdCfg {
    SgdCfg {
        n_features: 1,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        loss,
        learning_rate: 0.05,
        schedule: LearningRate::AdaGrad,
        l2: 0.0,
        min_weight: 0.0,
        clip_gradient: f64::INFINITY,
        constraint: None,
        standardize: false,
        strict_binary: false,
        huber_scale: match loss {
            SgdLoss::Huber { .. } => crate::HuberScale::Mad,
            _ => crate::HuberScale::Rms,
        },
        huber_scale_decay: None,
        refit_rows: 0,
        min_weight_holds_learning: false,
        target_spread: false,
        mad_anchor: false,
        refit_clock: None,
        max_state_bytes: None,
        l1: 0.0,
        average: false,
        invariant: false,
        start_outlier_threshold: crate::SGD_START_OUTLIER_THRESHOLD,
        eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
    }
}

/// The gate on a step reads the gradient the step takes, `d·z·w` with `w`
/// the row's weight in units of the model's own: a row of weight `1e-100`
/// beside one of `1e50`, whose `d` and `z` are each `1e100`, steps its
/// slope, since `d·z·w` is `1e50` and its square a double, though `(d·z)²`
/// is not. With the clip on the weighted gradient and on the unweighted.
#[test]
fn a_step_whose_weighted_gradient_is_a_double_is_taken() {
    for target_spread in [false, true] {
        let mut m = Sgd::new(SgdCfg {
            target_spread,
            ..one_target(SgdLoss::Squared)
        })
        .unwrap();
        m.step(&[1.0], &[Some(1.0)], 0.0, 1e50);
        let before = m.beta[0][1];
        m.step(&[1e100], &[Some(-1e100)], 1.0, 1e-100);
        assert!(
            m.beta[0][1] < before,
            "target_spread {target_spread}: {:?} from {before}",
            m.beta
        );
    }
}

/// A refit that no pass solves (an `l2` whose penalty over the held rows is
/// past the doubles, so the first least squares is not finite) leaves the
/// one-pass fit, and its scale's sketch is built from the `|e|` the buffer
/// held: the sketch of the same rows with no refit.
#[test]
fn a_refit_no_pass_solves_keeps_the_scale_of_the_rows_held() {
    let run = |refit_rows| {
        let mut m = Sgd::new(SgdCfg {
            n_features: 2,
            refit_rows,
            l2: 1e308,
            learning_rate: 1e-30,
            clip_gradient: 1e3,
            ..one_target(SgdLoss::Huber { delta: 1.345 })
        })
        .unwrap();
        let mut s = 3u64;
        for _ in 0..20 {
            let x = [lcg(&mut s), lcg(&mut s)];
            let y = 3.0 + lcg(&mut s);
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        m
    };
    let (refit, plain) = (run(20), run(0));
    let status = refit.refit_status()[0];
    assert!(status.done && status.failed, "{status:?}");
    let median = |m: &Sgd| m.mad[0].get(0).unwrap_or(0.0);
    let (got, want) = (median(&refit), median(&plain));
    assert!(want > 0.0, "{want}");
    assert!((got - want).abs() <= 0.02 * want, "{got} vs {want}");
}
