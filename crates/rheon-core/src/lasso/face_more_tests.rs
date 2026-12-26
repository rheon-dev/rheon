//! The ridge is on the diagonal, what a short system costs, and which
//! buffers a thread keeps.

use super::*;

/// A ridge of `l2` asks of `C` what `C + l2 I` asks: here two of three
/// features are one, so the ridge alone tells them apart, at multiples of the
/// floor on both sides of what that takes, and for every place the pair can
/// stand in.
#[test]
fn a_ridge_is_added_to_the_diagonal() {
    let (mut yes, mut no) = (0, 0);
    for (p, q) in [(0, 1), (0, 2), (1, 2)] {
        let mut c = [0.0; 9];
        for i in 0..3 {
            c[i * 3 + i] = 1.0;
        }
        (c[p * 3 + q], c[q * 3 + p]) = (1.0, 1.0);
        for times in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 6.0, 20.0] {
            let l2 = times * floor();
            let mut ridged = c;
            for i in 0..3 {
                ridged[i * 3 + i] += l2;
            }
            let want = definite(&ridged, 3, 0.0);
            assert_eq!(definite(&c, 3, l2), want, "({p}, {q}) at {times} floors");
            yes += usize::from(want);
            no += usize::from(!want);
        }
    }
    assert!(yes > 0 && no > 0, "{yes} {no}");
}

/// Six coefficients of six cost `6² (6/3 + 3) / (2 · 6²)`, three sweeps: at a
/// tenth a sweep they bring 0.99 to `9.9·10⁻⁴`, under the limit.
#[test]
fn six_coefficients_cost_three_sweeps() {
    let six = [1.0; 6];
    assert!(due(None, 6, &six, (10.1, 1.01), 1e-3));
    assert!(!due(None, 6, &six, (9.9, 0.99), 1e-3));
}

/// The system's room, `a`, in the buffers this thread keeps.
fn kept_room() -> usize {
    let bufs = BUFS.take();
    let room = bufs.as_ref().map_or(0, |b| b.a.capacity());
    BUFS.set(bufs);
    room
}

/// A thread keeps the system's room for a support of up to `KEEP` features
/// and drops it past that, after a test for definiteness and after a step.
#[test]
fn a_thread_keeps_no_room_for_a_support_past_keep() {
    let identity = |k: usize| -> Vec<f64> {
        (0..k * k)
            .map(|at| f64::from(u8::from(at / k == at % k)))
            .collect()
    };
    for (k, kept) in [(2, true), (KEEP, true), (KEEP + 1, false)] {
        assert!(definite(&identity(k), k, 0.5));
        assert_eq!(kept_room() >= k * k, kept, "definite of {k}");
        assert!(kept || kept_room() == 0, "definite of {k}: {}", kept_room());

        let mut b = vec![1.0; k];
        step(&identity(k), k, &vec![2.0; k], (0.1, 0.0), false, &mut b, 1);
        assert_eq!(kept_room() >= k * k, kept, "step of {k}");
        assert!(kept || kept_room() == 0, "step of {k}: {}", kept_room());
    }
}

/// With no `l1` part a crossing of 0 is nothing: the step lands on the
/// minimiser to the bit whatever signs it started at.
#[test]
fn without_an_l1_part_the_signs_at_the_start_change_nothing() {
    let mut s = 1u64;
    let mut uniform = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    for case in 0..50 {
        let k = 5;
        let c: Vec<f64> = (0..k * k)
            .map(|at| if at / k == at % k { 1.0 } else { 0.5 })
            .collect();
        let d: Vec<f64> = (0..k).map(|_| uniform()).collect();
        let step_from = |start: &[f64]| {
            let mut b = start.to_vec();
            step(&c, k, &d, (0.0, 0.0), false, &mut b, 1);
            b
        };
        let one: Vec<f64> = (0..k).map(|_| uniform()).collect();
        let other: Vec<f64> = one.iter().map(|v| -v).collect();
        assert_eq!(step_from(&one), step_from(&other), "{case}");
    }
}

/// A coefficient whose solution is exactly 0 has not crossed it: the step
/// lands on the minimiser exactly, the other coefficient too, here one far
/// below a unit in the last place of where it started.
#[test]
fn a_solution_of_zero_is_no_crossing() {
    let tiny = 2f64.powi(-60);
    let mut b = [0.5, 1.0];
    step(
        &[1.0, 0.0, 0.0, 1.0],
        2,
        &[tiny, 2.0 * tiny],
        (tiny, 0.0),
        false,
        &mut b,
        1,
    );
    assert_eq!(b, [0.0, tiny]);
}

/// Where the slope to the minimiser is 0 in doubles, the coefficients are on
/// it to rounding and stay: here a crossing whose slope is a product under the
/// smallest double.
#[test]
fn a_step_whose_slope_is_zero_moves_nothing() {
    let mut b = [1e-200];
    step(&[1.0], 1, &[0.0], (1e-200, 0.0), false, &mut b, 1);
    assert_eq!(b, [1e-200]);
}

/// Under `positive = true`, tied blocking coordinates are all zeroed (whether
/// `b + t * (z - b)` rounds strictly negative or strictly positive), a tiny
/// negative target with `t == 1.0` in doubles is clamped to 0, and subsequent
/// iterations stay non-negative.
#[test]
fn positive_step_zeroes_all_tied_blockers_and_never_goes_negative() {
    let id3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    // Tied negative-rounding pair: `0.1 + t * (-1.4000000000000001 - 0.1) = -1.39e-17`.
    let mut b_neg = [0.1, 0.1, 1.0];
    step(
        &id3,
        3,
        &[-1.400_000_000_000_000_1, -1.400_000_000_000_000_1, 2.0],
        (0.0, 0.0),
        true,
        &mut b_neg,
        1,
    );
    assert_eq!(b_neg[0], 0.0);
    assert_eq!(b_neg[1], 0.0);
    assert!(b_neg[2] > 1.0, "{b_neg:?}");

    // Multi-iteration run from the same tied pair settles on `[0, 0, 1.95]`.
    let mut b_multi = [0.1, 0.1, 1.0];
    step(
        &id3,
        3,
        &[-1.35, -1.35, 2.0],
        (0.05, 0.0),
        true,
        &mut b_multi,
        4,
    );
    assert_eq!(b_multi[0], 0.0);
    assert_eq!(b_multi[1], 0.0);
    assert!((b_multi[2] - 1.95).abs() < 1e-15, "{b_multi:?}");

    // Tied positive-rounding pair: `0.1 + t * (-5.6000000000000005 - 0.1) = +1.39e-17`.
    // Both tied blockers must be exact 0.0 on the first step.
    let mut b_pos = [0.1, 0.1, 1.0];
    step(
        &id3,
        3,
        &[-5.600_000_000_000_000_5, -5.600_000_000_000_000_5, 2.0],
        (0.0, 0.0),
        true,
        &mut b_pos,
        1,
    );
    assert_eq!(b_pos[0], 0.0);
    assert_eq!(b_pos[1], 0.0);
    assert!(b_pos[2] > 1.0, "{b_pos:?}");

    // Tiny negative `z` where `b / (b - z) == 1.0` in doubles must still clamp to 0.0.
    let mut b_tiny = [1.0, 1.0];
    step(
        &[1.0, 0.0, 0.0, 1.0],
        2,
        &[-1e-20, 2.0],
        (0.0, 0.0),
        true,
        &mut b_tiny,
        1,
    );
    assert_eq!(b_tiny, [0.0, 2.0]);
}
