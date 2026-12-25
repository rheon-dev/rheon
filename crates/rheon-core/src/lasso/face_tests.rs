//! The exact step against faer's LU, and each side of what calls for one.

use super::*;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

/// `k` features sharing a factor: correlation `rho` between every two.
fn block(k: usize, rho: f64) -> Vec<f64> {
    (0..k * k)
        .map(|at| if at / k == at % k { 1.0 } else { rho })
        .collect()
}

/// The lasso's objective, `½ bᵀ(C + l2 I)b − dᵀb + l1 Σ|b|`.
fn objective(c: &[f64], d: &[f64], (l1, l2): (f64, f64), b: &[f64]) -> f64 {
    let k = b.len();
    (0..k)
        .map(|i| {
            let cb: f64 = (0..k).map(|j| c[i * k + j] * b[j]).sum();
            0.5 * b[i] * (cb + l2 * b[i]) - d[i] * b[i] + l1 * b[i].abs()
        })
        .sum()
}

/// The minimiser over the coefficients of `b` that are not 0, their signs
/// held, by the oracle's LU.
fn minimiser(c: &[f64], d: &[f64], (l1, l2): (f64, f64), b: &[f64]) -> Vec<f64> {
    let k = b.len();
    let at: Vec<usize> = (0..k).filter(|&i| b[i] != 0.0).collect();
    let a: Vec<f64> = at
        .iter()
        .flat_map(|&i| {
            at.iter()
                .map(move |&j| c[i * k + j] + if i == j { l2 } else { 0.0 })
        })
        .collect();
    let rhs: Vec<f64> = at.iter().map(|&i| d[i] - l1 * b[i].signum()).collect();
    let mut z = vec![0.0; k];
    for (&i, v) in at.iter().zip(crate::oracle::solve(&a, &rhs)) {
        z[i] = v;
    }
    z
}

/// Where every sign holds the step lands on the minimiser, with and without
/// a ridge, and a coefficient at 0 stays there.
#[test]
fn the_step_is_the_minimiser_over_the_coefficients_that_are_not_zero() {
    let c = block(5, 0.9);
    let d = [2.0, 1.97, 1.0, 2.1, 1.98];
    for pens in [(0.01, 0.0), (0.01, 0.3)] {
        let mut b = [0.6, 0.1, 0.0, 1.4, 0.4];
        let z = minimiser(&c, &d, pens, &b);
        assert!(
            z.iter().zip(&b).all(|(z, b)| z * b > 0.0 || *b == 0.0),
            "{pens:?}: a sign moves, {z:?}"
        );
        step(&c, 5, &d, pens, false, &mut b, 1);
        for (b, z) in b.iter().zip(&z) {
            assert!((b - z).abs() < 1e-13, "{pens:?}: {b} for {z}");
        }
        assert_eq!(b[2], 0.0);
    }
}

/// Where a coefficient changes sign on the way the step ends at the least
/// point of the line to the minimiser: against the objective itself, read at
/// 4,000 places on it. Over 300 problems it ends on a crossing, that
/// coefficient at exactly 0, past one or more, whose signs have changed, and
/// short of all of them. Slopes held positive stop at the first crossing at
/// the latest, and with no l1 part and no such bound a crossing is nothing.
#[test]
fn the_step_ends_at_the_least_point_on_the_way() {
    let mut s = 3u64;
    let (mut on, mut past, mut two, mut short) = (0, 0, 0, 0);
    for case in 0..300 {
        let k = 6;
        let c = block(k, 0.6);
        let d: Vec<f64> = (0..k).map(|_| lcg(&mut s)).collect();
        let positive = case % 4 == 3;
        let pens = [(0.05, 0.0), (0.3, 0.1), (0.0, 0.0)][case % 3];
        let start: Vec<f64> = (0..k)
            .map(|_| {
                let v = lcg(&mut s);
                if positive { v.abs() + 1e-3 } else { v }
            })
            .collect();
        let z = minimiser(&c, &d, pens, &start);
        let mut b = start.clone();
        step(&c, k, &d, pens, positive, &mut b, 1);
        let at =
            |t: f64| -> Vec<f64> { start.iter().zip(&z).map(|(b, z)| b + t * (z - b)).collect() };
        let far =
            (0..k).max_by(|&i, &j| (z[i] - start[i]).abs().total_cmp(&(z[j] - start[j]).abs()));
        let far = far.unwrap();
        let share = (b[far] - start[far]) / (z[far] - start[far]);
        for (b, v) in b.iter().zip(at(share)) {
            assert!((b - v).abs() < 1e-12, "{case}: off the line, {b} for {v}");
        }
        let least = objective(&c, &d, pens, &b);
        for t in 0..=4000 {
            let there = at(f64::from(t) / 4000.0);
            if positive && there.iter().any(|v| *v < 0.0) {
                break;
            }
            let v = objective(&c, &d, pens, &there);
            assert!(least <= v + 1e-13, "{case}: {v} at {t}, {least} at {share}");
        }
        let zeros = b.iter().filter(|v| **v == 0.0).count();
        let crossed = b.iter().zip(&start).filter(|(b, s)| *b * *s < 0.0).count();
        assert!(!positive || crossed == 0, "{case}: {b:?}");
        if pens == (0.0, 0.0) && !positive {
            assert!((share - 1.0).abs() < 1e-12);
        } else {
            on += usize::from(zeros == 1);
            past += usize::from(crossed > 0);
            two += usize::from(crossed > 1);
            short += usize::from(share < 1.0 && zeros + crossed == 0);
        }
    }
    assert!(on > 0 && past > 0 && two > 0, "{on} {past} {two} {short}");
}

/// With systems enough the step goes on from there to a point that is the
/// minimiser over its own nonzero coefficients, and each one more it may
/// solve leaves the objective no higher.
#[test]
fn the_step_goes_on_while_it_may() {
    let mut s = 8u64;
    let mut went_on = 0;
    for case in 0..100 {
        let k = 8;
        let c = block(k, 0.7);
        let d: Vec<f64> = (0..k).map(|_| lcg(&mut s)).collect();
        let start: Vec<f64> = (0..k).map(|_| lcg(&mut s)).collect();
        let pens = (0.05, 0.01);
        let mut was = objective(&c, &d, pens, &start);
        let mut last = start.clone();
        for most in [1, 2, 4, 100] {
            let mut b = start.clone();
            step(&c, k, &d, pens, false, &mut b, most);
            let is = objective(&c, &d, pens, &b);
            assert!(is <= was + 1e-14, "{case}, {most}: {was} to {is}");
            went_on += usize::from(most > 1 && b != last);
            (was, last) = (is, b);
        }
        for (b, z) in last.iter().zip(minimiser(&c, &d, pens, &last)) {
            assert!((b - z).abs() < 1e-13, "{case}: {b} for {z}");
        }
    }
    assert!(went_on > 50, "{went_on}");
}

/// A step over a pair of features too close for a solution of half the
/// digits leaves it where it is; one over a pair just far enough apart is
/// solved. The second pivot of a pair of correlation `rho` is `1 - rho²`,
/// about `2 (1 - rho)`, and the floor is `√ε`.
#[test]
fn a_step_over_a_pair_with_no_digit_moves_nothing() {
    let d = [1.0, 0.9];
    let start = [0.5, 0.4];
    for (apart, solved) in [(0.0, false), (0.49, false), (0.51, true)] {
        let c = block(2, 1.0 - apart * floor());
        let mut b = start;
        step(&c, 2, &d, (0.1, 0.0), false, &mut b, 1);
        assert_eq!(b != start, solved, "{apart} of the floor apart: {b:?}");
    }
    let mut none = [0.0; 2];
    step(&block(2, 0.5), 2, &d, (0.1, 0.0), false, &mut none, 1);
    assert_eq!(none, [0.0; 2]);
}

/// A pair is definite once the eigenvalue of its difference, `1 - rho`, is
/// the floor, by the direction tried, which has 0.98 of its length along
/// it; a ridge past the floor makes any pair so.
#[test]
fn a_pair_is_definite_past_half_the_digits() {
    for (apart, is) in [(0.0, false), (0.49, false), (0.97, false), (0.99, true)] {
        let c = block(2, 1.0 - apart * floor());
        assert_eq!(definite(&c, 2, 0.0), is, "{apart} of the floor apart");
        assert!(definite(&c, 2, 2.0 * floor()));
    }
}

/// A combination that vanishes is found where the last feature has only a
/// small part in it, and no pivot shows it. The second of three features is
/// the first but for a thousandth of the third, so `C` has the eigenvalue 0
/// and `C + t I` has `t`, over the vector `(1, -1, 0.001)`; the last pivot is
/// a million times `t`. The direction tried has 0.7 of its length along
/// that vector, so `t` is told from 0 at 0.7 of the floor.
#[test]
fn a_vanishing_combination_no_pivot_shows_is_not_definite() {
    let (sin, cos) = 1e-3f64.sin_cos();
    #[rustfmt::skip]
    let c = [
        1.0, cos, 0.0,
        cos, 1.0, sin,
        0.0, sin, 1.0,
    ];
    let mut solves = Solves::new();
    for (t, is) in [
        (1e-12, false),
        (0.6 * floor(), false),
        (0.8 * floor(), true),
    ] {
        let mut a = c;
        (a[0], a[4], a[8]) = (1.0 + t, 1.0 + t, 1.0 + t);
        let pivots = solve_definite_in(&mut solves, &a, &[], 3, 0, floor(), &mut Vec::new());
        assert!(pivots, "{t:e}: the pivots alone pass");
        assert_eq!(definite(&a, 3, 0.0), is, "{t:e}");
        assert_eq!(definite(&c, 3, t), is, "{t:e} as a ridge");
    }
}

/// A step is due where the sweeps it costs would not settle the descent, and
/// two sweeps since the last one have measured its rate. Four coefficients
/// of eight cost `4² (4/3 + 3) / (2 · 8²)`, one sweep; all eight `17/6`,
/// three.
#[test]
fn a_step_is_due_where_sweeping_on_costs_more() {
    let eight = [1.0; 8];
    let mut four = eight;
    four[4..].fill(0.0);
    let due = |since, b: &[f64], moves| due(since, 8, b, moves, 1e-3);
    // At a tenth a sweep, three more sweeps bring 1.01 to 1.01e-3, over the
    // limit, and 0.99 under it.
    assert!(due(None, &eight, (10.1, 1.01)));
    assert!(!due(None, &eight, (9.9, 0.99)));
    // One more brings 1.01e-2 to 1.01e-3.
    assert!(due(None, &four, (0.101, 0.0101)));
    assert!(!due(None, &four, (0.099, 0.0099)));
    // A descent that is not closing is never going to settle, and the first
    // sweep has no rate to read.
    assert!(due(None, &eight, (1.0, 1.0)));
    assert!(!due(None, &eight, (f64::NAN, 1.0)));
    // The sweeps since the last step.
    assert!(!due(Some(1), &eight, (1.0, 1.0)));
    assert!(due(Some(2), &eight, (1.0, 1.0)));
}
