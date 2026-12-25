//! Problems whose numbers are far apart or very small: each condition is to be
//! read beside the terms its own number is summed from.

use super::*;

/// The solve ends `Converged` at `want`, to `1e-14` of each coordinate.
fn ends_at(
    h: &[f64],
    c: &[f64],
    lo: &[f64],
    hi: &[f64],
    eq: Option<(&[f64], f64)>,
    start: &[f64],
    want: &[f64],
) {
    let (got, x) = solve(h, c, lo, hi, eq, start);
    assert_eq!(got.status, QpStatus::Converged, "c {c:?} a {eq:?}: {x:?}");
    for (x, w) in x.iter().zip(want) {
        assert!((x - w).abs() <= 1e-14 * w.abs(), "c {c:?}: {x:e} for {w:e}");
    }
}

/// A slope is one however slight: with nothing else in its gradient there is
/// no rounding for it to be. Below `1.5e-162` its square is no double, and
/// below `1e-308` neither is the step along it to a bound.
#[test]
fn a_slope_is_followed_however_slight() {
    for c in [
        1.0, 3.1e-151, 3.0e-151, 1e-161, 1e-163, 1e-170, 1e-300, 1e-310, 5e-324,
    ] {
        ends_at(&[0.0], &[c], &[-1.0], &[2.0], None, &[0.0], &[2.0]);
        ends_at(&[0.0], &[-c], &[-1.0], &[2.0], None, &[0.0], &[-1.0]);
        // Beside a coordinate whose own terms are ordinary.
        ends_at(
            &[4.0, 0.0, 0.0, 0.0],
            &[2.0, c],
            &[-1.0; 2],
            &[2.0; 2],
            None,
            &[0.0; 2],
            &[0.5, 2.0],
        );
    }
    // None at all is no slope: the point stays where it is.
    ends_at(&[0.0], &[0.0], &[-1.0], &[2.0], None, &[0.5], &[0.5]);
    // Nothing ends this one, and it is no rounding.
    let (got, _) = solve(&[0.0], &[1e-300], &[-1.0], &[INF], None, &[0.0]);
    assert_eq!(got.status, QpStatus::Failed);
}

/// A sum of products under `1e-308` is held to what they round to, a few of
/// the least double, where `ε` of their size is less than one.
#[test]
fn a_sum_of_the_least_doubles_is_held_to_their_rounding() {
    let tiny = f64::from_bits(1);
    let on = |a: &[f64], y: &[f64], rhs: f64| {
        let work = QpWork {
            a: a.to_vec(),
            y: y.to_vec(),
            ..QpWork::default()
        };
        on_sum(&work, rhs)
    };
    // Two products: 4 (2 + 2) of the least double, and no more.
    assert!(on(&[0.6, 0.8], &[0.0; 2], 16.0 * tiny));
    assert!(!on(&[0.6, 0.8], &[0.0; 2], 17.0 * tiny));
    // Of ordinary size it is `16 ε` of the terms' sizes, as it was.
    let size = 16.0 * f64::EPSILON;
    assert!(on(&[1.0, 0.0], &[1.0, 0.0], 1.0 + 1.9 * size));
    assert!(!on(&[1.0, 0.0], &[1.0, 0.0], 1.0 + 2.1 * size));

    let one = 1e-300;
    let (lo, hi) = ([0.0; 2], [1.0, 2.0]);
    let row = [1.0, 2.0];
    ends_at(
        &[0.0; 4],
        &[-one, -one],
        &lo,
        &hi,
        Some((&row, 9.0 * one)),
        &[one, 4.0 * one],
        &[0.0, 4.5 * one],
    );
}

/// A coordinate out of the sum, without moments, has the whole of its slope
/// whatever the others' gradients are: the sum takes nothing from it.
#[test]
fn a_flat_coordinate_out_of_the_sum_keeps_its_slope() {
    for c0 in [3.0, 3e4, 3e6, 3e9, 3e15] {
        for slope in [1e-10, 1.0] {
            ends_at(
                &[4.0, 0.0, 0.0, 0.0],
                &[c0, -slope],
                &[-1.0; 2],
                &[2.0; 2],
                Some((&[1.0, 0.0], 1.0)),
                &[1.0; 2],
                &[1.0, -1.0],
            );
            // In the other order, where the first is out of the sum.
            ends_at(
                &[0.0, 0.0, 0.0, 4.0],
                &[-slope, c0],
                &[-1.0; 2],
                &[2.0; 2],
                Some((&[0.0, 1.0], 1.0)),
                &[1.0; 2],
                &[-1.0, 1.0],
            );
        }
    }
}

/// A coordinate in the sum by a coefficient far smaller than another's has
/// its own slope less its share of the multiplier, which is as much smaller:
/// neither order loses it.
#[test]
fn a_slight_part_of_the_sum_leaves_a_coordinate_its_slope() {
    for small in [1e-3, 1e-9, 1e-15] {
        // The steep coordinate meets the sum, and the slight one falls to 0.
        for (a, steep) in [([1.0, small], 0), ([small, 1.0], 1)] {
            let mut h = [0.0; 4];
            h[3 * steep] = 4.0;
            let mut c = [-1.0; 2];
            c[steep] = 4.0;
            let start = [1.0; 2];
            let (got, x) = solve(
                &h,
                &c,
                &[0.0; 2],
                &[2.0; 2],
                Some((&a, 1.0 + small)),
                &start,
            );
            assert_eq!(got.status, QpStatus::Converged, "{a:?}: {x:?}");
            assert!(x[1 - steep] == 0.0, "{a:?}: {x:?}");
            assert!((x[steep] - 1.0 - small).abs() <= 1e-15, "{a:?}: {x:?}");
        }
    }
}

/// A coordinate out of a sum it stands first of, with a curved gradient of
/// `1e-4` beside one of `1e4`: the reflection is about the other one.
#[test]
fn a_curved_coordinate_out_of_the_sum_keeps_its_gradient() {
    let c = [0.000_710_463_762_310_499_7, 1_403.615_741_501_945];
    ends_at(
        &[4.0, 0.0, 0.0, 0.0],
        &c,
        &[-1.0, -2.0],
        &[1.0, 2.0],
        Some((&[0.0, 1.0], -1.0)),
        &[1.0, -1.0],
        &[c[0] / 4.0, -1.0],
    );
}

/// A coordinate without moments that a sum ties to one with them, at `1e8`
/// times its coefficient, curves by `1e-16` of a unit. Its descent ends at
/// its lowest point, or at the bound before it. This one ran to its cap,
/// between the bound past the lowest point and the start.
#[test]
fn a_slight_curvature_ends_a_descent() {
    #[rustfmt::skip]
    let h = [
        1.0, -1.0, -2.0, 0.0, 0.0, //
        -1.0, 1.0, 2.0, 0.0, 0.0, //
        -2.0, 2.0, 4.0, 0.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let c = [0.0, -1e-4, -1e-4, 1e-10, 2.000_001e-4];
    let lo = [-1.0, 0.0, 0.0, 0.0, 0.0];
    let start = [0.0, 0.0, 0.0, 0.0, 2.0];
    // With `x4` at 2, `x3 = t` and `x0 = -t / r`, the objective is
    // `(t / r)^2 / 2 - 1e-10 t`, least at `1e-10 r^2`.
    for (a0, a3) in [(10.0, 0.1), (1e4, 1e-3), (1e5, 1e-3)] {
        let r: f64 = a0 / a3;
        let a = [a0, 1.0, 1.0, a3, -1.0];
        let t = 1e-10 * r * r;
        for (end, x3) in [(INF, t), (2.0 * t, t), (0.5 * t, 0.5 * t)] {
            let hi = [0.0, INF, INF, end, 2.0];
            let eq = Some((&a[..], -2.0));
            let (got, x) = solve(&h, &c, &lo, &hi, eq, &start);
            assert_eq!(got.status, QpStatus::Converged, "{r:e}, to {end:e}: {x:?}");
            assert!((x[3] - x3).abs() <= 1e-9 * x3, "{r:e}, to {end:e}: {x:?}");
            assert!(
                (x[0] + x3 / r).abs() <= 1e-9 * x3 / r + 1e-15 / a0,
                "{r:e}: {x:?}"
            );
            assert_eq!(x[4], 2.0);
        }
    }
}

/// A ray has a lowest point where its curvature is more than `flat` of the
/// terms it is summed from and it goes down: on each side of both.
#[test]
fn a_ray_ends_where_it_curves_and_descends() {
    let end = |h: [f64; 4], g: [f64; 2], p: [f64; 2]| {
        let work = QpWork {
            h_ff: h.to_vec(),
            g_f: g.to_vec(),
            ..QpWork::default()
        };
        lowest_along(&work, &p, 1e-12)
    };
    // One term, `1e-16`, and every digit of it: `-p'g / p'Hp`.
    let slight = [1.0, 0.0, 0.0, 0.0];
    let there = end(slight, [0.0, -1.0], [1e-8, 1.0]);
    assert!((there - 1e16).abs() <= 10.0, "{there:e}");
    assert_eq!(end(slight, [0.0, 1.0], [1e-8, 1.0]), INF);
    // Terms of 1 that leave `4e-12` of them, and `4e-13`.
    let equal = |off: f64| [1.0, off - 1.0, off - 1.0, 1.0];
    assert!(end(equal(8e-12), [-1.0, 0.0], [1.0; 2]).is_finite());
    assert_eq!(end(equal(8e-13), [-1.0, 0.0], [1.0; 2]), INF);
}

/// The reflection stays about the first coordinate, whose bits every solve
/// so far has, unless that would hide some coordinate's gradient.
#[test]
fn the_reflection_moves_only_where_it_must() {
    let order = |a: [f64; 3], g: [f64; 3]| {
        let mut work = QpWork {
            free: vec![0, 1, 2],
            a_f: a.to_vec(),
            g_f: g.to_vec(),
            g_abs: g.map(f64::abs).to_vec(),
            h_ff: (0..9).map(f64::from).collect(),
            ..QpWork::default()
        };
        let norm = a.iter().map(|a| a * a).sum::<f64>().sqrt();
        reflect_about_the_largest(&mut work, norm);
        let of: Vec<f64> = work.free.iter().map(|&i| a[i]).collect();
        assert_eq!(work.a_f, of);
        let of: Vec<f64> = work.free.iter().map(|&i| g[i]).collect();
        assert_eq!(work.g_f, of);
        let entries = work
            .free
            .iter()
            .flat_map(|r| work.free.iter().map(move |c| 3 * r + c));
        assert_eq!(work.h_ff, entries.map(|e| e as f64).collect::<Vec<_>>());
        work.free
    };
    assert_eq!(order([1.0, 2.0, 3.0], [1.0, 1.0, 1.0]), [0, 1, 2]);
    assert_eq!(order([3.0, 2.0, 0.0], [1e-9, 1.0, 1e9]), [0, 1, 2]);
    // The first is out of the sum, with `1e-9` beside `1e9`; beside 1 it is
    // within its tolerance.
    assert_eq!(order([0.0, 2.0, 3.0], [1e-9, 1.0, 1e9]), [2, 1, 0]);
    assert_eq!(order([0.0, 2.0, 3.0], [1e-3, 1.0, 1.0]), [0, 1, 2]);
    // One out of the sum that is not the first loses nothing about it.
    assert_eq!(order([2.0, 0.0, 3.0], [1.0, 1e-9, 1e9]), [0, 1, 2]);
    // One with no gradient of its own has its share of the multiplier's
    // tolerance, which covers its rounding.
    assert_eq!(order([0.5, 1.0, 1.0], [0.0, 1.0, 1.0]), [0, 1, 2]);
    // In the sum by `1e-9` of the largest, whose own tolerance is as much less.
    assert_eq!(order([1e-9, 2.0, 1.0], [1e-9, 1e3, 1.0]), [1, 0, 2]);
}

/// Problems of low rank with coordinates that have no moments, every box
/// closed, so that each has an optimum: with coefficients of the sum and
/// linear terms each over many powers of ten, the answer is `Converged` and
/// optimal in exact arithmetic. One of the 24,000, named below, is cut off at
/// a vertex: a step of 1 in its coordinate of `1e-8` moves the sum by less than the last
/// bit of another's `2e9`.
#[test]
fn a_problem_of_uneven_scale_is_solved() {
    let power = |draw: &mut Draw, span: usize| {
        let e = draw.below(2 * span + 1);
        let ten = |n: usize| (0..n).fold(1.0f64, |p, _| 10.0 * p);
        (1.0 + draw.unit())
            * if e < span {
                1.0 / ten(span - e)
            } else {
                ten(e - span)
            }
    };
    for (row, linear) in [(0, 0), (0, 4), (4, 2), (9, 2), (0, 8), (9, 8)] {
        for seed in 0..4_000 {
            let mut draw = Draw(seed * 7919 + 1);
            let (d, m) = (1 + draw.below(5), 1 + draw.below(3));
            let mut v = vec![0.0; m * d];
            for j in 0..d {
                if draw.below(4) > 0 {
                    for t in 0..m {
                        v[t * d + j] = draw.below(5) as f64 - 2.0;
                    }
                }
            }
            let mut h = vec![0.0; d * d];
            for i in 0..d {
                for j in 0..d {
                    h[i * d + j] = (0..m).map(|t| v[t * d + i] * v[t * d + j]).sum();
                }
            }
            let y: Vec<f64> = (0..m)
                .map(|_| (draw.below(5) as f64 - 2.0) * power(&mut draw, linear))
                .collect();
            let c: Vec<f64> = (0..d)
                .map(|j| {
                    let own: f64 = (0..m).map(|t| v[t * d + j] * y[t]).sum();
                    let more = draw.below(5) < 2;
                    own + if more {
                        draw.sign() * power(&mut draw, linear)
                    } else {
                        0.0
                    }
                })
                .collect();
            let lo: Vec<f64> = (0..d).map(|_| -(draw.below(3) as f64)).collect();
            let hi: Vec<f64> = (0..d).map(|_| draw.below(4) as f64).collect();
            let start: Vec<f64> = (0..d)
                .map(|i| lo[i] + (hi[i] - lo[i]) * 0.25 * draw.below(5) as f64)
                .collect();
            let a: Vec<f64> = (0..d)
                .map(|_| match draw.below(5) {
                    0 => 0.0,
                    _ if row == 0 => 1.0,
                    _ => draw.sign() * power(&mut draw, row),
                })
                .collect();
            let sum: f64 = a.iter().zip(&start).map(|(a, x)| a * x).sum();
            let summed = draw.below(4) > 0 && a.iter().any(|a| *a != 0.0);
            let eq = summed.then_some((&a[..], sum));
            let (got, x) = solve(&h, &c, &lo, &hi, eq, &start);
            let tag = format!("row 1e{row}, linear 1e{linear}, seed {seed}: {x:?}");
            if got.status != QpStatus::Converged {
                assert_eq!((row, linear, seed), (9, 2, 1293), "{tag}: {:?}", got.status);
                continue;
            }
            let miss = Miss::of(&h, &c, &lo, &hi, eq, &x);
            assert!(miss.optimal(d), "{tag}: {miss:?}");
        }
    }
}

/// A ray's curvature is read without the rounding its reflection leaves on
/// the coordinates it does not move: beside a curved one on the same sum, a
/// slope is followed however slight. The two flat ones rise together.
#[test]
fn a_slight_slope_beside_a_curved_coordinate_is_followed() {
    let mut h = [0.0; 9];
    h[8] = 1.0;
    let (lo, hi) = ([-2.0; 3], [2.0; 3]);
    let eq = Some((&[1.0, -1.0, -1.0][..], 0.0));
    for decade in [1e-20, 1e-30, 1e-33, 1e-34, 1e-40, 1e-80, 1e-300] {
        for part in 0..20 {
            let c = [decade * (1.0 + f64::from(part) * 0.45), 0.0, 0.0];
            let (got, x) = solve(&h, &c, &lo, &hi, eq, &[0.0; 3]);
            assert_eq!(got.status, QpStatus::Converged, "{c:?}: {x:?}");
            for (x, want) in x.iter().zip([2.0, 2.0, 0.0]) {
                assert!((x - want).abs() <= 1e-15, "{c:?}: {x:?}");
            }
        }
    }
}

/// Two equal columns in units a million times the third's, unstandardized,
/// under a ridge of at most 2e-15 of their moments: they share the sum
/// equally, by symmetry, and together take the `t` of it for which `(m + r /
/// 2) t = (3.75 + r) (1 - t) + 4.25`. The reflection about the third left
/// them unequal, `7.628317e-13` and `7.628825e-13` for `7.628571e-13`.
#[test]
fn equal_columns_split_the_sum_equally_under_a_slight_ridge() {
    let m = 5.25e12;
    let a = [m, m, 0.0, m, m, 0.0, 0.0, 0.0, 3.75];
    let con = Constraint {
        lo: vec![-INF; 3],
        hi: vec![INF; 3],
        sum: Some(1.0),
    };
    for ridge in [0.0, 1e-12, 1e-6, 1e-2] {
        let mut x = [0.0; 3];
        let mut work = QpWork::default();
        let got = solve_ridge_qp(
            &a,
            &[0.0, 0.0, -4.25],
            3,
            ridge,
            false,
            None,
            None,
            &con,
            None,
            &mut work,
            &mut x,
        );
        assert_eq!(got.status, QpStatus::Converged, "{ridge}: {x:?}");
        let c = 3.75 + ridge;
        let half = 0.5 * (c + 4.25) / (m + 0.5 * ridge + c);
        for x in &x[..2] {
            assert!(
                (x - half).abs() <= 1e-14 * half,
                "{ridge}: {x:e} for {half:e}"
            );
        }
        assert!((x[2] - 1.0).abs() <= 1e-11, "{ridge}: {x:?}");
    }
}

/// A pass that shrinks what is left by less than half is the last: this
/// nearly singular block takes seven iterations, the last of them one that
/// gained too little to go on. A problem that ends sooner does not reach
/// that rule.
#[test]
fn a_pass_that_gains_less_than_half_is_the_last() {
    let h = [
        8.000_000_000_1,
        0.0,
        4.0,
        0.0,
        1e-7,
        0.0,
        4.0,
        0.0,
        2.000_000_1,
    ];
    let c = [1.0, 1.0, 1e-10];
    let eq = Some((&[1.0, -1.0, 1.0][..], -1.0));
    let (lo, hi) = ([-INF; 3], [INF, INF, 0.0]);
    let (got, x) = solve(&h, &c, &lo, &hi, eq, &[-1.0; 3]);
    assert_eq!((got.status, got.iters), (QpStatus::Converged, 7), "{x:?}");
    holds_to_the_optimum(&h, &c, &lo, &hi, eq, &x, "seven");
}

/// An entry of a reflected ray is 0 within the rounding of what it is the
/// difference of, its own and its share, and not beyond it.
#[test]
fn a_reflected_ray_drops_its_own_rounding_alone() {
    // `I - u u'` with `u = (1, 1)` takes `(t, 1)` to `(-1, -t)`, the second
    // a difference of terms of 1 and 1: `16 ε` of 2.
    let at = |t: f64| reflected_ray(&[1.0, 1.0], 1.0, &[t, 1.0]);
    let eps = f64::EPSILON;
    assert_eq!(at(30.0 * eps), vec![-1.0, 0.0]);
    assert!((at(34.0 * eps)[1] + 34.0 * eps).abs() <= eps);
    // An entry the reflection takes nothing from keeps every digit.
    let kept = reflected_ray(&[1.0, 0.0], 2.0, &[1.0, 1e-30]);
    assert_eq!(kept, vec![-1.0, 1e-30]);
}
