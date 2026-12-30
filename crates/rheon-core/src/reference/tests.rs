//! The change of coordinates against `crate::oracle`'s matrix products and
//! LU, and the two sides of the test that moves a reference.

use super::*;
use crate::oracle;

fn draw(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*s >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// `n` rows' `Σ w w'` packed lower, `n` numbers to a row.
fn packed(s: &mut u64, n: usize) -> Vec<f64> {
    let mut g = vec![0.0; n * (n + 1) / 2];
    for _ in 0..3 * n {
        let w: Vec<f64> = (0..n).map(|_| draw(s)).collect();
        for i in 0..n {
            for j in 0..=i {
                g[at(i, j)] += w[i] * w[j];
            }
        }
    }
    g
}

fn square(g: &[f64], n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|ij| g[at((ij / n).max(ij % n), (ij / n).min(ij % n))])
        .collect()
}

/// `S` of a move, written from its definition: `x_c' = x_c − dx` and `−t_c' =
/// −t_c + dt + line'x_c'`, transposed, as `oracle::congruence` takes it.
fn transposed(by: &Move, intercept: bool) -> Vec<f64> {
    let k = by.x.len();
    let off = usize::from(intercept);
    let n = k + 1 + off;
    let mut s = vec![0.0; n * n];
    for i in 0..n {
        s[i * n + i] = 1.0;
    }
    let mut set = |row: usize, col: usize, v: f64| s[col * n + row] = v;
    if intercept {
        for (i, d) in by.x.iter().enumerate() {
            set(1 + i, 0, -d);
        }
        let through: f64 = by.line.iter().zip(&by.x).map(|(b, d)| b * d).sum();
        set(n - 1, 0, by.t - through);
    }
    for (i, b) in by.line.iter().enumerate() {
        set(n - 1, off + i, *b);
    }
    s
}

fn close(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-13 * (1.0 + w.abs()) * 40.0,
            "{what} {i}: {g} {w}"
        );
    }
}

/// Sums and coefficients are carried by `S G S'`, `S h` and `S⁻ᵀψ`, with every
/// level moving, some, or none, and with a line or without.
#[test]
fn a_move_is_the_congruence_of_the_sums() {
    let mut s = 1170;
    for intercept in [true, false] {
        for k in 1..5 {
            for form in 0..6 {
                let n = k + 1 + usize::from(intercept);
                let g = packed(&mut s, n);
                let h: Vec<f64> = (0..n).map(|_| draw(&mut s)).collect();
                let psi: Vec<f64> = (0..n).map(|_| draw(&mut s)).collect();
                let some = |s: &mut u64, on: bool| {
                    let v = 3.0 * draw(s);
                    if on { v } else { 0.0 }
                };
                let by = Move {
                    x: (0..k)
                        .map(|i| some(&mut s, intercept && (form < 2 || (form < 4 && i % 2 == 0))))
                        .collect(),
                    t: some(&mut s, intercept && form != 1),
                    line: (0..k).map(|_| some(&mut s, form % 2 == 0)).collect(),
                };
                let st = transposed(&by, intercept);
                let what = format!("{intercept} {k} {form}");
                let (mut g2, mut h2, mut psi2) = (g.clone(), h.clone(), psi.clone());
                by.sums(intercept, &mut g2, &mut h2);
                by.coefficients(intercept, &mut psi2);
                close(
                    &square(&g2, n),
                    &oracle::congruence(&st, &square(&g, n)),
                    &what,
                );
                let sh: Vec<f64> = (0..n)
                    .map(|i| (0..n).map(|j| st[j * n + i] * h[j]).sum())
                    .collect();
                close(&h2, &sh, &what);
                close(&psi2, &oracle::solve(&st, &psi), &what);
            }
        }
    }
}

/// Levels moved beside any number that stands for the `1`, one after another,
/// carry the sums by `S G S'` and `S h` and the coefficients by `S⁻ᵀψ`: each
/// class's block of an information has a level of its own. A matrix alone is
/// carried as one beside its score.
#[test]
fn a_level_among_the_numbers_is_the_congruence_of_the_sums() {
    let mut s = 1173;
    for n in 1..8 {
        for level in 0..n {
            for own in [true, false] {
                let g = packed(&mut s, n);
                let h: Vec<f64> = (0..n).map(|_| draw(&mut s)).collect();
                let psi: Vec<f64> = (0..n).map(|_| draw(&mut s)).collect();
                // The numbers of a block about the level, or every number.
                let c: Vec<f64> = (0..n)
                    .map(|i| {
                        let v = 3.0 * draw(&mut s);
                        let on = i != level && (own || i > level);
                        if on { v } else { 0.0 }
                    })
                    .collect();
                let mut st = vec![0.0; n * n];
                for i in 0..n {
                    st[i * n + i] = 1.0;
                    st[level * n + i] += c[i];
                }
                let what = format!("{n} {level} {own}");
                let (mut g2, mut h2, mut psi2) = (g.clone(), h.clone(), psi.clone());
                shift_levels(level, &c, &mut g2, &mut h2);
                shift_level(level, &c, &mut psi2);
                close(
                    &square(&g2, n),
                    &oracle::congruence(&st, &square(&g, n)),
                    &what,
                );
                let sh: Vec<f64> = (0..n)
                    .map(|i| (0..n).map(|j| st[j * n + i] * h[j]).sum())
                    .collect();
                close(&h2, &sh, &what);
                close(&psi2, &oracle::solve(&st, &psi), &what);
                let mut alone = g.clone();
                shift_levels(level, &c, &mut alone, &mut []);
                assert_eq!(alone, g2, "{what}");
            }
        }
    }
}

/// A row read about the moved references is the row read about the old ones,
/// carried by the numbers `go` leaves in the move: exactly, on values whose
/// products are doubles.
#[test]
fn the_references_move_by_what_the_sums_are_carried_by() {
    let grid = |v: f64| (v * 1024.0).round() / 1024.0;
    let mut s = 7;
    let mut r = Reference::default();
    assert!(r.is_empty() && r.numbers() == 0);
    for step in 0..6 {
        let before = r.clone();
        let level = 1000.0 * f64::from(step);
        let mut by = Move {
            x: vec![grid(level * draw(&mut s)), 0.0],
            t: grid(level * draw(&mut s)),
            line: vec![grid(draw(&mut s)), grid(draw(&mut s))],
        };
        assert!(r.go(&mut by));
        for _ in 0..20 {
            let x = [grid(50.0 * draw(&mut s)), grid(50.0 * draw(&mut s))];
            let t = grid(50.0 * draw(&mut s));
            let (mut old, mut new) = (Vec::new(), Vec::new());
            before.row_into(&x, &mut old);
            r.row_into(&x, &mut new);
            let (t0, t1) = (
                before.target(t, before.rise(&old)),
                r.target(t, r.rise(&new)),
            );
            assert_eq!(new, [old[0] - by.x[0], old[1] - by.x[1]]);
            assert_eq!(t1, t0 - by.t - (by.line[0] * new[0] + by.line[1] * new[1]));
        }
    }
    assert!(!r.is_empty() && r.sound(2, true) && !r.sound(2, false) && !r.sound(3, true));
    assert_eq!(r.numbers(), 5);
}

/// The change carried is the one the rounded reference made, not the one asked
/// for; and a reference no double moves says so.
#[test]
fn a_rounded_reference_carries_its_own_change() {
    let (to, d) = moved(1e9, 0.1);
    assert_eq!(to, 1e9 + 0.1);
    assert_ne!(d, 0.1);
    assert_eq!(to - 1e9, d);
    let mut r = Reference {
        x: vec![1e9],
        t: 1e9,
        line: Vec::new(),
    };
    let was = r.clone();
    let mut by = Move {
        x: vec![1e-9],
        t: -1e-9,
        line: vec![0.0],
    };
    assert!(!r.go(&mut by));
    assert_eq!((r, by.x[0], by.t), (was, 0.0, 0.0));
}

/// Moved past 16 spreads, either side of 0, at any size of the values and the
/// weights; not under, not on a column at its reference, not with no weight.
#[test]
fn a_reference_moves_past_sixteen_spreads() {
    for scale in [1e-60, 1.0, 1e60] {
        for weight in [1e-100, 1.0, 1e80] {
            for sign in [-1.0, 1.0] {
                for (spreads, moves) in [
                    (0.0, false),
                    (12.0, false),
                    (15.99, false),
                    (16.01, true),
                    (24.0, true),
                    (1e7, true),
                ] {
                    let m = sign * spreads * scale;
                    let own = weight * (m * m + scale * scale);
                    assert_eq!(
                        far(weight * m, own, 1.0 / weight),
                        moves,
                        "{scale} {weight} {m}"
                    );
                }
            }
        }
    }
    // No spread left: a level off its reference moves, one on it does not.
    assert!(far(3.0, 3.0, 1.0 / 3.0));
    assert!(!far(0.0, 0.0, 1.0));
    assert!(!far(0.0, 0.0, f64::INFINITY));
}

/// The same test on the moments a model keeps, on both sides of 16 spreads
/// and at every scale; the move asked for is the mean of each far column, and
/// 0 for the rest.
#[test]
fn the_moments_say_which_columns_are_far() {
    for scale in [1e-60, 1.0, 1e60] {
        let spread = scale * scale;
        for sign in [-1.0, 1.0] {
            for (spreads, far) in [(0.0, false), (15.99, false), (16.01, true), (1e7, true)] {
                let m = sign * spreads * scale;
                assert_eq!(any_far(&[m], &[spread]), far, "{m}");
                assert_eq!(any_far(&[m, 0.0], &[spread, 0.0]), far, "{m}");
                assert_eq!(any_far(&[0.0, m], &[0.0, spread]), far, "{m}");
                let by = Move::of_levels(&[scale, m], &[spread, spread]);
                assert_eq!(by.x, [0.0, if far { m } else { 0.0 }]);
                assert!(by.t == 0.0 && by.line.is_empty());
            }
        }
    }
    // Exactly 16 spreads stays; a level with no spread moves, 0 does not.
    assert!(!any_far(&[16.0], &[1.0]) && any_far(&[3.0], &[0.0]));
    assert!(!any_far(&[0.0], &[0.0]) && !any_far(&[], &[]));
}

/// The rows about the references: each row's features alone, the rest of the
/// row as it was, and the rows themselves where no reference is held.
#[test]
fn rows_are_read_about_the_references() {
    let mut r = Reference::default();
    let mut out = Vec::new();
    assert_eq!(r.near(&[5.0, 7.0], &mut out), [5.0, 7.0]);
    assert!(out.is_empty(), "no copy");
    r.x = vec![4.0, 0.0];
    assert_eq!(r.near(&[5.0, 7.0], &mut out), [1.0, 7.0]);
    assert_eq!(
        r.rows(&[5.0, 7.0, 9.0, 6.0, 8.0, 10.0], 3),
        [1.0, 7.0, 9.0, 2.0, 8.0, 10.0]
    );
    assert!(r.levels_only(2, true) && !r.levels_only(2, false) && !r.levels_only(3, true));
    r.t = 1.0;
    assert!(r.sound(2, true) && !r.levels_only(2, true));
    (r.t, r.line) = (0.0, vec![1.0, 0.0]);
    assert!(r.sound(2, true) && !r.levels_only(2, true));
}

/// What a fit's shape does not allow, or no stream writes, is refused.
#[test]
fn a_reference_of_another_shape_is_unsound() {
    let r = |x: &[f64], t: f64, line: &[f64]| Reference {
        x: x.to_vec(),
        t,
        line: line.to_vec(),
    };
    assert!(r(&[], 0.0, &[]).sound(2, false));
    assert!(r(&[1.0, 2.0], 3.0, &[0.5, 0.5]).sound(2, true));
    assert!(r(&[], 0.0, &[0.5, 0.5]).sound(2, false));
    assert!(!r(&[1.0, 2.0], 0.0, &[]).sound(2, false));
    assert!(!r(&[], 3.0, &[]).sound(2, false));
    assert!(!r(&[1.0], 3.0, &[]).sound(2, true));
    assert!(!r(&[], 3.0, &[1.0]).sound(2, true));
    for bad in [f64::NAN, f64::INFINITY] {
        assert!(!r(&[1.0, bad], 0.0, &[]).sound(2, true));
        assert!(!r(&[], bad, &[]).sound(2, true));
        assert!(!r(&[], 0.0, &[bad, 0.0]).sound(2, true));
    }
}

/// References moved back to 0 are none: nothing is held, and nothing written.
#[test]
fn references_back_at_zero_are_none() {
    let mut r = Reference::default();
    let by = |s: f64| Move {
        x: vec![s * 3.0, 0.0],
        t: s * 5.0,
        line: vec![0.0, s * 0.5],
    };
    // The line's rise at the move is 0 here: the features it slopes on stay.
    assert!(r.go(&mut by(1.0)) && r.numbers() == 5);
    assert!(r.go(&mut by(-1.0)));
    assert!(r.is_empty() && r.numbers() == 0);
    assert_eq!(r, Reference::default());
}

/// With number `i` held at a value, the quadratic of the others is what is
/// left once it is taken out, but for a constant.
#[test]
fn a_number_taken_out_leaves_the_others_quadratic() {
    let g = [4.0, 1.0, 5.0, -2.0, 0.5, 6.0];
    let h = [1.0, -3.0, 2.0];
    let q = |g: &[f64], h: &[f64], p: &[f64; 3]| {
        let gp: f64 = (0..3)
            .flat_map(|i| (0..3).map(move |j| (i, j)))
            .map(|(i, j)| g[at(i.max(j), i.min(j))] * p[i] * p[j])
            .sum();
        h.iter().zip(p).map(|(h, p)| h * p).sum::<f64>() - 0.5 * gp
    };
    for i in 0..3 {
        let (mut a, mut b) = ([0.5, -1.0, 2.0], [3.0, 0.25, -4.0]);
        (a[i], b[i]) = (1.5, 1.5);
        let (mut left, mut lh) = (g, h);
        take_out(i, 1.5, &mut left, &mut lh, 3);
        let (old, new) = (
            q(&g, &h, &a) - q(&g, &h, &b),
            q(&left, &lh, &a) - q(&left, &lh, &b),
        );
        assert!((old - new).abs() < 1e-12, "{i}: {old} {new}");
        assert!((0..3).all(|j| left[at(i.max(j), i.min(j))] == 0.0) && lh[i] == 0.0);
        let mut bare = g;
        take_out(i, 1.5, &mut bare, &mut [], 3);
        assert_eq!(bare, left);
    }
}

/// The two sides of a sum's rounding, and a sum of nothing, which lost
/// nothing.
#[test]
fn a_diagonal_within_its_sum_s_rounding_is_lost() {
    let (d, n) = (3.0, 1000.0);
    assert!(lost(d, d * 1.99 * n * f64::EPSILON, n));
    assert!(!lost(d, d * 2.01 * n * f64::EPSILON, n));
    assert!(lost(d, 0.0, n) && lost(d, -1.0, n));
    assert!(!lost(0.0, 0.0, n));
}

/// The bound holds the roundings of sums about 0: what is left of a feature
/// 1e7 spreads out once its level is taken out, less the same of its exact
/// sums about its level.
#[test]
fn a_far_sum_rounds_by_less_than_the_bound() {
    let far = 1e7;
    for lam in [1.0, 0.999, 0.9] {
        let (mut s, mut w, mut w2) = (7, 0.0, 0.0);
        let (mut g, mut c) = ([0.0; 3], [0.0; 3]);
        for _ in 0..20_000 {
            let z = (draw(&mut s) * 48.0).round() / 16.0;
            let x = z + far;
            for (sums, row) in [(&mut g, [1.0, x, x * x]), (&mut c, [1.0, z, z * z])] {
                for (sum, r) in sums.iter_mut().zip(row) {
                    *sum = lam * *sum + 0.2 * r;
                }
            }
            (w, w2) = (lam * w + 1.0, lam * lam * w2 + 1.0);
        }
        let own = |g: &[f64; 3], d: f64| g[2] - 2.0 * d * g[1] + d * d * g[0];
        let off = (own(&g, far) - own(&c, 0.0)).abs();
        let n: f64 = w * w / w2;
        assert!(off > 0.0 && lost(g[2], off, n), "{lam}: {off:e} at {n}");
    }
}

/// The features that moved, by spreads gone, one of no spread before all.
#[test]
fn the_farthest_feature_comes_first() {
    let far = farthest_first(&[30.0, 0.0, -80.0, 5.0], &[1.0, 1.0, 4.0, 0.0]);
    assert_eq!(far, [3, 2, 0]);
}
