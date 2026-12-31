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

/// Two levels and two features a level, `g` full and positive definite: the
/// columns of number `p` are 0 for a level and `i + 1` for feature `i`.
fn two_levels() -> (Vec<(usize, usize)>, Vec<f64>) {
    let of = (0..6).map(|p| (p - p % 3, p % 3)).collect();
    let mut g = Vec::new();
    for i in 0..6 {
        for j in 0..=i {
            g.push(if i == j {
                9.0
            } else {
                0.1 * (i + 2 * j) as f64
            });
        }
    }
    (of, g)
}

/// A column within the rounding of its sums takes its level's information
/// times its spread, between two levels too. Its products with a column near
/// its reference stay, those with one as far are 0, and nothing else moves.
#[test]
fn a_lost_column_is_stated_from_its_spread() {
    let (of, g) = two_levels();
    let spread = [0.5, 2.0];
    // Feature 0 is lost by itself; feature 1 is, or is not, beside it.
    for (second, kept) in [(1.0, true), (1e7, false)] {
        let columns = Columns {
            of: of.clone(),
            reach: &[1.0, 1e9, second],
            spread: &spread,
            share: 1e-15,
        };
        assert!(columns.lost(1, 1) && !columns.lost(0, 1) && !columns.lost(2, 2));
        assert_eq!(columns.lost(1, 2), !kept);
        for own in [Own::Spread, Own::Alone, Own::None] {
            let mut new = g.clone();
            columns.restate(1, own, &mut new, &mut [], &[]);
            for a in 0..6 {
                for b in 0..=a {
                    let (la, ca) = of[a];
                    let (lb, cb) = of[b];
                    let as_was = g[at(a, b)];
                    let want = match (ca == 1, cb == 1) {
                        (false, false) => as_was,
                        _ if own == Own::None => 0.0,
                        (true, true) => 0.5 * g[at(la.max(lb), la.min(lb))],
                        _ if own == Own::Spread && (kept || ca + cb == 1) => as_was,
                        _ => 0.0,
                    };
                    assert_eq!(new[at(a, b)], want, "{own:?} {kept} {a} {b}");
                }
            }
        }
    }
}

/// A quadratic `h'ψ − ½ ψ'Gψ` keeps the others' slope at the fit when a
/// column is stated again, and is flat there along the column's own numbers.
#[test]
fn a_column_stated_again_leaves_the_others_slope() {
    let (of, g) = two_levels();
    let h = [1.0, -3.0, 2.0, 0.5, 4.0, -1.0];
    let psi = [0.5, -1.0, 2.0, 3.0, 0.25, -4.0];
    let slope = |g: &[f64], h: &[f64], a: usize| {
        h[a] - (0..6)
            .map(|b| g[at(a.max(b), a.min(b))] * psi[b])
            .sum::<f64>()
    };
    for own in [Own::Spread, Own::Alone, Own::None] {
        let columns = Columns {
            of: of.clone(),
            reach: &[1.0, 1.0, 1e9],
            spread: &[0.5, 2.0],
            share: 1e-15,
        };
        let (mut new, mut nh) = (g.clone(), h);
        columns.restate(2, own, &mut new, &mut nh, &psi);
        for (a, &(_, col)) in of.iter().enumerate() {
            let want = if col == 2 { 0.0 } else { slope(&g, &h, a) };
            let got = slope(&new, &nh, a);
            assert!((got - want).abs() < 1e-12, "{own:?} {a}: {got} {want}");
        }
    }
}

/// A column's reach: 1 at its reference, `sqrt(1 + m²/s)` off it, and without
/// end where it has no spread.
#[test]
fn a_reach_is_a_distance_in_spreads() {
    let r = reaches(&[0.0, 6.0, 5.0, 0.0], &[4.0, 4.0, 0.0, 0.0]);
    assert_eq!(r, [1.0, 1.0, 10f64.sqrt(), f64::INFINITY, 1.0]);
}

/// The roundings of sums about 0 are a walk of the size [`rounding`] states,
/// a third of it in the root mean square, with a decay and without: what is
/// left of a feature 1e7 spreads out once its level is taken out, less the
/// same of its sums about its level, over streams of unequal weights.
#[test]
fn a_far_sum_rounds_as_the_walk_says() {
    let far = 1e7;
    let mut s = 7;
    for lam in [1.0, 0.999, 0.9] {
        let (mut square, streams) = (0.0, 60);
        for _ in 0..streams {
            let (mut w, mut w2) = (0.0, 0.0);
            let (mut g, mut c) = ([0.0; 3], [0.0; 3]);
            for _ in 0..3000 {
                let z = (draw(&mut s) * 48.0).round() / 16.0;
                let v = 0.15 + 0.05 * draw(&mut s);
                let x = z + far;
                for (sums, row) in [(&mut g, [1.0, x, x * x]), (&mut c, [1.0, z, z * z])] {
                    for (sum, r) in sums.iter_mut().zip(row) {
                        *sum = lam * *sum + v * r;
                    }
                }
                (w, w2) = (lam * w + 1.0, lam * lam * w2 + 1.0);
            }
            let own = |g: &[f64; 3], d: f64| g[2] - 2.0 * d * g[1] + d * d * g[0];
            let off = (own(&g, far) - own(&c, 0.0)) / g[2];
            square += (off / rounding(w * w / w2)).powi(2);
        }
        let rms = (square / f64::from(streams)).sqrt();
        assert!((0.15..0.6).contains(&rms), "{lam}: {rms}");
    }
}

/// The features that moved, by spreads gone, one of no spread before all.
#[test]
fn the_farthest_feature_comes_first() {
    let far = farthest_first(&[30.0, 0.0, -80.0, 5.0], &[1.0, 1.0, 4.0, 0.0]);
    assert_eq!(far, [4, 3, 1]);
}
