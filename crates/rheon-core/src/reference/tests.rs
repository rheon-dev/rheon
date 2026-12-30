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
