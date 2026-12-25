//! Where a bounded solve starts: from an earlier fit only on a system that
//! forgets it, by its smallest curvature.

use super::*;
use crate::Constraint;

/// Two features of spreads `s`, correlated `1 - gap`: the smallest curvature
/// of the scaled matrix is `gap`.
fn pair(gap: f64, s: [f64; 2]) -> [f64; 4] {
    let r = (1.0 - gap) * s[0] * s[1];
    [s[0] * s[0], r, r, s[1] * s[1]]
}

/// The condition turns at a smallest curvature of `sqrt(4e-11)`, whatever
/// the features' units, and at one of 0 or of no number it is not met.
#[test]
fn a_start_is_forgotten_above_the_root_of_the_tolerance() {
    let turn = 4e-11f64.sqrt();
    let work = &mut QpWork::default();
    for s in [[1.0, 1.0], [1e-7, 3.0], [2e5, 4e-3], [1e60, 1e-60]] {
        assert!(forgets_its_start(&pair(1.001 * turn, s), 2, work, |_| 0.0));
        assert!(!forgets_its_start(&pair(0.999 * turn, s), 2, work, |_| 0.0));
        assert!(!forgets_its_start(&pair(0.0, s), 2, work, |_| 0.0));
    }
    // A shift of the diagonal is curvature: equal columns with a ridge `r` of
    // their variance have `r / (1 + r)`.
    for (ridge, forgets) in [(1.001 * turn, true), (0.999 * turn, false)] {
        assert_eq!(
            forgets_its_start(&pair(0.0, [1.0; 2]), 2, work, |_| ridge),
            forgets
        );
    }
    for d in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            !forgets_its_start(&[1.0, 0.0, 0.0, d], 2, work, |_| 0.0),
            "{d}"
        );
        assert!(
            !forgets_its_start(&[d, 0.0, 0.0, 1.0], 2, work, |_| 0.0),
            "{d}"
        );
    }
}

/// Three features, each equal to the sum of the others but for `gap`: the
/// lack of curvature is in no pair of them.
#[test]
fn a_start_is_kept_out_where_three_features_are_collinear_together() {
    let at = |gap: f64| {
        let r = -0.5 + gap;
        [1.0, r, r, r, 1.0, r, r, r, 1.0]
    };
    let work = &mut QpWork::default();
    // The curvature along (1, 1, 1) is `2 gap`.
    assert!(forgets_its_start(&at(3.3e-6), 3, work, |_| 0.0));
    assert!(!forgets_its_start(&at(3.0e-6), 3, work, |_| 0.0));
}

fn solve(gap: f64, ridge: f64, c0: Option<[f64; 2]>, warm: Option<[f64; 2]>) -> ([f64; 2], usize) {
    let a = pair(gap, [1.0; 2]);
    let con = Constraint {
        lo: vec![-5.0; 2],
        hi: vec![5.0; 2],
        sum: None,
    };
    let mut out = [0.0; 2];
    let got = solve_ridge_qp(
        &a,
        &[0.3, 0.3 - 0.2 * gap],
        2,
        ridge,
        false,
        None,
        c0.as_ref().map(<[f64; 2]>::as_slice),
        &con,
        warm.as_ref().map(<[f64; 2]>::as_slice),
        &mut QpWork::default(),
        &mut out,
    );
    assert_eq!(got.status, QpStatus::Converged);
    (out, got.iters)
}

/// On a system with curvature the earlier fit is the start: from the answer
/// itself, which holds both features at their most, the solve has less to do
/// than from zero, and ends at the same bits. On one without, the answer and
/// the work are the same because the earlier fit is not read.
#[test]
fn the_earlier_fit_is_the_start_only_where_it_is_forgotten() {
    let far = [4.0, -4.0];
    let own = solve(0.5, 0.0, None, None).0;
    assert_eq!(solve(0.5, 0.0, None, Some(far)).0, own);
    let work = |warm: Option<&[f64]>| {
        let con = Constraint {
            lo: vec![-0.1; 2],
            hi: vec![0.1; 2],
            sum: None,
        };
        let mut out = [0.0; 2];
        let a = pair(0.5, [1.0; 2]);
        let w = &mut QpWork::default();
        let got = solve_ridge_qp(
            &a,
            &[0.3, 0.3],
            2,
            0.0,
            false,
            None,
            None,
            &con,
            warm,
            w,
            &mut out,
        );
        assert_eq!(out, [0.1; 2]);
        got.iters
    };
    let (kept, cold) = (work(Some(&[0.1; 2])), work(None));
    assert!(
        kept < cold,
        "{kept} steps from the answer, {cold} from zero"
    );
    for (gap, ridge) in [(0.0, 0.0), (1e-9, 0.0), (0.0, 1e-12), (1e-7, 1e-12)] {
        let cold = solve(gap, ridge, None, None);
        for warm in [far, [-4.0, 4.0], [0.3, 0.0]] {
            assert_eq!(solve(gap, ridge, None, Some(warm)), cold, "{gap} {ridge}");
        }
    }
}

/// Between equal columns the rows say nothing of, a ridge toward `c0` is all
/// there is: its split is the answer's, however small the ridge.
#[test]
fn the_split_no_row_decides_is_the_priors() {
    for ridge in [1e-9, 1e-11, 1e-12] {
        // What rounding of the terms, over that curvature, may leave.
        let tol = 1e-6 + 8.0 * f64::EPSILON / ridge;
        let (b, _) = solve(0.0, ridge, Some([0.7, -0.1]), Some([-3.0, 3.3]));
        assert!((b[0] + b[1] - 0.3).abs() < 1e-8, "{ridge}: {b:?}");
        assert!((b[0] - b[1] - 0.8).abs() < tol, "{ridge}: {b:?}");
        let (b, _) = solve(0.0, ridge, None, Some([-3.0, 3.3]));
        assert!((b[0] - b[1]).abs() < tol, "{ridge}: {b:?}");
    }
}

/// The shares of the diagonal that are its shift settle the condition only
/// as the elimination does: over sums of outer products of every rank, and
/// shifts on both sides of the threshold, where they say yes it says yes, and
/// they say nothing where the matrix is a window's, one sum less another.
#[test]
fn the_shifts_never_decide_otherwise_than_the_elimination() {
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut unit = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let (mut settled, mut left, mut short) = (0, 0, 0);
    let work = &mut QpWork::default();
    for case in 0..4000 {
        let k = 1 + case % 6;
        let rows = 1 + (case / 6) % 8;
        let units: Vec<f64> = (0..k).map(|_| 10f64.powf(8.0 * unit() - 4.0)).collect();
        let x: Vec<f64> = (0..rows * k)
            .map(|i| units[i % k] * (unit() - 0.5))
            .collect();
        let mut a = vec![0.0; k * k];
        for r in x.chunks(k) {
            for i in 0..k {
                for j in 0..k {
                    a[i * k + j] += r[i] * r[j];
                }
            }
        }
        // Shares of the diagonal from a hundredth of the threshold to a
        // hundred times it, one a coordinate or one for all.
        let own = case % 2 == 0;
        let share = |e: f64| START_CURVATURE * 10f64.powf(4.0 * e - 2.0);
        let all = share(unit());
        let shift: Vec<f64> = (0..k)
            .map(|i| a[i * k + i] * if own { share(unit()) } else { all })
            .collect();
        let exact = forgets_its_start(&a, k, work, |i| shift[i]);
        let least = (0..k)
            .map(|i| shift[i] / (a[i * k + i] + shift[i]))
            .fold(f64::INFINITY, f64::min);
        let by_shift = shifts_forget((0..k).map(|i| (shift[i], a[i * k + i] + shift[i])));
        assert_eq!(by_shift, least > 2.0 * START_CURVATURE, "{case}");
        if by_shift {
            settled += 1;
            assert!(exact, "case {case}: settled at a share of {least:e}");
        } else if exact {
            left += 1;
        } else {
            short += 1;
        }
        for of_rows in [false, true] {
            let mut gram = Gram::new(of_rows);
            assert_eq!(gram.forgets_its_start(&a, k, work, |i| shift[i]), exact);
            let mut whole = a.clone();
            for i in 0..k {
                whole[i * k + i] += shift[i];
            }
            let mut gram = Gram::new(of_rows);
            assert_eq!(
                gram.shifted_forgets_its_start(&whole, k, work, |i| shift[i]),
                exact
            );
        }
    }
    assert!(
        settled > 500 && left > 500 && short > 500,
        "{settled} {left} {short}"
    );
    // A window's: indefinite, with shifts that would settle it.
    let a = [1.0, 1.5, 1.5, 1.0];
    assert!(!Gram::new(false).forgets_its_start(&a, 2, work, |_| 0.1));
    // Asked once for a matrix, and kept.
    let mut gram = Gram::new(false);
    assert!(gram.forgets_its_start(&[1.0], 1, work, |_| 0.0));
    assert!(gram.forgets_its_start(&[0.0], 1, work, |_| 0.0));
}

/// A shift settles nothing where it is 0, below a diagonal entry of any sign,
/// nor where it is no more than its share.
#[test]
fn no_shift_settles_nothing() {
    for whole in [-1.0, 0.0, 1.0] {
        assert!(!shifts_forget([(0.0, whole)]), "{whole}");
        assert!(!shifts_forget([(1.0, 1.0), (0.0, whole)]), "{whole}");
    }
    assert!(shifts_forget([(1.0, 1.0), (1e-3, 1.0)]));
    let share = 2.0 * START_CURVATURE;
    assert!(!shifts_forget([(share, 1.0)]));
    assert!(shifts_forget([(share.next_up(), 1.0)]));
}
