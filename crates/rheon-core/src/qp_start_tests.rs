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
