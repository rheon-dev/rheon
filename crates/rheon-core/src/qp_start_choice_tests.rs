//! What a solve starts from (the module docs, "Where a solve starts"): the
//! earlier fit only where the answer forgets it, and the point the ridge and
//! the prior pull to, or zero with neither, where it would not. With no
//! earlier fit, zero on a curved system, prior or none. The start is what
//! `QpWork::init` holds after a solve, so the choice is read there and not
//! through the answer, which is the same from any start within the solver's
//! tolerance.

use super::*;
use crate::Constraint;

fn open(k: usize) -> Constraint {
    Constraint {
        lo: vec![-5.0; k],
        hi: vec![5.0; k],
        sum: None,
    }
}

/// The start of a solve of two features whose lower triangle is in `a`.
fn start_of(
    a: [f64; 4],
    ridge: f64,
    standardize: bool,
    c0: Option<[f64; 2]>,
    warm: Option<[f64; 2]>,
) -> Vec<f64> {
    let mut work = QpWork::default();
    let mut out = [0.0; 2];
    solve_ridge_qp(
        &a,
        &[0.3, 0.3],
        2,
        ridge,
        standardize,
        None,
        c0.as_ref().map(<[f64; 2]>::as_slice),
        &open(2),
        warm.as_ref().map(<[f64; 2]>::as_slice),
        &mut work,
        &mut out,
    );
    work.init.clone()
}

/// Two equal columns: no curvature apart from the ridge's.
const EQUAL: [f64; 4] = [1.0, 1.0, 1.0, 1.0];
/// Two columns at right angles: curvature in every direction.
const CURVED: [f64; 4] = [1.0, 0.0, 0.0, 1.0];
const C0: [f64; 2] = [2.0, -1.0];
const WARM: [f64; 2] = [0.5, 0.25];

/// A system with a ridge too small to curve it starts from the prior; with a
/// ridge that curves it, or a matrix that curves it, from zero; and with no
/// ridge, from zero, for the prior pulls on nothing.
#[test]
fn a_solve_with_no_earlier_fit_starts_at_the_prior_only_where_no_curvature_says_otherwise() {
    // Singular (curvature `ridge` of 1e-9 against a bound of 6.3e-6): the
    // prior's point.
    assert_eq!(start_of(EQUAL, 1e-9, false, Some(C0), None), C0);
    // Curved by the ridge: zero, as a cold solve.
    assert_eq!(start_of(EQUAL, 1e-3, false, Some(C0), None), [0.0; 2]);
    // Curved by the rows.
    assert_eq!(start_of(CURVED, 0.1, false, Some(C0), None), [0.0; 2]);
    // No ridge: the prior pulls on nothing, and the start is zero.
    assert_eq!(start_of(EQUAL, 0.0, false, Some(C0), None), [0.0; 2]);
    // With no prior, zero either way.
    assert_eq!(start_of(EQUAL, 1e-9, false, None, None), [0.0; 2]);
}

/// The earlier fit is the start where the Hessian forgets it, and nowhere
/// else; there the prior's point is the start, or zero with no prior.
#[test]
fn a_solve_starts_at_the_earlier_fit_only_on_a_curved_hessian() {
    assert_eq!(start_of(CURVED, 0.0, false, None, Some(WARM)), WARM);
    assert_eq!(start_of(CURVED, 0.1, false, Some(C0), Some(WARM)), WARM);
    assert_eq!(start_of(EQUAL, 1e-9, false, Some(C0), Some(WARM)), C0);
    assert_eq!(start_of(EQUAL, 1e-9, false, None, Some(WARM)), [0.0; 2]);
}

/// Standardised, the ridge is on the correlation diagonal, so what it curves
/// does not depend on the features' units: a ridge of `r` of each variance is
/// a curvature of `r / (1 + r)` on two equal columns, whatever their spread.
/// The columns here are `x` and `2x` (or in other units), and only the lower
/// triangle is read: the entry above the diagonal is junk.
#[test]
fn a_standardized_ridge_is_weighed_against_each_variance() {
    const JUNK: f64 = 1e9;
    // Columns of variances `s2` and `4 s2`, correlation 1, in units `s2`.
    let pair = |s2: f64| [s2, JUNK, 2.0 * s2, 4.0 * s2];
    for s2 in [1.0, 1e-4, 1e4] {
        // Ridge 7.5e-6 of the variance: a curvature above 6.3e-6, so the
        // answer forgets an earlier fit and the solve takes it (standardised,
        // each coefficient times its spread).
        let got = start_of(pair(s2), 7.5e-6, true, Some(C0), Some(WARM));
        let spread = [s2.sqrt(), 2.0 * s2.sqrt()];
        assert_eq!(got, [WARM[0] * spread[0], WARM[1] * spread[1]], "{s2}");
        // A ridge of 1e-9 of the variance curves nothing: the prior, in the
        // same units.
        let got = start_of(pair(s2), 1e-9, true, Some(C0), Some(WARM));
        assert_eq!(got, [C0[0] * spread[0], C0[1] * spread[1]], "{s2}");
    }
}

/// What the Gram knows of itself: a matrix said to be a sum of outer products,
/// each of whose diagonal entries is a penalty above twice the curvature bound
/// of the whole, is forgetful without an elimination; the elimination decides
/// every other. `[[1, 2], [2, 1]]` is no sum of outer products and is not
/// definite, so its answer shows which of the two was asked.
#[test]
fn a_gram_takes_the_shortcut_only_for_a_sum_of_outer_products_above_twice_the_bound() {
    const A: [f64; 4] = [1.0, 2.0, 2.0, 1.0];
    let at = 2.0 * START_CURVATURE;
    let work = &mut QpWork::default();
    // The shift is weighed against the diagonal with the shift in it: `t > at *
    // (1 + t)`, that is `t > at / (1 - at)`.
    for (t, fires) in [
        (at / (1.0 - at) * 1.01, true),
        (at / (1.0 - at) * 0.99, false),
    ] {
        for of_rows in [true, false] {
            let want = of_rows && fires;
            let got = Gram::new(of_rows).forgets_its_start(&A, 2, work, |_| t);
            assert_eq!(got, want, "t {t:e}, of rows {of_rows}");
            // With the shift already in the matrix, the same shift is part of
            // the whole diagonal it is weighed against: `t > at * a_ii`.
            let shifted = [1.0 + t, 2.0, 2.0, 1.0 + t];
            let got = Gram::new(of_rows).shifted_forgets_its_start(&shifted, 2, work, |_| t);
            assert_eq!(got, want, "shifted, t {t:e}, of rows {of_rows}");
        }
    }
    // Between the two thresholds the shift passes the matrix with the shift in
    // it and not the one without.
    let t = at * (1.0 + at / 2.0);
    assert!(Gram::new(true).shifted_forgets_its_start(&A, 2, work, |_| t));
    assert!(!Gram::new(true).forgets_its_start(&A, 2, work, |_| t));
    // The elimination says yes of a curved matrix with no shift at all.
    assert!(Gram::new(false).forgets_its_start(&CURVED, 2, work, |_| 0.0));
    assert!(Gram::new(false).shifted_forgets_its_start(&CURVED, 2, work, |_| 0.0));
}

/// Every shift must be positive and above twice the bound of the entry it is
/// part of.
#[test]
fn every_shift_must_be_above_twice_the_bound_of_its_entry() {
    let at = 2.0 * START_CURVATURE;
    assert!(shifts_forget([(1.0, 1.0), (at * 3.0, 2.9)]));
    assert!(!shifts_forget([(1.0, 1.0), (at * 3.0, 3.1)]));
    // The threshold itself is not above it.
    assert!(!shifts_forget([(at, 1.0)]));
    assert!(shifts_forget([(at.next_up(), 1.0)]));
    // No shift says nothing, whatever the entry (one read from a state file
    // may be below 0).
    assert!(!shifts_forget([(0.0, -1.0)]));
    assert!(!shifts_forget([(0.0, 1.0)]));
}

/// Whether the answer forgets its start is asked only where that chooses
/// something: with an earlier fit, or with a ridge and a prior together and
/// none. The elimination that answers it costs `k^3 / 3`, so a Gram that was
/// not asked holds no answer.
#[test]
fn a_solve_asks_of_the_start_only_where_the_answer_chooses_one() {
    let asked = |ridge: f64, c0: Option<[f64; 2]>, warm: Option<[f64; 2]>| {
        let mut gram = Gram::new(false);
        let mut out = [0.0; 2];
        solve_ridge_qp_of(
            &mut gram,
            &CURVED,
            &[0.3, 0.3],
            2,
            ridge,
            false,
            None,
            c0.as_ref().map(<[f64; 2]>::as_slice),
            &open(2),
            warm.as_ref().map(<[f64; 2]>::as_slice),
            &mut QpWork::default(),
            &mut out,
        );
        gram.forgets.is_some()
    };
    // Nothing to choose: no earlier fit, and a ridge or a prior but not both.
    assert!(!asked(0.1, None, None));
    assert!(!asked(0.0, Some(C0), None));
    assert!(!asked(0.0, None, None));
    // A ridge and a prior choose between the prior's point and zero.
    assert!(asked(0.1, Some(C0), None));
    // An earlier fit chooses whether it is the start.
    assert!(asked(0.0, None, Some(WARM)));
    assert!(asked(0.1, None, Some(WARM)));
}
