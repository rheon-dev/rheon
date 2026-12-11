//! The identification rule (PLAN 538 Q6): a row whose prediction is not an
//! estimable function of the rows the fit holds is withheld as
//! `not_identified`, judged by its own leverage, and teaches `sigma`
//! nothing. The open direction comes from `crate::oracle`'s eigensolver of
//! the rows' centred Gram, written out from the definition, which shares no
//! arithmetic with the model's Cholesky.

use super::*;
use crate::Reason;
use crate::oracle;

fn cfg(ridge: f64, window: Option<f64>) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: 3,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        ridge: vec![ridge],
        feature_sets: vec![],
        standardize: false,
        ridge_scale: false,
        coef_prior: None,
        session_shrink: None,
        long_half_life: None,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        gram_block_rows: 0,
        target_gaps: TargetGaps::OwnRows,
        window,
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        constraint: None,
        prior_weight: None,
        prior_include_intercept: true,
    }
}

/// Rows on the plane `x2 = x0 + 2·x1`, exact in binary.
fn plane(n: usize) -> Vec<[f64; 3]> {
    (0..n)
        .map(|i| {
            let x0 = ((i * 7) % 11) as f64 - 5.0;
            let x1 = ((i * 5) % 9) as f64 * 0.5 - 2.0;
            [x0, x1, x0 + 2.0 * x1]
        })
        .collect()
}

fn y_of(x: &[f64; 3], i: usize) -> f64 {
    1.0 + 0.5 * x[0] - x[1] + 0.25 * x[2] + 0.01 * ((i * 3) % 7) as f64
}

/// The unit direction the rows leave open: the eigenvector of their
/// centred Gram's smallest eigenvalue, which is 0 to the rounding.
fn open_direction(rows: &[[f64; 3]]) -> Vec<f64> {
    let n = rows.len() as f64;
    let mean: Vec<f64> = (0..3)
        .map(|a| oracle::sum(rows.iter().map(|r| r[a])) / n)
        .collect();
    let mut c = vec![0.0; 9];
    for a in 0..3 {
        for b in 0..3 {
            c[a * 3 + b] = oracle::sum(rows.iter().map(|r| (r[a] - mean[a]) * (r[b] - mean[b])));
        }
    }
    let (values, vectors) = oracle::sym_eigen(&c);
    assert!(values[0].abs() < 1e-9 * values[2], "{values:?}");
    assert!(values[1] > 1e-3 * values[2], "{values:?}");
    vectors[0].clone()
}

fn model(ridge: f64, window: Option<f64>) -> EwRidge {
    let mut m = EwRidge::new(cfg(ridge, window)).unwrap();
    m.set_identify_limit(Some(std::f64::consts::SQRT_2));
    m
}

/// A row in the rows' span is served; the same row moved along the open
/// direction is withheld as `not_identified`, at a real ridge, the default
/// numerical one and none, with and without a window.
#[test]
fn a_row_off_the_span_is_not_identified_and_one_on_it_is_served() {
    let rows = plane(12);
    let v = open_direction(&rows);
    for ridge in [1.0, 1e-6, 0.0] {
        for window in [None, Some(40.0)] {
            let mut m = model(ridge, window);
            for (i, x) in rows.iter().enumerate() {
                m.step(x, &[Some(y_of(x, i))], 1.0, 1.0);
            }
            let on = [0.5, -1.0, 0.5 - 2.0];
            let read = m.predict(&on, 1.0);
            assert!(
                read.pred[0].is_finite(),
                "ridge {ridge} {window:?}: {read:?}"
            );
            assert_eq!(read.withheld, Reason::None);
            let off: Vec<f64> = on.iter().zip(&v).map(|(a, b)| a + 3.0 * b).collect();
            let read = m.predict(&off, 1.0);
            if ridge == 1.0 {
                // A ridge of 1, a prior the user chose, identifies the
                // direction by itself: `x_perp² / (ρ n)` is 9 / 12 here.
                assert!(read.pred[0].is_finite(), "ridge 1: {read:?}");
                continue;
            }
            assert!(read.pred[0].is_nan(), "ridge {ridge} {window:?}: {read:?}");
            assert_eq!(read.withheld, Reason::NotIdentified, "ridge {ridge}");
        }
    }
}

/// `sigma` folds no residual from a row it does not identify: the row
/// steps the spread's weight as a row with no prediction does, and its
/// value stays to the bit, where a row on the span moves it.
#[test]
fn sigma_learns_nothing_from_a_row_not_identified() {
    let rows = plane(12);
    let v = open_direction(&rows);
    let mut m = model(1e-6, None);
    for (i, x) in rows.iter().enumerate() {
        m.step(x, &[Some(y_of(x, i))], 1.0, 1.0);
    }
    let before = m.sigma2()[0];
    let off: [f64; 3] = std::array::from_fn(|a| rows[0][a] + 2.0 * v[a]);
    let step = m.step(&off, &[Some(5.0)], 1.0, 1.0);
    assert!(step.pred[0].is_nan());
    assert_eq!(step.withheld, Reason::NotIdentified);
    assert_eq!(m.sigma2()[0].to_bits(), before.to_bits());
    // Now the plane is left: the next row off it is identified, and learned.
    let next: [f64; 3] = std::array::from_fn(|a| rows[1][a] + v[a]);
    let step = m.step(&next, &[Some(1.0)], 1.0, 1.0);
    assert!(step.pred[0].is_finite(), "{step:?}");
    assert_ne!(m.sigma2()[0].to_bits(), before.to_bits());
}

/// Fewer rows than coefficients identify no row off their span, whatever
/// their weight: two rows of weight 2 reach a weight of 4 against three
/// coefficients, and the third row, off the line through them, is withheld.
#[test]
fn two_rows_of_weight_two_identify_no_third_row_off_their_line() {
    let mut m = model(1e-6, None);
    let rows = [[1.0, 0.5, 2.0], [2.0, -1.0, 0.0]];
    for (i, x) in rows.iter().enumerate() {
        m.step(x, &[Some(y_of(x, i))], 1.0, 2.0);
    }
    let read = m.predict(&[3.0, 2.0, 1.0], 1.0);
    assert!(read.pred[0].is_nan(), "{read:?}");
    assert_eq!(read.withheld, Reason::NotIdentified);
    // A row on the line through the two is estimable from them.
    let mid = [1.5, -0.25, 1.0];
    let read = m.predict(&mid, 1.0);
    assert!(read.pred[0].is_finite(), "{read:?}");
}

/// The screen that spares a row the exact read decides as the exact read
/// does: over rows near and far from the fit's centre, at each limit, a row
/// is withheld under the screen exactly where it is with the exact form
/// alone.
#[test]
fn the_screen_decides_as_the_exact_read() {
    let mut s = 3u64;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    let rows: Vec<[f64; 3]> = (0..40).map(|_| [next(), next(), next()]).collect();
    let mut m = model(1e-6, None);
    for (i, x) in rows.iter().enumerate() {
        m.step(x, &[Some(y_of(x, i))], 1.0, 1.0);
    }
    let mut screened = 0;
    for limit in [1.01, std::f64::consts::SQRT_2, 3.0] {
        for scale in [0.1, 1.0, 4.0, 30.0] {
            let x = [next() * scale, next() * scale, next() * scale];
            let (mut fast, mut exact) = (Vec::new(), Vec::new());
            m.row_identification_into(&x, &mut fast, limit);
            m.row_identification_into(&x, &mut exact, f64::NEG_INFINITY);
            assert_eq!(fast[0] >= limit, exact[0] >= limit, "{x:?} at {limit}");
            if fast[0] != exact[0] {
                screened += 1;
                assert!(fast[0] < limit);
            }
        }
    }
    assert!(screened > 0, "the screen never spared a read");
}
