//! What `Influence` reads past the point an inflation's square overflows, and
//! the inputs its weighted fold and DFBETAS refuse.

use super::*;

/// A spread of mean square 4.
fn spread() -> Influence {
    let mut i = Influence::new();
    i.update(2.0, 1.0, 1.0, 1.0);
    i.update(-2.0, 1.0, 1.0, 1.0);
    i
}

/// Past `1.34e154` the square of the inflation overflows, and `sqrt(1 -
/// 1/infl²)` is 1 to the bit: the influence is the residual over the spread.
#[test]
fn past_the_squares_overflow_the_influence_is_the_residual_over_the_spread() {
    let i = spread();
    for k in 0..2000 {
        let infl = 1.4e154 * (1.0 + f64::from(k) * 1e-3);
        assert_eq!(i.of(3.0, infl), Some(1.5), "{infl:e}");
    }
}

/// A residual not finite, or a leverage not finite or below 0, only ages the
/// spread.
#[test]
fn a_weighted_fold_only_ages_on_a_row_it_cannot_read() {
    for (e, h) in [
        (f64::NAN, 0.5),
        (f64::INFINITY, 0.5),
        (1.0, f64::INFINITY),
        (1.0, f64::NAN),
        (1.0, -0.5),
    ] {
        let mut i = spread();
        i.update_weighted(e, h, 0.5, 1.0);
        assert_eq!((i.w, i.q), (1.0, 4.0), "{e} {h}");
    }
    let mut i = spread();
    i.update_weighted(3.0, 0.5, 0.5, 2.0);
    // `h = w h_unit = 1`, so `v² = w e² / 2 = 9`.
    assert_eq!((i.w, i.q), (3.0, 13.0));
}

/// DFBETAS writes nothing where either vector is not one a coefficient.
#[test]
fn dfbetas_refuses_vectors_of_another_length() {
    let i = spread();
    let mut out = [0.0; 2];
    let (g, d) = ([0.1, 0.2, 0.3], [1.0, 1.0, 1.0]);
    assert!(i.dfbetas_into(1.0, 0.5, 1.0, &g[..2], &d[..2], &mut out));
    for (g, d) in [(&g[..3], &d[..2]), (&g[..2], &d[..3])] {
        assert!(!i.dfbetas_into(1.0, 0.5, 1.0, g, d, &mut out));
        assert!(out.iter().all(|v| v.is_nan()));
    }
}

/// DFBETAS writes nothing where the spread's mean square is past the floats.
#[test]
fn dfbetas_refuses_a_spread_past_the_floats() {
    let i = Influence {
        w: 1e-300,
        q: 1e300,
    };
    let mut out = [0.0; 2];
    assert!(!i.dfbetas_into(1.0, 0.5, 1.0, &[0.1, 0.2], &[1.0, 1.0], &mut out));
    assert!(out.iter().all(|v| v.is_nan()));
}
