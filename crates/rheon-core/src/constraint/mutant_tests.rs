//! The projection by scales where the point or the sum is past what the
//! direct search reads exactly: each case holds the sum, and which coordinate
//! takes what the others leave (mutation testing of `constraint.rs`).

use super::*;

/// A vector, the sum it must meet, its lower and upper bounds, and the
/// projection.
type Case = ([f64; 3], f64, [f64; 3], [f64; 3], [f64; 3]);

/// A direct projection that is not sound, or misses the sum, is made again by
/// scale groups. Here its breakpoints pass the doubles: the softest
/// coordinate (scale `1e-77`) takes the whole sum, and the stiffer two stay
/// at their clamps.
#[test]
fn an_unsound_direct_projection_is_made_again_by_groups() {
    let c = Constraint {
        lo: vec![f64::NEG_INFINITY, -1e100, -1.7e308],
        hi: vec![0.5, -1.0, -3.0],
        sum: Some(-1.7e308),
    };
    let mut b = vec![-1e16, 0.5, 1e16];
    c.project_in_units(&mut b, &[1e-77, 1e150, 1e8], &mut Scratch::default());
    assert_eq!(b, [-1.7e308, -1.0, -3.0]);
}

/// [`project_group`] of `v` onto the box and the sum `want`, at the steps `r`.
fn grouped(v: [f64; 3], want: f64, lo: [f64; 3], hi: [f64; 3], r: [f64; 3]) -> [f64; 3] {
    let mut out = v;
    project_group(&mut out, want, &lo, &hi, &[0, 1, 2], |i| r[i]);
    out
}

/// The sum is met from itself: by the softest free coordinate, and by each
/// in turn from the softest until one takes what the others leave inside its
/// box. Each case's breakpoints are near `1e152` beside a sum of a few units,
/// where reading the step from them alone leaves the sum off.
#[test]
fn the_sum_is_met_by_the_softest_coordinate_that_can_take_it() {
    const INF: f64 = f64::INFINITY;
    let cases: [Case; 4] = [
        // A breakpoint exactly on the sum.
        (
            [0.0, -1e152, 0.5],
            -1.0,
            [1e152, -INF, -1.0],
            [INF, 1.0, 1.0],
            [1.0, 1e-20, 0.5],
        ),
        // The softest free coordinate is the last: not the first, and not
        // the stiffest.
        (
            [-1e16, -1e152, 0.5],
            0.0,
            [1.0, -1e152, -7.0],
            [INF, 0.5, 1e152],
            [1.25e-32, 4e-31, 0.5],
        ),
        // The softest cannot take it inside its box, and another does.
        (
            [1e16, -3.0, 7.0],
            7.0,
            [3.0, -7.0, -1.0],
            [1e152, 1e16, 1e152],
            [1.0, 4e-31, 4e-31],
        ),
        // No coordinate is free: each is at a bound.
        (
            [-1e3, -1.0, -3.0],
            1e3,
            [0.3, -1e3, -INF],
            [1e3, 1e3, -1e3],
            [1.0, 1e-3, 0.125],
        ),
    ];
    for (n, (v, want, lo, hi, r)) in cases.into_iter().enumerate() {
        let c = grouped(v, want, lo, hi, r);
        let sum: f64 = c.iter().sum();
        assert!((sum - want).abs() <= 1e-9, "case {n}: {c:?} sums to {sum}");
        assert!(
            (0..3).all(|i| lo[i] <= c[i] && c[i] <= hi[i]),
            "case {n}: {c:?}"
        );
    }
}

/// The sum is met within `2^-40` of the larger of the total and the
/// magnitudes summed, and not past it.
#[test]
fn a_sum_is_met_within_its_own_rounding() {
    let met = |c: &[f64], total| on_sum(c.iter().copied(), total);
    assert!(met(&[1.0, 2.0, 3.0], 6.0));
    assert!(!met(&[1.0, 2.0, 3.0], 7.0));
    // Magnitudes of 2000 and a sum of 1: an error of 1e-9 is within, of
    // 1e-6 past.
    assert!(met(&[1000.0, -999.0 + 1e-9], 1.0));
    assert!(!met(&[1000.0, -999.0 + 1e-8], 1.0));
    // The total's own size counts where the coefficients cancel.
    assert!(met(&[0.0], 0.0));
    assert!(!met(&[1.0], 1.5));
}

/// A coordinate far past the others takes what they leave at their bounds,
/// where no breakpoint brings the sum down to the one wanted as doubles:
/// `ν ≈ 7e16`, at which `v − ν` rounds by more than the box is wide.
#[test]
fn a_coordinate_far_past_the_others_takes_the_rest_of_the_sum() {
    let c = grouped(
        [7e16, 7.0, -8e16],
        -0.5,
        [-2.5, -0.01, 0.4],
        [-0.75, 2.4, 2.6],
        [1.0, 1.0, 1.0],
    );
    assert_eq!(c, [-0.5 - (-0.01 + 0.4), -0.01, 0.4]);
}

/// Of equally soft free coordinates the first takes what the others leave.
/// Far from the box the choice is the whole answer: at `7e16` the step
/// `ν = 7e16` rounds away the share of each (the exact projection splits the
/// sum of 1 equally), every coordinate reads 0, and the sum is met from
/// itself by one of them.
#[test]
fn of_equally_soft_coordinates_the_first_takes_the_rest() {
    for k in [2, 3] {
        let c = Constraint {
            lo: vec![0.0; k],
            hi: vec![f64::INFINITY; k],
            sum: Some(1.0),
        };
        assert_eq!(c.validate(k, "test"), Ok(()));
        let mut b = vec![7e16; k];
        c.project_in_units(&mut b, &vec![1.0; k], &mut Scratch::default());
        let mut want = vec![0.0; k];
        want[0] = 1.0;
        assert_eq!(b, want);
    }
}
