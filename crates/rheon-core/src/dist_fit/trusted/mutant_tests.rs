//! The verdict's guards and its two readings at the threshold.

use super::*;

/// A target with no weight has no converged fit, whatever its sums say.
#[test]
fn a_target_with_no_weight_is_not_converged() {
    let info = [1.0, 0.0, 1.0];
    let free = [true, true];
    for w_sum in [0.0, -0.0] {
        assert!(!converged(&[0.0; 2], 1.0, &info, w_sum, 0.5, free));
        let bounds = ([-1.0, -1.0], [1.0, 1.0]);
        assert!(!converged_in(
            &[0.0; 2], 1.0, &info, w_sum, 0.5, &[0.0; 2], &bounds
        ));
    }
}

/// The same of a fit held at a bound: the whole step leaves the box, the
/// statistic of the step to the bound is far under its limit, and still
/// there is nothing to judge without weight.
#[test]
fn a_target_with_no_weight_held_at_a_bound_is_not_converged() {
    let info = [1.0, 0.0, 1.0];
    let bounds = ([-1.0, -1.0], [1.0, 1.0]);
    let (g, theta) = ([0.01, 0.0], [0.999, 0.0]);
    assert!(converged_in(&g, 1.0, &info, 1.0, 0.5, &theta, &bounds));
    assert!(!converged_in(&g, 1.0, &info, 0.0, 0.5, &theta, &bounds));
}

/// A coordinate with unbounded information takes no step, `b/∞ = 0`, while
/// the others are solved.
#[test]
fn an_infinitely_informed_coordinate_takes_no_step() {
    let m = [[f64::INFINITY, 0.0], [0.0, 2.0]];
    assert_eq!(solve(&m, &[1.0, 1.0], [true, true]), Some([0.0, 0.5]));
}

/// Where the whole step stays in the box, the boxed verdict is the unboxed
/// one, at the threshold itself: at the Kish ratio where the statistic equals
/// its bound both say converged, and both refuse one a shade below it. The
/// two forms of the statistic, `ḡᵀx` and `2 ḡᵀd − dᵀ I d`, round apart, so
/// many fits are tried.
#[test]
fn a_step_inside_the_box_is_judged_as_the_unboxed_one() {
    let mut s = 11u64;
    let mut u = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let bounds = ([-100.0; 3], [100.0; 3]);
    for _ in 0..200 {
        let a = [1.0 + u(), u(), u(), 1.0 + u(), u(), 1.0 + u()];
        let info = [
            a[0] * a[0],
            a[0] * a[1],
            a[0] * a[2],
            a[1] * a[1] + a[3] * a[3],
            a[1] * a[2] + a[3] * a[4],
            a[2] * a[2] + a[4] * a[4] + a[5] * a[5],
        ];
        let g = [u() - 0.5, u() - 0.5, u() - 0.5];
        let x = solve(&full::<3, 6>(&info), &g, [true; 3]).unwrap();
        let bound = dot(&g, &x) / CHI2_95[2];
        for kappa in [bound, bound * (1.0 - 1e-9)] {
            assert_eq!(
                converged_in(&g, 1.0, &info, 1.0, kappa, &[0.0; 3], &bounds),
                converged(&g, 1.0, &info, 1.0, kappa, [true; 3]),
                "{g:?} {info:?} {kappa}"
            );
        }
        assert!(!converged(
            &g,
            1.0,
            &info,
            1.0,
            bound * (1.0 - 1e-9),
            [true; 3]
        ));
        assert!(converged(
            &g,
            1.0,
            &info,
            1.0,
            bound * (1.0 + 1e-9),
            [true; 3]
        ));
    }
}
