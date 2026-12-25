//! The boxed Newton step and the boxed convergence test, on quadratics whose
//! maximum in the box is worked out by hand.

use super::*;

/// A coordinate is held only where the step would carry it out of the box:
/// at its lower bound with a step down, at its upper with a step up. A step
/// of 0 at a bound, or one back inside, leaves it free.
#[test]
fn a_coordinate_is_held_only_where_the_step_would_leave_the_box() {
    let (lo, hi) = ([0.0, -1.0], [1.0, 1.0]);
    let held = |cur: f64, step: f64| {
        let got = step_in_box(&[cur, 0.0], &lo, &hi, [true; 2], |free| {
            Some([if free[0] { step } else { 0.0 }, 0.5])
        });
        let (_, free) = got.expect("a step");
        assert!(free[1], "cur {cur} step {step}");
        !free[0]
    };
    assert!(held(0.0, -0.5));
    assert!(held(1.0, 0.5));
    for (cur, step) in [
        (0.0, 0.0),
        (1.0, 0.0),
        (0.0, 0.5),
        (1.0, -0.5),
        (0.5, -2.0),
        (0.5, 2.0),
    ] {
        assert!(!held(cur, step), "cur {cur} step {step}");
    }
}

/// Where the full step leaves the box, the coordinate is held at its bound
/// and the rest solved with it there, through their coupling.
#[test]
fn a_step_that_leaves_the_box_is_solved_again_with_the_bound_held() {
    // M = [[2, 1], [1, 2]], g = (-4, 1): the free step is (-3, 2).
    let info = [2.0, 1.0, 2.0];
    let bounds = ([0.0, -10.0], [10.0, 10.0]);
    let (free, shift, gain) =
        box_step::<2, 3>(&[-4.0, 1.0], 1.0, &info, &[0.5, 0.0], &bounds).expect("a step");
    assert_eq!(free, [false, true]);
    assert_eq!(shift, [-0.5, 0.0]);
    // d = (-0.5, (1 + 0.5) / 2); the gain is 2 g·d − dᵀMd.
    let d = [-0.5, 0.75];
    let want =
        2.0 * (-4.0 * d[0] + d[1]) - (2.0 * d[0] * d[0] + 2.0 * d[0] * d[1] + 2.0 * d[1] * d[1]);
    assert!((gain - want).abs() <= 1e-12, "{gain} {want}");
}

/// A bound on one side only holds a coordinate at it, and a coordinate whose
/// bounds meet is held, not counted free.
#[test]
fn a_one_sided_and_a_closed_coordinate_are_held() {
    let info = [1.0, 0.0, 1.0];
    let one_sided = ([0.0, -10.0], [f64::INFINITY, 10.0]);
    let (free, shift, _) =
        box_step::<2, 3>(&[-1.0, 0.25], 1.0, &info, &[0.5, 0.0], &one_sided).expect("a step");
    assert_eq!(free, [false, true]);
    assert_eq!(shift, [-0.5, 0.0]);
    let closed = ([0.5, -10.0], [0.5, 10.0]);
    for g0 in [0.0, -1.0] {
        let (free, shift, _) =
            box_step::<2, 3>(&[g0, 0.25], 1.0, &info, &[0.5, 0.0], &closed).expect("a step");
        assert_eq!(free, [false, true], "g0 {g0}");
        assert_eq!(shift, [0.0, 0.0], "g0 {g0}");
    }
}

/// A coordinate whose step ends on its bound is in the box, so it stays free.
#[test]
fn a_coordinate_that_lands_on_its_bound_stays_free() {
    let info = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0];
    let bounds = ([0.0; 3], [10.0; 3]);
    let (free, shift, _) =
        box_step::<3, 6>(&[-1.0, -0.5, 0.25], 1.0, &info, &[0.5, 0.5, 0.5], &bounds)
            .expect("a step");
    assert_eq!(free, [false, true, true]);
    assert_eq!(shift, [-0.5, 0.0, 0.0]);
}

/// The gradient's weight must be half the sample's; below that there is no
/// verdict, however flat the gradient.
#[test]
fn under_half_the_weight_in_the_gradient_is_not_converged() {
    let info = [1.0, 0.0, 1.0];
    let bounds = ([-1.0; 2], [1.0; 2]);
    let at = |w_t: f64| converged_in::<2, 3>(&[0.0, 0.0], w_t, &info, 4.0, 1.0, &[0.0; 2], &bounds);
    assert!(at(2.0));
    assert!(!at(1.9));
}

/// With a coordinate held short of its bound, the fit is converged while
/// twice the gain is at most `κ χ²`, the bound itself included.
#[test]
fn a_gain_of_exactly_the_critical_value_is_converged() {
    let info = [1.0, 0.0, 1.0];
    let bounds = ([0.0, -10.0], [10.0, 10.0]);
    // Coordinate 0 is held 0.5 down, for 0.75; the free one adds g1².
    let mut tried = 0;
    for g1 in [2.0, 3.0, 1.5, 0.5, 4.0, 5.0] {
        let stat = 0.75 + g1 * g1;
        let kappa = stat / CHI2_95[0];
        if kappa * CHI2_95[0] != stat {
            continue;
        }
        tried += 1;
        let at = |kappa: f64| {
            converged_in::<2, 3>(&[-1.0, g1], 1.0, &info, 1.0, kappa, &[0.5, 0.0], &bounds)
        };
        assert!(at(kappa), "g1 {g1}");
        assert!(!at(0.99 * kappa), "g1 {g1}");
    }
    assert!(tried > 0);
}

/// With a coordinate held, too: below half the weight there is no verdict.
#[test]
fn under_half_the_weight_a_held_fit_is_not_converged() {
    let info = [1.0, 0.0, 1.0];
    let bounds = ([0.0, -10.0], [10.0, 10.0]);
    let at =
        |w_t: f64| converged_in::<2, 3>(&[-w_t, 0.0], w_t, &info, 4.0, 1.0, &[0.5, 0.0], &bounds);
    assert!(at(2.0));
    assert!(!at(1.9));
}
