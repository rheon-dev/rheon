//! The pieces of a zero-curvature step (the module docs, "Directions the
//! Hessian does not curve"): where a ray ends, which free coordinate the
//! reflection that takes the sum out is about, and the slack a sum of the
//! least doubles is held to.

use super::*;

/// A ray has a lowest point ahead of it only where it curves by more than
/// `flat` of the terms the curvature is summed from, and goes down.
#[test]
fn a_ray_at_the_edge_of_flat_or_level_has_no_lowest_point() {
    let end = |g: f64, flat: f64| {
        let work = QpWork {
            h_ff: vec![3.0],
            g_f: vec![g],
            ..QpWork::default()
        };
        lowest_along(&work, &[1.0], flat)
    };
    // One term: the curvature is the whole of the terms' size, so `flat` of 1
    // is not exceeded, and `flat` of 1/2 is.
    assert_eq!(end(-6.0, 1.0), f64::INFINITY);
    assert_eq!(end(-6.0, 0.5), 2.0);
    // A level ray, or one that climbs, goes nowhere.
    assert_eq!(end(0.0, 0.5), f64::INFINITY);
    assert_eq!(end(6.0, 0.5), f64::INFINITY);
}

/// What is left of a sum of products below the least normal double is held to
/// a multiple of the least double for each product: `4 (d + 2)` of them for
/// `d` coordinates, one more and it is off the sum.
#[test]
fn a_sum_of_d_products_is_held_to_four_d_plus_two_least_doubles() {
    let tiny = f64::from_bits(1);
    for d in [1usize, 3, 5] {
        let work = QpWork {
            a: vec![1.0; d],
            y: vec![0.0; d],
            ..QpWork::default()
        };
        let slack = 4 * (d as u64 + 2);
        assert!(on_sum(&work, slack as f64 * tiny), "{d}");
        assert!(!on_sum(&work, (slack + 1) as f64 * tiny), "{d}");
    }
}

/// The order the reflection leaves the free coordinates `0, 1, 2` in, where
/// `a` is their share of the sum and `g` their gradients, each summed from
/// terms of its own size.
fn order(a: [f64; 3], g: [f64; 3]) -> Vec<usize> {
    let mut work = QpWork {
        free: vec![0, 1, 2],
        a_f: a.to_vec(),
        g_f: g.to_vec(),
        g_abs: g.map(f64::abs).to_vec(),
        h_ff: vec![0.0; 9],
        ..QpWork::default()
    };
    let norm = a.iter().map(|a| a * a).sum::<f64>().sqrt();
    reflect_about_the_largest(&mut work, norm);
    work.free
}

/// Which coordinate the reflection is about is a matter of the coordinates'
/// sizes beside each other: the same in any units of the gradient, which is
/// the target's, and of the sum.
#[test]
fn the_reflection_does_not_depend_on_the_units_of_the_gradient_or_the_sum() {
    // (a, g, the order): about the first, then about the largest.
    for (a, g, want) in [
        ([1.0, 2.0, 3.0], [1.0, 1.0, 1.0], [0, 1, 2]),
        ([0.5, 1.0, 1.0], [0.0, 1.0, 1.0], [0, 1, 2]),
        ([0.0, 2.0, 3.0], [1e-9, 1.0, 1e9], [2, 1, 0]),
        ([1e-9, 2.0, 1.0], [1e-9, 1e3, 1.0], [1, 0, 2]),
    ] {
        for of_the_gradient in [1e-30, 1.0, 1e30] {
            for of_the_sum in [1e-4, 1.0, 1e4] {
                let a = a.map(|a| a * of_the_sum);
                let g = g.map(|g| g * of_the_gradient);
                assert_eq!(order(a, g), want, "a {a:?} g {g:?}");
            }
        }
    }
}

/// Where no coordinate's share of the sum is larger than the first's, the
/// reflection stays about the first, though another is as large and a third
/// would lose its gradient.
#[test]
fn the_reflection_stays_about_the_first_of_equal_shares() {
    assert_eq!(order([2.0, 2.0, 1e-12], [1e9, 1.0, 1e-9]), [0, 1, 2]);
}
