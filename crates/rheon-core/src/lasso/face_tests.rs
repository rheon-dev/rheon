//! The exact step against faer's LU, and each side of what calls for one.

use super::*;

/// `k` features sharing a factor: correlation `rho` between every two.
fn block(k: usize, rho: f64) -> Vec<f64> {
    (0..k * k)
        .map(|at| if at / k == at % k { 1.0 } else { rho })
        .collect()
}

/// The lasso's objective, `½ bᵀ(C + l2 I)b − dᵀb + l1 Σ|b|`.
fn objective(c: &[f64], d: &[f64], (l1, l2): (f64, f64), b: &[f64]) -> f64 {
    let k = b.len();
    (0..k)
        .map(|i| {
            let cb: f64 = (0..k).map(|j| c[i * k + j] * b[j]).sum();
            0.5 * b[i] * (cb + l2 * b[i]) - d[i] * b[i] + l1 * b[i].abs()
        })
        .sum()
}

/// The minimiser over the coefficients of `b` that are not 0, their signs
/// held, by the oracle's LU.
fn minimiser(c: &[f64], d: &[f64], (l1, l2): (f64, f64), b: &[f64]) -> Vec<f64> {
    let k = b.len();
    let at: Vec<usize> = (0..k).filter(|&i| b[i] != 0.0).collect();
    let a: Vec<f64> = at
        .iter()
        .flat_map(|&i| {
            at.iter()
                .map(move |&j| c[i * k + j] + if i == j { l2 } else { 0.0 })
        })
        .collect();
    let rhs: Vec<f64> = at.iter().map(|&i| d[i] - l1 * b[i].signum()).collect();
    let mut z = vec![0.0; k];
    for (&i, v) in at.iter().zip(crate::oracle::solve(&a, &rhs)) {
        z[i] = v;
    }
    z
}

/// Where every sign holds the step lands on the minimiser, with and without
/// a ridge, and a coefficient at 0 stays there.
#[test]
fn the_step_is_the_minimiser_over_the_coefficients_that_are_not_zero() {
    let c = block(5, 0.9);
    let d = [2.0, 1.97, 1.0, 2.1, 1.98];
    for pens in [(0.01, 0.0), (0.01, 0.3)] {
        let mut b = [0.6, 0.1, 0.0, 1.4, 0.4];
        let z = minimiser(&c, &d, pens, &b);
        assert!(
            z.iter().zip(&b).all(|(z, b)| z * b > 0.0 || *b == 0.0),
            "{pens:?}: a sign moves, {z:?}"
        );
        assert_eq!(step(&c, 5, &d, pens, false, &mut b), None);
        for (b, z) in b.iter().zip(&z) {
            assert!((b - z).abs() < 1e-13, "{pens:?}: {b} for {z}");
        }
        assert_eq!(b[2], 0.0);
    }
}

/// Where a coefficient would change sign the step stops as it reaches 0: it
/// is exactly 0, the others are the same share of the way to the minimiser,
/// and the objective has fallen. With no l1 part there is nothing at 0 to
/// stop at, unless the slopes are held positive.
#[test]
fn the_step_stops_where_the_first_coefficient_reaches_zero() {
    let c = block(4, 0.8);
    let d = [1.0, 0.7, 0.1, 0.4];
    let start = [0.5, 0.2, 0.3, 0.6];
    for (pens, positive) in [
        ((0.05, 0.0), false),
        ((0.05, 0.1), true),
        ((0.0, 0.0), true),
    ] {
        let z = minimiser(&c, &d, pens, &start);
        let share = (0..4)
            .filter(|&i| z[i] < 0.0)
            .map(|i| start[i] / (start[i] - z[i]))
            .fold(f64::INFINITY, f64::min);
        assert!(share < 1.0, "{pens:?}: no sign moves, {z:?}");
        let mut b = start;
        assert_eq!(step(&c, 4, &d, pens, positive, &mut b), None);
        assert_eq!(b.iter().filter(|v| **v == 0.0).count(), 1, "{b:?}");
        for i in 0..4 {
            let want = start[i] + share * (z[i] - start[i]);
            assert!((b[i] - want).abs() < 1e-13, "{pens:?} {i}: {b:?}");
        }
        let (was, is) = (objective(&c, &d, pens, &start), objective(&c, &d, pens, &b));
        assert!(is < was, "{pens:?}: {was} to {is}");
    }
    let z = minimiser(&c, &d, (0.0, 0.0), &start);
    assert!(z.iter().any(|v| *v < 0.0));
    let mut b = start;
    step(&c, 4, &d, (0.0, 0.0), false, &mut b);
    for (b, z) in b.iter().zip(&z) {
        assert!((b - z).abs() < 1e-13, "{b} for {z}");
    }
}

/// A pair of features too close for a solution of half the digits is
/// refused, and its order returned with nothing moved; a pair just far
/// enough apart is solved. The second pivot of a pair of correlation `rho`
/// is `1 - rho²`, about `2 (1 - rho)`, and the floor is `√ε`.
#[test]
fn a_support_with_no_digit_is_refused_and_left() {
    let d = [1.0, 0.9];
    let start = [0.5, 0.4];
    for (apart, refused) in [(0.0, true), (0.49, true), (0.51, false)] {
        let c = block(2, 1.0 - apart * f64::EPSILON.sqrt());
        let mut b = start;
        let got = step(&c, 2, &d, (0.1, 0.0), false, &mut b);
        assert_eq!(got, refused.then_some(2), "{apart} of the floor apart");
        assert_eq!(b == start, refused, "{apart} of the floor apart: {b:?}");
    }
    assert_eq!(
        step(&block(2, 0.5), 2, &d, (0.1, 0.0), false, &mut [0.0; 2]),
        None
    );
}

/// A step is due where the sweeps it costs would not settle the descent, the
/// sweeps since the last one have cost as much, and no support as wide was
/// refused. Four coefficients of eight cost `4² (4/3 + 3) / (2 · 8²)`, one
/// sweep; all eight `17/6`, three.
#[test]
fn a_step_is_due_where_sweeping_on_costs_more() {
    let eight = [1.0; 8];
    let mut four = eight;
    four[4..].fill(0.0);
    let due = |since, refused, b: &[f64], moves| due(since, refused, 8, b, moves, 1e-3);
    // At a tenth a sweep, three more sweeps bring 1.01 to 1.01e-3, over the
    // limit, and 0.99 under it.
    assert!(due(None, None, &eight, (10.1, 1.01)));
    assert!(!due(None, None, &eight, (9.9, 0.99)));
    // One more brings 1.01e-2 to 1.01e-3.
    assert!(due(None, None, &four, (0.101, 0.0101)));
    assert!(!due(None, None, &four, (0.099, 0.0099)));
    // A descent that is not closing is never going to settle, and the first
    // sweep has no rate to read.
    assert!(due(None, None, &eight, (1.0, 1.0)));
    assert!(!due(None, None, &eight, (f64::NAN, 1.0)));
    // The sweeps since the last step.
    assert!(!due(Some(2), None, &eight, (1.0, 1.0)));
    assert!(due(Some(3), None, &eight, (1.0, 1.0)));
    // A support as wide as one refused.
    assert!(!due(None, Some(8), &eight, (1.0, 1.0)));
    assert!(due(None, Some(9), &eight, (1.0, 1.0)));
    assert!(due(None, Some(8), &four, (1.0, 1.0)));
}
