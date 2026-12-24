//! The evidence fixed point against faer's solve, and its edge at a
//! direction no row moved.

use super::*;
use crate::ewridge::sweep_af_support_tests::{assert_close, lcg};
use crate::oracle;

/// At the `(alpha, lambda)` it returns, the fixed point's coefficients are
/// the ridge solve `(G + (lambda/alpha) I)^-1 X'y`, here by faer's LU in the
/// design's own coordinates, whatever its eigenbasis.
#[test]
fn the_fixed_points_coefficients_are_the_ridge_solve() {
    let mut s = 11u64;
    let x: Vec<[f64; 3]> = (0..60)
        .map(|_| {
            let a = lcg(&mut s);
            [a, a + 0.5 * lcg(&mut s), lcg(&mut s)]
        })
        .collect();
    let y: Vec<f64> = x
        .iter()
        .map(|r| 2.0 * r[0] - r[1] + 0.5 * r[2] + 0.3 * lcg(&mut s))
        .collect();
    let g = faer::Mat::<f64>::from_fn(3, 3, |a, b| x.iter().map(|r| r[a] * r[b]).sum());
    let xy: Vec<f64> = (0..3)
        .map(|a| x.iter().zip(&y).map(|(r, t)| r[a] * t).sum())
        .collect();
    let yy: f64 = y.iter().map(|t| t * t).sum();
    let (e, v) = crate::solve::self_adjoint_eigen(g.as_ref()).unwrap();
    let vtx: Vec<f64> = (0..3)
        .map(|m| (0..3).map(|a| v[(a, m)] * xy[a]).sum())
        .collect();
    let r = mackay_fixed_point(&e, &v, &vtx, yy, yy / 60.0, 60.0, 0.0, EvidenceCfg::ml2()).unwrap();
    let ratio = r.lambda / r.alpha;
    let mut a = vec![0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            a[i * 3 + j] = g[(i, j)] + if i == j { ratio } else { 0.0 };
        }
    }
    for (got, want) in r.coef.iter().zip(oracle::solve(&a, &xy)) {
        assert_close(*got, want, 1e-10, "coefficient");
    }
}

/// A direction no row ever moved (a Gram of 0) with a cross-moment on it
/// leaves no degree of freedom in it: `lambda` is `gamma/|c|² = 0`, the
/// coefficient 0 and `gamma` 0, with no 0/0.
#[test]
fn a_gram_of_zero_has_no_effective_degree_of_freedom() {
    let v = faer::Mat::<f64>::identity(1, 1);
    let r = mackay_fixed_point(&[0.0], &v, &[1.0], 4.0, 1.0, 4.0, 0.0, EvidenceCfg::ml2())
        .expect("a fit");
    assert_eq!((r.lambda, r.coef[0], r.gamma), (0.0, 0.0, 0.0));
    // And the noise precision is `n / y'y`, no degree of freedom spent.
    assert!(r.converged);
    assert_close(r.alpha, 1.0, 1e-12, "alpha");
}

/// A Gram of 0 and no cross-moment, as constant features give, under a
/// hyperprior on the weights: `lambda = gamma / (|c|² + 2 lambda_2) = 0`,
/// and the coefficients stay 0, with no 0/0.
#[test]
fn a_gram_of_zero_under_a_weight_hyperprior_fits_zero() {
    let v = faer::Mat::<f64>::identity(2, 2);
    let prior = EvidenceCfg {
        lambda_2: 1.0,
        ..EvidenceCfg::ml2()
    };
    let r =
        mackay_fixed_point(&[0.0, 0.0], &v, &[0.0, 0.0], 4.0, 1.0, 4.0, 0.0, prior).expect("a fit");
    assert_eq!((r.lambda, r.coef, r.gamma), (0.0, vec![0.0, 0.0], 0.0));
    assert!(r.converged);
}

/// A variance of `y` past the doubles leaves the noise precision no start,
/// and there is no fit.
#[test]
fn a_variance_past_the_doubles_gives_no_fit() {
    let v = faer::Mat::<f64>::identity(1, 1);
    let r = mackay_fixed_point(
        &[1.0],
        &v,
        &[1.0],
        4.0,
        f64::INFINITY,
        4.0,
        0.0,
        EvidenceCfg::ml2(),
    );
    assert!(r.is_none());
}

/// A direction with no cross-moment has a coefficient of 0, and the fixed
/// point still stops by its rule.
#[test]
fn a_direction_with_no_cross_moment_converges() {
    let v = faer::Mat::<f64>::identity(2, 2);
    let r = mackay_fixed_point(
        &[2.0, 1.0],
        &v,
        &[3.0, 0.0],
        9.0,
        1.0,
        9.0,
        0.0,
        EvidenceCfg::ml2(),
    )
    .expect("a fit");
    assert!(r.converged);
    assert_eq!(r.coef[1], 0.0);
    // `c = v'x'y / (e + lambda/alpha)`.
    assert_close(r.coef[0], 3.0 / (2.0 + r.lambda / r.alpha), 1e-12, "coef");
    // The fixed point, exactly: `lambda = 16/15`, `alpha = 8/5`, `c = 9/8`.
    assert_close(r.coef[0], 1.125, 1e-9, "fixed point");
}

/// The fixed point of `s y` is `s` times that of `y`, however small `s`: it
/// stops on the coefficients' relative move.
#[test]
fn the_fixed_point_scales_with_y() {
    let v = faer::Mat::<f64>::identity(3, 3);
    let e = [40.0, 30.0, 20.0];
    let fit = |s: f64| {
        // Signal about the size of the noise, where the passes converge
        // slowly and an early stop shows.
        let vtx = [48f64.sqrt() * s, 6.0 * s, 24f64.sqrt() * s];
        let yy = 50.0 * s * s;
        mackay_fixed_point(&e, &v, &vtx, yy, yy / 50.0, 50.0, 0.0, EvidenceCfg::ml2())
            .expect("a fit")
    };
    let (one, small) = (fit(1.0), fit(1e-7));
    assert!(one.converged && small.converged);
    for (a, b) in one.coef.iter().zip(&small.coef) {
        // Relative: both are far under 1.
        let want = a * 1e-7;
        assert!((b - want).abs() <= 1e-7 * want.abs(), "{b:e} {want:e}");
    }
}
