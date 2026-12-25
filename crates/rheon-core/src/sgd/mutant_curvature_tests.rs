//! The curvature the step's gain is read with (mutation testing of
//! `step_curvature`): the loss's largest second derivative on the way from
//! the prediction to the target.

use super::*;

/// The logistic loss's second derivative in the linear predictor, at the
/// prediction `s`.
fn logistic_curvature(s: f64) -> f64 {
    s * (1.0 - s)
}

/// The largest over predictions from `p` to `y`, on a fine grid with both
/// ends.
fn largest(p: f64, y: f64, f: impl Fn(f64) -> f64) -> f64 {
    let n = 20_000;
    (0..=n)
        .map(|i| f(p + (y - p) * f64::from(i) / f64::from(n)))
        .fold(f64::NEG_INFINITY, f64::max)
}

#[test]
fn the_curvature_is_the_largest_on_the_way_to_the_target() {
    let probs = [0.0, 0.03, 0.2, 0.4999, 0.5, 0.5001, 0.7, 0.99, 1.0];
    for p in probs {
        for y in [-3.0_f64, 0.0, 0.1, 0.5, 0.8, 1.0, 4.0] {
            let want = largest(p, y.clamp(0.0, 1.0), logistic_curvature);
            let got = step_curvature(SgdLoss::Logistic, p, y);
            assert!(
                (got - want).abs() < 1e-7,
                "p {p} y {y}: {got} against {want}"
            );
        }
    }
    // Poisson: the curvature is the rate itself.
    for p in [0.0, 0.2, 3.0, 50.0] {
        for y in [0.0, 1.0, 7.0, 100.0] {
            let want = largest(p, y, |rate| rate);
            assert_eq!(step_curvature(SgdLoss::Poisson, p, y), want, "p {p} y {y}");
        }
    }
    // Squared and Huber: 1 wherever the residual is, the largest there is.
    for loss in [SgdLoss::Squared, SgdLoss::Huber { delta: 1.345 }] {
        for (p, y) in [(0.0, 0.0), (-5.0, 3.0), (40.0, -2.0)] {
            assert_eq!(step_curvature(loss, p, y), 1.0, "{loss:?}");
        }
    }
}
