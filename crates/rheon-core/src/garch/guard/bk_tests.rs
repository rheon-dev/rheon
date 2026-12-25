//! The guard at its edges: with no residual counted, and along a step whose
//! every coordinate moves.

use super::*;

/// With no residual counted the mean of `ln |μ|` is 0, not a number divided
/// by no weight.
#[test]
fn the_mean_over_no_residuals_is_zero() {
    let theta = [0.0, 0.1, 0.05, 0.9];
    assert_eq!(mean_log_mu(&theta, &[0.0; BINS]), 0.0);
}

/// A step that breaks the guard is cut back along itself: the cut point is
/// `from + t (to − from)`, the same `t` in every coordinate, on the guard's
/// edge. Every coordinate of both ends is its own and nonzero.
#[test]
fn the_cut_point_is_on_the_step_and_on_the_guards_edge() {
    let mut tail = vec![0.0; BINS];
    tail[bin(6.0)] = 1.0;
    let from = [0.1, 0.1, 0.05, 0.9, 0.2];
    let to = [0.3, 0.9, 0.7, 0.95, 0.4];
    assert!(admits(&from, &tail) && !admits(&to, &tail));
    let got = cut(&from, &to, &tail);
    let t = (got[1] - from[1]) / (to[1] - from[1]);
    assert!(t > 0.0 && t < 1.0, "{got:?}");
    for j in 0..5 {
        let want = from[j] + t * (to[j] - from[j]);
        assert!((got[j] - want).abs() < 1e-12, "{j}: {got:?}, t {t}");
    }
    assert!(admits(&got, &tail), "{got:?}");
    assert!((mean_log_mu(&got, &tail) - BOUND).abs() < 1e-9, "{got:?}");
}
