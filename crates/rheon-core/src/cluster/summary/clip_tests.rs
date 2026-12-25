//! The long-run reference clips a squared deviation at `CLIP` times its own
//! variance.

use super::*;

/// A moment of one feature past its start, with mean 0, variance `var` and
/// weight `w`.
fn started(var: f64, w: f64) -> FeatureMoments {
    let mut m = FeatureMoments::new(1);
    m.n_start[0] = START_ROWS as u32;
    m.var_long[0] = var;
    m.w_long[0] = w;
    m
}

/// A deviation past `sqrt(CLIP var)` enters clipped to it, in the mean's step
/// and the variance's; one within it enters as it is. Both sides of the edge,
/// below and above a variance of 1.
#[test]
fn a_deviation_is_clipped_only_past_its_ceiling() {
    for var in [0.01, 1.0, 9.0] {
        let edge = (CLIP * var).sqrt();
        for d in [0.3 * edge, 0.9 * edge, -0.9 * edge, 1.5 * edge, -3.0 * edge] {
            let mut m = started(var, 4.0);
            m.step_long(0, d, 1.0, 1.0);
            let (a, b) = (0.8, 0.2);
            let c = d.clamp(-edge, edge);
            let want = a * var + a * b * c * c;
            assert!((m.var_long[0] - want).abs() <= 1e-12 * want, "{var} {d}");
            assert!((m.mean_long[0] - b * c).abs() <= 1e-12 * edge, "{var} {d}");
        }
    }
}
