//! The continuous lognormal log density against its distribution function.

use super::*;

/// `e^ln f` is the slope of the distribution function, and the textbook
/// density `e^(−(ln x − μ)² / 2s²) / (x s √(2π))`.
#[test]
fn the_log_density_is_the_log_of_the_cdfs_slope() {
    for mu in [-1.3, 0.0, 0.8] {
        for s in [0.25, 1.0, 2.2] {
            for x in [0.05, 0.7, 1.0, 3.5, 20.0] {
                let got = log_density(x, mu, s);
                let z = (libm::log(x) - mu) / s;
                let want = -0.5 * z * z - libm::log(x * s * std::f64::consts::TAU.sqrt());
                assert!(
                    (got - want).abs() <= 1e-12 * (1.0 + want.abs()),
                    "{got} {want}"
                );
                let h = 1e-6 * x;
                let slope = (cdf_sf(x + h, mu, s).0 - cdf_sf(x - h, mu, s).0) / (2.0 * h);
                if slope > 1e-3 {
                    assert!(
                        (got.exp() - slope).abs() <= 1e-6 * slope,
                        "mu {mu} s {s} x {x}: {} {slope}",
                        got.exp()
                    );
                }
            }
        }
    }
}

/// Outside `x > 0` and `s > 0` there is no density.
#[test]
fn there_is_no_density_outside_the_domain() {
    for (x, s) in [
        (0.0, 1.0),
        (-2.0, 1.0),
        (f64::NAN, 1.0),
        (2.0, 0.0),
        (2.0, -1.0),
        (2.0, f64::NAN),
        (0.0, 0.0),
    ] {
        assert_eq!(log_density(x, 0.0, s), f64::NEG_INFINITY, "x {x} s {s}");
    }
}
