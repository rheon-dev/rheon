//! The distribution function and its complement.

use super::super::fit4::Family4;
use super::*;

/// `S(x; ξ, λ, γ, δ) = F(2ξ − x; ξ, λ, −γ, δ)`: the law reflected about `ξ`
/// is the law with the skew's sign changed. So the pair is the distribution
/// function and the reflected law's, both exact in their tails.
#[test]
fn the_pair_is_the_distribution_function_and_its_reflections() {
    for theta in [
        [0.3, 0.4, 0.7, 0.33],
        [-1.0, -0.5, -0.4, 0.9],
        [0.0, 0.0, 1.2, -0.3],
    ] {
        let mirrored = [theta[0], theta[1], -theta[2], theta[3]];
        for x in [-40.0, -2.0, 0.1, 1.5, 12.0] {
            let (f, s) = cdf_sf(x, &theta);
            assert_eq!(f, cdf(x, &theta), "{theta:?} at {x}");
            let want = cdf(2.0 * theta[0] - x, &mirrored);
            assert!(
                (s - want).abs() <= 1e-12 * want,
                "{theta:?} at {x}: {s:e} {want:e}"
            );
            assert!((f + s - 1.0).abs() < 1e-14, "{theta:?} at {x}");
            let through = <JsuFamily<true> as Family4>::cdf_sf_natural(x, &theta);
            assert_eq!(through, (f, s), "{theta:?} at {x}");
        }
    }
}
