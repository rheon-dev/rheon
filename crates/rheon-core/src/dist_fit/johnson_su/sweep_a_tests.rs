//! Johnson's SU against scipy's `johnsonsu`: the distribution function, the
//! information's quadrature, and a row's likelihood.

use super::{JsuAtLoc, JsuFree, cdf_sf, expected_info_phi, scores};
use crate::dist_fit::fit4::Family4;

/// `θ = (ξ, ln λ, γ, ln δ)` for `ξ = 0.3`, `λ = 1.7`, `γ = 0.6`, `δ = 1.4`.
fn theta() -> [f64; 4] {
    [0.3, 1.7f64.ln(), 0.6, 1.4f64.ln()]
}

/// Both tails, to the far ones (`scipy.stats.johnsonsu(0.6, 1.4, 0.3,
/// 1.7).cdf` and `sf`), as the family gives them and as each fit's natural
/// form does.
#[test]
fn the_distribution_function_matches_scipys() {
    for (x, p, q) in [
        (-30.0, 5.307_921_675_787_98e-6, 0.999_994_692_078_324_3),
        (-3.0, 0.083_206_635_417_328_98, 0.916_793_364_582_671),
        (0.3, 0.725_746_882_249_926_5, 0.274_253_117_750_073_6),
        (6.0, 0.999_506_702_659_306_6, 0.000_493_297_340_693_409_4),
        (40.0, 0.999_999_998_898_331_2, 1.101_668_746_477_349_8e-9),
    ] {
        for (got_p, got_q) in [
            cdf_sf(x, &theta()),
            JsuFree::cdf_sf_natural(x, &theta()),
            JsuAtLoc::cdf_sf_natural(x, &theta()),
        ] {
            assert!(
                (got_p - p).abs() <= 1e-12 * p,
                "x = {x}: P {got_p:e} for {p:e}"
            );
            assert!(
                (got_q - q).abs() <= 1e-12 * q,
                "x = {x}: Q {got_q:e} for {q:e}"
            );
        }
    }
}

/// The information at a heavy tail, where the quadrature's step must shrink
/// with `δ`: the expectation of the outer product of the scores of
/// `scipy.stats.johnsonsu.logpdf` (central differences), by
/// `scipy.integrate.quad` over `u ~ N(0, 1)`, packed
/// `[ξξ, ξλ, ξγ, ξδ, λλ, λγ, λδ, γγ, γδ, δδ]`.
#[test]
fn the_information_at_a_heavy_tail_matches_scipys_quadrature() {
    let identity: [[f64; 4]; 4] =
        std::array::from_fn(|r| std::array::from_fn(|c| f64::from(r == c)));
    for (theta, want) in [
        (
            [0.3, 0.2, 0.4, 0.25f64.ln()],
            [
                0.046_830_32,
                0.002_562_83,
                -0.055_859,
                -0.016_922_95,
                0.172_962_43,
                0.075_907_79,
                -0.391_013_22,
                1.0,
                -0.4,
                2.16,
            ],
        ),
        (
            [0.0, 0.0, -0.5, 0.5f64.ln()],
            [
                0.182_460_334,
                -0.000_045_050_6,
                -0.232_699_781,
                0.042_216_469,
                0.395_869_452,
                -0.176_172_219,
                -0.744_745_682,
                1.0,
                0.5,
                2.25,
            ],
        ),
    ] {
        let got = expected_info_phi(&theta, &identity);
        // Each entry against the two diagonals it sits between.
        let diag: [f64; 4] = [want[0], want[4], want[7], want[9]];
        let at = [
            (0, 0),
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 1),
            (1, 2),
            (1, 3),
            (2, 2),
            (2, 3),
            (3, 3),
        ];
        for (k, &(i, j)) in at.iter().enumerate() {
            let scale = (diag[i] * diag[j]).sqrt();
            assert!(
                (got[k] - want[k]).abs() <= 1e-4 * scale,
                "δ = {}: entry ({i}, {j}) is {} for {}",
                theta[3].exp(),
                got[k],
                want[k]
            );
        }
    }
}

/// A row whose log likelihood is finite and whose score is not is no row to
/// step on. Here `λ` is near `1e-304` and `γ = 10⁴`, so `∂ℓ/∂ξ = γδ/λ`
/// passes the float range while `ℓ ≈ −γ²/2` does not.
#[test]
fn a_row_with_a_score_past_the_float_range_is_refused() {
    let phi = [0.0, -605.0, 100.0, 100f64.ln()];
    let theta = JsuAtLoc::scipy(&phi);
    assert!(theta.iter().all(|v| v.is_finite()));
    assert!(super::log_density(0.0, &theta).is_finite());
    assert!(scores(0.0, &theta)[0].is_infinite());
    assert_eq!(JsuAtLoc::eval(0.0, &phi), None);
}
