//! The normal inverse Gaussian's integrals against their definitions.

use super::*;

/// The information is the scores' mean over the mass, so it moves smoothly
/// with the shape, at a tail weight `ζ` that is a whole multiple of `π` as
/// anywhere else.
#[test]
fn the_information_is_smooth_through_a_multiple_of_pi() {
    let zeta = (1..40)
        .map(|k| f64::from(k) * std::f64::consts::PI)
        .find(|&z| libm::exp(libm::log(z)) == z)
        .expect("some multiple of π is the exponential of its logarithm");
    let at = |z: f64| NigFree::info(&[0.0, 0.0, 0.0, libm::log(z)]).expect("a finite information");
    let (here, near) = (at(zeta), at(zeta * (1.0 + 1e-9)));
    let size = near.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (a, b) in here.iter().zip(&near) {
        assert!((a - b).abs() < 1e-6 * size, "{here:?} {near:?}");
    }
}

/// An integral over an empty range, or one with a bound that is no number,
/// is 0.
#[test]
fn an_integral_over_no_range_is_zero() {
    let g = Grid::of(&[0.0, 0.0, 0.0, 0.0]);
    for (lo, hi) in [
        (f64::NAN, 1.0),
        (0.0, f64::NAN),
        (f64::NAN, f64::NAN),
        (1.0, 1.0),
        (1.0, 0.0),
    ] {
        assert_eq!(g.integral(lo, hi, |_| 1.0), 0.0, "{lo} {hi}");
    }
}

/// A tail past the range a tail is usually cut at is still counted: here
/// `ζ = 1`, the cut 4.6 from `τ₀ = 0` in `asinh`, the point 5.7 out, and the
/// distribution function within a factor of two of the density's integral.
/// It reads low there, one panel being too wide for so steep a fall (PLAN
/// 1052).
#[test]
fn a_tail_past_the_usual_cut_is_still_counted() {
    let theta = [0.0, 0.0, 0.0, 0.0];
    let out = 5.7;
    // `∫ f(y) dy` beyond `sinh(±out)`, in `s = asinh y`, by the midpoint
    // rule; the integrand falls doubly exponentially, so 3 units suffice.
    let beyond = |sign: f64| -> f64 {
        let h = 1e-4;
        (0..30_000)
            .map(|i| {
                let s = out + h * (f64::from(i) + 0.5);
                libm::exp(log_density(sign * libm::sinh(s), &theta)) * libm::cosh(s) * h
            })
            .sum()
    };
    let x = libm::sinh(out);
    for (got, want) in [
        (cdf_sf(-x, &theta).0, beyond(-1.0)),
        (cdf_sf(x, &theta).1, beyond(1.0)),
    ] {
        assert!(got > 0.5 * want && got < 2.0 * want, "{got:e} {want:e}");
    }
}

/// The family is one of location and scale: the distribution function at `y`
/// is the standard one at `(y − loc) / scale`.
#[test]
fn the_distribution_function_moves_with_location_and_scale() {
    let (loc, scale) = (1.5_f64, 0.5_f64.exp());
    let standard = [0.0, 0.0, 0.8, 0.3];
    let theta = [loc, 0.5, 0.8, 0.3];
    for z in [-3.0, -0.2, 0.0, 1.0, 4.0] {
        let (got, want) = (cdf_sf(loc + scale * z, &theta), cdf_sf(z, &standard));
        assert!(
            (got.0 - want.0).abs() < 1e-12 && (got.1 - want.1).abs() < 1e-12,
            "{z}: {got:?} {want:?}"
        );
    }
}

/// `∂θ/∂φ` is the derivative of `θ(φ)`, with the location fitted and with it
/// held, by central differences.
#[test]
fn the_jacobian_is_the_derivative_of_the_map() {
    fn check<const MEAN: bool>() {
        for phi in [[0.3, -0.7, 0.9, 0.5], [-1.0, 0.4, -1.3, -0.8]] {
            let j = NigFamily::<MEAN>::jacobian_at(&phi);
            for c in 0..4 {
                let h = 1e-6;
                let at = |d: f64| {
                    let mut p = phi;
                    p[c] += d;
                    NigFamily::<MEAN>::natural(&p)
                };
                let (up, down) = (at(h), at(-h));
                for r in 0..4 {
                    let want = (up[r] - down[r]) / (2.0 * h);
                    assert!(
                        (j[r][c] - want).abs() < 1e-7 * (1.0 + want.abs()),
                        "{MEAN} {phi:?} row {r} column {c}: {} {want}",
                        j[r][c]
                    );
                }
            }
        }
    }
    check::<true>();
    check::<false>();
}

/// The family's reads in scipy's coordinates: the two tails sum to 1, the
/// log density is the logarithm of the distribution function's slope, and the
/// scores are its derivatives in the four parameters.
#[test]
fn the_familys_density_scores_and_tails_agree() {
    let theta = [0.4, -0.3, 0.6, 0.2];
    let h = 1e-5;
    for y in [-2.0, -0.1, 0.4, 0.9, 3.0] {
        let (ll, sc) = NigFree::eval_natural(y, &theta);
        let (f, s) = NigFree::cdf_sf_natural(y, &theta);
        assert!(
            (f + s - 1.0).abs() < 1e-12 && f > 0.0 && s > 0.0,
            "{y}: {f} {s}"
        );
        let slope = (NigFree::cdf_sf_natural(y + h, &theta).0
            - NigFree::cdf_sf_natural(y - h, &theta).0)
            / (2.0 * h);
        assert!((libm::log(slope) - ll).abs() < 1e-6, "{y}: {slope} {ll}");
        for i in 0..4 {
            let at = |d: f64| {
                let mut t = theta;
                t[i] += d;
                NigFree::eval_natural(y, &t).0
            };
            let want = (at(h) - at(-h)) / (2.0 * h);
            assert!((sc[i] - want).abs() < 1e-6, "{y} {i}: {} {want}", sc[i]);
        }
    }
}

/// A row is not read in `φ` where its log density and scores are numbers but
/// a score in `φ` is not: far out against a strong skew the skew's score is
/// about `4 a x` where the log density is about `2 a x`, and at
/// `a x = 6·10³⁰⁷` only the first is past the doubles.
#[test]
fn a_row_with_a_score_past_the_doubles_is_not_read() {
    let ln_zeta = libm::log(1e4);
    let phi = [
        0.0,
        libm::log(libm::cosh(4.0)) - 0.5 * ln_zeta,
        -4.0,
        ln_zeta,
    ];
    let theta = NigAtLoc::natural(&phi);
    assert!(theta[1].abs() < 1e-12, "a scale of 1: {theta:?}");
    assert!(log_density(2.2e302, &theta).is_finite());
    assert!(scores(2.2e302, &theta).iter().all(|v| v.is_finite()));
    assert!(NigAtLoc::eval(2.2e302, &phi).is_none());
    assert!(NigAtLoc::eval(1.0, &phi).is_some());
}

/// The information is formed at a standard deviation of `1.4·10⁻¹⁵⁴`, where
/// the location's entry, a mean of `1 / scale²`, is near the largest double:
/// the sums it is formed from are no larger than it.
#[test]
fn the_information_is_formed_near_the_smallest_scale() {
    let phi = [
        0.0,
        libm::log(1.414_213_562_373_095_1e-154),
        0.0,
        libm::log(2.0),
    ];
    assert!(NigFree::info(&phi).is_some());
}
