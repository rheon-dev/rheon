use super::*;

/// scipy 1.18.1's `stats.t`, `(df, x, value)`.
const SCIPY_PPF: [(f64, f64, f64); 3] = [
    (5.0, 0.05, -2.015048373333024),
    (3.0, 0.01, -4.5407028585681335),
    (40.0, 0.999, 3.3068777140858225),
];
const SCIPY_CDF: [(f64, f64, f64); 2] = [
    (4.0, -2.0, 0.05805826175840778),
    (17.5, 1.3, 0.8947681155114872),
];
/// `stats.t.logpdf(-3.1, 2.7)` and `stats.t.expect(lambda x: x, args=(5,),
/// ub=stats.t.ppf(0.05, 5), conditional=True)`.
const SCIPY_LOGPDF: (f64, f64, f64) = (2.7, -3.1, -3.8164200543913003);
const SCIPY_ES: (f64, f64, f64) = (5.0, 0.05, -2.89012894627307);

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * b.abs().max(1.0)
}

/// The closed forms, read at every `η` (the series' oracle above the
/// switch, where their cancellation costs little).
fn closed(eta: f64) -> (f64, f64, f64) {
    let nu = 1.0 / eta;
    let a = -nu * nu * (0.5 * (digamma(0.5 * (nu + 1.0)) - digamma(0.5 * nu)) - 0.5 * eta);
    let iee = nu.powi(4)
        * (0.25 * (trigamma(0.5 * nu) - trigamma(0.5 * (nu + 1.0)))
            - (nu + 5.0) / (2.0 * nu * (nu + 1.0) * (nu + 3.0)));
    let c = -ln_beta(0.5 * nu, 0.5) - 0.5 * nu.ln();
    (a, iee, c)
}

/// The series agree with the closed forms where both are good, either side
/// of the switch.
#[test]
fn the_series_meet_the_closed_forms() {
    for eta in [0.02, 0.025, 0.03, 0.035, 0.05] {
        let (a, iee, c) = closed(eta);
        assert!(close(horner(&A_SERIES, eta), a, 1e-9), "A {eta}");
        assert!(close(horner(&IEE_SERIES, eta), iee, 1e-8), "I {eta}");
        assert!(
            close(horner(&C_SERIES, eta) - HALF_LN_TAU, c, 1e-12),
            "C {eta}"
        );
    }
}

/// `η = 0` is the normal, term for term.
#[test]
fn eta_zero_is_the_normal() {
    for z in [-6.0, -1.5, -0.3, 0.0, 0.7, 2.2, 5.0] {
        let lf = -HALF_LN_TAU - 0.5 * z * z;
        assert!((log_density(z, 0.0) - lf).abs() < 1e-15, "{z}");
        let [m, l, e] = scores(z, 0.0);
        let q = z * z;
        assert!((m - z).abs() < 1e-15);
        assert!((l - (q - 1.0)).abs() < 1e-14);
        assert!((e - (q * q - 2.0 * q - 1.0) / 4.0).abs() < 1e-12, "{z}");
        assert_eq!(cdf(z, 0.0), norm_cdf(z));
    }
    assert_eq!(expected_info(0.0), [1.0, 2.0, 2.0, 3.5]);
    assert_eq!(ppf(0.05, 0.0), ndtri(0.05));
}

#[test]
fn it_meets_scipy() {
    for (df, p, v) in SCIPY_PPF {
        assert!(close(ppf(p, 1.0 / df), v, 1e-12), "ppf {df} {p}");
    }
    for (df, z, v) in SCIPY_CDF {
        assert!(close(cdf(z, 1.0 / df), v, 1e-12), "cdf {df} {z}");
    }
    let (df, z, v) = SCIPY_LOGPDF;
    assert!(close(log_density(z, 1.0 / df), v, 1e-13));
    let (df, a, v) = SCIPY_ES;
    assert!(close(lower_es(a, 1.0 / df), v, 1e-10));
}

/// Each score against a central difference of the log density, across the
/// series' switch and both of `G`'s branches.
#[test]
fn the_scores_are_the_log_densitys_derivatives() {
    for eta in [1e-7, 1e-3, 0.02, 0.031, 0.032, 0.1, 0.4, 1.5] {
        for z in [-30.0, -4.0, -1.3, -0.2, 0.05, 0.9, 2.5, 7.0] {
            let [m, l, e] = scores(z, eta);
            let h = 1e-6;
            // z = (y − loc)/scale: ∂/∂loc · scale = −∂/∂z, ∂/∂ln s = −1 − z ∂/∂z
            let dz = (log_density(z + h, eta) - log_density(z - h, eta)) / (2.0 * h);
            assert!((m + dz).abs() < 1e-7, "loc {eta} {z}");
            assert!((l - (-1.0 - z * dz)).abs() < 2e-6, "ln {eta} {z}: {l}");
            let he = 1e-6 * eta.max(1e-3);
            let lo = (eta - he).max(0.0);
            let num = (log_density(z, eta + he) - log_density(z, lo)) / (eta + he - lo);
            assert!(
                (e - num).abs() < 1e-5 * num.abs().max(1.0),
                "eta {eta} {z}: {e} {num}"
            );
        }
    }
}

/// `∫ f s sᵀ` over a midpoint grid against [`expected_info`], and `∫ f s`
/// is 0 (the scores' mean).
#[test]
fn the_information_is_the_scores_variance() {
    for eta in [0.0, 1e-3, 0.03, 0.05, 0.1, 0.2] {
        let (h, lim) = (2e-3, 400.0);
        let mut acc = [0.0f64; 7];
        let mut z = -lim + 0.5 * h;
        while z < lim {
            let f = libm::exp(log_density(z, eta)) * h;
            let [m, l, e] = scores(z, eta);
            for (a, v) in acc.iter_mut().zip([m * m, l * l, l * e, e * e, m, l, e]) {
                *a += f * v;
            }
            z += h;
        }
        let want = expected_info(eta);
        for i in 0..4 {
            assert!(
                (acc[i] - want[i]).abs() < 1e-4 * want[i],
                "{eta} {i}: {} {}",
                acc[i],
                want[i]
            );
        }
        for (i, a) in acc[4..].iter().enumerate() {
            assert!(a.abs() < 1e-5, "mean {eta} {i}: {a}");
        }
    }
}

/// The quantile inverts the CDF, through the expansion's switch.
#[test]
fn the_quantile_inverts_the_cdf() {
    for eta in [1e-9, 9e-6, 1.1e-5, 1e-4, 0.03, 0.2, 0.5, 1.0, 3.0] {
        for p in [1e-6, 0.01, 0.05, 0.3, 0.5, 0.77, 0.95, 0.999] {
            let t = ppf(p, eta);
            assert!(close(cdf(t, eta), p, 1e-11), "{eta} {p}: {}", cdf(t, eta));
        }
    }
}

/// Fisher's expansion against the incomplete beta on either side of the
/// switch: its error is of order `η³`.
#[test]
fn the_expansion_meets_the_incomplete_beta() {
    for eta in [1e-5, 1e-4] {
        let nu = 1.0 / eta;
        for p in [1e-4f64, 0.01, 0.2, 0.6, 0.99] {
            let x = beta_inc_inv(0.5 * nu, 0.5, 2.0 * p.min(1.0 - p));
            let exact = (nu * (1.0 - x) / x).sqrt() * if p < 0.5 { -1.0 } else { 1.0 };
            let ex = expand(ndtri(p), eta);
            assert!((ex - exact).abs() < 1e-11, "{eta} {p}: {ex} {exact}");
        }
    }
}

/// The density integrates to 1, and the shortfall to its definition.
#[test]
fn the_density_and_shortfall_integrate() {
    for eta in [0.0, 0.01, 0.2, 0.25] {
        let h = 1e-3;
        let (mut m0, mut tail) = (0.0, 0.0);
        let a = 0.05;
        let q = ppf(a, eta);
        let mut z = -2000.0 + 0.5 * h;
        while z < 2000.0 {
            let f = libm::exp(log_density(z, eta)) * h;
            m0 += f;
            if z < q {
                tail += f * z;
            }
            z += h;
        }
        assert!((m0 - 1.0).abs() < 1e-6, "{eta}: {m0}");
        assert!((tail / a - lower_es(a, eta)).abs() < 1e-3, "{eta}");
    }
    assert_eq!(lower_es(0.05, 1.0), f64::NEG_INFINITY);
}

/// `A′` against a central difference of `A`, either side of the series'
/// switch.
#[test]
fn the_score_constants_derivative_is_its_slope() {
    for eta in [1e-4, 0.01, 0.031, 0.0315, 0.033, 0.1, 0.5, 1.0] {
        // A's closed form cancels to about 1e-13 near the switch: a step of
        // 1e-4 η keeps that below the tolerance.
        let h = 1e-4 * eta;
        let num = (score_const(eta + h) - score_const(eta - h)) / (2.0 * h);
        let got = score_const_deriv(eta);
        assert!(
            (got - num).abs() < 1e-6 * num.abs().max(1.0),
            "{eta}: {got} {num}"
        );
    }
    assert_eq!(score_const_deriv(0.0), 0.0);
}

/// The observed information against central differences of the scores, in
/// every coordinate, across both branches of `H` and the series' switch.
#[test]
fn the_observed_information_is_the_scores_slope() {
    for eta in [0.0, 1e-7, 1e-3, 0.02, 0.0315, 0.033, 0.1, 0.4, 1.0] {
        for z in [-30.0, -4.0, -1.3, -0.2, 0.05, 0.9, 2.5, 7.0] {
            let j = observed_info(z, eta);
            let h = 1e-6;
            // ∂/∂loc = −∂/∂z / scale, ∂/∂ln s = −z ∂/∂z (scale 1)
            let sp = scores(z + h, eta);
            let sm = scores(z - h, eta);
            let dz: Vec<f64> = (0..3).map(|k| (sp[k] - sm[k]) / (2.0 * h)).collect();
            let s = scores(z, eta);
            // the loc score is in units of 1/scale: ∂(s_loc/scale)/∂ln s
            // = −s_loc − z ∂s_loc/∂z
            let tol = |v: f64| 1e-5 * v.abs().max(1.0);
            assert!((j[0] - dz[0]).abs() < tol(j[0]), "mm {eta} {z}");
            assert!(
                (j[1] - (s[0] + z * dz[0])).abs() < tol(j[1]),
                "ms {eta} {z}"
            );
            assert!((j[3] - z * dz[1]).abs() < tol(j[3]), "ss {eta} {z}");
            let he = 1e-6 * eta.max(1e-3);
            let lo = (eta - he).max(0.0);
            let (ep, em) = (scores(z, eta + he), scores(z, lo));
            let de: Vec<f64> = (0..3).map(|k| (ep[k] - em[k]) / (eta + he - lo)).collect();
            assert!((j[2] + de[0]).abs() < tol(j[2]), "me {eta} {z}");
            assert!((j[4] + de[1]).abs() < tol(j[4]), "se {eta} {z}");
            assert!(
                (j[5] + de[2]).abs() < 1e-4 * j[5].abs().max(1.0),
                "ee {eta} {z}: {} {}",
                j[5],
                -de[2]
            );
        }
    }
}

/// The observed information's mean under the density is the expected one.
#[test]
fn the_observed_informations_mean_is_the_expected() {
    for eta in [0.0, 1e-3, 0.03, 0.05, 0.1, 0.2] {
        let (h, lim) = (2e-3, 400.0);
        let mut acc = [0.0f64; 6];
        let mut z = -lim + 0.5 * h;
        while z < lim {
            let f = libm::exp(log_density(z, eta)) * h;
            for (a, v) in acc.iter_mut().zip(observed_info(z, eta)) {
                *a += f * v;
            }
            z += h;
        }
        let [mm, ss, se, ee] = expected_info(eta);
        for (got, want) in [(acc[0], mm), (acc[3], ss), (acc[4], se), (acc[5], ee)] {
            assert!((got - want).abs() < 1e-4 * want, "{eta}: {got} {want}");
        }
        for k in [1, 2] {
            assert!(acc[k].abs() < 1e-6, "{eta} {k}: {}", acc[k]);
        }
    }
}

/// Both sides of the quantile's switch at a tail of ¼ (`p = ¼`, `¾`), where it
/// reads the other of `x` and `1 − x`: continuous across it, and the cdf's
/// inverse on both sides.
#[test]
fn the_quantile_meets_across_its_switch() {
    for eta in [0.05, 0.25, 0.8, 1.0] {
        for at in [0.25, 0.75] {
            let (below, above) = (at * (1.0 - 1e-9), at * (1.0 + 1e-9));
            for p in [below, above] {
                assert!((cdf(ppf(p, eta), eta) - p).abs() < 1e-13, "{eta} {p}");
            }
            assert!(
                (ppf(below, eta) - ppf(above, eta)).abs() < 1e-7,
                "{eta} {at}"
            );
        }
    }
}

/// PLAN 655 (THY-09 (c)): the lower shortfall at levels so near 0 that the
/// density at the quantile is below the normal doubles. `f(t)` underflowed,
/// and the shortfall read `-0`, above its own quantile of `-7e149`; and
/// where the quantile itself is past the doubles, `∞ · 0` made it not a
/// number. Oracle: at `ν = 2` both are closed forms, `t = (2α − 1) /
/// √(2α(1 − α))` and `E[Z | Z ≤ t] = −1 / (α √(2 + t²))`, on both sides of
/// the edge (`1e-200` takes the plain path, `1e-300` and below the other).
#[test]
fn the_shortfall_holds_where_the_density_at_the_quantile_underflows() {
    for a in [1e-200f64, 1e-280, 1e-300, 1e-307, 2e-308] {
        let t = (2.0 * a - 1.0) / (2.0 * a * (1.0 - a)).sqrt();
        let want = -1.0 / (a * (2.0 + t * t).sqrt());
        let got = lower_es(a, 0.5);
        assert!(close(got, want, 1e-12), "{a:e}: {got:e} against {want:e}");
        assert!(got < ppf(a, 0.5), "{a:e}");
    }
    // Lighter tails, where the closed form is the limit `t ν/(ν − 1)`, which
    // these quantiles are far enough out to meet to the doubles.
    for eta in [0.1, 0.25, 0.4] {
        for a in [1e-300, 1e-307] {
            let t = ppf(a, eta);
            let got = lower_es(a, eta);
            assert!(
                close(got / t, 1.0 / (1.0 - eta), 1e-10),
                "{eta} {a:e}: {got:e}"
            );
        }
    }
    // A quantile past the doubles has a shortfall of `−∞`, not NaN.
    assert!(ppf(1e-300, 0.8).is_infinite());
    assert_eq!(lower_es(1e-300, 0.8), f64::NEG_INFINITY);
}

/// `E[Z | Z <= t]` by quadrature of the density's logarithm relative to its
/// value at `t`: no density below the doubles enters, and the level `alpha`
/// is not needed.
fn mean_below(lf: impl Fn(f64) -> f64, t: f64) -> f64 {
    let lf0 = lf(t);
    let rate = (lf(t - 1e-3) - lf0).abs() / 1e-3;
    let (n, span) = (400_000, 60.0 / rate);
    let h = span / f64::from(n);
    let (mut num, mut den) = (0.0, 0.0);
    for i in 0..n {
        let z = t - (f64::from(i) + 0.5) * h;
        let w = libm::exp(lf(z) - lf0);
        num += z * w;
        den += w;
    }
    num / den
}

/// The shortfall at levels so deep the density is not a double (the part of
/// `lower_es` that takes the quotient whole) is the mean below the quantile:
/// by quadrature where the tail is light enough that `1 + η t²` is not
/// `η t²`, and `1/(1 − η)` times the quantile where it is heavy.
#[test]
fn a_deep_shortfall_is_the_mean_below_its_quantile() {
    for eta in [0.0, 1e-3, 5e-3, 0.02] {
        for alpha in [1e-300, 1e-310] {
            let t = ppf(alpha, eta);
            let es = lower_es(alpha, eta);
            assert!(
                es < t,
                "{eta} {alpha}: es {es} is not below its quantile {t}"
            );
            let want = mean_below(|z| log_density(z, eta), t);
            assert!(
                (es / want - 1.0).abs() < 1e-9,
                "{eta} {alpha}: {es} vs the mean below {t}, {want}"
            );
        }
    }
    for eta in [0.1, 0.25, 0.4] {
        for alpha in [1e-100, 1e-300] {
            let t = ppf(alpha, eta);
            let es = lower_es(alpha, eta);
            assert!(es < t);
            assert!(
                (es / t * (1.0 - eta) - 1.0).abs() < 1e-8,
                "{eta} {alpha}: {es} against {t}"
            );
        }
    }
}

/// `P(Z ≤ −z)` at `z` of 2, 10, 30 and 37, by mpmath at 60 digits, the same
/// to 30 at 120.
const MPMATH_TAILS: [(f64, [f64; 4]); 3] = [
    (
        9.9e-6,
        [
            0.022_751_468_230_884_023,
            7.814_517_503_394_463e-24,
            3.616_016_403_833_942e-197,
            5.717_659_251_186_629e-298,
        ],
    ),
    (
        1e-6,
        [
            0.022_750_266_925_659_604,
            7.639_305_384_089_125e-24,
            6.010_047_116_831_719e-198,
            9.149_865_430_901_131e-300,
        ],
    ),
    (
        1e-9,
        [
            0.022_750_132_083_156_624,
            7.619_872_453_045_539e-24,
            4.907_709_843_983_731e-198,
            5.728_258_428_777_57e-300,
        ],
    ),
];

/// Under the expansion the tail is read as far as a double holds it, and is
/// 0 past that however far: at `z = 10⁴⁴` and beyond the expansion itself
/// passes the largest double, and the CDF was no number.
#[test]
fn the_tail_of_a_nearly_normal_t_ends_at_zero() {
    for (eta, tails) in MPMATH_TAILS {
        for (z, want) in [2.0, 10.0, 30.0, 37.0].into_iter().zip(tails) {
            let got = cdf(-z, eta);
            assert!((got - want).abs() <= 1e-6 * want, "{eta} {z}: {got:e}");
            assert_eq!(cdf_sf(z, eta), (1.0 - got, got), "{eta} {z}");
        }
    }
    for eta in [9.99e-6, 1e-9, 1.147e-46, 5e-324] {
        for z in [
            40.0,
            1e3,
            1e20,
            9e43,
            2e44,
            3e85,
            1e154,
            f64::MAX,
            f64::INFINITY,
        ] {
            assert_eq!(cdf_sf(-z, eta), (0.0, 1.0), "{eta:e} {z:e}");
            assert_eq!(cdf_sf(z, eta), (1.0, 0.0), "{eta:e} {z:e}");
        }
    }
    assert!(cdf(f64::NAN, 1e-9).is_nan());
}
