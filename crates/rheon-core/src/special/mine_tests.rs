//! The special functions against their closed forms, their identities and
//! each other (PLAN 558, slice A). The agreement with `scipy.special` over
//! grids, in ulps, is `tests/test_second_opinion_special.py`'s
//! (`TestSpecialFunctionsAreScipys`): Rust tests may not call scipy.

use super::*;

/// The distance of `got` from `want` in units of `want`'s last place.
fn ulps(got: f64, want: f64) -> f64 {
    if got == want {
        return 0.0;
    }
    let ulp = (want.abs().next_up() - want.abs()).max(f64::MIN_POSITIVE * f64::EPSILON);
    (got - want).abs() / ulp
}

/// The log-spaced grid `lo · r^k` up to `hi`, from the `libm` crate's
/// `pow`: the same points on every platform. The platform's `powf`, and
/// `powi`, which on Windows is the C library's `pow`, put them an ulp or
/// so apart there, and an ulp of `x` moved the worst case found.
fn grid(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    let r = libm::pow(hi / lo, 1.0 / (n - 1) as f64);
    (0..n).map(|k| lo * libm::pow(r, k as f64)).collect()
}

#[test]
fn trigamma_meets_its_closed_values_and_is_digammas_derivative() {
    let pi2 = std::f64::consts::PI * std::f64::consts::PI;
    assert!(ulps(trigamma(1.0), pi2 / 6.0) <= 4.0, "{}", trigamma(1.0));
    assert!(ulps(trigamma(0.5), pi2 / 2.0) <= 4.0, "{}", trigamma(0.5));
    for x in grid(1e-3, 1e4, 60) {
        // ψ′(x) = ψ′(x + 1) + 1/x²
        let (l, r) = (trigamma(x), trigamma(x + 1.0) + 1.0 / (x * x));
        assert!((l - r).abs() <= 8.0 * f64::EPSILON * l, "{x}: {l} {r}");
        let h = 1e-4 * x;
        let num = (digamma(x + h) - digamma(x - h)) / (2.0 * h);
        assert!((num - trigamma(x)).abs() <= 1e-6 * trigamma(x), "{x}");
    }
}

#[test]
fn ln_gamma_1p_keeps_its_digits_where_ln_gamma_crosses_zero() {
    // ln Γ(1 + a) = −γ a + O(a²); Γ(2) = 1 at a = 1; Γ(3/2) = √π/2.
    let a = 1e-12;
    let want = -std::f64::consts::EULER_GAMMA * a + 0.822_467_033_424_113_2 * a * a;
    assert!(ulps(ln_gamma_1p(a), want) <= 2.0, "{}", ln_gamma_1p(a));
    assert_eq!(ln_gamma_1p(0.0), 0.0);
    assert!(ln_gamma_1p(1.0).abs() <= 1e-16, "{}", ln_gamma_1p(1.0));
    // ln(√π/2) = ½ ln π − ln 2, to 20 digits.
    let half = -0.120_782_237_635_245_22;
    assert!(ulps(ln_gamma_1p(0.5), half) <= 4.0, "{}", ln_gamma_1p(0.5));
    // and meets ln_gamma away from the zeros
    for a in [0.1, 0.3, 0.7, 0.9] {
        assert!((ln_gamma_1p(a) - ln_gamma(1.0 + a)).abs() < 1e-14, "{a}");
    }
}

#[test]
fn the_incomplete_gamma_meets_its_closed_forms() {
    let mut worst = [0.0f64; 4];
    for x in grid(1e-6, 700.0, 200) {
        // a = 1: the exponential distribution
        worst[0] = worst[0].max(ulps(gammaincc(1.0, x), libm::exp(-x)));
        worst[1] = worst[1].max(ulps(gammainc(1.0, x), -libm::expm1(-x)));
        // a = 1/2: P = erf(√x), Q = erfc(√x), with √x's rounding `s_lo`
        // corrected to first order (the rounded root alone moves erfc by
        // `x` ulps out here).
        let s = x.sqrt();
        let s_lo = libm::fma(s, -s, x) / (2.0 * s);
        let slope = std::f64::consts::FRAC_2_SQRT_PI * libm::exp(-x) * s_lo;
        worst[2] = worst[2].max(ulps(gammaincc(0.5, x), libm::erfc(s) - slope));
        worst[3] = worst[3].max(ulps(gammainc(0.5, x), libm::erf(s) + slope));
    }
    // The bounds are the measured worst, 4, 4, 34 and 5 ulps, the same on
    // every platform: the grid, the closed forms (the `libm` crate's, within
    // an ulp or two) and the functions call no platform library, and erf's
    // argument is corrected for its root's rounding only to first order.
    // The 34 is `Q(1/2, x)`'s own error at x = 1.8498212623808483 (against
    // 200-bit mpmath, the closed form there is exact); the platforms' grids
    // of `powf` and `powi` had missed that point on macOS and Linux (18
    // ulps on x86-64 Linux, 2026-11-23); Windows' grid measured 34.
    for (w, bound) in worst.iter().zip([4.0, 4.0, 34.0, 5.0]) {
        assert!(*w <= bound, "{w} ulps against {bound}");
    }
    // Integer a: Q(n, x) = e⁻ˣ Σ_{k<n} xᵏ/k!.
    for n in [2u32, 5, 12, 30] {
        for x in [0.5, 3.0, 11.0, 29.0, 60.0] {
            let mut term = 1.0;
            let mut sum = 1.0;
            for k in 1..n {
                term *= x / f64::from(k);
                sum += term;
            }
            let want = libm::exp(-x) * sum;
            let got = gammaincc(f64::from(n), x);
            assert!(
                (got - want).abs() <= 1e-13 * want,
                "Q({n}, {x}) {got} {want}"
            );
            assert!((gammainc(f64::from(n), x) + got - 1.0).abs() <= 2.0 * f64::EPSILON);
        }
    }
}

#[test]
fn the_incomplete_beta_meets_its_closed_forms() {
    let mut worst = [0.0f64; 3];
    for x in grid(1e-8, 1.0 - 1e-8, 150) {
        for a in [0.05, 0.5, 2.0, 37.5] {
            // b = 1: I = xᵃ
            worst[0] = worst[0].max(ulps(betainc(a, 1.0, x), libm::pow(x, a)));
            // a = 1: 1 − I = (1 − x)ᵇ
            // (1 − x)ᵇ, with `1 − x` exact from ½ up
            let comp = if x >= 0.5 {
                libm::pow(1.0 - x, a)
            } else {
                libm::exp(a * libm::log1p(-x))
            };
            worst[1] = worst[1].max(ulps(beta_inc_c(1.0, a, x), comp));
        }
        // a = b = ½: the arcsine law, I = (2/π) asin(√x), read in the
        // smaller tail (1 − I at √(1 − x), exact from ½ up) with the root's
        // rounding corrected to first order.
        let (v, got) = if x < 0.5 {
            (x, betainc(0.5, 0.5, x))
        } else {
            (1.0 - x, beta_inc_c(0.5, 0.5, x))
        };
        let s = v.sqrt();
        let s_lo = s.mul_add(-s, v) / (2.0 * s);
        let arcsine = 2.0 / std::f64::consts::PI * (libm::asin(s) + s_lo / (1.0 - v).sqrt());
        worst[2] = worst[2].max(ulps(got, arcsine));
    }
    // Measured worst 6, 29 and 6 ulps (x86-64 Linux, 2026-11-23), rounded
    // up; the second is the continued fraction's own rounding over its
    // terms at b = 37.5.
    for (w, bound) in worst.iter().zip([8.0, 32.0, 8.0]) {
        assert!(*w <= bound, "{w} ulps against {bound}");
    }
    // The symmetry I_x(a, b) = 1 − I_{1−x}(b, a), at the t's arguments.
    for nu in [2.05, 5.0, 30.0, 300.0] {
        // x and 1 − x both exact
        for x in [0.0078125, 0.25, 0.875, 0.9990234375] {
            let (l, r) = (
                betainc(nu / 2.0, 0.5, x),
                beta_inc_c(0.5, nu / 2.0, 1.0 - x),
            );
            assert!((l - r).abs() <= 1e-14 * l.max(1e-300), "{nu} {x}: {l} {r}");
        }
    }
}

#[test]
fn the_inverses_return_their_arguments() {
    for a in [1e-3, 0.02, 0.5, 1.0, 3.7, 50.0, 400.0] {
        for p in [1e-300, 1e-30, 1e-8, 0.01, 0.3, 0.5, 0.7, 0.99] {
            let x = gamma_p_inv(a, p);
            assert!(x.is_finite() && x >= 0.0, "P⁻¹({a}, {p}) = {x}");
            if x > 0.0 && x.is_normal() {
                let back = gammainc(a, x);
                assert!((back - p).abs() <= 1e-12 * p, "P({a}, P⁻¹) {back} vs {p}");
            }
            // For a small `a` the lower quantiles underflow: P(10⁻³, x) =
            // 0.3 at x ≈ 0.3¹⁰⁰⁰.
            let x = gamma_q_inv(a, p);
            assert!(x.is_finite() && x >= 0.0, "Q⁻¹({a}, {p}) = {x}");
            if x.is_normal() {
                let back = gammaincc(a, x);
                assert!((back - p).abs() <= 1e-12 * p, "Q({a}, Q⁻¹) {back} vs {p}");
            }
        }
    }
    for (a, b) in [
        (1.025, 0.5),
        (0.5, 1.025),
        (2.5, 0.5),
        (15.0, 0.5),
        (150.0, 0.5),
        (0.3, 7.0),
        (40.0, 60.0),
    ] {
        for p in [1e-200, 1e-12, 0.01, 0.3, 0.5, 0.8, 0.999] {
            // I⁻¹(½, b, 10⁻²⁰⁰) ≈ 10⁻⁴⁰⁰ underflows to 0
            let x = beta_inc_inv(a, b, p);
            assert!((0.0..=1.0).contains(&x), "I⁻¹({a}, {b}, {p}) = {x}");
            if x.is_normal() {
                let back = betainc(a, b, x);
                // Above ½ the root sits near 1 for a large `a`, where `x`
                // cannot hold `1 − x` to many digits: the documented call
                // for that tail is the swapped one, checked below.
                let tol = if p < 0.5 {
                    1e-12 * p
                } else {
                    1e-12 + 4.0 * f64::EPSILON * x * (b * a).sqrt() / (1.0 - x).max(1e-300).sqrt()
                };
                assert!((back - p).abs() <= tol, "I({a}, {b}, I⁻¹) {back} vs {p}");
            }
            // 1 − x = I⁻¹(b, a, 1 − p), with `1 − p` exact from ½ up
            if p >= 0.5 {
                let y = beta_inc_inv(b, a, 1.0 - p);
                let back = betainc(b, a, y);
                assert!(
                    (back - (1.0 - p)).abs() <= 1e-12 * (1.0 - p),
                    "{a} {b} {p}: {y}"
                );
            }
        }
    }
    for p in [1e-300, 1e-20, 0.001, 0.02425, 0.3, 0.5, 0.9, 1.0 - 1e-12] {
        let z = ndtri(p);
        let back = if p > 0.5 {
            1.0 - norm_cdf(-z)
        } else {
            norm_cdf(z)
        };
        // Φ's relative slope is about z², so z's rounding alone moves Φ by
        // z² · ε/2 relative.
        let tail = p.min(1.0 - p);
        let tol = 4.0 * f64::EPSILON * (1.0 + z * z) * tail;
        assert!((back - p).abs() <= tol, "{p}: {z} gives {back}");
        if 1.0 - (1.0 - p) == p {
            assert_eq!(ndtri(1.0 - p), -ndtri(p), "odd at {p}");
        }
    }
}

/// The edges: the limits the functions document, and no NaN anywhere in
/// the domains a fit reads (`a` in `[1/500, 500]`, `x` in `[0, ∞]`).
#[test]
fn the_edges_are_their_limits_and_the_domains_have_no_nan() {
    assert_eq!((gammainc(0.0, 1.0), gammaincc(0.0, 1.0)), (1.0, 0.0));
    assert_eq!((gammainc(2.0, 0.0), gammaincc(2.0, 0.0)), (0.0, 1.0));
    assert_eq!(
        (gammainc(2.0, f64::INFINITY), gammaincc(2.0, f64::INFINITY)),
        (1.0, 0.0)
    );
    assert!(gammainc(-1.0, 1.0).is_nan() && gammainc(1.0, -1.0).is_nan());
    assert!(gammainc(f64::NAN, 1.0).is_nan());
    assert_eq!(gammainc(1e-310, 2.0), 1.0);
    assert_eq!(gamma_p_inv(2.0, 0.0), 0.0);
    assert_eq!(gamma_p_inv(2.0, 1.0), f64::INFINITY);
    assert_eq!(gamma_q_inv(2.0, 0.0), f64::INFINITY);
    assert!(gamma_p_inv(0.0, 0.5).is_nan() && gamma_p_inv(1.0, 1.5).is_nan());
    assert_eq!((betainc(2.0, 3.0, 0.0), betainc(2.0, 3.0, 1.0)), (0.0, 1.0));
    assert_eq!(betainc(0.0, 3.0, 0.5), 1.0);
    assert_eq!(betainc(3.0, 0.0, 0.5), 0.0);
    assert!(betainc(0.0, 0.0, 0.5).is_nan() && betainc(1.0, 1.0, 1.5).is_nan());
    assert_eq!(
        (beta_inc_inv(2.0, 3.0, 0.0), beta_inc_inv(2.0, 3.0, 1.0)),
        (0.0, 1.0)
    );
    assert_eq!(ln_gamma(f64::INFINITY), f64::INFINITY);
    assert_eq!((ndtri(0.0), ndtri(1.0)), (f64::NEG_INFINITY, f64::INFINITY));
    for a in grid(1.0 / 500.0, 500.0, 80) {
        for x in grid(1e-300, 1e300, 120)
            .into_iter()
            .chain([0.0, f64::INFINITY])
        {
            let (p, q) = (gammainc(a, x), gammaincc(a, x));
            assert!(
                (0.0..=1.0).contains(&p) && (0.0..=1.0).contains(&q),
                "{a} {x}: {p} {q}"
            );
        }
        for b in [0.5, 1.0, 7.0, 150.0] {
            for x in grid(1e-300, 0.5, 60)
                .into_iter()
                .chain([0.0, 0.75, 0.999_999, 1.0])
            {
                let i = betainc(a, b, x);
                assert!((0.0..=1.0).contains(&i), "I({a}, {b}, {x}) = {i}");
            }
        }
        for p in [1e-300, 1e-10, 0.5, 1.0 - 1e-10] {
            assert!(!gamma_p_inv(a, p).is_nan(), "P⁻¹({a}, {p})");
            assert!(!gamma_q_inv(a, p).is_nan(), "Q⁻¹({a}, {p})");
            assert!(!beta_inc_inv(a, 0.5, p).is_nan(), "I⁻¹({a}, ½, {p})");
        }
    }
}

#[test]
fn ln_gammainc_is_finite_where_its_value_underflows() {
    // a = 150, x = 10⁻⁶: P ≈ 10⁻¹¹⁶², below the smallest double, so `gammainc`
    // reads 0. The log is −2677.346690537442 at 50 digits (mpmath).
    let got = super::ln_gammainc(150.0, 1e-6);
    assert!(got.is_finite(), "{got}");
    assert!(
        (got + 2677.346690537442).abs() <= 64.0 * f64::EPSILON * 2677.35,
        "{got}"
    );
    // Below the underflow's edge and well above it, both sides of `x = a + 1`
    // agree with the log of the direct value where that value is representable.
    for (a, x) in [(5.0, 0.5), (5.0, 3.0), (5.0, 5.9)] {
        let direct = super::gammainc(a, x).ln();
        assert!(
            (super::ln_gammainc(a, x) - direct).abs() <= 1e-13 * direct.abs().max(1.0),
            "a={a} x={x}"
        );
    }
    // Above `a + 1` the value is the direct one's log, to the bit.
    assert_eq!(
        super::ln_gammainc(5.0, 10.0).to_bits(),
        super::gammainc(5.0, 10.0).ln().to_bits()
    );
    assert_eq!(super::ln_gammainc(5.0, 0.0), f64::NEG_INFINITY);
    assert!(super::ln_gammainc(-1.0, 1.0).is_nan());
}

/// `scipy.special.gammainc` and `gammaincc` (scipy 1.18.1, 2026-12-05) at
/// shapes from `10⁹` to `10³⁰`, within a few `√a` of `x = a`: `(a, x, P,
/// Q)`. Each point lies in scipy's own asymptotic band (`a > 200`,
/// `|x − a|/a < 4.5/√a`), where scipy reads Temme's expansion; outside it
/// scipy's series is capped at 2,000 terms and is the wrong side to ask
/// (`P(10¹², 10¹² − 8·10⁶)` reads `1.0e-17` there, against `6.2e-16`).
/// At each, the series or the continued fraction once ran to its cap and
/// returned the partial sum (`P(10⁹, 10⁹) = 0.50078` and `Q = 0.49922`,
/// `P(10¹⁰, 10¹⁰) = 0.341`), or NaN at `a = x = 10¹⁶`.
const SCIPY_LARGE_A: [(f64, f64, f64, f64); 10] = [
    (1e9, 1e9, 0.5000042052208701, 0.4999957947791299),
    (1e10, 1e10, 0.5000013298076014, 0.4999986701923987),
    (1e12, 999999000000.0, 0.1586552539314168, 0.8413447460685831),
    (1e12, 1e12, 0.5000001329807602, 0.4999998670192399),
    (
        1e14,
        100000000000002.0,
        0.500000093086532,
        0.4999999069134679,
    ),
    (1e16, 1e16, 0.5000000013298076, 0.4999999986701924),
    (
        9007199254740992.0,
        9007199254740992.0,
        0.50000000140118,
        0.49999999859882,
    ),
    (
        1e20,
        9.999999997e19,
        0.0013498957613436266,
        0.9986501042386563,
    ),
    (1e30, 1e30, 0.5000000000000001, 0.4999999999999999),
    (
        1e11,
        99999300000.0,
        0.013428206229100802,
        0.9865717937708992,
    ),
];

#[test]
fn the_incomplete_gamma_at_a_large_shape_is_scipys() {
    for (a, x, p, q) in SCIPY_LARGE_A {
        let (gp, gq) = (gammainc(a, x), gammaincc(a, x));
        // The smaller of the two to 8 ulps (2 the most measured), the
        // larger to its own rounding as `1 −` the smaller.
        let (small, got, big, got_big) = if p < q {
            (p, gp, q, gq)
        } else {
            (q, gq, p, gp)
        };
        assert!(ulps(got, small) <= 8.0, "a {a} x {x}: {got} vs {small}");
        assert!(
            (got_big - big).abs() <= 2.0 * f64::EPSILON,
            "a {a} x {x}: {got_big} vs {big}"
        );
    }
    // Where the continued fraction converges at such a shape (a few `√a`
    // above `a`), it reads the prefix `xᵃ e⁻ˣ/Γ(a)` from `a (ln(1 + t) −
    // t)`, once `log1p(t) − t`, whose rounding `a` made about `|x − a|`
    // ulps, and its first denominator from `x + 1 − a`, whose 1 `x + 1`
    // loses from `2⁵³`: 7.8e-12 off scipy at `(3·10⁹, 3·10⁹ + 10⁵)`, 5.8e-7 at
    // `(10²⁰, 10²⁰ + 3·10¹⁰)`. Now within 8 ulps (5 the most measured).
    for (a, x, want) in [
        (3e9, 3000100000.0, 0.033945647409080446),
        (1e20, 1.0000000003e20, 0.0013498957637072765),
    ] {
        let q = gammaincc(a, x);
        assert!(ulps(q, want) <= 8.0, "{a} {x}: {q}");
    }
}

/// 45-digit mpmath (the defining series, `P = xᵃ e⁻ˣ/Γ(a+1) Σ xⁿ/((a+1)…(a+n))`
/// summed to `10⁻⁴²`; `Q = 1 − P` at that precision), `(a, x, the smaller of
/// P and Q)`, at `x = a + k√a`, `k` in `−6, −0.3, 0, 2.5, 6`: shapes the
/// series and the fraction still converge at (at most about 90,000 terms).
const MPMATH_MID_A: [(f64, f64, f64); 20] = [
    (300000.0, 296713.664654969, 8.643560486089173e-10),
    (300000.0, 299835.6832327485, 0.3822998150475686),
    (300000.0, 300000.0, 0.4997572114553724),
    (300000.0, 301369.30639376293, 0.006265718974950734),
    (300000.0, 303286.335345031, 1.1236740857196076e-09),
    (1000000.0, 994000.0, 9.178900262302024e-10),
    (1000000.0, 999700.0, 0.3822042718895688),
    (1000000.0, 1000000.0, 0.4998670192391274),
    (1000000.0, 1002500.0, 0.0062403548610883075),
    (1000000.0, 1006000.0, 1.0597397352843812e-09),
    (25000000.0, 24970000.0, 9.724993417602576e-10),
    (25000000.0, 24998500.0, 0.3821117155961194),
    (25000000.0, 25000000.0, 0.49997340384796735),
    (25000000.0, 25012500.0, 0.0062158008330523784),
    (25000000.0, 25030000.0, 1.0008540945591697e-09),
    (100000000.0, 99940000.0, 9.795213436473598e-10),
    (100000000.0, 99997000.0, 0.38210014663918174),
    (100000000.0, 100000000.0, 0.49998670192398587),
    (100000000.0, 100025000.0, 0.006212732928942357),
    (100000000.0, 100060000.0, 9.936984827342553e-10),
];

/// The expansion against 45-digit mpmath where the series and the fraction
/// also converge, to a few ulps beyond its own rounding (`y = a η²/2`, 18 at
/// `k = 6`, carries two roundings of `s = (x − a)/a` doubled by the square,
/// which `exp(−y)` and `erfc(√y)` each turn into `2y` ulps); and the series and
/// the fraction there within their own rounding, up to an ulp a term (about
/// `9√a` terms), so the expansion reads, where they cannot converge, the
/// value they would have given. Measured: the expansion at most 51 ulps (at
/// `y = 18`), the series and the fraction 1,034 (`a = x = 10⁸`, the series'
/// own rounding over its 74,000 terms); its prefix once added about `|x −
/// a|` ulps, 14,000 at `a = 10⁸`, `x = a − 6√a`.
#[test]
fn the_expansion_is_mpmaths_where_the_series_and_the_fraction_converge() {
    for (a, x, want) in MPMATH_MID_A {
        let y = a * (x / a - 1.0 - libm::log(x / a));
        let (tp, tq) = super::gamma::temme_pq(a, x);
        let (p, q) = super::gamma::gamma_pq(a, x);
        let (t, old) = if x < a { (tp, p) } else { (tq, q) };
        assert!(ulps(t, want) <= 8.0 + 4.0 * y, "a {a} x {x}: {t} vs {want}");
        assert!(
            ulps(old, want) <= 8.0 + 4.0 * y + 9.0 * libm::sqrt(a),
            "a {a} x {x}: {old} vs {want}"
        );
    }
}

/// The expansion reads only its documented domain, `|η| <= 0.3` with its
/// four terms in `1/a` enough, and is NaN outside it: never a truncated sum.
#[test]
fn the_expansion_is_nan_outside_its_domain() {
    // a = 100: the fourth term in 1/a is still above the sum's rounding.
    assert!(super::gamma::temme_pq(100.0, 100.0).0.is_nan());
    // x = 2a: |η| = 0.62.
    assert!(super::gamma::temme_pq(1e10, 2e10).1.is_nan());
    assert!(!super::gamma::temme_pq(1e10, 1e10).1.is_nan());
}

/// `ln(xᵃ e⁻ˣ/Γ(a))`, `a ln x − x − ln Γ(a)` at 60 digits (mpmath), `(a, x,
/// value)`. From `a = 20` it is `a (ln(1 + t) − t) + ½ ln a − ln √(2π) −
/// S(a)`, `t = (x − a)/a`, and `ln(1 + t) − t` was `log1p(t) − t`, whose
/// rounding of `|t|` ulps `a` turned into about `|x − a|` ulps of the
/// logarithm: 1.3·10⁻¹¹ at `(10⁸, 10⁸ − 6·10⁴)`, 0.6 at `(10³⁰, 10³⁰ + 8·10¹⁵)`
/// (an 86% error in `Q`).
const MPMATH_LN_PREFIX: [(f64, f64, f64); 10] = [
    (1e8, 99940000.0, -9.715801403617801),
    (1e8, 100025000.0, 5.166922573634787),
    (300000.0, 296713.664654969, -12.745712899829405),
    (1e16, 1.00000003e16, 13.00174230074769),
    (1e20, 1.0000000003e20, 17.606910861635654),
    (1e30, 1.000000000000008e30, 1.4433003606005812),
    (25.0, 31.3, 0.0057230405403689835),
    (500.0, 450.0, -0.49205897955117195),
    (170.5, 200.25, -0.6783248299907741),
    (1000.0, 1100.0, -2.1549644227192997),
];

/// The prefix's logarithm to its own condition: `t`'s rounding, doubled by
/// the square in `a (ln(1 + t) − t) ≈ −(x − a)²/(2a)`, and a few roundings
/// of the sum.
#[test]
fn the_prefix_keeps_its_digits_near_x_equal_a() {
    for (a, x, want) in MPMATH_LN_PREFIX {
        let got = super::gamma::ln_prefix(a, x);
        let y = (x - a) * (x - a) / a;
        let tol = 8.0 * f64::EPSILON * (1.0 + 2.0 * want.abs() + y);
        assert!((got - want).abs() <= tol, "a {a} x {x}: {got} vs {want}");
    }
}

/// Past `a = 2⁵³` `a + n` rounds to `a`, so below `x = a + 1` the series'
/// terms fall by `x/a` alone, here `1 − 10⁻¹²`: some `4·10¹³` terms, which the
/// loop once ran without a cap. It now stops at its cap with NaN.
#[test]
fn ln_gammainc_stops_at_its_cap() {
    let a = libm::ldexp(1.0, 55);
    let x = a * (1.0 - 1e-12);
    assert!(x < a + 1.0);
    let t = std::time::Instant::now();
    assert!(super::ln_gammainc(a, x).is_nan());
    assert!(t.elapsed().as_secs_f64() < 10.0);
    // Where the series converges within the cap, as it was.
    assert!(super::ln_gammainc(1e6, 1e6 - 3e3).is_finite());
}

/// `(a, b, x, I_x(a, b), 1 − I_x(a, b))` where `xᵃ (1 − x)ᵇ` is below the
/// least normal double and `1/B(a, b)` brings the density back into the
/// doubles, but for the last two, where it is a normal double. By mpmath's
/// `₂F₁` at 60 digits, the same to 40 of them at 120.
const MPMATH_BETAINC: [(f64, f64, f64, f64, f64); 10] = [
    (500.0, 500.0, 0.35, 1.380_699_440_957_540_2e-22, 1.0),
    (374.0, 512.0, 0.695, 1.0, 1.876_142_464_691_002e-63),
    (740.0, 362.0, 0.528, 2.024_056_542_900_136_5e-22, 1.0),
    (202.0, 1337.0, 0.333, 1.0, 2.889_487_188_781_458e-74),
    (400.0, 400.0, 0.168, 2.105_799_413_833_484_3e-103, 1.0),
    (400.0, 400.0, 0.832, 1.0, 2.105_799_413_833_595_5e-103),
    (1500.0, 1500.0, 0.4, 9.219_927_870_319_257e-29, 1.0),
    (512.0, 374.0, 0.305, 1.876_142_464_690_882_8e-63, 1.0),
    (300.0, 300.0, 0.3, 7.756_589_277_996_82e-25, 1.0),
    (200.0, 5.0, 0.1, 4.606_735_190_500_051e-193, 1.0),
];

/// Shapes of some hundreds, far in either tail: the first four lost their
/// digits, up to a fifth of the value, with both powers normal doubles and
/// their product not.
#[test]
fn the_incomplete_beta_keeps_its_digits_where_its_powers_underflow() {
    let near = |got: f64, want: f64| (got - want).abs() <= 2e-12 * want;
    for (a, b, x, lower, upper) in MPMATH_BETAINC {
        let what = format!("{a} {b} {x}");
        let (i, c) = (betainc(a, b, x), beta_inc_c(a, b, x));
        assert!(near(i, lower) && near(c, upper), "{what}: {i:e} {c:e}");
        assert_eq!(BetaPair::new(a, b).pair(x), (i, c), "{what}");
        let y = 1.0 - x;
        let xy = super::beta::beta_inc_xy(a, b, x, y);
        assert!(near(xy, lower), "{what}: {xy:e}");
        // `y` is `1 − x` to the bit from one half up; under it the rounding
        // of the difference is read `b` times over.
        let yx = super::beta::beta_inc_xy(b, a, y, x);
        assert!(
            (yx - upper).abs() <= 1e-12 * upper * a.max(b),
            "{what}: {yx:e}"
        );
    }
}
