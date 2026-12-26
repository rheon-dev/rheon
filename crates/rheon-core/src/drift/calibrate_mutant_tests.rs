//! The calibrations held to the definitions they solve: `erfcx` to its
//! asymptotic series, the capped half-normal's log moment generating function
//! to a quadrature of it, the Wald root to the zero of that quadrature, and
//! CUSUM's threshold to Siegmund's run length.

use super::*;

/// `E[min(|Z|, c)^k e^(θ (min(|Z|, c) - c))]` for `Z ~ N(0, 1)`: the integral
/// of `2 φ(z)` below `c`, by Simpson's rule over the part that weighs, and the
/// mass past `c` at `c`.
fn half_normal_moment(theta: f64, c: f64, power: i32) -> f64 {
    let lo = if theta > 0.0 {
        (c - 60.0 / theta).max(0.0)
    } else {
        0.0
    };
    let n = 40_000;
    let h = (c - lo) / n as f64;
    let f = |z: f64| {
        2.0 * (-0.5 * z * z).exp() / (2.0 * PI).sqrt() * (theta * (z - c)).exp() * z.powi(power)
    };
    let mut s = f(lo) + f(c);
    for i in 1..n {
        s += f(lo + i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
    }
    s * h / 3.0 + libm::erfc(c / SQRT_2) * c.powi(power)
}

/// `ln E[e^(θ min(|Z|, c))]`.
fn log_mgf(theta: f64, c: f64) -> f64 {
    if c.is_infinite() {
        0.5 * theta * theta + libm::erfc(-theta / SQRT_2).ln()
    } else {
        theta * c + half_normal_moment(theta, c, 0).ln()
    }
}

/// `E[min(|Z|, c)]`: the moment of power 1 at `θ = 0`.
fn capped_mean(c: f64) -> f64 {
    if c.is_infinite() {
        (2.0 / PI).sqrt()
    } else {
        half_normal_moment(0.0, c, 1)
    }
}

/// The positive zero of `ln E[e^(θ min)] - θ (mean + δ)`, by bisection.
fn root_by_definition(c: f64, delta: f64) -> f64 {
    let mu = capped_mean(c);
    let g = |t: f64| log_mgf(t, c) - t * (mu + delta);
    let (mut lo, mut hi) = (1e-3, 1.0);
    while g(lo) >= 0.0 {
        lo *= 0.5;
    }
    while g(hi) < 0.0 {
        hi *= 2.0;
    }
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if g(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn kswin_takes_no_more_than_two_rows_for_a_level_or_effect_out_of_range() {
    for (alpha, d) in [
        (f64::NAN, 0.32),
        (f64::INFINITY, 0.32),
        (0.0, 0.32),
        (-1.0, 0.32),
        (1.0, 0.32),
        (1e-4, f64::NAN),
        (1e-4, f64::INFINITY),
        (1e-4, 0.0),
        (1e-4, -0.32),
        (1e-4, 1.0),
    ] {
        assert_eq!(kswin_stat_size(alpha, d), 2, "{alpha} {d}");
    }
}

/// `erfcx(x) = 1/(√π x) Σ (-1)^n (2n-1)!! / (2x²)^n` for large `x`: past the
/// seam at 20 the series is exact to the last bits.
#[test]
fn erfcx_past_the_seam_follows_its_asymptotic_series() {
    for x in [20.5, 25.0, 40.0, 100.0, 1e4, 9.9e7, 1e8, 1.5e8, 1e9, 1e300] {
        let q = 1.0 / (2.0 * x * x);
        let (mut term, mut sum) = (1.0, 1.0);
        for n in 1..=8 {
            term *= -(2.0 * n as f64 - 1.0) * q;
            sum += term;
        }
        let want = sum / (PI.sqrt() * x);
        let got = erfcx_portable(x);
        assert!((got / want - 1.0).abs() < 1e-14, "x = {x}: {got} {want}");
    }
}

/// The log moment generating function, both sides of `θ = c`, to a
/// quadrature of the expectation.
#[test]
fn the_log_mgf_is_the_log_of_the_expectation() {
    let mut above = 0;
    for &c in &[0.2, 0.5, 1.0, 2.0, 4.0] {
        for &theta in &[0.05, 0.3, 0.9, 1.5, 2.5, 4.0, 6.0, 12.0] {
            let delta = 0.25;
            let mu = capped_mean(c);
            let got = page_hinkley_log_mgf_shifted(theta, c, delta, mu);
            let want = log_mgf(theta, c) - theta * (mu + delta);
            assert!(
                (got - want).abs() < 1e-9 * (1.0 + theta * c),
                "c {c} theta {theta}: {got} {want}"
            );
            above += usize::from(theta > c);
        }
    }
    assert!(above > 15, "{above}");
}

#[test]
fn the_wald_root_is_the_zero_of_the_log_mgf() {
    let mu4 = capped_mean(4.0);
    // Roots below 1, between 1 and 2, past 2, and near the cap's limit,
    // where they run to hundreds.
    for &(c, delta) in &[
        (4.0, 0.1),
        (4.0, 0.3),
        (4.0, 0.5),
        (4.0, 1.0),
        (4.0, 2.0),
        (2.0, 0.6),
        (0.5, 0.075),
        (1.5, 0.3),
        (4.0, 4.0 - mu4 - 0.05),
        (4.0, 4.0 - mu4 - 0.01),
        (f64::INFINITY, 0.5),
        (f64::INFINITY, 3.0),
    ] {
        let want = root_by_definition(c, delta);
        let got = page_hinkley_wald_exponent(c, delta).expect("a root");
        assert!(
            (got / want - 1.0).abs() < 1e-7,
            "c {c} delta {delta}: {got} {want}"
        );
    }
}

#[test]
fn there_is_no_root_where_no_increment_can_be_positive() {
    let mu = capped_mean(1.0);
    for (c, delta) in [
        (1.0, 0.5),
        (1.0, 1.0 - mu + 1e-6),
        (4.0, 3.5),
        (4.0, 100.0),
        (-3.0, 0.5),
        (-1.0, 0.5),
        (0.0, 0.5),
        (f64::NAN, 0.5),
        (4.0, 0.0),
        (4.0, -0.5),
        (4.0, f64::NAN),
        (4.0, f64::INFINITY),
    ] {
        assert_eq!(page_hinkley_wald_exponent(c, delta), None, "{c} {delta}");
    }
}

/// The threshold is `(ln(1/r) - ln C₀) / θ*`, only where that is above 0.
#[test]
fn a_page_hinkley_threshold_is_above_zero_or_none() {
    let r0 = 1.0 / PAGE_HINKLEY_NO_DECAY_C0;
    for bits in r0.to_bits() - 64..r0.to_bits() + 64 {
        let r = f64::from_bits(bits);
        let h = page_hinkley_threshold(r, 0.5, 4.0);
        assert!(h.is_none_or(|h| h > 0.0), "{r}: {h:?}");
    }
    for r in [0.0, -1.0, 1.0, 2.0, f64::NAN, f64::INFINITY] {
        assert_eq!(page_hinkley_threshold(r, 0.5, 4.0), None, "{r}");
    }
}

/// Siegmund's two-sided run length at `b = h + 1.166`, `(e^x - x - 1)/(4δ²)`
/// with `x = 2δb`, by its series where `x` is small.
fn ln_run_length(delta: f64, b: f64) -> f64 {
    let x = 2.0 * delta * b;
    if x < 0.5 {
        let (mut term, mut sum) = (1.0, 1.0);
        for n in 1..30 {
            term *= x / (n as f64 + 2.0);
            sum += term;
        }
        (0.5 * b * b * sum).ln()
    } else if x > 36.0 {
        x - (4.0 * delta * delta).ln()
    } else {
        ((x.exp_m1() - x) / (4.0 * delta * delta)).ln()
    }
}

fn check_cusum(rate: f64, delta: f64, tol: f64) {
    let h = cusum_threshold(rate, delta).unwrap_or_else(|| panic!("{rate} {delta}"));
    let b = h + SIEGMUND_OVERSHOOT;
    let err = if delta == 0.0 {
        (0.5 * b * b * rate - 1.0).abs()
    } else {
        (ln_run_length(delta, b) + rate.ln()).abs()
    };
    assert!(err < tol, "rate {rate} delta {delta}: {err}");
}

/// Every regime: the run length of the threshold found is `1/r`.
#[test]
fn a_cusum_threshold_gives_the_run_length_asked() {
    for &(rate, delta) in &[
        (1e-4, 0.5),
        (1e-4, 0.01),
        (1e-4, 2.0),
        (1e-4, 0.0),
        (1e-30, 0.5),
        (1e-30, 3.0),
        (1e-300, 0.25),
        (1e-320, 0.5),
    ] {
        check_cusum(rate, delta, 1e-12);
    }
}

/// Below `ln(4δ²/r) = -14` the root is taken from the series of the run
/// length, at its largest `x`, where the last terms still weigh.
#[test]
fn a_cusum_threshold_near_zero_slack_is_exact_to_the_last_bits() {
    for &(rate, delta) in &[
        (0.1, 1.43e-4),
        (0.1, 1e-5),
        (0.01, 4.5e-5),
        (1e-4, 4.5e-6),
        (1e-4, 1e-12),
        (1e-6, 4.5e-7),
    ] {
        check_cusum(rate, delta, 1e-14);
    }
}

#[test]
fn a_cusum_threshold_is_refused_outside_its_domain_and_never_below_zero() {
    for (rate, delta) in [
        (1.0, 0.0),
        (1.0, 0.01),
        (0.0, 0.5),
        (-1.0, 0.5),
        (f64::NAN, 0.5),
        (f64::INFINITY, 0.5),
        (1e-4, -0.5),
        (1e-4, f64::NAN),
        (1e-4, f64::INFINITY),
        (0.99, 0.5),
    ] {
        assert_eq!(cusum_threshold(rate, delta), None, "{rate} {delta}");
    }
    // The rate at which the threshold crosses 0, for `δ = 1`: every answer
    // near it is above 0 or none.
    let at = (ln_run_length(1.0, SIEGMUND_OVERSHOOT)).exp().recip();
    for bits in at.to_bits() - 400..at.to_bits() + 400 {
        let h = cusum_threshold(f64::from_bits(bits), 1.0);
        assert!(h.is_none_or(|h| h > 0.0), "{h:?}");
    }
}

/// A cap below `mu_c + delta` has no root: at a tiny cap the function's
/// rounding is past its value, and a search would find a false one.
#[test]
fn a_cap_below_the_tolerance_has_no_root_however_small() {
    assert_eq!(
        page_hinkley_wald_exponent(1e-9, 1.0039894238519427e-16),
        None
    );
}

/// PLAN 1002: roots near the upper boundary `cap - mu_c` (even past `1e12`)
/// are found accurately instead of returning `None`; only genuine overflow
/// past `f64::MAX` returns `None`.
#[test]
fn large_roots_near_cap_boundary_are_found() {
    // 200-digit mpmath ground truth:
    // (0.5623413251903491, 0.12293434076065021) -> 5.553177666105223e11
    // (1.0, 0.3687463803720072) -> 2.295504027358007e12
    for &(c, delta, want, tol) in &[
        (
            0.562_341_325_190_349_1,
            0.122_934_340_760_650_21,
            5.553_177_666_105_223e11,
            1e-4,
        ),
        (1.0, 0.368_746_380_372_007_2, 2.295_504_027_358_007e12, 1e-4),
        (4.0, 3.202_129_728_713_992, 9.666_882_628_098_564e9, 1e-6),
        (1e-9, 3.98e-19, 8.457_579_761_432_189e11, 1e-12),
    ] {
        let got = page_hinkley_wald_exponent(c, delta)
            .unwrap_or_else(|| panic!("expected large root for c={c} delta={delta}"));
        assert!(
            (got / want - 1.0).abs() < tol,
            "c={c} delta={delta}: got {got:e} want {want:e}"
        );
    }
    // Uncapped with huge delta: overflows `f64::MAX` -> None; exact `f64::MAX` root -> Some.
    assert_eq!(page_hinkley_wald_exponent(f64::INFINITY, 1e308), None);
    let mu_inf = page_hinkley_capped_mean(f64::INFINITY);
    assert_eq!(
        page_hinkley_wald_exponent(f64::INFINITY, 0.5 * f64::MAX - mu_inf),
        Some(f64::MAX)
    );
}

/// PLAN 1058: small `delta` (down to `1e-80`) and tiny `cap` are free of
/// catastrophic cancellation, matching 200-digit mpmath ground truth and the
/// exact small-delta asymptotic `2 * delta / Var(min(|Z|, cap))` across
/// finite and infinite caps, and smooth across all internal seams.
#[test]
fn small_delta_and_seam_roots_are_cancellation_free() {
    for &(c, delta, want, tol) in &[
        (4.0, 1e-4, 5.504_752_131_158_537e-4, 1e-13),
        (4.0, 1e-8, 5.505_356_927_578_406e-8, 1e-13),
        (4.0, 1e-10, 5.505_356_987_468_13e-10, 1e-13),
        (4.0, 1e-12, 5.505_356_988_067_027e-12, 1e-13),
        (4.0, 1e-50, 5.505_356_988_073_076e-50, 1e-13),
        (4.0, 1e-200, 5.505_356_988_073_076e-200, 1e-13),
        (0.700_794_5, 2.085_497_5e-9, 7.736_489_510_336_362e-8, 1e-13),
        (f64::INFINITY, 1e-4, 5.503_271_064_397_74e-4, 1e-13),
        (f64::INFINITY, 1e-10, 5.503_876_787_162_405e-10, 1e-13),
        (f64::INFINITY, 1e-50, 5.503_876_787_768_217e-50, 1e-13),
        (f64::INFINITY, 50.0, 1.015_821_220_906_854e2, 1e-13),
        (1e-5, 1e-11, 9.354_467_415_378_586e4, 1e-13),
        (1e-9, 1e-19, 9.354_418_325_776_219e8, 1e-13),
        (1e-9, 1e-30, 7.519_884_828_407_138e-3, 1e-13),
        // Tiny cap below 1e-103 where unnormalized O(cap^3) q_finite underflowed:
        (1e-110, 1e-230, 7.519_884_825_306_718e100, 1e-13),
        (1e-150, 1e-310, 7.519_884_825_306_718e140, 1e-12),
        (50.0, 1e-10, 5.503_876_787_162_405e-10, 1e-13),
        (50.0, 49.0, 6.205_018_899_525_793e3, 1e-12),
        (1e200, 1e-6, 5.503_870_729_648_774e-6, 1e-13),
        // Across the theta * min(cap, 10) == 1.0 and theta == 0.25 seams:
        (4.0, 0.045, 2.362_617_892_124_037e-1, 1e-13),
        (4.0, 0.05, 2.611_948_665_524_124e-1, 1e-13),
        (0.5, 0.05, 6.827_816_772_716_187e0, 1e-13),
    ] {
        let got = page_hinkley_wald_exponent(c, delta)
            .unwrap_or_else(|| panic!("expected root for c={c} delta={delta}"));
        assert!(
            (got / want - 1.0).abs() < tol,
            "c={c} delta={delta}: got {got:.15e} want {want:.15e} rel={:.2e}",
            (got / want - 1.0).abs()
        );
    }
    // Helper direct tests against 60-digit mpmath ground truth, killing every
    // operator mutant across `psi`, `cap_minus_mu`, `q_inf`, `q_finite`, and
    // all branches of `page_hinkley_log_mgf_over_theta`.
    for &(u, want) in &[
        (0.0, 0.5),
        (1e-12, 0.5 + 1e-12 / 6.0),
        (0.5, 0.594_885_082_800_512_6),
        (-0.5, 0.426_122_638_850_533_7),
        (0.8, 0.664_907_700_769_480_6),
        (-0.8, 0.389_576_506_433_158_7),
    ] {
        let got = psi(u);
        assert!((got - want).abs() < 1e-14, "psi({u}): {got} vs {want}");
    }
    for &(c, want) in &[
        (1e-9, 3.989_422_804_014_327e-19),
        (0.5, 0.097_708_553_999_746_7),
        (1.0, 0.368_746_380_372_507_24),
        (1.5, 0.760_729_026_722_343_9),
        (4.0, 3.202_129_729_713_999_5),
    ] {
        let got = cap_minus_mu(c);
        assert!(
            (got / want - 1.0).abs() < 1e-14,
            "cap_minus_mu({c}): {got:.16e} vs {want:.16e}"
        );
    }
    let qi = q_inf(0.25);
    assert!(
        (qi - 0.191_071_439_196_776_6).abs() < 1e-14,
        "q_inf(0.25)={qi}"
    );
    // Exact zero inside the smooth `theta <= 0.25` branch: pins `g(mid) < 0.0` vs `<= 0.0`.
    assert_eq!(
        page_hinkley_wald_exponent(f64::INFINITY, 0.125 * q_inf(0.125)),
        Some(0.125)
    );
    for &(tb, c, want) in &[
        (0.0_f64, 1e-9_f64, 0.132_980_760_054_233_42),
        (1e-10, 1e-110, 0.132_980_760_130_486_37),
        (0.25, 0.5, 0.090_229_883_090_585_9),
        (1.0, 4.0, 0.003_002_190_391_378_407_6),
    ] {
        let b = c.min(10.0);
        let mu = page_hinkley_capped_mean(c);
        let cmm = cap_minus_mu(c);
        let got = q_finite_scaled(tb, b, c, mu, cmm);
        assert!(
            (got / want - 1.0).abs() < 1e-13,
            "q_finite_scaled({tb}, {c}): {got:.16e} vs {want:.16e}"
        );
    }
    // Moderate `theta > cap` across both `cap <= 1.0` and `cap > 1.0` (including
    // `cap = 40.0` where the `cap <= 1.0` form would underflow to `-inf`).
    for &(theta, c, delta, want) in &[
        (1.5, 0.8, 0.05, -0.000_404_628_717_610_841_35),
        (2.5, 2.0, 0.2, 0.227_554_291_056_126_3),
        (45.0, 40.0, 0.5, 20.885_448_687_729_99),
    ] {
        let mu = page_hinkley_capped_mean(c);
        let cmm = cap_minus_mu(c);
        let got = page_hinkley_log_mgf_over_theta(theta, c, delta, mu, cmm);
        assert!(
            (got - want).abs() < 1e-13 * (1.0 + want.abs()),
            "g({theta}, {c}, {delta}): {got:.16e} vs {want:.16e}"
        );
    }
    // Smoothness of `page_hinkley_log_mgf_over_theta` across theta = 0.25 (inf)
    // and across theta * min(cap, 10) = 1.0.
    let mu_inf = page_hinkley_capped_mean(f64::INFINITY);
    let g_lo = page_hinkley_log_mgf_over_theta(0.25, f64::INFINITY, 0.01, mu_inf, f64::INFINITY);
    let g_hi =
        page_hinkley_log_mgf_over_theta(0.25 + 1e-12, f64::INFINITY, 0.01, mu_inf, f64::INFINITY);
    assert!((g_lo - g_hi).abs() < 1e-11, "inf seam: {g_lo} vs {g_hi}");
    let mu4 = page_hinkley_capped_mean(4.0);
    let cm4 = cap_minus_mu(4.0);
    let s_lo = page_hinkley_log_mgf_over_theta(0.25, 4.0, 0.01, mu4, cm4);
    let s_hi = page_hinkley_log_mgf_over_theta(0.25 + 1e-12, 4.0, 0.01, mu4, cm4);
    assert!((s_lo - s_hi).abs() < 1e-11, "cap=4 seam: {s_lo} vs {s_hi}");
}

/// A rate that is no rate is refused at a `delta` so small that an answer
/// built from it would look like one.
#[test]
fn a_rate_below_zero_is_refused_at_a_tiny_delta() {
    for rate in [-0.5, f64::NAN] {
        assert_eq!(cusum_threshold(rate, 1e-25), None, "{rate}");
    }
}
