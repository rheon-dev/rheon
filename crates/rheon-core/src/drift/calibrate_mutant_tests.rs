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

/// The search gives up once its doubling from 1 passes `1e12`.
#[test]
fn the_root_search_gives_up_past_the_largest_bracket() {
    for (c, delta) in [
        (0.5623413251903491, 0.12293434076065021),
        (1.0, 0.3687463803720072),
    ] {
        assert_eq!(page_hinkley_wald_exponent(c, delta), None, "{c} {delta}");
    }
}

/// A rate that is no rate is refused at a `delta` so small that an answer
/// built from it would look like one.
#[test]
fn a_rate_below_zero_is_refused_at_a_tiny_delta() {
    for rate in [-0.5, f64::NAN] {
        assert_eq!(cusum_threshold(rate, 1e-25), None, "{rate}");
    }
}
