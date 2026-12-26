//! False-alarm calibration for drift detectors on a unit-scale Gaussian stream.
//!
//! Each detector's default false-alarm target is [`DEFAULT_DRIFT_FALSE_ALARM_RATE`]
//! (`1e-4` per row on a unit-scale Gaussian stream), except Page-Hinkley's
//! default threshold [`DEFAULT_PAGE_HINKLEY_THRESHOLD`] (`8.0`) with Huber
//! increment cap [`DEFAULT_PAGE_HINKLEY_CAP`] (`4.0`), which trades a lower
//! Gaussian null rate (`~4e-8` per row) to keep heavy-tailed `t(3)` streams
//! near `1e-5` per row while preserving detection power.
//!
//! When a caller sets `false_alarm_rate` explicitly:
//! - **Page-Hinkley** solves for the unique positive Wald root `θ*(c, δ)` of
//!   the capped half-normal increment `min(|Z|, c) - E[min(|Z|, c)] - δ` and
//!   sets `threshold = (ln(1 / r) - ln(C_0)) / θ*(c, δ)` with the no-decay
//!   boundary constant `C_0 = 5.56` measured at unit step size.
//! - **CUSUM** inverts Siegmund's two-sided Gaussian average run length
//!   `ARL_2(k, h) = (exp(2 k b) - 2 k b - 1) / (4 k^2)` with `b = h + 1.166`
//!   (and its smooth limit `b^2 / 2` as `k -> 0`).
//! - **KSWIN** sets `alpha = false_alarm_rate` directly (distribution-free by
//!   ranks).
//! - **ADWIN** sets `delta = false_alarm_rate` directly.
//!
//! Calls `libm` only at setup when calibrating a detector from
//! `false_alarm_rate`, never per row (costing nothing on the per-row path).
//!
//! Every function here uses `libm` so derived thresholds are bit-identical
//! across platforms.

use core::f64::consts::{PI, SQRT_2};

/// Common per-row Gaussian false-alarm target across drift detectors (`1e-4`).
pub const DEFAULT_DRIFT_FALSE_ALARM_RATE: f64 = 1e-4;

/// Default Huber increment cap for Page-Hinkley (`min(|r| / sigma, 4.0)`).
pub const DEFAULT_PAGE_HINKLEY_CAP: f64 = 4.0;

/// Default Page-Hinkley tolerance (`0.5` residual standard deviations) paired
/// with [`DEFAULT_PAGE_HINKLEY_CAP`] and [`DEFAULT_PAGE_HINKLEY_THRESHOLD`].
pub const DEFAULT_PAGE_HINKLEY_DELTA: f64 = 0.5;

/// Default Page-Hinkley threshold paired with [`DEFAULT_PAGE_HINKLEY_CAP`] and
/// [`DEFAULT_PAGE_HINKLEY_DELTA`].
pub const DEFAULT_PAGE_HINKLEY_THRESHOLD: f64 = 8.0;

/// Default minimum detectable two-sample KS distance for KSWIN (`0.32`, the
/// population distance on `|N(0, 1)|` when the standard deviation doubles).
pub const DEFAULT_KSWIN_MIN_EFFECT_SIZE: f64 = 0.32;

/// Theorem-derived KSWIN sample size `r = ceil(ln(2 / alpha) / D^2)` (clamped
/// to at least 2) so the two-sample KS test at level `alpha` reliably resolves
/// a distribution shift of KS distance `min_effect_size = D`.
///
/// Uses `libm` so derived sizes are bit-identical across platforms.
pub fn kswin_stat_size(alpha: f64, min_effect_size: f64) -> usize {
    if !alpha.is_finite()
        || alpha <= 0.0
        || alpha >= 1.0
        || !min_effect_size.is_finite()
        || min_effect_size <= 0.0
        || min_effect_size >= 1.0
    {
        return 2;
    }
    let raw = libm::ceil(libm::log(2.0 / alpha) / (min_effect_size * min_effect_size));
    if !raw.is_finite() || raw >= usize::MAX as f64 {
        usize::MAX
    } else {
        (raw as usize).max(2)
    }
}

/// Default KSWIN ring length for sample size `stat_size`: `3 * stat_size`
/// (giving `2 * stat_size` older rows to draw from without replacement).
pub fn kswin_window_size(stat_size: usize) -> usize {
    stat_size.saturating_mul(3)
}

/// Boundary prefactor `C_0` in `P(flag per row) ≈ exp(-θ* * threshold) / C_0`
/// for uncensored/capped Page-Hinkley at unit clock steps without decay.
pub const PAGE_HINKLEY_NO_DECAY_C0: f64 = 5.56;

/// Siegmund's overshoot constant `2 * 0.583` in `b = h + 1.166`.
const SIEGMUND_OVERSHOOT: f64 = 1.166;

/// Scaled complementary error function `erfcx(x) = exp(x^2) * erfc(x)` for
/// `x >= 0`, free of overflow/underflow for all non-negative `x`.
fn erfcx_portable(x: f64) -> f64 {
    debug_assert!(x >= 0.0);
    if x.is_infinite() {
        return 0.0;
    }
    if x <= 20.0 {
        libm::exp(x * x) * libm::erfc(x)
    } else if x > 1e8 {
        1.0 / (libm::sqrt(PI) * x)
    } else {
        // Exact continued fraction:
        // erfcx(x) = (1 / sqrt(pi)) / (x + (1/2) / (x + 1 / (x + (3/2) / ...)))
        // At x > 20, 12 levels reach full double precision.
        let mut d = x;
        let mut k = 12usize;
        while k >= 1 {
            d = x + (0.5 * k as f64) / d;
            k -= 1;
        }
        1.0 / (libm::sqrt(PI) * d)
    }
}

/// `E[min(|Z|, cap)]` for `Z ~ N(0, 1)` and `cap > 0` (including `+inf`).
pub fn page_hinkley_capped_mean(cap: f64) -> f64 {
    let sqrt_2_over_pi = libm::sqrt(2.0 / PI);
    if cap.is_infinite() && cap.is_sign_positive() {
        sqrt_2_over_pi
    } else {
        sqrt_2_over_pi * (-libm::expm1(-0.5 * cap * cap)) + cap * libm::erfc(cap / SQRT_2)
    }
}

/// Positive half of the 32-point Gauss-Legendre nodes and weights on `[-1, 1]`,
/// rounded from 50-digit arithmetic (used by [`q_finite`]).
const GL32_HALF: [(f64, f64); 16] = [
    (0.048_307_665_687_738_32, 0.096_540_088_514_727_8),
    (0.144_471_961_582_796_5, 0.095_638_720_079_274_86),
    (0.239_287_362_252_137_06, 0.093_844_399_080_804_57),
    (0.331_868_602_282_127_67, 0.091_173_878_695_763_89),
    (0.421_351_276_130_635_33, 0.087_652_093_004_403_81),
    (0.506_899_908_932_229_4, 0.083_311_924_226_946_75),
    (0.587_715_757_240_762_3, 0.078_193_895_787_070_31),
    (0.663_044_266_930_215_2, 0.072_345_794_108_848_5),
    (0.732_182_118_740_289_7, 0.065_822_222_776_361_85),
    (0.794_483_795_967_942_4, 0.058_684_093_478_535_544),
    (0.849_367_613_732_57, 0.050_998_059_262_376_175),
    (0.896_321_155_766_052_1, 0.042_835_898_022_226_68),
    (0.934_906_075_937_739_7, 0.034_273_862_913_021_43),
    (0.964_762_255_587_506_4, 0.025_392_065_309_262_06),
    (0.985_611_511_545_268_4, 0.016_274_394_730_905_67),
    (0.997_263_861_849_481_6, 0.007_018_610_009_470_096),
];

/// `(exp(u) - 1 - u) / u^2 > 0` for all finite `u`, free of cancellation near 0.
fn psi(u: f64) -> f64 {
    if u.abs() <= 0.5 {
        let mut s = 1.0;
        for denom in (3..=15usize).rev() {
            s = 1.0 + s * (u / denom as f64);
        }
        0.5 * s
    } else {
        (libm::expm1(u) - u) / (u * u)
    }
}

/// `cap - E[min(|Z|, cap)]` for finite `cap > 0`, free of cancellation for
/// small `cap` (PLAN 1058).
fn cap_minus_mu(cap: f64) -> f64 {
    let sqrt_2_over_pi = libm::sqrt(2.0 / PI);
    if cap <= 1.0 {
        let c2 = cap * cap;
        let mut term = c2;
        let mut total = 0.0;
        for n in 0..16usize {
            let m = (2 * n + 1) as f64;
            total += term / (m * (m + 1.0));
            term *= -0.5 * c2 / (n + 1) as f64;
        }
        sqrt_2_over_pi * total
    } else {
        cap * libm::erf(cap / SQRT_2) - sqrt_2_over_pi * (-libm::expm1(-0.5 * cap * cap))
    }
}

/// `(E[exp(theta * (min(|Z|, cap) - mu_c))] - 1) / (theta^2 * b^3)` where
/// `b = cap.min(10.0)` and `tb = theta * b <= 1.0`: strictly positive, `O(1)`
/// even for tiny `cap` (avoiding `O(cap^3)` underflow below `1e-103`), and
/// cancellation-free as `theta -> 0` (PLAN 1058).
fn q_finite_scaled(tb: f64, b: f64, cap: f64, mu_c: f64, cap_m_mu: f64) -> f64 {
    let tail_r = cap_m_mu / b;
    let mu_over_b = mu_c / b;
    let mut sum = 0.0;
    for &(x, w) in &GL32_HALF {
        for u in [0.5 * (1.0 - x), 0.5 * (1.0 + x)] {
            let d = if cap <= 1.0 {
                tail_r - (1.0 - u)
            } else {
                u - mu_over_b
            };
            let z = b * u;
            sum += w * d * d * psi(tb * d) * libm::exp(-0.5 * z * z);
        }
    }
    let integral = libm::sqrt(2.0 / PI) * 0.5 * sum;
    let tail_prob = libm::erfc(cap / SQRT_2);
    let tail = if tail_prob > 0.0 {
        tail_r * (tail_r / b) * psi(tb * tail_r) * tail_prob
    } else {
        0.0
    };
    integral + tail
}

/// `(ln E[exp(theta * (|Z| - sqrt(2/pi)))]) / theta^2` for `0 < theta <= 0.25`,
/// free of cancellation as `theta -> 0` (PLAN 1058).
fn q_inf(theta: f64) -> f64 {
    let s = libm::sqrt(2.0 / PI);
    let t2 = 0.5 * theta * theta;
    let mut term = 1.0;
    let mut a = 0.0;
    for n in 1..11usize {
        term /= n as f64;
        a += term / (2 * n + 1) as f64;
        term *= -t2;
    }
    let e_over_t = s * (1.0 - t2 * a);
    let e = e_over_t * theta;
    let mut log_series = 0.0;
    let mut p = 1.0;
    for k in 0..24usize {
        log_series += p / (k + 2) as f64;
        p *= -e;
    }
    0.5 - e_over_t * e_over_t * log_series - 0.5 * s * theta * a
}

/// `(ln E[exp(theta * min(|Z|, cap))] - theta * (mu_c + delta)) / theta` for
/// `theta > 0`, strictly increasing in `theta` and free of catastrophic
/// cancellation both as `theta -> 0` (small `delta`, PLAN 1058) and as
/// `theta -> +inf` (tiny `cap - mu_c - delta`, PLAN 1002).
fn page_hinkley_log_mgf_over_theta(
    theta: f64,
    cap: f64,
    delta: f64,
    mu_c: f64,
    cap_m_mu: f64,
) -> f64 {
    if cap.is_infinite() {
        if theta <= 0.25 {
            return theta * q_inf(theta) - delta;
        }
        return 0.5 * theta + libm::log1p(libm::erf(theta / SQRT_2)) / theta - (mu_c + delta);
    }
    let b = cap.min(10.0);
    let tb = theta * b;
    if tb <= 1.0 {
        let q_scaled = q_finite_scaled(tb, b, cap, mu_c, cap_m_mu);
        let w = tb * tb * b * q_scaled;
        let ratio = if w > 0.0 { libm::log1p(w) / w } else { 1.0 };
        return ((tb * b) * (q_scaled * ratio)) * b - delta;
    }
    if theta <= cap {
        let d = cap - theta;
        let e_d = libm::exp(-0.5 * d * d);
        let e_t = libm::exp(-0.5 * theta * theta);
        let inner = 2.0 - e_d * erfcx_portable(d / SQRT_2) - e_t * erfcx_portable(theta / SQRT_2)
            + e_d * erfcx_portable(cap / SQRT_2);
        return 0.5 * theta + libm::log(inner) / theta - (mu_c + delta);
    }
    let gap = cap_m_mu - delta;
    if cap <= 1.0 {
        let t = -libm::erf(cap / SQRT_2)
            + libm::exp(-0.5 * cap * cap) * erfcx_portable((theta - cap) / SQRT_2)
            - libm::exp(-theta * cap) * erfcx_portable(theta / SQRT_2);
        gap + libm::log1p(t) / theta
    } else {
        let shift = cap * (theta - 0.5 * cap);
        let inner = erfcx_portable((theta - cap) / SQRT_2) + erfcx_portable(cap / SQRT_2)
            - libm::exp(-shift) * erfcx_portable(theta / SQRT_2);
        gap - 0.5 * cap * (cap / theta) + libm::log(inner) / theta
    }
}

/// `ln E[exp(theta * min(|Z|, cap))] - theta * (mu_c + delta)` for `theta > 0`.
#[cfg(test)]
fn page_hinkley_log_mgf_shifted(theta: f64, cap: f64, delta: f64, mu_c: f64) -> f64 {
    let cap_m_mu = if cap.is_finite() {
        cap_minus_mu(cap)
    } else {
        f64::INFINITY
    };
    theta * page_hinkley_log_mgf_over_theta(theta, cap, delta, mu_c, cap_m_mu)
}

/// Unique positive Wald root `θ* > 0` of
/// `E[exp(θ * (min(|Z|, cap) - E[min(|Z|, cap)] - delta))] = 1` for
/// `Z ~ N(0, 1)`.
///
/// Returns `None` when no positive root exists: `delta <= 0`, `cap <= 0`,
/// non-finite `delta`, `cap` NaN, `cap <= E[min(|Z|, cap)] + delta` (where no
/// single increment can ever be positive), or the root overflows `f64`.
pub fn page_hinkley_wald_exponent(cap: f64, delta: f64) -> Option<f64> {
    if !delta.is_finite() || delta <= 0.0 || cap.is_nan() || cap <= 0.0 {
        return None;
    }
    let mu_c = page_hinkley_capped_mean(cap);
    let cap_m_mu = if cap.is_finite() {
        let cmm = cap_minus_mu(cap);
        if cmm <= delta {
            return None;
        }
        cmm
    } else {
        f64::INFINITY
    };
    let g = |t: f64| page_hinkley_log_mgf_over_theta(t, cap, delta, mu_c, cap_m_mu);
    if g(f64::MAX) < 0.0 {
        return None;
    }
    // Positive finite IEEE-754 floats are order-isomorphic to their `u64` bits:
    // bisecting bits spans the full `f64` dynamic range and reaches 1 ULP in
    // 63 evaluations, with `g(0+) = -delta < 0 <= g(f64::MAX)`.
    let mut lo: u64 = 0;
    let mut hi: u64 = f64::MAX.to_bits();
    for _ in 0..63 {
        let mid = lo.midpoint(hi);
        if g(f64::from_bits(mid)) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(f64::from_bits(hi))
}

/// Page-Hinkley threshold for a target per-row Gaussian false-alarm rate
/// `false_alarm_rate` in `(0, 1)`, tolerance `delta`, and increment `cap`.
///
/// Uses `threshold = (ln(1 / false_alarm_rate) - ln(5.56)) / θ*(cap, delta)`.
/// Returns `None` when no Wald exponent exists or the implied threshold is not
/// strictly positive.
pub fn page_hinkley_threshold(false_alarm_rate: f64, delta: f64, cap: f64) -> Option<f64> {
    if !false_alarm_rate.is_finite() || false_alarm_rate <= 0.0 || false_alarm_rate >= 1.0 {
        return None;
    }
    let theta = page_hinkley_wald_exponent(cap, delta)?;
    let num = -libm::log(false_alarm_rate) - libm::log(PAGE_HINKLEY_NO_DECAY_C0);
    let h = num / theta;
    (h.is_finite() && h > 0.0).then_some(h)
}

/// Default Page-Hinkley threshold for `(delta, cap)`, calibrated to the
/// Gaussian no-decay false-alarm rate `r_0 = exp(-8.0 * θ*(4.0, 0.5)) / C_0`
/// of the default pair `(cap = 4.0, delta = 0.5, threshold = 8.0)`:
///
/// ```text
/// threshold(delta, cap) = 8.0 * θ*(4.0, 0.5) / θ*(cap, delta)
/// ```
///
/// Returns `8.0` exact at `(delta = 0.5, cap = 4.0)`, scales with `(delta, cap)`
/// otherwise, and returns `None` when no positive Wald exponent exists.
pub fn page_hinkley_default_threshold(delta: f64, cap: f64) -> Option<f64> {
    if delta == DEFAULT_PAGE_HINKLEY_DELTA && cap == DEFAULT_PAGE_HINKLEY_CAP {
        return Some(DEFAULT_PAGE_HINKLEY_THRESHOLD);
    }
    let theta_ref =
        page_hinkley_wald_exponent(DEFAULT_PAGE_HINKLEY_CAP, DEFAULT_PAGE_HINKLEY_DELTA)?;
    let theta = page_hinkley_wald_exponent(cap, delta)?;
    let h = DEFAULT_PAGE_HINKLEY_THRESHOLD * (theta_ref / theta);
    (h.is_finite() && h > 0.0).then_some(h)
}

/// Two-sided tabular CUSUM threshold `h` for a target per-row Gaussian
/// false-alarm rate `false_alarm_rate` in `(0, 1)` and slack `delta >= 0`, by
/// inverting Siegmund's `ARL_2(delta, h) = (exp(2 * delta * b) - 2 * delta * b - 1) / (4 * delta^2)`
/// with `b = h + 1.166`.
///
/// Returns `None` if inputs are out of domain or the implied `h <= 0`.
pub fn cusum_threshold(false_alarm_rate: f64, delta: f64) -> Option<f64> {
    if !false_alarm_rate.is_finite()
        || false_alarm_rate <= 0.0
        || false_alarm_rate >= 1.0
        || !delta.is_finite()
        || delta < 0.0
    {
        return None;
    }
    let arl = 1.0 / false_alarm_rate;
    let b = if delta == 0.0 {
        libm::sqrt(2.0 * arl)
    } else {
        let ln_rhs = libm::log(4.0) + 2.0 * libm::log(delta) - libm::log(false_alarm_rate);
        if ln_rhs > 36.0 {
            // exp(x) - x - 1 = rhs => x = ln(rhs) + ln(1 + (x + 1) / rhs).
            let mut x = ln_rhs;
            for _ in 0..3 {
                x = ln_rhs + libm::log1p((x + 1.0) * libm::exp(-x));
            }
            x / (2.0 * delta)
        } else if ln_rhs < -14.0 {
            // Small x = 2 * delta * b: (expm1(x) - x) / (4 * delta^2)
            // = 0.5 * b^2 * (1 + x/3 + x^2/12 + x^3/60 + x^4/360).
            let mut b = libm::sqrt(2.0 * arl);
            for _ in 0..8 {
                let x = 2.0 * delta * b;
                let poly = 1.0 + x * (1.0 / 3.0 + x * (1.0 / 12.0 + x * (1.0 / 60.0 + x / 360.0)));
                let dpoly =
                    2.0 * delta * (1.0 / 3.0 + x * (1.0 / 6.0 + x * (1.0 / 20.0 + x / 90.0)));
                let f = 0.5 * b * b * poly - arl;
                let df = b * poly + 0.5 * b * b * dpoly;
                b -= f / df;
            }
            b
        } else {
            let rhs = libm::exp(ln_rhs);
            let mut lo = 0.0f64;
            let mut hi = ln_rhs.max(0.0) + 4.0;
            while libm::expm1(hi) - hi < rhs {
                hi *= 2.0;
            }
            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                if libm::expm1(mid) - mid < rhs {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            0.5 * (lo + hi) / (2.0 * delta)
        }
    };
    let h = b - SIEGMUND_OVERSHOOT;
    (h.is_finite() && h > 0.0).then_some(h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erfcx_matches_direct_across_the_seam() {
        for x in [0.0, 0.5, 2.0, 10.0, 19.99, 20.0, 20.01, 25.0, 100.0, 1e9] {
            let v = erfcx_portable(x);
            assert!(v.is_finite() && v > 0.0, "x={x}: {v}");
        }
        // Smooth across the x=20 boundary.
        let left = erfcx_portable(20.0);
        let right = {
            let x = 20.0;
            let mut d = x;
            for k in (1..=12).rev() {
                d = x + (0.5 * k as f64) / d;
            }
            1.0 / (libm::sqrt(PI) * d)
        };
        assert!((left - right).abs() / left < 1e-14, "{left} vs {right}");
        assert_eq!(erfcx_portable(f64::INFINITY), 0.0);
    }

    #[test]
    fn page_hinkley_wald_exponent_and_threshold_match_known_values() {
        let theta = page_hinkley_wald_exponent(4.0, 0.5).unwrap();
        assert!((theta - 1.907_150_557_3).abs() < 1e-7, "theta={theta}");

        let t4 = page_hinkley_threshold(1e-4, 0.5, 4.0).unwrap();
        let t5 = page_hinkley_threshold(1e-5, 0.5, 4.0).unwrap();
        let t6 = page_hinkley_threshold(1e-6, 0.5, 4.0).unwrap();
        assert!((t4 - 3.929_8).abs() < 1e-3, "t4={t4}");
        assert!((t5 - 5.137_1).abs() < 1e-3, "t5={t5}");
        assert!((t6 - 6.344_5).abs() < 1e-3, "t6={t6}");

        // Uncapped finite root exists for delta > 0 and is strictly smaller
        // than the capped root (heavier right tail).
        let theta_inf = page_hinkley_wald_exponent(f64::INFINITY, 0.5).unwrap();
        assert!(theta_inf > 0.0 && theta_inf < theta);

        // Domain edges return None.
        assert!(page_hinkley_wald_exponent(4.0, 0.0).is_none());
        assert!(page_hinkley_wald_exponent(1.0, 0.5).is_none()); // cap <= mu_c + delta
        assert!(page_hinkley_threshold(0.5, 0.5, 4.0).is_none()); // ln(1/r) < ln(5.56)
    }

    #[test]
    fn cusum_threshold_matches_siegmund_and_is_smooth_near_zero_delta() {
        let h4 = cusum_threshold(1e-4, 0.5).unwrap();
        assert!((h4 - 8.045_360_987).abs() < 1e-8, "h4={h4}");

        let h3 = cusum_threshold(1e-3, 0.5).unwrap();
        let h5 = cusum_threshold(1e-5, 0.5).unwrap();
        assert!(h3 < h4 && h4 < h5);

        // Check round-trip into Siegmund's ARL_2 formula across regimes.
        for &(rate, delta) in &[
            (1e-4, 0.5),
            (1e-4, 0.01),
            (1e-4, 1e-5),
            (1e-4, 2.0),
            (1e-12, 0.5),
            (1e-30, 1.0),
        ] {
            let h = cusum_threshold(rate, delta).unwrap();
            let b = h + SIEGMUND_OVERSHOOT;
            let x = 2.0 * delta * b;
            let arl_got = if x > 36.0 {
                // Compare in log space.
                let ln_arl = x - libm::log(4.0) - 2.0 * libm::log(delta);
                let ln_want = -libm::log(rate);
                assert!(
                    (ln_arl - ln_want).abs() < 1e-10,
                    "rate={rate} delta={delta}"
                );
                continue;
            } else if x < 1e-3 {
                0.5 * b * b * (1.0 + x / 3.0 + x * x / 12.0 + x * x * x / 60.0)
            } else {
                (libm::expm1(x) - x) / (4.0 * delta * delta)
            };
            let rel = (arl_got - 1.0 / rate).abs() * rate;
            assert!(rel < 1e-10, "rate={rate} delta={delta}: rel={rel}");
        }

        // Smooth limit as delta -> 0.
        let h_zero = cusum_threshold(1e-4, 0.0).unwrap();
        let h_tiny = cusum_threshold(1e-4, 1e-9).unwrap();
        assert!((h_zero - h_tiny).abs() < 1e-4, "{h_zero} vs {h_tiny}");

        // Rate too high gives h <= 0 -> None.
        assert!(cusum_threshold(0.99, 0.5).is_none());
    }

    #[test]
    fn drf01_page_hinkley_default_threshold_scales_with_delta_and_cap() {
        // Exact 8.0 at the default (delta = 0.5, cap = 4.0).
        assert_eq!(
            page_hinkley_default_threshold(DEFAULT_PAGE_HINKLEY_DELTA, DEFAULT_PAGE_HINKLEY_CAP),
            Some(DEFAULT_PAGE_HINKLEY_THRESHOLD)
        );

        // Matches page_hinkley_threshold at r0 = exp(-8 * theta*(4, 0.5)) / C0.
        let theta_ref = page_hinkley_wald_exponent(4.0, 0.5).unwrap();
        let r0 = libm::exp(-8.0 * theta_ref) / PAGE_HINKLEY_NO_DECAY_C0;
        for &(delta, cap, lo, hi) in &[
            (0.1, 4.0, 30.0, 31.5),
            (0.2, 4.0, 16.0, 17.5),
            (0.25, 4.0, 13.0, 14.5),
            (1.0, 4.0, 4.3, 5.0),
            (0.5, 2.0, 5.0, 7.5),
            (0.5, f64::INFINITY, 8.0, 8.2),
        ] {
            let got = page_hinkley_default_threshold(delta, cap).unwrap();
            let via_r0 = page_hinkley_threshold(r0, delta, cap).unwrap();
            assert!(
                (got - via_r0).abs() < 1e-12,
                "delta={delta} cap={cap}: {got} vs {via_r0}"
            );
            assert!(
                (lo..=hi).contains(&got),
                "delta={delta} cap={cap}: {got} outside [{lo}, {hi}]"
            );
        }

        // Invalid domain returns None.
        assert!(page_hinkley_default_threshold(0.0, 4.0).is_none());
        assert!(page_hinkley_default_threshold(-0.1, 4.0).is_none());
        assert!(page_hinkley_default_threshold(0.5, 1.0).is_none());
    }

    #[test]
    fn drf06_kswin_stat_size_follows_two_sample_ks_theorem() {
        // At default alpha = 1e-4, D = 0.32: ln(2e4) / 0.32^2 = 96.7137... -> 97, window = 291.
        let r_def = kswin_stat_size(
            DEFAULT_DRIFT_FALSE_ALARM_RATE,
            DEFAULT_KSWIN_MIN_EFFECT_SIZE,
        );
        assert_eq!(r_def, 97);
        assert_eq!(kswin_window_size(r_def), 291);

        // Tighter alpha or smaller min_effect_size strictly increases stat_size.
        assert!(kswin_stat_size(1e-5, 0.32) > r_def);
        assert!(kswin_stat_size(1e-3, 0.32) < r_def);
        assert!(kswin_stat_size(1e-4, 0.25) > r_def);
        assert!(kswin_stat_size(1e-4, 0.50) < r_def);

        // Large D and moderate alpha clamp cleanly at 2.
        assert_eq!(kswin_stat_size(0.5, 0.9), 2);
        assert_eq!(kswin_window_size(2), 6);

        // Overflowing tiny D saturates instead of wrapping.
        assert_eq!(kswin_stat_size(1e-4, 1e-200), usize::MAX);
        assert_eq!(kswin_window_size(usize::MAX), usize::MAX);
    }
}

#[cfg(test)]
#[path = "calibrate_mutant_tests.rs"]
mod mutant_tests;
