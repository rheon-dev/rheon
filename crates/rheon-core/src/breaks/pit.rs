//! The small-sample pieces of [`super::Breaks`]: the studentized residual's
//! transform to a standard normal, the CUSUM of squares' chi-square
//! probability integral transform to a standard normal, and the fourth moment
//! the CUSUM of squares' null reads, shrunk to the Gaussian's while it cannot
//! be told from it.
//!
//! **The transform.** Under a constant relationship a recursive residual
//! `v` is `N(0, σ²)`, and its spread `s² = Σ ω v² / Σ ω` over the rows
//! before it a weighted mean of independent squares about a known 0, so
//! `v / s` is Student's `t` at `ν` degrees of freedom, `ν` the spread's
//! Kish size `(Σ ω)² / Σ ω²` (Satterthwaite's, which at unit weights is the
//! row count). Read as a normal, `v / s` has variance `ν / (ν − 2)`: 1.29 at
//! `ν = 10`, and under a memory, whose Kish size never passes `(1 + λ) /
//! (1 − λ)`, for good. Its probability integral transform
//!
//! ```text
//! z = Φ⁻¹(F_ν(v / s))
//! ```
//!
//! is exactly `N(0, 1)` at every `ν > 0` where the weights are equal, since
//! then `ν` is the spread's exact degrees of freedom, so the sums take it
//! from the first row with a spread. Under exponential weights `ν` is
//! Satterthwaite's match of the first two moments only, and the third
//! cumulant of the spread is 4/3 of the matched chi-square's: small spreads
//! are rarer than `F_ν` assumes, and `z` is conservative. At a breaks
//! half-life of 2 (`ν` near 5.8), Gaussian rows from the 300th read
//! `|z| > 1.96` on 4.45%, 4.92% at a half-life
//! of 5 and 5.02% at 50, and `E z²` is 0.959, 0.991 and 1.000. The tail is read directly, so neither end loses
//! its digits to `1 − p`, and in logs where it is below the doubles' range
//! ([`crate::special::ln_student_t_sf`], [`crate::special::ndtri_ln`]): a
//! residual 1,000 spreads out at `ν = 577` is `z ≈ 65.6`, where the normal
//! tail would read `1,000`. It is as far out as `t` puts it, no farther.
//!
//! **The fourth moment.** `z² − 1` has variance `E[z⁴] − 1`, 2 for a
//! Gaussian. A raw `m4 = Σ ω_s z⁴ / Σ ω_s` read young is poor on three
//! counts: its standard error is `sqrt(96 / K)` against a value of 3 (4.4 at
//! five rows), it is correlated 0.87 with `Σ z²` (so the numerator is low
//! where the denominator is), and it moves as `c⁴` with the scale `c` of
//! `z`, so a change of spread hides in it. The scale-free kurtosis
//!
//! ```text
//! b2 = m4 / m2²,    m2 = Σ ω_s z² / Σ ω_s
//! ```
//!
//! cures the last two: for Gaussian `z` with known mean 0, `Σ z²` is
//! complete and sufficient for the scale and `b2` is ancillary, so by Basu's
//! theorem they are independent, and the numerator, a function of `Σ z²`
//! at equal weights, is independent of it. At unit weights over `K` rows
//!
//! ```text
//! E[b2] = 3 K / (K + 2)                  so  β̂ = b2 (K + 2) / K  has mean 3 exactly
//! Var(β̂) = 24 (K − 1) / ((K + 4)(K + 6))     exactly; 24 / K for large K
//! ```
//!
//! from `E[m4] = E[b2] E[m2²]` and `E[m4²] = E[b2²] E[m2⁴]`. It is shrunk
//! to the Gaussian's 3 at the intensity its own null variance gives, as
//! Ledoit and Wolf shrink a covariance:
//!
//! ```text
//! δ = min(1, V / (β̂ − 3)²),    β* = 3 + (1 − δ)(β̂ − 3)
//! ```
//!
//! so a kurtosis within one null standard error of 3 enters not at all, and
//! one far from it wholly. `β* − 1 ≥ min(2, 2 / K) > 0`: `b2 ≥ 1` for any
//! weights (Cauchy and Schwarz), so the CUSUM of squares' variance is never
//! 0 on the kurtosis' account. `K` is the slow sums' Kish size, read from
//! the sums' own weights ([`slow_kish`]).
//!
//! **Math library.** The transforms call [`crate::special`]'s Student's `t`
//! tail, regularized incomplete gamma, and normal quantile, special functions
//! with no platform counterpart, which call the pure-Rust `libm` crate: the
//! `z` the sums hold and the `cusum_sq` read from them are the same bits on
//! every platform.

use crate::special::{
    beta_inc_pair, betainc, gamma_pq, ln_gamma_p, ln_gamma_q, ln_student_t_sf, log1pmx, ndtri,
    ndtri_ln, student_t_sf, temme_eval,
};

/// `Φ⁻¹(F_ν(x))`: Student's `t` at `x` with `ν` degrees of freedom, as a
/// standard normal (module docs). `±∞` at `±∞`, 0 at 0; NaN for a NaN `x`
/// or a `ν` that is not above 0.
pub fn t_as_normal(x: f64, nu: f64) -> f64 {
    if x.is_nan() || nu.is_nan() || nu <= 0.0 {
        return f64::NAN;
    }
    if x == 0.0 || x.is_infinite() {
        return x;
    }
    let ax = x.abs();
    let x2 = ax * ax;
    // Where `x²` is far below `ν` the score is its own expansion in `1 / ν`
    // (Fisher's, inverted): `z = x − (x³ + x) / (4ν) + (13x⁵ + 8x³ + 3x) / (96ν²)`, short
    // of `z` by under `0.1 (x² / ν)³` of it (against 60-digit mpmath over
    // `ν` from 10⁴ to 10⁸), so within the rounding where `x² ≤ 2·10⁻⁵ ν`.
    // There no tail is formed, and none is lost to `ν`'s size: the
    // incomplete beta's `x^{ν/2}` carries `ν/2` times the rounding of `x`.
    if nu >= 5e5 && x2 <= 2e-5 * nu {
        let r = x2 / nu;
        let z = ax
            * (1.0 - 0.25 * (x2 + 1.0) / nu
                + r * (13.0 * x2 + 8.0) / (96.0 * nu)
                + 3.0 / (96.0 * nu * nu));
        return if x < 0.0 { -z } else { z };
    }
    // Inside `|x| < √ν` (below `ν = 5·10⁵`) the tail is read from the
    // central mass `I_y(½, ν/2)`, `y = x² / (ν + x²)`: [`student_t_sf`]
    // forms `1 − y` there and loses the central mass's digits (4.5e-5 of it
    // at `x = 1e-6`, `ν = 1`). Where the mass is at most ½ the tail is ½
    // less half of it, kept to the rounding of that difference; above ½ it
    // is half the mass's complement, which the pair forms without the
    // subtraction (½ less a mass near 1 kept one digit of a tail near
    // 10⁻¹⁶: at `x = 8.526`, `ν = 400`, `z` read 8.1607 for 8.1676). From
    // `ν = 5·10⁵` [`student_t_sf`] reads the tail as the normal's plus
    // three terms in `1 / ν`, which hold it to the rounding while `x⁴ ≤ ν /
    // 128` and lose it fast beyond (`1e-5` of `z` at `x = 37`, `ν = 5.1·10⁵`),
    // where the tail is the incomplete beta's, `½ I_{ν/(ν+x²)}(ν/2, ½)`.
    let tail = if x2 < nu && nu < 5e5 {
        let (mass, outside) = beta_inc_pair(0.5, 0.5 * nu, x2 / (nu + x2));
        if mass <= 0.5 {
            0.5 - 0.5 * mass
        } else {
            0.5 * outside
        }
    } else if nu >= 5e5 && 128.0 * x2 * x2 > nu && x2.is_finite() {
        0.5 * betainc(0.5 * nu, 0.5, nu / (nu + x2))
    } else {
        student_t_sf(ax, nu)
    };
    // The upper tail's normal quantile, at or above 0 for a tail at or
    // below one half; in logs where the tail is below the normal range.
    let z = if tail >= f64::MIN_POSITIVE {
        -ndtri(tail)
    } else {
        -ndtri_ln(ln_student_t_sf(ax, nu))
    };
    if x < 0.0 { -z } else { z }
}

/// Shape `a = df / 2` from which [`chi2_ratio_as_normal`] reads Temme's
/// uniform expansion inside `|η| ≤ 0.3`: at `a = 200` (`df = 400`), four
/// terms in `1 / a` hold `Φ⁻¹(P(a, y))` within `4·10⁻¹⁴` relative of 60-digit
/// mpmath in O(1) time, and within `7·10⁻¹⁶` from `a = 500`.
const TEMME_A: f64 = 200.0;
const TEMME_ETA: f64 = 0.3;
const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_7;

/// `Φ⁻¹(G_df(x))`: chi-square at `x ≥ 0` with `df > 0` degrees of freedom, as
/// a standard normal. `−∞` at `x = 0`, `+∞` at `x = +∞`, NaN outside the
/// domain.
pub fn chi2_as_normal(x: f64, df: f64) -> f64 {
    if x.is_nan() || df.is_nan() || df <= 0.0 || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return if df.is_infinite() {
            f64::NAN
        } else {
            f64::INFINITY
        };
    }
    if df.is_infinite() {
        return f64::NEG_INFINITY;
    }
    chi2_ratio_as_normal(x / df, (x - df) / df, df)
}

/// `Φ⁻¹(G_df(df · ratio))` given both `ratio = x / df` (exact near 0 and away
/// from 1) and `s = ratio − 1` (exact near 1 when formed as `(Z2 − S1) / S1`
/// by Sterbenz's lemma, avoiding cancellation at large `df`).
///
/// The smaller tail (`P(a, y)` or `Q(a, y)`, `a = df / 2`, `y = a · ratio`) is
/// always evaluated directly so neither end loses digits to `1 − p`, and in
/// logs ([`ln_gamma_p`], [`ln_gamma_q`], [`ndtri_ln`]) whenever the tail drops
/// below `f64::MIN_POSITIVE`, so finite positive `ratio` and finite `df > 0`
/// never produce spurious `±∞` or `NaN`.
pub(crate) fn chi2_ratio_as_normal(ratio: f64, s: f64, df: f64) -> f64 {
    if ratio.is_nan() || s.is_nan() || df.is_nan() || df <= 0.0 || ratio < 0.0 {
        return f64::NAN;
    }
    if ratio == 0.0 {
        return f64::NEG_INFINITY;
    }
    if ratio.is_infinite() {
        return if df.is_infinite() {
            f64::NAN
        } else {
            f64::INFINITY
        };
    }
    if df.is_infinite() {
        return if s == 0.0 {
            0.0
        } else if s > 0.0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }
    let a = 0.5 * df;
    if a >= TEMME_A {
        let phi = if s.abs() < 0.5 {
            -log1pmx(s)
        } else {
            (ratio - 1.0) - libm::log(ratio)
        };
        let eta = libm::copysign(libm::sqrt(2.0 * phi), s);
        if eta.abs() <= TEMME_ETA {
            let tsum = temme_eval(a, eta);
            let y = a * phi;
            if y < 685.0 {
                let r = libm::exp(-y) / libm::sqrt(2.0 * std::f64::consts::PI * a) * tsum;
                let half = 0.5 * libm::erfc(libm::sqrt(y));
                return if s < 0.0 {
                    ndtri(half - r)
                } else {
                    -ndtri(half + r)
                };
            }
            let w = libm::sqrt(2.0 * y);
            if y >= 1e12 || !w.is_finite() {
                // Far in Temme's tail (`w = √a |η| ≥ 1.4e6`):
                // `ln(tail) = −w²/2 − ln w − ln √(2π) + ln(1 + η · R_a(η)) + O(1/w²)`,
                // so `|z| = w − ln(1 + η · R_a(η)) / w` to `O(1/w³) < 1e-18`.
                let w = if w.is_finite() {
                    w
                } else {
                    libm::sqrt(a) * eta.abs()
                };
                let z_abs = w - libm::log1p(eta * tsum) / w;
                return libm::copysign(z_abs, s);
            }
            let inv_w2 = 1.0 / (2.0 * y);
            let mills = (1.0
                + inv_w2
                    * (-1.0
                        + inv_w2 * (3.0 + inv_w2 * (-15.0 + inv_w2 * (105.0 - 945.0 * inv_w2)))))
                / w;
            let corr = tsum / libm::sqrt(a);
            return if s < 0.0 {
                let lp = -y - LN_SQRT_2PI + libm::log(mills - corr);
                ndtri_ln(lp)
            } else {
                let lq = -y - LN_SQRT_2PI + libm::log(mills + corr);
                -ndtri_ln(lq)
            };
        }
        // Outside Temme's `|η| ≤ 0.3` with `a ≥ 200`: when `a φ > 700` the
        // tail is below `f64::MIN_POSITIVE`, so go straight to the log-tail
        // without running `gamma_pq`'s series/fraction twice.
        if a * phi > 700.0 {
            let y = a * ratio;
            if !y.is_finite() {
                return libm::copysign(libm::sqrt(2.0 * a) * libm::sqrt(phi), s);
            }
            return if ratio < 1.0 {
                ndtri_ln(ln_gamma_p(a, y))
            } else {
                -ndtri_ln(ln_gamma_q(a, y))
            };
        }
    }
    let y = a * ratio;
    if !y.is_finite() {
        let phi = (ratio - 1.0) - libm::log(ratio);
        return libm::sqrt(2.0 * a) * libm::sqrt(phi);
    }
    let (p, q) = gamma_pq(a, y);
    if p <= 0.5 {
        if p >= f64::MIN_POSITIVE {
            ndtri(p)
        } else {
            ndtri_ln(ln_gamma_p(a, y))
        }
    } else if q >= f64::MIN_POSITIVE {
        -ndtri(q)
    } else {
        -ndtri_ln(ln_gamma_q(a, y))
    }
}

/// `β* − 1`, the variance of `z² − 1` the CUSUM of squares reads, from the
/// slow memory's raw moments `m4` and `m2` and its Kish size `k` (module
/// docs): the scale-free kurtosis, corrected to mean 3 for Gaussian `z`,
/// shrunk to 3 at its own null variance. 2, the Gaussian's, where there is
/// no kurtosis to read (`m2` not above 0, or not a number).
pub fn shrunk_excess(m4: f64, m2: f64, k: f64) -> f64 {
    let b2 = m4 / (m2 * m2);
    if !(m2 > 0.0 && b2.is_finite()) {
        return 2.0;
    }
    // At least 1 for any weights; a sum seeded from a state saved before
    // `m2` was kept, or rounding at a single row, can read less.
    let b2 = b2.max(1.0);
    let k = if k >= 1.0 { k } else { 1.0 };
    let beta = if k.is_finite() {
        b2 * (k + 2.0) / k
    } else {
        b2
    };
    let d = beta - 3.0;
    if d == 0.0 {
        return 2.0;
    }
    let var = if k.is_finite() {
        24.0 * (k - 1.0) / ((k + 4.0) * (k + 6.0))
    } else {
        0.0
    };
    let delta = (var / (d * d)).min(1.0);
    2.0 + (1.0 - delta) * d
}

/// The slow sums' Kish size from the fast sums' `k` and how far they have
/// filled, `x` ([`super::Breaks::elapsed`]): in continuous time at a steady
/// rate, weights `e^{−κ t}` and `e^{−κ t / 4}` over the same span give
///
/// ```text
/// K_s = K · 4 (1 + p⁴) / ((1 + p)² (1 + p²)),    p = e^{−x/4}
/// ```
///
/// `K` where nothing has decayed (`x = 0`) and `4 K` once filled (`x = ∞`).
pub fn slow_kish(k: f64, x: f64) -> f64 {
    let p = if x.is_finite() {
        (-0.25 * x.max(0.0)).exp()
    } else {
        0.0
    };
    let p2 = p * p;
    k * 4.0 * (1.0 + p2 * p2) / ((1.0 + p) * (1.0 + p) * (1.0 + p2))
}
