//! The two small-sample pieces of [`super::Breaks`]: the studentized
//! residual's transform to a standard normal, and the fourth moment the
//! CUSUM of squares' null reads, shrunk to the Gaussian's while it cannot be
//! told from it.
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
//! is exactly `N(0, 1)` at every `ν > 0`, so the sums take it from the
//! first row with a spread. The tail is read directly, so neither end loses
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
//! **Math library.** The transform calls [`crate::special`]'s Student's `t`
//! tail and normal quantile, special functions with no platform counterpart,
//! which call the pure-Rust `libm` crate: the `z` the sums hold is the same
//! bits on every platform.

use crate::special::{betainc, ln_student_t_sf, ndtri, ndtri_ln, student_t_sf};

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
    // Inside `|x| < √ν` (below `ν = 5·10⁵`, where it is a normal's
    // expansion that keeps them) the tail is read as ½ less the central mass,
    // `½ I_y(½, ν/2)`, `y = x² / (ν + x²)`: [`student_t_sf`] forms `1 − y`
    // there and loses the central mass's digits (4.5e-5 of it at `x =
    // 1e-6`, `ν = 1`), where this keeps them to the rounding of ½ less it.
    let tail = if ax * ax < nu && nu < 5e5 {
        0.5 - 0.5 * betainc(0.5, 0.5 * nu, ax * ax / (nu + ax * ax))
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
