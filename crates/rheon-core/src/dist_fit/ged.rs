//! The generalized error distribution (GED, scipy's `gennorm`) for
//! `dist_fit`, in the form that makes its shape `ν` a tail exponent: with
//! `s` the scipy scale and `z = (y − μ)/s`, the density is
//!
//! ```text
//! f(y) = ν / (2 s Γ(1/ν)) · exp(−|z|^ν)
//! ```
//!
//! `ν = 2` is the normal, `ν = 1` the Laplace. The standard deviation is
//! `σ = s √(Γ(3/ν)/Γ(1/ν))`; the fit is stated in `(μ, ln s, ν)`, and it
//! reports scipy's `s` as its `scale`. Let `g = 1/ν` and `T = |z|^ν`. Then `T ~ Gamma(g, 1)`,
//! which gives every moment below in closed form.
//!
//! **Log density** (per unit weight), and its scores in `(μ, ln s, ν)`:
//!
//! ```text
//! ln f = ln ν − ln 2 − ln s − ln Γ(g) − T
//! ∂/∂μ      = ν z |z|^(ν−2) / s
//! ∂/∂ln s   = ν T − 1
//! ∂/∂ν      = g + g² ψ(g) − T ln|z|
//! ```
//!
//! **Expected (Fisher) information**, from the moments of `T` and `T ln T`
//! (the integrals `E[T^a] = Γ(g+a)/Γ(g)`, differentiated in `a`):
//!
//! ```text
//! I_μμ = ν² Γ(2 − g) / (Γ(g) s²),   I_μ,· = 0 (the μ score is odd in z)
//! I_lns,lns = ν,                     I_lns,ν = −g (1 + ψ(g+1))
//! I_νν = g² [ g(g+1)(ψ(g+2)² + ψ′(g+2)) − g² ψ(g+1)² ]
//! ```
//!
//! At `ν = 2` the information in `ln s` is `2` and `I_μμ = 2/s²`, the
//! normal's. **CDF and quantile**: `P(Z ≤ z) = ½ + ½ sign(z) P(g, |z|^ν)`
//! with `P` the regularized lower incomplete gamma, so the quantile is the
//! gamma quantile raised to `g`. **Lower expected shortfall** at level `α`
//! (standardized, `s = 1`): with `t_c` the `Q(g, t_c) = 2α` point,
//! `E[Z | Z ≤ −c] = −Γ(2g) Q(2g, t_c) / (Γ(g) Q(g, t_c))` for `α ≤ ½`; above
//! the median, with `Q(g, t_c) = 2(1 − α)` and the quantile `+c`,
//! `E[Z | Z ≤ c] = −Γ(2g) Q(2g, t_c) / (2α Γ(g))`, minus the upper tail's
//! part of the zero mean.
//!
//! Standardized moments are in units of `s = 1`; the callers scale them.
//! Every `ln`, `exp` and power calls the `libm` crate alongside [`super`]:
//! the start optimizer stops on rounding comparisons and the recursive Fisher
//! steps accumulate across rows.

use crate::special::{digamma, gamma_q_inv, gammaincc, ln_gamma, trigamma};

/// `ln(s/σ) = ½ (ln Γ(g) − ln Γ(3g))`: the scipy scale per unit of standard
/// deviation, with `g = 1/ν`.
pub(crate) fn ln_scale_per_sigma(nu: f64) -> f64 {
    let g = 1.0 / nu;
    0.5 * (ln_gamma(g) - ln_gamma(3.0 * g))
}

/// The log density of the standardized GED (`s = 1`) at `z`.
pub(crate) fn log_density(z: f64, nu: f64) -> f64 {
    let g = 1.0 / nu;
    libm::log(nu) - std::f64::consts::LN_2 - ln_gamma(g) - power(z, nu)
}

/// `|z|^p`, with `0^p = 0` for `p > 0` (and the power of `0` is never used
/// where `p ≤ 0`: the callers take none there).
fn power(z: f64, p: f64) -> f64 {
    let a = z.abs();
    if a == 0.0 { 0.0 } else { libm::pow(a, p) }
}

/// The scores of the standardized GED at `z` (`s = 1`), per unit weight, in
/// `(μ, ln s, ν)`. The `μ` score is `ν sign(z) |z|^(ν−1)`, zero at `z = 0`
/// where `ν > 1`.
pub(crate) fn scores(z: f64, nu: f64) -> [f64; 3] {
    let g = 1.0 / nu;
    let t = power(z, nu);
    let d_mu = if z == 0.0 {
        0.0
    } else {
        nu * z.signum() * power(z, nu - 1.0)
    };
    let d_nu = if t == 0.0 {
        g + g * g * digamma(g)
    } else {
        g + g * g * digamma(g) - t * libm::log(z.abs())
    };
    [d_mu, nu * t - 1.0, d_nu]
}

/// The expected information of the standardized GED (`s = 1`), upper
/// triangle in `(μ, ln s, ν)`: `[I_μμ, I_μs, I_μν, I_ss, I_sν, I_νν]`. The
/// `μ` row is orthogonal to the others by symmetry.
pub(crate) fn expected_info(nu: f64) -> [f64; 6] {
    let g = 1.0 / nu;
    let i_mm = nu * nu * libm::exp(ln_gamma(2.0 - g) - ln_gamma(g));
    let i_ss = nu;
    let i_sn = -g * (1.0 + digamma(g + 1.0));
    // Squares as products, not `powi`: on Windows `powi` is the C
    // library's `pow` (LLVM has no `__powidf2` there), whose last bits are
    // the platform's, and the fit's start is decided at the rounding.
    let (d1, d2) = (digamma(g + 1.0), digamma(g + 2.0));
    let i_nn = g * g * (g * (g + 1.0) * (d2 * d2 + trigamma(g + 2.0)) - g * g * (d1 * d1));
    [i_mm, 0.0, 0.0, i_ss, i_sn, i_nn]
}

/// The standardized GED's distribution function at `z`.
pub(crate) fn cdf(z: f64, nu: f64) -> f64 {
    cdf_sf(z, nu).0
}

/// `(P(Z ≤ z), P(Z > z))` for the standardized GED, exact in both tails.
pub(crate) fn cdf_sf(z: f64, nu: f64) -> (f64, f64) {
    let g = 1.0 / nu;
    let half_q = 0.5 * gammaincc(g, power(z, nu));
    if z < 0.0 {
        (half_q, 1.0 - half_q)
    } else {
        (1.0 - half_q, half_q)
    }
}

/// The standardized GED's quantile at `p`: `−(Q⁻¹(g, 2p))^g` below ½, and
/// `+(Q⁻¹(g, 2(1−p)))^g` above, from the gamma quantile. `±∞` at `0`, `1`.
pub(crate) fn ppf(p: f64, nu: f64) -> f64 {
    let g = 1.0 / nu;
    let lower = p < 0.5;
    let tail = if lower { p } else { 1.0 - p };
    let x = libm::pow(gamma_q_inv(g, 2.0 * tail), g);
    if lower { -x } else { x }
}

/// The lower expected shortfall of the standardized GED at level `α`:
/// `E[Z | Z ≤ ppf(α)]`, negative. See the module's formula.
pub(crate) fn lower_es(alpha: f64, nu: f64) -> f64 {
    let g = 1.0 / nu;
    let front = libm::exp(ln_gamma(2.0 * g) - ln_gamma(g));
    if alpha <= 0.5 {
        // The point t_c with Q(g, t_c) = 2α, where P(Z ≤ −c) = α.
        let t_c = gamma_q_inv(g, 2.0 * alpha);
        -front * gammaincc(2.0 * g, t_c) / gammaincc(g, t_c)
    } else {
        // Above the median the quantile is `+c` with `Q(g, t_c) = 2(1 − α)`,
        // and the mean below it is minus the upper tail's part of the mean:
        // `E[Z 1{Z > c}] = ½ Γ(2g) Q(2g, t_c)/Γ(g)`, over `α`.
        let t_c = gamma_q_inv(g, 2.0 * (1.0 - alpha));
        -0.5 * front * gammaincc(2.0 * g, t_c) / alpha
    }
}

pub(super) mod fit;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod sweep_a_tests;
