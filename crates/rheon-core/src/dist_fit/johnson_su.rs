//! Johnson's SU for `dist_fit`: the family whose sinh-arcsinh transform of a
//! normal gives heavy or light tails and a skew, in four parameters
//! `θ = (ξ, ln λ, γ, ln δ)`. With `z = (x − ξ)/λ` and `u = γ + δ asinh(z)`,
//! the density is
//!
//! ```text
//! f(x) = δ / (λ √(2π) √(1 + z²)) · exp(−u²/2)
//! ```
//!
//! so `u ~ N(0, 1)` exactly under the model. `δ` is the tail's reciprocal
//! scale (larger `δ`, lighter tails), `γ` the skew, `ξ` the location and `λ`
//! the scale. scipy's `johnsonsu(a = γ, b = δ, loc = ξ, scale = λ)` is the same
//! family.
//!
//! **Log density** (per unit weight): `ℓ = ln δ − ln λ − ½ ln(1 + z²) − ½ u² − ½ ln 2π`.
//! With `r = 1/√(1 + z²)`, `s = asinh z`, `G(z) = −z/(1 + z²) − u δ r` (the
//! derivative of `ℓ` in `z` at fixed `u`'s parameters), the scores are
//!
//! ```text
//! ∂ℓ/∂ξ = −G/λ,   ∂ℓ/∂ln λ = −zG − 1,   ∂ℓ/∂γ = −u,   ∂ℓ/∂ln δ = 1 − δ s u
//! ```
//!
//! **Observed information** (the negated second derivatives), from the same
//! chain: `G_z = −(1 − z²)/(1 + z²)² − δ²r² + uδ z r³`, and
//!
//! ```text
//! ℓ_ξξ = G_z/λ²,       ℓ_ξ,lnλ = (zG_z + G)/λ,    ℓ_ξγ = δr/λ,      ℓ_ξ,lnδ = δr(δs + u)/λ
//! ℓ_lnλ,lnλ = zG + z²G_z,  ℓ_lnλ,γ = zδr,          ℓ_lnλ,lnδ = zδr(δs + u)
//! ℓ_γγ = −1,           ℓ_γ,lnδ = −δs,              ℓ_lnδ,lnδ = −δs(δs + u)
//! ```
//!
//! **Cdf and quantile**: `F(x) = Φ(γ + δ asinh z)`, and `F⁻¹(p) = ξ + λ sinh((Φ⁻¹(p) − γ)/δ)`.
//!
//! **Lower expected shortfall** at level `α`, with `a = Φ⁻¹(α)` the standard
//! normal quantile at which `Z ≤ q_α` holds (`Z` and `U` are monotone
//! together): `E[Z | Z ≤ q_α] = ½ e^{1/(2δ²)} [e^{−γ/δ} Φ(a − 1/δ) −
//! e^{γ/δ} Φ(a + 1/δ)] / α`, from `E[e^{tU} 1{U ≤ a}] = e^{t²/2} Φ(a − t)`.
//! The standardized mean is `−e^{1/(2δ²)} sinh(γ/δ)`.
//!
//! **Expected information**: no closed form (its location and scale entries
//! are normal expectations of `sech` and `tanh` of `(U − γ)/δ`). It is the
//! expectation of the scores' outer product over `U ~ N(0, 1)`, by the
//! trapezoidal rule on `[−9, 9]` at a step `h = min(½, δ/2)`. The integrand
//! is analytic in the strip `|Im U| < πδ/2` (the poles of `sech`), so the
//! rule's error falls as `exp(−π²δ/h)`, under `10⁻⁸` of the result at that
//! step; the weights are normalized to sum to 1.

use super::fit4::{Family4, Packed, outer};
use crate::special::{ndtri, norm_cdf};

/// `θ = (ξ, ln λ, γ, ln δ)`.
pub(super) type Theta = [f64; 4];

/// `½ ln 2π`.
const HALF_LN_TAU: f64 = 0.918_938_533_204_672_7;

/// The standardized transform at `y`: `(z, s = asinh z, u, r = 1/√(1 + z²))`.
fn transform(y: f64, theta: &Theta) -> (f64, f64, f64, f64, f64, f64) {
    let lam = libm::exp(theta[1]);
    let del = libm::exp(theta[3]);
    let z = (y - theta[0]) / lam;
    let s = libm::asinh(z);
    let u = theta[2] + del * s;
    let r = 1.0 / libm::sqrt(1.0 + z * z);
    (z, s, u, r, lam, del)
}

/// The log density of `y` under `θ`, per unit weight.
pub(super) fn log_density(y: f64, theta: &Theta) -> f64 {
    let (z, _, u, _, _, _) = transform(y, theta);
    // `½ ln(1 + z²)`, which is `ln|z|` to rounding where `z²` is past the
    // float range and the density is not.
    let q = z * z;
    let half_ln = if q.is_finite() {
        0.5 * libm::log1p(q)
    } else {
        libm::log(z.abs())
    };
    theta[3] - theta[1] - half_ln - 0.5 * u * u - HALF_LN_TAU
}

/// The scores `(∂ℓ/∂ξ, ∂ℓ/∂ln λ, ∂ℓ/∂γ, ∂ℓ/∂ln δ)` at `y`.
pub(super) fn scores(y: f64, theta: &Theta) -> [f64; 4] {
    let (z, s, u, r, lam, del) = transform(y, theta);
    let g = -z / (1.0 + z * z) - u * del * r;
    [-g / lam, -z * g - 1.0, -u, 1.0 - del * s * u]
}

/// The observed information `−∂²ℓ`, packed as the upper triangle in the order
/// `[ξξ, ξ·lnλ, ξγ, ξ·lnδ, lnλ·lnλ, lnλ·γ, lnλ·lnδ, γγ, γ·lnδ, lnδ·lnδ]`.
pub(super) fn observed(y: f64, theta: &Theta) -> [f64; 10] {
    let (z, s, u, r, lam, del) = transform(y, theta);
    let g = -z / (1.0 + z * z) - u * del * r;
    let gz = -(1.0 - z * z) / ((1.0 + z * z) * (1.0 + z * z)) - del * del * r * r
        + u * del * z * r * r * r;
    let h = del * s + u;
    let hess = [
        gz / (lam * lam),
        (z * gz + g) / lam,
        del * r / lam,
        del * r * h / lam,
        z * g + z * z * gz,
        z * del * r,
        z * del * r * h,
        -1.0,
        -del * s,
        -del * s * h,
    ];
    // The second derivatives of ℓ are negated into the information.
    hess.map(|v| -v)
}

/// The distribution function at `x`.
pub(super) fn cdf(x: f64, theta: &Theta) -> f64 {
    let (_, _, u, _, _, _) = transform(x, theta);
    norm_cdf(u)
}

/// The quantile at `p`, `ξ + λ sinh((Φ⁻¹(p) − γ)/δ)`.
pub(super) fn ppf(p: f64, theta: &Theta) -> f64 {
    let lam = libm::exp(theta[1]);
    let del = libm::exp(theta[3]);
    let w = ndtri(p);
    theta[0] + lam * libm::sinh((w - theta[2]) / del)
}

/// The lower expected shortfall at level `α`: `E[X | X ≤ ppf(α)]`.
pub(super) fn lower_es(alpha: f64, theta: &Theta) -> f64 {
    let lam = libm::exp(theta[1]);
    let del = libm::exp(theta[3]);
    let gam = theta[2];
    let a = ndtri(alpha);
    let pre = libm::exp(0.5 / (del * del));
    let tail = libm::exp(-gam / del) * norm_cdf(a - 1.0 / del)
        - libm::exp(gam / del) * norm_cdf(a + 1.0 / del);
    theta[0] + lam * 0.5 * pre * tail / alpha
}

/// The expected information per unit weight at `θ`, packed as `observed`
/// is: the module docs' quadrature.
pub(super) fn expected_info(theta: &Theta) -> Packed {
    let lam = libm::exp(theta[1]);
    let del = libm::exp(theta[3]);
    let gam = theta[2];
    let h = (0.5 * del).min(0.5);
    let n = libm::ceil(9.0 / h) as i64;
    let mut acc = [0.0f64; 10];
    let mut mass = 0.0;
    for k in -n..=n {
        let u = k as f64 * h;
        let wt = libm::exp(-0.5 * u * u);
        let w = (u - gam) / del;
        // tanh w and sech w from e^{−|w|}, which never overflows.
        let e = libm::exp(-w.abs());
        let e2 = e * e;
        let th = (1.0 - e2) / (1.0 + e2) * w.signum();
        let sech = 2.0 * e / (1.0 + e2);
        let a = th + del * u;
        // The standardized scores (λ = 1): G = −sech·(tanh w + δu).
        let sc = [sech * a, th * a - 1.0, -u, 1.0 - del * w * u];
        for (acc, v) in acc.iter_mut().zip(outer(&sc)) {
            *acc += wt * v;
        }
        mass += wt;
    }
    // The location's entries carry 1/λ for each location index.
    let scale = [
        1.0 / (lam * lam),
        1.0 / lam,
        1.0 / lam,
        1.0 / lam,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
    ];
    let mut out = [0.0; 10];
    for k in 0..10 {
        out[k] = acc[k] / mass * scale[k];
    }
    out
}

/// The start's tail `δ₀`: an excess kurtosis of `(x − 1)(x + 3)/2 = 1.51`
/// with `x = e^{2/δ²}`, no skew (`γ₀ = 0`).
pub(super) const DELTA_START: f64 = 2.0;
/// Johnson's SU as `dist_fit` fits it ([`Family4`]).
pub(super) struct JohnsonSu;

impl Family4 for JohnsonSu {
    /// The tail's search, `δ ∈ [¼, 100]` in `ln δ`: at `δ = 100` the excess
    /// kurtosis is `4·10⁻⁴`, the normal's to the resolution of any sample a
    /// stream holds, and at `δ = ¼` it is about `e^{64}`.
    const LO: f64 = -1.386_294_361_119_890_6; // ln ¼
    const HI: f64 = 4.605_170_185_988_092; // ln 100

    fn eval(y: f64, theta: &Theta) -> Option<(f64, [f64; 4])> {
        let ll = log_density(y, theta);
        let sc = scores(y, theta);
        (ll.is_finite() && sc.iter().all(|v| v.is_finite())).then_some((ll, sc))
    }

    fn info(theta: &Theta) -> Option<Packed> {
        let i = expected_info(theta);
        i.iter().all(|v| v.is_finite()).then_some(i)
    }

    /// The row's observed information: every entry is bounded at a data
    /// point. Where it is not finite, the expected.
    fn curvature(y: f64, theta: &Theta, info: &Packed) -> Packed {
        let o = observed(y, theta);
        if o.iter().all(|v| v.is_finite()) {
            o
        } else {
            *info
        }
    }

    /// `ξ₀` the location, `γ₀ = 0`, `δ₀` [`DELTA_START`], and `λ₀` the scale
    /// whose variance `λ² (e^{2/δ²} − 1)/2` is `var`.
    fn start(loc: f64, var: f64) -> Option<Theta> {
        let x = libm::exp(2.0 / (DELTA_START * DELTA_START));
        let ln_lam = 0.5 * libm::log(2.0 * var / (x - 1.0));
        let theta = [loc, ln_lam, 0.0, libm::log(DELTA_START)];
        theta.iter().all(|v| v.is_finite()).then_some(theta)
    }
}

#[cfg(test)]
mod tests;
