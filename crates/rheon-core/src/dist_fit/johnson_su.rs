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
//!
//! **Math library.** Calls `libm` alongside [`super`] because the start
//! optimizer stops on rounding comparisons and the recursive Fisher steps
//! accumulate across rows.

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

/// The distribution function at `x`.
pub(super) fn cdf(x: f64, theta: &Theta) -> f64 {
    let (_, _, u, _, _, _) = transform(x, theta);
    norm_cdf(u)
}

/// `(F(x), S(x))`, exact in both tails.
pub(super) fn cdf_sf(x: f64, theta: &Theta) -> (f64, f64) {
    let (_, _, u, _, _, _) = transform(x, theta);
    (norm_cdf(u), norm_cdf(-u))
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

/// The expected information per unit weight at `θ` in scipy's coordinates,
/// packed `[ξξ, ξ·lnλ, ξγ, ξ·lnδ, lnλ·lnλ, lnλ·γ, lnλ·lnδ, γγ, γ·lnδ, lnδ·lnδ]`:
/// the module docs' quadrature, the oracle of [`expected_info_phi`] where
/// the product `Jᵀ I J` does not cancel.
#[cfg(test)]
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

/// The expected information per unit weight in the stepped coordinates
/// `φ` of [`JsuFamily`], packed as [`expected_info`] is: the same quadrature, each
/// node's scores in `θ` taken to `φ` by `Jᵀ` before their outer product, so
/// the small information of the shape's coordinates toward the normal is
/// summed from small terms rather than left as the difference of large
/// ones (`Jᵀ I(θ) J`, whose `θ`-information is all but singular there).
fn expected_info_phi(theta: &Theta, jac: &[[f64; 4]; 4]) -> Packed {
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
        let e = libm::exp(-w.abs());
        let e2 = e * e;
        let th = (1.0 - e2) / (1.0 + e2) * w.signum();
        let sech = 2.0 * e / (1.0 + e2);
        let a = th + del * u;
        let sc = [sech * a / lam, th * a - 1.0, -u, 1.0 - del * w * u];
        let sp: [f64; 4] = std::array::from_fn(|c| (0..4).map(|r| jac[r][c] * sc[r]).sum());
        for (acc, v) in acc.iter_mut().zip(outer(&sp)) {
            *acc += wt * v;
        }
        mass += wt;
    }
    acc.map(|v| v / mass)
}

/// The start's tail `δ₀`: an excess kurtosis of `(x − 1)(x + 3)/2 = 1.51`
/// with `x = e^{2/δ²}`, no skew (`γ₀ = 0`).
pub(super) const DELTA_START: f64 = 2.0;

/// Johnson's SU as `dist_fit` fits it ([`Family4`]), in the coordinates
/// `φ = (c, ln σ, Ω, ln δ)`: `σ` the standard deviation, `Ω = γ/δ` the skew
/// (the median's place in `asinh` units, `z_{½} = −sinh Ω`), `δ` the tail,
/// and `c` the mean where the location is fitted ([`JsuFree`]), `ξ` itself
/// where it is fixed ([`JsuAtLoc`]). In scipy's `(ξ, ln λ, γ, ln δ)` the
/// location and the skew, and the scale and the tail, move the mean and the
/// standard deviation together, and the information is all but singular as
/// `δ` grows toward the normal, along a curved ridge: a row's step there,
/// cheap by the quadratic of the rows before it, ran the fit down the ridge
/// for good (one ordinary row of a normal stream moved `δ` from 9.7 to 2.2,
/// and the fit's likelihood stayed hundreds of nats under the normal's for
/// tens of thousands of rows). In `φ` the mean and the standard deviation
/// are coordinates of their own. With `ε = 1/δ²`, `E = e^ε`,
///
/// ```text
/// v = ½ (E − 1)(E cosh 2Ω + 1),   μ₀ = −√E sinh Ω   (the standardized variance and mean)
/// λ = σ/√v,   γ = Ω δ,   ξ = c − λ μ₀  (or c, fixed)
/// ```
pub(super) struct JsuFamily<const MEAN: bool>;

/// The fit with its location fitted: `c` is the mean.
pub(super) type JsuFree = JsuFamily<true>;
/// The fit at a fixed location: `c` is `ξ`.
pub(super) type JsuAtLoc = JsuFamily<false>;

impl<const MEAN: bool> JsuFamily<MEAN> {
    /// `(E, E − 1, cosh 2Ω)` at `φ`, `E = e^{1/δ²}`.
    fn parts(phi: &Theta) -> (f64, f64, f64) {
        let eps = libm::exp(-2.0 * phi[3]);
        (libm::exp(eps), libm::expm1(eps), libm::cosh(2.0 * phi[2]))
    }

    /// scipy's `θ = (ξ, ln λ, γ, ln δ)` at `φ`.
    pub(super) fn scipy(phi: &Theta) -> Theta {
        let (e, em1, c2) = Self::parts(phi);
        let v = 0.5 * em1 * (e * c2 + 1.0);
        let ln_lam = phi[1] - 0.5 * libm::log(v);
        let del = libm::exp(phi[3]);
        let xi = if MEAN {
            let mu0 = -libm::sqrt(e) * libm::sinh(phi[2]);
            phi[0] - libm::exp(ln_lam) * mu0
        } else {
            phi[0]
        };
        [xi, ln_lam, phi[2] * del, phi[3]]
    }

    /// `∂θ/∂φ`, row by row.
    pub(super) fn jacobian(phi: &Theta) -> [[f64; 4]; 4] {
        let (e, em1, c2) = Self::parts(phi);
        let eps = libm::exp(-2.0 * phi[3]);
        let del = libm::exp(phi[3]);
        let (sh, ch) = (libm::sinh(phi[2]), libm::cosh(phi[2]));
        // ∂ln v/∂Ω and ∂ln v/∂ln δ, the latter through ∂ε/∂ln δ = −2ε.
        let lv_om = 2.0 * e * libm::sinh(2.0 * phi[2]) / (e * c2 + 1.0);
        let lv_del = -2.0 * (eps / em1) * e * (2.0 * e * c2 - c2 + 1.0) / (e * c2 + 1.0);
        let ln_lam = [0.0, 1.0, -0.5 * lv_om, -0.5 * lv_del];
        let xi = if MEAN {
            let lam = libm::exp(Self::scipy(phi)[1]);
            let se = libm::sqrt(e);
            let mu0 = -se * sh;
            let mu0_om = -se * ch;
            let mu0_del = se * eps * sh;
            [
                1.0,
                -lam * mu0,
                -lam * (mu0 * ln_lam[2] + mu0_om),
                -lam * (mu0 * ln_lam[3] + mu0_del),
            ]
        } else {
            [1.0, 0.0, 0.0, 0.0]
        };
        [
            xi,
            ln_lam,
            [0.0, 0.0, del, phi[2] * del],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }
}

impl<const MEAN: bool> Family4 for JsuFamily<MEAN> {
    /// The tail's search, `δ ∈ [¼, 100]` in `ln δ`: at `δ = 100` the excess
    /// kurtosis is `4·10⁻⁴`, the normal's to the resolution of any sample a
    /// stream holds, and at `δ = ¼` it is about `e^{64}`.
    const LO: f64 = -1.386_294_361_119_890_6; // ln ¼
    const HI: f64 = 4.605_170_185_988_092; // ln 100
    const LO_IS_LIMIT: bool = true;

    fn natural(phi: &Theta) -> Theta {
        Self::scipy(phi)
    }

    fn eval_natural(y: f64, natural: &Theta) -> (f64, [f64; 4]) {
        (log_density(y, natural), scores(y, natural))
    }

    fn cdf_sf_natural(x: f64, natural: &Theta) -> (f64, f64) {
        cdf_sf(x, natural)
    }

    fn jacobian_at(phi: &Theta) -> [[f64; 4]; 4] {
        Self::jacobian(phi)
    }

    /// The scores in `φ`: `Jᵀ g` with `J = ∂θ/∂φ`.
    fn eval(y: f64, phi: &Theta) -> Option<(f64, [f64; 4])> {
        let th = Self::scipy(phi);
        if !th.iter().all(|v| v.is_finite()) {
            return None;
        }
        let ll = log_density(y, &th);
        let g = scores(y, &th);
        let j = Self::jacobian(phi);
        let sc: [f64; 4] = std::array::from_fn(|c| (0..4).map(|r| j[r][c] * g[r]).sum());
        (ll.is_finite() && sc.iter().all(|v| v.is_finite())).then_some((ll, sc))
    }

    /// The information in `φ`, by [`expected_info_phi`].
    fn info(phi: &Theta) -> Option<Packed> {
        let th = Self::scipy(phi);
        if !th.iter().all(|v| v.is_finite()) {
            return None;
        }
        let i = expected_info_phi(&th, &Self::jacobian(phi));
        i.iter().all(|v| v.is_finite()).then_some(i)
    }

    /// `c₀` the location (the mean, or `ξ = floc`), `σ₀ = √var`, no skew
    /// (`Ω₀ = 0`, so the mean is `ξ` and `σ₀` the standard deviation either
    /// way), and `δ₀` [`DELTA_START`].
    fn start(loc: f64, var: f64) -> Option<Theta> {
        let phi = [loc, 0.5 * libm::log(var), 0.0, libm::log(DELTA_START)];
        phi.iter().all(|v| v.is_finite()).then_some(phi)
    }
}

#[cfg(test)]
mod mutant_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
mod sweep_a_tests;
