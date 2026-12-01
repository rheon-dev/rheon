//! The normal inverse Gaussian (Barndorff-Nielsen 1977; scipy's
//! `norminvgauss`) for `dist_fit`: a normal whose variance is drawn from an
//! inverse Gaussian and whose mean moves with it, so its tails are
//! semi-heavy (exponential, times a power) and may differ left and right. In
//! scipy's form, with `x = (y − loc)/scale`, `q = √(1 + x²)`, the shape `a > 0`
//! and the skew `|b| < a`, and `ζ = √(a² − b²)`:
//!
//! ```text
//! f(y) = a K₁(a q) / (π scale q) · exp(ζ + b x)
//! ```
//!
//! with `K₁` the modified Bessel function of the second kind. The fit is
//! stated in `θ = (loc, ln scale, b, ln ζ)`, unconstrained but for `ζ`'s
//! bounds, with `a = √(ζ² + b²)`; the normal is the limit `ζ → ∞`. The
//! standardized mean is `b/ζ`, the variance `a²/ζ³`, the excess kurtosis
//! `3 (1 + 4b²/a²)/ζ`.
//!
//! **Log density** (per unit weight), with `t = a q` and `K₁ = K₁ₑ e⁻ᵗ` (the
//! scaled form, which never underflows):
//!
//! ```text
//! ℓ = ln a − ln π − ln scale + ln K₁ₑ(t) − ln q − ζ (cosh(asinh x − τ₀) − 1)
//! ```
//!
//! where `ζ cosh(τ − τ₀) = a cosh τ − b sinh τ` with `sinh τ₀ = b/ζ`: the
//! exponent `ζ + b x − a q` in a form with no cancellation when `a` is large.
//!
//! **Scores.** With `R(t) = d ln K₁/dt = −K₀(t)/K₁(t) − 1/t`, `D = ∂ℓ/∂x = a R
//! x/q − x/q² + b` and `A = 1/a + q R` (the derivative of `ln a + ln K₁(a q)`
//! in `a`):
//!
//! ```text
//! ∂ℓ/∂loc = −D/scale,   ∂ℓ/∂ln scale = −1 − x D,
//! ∂ℓ/∂b = A b/a + x,    ∂ℓ/∂ln ζ = ζ (A ζ/a + 1)
//! ```
//!
//! **Integrals.** In `τ = asinh x` the density's mass is
//!
//! ```text
//! f(y) dy = w(τ) dτ,   w(τ) = (a/π) K₁ₑ(a cosh τ) exp(−2ζ sinh²((τ − τ₀)/2))
//! ```
//!
//! which falls doubly exponentially away from `τ₀` and is analytic in a
//! strip about the real line (the nearest singularity is `K₁`'s branch point
//! where `cosh τ = 0`, at `|Im τ| = π/2`). Each integral below is composite
//! Gauss–Legendre on it, ten points a panel and panels of width `min(1,
//! 2/√ζ)` (the bump's width is `1/√ζ`), from `τ₀ − L` to `τ₀ + L` with
//! `ζ (cosh L − 1) = 50`; the nodes are found once by Newton's method on the
//! Legendre polynomial. No closed form exists for any of them:
//!
//! - the **distribution function**, `∫ w` below `asinh x` (above it, and from
//!   1, past the median, so a tail never cancels);
//! - the **quantile**, Newton's method on the logarithm of that tail
//!   integral, in `τ`;
//! - the **lower expected shortfall** `E[x | x ≤ q_α] = (1/α) ∫ sinh τ w(τ)
//!   dτ` below `asinh q_α`;
//! - the **expected information**, the mean outer product of the scores, the
//!   weights normalized to sum to 1.

use std::sync::OnceLock;

use super::fit4::{Family4, Packed, outer};
use crate::special::bessel_k01e;

/// `θ = (loc, ln scale, b, ln ζ)`.
pub(super) type Theta = [f64; 4];

/// `ln π`.
const LN_PI: f64 = 1.144_729_885_849_400_2;
/// The exponent at which a tail's integral is cut: `e⁻⁵⁰` of the peak.
const CUT: f64 = 50.0;

/// The shape `(a, b, ζ, τ₀)` of `θ`.
fn shape(theta: &Theta) -> (f64, f64, f64, f64) {
    let b = theta[2];
    let zeta = libm::exp(theta[3]);
    let a = libm::hypot(zeta, b);
    (a, b, zeta, libm::asinh(b / zeta))
}

/// The standardized log density and the score in `x`, `(ℓ + ln scale, D,
/// A)`, at `x` for the shape `(a, b, ζ, τ₀)`.
fn standard(x: f64, a: f64, b: f64, zeta: f64, tau0: f64) -> (f64, f64, f64) {
    let q = libm::hypot(1.0, x);
    let t = a * q;
    let (k0e, k1e) = bessel_k01e(t);
    let r = -k0e / k1e - 1.0 / t;
    let half = 0.5 * (libm::asinh(x) - tau0);
    let sh = libm::sinh(half);
    let ll = libm::log(a) - LN_PI + libm::log(k1e) - libm::log(q) - 2.0 * zeta * sh * sh;
    let d = a * r * x / q - x / (q * q) + b;
    (ll, d, 1.0 / a + q * r)
}

/// The log density of `y` under `θ`, per unit weight.
pub(super) fn log_density(y: f64, theta: &Theta) -> f64 {
    let (a, b, zeta, tau0) = shape(theta);
    let x = (y - theta[0]) / libm::exp(theta[1]);
    standard(x, a, b, zeta, tau0).0 - theta[1]
}

/// The scores `(∂ℓ/∂loc, ∂ℓ/∂ln scale, ∂ℓ/∂b, ∂ℓ/∂ln ζ)` at `y`.
pub(super) fn scores(y: f64, theta: &Theta) -> [f64; 4] {
    let (a, b, zeta, tau0) = shape(theta);
    let s = libm::exp(theta[1]);
    let x = (y - theta[0]) / s;
    let (_, d, aa) = standard(x, a, b, zeta, tau0);
    [
        -d / s,
        -1.0 - x * d,
        aa * b / a + x,
        zeta * (aa * zeta / a + 1.0),
    ]
}

/// The ten-point Gauss–Legendre nodes and weights on `[−1, 1]`, by Newton's
/// method on `P₁₀` from Tricomi's estimates of its roots.
fn legendre() -> &'static [(f64, f64); 10] {
    static NODES: OnceLock<[(f64, f64); 10]> = OnceLock::new();
    NODES.get_or_init(|| {
        let n = 10usize;
        let mut out = [(0.0, 0.0); 10];
        for (i, slot) in out.iter_mut().enumerate() {
            let mut z = libm::cos(std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5));
            let mut dp = 0.0;
            for _ in 0..100 {
                let (mut p0, mut p1) = (1.0, z);
                for k in 2..=n {
                    let kf = k as f64;
                    let p2 = ((2.0 * kf - 1.0) * z * p1 - (kf - 1.0) * p0) / kf;
                    p0 = p1;
                    p1 = p2;
                }
                dp = n as f64 * (z * p1 - p0) / (z * z - 1.0);
                let dz = p1 / dp;
                z -= dz;
                if dz.abs() < 1e-16 {
                    break;
                }
            }
            *slot = (z, 2.0 / ((1.0 - z * z) * dp * dp));
        }
        out
    })
}

/// The standardized shape a set of integrals is taken at: `a`, `b`, `ζ`,
/// `τ₀`, the half-width `L` and the panel width.
#[derive(Clone, Copy)]
struct Grid {
    a: f64,
    b: f64,
    zeta: f64,
    tau0: f64,
    half: f64,
    panel: f64,
}

impl Grid {
    fn of(theta: &Theta) -> Self {
        let (a, b, zeta, tau0) = shape(theta);
        Self {
            a,
            b,
            zeta,
            tau0,
            half: libm::acosh(1.0 + CUT / zeta),
            panel: (2.0 / libm::sqrt(zeta)).min(1.0),
        }
    }

    /// The mass `w(τ)` of the module docs.
    fn w(&self, tau: f64) -> f64 {
        let k1 = bessel_k01e(self.a * libm::cosh(tau)).1;
        let sh = libm::sinh(0.5 * (tau - self.tau0));
        self.a / std::f64::consts::PI * k1 * libm::exp(-2.0 * self.zeta * sh * sh)
    }

    /// At `x = sinh τ`, the mass `w(τ)` and the score's `D` and `A`
    /// ([`standard`]'s), from one Bessel pair.
    fn node(&self, x: f64) -> (f64, f64, f64) {
        let q = libm::hypot(1.0, x);
        let t = self.a * q;
        let (k0e, k1e) = bessel_k01e(t);
        let r = -k0e / k1e - 1.0 / t;
        let sh = libm::sinh(0.5 * (libm::asinh(x) - self.tau0));
        let w = self.a / std::f64::consts::PI * k1e * libm::exp(-2.0 * self.zeta * sh * sh);
        let d = self.a * r * x / q - x / (q * q) + self.b;
        (w, d, 1.0 / self.a + q * r)
    }

    /// `∫ g(τ) w(τ) dτ` over `[lo, hi]`, composite ten-point Gauss–Legendre on
    /// panels no wider than the grid's.
    fn integral(&self, lo: f64, hi: f64, g: impl Fn(f64) -> f64) -> f64 {
        if hi.is_nan() || lo.is_nan() || hi <= lo {
            return 0.0;
        }
        let n = libm::ceil((hi - lo) / self.panel).max(1.0);
        let width = (hi - lo) / n;
        let mut total = 0.0;
        for k in 0..n as usize {
            let mid = lo + (k as f64 + 0.5) * width;
            let mut panel = 0.0;
            for &(z, wt) in legendre() {
                let tau = mid + 0.5 * width * z;
                panel += wt * g(tau) * self.w(tau);
            }
            total += 0.5 * width * panel;
        }
        total
    }

    fn lo(&self, tau: f64) -> f64 {
        (self.tau0 - self.half).min(tau - 1.0)
    }

    fn hi(&self, tau: f64) -> f64 {
        (self.tau0 + self.half).max(tau + 1.0)
    }

    /// `P(x ≤ sinh τ)` below `τ₀`, `P(x > sinh τ)` above it: the tail that
    /// does not cancel, and which one.
    fn tail(&self, tau: f64) -> (f64, bool) {
        if tau <= self.tau0 {
            (self.integral(self.lo(tau), tau, |_| 1.0), true)
        } else {
            (self.integral(tau, self.hi(tau), |_| 1.0), false)
        }
    }
}

/// The distribution function at `x`.
pub(super) fn cdf(x: f64, theta: &Theta) -> f64 {
    let g = Grid::of(theta);
    let tau = libm::asinh((x - theta[0]) / libm::exp(theta[1]));
    match g.tail(tau) {
        (p, true) => p,
        (p, false) => 1.0 - p,
    }
}

/// The standardized quantile's `τ` at `p`: Newton's method on the log of the
/// tail integral (`ln P(x ≤ sinh τ) = ln p` in the lower half, `ln P(x >
/// sinh τ) = ln(1 − p)` in the upper), from `τ₀`, each step's integral
/// carried from the last; a step is held to two panels.
fn ppf_tau(p: f64, g: &Grid) -> f64 {
    let lower = p <= 0.5;
    let target = if lower { p } else { 1.0 - p };
    let ln_target = libm::log(target);
    // The tail at τ₀ itself, from its own side.
    let mut tau = g.tau0;
    let mut tail = if lower {
        g.integral(g.lo(tau), tau, |_| 1.0)
    } else {
        g.integral(tau, g.hi(tau), |_| 1.0)
    };
    for _ in 0..200 {
        let w = g.w(tau);
        // d ln(tail)/dτ = ± w / tail.
        let slope = if lower { w / tail } else { -w / tail };
        let mut step = -(libm::log(tail) - ln_target) / slope;
        let cap = 2.0 * g.panel;
        if !step.is_finite() {
            step = if (libm::log(tail) > ln_target) == lower {
                -cap
            } else {
                cap
            };
        }
        step = step.clamp(-cap, cap);
        let next = tau + step;
        let inc = if step > 0.0 {
            g.integral(tau, next, |_| 1.0)
        } else {
            -g.integral(next, tau, |_| 1.0)
        };
        tail = if lower { tail + inc } else { tail - inc };
        tau = next;
        if tail.is_nan() || tail <= 0.0 {
            // Overshot past the tail's end: recompute it outright.
            tail = if lower {
                g.integral(g.lo(tau), tau, |_| 1.0)
            } else {
                g.integral(tau, g.hi(tau), |_| 1.0)
            };
        }
        if step.abs() <= 1e-14 * tau.abs().max(1.0) {
            break;
        }
    }
    tau
}

/// The quantile at `p`.
#[cfg(test)]
pub(super) fn ppf(p: f64, theta: &Theta) -> f64 {
    Sweep::of(theta).ppf(p)
}

/// The lower expected shortfall at level `α`: `E[y | y ≤ ppf(α)]`.
#[cfg(test)]
pub(super) fn lower_es(alpha: f64, theta: &Theta) -> f64 {
    Sweep::of(theta).lower_es(alpha)
}

/// One sweep of the panels at a fit, which every level a row reports reads:
/// the mass and the first moment below each panel's edge, summed from the
/// lower end, and the mass above it, summed from the upper, so neither
/// tail is a difference. A level is then a few Newton steps inside the one
/// panel its tail's mass crosses it in, each on a part of that panel; a
/// level whose tail is past the first or last panel's (`e⁻⁵⁰` of the
/// peak's density away) is solved on the tail's own integral as before. A
/// row's levels so cost one sweep and a few panels each, where each level
/// solved from the mode, its shortfall solving it again, cost a sweep of
/// its own.
pub(super) struct Sweep {
    g: Grid,
    loc: f64,
    scale: f64,
    /// The panels' edges, `lo = e₀ < … < e_n = hi`.
    edges: Vec<f64>,
    /// `∫ w` below `e_k`, from the lower end.
    below: Vec<f64>,
    /// `∫ w` above `e_k`, from the upper end.
    above: Vec<f64>,
    /// `∫ sinh τ w` below `e_k`.
    moment: Vec<f64>,
}

impl Sweep {
    pub(super) fn of(theta: &Theta) -> Self {
        let g = Grid::of(theta);
        let (lo, hi) = (g.tau0 - g.half, g.tau0 + g.half);
        let n = libm::ceil((hi - lo) / g.panel).max(1.0) as usize;
        let width = (hi - lo) / n as f64;
        let edges: Vec<f64> = (0..=n).map(|k| lo + k as f64 * width).collect();
        let mut mass = Vec::with_capacity(n);
        let mut first = Vec::with_capacity(n);
        for k in 0..n {
            let mid = lo + (k as f64 + 0.5) * width;
            let (mut p, mut m) = (0.0, 0.0);
            for &(z, wt) in legendre() {
                let tau = mid + 0.5 * width * z;
                let v = wt * g.w(tau);
                p += v;
                m += v * libm::sinh(tau);
            }
            mass.push(0.5 * width * p);
            first.push(0.5 * width * m);
        }
        let mut below = vec![0.0; n + 1];
        let mut moment = vec![0.0; n + 1];
        for k in 0..n {
            below[k + 1] = below[k] + mass[k];
            moment[k + 1] = moment[k] + first[k];
        }
        let mut above = vec![0.0; n + 1];
        for k in (0..n).rev() {
            above[k] = above[k + 1] + mass[k];
        }
        Self {
            g,
            loc: theta[0],
            scale: libm::exp(theta[1]),
            edges,
            below,
            above,
            moment,
        }
    }

    /// The standardized quantile's `τ` at `p`: inside the panel whose
    /// tail's mass crosses `p` (`1 − p` above the median, from the upper
    /// end), safeguarded Newton on that tail's mass; past the outer panels,
    /// [`ppf_tau`].
    fn tau(&self, p: f64) -> f64 {
        let n = self.edges.len() - 1;
        let lower = p <= 0.5;
        // the panel `k` with the tail's mass crossing the target inside it
        let k = if lower {
            (0..n).find(|&k| self.below[k + 1] >= p)
        } else {
            (0..n).rev().find(|&k| self.above[k] >= 1.0 - p)
        };
        // the outer panels hold the cut tails' `e⁻⁵⁰`: a level there is the
        // tail's own solve
        let Some(k) = k.filter(|&k| k > 0 && k < n - 1) else {
            return ppf_tau(p, &self.g);
        };
        let (a, b) = (self.edges[k], self.edges[k + 1]);
        // f(τ): the tail's mass at τ less its target, increasing in τ below
        // the median and decreasing above it.
        let f = |tau: f64| {
            if lower {
                self.below[k] + self.g.integral(a, tau, |_| 1.0) - p
            } else {
                self.above[k + 1] + self.g.integral(tau, b, |_| 1.0) - (1.0 - p)
            }
        };
        let (mut lo, mut hi) = (a, b);
        let mut tau = 0.5 * (a + b);
        for _ in 0..100 {
            let v = f(tau);
            let rising = v > 0.0;
            if rising == lower {
                hi = tau;
            } else {
                lo = tau;
            }
            let slope = if lower { self.g.w(tau) } else { -self.g.w(tau) };
            let mut next = tau - v / slope;
            if !(next > lo && next < hi) {
                next = 0.5 * (lo + hi);
            }
            let step = next - tau;
            tau = next;
            if step.abs() <= 1e-14 * tau.abs().max(1.0) || hi - lo <= 1e-15 * tau.abs().max(1.0) {
                break;
            }
        }
        tau
    }

    pub(super) fn ppf(&self, p: f64) -> f64 {
        self.loc + self.scale * libm::sinh(self.tau(p))
    }

    pub(super) fn lower_es(&self, alpha: f64) -> f64 {
        let tq = self.tau(alpha);
        let n = self.edges.len() - 1;
        let m = match (0..n).find(|&k| self.edges[k + 1] >= tq) {
            Some(k) if self.edges[k] <= tq => {
                self.moment[k] + self.g.integral(self.edges[k], tq, libm::sinh)
            }
            _ => self.g.integral(self.g.lo(tq), tq, libm::sinh),
        };
        self.loc + self.scale * m / alpha
    }
}

/// The expected information per unit weight at `θ`, packed as `fit4` reads
/// it: the scores' mean outer product, by the module docs' quadrature.
pub(super) fn expected_info(theta: &Theta) -> Packed {
    let g = Grid::of(theta);
    let s = libm::exp(theta[1]);
    let (lo, hi) = (g.tau0 - g.half, g.tau0 + g.half);
    let n = libm::ceil((hi - lo) / g.panel).max(1.0);
    let width = (hi - lo) / n;
    let mut acc = [0.0f64; 10];
    let mut mass = 0.0;
    for k in 0..n as usize {
        let mid = lo + (k as f64 + 0.5) * width;
        for &(z, wt) in legendre() {
            let tau = mid + 0.5 * width * z;
            let x = libm::sinh(tau);
            // One Bessel pair a node: the mass and the scores both read
            // `K₀, K₁` at `a q`, `q = √(1 + x²) = cosh τ`.
            let (m, d, aa) = g.node(x);
            let m = wt * m;
            // The standardized scores (scale 1, loc 0).
            let sc = [
                -d,
                -1.0 - x * d,
                aa * g.b / g.a + x,
                g.zeta * (aa * g.zeta / g.a + 1.0),
            ];
            for (a, v) in acc.iter_mut().zip(outer(&sc)) {
                *a += m * v;
            }
            mass += m;
        }
    }
    let loc = [1.0 / (s * s), 1.0 / s, 1.0 / s, 1.0 / s];
    let mut out = [0.0; 10];
    for (k, o) in out.iter_mut().enumerate() {
        let f = if k < 4 { loc[k] } else { 1.0 };
        *o = acc[k] / mass * f;
    }
    out
}

/// The start's tail `ζ₀ = 2` with `b₀ = 0`: an excess kurtosis of `3/ζ₀ = 1.5`,
/// Johnson's SU's at its start.
pub(super) const ZETA_START: f64 = 2.0;

/// The coordinates the fit steps in, `φ = (c, ln σ, τ₀, ln ζ)`: `σ` the
/// standard deviation, `τ₀ = asinh(b/ζ)` the skew (`b/a = tanh τ₀`), and
/// `c` the mean where the location is fitted ([`NigFree`]), `loc` itself
/// where it is fixed ([`NigAtLoc`]). In scipy's `(loc, ln scale, b, ln ζ)`
/// the location and the skew, and the scale and the tail, move the mean and
/// the standard deviation together, and the information is all but singular
/// as `ζ` grows toward the normal: a row's step there ran `b` and `loc` off
/// along that ridge. In `φ` the mean and the standard deviation are
/// coordinates of their own:
///
/// ```text
/// scale = σ √ζ / cosh τ₀,   b = ζ sinh τ₀,   loc = c − scale sinh τ₀  (or c, fixed)
/// ```
pub(super) struct NigFamily<const MEAN: bool>;

/// The fit with its location fitted: `c` is the mean.
pub(super) type NigFree = NigFamily<true>;
/// The fit at a fixed location: `c` is `loc`.
pub(super) type NigAtLoc = NigFamily<false>;

impl<const MEAN: bool> NigFamily<MEAN> {
    /// scipy's `θ = (loc, ln scale, b, ln ζ)` at `φ`.
    fn scipy(phi: &Theta) -> Theta {
        let (sh, ch) = (libm::sinh(phi[2]), libm::cosh(phi[2]));
        let ln_s = phi[1] + 0.5 * phi[3] - libm::log(ch);
        let loc = if MEAN {
            phi[0] - libm::exp(ln_s) * sh
        } else {
            phi[0]
        };
        [loc, ln_s, libm::exp(phi[3]) * sh, phi[3]]
    }

    /// `∂θ/∂φ`, row by row.
    fn jacobian(phi: &Theta) -> [[f64; 4]; 4] {
        let (sh, ch) = (libm::sinh(phi[2]), libm::cosh(phi[2]));
        let zeta = libm::exp(phi[3]);
        let s = libm::exp(Self::scipy(phi)[1]);
        let loc = if MEAN {
            [1.0, -s * sh, -s / ch, -0.5 * s * sh]
        } else {
            [1.0, 0.0, 0.0, 0.0]
        };
        [
            loc,
            [0.0, 1.0, -sh / ch, 0.5],
            [0.0, 0.0, zeta * ch, zeta * sh],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }
}

impl<const MEAN: bool> Family4 for NigFamily<MEAN> {
    /// The tail's search, `ζ ∈ [0.01, 10⁴]` in `ln ζ`: at `ζ = 10⁴` the excess
    /// kurtosis is at most `1.5·10⁻³`, the normal's to the resolution of any
    /// sample a stream holds; at `ζ = 0.01` the tails are near the Cauchy's.
    const LO: f64 = -4.605_170_185_988_091; // ln 0.01
    const HI: f64 = 9.210_340_371_976_184; // ln 10⁴

    fn natural(phi: &Theta) -> Theta {
        Self::scipy(phi)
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
        let sc = [0, 1, 2, 3].map(|c| (0..4).map(|r| j[r][c] * g[r]).sum::<f64>());
        (ll.is_finite() && sc.iter().all(|v| v.is_finite())).then_some((ll, sc))
    }

    /// The information in `φ`: `Jᵀ I(θ) J`.
    fn info(phi: &Theta) -> Option<Packed> {
        let th = Self::scipy(phi);
        if !th.iter().all(|v| v.is_finite()) {
            return None;
        }
        let i = super::fit4::full(&expected_info(&th));
        let j = Self::jacobian(phi);
        let mut out = [0.0; 10];
        let mut k = 0;
        for a in 0..4 {
            for b in a..4 {
                let mut v = 0.0;
                for r in 0..4 {
                    for c in 0..4 {
                        v += j[r][a] * i[r][c] * j[c][b];
                    }
                }
                out[k] = v;
                k += 1;
            }
        }
        out.iter().all(|v| v.is_finite()).then_some(out)
    }

    /// `c₀` the location (the mean, or `floc`), `σ₀ = √var`, no skew, and
    /// `ζ₀` [`ZETA_START`]: with `τ₀ = 0` the mean is `loc`, so `σ₀` is the
    /// standard deviation either way.
    fn start(loc: f64, var: f64) -> Option<Theta> {
        let phi = [loc, 0.5 * libm::log(var), 0.0, libm::log(ZETA_START)];
        phi.iter().all(|v| v.is_finite()).then_some(phi)
    }
}

#[cfg(test)]
mod tests;
