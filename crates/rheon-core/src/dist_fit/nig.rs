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
//!   1, past the median, so a tail never cancels), read outright (below) where
//!   the integrand falls too steeply for ten points a panel;
//! - the **quantile**, Newton's method on the logarithm of that tail
//!   integral, in `τ`, each step's integral carried from the last while the
//!   rounding carried moves the root by less than the solve's tolerance,
//!   and the tail read outright after that (below);
//! - the **lower expected shortfall** `E[x | x ≤ q_α] = (1/α) ∫ sinh τ w(τ)
//!   dτ` below `asinh q_α`;
//! - the **expected information**, the mean outer product of the scores, the
//!   weights normalized to sum to 1.
//!
//! **A far tail, outright.** Carried from `τ₀`, where the tail is about ½, a
//! tail of `10⁻⁹` holds a few `10⁻¹⁶` of absolute rounding, and below that
//! it is all rounding: the solve once stalled there and returned a quantile
//! that repeated, reversed or ran to `−3·10¹⁷³`. Past `τ` on the far side of
//! `τ₀`, at a distance `d₀`, the tail is read whole in `u = cosh(t − τ₀)`
//! and `v = ζ (u − cosh d₀)`, where the exponent is linear:
//!
//! ```text
//! P = e^{−ζ (cosh d₀ − 1)}/ζ · (a/π) ∫₀^∞ K₁ₑ(a cosh t) e^{−v} / √(u² − 1) dv
//! ```
//!
//! `t = τ₀ ∓ acosh u`, its logarithm formed whole, so a tail below the
//! smallest double still has its digits. Its integrand's one singularity
//! near the path is `u = 1`, at `v = −ζ (cosh d₀ − 1)`: twenty-point
//! Gauss–Legendre on panels each twice as wide as their distance from it
//! (an error bound of `(2 + √3)⁻⁴⁰ = 10⁻²³`, Bernstein's ellipse) and at
//! most 20 wide (on `e⁻ᵛ`, `4·10⁻¹⁹`), to `v = 40` and until a panel adds
//! less than the sum's rounding. The shortfall at a level so solved is the same integral
//! of `sinh t`. A quantile whose solve does not meet its tolerance within
//! its steps is not reported ([`Levels`]).
//!
//! **Math library.** Calls `libm` alongside [`super`] because the start
//! optimizer stops on rounding comparisons and the recursive Fisher steps
//! accumulate across rows.

use std::sync::OnceLock;

use super::fit4::{Family4, Packed, outer};
use crate::special::{bessel_k01e, bessel_k1e};

/// `θ = (loc, ln scale, b, ln ζ)`.
pub(super) type Theta = [f64; 4];

/// `ln π`.
const LN_PI: f64 = 1.144_729_885_849_400_2;
/// The exponent at which a tail's integral is cut: `e⁻⁵⁰` of the peak.
const CUT: f64 = 50.0;
/// The most the exponent may fall across one panel for its ten points to
/// follow it: their error on `∫ e⁻ᵘ du` over `[0, 10]` is `5·10⁻¹²` of it, over
/// `[0, 20]` `2·10⁻⁷`, and over `[0, 51]` `2·10⁻³`. Read outright a tail takes
/// up to four times as long, so the panels are kept to where a tail is past
/// `10⁻⁵` (`ζ = 4`) to `10⁻⁸` (`ζ = 0.05`), further out than nearly every row.
const FOLLOWED: f64 = 20.0;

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

/// The `N`-point Gauss–Legendre nodes and weights on `[−1, 1]`, by Newton's
/// method on `P_N` from Tricomi's estimates of its roots.
fn gauss_legendre<const N: usize>() -> [(f64, f64); N] {
    let n = N;
    let mut out = [(0.0, 0.0); N];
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
}

/// The ten-point rule, the panels' and the information's.
fn legendre() -> &'static [(f64, f64); 10] {
    static NODES: OnceLock<[(f64, f64); 10]> = OnceLock::new();
    NODES.get_or_init(gauss_legendre::<10>)
}

/// The twenty-point rule, a far tail's ([`Grid::far`]).
fn legendre20() -> &'static [(f64, f64); 20] {
    static NODES: OnceLock<[(f64, f64); 20]> = OnceLock::new();
    NODES.get_or_init(gauss_legendre::<20>)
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

    /// The tail beyond `τ` on its far side from `τ₀` (below it where
    /// `lower`), read outright (the module docs): `(ln P, |d ln P/dτ|,
    /// E[sinh t | the tail])`, the mean computed only where `mean`. None
    /// where `τ` is not past `τ₀` on that side, or the quadrature does not
    /// close.
    fn far(&self, tau: f64, lower: bool, mean: bool) -> Option<(f64, f64, f64)> {
        let d0 = if lower {
            self.tau0 - tau
        } else {
            tau - self.tau0
        };
        let sh = libm::sinh(0.5 * d0);
        // u − 1 at v = 0, and v's distance to the singularity at u = 1.
        let m0 = 2.0 * sh * sh;
        let dist = self.zeta * m0;
        if !(dist > 0.0 && dist.is_finite()) {
            return None;
        }
        let (mut v, mut i_sum, mut j_sum) = (0.0f64, 0.0f64, 0.0f64);
        for _ in 0..FAR_PANELS {
            #[cfg(test)]
            {
                FAR_PANELS_TAKEN.with(|c| c.set(c.get() + 1));
            }
            let width = (2.0 * (v + dist)).min(20.0);
            let mid = v + 0.5 * width;
            let (mut pi, mut pj) = (0.0, 0.0);
            for &(z, wt) in legendre20() {
                let vv = mid + 0.5 * width * z;
                let m = m0 + vv / self.zeta;
                let root = libm::sqrt(m * (m + 2.0));
                let d = libm::log1p(m + root);
                let t = if lower { self.tau0 - d } else { self.tau0 + d };
                let h = wt * bessel_k1e(self.a * libm::cosh(t)) / root * libm::exp(-vv);
                pi += h;
                if mean {
                    pj += h * libm::sinh(t);
                }
            }
            let (pi, pj) = (0.5 * width * pi, 0.5 * width * pj);
            i_sum += pi;
            j_sum += pj;
            v += width;
            if v >= 40.0
                && pi <= 0.5 * f64::EPSILON * i_sum
                && pj.abs() <= 0.5 * f64::EPSILON * j_sum.abs()
            {
                let ln_p =
                    -dist - libm::log(self.zeta) + libm::log(self.a / std::f64::consts::PI * i_sum);
                let slope = self.zeta * bessel_k1e(self.a * libm::cosh(tau)) / i_sum;
                return (ln_p.is_finite() && slope.is_finite()).then_some((
                    ln_p,
                    slope,
                    j_sum / i_sum,
                ));
            }
        }
        None
    }

    /// `P(x ≤ sinh τ)` below `τ₀`, `P(x > sinh τ)` above it: the tail that
    /// does not cancel, and which one. Read outright ([`Grid::far`]) where the
    /// exponent falls by more than [`FOLLOWED`] across the panel at `τ`,
    /// `ζ (cosh(d + h) − cosh d)` at a distance `d` from `τ₀` and a width `h`.
    fn tail(&self, tau: f64) -> (f64, bool) {
        let lower = tau <= self.tau0;
        let h = 0.5 * self.panel;
        let d = (tau - self.tau0).abs();
        if 2.0 * self.zeta * libm::sinh(d + h) * libm::sinh(h) > FOLLOWED
            && let Some((ln_p, _, _)) = self.far(tau, lower, false)
        {
            return (libm::exp(ln_p), lower);
        }
        if lower {
            (self.integral(self.lo(tau), tau, |_| 1.0), true)
        } else {
            (self.integral(tau, self.hi(tau), |_| 1.0), false)
        }
    }
}

/// The distribution function at `x`.
pub(super) fn cdf(x: f64, theta: &Theta) -> f64 {
    cdf_sf(x, theta).0
}

/// `(F(x), S(x))`, exact in both tails.
pub(super) fn cdf_sf(x: f64, theta: &Theta) -> (f64, f64) {
    let g = Grid::of(theta);
    let tau = libm::asinh((x - theta[0]) / libm::exp(theta[1]));
    match g.tail(tau) {
        (p, true) => (p, 1.0 - p),
        (p, false) => (1.0 - p, p),
    }
}

/// The most panels a far tail's quadrature takes: from a singularity
/// `10⁻³⁰⁰` away, each panel three times as far from it as the last, to
/// `v = 40` in panels of 20, is under 640.
const FAR_PANELS: usize = 1_000;

/// The most Newton steps a quantile's solve takes, each at most two panels
/// (`τ` from `τ₀` to the quantile of `10⁻³⁰⁰` is under 30 panels on every
/// shape of the fit's box).
const STEPS: usize = 200;

#[cfg(test)]
thread_local! {
    /// The step cap a test may lower, to read a solve that does not meet
    /// its tolerance.
    pub(super) static STEPS_CAP: std::cell::Cell<usize> = const { std::cell::Cell::new(STEPS) };
}

#[cfg(test)]
thread_local! {
    /// The panels far tails have summed on this thread: a far tail refused
    /// before its quadrature sums none.
    pub(super) static FAR_PANELS_TAKEN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(not(test))]
fn steps() -> usize {
    STEPS
}

#[cfg(test)]
fn steps() -> usize {
    STEPS_CAP.with(std::cell::Cell::get)
}

/// A level's solve: the standardized quantile's `τ`, and whether its tail
/// was read outright ([`Grid::far`]), so the shortfall reads it so too.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Solved {
    tau: f64,
    far: bool,
}

/// The standardized quantile's `τ` at `p`: Newton's method on the log of the
/// tail integral (`ln P(x ≤ sinh τ) = ln p` in the lower half, `ln P(x >
/// sinh τ) = ln(1 − p)` in the upper), from `τ₀`, a step held to two panels.
/// Each step's integral is carried from the last, with a bound on the
/// rounding it has taken on (a unit roundoff of each operand a step). Where
/// that bound reaches the tail's own size, or a second step fails to reduce
/// the residual `|ln P − ln p|` (the carried tail no longer moves with `τ`,
/// or a strip too coarse for the tail's fall left the solve in a
/// two-cycle), the tail is read outright ([`Grid::far`]) at each step from
/// there, and the step is Newton's on `ln(−ln P)`, near-linear far out.
/// Where the solve converges on a carried tail whose bound, over the
/// density, could move the root by more than the tolerance, it is polished
/// so from there. None where the steps do not meet the tolerance.
fn ppf_tau(p: f64, g: &Grid) -> Option<Solved> {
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
    // The rounding the carried tail has taken on since it was read whole.
    let mut carried = 0.0;
    // `(ln P, |d ln P/dτ|)` once the tail is read outright.
    let mut far: Option<(f64, f64)> = None;
    // The density at the step's start, where the tail is carried; the last
    // residual `|ln P − ln p|`, and whether one step has already failed to
    // reduce it (the first step across the root may; on the concave `ln P`
    // Newton closes in monotonically after it).
    let mut w = f64::NAN;
    let mut residual = f64::INFINITY;
    let mut rose = false;
    for _ in 0..steps() {
        let (ln_tail, rate) = match far {
            Some(f) => f,
            None => {
                w = g.w(tau);
                let r = (libm::log(tail) - ln_target).abs();
                let no_progress = r.is_nan() || r >= residual;
                let stalled = no_progress && rose;
                rose |= no_progress;
                residual = r;
                if tail.is_nan() || tail <= carried || stalled {
                    // The carried rounding reaches the tail's own size, or
                    // a second step has failed to close in on the root.
                    match g.far(tau, lower, false) {
                        Some((ln_p, rate, _)) => far = Some((ln_p, rate)),
                        None => {
                            // Not past τ₀ on the tail's side: the tail read
                            // whole on the panels.
                            tail = if lower {
                                g.integral(g.lo(tau), tau, |_| 1.0)
                            } else {
                                g.integral(tau, g.hi(tau), |_| 1.0)
                            };
                            carried = 0.0;
                        }
                    }
                }
                far.unwrap_or((libm::log(tail), w / tail))
            }
        };
        // d ln(tail)/dτ = ± w / tail.
        let slope = if lower { rate } else { -rate };
        let mut step = if far.is_some() && ln_tail < 0.0 {
            // Read whole, the tail's log of its log is near-linear in `τ`
            // far out (`ln P ≈ −ζ cosh(τ − τ₀)`): Newton on it.
            -(libm::log(-ln_tail) - libm::log(-ln_target)) * ln_tail / slope
        } else {
            -(ln_tail - ln_target) / slope
        };
        let cap = 2.0 * g.panel;
        if !step.is_finite() {
            step = if (ln_tail > ln_target) == lower {
                -cap
            } else {
                cap
            };
        }
        step = step.clamp(-cap, cap);
        let next = tau + step;
        if far.is_none() {
            let inc = if step > 0.0 {
                g.integral(tau, next, |_| 1.0)
            } else {
                -g.integral(next, tau, |_| 1.0)
            };
            tail = if lower { tail + inc } else { tail - inc };
            carried += 0.5 * f64::EPSILON * (tail.abs() + inc.abs());
        }
        tau = next;
        if step.abs() <= 1e-14 * tau.abs().max(1.0) {
            if far.is_none() && carried > 1e-14 * tau.abs().max(1.0) * w {
                // Converged on a carried tail whose rounding could move the
                // root by more than the tolerance: polished on the tail read
                // whole, from here.
                match g.far(tau, lower, false) {
                    Some((ln_p, rate, _)) => {
                        far = Some((ln_p, rate));
                        continue;
                    }
                    None => {
                        tail = f64::NAN;
                        continue;
                    }
                }
            }
            return Some(Solved {
                tau,
                far: far.is_some(),
            });
        }
        if far.is_some() {
            match g.far(tau, lower, false) {
                Some((ln_p, rate, _)) => far = Some((ln_p, rate)),
                None => {
                    // A step back past τ₀: carried again from the tail whole.
                    far = None;
                    tail = f64::NAN;
                }
            }
        }
    }
    None
}

/// The quantile at `p`.
#[cfg(test)]
pub(super) fn ppf(p: f64, theta: &Theta) -> f64 {
    Levels::of(theta).ppf(p)
}

/// The lower expected shortfall at level `α`: `E[y | y ≤ ppf(α)]`.
#[cfg(test)]
pub(super) fn lower_es(alpha: f64, theta: &Theta) -> f64 {
    Levels::of(theta).lower_es(alpha)
}

/// A row's quantiles and shortfalls at one fit: each level's `τ` solved
/// once, so a shortfall at a level a quantile is also asked at reads that
/// quantile's solve, where it once solved it again. A level whose solve
/// does not meet its tolerance reads not a number, and [`Levels::withheld`]
/// says one did.
pub(super) struct Levels {
    g: Grid,
    loc: f64,
    scale: f64,
    /// The levels solved so far and their solves.
    solved: Vec<(f64, Option<Solved>)>,
}

impl Levels {
    pub(super) fn of(theta: &Theta) -> Self {
        Self {
            g: Grid::of(theta),
            loc: theta[0],
            scale: libm::exp(theta[1]),
            solved: Vec::new(),
        }
    }

    fn solve(&mut self, p: f64) -> Option<Solved> {
        if let Some(&(_, s)) = self.solved.iter().find(|(q, _)| q.to_bits() == p.to_bits()) {
            return s;
        }
        let s = ppf_tau(p, &self.g);
        self.solved.push((p, s));
        s
    }

    /// Whether a level asked so far did not meet its solve's tolerance.
    pub(super) fn withheld(&self) -> bool {
        self.solved.iter().any(|(_, s)| s.is_none())
    }

    pub(super) fn ppf(&mut self, p: f64) -> f64 {
        match self.solve(p) {
            Some(s) => self.loc + self.scale * libm::sinh(s.tau),
            None => f64::NAN,
        }
    }

    pub(super) fn lower_es(&mut self, alpha: f64) -> f64 {
        let Some(s) = self.solve(alpha) else {
            return f64::NAN;
        };
        if s.far && alpha <= 0.5 {
            // `(1/α) ∫ sinh t w` below the quantile: the tail's mean of
            // `sinh t` times the tail over `α`, both from the integral the
            // solve read.
            if let Some((ln_p, _, mean)) = self.g.far(s.tau, true, true) {
                return self.loc + self.scale * mean * libm::exp(ln_p - libm::log(alpha));
            }
        }
        let m = self.g.integral(self.g.lo(s.tau), s.tau, libm::sinh);
        self.loc + self.scale * m / alpha
    }
}

/// The expected information per unit weight at `θ`, packed as `fit4` reads
/// it: the scores' mean outer product, by the module docs' quadrature.
#[cfg(test)]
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

/// The expected information per unit weight in the coordinates `φ` with
/// `J = ∂θ/∂φ` (`jac`, row by row), packed as `fit4` reads it: the module
/// docs' quadrature, each node's scores in `θ` taken to `φ` by `Jᵀ` before
/// their outer product, so a sum of positive multiples of outer products,
/// positive semi-definite to its rounding (Johnson's SU's form).
fn expected_info_phi(theta: &Theta, jac: &[[f64; 4]; 4]) -> Packed {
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
            let sc = [
                -d / s,
                -1.0 - x * d,
                aa * g.b / g.a + x,
                g.zeta * (aa * g.zeta / g.a + 1.0),
            ];
            let sp: [f64; 4] = std::array::from_fn(|c| (0..4).map(|r| jac[r][c] * sc[r]).sum());
            for (a, v) in acc.iter_mut().zip(outer(&sp)) {
                *a += m * v;
            }
            mass += m;
        }
    }
    acc.map(|v| v / mass)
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
    const LO_IS_LIMIT: bool = false;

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
        let sc = [0, 1, 2, 3].map(|c| (0..4).map(|r| j[r][c] * g[r]).sum::<f64>());
        (ll.is_finite() && sc.iter().all(|v| v.is_finite())).then_some((ll, sc))
    }

    /// The information in `φ`, by [`expected_info_phi`]: each node's scores
    /// taken to `φ` before their outer product. Formed as `Jᵀ I(θ) J` after
    /// the quadrature, scipy's `I(θ)` toward the normal at a large skew
    /// (`ζ` past about 2,500, `|τ₀|` past about 2.6, inside the fit's box)
    /// is all but singular, and the product's rounding left a direction of
    /// negative curvature, `10⁻¹²` of the largest, which the trusted-share
    /// statistic `ḡᵀ I⁻¹ ḡ` could read below 0 and so as converged.
    fn info(phi: &Theta) -> Option<Packed> {
        let th = Self::scipy(phi);
        if !th.iter().all(|v| v.is_finite()) {
            return None;
        }
        let i = expected_info_phi(&th, &Self::jacobian(phi));
        i.iter().all(|v| v.is_finite()).then_some(i)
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
mod definition_tests;
#[cfg(test)]
mod mutant_tests;
#[cfg(test)]
mod tests;
