//! Gamma distribution for `dist_fit`, matching `scipy.stats.gamma`:
//! with fixed lower bound `floc` (default `0.0`), shape `a > 0` (`a_<t>`) and
//! `scale = θ > 0`, for `x = y − floc > 0`,
//!
//! ```text
//! ln f(y) = (a − 1) ln x − x / θ − a ln θ − ln Γ(a)
//! ```
//!
//! **Continuous fit (`resolution = None`).** Exact one-pass weighted MLE from
//! two [`crate::EwDiag`] accumulators on `x = y − floc` and `ln(x)` (64 bytes
//! per target, no start buffer, exact shard merge):
//!
//! ```text
//! S = ln(mean(x)) − mean(ln x) > 0
//! ln a − ψ(a) = S,    scale = mean(x) / a
//! ```
//!
//! solved to full double precision via safeguarded Newton in `u = 1/a` using
//! cancellation-free shift and asymptotic forms for `ln a − ψ(a)` and its
//! derivative `1/a − ψ′(a)`.
//!
//! **Lattice fit (`resolution = Some(h)`).** When `resolution = h > 0` is set,
//! `y = floc` is legal (`[floc, floc + h/2]` has probability `P(a, h/(2θ))`),
//! and the model fits the interval likelihood in `θ_p = (ln scale, ln a)` via
//! [`super::fit2::Fit2`].
//!
//! **Math library.** Calls `libm` alongside [`super`] because the start
//! optimizer stops on rounding comparisons and the recursive Fisher steps
//! accumulate across rows.

use super::fit2::{Family2, Packed2, Theta2};
use super::lattice::{
    GL8, HALF_LN_TAU, Shape, interval_log_prob, interval_prob, mid_pit, positive_lattice_info,
    prob_well_conditioned,
};
use super::start::Start;
use crate::special::{digamma, gamma_p_inv, gamma_pq, gamma_q_inv, gammainc, ln_gamma, trigamma};

/// Euler–Mascheroni constant `γ_E`.
#[allow(clippy::approx_constant)]
const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;
/// Lower bound on shape `a` under lattice `resolution` fitting.
pub(super) const A_MIN: f64 = 0.02;
/// Upper bound on shape `a` under lattice `resolution` fitting.
pub(super) const A_MAX: f64 = 1e6;

/// Stirling's tail `ln Γ(a) − [(a − ½) ln a − a + ½ ln 2π]` for `a ≥ 20`.
fn stirling_tail(a: f64) -> f64 {
    let r = 1.0 / a;
    let r2 = r * r;
    r * (1.0 / 12.0
        + r2 * (-1.0 / 360.0 + r2 * (1.0 / 1260.0 + r2 * (-1.0 / 1680.0 + r2 * (1.0 / 1188.0)))))
}

/// Cancellation-free `(g(a), g′(a))` where `g(a) = ln(a) − ψ(a) > 0` and
/// `g′(a) = 1/a − ψ′(a) < 0` for all `a > 0`.
///
/// Shifts `a` up to `≥ 16` via the exact positive/negative recurrences
/// `g(a) = g(a + 1) + [1/a − ln(1 + 1/a)]` and `g′(a) = g′(a + 1) − 1/(a²(a + 1))`,
/// then evaluates the 7-term Bernoulli asymptotic series with zero cancellation.
pub(super) fn ln_minus_digamma(mut a: f64) -> (f64, f64) {
    let mut g_shift = 0.0;
    let mut gp_shift = 0.0;
    while a < 16.0 {
        let r = 1.0 / a;
        // `r − ln(1 + r)` through `log1p`: the subtraction loses at most
        // `log2(2/r)` bits, 5 at `a < 16`, and `g` stays within 3e-16 of
        // mpmath's; a series cut at `r¹²` had left `r¹³/13` behind (2.6e-12
        // of `g(8)`).
        let term = if a >= 1e-6 {
            r - libm::log1p(r)
        } else {
            // For tiny `a`, `ln(1 + 1/a) = ln(1 + a) − ln(a)` avoids overflow in `1/a`.
            r + libm::log(a) - libm::log1p(a)
        };
        g_shift += term;
        gp_shift -= 1.0 / (a * a * (a + 1.0));
        a += 1.0;
    }
    let r = 1.0 / a;
    let r2 = r * r;
    let g_asym = 0.5 * r
        + r2 * (1.0 / 12.0
            + r2 * (-1.0 / 120.0
                + r2 * (1.0 / 252.0
                    + r2 * (-1.0 / 240.0 + r2 * (1.0 / 132.0 - r2 * (691.0 / 32_760.0))))));
    let gp_asym = -0.5 * r2
        - r * r2
            * (1.0 / 6.0
                + r2 * (-1.0 / 30.0
                    + r2 * (1.0 / 42.0
                        + r2 * (-1.0 / 30.0 + r2 * (5.0 / 66.0 - r2 * (691.0 / 2_730.0))))));
    (g_shift + g_asym, gp_shift + gp_asym)
}

#[cfg(test)]
thread_local! {
    /// The evaluations of `g` this thread's [`solve_shape`] calls have made.
    static SHAPE_EVALS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Exact 1D Gamma MLE shape `a > 0` solving `ln(a) − ψ(a) = s` for `s > 0`,
/// via safeguarded Newton in `u = 1/a` (nearly linear at both ends).
pub(super) fn solve_shape(s: f64) -> Option<f64> {
    if !(s > 0.0 && s.is_finite()) {
        return None;
    }
    let mut u = if s <= 2.0 {
        let a0 = (3.0 - s + libm::sqrt((s - 3.0) * (s - 3.0) + 24.0 * s)) / (12.0 * s);
        1.0 / a0
    } else {
        s + libm::log(s) - EULER_GAMMA
    };
    if !(u > 0.0 && u.is_finite()) {
        return None;
    }
    let mut u_lo = 0.0;
    let mut u_hi = f64::INFINITY;
    for _ in 0..48 {
        let a = 1.0 / u;
        if !(a > 0.0 && a.is_finite()) {
            return None;
        }
        #[cfg(test)]
        SHAPE_EVALS.with(|c| c.set(c.get() + 1));
        let (g, gp) = ln_minus_digamma(a);
        let h = g - s;
        if h < 0.0 {
            u_lo = u;
        } else if h > 0.0 {
            u_hi = u;
        } else {
            return Some(a);
        }
        if h.abs() <= 1e-15 * s {
            return Some(a);
        }
        // `dh/du = -g'(a) / u^2 = a^2 * (-g'(a)) > 0`.
        let dh = -gp * a * a;
        let cand = if dh > 0.0 && dh.is_finite() {
            u - h / dh
        } else {
            f64::NAN
        };
        let next = if cand > u_lo && cand < u_hi {
            cand
        } else if u_hi.is_finite() {
            if u_lo > 0.0 && u_hi > 2.0 * u_lo {
                libm::sqrt(u_lo * u_hi)
            } else {
                0.5 * (u_lo + u_hi)
            }
        } else {
            u * 2.0
        };
        let du = (next - u).abs();
        u = next;
        if du <= 1e-15 * u {
            break;
        }
    }
    let a = 1.0 / u;
    (a > 0.0 && a.is_finite()).then_some(a)
}

/// Cancellation-free `(e^h − 1, e^h − 1 − h)` for finite `h`.
fn expm1_and_minus(h: f64) -> (f64, f64) {
    if h.abs() < 1e-2 {
        let em = h * h * (0.5 + h * (1.0 / 6.0 + h * (1.0 / 24.0 + h / 120.0)));
        (h + em, em)
    } else {
        let eh_m1 = libm::expm1(h);
        (eh_m1, eh_m1 - h)
    }
}

/// Continuous log density `ln f(floc + x)` for `x = y − floc`, cancellation-free
/// at large `a ≥ 20`. Returns `-inf` for `x <= 0`.
pub(super) fn log_density(x: f64, scale: f64, a: f64) -> f64 {
    if !(x > 0.0 && scale > 0.0 && a > 0.0) {
        return f64::NEG_INFINITY;
    }
    let z = x / scale;
    let std_ll = if a >= 20.0 {
        let ratio = z / a;
        let r = (z - a) / a;
        let dev = if r.abs() < 0.1 {
            let r2 = r * r;
            r2 * (0.5
                + r * (-1.0 / 3.0
                    + r * (0.25
                        + r * (-0.2
                            + r * (1.0 / 6.0
                                + r * (-1.0 / 7.0
                                    + r * (0.125 + r * (-1.0 / 9.0 + r * (0.1 - r / 11.0)))))))))
        } else {
            r - libm::log(ratio)
        };
        -HALF_LN_TAU - 0.5 * libm::log(a) - libm::log(ratio) - a * dev - stirling_tail(a)
    } else {
        (a - 1.0) * libm::log(z) - z - ln_gamma(a)
    };
    std_ll - libm::log(scale)
}

/// `(F(floc + x), S(floc + x))` via `gamma_pq`; `(0.0, 1.0)` for `x <= 0`.
pub(super) fn cdf_sf(x: f64, scale: f64, a: f64) -> (f64, f64) {
    if x <= 0.0 || x.is_nan() {
        return (0.0, 1.0);
    }
    gamma_pq(a, x / scale)
}

/// Quantile offset `q_p − floc = scale · P⁻¹(a, p)`, using `Q⁻¹` in the upper
/// half for full tail precision.
pub(super) fn ppf_offset(p: f64, scale: f64, a: f64) -> f64 {
    let z = if p <= 0.5 {
        gamma_p_inv(a, p)
    } else {
        gamma_q_inv(a, 1.0 - p)
    };
    scale * z
}

/// Lower expected shortfall offset `E[X | X ≤ q_α] = scale · a · P(a + 1, z_α) / α`.
pub(super) fn lower_es_offset(alpha: f64, scale: f64, a: f64) -> f64 {
    let z = if alpha <= 0.5 {
        gamma_p_inv(a, alpha)
    } else {
        gamma_q_inv(a, 1.0 - alpha)
    };
    if !z.is_finite() {
        return if z.is_sign_positive() {
            scale * a / alpha
        } else {
            0.0
        };
    }
    scale * a * gammainc(a + 1.0, z) / alpha
}

/// Interval `(mid_pit, ln P_h)` for `y` under lattice step `h > 0`.
pub(super) fn lattice_scores(y: f64, floc: f64, scale: f64, a: f64, h: f64) -> (f64, f64) {
    let half = 0.5 * h;
    let ax = (y - half - floc).max(0.0);
    let bx = (y + half - floc).max(0.0);
    let (fa, sa) = cdf_sf(ax, scale, a);
    let (fb, sb) = cdf_sf(bx, scale, a);
    let pit = mid_pit(fa, fb);
    if bx <= ax || bx.is_nan() || ax.is_nan() {
        return (pit, f64::NEG_INFINITY);
    }
    let p = interval_prob(fa, sa, fb, sb);
    let ll = if prob_well_conditioned(p, fb, sa) {
        libm::log(p)
    } else if ax == 0.0 {
        let zb = bx / scale;
        left_bin_series(a, zb)
            .map(|(ln_p, _)| ln_p)
            .unwrap_or_else(|| {
                if p > 0.0 {
                    libm::log(p)
                } else {
                    f64::NEG_INFINITY
                }
            })
    } else {
        interval_log_prob(
            ax,
            bx,
            |x| cdf_sf(x, scale, a),
            |x| log_density(x, scale, a),
        )
    };
    (pit, ll)
}

/// Exact power series for `P(a, z)` and `∂ ln P(a, z) / ∂a` on `[0, z]` when
/// `z ≤ a + 2`:
///
/// ```text
/// P(a, z) = e^{−z} z^a / Γ(a + 1) · Σ_{k≥0} t_k,    t_0 = 1, t_k = t_{k−1} z / (a + k)
/// ∂ ln P(a, z) / ∂a = ln z − (Σ t_k ψ(a + 1 + k)) / (Σ t_k)
/// ```
///
/// Returns `(ln P(a, z), ∂ ln P(a, z) / ∂a)` without overflow or cancellation
/// even for tiny `z`.
fn left_bin_series(a: f64, z: f64) -> Option<(f64, f64)> {
    if !(a > 0.0 && z > 0.0 && z.is_finite()) {
        return None;
    }
    let mut term = 1.0;
    let mut psi = digamma(a + 1.0);
    let mut s0 = 1.0;
    let mut s1 = psi;
    for k in 1..400 {
        let denom = a + k as f64;
        term *= z / denom;
        psi += 1.0 / denom;
        s0 += term;
        s1 += term * psi;
        if term <= 1e-16 * s0 {
            break;
        }
    }
    if !(s0 > 0.0 && s0.is_finite() && s1.is_finite()) {
        return None;
    }
    let ln_p = a * libm::log(z) - z - ln_gamma(a + 1.0) + libm::log(s0);
    let d_a = libm::log(z) - s1 / s0;
    (ln_p.is_finite() && d_a.is_finite()).then_some((ln_p, d_a))
}

/// Panels [`gamma_positive_bin_gl`] takes over one bin.
const MAX_PANELS: f64 = 16.0;

#[cfg(test)]
thread_local! {
    /// The range and the panel count of this thread's last
    /// [`gamma_positive_bin_gl`].
    static PANELS_LAID: std::cell::Cell<(f64, f64, usize)> =
        const { std::cell::Cell::new((0.0, 0.0, 0)) };
}

/// The part of `[ua, ub]` outside which the density of `u = ln z`, `exp(a u −
/// e^u)`, is under `e^−40` of its largest within.
///
/// That is at `t`, the point of the bin nearest the mode `ln a`. With `A =
/// e^t` the log density falls from it over a distance `d` by
/// ```text
/// left:   (a − A) d + A (e^−d − 1 + d)     a − A ≥ 0 where t > ua
/// right:  (A − a) d + A (e^d − 1 − d)      A − a ≥ 0 where t < ub
/// ```
/// and each term alone gives a `d` that reaches 40: `e^d − 1 − d ≥ d²/2`, and
/// `e^−d − 1 + d` is at least `d²/3` up to `d = 1` and `d − 1` past it. About
/// the mode of a narrow law that is 20 spreads in all, 5 panels.
fn bulk_within(a: f64, ua: f64, ub: f64) -> (f64, f64) {
    const NATS: f64 = 40.0;
    let t = libm::log(a).clamp(ua, ub);
    let at = libm::exp(t);
    // 40 over a slope of 0 is infinite, and the other term's distance stands.
    let left = if at >= 3.0 * NATS {
        libm::sqrt(3.0 * NATS / at)
    } else {
        1.0 + NATS / at
    };
    let left = left.min(NATS / (a - at).max(0.0));
    let right = libm::sqrt(2.0 * NATS / at).min(NATS / (at - a).max(0.0));
    ((t - left).max(ua), (t + right).min(ub))
}

/// Smooth log-space Gauss–Legendre integral over `u = ln z ∈ [ln za, ln zb]`
/// (`za > 0`) for the standardized Gamma density `f_0(z) dz = exp(a u − e^u) / Γ(a) du`:
/// removes any `z^{a−1}` singularity for `a < 1`.
/// Returns `(ln P, E[z − a], E[a (ln z − ψ(a))])` conditional on `z ∈ [za, zb]`.
fn gamma_positive_bin_gl(a: f64, za: f64, zb: f64) -> Option<(f64, f64, f64)> {
    let ua = libm::log(za);
    let ub = libm::log(zb);
    if !(ub > ua && ua.is_finite() && ub.is_finite()) {
        return None;
    }
    // A panel spans at most 1/2, and 4 of the law's spreads `1/√a` in `u`: one
    // over a step of ten spreads read a narrow law at two or three nodes.
    let wanted =
        |ua: f64, ub: f64| libm::ceil(((ub - ua) / 0.5).max((ub - ua) * libm::sqrt(a) / 4.0));
    // Where 16 of them do not span the bin, they are laid over the part of it
    // that holds the law.
    let (ua, ub) = if wanted(ua, ub) > MAX_PANELS {
        bulk_within(a, ua, ub)
    } else {
        (ua, ub)
    };
    let width = ub - ua;
    let panels = wanted(ua, ub).clamp(1.0, MAX_PANELS) as usize;
    #[cfg(test)]
    PANELS_LAID.with(|laid| laid.set((ua, ub, panels)));
    let step = width / panels as f64;
    if a >= 20.0 {
        return gamma_positive_bin_gl_large(a, za, zb, ua, ub, panels, step);
    }
    let lg = ln_gamma(a);
    let psi = digamma(a);
    let mut lmax = f64::NEG_INFINITY;
    for p_idx in 0..panels {
        let u0 = ua + p_idx as f64 * step;
        let mid = u0 + 0.5 * step;
        let half = 0.5 * step;
        for &(node, _) in &GL8 {
            for sign in [-1.0, 1.0] {
                let u = mid + sign * half * node;
                let eu = libm::exp(u);
                if eu.is_finite() {
                    let l = a * u - eu - lg;
                    if l > lmax {
                        lmax = l;
                    }
                }
            }
        }
    }
    if !lmax.is_finite() {
        return None;
    }
    let mut sum_w = 0.0;
    let mut sum_t = 0.0;
    let mut sum_u = 0.0;
    for p_idx in 0..panels {
        let u0 = ua + p_idx as f64 * step;
        let mid = u0 + 0.5 * step;
        let half = 0.5 * step;
        for &(node, wt) in &GL8 {
            for sign in [-1.0, 1.0] {
                let u = mid + sign * half * node;
                let eu = libm::exp(u);
                if eu.is_finite() {
                    let l = a * u - eu - lg;
                    let ew = half * wt * libm::exp(l - lmax);
                    sum_w += ew;
                    sum_t += ew * (eu - a);
                    sum_u += ew * (u - psi);
                }
            }
        }
    }
    if !(sum_w > 0.0 && sum_w.is_finite()) {
        return None;
    }
    let ln_p = lmax + libm::log(sum_w);
    let g_lns = sum_t / sum_w;
    let g_lna = a * (sum_u / sum_w);
    (ln_p.is_finite() && g_lns.is_finite() && g_lna.is_finite()).then_some((ln_p, g_lns, g_lna))
}

/// Single-pass cancellation-free [`gamma_positive_bin_gl`] for `a ≥ 20`:
/// `l(u) = a u − e^u − ln Γ(a)` is strictly concave with global mode `ln a`,
/// so its exact maximum on `[ua, ub]` is `u* = clamp(ln a, ua, ub)`, evaluated
/// via Stirling's tail (`log_density(z*, 1, a) + u*`), and
/// `l(u) − l(u*) = (a − z*)(u − u*) − z*(e^{u−u*} − 1 − (u − u*))` is a sum of
/// two non-positive terms.
fn gamma_positive_bin_gl_large(
    a: f64,
    za: f64,
    zb: f64,
    ua: f64,
    ub: f64,
    panels: usize,
    step: f64,
) -> Option<(f64, f64, f64)> {
    let (u_star, z_star) = if a <= za {
        (ua, za)
    } else if a >= zb {
        (ub, zb)
    } else {
        (libm::log(a), a)
    };
    let lmax = log_density(z_star, 1.0, a) + u_star;
    if !lmax.is_finite() {
        return None;
    }
    let psi = digamma(a);
    let mut sum_w = 0.0;
    let mut sum_t = 0.0;
    let mut sum_u = 0.0;
    for p_idx in 0..panels {
        let u0 = ua + p_idx as f64 * step;
        let mid = u0 + 0.5 * step;
        let half = 0.5 * step;
        for &(node, wt) in &GL8 {
            let dx = half * node;
            for sign in [-1.0, 1.0] {
                let u = mid + sign * dx;
                let h = u - u_star;
                let (eh_m1, em) = expm1_and_minus(h);
                let eu_minus_star = z_star * eh_m1;
                if eu_minus_star.is_finite() {
                    let dl = (a - z_star) * h - z_star * em;
                    let ew = half * wt * libm::exp(dl);
                    sum_w += ew;
                    sum_t += ew * ((z_star - a) + eu_minus_star);
                    sum_u += ew * (u - psi);
                }
            }
        }
    }
    if sum_w == 0.0 {
        return None;
    }
    Some((lmax + libm::log(sum_w), sum_t / sum_w, a * (sum_u / sum_w)))
}

/// Gamma family under lattice `resolution = h > 0`, fitted in
/// `θ = (ln scale, ln a)`.
pub(super) struct GammaLattice {
    pub(super) floc: f64,
    pub(super) h: f64,
}

impl GammaLattice {
    fn ln_a_bounds() -> (f64, f64) {
        (libm::log(A_MIN), libm::log(A_MAX))
    }

    fn cont_info(a: f64) -> Packed2 {
        // In `(ln scale, ln a)`: `I = [[a, a], [a, a^2 * trigamma(a)]]`.
        [a, a, a * a * trigamma(a)]
    }

    /// The bin of `y`: its log probability and score. `exact` takes the
    /// probability of a bin above the first from the incomplete gamma at its
    /// edges, a row's likelihood; without it, from the quadrature the score is
    /// read from, within 1e-8 of itself, which is all a bin of the information
    /// needs and spares thousands of series terms at a large shape.
    fn bin(&self, y: f64, theta: &Theta2, exact: bool) -> Option<(f64, Theta2)> {
        let [ln_s, ln_a] = *theta;
        let scale = libm::exp(ln_s);
        let a = libm::exp(ln_a);
        if !(scale > 0.0 && scale.is_finite() && a > 0.0 && a.is_finite()) {
            return None;
        }
        let half = 0.5 * self.h;
        let ax = (y - half - self.floc).max(0.0);
        let bx = y + half - self.floc;
        if !(bx > ax && bx > 0.0) {
            return None;
        }
        let za = ax / scale;
        let zb = bx / scale;
        if za == 0.0 {
            // Left boundary bin `[0, zb]`: exact series up to `zm = min(zb, a + 1)`,
            // plus smooth log-space GL on `[zm, zb]` if `zb > zm`.
            let zm = zb.min(a + 1.0);
            let (ln_p0, d_a0) = left_bin_series(a, zm)?;
            if zb <= zm {
                let (fb, _) = gamma_pq(a, zb);
                let ll = if fb >= 1e-300 { libm::log(fb) } else { ln_p0 };
                // `∂ ln P(a, zb) / ∂ ln scale = −zb^a e^{−zb} / (Γ(a) P(a, zb))`.
                let g_lns = -libm::exp(a * libm::log(zb) - zb - ln_gamma(a) - ll);
                let g_lna = a * d_a0;
                return (ll.is_finite() && g_lns.is_finite() && g_lna.is_finite())
                    .then_some((ll, [g_lns, g_lna]));
            }
            let (fb, _) = gamma_pq(a, zb);
            if !(fb > 0.0 && fb.is_finite()) {
                return None;
            }
            let ll = libm::log(fb);
            let g_lns = -libm::exp(a * libm::log(zb) - zb - ln_gamma(a) - ll);
            let (p0, _) = gamma_pq(a, zm);
            let (ln_p1, _, g_lna1) = gamma_positive_bin_gl(a, zm, zb)?;
            let p1 = libm::exp(ln_p1);
            let g_lna = (p0 * (a * d_a0) + p1 * g_lna1) / (p0 + p1);
            return (ll.is_finite() && g_lns.is_finite() && g_lna.is_finite())
                .then_some((ll, [g_lns, g_lna]));
        }
        let (ln_p_gl, g_lns, g_lna) = gamma_positive_bin_gl(a, za, zb)?;
        if !exact {
            return Some((ln_p_gl, [g_lns, g_lna]));
        }
        let (fa, sa) = gamma_pq(a, za);
        let (fb, sb) = gamma_pq(a, zb);
        let p = interval_prob(fa, sa, fb, sb);
        let ll = if prob_well_conditioned(p, fb, sa) {
            libm::log(p)
        } else {
            ln_p_gl
        };
        (ll.is_finite() && g_lns.is_finite() && g_lna.is_finite()).then_some((ll, [g_lns, g_lna]))
    }
}

impl Family2 for GammaLattice {
    fn param_box(&self, _floc: Option<f64>) -> (Theta2, Theta2) {
        let (lo_a, hi_a) = Self::ln_a_bounds();
        ([f64::NEG_INFINITY, lo_a], [f64::INFINITY, hi_a])
    }

    fn eval(&self, y: f64, theta: &Theta2) -> Option<(f64, Theta2)> {
        self.bin(y, theta, true)
    }

    fn info(&self, theta: &Theta2) -> Option<Packed2> {
        let [ln_s, ln_a] = *theta;
        let scale = libm::exp(ln_s);
        let a = libm::exp(ln_a);
        if !(scale > 0.0 && scale.is_finite() && a > 0.0 && a.is_finite()) {
            return None;
        }
        let cont = Self::cont_info(a);
        let (f0, _) = cdf_sf(0.5 * self.h, scale, a);
        let sd = scale * libm::sqrt(a);
        let scale_hint = if f0 >= 1e-4 { self.h } else { sd };
        positive_lattice_info(
            self.floc,
            scale_hint,
            self.h,
            cont,
            &Shape {
                mode: scale * (a - 1.0).max(0.0),
                bulk: ln_s + libm::log(a.max(1.0)),
                width: (1.0 / libm::sqrt(a)).min(1.0),
                left: (1.0 / a).max((1.0 / libm::sqrt(a)).min(1.0)),
            },
            |y| self.eval(y, theta),
            |y| self.bin(y, theta, false),
            |x| cdf_sf(x - self.floc, scale, a),
            |d| {
                let z = d / scale;
                let g = [z - a, a * (libm::log(z) - digamma(a))];
                Some((log_density(d, scale, a), g))
                    .filter(|(lf, g)| lf.is_finite() && g.iter().all(|v| v.is_finite()))
            },
        )
    }

    fn initial_guess(
        &self,
        start: &Start,
        w: f64,
        _kappa: f64,
        _floc: Option<f64>,
    ) -> Option<Theta2> {
        let rows = start.rows_slice();
        let mut mean_x = 0.0;
        for r in rows {
            mean_x += (r[1] / w) * (r[0] - self.floc).max(0.0);
        }
        let mut var_x = 0.0;
        for r in rows {
            let d = (r[0] - self.floc).max(0.0) - mean_x;
            var_x += (r[1] / w) * d * d;
        }
        if !(var_x > 0.0 && mean_x > 0.0) {
            return None;
        }
        let v_adj = (var_x - self.h * self.h / 12.0).max(0.1 * var_x);
        let a0 = (mean_x * mean_x / v_adj).clamp(A_MIN.max(0.1), A_MAX.min(1e4));
        let s0 = (mean_x / a0).max(1e-12);
        let th = [libm::log(s0), libm::log(a0)];
        th.iter().all(|v| v.is_finite()).then_some(th)
    }

    fn pinned(&self, _theta: &Theta2) -> Vec<Theta2> {
        vec![[1.0, 0.0], [0.0, 1.0]]
    }

    fn theta_in_bounds(&self, theta: &Theta2, _floc: Option<f64>) -> bool {
        let (lo_a, hi_a) = Self::ln_a_bounds();
        theta[0].is_finite() && (lo_a..=hi_a).contains(&theta[1])
    }
}

#[cfg(test)]
mod mutant_tests;
#[cfg(test)]
mod panel_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// `ln a − ψ(a)` to the last bits, against mpmath's 40-digit values, each rounded to the nearest double
    /// (`mpmath.log(a) - mpmath.digamma(a)`). The shift's term
    /// `1/a − ln(1 + 1/a)` once read a series cut at `r¹²` from `a = 8`, which
    /// left `r¹³/13` behind: 2.6e-12 of `g(8)`.
    #[test]
    fn ln_minus_digamma_is_exact_to_the_rounding() {
        for &(a, want) in &[
            (2.0, 0.270_362_845_461_478_15),
            (5.0, 0.103_320_244_002_299_9),
            (8.0, 0.063_800_063_724_225_93),
            (8.5, 0.059_975_345_916_850_65),
            (9.0, 0.056_583_099_380_609_39),
            (12.0, 0.042_244_969_812_188_296),
        ] {
            let (g, _) = ln_minus_digamma(a);
            assert!(
                (g - want).abs() <= 1e-15 * want,
                "a={a}: g={g:e}, rel={:e}",
                (g - want).abs() / want
            );
        }
    }

    #[test]
    fn solve_shape_matches_equation_across_twenty_five_decades() {
        for &exp_s in &[-14, -12, -9, -6, -3, -1, 0, 1, 2, 4, 6, 9] {
            let s = libm::pow(10.0, exp_s as f64);
            let a = solve_shape(s).expect("shape");
            let (g, _) = ln_minus_digamma(a);
            assert!(
                (g - s).abs() <= 1e-13 * s,
                "s={s:e}: a={a:e}, g={g:e}, rel={:e}",
                (g - s).abs() / s
            );
        }
        assert!(solve_shape(0.0).is_none());
        assert!(solve_shape(-1.0).is_none());
        assert!(solve_shape(f64::NAN).is_none());
    }

    #[test]
    fn gamma_lattice_scores_match_finite_differences_including_floc_and_small_shape() {
        let eps = 1e-6;
        for &(a, scale, h) in &[
            (0.3, 2.0, 0.5),
            (0.8, 1.5, 2.0),
            (1.0, 1.0, 0.5),
            (3.5, 1.2, 0.5),
            (15.0, 0.5, 1.0),
        ] {
            let fam = GammaLattice { floc: 0.0, h };
            let th = [libm::log(scale), libm::log(a)];
            for &y in &[0.0, h, 2.0 * h, 5.0 * h, 10.0 * h] {
                let (ll, g) = fam.eval(y, &th).expect("eval");
                assert!(ll.is_finite() && ll <= 0.0, "a={a} y={y}: ll={ll}");
                for k in 0..2 {
                    let mut tp = th;
                    let mut tm = th;
                    tp[k] += eps;
                    tm[k] -= eps;
                    let fd =
                        (fam.eval(y, &tp).unwrap().0 - fam.eval(y, &tm).unwrap().0) / (2.0 * eps);
                    assert!(
                        (g[k] - fd).abs() <= 1e-6 * (1.0 + fd.abs()),
                        "a={a} scale={scale} h={h} y={y} k={k}: got={} fd={fd}",
                        g[k]
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod sweep_a_density_tests;
#[cfg(test)]
mod sweep_a_lattice_tests;
#[cfg(test)]
mod sweep_a_special_tests;
