//! Lattice (interval-censored) likelihood helpers for `dist_fit`: when
//! `resolution = h > 0` is configured, each observation `y` represents the
//! interval `[y − h/2, y + h/2]` (clamped below at `floc` for positive
//! families), with interval probability `P_h(y; θ) = F(y + h/2) − F(y − h/2)`,
//! interval log-probability `ln P_h(y; θ)`, and mid-PIT
//! `½ (F(y − h/2) + F(y + h/2))`.
//!
//! **Scores and information.** By Fisher's conditional-expectation identity,
//!
//! ```text
//! ∇_θ ln P_h(y; θ) = E[∇_θ ln f(T; θ) | T ∈ [a, b]]
//! ```
//!
//! which is closed form for location/scale of normal, lognormal and Weibull,
//! and evaluated via Gauss–Legendre quadrature in log-sum-exp form (splitting
//! at density kinks and wide intervals) for general shapes and deep tails so
//! neither narrow intervals (`h ≪ scale`) nor far tails suffer cancellation or
//! underflow. Expected Fisher information `I_h(θ) = Σ_k P_k g_k g_kᵀ` is
//! phase-averaged over two half-shifted grids for real-line families (keeping
//! `I_h` smooth in `loc` and invariant to grid offset) and anchored at `floc`
//! for positive families, summed from the mode's bin outwards where the law
//! is not within the first bins above `floc`, short-circuiting to the continuous information when
//! `h < 0.15 · scale`.
//!
//! **Math library.** Calls `libm` alongside [`super`] because the start
//! optimizer stops on rounding comparisons and the recursive Fisher steps
//! accumulate across rows.

use super::fit2::Family2;
use super::start::{SD_PER_MAD, Start};
use crate::special::norm_cdf;

/// `1 / √(2π)`.
pub(super) const INV_SQRT_TAU: f64 = 0.398_942_280_401_432_7;
/// `½ ln(2π)`.
pub(super) const HALF_LN_TAU: f64 = 0.918_938_533_204_672_8;
/// Below `h / scale < FINE_RATIO`, Sheppard's correction to an entry of the
/// Fisher information is at most 0.8% (0.4% for the normal family), so the continuous expected information is used directly.
pub(super) const FINE_RATIO: f64 = 0.15;

/// Positive nodes and weights of the 8-point Gauss–Legendre rule on `[−1, 1]`.
pub(super) const GL8: [(f64, f64); 4] = [
    (0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.525_532_409_916_329, 0.313_706_645_877_887_3),
    (0.796_666_477_413_626_7, 0.222_381_034_453_374_48),
    (0.960_289_856_497_536_2, 0.101_228_536_290_376_26),
];

/// Mills' ratio `R(z) = e^{z²/2} ∫_z^∞ e^{−t²/2} dt = √(π/2) erfcx(z/√2)` for
/// `z ≥ 5`, via Laplace's continued fraction (full double precision for
/// `z ≥ 5`, without overflow or underflow).
pub(super) fn mills_ratio(z: f64) -> f64 {
    if z > 1e8 {
        return (1.0 - 1.0 / (z * z)) / z;
    }
    let mut cf = 0.0;
    for k in (1..=48).rev() {
        cf = (k as f64) / (z + cf);
    }
    1.0 / (z + cf)
}

/// Mid-PIT `½ (F(a) + F(b))`.
#[inline]
pub(super) fn mid_pit(fa: f64, fb: f64) -> f64 {
    0.5 * (fa + fb)
}

/// Interval probability `P(a < Y ≤ b)` from `(F(a), S(a))` and `(F(b), S(b))`,
/// using the upper survival difference in the right half to avoid cancellation.
#[inline]
pub(super) fn interval_prob(fa: f64, sa: f64, fb: f64, sb: f64) -> f64 {
    let p = if fa <= 0.5 { fb - fa } else { sa - sb };
    if p > 0.0 { p } else { 0.0 }
}

/// Whether `interval_prob` retains enough significant digits to take `ln(p)`
/// directly rather than switching to log-space quadrature.
#[inline]
pub(super) fn prob_well_conditioned(p: f64, fb: f64, sa: f64) -> bool {
    p > 0.0 && p >= 1e-4 * fb.min(sa) && p >= 1e-300
}

/// Log interval probability `ln(F(b) − F(a))` with cancellation-free tail
/// subtraction and a log-space Gauss–Legendre fallback when the interval is
/// very narrow relative to `scale` or deep in a tail where `F`/`S` underflows.
pub(super) fn interval_log_prob(
    a: f64,
    b: f64,
    cdf_sf: impl Fn(f64) -> (f64, f64),
    log_density: impl Fn(f64) -> f64,
) -> f64 {
    if b <= a || a.is_nan() || b.is_nan() {
        return f64::NEG_INFINITY;
    }
    let (fa, sa) = cdf_sf(a);
    let (fb, sb) = cdf_sf(b);
    let p = interval_prob(fa, sa, fb, sb);
    if prob_well_conditioned(p, fb, sa) {
        return libm::log(p);
    }
    // Log-sum-exp 8-point Gauss–Legendre on `[a, b]` when the interval is
    // smooth and narrow or deep in a tail.
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    let mut ls = [0.0; 8];
    let mut ws = [0.0; 8];
    let mut lmax = f64::NEG_INFINITY;
    for (idx, &(node, w)) in GL8.iter().enumerate() {
        let l_lo = log_density(mid - half * node);
        let l_hi = log_density(mid + half * node);
        ls[2 * idx] = l_lo;
        ws[2 * idx] = w;
        ls[2 * idx + 1] = l_hi;
        ws[2 * idx + 1] = w;
        if l_lo > lmax {
            lmax = l_lo;
        }
        if l_hi > lmax {
            lmax = l_hi;
        }
    }
    if !lmax.is_finite() {
        return if p > 0.0 {
            libm::log(p)
        } else {
            f64::NEG_INFINITY
        };
    }
    let mut sum = 0.0;
    for (&l, &w) in ls.iter().zip(&ws) {
        if l.is_finite() {
            sum += w * libm::exp(l - lmax);
        }
    }
    if sum > 0.0 {
        lmax + libm::log(half * sum)
    } else {
        f64::NEG_INFINITY
    }
}

/// Standard-normal interval `(ln P, d/d_center, d/d_ln_s)` on `[za, zb]`
/// (`za < zb`, with `za = -inf` legal for left-censored bins such as
/// lognormal at `y = floc`).
///
/// Here `z = (t − c) / s`, so `∂z/∂c = −1/s` and `∂z/∂ln s = −z`. Returns
/// `(ln P, ∂ln P / ∂c · s, ∂ln P / ∂ln s)`:
/// - `∂ln P / ∂c · s = (φ(za) − φ(zb)) / P`
/// - `∂ln P / ∂ln s = (za φ(za) − zb φ(zb)) / P`
///
/// Falls back to exact log-space Gauss–Legendre in `z` when `zb − za` is tiny
/// or both endpoints sit deep in a tail where `Φ` underflows.
pub(super) fn normal_interval_ll_score(za: f64, zb: f64) -> Option<(f64, f64, f64)> {
    if zb <= za || zb.is_nan() || za.is_nan() {
        return None;
    }
    let (fa, sa) = if za.is_finite() {
        (norm_cdf(za), norm_cdf(-za))
    } else {
        (0.0, 1.0)
    };
    let (fb, sb) = if zb.is_finite() {
        (norm_cdf(zb), norm_cdf(-zb))
    } else {
        (1.0, 0.0)
    };
    let p = interval_prob(fa, sa, fb, sb);
    if prob_well_conditioned(p, fb, sa) {
        let phi_a = if za.is_finite() {
            INV_SQRT_TAU * libm::exp(-0.5 * za * za)
        } else {
            0.0
        };
        let phi_b = if zb.is_finite() {
            INV_SQRT_TAU * libm::exp(-0.5 * zb * zb)
        } else {
            0.0
        };
        let zphi_a = if za.is_finite() { za * phi_a } else { 0.0 };
        let zphi_b = if zb.is_finite() { zb * phi_b } else { 0.0 };
        let ll = libm::log(p);
        let gc = (phi_a - phi_b) / p;
        let gs = (zphi_a - zphi_b) / p;
        if ll.is_finite() && gc.is_finite() && gs.is_finite() {
            return Some((ll, gc, gs));
        }
    }
    // Left-censored deep lower tail (`za = -inf, zb < -5`): use Mills ratio
    // `Φ(zb) = φ(zb) R(−zb)`, exact without underflow.
    if !za.is_finite() && zb < -5.0 {
        let z = -zb;
        let r = mills_ratio(z);
        let ll = -0.5 * z * z - HALF_LN_TAU + libm::log(r);
        let gc = -1.0 / r;
        let gs = -zb / r;
        return (ll.is_finite() && gc.is_finite() && gs.is_finite()).then_some((ll, gc, gs));
    }
    if !za.is_finite() || !zb.is_finite() {
        return None;
    }
    // Finite narrow or deep-tail interval `[za, zb]`: exact log-space
    // Gauss–Legendre on `z` (subdivided if wide in `z`).
    let width = zb - za;
    let panels = (libm::ceil(width / 2.0) as usize).clamp(1, 8);
    let step = width / panels as f64;
    let mut lmax = f64::NEG_INFINITY;
    for p_idx in 0..panels {
        let lo = za + p_idx as f64 * step;
        let mid = lo + 0.5 * step;
        let half = 0.5 * step;
        for &(node, _) in &GL8 {
            for sign in [-1.0, 1.0] {
                let z = mid + sign * half * node;
                let l = -0.5 * z * z - HALF_LN_TAU;
                if l > lmax {
                    lmax = l;
                }
            }
        }
    }
    if !lmax.is_finite() {
        return None;
    }
    let mut sum_w = 0.0;
    let mut sum_z = 0.0;
    let mut sum_z2 = 0.0;
    for p_idx in 0..panels {
        let lo = za + p_idx as f64 * step;
        let mid = lo + 0.5 * step;
        let half = 0.5 * step;
        for &(node, wt) in &GL8 {
            for sign in [-1.0, 1.0] {
                let z = mid + sign * half * node;
                let l = -0.5 * z * z - HALF_LN_TAU;
                let ew = half * wt * libm::exp(l - lmax);
                sum_w += ew;
                sum_z += ew * z;
                sum_z2 += ew * z * z;
            }
        }
    }
    if !(sum_w > 0.0 && sum_w.is_finite()) {
        return None;
    }
    let ll = lmax + libm::log(sum_w);
    let gc = sum_z / sum_w;
    let gs = sum_z2 / sum_w - 1.0;
    (ll.is_finite() && gc.is_finite() && gs.is_finite()).then_some((ll, gc, gs))
}

/// Generic interval log-probability and exact conditional-expectation score
/// `E[g(T; θ) | T ∈ [a, b]]` for real-line families (`t`, `skewt`, `ged`,
/// `johnsonsu`, `nig`).
///
/// Splits `[a, b]` at any interior kink in `kinks` (such as GED's `loc` or
/// SkewT's piece boundary) and subdivides panels wider than `2 · scale_hint`
/// (up to 12 sub-panels total), integrating each panel with 8-point
/// Gauss–Legendre in log-sum-exp form.
pub(super) fn interval_eval<const N: usize>(
    a: f64,
    b: f64,
    kinks: &[f64],
    scale_hint: f64,
    cdf_sf: impl Fn(f64) -> (f64, f64),
    ll_score: impl Fn(f64) -> Option<(f64, [f64; N])>,
) -> Option<(f64, [f64; N])> {
    if !(b > a && a.is_finite() && b.is_finite() && scale_hint > 0.0 && scale_hint.is_finite()) {
        return None;
    }
    // Build sorted panel endpoints: `a`, interior kinks, `b`, then subdivide
    // panels wider than `2 * scale_hint` (capped to keep cost bounded).
    let mut cuts = [0.0f64; 4];
    let mut n_cuts = 0;
    cuts[n_cuts] = a;
    n_cuts += 1;
    for &k in kinks {
        if k > a && k < b && n_cuts < 3 {
            cuts[n_cuts] = k;
            n_cuts += 1;
        }
    }
    cuts[n_cuts] = b;
    n_cuts += 1;
    cuts[..n_cuts].sort_by(f64::total_cmp);

    let mut panels = [(0.0f64, 0.0f64); 16];
    let mut n_panels = 0usize;
    let target_w = (2.0 * scale_hint).max(1e-12 * (b - a));
    for seg in cuts[..n_cuts].windows(2) {
        let (s0, s1) = (seg[0], seg[1]);
        if s1 <= s0 || s0.is_nan() || s1.is_nan() {
            continue;
        }
        let max_sub = (16 - n_panels).max(1);
        let sub = (libm::ceil((s1 - s0) / target_w) as usize).clamp(1, max_sub.min(8));
        let dw = (s1 - s0) / sub as f64;
        for j in 0..sub {
            if n_panels < 16 {
                let p0 = s0 + j as f64 * dw;
                let p1 = if j + 1 == sub {
                    s1
                } else {
                    s0 + (j + 1) as f64 * dw
                };
                panels[n_panels] = (p0, p1);
                n_panels += 1;
            }
        }
    }
    if n_panels == 0 {
        return None;
    }

    // Evaluate every node once (up to 16 * 8 = 128 nodes, typically 8-16).
    let mut node_l = [0.0f64; 128];
    let mut node_w = [0.0f64; 128];
    let mut node_g = [[0.0f64; N]; 128];
    let mut count = 0usize;
    let mut lmax = f64::NEG_INFINITY;
    for &(p0, p1) in &panels[..n_panels] {
        let mid = 0.5 * (p0 + p1);
        let half = 0.5 * (p1 - p0);
        for &(node, wt) in &GL8 {
            for sign in [-1.0, 1.0] {
                let t = mid + sign * half * node;
                if let Some((l, g)) = ll_score(t)
                    && l.is_finite()
                    && g.iter().all(|v| v.is_finite())
                {
                    node_l[count] = l;
                    node_w[count] = half * wt;
                    node_g[count] = g;
                    if l > lmax {
                        lmax = l;
                    }
                    count += 1;
                }
            }
        }
    }
    if count == 0 || !lmax.is_finite() {
        return None;
    }
    let mut sum_w = 0.0;
    let mut sum_g = [0.0f64; N];
    for idx in 0..count {
        let ew = node_w[idx] * libm::exp(node_l[idx] - lmax);
        sum_w += ew;
        for k in 0..N {
            sum_g[k] += ew * node_g[idx][k];
        }
    }
    if !(sum_w > 0.0 && sum_w.is_finite()) {
        return None;
    }
    let g: [f64; N] = std::array::from_fn(|k| sum_g[k] / sum_w);
    if !g.iter().all(|v| v.is_finite()) {
        return None;
    }
    // When `[a, b]` is smooth (no interior kink) and covered to at most `0.5 * scale_hint`
    // per 8-point Gauss-Legendre panel (`b - a <= 4 * scale_hint`), the log-sum-exp integral
    // is already full double precision without calling `cdf_sf` (avoiding nested tail
    // quadrature for families like NIG). Fall back to exact CDF/SF difference only on wide
    // bins or kinked intervals.
    let has_interior_kink = kinks.iter().any(|&k| k > a && k < b);
    let ll = if !has_interior_kink && b - a <= 4.0 * scale_hint {
        lmax + libm::log(sum_w)
    } else {
        let (fa, sa) = cdf_sf(a);
        let (fb, sb) = cdf_sf(b);
        let p = interval_prob(fa, sa, fb, sb);
        if prob_well_conditioned(p, fb, sa) {
            libm::log(p)
        } else {
            lmax + libm::log(sum_w)
        }
    };
    ll.is_finite().then_some((ll, g))
}

/// Accumulate `p * g gᵀ` into a packed upper triangle of size `P = N(N+1)/2`.
#[inline]
pub(super) fn add_outer_packed<const N: usize, const P: usize>(
    acc: &mut [f64; P],
    p: f64,
    g: &[f64; N],
) {
    let mut idx = 0;
    for i in 0..N {
        for j in i..N {
            acc[idx] += p * g[i] * g[j];
            idx += 1;
        }
    }
}

/// Phase-averaged lattice expected Fisher information `I_h(θ)` for a real-line
/// family centered near `center` with scale `scale_hint` and step `h`.
///
/// Averages over the two half-shifted grids `center + k h` and
/// `center + (k + ½) h` so `I_h` is smooth in `loc` and invariant to grid
/// phase. Short-circuits to `cont_info` when `h < FINE_RATIO * scale_hint`.
pub(super) fn phase_avg_info<const N: usize, const P: usize>(
    center: f64,
    scale_hint: f64,
    h: f64,
    cont_info: [f64; P],
    eval_bin: impl Fn(f64) -> Option<(f64, [f64; N])>,
    cdf_sf: impl Fn(f64) -> (f64, f64),
    cont_score: impl Fn(f64) -> Option<[f64; N]>,
) -> Option<[f64; P]> {
    if !(h > 0.0 && scale_hint > 0.0 && scale_hint.is_finite()) {
        return None;
    }
    if h < FINE_RATIO * scale_hint {
        return cont_info.iter().all(|v| v.is_finite()).then_some(cont_info);
    }
    let mut total = [0.0f64; P];
    let max_k: i32 = 40;
    for phase in [0.0, 0.5] {
        let mut acc = [0.0f64; P];
        // Center bin (`k = 0`)
        let y0 = center + phase * h;
        if let Some((ll, g)) = eval_bin(y0) {
            let p = libm::exp(ll);
            if p > 0.0 && p.is_finite() {
                add_outer_packed(&mut acc, p, &g);
            }
        }
        // Walk left and right outward from `center`
        for dir in [-1i32, 1i32] {
            let mut last_edge = y0 + (dir as f64) * 0.5 * h;
            for step in 1..=max_k {
                let y = y0 + (dir * step) as f64 * h;
                if let Some((ll, g)) = eval_bin(y) {
                    let p = libm::exp(ll);
                    if p > 0.0 && p.is_finite() {
                        add_outer_packed(&mut acc, p, &g);
                    }
                    last_edge = y + (dir as f64) * 0.5 * h;
                    if p < 1e-8 && step >= 4 {
                        break;
                    }
                } else {
                    break;
                }
            }
            // Heavy-tail completion via 6 geometric super-bins beyond `last_edge`
            // if residual tail mass exceeds `1e-7`.
            let (f_edge, s_edge) = cdf_sf(last_edge);
            let tail_mass = if dir < 0 { f_edge } else { s_edge };
            if tail_mass > 1e-7 {
                let out = dir as f64;
                let mut r0 = (last_edge - center).abs().max(h);
                // Two bins share an edge, read once: far out a family's
                // distribution function can be a quadrature.
                let mut near = cdf_sf(center + out * r0);
                for _ in 0..6 {
                    // No bin from here on holds more than the tail does.
                    let left = if dir < 0 { near.0 } else { near.1 };
                    if left <= 1e-12 {
                        break;
                    }
                    let r1 = r0 * 3.0;
                    let far = cdf_sf(center + out * r1);
                    let (a, b) = if dir < 0 { (far, near) } else { (near, far) };
                    let pm = interval_prob(a.0, a.1, b.0, b.1);
                    if pm > 1e-12 {
                        let xm = center + (dir as f64) * libm::sqrt(r0 * r1);
                        if let Some(g) = cont_score(xm)
                            && g.iter().all(|v| v.is_finite())
                        {
                            add_outer_packed(&mut acc, pm, &g);
                        }
                    }
                    r0 = r1;
                    near = far;
                }
            }
        }
        for k in 0..P {
            total[k] += 0.5 * acc[k];
        }
    }
    total.iter().all(|v| v.is_finite()).then_some(total)
}

/// Where a positive law's mass lies, for the sum over its bins: its mode, and
/// its shape in `v = ln(y − floc)`.
pub(super) struct Shape {
    /// The mode's offset `y − floc`, 0 where the density falls from `floc`.
    pub(super) mode: f64,
    /// The `v` above which the law ends within a few `width`s.
    pub(super) bulk: f64,
    /// The length in `v` over which the density turns near `bulk`.
    pub(super) width: f64,
    /// The same far below `bulk`, where the density is a power of `y − floc`:
    /// at least `width`.
    pub(super) left: f64,
}

/// Bins the sum of [`positive_lattice_info`] takes on each side of the mode's.
const SIDE_BINS: usize = 80;
/// Bins from `floc` up that are always summed where the left side reaches
/// them: `h / x` is not small there, and the first holds an end of the law.
const LOWEST_BINS: usize = 8;
/// Panels [`past_edge`] takes at most. It needs under 100 on any law the
/// families' boxes hold.
const MAX_PANELS: usize = 4_096;
/// A bin adds nothing where it is under this share of each diagonal entry.
/// The two scores of a narrow gamma are correlated to `1/2a` of 1, 5e-7 at the
/// largest shape, so the determinant keeps the digits past it.
const NO_SHARE: f64 = 1e-12;

/// Whether the outer product `add` of a bin or panel adds nothing to `acc`.
fn adds_nothing(add: [f64; 2], acc: [f64; 2]) -> bool {
    add[0] <= NO_SHARE * acc[0] && add[1] <= NO_SHARE * acc[1]
}

/// Lattice expected Fisher information `I_h(θ)`, packed `[00, 01, 11]`, for a
/// positive family anchored at `floc`: bins `y_k = floc + k h` (`k = 0, 1,
/// …`), with bin `0` spanning `[floc, floc + h/2]`. Short-circuits to
/// `cont_info` when `h < FINE_RATIO * scale_hint`. `cont_score` is the log
/// density and its score at an offset `y − floc`.
///
/// Where the first 81 bins hold the law but for `1e-7`, they are summed from
/// `floc` up. A law whose level is far above its spread, or that is far wider
/// than a bin, is summed from its mode's bin outwards ([`walk_from_mode`]) by
/// `walked_bin`, `eval_bin` or a cheaper form of it.
#[allow(clippy::too_many_arguments)]
pub(super) fn positive_lattice_info(
    floc: f64,
    scale_hint: f64,
    h: f64,
    cont_info: [f64; 3],
    shape: &Shape,
    eval_bin: impl Fn(f64) -> Option<(f64, [f64; 2])>,
    walked_bin: impl Fn(f64) -> Option<(f64, [f64; 2])>,
    cdf_sf: impl Fn(f64) -> (f64, f64),
    cont_score: impl Fn(f64) -> Option<(f64, [f64; 2])>,
) -> Option<[f64; 3]> {
    if !(h > 0.0 && scale_hint > 0.0 && scale_hint.is_finite()) {
        return None;
    }
    if h < FINE_RATIO * scale_hint {
        return cont_info.iter().all(|v| v.is_finite()).then_some(cont_info);
    }
    let max_k: usize = 80;
    let edge = floc + (max_k as f64) * h + 0.5 * h;
    let acc = if cdf_sf(edge).1 <= 1e-7 {
        let mut acc = [0.0f64; 3];
        let mut seen_mode = false;
        let mut prev_p = 0.0;
        for k in 0..=max_k {
            let y = floc + (k as f64) * h;
            if let Some((ll, g)) = eval_bin(y) {
                let p = libm::exp(ll);
                if p > 0.0 && p.is_finite() {
                    add_outer_packed(&mut acc, p, &g);
                }
                if p < prev_p && prev_p > 1e-4 {
                    seen_mode = true;
                }
                prev_p = p;
                if seen_mode && p < 1e-8 && cdf_sf(y + 0.5 * h).1 < 1e-7 {
                    break;
                }
            }
        }
        acc
    } else {
        walk_from_mode(floc, h, shape, walked_bin, cont_score)
    };
    acc.iter().all(|v| v.is_finite()).then_some(acc)
}

/// `Σ_k P_k g_k g_kᵀ` from the mode's bin outwards, each way until a bin adds
/// nothing to either diagonal entry ([`NO_SHARE`]) or [`SIDE_BINS`] are taken.
///
/// What is left past them is the integral of the continuous score's outer
/// product ([`past_edge`]). The difference is each bin's covariance of the
/// score, `P_k Var[s | k]`, of order `(h / x)²/12` of the bin's share at an
/// offset `x`. On the right a side is left unfinished only where the law
/// reaches 80 bins past its mode, so where `h / x` is under 1/80. On the left
/// the [`LOWEST_BINS`] are summed as well, and the integral ends above them.
fn walk_from_mode(
    floc: f64,
    h: f64,
    shape: &Shape,
    eval_bin: impl Fn(f64) -> Option<(f64, [f64; 2])>,
    cont_score: impl Fn(f64) -> Option<(f64, [f64; 2])>,
) -> [f64; 3] {
    let mut acc = [0.0f64; 3];
    // The bin's two diagonal terms, 0 where it has no probability in doubles.
    let take = |k: f64, acc: &mut [f64; 3]| -> [f64; 2] {
        let Some((ll, g)) = eval_bin(floc + k * h) else {
            return [0.0; 2];
        };
        let p = libm::exp(ll);
        add_outer_packed(acc, p, &g);
        [p * g[0] * g[0], p * g[1] * g[1]]
    };
    let mode = (shape.mode / h).round();
    take(mode, &mut acc);
    for dir in [-1.0, 1.0] {
        let mut k = mode;
        let mut whole = false;
        for _ in 0..SIDE_BINS {
            k += dir;
            // Below the bin at `floc` there is none.
            whole = k < 0.0 || adds_nothing(take(k, &mut acc), [acc[0], acc[2]]);
            if whole {
                break;
            }
        }
        if whole {
            continue;
        }
        let edge = (k + 0.5 * dir) * h;
        if dir > 0.0 {
            past_edge(edge, f64::INFINITY, shape, &cont_score, &mut acc);
            continue;
        }
        let lowest = k.min(LOWEST_BINS as f64);
        for low in 0..lowest as usize {
            take(low as f64, &mut acc);
        }
        if k > lowest {
            past_edge(edge, (lowest - 0.5) * h, shape, &cont_score, &mut acc);
        }
    }
    acc
}

/// Adds `∫ s sᵀ f` over the law from the offset `edge` to the offset `end`,
/// below it or above (infinite), both past 0: in `v = ln(y − floc)`, by 8-point
/// Gauss–Legendre panels one `width` long about the bulk and longer below it,
/// half the way there and at most `left`, until `end` or a panel that adds
/// nothing. On the right that is read past the bulk alone, since the density
/// rises up to it.
fn past_edge(
    edge: f64,
    end: f64,
    shape: &Shape,
    cont_score: impl Fn(f64) -> Option<(f64, [f64; 2])>,
    acc: &mut [f64; 3],
) {
    let (mut v, last) = (libm::log(edge), libm::log(end));
    let dir = if end > edge { 1.0 } else { -1.0 };
    for _ in 0..MAX_PANELS {
        let room = (last - v).abs();
        let panel = (0.5 * (shape.bulk - v)).min(shape.left).max(shape.width);
        let panel = panel.min(room);
        let (half, before) = (0.5 * panel, *acc);
        let mid = v + dir * half;
        for (node, weight) in GL8 {
            for at in [mid - half * node, mid + half * node] {
                if let Some((lf, g)) = cont_score(libm::exp(at)) {
                    add_outer_packed(acc, half * weight * libm::exp(lf + at), &g);
                }
            }
        }
        let added = [acc[0] - before[0], acc[2] - before[2]];
        let rises = dir > 0.0 && v < shape.bulk;
        if panel >= room || (!rises && adds_nothing(added, [acc[0], acc[2]])) {
            return;
        }
        v += dir * panel;
    }
}

/// Normal family under lattice `resolution = h > 0`, fitted in
/// `θ = (loc, ln scale)` (or 1D `ln scale` when `floc` is fixed).
pub(super) struct NormalLattice {
    pub(super) h: f64,
}

impl Family2 for NormalLattice {
    fn param_box(&self, floc: Option<f64>) -> ([f64; 2], [f64; 2]) {
        let (l0, h0) = floc.map_or((f64::NEG_INFINITY, f64::INFINITY), |f| (f, f));
        ([l0, f64::NEG_INFINITY], [h0, f64::INFINITY])
    }

    fn eval(&self, y: f64, theta: &[f64; 2]) -> Option<(f64, [f64; 2])> {
        let [loc, ln_s] = *theta;
        let s = libm::exp(ln_s);
        if !(s > 0.0 && s.is_finite()) {
            return None;
        }
        let half = 0.5 * self.h;
        let za = (y - half - loc) / s;
        let zb = (y + half - loc) / s;
        let (ll, gc, gs) = normal_interval_ll_score(za, zb)?;
        let g = [gc / s, gs];
        (ll.is_finite() && g.iter().all(|v| v.is_finite())).then_some((ll, g))
    }

    fn info(&self, theta: &[f64; 2]) -> Option<[f64; 3]> {
        let [loc, ln_s] = *theta;
        let s = libm::exp(ln_s);
        if !(s > 0.0 && s.is_finite()) {
            return None;
        }
        let cont = [1.0 / (s * s), 0.0, 2.0];
        // The information is of `(y − loc)/s` alone, so any centre gives it.
        // About `loc` the bins' edges round to its last place; where that is
        // over the share of the law the walk itself leaves out, beside the
        // shorter of the step and the scale, they are laid about 0.
        let coarse = loc.abs() * f64::EPSILON > 1e-8 * self.h.min(s);
        let at = if coarse { 0.0 } else { loc };
        phase_avg_info(
            at,
            s,
            self.h,
            cont,
            |y| self.eval(y, &[at, ln_s]),
            |x| {
                let z = (x - at) / s;
                (norm_cdf(z), norm_cdf(-z))
            },
            |x| {
                let z = (x - at) / s;
                Some([z / s, z * z - 1.0])
            },
        )
    }

    fn initial_guess(
        &self,
        start: &Start,
        w: f64,
        kappa: f64,
        floc: Option<f64>,
    ) -> Option<[f64; 2]> {
        let loc = floc.or_else(|| start.median(None))?;
        let mad = start.median(Some(loc))?;
        let rows = start.rows_slice();
        let mean_ad: f64 = rows.iter().map(|r| (r[1] / w) * (r[0] - loc).abs()).sum();
        if mean_ad <= 0.0 || !mean_ad.is_finite() {
            return None;
        }
        let sd = if mad > 0.0 {
            SD_PER_MAD * mad
        } else if kappa < 0.25 {
            (1.253_314_137_315_500_1 * mean_ad).max(0.25 * self.h)
        } else {
            return None;
        };
        let th = [loc, libm::log(sd)];
        th.iter().all(|v| v.is_finite()).then_some(th)
    }

    fn pinned(&self, _theta: &[f64; 2]) -> Vec<[f64; 2]> {
        vec![[0.0, 1.0]]
    }

    fn theta_in_bounds(&self, theta: &[f64; 2], floc: Option<f64>) -> bool {
        let _ = floc;
        theta.iter().all(|v| v.is_finite())
    }
}

#[cfg(test)]
mod ew_tests;
#[cfg(test)]
mod mutant_ao_tests;
#[cfg(test)]
mod mutant_tests;
#[cfg(test)]
mod sweep_b_lattice_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod walk_shape_tests;
