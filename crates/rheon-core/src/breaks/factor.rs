//! The long-run factor the breaks read under a horizon: the ratio of the
//! CUSUM's terms' long-run variance to their short-run one, kept at four
//! times the breaks' memory, of the terms less their projection on the
//! CUSUM's own weights, and read through its own degrees of freedom.
//!
//! **Why each part.** A target that looks ahead shares its shocks between
//! rows, so a sum of the residuals' terms has the long-run variance, `f`
//! times the plain one. Estimated by Newey and West's Bartlett-weighted lag
//! products beside the null's lag 0, `f` had a pole: `1 + 2 Σ k_l P_l / S2`
//! is not positive definite and fell to 0 under no overlap on up to 4.7% of
//! rows at short memories, so `break_wald` read `chi2(3)`'s 5% value on 7 to
//! 18% of rows and its 0.01% value on up to 3.9%. And the products were of
//! the CUSUM's own terms, which hold the CUSUM's square, so a shift read as
//! autocorrelation and capped the CUSUM near `sqrt(n / L)`: at a memory of
//! 200 rows with 20 lags no stream passed 3 within 100 rows of a 5-sd shift.
//! Four parts take the two faults out (2,000 simulated streams a cell, every
//! candidate measured beside them):
//!
//! 1. *A ratio over the terms' own lag 0*, `f = 1 + 2 B / G`, a positive
//!    semi-definite form over a positive one: `0 ≤ f ≤ L + 1`, so it cannot
//!    cross 0, and a break moves it by at most `L + 1`.
//! 2. *The pair sums kept at four times the memory* ([`super::slow_factor`]),
//!    the ring aged at the breaks' own: the factor has four times the
//!    degrees of freedom, and a break's rows weigh a quarter as much in it.
//! 3. *The terms less their projection on the CUSUM's weights*, `e = t − ω
//!    Z / S2`: uncorrelated with the CUSUM under the null, so the factor is
//!    independent of the statistic it divides, and a shift no longer counts
//!    as autocorrelation. Its exact null mean `φ` is divided out.
//! 4. *The statistic read through the factor's own degrees of freedom*, `ν`
//!    the Kish size of the kernel's pair sum (the fixed-`b` correction with
//!    bounded state): `cusum` through Student's `t` at `ν`, `break_wald`
//!    through `F(k, ν)` mapped onto `chi2(k)`'s scale. A factor known from
//!    few effective rows reads as little evidence, so nothing is withheld
//!    by a count of rows.
//!
//! **The recursion.** A ring holds the last `L` scored rows (on the clock,
//! the rows inside the bandwidth `B`), each row's present score `u_s = ω_s
//! t_s` and present weight `ω_s`, both aged at the step's decay `λ`. `K_s` is
//! Bartlett's weight, `1 − l / (L + 1)` at lag `l` or `max(0, 1 − dt / B)`
//! on the clock. A row of weight `w` and term `t` folds, after the step's
//! decay:
//!
//! ```text
//! v = Σ_s K_s u_s     c = Σ_s K_s ω_s²     q = Σ_s K_s² ω_s²     u = w t
//!
//! sum           a step's decay        sum               a step's decay
//! G += u²       λ^(1/2)               H += w² u         λ^(3/2)
//! B += u v      λ^(1/2)               X += w² v + u c   λ^(3/2)
//! N += w²       λ^(1/2)               D += w⁴           λ^(5/2)
//! Q += w² q     λ                     Y += w² c         λ^(5/2)
//! ```
//!
//! and is read, with `Z = Σ ω t` and `S2 = Σ ω²` the CUSUM's own sums:
//!
//! ```text
//! β  = Z / S2
//! Ge = G − 2 β H + β² D              (the centred terms' lag 0)
//! Be = B − β X + β² Y                (their kernel-weighted pairs)
//! φ  = 1 − 2 Y / (S2 N − D)          (the centred ratio's exact null mean)
//! f  = (1 + 2 Be / Ge) / φ           ν = φ N² / (2 Q)
//! ```
//!
//! `E[e_τ e_s] = δ_τs − ω_τ ω_s / S2` for independent unit terms gives `φ`;
//! at equal weights and no lags `ν` is the classical `n − 1`. The decays
//! are square roots and products of `λ`, which every platform rounds
//! alike. Nothing is read where the factor has nothing to be read from: `φ`
//! not above 0, the centred lag 0 at 0 (one scored term), or `ν` not above
//! 0. A kernel with no pair in it (`Q = 0`) reads `f = 1` with `ν = ∞`.
//!
//! **Channels and groups.** The CUSUM's terms `t` (the studentized residual
//! `z`, or a quantile fit's standardized indicator), the CUSUM of squares'
//! `z² − 1`, and on a quantile fit `z` again for `break_wald`, each centred
//! on its own sum (`Z1`, `Z2 − S1`, `Σ ω z`) over its own `S2`. The weight
//! sums `N`, `Q`, `D`, `Y` are a group's: the rows that carry its terms. One
//! group off a quantile fit (`z` and `z² − 1` fold on the same rows); on
//! one, the indicators' and the studentized residuals', whose rows can
//! differ (the first row has an indicator but no spread to studentize by).
//! A ring entry is each group's weight and then its channels' scores, and
//! the lags count the rows either group folds.

use std::collections::VecDeque;

use crate::special::{chi2_isf, f_sf};

use super::t_as_normal;

/// The CUSUM's terms' channel.
pub(super) const CH_T: usize = 0;
/// The CUSUM of squares' `z² − 1`.
pub(super) const CH_SQ: usize = 1;
/// On a quantile fit, the studentized residuals' `z`, for `break_wald`.
pub(super) const CH_Z: usize = 2;

/// The numbers a group keeps: `N`, `Q`, `D`, `Y`.
pub(super) const GROUP_SUMS: usize = 4;
/// The numbers a channel keeps: `G`, `B`, `H`, `X`.
pub(super) const CHANNEL_SUMS: usize = 4;

/// Where each group's weight and each channel's score sit in a ring entry,
/// and each channel's group.
#[derive(Debug, Clone, Copy)]
pub(super) struct Layout {
    pub groups: &'static [usize],
    pub channels: &'static [usize],
    pub group_of: &'static [usize],
    pub width: usize,
}

/// Off a quantile fit: `[ω, ω t, ω (z² − 1)]`, one group.
const PLAIN: Layout = Layout {
    groups: &[0],
    channels: &[1, 2],
    group_of: &[0, 0],
    width: 3,
};

/// On a quantile fit: `[ω_c, ω c, ω_z, ω (z² − 1), ω z]`, the indicators'
/// group and the studentized residuals'.
const QUANTILE: Layout = Layout {
    groups: &[0, 2],
    channels: &[1, 3, 4],
    group_of: &[0, 1, 1],
    width: 5,
};

/// The layout of a fit with indicators (`indicator`) or without.
pub(super) fn layout(indicator: bool) -> Layout {
    if indicator { QUANTILE } else { PLAIN }
}

/// A ring entry's width: the clock ring's channels.
pub fn factor_width(indicator: bool) -> usize {
    layout(indicator).width
}

/// The kernel's per-row sums over the ring: `v` per channel, and `c` and
/// `q` per group.
pub(super) struct Pass {
    pub v: [f64; 3],
    pub c: [f64; 2],
    pub q: [f64; 2],
}

impl Pass {
    pub fn new() -> Self {
        Self {
            v: [0.0; 3],
            c: [0.0; 2],
            q: [0.0; 2],
        }
    }

    /// One ring entry `e` at Bartlett's weight `k`.
    pub fn add(&mut self, lay: &Layout, k: f64, e: &[f64]) {
        for (g, &at) in lay.groups.iter().enumerate() {
            let om = e[at];
            self.c[g] += k * om * om;
            self.q[g] += k * k * om * om;
        }
        for (ch, &at) in lay.channels.iter().enumerate() {
            self.v[ch] += k * e[at];
        }
    }
}

/// Every sum aged by a step of decay `lam`.
pub(super) fn age(fw: &mut [f64], fs: &mut [f64], lam: f64) {
    let r = lam.sqrt();
    let (r3, r5) = (lam * r, lam * lam * r);
    for g in fw.as_chunks_mut::<GROUP_SUMS>().0 {
        g[0] *= r;
        g[1] *= lam;
        g[2] *= r5;
        g[3] *= r5;
    }
    for s in fs.as_chunks_mut::<CHANNEL_SUMS>().0 {
        s[0] *= r;
        s[1] *= r;
        s[2] *= r3;
        s[3] *= r3;
    }
}

/// Fold a row whose entry is `e` (each group's weight, 0 where the group
/// does not fold the row, and each channel's score) into the sums, given
/// the kernel's pass over the ring before it: `false`, and nothing
/// changed, where a sum would leave the doubles; the row is then no term of
/// the factor.
pub(super) fn fold(lay: &Layout, fw: &mut [f64], fs: &mut [f64], e: &[f64], p: &Pass) -> bool {
    let mut w2 = [0.0; 2];
    let mut nw = [0.0; 2 * GROUP_SUMS];
    let nw = &mut nw[..fw.len()];
    nw.copy_from_slice(fw);
    for (g, &at) in lay.groups.iter().enumerate() {
        let w = e[at];
        if w == 0.0 {
            continue;
        }
        let ww = w * w;
        w2[g] = ww;
        let s = &mut nw[g * GROUP_SUMS..(g + 1) * GROUP_SUMS];
        s[0] += ww;
        s[1] += ww * p.q[g];
        s[2] += ww * ww;
        s[3] += ww * p.c[g];
    }
    let mut ns = [0.0; 3 * CHANNEL_SUMS];
    let ns = &mut ns[..fs.len()];
    ns.copy_from_slice(fs);
    for (ch, &at) in lay.channels.iter().enumerate() {
        let g = lay.group_of[ch];
        if w2[g] == 0.0 {
            continue;
        }
        let u = e[at];
        let s = &mut ns[ch * CHANNEL_SUMS..(ch + 1) * CHANNEL_SUMS];
        s[0] += u * u;
        s[1] += u * p.v[ch];
        s[2] += w2[g] * u;
        s[3] += w2[g] * p.v[ch] + u * p.c[g];
    }
    if !nw.iter().chain(ns.iter()).all(|v| v.is_finite()) {
        return false;
    }
    fw.copy_from_slice(nw);
    fs.copy_from_slice(ns);
    true
}

/// `(f, ν)` of channel `ch`, its terms' sum `z` and the CUSUM's `S2` of its
/// rows `s2` (module docs): `None` where the factor has nothing to be read
/// from.
pub(super) fn read(
    lay: &Layout,
    fw: &[f64],
    fs: &[f64],
    ch: usize,
    z: f64,
    s2: f64,
) -> Option<(f64, f64)> {
    let g = lay.group_of[ch];
    let (n, q, d, y) = (
        fw[g * GROUP_SUMS],
        fw[g * GROUP_SUMS + 1],
        fw[g * GROUP_SUMS + 2],
        fw[g * GROUP_SUMS + 3],
    );
    let (gg, b, h, x) = (
        fs[ch * CHANNEL_SUMS],
        fs[ch * CHANNEL_SUMS + 1],
        fs[ch * CHANNEL_SUMS + 2],
        fs[ch * CHANNEL_SUMS + 3],
    );
    // Not above 0, or not a number.
    if s2.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let beta = z / s2;
    let ge = gg - 2.0 * beta * h + beta * beta * d;
    let be = b - beta * x + beta * beta * y;
    let phi = 1.0 - 2.0 * y / (s2 * n - d);
    let nu = phi * n * n / (2.0 * q);
    if !(phi > 0.0 && ge > 0.0 && nu > 0.0) {
        return None;
    }
    let f = (1.0 + 2.0 * be / ge) / phi;
    // `1 + 2 Be / Ge` is at or above 0 for any terms; a value under 0 is
    // the rounding of one at 0, which has no factor to divide by.
    (f > 0.0 && f.is_finite()).then_some((f, nu))
}

/// A statistic `x`, `N(0, 1)` given its variance, read through Student's
/// `t` at the factor's `ν` as a standard normal: `x` itself at `ν = ∞`.
pub(super) fn through_t(x: f64, nu: f64) -> f64 {
    if nu == f64::INFINITY {
        x
    } else {
        t_as_normal(x, nu)
    }
}

/// A Wald statistic `w` over `k` coefficients, `chi2(k)` given its
/// long-run factor, read through `F(k, ν)` at the factor's degrees of
/// freedom `ν` and mapped onto `chi2(k)`'s scale, so its null and its
/// thresholds stay `chi2(k)`'s: `chi2_k⁻¹(F_{k,ν}(w / k))` by the upper
/// tails. `w` itself at `ν = ∞`. A tail below the smallest normal double
/// reads as that tail, `chi2(k)`'s value past every threshold (about 1,400
/// at `k = 1`). `None` for a `w` that is not a number or a `k` of 0.
pub fn wald_on_chi2(w: f64, k: usize, nu: f64) -> Option<f64> {
    if w.is_nan() || k == 0 || nu.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    if nu == f64::INFINITY {
        return Some(w);
    }
    let kf = k as f64;
    let sf = f_sf(w / kf, kf, nu);
    if sf.is_nan() {
        return None;
    }
    Some(chi2_isf(sf.max(f64::MIN_POSITIVE), kf))
}

/// The rows form's ring: `L` entries of `width`, newest first, flattened.
pub(super) fn rows_pass(lay: &Layout, ring: &VecDeque<f64>, lags: usize) -> Pass {
    let mut p = Pass::new();
    let l1 = lags as f64 + 1.0;
    let w = lay.width;
    let mut e = [0.0; 5];
    for l in 0..ring.len() / w {
        for (i, x) in e[..w].iter_mut().enumerate() {
            *x = ring[l * w + i];
        }
        p.add(lay, 1.0 - (l + 1) as f64 / l1, &e[..w]);
    }
    p
}

/// Push the row's entry `e` onto the rows form's ring, kept to `lags`.
pub(super) fn rows_push(ring: &mut VecDeque<f64>, e: &[f64], lags: usize) {
    for &x in e.iter().rev() {
        ring.push_front(x);
    }
    ring.truncate(lags * e.len());
}
