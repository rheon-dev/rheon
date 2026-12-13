//! The long-run factor the breaks read under a horizon: the ratio of the
//! CUSUM's terms' long-run variance to their short-run one, kept at four
//! times the breaks' memory, of the terms less their least squares on a
//! level and the CUSUM's own weights, and read through its own degrees of
//! freedom.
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
//!    semi-definite form over a positive one: `0 ≤ 1 + 2 B / G ≤ L + 1`, so it
//!    cannot cross 0, and a break moves it by at most `L + 1`. The factor is
//!    that form over `φ` (part 3), `φ` below 1 (0.87 at a memory of 20 under
//!    20 lags, 0.97 at 200 under 20), so it lies in `(0, (L + 1) / φ]`, 24.1
//!    where `L + 1` is 21 at the first.
//! 2. *The pair sums kept at four times the memory* ([`super::slow_factor`]),
//!    the ring aged at the breaks' own: the factor has four times the
//!    degrees of freedom, and a break's rows weigh a quarter as much in it.
//! 3. *The terms less their least squares on `(1, ω)` at the weights `ω`*,
//!    `ω` the CUSUM's present weights: `e = t − b0 − b1 ω`. Uncorrelated
//!    with the CUSUM under the null (`Cov(e, Σ ω t) = 0`), so the factor is
//!    independent of the statistic it divides, and neither a level nor the
//!    CUSUM's own profile counts as autocorrelation: a shift that stands
//!    stops reading as one once the fit has seen it (at a memory of 20 rows
//!    and 20 lags, a 1-sd shift was held past 3 on 68% of the rows 100 to
//!    300 after it, against none with the weights alone). Its exact null
//!    mean `φ` is divided out.
//! 4. *The statistic read through the factor's own degrees of freedom*, `ν`
//!    the Kish size of the kernel's pair sum (the fixed-`b` correction with
//!    bounded state): `cusum` through Student's `t` at `ν`, `break_wald`
//!    through `F(k, ν)` mapped onto `chi2(k)`'s scale. A factor known from
//!    few effective rows reads as little evidence, so nothing is withheld
//!    by a count of rows.
//!
//! **The recursion.** A ring holds the last `L` scored rows (on the clock,
//! the rows inside the bandwidth `B`), each row's present score `u_s = ω_s
//! t_s` and present weight `ω_s`, both aged at the step's decay `λ`. Each
//! group divides every incoming weight by the power of two [`pow2_ref`] of its
//! first positive weight, so scaling all weights by any constant across the
//! doubles keeps the `w⁵`..`w⁶` sums near `O(1)` without altering a single
//! significand bit at ordinary weights. `K_s` is
//! Bartlett's weight, `1 − l / (L + 1)` at lag `l` or `max(0, 1 − dt / B)`
//! on the clock. A row of weight `w` and term `t` folds, after the step's
//! decay (each sum's decay a step in brackets):
//!
//! ```text
//! v = Σ K u_s   c1 = Σ K ω_s   c = Σ K ω_s²   c3 = Σ K ω_s³   q = Σ K² ω_s²   u = w t
//!
//! a group's                                   a channel's
//! N   += w²              (λ^½)                G  += u²            (λ^½)
//! Q   += w² q            (λ)                  B  += u v           (λ^½)
//! D   += w⁴              (λ^(5/2))            H  += w² u          (λ^(3/2))
//! Y   += w² c            (λ^(5/2))            X  += w² v + u c    (λ^(3/2))
//! S1  += w, S2 += w², S3 += w³, S4 += w⁴      Z  += u             (λ)
//!                        (λ, λ², λ³, λ⁴)      U  += w u           (λ²)
//! N1  += w³              (λ^(3/2))            H0 += w u           (λ^½)
//! D3  += w⁵              (λ^(7/2))            X0 += u c1 + w v    (λ^½)
//! Y00 += w c1            (λ^½)
//! Y01 += w² c1 + w c     (λ^(3/2))
//! Y02 += w³ c1 + w c3    (λ^(5/2))
//! Y12 += w³ c + w² c3    (λ^(7/2))
//! ```
//!
//! and is read:
//!
//! ```text
//! Δ  = S1 S3 − S2²
//! b0 = (S3 Z − S2 U) / Δ             b1 = (S1 U − S2 Z) / Δ
//! Ge = G − 2 (b0 H0 + b1 H) + b0² N + 2 b0 b1 N1 + b1² D     (the centred lag 0)
//! Be = B − (b0 X0 + b1 X) + b0² Y00 + b0 b1 Y01 + b1² Y      (their pairs)
//! C  = [S3 −S2; −S2 S1] / Δ          W = C [S2 S3; S3 S4] C
//! tr2(K) = (S3 K00 − S2 (K01 + K10) + S1 K11) / Δ            (the trace of C K)
//! EG = N − 2 tr2([N1 D; D D3])        + W00 N     + 2 W01 N1  + W11 D
//! EB =   − 2 tr2([Y01 2Y; Y02 Y12])   + 2 W00 Y00 + 2 W01 Y01 + 2 W11 Y
//! φ  = 1 + EB / EG                   (the centred ratio's exact null mean)
//! f  = (1 + 2 Be / Ge) / φ           ν = φ N² / (2 Q)
//! ```
//!
//! With `e = M t`, `M = I − X C X'Ω`, `X = [1, ω]`, `Ω = diag(ω)`, `E0[e'Ae]
//! = tr A − 2 tr(C X'ΩAX) + tr(C X'AX C X'Ω²X)` for independent unit terms
//! of any law, which the sums give for the lag 0's weights and the
//! kernel's: `EG` and `EB`. `W` is `(b0, b1)`'s null covariance. The fit
//! keeps its own `S1` to `S4`, `Z` and `U`, so it is of the rows its normal
//! matrix is of after a restart. Where every present weight is equal (one
//! row, or equal weights with no decay) `Δ` is 0, the two columns are one,
//! and the projection on `ω` alone is the fit: there, below `Δ = 10⁻¹⁰ S1
//! S3` ([`COLLINEAR`]), the factor reads `e = t − ω Z / S2` with `φ = 1 − 2
//! Y / (S2 N − D)`, its own exact null mean; at equal weights and no lags
//! `ν` is the classical `n − 1`. The decays are square roots and products
//! of `λ`, which every platform rounds alike. Nothing is read where the
//! factor has nothing to be read from: `φ` or `EG` not above 0, the centred
//! lag 0 at 0 (the terms in the fit's span, read below `10⁻¹⁰ G`,
//! [`RESIDUAL`]), or `ν` not above 0. A kernel with no pair in it (`Q = 0`)
//! reads `f = 1` with `ν = ∞`.
//!
//! **Channels and groups.** The CUSUM's terms `t` (the studentized residual
//! `z`, or a quantile fit's standardized indicator), the CUSUM of squares'
//! `z² − 1`, and on a quantile fit `z` again for `break_wald`, each centred
//! by its own fit. The weight sums are a group's: the rows that carry its
//! terms. One
//! group off a quantile fit (`z` and `z² − 1` fold on the same rows); on
//! one, the indicators' and the studentized residuals', whose rows can
//! differ (the first row has an indicator but no spread to studentize by).
//! A ring entry is each group's weight and then its channels' scores, and
//! the lags count the rows either group folds.

use std::collections::VecDeque;

/// Exact power of two `2^k` such that `w / 2^k` lies in `[1.0, 2.0)` for any
/// positive finite `w` (normal or subnormal). Because `2^k` shifts only the
/// IEEE-754 exponent, dividing by it changes no significand bit: ordinary
/// weights produce bit-identical factor outputs while extreme weight scales
/// (`1e-80 .. 1e70`) stay `O(1)` in the `w⁵`..`w⁶` factor sums.
pub(super) fn pow2_ref(w: f64) -> f64 {
    debug_assert!(w > 0.0 && w.is_finite());
    let bits = w.to_bits();
    let exp = (bits >> 52) & 0x7ff;
    if exp > 0 {
        f64::from_bits(exp << 52)
    } else {
        // Subnormal positive `w`: normalize by `2^54`, recover the exact
        // subnormal power of two `2^nexp` (`nexp` in `-1074..=-1023`).
        let norm = (w * (1u64 << 54) as f64).to_bits();
        let nexp = ((norm >> 52) & 0x7ff) as i32 - 1023 - 54;
        f64::from_bits(1u64 << (nexp + 1074))
    }
}

/// The CUSUM's terms' channel.
pub(super) const CH_T: usize = 0;
/// The CUSUM of squares' `z² − 1`.
pub(super) const CH_SQ: usize = 1;
/// On a quantile fit, the studentized residuals' `z`, for `break_wald`.
pub(super) const CH_Z: usize = 2;

/// The numbers a group keeps: `N`, `Q`, `D`, `Y`, then `S1` to `S4`, `N1`,
/// `D3`, `Y00`, `Y01`, `Y02`, `Y12`.
pub(super) const GROUP_SUMS: usize = 14;
/// The numbers a channel keeps: `G`, `B`, `H`, `X`, then `Z`, `U`, `H0`,
/// `X0`.
pub(super) const CHANNEL_SUMS: usize = 8;

/// Each group sum's decay a step, as a power of `√λ` (module docs).
const GROUP_DECAY: [usize; GROUP_SUMS] = [1, 2, 5, 5, 2, 4, 6, 8, 3, 7, 1, 3, 5, 7];
/// Each channel sum's.
const CHANNEL_DECAY: [usize; CHANNEL_SUMS] = [1, 1, 3, 3, 2, 4, 1, 1];

/// The cut on `Δ / (S1 S3)` below which the present weights are read as
/// all equal (module docs): the level-and-weights fit's rounding error is
/// near `ε` over that ratio, so at `10⁻¹⁰` it is within about `10⁻⁶` of
/// its value.
pub(super) const COLLINEAR: f64 = 1e-10;

/// The share of the terms' lag 0 `G` at or below which the centred lag 0
/// is read as 0: its rounding is a few `ε G`, so `10⁻¹⁰` leaves the
/// centred terms' ratio good to about `10⁻⁵` at the cut.
pub(super) const RESIDUAL: f64 = 1e-10;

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
    pub c1: [f64; 2],
    pub c: [f64; 2],
    pub c3: [f64; 2],
    pub q: [f64; 2],
}

impl Pass {
    pub fn new() -> Self {
        Self {
            v: [0.0; 3],
            c1: [0.0; 2],
            c: [0.0; 2],
            c3: [0.0; 2],
            q: [0.0; 2],
        }
    }

    /// One ring entry `e` at Bartlett's weight `k`.
    pub fn add(&mut self, lay: &Layout, k: f64, e: &[f64]) {
        for (g, &at) in lay.groups.iter().enumerate() {
            let om = e[at];
            let ko = k * om;
            self.c1[g] += ko;
            self.c[g] += ko * om;
            self.c3[g] += ko * om * om;
            self.q[g] += k * ko * om;
        }
        for (ch, &at) in lay.channels.iter().enumerate() {
            self.v[ch] += k * e[at];
        }
    }
}

/// Every sum aged by a step of decay `lam`.
pub(super) fn age(fw: &mut [f64], fs: &mut [f64], lam: f64) {
    // λ^(j/2) for j = 0..8, from products of λ and its square root.
    let r = lam.sqrt();
    let l2 = lam * lam;
    let pow = [
        1.0,
        r,
        lam,
        lam * r,
        l2,
        l2 * r,
        l2 * lam,
        l2 * lam * r,
        l2 * l2,
    ];
    for g in fw.as_chunks_mut::<GROUP_SUMS>().0 {
        for (x, &e) in g.iter_mut().zip(&GROUP_DECAY) {
            *x *= pow[e];
        }
    }
    for s in fs.as_chunks_mut::<CHANNEL_SUMS>().0 {
        for (x, &e) in s.iter_mut().zip(&CHANNEL_DECAY) {
            *x *= pow[e];
        }
    }
}

/// Fold a row whose entry is `e` (each group's weight, 0 where the group
/// does not fold the row, and each channel's score) into the sums, given
/// the kernel's pass over the ring before it: `false`, and nothing
/// changed, where a sum would leave the doubles; the row is then no term of
/// the factor.
pub(super) fn fold(lay: &Layout, fw: &mut [f64], fs: &mut [f64], e: &[f64], p: &Pass) -> bool {
    let mut w2 = [0.0; 2];
    let mut w1 = [0.0; 2];
    let mut nw = [0.0; 2 * GROUP_SUMS];
    let nw = &mut nw[..fw.len()];
    nw.copy_from_slice(fw);
    for (g, &at) in lay.groups.iter().enumerate() {
        let w = e[at];
        if w == 0.0 {
            continue;
        }
        let ww = w * w;
        let w3 = ww * w;
        w2[g] = ww;
        let s = &mut nw[g * GROUP_SUMS..(g + 1) * GROUP_SUMS];
        s[0] += ww;
        s[1] += ww * p.q[g];
        s[2] += ww * ww;
        s[3] += ww * p.c[g];
        s[4] += w;
        s[5] += ww;
        s[6] += w3;
        s[7] += ww * ww;
        s[8] += w3;
        s[9] += w3 * ww;
        s[10] += w * p.c1[g];
        s[11] += ww * p.c1[g] + w * p.c[g];
        s[12] += w3 * p.c1[g] + w * p.c3[g];
        s[13] += w3 * p.c[g] + ww * p.c3[g];
        w1[g] = w;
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
        let w = w1[g];
        let s = &mut ns[ch * CHANNEL_SUMS..(ch + 1) * CHANNEL_SUMS];
        s[0] += u * u;
        s[1] += u * p.v[ch];
        s[2] += w2[g] * u;
        s[3] += w2[g] * p.v[ch] + u * p.c[g];
        s[4] += u;
        s[5] += w * u;
        s[6] += w * u;
        s[7] += u * p.c1[g] + w * p.v[ch];
    }
    if !nw.iter().chain(ns.iter()).all(|v| v.is_finite()) {
        return false;
    }
    fw.copy_from_slice(nw);
    fs.copy_from_slice(ns);
    true
}

/// `(f, ν)` of channel `ch` (module docs): the terms less their least
/// squares on `(1, ω)` at the weights `ω`, or, where the present weights
/// are all equal to within [`COLLINEAR`], less their projection on `ω`
/// alone. `None` where the factor has nothing to be read from.
pub(super) fn read(lay: &Layout, fw: &[f64], fs: &[f64], ch: usize) -> Option<(f64, f64)> {
    let (ratio, phi, nu) = centred(lay, fw, fs, ch)?;
    let f = ratio / phi;
    // `1 + 2 Be / Ge` is at or above 0 for any terms; a value under 0 is
    // the rounding of one at 0, which has no factor to divide by.
    (f > 0.0 && f.is_finite()).then_some((f, nu))
}

/// `(1 + 2 Be / Ge, φ, ν)` of channel `ch`, [`read`]'s parts.
pub(super) fn centred(lay: &Layout, fw: &[f64], fs: &[f64], ch: usize) -> Option<(f64, f64, f64)> {
    let g = lay.group_of[ch];
    let w: &[f64; GROUP_SUMS] = fw[g * GROUP_SUMS..(g + 1) * GROUP_SUMS].try_into().ok()?;
    let c: &[f64; CHANNEL_SUMS] = fs[ch * CHANNEL_SUMS..(ch + 1) * CHANNEL_SUMS]
        .try_into()
        .ok()?;
    let [n, q, d, y, s1, s2, s3, s4, n1, d3, y00, y01, y02, y12] = *w;
    let [gg, b, h, x, z, u, h0, x0] = *c;
    // Not above 0, or not a number.
    if s2.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let delta = s1 * s3 - s2 * s2;
    let (ge, be, phi) = if delta > COLLINEAR * (s1 * s3) {
        // Least squares of the terms on (1, ω) at the weights ω.
        let b0 = (s3 * z - s2 * u) / delta;
        let b1 = (s1 * u - s2 * z) / delta;
        let ge = gg - 2.0 * (b0 * h0 + b1 * h) + b0 * b0 * n + 2.0 * b0 * b1 * n1 + b1 * b1 * d;
        let be = b - (b0 * x0 + b1 * x) + b0 * b0 * y00 + b0 * b1 * y01 + b1 * b1 * y;
        // C = [S3 −S2; −S2 S1] / Δ, W = C V C with V = [S2 S3; S3 S4]:
        // the null covariance of (b0, b1). tr2(K) is the trace of C K.
        let (c00, c01, c11) = (s3 / delta, -s2 / delta, s1 / delta);
        let (cv00, cv01) = (c00 * s2 + c01 * s3, c00 * s3 + c01 * s4);
        let (cv10, cv11) = (c01 * s2 + c11 * s3, c01 * s3 + c11 * s4);
        let w00 = cv00 * c00 + cv01 * c01;
        let w01 = cv00 * c01 + cv01 * c11;
        let w11 = cv10 * c01 + cv11 * c11;
        let tr2 = |k00: f64, k01: f64, k10: f64, k11: f64| {
            (s3 * k00 - s2 * (k01 + k10) + s1 * k11) / delta
        };
        let eg = n - 2.0 * tr2(n1, d, d, d3) + w00 * n + 2.0 * w01 * n1 + w11 * d;
        let eb =
            -2.0 * tr2(y01, 2.0 * y, y02, y12) + 2.0 * w00 * y00 + 2.0 * w01 * y01 + 2.0 * w11 * y;
        if eg.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return None;
        }
        (ge, be, 1.0 + eb / eg)
    } else {
        // Every present weight equal: the two columns are one, and the
        // projection on ω alone is the fit.
        let beta = z / s2;
        let ge = gg - 2.0 * beta * h + beta * beta * d;
        let be = b - beta * x + beta * beta * y;
        (ge, be, 1.0 - 2.0 * y / (s2 * n - d))
    };
    let nu = phi * n * n / (2.0 * q);
    // The centred lag 0 is `G` less the fitted part's; where the terms lie
    // in the fit's span (a run of equal indicators) it is 0 but for the
    // rounding of that difference, about `ε G`, and is read as 0.
    if !(phi > 0.0 && ge > RESIDUAL * gg && nu > 0.0) {
        return None;
    }
    Some((1.0 + 2.0 * be / ge, phi, nu))
}

pub(super) use super::read::through_t;
pub use super::read::wald_on_chi2;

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
