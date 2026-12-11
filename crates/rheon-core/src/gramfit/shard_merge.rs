//! Exact and permutation-invariant shard merging for additive model states
//! (docs/PLAN.md task 528; docs/records/SHARD-MERGE-DESIGN.md).
//!
//! For data split across processes or machines in no time order (no decay, no
//! window, no clock, and no lagged cross-shard co-moments), this module
//! provides two layers:
//!
//! 1. **Merge-only exact accumulation (`SCHEMA_VERSION = 72`, `0` extra
//!    per-row bytes, `0` per-row slowdown):** merges existing undecayed,
//!    unwindowed additive states using Shewchuk's exact [`crate::exact::Expansion`]
//!    and multi-shard parallel Chan / Pébay formulas anchored to a
//!    permutation-invariant pivot. Merging any fixed set of shards in any
//!    order (`1`, `7`, or `1,000` shards) is **bit-identical** across all
//!    permutations and immune to large-offset cancellation. Because each
//!    shard's internal per-row `f64` updates round differently across splits,
//!    `1` vs `7` vs `1,000` row splits agree to a few ULPs rather than to
//!    the last bit.
//! 2. **Exact fixed-point superaccumulator ([`SuperAcc`], `34` `u64` words =
//!    `272` bytes = `34x` `f64`):** covers the entire IEEE-754 `f64` exponent
//!    range (`2^-1074 .. 2^1023`) with 78 overflow/sign guard bits, zero
//!    `unsafe`, zero `libm`, and exact ties-to-even rounding. When used on
//!    the per-row path ([`ExactGramAcc`]), `1`, `7`, and `1,000` arbitrary
//!    row partitions produce **bit-identical** sums and fits — at `34x` state
//!    growth (breaching the `256 KiB` per-group default cap at `k = 42`).
//!
//! A merged state produces the final fit and post-merge serving predictions,
//! never the shards' per-row out-of-sample prequential predictions or
//! cross-shard lagged co-moments.

use std::collections::BTreeMap;

use crate::Decay;
use crate::audit::{Audit, CoMoments, Moments};
use crate::calibration::Calibration;
use crate::ddsketch::{DdSketch, Mapping};
use crate::ddsketch_model::DdSketchModel;
use crate::ewclass::EwClass;
use crate::ewcov::{EwCov, EwCovDiag};
use crate::ewridge::EwRidge;
use crate::exact::Expansion;
use crate::gaps::{Acc, Grams, TargetGaps};
use crate::gramfit::{GramArrays, OwnedGram};
use crate::isotonic::Isotonic;
use crate::lasso::Lasso;
use crate::margbins::MarginalBins;
use crate::marginal::Marginal;
use crate::rls::Rls;

/// Standard dense lower-triangular Cholesky factorization `A = L L^T` in place
/// (row-major `k x k`). Returns `false` if any pivot is non-positive or non-finite.
fn cholesky_lower_in_place(a: &mut [f64], k: usize) -> bool {
    for i in 0..k {
        for j in 0..=i {
            let mut sum = a[i * k + j];
            for p in 0..j {
                sum -= a[i * k + p] * a[j * k + p];
            }
            if i == j {
                if !(sum > 0.0 && sum.is_finite()) {
                    return false;
                }
                a[i * k + i] = sum.sqrt();
            } else {
                a[i * k + j] = sum / a[j * k + j];
            }
        }
        for j in (i + 1)..k {
            a[i * k + j] = 0.0;
        }
    }
    true
}

/// `2^e` exactly for `e` in `-1074..=1023`, infinite above.
fn pow2(e: i64) -> f64 {
    if e > 1023 {
        f64::INFINITY
    } else if e >= -1022 {
        f64::from_bits(((e + 1023) as u64) << 52)
    } else {
        f64::from_bits(1u64 << (e + 1074))
    }
}

/// Number of 64-bit words in [`SuperAcc`]: `ceil((1023 + 1074 + 1) / 64) + 1 = 34`.
pub const SUPER_ACC_WORDS: usize = 34;

/// Size in bytes of one [`SuperAcc`] (`272` bytes = `34x` one `f64`).
pub const SUPER_ACC_BYTES: usize = SUPER_ACC_WORDS * 8;

/// Whether a [`Decay`] performs no forgetting (`Halflife(inf)` or `Lam(1.0)`).
#[inline]
pub(crate) fn is_undecayed(d: Decay) -> bool {
    match d {
        Decay::Halflife(h) => h.is_infinite() && h.is_sign_positive(),
        Decay::Lam(l) => l == 1.0,
    }
}

/// Exact product `a * b = hi + lo` in plain IEEE-754 `f64` arithmetic via
/// Veltkamp-Dekker splitting (no FMA or `libm` dependency).
#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    const SPLIT: f64 = 134_217_729.0; // 2^27 + 1
    const THRESH: f64 = 1.0e150;
    const SCALE_DOWN: f64 = 1.110_223_024_625_156_5e-16; // 2^-53
    const SCALE_UP: f64 = 9_007_199_254_740_992.0; // 2^53
    let p = a * b;
    if !p.is_finite() || p == 0.0 {
        return (p, 0.0);
    }
    let (sa, sb, unscale) = if a.abs() > THRESH || b.abs() > THRESH {
        let (a2, s1) = if a.abs() > THRESH {
            (a * SCALE_DOWN, SCALE_UP)
        } else {
            (a, 1.0)
        };
        let (b2, s2) = if b.abs() > THRESH {
            (b * SCALE_DOWN, SCALE_UP)
        } else {
            (b, 1.0)
        };
        (a2, b2, s1 * s2)
    } else {
        (a, b, 1.0)
    };
    let ca = SPLIT * sa;
    let a_hi = ca - (ca - sa);
    let a_lo = sa - a_hi;
    let cb = SPLIT * sb;
    let b_hi = cb - (cb - sb);
    let b_lo = sb - b_hi;
    let ps = sa * sb;
    let err = ((a_hi * b_hi - ps) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    let lo = err * unscale;
    if lo.is_finite() { (p, lo) } else { (p, 0.0) }
}

/// Exact Knuth TwoSum `a + b = hi + lo`.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    let err = (a - (s - v)) + (b - v);
    (s, err)
}

/// Add exact product `a * b` into an [`Expansion`].
#[inline]
fn exp_add_prod(exp: &mut Expansion, a: f64, b: f64) {
    if a == 0.0 || b == 0.0 {
        return;
    }
    let (hi, lo) = two_prod(a, b);
    exp.add(hi);
    if lo != 0.0 {
        exp.add(lo);
    }
}

/// Add exact product `(a_hi + a_lo) * (b_hi + b_lo)` into an [`Expansion`].
#[inline]
fn exp_add_pair_prod(exp: &mut Expansion, a: (f64, f64), b: (f64, f64)) {
    exp_add_prod(exp, a.0, b.0);
    if a.1 != 0.0 {
        exp_add_prod(exp, a.1, b.0);
    }
    if b.1 != 0.0 {
        exp_add_prod(exp, a.0, b.1);
    }
    if a.1 != 0.0 && b.1 != 0.0 {
        exp_add_prod(exp, a.1, b.1);
    }
}

/// Top two canonical parts `(hi, lo)` of an [`Expansion`].
#[inline]
fn exp_pair(exp: &Expansion) -> (f64, f64) {
    let parts = exp.parts();
    match parts.len() {
        0 => (0.0, 0.0),
        1 => (parts[0], 0.0),
        n => (parts[n - 1], parts[n - 2]),
    }
}

/// Double-double division `(n_hi + n_lo) / d` (with `d > 0.0`) returning `(q_hi, q_lo)`.
#[inline]
fn div_pair_f64(num: (f64, f64), d: f64) -> (f64, f64) {
    if d == 0.0 || (num.0 == 0.0 && num.1 == 0.0) {
        return (0.0, 0.0);
    }
    let q_hi = num.0 / d;
    let (p_hi, p_lo) = two_prod(q_hi, d);
    let r = ((num.0 - p_hi) - p_lo) + num.1;
    let q_lo = r / d;
    two_sum(q_hi, q_lo)
}

/// Exact sum of a slice of finite `f64`s, rounded once to nearest ties-to-even.
/// Strictly permutation bit-identical.
pub fn exact_sum(values: &[f64]) -> f64 {
    let mut exp = Expansion::new();
    for &v in values {
        exp.add(v);
    }
    exp.value()
}

/// Exact sum of compensated `(hi, lo)` pairs, returning canonical `(h1, h2)`.
/// Strictly permutation bit-identical.
pub fn exact_sum_pair(pairs: &[(f64, f64)]) -> (f64, f64) {
    let mut exp = Expansion::new();
    for &(hi, lo) in pairs {
        exp.add(hi);
        if lo != 0.0 {
            exp.add(lo);
        }
    }
    exp_pair(&exp)
}

/// Exact permutation-invariant weighted mean over `(w_s, m_hi_s, m_lo_s)` tuples.
///
/// Uses the minimum positive-weight `m_hi_s` (under `f64::total_cmp`) as a
/// permutation-invariant anchor so large offsets (such as `1e8`) suffer zero
/// cancellation. Returns `(total_w, mean_hi, mean_lo)`.
pub fn exact_weighted_mean(shards: &[(f64, f64, f64)]) -> (f64, f64, f64) {
    let mut w_exp = Expansion::new();
    let mut anchor: Option<f64> = None;
    for &(w, m, _) in shards {
        if w > 0.0 {
            w_exp.add(w);
            anchor = Some(match anchor {
                None => m,
                Some(a) => {
                    if m.total_cmp(&a).is_lt() {
                        m
                    } else {
                        a
                    }
                }
            });
        }
    }
    let total_w = w_exp.value();
    let Some(anchor) = anchor else {
        return (0.0, 0.0, 0.0);
    };
    if total_w <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let mut num = Expansion::new();
    for &(w, m, m_lo) in shards {
        if w > 0.0 {
            let (d_hi, d_lo1) = two_sum(m, -anchor);
            let (d_hi, d_lo2) = two_sum(d_hi, d_lo1 + m_lo);
            exp_add_prod(&mut num, w, d_hi);
            if d_lo2 != 0.0 {
                exp_add_prod(&mut num, w, d_lo2);
            }
        }
    }
    let (q_hi, q_lo) = div_pair_f64(exp_pair(&num), total_w);
    let (m_hi, m_lo1) = two_sum(anchor, q_hi);
    let (m_hi, m_lo) = two_sum(m_hi, m_lo1 + q_lo);
    (total_w, m_hi, m_lo)
}

/// Exact difference `(m_hi + m_lo) - (g_hi + g_lo)` as a `(hi, lo)` pair.
#[inline]
fn diff_pair(m_hi: f64, m_lo: f64, g_hi: f64, g_lo: f64) -> (f64, f64) {
    let (d_hi, e1) = two_sum(m_hi, -g_hi);
    let (l_hi, e2) = two_sum(m_lo, -g_lo);
    let (s_hi, s_lo) = two_sum(d_hi, e1 + l_hi + e2);
    (s_hi, s_lo)
}

/// Exact permutation-invariant multi-shard centered co-moment:
/// `C = (1 / W) * sum_s [ w_s * c_s + w_s * dm_i_s * dm_j_s ]`
/// where `dm_i_s = m_i_s - M_i` and `dm_j_s = m_j_s - M_j` are exact `(hi, lo)`
/// deviations from the permutation-invariant global means.
fn exact_comoment_pairs(
    total_w: f64,
    terms: impl Iterator<Item = (f64, f64, (f64, f64), (f64, f64))>,
) -> f64 {
    if total_w <= 0.0 {
        return 0.0;
    }
    let mut acc = Expansion::new();
    for (w, c, di, dj) in terms {
        if w > 0.0 {
            exp_add_prod(&mut acc, w, c);
            let mut prod = Expansion::new();
            exp_add_pair_prod(&mut prod, di, dj);
            for &part in prod.parts() {
                exp_add_prod(&mut acc, w, part);
            }
        }
    }
    div_pair_f64(exp_pair(&acc), total_w).0
}

// ---------------------------------------------------------------------------
// Exact 34-word fixed-point superaccumulator (Kulisch / Neal style)
// ---------------------------------------------------------------------------

/// Exact two's-complement fixed-point superaccumulator spanning the entire
/// IEEE-754 `f64` exponent range (`2^-1074 .. 2^1023`) with 78 guard/sign bits.
///
/// Size: `34 * 8 = 272` bytes (`34x` one `f64`). Addition and merging are
/// strictly associative and commutative over all finite `f64` inputs (up to
/// `2^77` terms of `f64::MAX`), yielding bit-identical sums across `1`, `7`,
/// or `1,000` arbitrary shard partitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SuperAcc {
    words: [u64; SUPER_ACC_WORDS],
}

impl Default for SuperAcc {
    fn default() -> Self {
        Self::new()
    }
}

impl SuperAcc {
    /// The exact accumulator of `0.0`.
    pub const fn new() -> Self {
        Self {
            words: [0u64; SUPER_ACC_WORDS],
        }
    }

    /// Whether the accumulated exact value is zero.
    pub fn is_zero(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    /// Add a finite `f64` exactly. Non-finite inputs are ignored.
    #[inline]
    pub fn add_f64(&mut self, x: f64) {
        if x == 0.0 || !x.is_finite() {
            return;
        }
        let bits = x.to_bits();
        let neg = (bits >> 63) != 0;
        let exp_bits = ((bits >> 52) & 0x7ff) as usize;
        let frac = bits & ((1u64 << 52) - 1);
        let (sig, bit_pos) = if exp_bits == 0 {
            (frac, 0usize)
        } else {
            ((1u64 << 52) | frac, exp_bits - 1)
        };
        let w = bit_pos / 64;
        let s = bit_pos % 64;
        let lo = sig << s;
        let hi = if s == 0 { 0 } else { sig >> (64 - s) };
        if !neg {
            let (v0, c0) = self.words[w].overflowing_add(lo);
            self.words[w] = v0;
            let (v1, c1a) = self.words[w + 1].overflowing_add(hi);
            let (v1, c1b) = v1.overflowing_add(u64::from(c0));
            self.words[w + 1] = v1;
            let mut carry = c1a || c1b;
            let mut i = w + 2;
            while carry && i < SUPER_ACC_WORDS {
                let (vi, ci) = self.words[i].overflowing_add(1);
                self.words[i] = vi;
                carry = ci;
                i += 1;
            }
        } else {
            let (v0, b0) = self.words[w].overflowing_sub(lo);
            self.words[w] = v0;
            let (v1, b1a) = self.words[w + 1].overflowing_sub(hi);
            let (v1, b1b) = v1.overflowing_sub(u64::from(b0));
            self.words[w + 1] = v1;
            let mut borrow = b1a || b1b;
            let mut i = w + 2;
            while borrow && i < SUPER_ACC_WORDS {
                let (vi, bi) = self.words[i].overflowing_sub(1);
                self.words[i] = vi;
                borrow = bi;
                i += 1;
            }
        }
    }

    /// Add the exact product `a * b` (via Veltkamp-Dekker [`two_prod`]) with
    /// zero rounding loss.
    #[inline]
    pub fn add_prod(&mut self, a: f64, b: f64) {
        if a == 0.0 || b == 0.0 {
            return;
        }
        let (hi, lo) = two_prod(a, b);
        self.add_f64(hi);
        if lo != 0.0 {
            self.add_f64(lo);
        }
    }

    /// Add another [`SuperAcc`] into `self` in place (exact 34-word carry-add).
    #[inline]
    pub fn merge_assign(&mut self, other: &Self) {
        let mut carry = false;
        for i in 0..SUPER_ACC_WORDS {
            let (s1, c1) = self.words[i].overflowing_add(other.words[i]);
            let (s2, c2) = s1.overflowing_add(u64::from(carry));
            self.words[i] = s2;
            carry = c1 || c2;
        }
    }

    /// Exact sum of `self` and `other`.
    #[inline]
    pub fn merge(&self, other: &Self) -> Self {
        let mut out = *self;
        out.merge_assign(other);
        out
    }

    /// The exact value as doubles that sum to it: each 32-bit half of a word
    /// of the magnitude at its place (bit `b` is `2^(b - 1074)`), which a
    /// double holds exactly, signed. Few are nonzero: those the values
    /// summed reach. A part past the largest double is infinite.
    #[allow(clippy::needless_range_loop)]
    pub(crate) fn components(&self) -> Vec<f64> {
        let neg = (self.words[SUPER_ACC_WORDS - 1] >> 63) != 0;
        let mag = if neg {
            let mut m = [0u64; SUPER_ACC_WORDS];
            let mut carry = true;
            for i in 0..SUPER_ACC_WORDS {
                let (v, c) = (!self.words[i]).overflowing_add(u64::from(carry));
                m[i] = v;
                carry = c;
            }
            m
        } else {
            self.words
        };
        let sign = if neg { -1.0 } else { 1.0 };
        let mut out = Vec::new();
        for (i, &w) in mag.iter().enumerate() {
            for half in 0..2 {
                let c = (w >> (32 * half)) & 0xffff_ffff;
                if c == 0 {
                    continue;
                }
                let e = (64 * i + 32 * half) as i64 - 1074;
                out.push(sign * (c as f64) * pow2(e));
            }
        }
        out
    }

    /// Round the exact accumulated value once to nearest IEEE-754 `f64`
    /// (ties to even).
    #[allow(clippy::needless_range_loop)]
    pub fn to_f64(&self) -> f64 {
        let neg = (self.words[SUPER_ACC_WORDS - 1] >> 63) != 0;
        let mag = if neg {
            let mut m = [0u64; SUPER_ACC_WORDS];
            let mut carry = true;
            for i in 0..SUPER_ACC_WORDS {
                let (v, c) = (!self.words[i]).overflowing_add(u64::from(carry));
                m[i] = v;
                carry = c;
            }
            m
        } else {
            self.words
        };
        let Some(top) = (0..SUPER_ACC_WORDS).rev().find(|&i| mag[i] != 0) else {
            return 0.0;
        };
        let msb = top * 64 + (63 - mag[top].leading_zeros() as usize);
        if msb <= 51 {
            return f64::from_bits((u64::from(neg) << 63) | mag[0]);
        }
        let shift = msb - 52;
        let w = shift / 64;
        let s = shift % 64;
        let mut sig = (mag[w] >> s)
            | if s > 0 && w + 1 < SUPER_ACC_WORDS {
                mag[w + 1] << (64 - s)
            } else {
                0
            };
        sig &= (1u64 << 53) - 1;
        if shift > 0 {
            let r_pos = shift - 1;
            let rw = r_pos / 64;
            let rs = r_pos % 64;
            let round_bit = (mag[rw] >> rs) & 1;
            let lower_in_rw = rs > 0 && (mag[rw] & ((1u64 << rs) - 1)) != 0;
            let lower_words = (0..rw).any(|i| mag[i] != 0);
            let sticky = lower_in_rw || lower_words;
            if round_bit == 1 && (sticky || (sig & 1) == 1) {
                sig += 1;
            }
        }
        let mut exp_bits = shift + 1;
        if sig == (1u64 << 53) {
            sig >>= 1;
            exp_bits += 1;
        }
        if exp_bits >= 2047 {
            return if neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        let frac = sig & ((1u64 << 52) - 1);
        f64::from_bits((u64::from(neg) << 63) | ((exp_bits as u64) << 52) | frac)
    }
}

/// Prototype per-row superaccumulator Gram over raw sums (`sum w`, `sum w x_i`,
/// `sum w x_i x_j`) for measuring true `1`-vs-`7`-vs-`1,000` split bit-identity
/// against [`SUPER_ACC_BYTES`] (`34x` state growth).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactGramAcc {
    k: usize,
    w_sum: SuperAcc,
    q_sum: SuperAcc,
    sx: Vec<SuperAcc>,
    sxx: Vec<SuperAcc>,
}

impl ExactGramAcc {
    /// Allocate an empty superaccumulator Gram for `k` columns.
    pub fn new(k: usize) -> Self {
        let tri = k * (k + 1) / 2;
        Self {
            k,
            w_sum: SuperAcc::new(),
            q_sum: SuperAcc::new(),
            sx: vec![SuperAcc::new(); k],
            sxx: vec![SuperAcc::new(); tri],
        }
    }

    /// Exact raw-accumulator payload size in bytes: `272 * (2 + k + k(k+1)/2)`.
    pub fn state_bytes(&self) -> usize {
        SUPER_ACC_BYTES * (2 + self.k + self.sxx.len())
    }

    /// Accumulate one unweighted (`w = 1.0`) or weighted row `x` exactly.
    pub fn update(&mut self, x: &[f64], w: f64) {
        debug_assert_eq!(x.len(), self.k);
        if !(w > 0.0 && w.is_finite()) {
            return;
        }
        self.w_sum.add_f64(w);
        self.q_sum.add_prod(w, w);
        let mut idx = 0;
        if w == 1.0 {
            for i in 0..self.k {
                let xi = x[i];
                self.sx[i].add_f64(xi);
                for &xj in &x[..=i] {
                    self.sxx[idx].add_prod(xi, xj);
                    idx += 1;
                }
            }
        } else {
            for i in 0..self.k {
                let (wxi_hi, wxi_lo) = two_prod(w, x[i]);
                self.sx[i].add_f64(wxi_hi);
                if wxi_lo != 0.0 {
                    self.sx[i].add_f64(wxi_lo);
                }
                for &xj in &x[..=i] {
                    self.sxx[idx].add_prod(wxi_hi, xj);
                    if wxi_lo != 0.0 {
                        self.sxx[idx].add_prod(wxi_lo, xj);
                    }
                    idx += 1;
                }
            }
        }
    }

    /// Merge multiple [`ExactGramAcc`] shards with bit-identical associativity
    /// and commutativity.
    pub fn merge_all(shards: &[&Self]) -> Result<Self, String> {
        let Some((&first, rest)) = shards.split_first() else {
            return Err(
                "exact_gram: cannot merge an empty slice of shards. Pass at least one shard."
                    .into(),
            );
        };
        for &s in rest {
            if s.k != first.k {
                return Err(format!(
                    "exact_gram: column count mismatch ({} vs {}). Pass shards with matching \
                     feature counts.",
                    first.k, s.k
                ));
            }
        }
        let mut out = Self::new(first.k);
        for &s in shards {
            out.w_sum.merge_assign(&s.w_sum);
            out.q_sum.merge_assign(&s.q_sum);
            for (d, src) in out.sx.iter_mut().zip(&s.sx) {
                d.merge_assign(src);
            }
            for (d, src) in out.sxx.iter_mut().zip(&s.sxx) {
                d.merge_assign(src);
            }
        }
        Ok(out)
    }

    /// Convert the exact superaccumulated raw sums into an [`EwCov`] (`w_sum`,
    /// means, centered lower triangle). Each co-moment is centred exactly,
    ///
    /// ```text
    /// c_ij = (W·S_ij − S_i·S_j) / W²
    /// ```
    ///
    /// with the numerator formed in exact expansion arithmetic from the
    /// sums' exact parts and rounded once, then divided by `W²`: a few
    /// rounding errors of `c_ij` itself, at any offset of the columns. The
    /// raw form, `S_ij/W − m_i m_j` in doubles, loses every digit of the
    /// spread once the offset's square passes it by `2^53`.
    pub fn to_ewcov(&self) -> EwCov {
        let w = self.w_sum.to_f64();
        let q = self.q_sum.to_f64();
        let mut out = EwCov::new(self.k).without_runs();
        if w <= 0.0 {
            return out;
        }
        let means: Vec<f64> = self.sx.iter().map(|s| s.to_f64() / w).collect();
        let w_parts = self.w_sum.components();
        let sx_parts: Vec<Vec<f64>> = self.sx.iter().map(SuperAcc::components).collect();
        let mut lower = Vec::with_capacity(self.sxx.len());
        let mut idx = 0;
        for i in 0..self.k {
            for j in 0..=i {
                let mut num = Expansion::new();
                for &a in &w_parts {
                    for b in self.sxx[idx].components() {
                        exp_add_prod(&mut num, a, b);
                    }
                }
                for &a in &sx_parts[i] {
                    for &b in &sx_parts[j] {
                        exp_add_prod(&mut num, -a, b);
                    }
                }
                lower.push(num.value() / w / w);
                idx += 1;
            }
        }
        out.set_moments_packed(&means, &lower, w, Some(q));
        out
    }
}

// ---------------------------------------------------------------------------
// Merge-only exact shard utilities over Schema-72 core additive structs
// ---------------------------------------------------------------------------

/// Minimal zero-dependency in-memory `serde` value bridge so `shard_merge`
/// can reconstruct private-field structs (`EwCov`, `EwCovDiag`, `TargetMoments`)
/// via their own `Serialize`/`Deserialize` schemas without adding crate
/// dependencies or touching §5-owned files.
mod serde_val {
    use std::fmt;

    use serde::de::{self, IntoDeserializer};
    use serde::ser;

    #[derive(Debug, Clone)]
    struct BridgeErr(String);

    impl fmt::Display for BridgeErr {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.0)
        }
    }
    impl std::error::Error for BridgeErr {}
    impl ser::Error for BridgeErr {
        fn custom<T: fmt::Display>(msg: T) -> Self {
            Self(msg.to_string())
        }
    }
    impl de::Error for BridgeErr {
        fn custom<T: fmt::Display>(msg: T) -> Self {
            Self(msg.to_string())
        }
    }

    #[derive(Debug, Clone)]
    enum Val {
        Unit,
        Bool(bool),
        I64(i64),
        U64(u64),
        F64(f64),
        Str(String),
        None,
        Some(Box<Val>),
        Seq(Vec<Val>),
        Map(Vec<(Val, Val)>),
    }

    struct ValSer;
    impl ser::Serializer for ValSer {
        type Ok = Val;
        type Error = BridgeErr;
        type SerializeSeq = SeqSer;
        type SerializeTuple = SeqSer;
        type SerializeTupleStruct = SeqSer;
        type SerializeTupleVariant = Unsupported;
        type SerializeMap = MapSer;
        type SerializeStruct = MapSer;
        type SerializeStructVariant = Unsupported;

        fn serialize_bool(self, v: bool) -> Result<Val, BridgeErr> {
            Ok(Val::Bool(v))
        }
        fn serialize_i8(self, v: i8) -> Result<Val, BridgeErr> {
            Ok(Val::I64(i64::from(v)))
        }
        fn serialize_i16(self, v: i16) -> Result<Val, BridgeErr> {
            Ok(Val::I64(i64::from(v)))
        }
        fn serialize_i32(self, v: i32) -> Result<Val, BridgeErr> {
            Ok(Val::I64(i64::from(v)))
        }
        fn serialize_i64(self, v: i64) -> Result<Val, BridgeErr> {
            Ok(Val::I64(v))
        }
        fn serialize_u8(self, v: u8) -> Result<Val, BridgeErr> {
            Ok(Val::U64(u64::from(v)))
        }
        fn serialize_u16(self, v: u16) -> Result<Val, BridgeErr> {
            Ok(Val::U64(u64::from(v)))
        }
        fn serialize_u32(self, v: u32) -> Result<Val, BridgeErr> {
            Ok(Val::U64(u64::from(v)))
        }
        fn serialize_u64(self, v: u64) -> Result<Val, BridgeErr> {
            Ok(Val::U64(v))
        }
        fn serialize_f32(self, v: f32) -> Result<Val, BridgeErr> {
            Ok(Val::F64(f64::from(v)))
        }
        fn serialize_f64(self, v: f64) -> Result<Val, BridgeErr> {
            Ok(Val::F64(v))
        }
        fn serialize_char(self, v: char) -> Result<Val, BridgeErr> {
            Ok(Val::Str(v.to_string()))
        }
        fn serialize_str(self, v: &str) -> Result<Val, BridgeErr> {
            Ok(Val::Str(v.to_owned()))
        }
        fn serialize_bytes(self, v: &[u8]) -> Result<Val, BridgeErr> {
            Ok(Val::Seq(
                v.iter().map(|&b| Val::U64(u64::from(b))).collect(),
            ))
        }
        fn serialize_none(self) -> Result<Val, BridgeErr> {
            Ok(Val::None)
        }
        fn serialize_some<T: ?Sized + ser::Serialize>(self, v: &T) -> Result<Val, BridgeErr> {
            Ok(Val::Some(Box::new(v.serialize(ValSer)?)))
        }
        fn serialize_unit(self) -> Result<Val, BridgeErr> {
            Ok(Val::Unit)
        }
        fn serialize_unit_struct(self, _: &'static str) -> Result<Val, BridgeErr> {
            Ok(Val::Unit)
        }
        fn serialize_unit_variant(
            self,
            _: &'static str,
            _: u32,
            variant: &'static str,
        ) -> Result<Val, BridgeErr> {
            Ok(Val::Str(variant.to_owned()))
        }
        fn serialize_newtype_struct<T: ?Sized + ser::Serialize>(
            self,
            _: &'static str,
            v: &T,
        ) -> Result<Val, BridgeErr> {
            v.serialize(ValSer)
        }
        fn serialize_newtype_variant<T: ?Sized + ser::Serialize>(
            self,
            _: &'static str,
            _: u32,
            variant: &'static str,
            v: &T,
        ) -> Result<Val, BridgeErr> {
            Ok(Val::Map(vec![(
                Val::Str(variant.to_owned()),
                v.serialize(ValSer)?,
            )]))
        }
        fn serialize_seq(self, len: Option<usize>) -> Result<SeqSer, BridgeErr> {
            Ok(SeqSer(Vec::with_capacity(len.unwrap_or(0))))
        }
        fn serialize_tuple(self, len: usize) -> Result<SeqSer, BridgeErr> {
            Ok(SeqSer(Vec::with_capacity(len)))
        }
        fn serialize_tuple_struct(self, _: &'static str, len: usize) -> Result<SeqSer, BridgeErr> {
            Ok(SeqSer(Vec::with_capacity(len)))
        }
        fn serialize_tuple_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Unsupported, BridgeErr> {
            Err(BridgeErr(
                "shard_merge: tuple variants are unsupported. Pass an additive model state.".into(),
            ))
        }
        fn serialize_map(self, len: Option<usize>) -> Result<MapSer, BridgeErr> {
            Ok(MapSer {
                entries: Vec::with_capacity(len.unwrap_or(0)),
                key: None,
            })
        }
        fn serialize_struct(self, _: &'static str, len: usize) -> Result<MapSer, BridgeErr> {
            Ok(MapSer {
                entries: Vec::with_capacity(len),
                key: None,
            })
        }
        fn serialize_struct_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Unsupported, BridgeErr> {
            Err(BridgeErr(
                "shard_merge: struct variants are unsupported. Pass an additive model state."
                    .into(),
            ))
        }
    }

    struct SeqSer(Vec<Val>);
    impl ser::SerializeSeq for SeqSer {
        type Ok = Val;
        type Error = BridgeErr;
        fn serialize_element<T: ?Sized + ser::Serialize>(
            &mut self,
            v: &T,
        ) -> Result<(), BridgeErr> {
            self.0.push(v.serialize(ValSer)?);
            Ok(())
        }
        fn end(self) -> Result<Val, BridgeErr> {
            Ok(Val::Seq(self.0))
        }
    }
    impl ser::SerializeTuple for SeqSer {
        type Ok = Val;
        type Error = BridgeErr;
        fn serialize_element<T: ?Sized + ser::Serialize>(
            &mut self,
            v: &T,
        ) -> Result<(), BridgeErr> {
            self.0.push(v.serialize(ValSer)?);
            Ok(())
        }
        fn end(self) -> Result<Val, BridgeErr> {
            Ok(Val::Seq(self.0))
        }
    }
    impl ser::SerializeTupleStruct for SeqSer {
        type Ok = Val;
        type Error = BridgeErr;
        fn serialize_field<T: ?Sized + ser::Serialize>(&mut self, v: &T) -> Result<(), BridgeErr> {
            self.0.push(v.serialize(ValSer)?);
            Ok(())
        }
        fn end(self) -> Result<Val, BridgeErr> {
            Ok(Val::Seq(self.0))
        }
    }

    struct MapSer {
        entries: Vec<(Val, Val)>,
        key: Option<Val>,
    }
    impl ser::SerializeMap for MapSer {
        type Ok = Val;
        type Error = BridgeErr;
        fn serialize_key<T: ?Sized + ser::Serialize>(&mut self, k: &T) -> Result<(), BridgeErr> {
            self.key = Some(k.serialize(ValSer)?);
            Ok(())
        }
        fn serialize_value<T: ?Sized + ser::Serialize>(&mut self, v: &T) -> Result<(), BridgeErr> {
            let k = self.key.take().ok_or_else(|| {
                BridgeErr(
                    "shard_merge: map entry has no key. Check that the state is intact.".into(),
                )
            })?;
            self.entries.push((k, v.serialize(ValSer)?));
            Ok(())
        }
        fn end(self) -> Result<Val, BridgeErr> {
            Ok(Val::Map(self.entries))
        }
    }
    impl ser::SerializeStruct for MapSer {
        type Ok = Val;
        type Error = BridgeErr;
        fn serialize_field<T: ?Sized + ser::Serialize>(
            &mut self,
            k: &'static str,
            v: &T,
        ) -> Result<(), BridgeErr> {
            self.entries
                .push((Val::Str(k.to_owned()), v.serialize(ValSer)?));
            Ok(())
        }
        fn end(self) -> Result<Val, BridgeErr> {
            Ok(Val::Map(self.entries))
        }
    }

    struct Unsupported;
    impl ser::SerializeTupleVariant for Unsupported {
        type Ok = Val;
        type Error = BridgeErr;
        fn serialize_field<T: ?Sized + ser::Serialize>(&mut self, _: &T) -> Result<(), BridgeErr> {
            unreachable!()
        }
        fn end(self) -> Result<Val, BridgeErr> {
            unreachable!()
        }
    }
    impl ser::SerializeStructVariant for Unsupported {
        type Ok = Val;
        type Error = BridgeErr;
        fn serialize_field<T: ?Sized + ser::Serialize>(
            &mut self,
            _: &'static str,
            _: &T,
        ) -> Result<(), BridgeErr> {
            unreachable!()
        }
        fn end(self) -> Result<Val, BridgeErr> {
            unreachable!()
        }
    }

    impl IntoDeserializer<'_, BridgeErr> for Val {
        type Deserializer = Self;
        fn into_deserializer(self) -> Self {
            self
        }
    }

    impl<'de> de::Deserializer<'de> for Val {
        type Error = BridgeErr;

        fn deserialize_any<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, BridgeErr> {
            match self {
                Val::Unit | Val::None => visitor.visit_unit(),
                Val::Bool(b) => visitor.visit_bool(b),
                Val::I64(n) => visitor.visit_i64(n),
                Val::U64(n) => visitor.visit_u64(n),
                Val::F64(x) => visitor.visit_f64(x),
                Val::Str(s) => visitor.visit_string(s),
                Val::Some(v) => visitor.visit_some(*v),
                Val::Seq(vs) => visitor.visit_seq(de::value::SeqDeserializer::new(vs.into_iter())),
                Val::Map(ms) => visitor.visit_map(de::value::MapDeserializer::new(ms.into_iter())),
            }
        }

        fn deserialize_option<V: de::Visitor<'de>>(
            self,
            visitor: V,
        ) -> Result<V::Value, BridgeErr> {
            match self {
                Val::None | Val::Unit => visitor.visit_none(),
                Val::Some(v) => visitor.visit_some(*v),
                other => visitor.visit_some(other),
            }
        }

        fn deserialize_newtype_struct<V: de::Visitor<'de>>(
            self,
            _: &'static str,
            visitor: V,
        ) -> Result<V::Value, BridgeErr> {
            visitor.visit_newtype_struct(self)
        }

        fn deserialize_enum<V: de::Visitor<'de>>(
            self,
            _: &'static str,
            _: &'static [&'static str],
            visitor: V,
        ) -> Result<V::Value, BridgeErr> {
            match self {
                Val::Str(s) => visitor.visit_enum(s.into_deserializer()),
                Val::Map(ms) => visitor.visit_enum(de::value::MapAccessDeserializer::new(
                    de::value::MapDeserializer::new(ms.into_iter()),
                )),
                other => Err(BridgeErr(format!(
                    "shard_merge: expected an enum value, got {other:?}. Check that the state is \
                     intact."
                ))),
            }
        }

        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
            bytes byte_buf unit unit_struct seq tuple tuple_struct map struct
            identifier ignored_any
        }
    }

    pub(super) fn convert<S: ser::Serialize, D: de::DeserializeOwned>(
        src: &S,
    ) -> Result<D, String> {
        let val = src.serialize(ValSer).map_err(|e| e.0)?;
        D::deserialize(val).map_err(|e| e.0)
    }
}

/// Merge undecayed [`EwCov`] shards using exact [`Expansion`] summation and
/// multi-shard parallel Chan co-moments. Bit-identical under any permutation
/// of `shards`.
pub fn merge_ewcovs(shards: &[&EwCov]) -> Result<EwCov, String> {
    let Some((&first, rest)) = shards.split_first() else {
        return Err(
            "ew_cov: cannot merge an empty slice of shards. Pass at least one shard.".into(),
        );
    };
    let k = first.k();
    let has_prior = first.has_precision_prior();
    let flushed: Vec<_> = shards.iter().map(|s| s.flushed()).collect();
    for s in &flushed {
        if s.k() != k {
            return Err(format!(
                "ew_cov: column count mismatch across shards ({k} vs {}). Pass shards with \
                 matching feature counts.",
                s.k()
            ));
        }
        if s.has_precision_prior() != has_prior {
            return Err(
                "ew_cov: shards differ in whether precision_prior is set. Pass shards with \
                 matching precision_prior settings."
                    .into(),
            );
        }
        if s.prior_scale() != 1.0 {
            return Err(
                "ew_cov: cannot shard-merge states with decay. Set half_life to inf.".into(),
            );
        }
    }
    let _ = rest;
    let mut w_exp = Expansion::new();
    let mut q_exp = Expansion::new();
    let mut all_have_q = true;
    let mut total_rows: u64 = 0;
    let mut prior_sum_min: Option<f64> = None;
    for s in &flushed {
        let w = s.n_eff();
        w_exp.add(w);
        total_rows = total_rows.saturating_add(s.rows_learned());
        match s.q_sum() {
            Some(q) => q_exp.add(q),
            None => all_have_q = false,
        }
        if w > 0.0 {
            let ps = s.precision_scale() * w;
            prior_sum_min = Some(match prior_sum_min {
                None => ps,
                Some(cur) => cur.min(ps),
            });
        }
    }
    let total_w = w_exp.value();
    let total_q = all_have_q.then(|| q_exp.value());

    #[derive(serde::Deserialize)]
    struct EwCovPrior {
        precision_prior: f64,
    }
    let first_prior = if has_prior {
        let p: EwCovPrior = serde_val::convert(first).map_err(|e| {
            format!("ew_cov: could not read precision_prior ({e}). Check that the state is intact.")
        })?;
        p.precision_prior
    } else {
        0.0
    };
    if has_prior {
        for s in &flushed[1..] {
            let p: EwCovPrior = serde_val::convert(s.as_ref()).map_err(|e| {
                format!(
                    "ew_cov: could not read precision_prior ({e}). Check that the state is intact."
                )
            })?;
            if p.precision_prior.to_bits() != first_prior.to_bits() {
                return Err(
                    "ew_cov: shards have different precision_prior values. Pass shards with \
                     matching precision_prior settings."
                        .into(),
                );
            }
        }
    }

    let mut means = vec![0.0; k];
    let mut means_lo = vec![0.0; k];
    let mut full_c = vec![0.0; k * k];
    if total_w > 0.0 {
        let mut buf = Vec::with_capacity(flushed.len());
        for i in 0..k {
            buf.clear();
            for s in &flushed {
                buf.push((s.n_eff(), s.mean(i), s.means_lo()[i]));
            }
            let (_, m_hi, m_lo) = exact_weighted_mean(&buf);
            means[i] = m_hi;
            means_lo[i] = m_lo;
        }

        let devs: Vec<Vec<(f64, f64)>> = flushed
            .iter()
            .map(|s| {
                let lo = s.means_lo();
                (0..k)
                    .map(|i| diff_pair(s.mean(i), lo[i], means[i], means_lo[i]))
                    .collect()
            })
            .collect();

        for i in 0..k {
            for j in 0..=i {
                let cij = exact_comoment_pairs(
                    total_w,
                    flushed.iter().enumerate().map(|(si, s)| {
                        (
                            s.n_eff(),
                            s.comoments().get(k, i, j),
                            devs[si][i],
                            devs[si][j],
                        )
                    }),
                );
                full_c[i * k + j] = cij;
                full_c[j * k + i] = cij;
            }
        }
    }

    // The prior's scale. One model over the rows in time order holds `s =
    // w_first / W` (each row scales it by `W_before / W_after`, the first
    // row resets it to 1), the first row's weight over the total. Shards
    // have no order, so the merge takes the least first-row weight among
    // them, each read back as `s_s · W_s` (a product of rounded ratios, so
    // within a few rounding errors of that row's weight), over the merged
    // `W`: the one model's scale when that row came first, a convention
    // otherwise, and not exact either way.
    let precision_scale = match prior_sum_min {
        Some(ps) if total_w > 0.0 && (ps / total_w).is_finite() && (ps / total_w) > 0.0 => {
            ps / total_w
        }
        _ => 1.0,
    };

    #[derive(serde::Serialize)]
    struct EwCovWire<'a> {
        k: usize,
        w_sum: f64,
        q_sum: Option<f64>,
        prior_scale: f64,
        m: &'a [f64],
        c: &'a [f64],
        precision_prior: f64,
        precision_scale: f64,
        runs: crate::Runs,
        rows_learned: u64,
        m_lo: &'a [f64],
    }
    let runs = if first.keeps_runs() {
        crate::Runs::new(k)
    } else {
        crate::Runs::off()
    };
    let wire = EwCovWire {
        k,
        w_sum: total_w,
        q_sum: total_q,
        prior_scale: 1.0,
        m: &means,
        c: &full_c,
        precision_prior: first_prior,
        precision_scale,
        runs,
        rows_learned: total_rows,
        m_lo: &means_lo,
    };
    let mut out: EwCov = serde_val::convert(&wire).map_err(|e| {
        format!("ew_cov: could not assemble merged state ({e}). Check that the shards are intact.")
    })?;
    if first.block_rows() > 0 {
        out.set_block_rows(first.block_rows());
    }
    Ok(out)
}

/// Merge undecayed [`EwCovDiag`] shards using exact [`Expansion`] summation
/// and multi-shard parallel Chan variances. Bit-identical under any
/// permutation of `shards`.
pub fn merge_ewcov_diags(shards: &[&EwCovDiag]) -> Result<EwCovDiag, String> {
    let Some((&first, rest)) = shards.split_first() else {
        return Err(
            "ew_cov_diag: cannot merge an empty slice of shards. Pass at least one shard.".into(),
        );
    };
    let k = first.k();
    for &s in shards {
        if s.k() != k {
            return Err(format!(
                "ew_cov_diag: column count mismatch across shards ({k} vs {}). Pass shards with \
                 matching feature counts.",
                s.k()
            ));
        }
        if s.prior_scale() != 1.0 {
            return Err(
                "ew_cov_diag: cannot shard-merge states with decay. Set half_life to inf.".into(),
            );
        }
    }
    let _ = rest;
    let mut w_exp = Expansion::new();
    let mut q_exp = Expansion::new();
    let mut all_have_q = true;
    let mut total_rows: u64 = 0;
    let mut prior_sum_min: Option<f64> = None;
    for &s in shards {
        let w = s.n_eff();
        w_exp.add(w);
        total_rows = total_rows.saturating_add(s.rows_learned());
        match s.q_sum() {
            Some(q) => q_exp.add(q),
            None => all_have_q = false,
        }
        if w > 0.0 {
            let ps = s.precision_scale() * w;
            prior_sum_min = Some(match prior_sum_min {
                None => ps,
                Some(cur) => cur.min(ps),
            });
        }
    }
    let total_w = w_exp.value();
    let total_q = all_have_q.then(|| q_exp.value());

    #[derive(serde::Deserialize)]
    struct DiagPrior {
        precision_prior: f64,
    }
    let read_prior = |d: &EwCovDiag| -> Result<f64, String> {
        let p: DiagPrior = serde_val::convert(d).map_err(|e| {
            format!(
                "ew_cov_diag: could not read precision_prior ({e}). Check that the state is intact."
            )
        })?;
        Ok(p.precision_prior)
    };
    let first_prior = read_prior(first)?;
    for &s in &shards[1..] {
        if read_prior(s)?.to_bits() != first_prior.to_bits() {
            return Err(
                "ew_cov_diag: shards have different precision_prior values. Pass shards with \
                 matching precision_prior settings."
                    .into(),
            );
        }
    }

    let mut means = vec![0.0; k];
    let mut means_lo = vec![0.0; k];
    let mut vars = vec![0.0; k];
    if total_w > 0.0 {
        let mut buf = Vec::with_capacity(shards.len());
        for i in 0..k {
            buf.clear();
            for &s in shards {
                // `EwCovDiag::deviation(i, 0.0) = -m[i] - m_lo[i]` recovers exact `m_lo`.
                let m_hi = s.mean(i);
                let m_lo = -s.deviation(i, 0.0) - m_hi;
                buf.push((s.n_eff(), m_hi, m_lo));
            }
            let (_, m_hi, m_lo) = exact_weighted_mean(&buf);
            means[i] = m_hi;
            means_lo[i] = m_lo;
            vars[i] = exact_comoment_pairs(
                total_w,
                shards.iter().enumerate().map(|(si, &s)| {
                    let d = diff_pair(buf[si].1, buf[si].2, m_hi, m_lo);
                    (s.n_eff(), s.comoment(i), d, d)
                }),
            );
        }
    }
    // The prior's scale. One model over the rows in time order holds `s =
    // w_first / W` (each row scales it by `W_before / W_after`, the first
    // row resets it to 1), the first row's weight over the total. Shards
    // have no order, so the merge takes the least first-row weight among
    // them, each read back as `s_s · W_s` (a product of rounded ratios, so
    // within a few rounding errors of that row's weight), over the merged
    // `W`: the one model's scale when that row came first, a convention
    // otherwise, and not exact either way.
    let precision_scale = match prior_sum_min {
        Some(ps) if total_w > 0.0 && (ps / total_w).is_finite() && (ps / total_w) > 0.0 => {
            ps / total_w
        }
        _ => 1.0,
    };

    #[derive(serde::Serialize)]
    struct EwCovDiagWire<'a> {
        k: usize,
        w_sum: f64,
        q_sum: Option<f64>,
        prior_scale: f64,
        m: &'a [f64],
        v: &'a [f64],
        precision_prior: f64,
        precision_scale: f64,
        runs: crate::Runs,
        rows_learned: u64,
        m_lo: &'a [f64],
    }
    let runs = if first.keeps_runs() {
        crate::Runs::new(k)
    } else {
        crate::Runs::off()
    };
    let wire = EwCovDiagWire {
        k,
        w_sum: total_w,
        q_sum: total_q,
        prior_scale: 1.0,
        m: &means,
        v: &vars,
        precision_prior: first_prior,
        precision_scale,
        runs,
        rows_learned: total_rows,
        m_lo: &means_lo,
    };
    serde_val::convert(&wire).map_err(|e| {
        format!(
            "ew_cov_diag: could not assemble merged state ({e}). Check that the shards are intact."
        )
    })
}

/// Exact permutation-invariant merge of [`GramArrays`] into an [`OwnedGram`].
pub fn merge_grams(
    parts: &[GramArrays<'_>],
    cols: &[usize],
    icept: Option<usize>,
) -> Result<OwnedGram, String> {
    if parts.is_empty() {
        return Err(
            "gram: cannot merge an empty slice of Gram parts. Pass at least one part.".into(),
        );
    }
    let k = cols.len();
    let n_targets = parts[0].targets();
    for p in parts {
        if p.targets() != n_targets {
            return Err(
                "gram: parts have different target counts. Pass Gram parts with matching targets."
                    .into(),
            );
        }
        if p.within.is_some() {
            return Err(
                "gram: cannot shard-merge a within-pooled Gram. Pass unpooled Gram parts.".into(),
            );
        }
    }
    let get_c =
        |p: &GramArrays<'_>, i: usize, j: usize| -> f64 { p.comoments.get(p.k, cols[i], cols[j]) };
    let mut w_exp = Expansion::new();
    for p in parts {
        if p.weight_sum > 0.0 {
            w_exp.add(p.weight_sum);
        }
    }
    let total_w = w_exp.value();
    let mut means = vec![0.0; k];
    let mut means_lo = vec![0.0; k];
    let mut comoments = vec![0.0; k * k];
    if total_w > 0.0 {
        let mut buf = Vec::with_capacity(parts.len());
        for i in 0..k {
            buf.clear();
            for p in parts {
                buf.push((p.weight_sum.max(0.0), p.means[cols[i]], 0.0));
            }
            let (_, m_hi, m_lo) = exact_weighted_mean(&buf);
            means[i] = m_hi;
            means_lo[i] = m_lo;
        }
        let devs: Vec<Vec<(f64, f64)>> = parts
            .iter()
            .map(|p| {
                (0..k)
                    .map(|i| diff_pair(p.means[cols[i]], 0.0, means[i], means_lo[i]))
                    .collect()
            })
            .collect();
        for i in 0..k {
            for j in 0..=i {
                let cij = exact_comoment_pairs(
                    total_w,
                    parts.iter().enumerate().map(|(pi, p)| {
                        (
                            p.weight_sum.max(0.0),
                            get_c(p, i, j),
                            devs[pi][i],
                            devs[pi][j],
                        )
                    }),
                );
                comoments[i * k + j] = cij;
                comoments[j * k + i] = cij;
            }
        }
    }

    let mut target_weights = vec![0.0; n_targets];
    let mut target_means = vec![0.0; n_targets];
    let mut target_vars = vec![0.0; n_targets];
    let mut target_n_kish = vec![f64::NAN; n_targets];
    let mut means_by_target = vec![0.0; n_targets * k];
    let mut cross_centred = vec![0.0; n_targets * k];
    let mut cross_moments = vec![0.0; n_targets * k];

    for t in 0..n_targets {
        let mut y_buf = Vec::with_capacity(parts.len());
        let mut q_exp = Expansion::new();
        let mut q_valid = true;
        for p in parts {
            let wt = p.target_weights[t].max(0.0);
            let yt = match icept {
                Some(ic) => p.cross_moments[t * p.k + ic],
                None => p.target_means[t],
            };
            y_buf.push((wt, yt, 0.0));
            if wt > 0.0 {
                let nk = p.target_n_kish[t];
                if nk > 0.0 && nk.is_finite() {
                    q_exp.add((wt * wt) / nk);
                } else {
                    q_valid = false;
                }
            }
        }
        let (tw, y_hi, y_lo) = exact_weighted_mean(&y_buf);
        target_weights[t] = tw;
        target_means[t] = y_hi;
        if tw > 0.0 {
            if q_valid {
                let q = q_exp.value();
                if q > 0.0 {
                    target_n_kish[t] = (tw * tw) / q;
                }
            }
            target_vars[t] = exact_comoment_pairs(
                tw,
                parts.iter().enumerate().map(|(pi, p)| {
                    let dy = diff_pair(y_buf[pi].1, 0.0, y_hi, y_lo);
                    (p.target_weights[t].max(0.0), p.target_vars[t], dy, dy)
                }),
            );
            let mut m_buf = Vec::with_capacity(parts.len());
            for (i, &ci) in cols.iter().enumerate() {
                m_buf.clear();
                for p in parts {
                    m_buf.push((
                        p.target_weights[t].max(0.0),
                        p.means_by_target[t * p.k + ci],
                        0.0,
                    ));
                }
                let (_, mi_hi, mi_lo) = exact_weighted_mean(&m_buf);
                means_by_target[t * k + i] = mi_hi;
                let cc = exact_comoment_pairs(
                    tw,
                    parts.iter().enumerate().map(|(pi, p)| {
                        let dm = diff_pair(m_buf[pi].1, 0.0, mi_hi, mi_lo);
                        let dy = diff_pair(y_buf[pi].1, 0.0, y_hi, y_lo);
                        (
                            p.target_weights[t].max(0.0),
                            p.cross_centred[t * p.k + ci],
                            dm,
                            dy,
                        )
                    }),
                );
                cross_centred[t * k + i] = cc;
                let mut raw_exp = Expansion::new();
                for p in parts {
                    let wt = p.target_weights[t].max(0.0);
                    if wt > 0.0 {
                        exp_add_prod(&mut raw_exp, wt, p.cross_moments[t * p.k + ci]);
                    }
                }
                cross_moments[t * k + i] = div_pair_f64(exp_pair(&raw_exp), tw).0;
            }
        }
    }

    Ok(OwnedGram {
        k,
        weight_sum: total_w,
        means,
        comoments,
        cross_moments,
        means_by_target,
        cross_centred,
        target_weights,
        target_means,
        target_vars,
        target_n_kish,
        within: None,
    })
}

/// Merge [`Acc`] accumulators across undecayed shards (shared by `EwRidge` and `Lasso`).
#[allow(clippy::needless_range_loop)]
fn merge_accs(
    shards: &[&Acc],
    n_targets: usize,
    k: usize,
    gaps: TargetGaps,
    block_rows: usize,
) -> Result<Acc, String> {
    let mut out = Acc::new(n_targets, k, block_rows, false);

    // Total all-row weight, count, and feature means.
    let mut w_exp = Expansion::new();
    let mut n_total: u64 = 0;
    for &s in shards {
        w_exp.add(s.cross.w);
        n_total = n_total.saturating_add(s.cross.n);
    }
    let total_w = w_exp.value();
    out.cross.w = total_w;
    out.cross.n = n_total;

    let mut buf = Vec::with_capacity(shards.len());
    for i in 0..k {
        buf.clear();
        for &s in shards {
            buf.push((s.cross.w, s.cross.m[i], s.cross.m_lo[i]));
        }
        let (_, m_hi, m_lo) = exact_weighted_mean(&buf);
        out.cross.m[i] = m_hi;
        out.cross.m_lo[i] = m_lo;
    }

    // Per-target weights, means, cross-moments, and target moments.
    let mut tm_mean = vec![0.0; n_targets];
    let mut tm_mean_lo = vec![0.0; n_targets];
    let mut tm_var = vec![0.0; n_targets];
    let mut tm_q = vec![0.0; n_targets];

    for t in 0..n_targets {
        let mut nj: u64 = 0;
        let mut y_buf = Vec::with_capacity(shards.len());
        let mut q_exp = Expansion::new();
        for &s in shards {
            nj = nj.saturating_add(s.cross.nj[t]);
            y_buf.push((s.wj[t], s.cross.my[t], s.cross.my_lo[t]));
            q_exp.add(s.tm.q_value(t));
        }
        let (wj, y_hi, y_lo) = exact_weighted_mean(&y_buf);
        out.wj[t] = wj;
        out.cross.nj[t] = nj;
        out.cross.my[t] = y_hi;
        out.cross.my_lo[t] = y_lo;
        tm_mean[t] = y_hi;
        tm_mean_lo[t] = y_lo;
        tm_q[t] = q_exp.value();
        tm_var[t] = exact_comoment_pairs(
            wj,
            shards.iter().map(|&s| {
                let dy = diff_pair(s.tm.means()[t], s.tm.means_lo()[t], y_hi, y_lo);
                (s.wj[t], s.tm.vars()[t], dy, dy)
            }),
        );
        for i in 0..k {
            buf.clear();
            for &s in shards {
                buf.push((s.wj[t], s.cross.mj[t][i], s.cross.mj_lo[t][i]));
            }
            let (_, mj_hi, mj_lo) = exact_weighted_mean(&buf);
            out.cross.mj[t][i] = mj_hi;
            out.cross.mj_lo[t][i] = mj_lo;
            out.cross.c[t][i] = exact_comoment_pairs(
                wj,
                shards.iter().map(|&s| {
                    let dm = diff_pair(s.cross.mj[t][i], s.cross.mj_lo[t][i], mj_hi, mj_lo);
                    let dy = diff_pair(s.cross.my[t], s.cross.my_lo[t], y_hi, y_lo);
                    (s.wj[t], s.cross.c[t][i], dm, dy)
                }),
            );
        }
    }

    // Reconstruct TargetMoments via named msgpack round-trip without editing `ewcov.rs`.
    #[derive(serde::Serialize)]
    struct TmWire<'a> {
        mean: &'a [f64],
        var: &'a [f64],
        q: &'a [f64],
        mean_lo: &'a [f64],
    }
    out.tm = serde_val::convert(&TmWire {
        mean: &tm_mean,
        var: &tm_var,
        q: &tm_q,
        mean_lo: &tm_mean_lo,
    })
    .map_err(|e| {
        format!(
            "target_moments: could not assemble merged moments ({e}). Check that the shards are \
             intact."
        )
    })?;

    // Merge Grams (one shared Gram under Pairwise, or one per target under OwnRows,
    // coalescing identical merged Grams).
    match gaps {
        TargetGaps::Pairwise => {
            let covs: Vec<&EwCov> = shards.iter().map(|s| &s.grams.grams[0]).collect();
            let merged = merge_ewcovs(&covs)?;
            out.grams = Grams::new(n_targets, k, block_rows, false);
            out.grams.grams[0] = merged;
        }
        TargetGaps::OwnRows => {
            let mut merged_grams: Vec<EwCov> = Vec::with_capacity(n_targets);
            let mut of = vec![0usize; n_targets];
            for t in 0..n_targets {
                let covs: Vec<&EwCov> = shards
                    .iter()
                    .map(|s| &s.grams.grams[s.grams.of[t]])
                    .collect();
                let g = merge_ewcovs(&covs)?;
                if let Some(pos) = merged_grams.iter().position(|existing| existing == &g) {
                    of[t] = pos;
                } else {
                    of[t] = merged_grams.len();
                    merged_grams.push(g);
                }
            }
            out.grams = Grams::new(n_targets, k, block_rows, false);
            out.grams.grams = merged_grams;
            out.grams.of = of;
        }
    }
    Ok(out)
}

/// Merge undecayed, unwindowed [`EwRidge`] shards using exact [`Expansion`]
/// accumulation and re-solve all grid slots from the merged Grams.
pub fn merge_ewridges(shards: &[&EwRidge]) -> Result<EwRidge, String> {
    let Some((&first, rest)) = shards.split_first() else {
        return Err(
            "ewridge: cannot merge an empty slice of shards. Pass at least one shard.".into(),
        );
    };
    for &s in rest {
        if s.cfg() != first.cfg() {
            return Err(
                "ewridge: shards have different settings. Pass shards built with matching \
                 settings."
                    .into(),
            );
        }
    }
    let acc_cows: Vec<_> = shards
        .iter()
        .map(|s| s.merge_acc())
        .collect::<Result<_, _>>()?;
    let acc_refs: Vec<&Acc> = acc_cows.iter().map(|c| c.as_ref()).collect();
    let cfg = first.cfg();
    let merged_acc = merge_accs(
        &acc_refs,
        cfg.n_targets,
        cfg.k_total(),
        cfg.target_gaps,
        cfg.gram_block_rows,
    )?;
    // The residual variance: each shard's prequential squared residuals'
    // weighted mean, pooled by its weight -- the variance of the residuals
    // the shards predicted, as one model over their rows would have read
    // them had each row been predicted by its own shard's fit.
    let mut wsig = Vec::with_capacity(cfg.n_targets);
    let mut sig2 = Vec::with_capacity(cfg.n_targets);
    for t in 0..cfg.n_targets {
        let parts: Vec<(f64, f64, f64)> = shards
            .iter()
            .map(|s| {
                let (w, v) = s.residual_moments();
                (w[t], v[t], 0.0)
            })
            .collect();
        let (w, v, _) = exact_weighted_mean(&parts);
        wsig.push(w);
        sig2.push(v);
    }
    let mut out = EwRidge::from_merged_acc(first, merged_acc);
    out.set_residual_moments(wsig, sig2);
    Ok(out)
}

/// Merge undecayed, unwindowed [`Lasso`] shards using exact [`Expansion`]
/// accumulation and re-solve the penalty path from the merged Grams.
pub fn merge_lassos(shards: &[&Lasso]) -> Result<Lasso, String> {
    let Some((&first, rest)) = shards.split_first() else {
        return Err(
            "lasso: cannot merge an empty slice of shards. Pass at least one shard.".into(),
        );
    };
    for &s in rest {
        if s.cfg() != first.cfg() {
            return Err(
                "lasso: shards have different settings. Pass shards built with matching settings."
                    .into(),
            );
        }
    }
    let acc_cows: Vec<_> = shards
        .iter()
        .map(|s| s.merge_acc())
        .collect::<Result<_, _>>()?;
    let acc_refs: Vec<&Acc> = acc_cows.iter().map(|c| c.as_ref()).collect();
    let cfg = first.cfg();
    let merged_acc = merge_accs(&acc_refs, cfg.n_targets, cfg.k_total(), cfg.target_gaps, 0)?;
    Ok(Lasso::from_merged_acc(first, merged_acc))
}

/// Merge undecayed [`Rls`] shards through information form (`A = R^T R`,
/// `b = R^T u`), subtracting each shard's prior once and adding the prior back
/// once before re-factoring via Cholesky. Bit-identical under any permutation
/// of `shards`.
pub fn merge_rls(shards: &[&Rls]) -> Result<Rls, String> {
    let Some((&first, rest)) = shards.split_first() else {
        return Err("rls: cannot merge an empty slice of shards. Pass at least one shard.".into());
    };
    for &s in rest {
        if s.cfg() != first.cfg() {
            return Err(
                "rls: shards have different settings. Pass shards built with matching settings."
                    .into(),
            );
        }
    }
    let infos: Vec<_> = shards
        .iter()
        .map(|s| s.merge_info())
        .collect::<Result<_, _>>()?;
    let cfg = first.cfg();
    let k = cfg.k_total();
    let m = cfg.n_targets;
    let delta = cfg.delta;

    let mut w_exp = Expansion::new();
    let mut s2_exp = Expansion::new();
    let mut wt_exps: Vec<Expansion> = (0..m).map(|_| Expansion::new()).collect();
    let mut any_seen = false;
    for &(_, _, w, wt, s2, seen) in &infos {
        w_exp.add(w);
        s2_exp.add(s2);
        any_seen |= seen;
        for t in 0..m {
            wt_exps[t].add(wt[t]);
        }
    }

    // Reconstruct exact data information matrix `A_data = sum_s (R_s^T R_s - delta I)`
    // and `b_data_t = sum_s (R_s^T u_{s,t} - delta prior_t)`, then add prior once.
    let base = |i: usize| i * (2 * k - i - 1) / 2;
    let mut a_full = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut acc = Expansion::new();
            for &(r, _, _, _, _, _) in &infos {
                // (R^T R)_{i, j} = sum_{p <= min(i, j)} R_{p, i} * R_{p, j}
                for p in 0..=j {
                    let r_pi = r[base(p) + i];
                    let r_pj = r[base(p) + j];
                    exp_add_prod(&mut acc, r_pi, r_pj);
                }
                if i == j {
                    acc.add(-delta);
                }
            }
            if i == j {
                acc.add(delta);
            }
            let v = acc.value();
            a_full[i * k + j] = v;
            a_full[j * k + i] = v;
        }
    }

    // Factor `A = L L^T` so `R = L^T` is upper triangular (`R^T R = A`).
    let mut l_mat = a_full.clone();
    if !cholesky_lower_in_place(&mut l_mat, k) {
        return Err(
            "rls: merged information matrix is not positive definite after Cholesky \
             factorization. Raise delta or check for corrupted shard states."
                .into(),
        );
    }
    let mut r_packed = vec![0.0; k * (k + 1) / 2];
    for i in 0..k {
        for j in i..k {
            r_packed[base(i) + j] = l_mat[j * k + i];
        }
    }

    // Solve `R^T u_t = b_t` (i.e. `L u_t = b_t`, forward substitution).
    let mut u_merged = vec![vec![0.0; k]; m];
    for t in 0..m {
        let prior_t = cfg.coef_prior.as_ref().map(|p| p[t].as_slice());
        let mut b = vec![0.0; k];
        for i in 0..k {
            let mut acc = Expansion::new();
            for &(r, u, _, _, _, _) in &infos {
                for p in 0..=i {
                    exp_add_prod(&mut acc, r[base(p) + i], u[t][p]);
                }
                if let Some(pr) = prior_t {
                    exp_add_prod(&mut acc, -delta, pr[i]);
                }
            }
            if let Some(pr) = prior_t {
                exp_add_prod(&mut acc, delta, pr[i]);
            }
            b[i] = acc.value();
        }
        let ut = &mut u_merged[t];
        for i in 0..k {
            let mut sum = b[i];
            for j in 0..i {
                sum -= l_mat[i * k + j] * ut[j];
            }
            let diag = l_mat[i * k + i];
            ut[i] = if diag > 0.0 { sum / diag } else { 0.0 };
        }
    }

    let w_target: Vec<f64> = wt_exps.iter().map(Expansion::value).collect();
    Ok(Rls::from_merged_info(
        first,
        r_packed,
        u_merged,
        w_exp.value(),
        w_target,
        s2_exp.value(),
        any_seen,
    ))
}

/// Merge undecayed, unwindowed [`EwClass`] shards using exact [`Expansion`]
/// accumulation across each class's Gaussian moments. Bit-identical under any
/// permutation of `shards`.
pub fn merge_ewclasses(shards: &[&EwClass]) -> Result<EwClass, String> {
    let Some((&first, rest)) = shards.split_first() else {
        return Err(
            "ew_class: cannot merge an empty slice of shards. Pass at least one shard.".into(),
        );
    };
    first.check_mergeable()?;
    for &s in rest {
        s.check_mergeable()?;
        if s.cfg() != first.cfg() || s.opts() != first.opts() {
            return Err(
                "ew_class: shards have different settings. Pass shards built with matching \
                 settings."
                    .into(),
            );
        }
    }
    let mut w_exp = Expansion::new();
    for &s in shards {
        w_exp.add(s.n_eff());
    }
    let n_classes = first.cfg().n_classes;
    let is_diag = first.class_diag(0).is_some();
    if is_diag {
        let mut diags = Vec::with_capacity(n_classes);
        for c in 0..n_classes {
            let cs: Vec<&EwCovDiag> = shards.iter().map(|s| s.class_diag(c).unwrap()).collect();
            diags.push(merge_ewcov_diags(&cs)?);
        }
        Ok(EwClass::from_merged(
            first,
            Vec::new(),
            diags,
            w_exp.value(),
        ))
    } else {
        let mut covs = Vec::with_capacity(n_classes);
        for c in 0..n_classes {
            let cs: Vec<&EwCov> = shards.iter().map(|s| s.class_cov(c).unwrap()).collect();
            covs.push(merge_ewcovs(&cs)?);
        }
        Ok(EwClass::from_merged(first, covs, Vec::new(), w_exp.value()))
    }
}

/// Merge undecayed, unwindowed [`DdSketch`] stores with exact [`Expansion`]
/// bucket addition and collapse-floor propagation. Bit-identical under any
/// permutation of `shards`.
pub fn merge_ddsketches(
    map: &Mapping,
    shards: &[&DdSketch],
    max_buckets: Option<usize>,
) -> Result<DdSketch, String> {
    if shards.is_empty() {
        return Err(
            "ddsketch: cannot merge an empty slice of sketches. Pass at least one sketch.".into(),
        );
    }
    let merge_store =
        |pick: fn(&DdSketch) -> &crate::ddsketch::Store| -> (Vec<i32>, Vec<f64>, Option<i32>) {
            let mut floor: Option<i32> = None;
            for &s in shards {
                if let Some(f) = pick(s).floor() {
                    floor = Some(match floor {
                        None => f,
                        Some(cur) => cur.max(f),
                    });
                }
            }
            let mut buckets: BTreeMap<i32, Expansion> = BTreeMap::new();
            for &s in shards {
                for (k, w) in pick(s).buckets() {
                    if w > 0.0 {
                        let key = match floor {
                            Some(f) if k < f => f,
                            _ => k,
                        };
                        buckets.entry(key).or_default().add(w);
                    }
                }
            }
            let mut keys = Vec::with_capacity(buckets.len());
            let mut ws = Vec::with_capacity(buckets.len());
            for (k, exp) in buckets {
                let w = exp.value();
                if w > 0.0 {
                    keys.push(k);
                    ws.push(w);
                }
            }
            (keys, ws, floor)
        };
    let (pos_k, pos_w, pos_f) = merge_store(DdSketch::positive);
    let (neg_k, neg_w, neg_f) = merge_store(DdSketch::negative);
    let mut zero_exp = Expansion::new();
    for &s in shards {
        zero_exp.add(s.zero_weight());
    }
    let mut out = DdSketch::from_merged_parts(
        map,
        pos_k,
        pos_w,
        pos_f,
        neg_k,
        neg_w,
        neg_f,
        zero_exp.value(),
    );
    if let Some(limit) = max_buckets {
        while out.buckets_len() > limit {
            if !out.collapse_once() {
                break;
            }
        }
    }
    Ok(out)
}

/// Merge undecayed, unwindowed [`DdSketchModel`] shards using exact
/// [`Expansion`] bucket addition, enforcing `max_state_bytes`. Bit-identical
/// under any permutation of `shards`.
pub fn merge_ddsketch_models(shards: &[&DdSketchModel]) -> Result<DdSketchModel, String> {
    let Some((&first, rest)) = shards.split_first() else {
        return Err(
            "ddsketch: cannot merge an empty slice of shards. Pass at least one shard.".into(),
        );
    };
    for &s in rest {
        if s.cfg() != first.cfg() {
            return Err(
                "ddsketch: shards have different settings. Pass shards built with matching \
                 settings."
                    .into(),
            );
        }
    }
    let parts: Vec<_> = shards
        .iter()
        .map(|s| s.merge_parts())
        .collect::<Result<_, _>>()?;
    let m = first.cfg().n_targets;
    let map = first.mapping();
    let mut w_exp = Expansion::new();
    let mut tw = vec![0.0; m];
    let mut tw2 = vec![0.0; m];
    let mut sketches = Vec::with_capacity(m);
    for &(_, w, _, _) in &parts {
        w_exp.add(w);
    }
    for t in 0..m {
        let mut tw_exp = Expansion::new();
        let mut tw2_exp = Expansion::new();
        let mut ss = Vec::with_capacity(parts.len());
        for &(sk, _, w_t, w2_t) in &parts {
            tw_exp.add(w_t[t]);
            tw2_exp.add(w2_t[t]);
            ss.push(&sk[t]);
        }
        tw[t] = tw_exp.value();
        tw2[t] = tw2_exp.value();
        sketches.push(merge_ddsketches(map, &ss, None)?);
    }
    DdSketchModel::from_merged(first, sketches, w_exp.value(), tw, tw2)
}

/// Merge undecayed, unwindowed, unlagged [`Marginal`] shards (including
/// matching fixed-edge mean-stat bins). Bit-identical under any permutation of
/// `shards`.
pub fn merge_marginals(shards: &[&Marginal]) -> Result<Marginal, String> {
    let Some((&first, rest)) = shards.split_first() else {
        return Err(
            "marginal: cannot merge an empty slice of shards. Pass at least one shard.".into(),
        );
    };
    for &s in rest {
        if s.cfg() != first.cfg() {
            return Err(
                "marginal: shards have different settings. Pass shards built with matching \
                 settings."
                    .into(),
            );
        }
    }
    let parts: Vec<_> = shards
        .iter()
        .map(|s| s.merge_parts())
        .collect::<Result<_, _>>()?;
    let cfg = first.cfg();
    let m = cfg.n_targets;
    let p = cfg.n_features;
    let n_feat_slots = parts[0].6.len();

    let mut w_exp = Expansion::new();
    for part in &parts {
        w_exp.add(part.0);
    }

    let mut wt = vec![0.0; m];
    let mut qt = vec![0.0; m];
    let mut my = vec![0.0; m];
    let mut my_lo = vec![0.0; m];
    let mut syy = vec![0.0; m];
    let mut rows_t = vec![0u64; m];
    let mut buf = Vec::with_capacity(parts.len());

    for t in 0..m {
        buf.clear();
        let mut q_exp = Expansion::new();
        for part in &parts {
            buf.push((part.1[t], part.3[t], part.4[t]));
            q_exp.add(part.2[t]);
            rows_t[t] = rows_t[t].saturating_add(part.10[t]);
        }
        let (w, y_hi, y_lo) = exact_weighted_mean(&buf);
        wt[t] = w;
        qt[t] = q_exp.value();
        my[t] = y_hi;
        my_lo[t] = y_lo;
        syy[t] = exact_comoment_pairs(
            w,
            parts.iter().map(|part| {
                let dy = diff_pair(part.3[t], part.4[t], y_hi, y_lo);
                (part.1[t], part.5[t], dy, dy)
            }),
        );
    }

    let shared_features = n_feat_slots == p && m > 1;
    let mut mx = vec![0.0; n_feat_slots];
    let mut mx_lo = vec![0.0; n_feat_slots];
    let mut sxx = vec![0.0; n_feat_slots];
    let mut sxy = vec![0.0; m * p];

    if shared_features {
        for j in 0..p {
            buf.clear();
            for part in &parts {
                buf.push((part.0, part.6[j], part.7[j]));
            }
            let (w, x_hi, x_lo) = exact_weighted_mean(&buf);
            mx[j] = x_hi;
            mx_lo[j] = x_lo;
            sxx[j] = exact_comoment_pairs(
                w,
                parts.iter().map(|part| {
                    let dx = diff_pair(part.6[j], part.7[j], x_hi, x_lo);
                    (part.0, part.8[j], dx, dx)
                }),
            );
        }
        for t in 0..m {
            for j in 0..p {
                let idx = t * p + j;
                sxy[idx] = exact_comoment_pairs(
                    wt[t],
                    parts.iter().map(|part| {
                        let dx = diff_pair(part.6[j], part.7[j], mx[j], mx_lo[j]);
                        let dy = diff_pair(part.3[t], part.4[t], my[t], my_lo[t]);
                        (part.1[t], part.9[idx], dx, dy)
                    }),
                );
            }
        }
    } else {
        for t in 0..m {
            for j in 0..p {
                let idx = t * p + j;
                buf.clear();
                for part in &parts {
                    buf.push((part.1[t], part.6[idx], part.7[idx]));
                }
                let (w, x_hi, x_lo) = exact_weighted_mean(&buf);
                mx[idx] = x_hi;
                mx_lo[idx] = x_lo;
                sxx[idx] = exact_comoment_pairs(
                    w,
                    parts.iter().map(|part| {
                        let dx = diff_pair(part.6[idx], part.7[idx], x_hi, x_lo);
                        (part.1[t], part.8[idx], dx, dx)
                    }),
                );
                sxy[idx] = exact_comoment_pairs(
                    w,
                    parts.iter().map(|part| {
                        let dx = diff_pair(part.6[idx], part.7[idx], x_hi, x_lo);
                        let dy = diff_pair(part.3[t], part.4[t], my[t], my_lo[t]);
                        (part.1[t], part.9[idx], dx, dy)
                    }),
                );
            }
        }
    }

    let hist = if let Some(first_h) = parts[0].11 {
        let (first_edges, first_w, _, _, _, _) = first_h.merge_parts()?;
        let n_cells = first_w.len();
        let mut h_parts = Vec::with_capacity(parts.len());
        for part in &parts {
            let h = part.11.ok_or_else(|| {
                "marginal: shards do not all have bin histograms. Pass shards built with matching \
                 bin settings."
                    .to_string()
            })?;
            let hp = h.merge_parts()?;
            if hp.0 != first_edges {
                return Err(
                    "marginal: cannot shard-merge histograms with different bin edges. Give fixed \
                     bin_edges."
                        .into(),
                );
            }
            h_parts.push(hp);
        }
        let mut mw = vec![0.0; n_cells];
        let mut mmean = vec![0.0; n_cells];
        let mut mmean_lo = vec![0.0; n_cells];
        let mut mm2 = vec![0.0; n_cells];
        for c in 0..n_cells {
            buf.clear();
            for hp in &h_parts {
                buf.push((hp.1[c], hp.2[c], hp.3[c]));
            }
            let (w, m_hi, m_lo) = exact_weighted_mean(&buf);
            mw[c] = w;
            mmean[c] = m_hi;
            mmean_lo[c] = m_lo;
            if w > 0.0 {
                let mut acc = Expansion::new();
                for hp in &h_parts {
                    let wc = hp.1[c];
                    if wc > 0.0 {
                        acc.add(hp.4[c]);
                        let dm = diff_pair(hp.2[c], hp.3[c], m_hi, m_lo);
                        let mut sq = Expansion::new();
                        exp_add_pair_prod(&mut sq, dm, dm);
                        for &part in sq.parts() {
                            exp_add_prod(&mut acc, wc, part);
                        }
                    }
                }
                mm2[c] = acc.value();
            }
        }
        Some(MarginalBins::from_merged(first_h, mw, mmean, mmean_lo, mm2))
    } else {
        None
    };

    Ok(Marginal::from_merged(
        first,
        w_exp.value(),
        wt,
        qt,
        my,
        my_lo,
        syy,
        mx,
        mx_lo,
        sxx,
        sxy,
        rows_t,
        hist,
    ))
}

/// Permutation-invariant multi-shard Pébay merge for [`Audit`] `Moments`:
/// bit-identical in any shard order, and close to exact, not exact. The
/// grand mean is exact ([`exact_weighted_mean`]) and every term is summed
/// exactly, but each shard's terms are formed in doubles first: its moments
/// rescaled to the common scale (`k`, `k²`, `k³`, `k⁴`), its deviation `d`
/// from the grand mean rounded to one double, and `d²`, `d³`, `d⁴` and the
/// cross terms `3d·M2`, `4d·M3`, `6d²·M2` each rounded once. The merged `M2`,
/// `M3` and `M4` are therefore within a few rounding errors of each term,
/// which a cancellation between shards' terms (an `M3` near 0) can make
/// large against the result itself.
pub(crate) fn merge_audit_moments(shards: &[&Moments]) -> Moments {
    let mut n_total: u64 = 0;
    let mut to_scale = 1.0f64;
    for &s in shards {
        if s.n > 0 {
            n_total = n_total.saturating_add(s.n);
            to_scale = to_scale.max(s.scale);
        }
    }
    if n_total == 0 {
        return Moments::default();
    }
    let mut scaled: Vec<(f64, f64, f64, f64, f64, f64)> = Vec::with_capacity(shards.len());
    let mut mean_in = Vec::with_capacity(shards.len());
    for &s in shards {
        if s.n > 0 {
            let k = s.scale / to_scale;
            let k2 = k * k;
            let k3 = k2 * k;
            let k4 = k2 * k2;
            let nf = s.n as f64;
            let m = s.mean * k;
            let m_lo = s.mean_lo * k;
            scaled.push((nf, m, m_lo, s.m2 * k2, s.m3 * k3, s.m4 * k4));
            mean_in.push((nf, m, m_lo));
        }
    }
    let (_, gm_hi, gm_lo) = exact_weighted_mean(&mean_in);
    let mut e2 = Expansion::new();
    let mut e3 = Expansion::new();
    let mut e4 = Expansion::new();
    for &(nf, m, m_lo, m2, m3, m4) in &scaled {
        let (d, d_lo) = diff_pair(m, m_lo, gm_hi, gm_lo);
        let d_val = d + d_lo;
        let d2 = d_val * d_val;
        let d3 = d2 * d_val;
        let d4 = d2 * d2;
        e2.add(m2);
        exp_add_prod(&mut e2, nf, d2);
        e3.add(m3);
        exp_add_prod(&mut e3, 3.0 * d_val, m2);
        exp_add_prod(&mut e3, nf, d3);
        e4.add(m4);
        exp_add_prod(&mut e4, 4.0 * d_val, m3);
        exp_add_prod(&mut e4, 6.0 * d2, m2);
        exp_add_prod(&mut e4, nf, d4);
    }
    Moments {
        n: n_total,
        mean: gm_hi,
        mean_lo: gm_lo,
        m2: e2.value(),
        m3: e3.value(),
        m4: e4.value(),
        scale: to_scale,
    }
}

/// Exact permutation-invariant multi-shard Chan merge for [`Audit`] `CoMoments`.
pub(crate) fn merge_audit_comoments(shards: &[&CoMoments]) -> CoMoments {
    let mut n_total: u64 = 0;
    let mut ma_in = Vec::with_capacity(shards.len());
    let mut mb_in = Vec::with_capacity(shards.len());
    for &s in shards {
        if s.n > 0 {
            n_total = n_total.saturating_add(s.n);
            let nf = s.n as f64;
            ma_in.push((nf, s.ma, s.ma_lo));
            mb_in.push((nf, s.mb, s.mb_lo));
        }
    }
    if n_total == 0 {
        return CoMoments::default();
    }
    let (_, ga_hi, ga_lo) = exact_weighted_mean(&ma_in);
    let (_, gb_hi, gb_lo) = exact_weighted_mean(&mb_in);
    let mut eaa = Expansion::new();
    let mut ebb = Expansion::new();
    let mut eab = Expansion::new();
    for &s in shards {
        if s.n > 0 {
            let nf = s.n as f64;
            let da = diff_pair(s.ma, s.ma_lo, ga_hi, ga_lo);
            let db = diff_pair(s.mb, s.mb_lo, gb_hi, gb_lo);
            eaa.add(s.saa);
            ebb.add(s.sbb);
            eab.add(s.sab);
            let mut paa = Expansion::new();
            exp_add_pair_prod(&mut paa, da, da);
            for &part in paa.parts() {
                exp_add_prod(&mut eaa, nf, part);
            }
            let mut pbb = Expansion::new();
            exp_add_pair_prod(&mut pbb, db, db);
            for &part in pbb.parts() {
                exp_add_prod(&mut ebb, nf, part);
            }
            let mut pab = Expansion::new();
            exp_add_pair_prod(&mut pab, da, db);
            for &part in pab.parts() {
                exp_add_prod(&mut eab, nf, part);
            }
        }
    }
    CoMoments {
        n: n_total,
        ma: ga_hi,
        ma_lo: ga_lo,
        mb: gb_hi,
        mb_lo: gb_lo,
        saa: eaa.value(),
        sbb: ebb.value(),
        sab: eab.value(),
    }
}

/// Merge unordered, unwindowed, clockless [`Audit`] shards with permutation
/// bit-identity over counts, exact Pébay moments, pair co-moments, Misra-Gries
/// summaries, t-digests, and plain HLL++ registers.
pub fn merge_audits(shards: &[&Audit]) -> Result<Audit, String> {
    Audit::merge_many_exact(shards)
}

/// Merge undecayed, non-HAC [`Calibration`] shards using exact [`Expansion`]
/// accumulation. Bit-identical under any permutation of `shards`.
pub fn merge_calibrations(shards: &[&Calibration]) -> Result<Calibration, String> {
    if shards.is_empty() {
        return Err(
            "calibration: cannot merge an empty slice of shards. Pass at least one shard.".into(),
        );
    }
    let joints: Vec<&EwCov> = shards
        .iter()
        .map(|c| c.joint_if_mergeable())
        .collect::<Result<_, _>>()?;
    let merged = merge_ewcovs(&joints)?;
    Ok(Calibration::from_merged_joint(merged))
}

/// Merge undecayed, unwindowed [`Isotonic`] shards by exact `(W, S)` key
/// addition via [`Expansion`] followed by one exact PAV pass, enforcing
/// `max_state_bytes`. Bit-identical under any permutation of `shards`.
pub fn merge_isotonic(shards: &[&Isotonic]) -> Result<Isotonic, String> {
    let Some((&first, rest)) = shards.split_first() else {
        return Err(
            "isotonic: cannot merge an empty slice of shards. Pass at least one shard.".into(),
        );
    };
    for &s in rest {
        if s.cfg() != first.cfg() {
            return Err(
                "isotonic: shards have different settings. Pass shards built with matching \
                 settings."
                    .into(),
            );
        }
    }
    let parts: Vec<_> = shards
        .iter()
        .map(|s| s.merge_parts())
        .collect::<Result<_, _>>()?;
    let m = first.cfg().n_targets;
    let mut w_exp = Expansion::new();
    for (w, _) in &parts {
        w_exp.add(*w);
    }

    let mut targets_out = Vec::with_capacity(m);
    for t in 0..m {
        let mut tw_exp = Expansion::new();
        // Key by ordered IEEE-754 float bits (using `OrdF64` wrapper via BTreeMap).
        #[derive(Clone, Copy)]
        struct OrdF64(f64);
        impl PartialEq for OrdF64 {
            fn eq(&self, other: &Self) -> bool {
                self.0.total_cmp(&other.0) == std::cmp::Ordering::Equal
            }
        }
        impl Eq for OrdF64 {}
        impl Ord for OrdF64 {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                self.0.total_cmp(&other.0)
            }
        }
        impl PartialOrd for OrdF64 {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        let mut map: BTreeMap<OrdF64, (Expansion, Expansion)> = BTreeMap::new();
        for (_, ts) in &parts {
            let (xs, ws, vs, wt) = ts[t];
            tw_exp.add(wt);
            for ((&x, &w), &v) in xs.iter().zip(ws).zip(vs) {
                if w > 0.0 {
                    let norm_x = if x == 0.0 { 0.0 } else { x };
                    let entry = map.entry(OrdF64(norm_x)).or_default();
                    entry.0.add(w);
                    entry.1.add(v);
                }
            }
        }
        let mut xs = Vec::with_capacity(map.len());
        let mut ws = Vec::with_capacity(map.len());
        let mut vs = Vec::with_capacity(map.len());
        for (OrdF64(x), (we, ve)) in map {
            let w = we.value();
            if w > 0.0 {
                xs.push(x);
                ws.push(w);
                vs.push(ve.value());
            }
        }
        targets_out.push((xs, ws, vs, tw_exp.value()));
    }
    Isotonic::from_merged(first, w_exp.value(), targets_out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AuditCfg, Covariance, DdSketchModelCfg, EwClassCfg, EwRidgeCfg, IsotonicCfg, LassoCfg,
        MarginalCfg, OnlineModel, RlsCfg,
    };

    /// Deterministic SplitMix64 generator for tests.
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        fn f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }
        fn normal_approx(&mut self) -> f64 {
            (self.f64() + self.f64() + self.f64() + self.f64() - 2.0) * 1.732_050_807_568_877_2
        }
        fn shuffle<T>(&mut self, slice: &mut [T]) {
            for i in (1..slice.len()).rev() {
                let j = (self.next_u64() as usize) % (i + 1);
                slice.swap(i, j);
            }
        }
    }

    fn ulp_diff(a: f64, b: f64) -> u64 {
        if a == b {
            return 0;
        }
        let to_ord = |x: f64| -> u64 {
            let bits = x.to_bits();
            if bits >> 63 != 0 {
                !bits
            } else {
                bits ^ (1u64 << 63)
            }
        };
        to_ord(a).abs_diff(to_ord(b))
    }

    #[test]
    fn superacc_matches_expansion_and_is_split_bit_identical_for_1_7_1000_shards() {
        // Verify exact rounding (subnormals, ties-to-even, huge cancellation, signs).
        let edge_cases: &[&[f64]] = &[
            &[1.0, 1e-100, -1.0],
            &[1e100, 1.0, -1e100],
            &[
                f64::MIN_POSITIVE,
                f64::MIN_POSITIVE / 2.0,
                -f64::MIN_POSITIVE,
            ],
            &[1.0, f64::EPSILON / 2.0], // exact tie to even -> 1.0
            &[1.0 + f64::EPSILON, f64::EPSILON / 2.0], // exact tie to even -> 1.0 + 2*eps
            &[1.0, f64::EPSILON / 2.0, f64::MIN_POSITIVE], // past half -> 1.0 + eps
            &[
                -1e30,
                std::f64::consts::PI,
                1e30,
                -std::f64::consts::PI,
                2.5e-20,
            ],
        ];
        for &vals in edge_cases {
            let mut sa = SuperAcc::new();
            let mut ex = Expansion::new();
            for &v in vals {
                sa.add_f64(v);
                ex.add(v);
            }
            assert_eq!(sa.to_f64().to_bits(), ex.value().to_bits(), "vals={vals:?}");
        }

        // Exact split bit-identity across 1, 7, and 1,000 shards on ExactGramAcc.
        let mut rng = Rng(0x5280_1234);
        let k = 6;
        let n = 2_000;
        let rows: Vec<Vec<f64>> = (0..n)
            .map(|_| (0..k).map(|_| rng.normal_approx()).collect())
            .collect();

        let mut one = ExactGramAcc::new(k);
        for r in &rows {
            one.update(r, 1.0);
        }
        let one_cov = one.to_ewcov();

        for &n_shards in &[7usize, 1_000usize] {
            let mut shards: Vec<ExactGramAcc> =
                (0..n_shards).map(|_| ExactGramAcc::new(k)).collect();
            for (idx, r) in rows.iter().enumerate() {
                shards[(idx * 37 + 13) % n_shards].update(r, 1.0);
            }
            let mut refs: Vec<&ExactGramAcc> = shards.iter().collect();
            let merged_fwd = ExactGramAcc::merge_all(&refs).unwrap();
            refs.reverse();
            let merged_rev = ExactGramAcc::merge_all(&refs).unwrap();
            rng.shuffle(&mut refs);
            let merged_shuf = ExactGramAcc::merge_all(&refs).unwrap();

            // Exact bit-for-bit identity: 1 == 7 == 1,000 shards AND every permutation!
            assert_eq!(merged_fwd, one);
            assert_eq!(merged_rev, one);
            assert_eq!(merged_shuf, one);
            assert_eq!(merged_fwd.to_ewcov(), one_cov);
        }
    }

    #[test]
    fn ewcov_and_ewridge_are_permutation_bit_identical_across_7_and_1000_shards() {
        let mut rng = Rng(0x5280_5678);
        let k = 5;
        let n = 2_000;
        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        for _ in 0..n {
            // Mix a large offset (1e8) column to verify zero cancellation.
            let mut row = Vec::with_capacity(k);
            row.push(1e8 + rng.normal_approx());
            for _ in 1..k {
                row.push(rng.normal_approx());
            }
            let y = 3.0 + 2.0 * (row[0] - 1e8) - 1.5 * row[1]
                + 0.5 * row[2]
                + 0.1 * rng.normal_approx();
            xs.push(row);
            ys.push(y);
        }

        let cfg = EwRidgeCfg {
            n_features: k,
            n_targets: 1,
            fit_intercept: true,
            decay: Decay::Halflife(f64::INFINITY),
            ridge: vec![1e-3],
            feature_sets: Vec::new(),
            standardize: false,
            ridge_scale: false,
            coef_prior: None,
            long_half_life: None,
            session_shrink: None,
            solve_every: 1.0,
            max_rows_between_solves: 1,
            min_weight: 0.0,
            target_gaps: TargetGaps::OwnRows,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            gram_block_rows: 0,
            solve_share: None,
            constraints: None,
            evidence: None,
            constraint: None,
            prior_weight: None,
            prior_include_intercept: true,
        };

        let mut one_cov = EwCov::new(k).without_runs();
        let mut one_ridge = EwRidge::new(cfg.clone()).unwrap();
        for i in 0..n {
            one_cov.update(&xs[i], 1.0, 1.0);
            one_ridge.step(&xs[i], &[Some(ys[i])], 1.0, 1.0);
        }

        for &n_shards in &[7usize, 1_000usize] {
            let mut covs: Vec<EwCov> = (0..n_shards)
                .map(|_| EwCov::new(k).without_runs())
                .collect();
            let mut ridges: Vec<EwRidge> = (0..n_shards)
                .map(|_| EwRidge::new(cfg.clone()).unwrap())
                .collect();
            for i in 0..n {
                let s = (i * 19 + 5) % n_shards;
                covs[s].update(&xs[i], 1.0, 1.0);
                ridges[s].step(&xs[i], &[Some(ys[i])], 1.0, 1.0);
            }

            let mut cov_refs: Vec<&EwCov> = covs.iter().collect();
            let c_fwd = merge_ewcovs(&cov_refs).unwrap();
            cov_refs.reverse();
            let c_rev = merge_ewcovs(&cov_refs).unwrap();
            rng.shuffle(&mut cov_refs);
            let c_shuf = merge_ewcovs(&cov_refs).unwrap();
            assert_eq!(c_fwd, c_rev);
            assert_eq!(c_fwd, c_shuf);
            for i in 0..k {
                let scale = one_cov.mean(i).abs().max(one_cov.cov(i, i).sqrt()).max(1.0);
                let err = (c_fwd.mean(i) - one_cov.mean(i)).abs();
                assert!(
                    err <= 1e-13 * scale,
                    "mean[{i}] diverged: {} vs {} (err={err}, ulp={})",
                    c_fwd.mean(i),
                    one_cov.mean(i),
                    ulp_diff(c_fwd.mean(i), one_cov.mean(i))
                );
                for j in 0..=i {
                    let rel = (c_fwd.cov(i, j) - one_cov.cov(i, j)).abs()
                        / one_cov.cov(i, j).abs().max(1.0);
                    assert!(rel < 1e-12, "cov({i},{j}) rel={rel}");
                }
            }

            let mut r_refs: Vec<&EwRidge> = ridges.iter().collect();
            let r_fwd = merge_ewridges(&r_refs).unwrap();
            r_refs.reverse();
            let r_rev = merge_ewridges(&r_refs).unwrap();
            rng.shuffle(&mut r_refs);
            let r_shuf = merge_ewridges(&r_refs).unwrap();
            assert_eq!(r_fwd.coefficients(), r_rev.coefficients());
            assert_eq!(r_fwd.coefficients(), r_shuf.coefficients());
            let b_one = &one_ridge.coefficients().unwrap()[0];
            let b_m = &r_fwd.coefficients().unwrap()[0];
            for c in 0..b_one.len() {
                let rel = (b_one[c] - b_m[c]).abs() / b_one[c].abs().max(1.0);
                assert!(rel < 1e-11, "ridge coef[{c}] rel={rel}");
            }
        }
    }

    #[test]
    fn rls_lasso_ewclass_ddsketch_marginal_audit_calibration_isotonic_merge_invariantly() {
        let mut rng = Rng(0x5280_9999);
        let k = 3;
        let n = 420;
        let n_shards = 7;

        let rls_cfg = RlsCfg {
            n_features: k,
            n_targets: 1,
            fit_intercept: true,
            decay: Decay::Halflife(f64::INFINITY),
            delta: 0.5,
            min_weight: 0.0,
            coef_prior: None,
            constraints: None,
        };
        let lasso_cfg = LassoCfg {
            n_features: k,
            n_targets: 1,
            fit_intercept: true,
            decay: Decay::Halflife(f64::INFINITY),
            lasso_path: vec![0.2, 0.05, 0.01],
            l1_ratio: 1.0,
            select_half_life: None,
            max_iter: 1000,
            tol: 1e-8,
            solve_every: 1.0,
            max_rows_between_solves: 1,
            min_weight: 0.0,
            target_gaps: TargetGaps::OwnRows,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            solve_share: None,
            positive: false,
            target_min_weight: Vec::new(),
            min_weight_holds_learning: false,
        };
        let class_cfg = EwClassCfg {
            n_features: k,
            n_classes: 3,
            covariance: Covariance::Full,
            decay: Decay::Halflife(f64::INFINITY),
            precision_prior: 1e-2,
            min_weight: 0.0,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            shrinkage: None,
        };
        let dds_cfg = DdSketchModelCfg {
            n_targets: 1,
            relative_accuracy: crate::DDSKETCH_RELATIVE_ACCURACY,
            levels: vec![0.1, 0.9],
            window_rows: None,
            window_clock: None,
            closed: crate::WindowClosed::Right,
            decay: Decay::Halflife(f64::INFINITY),
            max_state_bytes: None,
        };
        let marg_cfg = MarginalCfg {
            n_features: k,
            n_targets: 1,
            decay: Decay::Halflife(f64::INFINITY),
            min_weight: vec![0.0],
            lags: Vec::new(),
            serial_rule: None,
            cross_lags: None,
            bins: Some(Box::new(crate::BinCfg {
                edges: Some(vec![vec![-0.5, 0.5]; k]),
                n_bins: 3,
                rule: crate::BinRule::Fixed,
                warm_rows: 0,
                stat: crate::BinStat::Mean,
                refit_rows: 0,
                mad_anchor: false,
                budget_mib: None,
                warm_clock: None,
                refit_clock: None,
            })),
            feature_moments: crate::FeatureMomentLayout::PerTarget,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
        };
        let audit_cfg = AuditCfg {
            n_columns: k,
            pairs: true,
            distinct_cap: 64,
            has_clock: false,
            gap_cap: None,
            distinct: None,
        };
        let iso_cfg = IsotonicCfg {
            n_targets: 1,
            increasing: true,
            y_min: None,
            y_max: None,
            out_of_bounds: crate::IsotonicOutOfBounds::Clip,
            min_weight: 0.0,
            window_rows: None,
            window_clock: None,
            closed: crate::WindowClosed::Right,
            decay: Decay::Halflife(f64::INFINITY),
            max_state_bytes: None,
        };

        let mut one_rls = Rls::new(rls_cfg.clone()).unwrap();
        let mut one_lasso = Lasso::new(lasso_cfg.clone()).unwrap();
        let mut one_cls = EwClass::new(class_cfg.clone()).unwrap();
        let mut one_dds = DdSketchModel::new(dds_cfg.clone()).unwrap();
        let mut one_marg = Marginal::new(marg_cfg.clone()).unwrap();
        let mut one_aud = Audit::new(audit_cfg.clone()).unwrap();
        let mut one_cal = Calibration::new();
        let mut one_iso = Isotonic::new(iso_cfg.clone()).unwrap();

        let mut s_rls: Vec<_> = (0..n_shards)
            .map(|_| Rls::new(rls_cfg.clone()).unwrap())
            .collect();
        let mut s_lasso: Vec<_> = (0..n_shards)
            .map(|_| Lasso::new(lasso_cfg.clone()).unwrap())
            .collect();
        let mut s_cls: Vec<_> = (0..n_shards)
            .map(|_| EwClass::new(class_cfg.clone()).unwrap())
            .collect();
        let mut s_dds: Vec<_> = (0..n_shards)
            .map(|_| DdSketchModel::new(dds_cfg.clone()).unwrap())
            .collect();
        let mut s_marg: Vec<_> = (0..n_shards)
            .map(|_| Marginal::new(marg_cfg.clone()).unwrap())
            .collect();
        let mut s_aud: Vec<_> = (0..n_shards)
            .map(|_| Audit::new(audit_cfg.clone()).unwrap())
            .collect();
        let mut s_cal: Vec<_> = (0..n_shards).map(|_| Calibration::new()).collect();
        let mut s_iso: Vec<_> = (0..n_shards)
            .map(|_| Isotonic::new(iso_cfg.clone()).unwrap())
            .collect();

        for i in 0..n {
            let x = [
                rng.normal_approx(),
                rng.normal_approx(),
                rng.normal_approx(),
            ];
            let y = 1.0 + 1.5 * x[0] - 0.8 * x[1] + 0.2 * rng.normal_approx();
            let cls = (i % 3) as f64;
            let iso_x = ((i % 25) as f64) * 0.25;
            let iso_y = 0.5 * iso_x + 0.1 * rng.normal_approx();
            let sh = (i * 13 + 3) % n_shards;

            one_rls.step(&x, &[Some(y)], 1.0, 1.0);
            s_rls[sh].step(&x, &[Some(y)], 1.0, 1.0);

            one_lasso.step(&x, &[Some(y)], 1.0, 1.0);
            s_lasso[sh].step(&x, &[Some(y)], 1.0, 1.0);

            one_cls.step(&x, &[Some(cls)], 1.0, 1.0);
            s_cls[sh].step(&x, &[Some(cls)], 1.0, 1.0);

            one_dds.step(&[], &[Some(y)], 1.0, 1.0);
            s_dds[sh].step(&[], &[Some(y)], 1.0, 1.0);

            one_marg.step(&x, &[Some(y)], 1.0, 1.0);
            s_marg[sh].step(&x, &[Some(y)], 1.0, 1.0);

            one_aud.step(&x, &[], 1.0, 1.0);
            s_aud[sh].step(&x, &[], 1.0, 1.0);

            one_cal.update(y * 0.9, y, 1.0, 1.0);
            s_cal[sh].update(y * 0.9, y, 1.0, 1.0);

            one_iso.step(&[iso_x], &[Some(iso_y)], 1.0, 1.0);
            s_iso[sh].step(&[iso_x], &[Some(iso_y)], 1.0, 1.0);
        }

        // Permutation bit-identity & agreement with 1-shard fit for every model:
        let check_perm = |rng: &mut Rng| {
            let mut order: Vec<usize> = (0..n_shards).collect();
            rng.shuffle(&mut order);
            order
        };
        let p1 = check_perm(&mut rng);
        let p2 = check_perm(&mut rng);

        // RLS
        let r1 = merge_rls(&p1.iter().map(|&i| &s_rls[i]).collect::<Vec<_>>()).unwrap();
        let r2 = merge_rls(&p2.iter().map(|&i| &s_rls[i]).collect::<Vec<_>>()).unwrap();
        assert_eq!(r1.coefficients(), r2.coefficients());
        for (a, b) in one_rls.coefficients()[0].iter().zip(&r1.coefficients()[0]) {
            assert!((a - b).abs() < 1e-11, "rls {a} vs {b}");
        }

        // Lasso
        let l1 = merge_lassos(&p1.iter().map(|&i| &s_lasso[i]).collect::<Vec<_>>()).unwrap();
        let l2 = merge_lassos(&p2.iter().map(|&i| &s_lasso[i]).collect::<Vec<_>>()).unwrap();
        assert_eq!(l1.coefficients(), l2.coefficients());
        for (pa, pb) in one_lasso.coefficients().unwrap()[0]
            .iter()
            .zip(&l1.coefficients().unwrap()[0])
        {
            for (a, b) in pa.iter().zip(pb) {
                assert!((a - b).abs() < 1e-7, "lasso {a} vs {b}");
            }
        }

        // EwClass
        let c1 = merge_ewclasses(&p1.iter().map(|&i| &s_cls[i]).collect::<Vec<_>>()).unwrap();
        let c2 = merge_ewclasses(&p2.iter().map(|&i| &s_cls[i]).collect::<Vec<_>>()).unwrap();
        assert_eq!(c1.coefficients(), c2.coefficients());
        assert_eq!(c1.class_weights(), c2.class_weights());
        for (ca, cb) in one_cls.coefficients().iter().zip(c1.coefficients()) {
            for (a, b) in ca.iter().zip(cb) {
                assert!((a - b).abs() < 1e-12, "ew_class {a} vs {b}");
            }
        }

        // DdSketchModel
        let d1 = merge_ddsketch_models(&p1.iter().map(|&i| &s_dds[i]).collect::<Vec<_>>()).unwrap();
        let d2 = merge_ddsketch_models(&p2.iter().map(|&i| &s_dds[i]).collect::<Vec<_>>()).unwrap();
        assert_eq!(d1, d2);
        assert_eq!(
            one_dds.sketch(0).reads(&[0.1, 0.9]),
            d1.sketch(0).reads(&[0.1, 0.9])
        );

        // Marginal (moments + fixed-edge mean bins)
        let m1 = merge_marginals(&p1.iter().map(|&i| &s_marg[i]).collect::<Vec<_>>()).unwrap();
        let m2 = merge_marginals(&p2.iter().map(|&i| &s_marg[i]).collect::<Vec<_>>()).unwrap();
        assert_eq!(m1, m2);
        let pair1 = m1.pair(0, 0);
        let pair2 = m2.pair(0, 0);
        assert_eq!(pair1.corr.to_bits(), pair2.corr.to_bits());
        assert_eq!(pair1.beta.to_bits(), pair2.beta.to_bits());
        assert_eq!(pair1.split_gain.to_bits(), pair2.split_gain.to_bits());
        assert_eq!(pair1.bin_mean_y, pair2.bin_mean_y);
        assert_eq!(pair1.bin_var_y, pair2.bin_var_y);
        assert!((pair1.corr - one_marg.pair(0, 0).corr).abs() < 1e-12);
        assert!((pair1.split_gain - one_marg.pair(0, 0).split_gain).abs() < 1e-12);

        // Audit
        let a1 = merge_audits(&p1.iter().map(|&i| &s_aud[i]).collect::<Vec<_>>()).unwrap();
        let a2 = merge_audits(&p2.iter().map(|&i| &s_aud[i]).collect::<Vec<_>>()).unwrap();
        assert_eq!(a1, a2);
        assert!((a1.column(0).mean - one_aud.column(0).mean).abs() < 1e-12);
        assert!((a1.column(0).std - one_aud.column(0).std).abs() < 1e-12);

        // Calibration
        let cal1 = merge_calibrations(&p1.iter().map(|&i| &s_cal[i]).collect::<Vec<_>>()).unwrap();
        let cal2 = merge_calibrations(&p2.iter().map(|&i| &s_cal[i]).collect::<Vec<_>>()).unwrap();
        assert_eq!(cal1, cal2);
        assert!((cal1.slope().unwrap() - one_cal.slope().unwrap()).abs() < 1e-12);

        // Isotonic
        let i1 = merge_isotonic(&p1.iter().map(|&i| &s_iso[i]).collect::<Vec<_>>()).unwrap();
        let i2 = merge_isotonic(&p2.iter().map(|&i| &s_iso[i]).collect::<Vec<_>>()).unwrap();
        assert_eq!(i1.fit(0), i2.fit(0));
        for (a, b) in one_iso.fit(0).1.iter().zip(i1.fit(0).1) {
            assert!((a - b).abs() < 1e-12, "isotonic {a} vs {b}");
        }
    }

    #[test]
    fn decayed_and_windowed_states_are_refused() {
        let mut cov = EwCov::new(2).without_runs();
        cov.update(&[1.0, 2.0], 0.5, 1.0);
        assert!(merge_ewcovs(&[&cov]).is_err());

        let cal = Calibration::with_lags(2);
        assert!(merge_calibrations(&[&cal]).is_err());

        let dds = DdSketchModel::new(DdSketchModelCfg {
            n_targets: 1,
            relative_accuracy: crate::DDSKETCH_RELATIVE_ACCURACY,
            levels: vec![0.1],
            window_rows: Some(10),
            window_clock: None,
            closed: crate::WindowClosed::Right,
            decay: Decay::Halflife(f64::INFINITY),
            max_state_bytes: None,
        })
        .unwrap();
        assert!(merge_ddsketch_models(&[&dds]).is_err());
    }

    #[test]
    fn merge_grams_ewclass_diag_and_ewridge_multi_target_merge_invariantly() {
        let mut rng = Rng(0x5280_cafe);
        let k = 4;
        let n = 500;
        let n_shards = 7;

        // 1. EwClass Diagonal
        let diag_cfg = EwClassCfg {
            n_features: k,
            n_classes: 3,
            covariance: Covariance::Diagonal,
            decay: Decay::Halflife(f64::INFINITY),
            precision_prior: 1e-2,
            min_weight: 0.0,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            shrinkage: None,
        };
        let mut one_diag = EwClass::new(diag_cfg.clone()).unwrap();
        let mut s_diag: Vec<_> = (0..n_shards)
            .map(|_| EwClass::new(diag_cfg.clone()).unwrap())
            .collect();

        // 2. EwRidge multi-target with missingness (both OwnRows & Pairwise)
        let mk_ridge = |gaps: TargetGaps| EwRidgeCfg {
            n_features: k,
            n_targets: 2,
            fit_intercept: true,
            decay: Decay::Halflife(f64::INFINITY),
            ridge: vec![1e-2],
            feature_sets: Vec::new(),
            standardize: true,
            ridge_scale: false,
            coef_prior: None,
            long_half_life: None,
            session_shrink: None,
            solve_every: 1.0,
            max_rows_between_solves: 1,
            min_weight: 0.0,
            target_gaps: gaps,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            gram_block_rows: 0,
            solve_share: None,
            constraints: None,
            evidence: None,
            constraint: None,
            prior_weight: None,
            prior_include_intercept: true,
        };
        let own_cfg = mk_ridge(TargetGaps::OwnRows);
        let pair_cfg = mk_ridge(TargetGaps::Pairwise);
        let mut one_own = EwRidge::new(own_cfg.clone()).unwrap();
        let mut s_own: Vec<_> = (0..n_shards)
            .map(|_| EwRidge::new(own_cfg.clone()).unwrap())
            .collect();
        let mut one_pair = EwRidge::new(pair_cfg.clone()).unwrap();
        let mut s_pair: Vec<_> = (0..n_shards)
            .map(|_| EwRidge::new(pair_cfg.clone()).unwrap())
            .collect();

        for i in 0..n {
            let x = [
                rng.normal_approx(),
                rng.normal_approx(),
                rng.normal_approx(),
                rng.normal_approx(),
            ];
            let y0 = if i % 5 == 0 {
                None
            } else {
                Some(1.0 + 2.0 * x[0] - x[1] + 0.1 * rng.normal_approx())
            };
            let y1 = if i % 7 == 0 {
                None
            } else {
                Some(-0.5 + x[2] + 0.5 * x[3] + 0.1 * rng.normal_approx())
            };
            let cls = (i % 3) as f64;
            let sh = (i * 17 + 1) % n_shards;

            one_diag.step(&x, &[Some(cls)], 1.0, 1.0);
            s_diag[sh].step(&x, &[Some(cls)], 1.0, 1.0);

            one_own.step(&x, &[y0, y1], 1.0, 1.0);
            s_own[sh].step(&x, &[y0, y1], 1.0, 1.0);

            one_pair.step(&x, &[y0, y1], 1.0, 1.0);
            s_pair[sh].step(&x, &[y0, y1], 1.0, 1.0);
        }

        let mut p1: Vec<usize> = (0..n_shards).collect();
        let mut p2: Vec<usize> = (0..n_shards).collect();
        rng.shuffle(&mut p1);
        rng.shuffle(&mut p2);

        // Diagonal EwClass
        let d1 = merge_ewclasses(&p1.iter().map(|&i| &s_diag[i]).collect::<Vec<_>>()).unwrap();
        let d2 = merge_ewclasses(&p2.iter().map(|&i| &s_diag[i]).collect::<Vec<_>>()).unwrap();
        assert_eq!(d1.coefficients(), d2.coefficients());
        for (ca, cb) in one_diag.coefficients().iter().zip(d1.coefficients()) {
            for (a, b) in ca.iter().zip(cb) {
                assert!((a - b).abs() < 1e-12, "ew_class diag {a} vs {b}");
            }
        }

        // Multi-target EwRidge OwnRows & Pairwise
        for (one, shards) in [(&one_own, &s_own), (&one_pair, &s_pair)] {
            let m1 = merge_ewridges(&p1.iter().map(|&i| &shards[i]).collect::<Vec<_>>()).unwrap();
            let m2 = merge_ewridges(&p2.iter().map(|&i| &shards[i]).collect::<Vec<_>>()).unwrap();
            assert_eq!(m1.coefficients(), m2.coefficients());
            for (ta, tb) in one
                .coefficients()
                .unwrap()
                .iter()
                .zip(m1.coefficients().unwrap())
            {
                for (a, b) in ta.iter().zip(tb) {
                    assert!((a - b).abs() < 1e-11, "ewridge multi-target {a} vs {b}");
                }
            }
        }

        // GramArrays merge_grams: matches gramfit::merge and is permutation bit-identical.
        let owned_parts: Vec<OwnedGram> = (0..n_shards)
            .map(|sh| {
                let mut cov = EwCov::new(k).without_runs();
                let mut sum_y = 0.0;
                let mut sum_y2 = 0.0;
                let mut sum_xy = vec![0.0; k];
                let mut w = 0.0;
                for i in 0..40 {
                    let v = (sh * 40 + i) as f64 * 0.05;
                    let x = [v, v * v * 0.1, (v + 1.0).sin(), (v * 0.7).cos()];
                    let y = 2.0 + x[0] - 0.5 * x[1];
                    cov.update(&x, 1.0, 1.0);
                    sum_y += y;
                    sum_y2 += y * y;
                    for j in 0..k {
                        sum_xy[j] += x[j] * y;
                    }
                    w += 1.0;
                }
                let ym = sum_y / w;
                let yv = sum_y2 / w - ym * ym;
                let means: Vec<f64> = (0..k).map(|j| cov.mean(j)).collect();
                let mut comoments = vec![0.0; k * k];
                for i in 0..k {
                    for j in 0..k {
                        comoments[i * k + j] = cov.cov(i, j);
                    }
                }
                let cross_moments: Vec<f64> = sum_xy.iter().map(|&s| s / w).collect();
                let cross_centred: Vec<f64> =
                    (0..k).map(|j| cross_moments[j] - means[j] * ym).collect();
                OwnedGram {
                    k,
                    weight_sum: w,
                    means: means.clone(),
                    comoments,
                    cross_moments,
                    means_by_target: means,
                    cross_centred,
                    target_weights: vec![w],
                    target_means: vec![ym],
                    target_vars: vec![yv],
                    target_n_kish: vec![w],
                    within: None,
                }
            })
            .collect();
        let cols = [0, 1, 2, 3];
        let g1_refs: Vec<GramArrays<'_>> = p1.iter().map(|&i| owned_parts[i].arrays()).collect();
        let g2_refs: Vec<GramArrays<'_>> = p2.iter().map(|&i| owned_parts[i].arrays()).collect();
        let gm1 = merge_grams(&g1_refs, &cols, None).unwrap();
        let gm2 = merge_grams(&g2_refs, &cols, None).unwrap();
        let gf = crate::gramfit::merge(&g1_refs, &cols, None);
        assert_eq!(gm1, gm2);
        for (a, b) in gm1.comoments.iter().zip(&gf.comoments) {
            assert!((a - b).abs() < 1e-12, "gram comoment {a} vs {b}");
        }
        for (a, b) in gm1.cross_centred.iter().zip(&gf.cross_centred) {
            assert!((a - b).abs() < 1e-12, "gram cross_centred {a} vs {b}");
        }
    }

    /// Columns at an offset of 1e8 with unit spread: their raw second
    /// moments are 1e16, so the raw form `S_ij/W − m_i m_j` keeps no digit of
    /// the covariance. The exactly centred form matches the oracle's
    /// co-moment, `n·Σ(x_i − x̄)(x_j − x̄)` rounded once, over `n²`, to a few
    /// rounding errors, merged from 7 shards or kept as one.
    #[test]
    fn exact_gram_centres_exactly_at_an_offset_of_1e8() {
        let (k, n) = (3usize, 2000usize);
        let mut rng = Rng(0x1e8);
        let rows: Vec<Vec<f64>> = (0..n)
            .map(|_| {
                let z = rng.normal_approx();
                vec![
                    1e8 + z,
                    -3e8 + 0.5 * z + rng.normal_approx(),
                    1e8 + 2.0 * rng.normal_approx(),
                ]
            })
            .collect();
        let mut one = ExactGramAcc::new(k);
        let mut shards: Vec<ExactGramAcc> = (0..7).map(|_| ExactGramAcc::new(k)).collect();
        for (r, row) in rows.iter().enumerate() {
            one.update(row, 1.0);
            shards[r % 7].update(row, 1.0);
        }
        let refs: Vec<&ExactGramAcc> = shards.iter().collect();
        let merged = ExactGramAcc::merge_all(&refs).unwrap().to_ewcov();
        let whole = one.to_ewcov();
        let nf = n as f64;
        for i in 0..k {
            for j in 0..=i {
                let xi: Vec<f64> = rows.iter().map(|r| r[i]).collect();
                let xj: Vec<f64> = rows.iter().map(|r| r[j]).collect();
                let want = crate::oracle::centred_comoment(&xi, &xj) / nf / nf;
                for (what, got) in [("merged", merged.cov(i, j)), ("whole", whole.cov(i, j))] {
                    crate::oracle::assert_within(
                        got,
                        want,
                        8.0 * f64::EPSILON * want.abs(),
                        format!("{what} cov({i}, {j})"),
                    );
                }
            }
        }
        assert_eq!(merged, whole);
    }

    /// A merged ridge keeps its targets' residual variance: each shard's
    /// prequential squared residuals' weighted mean, pooled by its weight
    /// (`Σ w_s v_s / Σ w_s`), the same in any shard order. A merge that
    /// rebuilt the model fresh reported a residual variance of 0.
    #[test]
    fn merged_ridge_keeps_the_pooled_residual_variance() {
        let (k, n, n_shards) = (3usize, 1400usize, 7usize);
        let mut rng = Rng(0x0516_2a2e);
        let cfg = EwRidgeCfg {
            n_features: k,
            n_targets: 2,
            fit_intercept: true,
            decay: Decay::Halflife(f64::INFINITY),
            ridge: vec![1e-3],
            feature_sets: Vec::new(),
            standardize: false,
            ridge_scale: false,
            coef_prior: None,
            long_half_life: None,
            session_shrink: None,
            solve_every: 1.0,
            max_rows_between_solves: 1,
            min_weight: 0.0,
            target_gaps: TargetGaps::OwnRows,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            gram_block_rows: 0,
            solve_share: None,
            constraints: None,
            evidence: None,
            constraint: None,
            prior_weight: None,
            prior_include_intercept: true,
        };
        let mut ridges: Vec<EwRidge> = (0..n_shards)
            .map(|_| EwRidge::new(cfg.clone()).unwrap())
            .collect();
        for i in 0..n {
            let x: Vec<f64> = (0..k).map(|_| rng.normal_approx()).collect();
            let y0 = 1.0 + 2.0 * x[0] - x[1] + 0.3 * rng.normal_approx();
            let y1 = -x[2] + 0.8 * rng.normal_approx();
            let w = 0.5 + rng.f64();
            let y1 = (i % 3 != 0).then_some(y1);
            ridges[(i * 13 + 2) % n_shards].step(&x, &[Some(y0), y1], 1.0, w);
        }
        let mut refs: Vec<&EwRidge> = ridges.iter().collect();
        let merged = merge_ewridges(&refs).unwrap();
        refs.reverse();
        let reversed = merge_ewridges(&refs).unwrap();
        for t in 0..2 {
            let ws: Vec<f64> = ridges.iter().map(|r| r.residual_moments().0[t]).collect();
            let vs: Vec<f64> = ridges.iter().map(|r| r.residual_moments().1[t]).collect();
            let total = crate::oracle::sum(ws.iter().copied());
            let pooled = crate::oracle::dot(ws.iter().copied().zip(vs.iter().copied())) / total;
            let (mw, mv) = merged.residual_moments();
            assert!(pooled > 0.0);
            assert_eq!(mw[t], total, "target {t}: residual weight");
            crate::oracle::assert_within(
                mv[t],
                pooled,
                2.0 * f64::EPSILON * pooled,
                format!("target {t}: residual variance"),
            );
            assert_eq!(merged.sigma2()[t].to_bits(), mv[t].to_bits());
            assert_eq!(reversed.residual_moments().1[t].to_bits(), mv[t].to_bits());
        }
    }
}
