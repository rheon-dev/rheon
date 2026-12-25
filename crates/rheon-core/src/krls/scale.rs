//! Robust per-feature scale & center estimation, serial-dependence-aware
//! dyadic block-means freeze test, and post-freeze scale drift detection for
//! automatic standardized kernel distance in [`super::Krls`].
//!
//! When `gamma` is left unset on a non-linear kernel (`rbf`, `laplacian`,
//! `poly`), `krls` evaluates the kernel at `gamma = 1 / k` on per-feature
//! standardized coordinates:
//!
//! - `(x_j - y_j) * inv_sd[j]` for shift-invariant kernels (`rbf`, `laplacian`),
//! - `(x_j - center[j]) * inv_sd[j]` for `poly` (making polynomial kernels
//!   invariant to affine feature shifts as well as feature scales).
//!
//! ## Warm-up: robust quantiles + dyadic block-means effective sample size
//!
//! While warming, each feature maintains up to `MAX_BLOCKS = 16` contiguous
//! equal-length dyadic blocks of length `L = 2^level`, each stored as a compact
//! bounded Dunning-Ertl `k_1` centroid sketch (`delta = 12`, at most 13
//! centroids per closed block), plus one compact sketch of consecutive
//! differences `x_t - x_{t-1}`. When the 16th block closes (and the freeze
//! check does not pass), adjacent block pairs merge into 8 blocks of length
//! `2 * L`, keeping state strictly `O(k)` regardless of stream length.
//!
//! For each active feature (positive bulk IQR `q75 - q25`):
//!
//! - Robust center `center_j = q50` and robust scale `s_j = (q75 - q25) / C_IQR`
//!   (`C_IQR = 2 * Phi^{-1}(0.75) = 1.3489795003921634`), giving a 25%
//!   breakdown point so isolated gross outliers neither inflate the scale nor
//!   stall warm-up.
//! - Effective-sample-size error `RMSE(ln s_j)`, the root of a variance, the
//!   larger of 1 and 2's, plus a squared bias, the larger of 2 and 3's:
//!   1. Weighted delete-one-block jackknife variance of `ln s_j` over the `B`
//!      contiguous dyadic blocks (`B in 8..=16`).
//!   2. Von Neumann robust lag-1 autocorrelation `r1 = clamp(1 - 0.5 * (s(dx) / s(x))^2, 0, 0.9999)`
//!      with the exact Gaussian Hermite long-run variance of `ln IQR`
//!      (`(0.715 * (1 + r1^2)/(1 - r1^2) + 0.64543) / n_kish`) and mean-correction
//!      bias `0.5 * ((1 + r1)/(1 - r1)) / n_kish`.
//!   3. Multi-scale horizon growth `max(0, ln s(n) - mean_q ln s(n/4))` across
//!      four contiguous quarters, catching persistent paths whose empirical
//!      spread is still expanding with observation horizon.
//! - Sparse / rare-event features (`iqr == 0`, `hi > lo`, such as rare binary
//!   indicators) fall back to `(q95 - q05) / C_Q90` or the weighted median of
//!   nonzero `|x - q50|` without stalling active bulk features.
//! - Constant features (`hi == lo`) freeze with `inv_sd[j] = 0.0` (contributing
//!   zero to kernel distance) once active features satisfy the freeze test; an
//!   all-constant stream stays `not_identified` until at least one feature
//!   varies.
//!
//! ## Post-freeze scale drift monitoring
//!
//! Once frozen, the warming sketches are dropped and replaced by `center`,
//! `inv_sd`, and a slow per-feature standardized EWMA `(drift_mean, drift_var)`
//! (`2k` doubles) whose half-life matches the stream's freeze span
//! (`max(n_kish_at_freeze, 64)` normalized row weights). Whenever any active
//! feature's variance ratio `max(v_now / v_frozen, v_frozen / v_now)` exceeds
//! `scale_drift_factor` (default `4.0`), a one-time [`ScaleDriftNotice`] is
//! raised and latched in state.
//!
//! ## Math library
//!
//! Discrete freeze decisions use `libm::log` and post-freeze drift updates use
//! `libm::expm1` so the freeze row, frozen scales, and one-time drift warning
//! agree to the bit across macOS, Linux and Windows.

use serde::{Deserialize, Serialize};

use crate::sqsum;

/// Default target standard error of `ln s_j` (`0.25`) at which per-feature
/// scales freeze when `gamma` is unset.
pub const DEFAULT_SCALE_PRECISION: f64 = 0.25;

/// Default post-freeze variance-ratio threshold (`4.0`, corresponding to a 2x
/// change in feature standard deviation) at which a one-time drift notice is
/// raised when automatic standardization is active.
pub const DEFAULT_SCALE_DRIFT_FACTOR: f64 = 4.0;

/// Normal IQR-to-SD consistency constant: `2 * Phi^{-1}(0.75)`.
pub(super) const C_IQR: f64 = 1.348_979_500_392_163_4;

/// Normal 5%–95% inter-quantile consistency constant: `2 * Phi^{-1}(0.95)`.
const C_Q90: f64 = 3.289_707_253_902_944_4;

/// Asymptotic variance of `ln(IQR)` for i.i.d. standard Gaussian samples:
/// `0.25 / (C_IQR * phi(Phi^{-1}(0.75)))^2`.
const GAUSS_VAR_LN_IQR: f64 = 1.360_43;

/// Hermite-series persistent (`H_2` + higher even modes) share of `Var(ln IQR)`
/// for Gaussian AR(1) as `phi -> 1`, leaving `GAUSS_VAR_LN_IQR - HERMITE_PERSIST`
/// as the white remainder.
const HERMITE_PERSIST: f64 = 0.715;
const HERMITE_WHITE: f64 = GAUSS_VAR_LN_IQR - HERMITE_PERSIST;

/// Exact `k_1` t-digest merge constants at `delta = 12` (`2*pi/12 = pi/6`):
/// `sin(pi / 6) = 0.5` exactly in IEEE-754 and `cos(pi / 6) = sqrt(3) / 2`.
const SIN_B: f64 = 0.5;
const COS_B: f64 = 0.866_025_403_784_438_6;
/// Maximum centroids kept in a closed block (`delta + 1`).
const MAX_BLOCK_CENTROIDS: usize = 13;
/// Most centroids a loaded closed block keeps as it is: releases to 2.2.0
/// could save one more than [`MAX_BLOCK_CENTROIDS`], and read it back.
const MAX_LOADED_CENTROIDS: usize = MAX_BLOCK_CENTROIDS + 1;
/// Buffer size before compressing an open block or difference digest, and the
/// most centroids one holds.
const OPEN_COMPRESS_AT: usize = 26;
/// Number of closed dyadic blocks that triggers pairwise merging (`16 -> 8`).
const MAX_BLOCKS: usize = 16;
/// Minimum closed dyadic blocks required before evaluating the freeze criterion.
const MIN_BLOCKS: usize = 8;

/// Details of a one-time post-freeze scale drift notice raised by
/// [`super::Krls`] when automatic standardization is active.
#[derive(Debug, Clone, PartialEq)]
pub struct ScaleDriftNotice {
    /// Index of the first active feature whose post-freeze variance ratio
    /// exceeded `threshold`.
    pub first_feature: usize,
    /// Number of active features exceeding `threshold` when the notice fired.
    pub n_features_drifted: usize,
    /// Largest variance ratio `max(v_now / v_frozen, v_frozen / v_now)` seen
    /// across active features when the notice fired.
    pub max_ratio: f64,
    /// Configured `scale_drift_factor` threshold.
    pub threshold: f64,
}

/// Compact bounded Dunning-Ertl `k_1` centroid sketch (`delta = 12`, at most 13
/// centroids after compression). Stores only finite floats (`lo = hi = 0.0`
/// when `w_sum == 0.0`) so JSON export needs no infinity tagging.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct MiniDigest {
    /// `(mean, weight)` pairs. Sorted ascending by `mean` after `compress`.
    centroids: Vec<(f64, f64)>,
    /// Total positive weight stored in this digest.
    w_sum: f64,
    /// Minimum observed value (`0.0` when `w_sum == 0.0`).
    lo: f64,
    /// Maximum observed value (`0.0` when `w_sum == 0.0`).
    hi: f64,
}

impl MiniDigest {
    fn new() -> Self {
        Self {
            centroids: Vec::new(),
            w_sum: 0.0,
            lo: 0.0,
            hi: 0.0,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.w_sum <= 0.0 || self.centroids.is_empty()
    }

    fn push(&mut self, x: f64, w: f64) {
        if !(x.is_finite() && w > 0.0 && w.is_finite()) {
            return;
        }
        let w_new = self.w_sum + w;
        if !(w_new > 0.0 && w_new.is_finite()) {
            return;
        }
        if self.w_sum == 0.0 {
            self.lo = x;
            self.hi = x;
        } else {
            if x < self.lo {
                self.lo = x;
            }
            if x > self.hi {
                self.hi = x;
            }
        }
        self.w_sum = w_new;
        self.centroids.push((x, w));
        if self.centroids.len() >= OPEN_COMPRESS_AT {
            self.compress_to(OPEN_COMPRESS_AT);
        }
    }

    /// Compress `self.centroids` in place to at most [`MAX_BLOCK_CENTROIDS`]
    /// centroids: what a closed block holds.
    fn compress(&mut self) {
        self.compress_to(MAX_BLOCK_CENTROIDS);
    }

    /// Compress `self.centroids` in place to at most `most` centroids using
    /// the exact `k_1` merge limit at `delta = 12` (zero libm, zero heap
    /// allocation, bit-identical across OSes).
    ///
    /// The limit alone holds the count in exact arithmetic: two neighbours
    /// left apart span more than one of the scale's 6 units, so there are at
    /// most 11. In doubles the weights summed in the order of the values can
    /// pass `w_sum`, summed in the order of the rows, by their rounding. A
    /// share is then above 1, over every limit, and each centroid too light
    /// to move the sum would stay apart: one more a row after a few heavy
    /// rows and then weights of `1e-20`. So the last of the `most` places
    /// takes all that is left.
    fn compress_to(&mut self, most: usize) {
        if self.centroids.len() <= 1 || self.w_sum <= 0.0 {
            return;
        }
        self.centroids.sort_by(|a, b| a.0.total_cmp(&b.0));
        if self.centroids.len() <= MAX_BLOCK_CENTROIDS {
            return;
        }
        let n = self.w_sum;
        let len = self.centroids.len();
        let (mut cur_c, mut cur_w) = self.centroids[0];
        let mut w_before = 0.0_f64;
        let mut write = 0usize;

        for read in 1..len {
            let (c, w) = self.centroids[read];
            let q = w_before / n;
            let s_a = 2.0 * q - 1.0;
            let q_lim = if s_a >= COS_B {
                1.0
            } else {
                let c_a = 2.0 * (q * (1.0 - q)).max(0.0).sqrt();
                let s_ab = s_a * COS_B + c_a * SIN_B;
                (0.5 * (1.0 + s_ab)).clamp(0.0, 1.0)
            };
            let w_cand = cur_w + w;
            if (w_before + w_cand) / n <= q_lim || write + 1 >= most {
                cur_c += (c - cur_c) * (w / w_cand);
                cur_w = w_cand;
            } else {
                self.centroids[write] = (cur_c, cur_w);
                write += 1;
                w_before += cur_w;
                cur_c = c;
                cur_w = w;
            }
        }
        self.centroids[write] = (cur_c, cur_w);
        self.centroids.truncate(write + 1);
    }

    /// Merge `other` into `self` in place and compress (zero allocation when
    /// `self.centroids` already holds capacity).
    fn merge_from(&mut self, other: &Self) {
        if other.is_empty() {
            self.compress();
            return;
        }
        if self.is_empty() {
            self.centroids.clear();
            self.centroids.extend_from_slice(&other.centroids);
            self.w_sum = other.w_sum;
            self.lo = other.lo;
            self.hi = other.hi;
            self.compress();
            return;
        }
        self.centroids.extend_from_slice(&other.centroids);
        self.w_sum += other.w_sum;
        self.lo = self.lo.min(other.lo);
        self.hi = self.hi.max(other.hi);
        self.compress();
    }

    /// Read quantile `p in [0, 1]` from an uncompressed slice of `(c, w)` pairs
    /// (scratch sorted in place).
    fn quantile_of_sorted(sorted: &[(f64, f64)], w_sum: f64, lo: f64, hi: f64, p: f64) -> f64 {
        debug_assert!(!sorted.is_empty() && w_sum > 0.0);
        if sorted.len() == 1 || lo == hi {
            return sorted[0].0;
        }
        if p <= 0.0 {
            return lo;
        }
        if p >= 1.0 {
            return hi;
        }
        let target = p * w_sum;
        let first_mid = 0.5 * sorted[0].1;
        if target <= first_mid {
            return if first_mid > 0.0 {
                lo + (target / first_mid) * (sorted[0].0 - lo)
            } else {
                sorted[0].0
            };
        }
        let mut prev_mid = first_mid;
        let mut prev_c = sorted[0].0;
        let mut w_acc = sorted[0].1;
        for &(c, w) in &sorted[1..] {
            let mid = w_acc + 0.5 * w;
            if target <= mid {
                let span = mid - prev_mid;
                return if span > 0.0 {
                    prev_c + ((target - prev_mid) / span) * (c - prev_c)
                } else {
                    prev_c
                };
            }
            prev_mid = mid;
            prev_c = c;
            w_acc += w;
        }
        let tail = w_sum - prev_mid;
        if tail > 0.0 {
            prev_c + ((target - prev_mid) / tail) * (hi - prev_c)
        } else {
            hi
        }
    }

    /// Interquartile range of `X' - X''` for two independent draws from this
    /// empirical distribution (`sorted` centroids with total weight `w_sum` and
    /// support `[lo, hi]`), computed by compressing to at most
    /// [`MAX_BLOCK_CENTROIDS`] centroids and convolving the normalized weights
    /// (`<= 169` pairs) entirely on the stack (zero heap allocation).
    /// Distribution-free reference for consecutive differences
    /// `dx = x_t - x_{t-1}`: matches `IQR(dx)` for any i.i.d. law (Gaussian,
    /// Uniform, heavy-tailed, bimodal) while equaling `IQR(dx) / sqrt(1 - phi)`
    /// under Gaussian AR(1).
    fn pairwise_diff_iqr(sorted: &[(f64, f64)], w_sum: f64, lo: f64, hi: f64) -> Option<f64> {
        const CAP: usize = MAX_BLOCK_CENTROIDS + 4;
        if sorted.len() <= 1
            || !(w_sum > 0.0 && w_sum.is_finite())
            || !(lo.is_finite() && hi.is_finite() && hi > lo)
        {
            return None;
        }
        let mut comp = [(0.0_f64, 0.0_f64); CAP];
        let m = if sorted.len() <= MAX_BLOCK_CENTROIDS {
            comp[..sorted.len()].copy_from_slice(sorted);
            sorted.len()
        } else {
            let n = w_sum;
            let (mut cur_c, mut cur_w) = sorted[0];
            let mut w_before = 0.0_f64;
            let mut write = 0usize;
            for &(c, w) in &sorted[1..] {
                let q = w_before / n;
                let s_a = 2.0 * q - 1.0;
                let q_lim = if s_a >= COS_B {
                    1.0
                } else {
                    let c_a = 2.0 * (q * (1.0 - q)).max(0.0).sqrt();
                    let s_ab = s_a * COS_B + c_a * SIN_B;
                    (0.5 * (1.0 + s_ab)).clamp(0.0, 1.0)
                };
                let w_cand = cur_w + w;
                if (w_before + w_cand) / n <= q_lim || write + 1 >= CAP {
                    cur_c += (c - cur_c) * (w / w_cand);
                    cur_w = w_cand;
                } else {
                    comp[write] = (cur_c, cur_w);
                    write += 1;
                    w_before += cur_w;
                    cur_c = c;
                    cur_w = w;
                }
            }
            comp[write] = (cur_c, cur_w);
            write + 1
        };
        if m <= 1 {
            return None;
        }
        let mut pairs = [(0.0_f64, 0.0_f64); CAP * CAP];
        let mut n_pairs = 0usize;
        let mut p_sum = 0.0_f64;
        for &(ci, wi) in &comp[..m] {
            let pi = wi / w_sum;
            for &(cj, wj) in &comp[..m] {
                let diff = ci - cj;
                let pw = pi * (wj / w_sum);
                if diff.is_finite() && pw > 0.0 {
                    pairs[n_pairs] = (diff, pw);
                    n_pairs += 1;
                    p_sum += pw;
                }
            }
        }
        if n_pairs == 0 || !(p_sum > 0.0 && p_sum.is_finite()) {
            return None;
        }
        let slice = &mut pairs[..n_pairs];
        slice.sort_by(|a, b| a.0.total_cmp(&b.0));
        let span = hi - lo;
        let q25 = Self::quantile_of_sorted(slice, p_sum, -span, span, 0.25);
        let q75 = Self::quantile_of_sorted(slice, p_sum, -span, span, 0.75);
        let iqr = q75 - q25;
        (iqr > 0.0 && iqr.is_finite()).then_some(iqr)
    }

    fn iqr_with_scratch(&self, buf: &mut Vec<(f64, f64)>) -> Option<f64> {
        if self.is_empty() || self.lo == self.hi {
            return Some(0.0);
        }
        buf.clear();
        buf.extend_from_slice(&self.centroids);
        buf.sort_by(|a, b| a.0.total_cmp(&b.0));
        let q25 = Self::quantile_of_sorted(buf, self.w_sum, self.lo, self.hi, 0.25);
        let q75 = Self::quantile_of_sorted(buf, self.w_sum, self.lo, self.hi, 0.75);
        let iqr = q75 - q25;
        if iqr.is_finite() && iqr >= 0.0 {
            Some(iqr)
        } else {
            None
        }
    }

    fn has_shape(&self, max_len: usize) -> bool {
        self.centroids.len() <= max_len
            && self.w_sum.is_finite()
            && self.w_sum >= 0.0
            && self.lo.is_finite()
            && self.hi.is_finite()
            && (self.w_sum == 0.0 || self.lo <= self.hi)
            && self
                .centroids
                .iter()
                .all(|&(c, w)| c.is_finite() && w.is_finite() && w > 0.0)
    }

    /// Compress a loaded digest of more than `loads` centroids to `most`:
    /// releases to 2.2.0 saved such where the weights' rounding stopped the
    /// merge ([`Self::compress_to`]). One that is damaged otherwise is left
    /// for [`Self::has_shape`] to refuse, since a merge could hide its damage.
    fn cut_loaded(&mut self, loads: usize, most: usize) {
        if self.centroids.len() > loads && self.has_shape(usize::MAX) {
            self.compress_to(most);
        }
    }

    fn bytes(&self) -> u64 {
        48u64.saturating_add(16u64.saturating_mul(self.centroids.len() as u64))
    }
}

/// Collect and sort centroids from a range/filter of blocks, returning
/// `(w_sum, lo, hi)`.
fn collect_blocks<'a>(
    blocks: impl Iterator<Item = &'a MiniDigest>,
    buf: &mut Vec<(f64, f64)>,
) -> Option<(f64, f64, f64)> {
    buf.clear();
    let mut w_sum = 0.0_f64;
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for blk in blocks {
        if blk.is_empty() {
            continue;
        }
        w_sum += blk.w_sum;
        if blk.lo < lo {
            lo = blk.lo;
        }
        if blk.hi > hi {
            hi = blk.hi;
        }
        buf.extend_from_slice(&blk.centroids);
    }
    if buf.is_empty() || !(w_sum > 0.0 && w_sum.is_finite()) || !lo.is_finite() || !hi.is_finite() {
        return None;
    }
    buf.sort_by(|a, b| a.0.total_cmp(&b.0));
    Some((w_sum, lo, hi))
}

/// Per-feature warming state: dyadic block sketches + open block + consecutive
/// difference sketch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct FeatureWarmup {
    /// `0..=MAX_BLOCKS` closed dyadic blocks of length `block_len`.
    blocks: Vec<MiniDigest>,
    /// Currently accumulating block (`cur_count` rows so far).
    cur: MiniDigest,
    /// Compact sketch of consecutive differences `x_t - x_{t-1}` for robust
    /// von Neumann lag-1 autocorrelation.
    diffs: MiniDigest,
    /// Previous positive-weight value and weight (for `x_t - x_{t-1}`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prev: Option<(f64, f64)>,
}

impl FeatureWarmup {
    fn new() -> Self {
        Self {
            blocks: Vec::new(),
            cur: MiniDigest::new(),
            diffs: MiniDigest::new(),
            prev: None,
        }
    }

    fn push(&mut self, x: f64, w: f64) {
        if let Some((px, pw)) = self.prev {
            let dx = x - px;
            if dx.is_finite() {
                let dw = w.min(pw);
                self.diffs.push(dx, dw);
            }
        }
        self.prev = Some((x, w));
        self.cur.push(x, w);
    }

    fn close_block(&mut self) {
        let mut blk = std::mem::replace(&mut self.cur, MiniDigest::new());
        blk.compress();
        self.blocks.push(blk);
    }

    fn halve_blocks(&mut self) {
        let pairs = self.blocks.len() / 2;
        for i in 0..pairs {
            let right = std::mem::replace(&mut self.blocks[2 * i + 1], MiniDigest::new());
            self.blocks[2 * i].merge_from(&right);
            if i != 2 * i {
                self.blocks.swap(i, 2 * i);
            }
        }
        self.blocks.truncate(pairs);
    }

    /// [`MiniDigest::cut_loaded`] on each sketch, at the most it may hold.
    fn cut_loaded(&mut self) {
        for b in &mut self.blocks {
            b.cut_loaded(MAX_LOADED_CENTROIDS, MAX_BLOCK_CENTROIDS);
        }
        self.cur.cut_loaded(OPEN_COMPRESS_AT, OPEN_COMPRESS_AT);
        self.diffs.cut_loaded(OPEN_COMPRESS_AT, OPEN_COMPRESS_AT);
    }

    fn has_shape(&self, n_blocks: usize) -> bool {
        self.blocks.len() == n_blocks
            && self
                .blocks
                .iter()
                .all(|b| b.has_shape(MAX_LOADED_CENTROIDS))
            && self.cur.has_shape(OPEN_COMPRESS_AT)
            && self.diffs.has_shape(OPEN_COMPRESS_AT)
            && self
                .prev
                .is_none_or(|(x, w)| x.is_finite() && w.is_finite() && w > 0.0)
    }

    fn bytes(&self) -> u64 {
        let blk_bytes: u64 = self.blocks.iter().map(MiniDigest::bytes).sum();
        64u64
            .saturating_add(blk_bytes)
            .saturating_add(self.cur.bytes())
            .saturating_add(self.diffs.bytes())
    }

    /// Upper-bound warming state bytes for one feature.
    const fn max_bytes() -> u64 {
        // 16 closed blocks * (48 + 13*16) + cur (48 + 26*16) + diffs (48 + 26*16) + header (64)
        64 + (MAX_BLOCKS as u64) * (48 + (MAX_BLOCK_CENTROIDS as u64) * 16)
            + 2 * (48 + (OPEN_COMPRESS_AT as u64) * 16)
    }
}

/// Robust dyadic block-means warming state tracked until per-feature scales
/// freeze.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct ScaleWarmup {
    /// Positive-weight rows observed while warming.
    pub n_rows: u64,
    /// Accumulated positive row weight `W = sum w_i`.
    pub w_sum: f64,
    /// Mantissa of `sum w_i^2 = q_sum * 4^q_scale`.
    pub q_sum: f64,
    /// Power-of-two scale of `q_sum` (`0` and omitted for ordinary weights).
    #[serde(default, skip_serializing_if = "sqsum::is_zero")]
    pub q_scale: i32,
    /// Current dyadic block length `L = 2^level`.
    pub block_len: u64,
    /// Rows accumulated into the open block `cur` (`0..block_len`).
    pub cur_count: u64,
    /// Per-feature dyadic block sketches, length `k`.
    pub features: Vec<FeatureWarmup>,
}

/// Frozen scale parameters returned by [`ScaleWarmup::try_freeze`].
pub(super) struct FrozenInit {
    inv_sd: Vec<f64>,
    center: Vec<f64>,
    drift_var: Vec<f64>,
    w_unit: f64,
    h_drift: f64,
}

impl ScaleWarmup {
    pub fn new(k: usize) -> Self {
        Self {
            n_rows: 0,
            w_sum: 0.0,
            q_sum: 0.0,
            q_scale: 0,
            block_len: 1,
            cur_count: 0,
            features: (0..k).map(|_| FeatureWarmup::new()).collect(),
        }
    }

    /// Upper-bound state bytes while warming for `k` features.
    pub const fn max_bytes(k: usize) -> u64 {
        64u64.saturating_add(FeatureWarmup::max_bytes().saturating_mul(k as u64))
    }

    fn current_bytes(&self) -> u64 {
        64u64.saturating_add(self.features.iter().map(FeatureWarmup::bytes).sum::<u64>())
    }

    /// Observe one positive-weight row `(x, w)`. Returns `true` if a dyadic
    /// block closed on this row (the condition check runs only at block
    /// closings, keeping total check work `O(log n)`).
    pub fn update(&mut self, x: &[f64], w: f64) -> bool {
        if !(w > 0.0 && w.is_finite()) {
            return false;
        }
        let w_new = self.w_sum + w;
        if !(w_new > 0.0 && w_new.is_finite()) {
            return false;
        }
        sqsum::add(&mut self.q_sum, &mut self.q_scale, 1.0, w);
        self.w_sum = w_new;
        self.n_rows = self.n_rows.saturating_add(1);

        for (feat, &xi) in self.features.iter_mut().zip(x) {
            feat.push(xi, w);
        }
        self.cur_count += 1;
        if self.cur_count == self.block_len {
            for feat in &mut self.features {
                feat.close_block();
            }
            self.cur_count = 0;
            return true;
        }
        false
    }

    /// Merge adjacent dyadic block pairs if we have reached [`MAX_BLOCKS`]
    /// blocks (`16 -> 8`, doubling `block_len`). Called AFTER `try_freeze` so
    /// the 16-block resolution is evaluated before coarsening.
    fn maybe_coarsen(&mut self) {
        let n_blocks = self.features.first().map_or(0, |f| f.blocks.len());
        if n_blocks >= MAX_BLOCKS {
            for feat in &mut self.features {
                feat.halve_blocks();
            }
            self.block_len = self.block_len.saturating_mul(2);
        }
    }

    /// Check whether every active feature's effective-sample-size `RMSE(ln s)`
    /// is at or below `precision`. If so, return [`FrozenInit`] ready to
    /// transition into [`ScaleState::Frozen`].
    pub fn try_freeze(&self, precision: f64) -> Option<FrozenInit> {
        let k = self.features.len();
        if k == 0 || self.cur_count != 0 {
            return None;
        }
        let b_count = self.features[0].blocks.len();
        if b_count < MIN_BLOCKS {
            return None;
        }
        let n_kish = sqsum::count(self.w_sum, self.q_sum, self.q_scale)?;
        if !(n_kish > 1.0 && n_kish.is_finite()) {
            return None;
        }

        // Effective number of weight-balanced blocks (invariant to w -> c * w).
        let mut bw_sum = 0.0_f64;
        let mut bw_q = 0.0_f64;
        let mut bw_q_scale = 0_i32;
        for blk in &self.features[0].blocks {
            bw_sum += blk.w_sum;
            sqsum::add(&mut bw_q, &mut bw_q_scale, 1.0, blk.w_sum);
        }
        let b_kish = sqsum::count(bw_sum, bw_q, bw_q_scale)?;
        if !(b_kish >= 4.0 && b_kish.is_finite()) {
            return None;
        }

        let mut inv_sd = vec![0.0_f64; k];
        let mut center = vec![0.0_f64; k];
        let mut drift_var_init = vec![0.0_f64; k];
        let mut n_bulk = 0usize;
        let mut n_sparse = 0usize;
        let mut buf: Vec<(f64, f64)> = Vec::with_capacity(MAX_BLOCKS * MAX_BLOCK_CENTROIDS);
        let mut psi_vals: Vec<(f64, f64)> = Vec::with_capacity(MAX_BLOCKS);

        for (j, feat) in self.features.iter().enumerate() {
            let (w_all, lo, hi) = collect_blocks(feat.blocks.iter(), &mut buf)?;
            let span = hi - lo;
            if !(span.is_finite() && span > 0.0) {
                // Constant feature so far: passthrough (`inv_sd = 0.0`).
                center[j] = lo;
                inv_sd[j] = 0.0;
                continue;
            }
            let q25 = MiniDigest::quantile_of_sorted(&buf, w_all, lo, hi, 0.25);
            let q50 = MiniDigest::quantile_of_sorted(&buf, w_all, lo, hi, 0.50);
            let q75 = MiniDigest::quantile_of_sorted(&buf, w_all, lo, hi, 0.75);
            let iqr_all = q75 - q25;

            if iqr_all > 0.0 && (iqr_all / C_IQR).is_finite() && (C_IQR / iqr_all).is_finite() {
                // Active bulk feature: must pass the full dyadic block-means +
                // distribution-free von Neumann + multi-scale horizon freeze test.
                n_bulk += 1;
                let s_all = iqr_all / C_IQR;
                let inv_s = 1.0 / s_all;
                if !(inv_s > 0.0 && inv_s.is_finite()) {
                    return None;
                }
                let ln_s_all = libm::log(s_all);
                let iqr_pair = MiniDigest::pairwise_diff_iqr(&buf, w_all, lo, hi);

                // 1. Weighted delete-one-block jackknife variance of `ln s`.
                psi_vals.clear();
                let mut psi_wmean = 0.0_f64;
                for drop_b in 0..b_count {
                    let share = feat.blocks[drop_b].w_sum / w_all;
                    if !(share > 0.0 && share < 1.0) {
                        return None;
                    }
                    let (w_loo, lo_loo, hi_loo) = collect_blocks(
                        feat.blocks
                            .iter()
                            .enumerate()
                            .filter(|&(idx, _)| idx != drop_b)
                            .map(|(_, blk)| blk),
                        &mut buf,
                    )?;
                    let lq25 = MiniDigest::quantile_of_sorted(&buf, w_loo, lo_loo, hi_loo, 0.25);
                    let lq75 = MiniDigest::quantile_of_sorted(&buf, w_loo, lo_loo, hi_loo, 0.75);
                    let liqr = lq75 - lq25;
                    if !(liqr > 0.0 && (liqr / C_IQR).is_finite()) {
                        return None;
                    }
                    let psi = (ln_s_all - libm::log(liqr / C_IQR)) / share;
                    if !psi.is_finite() {
                        return None;
                    }
                    psi_vals.push((share, psi));
                    psi_wmean += share * psi;
                }
                let mut sum_p2_d2 = 0.0_f64;
                for &(share, psi) in &psi_vals {
                    let d = psi - psi_wmean;
                    sum_p2_d2 += (share * d) * (share * d);
                }
                let v_jack = sum_p2_d2 * (b_kish / (b_kish - 1.0));

                // 2. Distribution-free robust lag-1 autocorrelation via
                //    consecutive differences `dx = x_t - x_{t-1}` compared to
                //    independent marginal pairs `X' - X''`, plus exact Gaussian
                //    Hermite long-run variance of `ln IQR`.
                let (lrv_var, lrv_mean) = match (feat.diffs.iqr_with_scratch(&mut buf), iqr_pair) {
                    (Some(iqr_dx), Some(iqr_p)) if iqr_dx > 0.0 && iqr_p > 0.0 => {
                        let ratio = iqr_dx / iqr_p;
                        let r1 = (1.0 - ratio * ratio).clamp(0.0, 0.9999);
                        let r1_sq = r1 * r1;
                        (
                            (1.0 + r1_sq) / (1.0 - r1_sq).max(1e-6),
                            (1.0 + r1) / (1.0 - r1).max(1e-6),
                        )
                    }
                    _ => (1.0, 1.0),
                };
                let v_ar1 = (HERMITE_PERSIST * lrv_var + HERMITE_WHITE) / n_kish;
                let bias_ar1 = 0.5 * lrv_mean / n_kish;

                // The larger of the two, so that few blocks which happen to
                // agree do not freeze the scale early.
                let v_reg = v_jack.max(v_ar1);

                // 3. Multi-scale horizon growth across 4 balanced contiguous
                //    quarters covering all `b_count` blocks.
                let mut q_w_tot = 0.0_f64;
                let mut q_ln_sum = 0.0_f64;
                for qi in 0..4 {
                    let lo_b = (qi * b_count) / 4;
                    let hi_b = ((qi + 1) * b_count) / 4;
                    let (w_q, lo_q, hi_q) =
                        collect_blocks(feat.blocks[lo_b..hi_b].iter(), &mut buf)?;
                    let qq25 = MiniDigest::quantile_of_sorted(&buf, w_q, lo_q, hi_q, 0.25);
                    let qq75 = MiniDigest::quantile_of_sorted(&buf, w_q, lo_q, hi_q, 0.75);
                    let qiqr = qq75 - qq25;
                    if !(qiqr > 0.0 && (qiqr / C_IQR).is_finite()) {
                        return None;
                    }
                    q_w_tot += w_q;
                    q_ln_sum += w_q * libm::log(qiqr / C_IQR);
                }
                let mean_q_ln_s = q_ln_sum / q_w_tot;
                let horizon_growth = (ln_s_all - mean_q_ln_s).max(0.0);

                let bias_tot = horizon_growth.max(bias_ar1);
                let rmse = (v_reg + bias_tot * bias_tot).sqrt();
                if !(rmse.is_finite() && rmse <= precision) {
                    return None;
                }
                center[j] = q50;
                inv_sd[j] = inv_s;
                drift_var_init[j] = 1.0;
            } else {
                // Sparse / rare-event feature (`iqr == 0`, `hi > lo`): compute
                // a robust fallback scale without stalling active bulk features.
                n_sparse += 1;
                center[j] = q50;
                let q05 = MiniDigest::quantile_of_sorted(&buf, w_all, lo, hi, 0.05);
                let q95 = MiniDigest::quantile_of_sorted(&buf, w_all, lo, hi, 0.95);
                let w90 = q95 - q05;
                let s_fallback = if w90 > 0.0 && (w90 / C_Q90).is_finite() {
                    w90 / C_Q90
                } else {
                    // Weighted median of `|c - q50|` over non-median centroids
                    // (immune to isolated gross outliers, exact `1.0` for `{0, 1}`).
                    let mut devs: Vec<(f64, f64)> = buf
                        .iter()
                        .filter_map(|&(c, w)| {
                            let d = (c - q50).abs();
                            (d > 0.0 && d.is_finite()).then_some((d, w))
                        })
                        .collect();
                    if devs.is_empty() {
                        0.0
                    } else {
                        devs.sort_by(|a, b| a.0.total_cmp(&b.0));
                        let w_nz: f64 = devs.iter().map(|&(_, w)| w).sum();
                        let d_lo = devs[0].0;
                        let d_hi = devs[devs.len() - 1].0;
                        MiniDigest::quantile_of_sorted(&devs, w_nz, d_lo, d_hi, 0.5)
                    }
                };
                if s_fallback > 0.0 && s_fallback.is_finite() && (1.0 / s_fallback).is_finite() {
                    inv_sd[j] = 1.0 / s_fallback;
                } else {
                    inv_sd[j] = 0.0;
                }
            }
        }

        // All-constant stream: stay `not_identified` until at least one feature
        // has usable spread.
        if n_bulk == 0 && n_sparse == 0 {
            return None;
        }
        if inv_sd.iter().all(|&v| v == 0.0) {
            return None;
        }
        // Standalone sparse-only stream (no continuous bulk feature): require
        // Kish sample size to meet the i.i.d. precision floor.
        if n_bulk == 0 && !(GAUSS_VAR_LN_IQR / n_kish).sqrt().le(&precision) {
            return None;
        }

        let w_unit = self.w_sum / (self.n_rows as f64);
        let h_drift = n_kish.max(64.0);
        Some(FrozenInit {
            inv_sd,
            center,
            drift_var: drift_var_init,
            w_unit,
            h_drift,
        })
    }

    /// Whether observing `(x, w)` would freeze the scales (non-mutating; used
    /// only on the cold clock-window `HeldCap` boundary).
    #[cold]
    pub fn would_freeze_after(&self, x: &[f64], w: f64, precision: f64) -> bool {
        let mut copy = self.clone();
        if copy.update(x, w) {
            copy.try_freeze(precision).is_some()
        } else {
            false
        }
    }

    pub fn has_shape(&self, k: usize) -> bool {
        let n_blocks = self.features.first().map_or(0, |f| f.blocks.len());
        self.features.len() == k
            && self.w_sum.is_finite()
            && self.w_sum >= 0.0
            && self.q_sum.is_finite()
            && self.q_sum >= 0.0
            && sqsum::scale_fits(self.q_scale)
            && self.block_len >= 1
            && self.cur_count < self.block_len
            && n_blocks < MAX_BLOCKS
            && self.features.iter().all(|f| f.has_shape(n_blocks))
    }
}

/// Single-slot transient cache for `(-libm::expm1(-u * LN_2 / h_drift)).clamp(0, 1)`
/// keyed by `u.to_bits()`, never serialized and ignored in `PartialEq`.
#[derive(Debug, Clone, Copy)]
pub(super) struct DriftStepCache {
    last_u_bits: u64,
    last_b: f64,
}

impl Default for DriftStepCache {
    fn default() -> Self {
        Self {
            last_u_bits: u64::MAX,
            last_b: 0.0,
        }
    }
}

impl PartialEq for DriftStepCache {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// Lifecycle of automatic per-feature kernel scaling: warming up until every
/// active feature's effective-sample-size `RMSE(ln s)` meets `scale_precision`,
/// then permanently frozen with slow post-freeze variance drift monitoring.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) enum ScaleState {
    Warming(ScaleWarmup),
    Frozen {
        /// Frozen per-feature inverse standard deviations `1 / s_j`, length `k`
        /// (`>= 0.0` and finite, `0.0` for constant features, at least one `> 0`).
        inv_sd: Vec<f64>,
        /// Frozen per-feature robust centers `q50_j`, length `k`, used to center
        /// `kernel = "poly"` and the post-freeze standardized drift tracker.
        center: Vec<f64>,
        /// Slow post-freeze EWMA mean of standardized `(x_j - center_j) * inv_sd_j`,
        /// length `k`.
        drift_mean: Vec<f64>,
        /// Slow post-freeze EWMA variance of standardized coordinates (`1.0` at
        /// freeze), length `k`.
        drift_var: Vec<f64>,
        /// Average positive row weight during warm-up (`w_sum / n_rows`), making
        /// post-freeze drift decay invariant to global weight scaling.
        w_unit: f64,
        /// Post-freeze drift tracker half-life in normalized row weights
        /// (`max(n_kish_at_freeze, 64)`).
        h_drift: f64,
        /// Whether the one-time post-freeze scale drift warning has already fired.
        #[serde(default)]
        drift_warned: bool,
        /// Transient cache of the last `(u, b)` post-freeze decay factor.
        #[serde(skip)]
        decay_cache: DriftStepCache,
    },
}

impl ScaleState {
    pub fn new(k: usize) -> Self {
        Self::Warming(ScaleWarmup::new(k))
    }

    /// Upper-bound state bytes while warming for `k` features.
    pub const fn warming_max_bytes(k: usize) -> u64 {
        ScaleWarmup::max_bytes(k)
    }

    /// State bytes once frozen for `k` features (`inv_sd`, `center`,
    /// `drift_mean`, `drift_var` + headers).
    pub const fn frozen_bytes(k: usize) -> u64 {
        128u64.saturating_add(32u64.saturating_mul(k as u64))
    }

    /// Current byte footprint of this scale state.
    pub fn current_bytes(&self) -> u64 {
        match self {
            Self::Warming(w) => w.current_bytes(),
            Self::Frozen { inv_sd, .. } => Self::frozen_bytes(inv_sd.len()),
        }
    }

    #[inline]
    pub fn is_frozen(&self) -> bool {
        matches!(self, Self::Frozen { .. })
    }

    #[inline]
    pub fn inv_sd(&self) -> Option<&[f64]> {
        match self {
            Self::Frozen { inv_sd, .. } => Some(inv_sd),
            Self::Warming(_) => None,
        }
    }

    #[inline]
    pub fn center(&self) -> Option<&[f64]> {
        match self {
            Self::Frozen { center, .. } => Some(center),
            Self::Warming(_) => None,
        }
    }

    /// Observe positive-weight row `(x, w)` while warming and freeze once the
    /// precision criterion holds for all active features. Returns `true` if
    /// frozen after this call.
    pub fn observe_and_maybe_freeze(&mut self, x: &[f64], w: f64, precision: f64) -> bool {
        match self {
            Self::Frozen { .. } => true,
            Self::Warming(m) => {
                let closed = m.update(x, w);
                if closed {
                    if let Some(init) = m.try_freeze(precision) {
                        let k = init.inv_sd.len();
                        *self = Self::Frozen {
                            inv_sd: init.inv_sd,
                            center: init.center,
                            drift_mean: vec![0.0; k],
                            drift_var: init.drift_var,
                            w_unit: init.w_unit,
                            h_drift: init.h_drift,
                            drift_warned: false,
                            decay_cache: DriftStepCache::default(),
                        };
                        return true;
                    }
                    m.maybe_coarsen();
                }
                false
            }
        }
    }

    /// Update the post-freeze slow variance tracker on a positive-weight row
    /// `(x, w)` and return a one-time [`ScaleDriftNotice`] if any active
    /// feature's variance ratio exceeds `drift_factor`.
    pub fn observe_post_freeze(
        &mut self,
        x: &[f64],
        w: f64,
        drift_factor: f64,
    ) -> Option<ScaleDriftNotice> {
        let Self::Frozen {
            inv_sd,
            center,
            drift_mean,
            drift_var,
            w_unit,
            h_drift,
            drift_warned,
            decay_cache,
        } = self
        else {
            return None;
        };
        if *drift_warned || !drift_factor.is_finite() || !(w > 0.0 && w.is_finite()) {
            return None;
        }
        let u = w / *w_unit;
        if !(u > 0.0 && u.is_finite()) {
            return None;
        }
        let u_bits = u.to_bits();
        let b = if decay_cache.last_u_bits == u_bits {
            decay_cache.last_b
        } else {
            let val = (-libm::expm1(-u * std::f64::consts::LN_2 / *h_drift)).clamp(0.0, 1.0);
            decay_cache.last_u_bits = u_bits;
            decay_cache.last_b = val;
            val
        };
        let decay = 1.0 - b;
        // Cap a single row's standardized deviation so one isolated outlier
        // cannot drag `drift_mean` or spike `drift_var`, while a sustained
        // variance shift past `drift_factor` converges cleanly past threshold.
        let cap_d = (10.0 * drift_factor).sqrt();
        // Guard `1.0 / v` behind a 4-ULP conservative threshold so in-range
        // variances skip division while boundary checks remain bit-identical.
        let inv_drift_guard = (1.0 / drift_factor) * (1.0 + 4.0 * f64::EPSILON);

        let mut first_feature = None;
        let mut n_drifted = 0usize;
        let mut max_ratio = 1.0_f64;

        for j in 0..inv_sd.len() {
            let inv = inv_sd[j];
            if inv == 0.0 || drift_var[j] <= 0.0 {
                continue;
            }
            let z = (x[j] - center[j]) * inv;
            if !z.is_finite() {
                continue;
            }
            let d = (z - drift_mean[j]).clamp(-cap_d, cap_d);
            drift_mean[j] += b * d;
            let v_new = decay * drift_var[j] + b * decay * (d * d);
            if v_new.is_finite() && v_new >= 0.0 {
                drift_var[j] = v_new;
            }
            let v = drift_var[j];
            if v > drift_factor || v <= inv_drift_guard {
                let ratio = if v >= 1.0 {
                    v
                } else if v > 0.0 {
                    1.0 / v
                } else {
                    f64::INFINITY
                };
                if ratio > drift_factor {
                    if first_feature.is_none() {
                        first_feature = Some(j);
                    }
                    n_drifted += 1;
                    if ratio > max_ratio {
                        max_ratio = ratio;
                    }
                }
            }
        }

        if let Some(first) = first_feature {
            *drift_warned = true;
            Some(ScaleDriftNotice {
                first_feature: first,
                n_features_drifted: n_drifted,
                max_ratio,
                threshold: drift_factor,
            })
        } else {
            None
        }
    }

    /// Bring a loaded state's sketches within their bounds, which releases to
    /// 2.2.0 could save them past ([`MiniDigest::cut_loaded`]).
    pub fn cut_loaded(&mut self) {
        if let Self::Warming(m) = self {
            for f in &mut m.features {
                f.cut_loaded();
            }
        }
    }

    pub fn has_shape(&self, k: usize) -> bool {
        match self {
            Self::Warming(m) => m.has_shape(k),
            Self::Frozen {
                inv_sd,
                center,
                drift_mean,
                drift_var,
                w_unit,
                h_drift,
                ..
            } => {
                inv_sd.len() == k
                    && center.len() == k
                    && drift_mean.len() == k
                    && drift_var.len() == k
                    && inv_sd.iter().all(|v| v.is_finite() && *v >= 0.0)
                    && inv_sd.iter().any(|&v| v > 0.0)
                    && center.iter().all(|v| v.is_finite())
                    && drift_mean.iter().all(|v| v.is_finite())
                    && drift_var.iter().all(|v| v.is_finite() && *v >= 0.0)
                    && w_unit.is_finite()
                    && *w_unit > 0.0
                    && h_drift.is_finite()
                    && *h_drift >= 1.0
            }
        }
    }
}

#[cfg(test)]
#[path = "scale_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "scale_ab_tests.rs"]
mod ab_tests;
#[cfg(test)]
#[path = "damaged_sketch_tests.rs"]
mod damaged_sketch_tests;
