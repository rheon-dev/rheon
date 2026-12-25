//! Streaming Half-Space Trees anomaly detector (Tan, Ting and Liu 2011), in the
//! padded mass-profile formulation matching `river.anomaly.HalfSpaceTrees`.
//!
//! ## Construction
//!
//! Each of `n_trees` complete binary trees of height `height` (`2^(h+1) - 1`
//! nodes, `2^h - 1` internal) is built once from Philox4x64-10 lane 2 (`n = 0`)
//! in pre-order (root, left subtree, right subtree), using two uniforms per
//! internal node over the node's feature box `[a_i, b_i]`:
//!
//! ```text
//! feature  q = bisect_right(cumsum(b_i - a_i), u1 * total)
//! split    lo = a_q + 0.15 * (b_q - a_q),   hi = b_q - 0.15 * (b_q - a_q)
//!          s  = lo + (hi - lo) * u2
//! ```
//!
//! When every feature carries explicit `limits`, trees are built immediately on
//! those raw boxes, matching `river.anomaly.HalfSpaceTrees` bit-for-bit on
//! shared uniforms. When any feature leaves its limit `None`, the model learns
//! that feature's `(min, max)` bounds from the withheld first window, expands
//! the workspace symmetrically by half the observed span
//! (`[min - 0.5 * span, max + 0.5 * span]`, placing the observed range in the
//! middle half `[0.25, 0.75]` so splits cover both interior structure and
//! exterior departures, with a scale-equivariant box around constant features
//! where `min == max`), builds the trees on the unit hypercube `[0, 1]^k` when
//! the first window closes and maps each split linearly onto each feature's
//! resolved `(lo, hi)` (giving per-feature shift and positive-scale
//! equivariance), and replays the bounded first-window buffer into `r` before
//! freeing it. Where the window held more rows than the buffer, the buffered
//! sample is scaled to the weight learned, which is each tree's root mass.
//!
//! The learned box is read from the buffer's weighted 5% and 95% quantiles,
//! so the first window closes only once its rows identify both: Kish's size
//! `n = (Σw)²/Σw²` of the rows buffered puts each mark within the plotting
//! positions of the smallest and largest row, `1/(n+1) <= p <= n/(n+1)`
//! (`n >= 19` at equal weights), or the buffer is at its cap, whose rows are
//! then all the box can be read from. Until then the clock form's first
//! period stays open past its span, its rows withheld as the warm-up: a
//! first period of two rows froze a box from them for good, and ROC-AUC on
//! standard normal rows with 2% uniform anomalies fell from 0.952 to 0.757
//! (20 seeds). The rows form closes at `window_rows` rows, the count its
//! user set, so on the row clock the two swap alike from a `window_rows`
//! of 19 rows of equal weight. Explicit `limits` learn no box.
//!
//! Because construction depends solely on `(seed, group_hash, slot, limits,
//! n_trees, height)` via pure IEEE arithmetic and integer comparisons, the
//! splits are not stored in serialized state and are rebuilt bit-identically on
//! restore on every OS.
//!
//! ## Learning and scoring
//!
//! On each learned row (`w > 0`), `l_mass += w` along the row's root-to-leaf
//! path (`x_q < s` goes left, else right) in every tree. After `window_rows`
//! learned rows, the tumbling window pivots: `r_mass = l_mass`, `l_mass = 0`.
//!
//! ## The swap on the clock
//!
//! With `window_clock = P` (clock units) in place of `window_rows`, the
//! profile swaps by the clock. The period starts at the first learned row's
//! stamp `t0`. A row stamped `t` finds the period closed when `t` is at least
//! `P` past `t0` ([`Stamp::cmp_span`] on the exact stamps: a row exactly `P`
//! on has left it, the right edge every window reads). That row is read
//! against, and learned into, the profile after the swap: `r_mass = l_mass`,
//! `l_mass = 0`, and its own stamp starts the next period. Each period is
//! therefore closed by a learned row, so the working profile is never empty
//! when it swaps, and a gap of several periods is one swap: the reference is
//! the last non-empty period and the new period starts at the row after the
//! gap. A row of weight 0 counts in no clock: it is read at the profile its
//! stamp finds, and neither starts a period nor closes one. On the row clock
//! (one unit a row) `P = window_rows` swaps on the same row the rows form
//! does, to the bit.
//!
//! Before the row is learned (out of sample), during the first tumbling window
//! (`r_mass` empty) or while the reference's weight is under `min_weight`,
//! the score is `NaN` (withheld). Otherwise, with
//! `ref_mass = r_mass[tree 0, root]` (equal to `window_rows` at unit
//! weights, and weight-scale invariant under arbitrary positive weights):
//!
//! ```text
//! per tree from root (depth 0):
//!     S += r_node * 2^depth
//!     stop if r_node < 0.1 * ref_mass; else descend to depth height
//! score = 1 - (sum_trees S) / (n_trees * ref_mass * (2^(height + 1) - 1))
//! ```
//!
//! Higher scores (near 1) indicate anomalies; lower scores (near 0) indicate
//! dense regions.
//!
//! ## The weight a row reports
//!
//! `n_eff` (emitted as `weight_sum`) and the `min_weight` floor read the
//! weight of the profile the row is scored against, `ref_mass` (on the row
//! that finds a clock period closed, the profile it swaps in), and in the
//! first window the weight learned so far: the score is read from the
//! reference alone, so the weight of every row since the start said
//! nothing of it. A clock period that held one row scored the rows after
//! it against that row at a `weight_sum` past 600, which no floor could
//! withhold.

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::Stamp;
use crate::clock_span::{Place, span_reached};
use crate::model::{ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::philox::{DrawStream, LANE_HST_BUILD, LaneReader};

/// Default per-group state cap for [`HalfSpaceTrees`]: every model's
/// default, 256 KiB, which the default forest (10 trees of height 8, 81,785
/// bytes) is well within; a taller forest names its cap as any model does
/// (review 584 M20-18: 2 MiB let a height of 12 pass unasked).
pub const HST_MAX_STATE_BYTES: u64 = crate::clock_span::DEFAULT_STATE_BYTES;
/// The tallest tree a count can describe: `2^(h + 1)` nodes of 16 bytes
/// each must fit a 64-bit count of bytes, and the node count a shift of a
/// `usize`. It was 16, a memory bound below the byte cap, which every
/// forest is held to whether or not a cap is written (256 KiB by default,
/// which a height of 13 at one tree passes): so the cap alone bounds the
/// height, and a written `max_state_bytes` raises it (PLAN 700).
pub const HST_MAX_HEIGHT: usize = 58;

const PADDING: f64 = 0.15;

/// Configuration for [`HalfSpaceTrees`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HalfSpaceTreesCfg {
    pub n_features: usize,
    pub n_trees: usize,
    pub height: usize,
    /// Number of positive-weight learned rows per tumbling mass window.
    /// Exactly one of `window_rows` and `window_clock` is set.
    pub window_rows: Option<usize>,
    /// Optional `(lo, hi)` bounds per feature (`lo < hi`, finite). `None`
    /// learns that feature's bounds from the withheld first tumbling window.
    pub limits: Vec<Option<(f64, f64)>>,
    pub min_weight: f64,
    pub seed: u64,
    #[serde(default)]
    pub group_hash: u64,
    #[serde(default)]
    pub slot: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
    /// The swap period on the clock, in clock units (the module docs), in
    /// place of `window_rows`. Written only when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_clock: Option<f64>,
}

impl HalfSpaceTreesCfg {
    #[inline]
    pub fn n_internal(&self) -> usize {
        (1usize << self.height) - 1
    }

    #[inline]
    pub fn n_nodes(&self) -> usize {
        (1usize << (self.height + 1)) - 1
    }

    /// Whether any feature learns its limits from the withheld first window.
    #[inline]
    pub fn has_learned_limits(&self) -> bool {
        self.limits.iter().any(Option::is_none)
    }

    #[inline]
    fn warm_row_bytes(&self) -> u64 {
        (self.n_features as u64).saturating_add(1).saturating_mul(8)
    }

    /// Checked per-group serialized state bytes (mass arrays + counters + `2k`
    /// learned limits when learning limits; splits are rebuilt deterministically
    /// from seed on restore), returning `None` on 64-bit integer overflow.
    pub fn checked_state_bytes(&self) -> Option<u64> {
        if self.height > HST_MAX_HEIGHT {
            return None;
        }
        let n_nodes = (1u64 << (self.height + 1)) - 1;
        let learned = if self.has_learned_limits() {
            (self.n_features as u64).checked_mul(16)?
        } else {
            0
        };
        (self.n_trees as u64)
            .checked_mul(n_nodes)?
            .checked_mul(16)?
            .checked_add(25)?
            .checked_add(if self.window_clock.is_some() { 64 } else { 0 })?
            .checked_add(learned)
    }

    /// Fixed per-group serialized state bytes (mass arrays + counters + `2k`
    /// learned limits when learning limits; splits are rebuilt deterministically
    /// from seed on restore).
    pub fn state_bytes(&self) -> u64 {
        self.checked_state_bytes().unwrap_or(u64::MAX)
    }

    /// Maximum number of first-window rows held in the temporary warm-up buffer
    /// while learning limits, staying strictly within [`Self::cap_bytes`].
    fn warm_row_cap(&self) -> usize {
        let cap = self.cap_bytes();
        if cap == 0 {
            return usize::MAX;
        }
        let row_bytes = self.warm_row_bytes();
        if row_bytes == 0 {
            return usize::MAX;
        }
        let avail = cap.saturating_sub(self.state_bytes());
        (avail / row_bytes).min(usize::MAX as u64) as usize
    }

    pub fn cap_bytes(&self) -> u64 {
        self.max_state_bytes.unwrap_or(HST_MAX_STATE_BYTES)
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        if self.n_features == 0 {
            no.refuse(
                "half_space_trees: the model needs at least one feature, but it has none. Name \
                 at least one column in features.",
            );
        }
        if self.n_trees == 0 {
            no.refuse(
                "half_space_trees: n_trees must be at least 1, but it is 0. Set n_trees to a \
                 positive integer, such as the default 10.",
            );
        }
        if self.height == 0 || self.height > HST_MAX_HEIGHT {
            no.refuse(format!(
                "half_space_trees: height must be from 1 to {HST_MAX_HEIGHT}, but it is {}. Set \
                 height to a positive integer in that range, such as the default 8.",
                self.height
            ));
        }
        if self.window_rows == Some(0) {
            no.refuse(
                "half_space_trees: window_rows must be at least 1, but it is 0. Set window_rows \
                 to the number of learned rows per tumbling mass window, such as the default 250.",
            );
        }
        if let Some(d) = self.window_clock
            && !(d.is_finite() && d > 0.0)
        {
            no.refuse(format!(
                "half_space_trees: window_size must be finite and above 0, but it is {d}. Give \
                 the span of clock units each tumbling mass window covers, or leave it out."
            ));
        }
        if self.window_rows.is_some() && self.window_clock.is_some() {
            no.refuse(
                "half_space_trees: window_rows and window_size each say when the mass windows \
                 swap, and only one can. Give window_rows or window_size, not both.",
            );
        }
        if self.window_rows.is_none() && self.window_clock.is_none() {
            no.refuse(
                "half_space_trees: neither window_rows nor window_size says when the mass \
                 windows swap. Give window_rows (a number of learned rows) or window_size (a \
                 span of the clock).",
            );
        }
        if self.limits.len() != self.n_features {
            no.refuse(format!(
                "half_space_trees: limits must hold one (lo, hi) pair per feature ({}), but it \
                 holds {}. Pass one (lo, hi) pair for each feature.",
                self.n_features,
                self.limits.len()
            ));
        } else {
            for (i, lim) in self.limits.iter().enumerate() {
                if let Some((lo, hi)) = *lim
                    && !(lo.is_finite() && hi.is_finite() && lo < hi)
                {
                    no.refuse(format!(
                        "half_space_trees: limits for feature {i} must be finite with lo < hi, \
                         but it is ({lo}, {hi}). Set finite bounds with lower strictly below upper."
                    ));
                    break;
                }
            }
        }
        no.take(crate::model::check_min_weight(
            "half_space_trees",
            self.min_weight,
        ));
        no.take(crate::clock_span::check_max_state_bytes(
            "half_space_trees",
            self.max_state_bytes,
        ));
        if self.n_trees > 0 && self.height >= 1 && self.height <= HST_MAX_HEIGHT {
            let cap = self.cap_bytes();
            let checked = self.checked_state_bytes().and_then(|sb| {
                if self.has_learned_limits() {
                    sb.checked_add(self.warm_row_bytes())
                } else {
                    Some(sb)
                }
            });
            match checked {
                None => {
                    no.refuse(format!(
                        "half_space_trees: state for {} trees of height {} overflows a 64-bit \
                         byte count. Lower n_trees or height.",
                        self.n_trees, self.height
                    ));
                }
                Some(bytes) if cap > 0 && bytes > cap => {
                    no.refuse(format!(
                        "half_space_trees: state holds {bytes} bytes for {} trees of height {}, \
                         past {cap_w0}. Lower n_trees or height, or {}.",
                        self.n_trees,
                        self.height,
                        crate::cap_words::raise_at_least_clause(bytes),
                        cap_w0 = crate::cap_words::cap_of(cap)
                    ));
                }
                Some(_) => {}
            }
        }
        no.finish()
    }
}

fn bisect_right(cum: &[f64], target: f64) -> usize {
    let mut lo = 0usize;
    let mut hi = cum.len().saturating_sub(1);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if target < cum[mid] {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

fn build_node<F: FnMut() -> f64>(
    feature: &mut [u32],
    split: &mut [f64],
    cum: &mut [f64],
    lim: &mut [(f64, f64)],
    i: usize,
    rem_height: usize,
    uniform: &mut F,
) {
    if rem_height == 0 {
        return;
    }
    let mut acc = 0.0;
    for (c, &(a, b)) in cum.iter_mut().zip(lim.iter()) {
        acc += b - a;
        *c = acc;
    }
    let total = acc;
    let u1 = uniform();
    let q = bisect_right(cum, u1 * total);
    let (a, b) = lim[q];
    let lo = a + PADDING * (b - a);
    let hi = b - PADDING * (b - a);
    let s = lo + (hi - lo) * uniform();
    feature[i] = q as u32;
    split[i] = s;
    lim[q] = (a, s);
    build_node(feature, split, cum, lim, 2 * i + 1, rem_height - 1, uniform);
    lim[q] = (s, b);
    build_node(feature, split, cum, lim, 2 * i + 2, rem_height - 1, uniform);
    lim[q] = (a, b);
}

/// Expand a learned `(lo, hi)` first-window range into a non-degenerate
/// workspace interval with `lo < hi`.
///
/// For a non-constant feature (`lo < hi`), expands symmetrically by half the
/// observed span (`[lo - 0.5 * span, hi + 0.5 * span]`, placing the observed
/// support in the middle half `[0.25, 0.75]` of the workspace so splits
/// partition both interior multimodal structure and exterior tail departures
/// while preserving exact per-feature shift and positive-scale equivariance).
/// For a constant feature (`lo == hi`), centers a scale-equivariant symmetric
/// box around that value without NaN or Inf.
fn nondegenerate_bounds(lo: f64, hi: f64) -> (f64, f64) {
    if lo < hi {
        let span = hi - lo;
        if span.is_finite() {
            let pad = 0.5 * span;
            let a = lo - pad;
            let b = hi + pad;
            if a.is_finite() && b.is_finite() && a < b {
                return (a, b);
            }
        }
        return (lo, hi);
    }
    let half = if lo != 0.0 { 0.5 * lo.abs() } else { 0.5 };
    let a = lo - half;
    let b = lo + half;
    if a.is_finite() && b.is_finite() && a < b {
        (a, b)
    } else if lo > 0.0 {
        (0.5 * lo, lo)
    } else if lo < 0.0 {
        (lo, 0.5 * lo)
    } else {
        (-0.5, 0.5)
    }
}

/// Lower and upper weighted quantiles for learned first-window feature bounds,
/// offset symmetrically by `1e-9` so exact integer ties (such as `5%` of 200
/// rows) exclude 5% contamination on both tails and stay invariant under
/// non-dyadic constant weight scaling (e.g. `c = 0.1`).
const LEARNED_Q_LO: f64 = 0.05 + 1.0e-9;
const LEARNED_Q_HI: f64 = 0.95 - 1.0e-9;

/// The two marks the learned box is read from, `q05` and `q95`, before
/// their tie-breaking offsets: the first clock period stays open until the
/// rows buffered identify both ([`HalfSpaceTrees::first_marks_identified`]).
const LEARNED_MARKS: [f64; 2] = [0.05, 0.95];

#[cfg(test)]
thread_local! {
    /// The boxes this thread has read on weights scaled by the largest,
    /// their sum being past the doubles.
    static SCALED_BOXES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Kish's size `(Σw)²/Σw²` of the rows in a first-window buffer: the rows
/// of equal weight its weighted quantiles are worth; 0 with none.
fn warm_kish(warm_buf: &[f64], stride: usize) -> f64 {
    let (mut w, mut q) = (0.0, 0.0);
    for row in warm_buf.chunks_exact(stride) {
        let v = row[stride - 1];
        w += v;
        q += v * v;
    }
    if q > 0.0 && w.is_finite() && q.is_finite() {
        w * (w / q)
    } else {
        0.0
    }
}

/// Half-width multiplier on `(q95 - q05)` for learned first-window workspaces:
/// `centre = (q05 + q95) / 2`, `half_width = 1.7 * (q95 - q05)` (on 250
/// Gaussian rows this spans roughly `±5.6 sd`, matching the clean min/max
/// workspace while holding a 5% breakdown point against gross early outliers).
const LEARNED_HALF_WIDTH_MULT: f64 = 1.7;

/// Minimum share of first-window weight outside explicit `limits` before the
/// one-time out-of-range notice fires (matches the mass-limit threshold `10%`,
/// so isolated anomalies never trigger a spurious notice).
const EXPLICIT_OOB_SHARE_THRESHOLD: f64 = 0.10;

/// Compute robust shift- and scale-equivariant workspace bounds from the
/// buffered first window's weighted 5th and 95th quantiles for feature `feat`,
/// returning `None` when fewer than 2 rows exist or `q95 <= q05`.
fn weighted_quantile_bounds(
    warm_buf: &[f64],
    stride: usize,
    feat: usize,
    pairs: &mut Vec<(f64, f64)>,
) -> Option<(f64, f64)> {
    pairs.clear();
    let w_idx = stride - 1;
    for row in warm_buf.chunks_exact(stride) {
        let x = row[feat];
        let w = row[w_idx];
        if x.is_finite() && w.is_finite() && w > 0.0 {
            pairs.push((x, w));
        }
    }
    if pairs.len() < 2 {
        return None;
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut total_w = 0.0;
    for &(_, w) in pairs.iter() {
        total_w += w;
    }
    let weight_scale = if total_w > 0.0 && total_w.is_finite() {
        1.0
    } else {
        let max_w = pairs.iter().map(|&(_, w)| w).fold(0.0_f64, f64::max);
        if !(max_w > 0.0 && max_w.is_finite()) {
            return None;
        }
        #[cfg(test)]
        SCALED_BOXES.with(|n| n.set(n.get() + 1));
        let inv = 1.0 / max_w;
        total_w = 0.0;
        for &(_, w) in pairs.iter() {
            total_w += w * inv;
        }
        if !(total_w > 0.0 && total_w.is_finite()) {
            return None;
        }
        inv
    };
    let target_lo = LEARNED_Q_LO * total_w;
    let target_hi = LEARNED_Q_HI * total_w;
    let mut acc = 0.0;
    let mut q05: Option<f64> = None;
    let mut q95 = pairs.last().unwrap().0;
    for &(x, w) in pairs.iter() {
        acc += w * weight_scale;
        if q05.is_none() && acc >= target_lo {
            q05 = Some(x);
        }
        if acc >= target_hi {
            q95 = x;
            break;
        }
    }
    let q05 = q05?;
    if !(q05.is_finite() && q95.is_finite() && q95 > q05) {
        return None;
    }
    let centre = 0.5 * q05 + 0.5 * q95;
    let span = q95 - q05;
    if centre.is_finite() && span.is_finite() {
        let half = LEARNED_HALF_WIDTH_MULT * span;
        let a = centre - half;
        let b = centre + half;
        if a.is_finite() && b.is_finite() && a < b {
            return Some((a, b));
        }
    }
    Some((q05, q95))
}

fn finalize_bounds(
    cfg: &HalfSpaceTreesCfg,
    raw: &[(f64, f64)],
    warm_buf: &[f64],
) -> Vec<(f64, f64)> {
    let stride = cfg.n_features + 1;
    let mut pairs = Vec::with_capacity(warm_buf.len() / stride);
    cfg.limits
        .iter()
        .zip(raw.iter())
        .enumerate()
        .map(|(j, (&explicit, &(lo, hi)))| match explicit {
            Some(b) => b,
            None => weighted_quantile_bounds(warm_buf, stride, j, &mut pairs)
                .unwrap_or_else(|| nondegenerate_bounds(lo, hi)),
        })
        .collect()
}

fn build_trees_on<F: FnMut() -> f64>(
    cfg: &HalfSpaceTreesCfg,
    init_limits: &[(f64, f64)],
    mut uniform: F,
) -> Result<(Vec<u32>, Vec<f64>), String> {
    let n_int = cfg.n_internal();
    let total_int = cfg.n_trees.checked_mul(n_int).ok_or_else(|| {
        "half_space_trees: split table size overflows addressable memory. Lower n_trees or height."
            .to_string()
    })?;
    let mut feature = crate::cap_words::try_vec_zeroed("half_space_trees", total_int, 0u32)?;
    let mut split = crate::cap_words::try_vec_zeroed("half_space_trees", total_int, 0.0)?;
    let mut cum = crate::cap_words::try_vec_zeroed("half_space_trees", cfg.n_features, 0.0)?;
    let mut lim = init_limits.to_vec();
    for t in 0..cfg.n_trees {
        let base = t * n_int;
        build_node(
            &mut feature[base..base + n_int],
            &mut split[base..base + n_int],
            &mut cum,
            &mut lim,
            0,
            cfg.height,
            &mut uniform,
        );
    }
    Ok((feature, split))
}

#[cfg(test)]
fn build_trees_from<F: FnMut() -> f64>(
    cfg: &HalfSpaceTreesCfg,
    uniform: F,
) -> (Vec<u32>, Vec<f64>) {
    let raw: Vec<(f64, f64)> = cfg
        .limits
        .iter()
        .map(|l| l.expect("explicit limits"))
        .collect();
    build_trees_on(cfg, &raw, uniform).expect("test HST fits in memory")
}

/// Build trees directly on explicit feature boxes, matching
/// `river.anomaly.HalfSpaceTrees` to the bit.
fn build_trees_explicit(cfg: &HalfSpaceTreesCfg) -> Result<(Vec<u32>, Vec<f64>), String> {
    let raw: Vec<(f64, f64)> = cfg
        .limits
        .iter()
        .map(|l| l.expect("explicit limits"))
        .collect();
    let stream = DrawStream::new(cfg.seed, cfg.group_hash, cfg.slot);
    let mut reader: LaneReader = stream.reader(LANE_HST_BUILD, 0, 0);
    build_trees_on(cfg, &raw, || reader.next_u01())
}

/// Build trees on the unit hypercube `[0, 1]^k` and map each split threshold
/// linearly onto `bounds[q]`, preserving per-feature shift and positive-scale
/// equivariance across arbitrary feature scales.
fn build_trees_normalized(
    cfg: &HalfSpaceTreesCfg,
    bounds: &[(f64, f64)],
) -> Result<(Vec<u32>, Vec<f64>), String> {
    let unit = vec![(0.0, 1.0); cfg.n_features];
    let stream = DrawStream::new(cfg.seed, cfg.group_hash, cfg.slot);
    let mut reader: LaneReader = stream.reader(LANE_HST_BUILD, 0, 0);
    let (feature, mut split) = build_trees_on(cfg, &unit, || reader.next_u01())?;
    for (&feat, s) in feature.iter().zip(split.iter_mut()) {
        let (lo, hi) = bounds[feat as usize];
        let span = hi - lo;
        *s = if span.is_finite() {
            lo + (*s) * span
        } else {
            let half_lo = 0.5 * lo;
            let half_hi = 0.5 * hi;
            2.0 * (half_lo + (*s) * (half_hi - half_lo))
        };
    }
    Ok((feature, split))
}

#[inline]
fn child_in(feature: &[u32], split: &[f64], t_int: usize, i: usize, x: &[f64]) -> usize {
    let feat = feature[t_int + i] as usize;
    if x[feat] < split[t_int + i] {
        2 * i + 1
    } else {
        2 * i + 2
    }
}

fn insert_mass(
    cfg: &HalfSpaceTreesCfg,
    feature: &[u32],
    split: &[f64],
    mass: &mut [f64],
    x: &[f64],
    weight: f64,
) {
    let n_int = cfg.n_internal();
    let n_nodes = cfg.n_nodes();
    let h = cfg.height;
    for t in 0..cfg.n_trees {
        let t_int = t * n_int;
        let t_all = t * n_nodes;
        let mut i = 0usize;
        for _ in 0..h {
            mass[t_all + i] += weight;
            i = child_in(feature, split, t_int, i, x);
        }
        mass[t_all + i] += weight;
    }
}

/// The first window's profile from its buffered rows: their mass as it is
/// where the buffer holds every row, or scaled to the weight learned `w_sum`
/// where it is a sample of them. The scaled weights sum to `w_sum` only to
/// rounding, so each tree's root, the weight `min_weight` is held to and
/// `n_eff` reports, is set to it.
fn replay_warm_buf(
    cfg: &HalfSpaceTreesCfg,
    feature: &[u32],
    split: &[f64],
    warm_buf: &[f64],
    n_learned: u64,
    w_sum: f64,
    r: &mut [f64],
) {
    let stride = cfg.n_features + 1;
    let n_rows = warm_buf.len() / stride;
    let scale = if (n_rows as u64) < n_learned {
        let sample_w: f64 = warm_buf
            .chunks_exact(stride)
            .map(|row| row[cfg.n_features])
            .sum();
        if sample_w > 0.0 && sample_w.is_finite() {
            w_sum / sample_w
        } else {
            1.0
        }
    } else {
        1.0
    };
    for row in warm_buf.chunks_exact(stride) {
        let x = &row[..cfg.n_features];
        let w = row[cfg.n_features] * scale;
        insert_mass(cfg, feature, split, r, x, w);
    }
    // Unsampled, the root is `w_sum` already: the same sum in the same order.
    for tree in r.chunks_exact_mut(cfg.n_nodes()) {
        tree[0] = w_sum;
    }
}

/// The clock form's state: where the model stands on the clock, and the
/// stamp of the row that started the working period.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct SwapClock {
    place: Place,
    /// The stamp that started the working period: the first learned row's,
    /// then each row that closed a period. `None` until a row is learned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    start: Option<Stamp>,
}

/// Observed out-of-range extremes and cumulative weight for one feature with
/// explicit `limits` during the first tumbling window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct ExplicitOob {
    feat: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    below: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    above: Option<f64>,
    /// Cumulative first-window weight of rows outside this feature's explicit limits.
    #[serde(default)]
    oob_weight: f64,
}

/// Summary of explicit `limits` exceeded during the first tumbling window,
/// drained once by the bank ([`HalfSpaceTrees::take_limits_notice`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LimitsOutOfRange {
    /// First violating feature's index (`0..n_features`).
    pub first_feature: usize,
    /// Configured `(lo, hi)` bounds of `first_feature`.
    pub configured: (f64, f64),
    /// Lowest observed first-window value below `configured.0`, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub below: Option<f64>,
    /// Highest observed first-window value above `configured.1`, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub above: Option<f64>,
    /// Total count of explicit-limit features whose out-of-range weight share
    /// exceeded the notice threshold.
    pub n_features_out: usize,
    /// Share of first-window weight outside `configured` for `first_feature`
    /// (in `(0, 1]`).
    #[serde(default)]
    pub oob_share: f64,
}

/// Cached period-0 forest and reference profile computed lazily when a
/// read-only (`predict` / zero-weight) row inspects a learned-limits model
/// after the first clock window has elapsed but before a positive-weight row
/// closes it.
#[derive(Debug, Clone)]
struct PendingLearned {
    bounds: Vec<(f64, f64)>,
    feature: Vec<u32>,
    split: Vec<f64>,
    r: Vec<f64>,
}

/// Transient wrapper around `OnceLock<PendingLearned>` skipped on
/// serialization and ignored by `PartialEq` so read-only caching leaves
/// saved state and logical equality untouched.
#[derive(Debug, Default)]
struct PendingLearnedCache(OnceLock<PendingLearned>);

impl Clone for PendingLearnedCache {
    fn clone(&self) -> Self {
        Self(OnceLock::new())
    }
}

impl PartialEq for PendingLearnedCache {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl PendingLearnedCache {
    #[inline]
    fn clear(&mut self) {
        let _ = self.0.take();
    }

    #[inline]
    fn take(&mut self) -> Option<PendingLearned> {
        self.0.take()
    }
}

/// Streaming Half-Space Trees anomaly detector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HalfSpaceTrees {
    cfg: HalfSpaceTreesCfg,
    /// Latest tumbling window mass per tree and node (`n_trees * n_nodes`).
    l: Vec<f64>,
    /// Reference tumbling window mass per tree and node (`n_trees * n_nodes`).
    r: Vec<f64>,
    /// Learned rows accumulated in the current window (`0..window_rows`); 0
    /// under `window_clock`.
    counter: usize,
    /// Total positive-weight learned rows.
    n_learned: u64,
    /// Total accumulated weight: the first window's `n_eff`, the scale its
    /// sampled buffer is replayed at, and the share its out-of-range notice
    /// reads. After the first window `n_eff` is the reference's root mass.
    w_sum: f64,
    /// True until the first tumbling window pivots into `r`.
    first_window: bool,
    /// Split feature per internal node (rebuilt deterministically on restore).
    #[serde(skip)]
    feature: Vec<u32>,
    /// Split threshold per internal node (rebuilt deterministically on restore).
    #[serde(skip)]
    split: Vec<f64>,
    /// The swap period's clock, under `window_clock`; written only then.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    clock: Option<SwapClock>,
    /// Per-feature bounds learned from the first window (running `(min, max)`
    /// while `first_window`, finalized `(lo, hi)` with `lo < hi` afterward).
    /// Omitted when every feature carries explicit `limits`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    learned_limits: Option<Vec<(f64, f64)>>,
    /// Temporary flat `[x_0..x_{k-1}, w, ...]` first-window buffer held only
    /// while `first_window && cfg.has_learned_limits()`, bounded within
    /// `max_state_bytes` and freed when the first window closes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    warm_buf: Vec<f64>,
    /// Explicit-limit features that exceeded their configured `(lo, hi)` during
    /// the first window; empty while in range and cleared once the first window
    /// closes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    explicit_oob: Vec<ExplicitOob>,
    /// One-time report raised when the first window closes with explicit limits
    /// exceeded; drained by [`Self::take_limits_notice`] and omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pending_oob: Option<LimitsOutOfRange>,
    /// Transient cache for read-only scoring after period 0 closes under
    /// `window_clock` with learned limits (not serialized; cleared on mutation).
    #[serde(skip)]
    pending_learned: PendingLearnedCache,
}

impl HalfSpaceTrees {
    pub fn new(cfg: HalfSpaceTreesCfg) -> Result<Self, String> {
        cfg.validate()?;
        let n_all = cfg.n_trees.checked_mul(cfg.n_nodes()).ok_or_else(|| {
            "half_space_trees: node count overflows addressable memory. Lower n_trees or height."
                .to_string()
        })?;
        // Fallibly reserve mass and split buffers before filling so an
        // unallocatable height/n_trees returns a clean refusal instead of
        // aborting with OOM (CAP-01, CAP-02).
        let l = crate::cap_words::try_vec_zeroed("half_space_trees", n_all, 0.0)?;
        let r = crate::cap_words::try_vec_zeroed("half_space_trees", n_all, 0.0)?;
        let (feature, split) = if cfg.has_learned_limits() {
            (Vec::new(), Vec::new())
        } else {
            build_trees_explicit(&cfg)?
        };
        Ok(Self {
            l,
            r,
            counter: 0,
            n_learned: 0,
            w_sum: 0.0,
            first_window: true,
            feature,
            split,
            clock: cfg.window_clock.map(|_| SwapClock::default()),
            learned_limits: None,
            warm_buf: Vec::new(),
            explicit_oob: Vec::new(),
            pending_oob: None,
            pending_learned: PendingLearnedCache::default(),
            cfg,
        })
    }

    pub fn cfg(&self) -> &HalfSpaceTreesCfg {
        &self.cfg
    }

    /// Learned (or mixed explicit/learned) feature bounds, `Some` once at least
    /// one positive-weight row has been seen under learned limits.
    pub fn learned_limits(&self) -> Option<&[(f64, f64)]> {
        self.learned_limits.as_deref()
    }

    /// Drain the one-time notice raised when the first window closed with
    /// feature values outside explicit `limits`.
    pub fn take_limits_notice(&mut self) -> Option<LimitsOutOfRange> {
        self.pending_oob.take()
    }

    /// True during the first tumbling window, before any reference profile
    /// exists (`withheld_reason = "below_warm_rows"`).
    #[inline]
    pub fn warming(&self) -> bool {
        self.first_window
    }

    /// The weight of the profile the next row is read against, the
    /// reference's root mass (hard rule 8; `reference_weight`), and
    /// in the first window the weight learned. Not the weight of every row
    /// since the start: the score is read from the reference alone, and a
    /// reference of one row scored 249 rows at a `weight_sum` past 600.
    ///
    /// After a stamp is handed for the next row, the profile that stamp
    /// finds: the working one, where it closes the period.
    pub fn n_eff(&self) -> f64 {
        let handed = self.clock.as_ref().and_then(|c| c.place.handed());
        self.reference_weight(handed.is_some_and(|n| self.swap_due(n)))
    }

    /// The place of the last row stepped, once a stamp was handed: where a
    /// caller that stamps its rows resumes from a restored state.
    pub fn last_stamp(&self) -> Option<Stamp> {
        self.clock.as_ref().and_then(|c| c.place.last())
    }

    fn read_at(&self, x: &[f64], now: Option<Stamp>) -> Step {
        let swapped = now.is_some_and(|n| self.swap_due(n));
        Step {
            withheld: crate::Reason::None,
            target_n_eff: Vec::new(),
            target_kish: Vec::new(),
            pred: vec![self.score_of(x, swapped)],
            n_eff: self.reference_weight(swapped),
            extra: None,
        }
    }

    /// [`OnlineModel::predict`] for a row whose exact clock `stamp` is known
    /// (a row of weight 0, which the stream scores without stepping): read
    /// at the profile that stamp finds.
    pub fn predict_at(&self, x: &[f64], d_clock: f64, stamp: Stamp) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        self.read_at(x, self.clock.as_ref().map(|_| stamp))
    }

    pub fn n_learned(&self) -> u64 {
        self.n_learned
    }

    /// Whether the working period has closed for a row stamped `now`: the
    /// profile it reads is then the working one, swapped in (the module docs).
    #[inline]
    fn swap_due(&self, now: Stamp) -> bool {
        match (&self.clock, self.cfg.window_clock) {
            (Some(c), Some(span)) => {
                c.start.is_some_and(|s| span_reached(now, s, span))
                    && (!self.first_window
                        || !self.cfg.has_learned_limits()
                        || self.first_marks_identified())
            }
            _ => false,
        }
    }

    /// Whether the first clock period's rows identify both marks the
    /// learned box is read from: Kish's size `n` of the rows buffered puts
    /// each mark `p` within the plotting positions of the smallest and
    /// largest, `1/(n+1) <= p <= n/(n+1)` ([`crate::level_identified`],
    /// the rule `tdigest` withholds a level by), so weight lies outside
    /// each mark: `n >= 19` at rows of equal weight. Until then the period
    /// stays open, whatever the clock, its rows withheld as the warm-up:
    /// a period of the span that held two rows froze a box from them for
    /// good, and the detector's ROC-AUC fell from 0.952 to 0.757 (20 seeds,
    /// review 2.2 D2). The rows form closes at `window_rows` rows as before,
    /// so the row clock swaps where it does only from `window_rows` rows
    /// that identify the marks (19 at equal weights).
    ///
    /// A buffer at its cap (`max_state_bytes`) closes the window as before:
    /// the rows it holds are all the box can be read from, and holding the
    /// window open would withhold every row without end.
    fn first_marks_identified(&self) -> bool {
        let stride = self.cfg.n_features + 1;
        if self.warm_buf.len() / stride >= self.cfg.warm_row_cap() {
            return true;
        }
        let n = warm_kish(&self.warm_buf, stride);
        LEARNED_MARKS.iter().all(|&p| crate::level_identified(p, n))
    }

    /// The weight of the profile a row is read against (hard rule 8): the
    /// reference's root mass, or the working one's where the row finds the
    /// period closed (`swapped`), and in the first window, before any
    /// reference, the weight learned, the profile being filled.
    fn reference_weight(&self, swapped: bool) -> f64 {
        if self.first_window {
            self.w_sum
        } else if swapped {
            self.l[0]
        } else {
            self.r[0]
        }
    }

    /// Whether the row `d_clock` on finds the working period closed.
    #[cold]
    #[inline(never)]
    fn clock_due(&self, d_clock: f64) -> bool {
        self.clock
            .as_ref()
            .is_some_and(|c| self.swap_due(c.place.peek(d_clock)))
    }

    fn record_explicit_oob(&mut self, x: &[f64], weight: f64) {
        for (j, lim) in self.cfg.limits.iter().enumerate() {
            let Some((lo, hi)) = *lim else {
                continue;
            };
            let v = x[j];
            if v < lo || v > hi {
                let entry = match self.explicit_oob.iter_mut().find(|e| e.feat == j) {
                    Some(e) => e,
                    None => {
                        self.explicit_oob.push(ExplicitOob {
                            feat: j,
                            below: None,
                            above: None,
                            oob_weight: 0.0,
                        });
                        self.explicit_oob.last_mut().unwrap()
                    }
                };
                if v < lo {
                    entry.below = Some(entry.below.map_or(v, |b| b.min(v)));
                }
                if v > hi {
                    entry.above = Some(entry.above.map_or(v, |a| a.max(v)));
                }
                entry.oob_weight += weight;
            }
        }
    }

    fn flush_explicit_oob(&mut self) {
        if self.explicit_oob.is_empty() {
            return;
        }
        let w_tot = self.w_sum;
        let min_oob_w = (EXPLICIT_OOB_SHARE_THRESHOLD + 1.0e-9) * w_tot;
        self.explicit_oob
            .retain(|e| w_tot > 0.0 && e.oob_weight > min_oob_w);
        if !self.explicit_oob.is_empty() {
            self.explicit_oob.sort_by_key(|e| e.feat);
            let first = &self.explicit_oob[0];
            let configured = self.cfg.limits[first.feat].unwrap_or((0.0, 1.0));
            let oob_share = (first.oob_weight / w_tot).clamp(0.0, 1.0);
            self.pending_oob = Some(LimitsOutOfRange {
                first_feature: first.feat,
                configured,
                below: first.below,
                above: first.above,
                n_features_out: self.explicit_oob.len(),
                oob_share,
            });
        }
        self.explicit_oob.clear();
        self.explicit_oob.shrink_to_fit();
    }

    fn record_warm_row(&mut self, x: &[f64], weight: f64) {
        self.pending_learned.clear();
        let k = self.cfg.n_features;
        match &mut self.learned_limits {
            None => {
                let init: Vec<(f64, f64)> = self
                    .cfg
                    .limits
                    .iter()
                    .enumerate()
                    .map(|(j, &lim)| lim.unwrap_or((x[j], x[j])))
                    .collect();
                self.learned_limits = Some(init);
            }
            Some(bounds) => {
                for (j, (&lim, slot)) in self.cfg.limits.iter().zip(bounds.iter_mut()).enumerate() {
                    if lim.is_none() {
                        slot.0 = slot.0.min(x[j]);
                        slot.1 = slot.1.max(x[j]);
                    }
                }
            }
        }
        let stride = k + 1;
        let max_rows = self.cfg.warm_row_cap();
        let n_buf = self.warm_buf.len() / stride;
        if n_buf < max_rows {
            self.warm_buf.extend_from_slice(x);
            self.warm_buf.push(weight);
        } else if max_rows > 0 {
            let seen = self.n_learned + 1;
            let word = DrawStream::new(self.cfg.seed, self.cfg.group_hash, self.cfg.slot).word(
                0,
                LANE_HST_BUILD,
                seen,
            );
            let idx = crate::philox::below(word, seen as usize);
            if idx < max_rows {
                let start = idx * stride;
                self.warm_buf[start..start + k].copy_from_slice(x);
                self.warm_buf[start + k] = weight;
            }
        }
    }

    fn close_first_window_learned(&mut self) {
        if let Some(cached) = self.pending_learned.take() {
            self.feature = cached.feature;
            self.split = cached.split;
            self.r = cached.r;
            self.learned_limits = Some(cached.bounds);
        } else {
            let raw = self
                .learned_limits
                .as_deref()
                .expect("first window closes after at least one learned row");
            let finalized = finalize_bounds(&self.cfg, raw, &self.warm_buf);
            let (feature, split) = build_trees_normalized(&self.cfg, &finalized)
                .expect("split table fits within memory already allocated for mass arrays");
            self.feature = feature;
            self.split = split;
            self.r.fill(0.0);
            replay_warm_buf(
                &self.cfg,
                &self.feature,
                &self.split,
                &self.warm_buf,
                self.n_learned,
                self.w_sum,
                &mut self.r,
            );
            self.learned_limits = Some(finalized);
        }
        self.l.fill(0.0);
        self.warm_buf = Vec::new();
        self.first_window = false;
        self.counter = 0;
        self.flush_explicit_oob();
    }

    /// Read-only score when a `window_clock` period-0 boundary has elapsed
    /// under learned limits and a `predict` / weight-0 row inspects it before
    /// the first positive-weight row of period 1 mutates state.
    ///
    /// Lazily caches the derived forest and reference profile in the transient
    /// `pending_learned` slot so repeated zero-weight reads run in O(n_trees * height)
    /// without mutating logical or serialized state.
    #[cold]
    #[inline(never)]
    fn score_pending_learned(&self, x: &[f64]) -> f64 {
        if self.w_sum < self.cfg.min_weight {
            return f64::NAN;
        }
        let Some(raw) = self.learned_limits.as_deref() else {
            return f64::NAN;
        };
        if self.warm_buf.is_empty() {
            return f64::NAN;
        }
        let cached = self.pending_learned.0.get_or_init(|| {
            let bounds = finalize_bounds(&self.cfg, raw, &self.warm_buf);
            let (feature, split) = build_trees_normalized(&self.cfg, &bounds)
                .expect("split table fits within memory already allocated for mass arrays");
            let mut r = vec![0.0; self.cfg.n_trees * self.cfg.n_nodes()];
            replay_warm_buf(
                &self.cfg,
                &feature,
                &split,
                &self.warm_buf,
                self.n_learned,
                self.w_sum,
                &mut r,
            );
            PendingLearned {
                bounds,
                feature,
                split,
                r,
            }
        });
        self.score_with(&cached.feature, &cached.split, &cached.r, x)
    }

    /// The clock form's row: the place moves on, and a learned row starts
    /// the first period or swaps the profiles when `due`.
    #[cold]
    #[inline(never)]
    fn clock_row(&mut self, d_clock: f64, weight: f64, due: bool) {
        let Some(c) = self.clock.as_mut() else {
            return;
        };
        let at = c.place.step(d_clock);
        if weight > 0.0 {
            if due {
                self.r.copy_from_slice(&self.l);
                self.l.fill(0.0);
                let was_first = self.first_window;
                self.first_window = false;
                c.start = Some(at);
                if was_first {
                    self.flush_explicit_oob();
                }
            } else if c.start.is_none() {
                c.start = Some(at);
            }
        }
    }

    /// The score of `x` against the reference profile, which is the working
    /// one where `swapped` (a swap is due and not yet made).
    #[inline(always)]
    fn score_of(&self, x: &[f64], swapped: bool) -> f64 {
        if swapped {
            if self.first_window && self.cfg.has_learned_limits() {
                self.score_pending_learned(x)
            } else {
                self.score_against(&self.l, false, x)
            }
        } else {
            self.score_against(&self.r, self.first_window, x)
        }
    }

    /// [`Self::score_of`] against the profile `r`, which is the reference
    /// unless `first`, where none exists yet.
    #[inline(always)]
    fn score_against(&self, r: &[f64], first: bool, x: &[f64]) -> f64 {
        // `min_weight` reads the weight of the profile the score is read
        // from, its root mass (hard rule 8).
        if first || r[0] < self.cfg.min_weight {
            return f64::NAN;
        }
        self.score_with(&self.feature, &self.split, r, x)
    }

    #[inline(always)]
    fn score_with(&self, feature: &[u32], split: &[f64], r: &[f64], x: &[f64]) -> f64 {
        let ref_mass = r[0];
        if !(ref_mass > 0.0 && ref_mass.is_finite()) {
            return f64::NAN;
        }
        let size_limit = 0.1 * ref_mass - 1.0e-9 * ref_mass;
        let n_int = self.cfg.n_internal();
        let n_nodes = self.cfg.n_nodes();
        let h = self.cfg.height;
        let mut total = 0.0;
        for t in 0..self.cfg.n_trees {
            let t_int = t * n_int;
            let t_all = t * n_nodes;
            let mut i = 0usize;
            let mut pw = 1u64;
            let mut s = 0.0;
            let mut stopped = false;
            for _ in 0..h {
                let rm = r[t_all + i];
                s += rm * (pw as f64);
                if rm < size_limit {
                    stopped = true;
                    break;
                }
                i = child_in(feature, split, t_int, i, x);
                pw <<= 1;
            }
            if !stopped {
                s += r[t_all + i] * (pw as f64);
            }
            total += s;
        }
        let max_score = (self.cfg.n_trees as f64) * ref_mass * (n_nodes as f64);
        1.0 - total / max_score
    }
}

impl OnlineModel for HalfSpaceTrees {
    /// The model's own wait ([`crate::OnlineModel::own_reason`]): its warm-up.
    #[inline]
    fn own_reason(&self) -> crate::Reason {
        if self.warming() {
            crate::Reason::WarmRows
        } else {
            crate::Reason::None
        }
    }

    fn step_row_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            *out = refused;
            return;
        }
        let due = self.clock.is_some() && self.clock_due(d_clock);
        out.pred.clear();
        out.n_eff = self.reference_weight(due);
        out.extra = None;

        // Learned limits still inside the first window.
        if self.first_window && self.cfg.has_learned_limits() {
            if due && weight > 0.0 {
                if let Some(c) = self.clock.as_mut() {
                    let at = c.place.step(d_clock);
                    c.start = Some(at);
                }
                self.close_first_window_learned();
                out.pred.push(self.score_of(x, false));
                insert_mass(
                    &self.cfg,
                    &self.feature,
                    &self.split,
                    &mut self.l,
                    x,
                    weight,
                );
                self.w_sum += weight;
                self.n_learned += 1;
                return;
            }
            out.pred.push(self.score_of(x, due));
            if let Some(c) = self.clock.as_mut() {
                let at = c.place.step(d_clock);
                if weight > 0.0 && c.start.is_none() {
                    c.start = Some(at);
                }
            }
            if weight > 0.0 {
                self.record_explicit_oob(x, weight);
                self.record_warm_row(x, weight);
                self.w_sum += weight;
                self.n_learned += 1;
                if let Some(window_rows) = self.cfg.window_rows {
                    self.counter += 1;
                    if self.counter == window_rows {
                        self.close_first_window_learned();
                    }
                }
            }
            return;
        }

        out.pred.push(self.score_of(x, due));

        if self.clock.is_some() {
            self.clock_row(d_clock, weight, due);
        }
        if weight > 0.0 {
            if self.first_window {
                self.record_explicit_oob(x, weight);
            }
            insert_mass(
                &self.cfg,
                &self.feature,
                &self.split,
                &mut self.l,
                x,
                weight,
            );
            self.w_sum += weight;
            self.n_learned += 1;
            if let Some(window_rows) = self.cfg.window_rows {
                self.counter += 1;
                if self.counter == window_rows {
                    self.r.copy_from_slice(&self.l);
                    self.l.fill(0.0);
                    let was_first = self.first_window;
                    self.first_window = false;
                    self.counter = 0;
                    if was_first {
                        self.flush_explicit_oob();
                    }
                }
            }
        }
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let now = self.clock.as_ref().map(|c| c.place.peek(d_clock));
        self.read_at(x, now)
    }

    fn stamp_next(&mut self, stamp: Stamp) {
        if let Some(c) = self.clock.as_mut() {
            c.place.hand(stamp);
        }
    }

    fn n_features(&self) -> usize {
        self.cfg.n_features
    }

    fn n_targets(&self) -> usize {
        0
    }

    fn n_outputs(&self) -> usize {
        1
    }

    fn state(&self) -> State {
        State::new(ModelState::HalfSpaceTrees(Box::new(self.clone())))
    }

    fn restore(state: &State) -> Result<Self, StateError> {
        check_schema(state)?;
        let mut m = match &state.model {
            ModelState::HalfSpaceTrees(h) => (**h).clone(),
            other => {
                return Err(StateError::WrongModel {
                    expected: "half_space_trees",
                    found: other.kind(),
                });
            }
        };
        crate::model::check_cfg("half_space_trees", m.cfg.validate())?;
        let Some(n_all) = m.cfg.n_trees.checked_mul(m.cfg.n_nodes()) else {
            return Err(crate::model::damaged(
                "half_space_trees",
                "its node count overflows addressable memory",
            ));
        };
        if m.l.len() != n_all || m.r.len() != n_all {
            return Err(crate::model::damaged(
                "half_space_trees",
                "its mass arrays have the wrong shape",
            ));
        }
        if m.cfg.window_rows.is_some_and(|w| m.counter >= w) {
            return Err(crate::model::damaged(
                "half_space_trees",
                "its window counter is past window_rows",
            ));
        }
        if m.clock.is_some() != m.cfg.window_clock.is_some() {
            return Err(crate::model::damaged(
                "half_space_trees",
                "its clock state does not match its window_size setting",
            ));
        }
        if let Some(c) = &m.clock
            && (m.counter != 0
                || c.start.is_some_and(|s| !s.is_finite())
                || !c.place.own().is_finite())
        {
            return Err(crate::model::damaged(
                "half_space_trees",
                "its clock state holds a row count or a stamp that is not finite",
            ));
        }
        if !(m.w_sum.is_finite() && m.w_sum >= 0.0) {
            return Err(crate::model::damaged(
                "half_space_trees",
                "its accumulated weight is not a non-negative finite number",
            ));
        }
        if !m.l.iter().all(|&v| v.is_finite() && v >= 0.0)
            || !m.r.iter().all(|&v| v.is_finite() && v >= 0.0)
        {
            return Err(crate::model::damaged(
                "half_space_trees",
                "its mass arrays contain a negative or non-finite value",
            ));
        }
        if !m.explicit_oob.is_empty() {
            if !m.first_window {
                return Err(crate::model::damaged(
                    "half_space_trees",
                    "it holds first-window out-of-range markers after the first window",
                ));
            }
            for e in &m.explicit_oob {
                if e.feat >= m.cfg.n_features
                    || m.cfg.limits[e.feat].is_none()
                    || (e.below.is_none() && e.above.is_none())
                    || e.below.is_some_and(|v| !v.is_finite())
                    || e.above.is_some_and(|v| !v.is_finite())
                    || !(e.oob_weight.is_finite() && e.oob_weight >= 0.0)
                {
                    return Err(crate::model::damaged(
                        "half_space_trees",
                        "its out-of-range markers are invalid",
                    ));
                }
            }
        }
        if let Some(oob) = &m.pending_oob
            && !(oob.oob_share.is_finite() && (0.0..=1.0).contains(&oob.oob_share))
        {
            return Err(crate::model::damaged(
                "half_space_trees",
                "its pending out-of-range notice share is invalid",
            ));
        }
        let stride = m.cfg.n_features + 1;
        if m.cfg.has_learned_limits() {
            if m.first_window {
                if !m.warm_buf.len().is_multiple_of(stride) {
                    return Err(crate::model::damaged(
                        "half_space_trees",
                        "its first-window buffer has the wrong shape",
                    ));
                }
                for row in m.warm_buf.chunks_exact(stride) {
                    if !row[..m.cfg.n_features].iter().all(|v| v.is_finite())
                        || !(row[m.cfg.n_features].is_finite() && row[m.cfg.n_features] > 0.0)
                    {
                        return Err(crate::model::damaged(
                            "half_space_trees",
                            "its first-window buffer holds a non-finite value or non-positive weight",
                        ));
                    }
                }
                if m.n_learned == 0 {
                    if m.learned_limits.is_some() || !m.warm_buf.is_empty() {
                        return Err(crate::model::damaged(
                            "half_space_trees",
                            "it holds learned bounds before any row was learned",
                        ));
                    }
                } else {
                    let Some(bounds) = &m.learned_limits else {
                        return Err(crate::model::damaged(
                            "half_space_trees",
                            "its learned bounds are missing during the first window",
                        ));
                    };
                    if bounds.len() != m.cfg.n_features
                        || !bounds
                            .iter()
                            .all(|&(lo, hi)| lo.is_finite() && hi.is_finite() && lo <= hi)
                        || m.warm_buf.is_empty()
                    {
                        return Err(crate::model::damaged(
                            "half_space_trees",
                            "its first-window learned bounds or buffer are damaged",
                        ));
                    }
                }
                m.feature = Vec::new();
                m.split = Vec::new();
            } else {
                if !m.warm_buf.is_empty() {
                    return Err(crate::model::damaged(
                        "half_space_trees",
                        "it still holds a first-window buffer after the first window",
                    ));
                }
                let Some(bounds) = &m.learned_limits else {
                    return Err(crate::model::damaged(
                        "half_space_trees",
                        "its learned bounds are missing after the first window",
                    ));
                };
                if bounds.len() != m.cfg.n_features
                    || !bounds
                        .iter()
                        .all(|&(lo, hi)| lo.is_finite() && hi.is_finite() && lo < hi)
                {
                    return Err(crate::model::damaged(
                        "half_space_trees",
                        "its learned bounds are not finite intervals with lo < hi",
                    ));
                }
                let (feature, split) = match build_trees_normalized(&m.cfg, bounds) {
                    Ok(v) => v,
                    Err(e) => {
                        crate::model::check_cfg("half_space_trees", Err(e))?;
                        unreachable!()
                    }
                };
                m.feature = feature;
                m.split = split;
            }
        } else {
            if m.learned_limits.is_some() || !m.warm_buf.is_empty() {
                return Err(crate::model::damaged(
                    "half_space_trees",
                    "it holds learned-limits state under explicit limits",
                ));
            }
            let (feature, split) = match build_trees_explicit(&m.cfg) {
                Ok(v) => v,
                Err(e) => {
                    crate::model::check_cfg("half_space_trees", Err(e))?;
                    unreachable!()
                }
            };
            m.feature = feature;
            m.split = split;
        }
        if let Some(oob) = &m.pending_oob
            && (m.first_window
                || oob.first_feature >= m.cfg.n_features
                || m.cfg.limits[oob.first_feature].is_none()
                || oob.n_features_out == 0
                || oob.n_features_out > m.cfg.n_features
                || !(oob.configured.0.is_finite()
                    && oob.configured.1.is_finite()
                    && oob.configured.0 < oob.configured.1)
                || (oob.below.is_none() && oob.above.is_none())
                || oob.below.is_some_and(|v| !v.is_finite())
                || oob.above.is_some_and(|v| !v.is_finite()))
        {
            return Err(crate::model::damaged(
                "half_space_trees",
                "its pending out-of-range notice is invalid",
            ));
        }
        Ok(m)
    }
}

#[cfg(test)]
mod clock_tests;
#[cfg(test)]
mod mutant_tests;
#[cfg(test)]
mod sweep_p_tests;

#[cfg(test)]
mod first_window_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> HalfSpaceTreesCfg {
        HalfSpaceTreesCfg {
            n_features: 2,
            n_trees: 10,
            height: 6,
            window_rows: Some(32),
            limits: vec![Some((0.0, 1.0)), Some((0.0, 1.0))],
            min_weight: 0.0,
            seed: 42,
            group_hash: 0,
            slot: 0,
            max_state_bytes: None,
            window_clock: None,
        }
    }

    /// A height past the 16 it once stopped at is the byte cap's to hold
    /// (PLAN 700): one tree of height 17 is taken under a cap of its bytes,
    /// refused one byte under, and refused under the default cap naming
    /// max_state_bytes; past the count's own bound (58) it is refused by name.
    #[test]
    fn the_byte_cap_holds_the_height() {
        let tall = |height, cap| HalfSpaceTreesCfg {
            n_trees: 1,
            height,
            max_state_bytes: cap,
            ..cfg()
        };
        let need = tall(17, None).state_bytes();
        assert_eq!(need, ((1u64 << 18) - 1) * 16 + 25);
        tall(17, Some(need)).validate().unwrap();
        let e = tall(17, Some(need - 1)).validate().unwrap_err();
        assert!(e.contains("raise max_state_bytes"), "{e}");
        let e = tall(17, None).validate().unwrap_err();
        assert!(e.contains("max_state_bytes"), "{e}");
        let e = tall(HST_MAX_HEIGHT + 1, Some(u64::MAX >> 1))
            .validate()
            .unwrap_err();
        assert!(
            e.contains(&format!("height must be from 1 to {HST_MAX_HEIGHT}")),
            "{e}"
        );
    }

    /// The uniforms of [`builds_and_scores_as_river_does_on_shared_uniforms`]:
    /// `u_i = ((i · 0x9E3779B97F4A7C15 mod 2⁶⁴) >> 11) · 2⁻⁵³` from `i = 1`.
    fn shared_uniforms() -> impl FnMut() -> f64 {
        let mut i = 0u64;
        move || {
            i += 1;
            ((i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 11) as f64) * TWO_M53_TEST
        }
    }
    const TWO_M53_TEST: f64 = 1.0 / ((1u64 << 53) as f64);

    /// `river.anomaly.HalfSpaceTrees` (0.26.1) built from the same uniforms:
    /// its `rng` a `random.Random` whose `random()` returns
    /// [`shared_uniforms`], so `choices` and `uniform` read them in the order
    /// `build_node` does; three trees of height 3 over the limits `(0, 1)`,
    /// `(−2, 3)`, `(10, 10.5)`, window 8. The splits in pre-order, then the
    /// scores of rows 8 to 39 of the LCG points below, each scored before
    /// it is learned. `tests/test_half_space_trees.py` recomputes both from
    /// river and holds them to these constants.
    const RIVER_SPLITS: [(u32, f64); 21] = [
        (1, -0.4237620787507361),
        (2, 10.240247584249852),
        (0, 0.6457427527495583),
        (0, 0.8109903369994111),
        (1, 0.5220108407354258),
        (2, 10.220742752749558),
        (0, 0.6067330897489694),
        (1, 1.8599033699941114),
        (1, -1.0843218465281057),
        (1, -1.631461663723903),
        (2, 10.28386171337419),
        (0, 0.7329710109982334),
        (1, 2.0858917224409557),
        (1, 2.274289936360827),
        (1, 0.643568818738959),
        (0, 0.6939613479976445),
        (1, -1.5791202310457924),
        (1, -1.1422768699509425),
        (1, 1.7975228313310663),
        (0, 0.6549516849970557),
        (0, 0.8201992692469084),
    ];
    const RIVER_SCORES: [f64; 32] = [
        0.5944444444444444,
        0.6055555555555556,
        0.8388888888888889,
        0.6388888888888888,
        0.6055555555555556,
        0.6388888888888888,
        0.7611111111111111,
        0.6388888888888888,
        0.7055555555555555,
        0.6944444444444444,
        0.6833333333333333,
        0.6722222222222223,
        0.6833333333333333,
        0.7055555555555555,
        0.6611111111111111,
        0.65,
        0.7222222222222222,
        0.7222222222222222,
        0.7333333333333334,
        0.6111111111111112,
        0.6333333333333333,
        0.7777777777777778,
        0.7777777777777778,
        0.7777777777777778,
        0.6722222222222223,
        0.6833333333333333,
        0.7611111111111111,
        0.6722222222222223,
        0.65,
        0.6944444444444444,
        0.6833333333333333,
        0.7055555555555555,
    ];

    /// The construction and the scoring match river's to the bit on shared
    /// uniforms (review 584 M20-13): Philox and Mersenne Twister draw
    /// different trees, so the trees are built here from one sequence both
    /// read.
    #[test]
    fn builds_and_scores_as_river_does_on_shared_uniforms() {
        let c = HalfSpaceTreesCfg {
            n_features: 3,
            n_trees: 3,
            height: 3,
            window_rows: Some(8),
            limits: vec![Some((0.0, 1.0)), Some((-2.0, 3.0)), Some((10.0, 10.5))],
            ..cfg()
        };
        let mut h = HalfSpaceTrees::new(c.clone()).unwrap();
        (h.feature, h.split) = build_trees_from(&c, shared_uniforms());
        fn preorder(i: usize, n_int: usize, out: &mut Vec<usize>) {
            if i < n_int {
                out.push(i);
                preorder(2 * i + 1, n_int, out);
                preorder(2 * i + 2, n_int, out);
            }
        }
        let n_int = c.n_internal();
        let mut got = Vec::new();
        for t in 0..c.n_trees {
            let mut order = Vec::new();
            preorder(0, n_int, &mut order);
            got.extend(
                order
                    .iter()
                    .map(|&i| (h.feature[t * n_int + i], h.split[t * n_int + i])),
            );
        }
        assert_eq!(got.len(), RIVER_SPLITS.len());
        for (k, (g, w)) in got.iter().zip(&RIVER_SPLITS).enumerate() {
            assert!(
                g.0 == w.0 && g.1.to_bits() == w.1.to_bits(),
                "split {k}: {g:?} vs river's {w:?}"
            );
        }
        let mut s = 12_345u64;
        for row in 0..40 {
            let x: Vec<f64> = c
                .limits
                .iter()
                .map(|lim| {
                    let (a, b) = lim.unwrap();
                    s = s
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    a + (b - a) * (((s >> 11) as f64) * TWO_M53_TEST)
                })
                .collect();
            let score = h.step(&x, &[], 1.0, 1.0).pred[0];
            if row < 8 {
                assert!(score.is_nan(), "row {row}: the first window withholds");
            } else {
                let want = RIVER_SCORES[row - 8];
                assert_eq!(
                    score.to_bits(),
                    want.to_bits(),
                    "row {row}: {score} vs river's {want}"
                );
            }
        }
    }

    #[test]
    fn first_window_withholds_then_separates_anomalies_and_rebuilds_trees_on_restore() {
        let mut h = HalfSpaceTrees::new(cfg()).unwrap();
        for i in 0..32 {
            let x = [0.5 + 0.01 * ((i % 5) as f64 - 2.0), 0.5];
            let s = h.step(&x, &[], 1.0, 1.0);
            assert!(
                s.pred[0].is_nan(),
                "row {i} should withhold during window 1"
            );
            assert!(h.warming() == (i < 31));
        }
        assert!(!h.warming());
        let normal_score = h.predict(&[0.5, 0.5], 1.0).pred[0];
        let outlier_score = h.predict(&[0.01, 0.99], 1.0).pred[0];
        assert!(
            outlier_score > normal_score + 0.3,
            "outlier {outlier_score} should exceed normal {normal_score}"
        );

        // Restore rebuilds splits identically without saving them.
        let saved = h.state();
        let mut restored = HalfSpaceTrees::restore(&saved).unwrap();
        assert_eq!(restored.feature, h.feature);
        assert_eq!(restored.split, h.split);
        for x in [[0.5, 0.5], [0.01, 0.99], [0.25, 0.75]] {
            assert_eq!(restored.step(&x, &[], 1.0, 1.0), h.step(&x, &[], 1.0, 1.0));
        }
    }

    #[test]
    fn weight_scaling_leaves_scores_invariant() {
        let mut h1 = HalfSpaceTrees::new(cfg()).unwrap();
        let mut h2 = HalfSpaceTrees::new(cfg()).unwrap();
        for i in 0..100 {
            let x = [
                ((i * 17) % 100) as f64 / 100.0,
                ((i * 31) % 100) as f64 / 100.0,
            ];
            let w = if i % 4 == 0 { 0.5 } else { 1.5 };
            let s1 = h1.step(&x, &[], 1.0, w);
            let s2 = h2.step(&x, &[], 1.0, w * 7.25);
            if s1.pred[0].is_nan() {
                assert!(s2.pred[0].is_nan());
            } else {
                assert!(
                    (s1.pred[0] - s2.pred[0]).abs() < 1e-13,
                    "row {i}: {} vs {}",
                    s1.pred[0],
                    s2.pred[0]
                );
                assert!((0.0..=1.0).contains(&s2.pred[0]));
            }
        }
    }

    #[test]
    fn a_state_of_the_wrong_shape_is_refused() {
        let mut h = HalfSpaceTrees::new(cfg()).unwrap();
        h.step(&[0.5, 0.5], &[], 1.0, 1.0);
        let mut bad = h.clone();
        bad.l.pop();
        assert!(HalfSpaceTrees::restore(&bad.state()).is_err());

        let mut bad2 = h.clone();
        bad2.counter = bad2.cfg.window_rows.unwrap();
        assert!(HalfSpaceTrees::restore(&bad2.state()).is_err());
    }

    fn learned_cfg(n_features: usize, window_rows: usize) -> HalfSpaceTreesCfg {
        HalfSpaceTreesCfg {
            n_features,
            n_trees: 10,
            height: 6,
            window_rows: Some(window_rows),
            limits: vec![None; n_features],
            min_weight: 0.0,
            seed: 42,
            group_hash: 0,
            slot: 0,
            max_state_bytes: None,
            window_clock: None,
        }
    }

    /// Deterministic standard-normal-like LCG draws via Irwin-Hall (sum of 12
    /// uniforms minus 6, exact mean 0, variance 1).
    fn lcg_normal(state: &mut u64) -> f64 {
        let mut acc = 0.0;
        for _ in 0..12 {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            acc += ((*state >> 11) as f64) * TWO_M53_TEST;
        }
        acc - 6.0
    }

    #[test]
    fn learned_limits_separate_zscored_outliers_without_inversion() {
        let w = 100;
        let mut h = HalfSpaceTrees::new(learned_cfg(2, w)).unwrap();
        let mut s = 99_123u64;
        let mut inlier_scores = Vec::new();
        let mut outlier_scores = Vec::new();
        for i in 0..500 {
            let mut x = [lcg_normal(&mut s), lcg_normal(&mut s)];
            let is_outlier = i >= w && i % 50 == 0;
            if is_outlier {
                x = [-6.0, -6.0];
            }
            let sc = h.step(&x, &[], 1.0, 1.0).pred[0];
            if i < w {
                assert!(sc.is_nan());
            } else if is_outlier {
                outlier_scores.push(sc);
            } else {
                inlier_scores.push(sc);
            }
        }
        inlier_scores.sort_by(f64::total_cmp);
        outlier_scores.sort_by(f64::total_cmp);
        let in_med = inlier_scores[inlier_scores.len() / 2];
        let out_med = outlier_scores[outlier_scores.len() / 2];
        assert!(
            out_med > in_med + 0.05,
            "outlier median {out_med} should exceed inlier median {in_med}"
        );
        assert!(h.take_limits_notice().is_none());
        assert!(h.warm_buf.is_empty());
    }

    #[test]
    fn learned_limits_are_per_feature_affine_equivariant() {
        let w = 40;
        let mut h1 = HalfSpaceTrees::new(learned_cfg(3, w)).unwrap();
        let mut h2 = HalfSpaceTrees::new(learned_cfg(3, w)).unwrap();
        let scales = [1e-4, 1.0, 1e4];
        let shifts = [-75.0, 0.25, 12_345.0];
        let mut s = 77_777u64;
        for i in 0..160 {
            let x = [lcg_normal(&mut s), lcg_normal(&mut s), lcg_normal(&mut s)];
            let xs = [
                scales[0] * x[0] + shifts[0],
                scales[1] * x[1] + shifts[1],
                scales[2] * x[2] + shifts[2],
            ];
            let s1 = h1.step(&x, &[], 1.0, 1.0).pred[0];
            let s2 = h2.step(&xs, &[], 1.0, 1.0).pred[0];
            if i < w {
                assert!(s1.is_nan() && s2.is_nan());
            } else {
                assert!(
                    (s1 - s2).abs() < 1e-12,
                    "row {i}: affine scores parted ({s1} vs {s2})"
                );
            }
        }
    }

    #[test]
    fn learned_limits_handle_constant_and_extreme_features_without_nan() {
        for &c in &[0.0, 0.5, -1e-4, 1e4, f64::MAX, -f64::MAX, 5e-324] {
            let (a, b) = nondegenerate_bounds(c, c);
            assert!(a.is_finite() && b.is_finite() && a < b, "c={c}: ({a}, {b})");
        }
        let w = 20;
        let mut h = HalfSpaceTrees::new(learned_cfg(1, w)).unwrap();
        for _ in 0..w {
            assert!(h.step(&[0.5], &[], 1.0, 1.0).pred[0].is_nan());
        }
        let same = h.predict(&[0.5], 1.0).pred[0];
        let far = h.predict(&[0.99], 1.0).pred[0];
        assert!(
            same.is_finite() && far.is_finite() && far > same,
            "{far} vs {same}"
        );
    }

    #[test]
    fn learned_limits_ignore_zero_weight_rows_and_survive_restore_mid_window() {
        let w = 20;
        let mut whole = HalfSpaceTrees::new(learned_cfg(2, w)).unwrap();
        let mut with_zeros = HalfSpaceTrees::new(learned_cfg(2, w)).unwrap();
        // Extreme leading zero-weight rows must not poison learned bounds or warm_buf.
        for _ in 0..5 {
            let step = with_zeros.step(&[-1e6, 1e6], &[], 1.0, 0.0);
            assert!(step.pred[0].is_nan());
        }
        assert!(with_zeros.learned_limits().is_none());
        assert!(with_zeros.warm_buf.is_empty());

        let mut s = 55_555u64;
        for i in 0..60 {
            let x = [lcg_normal(&mut s), lcg_normal(&mut s)];
            let wt = if i % 3 == 0 { 2.0 } else { 1.0 };
            if i == 10 || i == 25 {
                let bytes = rmp_serde::to_vec_named(&with_zeros.state()).unwrap();
                with_zeros =
                    HalfSpaceTrees::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
            }
            if i % 7 == 2 {
                let z = with_zeros.step(&[1e5, -1e5], &[], 1.0, 0.0);
                let p = whole.predict(&[1e5, -1e5], 1.0);
                assert_eq!(z.pred[0].to_bits(), p.pred[0].to_bits());
            }
            let a = whole.step(&x, &[], 1.0, wt);
            let b = with_zeros.step(&x, &[], 1.0, wt);
            assert_eq!(a.pred[0].to_bits(), b.pred[0].to_bits(), "row {i}");
            assert_eq!(a.n_eff.to_bits(), b.n_eff.to_bits(), "row {i}");
        }
    }

    #[test]
    fn explicit_limits_raise_oob_notice_once_when_exceeded_and_none_in_range() {
        // ENS-09: isolated anomalies (<= 10% weight share outside explicit limits)
        // must NOT fire the out-of-range notice.
        let mut h_iso = HalfSpaceTrees::new(cfg()).unwrap();
        for i in 0..32 {
            let x = if i == 5 {
                [-999.0, 0.5]
            } else if i == 20 {
                [999.0, -50.0]
            } else {
                [0.5, 0.5]
            };
            h_iso.step(&x, &[], 1.0, 1.0);
        }
        // 2/32 = 6.25% on feat 0 and 1/32 = 3.125% on feat 1: no notice.
        assert!(h_iso.take_limits_notice().is_none());

        // Material out-of-range share (> 10% weight) raises once at window close,
        // including across a save/restore mid-window-1.
        let mut h = HalfSpaceTrees::new(cfg()).unwrap();
        for i in 0..32 {
            let x = match i {
                5 | 6 => [-1.5, -0.75],
                20..=22 => [2.25, 1.5],
                _ => [0.5, 0.5],
            };
            h.step(&x, &[], 1.0, 1.0);
            if i == 12 {
                let bytes = rmp_serde::to_vec_named(&h.state()).unwrap();
                h = HalfSpaceTrees::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
            }
            if i < 31 {
                assert!(h.take_limits_notice().is_none());
            }
        }
        let oob = h.take_limits_notice().expect("OOB notice at window close");
        assert_eq!(oob.first_feature, 0);
        assert_eq!(oob.configured, (0.0, 1.0));
        assert_eq!(oob.below, Some(-1.5));
        assert_eq!(oob.above, Some(2.25));
        assert_eq!(oob.n_features_out, 2);
        assert!((oob.oob_share - 5.0 / 32.0).abs() < 1e-12);
        // Only once: draining again and stepping further windows produces None.
        assert!(h.take_limits_notice().is_none());
        for _ in 0..40 {
            h.step(&[-10.0, 10.0], &[], 1.0, 1.0);
            assert!(h.take_limits_notice().is_none());
        }

        // In range: [0, 1] values produce no notice.
        let mut h_in = HalfSpaceTrees::new(cfg()).unwrap();
        for i in 0..64 {
            let x = [(i % 10) as f64 / 10.0, 1.0 - (i % 10) as f64 / 10.0];
            h_in.step(&x, &[], 1.0, 1.0);
            assert!(h_in.take_limits_notice().is_none());
        }
    }

    #[test]
    fn learned_limits_reservoir_caps_warm_buffer_within_max_state_bytes() {
        // Set cap just enough for base + 12 buffered rows, while window_rows = 60.
        let mut c = learned_cfg(2, 60);
        let cap = c.state_bytes() + 12 * c.warm_row_bytes();
        c.max_state_bytes = Some(cap);
        assert_eq!(c.warm_row_cap(), 12);
        let mut h1 = HalfSpaceTrees::new(c.clone()).unwrap();
        let mut h2 = HalfSpaceTrees::new(c).unwrap();
        let mut s = 123_456u64;
        for i in 0..100 {
            let x = [lcg_normal(&mut s), lcg_normal(&mut s)];
            let w = if i % 4 == 0 { 0.5 } else { 1.5 };
            if i == 30 {
                assert_eq!(h1.warm_buf.len(), 12 * 3);
                let bytes = rmp_serde::to_vec_named(&h1.state()).unwrap();
                h1 = HalfSpaceTrees::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
            }
            let a = h1.step(&x, &[], 1.0, w).pred[0];
            let b = h2.step(&x, &[], 1.0, w * 5.0).pred[0];
            if i < 60 {
                assert!(a.is_nan() && b.is_nan());
            } else {
                assert!((a - b).abs() < 1e-13, "row {i}: {a} vs {b}");
            }
        }
        assert!(h1.warm_buf.is_empty());
    }

    #[test]
    fn learned_limits_damaged_states_are_refused() {
        let mut h = HalfSpaceTrees::new(learned_cfg(2, 10)).unwrap();
        for i in 0..5 {
            h.step(&[i as f64, -(i as f64)], &[], 1.0, 1.0);
        }
        // Truncated warm_buf
        let mut bad = h.clone();
        bad.warm_buf.pop();
        assert!(HalfSpaceTrees::restore(&bad.state()).is_err());
        // Non-positive weight in warm_buf
        let mut bad = h.clone();
        bad.warm_buf[2] = 0.0;
        assert!(HalfSpaceTrees::restore(&bad.state()).is_err());
        // Missing learned_limits while warming with learned rows
        let mut bad = h.clone();
        bad.learned_limits = None;
        assert!(HalfSpaceTrees::restore(&bad.state()).is_err());
        // Finish first window
        for i in 5..10 {
            h.step(&[i as f64, -(i as f64)], &[], 1.0, 1.0);
        }
        // Non-empty warm_buf after first window
        let mut bad = h.clone();
        bad.warm_buf = vec![0.0, 0.0, 1.0];
        assert!(HalfSpaceTrees::restore(&bad.state()).is_err());
        // Degenerate learned_limits (lo == hi) after first window
        let mut bad = h.clone();
        bad.learned_limits = Some(vec![(1.0, 1.0), (-9.0, 0.0)]);
        assert!(HalfSpaceTrees::restore(&bad.state()).is_err());
        // Learned limits present under explicit config
        let mut exp = HalfSpaceTrees::new(cfg()).unwrap();
        exp.learned_limits = Some(vec![(0.0, 1.0), (0.0, 1.0)]);
        assert!(HalfSpaceTrees::restore(&exp.state()).is_err());
    }

    fn rank_auc(scores: &[f64], labels: &[bool]) -> f64 {
        let mut pos = Vec::new();
        let mut neg = Vec::new();
        for (&s, &is_pos) in scores.iter().zip(labels.iter()) {
            if s.is_finite() {
                if is_pos {
                    pos.push(s);
                } else {
                    neg.push(s);
                }
            }
        }
        assert!(!pos.is_empty() && !neg.is_empty());
        let mut wins = 0.0;
        for &p in &pos {
            for &n in &neg {
                if p > n {
                    wins += 1.0;
                } else if p == n {
                    wins += 0.5;
                }
            }
        }
        wins / ((pos.len() * neg.len()) as f64)
    }

    #[test]
    fn ens01_learned_limits_hold_auc_under_gross_early_outliers() {
        // Test clean Gaussian, level-100 with one early 0.0, and gross -999.0
        // early outlier inside window 1; AUC must stay > 0.90 in every case.
        for &(tag, level, early_bad, anom_shift) in &[
            ("clean", 0.0, None, -6.0),
            ("gross_neg999", 0.0, Some(-999.0), -6.0),
            ("level100_zero", 100.0, Some(0.0), 6.0),
        ] {
            let mut aucs = Vec::new();
            for seed in 1..=3u64 {
                let mut h = HalfSpaceTrees::new(HalfSpaceTreesCfg {
                    n_trees: 10,
                    height: 8,
                    seed,
                    ..learned_cfg(2, 250)
                })
                .unwrap();
                let mut s = 10_000 + seed * 997;
                let mut scores = Vec::new();
                let mut labels = Vec::new();
                for i in 0..3_000 {
                    let mut x0 = level + lcg_normal(&mut s);
                    let x1 = level + lcg_normal(&mut s);
                    let mut is_anom = false;
                    if i == 100
                        && let Some(bad) = early_bad
                    {
                        x0 = bad;
                    } else if i >= 250 && i % 100 == 37 {
                        x0 = level + anom_shift;
                        is_anom = true;
                    }
                    let sc = h.step(&[x0, x1], &[], 1.0, 1.0).pred[0];
                    if i >= 250 {
                        scores.push(sc);
                        labels.push(is_anom);
                    }
                }
                aucs.push(rank_auc(&scores, &labels));
            }
            let mean_auc = aucs.iter().sum::<f64>() / aucs.len() as f64;
            assert!(
                mean_auc > 0.93,
                "ENS-01 {tag}: mean AUC {mean_auc:.4} ({aucs:?}) too low"
            );
        }

        // Constant feature (q95 == q05) falls back cleanly to nondegenerate box.
        let mut hc = HalfSpaceTrees::new(learned_cfg(2, 20)).unwrap();
        for i in 0..25 {
            hc.step(&[42.0, i as f64], &[], 1.0, 1.0);
        }
        let lim = hc.learned_limits().expect("learned limits");
        assert!(lim[0].0 < 42.0 && lim[0].1 > 42.0 && lim[0].0.is_finite() && lim[0].1.is_finite());
    }

    #[test]
    fn ens03_pending_learned_cache_preserves_zero_weight_rule_and_avoids_rebuilds() {
        let cfg = HalfSpaceTreesCfg {
            n_trees: 10,
            height: 8,
            window_rows: None,
            window_clock: Some(250.0),
            seed: 42,
            ..learned_cfg(2, 250)
        };
        let mut h = HalfSpaceTrees::new(cfg.clone()).unwrap();
        let mut s = 3333u64;
        for i in 0..250 {
            h.stamp_next(Stamp::Raw(i as f64, 0.0));
            let x = [lcg_normal(&mut s), lcg_normal(&mut s)];
            h.step(&x, &[], 1.0, 1.0);
        }
        assert!(h.first_window);
        assert!(h.pending_learned.0.get().is_none());
        let saved_before = rmp_serde::to_vec_named(&h.state()).unwrap();
        let uncached_ref = h.clone();

        // Score 1,000 zero-weight rows past period 0: cache populates on first read,
        // matches uncached reads bit-for-bit, and leaves saved state identical.
        for j in 0..1_000 {
            let x = [lcg_normal(&mut s), lcg_normal(&mut s)];
            let st = Stamp::Raw(250.0 + j as f64, 0.0);
            let got = h.predict_at(&x, 1.0, st).pred[0];
            assert!(got.is_finite());
            if j == 0 {
                assert!(
                    h.pending_learned.0.get().is_some(),
                    "cache must activate on first pending read"
                );
            }
            if j < 10 {
                let fresh = uncached_ref.clone().predict_at(&x, 1.0, st).pred[0];
                assert_eq!(got.to_bits(), fresh.to_bits(), "row {j}");
            }
        }
        let saved_after = rmp_serde::to_vec_named(&h.state()).unwrap();
        assert_eq!(
            saved_before, saved_after,
            "zero-weight reads must not alter state"
        );
        assert_eq!(h, uncached_ref, "PartialEq ignores transient cache");

        // Closing period 0 with a positive-weight row consumes and clears the cache,
        // matching an uncached close to the bit.
        let close_x = [0.25, -0.5];
        h.stamp_next(Stamp::Raw(250.0, 0.0));
        let p_cached = h.step(&close_x, &[], 1.0, 1.0).pred[0];
        assert!(h.pending_learned.0.get().is_none());
        assert!(!h.first_window);

        let mut h_fresh = uncached_ref;
        h_fresh.stamp_next(Stamp::Raw(250.0, 0.0));
        let p_fresh = h_fresh.step(&close_x, &[], 1.0, 1.0).pred[0];
        assert_eq!(p_cached.to_bits(), p_fresh.to_bits());
        assert_eq!(
            rmp_serde::to_vec_named(&h.state()).unwrap(),
            rmp_serde::to_vec_named(&h_fresh.state()).unwrap()
        );
    }

    #[test]
    fn ens04_uniform_non_dyadic_weight_scaling_is_invariant() {
        for learned in [false, true] {
            let limits = if learned {
                vec![None; 2]
            } else {
                vec![Some((-8.0, 8.0)); 2]
            };
            let run = |c: f64| -> Vec<f64> {
                let mut h = HalfSpaceTrees::new(HalfSpaceTreesCfg {
                    n_trees: 10,
                    height: 8,
                    limits: limits.clone(),
                    seed: 17,
                    ..learned_cfg(2, 250)
                })
                .unwrap();
                let mut s = 4444u64;
                let mut out = Vec::with_capacity(2_750);
                for i in 0..3_000 {
                    let x = [lcg_normal(&mut s), lcg_normal(&mut s)];
                    let sc = h.step(&x, &[], 1.0, c).pred[0];
                    if i >= 250 {
                        out.push(sc);
                    }
                }
                out
            };
            let base = run(1.0);
            for c in [0.1, 0.001, 1000.1] {
                let scaled = run(c);
                let max_diff = base
                    .iter()
                    .zip(scaled.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_diff < 1e-12,
                    "ENS-04 learned={learned} c={c}: max score diff {max_diff:e}"
                );
            }
        }
    }

    /// CAP-01 / CAP-02 / CAP-05 (c): over-1-GiB HST refusal names both
    /// `max_state_bytes` and `max_total_bytes`; saturated 64-bit byte counts
    /// and unallocatable heights under huge caps return clean `Err` without
    /// panicking or aborting.
    #[test]
    fn cap01_cap02_cap05_hst_over_1gib_overflow_and_fallible_alloc() {
        // CAP-05 (c): height 27 under 1 GiB (~4 GiB) names both caps.
        let over_1gib = HalfSpaceTreesCfg {
            n_trees: 1,
            height: 27,
            max_state_bytes: Some(1 << 30),
            ..cfg()
        };
        let err = HalfSpaceTrees::new(over_1gib).unwrap_err();
        assert!(
            err.contains("max_state_bytes") && err.contains("max_total_bytes"),
            "{err}"
        );

        // CAP-02: height 58 with 33 trees under u64::MAX must refuse cleanly on
        // 64-bit byte-count overflow instead of saturating to u64::MAX and
        // panicking with capacity overflow.
        let overflow = HalfSpaceTreesCfg {
            n_trees: 33,
            height: HST_MAX_HEIGHT,
            max_state_bytes: Some(u64::MAX),
            ..cfg()
        };
        let err = HalfSpaceTrees::new(overflow).unwrap_err();
        assert!(err.contains("overflows"), "{err}");

        // CAP-01 / CAP-02: height 40 (16 TiB per mass array) under a 2^50 cap
        // refuses cleanly via fallible allocation instead of aborting.
        let unalloc = HalfSpaceTreesCfg {
            n_trees: 1,
            height: 40,
            max_state_bytes: Some(1u64 << 50),
            ..cfg()
        };
        let err = HalfSpaceTrees::new(unalloc).unwrap_err();
        assert!(
            err.contains("cannot allocate") || err.contains("overflows"),
            "{err}"
        );
    }
}
