//! Locally scaled normalized conformal prediction (Lei et al. 2018, section 5.2).
//!
//! Scores each taught observation by its scale-normalized out-of-sample residual
//! `R_i = |y_i - pred_i| / s_i` (where `s_i > 0` is the local residual scale of
//! the observation's leaf), retains a bounded sliding window of `(R_i, w_i)`
//! pairs, and computes the exact finite-sample weighted conformal quantile
//! `q_hat(1 - alpha)`:
//!
//! - At equal weights (`w_i = c > 0` for every stored entry):
//!   `k = ceil((n + 1) * coverage)`, returning `R_{(k)}` when `k <= n` and
//!   withholding (`None`) when `k > n` (the exact finite-sample validity
//!   condition `coverage * (n + 1) <= n`).
//! - At unequal weights (Tibshirani et al. 2019's weighted conformal quantile,
//!   with the next row given the window's mean weight `w_bar = W / n` in place
//!   of its own): withholds when `coverage * (n + 1) > n`, otherwise returns
//!   the smallest sorted score `R_{(j)}` whose cumulative weight satisfies
//!   `n * sum_{i <= j} w_{(i)} >= coverage * (n + 1) * W`.
//!
//! The guarantee. At equal weights the coverage is at least `coverage` in
//! finite samples, exactly, whenever the window's scores and the next row's
//! are exchangeable (an online model's residuals are so only approximately,
//! as it learns between them). At unequal weights it is the weighted
//! empirical quantile with the next row's mass set to the mean: Tibshirani
//! et al.'s form for a row of the mean weight, and no exact finite-sample
//! guarantee for others. The mean is chosen so that the interval does not
//! depend on the row's own weight, which a prediction does not read, and so
//! that multiplying every weight by a constant moves no bound.
//!
//! The prediction interval at a query row with prediction `pred` and local scale
//! `s > 0` is `[pred - q_hat * s, pred + q_hat * s]`.
//!
//! Zero `libm` calls, zero `unsafe`, and exact bit-for-bit persistence across
//! platforms.

use std::cmp::Ordering;
use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::hoeffding_tree_regressor::ceil_rows;

/// Default sliding-window size (in positive-weight scored rows) for
/// `hoeffding_tree_regressor` locally scaled normalized conformal calibration.
pub const DEFAULT_LEAF_CONFORMAL_WINDOW_ROWS: usize = 1000;

/// Packed fixed header bytes accounted for one [`NormalizedConformal`] ring.
pub const NORMALIZED_CONFORMAL_HEADER_BYTES: u64 = 48;

/// Packed bytes accounted per `(score, weight)` entry in [`NormalizedConformal`].
pub const NORMALIZED_CONFORMAL_ENTRY_BYTES: u64 = 16;

/// Method used by `hoeffding_tree_regressor` to produce `leaf_interval` bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeafIntervalKind {
    /// Per-leaf bounded DDSketch of raw out-of-sample residuals (`[pred + q(alpha/2), pred + q(1-alpha/2)]`).
    #[default]
    Quantile,
    /// Locally scaled normalized conformal intervals (Lei et al. 2018, section 5.2):
    /// scores `|y - pred| / s(leaf)` over a bounded sliding window and emits
    /// `[pred - q_hat * s(leaf), pred + q_hat * s(leaf)]`.
    Conformal,
}

impl LeafIntervalKind {
    /// Canonical lowercase name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Quantile => "quantile",
            Self::Conformal => "conformal",
        }
    }

    /// Parse a `leaf_interval_kind` word.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "quantile" => Ok(Self::Quantile),
            "conformal" => Ok(Self::Conformal),
            other => Err(format!(
                "leaf_interval_kind must be \"quantile\" or \"conformal\", but it is {other:?}. \
                 Use one of those words."
            )),
        }
    }
}

/// One stored normalized conformity score and its observation weight.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct NormalizedScore {
    pub score: f64,
    pub weight: f64,
}

impl PartialEq for NormalizedScore {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits()
            && self.weight.to_bits() == other.weight.to_bits()
    }
}

#[inline]
fn cmp_entry(a: &NormalizedScore, b: &NormalizedScore) -> Ordering {
    a.score
        .total_cmp(&b.score)
        .then_with(|| a.weight.total_cmp(&b.weight))
}

#[inline]
fn all_weights_equal(entries: &VecDeque<NormalizedScore>) -> bool {
    let Some(first) = entries.front() else {
        return true;
    };
    let w0 = first.weight.to_bits();
    entries.iter().skip(1).all(|e| e.weight.to_bits() == w0)
}

/// Neumaier compensated sum of weights in sorted order (deterministic across
/// live runs and deserialized states, 106-bit effective precision).
fn sum_weights_neumaier(sorted: &[NormalizedScore]) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for e in sorted {
        let t = sum + e.weight;
        if sum.abs() >= e.weight.abs() {
            comp += (sum - t) + e.weight;
        } else {
            comp += (e.weight - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

/// Bounded sliding-window calibrator for locally scaled normalized conformal
/// intervals (Lei et al. 2018, section 5.2).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(from = "SavedNormalizedConformal")]
pub struct NormalizedConformal {
    window_rows: usize,
    entries: VecDeque<NormalizedScore>,
    /// Sorted mirror of `entries` for fast exact quantile queries. Derived on
    /// restore and never serialized.
    #[serde(skip)]
    sorted: Vec<NormalizedScore>,
    /// True iff all stored entries share identical `weight` bit patterns.
    #[serde(skip)]
    equal_weights: bool,
}

#[derive(Deserialize)]
struct SavedNormalizedConformal {
    window_rows: usize,
    entries: VecDeque<NormalizedScore>,
}

impl From<SavedNormalizedConformal> for NormalizedConformal {
    fn from(s: SavedNormalizedConformal) -> Self {
        let mut sorted: Vec<NormalizedScore> = s.entries.iter().copied().collect();
        sorted.sort_by(cmp_entry);
        let equal_weights = all_weights_equal(&s.entries);
        Self {
            window_rows: s.window_rows,
            entries: s.entries,
            sorted,
            equal_weights,
        }
    }
}

impl PartialEq for NormalizedConformal {
    fn eq(&self, other: &Self) -> bool {
        self.window_rows == other.window_rows && self.entries == other.entries
    }
}

impl NormalizedConformal {
    /// Construct an empty calibrator keeping at most `window_rows` (`>= 1`)
    /// normalized scores.
    pub fn new(window_rows: usize) -> Self {
        let cap = window_rows.max(1);
        Self {
            window_rows: cap,
            entries: VecDeque::new(),
            sorted: Vec::new(),
            equal_weights: true,
        }
    }

    /// Configured window capacity in positive-weight scored rows.
    #[inline]
    pub fn window_rows(&self) -> usize {
        self.window_rows
    }

    /// Number of calibration scores currently held.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no calibration score has been recorded yet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// FIFO slice view of stored `(score, weight)` entries (oldest first).
    pub fn entries(&self) -> &VecDeque<NormalizedScore> {
        &self.entries
    }

    /// Worst-case packed bytes reserved for a window of `window_rows` scores.
    #[inline]
    pub const fn reserve_bytes(window_rows: usize) -> u64 {
        NORMALIZED_CONFORMAL_HEADER_BYTES
            .saturating_add((window_rows as u64).saturating_mul(NORMALIZED_CONFORMAL_ENTRY_BYTES))
    }

    /// Exact packed bytes currently held by this calibrator.
    #[inline]
    pub fn bytes(&self) -> u64 {
        Self::reserve_bytes(self.entries.len())
    }

    /// Smallest calibration window `n >= 1` that identifies `coverage`: the
    /// least from which [`Self::quantile`] serves, `coverage * (n + 1) <= n`
    /// in doubles.
    ///
    /// It is formed in integers, whatever the coverage. Above one half a
    /// double is `c = m / 2^53`, `m` whole; let `d = 2^53 - m`. In exact
    /// numbers the condition is `n >= m / d`. The product rounded to nearest is
    /// at most `n`, for `n` in `[2^e, 2^(e + 1))`, up to half a step over it,
    ///
    /// ```text
    /// m (n + 1) <= n 2^53 + 2^e,   that is   n >= (m - 2^e) / d
    /// ```
    ///
    /// (a tie goes to the even double, which every `n` under `2^52` is; the one
    /// coverage with an answer past it, the last double under 1, ties at none).
    /// So 0.9, whose double lies a hair over it, takes 9 rows and
    /// not 10. The half step is at most half the exact answer, so the least
    /// `n` lies in that answer's range `[2^e, 2^(e + 1))` or the one below.
    ///
    /// Returns `None` if `coverage` is not strictly inside `(0, 1)` or the
    /// required window overflows `usize`.
    pub fn min_window_for_coverage(coverage: f64) -> Option<usize> {
        const ONE: u64 = 1 << f64::MANTISSA_DIGITS;
        if !(coverage > 0.0 && coverage < 1.0) {
            return None;
        }
        if coverage <= 0.5 {
            return Some(1);
        }
        // Exact: a double above one half is a whole number of `2^-53`.
        let m = (coverage * ONE as f64) as u64;
        let d = ONE - m;
        let exact = m.div_ceil(d);
        let top = exact.ilog2();
        let mut least = exact;
        for e in top.saturating_sub(1)..=top {
            let from = 1u64 << e;
            let n = from.max((m - from).div_ceil(d));
            if n < 2 * from {
                least = least.min(n);
            }
        }
        usize::try_from(least).ok()
    }

    /// Record one finite non-negative normalized conformity score
    /// `score = |y - pred| / s(leaf)` with positive finite `weight`.
    ///
    /// Non-finite/negative scores and zero/non-positive/non-finite weights are
    /// ignored without mutating state.
    pub fn push(&mut self, score: f64, weight: f64) {
        if !(score.is_finite() && score >= 0.0 && weight.is_finite() && weight >= f64::MIN_POSITIVE)
        {
            return;
        }
        // Normalize `-0.0` to `+0.0` so score bits stay canonical.
        let entry = NormalizedScore {
            score: if score == 0.0 { 0.0 } else { score },
            weight,
        };
        let evicted = if self.entries.len() >= self.window_rows {
            if let Some(old) = self.entries.pop_front() {
                let idx = self
                    .sorted
                    .partition_point(|e| cmp_entry(e, &old) == Ordering::Less);
                debug_assert!(idx < self.sorted.len() && self.sorted[idx] == old);
                if idx < self.sorted.len() {
                    self.sorted.remove(idx);
                }
                true
            } else {
                false
            }
        } else {
            false
        };
        self.entries.push_back(entry);
        let pos = self
            .sorted
            .partition_point(|e| cmp_entry(e, &entry) == Ordering::Less);
        self.sorted.insert(pos, entry);
        if self.entries.len() <= 1 {
            self.equal_weights = true;
        } else if self.equal_weights {
            let w0 = self.entries[0].weight.to_bits();
            self.equal_weights = entry.weight.to_bits() == w0;
        } else if evicted {
            // Re-check when an unequal entry leaves the window so live state
            // stays bit-identical to a restored state.
            self.equal_weights = all_weights_equal(&self.entries);
        }
    }

    /// Like [`Self::push`], first decaying existing stored weights by `lam` in
    /// `(0, 1]`.
    ///
    /// At `lam == 1.0`, identical to [`Self::push`]. Entries whose decayed
    /// weight falls below `f64::MIN_POSITIVE` are dropped so every retained
    /// weight stays strictly positive and finite.
    pub fn push_decayed(&mut self, score: f64, weight: f64, lam: f64) {
        if lam == 1.0 {
            self.push(score, weight);
            return;
        }
        if !(lam.is_finite() && lam > 0.0 && lam < 1.0) {
            return;
        }
        if !(score.is_finite() && score >= 0.0 && weight.is_finite() && weight >= f64::MIN_POSITIVE)
        {
            return;
        }
        let mut kept = VecDeque::with_capacity(self.entries.len().min(self.window_rows));
        for mut e in self.entries.drain(..) {
            e.weight *= lam;
            if e.weight >= f64::MIN_POSITIVE && e.weight.is_finite() {
                kept.push_back(e);
            }
        }
        self.entries = kept;
        self.sorted.clear();
        self.sorted.extend(self.entries.iter().copied());
        self.sorted.sort_by(cmp_entry);
        self.equal_weights = all_weights_equal(&self.entries);
        self.push(score, weight);
    }

    /// Finite-sample conformal quantile `q_hat(coverage)` of the stored
    /// normalized scores (exact at equal weights; the next row at the mean
    /// weight otherwise, as the module docs state), or `None` when the window
    /// holds too few scores to identify `coverage` (`coverage * (n + 1) > n`).
    pub fn quantile(&self, coverage: f64) -> Option<f64> {
        if !(coverage.is_finite() && coverage > 0.0 && coverage < 1.0) || self.sorted.is_empty() {
            return None;
        }
        let n = self.sorted.len();
        let rank = coverage * ((n + 1) as f64);
        if !(rank.is_finite() && rank <= n as f64) {
            return None;
        }
        if self.equal_weights {
            let k = (ceil_rows(rank) as usize).clamp(1, n);
            return Some(self.sorted[k - 1].score);
        }
        let total_w = sum_weights_neumaier(&self.sorted);
        if !(total_w.is_finite() && total_w > 0.0) {
            return None;
        }
        let nf = n as f64;
        let scaled_ok = (nf * total_w).is_finite();
        let target = if scaled_ok { rank * total_w } else { rank / nf };
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;
        for e in &self.sorted {
            let t = sum + e.weight;
            if sum.abs() >= e.weight.abs() {
                comp += (sum - t) + e.weight;
            } else {
                comp += (e.weight - t) + sum;
            }
            sum = t;
            let prefix = sum + comp;
            let reached = if scaled_ok {
                nf * prefix >= target
            } else {
                (prefix / total_w) >= target
            };
            if reached {
                return Some(e.score);
            }
        }
        self.sorted.last().map(|e| e.score)
    }

    /// Locally scaled normalized conformal interval
    /// `[pred - q_hat * scale, pred + q_hat * scale]` for `coverage` in `(0, 1)`.
    ///
    /// Returns `None` when `pred` is non-finite, `scale` is non-finite or
    /// non-positive, the calibration window cannot yet identify `coverage`, or
    /// the interval endpoints overflow.
    pub fn interval(&self, pred: f64, scale: f64, coverage: f64) -> Option<(f64, f64)> {
        if !(pred.is_finite() && scale.is_finite() && scale > 0.0) {
            return None;
        }
        let q = self.quantile(coverage)?;
        let rad = q * scale;
        let lo = pred - rad;
        let hi = pred + rad;
        if rad.is_finite() && lo.is_finite() && hi.is_finite() {
            Some((lo, hi))
        } else {
            None
        }
    }

    /// Structural validity check for restored states.
    pub fn sound(&self, expected_window: usize) -> bool {
        if self.window_rows != expected_window
            || self.window_rows == 0
            || self.entries.len() > self.window_rows
            || self.sorted.len() != self.entries.len()
        {
            return false;
        }
        if !self.entries.iter().all(|e| {
            e.score.is_finite()
                && e.score >= 0.0
                && e.weight.is_finite()
                && e.weight >= f64::MIN_POSITIVE
        }) {
            return false;
        }
        self.sorted
            .windows(2)
            .all(|w| cmp_entry(&w[0], &w[1]) != Ordering::Greater)
    }
}

#[cfg(test)]
mod mutant_tests;
#[cfg(test)]
mod window_tests;
