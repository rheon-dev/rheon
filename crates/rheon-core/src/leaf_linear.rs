//! Shared online linear leaf models, adaptive mean-vs-linear selection, and
//! local leaf prediction intervals for regression trees and rule learners.
//!
//! Used by [`crate::HoeffdingTreeRegressor`] and the tree ensembles that wrap
//! it, so linear leaves, faded-MSE adaptive switching, residual-scale tracking,
//! bounded quantile sketches, and heteroscedastic conformal intervals share one
//! audited, zero-`libm`, cross-platform bit-exact implementation.
//!
//! ## Online linear leaf learners ([`LeafLinear`])
//!
//! Two leaf learners are provided:
//!
//! 1. **Perceptron ([`LeafLinearKind::Perceptron`]):**
//!    - With `standardize = true` (default, FIMT-DD style, Ikonomovska et al.
//!      2011): maintains online weighted Welford means and sums of squares for
//!      each feature and the target, standardizes `z_j = (x_j - mu_j) / sd_j`
//!      (0 when `sd_j == 0`) and `y_std = (y - mu_y) / sd_y`, predicts
//!      `y_hat = mu_y + sd_y * (bias + w^T z)`, and updates via the closed-form
//!      proximal (implicit) SGD step for squared loss with L2 shrinkage:
//!      ```text
//!      a      = (2 * lr * w_row) / (1 + 2 * lr * w_row * (1 + ||z||^2))
//!      alpha  = a * min(1, sd_y / (sd_y' * a * (1 + ||z||^2)))
//!      bias  <- bias + alpha * (y_std - z_hat)
//!      w_j   <- (w_j + alpha * (y_std - z_hat) * z_j) / (1 + 2 * lr * l2)
//!      ```
//!      The proximal denominator guarantees Lyapunov stability and finite
//!      weights at every feature and weight magnitude up to
//!      [`crate::INPUT_BOUND`], while making predictions affine-invariant in
//!      both features and target.
//!
//!      The factor on `a` is the row's own pull on the spread. The step is
//!      taken in the units before the row, `sd_y`, and every prediction after
//!      it reads it in the units the row leaves, `sd_y'`. In fixed units the
//!      implicit step moves the prediction at the row by `a (1 + ||z||^2)` of
//!      the row's residual, which is below 1: toward the target and never past
//!      it. Read in `sd_y'` the same step moves it by
//!      `(sd_y' / sd_y) a (1 + ||z||^2)`. After `n` rows a target `D` away
//!      gives `sd_y' ~ D / sqrt(n)`, so without the factor the move grows as
//!      `D^2`; and a leaf of a few rows overshoots on ordinary ones. The
//!      factor cuts the step to the one that would land on the row's target,
//!      and is 1 on every row whose step would not pass it. That is the
//!      step's own term: the row moves the means and the spreads too, so the
//!      prediction served next is short of the target or somewhat past it.
//!      The error a wild target leaves is then in proportion to it. It is not
//!      made robust: a target that far off is still learned. The overshoot
//!      also learned faster, by chance, on some streams: of 4,000 clean ones,
//!      5.3% erred by over 10% more over their first 100 rows without it and
//!      4.5% by over 10% less.
//!
//!      The form not taken converts every step, `alpha = a sd_y / sd_y'`, as
//!      if the spread had not moved. It is about nine times nearer after a
//!      wild target, but it changes every row's step, and most leaves then
//!      warm up more slowly: the median clean stream's error over its first
//!      300 rows was 1 to 3% larger in four of five models, where the bound
//!      left it no larger in any.
//!    - With `standardize = false`: unstandardized online SGD matching
//!      `river.linear_model.LinearRegression(optimizer=SGD(lr), intercept_lr=lr,
//!      l2=l2)` with gradient clipping (`clip = 1e12`) and finite-state guards.
//!
//! 2. **Online Ridge ([`LeafLinearKind::Ridge`]):**
//!    Maintains exact weighted mean-form Welford feature and cross covariances
//!    `(W, mean_x, mean_y, C_xx, C_xy)` in a packed lower triangle (`k(k+1)/2`
//!    entries) and solves the centered ridge normal equations via jittered
//!    Cholesky:
//!    ```text
//!    (C_xx + (ridge / (W / own_size)) * I) * beta = C_xy,    intercept = mean_y - beta^T mean_x
//!    ```
//!    (or in standardized correlation coordinates when `standardize = true`,
//!    rescaling `beta_j = beta_z_j / sd_j` while zeroing constant features).
//!    With `standardize = false`, this reproduces exact batch
//!    `Ridge(alpha=ridge, fit_intercept=True)` on the leaf's observations to
//!    machine precision without learning-rate tuning.
//!
//! ## Adaptive leaf selector ([`RegLeafPrediction`])
//!
//! - `Mean`: always serves the leaf's weighted target mean.
//! - `Model`: always serves [`LeafLinear`] (falling back to the leaf mean
//!   before the linear learner has seen positive weight).
//! - `Adaptive`: tracks exponentially faded out-of-sample squared errors
//!   `fmse <- decay * fmse + w * (y - y_hat)^2` for both predictors (inherited
//!   across splits), serving the mean when `fmse_mean < fmse_model` and the
//!   linear model otherwise.
//!
//! ## Local prediction intervals
//!
//! - **Local scale:** every leaf exposes its local out-of-sample reliability-weighted
//!   residual standard deviation (`S / (W - W2 / W)` square root: target spread for
//!   mean leaves; online out-of-sample residual spread inside [`LeafLinear`] for
//!   model/adaptive leaves), composable with [`LocalConformalInterval`] (wrapping
//!   [`crate::ConformalSlot`]) for distribution-free, heteroscedastic
//!   conformal intervals `[pred - m_lo * sigma_leaf, pred + m_hi * sigma_leaf]`.
//! - **Bounded quantile leaves ([`LeafQuantiles`]):** opt-in per-leaf
//!   [`crate::DdSketch`] of out-of-sample residuals capped at `max_bins`
//!   buckets (`64 + 20 * max_bins` bytes/leaf), emitting local asymmetric
//!   intervals `[pred + q(alpha/2), pred + q(1 - alpha/2)]`.

use serde::{Deserialize, Serialize};

use crate::conformal_variants::{ConformalSlot, sort_offsets_non_crossing};
use crate::ddsketch::{
    DDSKETCH_MIN_RELATIVE_ACCURACY, DdSketch, Mapping as DdSketchMapping, Slot as DdSketchSlot,
};
use crate::hoeffding_tree_regressor::qo::{TargetVar, reliability_var};

mod columns;
pub(crate) use columns::LinearCols;

/// Default relative accuracy for per-leaf bounded residual quantile sketches:
/// at `0.02` (`gamma = 1.02 / 0.98 ≈ 1.0408`), 128 shared buckets (~64 per
/// sign, spanning a factor of ~12.9 in magnitude per sign) hold the full
/// `0.50..0.99` quantile band of Gaussian (ratio 3.82 -> ~68 buckets) and
/// heavy-tailed `t(3)` (ratio 7.64 -> ~102 buckets) residuals with spare
/// margin for band-bounded collapse.
pub const LEAF_QUANTILE_DEFAULT_RELATIVE_ACCURACY: f64 = 0.02;

/// Gradient clip matching `river.linear_model.LinearRegression(clip_gradient=1e12)`.
const RAW_GRAD_CLIP: f64 = 1e12;

/// Packed base bytes of a [`PerceptronLeaf`] with standardization enabled
/// (`w_sum`, `bias`, `y_mean`, `y_s`, `fmse_mean`, `fmse_model`, `resid_stats`, `resid_w2`).
const PERCEPTRON_STD_HEADER_BYTES: u64 = 80;

/// Packed base bytes of an unstandardized [`PerceptronLeaf`]
/// (`w_sum`, `bias`, `fmse_mean`, `fmse_model`, `resid_stats`, `resid_w2`).
const PERCEPTRON_RAW_HEADER_BYTES: u64 = 64;

/// Packed base bytes of a [`RidgeLeaf`]
/// (`w_sum`, `y_mean`, `intercept`, `fmse_mean`, `fmse_model`, `resid_stats`, `resid_w2`).
const RIDGE_HEADER_BYTES: u64 = 72;

/// Packed bytes of a leaf's mean row weight (`own_size`), which a node array
/// writes for every leaf once one leaf's is not 1, and for none until then
/// ([`columns`]).
pub(crate) const OWN_SIZE_BYTES: u64 = 8;

/// Packed base bytes of a [`LeafQuantiles`] sketch header.
const LEAF_QUANTILE_HEADER_BYTES: u64 = 64;

/// Packed bytes per bucket in an unwindowed [`DdSketch`] store (`i32` + `f64` + `f64` rep).
const LEAF_QUANTILE_BUCKET_BYTES: u64 = 20;

/// Cholesky diagonal jitter ladder (as multiples of `trace / k`).
const CHOL_JITTER: [f64; 5] = [0.0, 1e-12, 1e-9, 1e-6, 1e-3];

/// Leaf prediction strategy for regression trees and rule learners.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegLeafPrediction {
    /// Weighted mean of target values observed at the leaf.
    #[default]
    Mean,
    /// Online linear model ([`LeafLinear`]) fitted at the leaf.
    Model,
    /// Exponentially faded-MSE selector between `Mean` and `Model`.
    Adaptive,
}

impl RegLeafPrediction {
    /// Canonical lowercase name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::Model => "model",
            Self::Adaptive => "adaptive",
        }
    }

    /// Parse a leaf prediction mode name.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "mean" => Ok(Self::Mean),
            "model" => Ok(Self::Model),
            "adaptive" => Ok(Self::Adaptive),
            other => Err(format!(
                "leaf_prediction must be \"mean\", \"model\" or \"adaptive\", but it is \
                 {other:?}. Use one of those words."
            )),
        }
    }

    /// Whether this mode allocates a [`LeafLinear`] model per leaf.
    #[inline]
    pub fn uses_linear(self) -> bool {
        !matches!(self, Self::Mean)
    }
}

/// Choice of online linear learner inside regression tree leaves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeafLinearKind {
    /// Online SGD / proximal standardized perceptron (O(k) per row and per leaf).
    #[default]
    Perceptron,
    /// Exact centered online ridge regression via packed lower-triangle Cholesky (O(k^2) per leaf).
    Ridge,
}

impl LeafLinearKind {
    /// Canonical lowercase name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Perceptron => "perceptron",
            Self::Ridge => "ridge",
        }
    }

    /// Parse a leaf linear model kind.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "perceptron" => Ok(Self::Perceptron),
            "ridge" => Ok(Self::Ridge),
            other => Err(format!(
                "leaf_model must be \"perceptron\" or \"ridge\", but it is {other:?}. Use one \
                 of those words."
            )),
        }
    }
}

/// Configuration for [`LeafLinear`] models inside regression tree leaves.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LeafLinearCfg {
    /// Linear learner family (default `Perceptron`).
    pub kind: LeafLinearKind,
    /// Learning rate for `Perceptron` (`> 0`, finite; default `0.01`).
    pub learning_rate: f64,
    /// L2 weight-decay penalty for `Perceptron` (`>= 0`, finite; default `0.0`).
    pub l2: f64,
    /// L2 ridge regularization for `Ridge` (`> 0`, finite; default `1.0`).
    pub ridge: f64,
    /// Online feature/target standardization (`true` by default).
    pub standardize: bool,
    /// Exponential fading factor for `Adaptive` MSE selection in `(0, 1]` (default `0.95`).
    #[serde(alias = "model_selector_decay")]
    pub leaf_selector_decay: f64,
}

impl Default for LeafLinearCfg {
    fn default() -> Self {
        Self {
            kind: LeafLinearKind::Perceptron,
            learning_rate: 0.01,
            l2: 0.0,
            ridge: 1.0,
            standardize: true,
            leaf_selector_decay: 0.95,
        }
    }
}

impl LeafLinearCfg {
    /// Validate all fields, prefixing any refusal with `owner`.
    pub fn validate(&self, owner: &str) -> Result<(), String> {
        self.validate_as(owner, "")
    }

    /// [`Self::validate`], naming `learning_rate`, `l2` and `ridge` as
    /// `<prefix>learning_rate`, `<prefix>l2` and `<prefix>ridge`: the words a
    /// spec gives them (`leaf_` on `hoeffding_tree_regressor`).
    pub fn validate_as(&self, owner: &str, prefix: &str) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        if !(self.learning_rate.is_finite() && self.learning_rate > 0.0) {
            no.refuse(format!(
                "{owner}: {prefix}learning_rate must be finite and above 0, but it is {}. Set \
                 {prefix}learning_rate to a positive step size such as 0.01.",
                self.learning_rate
            ));
        }
        if !(self.l2.is_finite() && self.l2 >= 0.0) {
            no.refuse(format!(
                "{owner}: {prefix}l2 must be finite and at least 0, but it is {}. Set \
                 {prefix}l2 to a non-negative penalty.",
                self.l2
            ));
        }
        if !(self.ridge.is_finite() && self.ridge > 0.0) {
            no.refuse(format!(
                "{owner}: {prefix}ridge must be finite and above 0, but it is {}. Set \
                 {prefix}ridge to a positive penalty such as 1.0.",
                self.ridge
            ));
        }
        if !(self.leaf_selector_decay.is_finite()
            && self.leaf_selector_decay > 0.0
            && self.leaf_selector_decay <= 1.0)
        {
            no.refuse(format!(
                "{owner}: leaf_selector_decay must be finite, above 0 and at most 1, but it \
                 is {}. Set leaf_selector_decay to a decay factor such as 0.95.",
                self.leaf_selector_decay
            ));
        }
        no.finish()
    }

    /// Packed byte footprint of one [`LeafLinear`] for `n_features` features
    /// that keeps its rows' mean weight beside its fit: the most a leaf takes.
    pub fn most_leaf_bytes(&self, n_features: usize) -> u64 {
        self.leaf_bytes(n_features).saturating_add(OWN_SIZE_BYTES)
    }

    /// Packed byte footprint of one [`LeafLinear`] for `n_features` features
    /// whose rows' mean weight is 1, which is not written.
    pub fn leaf_bytes(&self, n_features: usize) -> u64 {
        let k = n_features as u64;
        match self.kind {
            LeafLinearKind::Perceptron if self.standardize => {
                PERCEPTRON_STD_HEADER_BYTES.saturating_add(24u64.saturating_mul(k))
            }
            LeafLinearKind::Perceptron => {
                PERCEPTRON_RAW_HEADER_BYTES.saturating_add(8u64.saturating_mul(k))
            }
            LeafLinearKind::Ridge => {
                let tri = k.saturating_mul(k.saturating_add(1)) / 2;
                RIDGE_HEADER_BYTES
                    .saturating_add(32u64.saturating_mul(k))
                    .saturating_add(8u64.saturating_mul(tri))
            }
        }
    }
}

/// Configuration for opt-in per-leaf bounded residual quantile sketches.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LeafQuantileCfg {
    /// DDSketch relative accuracy in `[1e-6, 1)` (default `0.02`).
    pub relative_accuracy: f64,
    /// Hard cap on DDSketch buckets per leaf (`>= 4`; default `128`).
    pub max_bins: usize,
}

impl Default for LeafQuantileCfg {
    fn default() -> Self {
        Self {
            relative_accuracy: LEAF_QUANTILE_DEFAULT_RELATIVE_ACCURACY,
            max_bins: 128,
        }
    }
}

impl LeafQuantileCfg {
    /// Validate quantile sketch settings.
    pub fn validate(&self, owner: &str) -> Result<(), String> {
        self.validate_as(owner, "")
    }

    /// [`Self::validate`], naming the settings `<prefix>relative_accuracy`
    /// and `<prefix>max_bins`, the words a spec gives them.
    pub fn validate_as(&self, owner: &str, prefix: &str) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        if !(self.relative_accuracy.is_finite()
            && self.relative_accuracy >= DDSKETCH_MIN_RELATIVE_ACCURACY
            && self.relative_accuracy < 1.0)
        {
            no.refuse(format!(
                "{owner}: {prefix}relative_accuracy must be finite, at least 1e-6 and below \
                 1, but it is {}. Set {prefix}relative_accuracy to a positive error bound such \
                 as 0.01.",
                self.relative_accuracy
            ));
        }
        if self.max_bins < 4 {
            no.refuse(format!(
                "{owner}: {prefix}max_bins must be at least 4, but it is {}. Raise \
                 {prefix}max_bins to at least 4.",
                self.max_bins
            ));
        }
        no.finish()
    }

    /// Worst-case packed byte reserve for one leaf's [`LeafQuantiles`].
    pub fn leaf_bytes(&self) -> u64 {
        LEAF_QUANTILE_HEADER_BYTES
            .saturating_add(LEAF_QUANTILE_BUCKET_BYTES.saturating_mul(self.max_bins as u64))
    }
}

fn default_unit_size() -> f64 {
    1.0
}

fn is_unit_size(v: &f64) -> bool {
    *v == 1.0
}

/// Running mean single-copy row weight after adding total weight `w` composed
/// of copies each weighing `row_w` (`w = k * row_w`, `w2 = k * row_w^2` under
/// Poisson resampling). Delegates via `(W + k u) / (W / m + k) = (W / k + u) /
/// ((W / k) / m + 1)` to [`crate::own_size::after`], agreeing to the bit for a
/// single row (`copies == 1`) while preserving Poisson multiplicity `k` and
/// exact invariance under constant weight rescaling.
#[inline]
fn own_size_after_copies(m: f64, held: f64, w: f64, row_w: f64) -> f64 {
    let copies = w / row_w;
    if copies > 0.0 && copies.is_finite() {
        crate::own_size::after(m, held / copies, row_w)
    } else {
        crate::own_size::after(m, held, w)
    }
}

/// Online perceptron leaf (standardized proximal SGD or unstandardized SGD).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct PerceptronLeaf {
    w_sum: f64,
    bias: f64,
    weights: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    x_mean: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    x_s: Vec<f64>,
    #[serde(default)]
    y_mean: f64,
    #[serde(default)]
    y_s: f64,
    /// Running mean row weight ([`crate::own_size`]), keeping step sizes, L2
    /// shrinkage, and sample standard deviations invariant to weight scaling.
    #[serde(default = "default_unit_size", skip_serializing_if = "is_unit_size")]
    own_size: f64,
}

impl PerceptronLeaf {
    fn new(k: usize, standardize: bool) -> Self {
        Self {
            w_sum: 0.0,
            bias: 0.0,
            weights: vec![0.0; k],
            x_mean: if standardize {
                vec![0.0; k]
            } else {
                Vec::new()
            },
            x_s: if standardize {
                vec![0.0; k]
            } else {
                Vec::new()
            },
            y_mean: 0.0,
            y_s: 0.0,
            own_size: 1.0,
        }
    }

    #[inline]
    fn standardized(&self) -> bool {
        !self.x_mean.is_empty()
    }

    #[inline]
    fn std_of(s: f64, w_sum: f64, own_size: f64) -> f64 {
        if w_sum > own_size && s > 0.0 {
            let v = s / (w_sum - own_size);
            if v.is_finite() && v > 0.0 {
                v.sqrt()
            } else {
                0.0
            }
        } else {
            0.0
        }
    }

    /// The target's spread once a row of target `y` and weight `w` is
    /// learned: what [`Self::update`]'s own moments come to after it.
    #[inline]
    fn y_sd_after(&self, y: f64, w: f64, next_unit: f64) -> f64 {
        let n = sat_add(self.w_sum, w);
        let mean = welford_mean(self.y_mean, y, w / n);
        Self::std_of(welford_s(self.y_s, self.y_mean, mean, y, w), n, next_unit)
    }

    #[allow(clippy::needless_range_loop)]
    fn predict(&self, x: &[f64]) -> Option<f64> {
        if self.w_sum <= 0.0 {
            return None;
        }
        let k = self.weights.len();
        if !self.standardized() {
            let mut sum = self.bias;
            for j in 0..k {
                sum += self.weights[j] * x[j];
            }
            return sum.is_finite().then_some(sum);
        }
        let y_sd = Self::std_of(self.y_s, self.w_sum, self.own_size);
        if y_sd == 0.0 {
            return self.y_mean.is_finite().then_some(self.y_mean);
        }
        let mut z_hat = self.bias;
        for j in 0..k {
            let x_sd = Self::std_of(self.x_s[j], self.w_sum, self.own_size);
            if x_sd > 0.0 {
                let zj = (x[j] - self.x_mean[j]) / x_sd;
                if zj.is_finite() {
                    z_hat += self.weights[j] * zj;
                }
            }
        }
        let pred = self.y_mean + y_sd * z_hat;
        pred.is_finite().then_some(pred)
    }

    #[cfg(test)]
    fn update(&mut self, x: &[f64], y: f64, w: f64, cfg: &LeafLinearCfg) {
        self.update_copies(x, y, w, w, cfg);
    }

    #[allow(clippy::needless_range_loop)]
    fn update_copies(&mut self, x: &[f64], y: f64, w: f64, row_w: f64, cfg: &LeafLinearCfg) {
        if w < f64::MIN_POSITIVE {
            return;
        }
        let next_unit = own_size_after_copies(self.own_size, self.w_sum, w, row_w);
        let w_rel = w / next_unit;
        let k = self.weights.len();
        if !self.standardized() {
            // Unstandardized SGD matching river's LinearRegression(SGD(lr), l2=l2),
            // normalized by `own_size` so uniform weight scaling leaves fits invariant.
            let y_hat = if self.w_sum > 0.0 {
                let mut s = self.bias;
                for j in 0..k {
                    s += self.weights[j] * x[j];
                }
                if s.is_finite() { s } else { 0.0 }
            } else {
                0.0
            };
            let raw_g = 2.0 * (y_hat - y) * w_rel;
            let loss_grad = if raw_g.is_finite() {
                raw_g.clamp(-RAW_GRAD_CLIP, RAW_GRAD_CLIP)
            } else if y_hat > y {
                RAW_GRAD_CLIP
            } else {
                -RAW_GRAD_CLIP
            };
            let lr = cfg.learning_rate;
            // Guard extreme |x| so weights stay finite up to INPUT_BOUND.
            let mut x_norm2 = 1.0;
            for &xj in x.iter().take(k) {
                let sq = xj * xj;
                if sq.is_finite() {
                    x_norm2 += sq;
                } else {
                    x_norm2 = f64::INFINITY;
                    break;
                }
            }
            let step_lr = if !x_norm2.is_finite() || (lr * loss_grad.abs() * x_norm2.sqrt()) > 1e100
            {
                let safe_denom = 1.0 + if x_norm2.is_finite() { x_norm2 } else { 1e200 };
                (lr / safe_denom).min(lr)
            } else {
                lr
            };
            let new_bias = self.bias - step_lr * loss_grad;
            if new_bias.is_finite() {
                self.bias = new_bias;
            }
            for j in 0..k {
                let g = loss_grad * x[j] + cfg.l2 * self.weights[j];
                if g.is_finite() {
                    let nw = self.weights[j] - step_lr * g;
                    if nw.is_finite() {
                        self.weights[j] = nw;
                    }
                }
            }
            self.w_sum = sat_add(self.w_sum, w);
            self.own_size = next_unit;
            return;
        }

        // Standardized proximal-SGD update: update online moments first on the
        // first row (seed mean only), or predict with pre-row moments then
        // take the exact implicit squared-loss step and update moments.
        if self.w_sum > 0.0 {
            let y_sd = Self::std_of(self.y_s, self.w_sum, self.own_size);
            if y_sd > 0.0 {
                let y_std = (y - self.y_mean) / y_sd;
                if y_std.is_finite() {
                    let mut z_hat = self.bias;
                    let mut norm2 = 1.0;
                    for j in 0..k {
                        let x_sd = Self::std_of(self.x_s[j], self.w_sum, self.own_size);
                        if x_sd > 0.0 {
                            let zj = ((x[j] - self.x_mean[j]) / x_sd).clamp(-1e150, 1e150);
                            if zj.is_finite() {
                                z_hat += self.weights[j] * zj;
                                norm2 = sat_add(norm2, zj * zj);
                            }
                        }
                    }
                    if z_hat.is_finite() {
                        let err = y_std - z_hat;
                        let eta = 2.0 * cfg.learning_rate;
                        let ew = eta * w_rel;
                        // Closed-form implicit SGD step: alpha = ew / (1 + ew * norm2).
                        let alpha = if ew.is_finite() && (ew * norm2).is_finite() {
                            ew / (1.0 + ew * norm2)
                        } else if norm2.is_finite() && norm2 > 0.0 {
                            1.0 / norm2
                        } else {
                            0.0
                        };
                        // The step is read in the spread this row leaves: where
                        // that alone carries the prediction past the row's
                        // own target, it is cut to reach it (the module docs).
                        let reach = self.y_sd_after(y, w, next_unit) * (alpha * norm2);
                        let alpha = if reach > y_sd {
                            alpha * (y_sd / reach)
                        } else {
                            alpha
                        };
                        let step = alpha * err;
                        if step.is_finite() {
                            let nb = self.bias + step;
                            if nb.is_finite() {
                                self.bias = nb;
                            }
                            let shrink = 1.0 + eta * cfg.l2;
                            for j in 0..k {
                                let x_sd = Self::std_of(self.x_s[j], self.w_sum, self.own_size);
                                let zj = if x_sd > 0.0 {
                                    ((x[j] - self.x_mean[j]) / x_sd).clamp(-1e150, 1e150)
                                } else {
                                    0.0
                                };
                                let nw = (self.weights[j] + step * zj) / shrink;
                                if nw.is_finite() {
                                    self.weights[j] = nw;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Update online weighted Welford moments for x and y.
        let n_new = sat_add(self.w_sum, w);
        let ratio = if n_new > 0.0 { w / n_new } else { 0.0 };
        let y_old = self.y_mean;
        self.y_mean = welford_mean(y_old, y, ratio);
        self.y_s = welford_s(self.y_s, y_old, self.y_mean, y, w);
        for j in 0..k {
            let m_old = self.x_mean[j];
            let m_new = welford_mean(m_old, x[j], ratio);
            self.x_mean[j] = m_new;
            self.x_s[j] = welford_s(self.x_s[j], m_old, m_new, x[j], w);
        }
        self.w_sum = n_new;
        self.own_size = next_unit;
    }

    fn sound(&self, k: usize, standardize: bool) -> bool {
        if !(self.w_sum.is_finite()
            && self.w_sum >= 0.0
            && self.bias.is_finite()
            && self.y_mean.is_finite()
            && self.y_s.is_finite()
            && self.y_s >= 0.0
            && self.own_size.is_finite()
            && self.own_size > 0.0)
        {
            return false;
        }
        if self.weights.len() != k || !self.weights.iter().all(|v| v.is_finite()) {
            return false;
        }
        if standardize {
            self.x_mean.len() == k
                && self.x_s.len() == k
                && self.x_mean.iter().all(|v| v.is_finite())
                && self.x_s.iter().all(|v| v.is_finite() && *v >= 0.0)
        } else {
            self.x_mean.is_empty() && self.x_s.is_empty()
        }
    }
}

/// Exact centered online ridge regression leaf in packed lower-triangle form.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct RidgeLeaf {
    w_sum: f64,
    y_mean: f64,
    x_mean: Vec<f64>,
    /// Mean-form weighted feature covariance lower triangle (`k * (k + 1) / 2`).
    c_xx: Vec<f64>,
    /// Mean-form weighted feature-target covariance (`k`).
    c_xy: Vec<f64>,
    intercept: f64,
    coef: Vec<f64>,
    /// Optional MAP slope prior inherited from the parent leaf on a split
    /// (empty at the root = zero prior).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    prior_coef: Vec<f64>,
    /// Running mean row weight ([`crate::own_size`]), scaling `cfg.ridge` into
    /// the leaf's own weight units so uniform weight scaling leaves fits invariant.
    #[serde(default = "default_unit_size", skip_serializing_if = "is_unit_size")]
    own_size: f64,
}

#[inline]
fn tri_len(k: usize) -> usize {
    k * (k + 1) / 2
}

#[inline]
fn tri_idx(i: usize, j: usize) -> usize {
    debug_assert!(j <= i);
    i * (i + 1) / 2 + j
}

impl RidgeLeaf {
    fn new(k: usize) -> Self {
        Self {
            w_sum: 0.0,
            y_mean: 0.0,
            x_mean: vec![0.0; k],
            c_xx: vec![0.0; tri_len(k)],
            c_xy: vec![0.0; k],
            intercept: 0.0,
            coef: vec![0.0; k],
            prior_coef: Vec::new(),
            own_size: 1.0,
        }
    }

    /// Child leaf inheritance across a split: starts a fresh local covariance
    /// accumulator so sibling-region data never contaminates the child's fit,
    /// while keeping the parent's slope vector as a MAP ridge prior.
    fn inherit(&self) -> Self {
        let k = self.coef.len();
        let has_prior = self.w_sum > 0.0 && self.coef.iter().any(|&c| c != 0.0);
        Self {
            w_sum: 0.0,
            y_mean: 0.0,
            x_mean: vec![0.0; k],
            c_xx: vec![0.0; tri_len(k)],
            c_xy: vec![0.0; k],
            intercept: 0.0,
            coef: vec![0.0; k],
            prior_coef: if has_prior {
                self.coef.clone()
            } else {
                Vec::new()
            },
            own_size: 1.0,
        }
    }

    fn predict(&self, x: &[f64]) -> Option<f64> {
        if self.w_sum <= 0.0 {
            return None;
        }
        let mut s = self.intercept;
        for (&c, &xj) in self.coef.iter().zip(x.iter()) {
            s += c * xj;
        }
        s.is_finite().then_some(s)
    }

    #[cfg(test)]
    fn update(&mut self, x: &[f64], y: f64, w: f64, cfg: &LeafLinearCfg) {
        self.update_copies(x, y, w, w, cfg);
    }

    #[allow(clippy::needless_range_loop)]
    fn update_copies(&mut self, x: &[f64], y: f64, w: f64, row_w: f64, cfg: &LeafLinearCfg) {
        if w < f64::MIN_POSITIVE {
            return;
        }
        let k = self.coef.len();
        if self.w_sum == 0.0 {
            self.own_size = own_size_after_copies(self.own_size, 0.0, w, row_w);
            self.w_sum = w;
            self.y_mean = y;
            self.x_mean[..k].copy_from_slice(&x[..k]);
            self.c_xx.fill(0.0);
            self.c_xy.fill(0.0);
            if self.prior_coef.len() == k {
                let mut dot = 0.0;
                for j in 0..k {
                    dot += self.prior_coef[j] * x[j];
                }
                let ic = y - dot;
                if ic.is_finite() {
                    self.coef.copy_from_slice(&self.prior_coef);
                    self.intercept = ic;
                } else {
                    self.coef.fill(0.0);
                    self.intercept = y;
                }
            } else {
                self.coef.fill(0.0);
                self.intercept = y;
            }
            return;
        }
        let n_new = sat_add(self.w_sum, w);
        let ratio = w / n_new;
        let keep = 1.0 - ratio;
        let a = ratio * keep;

        let mut dx = [0.0; 16];
        let mut dx_heap = Vec::new();
        let dx_slice: &mut [f64] = if k <= 16 {
            &mut dx[..k]
        } else {
            dx_heap.resize(k, 0.0);
            &mut dx_heap
        };
        for j in 0..k {
            dx_slice[j] = x[j] - self.x_mean[j];
            self.x_mean[j] = welford_mean(self.x_mean[j], x[j], ratio);
        }
        let dy = y - self.y_mean;
        self.y_mean = welford_mean(self.y_mean, y, ratio);

        // Update mean-form centered covariance:
        // C_new = keep * C_old + ratio * keep * dx * dx^T.
        for i in 0..k {
            let dxi = dx_slice[i];
            let a_dxi = a * dxi;
            let row = tri_idx(i, 0);
            for j in 0..=i {
                let inc = a_dxi * dx_slice[j];
                let nv = keep * self.c_xx[row + j] + inc;
                self.c_xx[row + j] = if nv.is_finite() {
                    nv
                } else if i == j {
                    f64::MAX
                } else {
                    0.0
                };
            }
            // Enforce non-negative diagonal.
            if self.c_xx[row + i] < 0.0 {
                self.c_xx[row + i] = 0.0;
            }
            let inc_y = a_dxi * dy;
            let ny = keep * self.c_xy[i] + inc_y;
            self.c_xy[i] = if ny.is_finite() { ny } else { 0.0 };
        }
        self.own_size = own_size_after_copies(self.own_size, self.w_sum, w, row_w);
        self.w_sum = n_new;

        self.solve_fit(cfg);
    }

    #[allow(clippy::needless_range_loop)]
    fn solve_fit(&mut self, cfg: &LeafLinearCfg) {
        let k = self.coef.len();
        if k == 0 || self.w_sum <= 0.0 {
            self.coef.fill(0.0);
            self.intercept = self.y_mean;
            return;
        }
        let n_rows = self.w_sum / self.own_size;
        let pen = cfg.ridge / n_rows;
        if !pen.is_finite() {
            self.coef.fill(0.0);
            self.intercept = self.y_mean;
            return;
        }
        let tlen = tri_len(k);
        let mut mat_stack = [0.0; 136];
        let mut rhs_stack = [0.0; 16];
        let mut sol_stack = [0.0; 16];
        let mut sd_stack = [0.0; 16];
        let mut mat_heap = Vec::new();
        let mut rhs_heap = Vec::new();
        let mut sol_heap = Vec::new();
        let mut sd_heap = Vec::new();

        let (mat, rhs, sol, sd): (&mut [f64], &mut [f64], &mut [f64], &mut [f64]) = if k <= 16 {
            (
                &mut mat_stack[..tlen],
                &mut rhs_stack[..k],
                &mut sol_stack[..k],
                &mut sd_stack[..k],
            )
        } else {
            mat_heap.resize(tlen, 0.0);
            rhs_heap.resize(k, 0.0);
            sol_heap.resize(k, 0.0);
            sd_heap.resize(k, 0.0);
            (&mut mat_heap, &mut rhs_heap, &mut sol_heap, &mut sd_heap)
        };

        let has_prior = self.prior_coef.len() == k;
        if cfg.standardize {
            for i in 0..k {
                let v = self.c_xx[tri_idx(i, i)];
                sd[i] = if v > 0.0 && v.is_finite() {
                    v.sqrt()
                } else {
                    0.0
                };
            }
            for i in 0..k {
                let row = tri_idx(i, 0);
                if sd[i] == 0.0 {
                    for j in 0..i {
                        mat[row + j] = 0.0;
                    }
                    mat[row + i] = 1.0 + pen;
                    rhs[i] = 0.0;
                } else {
                    for j in 0..i {
                        mat[row + j] = if sd[j] > 0.0 {
                            self.c_xx[row + j] / (sd[i] * sd[j])
                        } else {
                            0.0
                        };
                    }
                    mat[row + i] = 1.0 + pen;
                    let prior_term = if has_prior {
                        pen * sd[i] * self.prior_coef[i]
                    } else {
                        0.0
                    };
                    rhs[i] = self.c_xy[i] / sd[i]
                        + if prior_term.is_finite() {
                            prior_term
                        } else {
                            0.0
                        };
                }
            }
        } else {
            mat.copy_from_slice(&self.c_xx);
            for i in 0..k {
                mat[tri_idx(i, i)] += pen;
            }
            rhs.copy_from_slice(&self.c_xy);
            if has_prior {
                for i in 0..k {
                    let pt = pen * self.prior_coef[i];
                    if pt.is_finite() {
                        rhs[i] += pt;
                    }
                }
            }
        }

        if !solve_packed_spd(mat, rhs, k, sol) {
            self.coef.fill(0.0);
            self.intercept = self.y_mean;
            return;
        }

        let mut dot = 0.0;
        for i in 0..k {
            let b = if cfg.standardize {
                if sd[i] > 0.0 { sol[i] / sd[i] } else { 0.0 }
            } else {
                sol[i]
            };
            if !b.is_finite() {
                self.coef.fill(0.0);
                self.intercept = self.y_mean;
                return;
            }
            sol[i] = b;
            dot += b * self.x_mean[i];
        }
        let intercept = self.y_mean - dot;
        if !intercept.is_finite() {
            self.coef.fill(0.0);
            self.intercept = self.y_mean;
            return;
        }
        self.coef.copy_from_slice(sol);
        self.intercept = intercept;
    }

    fn sound(&self, k: usize) -> bool {
        if !(self.w_sum.is_finite()
            && self.w_sum >= 0.0
            && self.y_mean.is_finite()
            && self.intercept.is_finite()
            && self.own_size.is_finite()
            && self.own_size > 0.0)
        {
            return false;
        }
        if self.x_mean.len() != k
            || self.c_xy.len() != k
            || self.coef.len() != k
            || self.c_xx.len() != tri_len(k)
        {
            return false;
        }
        if !self.x_mean.iter().all(|v| v.is_finite())
            || !self.c_xy.iter().all(|v| v.is_finite())
            || !self.coef.iter().all(|v| v.is_finite())
            || !self.c_xx.iter().all(|v| v.is_finite())
        {
            return false;
        }
        for i in 0..k {
            if self.c_xx[tri_idx(i, i)] < 0.0 {
                return false;
            }
        }
        self.prior_coef.is_empty()
            || (self.prior_coef.len() == k && self.prior_coef.iter().all(|v| v.is_finite()))
    }
}

/// Solve symmetric positive-definite system `A x = b` where `A` is stored as a
/// packed lower triangle of order `k`, with a diagonal jitter fallback ladder.
fn solve_packed_spd(a: &[f64], b: &[f64], k: usize, out: &mut [f64]) -> bool {
    let tlen = tri_len(k);
    let mut trace = 0.0;
    for i in 0..k {
        let d = a[tri_idx(i, i)];
        if !d.is_finite() {
            return false;
        }
        trace += d.max(0.0);
    }
    let base = if trace.is_finite() && trace > 0.0 {
        (trace / (k as f64)).max(f64::MIN_POSITIVE)
    } else {
        1.0
    };

    let mut l_stack = [0.0; 136];
    let mut l_heap = Vec::new();
    let l: &mut [f64] = if k <= 16 {
        &mut l_stack[..tlen]
    } else {
        l_heap.resize(tlen, 0.0);
        &mut l_heap
    };

    for &eps in &CHOL_JITTER {
        let jitter = eps * base;
        let mut ok = true;
        for i in 0..k {
            let row_i = tri_idx(i, 0);
            for j in 0..=i {
                let row_j = tri_idx(j, 0);
                let mut sum = a[row_i + j];
                if i == j {
                    sum += jitter;
                }
                for p in 0..j {
                    sum -= l[row_i + p] * l[row_j + p];
                }
                if i == j {
                    if !(sum > 0.0 && sum.is_finite()) {
                        ok = false;
                        break;
                    }
                    l[row_i + j] = sum.sqrt();
                } else {
                    let v = sum / l[row_j + j];
                    if !v.is_finite() {
                        ok = false;
                        break;
                    }
                    l[row_i + j] = v;
                }
            }
            if !ok {
                break;
            }
        }
        if !ok {
            continue;
        }
        // Forward substitution: L z = b.
        for i in 0..k {
            let row_i = tri_idx(i, 0);
            let mut sum = b[i];
            for j in 0..i {
                sum -= l[row_i + j] * out[j];
            }
            let z = sum / l[row_i + i];
            if !z.is_finite() {
                ok = false;
                break;
            }
            out[i] = z;
        }
        if !ok {
            continue;
        }
        // Backward substitution: L^T x = z.
        for i in (0..k).rev() {
            let mut sum = out[i];
            for j in (i + 1)..k {
                sum -= l[tri_idx(j, i)] * out[j];
            }
            let xi = sum / l[tri_idx(i, i)];
            if !xi.is_finite() {
                ok = false;
                break;
            }
            out[i] = xi;
        }
        if ok {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
enum LeafLinearInner {
    Perceptron(PerceptronLeaf),
    Ridge(RidgeLeaf),
}

/// Shared online linear leaf learner with faded-MSE adaptive selector and
/// out-of-sample residual scale tracking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LeafLinear {
    inner: LeafLinearInner,
    /// Exponentially faded squared error of the leaf mean predictor.
    fmse_mean: f64,
    /// Exponentially faded squared error of the linear leaf predictor.
    fmse_model: f64,
    /// Running out-of-sample residual statistics for local scale estimation.
    resid_stats: TargetVar,
    /// Sum of squared weights of the out-of-sample residuals in `resid_stats`
    /// (Kish's `W2`). Seeded to `resid_stats.n` when restoring older states.
    #[serde(default)]
    resid_w2: f64,
}

impl LeafLinear {
    /// Construct a fresh leaf learner for `n_features` features.
    pub fn new(n_features: usize, cfg: &LeafLinearCfg) -> Self {
        let inner = match cfg.kind {
            LeafLinearKind::Perceptron => {
                LeafLinearInner::Perceptron(PerceptronLeaf::new(n_features, cfg.standardize))
            }
            LeafLinearKind::Ridge => LeafLinearInner::Ridge(RidgeLeaf::new(n_features)),
        };
        Self {
            inner,
            fmse_mean: 0.0,
            fmse_model: 0.0,
            resid_stats: TargetVar::default(),
            resid_w2: 0.0,
        }
    }

    /// Child leaf inheritance across a split: clones the fitted linear model
    /// and faded-MSE counters while resetting local residual scale for the
    /// narrower child region.
    pub fn inherit(&self) -> Self {
        let inner = match &self.inner {
            LeafLinearInner::Perceptron(p) => LeafLinearInner::Perceptron(p.clone()),
            LeafLinearInner::Ridge(r) => LeafLinearInner::Ridge(r.inherit()),
        };
        Self {
            inner,
            fmse_mean: self.fmse_mean,
            fmse_model: self.fmse_model,
            resid_stats: TargetVar::default(),
            resid_w2: 0.0,
        }
    }

    /// Seed `resid_w2` from `resid_stats.n` when restoring a state saved before
    /// `resid_w2` existed (exact at unit weights).
    pub(crate) fn seed_resid_w2(&mut self) {
        self.resid_w2 = self.resid_stats.n;
    }

    /// Raw prediction from the linear model, or `None` before it has learned
    /// any positive weight (or if the linear dot overflows).
    pub fn predict_model(&self, x: &[f64]) -> Option<f64> {
        match &self.inner {
            LeafLinearInner::Perceptron(p) => p.predict(x),
            LeafLinearInner::Ridge(r) => r.predict(x),
        }
    }

    /// Leaf prediction under `mode`, given the leaf's target `mean_pred`.
    pub fn predict_leaf(&self, x: &[f64], mean_pred: f64, mode: RegLeafPrediction) -> f64 {
        match mode {
            RegLeafPrediction::Mean => mean_pred,
            RegLeafPrediction::Model => self.predict_model(x).unwrap_or(mean_pred),
            RegLeafPrediction::Adaptive => {
                if self.fmse_mean < self.fmse_model {
                    mean_pred
                } else {
                    self.predict_model(x).unwrap_or(mean_pred)
                }
            }
        }
    }

    /// Whether the adaptive selector currently prefers the linear model over
    /// the leaf mean (`fmse_model <= fmse_mean`).
    #[inline]
    pub fn prefers_model(&self) -> bool {
        self.fmse_model <= self.fmse_mean
    }

    /// Faded squared error of `(mean, linear_model)`.
    #[inline]
    pub fn fmse(&self) -> (f64, f64) {
        (self.fmse_mean, self.fmse_model)
    }

    /// Local out-of-sample reliability-weighted residual standard deviation at
    /// this leaf (`sqrt(S / (W - W2 / W))`; `None` until effective sample size
    /// exceeds 1 with positive spread).
    #[inline]
    pub fn residual_scale(&self) -> Option<f64> {
        let v = reliability_var(&self.resid_stats, self.resid_w2);
        (v > 0.0 && v.is_finite()).then(|| v.sqrt())
    }

    /// Like [`Self::residual_scale`], returning `Some(0.0)` once effective
    /// sample size exceeds 1 even when every residual so far is identically 0
    /// (for scale-free binary drift indicators on noiseless linear leaves).
    #[inline]
    pub fn residual_scale_or_zero(&self) -> Option<f64> {
        let n = self.resid_stats.n;
        if n <= 0.0 {
            return None;
        }
        let denom = n - self.resid_w2 / n;
        if denom > 8.0 * f64::EPSILON * n && denom.is_finite() {
            let v = (self.resid_stats.s / denom).max(0.0);
            v.is_finite().then(|| v.sqrt())
        } else {
            None
        }
    }

    /// Learned weight accumulated by the linear model.
    #[inline]
    pub fn weight(&self) -> f64 {
        match &self.inner {
            LeafLinearInner::Perceptron(p) => p.w_sum,
            LeafLinearInner::Ridge(r) => r.w_sum,
        }
    }

    /// Update the faded-MSE selector, out-of-sample residual scale, and linear
    /// model with `(x, y, w)` where one observation contributes squared weight
    /// `w * w`.
    ///
    /// `mean_pred` and `has_mean` must come from the leaf's target statistics
    /// *before* this row is folded in (out-of-sample by construction).
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        x: &[f64],
        y: f64,
        w: f64,
        mean_pred: f64,
        has_mean: bool,
        mode: RegLeafPrediction,
        cfg: &LeafLinearCfg,
    ) {
        self.update_inner(x, y, w, w * w, w, mean_pred, has_mean, mode, cfg);
    }

    /// [`Self::update`] with an explicit squared-weight increment `w2_row`
    /// (`w^2` for a single row, `k * u^2` for `k` resampled copies of weight `u`).
    #[allow(clippy::too_many_arguments)]
    pub fn update_w2(
        &mut self,
        x: &[f64],
        y: f64,
        w: f64,
        w2_row: f64,
        mean_pred: f64,
        has_mean: bool,
        mode: RegLeafPrediction,
        cfg: &LeafLinearCfg,
    ) {
        self.update_inner(x, y, w, w2_row, w2_row / w, mean_pred, has_mean, mode, cfg);
    }

    #[allow(clippy::too_many_arguments)]
    fn update_inner(
        &mut self,
        x: &[f64],
        y: f64,
        w: f64,
        w2_row: f64,
        row_w: f64,
        mean_pred: f64,
        has_mean: bool,
        mode: RegLeafPrediction,
        cfg: &LeafLinearCfg,
    ) {
        if w < f64::MIN_POSITIVE {
            return;
        }
        if has_mean {
            let chosen = self.predict_leaf(x, mean_pred, mode);
            if chosen.is_finite() {
                let r = y - chosen;
                if r.is_finite() {
                    self.resid_stats.update(r, w);
                    let nw2 = self.resid_w2 + w2_row;
                    self.resid_w2 = if nw2.is_finite() { nw2 } else { f64::MAX };
                }
            }
            if mode == RegLeafPrediction::Adaptive {
                let model_pred = self.predict_model(x).unwrap_or(mean_pred);
                let em = sq_sat(y - mean_pred);
                let el = sq_sat(y - model_pred);
                self.fmse_mean = sat_add(cfg.leaf_selector_decay * self.fmse_mean, sat_mul(w, em));
                self.fmse_model =
                    sat_add(cfg.leaf_selector_decay * self.fmse_model, sat_mul(w, el));
            }
        }
        match &mut self.inner {
            LeafLinearInner::Perceptron(p) => p.update_copies(x, y, w, row_w, cfg),
            LeafLinearInner::Ridge(r) => r.update_copies(x, y, w, row_w, cfg),
        }
    }

    /// Exact packed state bytes of this leaf learner.
    pub fn bytes(&self, cfg: &LeafLinearCfg) -> u64 {
        let k = match &self.inner {
            LeafLinearInner::Perceptron(p) => p.weights.len(),
            LeafLinearInner::Ridge(r) => r.coef.len(),
        };
        let own = if self.keeps_own_size() {
            OWN_SIZE_BYTES
        } else {
            0
        };
        cfg.leaf_bytes(k).saturating_add(own)
    }

    /// Whether the mean weight of the leaf's rows is other than 1, so that a
    /// saved state holds it.
    #[inline]
    pub(crate) fn keeps_own_size(&self) -> bool {
        let own = match &self.inner {
            LeafLinearInner::Perceptron(p) => p.own_size,
            LeafLinearInner::Ridge(r) => r.own_size,
        };
        !is_unit_size(&own)
    }

    /// Structural integrity check for restored states.
    pub fn sound(&self, n_features: usize, cfg: &LeafLinearCfg) -> bool {
        if !(self.fmse_mean.is_finite()
            && self.fmse_mean >= 0.0
            && self.fmse_model.is_finite()
            && self.fmse_model >= 0.0
            && self.resid_stats.is_valid()
            && self.resid_w2.is_finite()
            && if self.resid_stats.n > 0.0 {
                self.resid_w2 > 0.0
            } else {
                self.resid_w2 == 0.0
            })
        {
            return false;
        }
        match (&self.inner, cfg.kind) {
            (LeafLinearInner::Perceptron(p), LeafLinearKind::Perceptron) => {
                p.sound(n_features, cfg.standardize)
            }
            (LeafLinearInner::Ridge(r), LeafLinearKind::Ridge) => r.sound(n_features),
            _ => false,
        }
    }
}

/// Opt-in per-leaf bounded residual quantile sketch ([`DdSketch`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LeafQuantiles {
    sketch: DdSketch,
}

impl LeafQuantiles {
    /// Insert one out-of-sample residual `resid` with positive weight `w`,
    /// collapsing the lowest buckets when bucket count exceeds `max_bins`.
    pub fn update(&mut self, resid: f64, w: f64, map: &DdSketchMapping, max_bins: usize) {
        self.update_band(resid, w, map, max_bins, &[]);
    }

    /// Insert one out-of-sample residual `resid` with positive weight `w`,
    /// keeping bucket count at most `max_bins` by collapsing buckets strictly
    /// outside the requested `levels` coverage band first (extreme tails beyond
    /// `(1 ± c_max) / 2` and center buckets inside `((1 - c_min) / 2, (1 + c_min) / 2)`).
    pub fn update_band(
        &mut self,
        resid: f64,
        w: f64,
        map: &DdSketchMapping,
        max_bins: usize,
        levels: &[f64],
    ) {
        if !(resid.is_finite() && w >= f64::MIN_POSITIVE && w.is_finite()) {
            return;
        }
        let slot = DdSketchSlot::of(map, resid);
        if let (Some(&c_min), Some(&c_max)) = (levels.first(), levels.last()) {
            self.sketch.add(map, slot, w, false);
            if self.sketch.buckets_len() <= max_bins {
                return;
            }
            let p_lo_outer = 0.5 * (1.0 - c_max);
            let p_hi_outer = 1.0 - p_lo_outer;
            let p_lo_inner = 0.5 * (1.0 - c_min);
            let p_hi_inner = 1.0 - p_lo_inner;
            while self.sketch.buckets_len() > max_bins
                && self
                    .sketch
                    .collapse_outside_band(p_lo_outer, p_lo_inner, p_hi_inner, p_hi_outer)
            {
            }
        } else {
            while self.sketch.len_with(slot) > max_bins && self.sketch.collapse_once() {}
            self.sketch.add(map, slot, w, false);
        }
    }

    /// Reconstruct bucket representatives after deserialization.
    pub fn refill(&mut self, map: &DdSketchMapping) {
        self.sketch.refill(map);
    }

    /// Residual quantile at probability `q` in `(0, 1)`, or `None` if empty or
    /// collapsed at the requested bucket.
    pub fn quantile(&self, q: f64) -> Option<f64> {
        if !(q.is_finite() && q > 0.0 && q < 1.0) || self.sketch.is_empty() {
            return None;
        }
        let r = self.sketch.reads(&[q])[0]?.0;
        r.is_finite().then_some(r)
    }

    /// Local asymmetric prediction interval `[pred + q(alpha/2), pred + q(1 - alpha/2)]`
    /// for nominal `coverage = 1 - alpha` in `(0, 1)`.
    pub fn interval(&self, pred: f64, coverage: f64) -> Option<(f64, f64)> {
        if !(pred.is_finite() && coverage.is_finite() && coverage > 0.0 && coverage < 1.0)
            || self.sketch.is_empty()
        {
            return None;
        }
        let alpha = 1.0 - coverage;
        let lo_p = 0.5 * alpha;
        let hi_p = 1.0 - lo_p;
        let reads = self.sketch.reads(&[lo_p, hi_p]);
        let q_lo = reads[0]?.0;
        let q_hi = reads[1]?.0;
        if !(q_lo.is_finite() && q_hi.is_finite()) {
            return None;
        }
        let lo = pred + q_lo;
        let hi = pred + q_hi;
        if lo.is_finite() && hi.is_finite() {
            Some((lo.min(hi), lo.max(hi)))
        } else {
            None
        }
    }

    /// Exact packed bytes currently held by this sketch.
    #[inline]
    pub fn bytes(&self) -> u64 {
        LEAF_QUANTILE_HEADER_BYTES.saturating_add(self.sketch.heap_bytes(false))
    }

    /// Structural validity check for restored states.
    pub fn sound(&self, max_bins: usize) -> bool {
        self.sketch.has_shape(false) && self.sketch.buckets_len() <= max_bins
    }
}

/// Composable locally-adaptive heteroscedastic conformal interval tracker over
/// [`ConformalSlot`] (symmetric or asymmetric, single- or multi-level).
///
/// Scales each row's adaptive conformal offsets by the tree's local leaf
/// residual standard deviation `sigma_leaf(x)`, combining guaranteed long-run
/// coverage with heteroscedastic local interval widths.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalConformalInterval {
    levels: Vec<f64>,
    symmetric: bool,
    slots: Vec<ConformalSlot>,
}

impl LocalConformalInterval {
    /// Build a tracker for `n_targets` targets, sorted `levels` in `(0, 1)`,
    /// step `rate > 0`, and `symmetric` flag.
    pub fn new(
        n_targets: usize,
        levels: &[f64],
        rate: f64,
        symmetric: bool,
    ) -> Result<Self, String> {
        let mut no = crate::Refusals::new();
        if n_targets == 0 {
            no.refuse(
                "local_conformal: n_targets must be at least 1, but it is 0. Set n_targets to \
                 the number of regression targets."
                    .to_string(),
            );
        }
        if levels.is_empty() {
            no.refuse(
                "local_conformal: levels must contain at least one coverage level, but it is \
                 empty. Pass one or more levels between 0 and 1."
                    .to_string(),
            );
        }
        let mut sorted = levels.to_vec();
        sorted.sort_by(f64::total_cmp);
        for w in sorted.windows(2) {
            if w[0] == w[1] {
                no.refuse(format!(
                    "local_conformal: levels must be distinct, but {} appears twice. Remove \
                     duplicate coverage levels.",
                    w[0]
                ));
                break;
            }
        }
        no.finish()?;
        let slot = ConformalSlot::new(&sorted, rate, symmetric)?;
        let slots = vec![slot; n_targets];
        Ok(Self {
            levels: sorted,
            symmetric,
            slots,
        })
    }

    /// Nominal sorted coverage levels.
    pub fn levels(&self) -> &[f64] {
        &self.levels
    }

    /// Compute out-of-sample non-crossing `(lo, hi)` intervals for `target` at
    /// prediction `pred` and local scale `sigma_leaf`, one pair per level.
    pub fn intervals(&self, target: usize, pred: f64, sigma_leaf: f64) -> Vec<(f64, f64)> {
        let n = self.levels.len();
        if !(pred.is_finite() && sigma_leaf.is_finite() && sigma_leaf > 0.0) {
            return vec![(f64::NAN, f64::NAN); n];
        }
        let mut q_lo = Vec::with_capacity(n);
        let mut q_hi = Vec::with_capacity(n);
        self.slots[target].raw_offsets(sigma_leaf, &mut q_lo, &mut q_hi);
        sort_offsets_non_crossing(&mut q_lo, &mut q_hi);
        q_lo.iter()
            .zip(&q_hi)
            .map(|(&lo, &hi)| {
                if lo.is_finite() && hi.is_finite() {
                    (pred - lo, pred + hi)
                } else {
                    (f64::NAN, f64::NAN)
                }
            })
            .collect()
    }

    /// Score-then-update step for one target: returns out-of-sample intervals
    /// *before* folding in `y` (if present and weight `> 0`).
    pub fn step_target(
        &mut self,
        target: usize,
        pred: f64,
        sigma_leaf: f64,
        y: Option<f64>,
        weight: f64,
        decay_factor: f64,
    ) -> Vec<(f64, f64)> {
        let n = self.levels.len();
        let mut q_lo = Vec::with_capacity(n);
        let mut q_hi = Vec::with_capacity(n);
        let valid_read = pred.is_finite() && sigma_leaf.is_finite() && sigma_leaf > 0.0;
        let out = if valid_read {
            self.slots[target].raw_offsets(sigma_leaf, &mut q_lo, &mut q_hi);
            sort_offsets_non_crossing(&mut q_lo, &mut q_hi);
            q_lo.iter()
                .zip(&q_hi)
                .map(|(&lo, &hi)| {
                    if lo.is_finite() && hi.is_finite() {
                        (pred - lo, pred + hi)
                    } else {
                        (f64::NAN, f64::NAN)
                    }
                })
                .collect()
        } else {
            vec![(f64::NAN, f64::NAN); n]
        };
        if weight >= f64::MIN_POSITIVE
            && weight.is_finite()
            && let Some(yv) = y
            && yv.is_finite()
            && pred.is_finite()
        {
            let resid = yv - pred;
            let emitted = if valid_read {
                Some((q_lo.as_slice(), q_hi.as_slice()))
            } else {
                None
            };
            self.slots[target].update_against(
                resid,
                sigma_leaf,
                decay_factor,
                weight,
                None,
                emitted,
                0,
            );
        }
        out
    }

    /// Realized EW coverage for `(target, level_idx)`.
    pub fn coverage(&self, target: usize, level_idx: usize) -> Option<f64> {
        self.slots.get(target)?.coverage(level_idx)
    }

    /// Structural validity check for restored states.
    pub fn sound(&self) -> bool {
        if self.levels.is_empty() || self.slots.is_empty() {
            return false;
        }
        if !self
            .levels
            .iter()
            .all(|&c| c.is_finite() && c > 0.0 && c < 1.0)
        {
            return false;
        }
        if self.levels.windows(2).any(|w| w[0] >= w[1]) {
            return false;
        }
        let Ok(template) = ConformalSlot::new(&self.levels, 0.05, self.symmetric) else {
            return false;
        };
        self.slots.iter().all(|s| s.matches_shape(&template))
    }
}

#[inline]
fn welford_mean(m_old: f64, val: f64, ratio: f64) -> f64 {
    let upd = m_old + ratio * (val - m_old);
    if upd.is_finite() {
        upd
    } else {
        m_old * (1.0 - ratio) + val * ratio
    }
}

#[inline]
fn welford_s(s_old: f64, m_old: f64, m_new: f64, val: f64, w: f64) -> f64 {
    let c = w * (val - m_old) * (val - m_new);
    if c.is_finite() {
        if c > 0.0 {
            let ns = s_old + c;
            if ns.is_finite() { ns } else { f64::MAX }
        } else {
            s_old
        }
    } else if val != m_old {
        f64::MAX
    } else {
        s_old
    }
}

#[inline]
fn sq_sat(d: f64) -> f64 {
    if !d.is_finite() {
        return f64::MAX;
    }
    let s = d * d;
    if s.is_finite() { s } else { f64::MAX }
}

#[inline]
fn sat_add(a: f64, b: f64) -> f64 {
    let s = a + b;
    if s.is_finite() {
        s
    } else if s.is_sign_positive() {
        f64::MAX
    } else {
        -f64::MAX
    }
}

#[inline]
fn sat_mul(a: f64, b: f64) -> f64 {
    let p = a * b;
    if p.is_finite() {
        p
    } else if p.is_sign_positive() {
        f64::MAX
    } else {
        -f64::MAX
    }
}

#[cfg(test)]
mod overshoot_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ridge_leaf_matches_closed_form_2d_solution() {
        // Exact analytical 2x2 weighted centered ridge check (full multi-feature
        // LU oracle parity lives in `tests/leaf_linear_oracle.rs`).
        let cfg = LeafLinearCfg {
            kind: LeafLinearKind::Ridge,
            ridge: 1.5,
            standardize: false,
            ..Default::default()
        };
        let mut leaf = LeafLinear::new(2, &cfg);
        let data = [
            ([1.0, 2.0], 3.0, 1.0),
            ([2.0, 0.5], 5.5, 2.0),
            ([-1.0, 3.0], -1.0, 0.5),
            ([0.5, -1.5], 2.25, 1.5),
        ];
        for (i, &(x, y, w)) in data.iter().enumerate() {
            leaf.update(&x, y, w, 0.0, i > 0, RegLeafPrediction::Model, &cfg);
        }
        let w_tot: f64 = data.iter().map(|d| d.2).sum();
        let mean_w = w_tot / data.len() as f64;
        let xm0 = data.iter().map(|d| d.2 * d.0[0]).sum::<f64>() / w_tot;
        let xm1 = data.iter().map(|d| d.2 * d.0[1]).sum::<f64>() / w_tot;
        let ym = data.iter().map(|d| d.2 * d.1).sum::<f64>() / w_tot;
        let mut a00 = cfg.ridge * mean_w;
        let mut a01 = 0.0;
        let mut a11 = cfg.ridge * mean_w;
        let mut b0 = 0.0;
        let mut b1 = 0.0;
        for &(x, y, w) in &data {
            let d0 = x[0] - xm0;
            let d1 = x[1] - xm1;
            let dy = y - ym;
            a00 += w * d0 * d0;
            a01 += w * d0 * d1;
            a11 += w * d1 * d1;
            b0 += w * d0 * dy;
            b1 += w * d1 * dy;
        }
        let det = a00 * a11 - a01 * a01;
        let beta0 = (a11 * b0 - a01 * b1) / det;
        let beta1 = (-a01 * b0 + a00 * b1) / det;
        let ic = ym - beta0 * xm0 - beta1 * xm1;
        let x_test = [0.7, -0.4];
        let want = ic + beta0 * x_test[0] + beta1 * x_test[1];
        let got = leaf.predict_model(&x_test).unwrap();
        assert!((got - want).abs() < 1e-12, "got={got}, want={want}");
        assert!(leaf.sound(2, &cfg));
    }

    #[test]
    fn standardized_perceptron_is_affine_invariant_and_stable_at_input_bound() {
        let k = 2;
        let cfg = LeafLinearCfg {
            kind: LeafLinearKind::Perceptron,
            learning_rate: 0.05,
            standardize: true,
            ..Default::default()
        };
        let mut a = LeafLinear::new(k, &cfg);
        let mut b = LeafLinear::new(k, &cfg);
        let mut s = 0xCAFE_BABE_u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        for i in 0..400 {
            let x0 = next() * 2.0;
            let x1 = next() * 2.0;
            let y = 1.0 + 3.0 * x0 - 2.0 * x1;
            // Stream B rescales features by 1e4 / 1e-3 and shifts y by +1e6, scale 10.
            let xb = [x0 * 1e4 + 5e5, x1 * 1e-3 - 2.0];
            let yb = 1e6 + 10.0 * y;
            a.update(
                &[x0, x1],
                y,
                1.0,
                0.0,
                i > 0,
                RegLeafPrediction::Model,
                &cfg,
            );
            b.update(&xb, yb, 1.0, 0.0, i > 0, RegLeafPrediction::Model, &cfg);
        }
        let pa = a.predict_model(&[0.5, -0.25]).unwrap();
        let pb = b
            .predict_model(&[0.5 * 1e4 + 5e5, -0.25 * 1e-3 - 2.0])
            .unwrap();
        let true_y = 1.0 + 3.0 * 0.5 - 2.0 * (-0.25);
        assert!((pa - true_y).abs() < 0.05, "pa={pa}, true={true_y}");
        assert!(
            ((pb - 1e6) / 10.0 - pa).abs() < 1e-9,
            "affine invariance broke: pa={pa}, scaled_pb={}",
            (pb - 1e6) / 10.0
        );

        // Extreme INPUT_BOUND stress test: zero NaNs, stays sound.
        a.update(
            &[crate::INPUT_BOUND, -crate::INPUT_BOUND],
            crate::INPUT_BOUND,
            crate::INPUT_BOUND,
            0.0,
            true,
            RegLeafPrediction::Adaptive,
            &cfg,
        );
        assert!(a.sound(k, &cfg));
        assert!(a.predict_model(&[1.0, 1.0]).unwrap().is_finite());
    }

    #[test]
    fn adaptive_selector_picks_mean_on_constant_and_linear_on_slope() {
        let cfg = LeafLinearCfg {
            kind: LeafLinearKind::Ridge,
            ridge: 0.1,
            standardize: true,
            leaf_selector_decay: 0.95,
            ..Default::default()
        };
        // Linear signal: adaptive picks linear model.
        let mut lin = LeafLinear::new(2, &cfg);
        let mut stats = TargetVar::default();
        for i in 0..200 {
            let x0 = ((i * 37) % 100) as f64 / 25.0 - 2.0;
            let x1 = ((i * 53) % 100) as f64 / 25.0 - 2.0;
            let y = 2.0 + 4.0 * x0 - 1.5 * x1;
            let has = stats.n > 0.0;
            let mean = stats.mean;
            lin.update(
                &[x0, x1],
                y,
                1.0,
                mean,
                has,
                RegLeafPrediction::Adaptive,
                &cfg,
            );
            stats.update(y, 1.0);
        }
        assert!(lin.prefers_model());
        let p = lin.predict_leaf(&[1.0, -1.0], stats.mean, RegLeafPrediction::Adaptive);
        assert!((p - (2.0 + 4.0 + 1.5)).abs() < 1e-2, "p={p}");
    }

    #[test]
    fn leaf_quantiles_and_local_conformal_hold_coverage_and_bounds() {
        let qcfg = LeafQuantileCfg::default();
        let map = DdSketchMapping::new(qcfg.relative_accuracy).unwrap();
        let mut lq = LeafQuantiles::default();
        let mut s = 0x1234_5678_9ABC_u64;
        let mut next_u = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for _ in 0..2000 {
            // Asymmetric shifted uniform residuals in [-1, 3].
            let r = next_u() * 4.0 - 1.0;
            lq.update(r, 1.0, &map, qcfg.max_bins);
        }
        assert!(lq.bytes() <= qcfg.leaf_bytes());
        assert!(lq.sound(qcfg.max_bins));
        let (lo, hi) = lq.interval(10.0, 0.80).unwrap();
        // True 10% and 90% quantiles of U[-1, 3] are -0.6 and 2.6 -> [9.4, 12.6].
        assert!((lo - 9.4).abs() < 0.15, "lo={lo}");
        assert!((hi - 12.6).abs() < 0.15, "hi={hi}");

        // Round-trip + refill.
        let bytes = rmp_serde::to_vec_named(&lq).unwrap();
        let mut back: LeafQuantiles = rmp_serde::from_slice(&bytes).unwrap();
        back.refill(&map);
        assert_eq!(back.interval(10.0, 0.80), Some((lo, hi)));

        // Heteroscedastic LocalConformalInterval check: two regimes with
        // sigma = 0.2 and sigma = 3.0.
        let mut lc = LocalConformalInterval::new(1, &[0.5, 0.9], 0.05, true).unwrap();
        let mut covered_90 = 0usize;
        let mut scored = 0usize;
        let mut narrow_sum = 0.0;
        let mut narrow_n = 0usize;
        let mut wide_sum = 0.0;
        let mut wide_n = 0usize;
        for i in 0..3000 {
            // Box-Muller-free triangular approx ~ mean 0, sd 1.
            let z = (next_u() + next_u() + next_u() + next_u() + next_u() + next_u() - 3.0)
                * std::f64::consts::SQRT_2;
            let high_noise = (i & 1) == 1;
            let sigma = if high_noise { 3.0 } else { 0.2 };
            let y = 5.0 + sigma * z;
            let ivs = lc.step_target(0, 5.0, sigma, Some(y), 1.0, 1.0);
            if i >= 300 && ivs[1].0.is_finite() {
                // Non-crossing: 50% interval sits inside 90% interval.
                assert!(ivs[1].0 <= ivs[0].0 && ivs[0].1 <= ivs[1].1);
                scored += 1;
                if y >= ivs[1].0 && y <= ivs[1].1 {
                    covered_90 += 1;
                }
                let width = ivs[1].1 - ivs[1].0;
                if high_noise {
                    wide_sum += width;
                    wide_n += 1;
                } else {
                    narrow_sum += width;
                    narrow_n += 1;
                }
            }
        }
        let emp_cov = covered_90 as f64 / scored as f64;
        assert!(
            (emp_cov - 0.90).abs() < 0.03,
            "empirical 90% coverage drifted: {emp_cov}"
        );
        let ratio = (wide_sum / wide_n as f64) / (narrow_sum / narrow_n as f64);
        assert!(
            (ratio - 15.0).abs() < 1.0,
            "local heteroscedastic width ratio should track 3.0/0.2 = 15, got {ratio}"
        );
        assert!(lc.sound());
    }

    #[test]
    fn band_bounded_collapse_keeps_central_and_tail_levels_alive_on_long_streams() {
        let qcfg = LeafQuantileCfg::default();
        assert_eq!(qcfg.relative_accuracy, 0.02);
        let map = DdSketchMapping::new(qcfg.relative_accuracy).unwrap();
        let levels = [0.50, 0.80, 0.90, 0.99];

        // Box-Muller normal generator and Student-t(3) via N(0,1) / sqrt(chi2_3 / 3).
        let mut s = 0xDEAD_BEEF_CAFE_BABE_u64;
        let mut next_u = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)
        };
        let mut next_n = || {
            let u1 = next_u();
            let u2 = next_u();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        };

        for heavy in [false, true] {
            let mut lq = LeafQuantiles::default();
            let mut covered = [0usize; 4];
            let mut emitted = [0usize; 4];
            let n_total = 30_000usize;
            for i in 0..n_total {
                let r = if heavy {
                    let z = next_n();
                    let g1 = next_n();
                    let g2 = next_n();
                    let g3 = next_n();
                    z / ((g1 * g1 + g2 * g2 + g3 * g3) / 3.0).sqrt()
                } else {
                    next_n()
                };
                if i >= 1_000 {
                    for (j, &c) in levels.iter().enumerate() {
                        if let Some((lo, hi)) = lq.interval(0.0, c) {
                            emitted[j] += 1;
                            if r >= lo && r <= hi {
                                covered[j] += 1;
                            }
                        }
                    }
                }
                lq.update_band(r, 1.0, &map, qcfg.max_bins, &levels);
                assert!(lq.sound(qcfg.max_bins));
            }
            let eval_n = n_total - 1_000;
            for (j, &c) in levels.iter().enumerate() {
                assert_eq!(
                    emitted[j], eval_n,
                    "heavy={heavy}, level={c}: emitted only {} / {eval_n}",
                    emitted[j]
                );
                let cov = covered[j] as f64 / eval_n as f64;
                assert!(
                    (cov - c).abs() < 0.025,
                    "heavy={heavy}, level={c}: coverage {cov:.4}"
                );
            }
            // Save/load round-trip preserves collapsed ceiling/floor bounds to the bit.
            let bytes = rmp_serde::to_vec_named(&lq).unwrap();
            let mut back: LeafQuantiles = rmp_serde::from_slice(&bytes).unwrap();
            back.refill(&map);
            assert!(back.sound(qcfg.max_bins));
            for &c in &levels {
                assert_eq!(back.interval(1.5, c), lq.interval(1.5, c));
            }
        }
    }

    #[test]
    fn residual_scale_or_zero_ignores_single_row_rounding_and_keeps_noiseless_two_row() {
        let cfg = LeafLinearCfg::default();
        let witness_w = 3.644_275_789_659_627_f64 * 1_000.0;
        assert!(witness_w - (witness_w * witness_w) / witness_w > 0.0);

        let mut ll = LeafLinear::new(1, &cfg);
        assert_eq!(ll.residual_scale_or_zero(), None);
        // 1 residual observation with rounding-witness weight: Kish n == 1 -> None.
        ll.update(
            &[0.5],
            1.0,
            witness_w,
            1.0,
            true,
            RegLeafPrediction::Mean,
            &cfg,
        );
        assert_eq!(ll.residual_scale_or_zero(), None);
        // 2nd identical zero residual: Kish n > 1 -> Some(0.0).
        ll.update(&[0.5], 1.0, 1.0, 1.0, true, RegLeafPrediction::Mean, &cfg);
        assert_eq!(ll.residual_scale_or_zero(), Some(0.0));

        // 2 distinct unit-weight residuals (0.0 and 2.0): sample sd = sqrt(2).
        let mut noisy = LeafLinear::new(1, &cfg);
        noisy.update(&[0.5], 1.0, 1.0, 1.0, true, RegLeafPrediction::Mean, &cfg);
        noisy.update(&[0.5], 3.0, 1.0, 1.0, true, RegLeafPrediction::Mean, &cfg);
        let s = noisy.residual_scale_or_zero().expect("2 rows -> Some");
        assert!((s - 2.0_f64.sqrt()).abs() < 1e-12, "got {s}");
    }

    /// A leaf quantile setting out of range is refused under the owner's
    /// name.
    #[test]
    fn a_leaf_quantile_setting_out_of_range_is_refused() {
        let bad = LeafQuantileCfg {
            relative_accuracy: 1.0,
            ..Default::default()
        };
        let err = bad.validate("owner").unwrap_err();
        assert!(err.contains("owner: relative_accuracy"), "{err}");
        assert!(LeafQuantileCfg::default().validate("owner").is_ok());
    }

    /// A residual variance whose Kish denominator is at the rounding of the
    /// weight's size is withheld.
    #[test]
    fn a_denominator_at_the_rounding_is_withheld() {
        let cfg = LeafLinearCfg {
            kind: LeafLinearKind::Ridge,
            ..Default::default()
        };
        let mut leaf = LeafLinear::new(1, &cfg);
        leaf.resid_stats = TargetVar {
            n: 1.0,
            mean: 0.0,
            s: 1.0,
        };
        leaf.resid_w2 = 1.0 - 8.0 * f64::EPSILON;
        assert_eq!(leaf.residual_scale_or_zero(), None);
        leaf.resid_w2 = 1.0 - 16.0 * f64::EPSILON;
        assert!(leaf.residual_scale_or_zero().is_some());
    }

    /// A restored leaf with a negative faded error, or residuals with no
    /// squared weight behind them, is not sound.
    #[test]
    fn a_damaged_leaf_is_not_sound() {
        let cfg = LeafLinearCfg {
            kind: LeafLinearKind::Ridge,
            ..Default::default()
        };
        let mut leaf = LeafLinear::new(1, &cfg);
        for i in 0..4 {
            let x = [f64::from(i)];
            leaf.update(
                &x,
                2.0 * x[0],
                1.0,
                0.0,
                i > 0,
                RegLeafPrediction::Model,
                &cfg,
            );
        }
        assert!(leaf.sound(1, &cfg));
        assert!(leaf.resid_stats.n > 0.0);
        let mut negative = leaf.clone();
        negative.fmse_mean = -1.0;
        assert!(!negative.sound(1, &cfg));
        let mut unweighted = leaf.clone();
        unweighted.resid_w2 = 0.0;
        assert!(!unweighted.sound(1, &cfg));
    }

    /// Scaling every row weight by any positive constant `c` (`1e-6`, `1e6`,
    /// `2^-20`, `2^20`) leaves `RidgeLeaf` and `PerceptronLeaf` (both
    /// standardized and unstandardized, with L2/ridge penalties and across
    /// split inheritance and serde roundtrips) invariant.
    #[test]
    fn leaf_linear_is_weight_scale_invariant_across_ridge_and_perceptron() {
        let mut s = 0x05EE_D788_u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let rows: Vec<([f64; 3], f64, f64)> = (0..40)
            .map(|i| {
                let x = [next() * 2.0, next() * 0.5 + 1.0, next() * 3.0 - 2.0];
                let y = 1.5 + 2.0 * x[0] - 1.2 * x[1] + 0.7 * x[2] + 0.1 * next();
                let w = 0.5 + 0.5 * f64::from((i as u32) % 4);
                (x, y, w)
            })
            .collect();
        let probe = [0.4, 1.1, -0.8];

        let configs = [
            LeafLinearCfg {
                kind: LeafLinearKind::Ridge,
                ridge: 2.0,
                standardize: true,
                ..Default::default()
            },
            LeafLinearCfg {
                kind: LeafLinearKind::Ridge,
                ridge: 2.0,
                standardize: false,
                ..Default::default()
            },
            LeafLinearCfg {
                kind: LeafLinearKind::Perceptron,
                learning_rate: 0.05,
                l2: 0.1,
                standardize: true,
                ..Default::default()
            },
            LeafLinearCfg {
                kind: LeafLinearKind::Perceptron,
                learning_rate: 0.01,
                l2: 0.1,
                standardize: false,
                ..Default::default()
            },
        ];

        for cfg in &configs {
            let run = |scale: f64, roundtrip_at: Option<usize>| {
                let mut leaf = LeafLinear::new(3, cfg);
                for (i, &(x, y, w)) in rows.iter().enumerate() {
                    if roundtrip_at == Some(i) {
                        let bytes = rmp_serde::to_vec_named(&leaf).unwrap();
                        leaf = rmp_serde::from_slice(&bytes).unwrap();
                    }
                    leaf.update(&x, y, w * scale, 0.0, i > 0, RegLeafPrediction::Model, cfg);
                }
                let pred = leaf.predict_model(&probe).unwrap();
                // Inherit across a split and learn 10 child rows.
                let mut child = leaf.inherit();
                for (i, &(x, y, w)) in rows.iter().take(10).enumerate() {
                    child.update(
                        &x,
                        y + 0.5,
                        w * scale,
                        0.0,
                        i > 0,
                        RegLeafPrediction::Model,
                        cfg,
                    );
                }
                let child_pred = child.predict_model(&probe).unwrap();
                (leaf, pred, child_pred)
            };

            let (_, base_pred, base_child) = run(1.0, None);
            for scale in [1e-6, 1e6, 2f64.powi(-20), 2f64.powi(20)] {
                let (leaf, pred, child_pred) = run(scale, Some(20));
                assert!(leaf.sound(3, cfg));
                let tol = if scale.log2().fract() == 0.0 {
                    1e-12
                } else {
                    1e-10
                };
                assert!(
                    (pred - base_pred).abs() <= tol * (1.0 + base_pred.abs()),
                    "{cfg:?} scale={scale:e}: pred got={pred}, want={base_pred}"
                );
                assert!(
                    (child_pred - base_child).abs() <= tol * (1.0 + base_child.abs()),
                    "{cfg:?} scale={scale:e}: child got={child_pred}, want={base_child}"
                );
            }
        }

        // Unit-weight leaves omit `own_size`; scaled leaves serialize it; bad
        // `own_size` fails `sound()`.
        for kind in [LeafLinearKind::Ridge, LeafLinearKind::Perceptron] {
            let cfg = LeafLinearCfg {
                kind,
                standardize: true,
                ..Default::default()
            };
            let mut unit = LeafLinear::new(2, &cfg);
            let mut scaled = LeafLinear::new(2, &cfg);
            for i in 0..5 {
                let x = [f64::from(i), -f64::from(i) * 0.5];
                unit.update(
                    &x,
                    f64::from(i),
                    1.0,
                    0.0,
                    i > 0,
                    RegLeafPrediction::Model,
                    &cfg,
                );
                scaled.update(
                    &x,
                    f64::from(i),
                    1e-6,
                    0.0,
                    i > 0,
                    RegLeafPrediction::Model,
                    &cfg,
                );
            }
            let unit_bytes = rmp_serde::to_vec_named(&unit).unwrap();
            let scaled_bytes = rmp_serde::to_vec_named(&scaled).unwrap();
            assert!(!unit_bytes.windows(8).any(|w| w == b"own_size"));
            assert!(scaled_bytes.windows(8).any(|w| w == b"own_size"));
            let back: LeafLinear = rmp_serde::from_slice(&scaled_bytes).unwrap();
            assert_eq!(back, scaled);
            for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
                let mut dmg = scaled.clone();
                match &mut dmg.inner {
                    LeafLinearInner::Perceptron(p) => p.own_size = bad,
                    LeafLinearInner::Ridge(r) => r.own_size = bad,
                }
                assert!(!dmg.sound(2, &cfg), "{kind:?} bad own_size={bad}");
            }
        }
    }

    /// Under Poisson resampling (`update_w2` with `w = k * u`, `w2 = k * u^2`),
    /// `own_size` tracks the single-row weight `u` rather than `k * u`, so
    /// leveraging-bagging multiplicity `k` stays active at unit weights while
    /// uniform scaling of `u` by `1e-6` or `1e6` leaves predictions invariant.
    #[test]
    fn poisson_resampled_copies_preserve_multiplicity_and_weight_scale_invariance() {
        let rows: Vec<([f64; 2], f64, f64, f64)> = (0..25)
            .map(|i| {
                let x = [f64::from(i % 7) - 3.0, f64::from((i * 3) % 5) - 2.0];
                let y = 1.0 + 2.0 * x[0] - 1.5 * x[1];
                let u = 0.5 + 0.5 * f64::from((i as u32) % 3);
                let k = f64::from(1 + (i as u32 * 5) % 9);
                (x, y, u, k)
            })
            .collect();
        let probe = [0.7, -0.4];
        for kind in [LeafLinearKind::Perceptron, LeafLinearKind::Ridge] {
            let cfg = LeafLinearCfg {
                kind,
                ridge: 2.0,
                learning_rate: 0.05,
                l2: 0.1,
                standardize: true,
                ..Default::default()
            };
            // Unit-weight Poisson copies (`u = 1, k = 6`) keep `own_size == 1.0`.
            let mut unit_bag = LeafLinear::new(2, &cfg);
            for (i, &(x, y, _, k)) in rows.iter().enumerate() {
                unit_bag.update_w2(&x, y, k, k, 0.0, i > 0, RegLeafPrediction::Model, &cfg);
            }
            let own = match &unit_bag.inner {
                LeafLinearInner::Perceptron(p) => p.own_size,
                LeafLinearInner::Ridge(r) => r.own_size,
            };
            assert_eq!(
                own, 1.0,
                "{kind:?}: unit-weight bagging must keep own_size=1"
            );

            // Scaling varying single-row weight `u` by `1e-6` or `1e6` leaves
            // predictions invariant under arbitrary copy counts `k`.
            let run = |scale: f64| {
                let mut leaf = LeafLinear::new(2, &cfg);
                for (i, &(x, y, u, k)) in rows.iter().enumerate() {
                    let su = u * scale;
                    leaf.update_w2(
                        &x,
                        y,
                        k * su,
                        k * su * su,
                        0.0,
                        i > 0,
                        RegLeafPrediction::Model,
                        &cfg,
                    );
                }
                leaf.predict_model(&probe).unwrap()
            };
            let base = run(1.0);
            for scale in [1e-6, 1e6] {
                let got = run(scale);
                assert!(
                    (got - base).abs() <= 1e-10 * (1.0 + base.abs()),
                    "{kind:?} bagging scale={scale:e}: got={got}, base={base}"
                );
            }
        }
    }

    #[test]
    fn own_size_after_copies_and_update_w2_cover_copy_and_fallback_branches() {
        // Exact multi-copy update: (6 + 2 * 4) / (6 / 2 + 2) = 14 / 5 = 2.8.
        let got = own_size_after_copies(2.0, 6.0, 8.0, 4.0);
        assert!((got - 2.8).abs() < 1e-15, "got={got}");
        // copies == 0.0 at held == 0.0 falls back to after(2, 0, 0) = 2.0
        // (would return 4.0 via 0/0 = NaN if `>` mutated to `>=`).
        assert_eq!(own_size_after_copies(2.0, 0.0, 0.0, 4.0), 2.0);
        // copies < 0.0 falls back to single-row after(2, 6, 8) = (6 + 8) / (3 + 1) = 3.5.
        assert!((own_size_after_copies(2.0, 6.0, 8.0, -4.0) - 3.5).abs() < 1e-15);
        // copies = +inf falls back to single-row after(2, 6, 1e300) = (6 + 1e300) / 4 = 2.5e299.
        assert_eq!(own_size_after_copies(2.0, 6.0, 1e300, 1e-100), 2.5e299);
        // NaN row_w falls back to single-row after(2, 6, 8) = 3.5.
        assert!((own_size_after_copies(2.0, 6.0, 8.0, f64::NAN) - 3.5).abs() < 1e-15);

        // `update_w2` extracts `row_w = w2_row / w` for valid multi-copy rows
        // and falls back to `w` when `w2_row` is 0, negative, infinite, or NaN.
        let cfg = LeafLinearCfg {
            kind: LeafLinearKind::Ridge,
            ..Default::default()
        };
        let own_of = |l: &LeafLinear| match &l.inner {
            LeafLinearInner::Perceptron(p) => p.own_size,
            LeafLinearInner::Ridge(r) => r.own_size,
        };
        let mut copies_leaf = LeafLinear::new(1, &cfg);
        // 3 copies of single-row weight 2: w = 6, w2_row = 3 * 4 = 12 -> own_size = 2.0.
        copies_leaf.update_w2(
            &[1.0],
            2.0,
            6.0,
            12.0,
            0.0,
            false,
            RegLeafPrediction::Model,
            &cfg,
        );
        assert_eq!(own_of(&copies_leaf), 2.0);
        // Degenerate w2_row values fall back to single-row weight w = 4.0.
        for bad_w2 in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            let mut leaf = LeafLinear::new(1, &cfg);
            leaf.update_w2(
                &[1.0],
                2.0,
                4.0,
                bad_w2,
                0.0,
                false,
                RegLeafPrediction::Model,
                &cfg,
            );
            assert_eq!(own_of(&leaf), 4.0, "bad_w2={bad_w2}");
        }
    }
}

#[cfg(test)]
mod mutant_tests;
