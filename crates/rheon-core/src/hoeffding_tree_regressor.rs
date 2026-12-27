//! `HoeffdingTreeRegressor`: online regression tree (FIMT-DD mean leaves,
//! Ikonomovska, Gama and Dzeroski 2011) with bounded Quantization Observers
//! (QO, Mastelini and de Carvalho 2021) and an exact per-group byte cap.
//!
//! Each target owns one tree. Each leaf keeps the target's weighted running
//! statistics `(W, mean, S, W2)` (reliability-weights variance
//! `S / (W - W2 / W)`) and, while active, one bounded QO observer per feature
//! (`radius`, at most `max_slots` buckets; excess buckets fold into the nearest
//! existing bucket). Every `grace_period` of Kish effective sample size
//! (`W^2 / W2` of observed rows under `merit_preprune`; learned weight without
//! it) the leaf scores the midpoint between each pair of consecutive sorted QO
//! slots by variance reduction:
//!
//! ```text
//! VR = var(S) - (W_l / W) * var(S_l) - (W_r / W) * var(S_r)
//!      (0 when n_l < min_child_weight or n_r < min_child_weight)
//! split when  VR(second) / VR(best) < 1 - eps   or   eps < tau,   with VR(best) > 0
//! eps = sqrt(ln(1 / delta) / (2 * n)),   n = W^2 / W2
//! var(S) = S / (W - W2 / W)
//! ```
//!
//! Each slot also keeps its rows' squared-weight sum `W2`, and a side of a
//! cut, a union of slots, sums its slots'. Under `merit_preprune` a weight
//! is an importance: `n = W^2 / W2` is Kish's effective sample size, at
//! which Hoeffding's inequality for a weighted mean of bounded terms has
//! exponent `2 n eps^2` exactly, and `S / (W - W2 / W)` is the
//! reliability-weights variance (numpy's `cov(aweights=...)`); multiplying
//! every weight by a constant moves neither, and at unit weights they are
//! `W` and `S / (W - 1)` to the bit. Without the pre-prune both read
//! river's frequency weights (`n = W`, `S / (W - 1)`).
//!
//! Each leaf predicts its weighted target mean (`mean`). With
//! `merit_preprune = true`, the best cut must also pass the two-sample `t`
//! test of its sides' means at `delta` over the cuts scored (`means_differ`),
//! each side counted by its Kish `n`.
//! FIMT-DD itself has no null split: its tie-break `eps < tau` splits pure
//! noise, and that rule is `merit_preprune = false`. No test of a cut's own
//! two sides tells the first cut of an XOR-like target (every single cut's
//! sides share one mean) from a noise cut, so under the pre-prune such a
//! root does not split; without it the tie-break starts it. Both QO bugs
//! documented against `river`'s `QOSplitter` (off-by-one partition and aliased
//! left-child accumulator) are fixed here.
//!
//! **Per-group memory cap (`max_state_bytes`).** Default 256 KB, at most
//! the run's `max_total_bytes` (1 MB recommended for `n_features >= 20`). Multi-target specs split
//! the group cap equally across targets (`cap / n_targets` per tree). Packed
//! bytes per tree are `40 + 20B + 43L + sum(2 + 48 * slots)` (`<= struct +
//! k * (2 + 48 * max_slots) * A`). Splits stop once `struct_bytes(L + 1,
//! B + 1)` would pass the tree's cap; after every split and, while any leaf
//! is capped, every `ceil(grace_period) * max(1, active_leaves)` learned rows,
//! eligible leaves are ranked by SSE promise (`S`) and at most
//! `(tree_cap - struct_bytes) / (k * (2 + 48 * max_slots))` stay active.
//! Cap-deactivated leaves keep updating their target statistics and predicting
//! their mean, and reactivate with fresh observers if their promise ranks back
//! in. At `max_depth`, a leaf drops its observers immediately (zero effect on
//! mean predictions).
//!
//! **Portability and contracts.** All transcendentals (`log`) go through the
//! pure-Rust `libm` crate, so trees and saved states are bit-identical across
//! macOS, Linux and Windows. Under `merit_preprune`, `grace_period`, the split
//! bound, variances, `min_child_weight`, and `predict_scales` read Kish
//! effective sample size (`W^2 / W2`) and reliability-weights variance
//! (`S / (W - W2 / W)`), so multiplying every weight by a constant moves
//! neither mean-leaf predictions nor scales. Zero-weight rows predict
//! out-of-sample and touch no state, observer or counter. No decay and no
//! rolling window.

use serde::{Deserialize, Serialize};

use crate::clock_span::{DEFAULT_STATE_BYTES, check_max_state_bytes};
use crate::ddsketch::Mapping as DdSketchMapping;
use crate::leaf_linear::{
    LeafLinear, LeafLinearCfg, LeafQuantileCfg, LeafQuantiles, RegLeafPrediction,
};
use crate::model::{
    ModelState, OnlineModel, State, StateError, Step, check_dims, check_min_weight, check_schema,
};
use crate::normalized_conformal::{
    DEFAULT_LEAF_CONFORMAL_WINDOW_ROWS, LeafIntervalKind, NormalizedConformal,
};
use crate::tree_drift::{
    ALT_BYTES, AltRace, AlternateCfg, COUNTER_BYTES, DriftCounts, ErrorRise, WATCH_BYTES,
};

mod drift;
pub(crate) mod qo;
use qo::{
    KISH_SCHEDULE_SLACK, ObsKishGuard, QO_ADAPTIVE_HEADER_BYTES, QO_HEADER_BYTES, QO_SLOT_BYTES,
    QoObserver, TargetVar, incremental_kish_n, kish_n, reliability_var,
};

/// Packed tree header bytes.
const REG_HEADER_BYTES: u64 = 40;
/// Packed branch bytes (`feature: u32`, `threshold: f64`, `left: i32`, `right: i32`).
const REG_BRANCH_BYTES: u64 = 20;
/// Packed leaf bytes (`n`, `mean`, `s`, `stats_w2`, `last`, `last_w2` = 48, `depth: u16` = 2, `flags: u8` = 1).
const REG_LEAF_BYTES: u64 = 51;
/// Default effective depth ceiling when `max_depth` is `None`.
const DEFAULT_MAX_DEPTH: usize = u16::MAX as usize;

/// Whether `leaf_prediction` is the form a saved config leaves out: `Mean`,
/// which a missing field reads as (not the default a new config takes).
fn is_default_leaf_pred(p: &RegLeafPrediction) -> bool {
    *p == RegLeafPrediction::Mean
}

fn is_default_leaf_model(m: &LeafLinearCfg) -> bool {
    *m == LeafLinearCfg::default()
}

fn is_default_leaf_interval_kind(k: &LeafIntervalKind) -> bool {
    *k == LeafIntervalKind::Quantile
}

/// Configuration for [`HoeffdingTreeRegressor`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HoeffdingTreeRegressorCfg {
    /// Number of numeric features (`>= 1`).
    pub n_features: usize,
    /// Number of targets (`>= 1`; one independent tree per target).
    pub n_targets: usize,
    /// Learned weight at a leaf between split attempts (`> 0`, finite; default `200.0`).
    pub grace_period: f64,
    /// Hoeffding bound error probability in `(0, 1)` (default `1e-7`).
    pub delta: f64,
    /// Tie-breaking threshold `tau >= 0`, finite (default `0.05`).
    pub tau: f64,
    /// Minimum weight on each side of a candidate split (`>= 1`, finite; default `5.0`).
    pub min_child_weight: f64,
    /// Quantization observer bucket radius (`None` = adaptive per-feature
    /// `(8 / max_slots) * sd_f`; `Some(r)` with finite `r > 0` fixes an
    /// absolute bucket width).
    #[serde(default)]
    pub radius: Option<f64>,
    /// Hard cap on QO slots per feature per active leaf (`>= 2`; default `32`).
    pub max_slots: usize,
    /// Include the null split (merit `0.0`) as a pre-pruning competitor (default `true`).
    pub merit_preprune: bool,
    /// Optional tree depth cap (`None` = unbounded up to `u16::MAX`).
    pub max_depth: Option<usize>,
    /// Minimum accumulated target weight before predicting (`>= 0`; default `0.0`).
    pub min_weight: f64,
    /// Per-group packed state cap in bytes (`None` = 256 KB; at most the run's max_total_bytes).
    pub max_state_bytes: Option<u64>,
    /// Leaf prediction mode: `Adaptive` (a new config's default), `Model`
    /// or `Mean`. A saved config omits `Mean`, and a missing field reads as
    /// `Mean`: that meaning is the file's, so it stays when the default a
    /// new config takes moves (hard rule 5, tier (a)).
    #[serde(default, skip_serializing_if = "is_default_leaf_pred")]
    pub leaf_prediction: RegLeafPrediction,
    /// Online linear leaf settings (used when `leaf_prediction != Mean`).
    #[serde(default, skip_serializing_if = "is_default_leaf_model")]
    pub leaf_model: LeafLinearCfg,
    /// Optional per-leaf bounded residual quantile sketch settings (`None` default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_quantiles: Option<LeafQuantileCfg>,
    /// Nominal coverages, ascending in `(0, 1)`, of the per-leaf intervals
    /// each row reads before it is learned ([`crate::Extra::LeafInterval`]);
    /// empty (the default) reads none. Needs `leaf_quantiles` under
    /// `LeafIntervalKind::Quantile` or local scale calibration under
    /// `LeafIntervalKind::Conformal`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub leaf_interval: Vec<f64>,
    /// Method used by `leaf_interval`: `Quantile` (per-leaf DDSketch, default)
    /// or `Conformal` (locally scaled normalized conformal, Lei et al. 2018 §5.2).
    #[serde(default, skip_serializing_if = "is_default_leaf_interval_kind")]
    pub leaf_interval_kind: LeafIntervalKind,
    /// Calibration window size in positive-weight scored rows when
    /// `leaf_interval_kind == LeafIntervalKind::Conformal` (`None` = 1000).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_conformal_window_rows: Option<usize>,
    /// Drift adaptation by capped alternate subtrees (`None`, the default,
    /// grows none): see [`AlternateCfg`] and [`crate::tree_drift`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alternates: Option<AlternateCfg>,
    /// Emit `n_replaced_<target>` (`Int64`): each target's subtrees replaced
    /// by their alternates before the row (`false` default; refused when
    /// `alternates` is `None`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub emit_n_replaced: bool,
}

impl Default for HoeffdingTreeRegressorCfg {
    fn default() -> Self {
        Self {
            n_features: 1,
            n_targets: 1,
            grace_period: 200.0,
            delta: 1e-7,
            tau: 0.05,
            min_child_weight: 5.0,
            radius: None,
            max_slots: 32,
            merit_preprune: true,
            max_depth: None,
            min_weight: 0.0,
            max_state_bytes: None,
            leaf_prediction: RegLeafPrediction::Adaptive,
            leaf_model: LeafLinearCfg::default(),
            leaf_quantiles: None,
            leaf_interval: Vec::new(),
            leaf_interval_kind: LeafIntervalKind::Quantile,
            leaf_conformal_window_rows: None,
            alternates: None,
            emit_n_replaced: false,
        }
    }
}

/// Packed structural bytes of one regression tree (excluding active observers).
pub fn reg_struct_bytes(n_leaves: usize, n_branches: usize) -> u64 {
    REG_HEADER_BYTES
        .saturating_add(REG_BRANCH_BYTES.saturating_mul(n_branches as u64))
        .saturating_add(REG_LEAF_BYTES.saturating_mul(n_leaves as u64))
}

/// Packed structural bytes of one regression tree with `extra_per_leaf` bytes
/// per leaf (linear leaf model and/or per-leaf residual quantile sketch).
pub fn reg_struct_bytes_with(n_leaves: usize, n_branches: usize, extra_per_leaf: u64) -> u64 {
    reg_struct_bytes(n_leaves, n_branches)
        .saturating_add(extra_per_leaf.saturating_mul(n_leaves as u64))
}

/// Worst-case packed observer bytes reserved for one active regression leaf
/// under a fixed `radius`.
pub fn reg_obs_reserve(n_features: usize, max_slots: usize) -> u64 {
    let per_feat = QO_HEADER_BYTES.saturating_add(QO_SLOT_BYTES.saturating_mul(max_slots as u64));
    per_feat.saturating_mul(n_features as u64)
}

/// Worst-case packed observer bytes reserved for one active regression leaf
/// under adaptive `radius` (`radius = None`, adding 9 header bytes per feature).
pub fn reg_obs_reserve_adaptive(n_features: usize, max_slots: usize) -> u64 {
    let per_feat = QO_HEADER_BYTES
        .saturating_add(QO_ADAPTIVE_HEADER_BYTES)
        .saturating_add(QO_SLOT_BYTES.saturating_mul(max_slots as u64));
    per_feat.saturating_mul(n_features as u64)
}

impl HoeffdingTreeRegressorCfg {
    /// Whether quantization observers adapt their per-feature radius (`radius.is_none()`).
    #[inline]
    pub fn uses_adaptive_radius(&self) -> bool {
        self.radius.is_none()
    }

    /// Worst-case packed observer bytes reserved for one active leaf.
    #[inline]
    pub fn obs_reserve(&self) -> u64 {
        if self.uses_adaptive_radius() {
            reg_obs_reserve_adaptive(self.n_features, self.max_slots)
        } else {
            reg_obs_reserve(self.n_features, self.max_slots)
        }
    }

    /// Active per-group cap in bytes (`DEFAULT_STATE_BYTES` when unset).
    pub fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(DEFAULT_STATE_BYTES)
    }

    /// Cap allotted to each target's tree (`cap / n_targets`).
    pub fn per_tree_cap(&self) -> u64 {
        self.cap() / (self.n_targets.max(1) as u64)
    }

    /// Extra worst-case bytes reserved per leaf for linear models and/or
    /// quantile sketches, on rows of weight 1: a linear leaf's mean row weight
    /// is counted where the tree keeps one (`RegTree::own_size_bytes`).
    pub fn leaf_extra_bytes(&self) -> u64 {
        let lin = if self.leaf_prediction.uses_linear() {
            self.leaf_model.leaf_bytes(self.n_features)
        } else {
            0
        };
        let quant = self.leaf_quantiles.map_or(0, |q| q.leaf_bytes());
        lin.saturating_add(quant)
    }

    /// Whether locally scaled normalized conformal intervals are active.
    #[inline]
    pub fn uses_leaf_conformal(&self) -> bool {
        !self.leaf_interval.is_empty() && self.leaf_interval_kind == LeafIntervalKind::Conformal
    }

    /// Resolved sliding-window length for locally scaled conformal calibration.
    #[inline]
    pub fn effective_leaf_conformal_window_rows(&self) -> usize {
        self.leaf_conformal_window_rows
            .unwrap_or(DEFAULT_LEAF_CONFORMAL_WINDOW_ROWS)
    }

    /// Extra worst-case bytes reserved per target tree (outside per-leaf state),
    /// for the normalized conformal score ring when enabled.
    #[inline]
    pub fn tree_extra_bytes(&self) -> u64 {
        if self.uses_leaf_conformal() {
            NormalizedConformal::reserve_bytes(self.effective_leaf_conformal_window_rows())
        } else {
            0
        }
    }

    /// Minimum bytes needed for one active root leaf with observers per target
    /// (and, under `alternates`, its watch and drift counters).
    pub fn min_state_bytes(&self) -> u64 {
        let mut one_tree = reg_struct_bytes_with(1, 0, self.leaf_extra_bytes())
            .saturating_add(self.tree_extra_bytes())
            .saturating_add(self.obs_reserve());
        if self.alternates.is_some() {
            one_tree = one_tree.saturating_add(COUNTER_BYTES + WATCH_BYTES);
        }
        one_tree.saturating_mul(self.n_targets as u64)
    }

    /// Packed bytes an alternate subtree's first leaf takes on one target
    /// tree: the leaf, its linear/quantile extras, its observers' reserve,
    /// its watch and the alternate's own fields.
    pub fn alt_leaf_bytes(&self) -> u64 {
        REG_LEAF_BYTES
            .saturating_add(self.leaf_extra_bytes())
            .saturating_add(self.obs_reserve())
            .saturating_add(ALT_BYTES)
            .saturating_add(WATCH_BYTES)
    }

    fn effective_max_depth(&self) -> usize {
        self.max_depth.unwrap_or(DEFAULT_MAX_DEPTH)
    }

    pub fn validate(&self) -> Result<(), String> {
        let k_name = "hoeffding_tree_regressor";
        let mut no = crate::Refusals::new();
        no.take(check_dims(k_name, self.n_features, self.n_targets));
        if !(self.grace_period.is_finite() && self.grace_period > 0.0) {
            no.refuse(format!(
                "{k_name}: grace_period must be finite and above 0, but it is {}. Set \
                 grace_period to the positive weight a leaf gathers between split attempts.",
                self.grace_period
            ));
        }
        if !(self.delta.is_finite() && self.delta > 0.0 && self.delta < 1.0) {
            no.refuse(format!(
                "{k_name}: delta must be finite, above 0 and below 1, but it is {}. Set delta \
                 to the Hoeffding bound error probability, such as 1e-7.",
                self.delta
            ));
        }
        if !(self.tau.is_finite() && self.tau >= 0.0) {
            no.refuse(format!(
                "{k_name}: tau must be finite and at least 0, but it is {}. Set tau to the \
                 tie-breaking threshold, such as 0.05.",
                self.tau
            ));
        }
        if !(self.min_child_weight.is_finite() && self.min_child_weight >= 1.0) {
            no.refuse(format!(
                "{k_name}: min_child_weight must be finite and at least 1, but it is {}. Set \
                 min_child_weight to the minimum weight each child must receive.",
                self.min_child_weight
            ));
        }
        if let Some(r) = self.radius
            && !(r.is_finite() && r > 0.0)
        {
            no.refuse(format!(
                "{k_name}: radius must be finite and above 0, but it is {r}. Set radius to a \
                 positive quantization bucket width, or leave it out to size each feature's \
                 buckets automatically."
            ));
        }
        if self.max_slots < 2 {
            no.refuse(format!(
                "{k_name}: max_slots must be at least 2, but it is {}. Set max_slots to the \
                 maximum number of quantization buckets per feature.",
                self.max_slots
            ));
        }
        if let Some(d) = self.max_depth
            && d > DEFAULT_MAX_DEPTH
        {
            no.refuse(format!(
                "{k_name}: max_depth may be at most {DEFAULT_MAX_DEPTH}, but it is {d}. Lower \
                 max_depth or leave it out."
            ));
        }
        no.take(self.leaf_model.validate_as(k_name, "leaf_"));
        if let Some(qcfg) = &self.leaf_quantiles {
            no.take(qcfg.validate_as(k_name, "leaf_"));
        }
        if self.leaf_interval.is_empty() {
            if self.leaf_interval_kind != LeafIntervalKind::Quantile {
                no.refuse(format!(
                    "{k_name}: leaf_interval_kind chooses how leaf_interval builds its bounds, \
                     but leaf_interval is not set. Set leaf_interval, or leave leaf_interval_kind \
                     out."
                ));
            }
            if self.leaf_conformal_window_rows.is_some() {
                no.refuse(format!(
                    "{k_name}: leaf_conformal_window_rows sizes the normalized conformal window \
                     for leaf_interval, but leaf_interval is not set. Set leaf_interval with \
                     leaf_interval_kind=\"conformal\", or leave leaf_conformal_window_rows out."
                ));
            }
        } else {
            let mut levels_ok = true;
            if let Some(&bad) = self
                .leaf_interval
                .iter()
                .find(|c| !(c.is_finite() && **c > 0.0 && **c < 1.0))
            {
                levels_ok = false;
                no.refuse(format!(
                    "{k_name}: each leaf_interval coverage must be above 0 and below 1, but \
                     one is {bad}. Give coverages such as 0.9."
                ));
            } else if self.leaf_interval.windows(2).any(|p| p[0] >= p[1]) {
                levels_ok = false;
                no.refuse(format!(
                    "{k_name}: leaf_interval must list its coverages once each, in ascending \
                     order, but it is {:?}. Sort them and remove the repeats.",
                    self.leaf_interval
                ));
            }
            match self.leaf_interval_kind {
                LeafIntervalKind::Quantile => {
                    if self.leaf_quantiles.is_none() {
                        no.refuse(format!(
                            "{k_name}: leaf_interval reads each leaf's sketch of its residuals, \
                             but leaf_quantiles is not set. Set leaf_quantiles, or leave \
                             leaf_interval out."
                        ));
                    }
                    if self.leaf_conformal_window_rows.is_some() {
                        no.refuse(format!(
                            "{k_name}: leaf_conformal_window_rows applies only when \
                             leaf_interval_kind is \"conformal\", not \"quantile\". Set \
                             leaf_interval_kind=\"conformal\", or leave \
                             leaf_conformal_window_rows out."
                        ));
                    }
                }
                LeafIntervalKind::Conformal => {
                    if self.leaf_quantiles.is_some() {
                        no.refuse(format!(
                            "{k_name}: leaf_quantiles applies only when leaf_interval_kind is \
                             \"quantile\", not \"conformal\". Leave leaf_quantiles out, or set \
                             leaf_interval_kind=\"quantile\"."
                        ));
                    }
                    let w = self.effective_leaf_conformal_window_rows();
                    if w == 0 {
                        no.refuse(format!(
                            "{k_name}: leaf_conformal_window_rows must be at least 1, but it is \
                             0. Set leaf_conformal_window_rows to 1 or more."
                        ));
                    } else if levels_ok && let Some(&max_c) = self.leaf_interval.last() {
                        match NormalizedConformal::min_window_for_coverage(max_c) {
                            Some(need) if w < need => {
                                no.refuse(format!(
                                    "{k_name}: leaf_conformal_window_rows ({w}) is too short to \
                                     identify coverage {max_c}. Raise leaf_conformal_window_rows \
                                     to at least {need}, or lower the coverage."
                                ));
                            }
                            None => {
                                no.refuse(format!(
                                    "{k_name}: coverage {max_c} cannot be identified within a \
                                     finite window. Lower the coverage."
                                ));
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        no.take(check_min_weight(k_name, self.min_weight));
        no.take(check_max_state_bytes(k_name, self.max_state_bytes));
        if let Some(alt) = &self.alternates {
            alt.check(k_name, &mut no);
            if self.n_features >= 1
                && self.n_targets >= 1
                && self.max_slots >= 2
                && self.max_state_bytes != Some(0)
            {
                let need = self.alt_leaf_bytes();
                let tree_cap = self.per_tree_cap();
                let budget = alt.budget(tree_cap);
                if alt.share > 0.0 && alt.share < 1.0 && need > budget {
                    no.refuse(format!(
                        "{k_name}: an alternate subtree's first leaf with {} features and \
                         max_slots {} needs {need} bytes per target, but alternate_share = {} of \
                         per-target cap {tree_cap} ({}) leaves {budget} bytes. Raise \
                         alternate_share or max_state_bytes, lower max_slots, or fit fewer \
                         targets in one spec.",
                        self.n_features,
                        self.max_slots,
                        alt.share,
                        crate::cap_words::cap_paren(self.cap()),
                    ));
                }
            }
        } else if self.emit_n_replaced {
            no.refuse(format!(
                "{k_name}: emit_n_replaced reports subtrees replaced by alternates, which grow \
                 only under alternate_share. Set alternate_share, or leave emit_n_replaced false."
            ));
        }
        if self.n_features >= 1
            && self.n_targets >= 1
            && self.max_slots >= 2
            && self.max_state_bytes != Some(0)
        {
            let cap = self.cap();
            let mut one_tree = reg_struct_bytes_with(1, 0, self.leaf_extra_bytes())
                .saturating_add(self.tree_extra_bytes())
                .saturating_add(self.obs_reserve());
            if self.alternates.is_some() {
                one_tree = one_tree.saturating_add(COUNTER_BYTES + WATCH_BYTES);
            }
            if one_tree > self.per_tree_cap() {
                let need = one_tree.saturating_mul(self.n_targets as u64);
                no.refuse(format!(
                    "{k_name}: one active leaf per target ({} targets, {} features, max_slots {}) \
                     needs {need} bytes, past {cap_w0}. {raise_w}, lower max_slots, or fit fewer targets in one spec.",
                    self.n_targets, self.n_features, self.max_slots, cap_w0 = crate::cap_words::cap_paren(cap), raise_w = crate::cap_words::raise_at_least(need)));
            }
        }
        no.finish()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum NodeRef {
    Branch(u32),
    Leaf(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct RegBranch {
    feature: u32,
    threshold: f64,
    left: NodeRef,
    right: NodeRef,
}

/// A node's watch under `alternates`: its error flag, and its alternate
/// subtree while one grows.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
struct RegWatch {
    rise: ErrorRise,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    alt: Option<RegAlt>,
}

/// An alternate subtree: its root and its race against the subtree it shadows.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct RegAlt {
    root: NodeRef,
    race: AltRace,
}

/// Where a node hangs: the root, a branch's child, or the alternate of a
/// branch or of a leaf.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Link {
    Root,
    Left(usize),
    Right(usize),
    Alt(usize),
    LeafAlt(usize),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct RegLeaf {
    stats: TargetVar,
    obs: Option<Vec<QoObserver>>,
    depth: u16,
    last_split_attempt: f64,
    active: bool,
    capped: bool,
    /// Sum of squared weights of the observations in `stats` (Kish's `W2`).
    /// Inherited from the split side on child creation; seeded to `stats.n`
    /// when restoring schema 72 states.
    #[serde(default)]
    stats_w2: f64,
    /// Observed squared-weight sum `W2` at the last split attempt under
    /// `merit_preprune` (paired with `last_split_attempt` = `W_at` for
    /// incremental Kish scheduling `(W - W_at)^2 / (W2 - W2_at) >= grace_period`).
    /// Kept before `pending_radii` so positional msgpack has no middle-field skips.
    #[serde(default)]
    last_split_attempt_w2: f64,
    /// Inherited per-feature adaptive radii waiting for lazy observer
    /// allocation (`0.0` = start provisional). Empty under fixed `cfg.radius`,
    /// once `obs` is allocated, or on inactive leaves.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pending_radii: Vec<f64>,
    /// Transient O(1) guard for `obs[0].total_w_w2()` (skipped in state,
    /// ignored in `PartialEq`).
    #[serde(skip)]
    kish_guard: ObsKishGuard,
}

impl RegLeaf {
    /// A leaf at `depth`, active only below `max_depth`: one created at it
    /// never splits, and active it could outrank a shallower leaf for an
    /// observer slot under the cap (review 584 M20-16).
    fn new(
        depth: u16,
        stats: TargetVar,
        stats_w2: f64,
        max_depth: usize,
        merit_preprune: bool,
        pending_radii: Vec<f64>,
    ) -> Self {
        let active = (depth as usize) < max_depth;
        Self {
            last_split_attempt: if merit_preprune { 0.0 } else { stats.n },
            stats,
            obs: None,
            depth,
            active,
            capped: false,
            stats_w2,
            pending_radii: if active { pending_radii } else { Vec::new() },
            last_split_attempt_w2: 0.0,
            kish_guard: ObsKishGuard::default(),
        }
    }
}

/// Whether the two sides' means differ at level `delta` over `tried` cuts:
/// the two-sample `t` at the pooled spread against Student's `t`, each side
/// counted by Kish's `n = W^2 / W2` (`lw2`, `rw2` the sides' squared-weight
/// sums):
///
/// ```text
/// t^2 = (n_l n_r / (n_l + n_r)) (mean_l - mean_r)^2 / pooled
/// pooled = (S_l n_l / W_l + S_r n_r / W_r) / (n_l + n_r - 2),   df = n_l + n_r - 2
/// ```
///
/// `S / W` is a side's weighted spread, and `n` its effective count of
/// independent rows. `w2 = W` on both sides reads weights as counts (`n =
/// W`), the frequency-weight test; at unit weights the two are one test to
/// the bit, as `n` is formed as `W (W / W2)` and `S n / W` as `S (W / W2)`.
pub(crate) fn means_differ(
    l: &TargetVar,
    lw2: f64,
    r: &TargetVar,
    rw2: f64,
    delta: f64,
    tried: usize,
) -> bool {
    match kish_t2(l, lw2, r, rw2) {
        None => false,
        Some((t2, df)) => {
            if t2.is_infinite() {
                return true;
            }
            let p = 2.0 * crate::special::student_t_sf(libm::sqrt(t2), df);
            p * (tried.max(1) as f64) < delta
        }
    }
}

/// [`means_differ`]'s statistic: `Some((t^2, df))`, with `t^2` infinite
/// where the sides' means differ and neither side has spread (and `0.0`
/// where they do not), or `None` where the sides cannot be compared
/// (`n_l + n_r <= 2` or a side without weight).
pub(crate) fn kish_t2(l: &TargetVar, lw2: f64, r: &TargetVar, rw2: f64) -> Option<(f64, f64)> {
    if !(l.n > 0.0 && r.n > 0.0 && lw2 > 0.0 && rw2 > 0.0) {
        return None;
    }
    let (rl, rr) = (l.n / lw2, r.n / rw2);
    let (nl, nr) = (l.n * rl, r.n * rr);
    let w = nl + nr;
    if !(w > 2.0 && nl > 0.0 && nr > 0.0) {
        return None;
    }
    let pooled = (l.s * rl + r.s * rr) / (w - 2.0);
    let d = l.mean - r.mean;
    if !(pooled > 0.0 && pooled.is_finite()) {
        // No spread within the sides: the means differ where they differ.
        let t2 = if d != 0.0 && d.is_finite() {
            f64::INFINITY
        } else {
            0.0
        };
        return Some((t2, w - 2.0));
    }
    let t2 = (nl * nr / w) * d * d / pooled;
    Some((if t2.is_finite() { t2 } else { f64::INFINITY }, w - 2.0))
}

struct RegSplitCand {
    feature: usize,
    threshold: f64,
    left: TargetVar,
    right: TargetVar,
    left_w2: f64,
    right_w2: f64,
    split_pos: usize,
}

#[cold]
#[inline(never)]
fn ceil_rows_large(x: f64) -> u64 {
    let g = x.ceil().max(1.0);
    if g >= u64::MAX as f64 {
        u64::MAX
    } else {
        g as u64
    }
}

/// `ceil(x)` as a row count, at least 1 and at most `u64::MAX` (a NaN is 1).
///
/// A float `ceil` is a library call on the baseline x86-64 target, which has
/// no rounding instruction before SSE4.1, and a tree reads this on every
/// learned row: below 4e18 the value is truncated to an `i64` and raised by
/// one where the truncation cut something off, which is the same count in a
/// few instructions. At 4e18 and above (and for a NaN) it falls back to the
/// cold out-of-line float `ceil` (keeping LLVM from speculatively hoisting
/// the library call into the hot loop).
#[inline]
pub(crate) fn ceil_rows(x: f64) -> u64 {
    if x < 4.0e18 {
        let t = x as i64;
        (t + i64::from((t as f64) < x)).max(1) as u64
    } else {
        ceil_rows_large(x)
    }
}

/// One target's regression tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct RegTree {
    leaves: Vec<RegLeaf>,
    branches: Vec<RegBranch>,
    root: NodeRef,
    target_weight: f64,
    rows_learned: u64,
    /// Optional per-leaf online linear models (`len == leaves.len()` when
    /// `cfg.leaf_prediction != Mean`, empty otherwise).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    leaf_models: Vec<LeafLinear>,
    /// Optional per-leaf bounded residual quantile sketches (`len == leaves.len()`
    /// when `cfg.leaf_quantiles.is_some()`, empty otherwise).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    leaf_quantiles: Vec<LeafQuantiles>,
    /// Optional tree-wide locally scaled normalized conformal calibrator
    /// (`Some` when `cfg.uses_leaf_conformal()`, `None` otherwise).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    leaf_conformal: Option<NormalizedConformal>,
    /// Per-branch drift watch (empty when `cfg.alternates` is `None`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    watches: Vec<RegWatch>,
    /// Per-leaf drift watch (empty when `cfg.alternates` is `None`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    leaf_watches: Vec<RegWatch>,
    /// Alternates grown, swapped in and pruned so far (omitted when zero).
    #[serde(default, skip_serializing_if = "DriftCounts::is_zero")]
    drift_counts: DriftCounts,
}

impl RegTree {
    fn new(cfg: &HoeffdingTreeRegressorCfg) -> Self {
        let leaf_models = if cfg.leaf_prediction.uses_linear() {
            vec![LeafLinear::new(cfg.n_features, &cfg.leaf_model)]
        } else {
            Vec::new()
        };
        let leaf_quantiles = if cfg.leaf_quantiles.is_some() {
            vec![LeafQuantiles::default()]
        } else {
            Vec::new()
        };
        let leaf_conformal = cfg
            .uses_leaf_conformal()
            .then(|| NormalizedConformal::new(cfg.effective_leaf_conformal_window_rows()));
        let leaf_watches = if cfg.alternates.is_some() {
            vec![RegWatch::default()]
        } else {
            Vec::new()
        };
        Self {
            // The root is active; at `max_depth = 0` its first row drops its
            // observers.
            leaves: vec![RegLeaf::new(
                0,
                TargetVar::default(),
                0.0,
                usize::MAX,
                cfg.merit_preprune,
                Vec::new(),
            )],
            branches: Vec::new(),
            root: NodeRef::Leaf(0),
            target_weight: 0.0,
            rows_learned: 0,
            leaf_models,
            leaf_quantiles,
            leaf_conformal,
            watches: Vec::new(),
            leaf_watches,
            drift_counts: DriftCounts::default(),
        }
    }

    fn refill_quantiles(&mut self, map: &DdSketchMapping) {
        for q in &mut self.leaf_quantiles {
            q.refill(map);
        }
    }

    #[inline]
    fn leaf_with_parent(&self, x: &[f64]) -> (usize, Option<usize>, bool) {
        let mut node = self.root;
        let mut parent: Option<usize> = None;
        let mut went_right = false;
        while let NodeRef::Branch(bi) = node {
            let bi = bi as usize;
            let b = self.branches[bi];
            parent = Some(bi);
            if x[b.feature as usize] <= b.threshold {
                node = b.left;
                went_right = false;
            } else {
                node = b.right;
                went_right = true;
            }
        }
        match node {
            NodeRef::Leaf(li) => (li as usize, parent, went_right),
            NodeRef::Branch(_) => unreachable!(),
        }
    }

    #[inline]
    fn leaf_of(&self, x: &[f64]) -> usize {
        let mut node = self.root;
        while let NodeRef::Branch(bi) = node {
            let b = self.branches[bi as usize];
            node = if x[b.feature as usize] <= b.threshold {
                b.left
            } else {
                b.right
            };
        }
        match node {
            NodeRef::Leaf(li) => li as usize,
            NodeRef::Branch(_) => unreachable!(),
        }
    }

    #[inline]
    fn predict_leaf(&self, li: usize, x: &[f64], cfg: &HoeffdingTreeRegressorCfg) -> f64 {
        let lf = &self.leaves[li];
        if lf.stats.n <= 0.0 {
            return f64::NAN;
        }
        if self.leaf_models.is_empty() {
            lf.stats.mean
        } else {
            self.leaf_models[li].predict_leaf(x, lf.stats.mean, cfg.leaf_prediction)
        }
    }

    #[inline]
    fn leaf_scale_at(&self, li: usize) -> Option<f64> {
        let leaf_scale = || {
            let lf = &self.leaves[li];
            let v = reliability_var(&lf.stats, lf.stats_w2);
            (v > 0.0 && v.is_finite()).then(|| v.sqrt())
        };
        if !self.leaf_models.is_empty() {
            self.leaf_models[li].residual_scale().or_else(leaf_scale)
        } else {
            leaf_scale()
        }
    }

    fn state_bytes(&self, cfg: &HoeffdingTreeRegressorCfg) -> u64 {
        let mut b = reg_struct_bytes(self.leaves.len(), self.branches.len());
        if cfg.alternates.is_some() {
            b = b
                .saturating_add(COUNTER_BYTES)
                .saturating_add(
                    WATCH_BYTES.saturating_mul((self.branches.len() + self.leaves.len()) as u64),
                )
                .saturating_add(ALT_BYTES.saturating_mul(self.n_live_alternates() as u64));
        }
        for lm in &self.leaf_models {
            b = b.saturating_add(lm.bytes(&cfg.leaf_model));
        }
        for lq in &self.leaf_quantiles {
            b = b.saturating_add(lq.bytes());
        }
        if let Some(lc) = &self.leaf_conformal {
            b = b.saturating_add(lc.bytes());
        }
        let adaptive = cfg.uses_adaptive_radius();
        for lf in &self.leaves {
            if let Some(obs) = &lf.obs {
                for ob in obs {
                    b = b.saturating_add(ob.bytes_for(adaptive));
                }
            } else if !lf.pending_radii.is_empty() {
                b = b.saturating_add(8u64.saturating_mul(lf.pending_radii.len() as u64));
            }
        }
        b
    }

    fn reserved_bytes(&self, cfg: &HoeffdingTreeRegressorCfg) -> u64 {
        self.reserved_bytes_at(cfg, self.own_size_bytes())
    }

    /// [`Self::reserved_bytes`], each leaf's mean row weight at `own` bytes.
    fn reserved_bytes_at(&self, cfg: &HoeffdingTreeRegressorCfg, own: u64) -> u64 {
        let active = self.leaves.iter().filter(|l| l.active).count() as u64;
        self.struct_bytes_at(cfg, own, 0, 0, 0)
            .saturating_add(active.saturating_mul(cfg.obs_reserve()))
    }

    fn may_grow(&self, cfg: &HoeffdingTreeRegressorCfg, tree_cap: u64) -> bool {
        let alt_obs = if cfg.alternates.is_some() {
            self.alt_bytes(cfg).1
        } else {
            0
        };
        self.struct_bytes_with(cfg, 1, 1, 0).saturating_add(alt_obs) <= tree_cap
    }

    /// `ceil(grace_period)` as a row count, at least 1: the factor every
    /// recheck interval is a multiple of.
    fn recheck_grace(cfg: &HoeffdingTreeRegressorCfg) -> u64 {
        ceil_rows(cfg.grace_period)
    }

    fn recheck_interval(&self, cfg: &HoeffdingTreeRegressorCfg) -> u64 {
        let gp = Self::recheck_grace(cfg);
        let active = self.leaves.iter().filter(|l| l.active).count().max(1) as u64;
        gp.saturating_mul(active).max(1)
    }

    fn enforce_cap(&mut self, cfg: &HoeffdingTreeRegressorCfg, tree_cap: u64) {
        let sb = self.struct_bytes_with(cfg, 0, 0, 0);
        let reserve = cfg.obs_reserve();
        let (in_alt, alt_obs) = if cfg.alternates.is_some() {
            (self.alt_leaf_mask(), self.alt_bytes(cfg).1)
        } else {
            (Vec::new(), 0)
        };
        let budget = tree_cap.saturating_sub(sb).saturating_sub(alt_obs);
        let max_active = (budget / reserve) as usize;
        let mut elig: Vec<usize> = self
            .leaves
            .iter()
            .enumerate()
            .filter_map(|(i, l)| {
                ((l.active || l.capped) && !in_alt.get(i).copied().unwrap_or(false)).then_some(i)
            })
            .collect();
        // Promise = leaf sum of squared deviations S (Study 503 §5.3 winner).
        elig.sort_by(|&a, &b| self.leaves[a].stats.s.total_cmp(&self.leaves[b].stats.s));
        let cutoff = elig.len().saturating_sub(max_active);
        for &i in &elig[..cutoff] {
            let lf = &mut self.leaves[i];
            if lf.active {
                lf.active = false;
                lf.capped = true;
                lf.obs = None;
                lf.pending_radii.clear();
                lf.kish_guard.reset();
            }
        }
        for &i in &elig[cutoff..] {
            let lf = &mut self.leaves[i];
            if lf.capped {
                lf.active = true;
                lf.capped = false;
                lf.obs = None;
                lf.pending_radii.clear();
                lf.kish_guard.reset();
                lf.last_split_attempt = if cfg.merit_preprune { 0.0 } else { lf.stats.n };
                lf.last_split_attempt_w2 = 0.0;
            }
        }
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn update_leaf_extras(
        &mut self,
        li: usize,
        update_conformal: bool,
        x: &[f64],
        y: f64,
        w: f64,
        w2_row: f64,
        cfg: &HoeffdingTreeRegressorCfg,
        q_map: Option<&DdSketchMapping>,
    ) {
        let has_mean = self.leaves[li].stats.n > 0.0;
        let mean_pred = self.leaves[li].stats.mean;
        if let (Some(map), Some(qcfg)) = (q_map, cfg.leaf_quantiles)
            && !self.leaf_quantiles.is_empty()
            && has_mean
        {
            let pred_pre = self.predict_leaf(li, x, cfg);
            if pred_pre.is_finite() {
                self.leaf_quantiles[li].update_band(
                    y - pred_pre,
                    w,
                    map,
                    qcfg.max_bins,
                    &cfg.leaf_interval,
                );
            }
        }
        if update_conformal && self.leaf_conformal.is_some() && has_mean {
            let pred_pre = self.predict_leaf(li, x, cfg);
            if pred_pre.is_finite()
                && let Some(scale_pre) = self.leaf_scale_at(li)
            {
                let norm = (y - pred_pre).abs() / scale_pre;
                if norm.is_finite()
                    && let Some(conf) = self.leaf_conformal.as_mut()
                {
                    conf.push(norm, w);
                }
            }
        }
        if !self.leaf_models.is_empty() {
            self.leaf_models[li].update_w2(
                x,
                y,
                w,
                w2_row,
                mean_pred,
                has_mean,
                cfg.leaf_prediction,
                &cfg.leaf_model,
            );
        }
    }

    #[cold]
    #[inline(never)]
    fn check_kish_split(
        &mut self,
        li: usize,
        link: Link,
        in_alt: bool,
        cfg: &HoeffdingTreeRegressorCfg,
        tree_cap: u64,
    ) {
        let (w_obs, w2_obs, n_slots) = {
            let Some(obs) = self.leaves[li].obs.as_deref() else {
                return;
            };
            let (w, w2) = obs[0].total_w_w2();
            (w, w2, obs[0].slots.len())
        };
        let leaf = &mut self.leaves[li];
        if w_obs < leaf.last_split_attempt {
            leaf.last_split_attempt = w_obs;
        }
        if w2_obs < leaf.last_split_attempt_w2 {
            leaf.last_split_attempt_w2 = w2_obs;
        }
        let w_at = leaf.last_split_attempt;
        let w2_at = leaf.last_split_attempt_w2;
        let n_inc = incremental_kish_n(w_obs, w2_obs, w_at, w2_at);
        if n_inc >= cfg.grace_period * KISH_SCHEDULE_SLACK {
            if !self.attempt_split(li, link, in_alt, cfg, tree_cap) {
                let lf = &mut self.leaves[li];
                // Re-read post-attempt `obs[0]` in case adaptive freezing merged
                // slots and altered `n_slots` or summation order.
                let (w_post, w2_post, slots_post) = match lf.obs.as_deref() {
                    Some(obs) if !obs.is_empty() => {
                        let (w, w2) = obs[0].total_w_w2();
                        (w, w2, obs[0].slots.len())
                    }
                    _ => (w_obs, w2_obs, n_slots),
                };
                lf.last_split_attempt = w_post;
                lf.last_split_attempt_w2 = w2_post;
                lf.kish_guard.arm(
                    w_post,
                    w2_post,
                    w_post,
                    w2_post,
                    cfg.grace_period,
                    slots_post,
                );
            }
        } else {
            leaf.kish_guard
                .arm(w_obs, w2_obs, w_at, w2_at, cfg.grace_period, n_slots);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn learn(
        &mut self,
        x: &[f64],
        y: f64,
        w: f64,
        w2_row: f64,
        cfg: &HoeffdingTreeRegressorCfg,
        q_map: Option<&DdSketchMapping>,
        tree_cap: u64,
    ) {
        let (li, parent, went_right) = self.leaf_with_parent(x);
        self.learn_at(
            li, parent, went_right, x, y, w, w2_row, cfg, q_map, tree_cap,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn learn_at(
        &mut self,
        li: usize,
        parent: Option<usize>,
        went_right: bool,
        x: &[f64],
        y: f64,
        w: f64,
        w2_row: f64,
        cfg: &HoeffdingTreeRegressorCfg,
        q_map: Option<&DdSketchMapping>,
        tree_cap: u64,
    ) {
        self.target_weight += w;
        self.rows_learned += 1;
        // The interval is `grace * active` (saturating), so a row count it
        // divides is a multiple of `grace`: that cheap test first, and the
        // leaves read only on those rows, not on every one.
        if self.rows_learned.is_multiple_of(Self::recheck_grace(cfg))
            && self.leaves.iter().any(|l| l.capped)
            && self.rows_learned.is_multiple_of(self.recheck_interval(cfg))
        {
            self.enforce_cap(cfg, tree_cap);
        }
        let link = match parent {
            None => Link::Root,
            Some(pi) if went_right => Link::Right(pi),
            Some(pi) => Link::Left(pi),
        };
        self.learn_leaf(li, link, false, true, x, y, w, w2_row, cfg, q_map, tree_cap);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn learn_leaf(
        &mut self,
        li: usize,
        link: Link,
        in_alt: bool,
        update_conformal: bool,
        x: &[f64],
        y: f64,
        w: f64,
        w2_row: f64,
        cfg: &HoeffdingTreeRegressorCfg,
        q_map: Option<&DdSketchMapping>,
        tree_cap: u64,
    ) {
        let max_d = cfg.effective_max_depth();
        let k = cfg.n_features;
        if !self.leaf_models.is_empty()
            || !self.leaf_quantiles.is_empty()
            || (update_conformal && self.leaf_conformal.is_some())
        {
            self.update_leaf_extras(li, update_conformal, x, y, w, w2_row, cfg, q_map);
        }
        let leaf = &mut self.leaves[li];
        leaf.stats.update(y, w);
        let nw2 = leaf.stats_w2 + w2_row;
        leaf.stats_w2 = if nw2.is_finite() { nw2 } else { f64::MAX };
        if !leaf.active {
            return;
        }
        if (leaf.depth as usize) >= max_d {
            // At max_depth a regression leaf never splits; drop split observers
            // immediately to reclaim budget (linear/quantile leaf state stays).
            leaf.active = false;
            leaf.obs = None;
            leaf.pending_radii.clear();
            leaf.kish_guard.reset();
            return;
        }
        let adaptive = cfg.uses_adaptive_radius();
        let obs = leaf.obs.get_or_insert_with(|| {
            if adaptive {
                let pending = std::mem::take(&mut leaf.pending_radii);
                if pending.len() == k {
                    pending
                        .into_iter()
                        .map(QoObserver::new_adaptive_seeded)
                        .collect()
                } else {
                    vec![QoObserver::new_adaptive_provisional(); k]
                }
            } else {
                vec![QoObserver::default(); k]
            }
        });
        let max_slots = cfg.max_slots;
        let xk = &x[..k];
        if let Some(radius) = cfg.radius {
            for (ob, &xf) in obs.iter_mut().zip(xk) {
                ob.update_w2(xf, y, w, w2_row, radius, max_slots);
            }
        } else if let Some((first, rest)) = obs.split_first_mut() {
            if first.update_adaptive(xk[0], y, w, w2_row, max_slots) {
                leaf.kish_guard.reset();
            }
            for (ob, &xf) in rest.iter_mut().zip(&xk[1..]) {
                ob.update_adaptive(xf, y, w, w2_row, max_slots);
            }
        }
        if cfg.merit_preprune {
            if !leaf.kish_guard.consume_safe(w, w2_row) {
                self.check_kish_split(li, link, in_alt, cfg, tree_cap);
            }
        } else if (leaf.stats.n - leaf.last_split_attempt) >= cfg.grace_period
            && !self.attempt_split(li, link, in_alt, cfg, tree_cap)
        {
            self.leaves[li].last_split_attempt = self.leaves[li].stats.n;
        }
    }

    fn attempt_split(
        &mut self,
        li: usize,
        link: Link,
        in_alt: bool,
        cfg: &HoeffdingTreeRegressorCfg,
        tree_cap: u64,
    ) -> bool {
        let pre = self.leaves[li].stats;
        if pre.n <= 0.0 {
            return false;
        }
        let adaptive = cfg.uses_adaptive_radius();
        if adaptive && let Some(obs) = self.leaves[li].obs.as_deref_mut() {
            let mut obs0_changed = false;
            for (f, ob) in obs.iter_mut().enumerate() {
                if ob.freeze_if_provisional(cfg.max_slots) && f == 0 {
                    obs0_changed = true;
                }
            }
            if obs0_changed {
                self.leaves[li].kish_guard.reset();
            }
        }
        // Only features that could be scored (two slots or more): one that
        // cannot says nothing either way (review 584 M20-2's rule, here too).
        // Track top-2 candidates directly with stable-sort tie-breaking
        // (later feature wins ties under `total_cmp`), avoiding heap allocation
        // and sorting on every split attempt.
        let mut best_entry: Option<(f64, RegSplitCand)> = None;
        let mut second_m: Option<f64> = None;
        let mut tried = 0usize;
        if let Some(obs) = self.leaves[li].obs.as_deref() {
            for (f, ob) in obs.iter().enumerate() {
                if adaptive && ob.is_provisional() {
                    continue;
                }
                if let Some(c) = ob.best_split(cfg.min_child_weight, cfg.merit_preprune) {
                    tried += ob.slots.len().saturating_sub(1);
                    let cand = RegSplitCand {
                        feature: f,
                        threshold: c.threshold,
                        left: c.left,
                        right: c.right,
                        left_w2: c.left_w2,
                        right_w2: c.right_w2,
                        split_pos: c.split_pos,
                    };
                    match &best_entry {
                        None => best_entry = Some((c.merit, cand)),
                        Some((bm, _)) if c.merit.total_cmp(bm).is_ge() => {
                            second_m = Some(*bm);
                            best_entry = Some((c.merit, cand));
                        }
                        Some(_) => {
                            if second_m.is_none_or(|sm| c.merit.total_cmp(&sm).is_gt()) {
                                second_m = Some(c.merit);
                            }
                        }
                    }
                }
            }
        }
        let Some((best_m, best)) = best_entry else {
            return false;
        };
        // The bound's `n` is the weight the observers saw, which the merits
        // are of: a child's inherited weight is not evidence of its split
        // (review 584 M20-7). Under the pre-prune it is Kish's `n = W^2 /
        // W2` of those rows (PLAN 606): Hoeffding's bound for a weighted mean
        // of bounded terms has exponent `2 n eps^2 / R^2` at exactly that
        // `n`, so a weight's scale is no evidence; at unit weights it is `W`
        // to the bit. Without it, river's frequency weights.
        let n_obs = if cfg.merit_preprune {
            kish_n(best.left.n + best.right.n, best.left_w2 + best.right_w2)
        } else {
            best.left.n + best.right.n
        };
        let eps = (libm::log(1.0 / cfg.delta) / (2.0 * n_obs)).sqrt();
        // FIMT-DD's ratio test chooses between features.
        let chosen = match second_m {
            None => best_m > 0.0,
            Some(sm) => best_m > 0.0 && (sm / best_m < 1.0 - eps || eps < cfg.tau),
        };
        // Whether any split beats none (review 584 M20-5): the two sides'
        // means differ, by the two-sample `t` at the pooled spread, `t² =
        // (W_l W_r / W)(ȳ_l − ȳ_r)² / ((S_l + S_r) / (W − 2))`, exact at a
        // fixed threshold, held to `delta` over the cuts scored (Bonferroni).
        // The ratio alone split pure noise at its first attempt.
        let differs = !cfg.merit_preprune
            || means_differ(
                &best.left,
                best.left_w2,
                &best.right,
                best.right_w2,
                cfg.delta,
                tried,
            );
        if !(chosen && differs) {
            return false;
        }
        if !(if in_alt {
            self.may_grow_alt(cfg, tree_cap)
        } else {
            self.may_grow(cfg, tree_cap)
        }) {
            return false;
        }
        let next_depth = self.leaves[li].depth.saturating_add(1);
        let max_d = cfg.effective_max_depth();
        let (left_radii, right_radii) = if adaptive
            && (next_depth as usize) < max_d
            && let Some(obs) = self.leaves[li].obs.as_deref()
        {
            let k = cfg.n_features;
            let mut lr = vec![0.0; k];
            let mut rr = vec![0.0; k];
            let mut any_l = false;
            let mut any_r = false;
            for (f, ob) in obs.iter().enumerate() {
                if f == best.feature {
                    let (rl, r_r) = ob.child_radii_split(best.split_pos, cfg.max_slots);
                    lr[f] = rl;
                    rr[f] = r_r;
                    any_l |= rl > 0.0;
                    any_r |= r_r > 0.0;
                } else {
                    let rc = ob.child_radius(cfg.max_slots);
                    lr[f] = rc;
                    rr[f] = rc;
                    any_l |= rc > 0.0;
                    any_r |= rc > 0.0;
                }
            }
            (
                if any_l { lr } else { Vec::new() },
                if any_r { rr } else { Vec::new() },
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let new_l = RegLeaf::new(
            next_depth,
            best.left,
            best.left_w2,
            max_d,
            cfg.merit_preprune,
            left_radii,
        );
        let new_r = RegLeaf::new(
            next_depth,
            best.right,
            best.right_w2,
            max_d,
            cfg.merit_preprune,
            right_radii,
        );
        let right_idx = self.leaves.len();
        self.leaves[li] = new_l;
        self.leaves.push(new_r);
        if !self.leaf_models.is_empty() {
            let child_l = self.leaf_models[li].inherit();
            let child_r = child_l.clone();
            self.leaf_models[li] = child_l;
            self.leaf_models.push(child_r);
        }
        if !self.leaf_quantiles.is_empty() {
            self.leaf_quantiles[li] = LeafQuantiles::default();
            self.leaf_quantiles.push(LeafQuantiles::default());
        }
        let bid = self.branches.len() as u32;
        self.branches.push(RegBranch {
            feature: best.feature as u32,
            threshold: best.threshold,
            left: NodeRef::Leaf(li as u32),
            right: NodeRef::Leaf(right_idx as u32),
        });
        if cfg.alternates.is_some() {
            let w = std::mem::take(&mut self.leaf_watches[li]);
            self.watches.push(w);
            self.leaf_watches.push(RegWatch::default());
        }
        self.set_link(link, NodeRef::Branch(bid));
        self.enforce_cap(cfg, tree_cap);
        true
    }

    fn has_shape(&self, cfg: &HoeffdingTreeRegressorCfg, tree_cap: u64) -> bool {
        if !(self.target_weight.is_finite() && self.target_weight >= 0.0) {
            return false;
        }
        let n_leaves = self.leaves.len();
        let n_branches = self.branches.len();
        let n_alts = if cfg.alternates.is_some() {
            if self.watches.len() != n_branches
                || self.leaf_watches.len() != n_leaves
                || !self
                    .all_watches()
                    .all(|w| w.rise.is_valid() && w.alt.is_none_or(|a| a.race.is_valid()))
            {
                return false;
            }
            self.n_live_alternates()
        } else {
            if !self.watches.is_empty()
                || !self.leaf_watches.is_empty()
                || !self.drift_counts.is_zero()
            {
                return false;
            }
            0
        };
        if n_leaves == 0 || n_branches + 1 + n_alts != n_leaves {
            return false;
        }
        let k = cfg.n_features;
        if cfg.leaf_prediction.uses_linear() {
            if self.leaf_models.len() != n_leaves
                || !self.leaf_models.iter().all(|m| m.sound(k, &cfg.leaf_model))
            {
                return false;
            }
        } else if !self.leaf_models.is_empty() {
            return false;
        }
        if let Some(qcfg) = cfg.leaf_quantiles {
            if self.leaf_quantiles.len() != n_leaves
                || !self.leaf_quantiles.iter().all(|q| q.sound(qcfg.max_bins))
            {
                return false;
            }
        } else if !self.leaf_quantiles.is_empty() {
            return false;
        }
        if cfg.uses_leaf_conformal() {
            let exp_w = cfg.effective_leaf_conformal_window_rows();
            if !self.leaf_conformal.as_ref().is_some_and(|c| c.sound(exp_w)) {
                return false;
            }
        } else if self.leaf_conformal.is_some() {
            return false;
        }
        let max_d = cfg.effective_max_depth();
        let mut seen_branch = vec![false; n_branches];
        let mut seen_leaf = vec![false; n_leaves];
        let mut stack: Vec<(NodeRef, usize, bool)> = Vec::with_capacity(n_leaves);
        stack.push((self.root, 0, false));
        while let Some((node, depth, in_alt)) = stack.pop() {
            if depth > max_d {
                return false;
            }
            match node {
                NodeRef::Branch(bi) => {
                    let i = bi as usize;
                    if i >= n_branches || seen_branch[i] {
                        return false;
                    }
                    seen_branch[i] = true;
                    let b = self.branches[i];
                    if (b.feature as usize) >= k || !b.threshold.is_finite() {
                        return false;
                    }
                    if let Some(alt) = self.watches.get(i).and_then(|w| w.alt) {
                        if in_alt {
                            return false;
                        }
                        stack.push((alt.root, depth, true));
                    }
                    stack.push((b.right, depth + 1, in_alt));
                    stack.push((b.left, depth + 1, in_alt));
                }
                NodeRef::Leaf(li) => {
                    let i = li as usize;
                    if i >= n_leaves || seen_leaf[i] {
                        return false;
                    }
                    seen_leaf[i] = true;
                    if self.leaves[i].depth as usize != depth {
                        return false;
                    }
                    if let Some(alt) = self.leaf_watches.get(i).and_then(|w| w.alt) {
                        if in_alt {
                            return false;
                        }
                        stack.push((alt.root, depth, true));
                    }
                }
            }
        }
        if !seen_branch.iter().all(|&s| s) || !seen_leaf.iter().all(|&s| s) {
            return false;
        }
        let adaptive = cfg.uses_adaptive_radius();
        for lf in &self.leaves {
            if !lf.stats.is_valid()
                || !(lf.stats_w2.is_finite()
                    && if lf.stats.n > 0.0 {
                        lf.stats_w2 > 0.0
                    } else {
                        lf.stats_w2 == 0.0
                    })
                || !(lf.last_split_attempt.is_finite() && lf.last_split_attempt >= 0.0)
                || !(lf.last_split_attempt_w2.is_finite() && lf.last_split_attempt_w2 >= 0.0)
                || (lf.active && lf.capped)
            {
                return false;
            }
            if !lf.active && (lf.obs.is_some() || !lf.pending_radii.is_empty()) {
                return false;
            }
            if !adaptive && !lf.pending_radii.is_empty() {
                return false;
            }
            if lf.obs.is_some() && !lf.pending_radii.is_empty() {
                return false;
            }
            if !lf.pending_radii.is_empty()
                && (lf.pending_radii.len() != k
                    || !lf.pending_radii.iter().all(|r| r.is_finite() && *r >= 0.0))
            {
                return false;
            }
            if let Some(obs) = &lf.obs
                && (obs.len() != k || !obs.iter().all(|o| o.is_valid_mode(cfg.max_slots, adaptive)))
            {
                return false;
            }
        }
        // Held without the leaves' mean row weights: the first row of a weight
        // other than 1 adds one to every leaf of a tree already at its cap,
        // and nothing is refused for it.
        if let Some(alt) = &cfg.alternates
            && self.alt_bytes_at(cfg, 0).0 > alt.budget(tree_cap)
        {
            return false;
        }
        self.reserved_bytes_at(cfg, 0) <= tree_cap
    }
}

/// Online Hoeffding tree regressor (see module documentation).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HoeffdingTreeRegressor {
    pub(crate) cfg: HoeffdingTreeRegressorCfg,
    trees: Vec<RegTree>,
    /// Accumulated positive weight over all accepted rows: `n_eff`.
    w_sum: f64,
    /// The next row's squared-weight sum where it stands for `k` rows (as the
    /// classifier's: `k w^2` beside `k w`), taken by that row's step; `None`
    /// for one row. Never saved.
    #[serde(skip)]
    pending_w2: Option<f64>,
}

impl HoeffdingTreeRegressor {
    pub fn new(cfg: HoeffdingTreeRegressorCfg) -> Result<Self, String> {
        cfg.validate()?;
        let trees = (0..cfg.n_targets).map(|_| RegTree::new(&cfg)).collect();
        Ok(Self {
            cfg,
            trees,
            w_sum: 0.0,
            pending_w2: None,
        })
    }

    /// One step for `k` copies of a row at weight `weight` (an ensemble's
    /// resampling count): weight `k w` and squared-weight sum `k w^2`, so
    /// Kish's `n` counts the `k` rows.
    pub(crate) fn step_repeated_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        k: u64,
        out: &mut Step,
    ) {
        let (w, w2) = crate::hoeffding_tree_classifier::repeated_weights(weight, k);
        self.pending_w2 = Some(w2);
        OnlineModel::step_into(self, x, y, d_clock, w, out);
        self.pending_w2 = None;
    }

    pub fn cfg(&self) -> &HoeffdingTreeRegressorCfg {
        &self.cfg
    }

    /// Accumulated weight before the next row (`n_eff`, hard rule 8).
    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    /// Accumulated weight of target `j` over the rows it was present on.
    pub fn target_weight(&self, j: usize) -> f64 {
        self.trees[j].target_weight
    }

    /// Total nodes across all target trees.
    pub fn n_nodes(&self) -> usize {
        self.trees
            .iter()
            .map(|t| t.leaves.len() + t.branches.len())
            .sum()
    }

    /// Number of leaves in target `j`'s tree.
    pub fn n_leaves(&self, j: usize) -> usize {
        self.trees[j].leaves.len()
    }

    /// Number of currently active leaves in target `j`'s tree.
    pub fn n_active_leaves(&self, j: usize) -> usize {
        self.trees[j].leaves.iter().filter(|l| l.active).count()
    }

    /// Exact packed state bytes currently used across all targets.
    pub fn state_bytes(&self) -> u64 {
        self.trees.iter().map(|t| t.state_bytes(&self.cfg)).sum()
    }

    /// Worst-case packed bytes reserved across all targets.
    pub fn reserved_bytes(&self) -> u64 {
        self.trees.iter().map(|t| t.reserved_bytes(&self.cfg)).sum()
    }

    /// [`Self::reserved_bytes`] as a saved state is held to its cap: without
    /// the leaves' mean row weights, which the first row of a weight other
    /// than 1 adds to a tree that may stand at the cap already. What an
    /// ensemble holds a member to its share by.
    pub(crate) fn capped_bytes(&self) -> u64 {
        let held = |t: &RegTree| t.reserved_bytes_at(&self.cfg, 0);
        self.trees.iter().map(held).sum()
    }

    /// The least cap under which every target's tree fits its even share.
    pub(crate) fn least_cap(&self) -> u64 {
        let most = self.trees.iter().map(|t| t.reserved_bytes(&self.cfg)).max();
        most.unwrap_or(0).saturating_mul(self.cfg.n_targets as u64)
    }

    /// Alternates grown, swapped in and pruned so far on target `j`'s tree.
    pub fn alternate_counts(&self, j: usize) -> (u64, u64, u64) {
        let d = self.trees[j].drift_counts;
        (d.grown, d.swapped, d.pruned)
    }

    /// Total subtrees swapped in across all targets.
    pub fn total_alternates_swapped(&self) -> u64 {
        self.trees.iter().map(|t| t.drift_counts.swapped).sum()
    }

    /// Live alternate subtrees currently growing on target `j`'s tree.
    pub fn n_live_alternates(&self, j: usize) -> usize {
        self.trees[j].n_live_alternates()
    }

    /// Packed bytes currently held by alternates on target `j`'s tree.
    pub fn alternate_bytes(&self, j: usize) -> u64 {
        self.trees[j].alt_bytes(&self.cfg).0
    }

    fn counts_vec(&self) -> Vec<f64> {
        self.trees
            .iter()
            .map(|t| t.drift_counts.swapped as f64)
            .collect()
    }

    fn counts_extra(&self) -> Option<crate::Extra> {
        self.cfg.emit_n_replaced.then(|| crate::Extra::Counts {
            counts: self.counts_vec(),
        })
    }

    pub(crate) fn shrink_to_cap(&mut self, cap: Option<u64>) {
        self.cfg.max_state_bytes = cap;
        let tree_cap = self.cfg.per_tree_cap();
        for tree in &mut self.trees {
            tree.fit_alternates_to_cap(&self.cfg, tree_cap);
            tree.enforce_cap(&self.cfg, tree_cap);
        }
    }

    pub(crate) fn is_sound(&self) -> bool {
        self.cfg.validate().is_ok() && self.has_shape()
    }

    /// Local per-target residual standard deviation at the leaf reached by `x`
    /// (`NaN` before the leaf has positive spread or when `x` is unusable).
    ///
    /// Pairs with [`crate::LocalConformalInterval`] for heteroscedastic
    /// locally-adaptive conformal prediction intervals.
    pub fn predict_scales(&self, x: &[f64]) -> Vec<f64> {
        if !crate::all_usable(x) || x.len() < self.cfg.n_features {
            return vec![f64::NAN; self.cfg.n_targets];
        }
        let mut scales = Vec::with_capacity(self.cfg.n_targets);
        for tree in &self.trees {
            if tree.target_weight < self.cfg.min_weight || tree.target_weight <= 0.0 {
                scales.push(f64::NAN);
                continue;
            }
            let (li, _) = tree.emitted_leaf_and_pred(x, &self.cfg);
            scales.push(tree.leaf_scale_at(li).unwrap_or(f64::NAN));
        }
        scales
    }

    /// Current finite-sample normalized conformal quantile `q_hat(coverage)`
    /// for target `target` when `leaf_interval_kind == LeafIntervalKind::Conformal`,
    /// or `None` when disabled or not yet identified.
    pub fn leaf_conformal_quantile(&self, target: usize, coverage: f64) -> Option<f64> {
        self.trees
            .get(target)?
            .leaf_conformal
            .as_ref()?
            .quantile(coverage)
    }

    /// Per-target local `(pred, lo, hi)` prediction interval at nominal
    /// `coverage` in `(0, 1)` when `leaf_quantiles` or normalized conformal
    /// (`leaf_interval_kind == LeafIntervalKind::Conformal`) is configured
    /// (`lo`/`hi` are `NaN` when disabled, unready, empty, or collapsed).
    pub fn predict_interval(&self, x: &[f64], coverage: f64) -> Vec<(f64, f64, f64)> {
        if !crate::all_usable(x)
            || x.len() < self.cfg.n_features
            || !(coverage.is_finite() && coverage > 0.0 && coverage < 1.0)
        {
            return vec![(f64::NAN, f64::NAN, f64::NAN); self.cfg.n_targets];
        }
        let mut out = Vec::with_capacity(self.cfg.n_targets);
        for tree in &self.trees {
            if tree.target_weight < self.cfg.min_weight || tree.target_weight <= 0.0 {
                out.push((f64::NAN, f64::NAN, f64::NAN));
                continue;
            }
            let (li, pred) = tree.emitted_leaf_and_pred(x, &self.cfg);
            if !pred.is_finite() {
                out.push((pred, f64::NAN, f64::NAN));
            } else if let Some(conf) = &tree.leaf_conformal {
                let (lo, hi) = tree
                    .leaf_scale_at(li)
                    .and_then(|sc| conf.interval(pred, sc, coverage))
                    .unwrap_or((f64::NAN, f64::NAN));
                out.push((pred, lo, hi));
            } else if let Some((lo, hi)) = tree
                .leaf_quantiles
                .get(li)
                .and_then(|q| q.interval(pred, coverage))
            {
                out.push((pred, lo, hi));
            } else {
                out.push((pred, f64::NAN, f64::NAN));
            }
        }
        out
    }

    fn push_intervals(tree: &RegTree, li: usize, pred: f64, levels: &[f64], b: &mut Vec<f64>) {
        if let Some(conf) = &tree.leaf_conformal {
            let sc = tree.leaf_scale_at(li);
            for &c in levels {
                let (lo, hi) = sc
                    .and_then(|s| conf.interval(pred, s, c))
                    .unwrap_or((f64::NAN, f64::NAN));
                b.push(lo);
                b.push(hi);
            }
        } else {
            let sketch = tree.leaf_quantiles.get(li);
            for &c in levels {
                let (lo, hi) = sketch
                    .and_then(|q| q.interval(pred, c))
                    .unwrap_or((f64::NAN, f64::NAN));
                b.push(lo);
                b.push(hi);
            }
        }
    }

    fn read_into(&self, x: &[f64], out: &mut Step) {
        out.pred.clear();
        // Without `leaf_interval` the read is the leaves' predictions alone,
        // its loop free of the intervals' tests; the intervals' read is out
        // of line ([`Self::read_with_intervals`]). One loop for both cost
        // every row without intervals about 2% of the step.
        if self.cfg.leaf_interval.is_empty() {
            for tree in &self.trees {
                if tree.target_weight < self.cfg.min_weight || tree.target_weight <= 0.0 {
                    out.pred.push(f64::NAN);
                } else {
                    let (_, pred) = tree.emitted_leaf_and_pred(x, &self.cfg);
                    out.pred.push(pred);
                }
            }
            out.n_eff = self.w_sum;
            out.extra = self.counts_extra();
            return;
        }
        self.read_with_intervals(x, out);
    }

    /// [`Self::read_into`] under `leaf_interval`: each target's prediction
    /// and, per coverage, the interval its leaf's sketch of residuals gives.
    #[inline(never)]
    fn read_with_intervals(&self, x: &[f64], out: &mut Step) {
        let levels = &self.cfg.leaf_interval;
        let mut bounds =
            (!levels.is_empty()).then(|| Vec::with_capacity(2 * levels.len() * self.trees.len()));
        for tree in &self.trees {
            if tree.target_weight < self.cfg.min_weight || tree.target_weight <= 0.0 {
                out.pred.push(f64::NAN);
                if let Some(b) = bounds.as_mut() {
                    b.resize(b.len() + 2 * levels.len(), f64::NAN);
                }
            } else {
                let (li, pred) = tree.emitted_leaf_and_pred(x, &self.cfg);
                out.pred.push(pred);
                if let Some(b) = bounds.as_mut() {
                    Self::push_intervals(tree, li, pred, levels, b);
                }
            }
        }
        out.n_eff = self.w_sum;
        out.extra = match (bounds, self.cfg.emit_n_replaced) {
            (Some(values), true) => Some(crate::Extra::LeafIntervalAndCounts {
                values,
                counts: self.counts_vec(),
            }),
            (Some(values), false) => Some(crate::Extra::LeafInterval { values }),
            (None, true) => self.counts_extra(),
            (None, false) => None,
        };
    }

    /// Step under `alternates`: per target, take the pre-row path read (which
    /// follows any leading alternate and records `(pred_below, scale_below)`
    /// for every node on the main path), emit `pred`, optional intervals and
    /// pre-row `n_replaced`, and for positive weight with a present target
    /// walk the path to update watches and race/swap/prune alternates.
    fn step_with_alternates(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        weight: f64,
        w2_row: f64,
        out: &mut Step,
    ) {
        out.pred.clear();
        out.n_eff = self.w_sum;
        let levels = &self.cfg.leaf_interval;
        let mut bounds =
            (!levels.is_empty()).then(|| Vec::with_capacity(2 * levels.len() * self.trees.len()));
        let mut counts = self
            .cfg
            .emit_n_replaced
            .then(|| Vec::with_capacity(self.trees.len()));
        let learns = weight >= f64::MIN_POSITIVE;
        if learns {
            self.w_sum += weight;
        }
        let tree_cap = self.cfg.per_tree_cap();
        let q_map = if learns {
            self.cfg
                .leaf_quantiles
                .and_then(|qcfg| DdSketchMapping::new(qcfg.relative_accuracy).ok())
        } else {
            None
        };
        crate::scratch::lend(&drift::PATH, |pr| {
            for (tree, yj) in self.trees.iter_mut().zip(y.iter()) {
                if let Some(c) = counts.as_mut() {
                    c.push(tree.drift_counts.swapped as f64);
                }
                let can_pred =
                    tree.target_weight >= self.cfg.min_weight && tree.target_weight > 0.0;
                if learns && let Some(yv) = *yj {
                    let (emitted_li, emitted_pred) = tree.path_read(x, &self.cfg, pr);
                    if can_pred {
                        out.pred.push(emitted_pred);
                        if let Some(b) = bounds.as_mut() {
                            Self::push_intervals(tree, emitted_li, emitted_pred, levels, b);
                        }
                    } else {
                        out.pred.push(f64::NAN);
                        if let Some(b) = bounds.as_mut() {
                            b.resize(b.len() + 2 * levels.len(), f64::NAN);
                        }
                    }
                    tree.learn_with_drift(
                        x,
                        yv,
                        weight,
                        w2_row,
                        emitted_li,
                        emitted_pred,
                        pr,
                        &self.cfg,
                        q_map.as_ref(),
                        tree_cap,
                    );
                } else if can_pred {
                    let (emitted_li, emitted_pred) = tree.path_read(x, &self.cfg, pr);
                    out.pred.push(emitted_pred);
                    if let Some(b) = bounds.as_mut() {
                        Self::push_intervals(tree, emitted_li, emitted_pred, levels, b);
                    }
                } else {
                    out.pred.push(f64::NAN);
                    if let Some(b) = bounds.as_mut() {
                        b.resize(b.len() + 2 * levels.len(), f64::NAN);
                    }
                }
            }
        });
        out.extra = match (bounds, counts) {
            (Some(values), Some(counts)) => {
                Some(crate::Extra::LeafIntervalAndCounts { values, counts })
            }
            (Some(values), None) => Some(crate::Extra::LeafInterval { values }),
            (None, Some(counts)) => Some(crate::Extra::Counts { counts }),
            (None, None) => None,
        };
    }

    fn has_shape(&self) -> bool {
        if !(self.w_sum.is_finite() && self.w_sum >= 0.0) || self.trees.len() != self.cfg.n_targets
        {
            return false;
        }
        let tree_cap = self.cfg.per_tree_cap();
        self.trees.iter().all(|t| t.has_shape(&self.cfg, tree_cap))
    }
}

impl OnlineModel for HoeffdingTreeRegressor {
    /// The nulls the read names ([`crate::OnlineModel::name_nulls`]): before any row is learned, its warm-up; after, a leaf its rows do not identify.
    #[inline]
    fn name_nulls(&self, out: &mut crate::Step) {
        let reason = if out.n_eff > 0.0 {
            crate::Reason::NotIdentified
        } else {
            crate::Reason::WarmRows
        };
        out.withhold_nan(reason);
    }

    fn step_row_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        let w2_row = self.pending_w2.take().unwrap_or(weight * weight);
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            *out = refused;
            return;
        }
        if self.cfg.alternates.is_some() {
            self.step_with_alternates(x, y, weight, w2_row, out);
            return;
        }
        // Out-of-sample prediction before any update (hard rule 2).
        // When `leaf_interval` is empty and the row has positive weight,
        // traverse each target's tree once to predict out-of-sample and then
        // immediately learn at the same leaf.
        if self.cfg.leaf_interval.is_empty() && weight >= f64::MIN_POSITIVE {
            out.pred.clear();
            out.n_eff = self.w_sum;
            out.extra = None;
            self.w_sum += weight;
            let tree_cap = self.cfg.per_tree_cap();
            let q_map = self
                .cfg
                .leaf_quantiles
                .and_then(|qcfg| DdSketchMapping::new(qcfg.relative_accuracy).ok());
            for (tree, yj) in self.trees.iter_mut().zip(y.iter()) {
                let can_pred =
                    tree.target_weight >= self.cfg.min_weight && tree.target_weight > 0.0;
                if let Some(yv) = *yj {
                    let (li, parent, went_right) = tree.leaf_with_parent(x);
                    let pred = if can_pred {
                        tree.predict_leaf(li, x, &self.cfg)
                    } else {
                        f64::NAN
                    };
                    out.pred.push(pred);
                    tree.learn_at(
                        li,
                        parent,
                        went_right,
                        x,
                        yv,
                        weight,
                        w2_row,
                        &self.cfg,
                        q_map.as_ref(),
                        tree_cap,
                    );
                } else if can_pred {
                    let li = tree.leaf_of(x);
                    out.pred.push(tree.predict_leaf(li, x, &self.cfg));
                } else {
                    out.pred.push(f64::NAN);
                }
            }
            return;
        }
        self.read_into(x, out);
        // Zero-weight (or subnormal) rows learn nothing and touch no counter (hard rule 9).
        if weight < f64::MIN_POSITIVE {
            return;
        }
        self.w_sum += weight;
        let tree_cap = self.cfg.per_tree_cap();
        let q_map = self
            .cfg
            .leaf_quantiles
            .and_then(|qcfg| DdSketchMapping::new(qcfg.relative_accuracy).ok());
        for (tree, yj) in self.trees.iter_mut().zip(y.iter()) {
            let Some(yv) = *yj else { continue };
            tree.learn(x, yv, weight, w2_row, &self.cfg, q_map.as_ref(), tree_cap);
        }
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let mut out = Step::default();
        self.read_into(x, &mut out);
        out
    }

    fn predict_with_floor(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        floor: f64,
    ) -> Step {
        let saved = std::mem::replace(&mut self.cfg.min_weight, floor);
        let out = OnlineModel::predict_with(self, x, y, d_clock);
        self.cfg.min_weight = saved;
        out
    }

    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        out.extend(self.trees.iter().map(|t| t.target_weight));
        true
    }

    /// A summary that stops growing at its cap, so a load under a larger
    /// cap lets it grow on, and nothing is refused (review 584, P5-1).
    fn set_state_cap(&mut self, cap: Option<u64>) {
        self.cfg.max_state_bytes = cap;
    }

    /// The trees' packed bytes as its cap holds them: their structure and a
    /// reserve for each active leaf's observers.
    fn grown_bytes(&self) -> Option<u64> {
        Some(self.reserved_bytes())
    }

    fn state(&self) -> State {
        State::new(ModelState::HoeffdingTreeRegressor(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::HoeffdingTreeRegressor(m) => {
                let mut m = (**m).clone();
                crate::model::check_cfg("hoeffding_tree_regressor", m.cfg.validate())?;
                // Schema 72's loader (PLAN 606): its slots keep no squared
                // weights, and load with `w2 = W`, each row's weight taken as
                // one count, which is exact for a stream of unit weights.
                if s.schema_version < 73 {
                    for lf in m.trees.iter_mut().flat_map(|t| t.leaves.iter_mut()) {
                        for ob in lf.obs.iter_mut().flatten() {
                            ob.seed_w2();
                        }
                    }
                }
                // Schema 73's loader (PLAN 695): its leaf stats and linear
                // leaves keep no squared weights, and load with `w2 = W` in
                // the same way. Under `merit_preprune`, `last_split_attempt`
                // moves from total leaf weight onto the observed rows' scale.
                if s.schema_version < 74 {
                    let preprune = m.cfg.merit_preprune;
                    for tree in &mut m.trees {
                        for lf in &mut tree.leaves {
                            lf.stats_w2 = lf.stats.n;
                            if preprune {
                                let (w_at, w2_at) = match lf.obs.as_deref() {
                                    Some(obs) if !obs.is_empty() => {
                                        let (w_obs, w2_obs) = obs[0].total_w_w2();
                                        let inherited = (lf.stats.n - w_obs).max(0.0);
                                        let w_at =
                                            (lf.last_split_attempt - inherited).clamp(0.0, w_obs);
                                        let w2_at = if w_obs > 0.0 {
                                            (w_at * (w2_obs / w_obs)).clamp(0.0, w2_obs)
                                        } else {
                                            0.0
                                        };
                                        (w_at, w2_at)
                                    }
                                    _ => (0.0, 0.0),
                                };
                                lf.last_split_attempt = w_at;
                                lf.last_split_attempt_w2 = w2_at;
                            }
                        }
                        for lm in &mut tree.leaf_models {
                            lm.seed_resid_w2();
                        }
                    }
                }
                if !m.has_shape() {
                    return Err(crate::model::damaged(
                        "hoeffding_tree_regressor",
                        "its trees have the wrong shape",
                    ));
                }
                if let Some(qcfg) = m.cfg.leaf_quantiles {
                    let map = DdSketchMapping::new(qcfg.relative_accuracy).map_err(|_| {
                        crate::model::damaged(
                            "hoeffding_tree_regressor",
                            "its leaf quantile mapping is invalid",
                        )
                    })?;
                    for tree in &mut m.trees {
                        tree.refill_quantiles(&map);
                    }
                }
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "hoeffding_tree_regressor",
                found: other.kind(),
            }),
        }
    }

    fn n_targets(&self) -> usize {
        self.cfg.n_targets
    }

    fn n_features(&self) -> usize {
        self.cfg.n_features
    }
}

#[cfg(test)]
#[path = "hoeffding_tree_regressor/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "hoeffding_tree_regressor/kish_leftovers_tests.rs"]
mod kish_leftovers_tests;

#[cfg(test)]
#[path = "hoeffding_tree_regressor/local_conformal_tests.rs"]
mod local_conformal_tests;

#[cfg(test)]
#[path = "hoeffding_tree_regressor/adaptive_radius_tests.rs"]
mod adaptive_radius_tests;

#[cfg(test)]
#[path = "hoeffding_tree_regressor/drift_tests.rs"]
mod drift_tests;

#[cfg(test)]
#[path = "hoeffding_tree_regressor/cap_rule_tests.rs"]
mod cap_rule_tests;

#[cfg(test)]
#[path = "hoeffding_tree_regressor/split_statistic_tests.rs"]
mod split_statistic_tests;

#[cfg(test)]
#[path = "hoeffding_tree_regressor/config_tests.rs"]
mod config_tests;

#[cfg(test)]
#[path = "hoeffding_tree_regressor/attempt_tests.rs"]
mod attempt_tests;

#[cfg(test)]
#[path = "hoeffding_tree_regressor/accessor_tests.rs"]
mod accessor_tests;

#[cfg(test)]
#[path = "hoeffding_tree_regressor/own_size_bytes_tests.rs"]
mod own_size_bytes_tests;
