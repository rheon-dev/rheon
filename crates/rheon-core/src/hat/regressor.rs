//! `HatRegressor`: Hoeffding Adaptive Tree regressor (Bifet and Gavaldà 2009)
//! with per-node scale-free ADWIN error monitoring (`AdwinRange::Window` on
//! `|y - y_hat|`), shared online linear leaves (`Mean`, `Model`, or `Adaptive`),
//! alternate subtrees grown in parallel when a branch detects increasing error,
//! zero-variance-guarded two-sided Welch `z`-test swap-in or pruning once both
//! subtrees pass `drift_window_threshold`, dead-subtree compaction, and an
//! exact per-group packed byte cap.
//!
//! Each target maintains an independent adaptive regression tree sharing
//! `cap / n_targets`. Splits inside an alternate subtree attach cleanly to the
//! branch's alternate slot rather than overwriting the main branch, prediction
//! averages all reached main and alternate leaves cleanly without nested lists,
//! and unreachable subtrees are compacted at the end of the row on every swap
//! or prune.
//!
//! **Portability and contracts.** Split bounds (`log`) and Philox bootstrap
//! draws call pure-Rust `libm` so discrete split decisions, Welch `z`-test
//! swaps, bootstrap weights, predictions, and saved states are bit-identical
//! across macOS, Linux, and Windows. A zero-weight row predicts out-of-sample
//! and leaves every tree, detector, and Philox counter untouched.

use serde::{Deserialize, Serialize};

use crate::clock_span::{DEFAULT_STATE_BYTES, check_max_state_bytes};
use crate::drift::{Adwin, AdwinRange};
use crate::hat::{DEFAULT_HAT_ADWIN_MAX_WIDTH, hat_adwin_bytes, hat_adwin_cfg, validate_hat_drift};
use crate::hoeffding_tree_classifier::repeated_weights;
use crate::hoeffding_tree_regressor::qo::{
    KISH_SCHEDULE_SLACK, ObsKishGuard, QO_ADAPTIVE_HEADER_BYTES, QO_HEADER_BYTES, QO_SLOT_BYTES,
    QoObserver, TargetVar, incremental_kish_n, kish_n,
};
use crate::hoeffding_tree_regressor::{ceil_rows, means_differ};
use crate::leaf_linear::{LeafLinear, LeafLinearCfg, RegLeafPrediction};
use crate::model::{
    Extra, ModelState, OnlineModel, Reason, State, StateError, Step, all_usable, check_dims,
    check_min_weight, check_schema, usable,
};
use crate::philox::{DrawStream, LANE_HAT_BOOTSTRAP};

/// Packed model-level header bytes.
const HAT_REG_HEADER_BYTES: u64 = 64;
/// Packed per-target fixed tree header bytes (`target_weight`, `rows_learned`,
/// `bootstrap_seq`, counters, `root`).
const HAT_REG_TREE_HEADER_BYTES: u64 = 56;
/// Packed branch bytes excluding its ADWIN detector (`feature: u32`,
/// `threshold: f64`, `left/right/alternate`, `depth`, `err_stats: TargetVar`).
const HAT_REG_BRANCH_FIXED_BYTES: u64 = 56;
/// Packed leaf bytes excluding observers, linear leaf, and ADWIN detector
/// (`stats: TargetVar`, `stats_w2`, `last`, `last_w2`, `depth`, `flags`, `err_stats: TargetVar`).
const HAT_REG_LEAF_FIXED_BYTES: u64 = 75;
/// Default effective depth ceiling when `max_depth` is `None`.
const DEFAULT_MAX_DEPTH: usize = u16::MAX as usize;

/// Configuration for [`HatRegressor`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HatRegressorCfg {
    /// Number of numeric features (`>= 1`).
    pub n_features: usize,
    /// Number of targets (`>= 1`; one independent adaptive tree per target).
    pub n_targets: usize,
    /// Learned weight at a leaf between split attempts (`> 0`, finite; default `200.0`).
    pub grace_period: f64,
    /// Hoeffding bound error probability in `(0, 1)` (default `1e-7`).
    pub delta: f64,
    /// Tie-breaking threshold `tau >= 0`, finite (default `0.05`).
    pub tau: f64,
    /// Minimum weight on each side of a candidate split (`>= 1.0`, finite; default `5.0`).
    pub min_child_weight: f64,
    /// Quantization observer bucket radius (`None` = adaptive per-feature
    /// `(8 / max_slots) * sd_f`; `Some(r)` with finite `r > 0` fixes an
    /// absolute bucket width).
    #[serde(default)]
    pub radius: Option<f64>,
    /// Maximum slots per feature observer (`>= 2`; default `32`).
    pub max_slots: usize,
    /// Require the two sides' means to differ significantly before splitting (default `true`).
    pub merit_preprune: bool,
    /// Leaf prediction strategy (`Mean`, `Model`, or `Adaptive`; default `Adaptive`).
    pub leaf_prediction: RegLeafPrediction,
    /// Online linear leaf configuration used when `leaf_prediction != Mean`.
    pub leaf_model: LeafLinearCfg,
    /// Optional tree depth cap (`None` = unbounded up to `u16::MAX`).
    pub max_depth: Option<usize>,
    /// Multiply leaf update weights by `Poisson(1)` when `k > 0` (default `true`,
    /// Bifet and Gavaldà 2009).
    pub bootstrap_sampling: bool,
    /// Minimum observations required on both main and alternate subtrees before
    /// testing a swap or prune (`>= 1`; default `300`).
    pub drift_window_threshold: u64,
    /// ADWIN drift confidence in `(0, 1)` at each node (default `0.002`).
    pub adwin_delta: f64,
    /// Maximum window width of each node's ADWIN detector (default `2048`).
    pub adwin_max_width: u64,
    /// Significance level in `(0, 1)` for the two-sided Welch `z`-test
    /// comparing main and alternate subtree errors (default `0.05`).
    pub switch_significance: f64,
    /// Minimum accumulated target weight before predicting (`>= 0`; default `0.0`).
    pub min_weight: f64,
    /// Per-group packed state cap in bytes (`None` = 256 KiB; at most the run's max_total_bytes).
    pub max_state_bytes: Option<u64>,
    /// Philox RNG seed (default `0`).
    pub seed: u64,
    /// Philox group key hash (`0` in standalone use).
    pub group_hash: u64,
    /// Philox spec slot hash (`0` in standalone use).
    pub slot: u64,
    /// The child stream its leaves' bootstrap weights are drawn from
    /// ([`DrawStream::child`]): `0` for a tree of its own, and a member's
    /// stream where an online bagging or boosting wrapper holds the tree.
    #[serde(default, skip_serializing_if = "crate::philox::is_no_child")]
    pub stream: u64,
    /// Emit `n_replaced` (`Int64`): the subtrees replaced by their
    /// alternates before the row (default `false`).
    #[serde(default)]
    pub emit_n_replaced: bool,
}

impl Default for HatRegressorCfg {
    fn default() -> Self {
        Self {
            emit_n_replaced: false,
            n_features: 1,
            n_targets: 1,
            grace_period: 200.0,
            delta: 1e-7,
            tau: 0.05,
            min_child_weight: 5.0,
            radius: None,
            max_slots: 32,
            merit_preprune: true,
            leaf_prediction: RegLeafPrediction::Adaptive,
            leaf_model: LeafLinearCfg::default(),
            max_depth: None,
            bootstrap_sampling: true,
            drift_window_threshold: 300,
            adwin_delta: 0.002,
            adwin_max_width: DEFAULT_HAT_ADWIN_MAX_WIDTH,
            switch_significance: 0.05,
            min_weight: 0.0,
            max_state_bytes: None,
            seed: 0,
            group_hash: 0,
            slot: 0,
            stream: 0,
        }
    }
}

/// Packed structural bytes of one [`HatRegressor`] target tree (including
/// per-node worst-case windowed ADWIN detector reserves and optional linear
/// leaf state, excluding active quantization observers).
pub fn hat_reg_struct_bytes(
    n_features: usize,
    n_leaves: usize,
    n_branches: usize,
    adwin_max_width: u64,
    leaf_prediction: RegLeafPrediction,
    leaf_model: &LeafLinearCfg,
) -> u64 {
    let l = n_leaves as u64;
    let b = n_branches as u64;
    let det = hat_adwin_bytes(adwin_max_width, true);
    let lin = if leaf_prediction.uses_linear() {
        leaf_model.most_leaf_bytes(n_features)
    } else {
        0
    };
    let branch_bytes = HAT_REG_BRANCH_FIXED_BYTES.saturating_add(det);
    let leaf_bytes = HAT_REG_LEAF_FIXED_BYTES
        .saturating_add(det)
        .saturating_add(lin);
    HAT_REG_TREE_HEADER_BYTES
        .saturating_add(branch_bytes.saturating_mul(b))
        .saturating_add(leaf_bytes.saturating_mul(l))
}

/// Worst-case packed observer reserve for one active [`HatRegressor`] leaf
/// under a fixed `radius` (`k * (2 + 48 * max_slots)`).
pub fn hat_reg_obs_reserve(n_features: usize, max_slots: usize) -> u64 {
    let per_feat = QO_HEADER_BYTES.saturating_add(QO_SLOT_BYTES.saturating_mul(max_slots as u64));
    per_feat.saturating_mul(n_features as u64)
}

/// Worst-case packed observer reserve for one active [`HatRegressor`] leaf
/// under adaptive `radius` (`k * (11 + 48 * max_slots)`).
pub fn hat_reg_obs_reserve_adaptive(n_features: usize, max_slots: usize) -> u64 {
    let per_feat = QO_HEADER_BYTES
        .saturating_add(QO_ADAPTIVE_HEADER_BYTES)
        .saturating_add(QO_SLOT_BYTES.saturating_mul(max_slots as u64));
    per_feat.saturating_mul(n_features as u64)
}

impl HatRegressorCfg {
    /// Whether quantization observers adapt their per-feature radius (`radius.is_none()`).
    #[inline]
    pub fn uses_adaptive_radius(&self) -> bool {
        self.radius.is_none()
    }

    /// Worst-case packed observer reserve for one active [`HatRegressor`] leaf.
    #[inline]
    pub fn obs_reserve(&self) -> u64 {
        if self.uses_adaptive_radius() {
            hat_reg_obs_reserve_adaptive(self.n_features, self.max_slots)
        } else {
            hat_reg_obs_reserve(self.n_features, self.max_slots)
        }
    }

    /// Active per-group cap in bytes (`DEFAULT_STATE_BYTES` when unset).
    pub fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(DEFAULT_STATE_BYTES)
    }

    /// Minimum bytes needed for one active root leaf in a single target tree.
    pub fn min_tree_bytes(&self) -> u64 {
        let sb = hat_reg_struct_bytes(
            self.n_features,
            1,
            0,
            self.adwin_max_width,
            self.leaf_prediction,
            &self.leaf_model,
        );
        if self.effective_max_depth() == 0 {
            sb
        } else {
            sb.saturating_add(self.obs_reserve())
        }
    }

    /// Minimum bytes needed across all `n_targets` adaptive trees.
    pub fn min_state_bytes(&self) -> u64 {
        HAT_REG_HEADER_BYTES
            .saturating_add(self.min_tree_bytes().saturating_mul(self.n_targets as u64))
    }

    #[inline]
    fn per_target_budget(&self) -> u64 {
        if self.n_targets == 0 {
            return 0;
        }
        self.cap().saturating_sub(HAT_REG_HEADER_BYTES) / (self.n_targets as u64)
    }

    #[inline]
    fn effective_max_depth(&self) -> usize {
        self.max_depth.unwrap_or(DEFAULT_MAX_DEPTH)
    }

    #[inline]
    fn draw_stream(&self) -> DrawStream {
        DrawStream::new(self.seed, self.group_hash, self.slot).child(self.stream)
    }

    #[inline]
    fn adwin_cfg(&self) -> crate::drift::AdwinCfg {
        hat_adwin_cfg(self.adwin_delta, self.adwin_max_width, AdwinRange::Window)
    }

    #[inline]
    fn new_adwin(&self) -> Adwin {
        Adwin::new(self.adwin_cfg())
    }

    pub fn validate(&self) -> Result<(), String> {
        let k_name = "hat_regressor";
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
                 min_child_weight to the minimum weight each child needs after a split.",
                self.min_child_weight
            ));
        }
        if let Some(r) = self.radius
            && !(r.is_finite() && r > 0.0)
        {
            no.refuse(format!(
                "{k_name}: radius must be finite and above 0, but it is {r}. Set radius to a \
                 positive quantization bucket width such as 0.25, or leave it out to size each \
                 feature's buckets automatically."
            ));
        }
        if self.max_slots < 2 {
            no.refuse(format!(
                "{k_name}: max_slots must be at least 2, but it is {}. Set max_slots to at \
                 least 2 so the observer can form a split.",
                self.max_slots
            ));
        }
        if self.leaf_prediction.uses_linear() {
            no.take(self.leaf_model.validate(k_name));
        }
        if let Some(d) = self.max_depth
            && d > DEFAULT_MAX_DEPTH
        {
            no.refuse(format!(
                "{k_name}: max_depth may be at most {DEFAULT_MAX_DEPTH}, but it is {d}. Lower \
                 max_depth or leave it out."
            ));
        }
        validate_hat_drift(
            k_name,
            self.adwin_delta,
            self.switch_significance,
            self.drift_window_threshold,
            self.adwin_max_width,
            &mut no,
        );
        no.take(check_min_weight(k_name, self.min_weight));
        no.take(check_max_state_bytes(k_name, self.max_state_bytes));
        if self.n_features >= 1
            && self.n_targets >= 1
            && self.max_slots >= 2
            && self.max_state_bytes != Some(0)
        {
            let need = self.min_state_bytes();
            let cap = self.cap();
            if need > cap {
                no.refuse(format!(
                    "{k_name}: {} target(s) with {} features need {need} bytes, past {cap_w}. \
                     {raise_w} or lower max_slots.",
                    self.n_targets,
                    self.n_features,
                    cap_w = crate::cap_words::cap_paren(cap),
                    raise_w = crate::cap_words::raise_at_least(need)
                ));
            }
        }
        if self.stream > crate::MAX_CHILD_STREAM {
            no.refuse(format!(
                "{k_name}: stream must be at most {}, but it is {}. Leave it at 0: a wrapper \
                 sets its members' own.",
                crate::MAX_CHILD_STREAM,
                self.stream
            ));
        }
        no.finish()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum NodeRef {
    Branch(u32),
    Leaf(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParentLink {
    Root,
    Left(usize),
    Right(usize),
    Alternate(usize),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct HatRegBranch {
    feature: u32,
    threshold: f64,
    depth: u16,
    left: NodeRef,
    right: NodeRef,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    alternate: Option<NodeRef>,
    drift_detector: Adwin,
    err_stats: TargetVar,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct HatRegLeaf {
    stats: TargetVar,
    #[serde(default)]
    stats_w2: f64,
    last_split_attempt: f64,
    depth: u16,
    active: bool,
    capped: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    obs: Option<Vec<QoObserver>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    linear: Option<LeafLinear>,
    drift_detector: Adwin,
    err_stats: TargetVar,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pending_radii: Vec<f64>,
    #[serde(
        default,
        skip_serializing_if = "crate::hoeffding_tree_regressor::qo::is_zero"
    )]
    last_split_attempt_w2: f64,
    #[serde(skip)]
    kish_guard: ObsKishGuard,
}

impl HatRegLeaf {
    #[allow(clippy::too_many_arguments)]
    fn new(
        depth: u16,
        stats: TargetVar,
        stats_w2: f64,
        max_depth: usize,
        linear: Option<LeafLinear>,
        drift_detector: Adwin,
        merit_preprune: bool,
        pending_radii: Vec<f64>,
    ) -> Self {
        let active = (depth as usize) < max_depth;
        Self {
            last_split_attempt: if merit_preprune { 0.0 } else { stats.n },
            stats,
            stats_w2,
            depth,
            active,
            capped: false,
            obs: None,
            linear,
            drift_detector,
            err_stats: TargetVar::default(),
            pending_radii: if active { pending_radii } else { Vec::new() },
            last_split_attempt_w2: 0.0,
            kish_guard: ObsKishGuard::default(),
        }
    }

    #[inline]
    fn promise(&self) -> f64 {
        self.stats.s
    }

    #[inline]
    fn predict(&self, x: &[f64], cfg: &HatRegressorCfg) -> Option<f64> {
        if self.stats.n <= 0.0 {
            return None;
        }
        let mean_pred = self.stats.mean;
        match (&self.linear, cfg.leaf_prediction) {
            (Some(lm), pred_mode) if pred_mode.uses_linear() => {
                Some(lm.predict_leaf(x, mean_pred, pred_mode))
            }
            _ => Some(mean_pred),
        }
    }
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct HatRegTree {
    root: NodeRef,
    branches: Vec<HatRegBranch>,
    leaves: Vec<HatRegLeaf>,
    target_weight: f64,
    rows_learned: u64,
    bootstrap_seq: u64,
    n_alternate_trees: u64,
    n_switch_alternate_trees: u64,
    n_pruned_alternate_trees: u64,
}

impl HatRegTree {
    fn new(cfg: &HatRegressorCfg) -> Self {
        let linear = cfg
            .leaf_prediction
            .uses_linear()
            .then(|| LeafLinear::new(cfg.n_features, &cfg.leaf_model));
        let root_leaf = HatRegLeaf::new(
            0,
            TargetVar::default(),
            0.0,
            cfg.effective_max_depth(),
            linear,
            cfg.new_adwin(),
            cfg.merit_preprune,
            Vec::new(),
        );
        Self {
            root: NodeRef::Leaf(0),
            branches: Vec::new(),
            leaves: vec![root_leaf],
            target_weight: 0.0,
            rows_learned: 0,
            bootstrap_seq: 0,
            n_alternate_trees: 0,
            n_switch_alternate_trees: 0,
            n_pruned_alternate_trees: 0,
        }
    }

    #[inline]
    fn struct_bytes(&self, cfg: &HatRegressorCfg) -> u64 {
        hat_reg_struct_bytes(
            cfg.n_features,
            self.leaves.len(),
            self.branches.len(),
            cfg.adwin_max_width,
            cfg.leaf_prediction,
            &cfg.leaf_model,
        )
    }

    fn state_bytes(&self, cfg: &HatRegressorCfg) -> u64 {
        let adaptive = cfg.uses_adaptive_radius();
        let mut obs_b = 0u64;
        for l in &self.leaves {
            if let Some(obs) = l.obs.as_deref() {
                for o in obs {
                    obs_b = obs_b.saturating_add(o.bytes_for(adaptive));
                }
            } else if !l.pending_radii.is_empty() {
                obs_b = obs_b.saturating_add(8u64.saturating_mul(l.pending_radii.len() as u64));
            }
        }
        self.struct_bytes(cfg).saturating_add(obs_b)
    }

    fn reserved_bytes(&self, cfg: &HatRegressorCfg) -> u64 {
        let obs_b = cfg.obs_reserve();
        let active = self.leaves.iter().filter(|l| l.active).count() as u64;
        self.struct_bytes(cfg)
            .saturating_add(active.saturating_mul(obs_b))
    }

    fn set_parent_link(&mut self, link: ParentLink, target: NodeRef) {
        match link {
            ParentLink::Root => self.root = target,
            ParentLink::Left(bi) => self.branches[bi].left = target,
            ParentLink::Right(bi) => self.branches[bi].right = target,
            ParentLink::Alternate(bi) => self.branches[bi].alternate = Some(target),
        }
    }

    #[inline]
    fn node_err(&self, node: NodeRef) -> TargetVar {
        match node {
            NodeRef::Branch(bi) => self.branches[bi as usize].err_stats,
            NodeRef::Leaf(li) => self.leaves[li as usize].err_stats,
        }
    }

    fn main_leaf_of(&self, start: NodeRef, x: &[f64]) -> usize {
        let mut node = start;
        while let NodeRef::Branch(bi) = node {
            let b = &self.branches[bi as usize];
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

    fn collect_leaves(&self, start: NodeRef, x: &[f64], out: &mut Vec<usize>) {
        let mut node = start;
        while let NodeRef::Branch(bi) = node {
            let b = &self.branches[bi as usize];
            if let Some(alt) = b.alternate {
                self.collect_leaves(alt, x, out);
            }
            node = if x[b.feature as usize] <= b.threshold {
                b.left
            } else {
                b.right
            };
        }
        if let NodeRef::Leaf(li) = node {
            out.push(li as usize);
        }
    }

    fn predict(&self, x: &[f64], cfg: &HatRegressorCfg) -> f64 {
        if self.target_weight < cfg.min_weight || self.target_weight <= 0.0 {
            return f64::NAN;
        }
        let mut reached = Vec::with_capacity(4);
        self.collect_leaves(self.root, x, &mut reached);
        let mut sum = 0.0;
        let mut count = 0usize;
        for li in reached {
            if let Some(p) = self.leaves[li].predict(x, cfg).filter(|v| v.is_finite()) {
                sum += p;
                count += 1;
            }
        }
        if count > 0 {
            sum / (count as f64)
        } else {
            f64::NAN
        }
    }

    fn may_grow_split(&self, cfg: &HatRegressorCfg, tree_cap: u64) -> bool {
        hat_reg_struct_bytes(
            cfg.n_features,
            self.leaves.len() + 1,
            self.branches.len() + 1,
            cfg.adwin_max_width,
            cfg.leaf_prediction,
            &cfg.leaf_model,
        ) <= tree_cap
    }

    fn may_spawn_alternate(&self, cfg: &HatRegressorCfg, tree_cap: u64) -> bool {
        hat_reg_struct_bytes(
            cfg.n_features,
            self.leaves.len() + 1,
            self.branches.len(),
            cfg.adwin_max_width,
            cfg.leaf_prediction,
            &cfg.leaf_model,
        ) <= tree_cap
    }

    fn enforce_cap(&mut self, cfg: &HatRegressorCfg, tree_cap: u64) {
        let sb = self.struct_bytes(cfg);
        let reserve = cfg.obs_reserve();
        let budget = tree_cap.saturating_sub(sb);
        let max_active = budget
            .checked_div(reserve)
            .map_or(self.leaves.len(), |n| n as usize);
        let mut elig: Vec<usize> = self
            .leaves
            .iter()
            .enumerate()
            .filter_map(|(i, l)| (l.active || l.capped).then_some(i))
            .collect();
        elig.sort_by(|&a, &b| {
            self.leaves[a]
                .promise()
                .total_cmp(&self.leaves[b].promise())
        });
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
    fn check_kish_split(
        &mut self,
        li: usize,
        parent: ParentLink,
        cfg: &HatRegressorCfg,
        tree_cap: u64,
    ) {
        let (w_obs, w2_obs, n_slots) = {
            let Some(obs) = self.leaves[li].obs.as_deref() else {
                return;
            };
            let (w, w2) = obs[0].total_w_w2();
            (w, w2, obs[0].slots.len())
        };
        let lf = &mut self.leaves[li];
        if w_obs < lf.last_split_attempt {
            lf.last_split_attempt = w_obs;
        }
        if w2_obs < lf.last_split_attempt_w2 {
            lf.last_split_attempt_w2 = w2_obs;
        }
        let w_at = lf.last_split_attempt;
        let w2_at = lf.last_split_attempt_w2;
        let n_inc = incremental_kish_n(w_obs, w2_obs, w_at, w2_at);
        if n_inc >= cfg.grace_period * KISH_SCHEDULE_SLACK {
            if !self.try_split(li, parent, cfg, tree_cap) {
                let lf = &mut self.leaves[li];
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
            lf.kish_guard
                .arm(w_obs, w2_obs, w_at, w2_at, cfg.grace_period, n_slots);
        }
    }

    fn compact(&mut self) {
        let mut old_branches = std::mem::take(&mut self.branches);
        let mut old_leaves = std::mem::take(&mut self.leaves);
        let mut branch_map: Vec<Option<u32>> = vec![None; old_branches.len()];
        let mut leaf_map: Vec<Option<u32>> = vec![None; old_leaves.len()];

        let mut new_branches_order: Vec<usize> = Vec::with_capacity(old_branches.len());
        let mut new_leaves_order: Vec<usize> = Vec::with_capacity(old_leaves.len());
        let mut stack = vec![self.root];
        while let Some(node) = stack.pop() {
            match node {
                NodeRef::Branch(bi) => {
                    let i = bi as usize;
                    if branch_map[i].is_some() {
                        continue;
                    }
                    let new_id = new_branches_order.len() as u32;
                    branch_map[i] = Some(new_id);
                    new_branches_order.push(i);
                    if let Some(alt) = old_branches[i].alternate {
                        stack.push(alt);
                    }
                    stack.push(old_branches[i].right);
                    stack.push(old_branches[i].left);
                }
                NodeRef::Leaf(li) => {
                    let i = li as usize;
                    if leaf_map[i].is_some() {
                        continue;
                    }
                    let new_id = new_leaves_order.len() as u32;
                    leaf_map[i] = Some(new_id);
                    new_leaves_order.push(i);
                }
            }
        }

        let remap = |nr: NodeRef| match nr {
            NodeRef::Branch(bi) => NodeRef::Branch(branch_map[bi as usize].expect("live branch")),
            NodeRef::Leaf(li) => NodeRef::Leaf(leaf_map[li as usize].expect("live leaf")),
        };

        let mut opt_branches: Vec<Option<HatRegBranch>> =
            old_branches.drain(..).map(Some).collect();
        let mut opt_leaves: Vec<Option<HatRegLeaf>> = old_leaves.drain(..).map(Some).collect();

        self.branches = new_branches_order
            .into_iter()
            .map(|old_i| {
                let mut b = opt_branches[old_i].take().expect("unique live branch");
                b.left = remap(b.left);
                b.right = remap(b.right);
                b.alternate = b.alternate.map(remap);
                b
            })
            .collect();
        self.leaves = new_leaves_order
            .into_iter()
            .map(|old_i| opt_leaves[old_i].take().expect("unique live leaf"))
            .collect();
        self.root = remap(self.root);
    }

    fn try_split(
        &mut self,
        li: usize,
        parent: ParentLink,
        cfg: &HatRegressorCfg,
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
        let mut sugg: Vec<(f64, RegSplitCand)> = Vec::with_capacity(cfg.n_features);
        let mut tried = 0usize;
        if let Some(obs) = self.leaves[li].obs.as_deref() {
            for (f, ob) in obs.iter().enumerate() {
                if adaptive && ob.is_provisional() {
                    continue;
                }
                if let Some(c) = ob.best_split(cfg.min_child_weight, cfg.merit_preprune) {
                    tried += ob.slots.len().saturating_sub(1);
                    sugg.push((
                        c.merit,
                        RegSplitCand {
                            feature: f,
                            threshold: c.threshold,
                            left: c.left,
                            right: c.right,
                            left_w2: c.left_w2,
                            right_w2: c.right_w2,
                            split_pos: c.split_pos,
                        },
                    ));
                }
            }
        }
        if sugg.is_empty() {
            return false;
        }
        sugg.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (best_m, best) = &sugg[sugg.len() - 1];
        let n_obs = if cfg.merit_preprune {
            kish_n(best.left.n + best.right.n, best.left_w2 + best.right_w2)
        } else {
            best.left.n + best.right.n
        };
        let eps = (libm::log(1.0 / cfg.delta) / (2.0 * n_obs)).sqrt();
        let chosen = if sugg.len() < 2 {
            *best_m > 0.0
        } else {
            let second_m = sugg[sugg.len() - 2].0;
            *best_m > 0.0 && (second_m / best_m < 1.0 - eps || eps < cfg.tau)
        };
        let differs = !cfg.merit_preprune
            || means_differ(
                &best.left,
                best.left_w2,
                &best.right,
                best.right_w2,
                cfg.delta,
                tried,
            );
        if !(chosen && differs) || !self.may_grow_split(cfg, tree_cap) {
            return false;
        }
        let best = sugg.pop().expect("non-empty scored candidates").1;
        let cur_depth = self.leaves[li].depth;
        let next_depth = cur_depth.saturating_add(1);
        let max_d = cfg.effective_max_depth();
        let (lin_l, lin_r) = match &self.leaves[li].linear {
            Some(lm) => {
                let child = lm.inherit();
                (Some(child.clone()), Some(child))
            }
            None => (None, None),
        };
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
        let new_l = HatRegLeaf::new(
            next_depth,
            best.left,
            best.left_w2,
            max_d,
            lin_l,
            cfg.new_adwin(),
            cfg.merit_preprune,
            left_radii,
        );
        let new_r = HatRegLeaf::new(
            next_depth,
            best.right,
            best.right_w2,
            max_d,
            lin_r,
            cfg.new_adwin(),
            cfg.merit_preprune,
            right_radii,
        );
        let right_idx = self.leaves.len();
        self.leaves[li] = new_l;
        self.leaves.push(new_r);
        let bid = self.branches.len() as u32;
        self.branches.push(HatRegBranch {
            feature: best.feature as u32,
            threshold: best.threshold,
            depth: cur_depth,
            left: NodeRef::Leaf(li as u32),
            right: NodeRef::Leaf(right_idx as u32),
            alternate: None,
            drift_detector: cfg.new_adwin(),
            err_stats: TargetVar::default(),
        });
        self.set_parent_link(parent, NodeRef::Branch(bid));
        self.enforce_cap(cfg, tree_cap);
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn learn_node(
        &mut self,
        node: NodeRef,
        parent: ParentLink,
        x: &[f64],
        y: f64,
        weight: f64,
        target_idx: usize,
        cfg: &HatRegressorCfg,
        tree_cap: u64,
        needs_compact: &mut bool,
    ) {
        match node {
            NodeRef::Leaf(li_u32) => {
                let li = li_u32 as usize;
                let pred_opt = self.leaves[li].predict(x, cfg).filter(|v| v.is_finite());
                if let Some(y_pred) = pred_opt {
                    let abs_err = (y - y_pred).abs();
                    if abs_err.is_finite() {
                        let lf = &mut self.leaves[li];
                        // The direction of a change: ADWIN's estimate before
                        // the row against the newer part's mean the cut kept.
                        let old_err = lf.drift_detector.estimation();
                        let (changed, new_err) = lf.drift_detector.update_estimated(abs_err);
                        lf.err_stats.update(abs_err, 1.0);
                        if changed && new_err < old_err {
                            lf.err_stats = TargetVar::default();
                        }
                    }
                }

                // Ensemble resampling `k` is a frequency, row weight `weight` is
                // an importance (`repeated_weights`: `(k * w, k * w^2)`).
                let (w_eff, w2_eff) = if cfg.bootstrap_sampling {
                    let seq = self.bootstrap_seq;
                    self.bootstrap_seq = seq.saturating_add(1);
                    let k_draw = cfg
                        .draw_stream()
                        .reader(LANE_HAT_BOOTSTRAP, seq, (target_idx as u64) << 32)
                        .next_poisson(1.0);
                    repeated_weights(weight, k_draw.max(1))
                } else {
                    let w2 = weight * weight;
                    (weight, if w2.is_finite() { w2 } else { f64::MAX })
                };

                let max_d = cfg.effective_max_depth();
                let k = cfg.n_features;
                let has_mean = self.leaves[li].stats.n > 0.0;
                let mean_pred = self.leaves[li].stats.mean;
                if let Some(lm) = &mut self.leaves[li].linear {
                    lm.update_w2(
                        x,
                        y,
                        w_eff,
                        w2_eff,
                        mean_pred,
                        has_mean,
                        cfg.leaf_prediction,
                        &cfg.leaf_model,
                    );
                }
                let lf = &mut self.leaves[li];
                lf.stats.update(y, w_eff);
                let nw2 = lf.stats_w2 + w2_eff;
                lf.stats_w2 = if nw2.is_finite() { nw2 } else { f64::MAX };
                if !lf.active {
                    return;
                }
                if (lf.depth as usize) >= max_d {
                    lf.active = false;
                    lf.obs = None;
                    lf.pending_radii.clear();
                    lf.kish_guard.reset();
                    return;
                }
                let adaptive = cfg.uses_adaptive_radius();
                let obs = lf.obs.get_or_insert_with(|| {
                    if adaptive {
                        let pending = std::mem::take(&mut lf.pending_radii);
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
                if let Some(radius) = cfg.radius {
                    for (f, &xf) in x.iter().enumerate().take(k) {
                        obs[f].update_w2(xf, y, w_eff, w2_eff, radius, cfg.max_slots);
                    }
                } else {
                    let mut obs0_changed = false;
                    for (f, &xf) in x.iter().enumerate().take(k) {
                        if obs[f].update_adaptive(xf, y, w_eff, w2_eff, cfg.max_slots) && f == 0 {
                            obs0_changed = true;
                        }
                    }
                    if obs0_changed {
                        lf.kish_guard.reset();
                    }
                }
                if cfg.merit_preprune {
                    if !lf.kish_guard.consume_safe(w_eff, w2_eff) {
                        self.check_kish_split(li, parent, cfg, tree_cap);
                    }
                } else if (lf.stats.n - lf.last_split_attempt) >= cfg.grace_period
                    && !self.try_split(li, parent, cfg, tree_cap)
                {
                    self.leaves[li].last_split_attempt = self.leaves[li].stats.n;
                }
            }
            NodeRef::Branch(bi_u32) => {
                let bi = bi_u32 as usize;
                let main_li = self.main_leaf_of(node, x);
                let pred_opt = self.leaves[main_li]
                    .predict(x, cfg)
                    .filter(|v| v.is_finite());

                let mut error_change = false;
                if let Some(y_pred) = pred_opt {
                    let abs_err = (y - y_pred).abs();
                    if abs_err.is_finite() {
                        // The direction of a change: ADWIN's estimate before
                        // the row against the newer part's mean the cut kept
                        // (river, MOA).
                        let old_err = self.branches[bi].drift_detector.estimation();
                        let new_err;
                        (error_change, new_err) =
                            self.branches[bi].drift_detector.update_estimated(abs_err);
                        self.branches[bi].err_stats.update(abs_err, 1.0);
                        if error_change && new_err < old_err {
                            self.branches[bi].err_stats = TargetVar::default();
                            error_change = false;
                        }
                    }
                }

                if error_change {
                    self.branches[bi].err_stats = TargetVar::default();
                    if self.branches[bi].alternate.is_none()
                        && self.may_spawn_alternate(cfg, tree_cap)
                    {
                        let depth = self.branches[bi].depth;
                        let linear = cfg
                            .leaf_prediction
                            .uses_linear()
                            .then(|| LeafLinear::new(cfg.n_features, &cfg.leaf_model));
                        let alt_leaf = HatRegLeaf::new(
                            depth,
                            TargetVar::default(),
                            0.0,
                            cfg.effective_max_depth(),
                            linear,
                            cfg.new_adwin(),
                            cfg.merit_preprune,
                            Vec::new(),
                        );
                        let alt_idx = self.leaves.len() as u32;
                        self.leaves.push(alt_leaf);
                        self.branches[bi].alternate = Some(NodeRef::Leaf(alt_idx));
                        self.n_alternate_trees += 1;
                        self.enforce_cap(cfg, tree_cap);
                    }
                } else if let Some(alt_ref) = self.branches[bi].alternate {
                    let alt_err = self.node_err(alt_ref);
                    let cur_err = self.branches[bi].err_stats;
                    let thr = cfg.drift_window_threshold as f64;
                    if alt_err.n > thr && cur_err.n > thr {
                        // Two-sided Welch z-test with zero-variance guard.
                        let se = (alt_err.var() / alt_err.n + cur_err.var() / cur_err.n).sqrt();
                        let p_value = if se > 0.0 && se.is_finite() {
                            let z = (alt_err.mean - cur_err.mean).abs() / se;
                            2.0 * crate::special::norm_cdf(-z)
                        } else if alt_err.mean != cur_err.mean {
                            0.0
                        } else {
                            1.0
                        };
                        if p_value <= cfg.switch_significance {
                            if alt_err.mean < cur_err.mean {
                                self.branches[bi].alternate = None;
                                self.set_parent_link(parent, alt_ref);
                                self.n_switch_alternate_trees += 1;
                                *needs_compact = true;
                                return;
                            } else {
                                self.branches[bi].alternate = None;
                                self.n_pruned_alternate_trees += 1;
                                *needs_compact = true;
                            }
                        }
                    }
                }

                if let Some(alt_ref) = self.branches[bi].alternate {
                    self.learn_node(
                        alt_ref,
                        ParentLink::Alternate(bi),
                        x,
                        y,
                        weight,
                        target_idx,
                        cfg,
                        tree_cap,
                        needs_compact,
                    );
                }
                let feat = self.branches[bi].feature as usize;
                let thr = self.branches[bi].threshold;
                let (child, child_link) = if x[feat] <= thr {
                    (self.branches[bi].left, ParentLink::Left(bi))
                } else {
                    (self.branches[bi].right, ParentLink::Right(bi))
                };
                self.learn_node(
                    child,
                    child_link,
                    x,
                    y,
                    weight,
                    target_idx,
                    cfg,
                    tree_cap,
                    needs_compact,
                );
            }
        }
    }

    fn learn_row(
        &mut self,
        x: &[f64],
        y: f64,
        weight: f64,
        target_idx: usize,
        cfg: &HatRegressorCfg,
        tree_cap: u64,
    ) {
        self.target_weight += weight;
        self.rows_learned += 1;
        let gp = ceil_rows(cfg.grace_period);
        if self.rows_learned.is_multiple_of(gp) && self.leaves.iter().any(|l| l.capped) {
            let active = self.leaves.iter().filter(|l| l.active).count().max(1) as u64;
            if self
                .rows_learned
                .is_multiple_of(gp.saturating_mul(active).max(1))
            {
                self.enforce_cap(cfg, tree_cap);
            }
        }
        let mut needs_compact = false;
        let root = self.root;
        self.learn_node(
            root,
            ParentLink::Root,
            x,
            y,
            weight,
            target_idx,
            cfg,
            tree_cap,
            &mut needs_compact,
        );
        if needs_compact {
            self.compact();
            self.enforce_cap(cfg, tree_cap);
        }
    }

    fn has_shape(&self, cfg: &HatRegressorCfg, tree_cap: u64) -> bool {
        if !(self.target_weight.is_finite() && self.target_weight >= 0.0) {
            return false;
        }
        let n_leaves = self.leaves.len();
        let n_branches = self.branches.len();
        if n_leaves == 0 {
            return false;
        }
        let k = cfg.n_features;
        let max_d = cfg.effective_max_depth();
        let want_lin = cfg.leaf_prediction.uses_linear();
        let mut seen_branch = vec![false; n_branches];
        let mut seen_leaf = vec![false; n_leaves];
        let mut stack: Vec<(NodeRef, usize)> = Vec::with_capacity(n_leaves + n_branches);
        stack.push((self.root, 0));
        while let Some((node, depth)) = stack.pop() {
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
                    let b = &self.branches[i];
                    if (b.feature as usize) >= k
                        || !b.threshold.is_finite()
                        || b.depth as usize != depth
                        || !b.drift_detector.sound()
                        || !b.drift_detector.fits(&cfg.adwin_cfg())
                        || !b.err_stats.is_valid()
                    {
                        return false;
                    }
                    if let Some(alt) = b.alternate {
                        stack.push((alt, depth));
                    }
                    stack.push((b.right, depth + 1));
                    stack.push((b.left, depth + 1));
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
                }
            }
        }
        if !seen_branch.iter().all(|&s| s) || !seen_leaf.iter().all(|&s| s) {
            return false;
        }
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
                || !lf.drift_detector.sound()
                || !lf.drift_detector.fits(&cfg.adwin_cfg())
                || !lf.err_stats.is_valid()
            {
                return false;
            }
            let adaptive = cfg.uses_adaptive_radius();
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
            match (&lf.linear, want_lin) {
                (Some(lm), true) => {
                    if !lm.sound(k, &cfg.leaf_model) {
                        return false;
                    }
                }
                (None, false) => {}
                _ => return false,
            }
        }
        self.reserved_bytes(cfg) <= tree_cap
    }
}

/// Hoeffding Adaptive Tree online regressor (Bifet and Gavaldà 2009).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HatRegressor {
    cfg: HatRegressorCfg,
    w_sum: f64,
    trees: Vec<HatRegTree>,
}

impl HatRegressor {
    pub fn new(cfg: HatRegressorCfg) -> Result<Self, String> {
        cfg.validate()?;
        let trees = (0..cfg.n_targets).map(|_| HatRegTree::new(&cfg)).collect();
        Ok(Self {
            cfg,
            w_sum: 0.0,
            trees,
        })
    }

    pub fn cfg(&self) -> &HatRegressorCfg {
        &self.cfg
    }

    /// The child stream its leaves' bootstrap weights are drawn from, `None`
    /// where it draws none (`bootstrap_sampling` off).
    pub(crate) fn draw_stream_id(&self) -> Option<u64> {
        self.cfg.bootstrap_sampling.then_some(self.cfg.stream)
    }

    /// Draw the leaves' bootstrap weights from child stream `stream` from
    /// here on; nothing where it draws none, whose settings stay as they
    /// were.
    pub(crate) fn set_draw_stream(&mut self, stream: u64) {
        if self.cfg.bootstrap_sampling {
            self.cfg.stream = stream.min(crate::MAX_CHILD_STREAM);
        }
    }

    /// Whether `other`'s settings are these, its draw stream aside: a
    /// wrapper's members differ in that alone.
    pub(crate) fn same_settings_but_stream(&self, other: &Self) -> bool {
        self.cfg
            == HatRegressorCfg {
                stream: self.cfg.stream,
                ..other.cfg.clone()
            }
    }

    #[inline]
    pub fn n_features(&self) -> usize {
        self.cfg.n_features
    }

    #[inline]
    pub fn n_targets(&self) -> usize {
        self.cfg.n_targets
    }

    #[inline]
    pub fn n_outputs(&self) -> usize {
        self.cfg.n_targets
    }

    #[inline]
    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    pub fn target_weight(&self, target: usize) -> f64 {
        self.trees[target].target_weight
    }

    pub fn total_leaves(&self) -> usize {
        self.trees.iter().map(|t| t.leaves.len()).sum()
    }

    pub fn total_branches(&self) -> usize {
        self.trees.iter().map(|t| t.branches.len()).sum()
    }

    pub fn n_alternate_trees(&self) -> u64 {
        self.trees.iter().map(|t| t.n_alternate_trees).sum()
    }

    /// `emit_n_replaced`'s extra: each target's subtrees replaced by their alternates before the row, from the
    /// state as the row finds it (pre-target).
    fn counts_extra(&self) -> Option<Extra> {
        self.cfg.emit_n_replaced.then(|| Extra::Counts {
            counts: self
                .trees
                .iter()
                .map(|t| t.n_switch_alternate_trees as f64)
                .collect(),
        })
    }

    pub fn n_switch_alternate_trees(&self) -> u64 {
        self.trees.iter().map(|t| t.n_switch_alternate_trees).sum()
    }

    pub fn n_pruned_alternate_trees(&self) -> u64 {
        self.trees.iter().map(|t| t.n_pruned_alternate_trees).sum()
    }

    pub fn n_live_alternate_trees(&self) -> usize {
        self.trees
            .iter()
            .flat_map(|t| t.branches.iter())
            .filter(|b| b.alternate.is_some())
            .count()
    }

    pub fn state_bytes(&self) -> u64 {
        let trees_b: u64 = self
            .trees
            .iter()
            .fold(0u64, |acc, t| acc.saturating_add(t.state_bytes(&self.cfg)));
        HAT_REG_HEADER_BYTES.saturating_add(trees_b)
    }

    pub fn reserved_bytes(&self) -> u64 {
        let trees_b: u64 = self.trees.iter().fold(0u64, |acc, t| {
            acc.saturating_add(t.reserved_bytes(&self.cfg))
        });
        HAT_REG_HEADER_BYTES.saturating_add(trees_b)
    }

    /// Set the per-group packed state cap, giving up what the state can
    /// (observers, splitters, rules, subtrees) to hold it.
    ///
    /// # Errors
    ///
    /// A cap below what the state's structure needs ([`Self::min_cap_now`]):
    /// the state and its cap are left as they were.
    pub fn try_set_state_cap(&mut self, cap: Option<u64>) -> Result<(), String> {
        let mut next = self.clone();
        if next.apply_state_cap(cap).is_ok() && next.sound() {
            *self = next;
            Ok(())
        } else {
            Err(crate::cap_shrink::cap_refusal(
                "hat_regressor",
                cap.unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES),
                self.min_cap_now(),
            ))
        }
    }

    /// The smallest cap [`Self::try_set_state_cap`] takes now: what the state's
    /// structure needs once it has given up every part it can.
    pub fn min_cap_now(&self) -> u64 {
        crate::cap_shrink::least_cap(self.reserved_bytes(), |c| {
            let mut next = self.clone();
            next.apply_state_cap(Some(c)).is_ok() && next.sound()
        })
    }

    fn apply_state_cap(&mut self, cap: Option<u64>) -> Result<(), String> {
        self.cfg.max_state_bytes = cap;
        let budget = self.cfg.per_target_budget();
        for t in &mut self.trees {
            t.enforce_cap(&self.cfg, budget);
        }
        Ok(())
    }

    pub fn sound(&self) -> bool {
        if self.cfg.validate().is_err() {
            return false;
        }
        if !(self.w_sum.is_finite() && self.w_sum >= 0.0) {
            return false;
        }
        if self.trees.len() != self.cfg.n_targets {
            return false;
        }
        let budget = self.cfg.per_target_budget();
        if !self.trees.iter().all(|t| t.has_shape(&self.cfg, budget)) {
            return false;
        }
        self.reserved_bytes() <= self.cfg.cap()
    }

    pub fn validate_restored(self) -> Result<Self, StateError> {
        crate::model::check_cfg("hat_regressor", self.cfg.validate())?;
        if !self.sound() {
            return Err(crate::model::damaged(
                "hat_regressor",
                "its tree state has the wrong shape",
            ));
        }
        Ok(self)
    }

    fn write_refused(&self, out: &mut Step) {
        out.pred.clear();
        out.pred.resize(self.cfg.n_targets, f64::NAN);
        out.n_eff = self.w_sum;
        out.extra = self.counts_extra();
        out.withheld = Reason::None;
        self.target_n_eff_into(&mut out.target_n_eff);
        out.share_weights();
    }

    pub fn predict_into(&self, x: &[f64], d_clock: f64, out: &mut Step) {
        if x.len() != self.cfg.n_features || !all_usable(x) || !usable(d_clock) || d_clock < 0.0 {
            self.write_refused(out);
            return;
        }
        out.n_eff = self.w_sum;
        out.extra = self.counts_extra();
        out.withheld = Reason::None;
        self.target_n_eff_into(&mut out.target_n_eff);
        out.pred.clear();
        out.pred.reserve(self.trees.len());
        for t in &self.trees {
            out.pred.push(t.predict(x, &self.cfg));
        }
        out.withhold_nan(if self.w_sum > 0.0 {
            Reason::NotIdentified
        } else {
            Reason::WarmRows
        });
        out.share_weights();
    }

    /// Out-of-sample prediction, then the row's update of each target's
    /// tree whose target the row holds.
    pub fn learn_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        if x.len() != self.cfg.n_features
            || y.len() != self.cfg.n_targets
            || !all_usable(x)
            || !usable(d_clock)
            || d_clock < 0.0
            || !usable(weight)
            || weight < 0.0
        {
            self.write_refused(out);
            return;
        }
        self.predict_into(x, d_clock, out);
        if weight < f64::MIN_POSITIVE {
            return;
        }
        self.w_sum += weight;
        let budget = self.cfg.per_target_budget();
        for (ti, t) in self.trees.iter_mut().enumerate() {
            if let Some(yv) = y[ti]
                && usable(yv)
            {
                t.learn_row(x, yv, weight, ti, &self.cfg, budget);
            }
        }
    }
}

impl OnlineModel for HatRegressor {
    /// The nulls the read names ([`crate::OnlineModel::name_nulls`]): before
    /// any row is learned, its warm-up; after, a target's tree no row of
    /// that target has reached yet.
    #[inline]
    fn name_nulls(&self, out: &mut Step) {
        let reason = if out.n_eff > 0.0 {
            Reason::NotIdentified
        } else {
            Reason::WarmRows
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
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            *out = refused;
            return;
        }
        self.learn_into(x, y, d_clock, weight, out);
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let mut out = Step::default();
        self.predict_into(x, d_clock, &mut out);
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

    /// Each target's own weight: the rows on which that target was present.
    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        out.extend(self.trees.iter().map(|t| t.target_weight));
        true
    }

    /// The run's cap: each tree gives up what it can (observers, then live
    /// alternates) to fit under a smaller one ([`HatRegressor::try_set_state_cap`]).
    /// A cap the structure cannot fit under is set as it stands, and
    /// [`Self::held_state`] then has the load refused in the cap's words.
    fn set_state_cap(&mut self, cap: Option<u64>) {
        if self.try_set_state_cap(cap).is_err() {
            self.cfg.max_state_bytes = cap;
        }
    }

    /// The bytes the trees hold to their cap, and the cap.
    fn held_state(&self) -> Option<(u64, u64)> {
        Some((self.reserved_bytes(), self.cfg.cap()))
    }

    /// The trees' packed bytes as their cap holds them.
    fn grown_bytes(&self) -> Option<u64> {
        Some(self.reserved_bytes())
    }

    fn state(&self) -> State {
        State::new(ModelState::HatRegressor(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::HatRegressor(m) => (**m).clone().validate_restored(),
            other => Err(StateError::WrongModel {
                expected: "hat_regressor",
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

    fn n_outputs(&self) -> usize {
        self.cfg.n_targets
    }
}

#[cfg(test)]
mod split_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::leaf_linear::LeafLinearKind;
    use crate::model::INPUT_BOUND;

    #[test]
    fn predict_matches_step_and_zero_weight_is_bit_identical() {
        let cfg = HatRegressorCfg {
            n_features: 4,
            n_targets: 2,
            grace_period: 40.0,
            delta: 0.01,
            drift_window_threshold: 100,
            leaf_prediction: RegLeafPrediction::Adaptive,
            leaf_model: LeafLinearCfg {
                kind: LeafLinearKind::Ridge,
                ..Default::default()
            },
            seed: 42,
            ..Default::default()
        };
        let mut a = HatRegressor::new(cfg.clone()).unwrap();
        let mut b = HatRegressor::new(cfg).unwrap();
        let mut s = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next_u = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for i in 0..350 {
            let x = [
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
            ];
            let y0 = if x[0] > 0.0 { 2.0 * x[1] + 1.0 } else { -x[1] };
            let y1 = -0.5 * x[2] + x[3];
            let ys = [Some(y0), if i % 5 == 0 { None } else { Some(y1) }];
            let pa = a.predict(&x, 1.0);
            let sa = a.step(&x, &ys, 1.0, 1.0);
            assert_eq!(pa.n_eff.to_bits(), sa.n_eff.to_bits());
            for (p, q) in pa.pred.iter().zip(&sa.pred) {
                assert_eq!(p.to_bits(), q.to_bits(), "row {i}: predict != step");
            }
            if i % 4 == 0 {
                let z = b.step(&x, &ys, 1.0, 0.0);
                assert_eq!(z.n_eff.to_bits(), pa.n_eff.to_bits());
            }
            let sb = b.step(&x, &ys, 1.0, 1.0);
            for (p, q) in sa.pred.iter().zip(&sb.pred) {
                assert_eq!(p.to_bits(), q.to_bits(), "row {i}: zero-weight drift");
            }
            assert!(a.state_bytes() <= a.reserved_bytes());
            assert!(a.reserved_bytes() <= a.cfg().cap());
        }
        assert_eq!(a, b);
    }

    #[test]
    fn noiseless_step_flip_triggers_zero_variance_guarded_swap_and_compacts() {
        // Exact noiseless piecewise-constant flip: exercises the zero-variance
        // guard in Welch's z-test (which raises ZeroDivisionError in river) and
        // verifies bounded memory compaction across 3 drift cycles.
        let mut cfg = HatRegressorCfg {
            n_features: 3,
            n_targets: 1,
            grace_period: 30.0,
            delta: 0.01,
            drift_window_threshold: 120,
            adwin_delta: 0.01,
            leaf_prediction: RegLeafPrediction::Mean,
            seed: 5,
            ..Default::default()
        };
        let cap = 128 * 1024;
        cfg.max_state_bytes = Some(cap);
        let mut m = HatRegressor::new(cfg).unwrap();
        let mut s = 0x1357_9bdf_2468_ace0_u64;
        let mut next_u = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for cycle in 0..3usize {
            let sign = if cycle.is_multiple_of(2) { 1.0 } else { -1.0 };
            for _ in 0..700 {
                let x = [
                    next_u() * 2.0 - 1.0,
                    next_u() * 2.0 - 1.0,
                    next_u() * 2.0 - 1.0,
                ];
                let y = if x[0] > 0.0 { 4.0 * sign } else { -4.0 * sign };
                m.step(&x, &[Some(y)], 1.0, 1.0);
                assert!(m.state_bytes() <= m.reserved_bytes());
                assert!(m.reserved_bytes() <= cap);
                assert!(m.sound());
            }
        }
        assert!(m.n_alternate_trees() > 0);
        assert!(m.n_switch_alternate_trees() > 0);

        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let mut restored = rmp_serde::from_slice::<HatRegressor>(&bytes)
            .unwrap()
            .validate_restored()
            .unwrap();
        assert_eq!(m, restored);

        let before = restored.clone();
        let bad = restored.step(&[INPUT_BOUND * 2.0, 0.0, 0.0], &[Some(1.0)], 1.0, 1.0);
        assert!(bad.pred[0].is_nan());
        assert_eq!(restored, before);
    }
    /// A one-split step whose noise rises from sd 0.1 to sd 0.3 at row
    /// 3,000: the root branch's absolute error rises threefold, a moderate
    /// rise ADWIN finds. The direction of the change is ADWIN's estimate
    /// before the row against the newer part's mean after the cut, as river
    /// and MOA read it; a running mean read one row later says "fell"
    /// whenever that row's error was below the mean, and no alternate is
    /// grown.
    #[test]
    fn moderate_error_rise_spawns_an_alternate_at_the_branch() {
        let mut missed = Vec::new();
        for seed in 0..20u64 {
            let mut m = HatRegressor::new(HatRegressorCfg {
                n_features: 2,
                n_targets: 1,
                grace_period: 50.0,
                delta: 0.01,
                leaf_prediction: RegLeafPrediction::Mean,
                seed,
                ..Default::default()
            })
            .unwrap();
            let mut s = 0x2545_f491_4f6c_dd1d_u64 ^ seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let mut next_u = || {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
            };
            let mut spawned = false;
            for i in 0..6000 {
                let x = [next_u() * 2.0 - 1.0, next_u() * 2.0 - 1.0];
                let sd = if i < 3000 { 0.1 } else { 0.3 };
                let (u1, u2) = (next_u(), next_u());
                let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
                let y = if x[0] > 0.0 { 1.0 } else { -1.0 } + sd * z;
                m.step(&x, &[Some(y)], 1.0, 1.0);
                let t = &m.trees[0];
                if i == 2999 {
                    assert!(
                        matches!(t.root, NodeRef::Branch(_)),
                        "seed {seed}: the root has not split before the rise"
                    );
                    assert_eq!(m.n_live_alternate_trees(), 0, "seed {seed}");
                }
                if i >= 3000
                    && let NodeRef::Branch(b) = t.root
                    && t.branches[b as usize].alternate.is_some()
                {
                    spawned = true;
                }
            }
            if !spawned {
                missed.push(seed);
            }
        }
        assert!(
            missed.is_empty(),
            "no alternate at the root after the rise for seeds {missed:?}"
        );
    }

    /// A restored detector is held to the config's settings, not only to
    /// its own: one whose `max_width` is past the config's holds more than
    /// the byte count reserves for it, and one with another `delta` or range
    /// flags at another rate. Each is sound on its own, so a load took it.
    #[test]
    fn a_restored_detector_with_other_settings_is_refused() {
        let cfg = HatRegressorCfg {
            n_features: 2,
            grace_period: 50.0,
            delta: 0.01,
            leaf_prediction: RegLeafPrediction::Mean,
            seed: 3,
            ..Default::default()
        };
        let mut m = HatRegressor::new(cfg.clone()).unwrap();
        let mut s = 0x0dd5_eed5_u64;
        let mut next_u = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for _ in 0..800 {
            let x = [next_u() * 2.0 - 1.0, next_u() * 2.0 - 1.0];
            let y = if x[0] > 0.0 { 1.0 } else { -1.0 } + 0.2 * (next_u() - 0.5);
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        assert!(!m.trees[0].branches.is_empty());
        let (d, w) = (cfg.adwin_delta, cfg.adwin_max_width);
        for (what, other) in [
            ("max_width", hat_adwin_cfg(d, 2 * w, AdwinRange::Window)),
            ("delta", hat_adwin_cfg(0.01, w, AdwinRange::Window)),
            ("range", hat_adwin_cfg(d, w, AdwinRange::Fixed(1.0))),
        ] {
            for at_branch in [false, true] {
                let mut bad = m.clone();
                if at_branch {
                    bad.trees[0].branches[0].drift_detector = Adwin::new(other);
                } else {
                    bad.trees[0].leaves[0].drift_detector = Adwin::new(other);
                }
                let bytes = rmp_serde::to_vec_named(&bad).unwrap();
                let back = rmp_serde::from_slice::<HatRegressor>(&bytes).unwrap();
                assert!(
                    back.validate_restored().is_err(),
                    "{what} (branch {at_branch}): a detector of other settings loaded"
                );
            }
        }
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let back = rmp_serde::from_slice::<HatRegressor>(&bytes).unwrap();
        assert_eq!(back.validate_restored().unwrap(), m);
    }
}

#[cfg(test)]
mod mutant_tests;
