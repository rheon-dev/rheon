//! `ArfRegressor`: Adaptive Random Forest regressor (Gomes et al. 2018) with
//! Philox Poisson online bagging, per-leaf random feature subspaces, shared
//! online linear leaves (`Mean`, `Model`, or `Adaptive`), per-tree scale-free
//! ADWIN warning and drift detectors (`AdwinRange::Window` on `|y - y_hat|`)
//! with background replacement trees, and an exact per-group packed byte cap.
//!
//! Each target maintains an independent forest of `n_models` subspace FIMT-DD
//! trees. Active leaves keep quantization observers (`QoObserver`) only for
//! their `m = max_features.resolve(k)` sampled features and optionally a shared
//! [`LeafLinear`] predictor across all `k` features (inherited via parent MAP
//! prior on splits). Prediction combines ready trees by median (default,
//! matching Gomes et al. 2018) or mean, with optional inverse-error weighting
//! (`sum_i w_i * y_i` with normalized weights summing to 1).
//!
//! **Portability and contracts.** Split bounds (`log`) and Philox draws use
//! pure-Rust `libm` so discrete split decisions, subspace draws, Poisson
//! weights, drift alarms, predictions, and saved states are bit-identical
//! across macOS, Linux, and Windows. A zero-weight row predicts out-of-sample
//! and leaves every tree, detector, and Philox counter untouched.

use serde::{Deserialize, Serialize};

use crate::arf::{
    ArfAggregation, ArfMaxFeatures, DEFAULT_ARF_ADWIN_MAX_WIDTH, arf_adwin_bytes, arf_adwin_cfg,
    validate_detectors,
};
use crate::clock_span::{DEFAULT_STATE_BYTES, check_max_state_bytes};
use crate::drift::{Adwin, AdwinRange};
use crate::hoeffding_tree_classifier::repeated_weights;
use crate::hoeffding_tree_regressor::qo::{
    KISH_SCHEDULE_SLACK, ObsKishGuard, QO_ADAPTIVE_HEADER_BYTES, QO_HEADER_BYTES, QO_SLOT_BYTES,
    QoObserver, TargetVar, incremental_kish_n, kish_n,
};
use crate::hoeffding_tree_regressor::{ceil_rows, means_differ};
use crate::leaf_linear::{LeafLinear, LeafLinearCfg, LinearCols, RegLeafPrediction};
use crate::model::{
    Extra, ModelState, OnlineModel, Reason, State, StateError, Step, all_usable, check_dims,
    check_min_weight, check_schema, usable,
};
use crate::philox::{DrawStream, LANE_ARF_POISSON, LANE_ARF_SUBSPACE};
use crate::tree_columns::{BranchCols, Lists, QoCols, VarCols, all_of_len, flatten, link, unlink};

// Scans of a leaf's whole observed weight, which the guard spares between
// attempts: what its test counts.
#[cfg(test)]
thread_local! {
    static EXACT_SCANS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Packed forest-level header bytes.
const ARF_REG_FOREST_HEADER_BYTES: u64 = 64;
/// Packed per-target fixed header bytes (`target_weight`, `rows_learned`).
const ARF_REG_TARGET_HEADER_BYTES: u64 = 16;
/// Packed per-member fixed bytes (`sq_err_sum`, `total_weight`, `n_warnings`,
/// `n_drifts`, `subspace_seq`, flags).
const ARF_REG_MEMBER_FIXED_BYTES: u64 = 48;
/// Packed per-tree fixed header bytes (`target_weight`, `rows_learned`, `root`).
const ARF_REG_TREE_HEADER_BYTES: u64 = 24;
/// Packed branch bytes (`feature: u32`, `threshold: f64`, `left: i32`, `right: i32`).
const ARF_REG_BRANCH_BYTES: u64 = 20;
/// Packed fixed leaf bytes (`n`, `mean`, `s`, `stats_w2`, `last`, `last_w2` = 48, `depth: u16` = 2, `flags: u8` = 1).
const ARF_REG_LEAF_FIXED_BYTES: u64 = 51;
/// Default effective depth ceiling when `max_depth` is `None`.
const DEFAULT_MAX_DEPTH: usize = u16::MAX as usize;

/// Configuration for [`ArfRegressor`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArfRegressorCfg {
    /// Number of numeric features (`>= 1`).
    pub n_features: usize,
    /// Number of targets (`>= 1`; one independent forest per target).
    pub n_targets: usize,
    /// Number of trees per target forest (`>= 1`; default `10`).
    pub n_models: usize,
    /// Features randomly sampled per leaf (default [`ArfMaxFeatures::Sqrt`]).
    pub max_features: ArfMaxFeatures,
    /// Poisson bagging rate `lambda_value > 0` (default `6.0`, Leveraging Bagging).
    pub lambda_value: f64,
    /// Tree aggregation rule (default [`ArfAggregation::Median`]).
    pub aggregation: ArfAggregation,
    /// Weight member predictions by online accuracy (inverse MSE; default `false`,
    /// matching Gomes et al. 2018).
    pub weighted_vote: bool,
    /// ADWIN drift detector confidence in `(0, 1)`, or `None` to disable
    /// (default `Some(0.001)`).
    pub adwin_delta: Option<f64>,
    /// ADWIN warning detector confidence in `(0, 1)`, or `None` to disable
    /// background trees (default `Some(0.01)`).
    pub warning_delta: Option<f64>,
    /// Maximum window width of each member's ADWIN detectors (default `2048`).
    pub adwin_max_width: u64,
    /// Learned weight at a leaf between split attempts (`> 0`, finite; default `50.0`).
    pub grace_period: f64,
    /// Hoeffding bound error probability in `(0, 1)` (default `0.01`).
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
    /// Emit `n_replaced` (`Int64`): the trees replaced on a drift before
    /// the row (default `false`).
    #[serde(default)]
    pub emit_n_replaced: bool,
}

impl Default for ArfRegressorCfg {
    fn default() -> Self {
        Self {
            emit_n_replaced: false,
            n_features: 1,
            n_targets: 1,
            n_models: 10,
            max_features: ArfMaxFeatures::Sqrt,
            lambda_value: 6.0,
            aggregation: ArfAggregation::Median,
            weighted_vote: false,
            adwin_delta: Some(0.001),
            warning_delta: Some(0.01),
            adwin_max_width: DEFAULT_ARF_ADWIN_MAX_WIDTH,
            grace_period: 50.0,
            delta: 0.01,
            tau: 0.05,
            min_child_weight: 5.0,
            radius: None,
            max_slots: 32,
            merit_preprune: true,
            leaf_prediction: RegLeafPrediction::Adaptive,
            leaf_model: LeafLinearCfg::default(),
            max_depth: None,
            min_weight: 0.0,
            max_state_bytes: None,
            seed: 0,
            group_hash: 0,
            slot: 0,
        }
    }
}

/// Packed structural bytes of one ARF regression tree (excluding active
/// quantization observers, including each leaf's subspace indices and optional
/// linear leaf state).
pub fn arf_reg_struct_bytes(
    n_features: usize,
    subspace_len: usize,
    n_leaves: usize,
    n_branches: usize,
    leaf_prediction: RegLeafPrediction,
    leaf_model: &LeafLinearCfg,
) -> u64 {
    let m = subspace_len as u64;
    let l = n_leaves as u64;
    let b = n_branches as u64;
    let extra_leaf = if leaf_prediction.uses_linear() {
        leaf_model.most_leaf_bytes(n_features)
    } else {
        0
    };
    let leaf_bytes = ARF_REG_LEAF_FIXED_BYTES
        .saturating_add(4u64.saturating_mul(m))
        .saturating_add(extra_leaf);
    ARF_REG_TREE_HEADER_BYTES
        .saturating_add(ARF_REG_BRANCH_BYTES.saturating_mul(b))
        .saturating_add(leaf_bytes.saturating_mul(l))
}

/// Worst-case packed observer reserve for one active ARF regression leaf
/// under a fixed `radius` (`m * (2 + 48 * max_slots)`).
pub fn arf_reg_obs_reserve(subspace_len: usize, max_slots: usize) -> u64 {
    let per_feat = QO_HEADER_BYTES.saturating_add(QO_SLOT_BYTES.saturating_mul(max_slots as u64));
    per_feat.saturating_mul(subspace_len as u64)
}

/// Worst-case packed observer reserve for one active ARF regression leaf
/// under adaptive `radius` (`m * (11 + 48 * max_slots)`).
pub fn arf_reg_obs_reserve_adaptive(subspace_len: usize, max_slots: usize) -> u64 {
    let per_feat = QO_HEADER_BYTES
        .saturating_add(QO_ADAPTIVE_HEADER_BYTES)
        .saturating_add(QO_SLOT_BYTES.saturating_mul(max_slots as u64));
    per_feat.saturating_mul(subspace_len as u64)
}

impl ArfRegressorCfg {
    /// Whether quantization observers adapt their per-feature radius (`radius.is_none()`).
    #[inline]
    pub fn uses_adaptive_radius(&self) -> bool {
        self.radius.is_none()
    }

    /// Worst-case packed observer reserve for one active ARF regression leaf.
    #[inline]
    pub fn obs_reserve(&self) -> u64 {
        let m = self.subspace_len();
        if self.uses_adaptive_radius() {
            arf_reg_obs_reserve_adaptive(m, self.max_slots)
        } else {
            arf_reg_obs_reserve(m, self.max_slots)
        }
    }

    /// Active per-group cap in bytes (`DEFAULT_STATE_BYTES` when unset).
    pub fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(DEFAULT_STATE_BYTES)
    }

    /// Resolved number of features observed per leaf (`1..=n_features`).
    #[inline]
    pub fn subspace_len(&self) -> usize {
        self.max_features.resolve(self.n_features)
    }

    /// Fixed non-tree bytes for the forest header, target headers, member
    /// metadata, and worst-case windowed ADWIN detector reserves.
    pub fn fixed_overhead_bytes(&self) -> u64 {
        let det_each = arf_adwin_bytes(self.adwin_max_width, true);
        let det_per_member = (u64::from(self.adwin_delta.is_some())
            + u64::from(self.warning_delta.is_some()))
        .saturating_mul(det_each);
        let per_member = ARF_REG_MEMBER_FIXED_BYTES.saturating_add(det_per_member);
        let per_target = ARF_REG_TARGET_HEADER_BYTES
            .saturating_add(per_member.saturating_mul(self.n_models as u64));
        ARF_REG_FOREST_HEADER_BYTES.saturating_add(per_target.saturating_mul(self.n_targets as u64))
    }

    /// Minimum bytes needed for one active root leaf in a single member tree.
    pub fn min_tree_bytes(&self) -> u64 {
        let m = self.subspace_len();
        let sb = arf_reg_struct_bytes(
            self.n_features,
            m,
            1,
            0,
            self.leaf_prediction,
            &self.leaf_model,
        );
        if self.effective_max_depth() == 0 {
            sb
        } else {
            sb.saturating_add(self.obs_reserve())
        }
    }

    /// Minimum bytes needed for all `n_targets * n_models` members.
    pub fn min_state_bytes(&self) -> u64 {
        let total_trees = (self.n_targets as u64).saturating_mul(self.n_models as u64);
        self.fixed_overhead_bytes()
            .saturating_add(self.min_tree_bytes().saturating_mul(total_trees))
    }

    #[inline]
    fn per_member_budget(&self) -> u64 {
        let total_trees = (self.n_targets as u64).saturating_mul(self.n_models as u64);
        if total_trees == 0 {
            return 0;
        }
        self.cap().saturating_sub(self.fixed_overhead_bytes()) / total_trees
    }

    #[inline]
    fn effective_max_depth(&self) -> usize {
        self.max_depth.unwrap_or(DEFAULT_MAX_DEPTH)
    }

    #[inline]
    fn draw_stream(&self) -> DrawStream {
        DrawStream::new(self.seed, self.group_hash, self.slot)
    }

    pub fn validate(&self) -> Result<(), String> {
        let k_name = "arf_regressor";
        let mut no = crate::Refusals::new();
        no.take(check_dims(k_name, self.n_features, self.n_targets));
        if self.n_models == 0 {
            no.refuse(format!(
                "{k_name}: n_models must be at least 1, but it is 0. Set n_models to the number \
                 of trees in each target forest."
            ));
        }
        self.max_features.validate(k_name, self.n_features, &mut no);
        if !(self.lambda_value.is_finite() && self.lambda_value > 0.0) {
            no.refuse(format!(
                "{k_name}: lambda_value must be finite and above 0, but it is {}. Set lambda_value to the \
                 Poisson bagging rate, such as 6.0.",
                self.lambda_value
            ));
        }
        validate_detectors(
            k_name,
            self.adwin_delta,
            self.warning_delta,
            self.adwin_max_width,
            &mut no,
        );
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
                 to the Hoeffding bound error probability, such as 0.01.",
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
        no.take(check_min_weight(k_name, self.min_weight));
        no.take(check_max_state_bytes(k_name, self.max_state_bytes));
        if self.n_features >= 1
            && self.n_targets >= 1
            && self.n_models >= 1
            && self.max_slots >= 2
            && self.max_state_bytes != Some(0)
        {
            let need = self.min_state_bytes();
            let cap = self.cap();
            if need > cap {
                no.refuse(format!(
                    "{k_name}: {} trees across {} target(s) need {need} bytes, past {cap_w}. \
                     {raise_w} or lower n_models or max_slots.",
                    self.n_models,
                    self.n_targets,
                    cap_w = crate::cap_words::cap_paren(cap),
                    raise_w = crate::cap_words::raise_at_least(need)
                ));
            }
        }
        no.finish()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NodeRef {
    Branch(u32),
    Leaf(u32),
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ArfRegBranch {
    feature: u32,
    threshold: f64,
    left: NodeRef,
    right: NodeRef,
}

#[derive(Debug, Clone, PartialEq)]
struct ArfRegLeaf {
    stats: TargetVar,
    stats_w2: f64,
    last_split_attempt: f64,
    depth: u16,
    active: bool,
    capped: bool,
    subspace: Vec<u32>,
    obs: Option<Vec<QoObserver>>,
    linear: Option<LeafLinear>,
    pending_radii: Vec<f64>,
    last_split_attempt_w2: f64,
    /// Not saved: a load starts it empty, which forces one exact scan.
    kish_guard: ObsKishGuard,
}

impl ArfRegLeaf {
    #[allow(clippy::too_many_arguments)]
    fn new(
        depth: u16,
        stats: TargetVar,
        stats_w2: f64,
        max_depth: usize,
        subspace: Vec<u32>,
        linear: Option<LeafLinear>,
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
            subspace,
            obs: None,
            linear,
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
    fn predict(&self, x: &[f64], cfg: &ArfRegressorCfg) -> Option<f64> {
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

/// One subspace FIMT-DD regression tree inside [`ArfRegressor`], saved as
/// columns (`crate::tree_columns`): a field's values for every node at once.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(try_from = "RegTreeCols")]
struct ArfRegTree {
    root: NodeRef,
    branches: Vec<ArfRegBranch>,
    leaves: Vec<ArfRegLeaf>,
    target_weight: f64,
    rows_learned: u64,
}

fn link_of(n: NodeRef) -> i64 {
    match n {
        NodeRef::Leaf(i) => link(true, i),
        NodeRef::Branch(i) => link(false, i),
    }
}

fn node_of(code: i64) -> Result<NodeRef, String> {
    unlink(code).map(|(leaf, i)| {
        if leaf {
            NodeRef::Leaf(i)
        } else {
            NodeRef::Branch(i)
        }
    })
}

/// [`ArfRegTree`]'s saved form.
#[derive(Serialize, Deserialize)]
struct RegTreeCols {
    root: i64,
    branches: BranchCols,
    leaves: RegLeafCols,
    target_weight: f64,
    rows_learned: u64,
}

/// [`ArfRegLeaf`]'s fields, a column each; `subspace` and `pending_radii`
/// end to end behind their lengths.
#[derive(Default, Serialize, Deserialize)]
struct RegLeafCols {
    stats: VarCols,
    stats_w2: Vec<f64>,
    last_split_attempt: Vec<f64>,
    depth: Vec<u16>,
    active: Vec<bool>,
    capped: Vec<bool>,
    subspace_len: Vec<u32>,
    subspace: Vec<u32>,
    obs: QoCols,
    linear: LinearCols,
    pending_radii_len: Vec<u32>,
    pending_radii: Vec<f64>,
    last_split_attempt_w2: Vec<f64>,
}

impl Serialize for ArfRegTree {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut branches = BranchCols::default();
        for b in &self.branches {
            branches.push(b.feature, b.threshold, link_of(b.left), link_of(b.right));
        }
        let mut l = RegLeafCols::default();
        let leaves = &self.leaves;
        flatten(
            leaves.iter().map(|x| x.subspace.as_slice()),
            &mut l.subspace_len,
            &mut l.subspace,
        );
        flatten(
            leaves.iter().map(|x| x.pending_radii.as_slice()),
            &mut l.pending_radii_len,
            &mut l.pending_radii,
        );
        for x in leaves {
            l.stats.push(&x.stats);
            l.stats_w2.push(x.stats_w2);
            l.last_split_attempt.push(x.last_split_attempt);
            l.depth.push(x.depth);
            l.active.push(x.active);
            l.capped.push(x.capped);
            l.obs.push(x.obs.as_deref());
            l.linear.push(x.linear.as_ref());
            l.last_split_attempt_w2.push(x.last_split_attempt_w2);
        }
        RegTreeCols {
            root: link_of(self.root),
            branches,
            leaves: l,
            target_weight: self.target_weight,
            rows_learned: self.rows_learned,
        }
        .serialize(s)
    }
}

impl TryFrom<RegTreeCols> for ArfRegTree {
    type Error = String;

    fn try_from(c: RegTreeCols) -> Result<Self, String> {
        let b = &c.branches;
        let branches = (0..b.len()?)
            .map(|i| {
                Ok(ArfRegBranch {
                    feature: b.feature[i],
                    threshold: b.threshold[i],
                    left: node_of(b.left[i])?,
                    right: node_of(b.right[i])?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let l = c.leaves;
        let n = l.stats.len("leaf statistics")?;
        if !all_of_len(
            n,
            &[
                l.stats_w2.len(),
                l.last_split_attempt.len(),
                l.depth.len(),
                l.active.len(),
                l.capped.len(),
                l.subspace_len.len(),
                l.obs.per.len(),
                l.linear.len(),
                l.pending_radii_len.len(),
                l.last_split_attempt_w2.len(),
            ],
        ) {
            return Err(
                "leaves: the columns differ in length. Load an undamaged copy of the file.".into(),
            );
        }
        let mut subspace = Lists::new(&l.subspace_len, &l.subspace, "leaf subspaces")?;
        let mut radii = Lists::new(&l.pending_radii_len, &l.pending_radii, "leaf radii")?;
        let mut obs = l.obs.read()?.into_iter();
        let mut linear = l.linear.read()?.into_iter();
        let leaves = (0..n)
            .map(|i| {
                Ok(ArfRegLeaf {
                    stats: l.stats.get(i),
                    stats_w2: l.stats_w2[i],
                    last_split_attempt: l.last_split_attempt[i],
                    depth: l.depth[i],
                    active: l.active[i],
                    capped: l.capped[i],
                    subspace: subspace.take(l.subspace_len[i])?.to_vec(),
                    obs: obs.next().flatten(),
                    linear: linear.next().flatten(),
                    pending_radii: radii.take(l.pending_radii_len[i])?.to_vec(),
                    last_split_attempt_w2: l.last_split_attempt_w2[i],
                    kish_guard: ObsKishGuard::default(),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self {
            root: node_of(c.root)?,
            branches,
            leaves,
            target_weight: c.target_weight,
            rows_learned: c.rows_learned,
        })
    }
}

impl ArfRegTree {
    fn new(cfg: &ArfRegressorCfg, stream: DrawStream, stream_id: u64, seq: &mut u64) -> Self {
        let subspace = draw_subspace(cfg, stream, stream_id, seq);
        let linear = cfg
            .leaf_prediction
            .uses_linear()
            .then(|| LeafLinear::new(cfg.n_features, &cfg.leaf_model));
        Self {
            root: NodeRef::Leaf(0),
            branches: Vec::new(),
            leaves: vec![ArfRegLeaf::new(
                0,
                TargetVar::default(),
                0.0,
                cfg.effective_max_depth(),
                subspace,
                linear,
                cfg.merit_preprune,
                Vec::new(),
            )],
            target_weight: 0.0,
            rows_learned: 0,
        }
    }

    #[inline]
    fn struct_bytes(&self, cfg: &ArfRegressorCfg) -> u64 {
        arf_reg_struct_bytes(
            cfg.n_features,
            cfg.subspace_len(),
            self.leaves.len(),
            self.branches.len(),
            cfg.leaf_prediction,
            &cfg.leaf_model,
        )
    }

    fn state_bytes(&self, cfg: &ArfRegressorCfg) -> u64 {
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

    fn reserved_bytes(&self, cfg: &ArfRegressorCfg) -> u64 {
        let obs_b = cfg.obs_reserve();
        let active = self.leaves.iter().filter(|l| l.active).count() as u64;
        self.struct_bytes(cfg)
            .saturating_add(active.saturating_mul(obs_b))
    }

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

    fn predict(&self, x: &[f64], cfg: &ArfRegressorCfg) -> Option<f64> {
        if self.target_weight <= 0.0 {
            return None;
        }
        self.leaves[self.leaf_of(x)].predict(x, cfg)
    }

    fn may_grow(&self, cfg: &ArfRegressorCfg, tree_cap: u64) -> bool {
        arf_reg_struct_bytes(
            cfg.n_features,
            cfg.subspace_len(),
            self.leaves.len() + 1,
            self.branches.len() + 1,
            cfg.leaf_prediction,
            &cfg.leaf_model,
        ) <= tree_cap
    }

    fn enforce_cap(&mut self, cfg: &ArfRegressorCfg, tree_cap: u64) {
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
    #[allow(clippy::too_many_arguments)]
    fn check_kish_split(
        &mut self,
        li: usize,
        parent: Option<usize>,
        went_right: bool,
        tree_cap: u64,
        cfg: &ArfRegressorCfg,
        stream: DrawStream,
        stream_id: u64,
        seq: &mut u64,
    ) {
        #[cfg(test)]
        EXACT_SCANS.with(|c| c.set(c.get() + 1));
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
            if !self.try_split(
                li, parent, went_right, tree_cap, cfg, stream, stream_id, seq,
            ) {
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

    #[allow(clippy::too_many_arguments)]
    fn try_split(
        &mut self,
        li: usize,
        parent: Option<usize>,
        went_right: bool,
        tree_cap: u64,
        cfg: &ArfRegressorCfg,
        stream: DrawStream,
        stream_id: u64,
        seq: &mut u64,
    ) -> bool {
        let pre = self.leaves[li].stats;
        if pre.n <= 0.0 {
            return false;
        }
        let adaptive = cfg.uses_adaptive_radius();
        if adaptive && let Some(obs) = self.leaves[li].obs.as_deref_mut() {
            let mut obs0_changed = false;
            for (si, ob) in obs.iter_mut().enumerate() {
                if ob.freeze_if_provisional(cfg.max_slots) && si == 0 {
                    obs0_changed = true;
                }
            }
            if obs0_changed {
                self.leaves[li].kish_guard.reset();
            }
        }
        let m = self.leaves[li].subspace.len();
        let mut sugg: Vec<(f64, RegSplitCand)> = Vec::with_capacity(m);
        let mut tried = 0usize;
        if let Some(obs) = self.leaves[li].obs.as_deref() {
            for (si, ob) in obs.iter().enumerate() {
                if adaptive && ob.is_provisional() {
                    continue;
                }
                if let Some(c) = ob.best_split(cfg.min_child_weight, cfg.merit_preprune) {
                    tried += ob.slots.len().saturating_sub(1);
                    sugg.push((
                        c.merit,
                        RegSplitCand {
                            feature: self.leaves[li].subspace[si] as usize,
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
        if !(chosen && differs) || !self.may_grow(cfg, tree_cap) {
            return false;
        }
        let best = sugg.pop().expect("non-empty scored candidates").1;
        let next_depth = self.leaves[li].depth.saturating_add(1);
        let max_d = cfg.effective_max_depth();
        let (lin_l, lin_r) = match &self.leaves[li].linear {
            Some(lm) => {
                let child = lm.inherit();
                (Some(child.clone()), Some(child))
            }
            None => (None, None),
        };
        let sub_l = draw_subspace(cfg, stream, stream_id, seq);
        let sub_r = draw_subspace(cfg, stream, stream_id, seq);
        let (left_radii, right_radii) = if adaptive
            && (next_depth as usize) < max_d
            && let Some(obs) = self.leaves[li].obs.as_deref()
        {
            let parent_sub = &self.leaves[li].subspace;
            let map_child = |child_sub: &[u32], is_left: bool| -> Vec<f64> {
                let mut out = vec![0.0; child_sub.len()];
                let mut any = false;
                for (ci, &f_u32) in child_sub.iter().enumerate() {
                    if let Ok(psi) = parent_sub.binary_search(&f_u32) {
                        let r = if f_u32 as usize == best.feature {
                            let (rl, rr) =
                                obs[psi].child_radii_split(best.split_pos, cfg.max_slots);
                            if is_left { rl } else { rr }
                        } else {
                            obs[psi].child_radius(cfg.max_slots)
                        };
                        out[ci] = r;
                        any |= r > 0.0;
                    }
                }
                if any { out } else { Vec::new() }
            };
            (map_child(&sub_l, true), map_child(&sub_r, false))
        } else {
            (Vec::new(), Vec::new())
        };
        let new_l = ArfRegLeaf::new(
            next_depth,
            best.left,
            best.left_w2,
            max_d,
            sub_l,
            lin_l,
            cfg.merit_preprune,
            left_radii,
        );
        let new_r = ArfRegLeaf::new(
            next_depth,
            best.right,
            best.right_w2,
            max_d,
            sub_r,
            lin_r,
            cfg.merit_preprune,
            right_radii,
        );
        let right_idx = self.leaves.len();
        self.leaves[li] = new_l;
        self.leaves.push(new_r);
        let bid = self.branches.len() as u32;
        self.branches.push(ArfRegBranch {
            feature: best.feature as u32,
            threshold: best.threshold,
            left: NodeRef::Leaf(li as u32),
            right: NodeRef::Leaf(right_idx as u32),
        });
        match parent {
            None => self.root = NodeRef::Branch(bid),
            Some(pi) if went_right => self.branches[pi].right = NodeRef::Branch(bid),
            Some(pi) => self.branches[pi].left = NodeRef::Branch(bid),
        }
        self.enforce_cap(cfg, tree_cap);
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn learn(
        &mut self,
        x: &[f64],
        y: f64,
        w_eff: f64,
        w2_eff: f64,
        tree_cap: u64,
        cfg: &ArfRegressorCfg,
        stream: DrawStream,
        stream_id: u64,
        seq: &mut u64,
    ) {
        self.target_weight += w_eff;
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
        let mut node = self.root;
        let mut parent: Option<usize> = None;
        let mut went_right = false;
        while let NodeRef::Branch(bi) = node {
            let b = self.branches[bi as usize];
            parent = Some(bi as usize);
            if x[b.feature as usize] <= b.threshold {
                node = b.left;
                went_right = false;
            } else {
                node = b.right;
                went_right = true;
            }
        }
        let li = match node {
            NodeRef::Leaf(i) => i as usize,
            NodeRef::Branch(_) => unreachable!(),
        };
        let max_d = cfg.effective_max_depth();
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
        let leaf = &mut self.leaves[li];
        leaf.stats.update(y, w_eff);
        let nw2 = leaf.stats_w2 + w2_eff;
        leaf.stats_w2 = if nw2.is_finite() { nw2 } else { f64::MAX };
        if !leaf.active {
            return;
        }
        if (leaf.depth as usize) >= max_d {
            leaf.active = false;
            leaf.obs = None;
            leaf.pending_radii.clear();
            leaf.kish_guard.reset();
            return;
        }
        let m = leaf.subspace.len();
        let adaptive = cfg.uses_adaptive_radius();
        let obs = leaf.obs.get_or_insert_with(|| {
            if adaptive {
                let pending = std::mem::take(&mut leaf.pending_radii);
                if pending.len() == m {
                    pending
                        .into_iter()
                        .map(QoObserver::new_adaptive_seeded)
                        .collect()
                } else {
                    vec![QoObserver::new_adaptive_provisional(); m]
                }
            } else {
                vec![QoObserver::default(); m]
            }
        });
        if let Some(radius) = cfg.radius {
            for (si, &f_u32) in leaf.subspace.iter().enumerate() {
                obs[si].update_w2(x[f_u32 as usize], y, w_eff, w2_eff, radius, cfg.max_slots);
            }
        } else {
            let mut obs0_changed = false;
            for (si, &f_u32) in leaf.subspace.iter().enumerate() {
                if obs[si].update_adaptive(x[f_u32 as usize], y, w_eff, w2_eff, cfg.max_slots)
                    && si == 0
                {
                    obs0_changed = true;
                }
            }
            if obs0_changed {
                leaf.kish_guard.reset();
            }
        }
        if cfg.merit_preprune {
            if !leaf.kish_guard.consume_safe(w_eff, w2_eff) {
                self.check_kish_split(
                    li, parent, went_right, tree_cap, cfg, stream, stream_id, seq,
                );
            }
        } else if (leaf.stats.n - leaf.last_split_attempt) >= cfg.grace_period
            && !self.try_split(
                li, parent, went_right, tree_cap, cfg, stream, stream_id, seq,
            )
        {
            self.leaves[li].last_split_attempt = self.leaves[li].stats.n;
        }
    }

    fn has_shape(&self, cfg: &ArfRegressorCfg) -> bool {
        if !(self.target_weight.is_finite() && self.target_weight >= 0.0) {
            return false;
        }
        let n_leaves = self.leaves.len();
        let n_branches = self.branches.len();
        if n_leaves == 0 || n_branches + 1 != n_leaves {
            return false;
        }
        let k = cfg.n_features;
        let m = cfg.subspace_len();
        let max_d = cfg.effective_max_depth();
        let want_lin = cfg.leaf_prediction.uses_linear();
        let mut seen_branch = vec![false; n_branches];
        let mut seen_leaf = vec![false; n_leaves];
        let mut stack: Vec<(NodeRef, usize)> = Vec::with_capacity(n_leaves);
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
                    let b = self.branches[i];
                    if (b.feature as usize) >= k || !b.threshold.is_finite() {
                        return false;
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
                || lf.subspace.len() != m
            {
                return false;
            }
            for w in lf.subspace.windows(2) {
                if w[0] >= w[1] {
                    return false;
                }
            }
            if lf.subspace.last().is_some_and(|&f| (f as usize) >= k) {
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
                && (lf.pending_radii.len() != m
                    || !lf.pending_radii.iter().all(|r| r.is_finite() && *r >= 0.0))
            {
                return false;
            }
            if let Some(obs) = &lf.obs
                && (obs.len() != m || !obs.iter().all(|o| o.is_valid_mode(cfg.max_slots, adaptive)))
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
        true
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct ArfRegMember {
    tree: ArfRegTree,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    background: Option<ArfRegTree>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    warning_detector: Option<Adwin>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    drift_detector: Option<Adwin>,
    sq_err_sum: f64,
    total_weight: f64,
    n_warnings: u64,
    n_drifts: u64,
    subspace_seq: u64,
}

impl ArfRegMember {
    fn new(cfg: &ArfRegressorCfg, stream: DrawStream, stream_id: u64) -> Self {
        let mut seq = 0u64;
        let tree = ArfRegTree::new(cfg, stream, stream_id, &mut seq);
        let warning_detector = cfg
            .warning_delta
            .map(|d| Adwin::new(arf_adwin_cfg(d, cfg.adwin_max_width, AdwinRange::Window)));
        let drift_detector = cfg
            .adwin_delta
            .map(|d| Adwin::new(arf_adwin_cfg(d, cfg.adwin_max_width, AdwinRange::Window)));
        Self {
            tree,
            background: None,
            warning_detector,
            drift_detector,
            sq_err_sum: 0.0,
            total_weight: 0.0,
            n_warnings: 0,
            n_drifts: 0,
            subspace_seq: seq,
        }
    }

    #[inline]
    fn mse(&self) -> f64 {
        if self.total_weight > 0.0 {
            let v = self.sq_err_sum / self.total_weight;
            if v.is_finite() && v >= 0.0 {
                v
            } else {
                f64::MAX
            }
        } else {
            0.0
        }
    }

    /// The bytes of `member_budget` the main tree and a background tree beside
    /// it may take: half each where the main tree's structure fits in its
    /// half and the other holds a smallest tree; otherwise the main tree
    /// keeps its structure and the background tree has the rest, a smallest
    /// tree's at least. Read when the background tree is made and on every
    /// row after, so neither wakes a leaf the other's bytes have no room for.
    #[inline]
    fn caps_beside(&self, cfg: &ArfRegressorCfg, member_budget: u64) -> (u64, u64) {
        let min_bg = cfg.min_tree_bytes();
        let active_struct = self.tree.struct_bytes(cfg);
        let half = member_budget / 2;
        let bg_cap = if active_struct <= member_budget - half && half >= min_bg {
            half
        } else {
            member_budget
                .saturating_sub(active_struct)
                .max(min_bg)
                .min(member_budget)
        };
        (member_budget - bg_cap, bg_cap)
    }

    /// Compute `(active_cap, bg_cap)` whose sum never exceeds `member_budget`,
    /// keeping `tree.struct_bytes()` accommodated when a background tree is alive.
    #[inline]
    fn split_caps(&self, cfg: &ArfRegressorCfg, member_budget: u64) -> (u64, u64) {
        if self.background.is_none() {
            return (member_budget, 0);
        }
        self.caps_beside(cfg, member_budget)
    }

    fn enforce_budget(&mut self, cfg: &ArfRegressorCfg, member_budget: u64) {
        if self.background.is_some() {
            let active_struct = self.tree.struct_bytes(cfg);
            let bg_struct = self
                .background
                .as_ref()
                .map_or(0, |bg| bg.struct_bytes(cfg));
            if active_struct.saturating_add(bg_struct) > member_budget {
                self.background = None;
            }
        }
        let (active_cap, bg_cap) = self.split_caps(cfg, member_budget);
        self.tree.enforce_cap(cfg, active_cap);
        if let Some(bg) = &mut self.background {
            bg.enforce_cap(cfg, bg_cap);
        }
    }

    fn try_spawn_background(
        &mut self,
        cfg: &ArfRegressorCfg,
        member_budget: u64,
        stream: DrawStream,
        stream_id: u64,
    ) {
        let min_bg = cfg.min_tree_bytes();
        let active_struct = self.tree.struct_bytes(cfg);
        if active_struct.saturating_add(min_bg) > member_budget {
            return;
        }
        let (active_cap, _) = self.caps_beside(cfg, member_budget);
        self.tree.enforce_cap(cfg, active_cap);
        self.background = Some(ArfRegTree::new(
            cfg,
            stream,
            stream_id,
            &mut self.subspace_seq,
        ));
    }

    fn promote_or_reset(
        &mut self,
        cfg: &ArfRegressorCfg,
        member_budget: u64,
        stream: DrawStream,
        stream_id: u64,
    ) {
        self.tree = match self.background.take() {
            Some(bg) => bg,
            None => ArfRegTree::new(cfg, stream, stream_id, &mut self.subspace_seq),
        };
        self.tree.enforce_cap(cfg, member_budget);
        if let Some(wd) = &mut self.warning_detector {
            wd.reset();
        }
        if let Some(dd) = &mut self.drift_detector {
            dd.reset();
        }
        self.sq_err_sum = 0.0;
        self.total_weight = 0.0;
    }

    fn state_bytes(&self, cfg: &ArfRegressorCfg) -> u64 {
        let bg_b = self.background.as_ref().map_or(0, |bg| bg.state_bytes(cfg));
        self.tree.state_bytes(cfg).saturating_add(bg_b)
    }

    fn reserved_bytes(&self, cfg: &ArfRegressorCfg) -> u64 {
        let bg_b = self
            .background
            .as_ref()
            .map_or(0, |bg| bg.reserved_bytes(cfg));
        self.tree.reserved_bytes(cfg).saturating_add(bg_b)
    }

    fn sound(&self, cfg: &ArfRegressorCfg) -> bool {
        if !(self.sq_err_sum.is_finite()
            && self.sq_err_sum >= 0.0
            && self.total_weight.is_finite()
            && self.total_weight >= 0.0)
        {
            return false;
        }
        if self.warning_detector.is_some() != cfg.warning_delta.is_some()
            || self.drift_detector.is_some() != cfg.adwin_delta.is_some()
        {
            return false;
        }
        if let (Some(wd), Some(d)) = (&self.warning_detector, cfg.warning_delta)
            && !(wd.sound() && wd.fits(&arf_adwin_cfg(d, cfg.adwin_max_width, AdwinRange::Window)))
        {
            return false;
        }
        if let (Some(dd), Some(d)) = (&self.drift_detector, cfg.adwin_delta)
            && !(dd.sound() && dd.fits(&arf_adwin_cfg(d, cfg.adwin_max_width, AdwinRange::Window)))
        {
            return false;
        }
        if !self.tree.has_shape(cfg) {
            return false;
        }
        if let Some(bg) = &self.background
            && !bg.has_shape(cfg)
        {
            return false;
        }
        true
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct ArfRegTarget {
    members: Vec<ArfRegMember>,
    target_weight: f64,
    rows_learned: u64,
}

impl ArfRegTarget {
    fn new(cfg: &ArfRegressorCfg, stream: DrawStream, target_idx: usize) -> Self {
        let base = (target_idx as u64).saturating_mul(cfg.n_models as u64);
        let members = (0..cfg.n_models)
            .map(|mi| ArfRegMember::new(cfg, stream, base.saturating_add(mi as u64)))
            .collect();
        Self {
            members,
            target_weight: 0.0,
            rows_learned: 0,
        }
    }

    fn predict_and_collect(
        &self,
        x: &[f64],
        cfg: &ArfRegressorCfg,
        mut member_preds: Option<&mut Vec<Option<f64>>>,
    ) -> f64 {
        if let Some(mp) = member_preds.as_deref_mut() {
            mp.clear();
            mp.resize(self.members.len(), None);
        }
        let mut ready: Vec<(f64, f64)> = Vec::with_capacity(self.members.len());
        for (mi, member) in self.members.iter().enumerate() {
            let p = member.tree.predict(x, cfg).filter(|v| v.is_finite());
            if let Some(mp) = member_preds.as_deref_mut() {
                mp[mi] = p;
            }
            if let Some(val) = p {
                ready.push((val, member.mse()));
            }
        }
        if self.target_weight < cfg.min_weight || self.target_weight <= 0.0 || ready.is_empty() {
            return f64::NAN;
        }
        aggregate_predictions(&ready, cfg.aggregation, cfg.weighted_vote)
    }

    fn sound(&self, cfg: &ArfRegressorCfg) -> bool {
        if !(self.target_weight.is_finite() && self.target_weight >= 0.0) {
            return false;
        }
        if self.members.len() != cfg.n_models {
            return false;
        }
        self.members.iter().all(|m| m.sound(cfg))
    }
}

/// Adaptive Random Forest online regressor (Gomes et al. 2018).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArfRegressor {
    cfg: ArfRegressorCfg,
    w_sum: f64,
    targets: Vec<ArfRegTarget>,
}

impl ArfRegressor {
    pub fn new(cfg: ArfRegressorCfg) -> Result<Self, String> {
        cfg.validate()?;
        let stream = cfg.draw_stream();
        let targets = (0..cfg.n_targets)
            .map(|ti| ArfRegTarget::new(&cfg, stream, ti))
            .collect();
        Ok(Self {
            cfg,
            w_sum: 0.0,
            targets,
        })
    }

    pub fn cfg(&self) -> &ArfRegressorCfg {
        &self.cfg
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
    pub fn n_models(&self) -> usize {
        self.cfg.n_models
    }

    #[inline]
    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    pub fn target_weight(&self, target: usize) -> f64 {
        self.targets[target].target_weight
    }

    pub fn n_warnings_detected(&self) -> u64 {
        self.targets
            .iter()
            .flat_map(|t| t.members.iter())
            .map(|m| m.n_warnings)
            .sum()
    }

    /// `emit_n_replaced`'s extra: each target's trees replaced on a drift before the row, from the
    /// state as the row finds it (pre-target).
    fn counts_extra(&self) -> Option<Extra> {
        self.cfg.emit_n_replaced.then(|| Extra::Counts {
            counts: self
                .targets
                .iter()
                .map(|t| t.members.iter().map(|m| m.n_drifts).sum::<u64>() as f64)
                .collect(),
        })
    }

    pub fn n_drifts_detected(&self) -> u64 {
        self.targets
            .iter()
            .flat_map(|t| t.members.iter())
            .map(|m| m.n_drifts)
            .sum()
    }

    pub fn n_warnings_for(&self, target: usize, member: usize) -> Option<u64> {
        self.targets
            .get(target)
            .and_then(|t| t.members.get(member))
            .map(|m| m.n_warnings)
    }

    pub fn n_drifts_for(&self, target: usize, member: usize) -> Option<u64> {
        self.targets
            .get(target)
            .and_then(|t| t.members.get(member))
            .map(|m| m.n_drifts)
    }

    pub fn n_background_trees(&self) -> usize {
        self.targets
            .iter()
            .flat_map(|t| t.members.iter())
            .filter(|m| m.background.is_some())
            .count()
    }

    pub fn total_leaves(&self) -> usize {
        self.targets
            .iter()
            .flat_map(|t| t.members.iter())
            .map(|m| m.tree.leaves.len())
            .sum()
    }

    pub fn total_branches(&self) -> usize {
        self.targets
            .iter()
            .flat_map(|t| t.members.iter())
            .map(|m| m.tree.branches.len())
            .sum()
    }

    pub fn state_bytes(&self) -> u64 {
        let trees: u64 = self
            .targets
            .iter()
            .flat_map(|t| t.members.iter())
            .fold(0u64, |acc, m| acc.saturating_add(m.state_bytes(&self.cfg)));
        self.cfg.fixed_overhead_bytes().saturating_add(trees)
    }

    pub fn reserved_bytes(&self) -> u64 {
        let trees: u64 = self
            .targets
            .iter()
            .flat_map(|t| t.members.iter())
            .fold(0u64, |acc, m| {
                acc.saturating_add(m.reserved_bytes(&self.cfg))
            });
        self.cfg.fixed_overhead_bytes().saturating_add(trees)
    }

    /// Set the per-group packed state cap, giving up what the state can
    /// (observers, splitters, rules, subtrees) to hold it.
    ///
    /// # Errors
    ///
    /// A cap below what the state's structure needs ([`Self::min_cap_now`]):
    /// the state and its cap are left as they were.
    pub fn try_set_state_cap(&mut self, cap: Option<u64>) -> Result<(), String> {
        // The cap the state was grown under holds it as it stands: a load
        // under the same cap gives back the state it read, byte for byte.
        // The cap pass would rank the leaves again and could wake a capped
        // one the run left asleep.
        if cap == self.cfg.max_state_bytes && self.sound() {
            return Ok(());
        }
        let mut next = self.clone();
        if next.apply_state_cap(cap).is_ok() && next.sound() {
            *self = next;
            Ok(())
        } else {
            Err(crate::cap_shrink::cap_refusal(
                "arf_regressor",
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
        let budget = self.cfg.per_member_budget();
        for target in &mut self.targets {
            for member in &mut target.members {
                member.enforce_budget(&self.cfg, budget);
            }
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
        if self.targets.len() != self.cfg.n_targets {
            return false;
        }
        if !self.targets.iter().all(|t| t.sound(&self.cfg)) {
            return false;
        }
        self.reserved_bytes() <= self.cfg.cap()
    }

    /// Validate configuration and structural soundness of a deserialized state.
    pub fn validate_restored(self) -> Result<Self, StateError> {
        crate::model::check_cfg("arf_regressor", self.cfg.validate())?;
        if !self.sound() {
            return Err(crate::model::damaged(
                "arf_regressor",
                "its forest state has the wrong shape",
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
        out.pred.reserve(self.targets.len());
        for t in &self.targets {
            out.pred.push(t.predict_and_collect(x, &self.cfg, None));
        }
        out.withhold_nan(if self.w_sum > 0.0 {
            Reason::NotIdentified
        } else {
            Reason::WarmRows
        });
        out.share_weights();
    }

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
        out.n_eff = self.w_sum;
        out.extra = self.counts_extra();
        out.withheld = Reason::None;
        self.target_n_eff_into(&mut out.target_n_eff);
        out.pred.clear();
        out.pred.reserve(self.targets.len());

        let mut all_member_preds: Vec<Vec<Option<f64>>> = Vec::with_capacity(self.targets.len());
        for t in &self.targets {
            let mut mp = Vec::with_capacity(self.cfg.n_models);
            let p = t.predict_and_collect(x, &self.cfg, Some(&mut mp));
            out.pred.push(p);
            all_member_preds.push(mp);
        }
        out.withhold_nan(if self.w_sum > 0.0 {
            Reason::NotIdentified
        } else {
            Reason::WarmRows
        });
        out.share_weights();

        if weight < f64::MIN_POSITIVE {
            return;
        }
        self.w_sum += weight;
        let stream = self.cfg.draw_stream();
        let member_budget = self.cfg.per_member_budget();

        for (ti, (target, member_preds)) in self
            .targets
            .iter_mut()
            .zip(all_member_preds.iter())
            .enumerate()
        {
            let Some(yv) = y[ti] else {
                continue;
            };
            if !usable(yv) {
                continue;
            }
            target.target_weight += weight;
            let row_n = target.rows_learned;
            target.rows_learned += 1;
            let base = (ti as u64).saturating_mul(self.cfg.n_models as u64);

            for (mi, member) in target.members.iter_mut().enumerate() {
                let stream_id = base.saturating_add(mi as u64);
                if let Some(y_hat) = member_preds[mi] {
                    let abs_err = (yv - y_hat).abs();
                    if abs_err.is_finite() {
                        let sq = abs_err * abs_err;
                        let inc = weight * sq;
                        member.total_weight += weight;
                        member.sq_err_sum = if inc.is_finite() {
                            (member.sq_err_sum + inc).min(f64::MAX)
                        } else {
                            f64::MAX
                        };
                        let warned = member
                            .warning_detector
                            .as_mut()
                            .is_some_and(|wd| crate::arf::error_rose(wd, abs_err));
                        if warned {
                            member.n_warnings += 1;
                            member.try_spawn_background(
                                &self.cfg,
                                member_budget,
                                stream,
                                stream_id,
                            );
                        }
                        let drifted = member
                            .drift_detector
                            .as_mut()
                            .is_some_and(|dd| crate::arf::error_rose(dd, abs_err));
                        if drifted {
                            member.n_drifts += 1;
                            member.promote_or_reset(&self.cfg, member_budget, stream, stream_id);
                        }
                    }
                }

                let k_draw = stream
                    .reader(LANE_ARF_POISSON, row_n, stream_id << 32)
                    .next_poisson(self.cfg.lambda_value);
                if k_draw == 0 {
                    continue;
                }
                let raw_w = (k_draw as f64) * weight;
                if !(raw_w.is_finite() && raw_w > 0.0) {
                    continue;
                }
                // Ensemble resampling `k_draw` is a frequency, row weight `weight`
                // is an importance (`repeated_weights`: `(k * w, k * w^2)`).
                let (w_eff, w2_eff) = repeated_weights(weight, k_draw);
                let (active_cap, bg_cap) = member.split_caps(&self.cfg, member_budget);
                member.tree.learn(
                    x,
                    yv,
                    w_eff,
                    w2_eff,
                    active_cap,
                    &self.cfg,
                    stream,
                    stream_id,
                    &mut member.subspace_seq,
                );
                if let Some(bg) = &mut member.background {
                    bg.learn(
                        x,
                        yv,
                        w_eff,
                        w2_eff,
                        bg_cap,
                        &self.cfg,
                        stream,
                        stream_id,
                        &mut member.subspace_seq,
                    );
                }
            }
        }
    }
}

impl OnlineModel for ArfRegressor {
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
        out.extend(self.targets.iter().map(|t| t.target_weight));
        true
    }

    /// The run's cap: each tree gives up what it can (observers, then live
    /// alternates) to fit under a smaller one ([`ArfRegressor::try_set_state_cap`]).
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
        State::new(ModelState::ArfRegressor(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::ArfRegressor(m) => (**m).clone().validate_restored(),
            other => Err(StateError::WrongModel {
                expected: "arf_regressor",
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

fn draw_subspace(
    cfg: &ArfRegressorCfg,
    stream: DrawStream,
    stream_id: u64,
    seq: &mut u64,
) -> Vec<u32> {
    let k = cfg.n_features;
    let m = cfg.subspace_len();
    let n = *seq;
    *seq = seq.saturating_add(1);
    if m >= k {
        return (0..k as u32).collect();
    }
    let mut reader = stream.reader(LANE_ARF_SUBSPACE, n, stream_id << 32);
    reader.sample_without_replacement(k, m)
}

/// Aggregate ready `(prediction, mse)` pairs by median or mean, optionally
/// weighting by inverse error (`sum_e - e_i`, normalized to sum to 1).
fn aggregate_predictions(
    ready: &[(f64, f64)],
    aggregation: ArfAggregation,
    weighted_vote: bool,
) -> f64 {
    let n = ready.len();
    debug_assert!(n > 0);
    if n == 1 {
        return ready[0].0;
    }

    // Build normalized weights summing to 1 when weighted_vote is active and
    // member errors distinguish trees; otherwise uniform 1/n weights.
    let weights: Option<Vec<f64>> = if weighted_vote {
        let sum_e: f64 = ready.iter().map(|&(_, e)| e).sum();
        if sum_e > 0.0 && sum_e.is_finite() {
            let raw: Vec<f64> = ready.iter().map(|&(_, e)| (sum_e - e).max(0.0)).collect();
            let sum_w: f64 = raw.iter().sum();
            if sum_w > 0.0 && sum_w.is_finite() {
                Some(raw.into_iter().map(|w| w / sum_w).collect())
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    match aggregation {
        ArfAggregation::Mean => match weights {
            Some(ws) => ready
                .iter()
                .zip(&ws)
                .map(|(&(p, _), &w)| p * w)
                .sum::<f64>(),
            None => ready.iter().map(|&(p, _)| p).sum::<f64>() / (n as f64),
        },
        ArfAggregation::Median => match weights {
            Some(ws) => {
                let mut pairs: Vec<(f64, f64)> =
                    ready.iter().zip(&ws).map(|(&(p, _), &w)| (p, w)).collect();
                pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
                let mut cum = 0.0;
                for (i, &(p, w)) in pairs.iter().enumerate() {
                    cum += w;
                    if cum > 0.5 {
                        return p;
                    }
                    if cum == 0.5 && i + 1 < pairs.len() {
                        return 0.5 * (p + pairs[i + 1].0);
                    }
                }
                pairs[pairs.len() - 1].0
            }
            None => {
                let mut vals: Vec<f64> = ready.iter().map(|&(p, _)| p).collect();
                vals.sort_by(f64::total_cmp);
                let mid = n / 2;
                if n.is_multiple_of(2) {
                    0.5 * (vals[mid - 1] + vals[mid])
                } else {
                    vals[mid]
                }
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::leaf_linear::LeafLinearKind;
    use crate::model::INPUT_BOUND;

    #[test]
    fn weighted_mean_on_constant_target_returns_exact_constant() {
        // Guards against the double-division bug where normalizing weights to
        // sum to 1 and then averaging by n_models divides constant predictions
        // by n_models.
        let cfg = ArfRegressorCfg {
            n_features: 2,
            n_targets: 1,
            n_models: 5,
            aggregation: ArfAggregation::Mean,
            weighted_vote: true,
            leaf_prediction: RegLeafPrediction::Mean,
            seed: 13,
            ..Default::default()
        };
        let mut m = ArfRegressor::new(cfg).unwrap();
        for i in 0..80 {
            let x = [i as f64 * 0.1, -(i as f64) * 0.05];
            // Small perturbation on first two rows so member MSEs are strictly positive.
            let y = if i < 2 { 10.0 + (i as f64) * 0.1 } else { 10.0 };
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        let p = m.predict(&[1.0, -0.5], 1.0).pred[0];
        assert!(
            (p - 10.0).abs() < 0.05,
            "weighted mean on constant y=10 gave {p}, expected ~10.0"
        );
    }

    #[test]
    fn predict_matches_step_and_zero_weight_is_bit_identical() {
        let cfg = ArfRegressorCfg {
            n_features: 4,
            n_targets: 2,
            n_models: 4,
            grace_period: 25.0,
            leaf_prediction: RegLeafPrediction::Adaptive,
            leaf_model: LeafLinearCfg {
                kind: LeafLinearKind::Ridge,
                ..Default::default()
            },
            seed: 42,
            ..Default::default()
        };
        let mut a = ArfRegressor::new(cfg.clone()).unwrap();
        let mut b = ArfRegressor::new(cfg).unwrap();
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_u = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for i in 0..250 {
            let x = [
                next_u() * 4.0 - 2.0,
                next_u() * 4.0 - 2.0,
                next_u() * 4.0 - 2.0,
                next_u() * 4.0 - 2.0,
            ];
            let y0 = if x[0] > 0.0 { 2.0 * x[1] + 1.0 } else { -x[1] };
            let y1 = 0.5 * x[2] - 1.5 * x[3];
            let ys = [Some(y0), if i % 5 == 0 { None } else { Some(y1) }];

            let pred_a = a.predict(&x, 1.0);
            let step_a = a.step(&x, &ys, 1.0, 1.0);
            assert_eq!(pred_a.n_eff.to_bits(), step_a.n_eff.to_bits());
            for (p, q) in pred_a.pred.iter().zip(&step_a.pred) {
                assert_eq!(p.to_bits(), q.to_bits(), "row {i}: predict != step");
            }
            if i % 4 == 0 {
                let z = b.step(&x, &ys, 1.0, 0.0);
                assert_eq!(z.n_eff.to_bits(), pred_a.n_eff.to_bits());
            }
            let step_b = b.step(&x, &ys, 1.0, 1.0);
            for (p, q) in step_a.pred.iter().zip(&step_b.pred) {
                assert_eq!(p.to_bits(), q.to_bits(), "row {i}: zero-weight drift");
            }
            assert!(a.state_bytes() <= a.reserved_bytes());
            assert!(a.reserved_bytes() <= a.cfg().cap());
        }
        assert_eq!(a, b);
    }

    #[test]
    fn roundtrip_scale_invariance_and_tight_cap() {
        let mut cfg = ArfRegressorCfg {
            n_features: 4,
            n_targets: 1,
            n_models: 4,
            grace_period: 20.0,
            leaf_prediction: RegLeafPrediction::Mean,
            seed: 5,
            ..Default::default()
        };
        let cap = cfg.min_state_bytes() + 8192;
        cfg.max_state_bytes = Some(cap);
        let mut m1 = ArfRegressor::new(cfg.clone()).unwrap();
        let mut m2 = ArfRegressor::new(cfg).unwrap();
        let scale = 1024.0; // exact power of two for bit-exact Window ADWIN scale invariance
        let mut s = 0x1357_9bdf_2468_ace0u64;
        let mut next_u = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for i in 0..1000 {
            let x = [
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
            ];
            let base_y = if i < 500 {
                if x[0] > 0.0 { 2.0 } else { -2.0 }
            } else if x[0] > 0.0 {
                -4.0
            } else {
                4.0
            };
            m1.step(&x, &[Some(base_y)], 1.0, 1.0);
            m2.step(&x, &[Some(base_y * scale)], 1.0, 1.0);
            assert!(m1.state_bytes() <= m1.reserved_bytes());
            assert!(m1.reserved_bytes() <= cap);
        }
        assert!(
            m1.n_drifts_detected() > 0,
            "expected drift after regime flip"
        );
        assert_eq!(
            m1.n_drifts_detected(),
            m2.n_drifts_detected(),
            "Window ADWIN drift detection must be scale-invariant at power-of-two scale"
        );

        let bytes = rmp_serde::to_vec_named(&m1).unwrap();
        let mut restored = rmp_serde::from_slice::<ArfRegressor>(&bytes)
            .unwrap()
            .validate_restored()
            .unwrap();
        assert_eq!(m1, restored);
        assert!(restored.sound());
        let before = restored.clone();
        let bad_row = restored.step(&[INPUT_BOUND * 2.0, 0.0, 0.0, 0.0], &[Some(1.0)], 1.0, 1.0);
        assert!(bad_row.pred[0].is_nan());
        assert_eq!(restored, before);
    }

    /// A restored detector is held to the config's settings, not only to
    /// its own: one whose `max_width` is past the config's holds more than
    /// the byte count reserves for it, and one with another `delta` or range
    /// flags at another rate. Each is sound on its own, so a load took it.
    #[test]
    fn a_restored_detector_with_other_settings_is_refused() {
        let cfg = ArfRegressorCfg {
            n_features: 2,
            n_models: 3,
            grace_period: 50.0,
            ..Default::default()
        };
        let mut m = ArfRegressor::new(cfg.clone()).unwrap();
        let mut s = 0x0dd5_eed5_u64;
        let mut next_u = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for _ in 0..400 {
            let x = [next_u() * 2.0 - 1.0, next_u() * 2.0 - 1.0];
            let y = if x[0] > 0.0 { 1.0 } else { -1.0 } + 0.2 * (next_u() - 0.5);
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        let (dd, wd, w) = (
            cfg.adwin_delta.unwrap(),
            cfg.warning_delta.unwrap(),
            cfg.adwin_max_width,
        );
        for (what, other) in [
            ("max_width", arf_adwin_cfg(dd, 2 * w, AdwinRange::Window)),
            ("delta", arf_adwin_cfg(wd, w, AdwinRange::Window)),
            ("range", arf_adwin_cfg(dd, w, AdwinRange::Fixed(1.0))),
        ] {
            let mut bad = m.clone();
            bad.targets[0].members[0].drift_detector = Some(Adwin::new(other));
            let bytes = rmp_serde::to_vec_named(&bad).unwrap();
            let back = rmp_serde::from_slice::<ArfRegressor>(&bytes).unwrap();
            assert!(
                back.validate_restored().is_err(),
                "{what}: a detector of other settings loaded"
            );
        }
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let back = rmp_serde::from_slice::<ArfRegressor>(&bytes).unwrap();
        assert_eq!(back.validate_restored().unwrap(), m);
    }
}

#[cfg(test)]
#[path = "regressor/mutant_tests.rs"]
mod mutant_tests;

#[cfg(test)]
mod split_tests;
