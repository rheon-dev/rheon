//! `AmfRegressor`: Aggregated Mondrian Forest online regressor (Mourtada,
//! Gaïffas and Scornet 2021) supporting multi-target streaming regression with
//! exact Context Tree Weighting (CTW) aggregation over all tree prunings,
//! squared-loss exponential weights, deterministic Philox cut draws
//! (`LANE_AMF_CUT`), and a closed-form node cap derived from `max_state_bytes`.
//!
//! Each target maintains an independent forest of `n_estimators` Mondrian trees
//! sharing the per-group byte cap equally, so missing targets on individual
//! rows leave unaffected target forests and their bounding boxes untouched.
//!
//! **The step's units.** Each node's log-weight falls by `step * w * loss` per
//! row, and the squared loss `0.5 (mean - y)^2` is in the target's units
//! squared. So a fixed `step` weighs the same evidence differently at every
//! target scale: with river's `step = 1.0` on a smooth target of sd 0.33 the
//! aggregated forest's error is 2.7 times the unaggregated one's; at y x 10
//! the two tie, and at y x 0.1 it is 5 times. By default
//! ([`AmfStepScale::Residual`]) the loss is divided by the forest's own
//! out-of-sample mean squared error over the rows before this one,
//! `sigma^2 = sum w (y - pred)^2 / sum w`: the exponential weights are then a
//! Gaussian likelihood's, `exp(-step * (mean - y)^2 / (2 sigma^2))`, with the
//! noise variance the forest measures, so the weights are free of the
//! target's units (rescaling `y` rescales every prediction, shifting it
//! shifts them) and move further on a target the forest predicts well.
//! [`AmfStepScale::Target`] divides by the target's own weighted variance
//! instead, and at a unit-variance target is river's; [`AmfStepScale::Absolute`]
//! is river's form. The paper's safe rate `1 / (8 B^2)` for `|y| <= B`
//! carries the target's scale the same way. On a grid of three signals, five
//! noise levels at two caps and two lengths (60 cells), `Residual` had the
//! lower error than `Target` in 47, up to 23% lower and at most 3.2% higher;
//! its worst cell was 1.07 times the best step's error in that cell, against
//! 1.35 times for `Target`. `step = 1.0` was kept after the same grid: a larger
//! `step` cuts the error on a target without noise and multiplies it where
//! the noise is as large as the signal.
//!
//! **Portability and contracts.** All transcendentals in CTW log-weight updates
//! and Philox exponential draws call pure-Rust `libm` (inside `amf` and
//! `philox`), so splits, weights, predictions, and saved states are
//! bit-identical across macOS, Linux, and Windows. A zero-weight row predicts
//! out-of-sample and leaves every tree and Philox counter untouched.

use serde::{Deserialize, Serialize};

use crate::amf::{
    AMF_DEFAULT_STATE_BYTES, AMF_FOREST_HEADER_BYTES, AMF_NODE_FIXED_BYTES, AMF_TREE_HEADER_BYTES,
    CapNotice, LOG_WEIGHT_FLOOR, NO_NODE, ctw_stop_prob, extend_box, log_avg_exp, range_extension,
    sample_cut_feature, time_prune_order, validate_amf_common,
};
use crate::model::{
    ModelState, OnlineModel, Reason, State, StateError, Step, all_usable, check_schema, usable,
};
use crate::philox::{DrawStream, LANE_AMF_CUT, LaneReader};

/// Packed per-target fixed bytes (`labeled_weight`, `rows_learned`, the
/// running target scale's `y_mean` and `y_ss`, and the forest's out-of-sample
/// squared error's `r_w` and `r_ss`).
const AMF_REG_TARGET_HEADER_BYTES: u64 = 48;

/// Packed extra per-node bytes for regression (`mean: f64`).
const AMF_REG_NODE_EXTRA_BYTES: u64 = 8;

/// The units `step` is in: what the squared loss is divided by before `step`
/// multiplies it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AmfStepScale {
    /// Each row's loss is `0.5 (mean - y)^2 / sigma^2`, where `sigma^2` is
    /// the forest's own weighted mean squared out-of-sample error for the
    /// target over the rows before this one (each row's error taken from the
    /// prediction made before the row was learned). The weights are a
    /// Gaussian likelihood's with the noise variance the forest measures, and
    /// free of the target's units. Until the forest has made a prediction
    /// with an error other than 0, no node's weight moves.
    #[default]
    Residual,
    /// Each row's loss is `0.5 (mean - y)^2 / s^2`, where `s^2` is the
    /// target's weighted variance about its mean over the rows before this
    /// one. The loss is then free of the target's units: rescaling `y` by `c`
    /// rescales every prediction by `c`, and shifting it shifts them. Until
    /// the target has shown two values `s^2` is 0 and no node's weight moves.
    Target,
    /// The loss is `0.5 (mean - y)^2` in the target's units squared, as in
    /// the paper and river: the same `step` weighs evidence 100 times as
    /// heavily once `y` is in units 10 times smaller.
    Absolute,
}

impl AmfStepScale {
    /// The form a state saved before the setting existed was learned under.
    fn saved_before() -> Self {
        Self::Absolute
    }
}

/// Configuration for [`AmfRegressor`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AmfRegressorCfg {
    /// Number of numeric features (`>= 1`).
    pub n_features: usize,
    /// Number of regression targets (`>= 1`; default `1`).
    pub n_targets: usize,
    /// Number of Mondrian trees per target (`>= 1`; default `10`).
    pub n_estimators: usize,
    /// Step size for squared-loss CTW exponential weights (`> 0`, finite;
    /// default `1.0`), in the units `step_scale` names.
    pub step: f64,
    /// What the squared loss is divided by before `step` multiplies it
    /// (default [`AmfStepScale::Residual`]: the forest's running
    /// out-of-sample squared error).
    #[serde(default = "AmfStepScale::saved_before")]
    pub step_scale: AmfStepScale,
    /// Aggregate over all tree prunings via Context Tree Weighting (default `true`).
    pub use_aggregation: bool,
    /// Optional user node cap per tree (`>= 1` when set; effective cap is the
    /// smaller of this limit and the node count that fits inside `max_state_bytes`).
    pub max_nodes: Option<usize>,
    /// Minimum accumulated labeled weight per target before predicting (`>= 0`; default `0.0`).
    pub min_weight: f64,
    /// Per-group packed state cap in bytes (`None` = [`AMF_DEFAULT_STATE_BYTES`];
    /// at most the run's `max_total_bytes`).
    pub max_state_bytes: Option<u64>,
    /// Philox RNG seed (default `0`).
    pub seed: u64,
    /// Philox group key hash (`0` in standalone use).
    pub group_hash: u64,
    /// Philox spec slot hash (`0` in standalone use).
    pub slot: u64,
}

impl Default for AmfRegressorCfg {
    fn default() -> Self {
        Self {
            n_features: 1,
            n_targets: 1,
            n_estimators: 10,
            step: 1.0,
            step_scale: AmfStepScale::Residual,
            use_aggregation: true,
            max_nodes: None,
            min_weight: 0.0,
            max_state_bytes: None,
            seed: 0,
            group_hash: 0,
            slot: 0,
        }
    }
}

/// Packed byte size of one [`AmfRegressor`] node (`64 + 16*k`).
pub fn amf_reg_node_bytes(n_features: usize) -> u64 {
    AMF_NODE_FIXED_BYTES
        .saturating_add(AMF_REG_NODE_EXTRA_BYTES)
        .saturating_add(16u64.saturating_mul(n_features as u64))
}

/// Packed byte size of one [`AmfRegressor`] tree holding `n_nodes` nodes.
pub fn amf_reg_tree_bytes(n_features: usize, n_nodes: usize) -> u64 {
    AMF_TREE_HEADER_BYTES
        .saturating_add(amf_reg_node_bytes(n_features).saturating_mul(n_nodes as u64))
}

impl AmfRegressorCfg {
    /// Active per-group cap in bytes ([`AMF_DEFAULT_STATE_BYTES`] when unset).
    #[inline]
    pub fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(AMF_DEFAULT_STATE_BYTES)
    }

    fn fixed_overhead_bytes(&self) -> u64 {
        let total_trees = (self.n_targets as u64).saturating_mul(self.n_estimators as u64);
        AMF_FOREST_HEADER_BYTES
            .saturating_add(AMF_REG_TARGET_HEADER_BYTES.saturating_mul(self.n_targets as u64))
            .saturating_add(AMF_TREE_HEADER_BYTES.saturating_mul(total_trees))
    }

    /// Minimum bytes needed for one root node in every tree across all targets.
    pub fn min_state_bytes(&self) -> u64 {
        let total_trees = (self.n_targets as u64).saturating_mul(self.n_estimators as u64);
        self.fixed_overhead_bytes()
            .saturating_add(amf_reg_node_bytes(self.n_features).saturating_mul(total_trees))
    }

    /// Closed-form maximum nodes per tree allowed by `cap()` alone (ignoring
    /// `max_nodes`).
    pub(crate) fn budget_max_nodes(&self) -> usize {
        if self.n_features == 0 || self.n_targets == 0 || self.n_estimators == 0 {
            return 0;
        }
        let total_trees = (self.n_targets as u64).saturating_mul(self.n_estimators as u64);
        let per_tree = self.cap().saturating_sub(self.fixed_overhead_bytes()) / total_trees;
        let node_b = amf_reg_node_bytes(self.n_features);
        (per_tree / node_b).min(usize::MAX as u64) as usize
    }

    /// Closed-form maximum nodes per tree allowed by `max_nodes` and `cap()`.
    pub fn effective_max_nodes(&self) -> usize {
        let budget_nodes = self.budget_max_nodes();
        match self.max_nodes {
            Some(user) => user.min(budget_nodes),
            None => budget_nodes,
        }
    }

    #[inline]
    fn draw_stream(&self) -> DrawStream {
        DrawStream::new(self.seed, self.group_hash, self.slot)
    }

    pub fn validate(&self) -> Result<(), String> {
        let k_name = "amf_regressor";
        let mut no = crate::Refusals::new();
        if self.n_targets == 0 {
            no.refuse(format!(
                "{k_name}: the model needs at least one target, but it has none. Name at least \
                 one column in targets."
            ));
        }
        let min_b = if self.n_features > 0 && self.n_targets > 0 && self.n_estimators > 0 {
            self.min_state_bytes()
        } else {
            0
        };
        validate_amf_common(
            k_name,
            self.n_features,
            self.n_estimators,
            self.step,
            self.max_nodes,
            self.min_weight,
            self.max_state_bytes,
            min_b,
            self.cap(),
            &mut no,
        );
        no.finish()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct AmfRegNode {
    pub(crate) parent: u32,
    pub(crate) left: u32,
    pub(crate) right: u32,
    pub(crate) feature: u32,
    pub(crate) is_leaf: bool,
    pub(crate) time: f64,
    pub(crate) threshold: f64,
    pub(crate) w_sum: f64,
    pub(crate) mean: f64,
    pub(crate) log_weight: f64,
    pub(crate) log_weight_tree: f64,
    pub(crate) box_min: Vec<f64>,
    pub(crate) box_max: Vec<f64>,
}

impl AmfRegNode {
    fn new_leaf(parent: u32, time: f64, k: usize) -> Self {
        Self {
            parent,
            left: NO_NODE,
            right: NO_NODE,
            feature: 0,
            is_leaf: true,
            time,
            threshold: 0.0,
            w_sum: 0.0,
            mean: 0.0,
            log_weight: 0.0,
            log_weight_tree: 0.0,
            box_min: vec![0.0; k],
            box_max: vec![0.0; k],
        }
    }

    #[inline]
    fn update_downwards(&mut self, x: &[f64], y: f64, w: f64, inv_s: f64, cfg: &AmfRegressorCfg) {
        let empty = self.w_sum == 0.0;
        extend_box(&mut self.box_min, &mut self.box_max, x, empty);

        if cfg.use_aggregation && !empty {
            // `inv_s` is 1 under `Absolute` (the residual itself, to the
            // bit), `1 / s` under `Target` and `Residual`, and 0 before that
            // spread is above 0 (no node's weight moves).
            let r = (self.mean - y) * inv_s;
            let loss = 0.5 * r * r;
            let delta = cfg.step * w * loss;
            if delta.is_finite() {
                self.log_weight = (self.log_weight - delta).max(LOG_WEIGHT_FLOOR);
            } else {
                self.log_weight = LOG_WEIGHT_FLOOR;
            }
        }

        if empty {
            self.w_sum = w;
            self.mean = y;
        } else {
            let nw = self.w_sum + w;
            if nw.is_finite() {
                let ratio = w / nw;
                let upd = self.mean + ratio * (y - self.mean);
                self.mean = if upd.is_finite() {
                    upd
                } else {
                    self.mean * (1.0 - ratio) + y * ratio
                };
                self.w_sum = nw;
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct AmfRegTree {
    pub(crate) nodes: Vec<AmfRegNode>,
}

impl AmfRegTree {
    fn new(cfg: &AmfRegressorCfg) -> Self {
        Self {
            nodes: vec![AmfRegNode::new_leaf(NO_NODE, 0.0, cfg.n_features)],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn learn(
        &mut self,
        x: &[f64],
        y: f64,
        w: f64,
        inv_s: f64,
        cfg: &AmfRegressorCfg,
        max_nodes: usize,
        reader: &mut LaneReader,
    ) {
        let mut cur = 0usize;
        let final_leaf = loop {
            let can_grow = self.nodes.len() + 2 <= max_nodes;
            if can_grow && self.nodes[cur].w_sum > 0.0 {
                let eta = range_extension(&self.nodes[cur].box_min, &self.nodes[cur].box_max, x);
                if eta.is_finite() && eta > 0.0 {
                    let e = reader.next_exponential(eta);
                    let split_time = self.nodes[cur].time + e;
                    let before_existing = if self.nodes[cur].is_leaf {
                        split_time.is_finite()
                    } else {
                        let child_t = self.nodes[self.nodes[cur].left as usize].time;
                        split_time.is_finite() && split_time < child_t
                    };

                    if before_existing
                        && let Some((feat, thr, is_right)) = sample_cut_feature(
                            &self.nodes[cur].box_min,
                            &self.nodes[cur].box_max,
                            x,
                            eta,
                            reader,
                        )
                    {
                        let existing_idx = self.nodes.len() as u32;
                        let fresh_idx = existing_idx + 1;

                        let mut existing = self.nodes[cur].clone();
                        existing.parent = cur as u32;
                        existing.time = split_time;
                        let existing_was_branch = !existing.is_leaf;
                        let old_l = existing.left as usize;
                        let old_r = existing.right as usize;

                        let fresh = AmfRegNode::new_leaf(cur as u32, split_time, cfg.n_features);

                        self.nodes.push(existing);
                        self.nodes.push(fresh);

                        if existing_was_branch {
                            self.nodes[old_l].parent = existing_idx;
                            self.nodes[old_r].parent = existing_idx;
                        }

                        let (new_l, new_r) = if is_right {
                            (existing_idx, fresh_idx)
                        } else {
                            (fresh_idx, existing_idx)
                        };
                        {
                            let branch = &mut self.nodes[cur];
                            branch.is_leaf = false;
                            branch.feature = feat as u32;
                            branch.threshold = thr;
                            branch.left = new_l;
                            branch.right = new_r;
                            branch.update_downwards(x, y, w, inv_s, cfg);
                        }
                        self.nodes[fresh_idx as usize].update_downwards(x, y, w, inv_s, cfg);
                        break fresh_idx as usize;
                    }
                }
            }

            self.nodes[cur].update_downwards(x, y, w, inv_s, cfg);
            if self.nodes[cur].is_leaf {
                break cur;
            }
            let feat = self.nodes[cur].feature as usize;
            let thr = self.nodes[cur].threshold;
            cur = if x[feat] <= thr {
                self.nodes[cur].left as usize
            } else {
                self.nodes[cur].right as usize
            };
        };

        if cfg.use_aggregation {
            self.go_upwards(final_leaf);
        }
    }

    fn go_upwards(&mut self, start: usize) {
        let mut cur = start;
        loop {
            let lwt = if self.nodes[cur].is_leaf {
                self.nodes[cur].log_weight
            } else {
                let l = self.nodes[cur].left as usize;
                let r = self.nodes[cur].right as usize;
                let child_sum = (self.nodes[l].log_weight_tree + self.nodes[r].log_weight_tree)
                    .max(LOG_WEIGHT_FLOOR);
                log_avg_exp(self.nodes[cur].log_weight, child_sum)
            };
            self.nodes[cur].log_weight_tree = lwt;
            let p = self.nodes[cur].parent;
            if p == NO_NODE {
                break;
            }
            cur = p as usize;
        }
    }

    /// Prune branches with the latest split times first so
    /// `self.nodes.len() <= max_nodes`, preserving each retained node's
    /// statistics and recomputing exact CTW `log_weight_tree` bottom-up.
    pub(crate) fn prune_to(&mut self, max_nodes: usize, use_aggregation: bool) {
        let target = max_nodes.max(1);
        if self.nodes.len() <= target {
            return;
        }
        let (order, new_idx) = time_prune_order(self.nodes.len(), target, |u| {
            let node = &self.nodes[u];
            if node.is_leaf {
                None
            } else {
                let l = node.left as usize;
                let r = node.right as usize;
                Some((l, r, self.nodes[l].time))
            }
        });

        let mut compacted = Vec::with_capacity(order.len());
        for &old_u in &order {
            let mut node = self.nodes[old_u].clone();
            node.parent = if node.parent == NO_NODE {
                NO_NODE
            } else {
                new_idx[node.parent as usize]
            };
            if !node.is_leaf {
                let nl = new_idx[node.left as usize];
                let nr = new_idx[node.right as usize];
                if nl != NO_NODE && nr != NO_NODE {
                    node.left = nl;
                    node.right = nr;
                } else {
                    node.is_leaf = true;
                    node.left = NO_NODE;
                    node.right = NO_NODE;
                    node.feature = 0;
                    node.threshold = 0.0;
                }
            }
            compacted.push(node);
        }

        if use_aggregation {
            for u in (0..compacted.len()).rev() {
                compacted[u].log_weight_tree = if compacted[u].is_leaf {
                    compacted[u].log_weight
                } else {
                    let l = compacted[u].left as usize;
                    let r = compacted[u].right as usize;
                    let child_sum = (compacted[l].log_weight_tree + compacted[r].log_weight_tree)
                        .max(LOG_WEIGHT_FLOOR);
                    log_avg_exp(compacted[u].log_weight, child_sum)
                };
            }
        }
        self.nodes = compacted;
    }

    pub(crate) fn predict(&self, cfg: &AmfRegressorCfg, x: &[f64]) -> Option<f64> {
        if self.nodes.is_empty() || self.nodes[0].w_sum <= 0.0 {
            return None;
        }
        if !cfg.use_aggregation {
            let mut cur = 0usize;
            while !self.nodes[cur].is_leaf {
                let node = &self.nodes[cur];
                cur = if x[node.feature as usize] <= node.threshold {
                    node.left as usize
                } else {
                    node.right as usize
                };
            }
            let pred = self.nodes[cur].mean;
            return pred.is_finite().then_some(pred);
        }

        let mut cur = 0usize;
        let mut pt = 1.0;
        let mut pred = 0.0;
        loop {
            let node = &self.nodes[cur];
            if node.is_leaf {
                pred += pt * node.mean;
                break;
            }
            let stop = ctw_stop_prob(node.log_weight, node.log_weight_tree);
            pred += (pt * stop) * node.mean;
            pt *= 1.0 - stop;
            cur = if x[node.feature as usize] <= node.threshold {
                node.left as usize
            } else {
                node.right as usize
            };
        }
        pred.is_finite().then_some(pred)
    }

    pub(crate) fn has_shape(&self, cfg: &AmfRegressorCfg) -> bool {
        let n = self.nodes.len();
        if n == 0 || cfg.max_nodes.is_some_and(|m| n > m) {
            return false;
        }
        let k = cfg.n_features;
        if self.nodes[0].parent != NO_NODE || self.nodes[0].time != 0.0 {
            return false;
        }
        let mut visited = vec![false; n];
        let mut stack = vec![0usize];
        let mut count = 0usize;
        while let Some(u) = stack.pop() {
            if u >= n || visited[u] {
                return false;
            }
            visited[u] = true;
            count += 1;
            let node = &self.nodes[u];
            if !(node.time.is_finite()
                && node.time >= 0.0
                && node.threshold.is_finite()
                && node.w_sum.is_finite()
                && node.w_sum >= 0.0
                && node.mean.is_finite()
                && node.log_weight.is_finite()
                && node.log_weight_tree.is_finite())
            {
                return false;
            }
            if node.box_min.len() != k || node.box_max.len() != k {
                return false;
            }
            for (&lo, &hi) in node.box_min.iter().zip(&node.box_max) {
                if !(lo.is_finite() && hi.is_finite()) {
                    return false;
                }
                if node.w_sum > 0.0 && lo > hi {
                    return false;
                }
            }
            if node.is_leaf {
                if node.left != NO_NODE || node.right != NO_NODE {
                    return false;
                }
            } else {
                let l = node.left as usize;
                let r = node.right as usize;
                if (node.feature as usize) >= k || l >= n || r >= n || l == r {
                    return false;
                }
                if self.nodes[l].parent != u as u32 || self.nodes[r].parent != u as u32 {
                    return false;
                }
                if self.nodes[l].time != self.nodes[r].time || node.time > self.nodes[l].time {
                    return false;
                }
                stack.push(l);
                stack.push(r);
            }
        }
        count == n
    }
}

#[cfg(test)]
thread_local! {
    /// The forest means this thread formed ([`AmfRegTarget::forest_mean`]).
    static FOREST_MEANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct AmfRegTarget {
    labeled_weight: f64,
    rows_learned: u64,
    /// Weighted mean of the target over the rows learned (`labeled_weight`
    /// is its weight).
    #[serde(default)]
    y_mean: f64,
    /// Weighted sum of squared deviations of the target about `y_mean`.
    #[serde(default)]
    y_ss: f64,
    /// Weight of the rows the forest predicted before learning them.
    #[serde(default)]
    r_w: f64,
    /// Weighted sum of the forest's squared out-of-sample errors on them.
    #[serde(default)]
    r_ss: f64,
    pub(crate) trees: Vec<AmfRegTree>,
}

impl AmfRegTarget {
    fn new(cfg: &AmfRegressorCfg) -> Self {
        Self {
            labeled_weight: 0.0,
            rows_learned: 0,
            y_mean: 0.0,
            y_ss: 0.0,
            r_w: 0.0,
            r_ss: 0.0,
            trees: (0..cfg.n_estimators)
                .map(|_| AmfRegTree::new(cfg))
                .collect(),
        }
    }

    /// `1 / s` for this row's loss: 1 under `Absolute`; under `Target`
    /// `s^2 = y_ss / labeled_weight`, the target's weighted variance before
    /// the row; under `Residual` `s^2 = r_ss / r_w`, the forest's mean
    /// squared out-of-sample error before the row. 0 while that spread is 0
    /// (or its square root is not finite).
    fn inv_scale(&self, scale: AmfStepScale) -> f64 {
        let (w, ss) = match scale {
            AmfStepScale::Absolute => return 1.0,
            AmfStepScale::Target => (self.labeled_weight, self.y_ss),
            AmfStepScale::Residual => (self.r_w, self.r_ss),
        };
        if !(w > 0.0 && ss > 0.0) {
            return 0.0;
        }
        let s = (ss / w).sqrt();
        let inv = 1.0 / s;
        if s > 0.0 && inv.is_finite() { inv } else { 0.0 }
    }

    /// The forest's mean over the trees that have learned a row, as
    /// `score_into` forms it before the `min_weight` gate.
    fn forest_mean(&self, cfg: &AmfRegressorCfg, x: &[f64]) -> Option<f64> {
        #[cfg(test)]
        FOREST_MEANS.with(|n| n.set(n.get() + 1));
        let mut sum = 0.0;
        let mut ready = 0usize;
        for tree in &self.trees {
            if let Some(p) = tree.predict(cfg, x) {
                sum += p;
                ready += 1;
            }
        }
        (ready > 0).then_some(sum / (ready as f64))
    }

    /// Add the row's out-of-sample error `y - pred` at weight `w` to the
    /// forest's running squared error.
    fn update_residual(&mut self, y: f64, pred: f64, w: f64) {
        let r = y - pred;
        let c = w * r * r;
        if !c.is_finite() {
            return;
        }
        self.r_w += w;
        let ns = self.r_ss + c;
        self.r_ss = if ns.is_finite() { ns } else { f64::MAX };
    }

    /// Weighted Welford update of the target's running mean and spread with
    /// `(y, w)`, after `labeled_weight` has taken `w`.
    fn update_scale(&mut self, y: f64, w: f64) {
        let n = self.labeled_weight;
        if !(n > 0.0 && n.is_finite()) {
            return;
        }
        let m_old = self.y_mean;
        let ratio = w / n;
        let upd = m_old + ratio * (y - m_old);
        self.y_mean = if upd.is_finite() {
            upd
        } else {
            m_old * (1.0 - ratio) + y * ratio
        };
        let c = w * (y - m_old) * (y - self.y_mean);
        if c.is_finite() {
            if c > 0.0 {
                let ns = self.y_ss + c;
                self.y_ss = if ns.is_finite() { ns } else { f64::MAX };
            }
        } else if y != m_old {
            self.y_ss = f64::MAX;
        }
    }

    fn sound(&self, cfg: &AmfRegressorCfg) -> bool {
        self.labeled_weight.is_finite()
            && self.labeled_weight >= 0.0
            && self.y_mean.is_finite()
            && self.y_ss.is_finite()
            && self.y_ss >= 0.0
            && self.r_w.is_finite()
            && self.r_w >= 0.0
            && self.r_ss.is_finite()
            && self.r_ss >= 0.0
            && self.trees.len() == cfg.n_estimators
            && self.trees.iter().all(|t| t.has_shape(cfg))
    }
}

/// Aggregated Mondrian Forest online regressor (Mourtada, Gaïffas and Scornet
/// 2021).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AmfRegressor {
    cfg: AmfRegressorCfg,
    w_sum: f64,
    pub(crate) targets: Vec<AmfRegTarget>,
    /// Whether the byte-cap notice has been raised once for this forest.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    cap_warned: bool,
    /// Pending byte-cap notice not yet taken by the caller; never state.
    #[serde(skip)]
    cap_warning: CapNotice,
}

impl AmfRegressor {
    pub fn new(cfg: AmfRegressorCfg) -> Result<Self, String> {
        cfg.validate()?;
        let targets = (0..cfg.n_targets)
            .map(|_| AmfRegTarget::new(&cfg))
            .collect();
        Ok(Self {
            cfg,
            w_sum: 0.0,
            targets,
            cap_warned: false,
            cap_warning: CapNotice::default(),
        })
    }

    pub fn cfg(&self) -> &AmfRegressorCfg {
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
    pub fn n_estimators(&self) -> usize {
        self.cfg.n_estimators
    }

    #[inline]
    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    /// Total nodes across all targets and trees.
    pub fn total_nodes(&self) -> usize {
        self.targets
            .iter()
            .flat_map(|t| t.trees.iter())
            .map(|tr| tr.nodes.len())
            .sum()
    }

    /// Closed-form maximum nodes per tree under the current cap.
    pub fn effective_max_nodes(&self) -> usize {
        self.cfg.effective_max_nodes()
    }

    /// Current packed state bytes across all target forests (`<= cfg.cap()`).
    pub fn state_bytes(&self) -> u64 {
        let mut total = AMF_FOREST_HEADER_BYTES
            .saturating_add(AMF_REG_TARGET_HEADER_BYTES.saturating_mul(self.targets.len() as u64));
        for target in &self.targets {
            for tree in &target.trees {
                total =
                    total.saturating_add(amf_reg_tree_bytes(self.cfg.n_features, tree.nodes.len()));
            }
        }
        total
    }

    /// Worst-case packed bytes of currently allocated nodes (`== state_bytes()`).
    pub fn reserved_bytes(&self) -> u64 {
        self.state_bytes()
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
                "amf_regressor",
                cap.unwrap_or(AMF_DEFAULT_STATE_BYTES),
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

    /// Whether any tree has reached the byte-cap node budget (or the forest
    /// has no room within `cfg.cap()` for another two-node split).
    fn any_tree_at_cap(&self) -> bool {
        let budget_nodes = self.cfg.budget_max_nodes().max(1);
        let node_b = amf_reg_node_bytes(self.cfg.n_features);
        let cap = self.cfg.cap();
        if self.state_bytes().saturating_add(2 * node_b) > cap {
            return true;
        }
        self.targets
            .iter()
            .flat_map(|t| t.trees.iter())
            .any(|tr| tr.nodes.len() + 2 > budget_nodes)
    }

    /// Update the per-group packed state cap and prune any tree exceeding the
    /// newly derived node budget by split time.
    fn apply_state_cap(&mut self, cap: Option<u64>) -> Result<(), String> {
        self.cfg.max_state_bytes = cap;
        let max_nodes = self.cfg.effective_max_nodes().max(1);
        for target in &mut self.targets {
            for tree in &mut target.trees {
                tree.prune_to(max_nodes, self.cfg.use_aggregation);
            }
        }
        if !self.any_tree_at_cap() {
            self.cap_warned = false;
            self.cap_warning = CapNotice::default();
        }
        Ok(())
    }

    /// Structural and numeric soundness check for restored states.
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
        crate::model::check_cfg("amf_regressor", self.cfg.validate())?;
        if !self.sound() {
            return Err(crate::model::damaged(
                "amf_regressor",
                "its forest state has the wrong shape",
            ));
        }
        Ok(self)
    }

    fn score_into(&self, x: &[f64], out: &mut Step) {
        out.n_eff = self.w_sum;
        out.extra = None;
        out.withheld = Reason::None;
        out.target_n_eff.clear();
        out.pred.clear();
        out.pred.reserve(self.targets.len());

        let mut any_unseen = false;
        for target in &self.targets {
            out.target_n_eff.push(target.labeled_weight);
            if target.labeled_weight <= 0.0 {
                any_unseen = true;
                out.pred.push(f64::NAN);
                continue;
            }
            if target.labeled_weight < self.cfg.min_weight {
                out.pred.push(f64::NAN);
                continue;
            }
            match target.forest_mean(&self.cfg, x) {
                Some(p) => out.pred.push(p),
                None => {
                    any_unseen = true;
                    out.pred.push(f64::NAN);
                }
            }
        }
        if any_unseen {
            out.withhold(if self.w_sum > 0.0 {
                Reason::NotIdentified
            } else {
                Reason::WarmRows
            });
        }
        out.share_weights();
    }

    fn write_refused(&self, out: &mut Step) {
        out.pred.clear();
        out.pred.resize(self.cfg.n_targets, f64::NAN);
        out.n_eff = self.w_sum;
        out.extra = None;
        out.withheld = Reason::None;
        out.target_n_eff.clear();
        for t in &self.targets {
            out.target_n_eff.push(t.labeled_weight);
        }
        out.share_weights();
    }

    /// Out-of-sample prediction without mutating state or Philox counters.
    pub fn predict_into(&self, x: &[f64], d_clock: f64, out: &mut Step) {
        if x.len() != self.cfg.n_features || !all_usable(x) || !usable(d_clock) || d_clock < 0.0 {
            self.write_refused(out);
            return;
        }
        self.score_into(x, out);
    }

    /// Out-of-sample prediction followed by online Mondrian tree updates for
    /// every finite target present on this row.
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
        self.score_into(x, out);
        if weight < f64::MIN_POSITIVE {
            return;
        }
        self.w_sum += weight;

        let stream = self.cfg.draw_stream();
        let budget_nodes = self.cfg.budget_max_nodes().max(1);
        let max_nodes = self.cfg.effective_max_nodes().max(1);
        let node_b = amf_reg_node_bytes(self.cfg.n_features);
        let cap = self.cfg.cap();
        let mut forest_bytes = self.state_bytes();
        let mut hit_cap = false;
        let m = self.cfg.n_estimators;

        for (ti, target) in self.targets.iter_mut().enumerate() {
            let Some(yv) = y[ti] else {
                continue;
            };
            if !usable(yv) {
                continue;
            }
            // The scale is read before the row, as the prediction was.
            let inv_s = target.inv_scale(self.cfg.step_scale);
            if self.cfg.step_scale == AmfStepScale::Residual {
                // The row's prediction, as `score_into` wrote it before the
                // row; formed again only where the `min_weight` gate (or a
                // refusal) left it null.
                let pred = match out.pred.get(ti) {
                    Some(&p) if p.is_finite() => Some(p),
                    _ => target.forest_mean(&self.cfg, x),
                };
                if let Some(p) = pred {
                    target.update_residual(yv, p, weight);
                }
            }
            target.labeled_weight += weight;
            target.update_scale(yv, weight);
            let row_n = target.rows_learned;
            target.rows_learned += 1;
            for (ei, tree) in target.trees.iter_mut().enumerate() {
                let tree_id = ((ti * m + ei) as u64) << 32;
                let mut reader = stream.reader(LANE_AMF_CUT, row_n, tree_id);
                let before_nodes = tree.nodes.len();
                let tree_limit = if forest_bytes.saturating_add(2 * node_b) <= cap {
                    max_nodes
                } else {
                    before_nodes
                };
                tree.learn(x, yv, weight, inv_s, &self.cfg, tree_limit, &mut reader);
                let added = tree.nodes.len() - before_nodes;
                if added > 0 {
                    forest_bytes = forest_bytes.saturating_add((added as u64) * node_b);
                }
                if tree.nodes.len() + 2 > budget_nodes
                    || forest_bytes.saturating_add(2 * node_b) > cap
                {
                    hit_cap = true;
                }
            }
        }
        if hit_cap && !self.cap_warned {
            self.cap_warned = true;
            self.cap_warning = CapNotice(Some(forest_bytes));
        }
    }
}

impl OnlineModel for AmfRegressor {
    /// The nulls the read names ([`crate::OnlineModel::name_nulls`]): before
    /// any row is learned, its warm-up; after, a forest no labeled row has
    /// reached yet.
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

    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        out.extend(self.targets.iter().map(|t| t.labeled_weight));
        true
    }

    /// Set the run's `max_state_bytes` cap without altering existing trees:
    /// a load under a smaller cap than [`Self::state_bytes`] is refused by
    /// the caller via [`Self::held_state`], and a larger cap lets the trees
    /// keep deepening.
    fn set_state_cap(&mut self, cap: Option<u64>) {
        let old_cap = self.cfg.cap();
        self.cfg.max_state_bytes = cap;
        if self.cfg.cap() > old_cap && !self.any_tree_at_cap() {
            self.cap_warned = false;
            self.cap_warning = CapNotice::default();
        }
    }

    fn take_state_warning(&mut self) -> Option<(u64, u64)> {
        self.cap_warning
            .0
            .take()
            .map(|bytes| (bytes, self.cfg.cap()))
    }

    fn state_warned(&self) -> bool {
        self.cap_warned
    }

    fn mark_state_warned(&mut self) {
        self.cap_warned = true;
        self.cap_warning = CapNotice::default();
    }

    /// Packed bytes currently held by this forest and its active cap: a load
    /// under a cap below `self.state_bytes()` is refused in the cap's words
    /// rather than pruning nodes silently.
    fn held_state(&self) -> Option<(u64, u64)> {
        Some((self.state_bytes(), self.cfg.cap()))
    }

    /// The forest's packed bytes: a fixed size a node, so its node count.
    fn grown_bytes(&self) -> Option<u64> {
        Some(self.state_bytes())
    }

    fn state(&self) -> State {
        State::new(ModelState::AmfRegressor(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::AmfRegressor(m) => {
                // Schema 73's loader (PLAN 694), for a state that recorded
                // no cap notice, went with task 791: no release carried 73,
                // and the first to carry these models is 75's.
                (**m).clone().validate_restored()
            }
            other => Err(StateError::WrongModel {
                expected: "amf_regressor",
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
mod tests {
    use super::*;
    use crate::model::INPUT_BOUND;

    fn lcg_u01(s: &mut u64) -> f64 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*s >> 11) as f64) / ((1u64 << 53) as f64)
    }

    /// Prequential predictions of `cfg` on a noisy nonlinear stream whose
    /// target is `scale * y + shift`.
    fn run_scaled(cfg: &AmfRegressorCfg, scale: f64, shift: f64) -> Vec<f64> {
        let mut m = AmfRegressor::new(cfg.clone()).unwrap();
        let mut s = 0x0a8_5ca1e_u64;
        let mut out = Vec::new();
        for _ in 0..400 {
            let x = [lcg_u01(&mut s), lcg_u01(&mut s)];
            let y = (3.0 * x[0]).sin() + x[1] * x[1] + 0.3 * (lcg_u01(&mut s) - 0.5);
            out.push(m.step(&x, &[Some(scale * y + shift)], 1.0, 1.0).pred[0]);
        }
        out
    }

    #[test]
    fn a_rescaled_target_rescales_every_prediction() {
        let cfg = AmfRegressorCfg {
            n_features: 2,
            n_estimators: 3,
            seed: 7,
            ..Default::default()
        };
        assert_eq!(cfg.step_scale, AmfStepScale::Residual);
        for scale in [AmfStepScale::Residual, AmfStepScale::Target] {
            rescales_every_prediction(&AmfRegressorCfg {
                step_scale: scale,
                ..cfg.clone()
            });
        }
        // The paper's and river's form is not: y x 0.25 moves its predictions
        // by more than the rounding.
        let abs = AmfRegressorCfg {
            step_scale: AmfStepScale::Absolute,
            ..cfg
        };
        let a1 = run_scaled(&abs, 1.0, 0.0);
        let a4 = run_scaled(&abs, 0.25, 0.0);
        let worst = a1
            .iter()
            .zip(&a4)
            .skip(1)
            .map(|(a, b)| (b / 0.25 - a).abs())
            .fold(0.0, f64::max);
        assert!(worst > 1e-3, "the absolute step moved by only {worst}");
    }

    fn rescales_every_prediction(cfg: &AmfRegressorCfg) {
        let base = run_scaled(cfg, 1.0, 0.0);
        // A power of two rescales every sum, square and square root exactly,
        // so the forest's weights are the same to the bit.
        for c in [8.0, 0.25] {
            let scaled = run_scaled(cfg, c, 0.0);
            for (i, (a, b)) in base.iter().zip(&scaled).enumerate() {
                assert!(
                    (a.is_nan() && b.is_nan()) || (c * a).to_bits() == b.to_bits(),
                    "row {i}: {b} at y x {c}, {a} at y"
                );
            }
        }
        // Any other factor, and a shift, to their rounding.
        for (c, shift) in [(10.0, 0.0), (1e-3, 0.0), (1.0, 1e3), (37.0, -5.0)] {
            let moved = run_scaled(cfg, c, shift);
            let mut worst = 0.0_f64;
            for (a, b) in base.iter().zip(&moved).skip(1) {
                worst = worst.max(((b - shift) / c - a).abs());
            }
            assert!(
                worst < 1e-9,
                "{:?}: y x {c} + {shift}: off by {worst}",
                cfg.step_scale
            );
        }
    }

    #[test]
    fn no_weight_moves_before_the_target_has_a_spread() {
        let cfg = AmfRegressorCfg {
            n_features: 1,
            n_estimators: 2,
            step_scale: AmfStepScale::Target,
            ..Default::default()
        };
        let mut m = AmfRegressor::new(cfg).unwrap();
        // Three rows of one value: no spread, so `s^2 = 0` and no loss is
        // weighed (a loss over 0 would floor every node it touched).
        for x in [0.0, 1.0, 2.0] {
            m.step(&[x], &[Some(5.0)], 1.0, 1.0);
        }
        for tree in &m.targets[0].trees {
            for node in &tree.nodes {
                assert_eq!(node.log_weight, 0.0);
            }
        }
        // The first row off that value is weighed at `s^2 = 0` too; the
        // next one at the spread the four rows show.
        m.step(&[3.0], &[Some(9.0)], 1.0, 1.0);
        assert!(
            m.targets[0].trees[0]
                .nodes
                .iter()
                .all(|n| n.log_weight == 0.0)
        );
        let t = &m.targets[0];
        assert_eq!(t.y_mean, 6.0);
        assert_eq!(t.y_ss, 12.0);
        let before = m.targets[0].trees[0].nodes[0].log_weight;
        let p = m.step(&[1.5], &[Some(5.0)], 1.0, 1.0);
        assert!(p.pred[0].is_finite());
        // The root's mean is 6 over the four rows: a loss of 0.5 (6 - 5)^2 / 3.
        let root = &m.targets[0].trees[0].nodes[0];
        assert!(
            (root.log_weight - (before - 0.5 / 3.0)).abs() < 1e-15,
            "root log-weight {}",
            root.log_weight
        );
        assert!(m.sound());
    }

    #[test]
    fn a_state_saved_before_the_step_scale_keeps_the_absolute_step() {
        let mut cfg = serde_json::to_value(AmfRegressorCfg::default()).unwrap();
        cfg.as_object_mut().unwrap().remove("step_scale");
        let back: AmfRegressorCfg = serde_json::from_value(cfg).unwrap();
        assert_eq!(back.step_scale, AmfStepScale::Absolute);
        let new: AmfRegressorCfg =
            serde_json::from_value(serde_json::to_value(AmfRegressorCfg::default()).unwrap())
                .unwrap();
        assert_eq!(new.step_scale, AmfStepScale::Residual);
    }

    #[test]
    fn the_residual_scale_is_the_forests_own_out_of_sample_error() {
        let cfg = AmfRegressorCfg {
            n_features: 1,
            n_estimators: 2,
            ..Default::default()
        };
        assert_eq!(cfg.step_scale, AmfStepScale::Residual);
        let mut m = AmfRegressor::new(cfg).unwrap();
        // The first row is predicted by no tree: no error is counted, and
        // no weight moves on the second, whose error the scale does not
        // hold yet.
        m.step(&[0.0], &[Some(5.0)], 1.0, 1.0);
        assert_eq!((m.targets[0].r_w, m.targets[0].r_ss), (0.0, 0.0));
        let p = m.step(&[1.0], &[Some(7.0)], 1.0, 2.0);
        assert_eq!(p.pred[0], 5.0);
        assert!(
            m.targets[0]
                .trees
                .iter()
                .flat_map(|t| &t.nodes)
                .all(|n| n.log_weight == 0.0)
        );
        // The error of the prediction made before the row, at its weight:
        // 2 (7 - 5)^2 over a weight of 2.
        assert_eq!((m.targets[0].r_w, m.targets[0].r_ss), (2.0, 8.0));
        // The third row is weighed at sigma^2 = 4: the root's mean is
        // (5 + 2 * 7) / 3, its loss 0.5 (mean - y)^2 / 4.
        let before = m.targets[0].trees[0].nodes[0].log_weight;
        let mean = m.targets[0].trees[0].nodes[0].mean;
        let p = m.step(&[0.5], &[Some(6.0)], 1.0, 1.0);
        let root = &m.targets[0].trees[0].nodes[0];
        let want = before - 0.5 * (mean - 6.0) * (mean - 6.0) / 4.0;
        assert!(
            (root.log_weight - want).abs() < 1e-15,
            "root log-weight {} against {want}",
            root.log_weight
        );
        let r = 6.0 - p.pred[0];
        assert_eq!(m.targets[0].r_w, 3.0);
        assert!((m.targets[0].r_ss - (8.0 + r * r)).abs() < 1e-12);
        // The error is the prediction's, not the gated output's: under a
        // floor the forest still counts what it would have predicted.
        let mut g = AmfRegressor::new(AmfRegressorCfg {
            min_weight: 100.0,
            ..m.cfg.clone()
        })
        .unwrap();
        let mut u = AmfRegressor::new(AmfRegressorCfg {
            min_weight: 0.0,
            ..m.cfg.clone()
        })
        .unwrap();
        let mut s = 3_u64;
        for _ in 0..50 {
            let x = [lcg_u01(&mut s)];
            let y = Some(x[0] * 4.0 + lcg_u01(&mut s));
            assert!(g.step(&x, &[y], 1.0, 1.0).pred[0].is_nan());
            u.step(&x, &[y], 1.0, 1.0);
        }
        assert_eq!(g.targets, u.targets);
        assert!(m.sound());
    }

    #[test]
    fn predict_matches_step_and_zero_weight_is_bit_identical() {
        let cfg = AmfRegressorCfg {
            n_features: 3,
            n_targets: 2,
            n_estimators: 5,
            seed: 42,
            ..Default::default()
        };
        let mut a = AmfRegressor::new(cfg.clone()).unwrap();
        let mut b = AmfRegressor::new(cfg).unwrap();
        let mut s = 0xfeed_face_0001_u64;
        let mut next_u = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for i in 0..250 {
            let x = [next_u(), next_u(), next_u()];
            let y0 = Some(2.0 * x[0] - x[1]);
            let y1 = if i % 4 == 0 {
                None
            } else {
                Some(x[0] * x[1] + 0.5 * x[2])
            };
            let pa = a.predict(&x, 1.0);
            let sa = a.step(&x, &[y0, y1], 1.0, 1.0);
            assert_eq!(pa.n_eff.to_bits(), sa.n_eff.to_bits());
            for (p, q) in pa.pred.iter().zip(&sa.pred) {
                assert_eq!(p.to_bits(), q.to_bits(), "row {i}: predict != step");
            }
            if i % 3 == 0 {
                let z = b.step(&x, &[y0, y1], 1.0, 0.0);
                assert_eq!(z.n_eff.to_bits(), pa.n_eff.to_bits());
            }
            let sb = b.step(&x, &[y0, y1], 1.0, 1.0);
            for (p, q) in sa.pred.iter().zip(&sb.pred) {
                assert_eq!(p.to_bits(), q.to_bits(), "row {i}: zero-weight drift");
            }
            assert!(a.state_bytes() <= a.reserved_bytes());
            assert!(a.reserved_bytes() <= a.cfg().cap());
        }
        assert_eq!(a, b);
    }

    #[test]
    fn roundtrip_corruption_cap_pruning_and_extreme_inputs() {
        let cfg = AmfRegressorCfg {
            n_features: 3,
            n_targets: 1,
            n_estimators: 4,
            seed: 13,
            ..Default::default()
        };
        let mut m = AmfRegressor::new(cfg).unwrap();
        let mut s = 0x7777_u64;
        let mut next_u = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for _ in 0..160 {
            let x = [next_u(), next_u(), next_u()];
            let y = 3.0 * x[0] - 2.0 * x[1];
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        assert!(m.total_nodes() > 20);
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let mut restored = rmp_serde::from_slice::<AmfRegressor>(&bytes)
            .unwrap()
            .validate_restored()
            .unwrap();
        assert_eq!(m, restored);
        assert!(restored.sound());
        assert_eq!(
            m.step(&[0.5, 0.25, 0.75], &[Some(1.0)], 1.0, 1.0),
            restored.step(&[0.5, 0.25, 0.75], &[Some(1.0)], 1.0, 1.0)
        );

        let mut bad = restored.clone();
        bad.targets[0].trees[0].nodes[0].time = -1.0;
        assert!(!bad.sound());
        let bad_bytes = rmp_serde::to_vec_named(&bad).unwrap();
        assert!(
            rmp_serde::from_slice::<AmfRegressor>(&bad_bytes)
                .unwrap()
                .validate_restored()
                .is_err()
        );

        let tight = restored.cfg().min_state_bytes() + 4 * amf_reg_node_bytes(3) * 4;
        restored.try_set_state_cap(Some(tight)).unwrap();
        assert!(restored.sound());
        assert!(restored.state_bytes() <= tight);

        let before = restored.clone();
        let r1 = restored.step(&[f64::INFINITY, 0.0, 0.0], &[Some(1.0)], 1.0, 1.0);
        assert!(r1.pred[0].is_nan());
        let r2 = restored.step(&[INPUT_BOUND * 2.0, 0.0, 0.0], &[Some(1.0)], 1.0, 1.0);
        assert!(r2.pred[0].is_nan());
        assert_eq!(restored, before);
    }

    #[test]
    fn exact_ctw_regression_matches_closed_form_two_pruning_average() {
        let cfg = AmfRegressorCfg {
            n_features: 1,
            n_targets: 1,
            n_estimators: 1,
            step: 1.0,
            step_scale: AmfStepScale::Absolute,
            use_aggregation: true,
            seed: 0,
            ..Default::default()
        };
        let mut m = AmfRegressor::new(cfg).unwrap();
        m.step(&[0.0], &[Some(1.0)], 1.0, 1.0);
        assert_eq!(m.targets[0].trees[0].nodes.len(), 1);
        assert_eq!(m.targets[0].trees[0].nodes[0].log_weight, 0.0);

        // Step 1: (x=2.0, y=5.0) splits root into 3 nodes; root loss = (1-5)^2/2 = 8.0.
        m.step(&[2.0], &[Some(5.0)], 1.0, 1.0);
        assert_eq!(m.targets[0].trees[0].nodes.len(), 3);
        let root = &m.targets[0].trees[0].nodes[0];
        assert!((root.log_weight - (-8.0)).abs() < 1e-14);
        assert!((root.mean - 3.0).abs() < 1e-14);
        // The CTW recursion written out, not the module's `log_avg_exp`:
        // ln(½e^w + ½e^(lwt_L + lwt_R)) with the children's 0.
        let want_lwt = (0.5 * (-8.0f64).exp() + 0.5).ln();
        assert!((root.log_weight_tree - want_lwt).abs() < 1e-14);

        // river 0.26.1's AMFRegressor predicts 4.999329299739067 at x = 2 on
        // these two rows (a literal from river, not a value this module
        // computed): the root's 3 at weight ½e^(w - lwt), the leaf's 5 at the
        // rest. Two rounding errors of it.
        let p = m.predict(&[2.0], 1.0).pred[0];
        let river = 4.999_329_299_739_067;
        assert!(
            (p - river).abs() <= 2.0 * f64::EPSILON * river,
            "AMF predicts {p} where river predicts {river}"
        );
    }
}

#[cfg(test)]
#[path = "regressor_mutant_tests.rs"]
mod mutant_tests;
