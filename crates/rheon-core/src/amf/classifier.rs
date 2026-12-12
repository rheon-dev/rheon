//! `AmfClassifier`: Aggregated Mondrian Forest online classifier (Mourtada,
//! Gaïffas and Scornet 2021) with exact Context Tree Weighting (CTW)
//! aggregation over all tree prunings, Dirichlet-smoothed class probabilities,
//! deterministic Philox cut draws (`LANE_AMF_CUT`), and a closed-form node cap
//! derived from `max_state_bytes`.
//!
//! Each node evaluates its prequential Dirichlet-smoothed probability
//! `(count_c + dirichlet) / (w_sum + dirichlet * C)` before updating its class
//! counts so the log-loss fed into CTW weights sums to 1 over classes.
//!
//! **Portability and contracts.** Log-loss updates call pure-Rust `libm::log`,
//! and CTW aggregation uses pure-Rust `libm::{exp, log1p}` because weights
//! accumulate recursively across rows and decide stopping probabilities; saved
//! states and predictions are bit-identical across macOS, Linux, and Windows.
//! A zero-weight row predicts out-of-sample and leaves every tree and Philox
//! counter untouched.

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

/// Configuration for [`AmfClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AmfClassifierCfg {
    /// Number of numeric features (`>= 1`).
    pub n_features: usize,
    /// Number of classes (`>= 2`).
    pub n_classes: usize,
    /// Number of Mondrian trees in the forest (`>= 1`; default `10`).
    pub n_estimators: usize,
    /// Step size for CTW exponential weights (`> 0`, finite; default `1.0`).
    pub step: f64,
    /// Aggregate over all tree prunings via Context Tree Weighting (default `true`).
    pub use_aggregation: bool,
    /// Dirichlet smoothing parameter per class (`> 0`, finite; default `0.5`).
    pub dirichlet: f64,
    /// Allow splitting pure nodes that hold only one class (default `false`).
    pub split_pure: bool,
    /// Optional user node cap per tree (`>= 1` when set; effective cap is the
    /// smaller of this limit and the node count that fits inside `max_state_bytes`).
    pub max_nodes: Option<usize>,
    /// Minimum accumulated labeled weight before predicting (`>= 0`; default `0.0`).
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

impl Default for AmfClassifierCfg {
    fn default() -> Self {
        Self {
            n_features: 1,
            n_classes: 2,
            n_estimators: 10,
            step: 1.0,
            use_aggregation: true,
            dirichlet: 0.5,
            split_pure: false,
            max_nodes: None,
            min_weight: 0.0,
            max_state_bytes: None,
            seed: 0,
            group_hash: 0,
            slot: 0,
        }
    }
}

/// Packed byte size of one [`AmfClassifier`] node (`56 + 16*k + 8*C`).
pub fn amf_clf_node_bytes(n_features: usize, n_classes: usize) -> u64 {
    AMF_NODE_FIXED_BYTES
        .saturating_add(16u64.saturating_mul(n_features as u64))
        .saturating_add(8u64.saturating_mul(n_classes as u64))
}

/// Packed byte size of one [`AmfClassifier`] tree holding `n_nodes` nodes.
pub fn amf_clf_tree_bytes(n_features: usize, n_classes: usize, n_nodes: usize) -> u64 {
    AMF_TREE_HEADER_BYTES
        .saturating_add(amf_clf_node_bytes(n_features, n_classes).saturating_mul(n_nodes as u64))
}

impl AmfClassifierCfg {
    /// Active per-group cap in bytes ([`AMF_DEFAULT_STATE_BYTES`] when unset).
    #[inline]
    pub fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(AMF_DEFAULT_STATE_BYTES)
    }

    /// Minimum bytes needed for one root node in each of the `n_estimators` trees.
    pub fn min_state_bytes(&self) -> u64 {
        AMF_FOREST_HEADER_BYTES.saturating_add(
            amf_clf_tree_bytes(self.n_features, self.n_classes, 1)
                .saturating_mul(self.n_estimators as u64),
        )
    }

    /// Closed-form maximum nodes per tree allowed by `cap()` alone (ignoring
    /// `max_nodes`).
    pub(crate) fn budget_max_nodes(&self) -> usize {
        if self.n_features == 0 || self.n_classes < 2 || self.n_estimators == 0 {
            return 0;
        }
        let overhead = AMF_FOREST_HEADER_BYTES
            .saturating_add(AMF_TREE_HEADER_BYTES.saturating_mul(self.n_estimators as u64));
        let per_tree = self.cap().saturating_sub(overhead) / (self.n_estimators as u64);
        let node_b = amf_clf_node_bytes(self.n_features, self.n_classes);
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
        let k_name = "amf_classifier";
        let mut no = crate::Refusals::new();
        if self.n_classes < 2 {
            no.refuse(format!(
                "{k_name}: the model needs at least 2 classes, but it has {}. List 2 or more \
                 classes in classes.",
                self.n_classes
            ));
        }
        if !(self.dirichlet.is_finite() && self.dirichlet > 0.0) {
            no.refuse(format!(
                "{k_name}: dirichlet must be finite and above 0, but it is {}. Set dirichlet to \
                 a positive smoothing parameter such as 0.5.",
                self.dirichlet
            ));
        }
        let min_b = if self.n_features > 0 && self.n_classes >= 2 && self.n_estimators > 0 {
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
pub(crate) struct AmfClfNode {
    pub(crate) parent: u32,
    pub(crate) left: u32,
    pub(crate) right: u32,
    pub(crate) feature: u32,
    pub(crate) is_leaf: bool,
    pub(crate) time: f64,
    pub(crate) threshold: f64,
    pub(crate) w_sum: f64,
    pub(crate) log_weight: f64,
    pub(crate) log_weight_tree: f64,
    pub(crate) box_min: Vec<f64>,
    pub(crate) box_max: Vec<f64>,
    pub(crate) counts: Vec<f64>,
}

impl AmfClfNode {
    fn new_leaf(parent: u32, time: f64, k: usize, c: usize) -> Self {
        Self {
            parent,
            left: NO_NODE,
            right: NO_NODE,
            feature: 0,
            is_leaf: true,
            time,
            threshold: 0.0,
            w_sum: 0.0,
            log_weight: 0.0,
            log_weight_tree: 0.0,
            box_min: vec![0.0; k],
            box_max: vec![0.0; k],
            counts: vec![0.0; c],
        }
    }

    #[inline]
    fn is_pure_for(&self, c: usize) -> bool {
        if self.w_sum <= 0.0 {
            return true;
        }
        self.counts
            .iter()
            .enumerate()
            .all(|(j, &cnt)| j == c || cnt == 0.0)
    }

    /// Update bounding box, CTW prequential log-weight (using counts before
    /// incorporating `(c, w)`), and class counts.
    #[inline]
    fn update_downwards(&mut self, x: &[f64], c: usize, w: f64, cfg: &AmfClassifierCfg) {
        let empty = self.w_sum == 0.0;
        extend_box(&mut self.box_min, &mut self.box_max, x, empty);

        if cfg.use_aggregation && !empty {
            let nc = self.counts.len() as f64;
            let denom = self.w_sum + cfg.dirichlet * nc;
            let p_y = ((self.counts[c] + cfg.dirichlet) / denom).clamp(f64::MIN_POSITIVE, 1.0);
            let delta = cfg.step * w * libm::log(p_y);
            if delta.is_finite() {
                self.log_weight = (self.log_weight + delta).max(LOG_WEIGHT_FLOOR);
            } else {
                self.log_weight = LOG_WEIGHT_FLOOR;
            }
        }

        let nw = self.w_sum + w;
        if nw.is_finite() {
            self.w_sum = nw;
            let nc = self.counts[c] + w;
            if nc.is_finite() {
                self.counts[c] = nc;
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct AmfClfTree {
    pub(crate) nodes: Vec<AmfClfNode>,
}

impl AmfClfTree {
    fn new(cfg: &AmfClassifierCfg) -> Self {
        Self {
            nodes: vec![AmfClfNode::new_leaf(
                NO_NODE,
                0.0,
                cfg.n_features,
                cfg.n_classes,
            )],
        }
    }

    fn learn(
        &mut self,
        x: &[f64],
        c: usize,
        w: f64,
        cfg: &AmfClassifierCfg,
        max_nodes: usize,
        reader: &mut LaneReader,
    ) {
        let mut cur = 0usize;
        let final_leaf = loop {
            let can_grow = self.nodes.len() + 2 <= max_nodes;
            let should_try_split = {
                let node = &self.nodes[cur];
                can_grow && node.w_sum > 0.0 && (cfg.split_pure || !node.is_pure_for(c))
            };

            if should_try_split {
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

                        let fresh = AmfClfNode::new_leaf(
                            cur as u32,
                            split_time,
                            cfg.n_features,
                            cfg.n_classes,
                        );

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
                            branch.update_downwards(x, c, w, cfg);
                        }
                        self.nodes[fresh_idx as usize].update_downwards(x, c, w, cfg);
                        break fresh_idx as usize;
                    }
                }
            }

            self.nodes[cur].update_downwards(x, c, w, cfg);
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

    /// Predict class probabilities into `out` via single-pass top-down CTW.
    /// Returns `false` if the tree has not observed any labeled weight yet.
    pub(crate) fn predict_proba_into(
        &self,
        cfg: &AmfClassifierCfg,
        x: &[f64],
        out: &mut [f64],
    ) -> bool {
        let nc = cfg.n_classes;
        if self.nodes.is_empty() || self.nodes[0].w_sum <= 0.0 {
            return false;
        }
        let alpha_prior = cfg.dirichlet;
        let prior_sum = alpha_prior * (nc as f64);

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
            let leaf = &self.nodes[cur];
            let denom = leaf.w_sum + prior_sum;
            for (dst, &cnt) in out.iter_mut().zip(&leaf.counts) {
                *dst = (cnt + alpha_prior) / denom;
            }
            return true;
        }

        out.fill(0.0);
        let mut cur = 0usize;
        let mut pt = 1.0;
        loop {
            let node = &self.nodes[cur];
            let denom = node.w_sum + prior_sum;
            if node.is_leaf {
                if pt > 0.0 {
                    for (dst, &cnt) in out.iter_mut().zip(&node.counts) {
                        *dst += pt * ((cnt + alpha_prior) / denom);
                    }
                }
                break;
            }
            let stop = ctw_stop_prob(node.log_weight, node.log_weight_tree);
            let w_stop = pt * stop;
            if w_stop > 0.0 {
                for (dst, &cnt) in out.iter_mut().zip(&node.counts) {
                    *dst += w_stop * ((cnt + alpha_prior) / denom);
                }
            }
            pt *= 1.0 - stop;
            cur = if x[node.feature as usize] <= node.threshold {
                node.left as usize
            } else {
                node.right as usize
            };
        }

        let mut total = 0.0;
        for &p in out.iter() {
            total += p;
        }
        if total > 0.0 && total.is_finite() {
            for p in out.iter_mut() {
                *p /= total;
            }
        } else {
            let uni = 1.0 / (nc as f64);
            out.fill(uni);
        }
        true
    }

    pub(crate) fn has_shape(&self, cfg: &AmfClassifierCfg) -> bool {
        let n = self.nodes.len();
        if n == 0 || cfg.max_nodes.is_some_and(|m| n > m) {
            return false;
        }
        let k = cfg.n_features;
        let nc = cfg.n_classes;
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
                && node.log_weight.is_finite()
                && node.log_weight_tree.is_finite())
            {
                return false;
            }
            if node.box_min.len() != k || node.box_max.len() != k || node.counts.len() != nc {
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
            if !node.counts.iter().all(|v| v.is_finite() && *v >= 0.0) {
                return false;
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

/// Aggregated Mondrian Forest online classifier (Mourtada, Gaïffas and Scornet
/// 2021).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AmfClassifier {
    cfg: AmfClassifierCfg,
    w_sum: f64,
    labeled_weight: f64,
    rows_learned: u64,
    pub(crate) trees: Vec<AmfClfTree>,
    /// Whether the byte-cap notice has been raised once for this forest.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    cap_warned: bool,
    /// Pending byte-cap notice not yet taken by the caller; never state.
    #[serde(skip)]
    cap_warning: CapNotice,
}

impl AmfClassifier {
    pub fn new(cfg: AmfClassifierCfg) -> Result<Self, String> {
        cfg.validate()?;
        let trees = (0..cfg.n_estimators)
            .map(|_| AmfClfTree::new(&cfg))
            .collect();
        Ok(Self {
            cfg,
            w_sum: 0.0,
            labeled_weight: 0.0,
            rows_learned: 0,
            trees,
            cap_warned: false,
            cap_warning: CapNotice::default(),
        })
    }

    pub fn cfg(&self) -> &AmfClassifierCfg {
        &self.cfg
    }

    #[inline]
    pub fn n_features(&self) -> usize {
        self.cfg.n_features
    }

    #[inline]
    pub fn n_targets(&self) -> usize {
        1
    }

    #[inline]
    pub fn n_outputs(&self) -> usize {
        1 + self.cfg.n_classes
    }

    #[inline]
    pub fn n_estimators(&self) -> usize {
        self.trees.len()
    }

    #[inline]
    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    /// Total nodes across all trees in the forest.
    pub fn total_nodes(&self) -> usize {
        self.trees.iter().map(|t| t.nodes.len()).sum()
    }

    /// Current node count in tree `idx`.
    pub fn tree_nodes(&self, idx: usize) -> Option<usize> {
        self.trees.get(idx).map(|t| t.nodes.len())
    }

    /// Closed-form maximum nodes per tree under the current cap.
    pub fn effective_max_nodes(&self) -> usize {
        self.cfg.effective_max_nodes()
    }

    /// Current packed state bytes across the forest (`<= cfg.cap()`).
    pub fn state_bytes(&self) -> u64 {
        let trees_b: u64 = self.trees.iter().fold(0u64, |acc, t| {
            acc.saturating_add(amf_clf_tree_bytes(
                self.cfg.n_features,
                self.cfg.n_classes,
                t.nodes.len(),
            ))
        });
        AMF_FOREST_HEADER_BYTES.saturating_add(trees_b)
    }

    /// Worst-case packed bytes of the currently allocated nodes (equal to
    /// [`Self::state_bytes`] because every Mondrian node has fixed size).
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
                "amf_classifier",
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
        let node_b = amf_clf_node_bytes(self.cfg.n_features, self.cfg.n_classes);
        let cap = self.cfg.cap();
        if self.state_bytes().saturating_add(2 * node_b) > cap {
            return true;
        }
        self.trees
            .iter()
            .any(|tr| tr.nodes.len() + 2 > budget_nodes)
    }

    /// Update the per-group packed state cap and prune any tree exceeding the
    /// newly derived node budget by split time.
    fn apply_state_cap(&mut self, cap: Option<u64>) -> Result<(), String> {
        self.cfg.max_state_bytes = cap;
        let max_nodes = self.cfg.effective_max_nodes().max(1);
        for tree in &mut self.trees {
            tree.prune_to(max_nodes, self.cfg.use_aggregation);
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
        if !(self.w_sum.is_finite()
            && self.w_sum >= 0.0
            && self.labeled_weight.is_finite()
            && self.labeled_weight >= 0.0)
        {
            return false;
        }
        if self.trees.len() != self.cfg.n_estimators {
            return false;
        }
        if !self.trees.iter().all(|t| t.has_shape(&self.cfg)) {
            return false;
        }
        self.reserved_bytes() <= self.cfg.cap()
    }

    /// Validate configuration and structural soundness of a deserialized state.
    pub fn validate_restored(self) -> Result<Self, StateError> {
        crate::model::check_cfg("amf_classifier", self.cfg.validate())?;
        if !self.sound() {
            return Err(crate::model::damaged(
                "amf_classifier",
                "its forest state has the wrong shape",
            ));
        }
        Ok(self)
    }

    fn parse_label(&self, y: &[Option<f64>]) -> Option<usize> {
        let v = y.first().copied().flatten()?;
        if !v.is_finite() || v < 0.0 {
            return None;
        }
        let u = v as usize;
        if (u as f64) != v || u >= self.cfg.n_classes {
            return None;
        }
        Some(u)
    }

    fn score_into(&self, x: &[f64], out: &mut Step) {
        let nc = self.cfg.n_classes;
        out.n_eff = self.w_sum;
        out.extra = None;
        out.withheld = Reason::None;
        out.target_n_eff.clear();
        out.target_n_eff.push(self.labeled_weight);
        out.pred.clear();

        if self.labeled_weight <= 0.0 {
            out.pred.resize(1 + nc, f64::NAN);
            out.withhold(if self.w_sum > 0.0 {
                Reason::NotIdentified
            } else {
                Reason::WarmRows
            });
            out.share_weights();
            return;
        }
        if self.labeled_weight < self.cfg.min_weight {
            out.pred.resize(1 + nc, f64::NAN);
            out.share_weights();
            return;
        }

        let mut probs = vec![0.0; nc];
        let mut avg = vec![0.0; nc];
        let mut ready = 0usize;
        for tree in &self.trees {
            if tree.predict_proba_into(&self.cfg, x, &mut probs) {
                ready += 1;
                for (a, &p) in avg.iter_mut().zip(&probs) {
                    *a += p;
                }
            }
        }
        if ready == 0 {
            out.pred.resize(1 + nc, f64::NAN);
            out.withhold(Reason::NotIdentified);
            out.share_weights();
            return;
        }

        let inv = 1.0 / (ready as f64);
        let mut best = 0usize;
        for p in &mut avg {
            *p *= inv;
        }
        for c in 1..nc {
            if avg[c] > avg[best] {
                best = c;
            }
        }
        out.pred.resize(1 + nc, 0.0);
        out.pred[0] = best as f64;
        out.pred[1..].copy_from_slice(&avg);
        out.share_weights();
    }

    fn write_refused(&self, out: &mut Step) {
        out.pred.clear();
        out.pred.resize(1 + self.cfg.n_classes, f64::NAN);
        out.n_eff = self.w_sum;
        out.extra = None;
        out.withheld = Reason::None;
        out.target_n_eff.clear();
        out.target_n_eff.push(self.labeled_weight);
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

    /// Out-of-sample prediction followed by online Mondrian tree extension and
    /// Context Tree Weighting log-weight updates.
    pub fn learn_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        if x.len() != self.cfg.n_features
            || y.len() != 1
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
        let Some(c) = self.parse_label(y) else {
            return;
        };
        self.labeled_weight += weight;
        let row_n = self.rows_learned;
        self.rows_learned += 1;

        let stream = self.cfg.draw_stream();
        let budget_nodes = self.cfg.budget_max_nodes().max(1);
        let max_nodes = self.cfg.effective_max_nodes().max(1);
        let node_b = amf_clf_node_bytes(self.cfg.n_features, self.cfg.n_classes);
        let cap = self.cfg.cap();
        let mut forest_bytes = self.state_bytes();
        let mut hit_cap = false;
        for (ti, tree) in self.trees.iter_mut().enumerate() {
            let mut reader = stream.reader(LANE_AMF_CUT, row_n, (ti as u64) << 32);
            let before_nodes = tree.nodes.len();
            let tree_limit = if forest_bytes.saturating_add(2 * node_b) <= cap {
                max_nodes
            } else {
                before_nodes
            };
            tree.learn(x, c, weight, &self.cfg, tree_limit, &mut reader);
            let added = tree.nodes.len() - before_nodes;
            if added > 0 {
                forest_bytes = forest_bytes.saturating_add((added as u64) * node_b);
            }
            if tree.nodes.len() + 2 > budget_nodes || forest_bytes.saturating_add(2 * node_b) > cap
            {
                hit_cap = true;
            }
        }
        if hit_cap && !self.cap_warned {
            self.cap_warned = true;
            self.cap_warning = CapNotice(Some(forest_bytes));
        }
    }
}

impl OnlineModel for AmfClassifier {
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
        out.push(self.labeled_weight);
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
        State::new(ModelState::AmfClassifier(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::AmfClassifier(m) => {
                let mut m = (**m).clone().validate_restored()?;
                // Schema 73's loader (PLAN 694): no state of it records the
                // cap notice. A forest saved at its cap had passed the row
                // that raises it, so it loads as noticed, the state this
                // build reaches from the same rows.
                if s.schema_version < 74 {
                    m.cap_warned = m.any_tree_at_cap();
                }
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "amf_classifier",
                found: other.kind(),
            }),
        }
    }

    fn n_targets(&self) -> usize {
        1
    }

    fn n_features(&self) -> usize {
        self.cfg.n_features
    }

    fn n_outputs(&self) -> usize {
        1 + self.cfg.n_classes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::INPUT_BOUND;

    #[test]
    fn predict_matches_step_and_zero_weight_is_bit_identical() {
        let cfg = AmfClassifierCfg {
            n_features: 3,
            n_classes: 3,
            n_estimators: 5,
            dirichlet: 1.0 / 3.0,
            seed: 42,
            ..Default::default()
        };
        let mut a = AmfClassifier::new(cfg.clone()).unwrap();
        let mut b = AmfClassifier::new(cfg).unwrap();
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut next_u = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for i in 0..250 {
            let x = [next_u(), next_u(), next_u()];
            let sum = x[0] + x[1];
            let cls = if sum < 0.7 {
                0.0
            } else if sum < 1.3 {
                1.0
            } else {
                2.0
            };
            let pa = a.predict(&x, 1.0);
            let sa = a.step(&x, &[Some(cls)], 1.0, 1.0);
            assert_eq!(pa.n_eff.to_bits(), sa.n_eff.to_bits());
            for (p, q) in pa.pred.iter().zip(&sa.pred) {
                assert_eq!(p.to_bits(), q.to_bits(), "row {i}: predict != step");
            }
            if i % 3 == 0 {
                let z = b.step(&x, &[Some(cls)], 1.0, 0.0);
                assert_eq!(z.n_eff.to_bits(), pa.n_eff.to_bits());
            }
            let sb = b.step(&x, &[Some(cls)], 1.0, 1.0);
            for (p, q) in sa.pred.iter().zip(&sb.pred) {
                assert_eq!(p.to_bits(), q.to_bits(), "row {i}: zero-weight drift");
            }
            if i > 0 {
                let prob_sum: f64 = sa.pred[1..].iter().sum();
                assert!((prob_sum - 1.0).abs() < 1e-12);
                assert!(sa.pred[1..].iter().all(|&p| (0.0..=1.0).contains(&p)));
            }
            assert!(a.state_bytes() <= a.reserved_bytes());
            assert!(a.reserved_bytes() <= a.cfg().cap());
        }
        assert_eq!(a, b);
    }

    #[test]
    fn roundtrip_corruption_cap_pruning_and_extreme_inputs() {
        let cfg = AmfClassifierCfg {
            n_features: 4,
            n_classes: 2,
            n_estimators: 4,
            seed: 7,
            ..Default::default()
        };
        let mut m = AmfClassifier::new(cfg).unwrap();
        let mut s = 0x9999_u64;
        let mut next_u = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for _ in 0..160 {
            let x = [next_u(), next_u(), next_u(), next_u()];
            let y = if x[0] + x[1] > 1.0 { 1.0 } else { 0.0 };
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        assert!(m.total_nodes() > 20);
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let mut restored = rmp_serde::from_slice::<AmfClassifier>(&bytes)
            .unwrap()
            .validate_restored()
            .unwrap();
        assert_eq!(m, restored);
        assert!(restored.sound());
        let x_next = [0.75, 0.65, 0.2, 0.1];
        assert_eq!(
            m.step(&x_next, &[Some(1.0)], 1.0, 1.0),
            restored.step(&x_next, &[Some(1.0)], 1.0, 1.0)
        );

        // Corrupt state: out-of-range child index fails sound() and validate_restored().
        let mut bad = restored.clone();
        bad.trees[0].nodes[0].left = 9999;
        assert!(!bad.sound());
        let bad_bytes = rmp_serde::to_vec_named(&bad).unwrap();
        assert!(
            rmp_serde::from_slice::<AmfClassifier>(&bad_bytes)
                .unwrap()
                .validate_restored()
                .is_err()
        );

        // Shrinking cap dynamically prunes trees cleanly and keeps sound().
        let tight = restored.cfg().min_state_bytes() + 4 * amf_clf_node_bytes(4, 2) * 4;
        restored.try_set_state_cap(Some(tight)).unwrap();
        assert!(restored.sound());
        assert!(restored.state_bytes() <= tight);

        // Non-finite and out-of-bound rows are refused without changing state.
        let before = restored.clone();
        let r1 = restored.step(&[f64::NAN, 0.0, 0.0, 0.0], &[Some(1.0)], 1.0, 1.0);
        assert!(r1.pred.iter().all(|v| v.is_nan()));
        let r2 = restored.step(&[INPUT_BOUND * 2.0, 0.0, 0.0, 0.0], &[Some(1.0)], 1.0, 1.0);
        assert!(r2.pred.iter().all(|v| v.is_nan()));
        let r3 = restored.step(&[0.5, 0.5, 0.5, 0.5], &[Some(1.0)], -1.0, 1.0);
        assert!(r3.pred.iter().all(|v| v.is_nan()));
        assert_eq!(restored, before);
    }

    #[test]
    fn exact_ctw_weights_and_probabilities_on_single_tree() {
        // Verify exact Mourtada et al. Eq. (5) prequential log-loss (without
        // river's pre-increment bug) and exact CTW log_weight_tree recursion.
        let cfg = AmfClassifierCfg {
            n_features: 1,
            n_classes: 2,
            n_estimators: 1,
            step: 1.0,
            use_aggregation: true,
            dirichlet: 0.5,
            split_pure: false,
            seed: 0,
            ..Default::default()
        };
        let mut m = AmfClassifier::new(cfg).unwrap();
        // Step 0: (x=0.0, y=0) -> root empty before step, w stays 0.0.
        m.step(&[0.0], &[Some(0.0)], 1.0, 1.0);
        assert_eq!(m.trees[0].nodes.len(), 1);
        assert_eq!(m.trees[0].nodes[0].log_weight, 0.0);
        // Step 1: (x=2.0, y=0) -> pure root does NOT split (split_pure=false);
        // prequential prob before step 1 is (1 + 0.5)/(1 + 1.0) = 0.75.
        m.step(&[2.0], &[Some(0.0)], 1.0, 1.0);
        assert_eq!(m.trees[0].nodes.len(), 1);
        let want_w1 = libm::log(1.5 / 2.0);
        assert!((m.trees[0].nodes[0].log_weight - want_w1).abs() < 1e-14);
        // Step 2: (x=1.0, y=1) -> inside [0, 2], eta=0, no split;
        // prequential prob before step 2 is (0 + 0.5)/(2 + 1.0) = 1/6.
        m.step(&[1.0], &[Some(1.0)], 1.0, 1.0);
        let want_w2 = want_w1 + libm::log(0.5 / 3.0);
        assert!((m.trees[0].nodes[0].log_weight - want_w2).abs() < 1e-14);
        // Step 3: (x=3.0, y=1) -> impure root, eta=1.0 -> MUST split into 3 nodes!
        m.step(&[3.0], &[Some(1.0)], 1.0, 1.0);
        assert_eq!(m.trees[0].nodes.len(), 3);
        let root = &m.trees[0].nodes[0];
        let left = &m.trees[0].nodes[root.left as usize];
        let right = &m.trees[0].nodes[root.right as usize];
        // The CTW recursion written out, not the module's `log_avg_exp`:
        // ln(½e^w + ½e^(lwt_L + lwt_R)), every term of moderate size here.
        let want_lwt = (0.5 * root.log_weight.exp()
            + 0.5 * (left.log_weight_tree + right.log_weight_tree).exp())
        .ln();
        assert!((root.log_weight_tree - want_lwt).abs() < 1e-14);
        // The root's own weight at the split, from the closed form: the three
        // prequential probabilities 3/4, 1/6 and, before row 3, (1 + ½)/(3 +
        // 1) = 3/8 (Mourtada et al. Eq. 5).
        let want_root = (0.75f64 * (1.0 / 6.0) * 0.375).ln();
        assert!(
            (root.log_weight - want_root).abs() < 1e-14,
            "{}",
            root.log_weight
        );

        // Verify top-down prediction equals exact closed-form 2-pruning mixture:
        // (0.5 * exp(w_root) * p_root + 0.5 * exp(lwt_L + lwt_R) * p_leaf) / exp(lwt_root).
        let xq = [2.9];
        let step_q = m.predict(&xq, 1.0);
        let leaf = if xq[0] <= root.threshold { left } else { right };
        let p_root_0 = (root.counts[0] + 0.5) / (root.w_sum + 1.0);
        let p_leaf_0 = (leaf.counts[0] + 0.5) / (leaf.w_sum + 1.0);
        let alpha = 0.5 * (root.log_weight - root.log_weight_tree).exp();
        let want_p0 = alpha * p_root_0 + (1.0 - alpha) * p_leaf_0;
        assert!((step_q.pred[1] - want_p0).abs() < 1e-14);
        assert!((step_q.pred[1] + step_q.pred[2] - 1.0).abs() < 1e-14);
    }
}
