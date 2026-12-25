//! `SgtClassifier`: Stochastic Gradient Tree online classifier (Gouk,
//! Pfahringer and Frank 2019) supporting binary log-loss (`n_classes == 2`,
//! single logit tree) and multi-class softmax cross-entropy (`n_classes > 2`,
//! one logit tree per class sharing the byte cap), with bounded dynamic
//! quantization observers, exact Chan-Pébay gradient/Hessian statistics,
//! one-sided `F_{1, n - 1}` tests, and Newton leaf updates. A constant factor
//! on the weights changes nothing ([`crate::sgt`], "Units").
//!
//! **Portability and contracts.** Sigmoid and softmax probabilities call
//! pure-Rust `libm::exp`, and a certain row's margin `libm::log`, because they compute per-row gradients and Hessians
//! that accumulate across rows and decide discrete tree splits and leaf
//! updates; probabilities, tree structures, and saved states are bit-identical
//! across macOS, Linux, and Windows. A zero-weight row predicts out-of-sample
//! and leaves all tree state untouched.

use serde::{Deserialize, Serialize};

use crate::clock_span::DEFAULT_STATE_BYTES;
use crate::model::{
    ModelState, OnlineModel, Reason, State, StateError, Step, all_usable, check_schema, usable,
};
use crate::sgt::{
    DEFAULT_MAX_DEPTH, SgtLoss, SgtTree, SgtTreeParams, sgt_obs_reserve, sgt_tree_struct_bytes,
    step_hessian, validate_sgt_common,
};

/// Packed model-level header bytes (`w_sum`, `labeled_weight`, settings).
const SGT_CLF_HEADER_BYTES: u64 = 48;

/// Configuration for [`SgtClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SgtClassifierCfg {
    /// Number of numeric features (`>= 1`).
    pub n_features: usize,
    /// Number of classes (`>= 2`; binary uses 1 logit tree, multi-class uses `C`
    /// softmax logit trees sharing `max_state_bytes`).
    pub n_classes: usize,
    /// Significance level of the one-sided `F_{1, n - 1}` test of a leaf's step,
    /// and of a split over the cuts scored, in `(0, 1)` (default `1e-7`).
    pub delta: f64,
    /// Rows at a leaf between split/update attempts, counted by Kish's
    /// `n = W^2 / W2` (`> 0`, finite; default `200.0`).
    pub grace_period: f64,
    /// Initial raw logit at the root leaf (finite; default `0.0`).
    pub init_pred: f64,
    /// Optional maximum tree depth (`None` = unbounded up to `u16::MAX`).
    pub max_depth: Option<usize>,
    /// L2 step regularization `lambda_value >= 0` in `-g_bar / (h_bar + lambda_value)`
    /// (default `0.1`).
    pub lambda_value: f64,
    /// Split penalty `gamma >= 0`: a split must lower a row's log-loss by more
    /// than `2 * gamma / n` (default `1.0`).
    pub gamma: f64,
    /// Initial dynamic quantization radius (`None` = adaptive per-feature
    /// root sizing; `Some(r)` with finite `r > 0` fixes the initial root bin
    /// width).
    #[serde(default)]
    pub radius: Option<f64>,
    /// Share of feature standard deviation used to adapt child quantization
    /// radii (`>= 0`, finite; `0.0` keeps `radius` fixed; default `0.25`).
    pub std_prop: f64,
    /// Maximum quantization bins per feature per active leaf (`>= 2`; default
    /// `32`).
    pub max_bins: usize,
    /// Minimum accumulated labeled weight before predicting (`>= 0`; default `0.0`).
    pub min_weight: f64,
    /// Per-group packed state cap in bytes (`None` = 256 KiB; at most the run's max_total_bytes).
    pub max_state_bytes: Option<u64>,
}

impl Default for SgtClassifierCfg {
    fn default() -> Self {
        Self {
            n_features: 1,
            n_classes: 2,
            delta: 1e-7,
            grace_period: 200.0,
            init_pred: 0.0,
            max_depth: None,
            lambda_value: 0.1,
            gamma: 1.0,
            radius: None,
            std_prop: 0.25,
            max_bins: 32,
            min_weight: 0.0,
            max_state_bytes: None,
        }
    }
}

impl SgtClassifierCfg {
    /// Number of underlying logit trees (`1` for binary, `n_classes` for multi-class).
    #[inline]
    pub fn n_trees(&self) -> usize {
        if self.n_classes <= 2 {
            1
        } else {
            self.n_classes
        }
    }

    /// Active per-group cap in bytes (`DEFAULT_STATE_BYTES` when unset).
    #[inline]
    pub fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(DEFAULT_STATE_BYTES)
    }

    /// Minimum bytes needed for one active root leaf per logit tree.
    pub fn min_state_bytes(&self) -> u64 {
        let per_tree = sgt_tree_struct_bytes(self.n_features, 1, 0).saturating_add(
            sgt_obs_reserve(self.n_features, self.max_bins, self.n_classes > 2),
        );
        SGT_CLF_HEADER_BYTES.saturating_add(per_tree.saturating_mul(self.n_trees() as u64))
    }

    #[inline]
    fn per_tree_budget(&self) -> u64 {
        self.cap().saturating_sub(SGT_CLF_HEADER_BYTES) / (self.n_trees() as u64)
    }

    #[inline]
    fn tree_params(&self) -> SgtTreeParams {
        SgtTreeParams {
            n_features: self.n_features,
            delta: self.delta,
            grace_period: self.grace_period,
            init_pred: Some(self.init_pred),
            loss: if self.n_classes == 2 {
                SgtLoss::Logistic
            } else {
                SgtLoss::Softmax
            },
            max_depth: self.max_depth.unwrap_or(DEFAULT_MAX_DEPTH),
            lambda_value: self.lambda_value,
            gamma: self.gamma,
            radius: self.radius,
            std_prop: self.std_prop,
            max_bins: self.max_bins,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let k_name = "sgt_classifier";
        let mut no = crate::Refusals::new();
        if self.n_classes < 2 {
            no.refuse(format!(
                "{k_name}: the model needs at least 2 classes, but it has {}. List 2 or more \
                 classes in classes.",
                self.n_classes
            ));
        }
        let min_b = if self.n_features > 0 && self.n_classes >= 2 && self.max_bins >= 2 {
            self.min_state_bytes()
        } else {
            0
        };
        validate_sgt_common(
            k_name,
            self.n_features,
            self.delta,
            self.grace_period,
            Some(self.init_pred),
            self.max_depth,
            self.lambda_value,
            self.gamma,
            self.radius,
            self.std_prop,
            self.max_bins,
            self.min_weight,
            self.max_state_bytes,
            min_b,
            self.cap(),
            &mut no,
        );
        no.finish()
    }
}

/// Numerically stable logistic sigmoid `1 / (1 + exp(-z))` via pure-Rust `libm`.
#[inline]
pub(super) fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        if z > 709.0 {
            1.0
        } else {
            1.0 / (1.0 + libm::exp(-z))
        }
    } else if z < -709.0 {
        0.0
    } else {
        let e = libm::exp(z);
        e / (1.0 + e)
    }
}

/// Numerically stable softmax over `logits` written into `probs` via `libm::exp`.
fn softmax_into(logits: &[f64], probs: &mut [f64]) {
    let mut mx = f64::NEG_INFINITY;
    for &z in logits {
        if z > mx {
            mx = z;
        }
    }
    let mut sum = 0.0;
    for (p, &z) in probs.iter_mut().zip(logits) {
        let d = z - mx;
        let e = if d < -745.0 { 0.0 } else { libm::exp(d) };
        *p = e;
        sum += e;
    }
    if sum > 0.0 && sum.is_finite() {
        for p in probs.iter_mut() {
            *p /= sum;
        }
    } else {
        let uni = 1.0 / (probs.len() as f64);
        probs.fill(uni);
    }
}

/// Each class's margin, `z_c - ln sum_{k != c} exp(z_k)`, which its softmax
/// probability is the sigmoid of. The largest score is left out of the others'
/// sum before the exponentials: subtracted after, it would leave no digit.
pub(super) fn margins(logits: &[f64]) -> Vec<f64> {
    let largest = |skip: usize| {
        (logits.iter().enumerate())
            .filter(|(c, _)| *c != skip)
            .fold(
                (0, f64::NEG_INFINITY),
                |m, (c, &z)| {
                    if z > m.1 { (c, z) } else { m }
                },
            )
    };
    let (top, z_top) = largest(logits.len());
    let (_, z_next) = largest(top);
    let others = logits.iter().enumerate().filter(|(c, _)| *c != top);
    // Both sums hold a term of 1: the next largest's, and the largest's.
    let next: f64 = others.map(|(_, z)| libm::exp(z - z_next)).sum();
    let all: f64 = logits.iter().map(|z| libm::exp(z - z_top)).sum();
    (logits.iter().enumerate())
        .map(|(c, &z)| match c == top {
            true => (z - z_next) - libm::log(next),
            false => (z - z_top) - libm::log(all - libm::exp(z - z_top)),
        })
        .collect()
}

/// Stochastic Gradient Tree online classifier (Gouk, Pfahringer and Frank 2019).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SgtClassifier {
    cfg: SgtClassifierCfg,
    w_sum: f64,
    labeled_weight: f64,
    trees: Vec<SgtTree>,
}

impl SgtClassifier {
    pub fn new(cfg: SgtClassifierCfg) -> Result<Self, String> {
        cfg.validate()?;
        let p = cfg.tree_params();
        let trees = (0..cfg.n_trees()).map(|_| SgtTree::new(p)).collect();
        Ok(Self {
            cfg,
            w_sum: 0.0,
            labeled_weight: 0.0,
            trees,
        })
    }

    pub fn cfg(&self) -> &SgtClassifierCfg {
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
    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    pub fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        out.push(self.labeled_weight);
        true
    }

    pub fn total_leaves(&self) -> usize {
        self.trees.iter().map(SgtTree::n_leaves).sum()
    }

    pub fn total_branches(&self) -> usize {
        self.trees.iter().map(SgtTree::n_branches).sum()
    }

    pub fn n_splits(&self) -> u64 {
        self.trees.iter().map(SgtTree::n_splits).sum()
    }

    pub fn n_node_updates(&self) -> u64 {
        self.trees.iter().map(SgtTree::n_node_updates).sum()
    }

    pub fn active_leaves(&self) -> usize {
        self.trees.iter().map(SgtTree::active_leaves).sum()
    }

    /// Current packed state bytes across all logit trees and active QO bins.
    pub fn state_bytes(&self) -> u64 {
        let tb = self.trees.iter().fold(0u64, |acc, t| {
            acc.saturating_add(t.state_bytes(self.cfg.n_features))
        });
        SGT_CLF_HEADER_BYTES.saturating_add(tb)
    }

    /// Worst-case packed bytes with every active leaf's QO bins filled to
    /// `max_bins` (`<= cfg.cap()`).
    pub fn reserved_bytes(&self) -> u64 {
        let tb = self.trees.iter().fold(0u64, |acc, t| {
            acc.saturating_add(t.reserved_bytes(self.cfg.tree_params()))
        });
        SGT_CLF_HEADER_BYTES.saturating_add(tb)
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
                "sgt_classifier",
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

    /// Update the per-group packed state cap and immediately deactivate excess
    /// active leaf observers if needed.
    fn apply_state_cap(&mut self, cap: Option<u64>) -> Result<(), String> {
        self.cfg.max_state_bytes = cap;
        let budget = self.cfg.per_tree_budget();
        let p = self.cfg.tree_params();
        for tree in &mut self.trees {
            tree.enforce_cap(p, budget);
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
        if self.trees.len() != self.cfg.n_trees() {
            return false;
        }
        let p = self.cfg.tree_params();
        if !self.trees.iter().all(|t| t.has_shape(p)) {
            return false;
        }
        self.reserved_bytes() <= self.cfg.cap()
    }

    /// Validate configuration and structural soundness of a deserialized state.
    pub fn validate_restored(self) -> Result<Self, StateError> {
        crate::model::check_cfg("sgt_classifier", self.cfg.validate())?;
        if !self.sound() {
            return Err(crate::model::damaged(
                "sgt_classifier",
                "its tree state has the wrong shape",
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

    fn compute_probs(&self, x: &[f64], probs: &mut [f64]) {
        let p = self.cfg.tree_params();
        if self.cfg.n_classes == 2 {
            let p1 = sigmoid(self.trees[0].predict_raw(x, p));
            probs[0] = 1.0 - p1;
            probs[1] = p1;
        } else {
            softmax_into(&self.logits(x), probs);
        }
    }

    /// Each tree's score of the row.
    fn logits(&self, x: &[f64]) -> Vec<f64> {
        let p = self.cfg.tree_params();
        self.trees.iter().map(|t| t.predict_raw(x, p)).collect()
    }

    /// The Hessian the row brings to each tree's step ([`step_hessian`]), from
    /// its probabilities.
    fn row_hessians(&self, x: &[f64], probs: &[f64]) -> Vec<f64> {
        let lambda = self.cfg.lambda_value;
        if self.cfg.n_classes == 2 {
            let h = probs[1] * (1.0 - probs[1]);
            let score = || self.trees[0].predict_raw(x, self.cfg.tree_params());
            return vec![step_hessian(h, score, lambda, 1.0)];
        }
        // The scores are read again only where a row needs its margin.
        let mut held: Option<Vec<f64>> = None;
        (probs.iter().enumerate())
            .map(|(c, &pc)| {
                let margin = || held.get_or_insert_with(|| margins(&self.logits(x)))[c];
                step_hessian(pc * (1.0 - pc), margin, lambda, 2.0)
            })
            .collect()
    }

    fn score_into(&self, x: &[f64], out: &mut Step, probs_out: Option<&mut Vec<f64>>) {
        let nc = self.cfg.n_classes;
        out.n_eff = self.w_sum;
        out.extra = None;
        out.withheld = Reason::None;
        out.target_n_eff.clear();
        out.target_n_eff.push(self.labeled_weight);
        out.pred.clear();

        let mut probs = vec![0.0; nc];
        self.compute_probs(x, &mut probs);
        if let Some(po) = probs_out {
            *po = probs.clone();
        }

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

        let mut best = 0usize;
        for c in 1..nc {
            if probs[c] > probs[best] {
                best = c;
            }
        }
        out.pred.resize(1 + nc, 0.0);
        out.pred[0] = best as f64;
        out.pred[1..].copy_from_slice(&probs);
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

    /// Out-of-sample prediction without mutating state.
    pub fn predict_into(&self, x: &[f64], d_clock: f64, out: &mut Step) {
        if x.len() != self.cfg.n_features || !all_usable(x) || !usable(d_clock) || d_clock < 0.0 {
            self.write_refused(out);
            return;
        }
        self.score_into(x, out, None);
    }

    /// Out-of-sample prediction followed by exact log-loss / softmax
    /// gradient-Hessian updates and statistical split/Newton-step evaluation.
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
        let mut probs = Vec::new();
        self.score_into(x, out, Some(&mut probs));
        if weight < f64::MIN_POSITIVE {
            return;
        }
        self.w_sum += weight;
        let Some(c) = self.parse_label(y) else {
            return;
        };
        self.labeled_weight += weight;

        let p = self.cfg.tree_params();
        let budget = self.cfg.per_tree_budget();
        let hessians = self.row_hessians(x, &probs);
        if self.cfg.n_classes == 2 {
            let g = probs[1] - (c as f64);
            self.trees[0].update_with_grad_hess(x, g, hessians[0], weight, p, budget);
        } else {
            for (ci, tree) in self.trees.iter_mut().enumerate() {
                let pc = probs[ci];
                let g = pc - if ci == c { 1.0 } else { 0.0 };
                tree.update_with_grad_hess(x, g, hessians[ci], weight, p, budget);
            }
        }
    }
}

impl OnlineModel for SgtClassifier {
    /// The nulls the read names ([`crate::OnlineModel::name_nulls`]): before
    /// any row is learned, its warm-up; after, a tree no labeled row has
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
        SgtClassifier::predict_into(self, x, d_clock, &mut out);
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
        SgtClassifier::target_n_eff_into(self, out)
    }

    /// The run's cap: the trees give up their leaves' bins to fit under a
    /// smaller one ([`SgtClassifier::try_set_state_cap`]). A cap their structure
    /// cannot fit under is set as it stands, and [`Self::held_state`] then
    /// has the load refused in the cap's words.
    fn set_state_cap(&mut self, cap: Option<u64>) {
        if self.try_set_state_cap(cap).is_err() {
            self.cfg.max_state_bytes = cap;
        }
    }

    /// The bytes the trees hold to their cap (their structure and a reserve
    /// for each active leaf's bins), and the cap: past it only after a load
    /// under a smaller cap, which is refused.
    fn held_state(&self) -> Option<(u64, u64)> {
        Some((self.reserved_bytes(), self.cfg.cap()))
    }

    /// The trees' packed bytes as their cap holds them.
    fn grown_bytes(&self) -> Option<u64> {
        Some(self.reserved_bytes())
    }

    fn state(&self) -> State {
        State::new(ModelState::SgtClassifier(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::SgtClassifier(m) => (**m).clone().validate_restored(),
            other => Err(StateError::WrongModel {
                expected: "sgt_classifier",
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
        let cfg = SgtClassifierCfg {
            n_features: 3,
            n_classes: 3,
            grace_period: 30.0,
            delta: 0.01,
            gamma: 0.5,
            ..Default::default()
        };
        let mut a = SgtClassifier::new(cfg.clone()).unwrap();
        let mut b = SgtClassifier::new(cfg).unwrap();
        let mut s = 0x1234_9876_u64;
        let mut next_u = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for i in 0..300 {
            let x = [
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
            ];
            let cls = if x[0] < -0.3 {
                0.0
            } else if x[1] < 0.2 {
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
            assert!(a.state_bytes() <= a.reserved_bytes());
            assert!(a.reserved_bytes() <= a.cfg().cap());
        }
        assert_eq!(a, b);
    }

    #[test]
    fn null_split_resets_grace_period_and_exact_derivatives_no_double_sigmoid() {
        // Verify river bug #8a (single sigmoid: g=-0.5, h=0.25 at logit=0, y=1)
        // and bug #8d (null updates fire every grace_period=20 rows, NOT 20, 60, 120).
        let cfg = SgtClassifierCfg {
            n_features: 2,
            n_classes: 2,
            grace_period: 20.0,
            delta: 0.05,
            max_depth: Some(0),
            lambda_value: 0.1,
            gamma: 1.0,
            ..Default::default()
        };
        let mut m = SgtClassifier::new(cfg).unwrap();
        // Feed 60 rows of class 1 on a constant feature -> must update at rows 20, 40, 60!
        for _ in 0..20 {
            m.step(&[1.0, 1.0], &[Some(1.0)], 1.0, 1.0);
        }
        assert_eq!(m.n_node_updates(), 1);
        // After row 20: exact Newton step = -(-0.5) / (0.25 + 0.1) = 0.5 / 0.35 = 10/7.
        let p_after_20 = m.predict(&[1.0, 1.0], 1.0).pred[2];
        let want_p20 = sigmoid(0.5 / 0.35);
        assert!(
            (p_after_20 - want_p20).abs() < 1e-13,
            "got {p_after_20}, expected exact single-sigmoid Newton step {want_p20}"
        );
        for _ in 0..20 {
            m.step(&[1.0, 1.0], &[Some(1.0)], 1.0, 1.0);
        }
        assert_eq!(
            m.n_node_updates(),
            2,
            "second update must fire at row 40, not row 60"
        );
        for _ in 0..20 {
            m.step(&[1.0, 1.0], &[Some(1.0)], 1.0, 1.0);
        }
        assert_eq!(m.n_node_updates(), 3);
    }

    #[test]
    fn roundtrip_corruption_and_extreme_inputs() {
        let cfg = SgtClassifierCfg {
            n_features: 3,
            n_classes: 2,
            grace_period: 25.0,
            delta: 0.01,
            gamma: 0.2,
            ..Default::default()
        };
        let mut m = SgtClassifier::new(cfg).unwrap();
        let mut s = 0x5555_u64;
        let mut next_u = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for _ in 0..200 {
            let x = [next_u() * 2.0 - 1.0, next_u() * 2.0 - 1.0, 0.0];
            let y = if x[0] > 0.0 { 1.0 } else { 0.0 };
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        assert!(m.n_splits() > 0);
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let mut restored = rmp_serde::from_slice::<SgtClassifier>(&bytes)
            .unwrap()
            .validate_restored()
            .unwrap();
        assert_eq!(m, restored);
        assert!(restored.sound());
        assert_eq!(
            m.step(&[0.5, -0.5, 0.0], &[Some(1.0)], 1.0, 1.0),
            restored.step(&[0.5, -0.5, 0.0], &[Some(1.0)], 1.0, 1.0)
        );

        let mut bad = restored.clone();
        bad.w_sum = -1.0;
        assert!(!bad.sound());
        let bad_bytes = rmp_serde::to_vec_named(&bad).unwrap();
        assert!(
            rmp_serde::from_slice::<SgtClassifier>(&bad_bytes)
                .unwrap()
                .validate_restored()
                .is_err()
        );

        let before = restored.clone();
        let r1 = restored.step(&[f64::NAN, 0.0, 0.0], &[Some(1.0)], 1.0, 1.0);
        assert!(r1.pred.iter().all(|v| v.is_nan()));
        let r2 = restored.step(&[INPUT_BOUND * 2.0, 0.0, 0.0], &[Some(1.0)], 1.0, 1.0);
        assert!(r2.pred.iter().all(|v| v.is_nan()));
        assert_eq!(restored, before);
    }

    #[test]
    fn tight_memory_cap_holds_under_growth_and_shrink() {
        for n_classes in [2usize, 3usize] {
            let base = SgtClassifierCfg {
                n_features: 4,
                n_classes,
                grace_period: 15.0,
                delta: 0.05,
                gamma: 0.05,
                max_bins: 16,
                ..Default::default()
            };
            let min_b = base.min_state_bytes();
            let mut too_small = base.clone();
            too_small.max_state_bytes = Some(min_b.saturating_sub(1));
            assert!(SgtClassifier::new(too_small).is_err());

            let tight_cap = min_b + 8_192;
            let mut cfg = base;
            cfg.max_state_bytes = Some(tight_cap);
            let mut m = SgtClassifier::new(cfg).unwrap();

            let mut s = 0x5370_C1AF_u64 ^ (n_classes as u64);
            let mut next_u = || {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((s >> 11) as f64) / ((1u64 << 53) as f64)
            };
            for _ in 0..800 {
                let x = [
                    next_u() * 2.0 - 1.0,
                    next_u() * 2.0 - 1.0,
                    next_u() * 2.0 - 1.0,
                    next_u() * 2.0 - 1.0,
                ];
                let y = if n_classes == 2 {
                    if x[0] * x[1] + 0.5 * x[2] > 0.0 {
                        1.0
                    } else {
                        0.0
                    }
                } else if x[0] + x[1] < -0.4 {
                    0.0
                } else if x[2] - x[3] > 0.2 {
                    1.0
                } else {
                    2.0
                };
                m.step(&x, &[Some(y)], 1.0, 1.0);
                assert!(m.state_bytes() <= m.reserved_bytes());
                assert!(m.reserved_bytes() <= tight_cap);
            }
            assert!(m.n_splits() > 0, "n_classes={n_classes} should split");
            assert!(m.sound());

            m.try_set_state_cap(Some(min_b)).unwrap();
            assert!(m.state_bytes() <= m.reserved_bytes());
            assert!(m.reserved_bytes() <= min_b);
            assert!(m.sound());
        }
    }
}
