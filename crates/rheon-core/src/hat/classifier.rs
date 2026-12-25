//! `HatClassifier`: Hoeffding Adaptive Tree classifier (Bifet and Gavaldà 2009)
//! with per-node ADWIN error monitoring (`AdwinRange::Fixed(1.0)`), alternate
//! subtrees grown in parallel when a branch detects increasing error,
//! statistical swap-in or pruning once both subtrees pass
//! `drift_window_threshold`, dead-subtree compaction, and an exact per-group
//! packed byte cap.
//!
//! Each internal branch owns its optional alternate subtree directly: splits
//! inside an alternate subtree attach to that alternate subtree rather than
//! overwriting the main branch, and prediction combines all reached main and
//! alternate leaves inversely weighted by squared error. When an alternate
//! subtree swaps in or is pruned, unreachable branches and leaves are compacted
//! at the end of the row so memory stays strictly bounded across repeated
//! concept drifts.
//!
//! **Portability and contracts.** All transcendentals (`exp`, `log`, `log2`,
//! plus `erf` inside `GaussianObs`) call pure-Rust `libm` so discrete split
//! decisions, switch bounds, bootstrap weights, probabilities, and saved
//! states are bit-identical across macOS, Linux, and Windows. A zero-weight row
//! predicts out-of-sample and leaves every node, detector, and Philox counter
//! untouched.

use serde::{Deserialize, Serialize};

use crate::clock_span::{DEFAULT_STATE_BYTES, check_max_state_bytes};
use crate::drift::{Adwin, AdwinRange};
use crate::hat::{DEFAULT_HAT_ADWIN_MAX_WIDTH, hat_adwin_bytes, hat_adwin_cfg, validate_hat_drift};
use crate::hoeffding_tree_classifier::observer::{GAUSSIAN_OBS_BYTES, GaussianObs, split_merit};
use crate::hoeffding_tree_classifier::{LeafPrediction, SplitCriterion, repeated_weights};
use crate::hoeffding_tree_regressor::ceil_rows;
use crate::hoeffding_tree_regressor::qo::{KISH_SCHEDULE_SLACK, incremental_kish_n, kish_n};
use crate::model::{
    Extra, ModelState, OnlineModel, Reason, State, StateError, Step, all_usable, check_min_weight,
    check_schema, usable,
};
use crate::philox::{DrawStream, LANE_HAT_BOOTSTRAP};

/// Packed header bytes (fixed tree counters and settings metadata).
const HAT_CLF_HEADER_BYTES: u64 = 72;
/// Packed branch bytes excluding its ADWIN detector (`feature: u32`,
/// `threshold: f64`, `left/right/alternate`, `depth`, `err_n`, `err_sum`).
const HAT_CLF_BRANCH_FIXED_BYTES: u64 = 48;
/// Packed leaf bytes excluding class counts, observers, and ADWIN detector
/// (`last`, `last_w2`, `mc`, `nb`, `err_n`, `err_sum`, `depth`, `flags`).
const HAT_CLF_LEAF_FIXED_BYTES: u64 = 51;
/// Packed bytes of one class's squared-weight sum at an active leaf.
const HAT_CLF_W2_BYTES: u64 = 8;
/// Default effective depth ceiling when `max_depth` is `None`.
const DEFAULT_MAX_DEPTH: usize = u16::MAX as usize;

/// Configuration for [`HatClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HatClassifierCfg {
    /// Number of numeric features (`>= 1`).
    pub n_features: usize,
    /// Number of classes (`>= 2`; must be `2` for [`SplitCriterion::Hellinger`]).
    pub n_classes: usize,
    /// Learned weight at a leaf between split attempts (`> 0`, finite; default `200.0`).
    pub grace_period: f64,
    /// Hoeffding bound error probability in `(0, 1)` (default `1e-7`).
    pub delta: f64,
    /// Tie-breaking threshold `tau >= 0`, finite (default `0.05`).
    pub tau: f64,
    /// Criterion scoring candidate splits (default [`SplitCriterion::InfoGain`]).
    pub split_criterion: SplitCriterion,
    /// Leaf predictor (default [`LeafPrediction::NaiveBayesAdaptive`]).
    pub leaf_prediction: LeafPrediction,
    /// Minimum leaf weight before naive Bayes activates (`>= 0`; default `0.0`).
    pub nb_threshold: f64,
    /// Candidate thresholds evaluated per feature (`>= 1`; default `10`).
    pub n_splits: usize,
    /// Minimum weight fraction on each side of a candidate split in `[0, 0.5)` (default `0.01`).
    pub min_branch_fraction: f64,
    /// Skip a split attempt while the leaf's majority class share exceeds this, in `(0, 1]`
    /// (default `0.99`); the leaf stays eligible and tries again after its next grace period.
    pub max_share_to_split: f64,
    /// Include the null split (merit `0.0`) as a pre-pruning competitor (default `true`).
    pub merit_preprune: bool,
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
    /// Significance level in `(0, 1)` for alternate-subtree swap/prune tests
    /// (default `0.05`).
    pub switch_significance: f64,
    /// Minimum accumulated labeled weight before predicting (`>= 0`; default `0.0`).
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

impl Default for HatClassifierCfg {
    fn default() -> Self {
        Self {
            emit_n_replaced: false,
            n_features: 1,
            n_classes: 2,
            grace_period: 200.0,
            delta: 1e-7,
            tau: 0.05,
            split_criterion: SplitCriterion::InfoGain,
            leaf_prediction: LeafPrediction::NaiveBayesAdaptive,
            nb_threshold: 0.0,
            n_splits: 10,
            min_branch_fraction: 0.01,
            max_share_to_split: 0.99,
            merit_preprune: true,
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

/// Packed structural bytes of a [`HatClassifier`] tree (including per-node
/// worst-case ADWIN detector reserves, excluding active leaf observers).
pub fn hat_clf_struct_bytes(
    n_classes: usize,
    n_leaves: usize,
    n_branches: usize,
    adwin_max_width: u64,
) -> u64 {
    let c = n_classes as u64;
    let l = n_leaves as u64;
    let b = n_branches as u64;
    let det = hat_adwin_bytes(adwin_max_width, false);
    let branch_bytes = HAT_CLF_BRANCH_FIXED_BYTES.saturating_add(det);
    let leaf_bytes = HAT_CLF_LEAF_FIXED_BYTES
        .saturating_add(8u64.saturating_mul(c))
        .saturating_add(det);
    HAT_CLF_HEADER_BYTES
        .saturating_add(branch_bytes.saturating_mul(b))
        .saturating_add(leaf_bytes.saturating_mul(l))
}

/// Packed observer reserve for one active [`HatClassifier`] leaf (`40 * k * C + 8 * C`).
pub fn hat_clf_obs_reserve(n_features: usize, n_classes: usize) -> u64 {
    GAUSSIAN_OBS_BYTES
        .saturating_mul(n_features as u64)
        .saturating_mul(n_classes as u64)
        .saturating_add(HAT_CLF_W2_BYTES.saturating_mul(n_classes as u64))
}

impl HatClassifierCfg {
    /// Active per-group cap in bytes (`DEFAULT_STATE_BYTES` when unset).
    pub fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(DEFAULT_STATE_BYTES)
    }

    /// Minimum bytes needed for a single active root leaf with observers and
    /// its ADWIN detector.
    pub fn min_state_bytes(&self) -> u64 {
        hat_clf_struct_bytes(self.n_classes, 1, 0, self.adwin_max_width)
            .saturating_add(hat_clf_obs_reserve(self.n_features, self.n_classes))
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
        hat_adwin_cfg(
            self.adwin_delta,
            self.adwin_max_width,
            AdwinRange::Fixed(1.0),
        )
    }

    #[inline]
    fn new_adwin(&self) -> Adwin {
        Adwin::new(self.adwin_cfg())
    }

    pub fn validate(&self) -> Result<(), String> {
        let k_name = "hat_classifier";
        let mut no = crate::Refusals::new();
        if self.n_features == 0 {
            no.refuse(format!(
                "{k_name}: the model needs at least one feature, but it has none. Name at least \
                 one column in features."
            ));
        }
        if self.n_classes < 2 {
            no.refuse(format!(
                "{k_name}: the model needs at least 2 classes, but it has {}. List 2 or more \
                 classes in classes.",
                self.n_classes
            ));
        }
        if self.split_criterion == SplitCriterion::Hellinger && self.n_classes != 2 {
            no.refuse(format!(
                "{k_name}: split_criterion = \"hellinger\" is defined for 2 classes, but classes \
                 lists {}. Use \"info_gain\" or \"gini\" for multi-class labels.",
                self.n_classes
            ));
        }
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
        if !(self.nb_threshold.is_finite() && self.nb_threshold >= 0.0) {
            no.refuse(format!(
                "{k_name}: nb_threshold must be finite and at least 0, but it is {}. Set \
                 nb_threshold to the leaf weight needed before naive Bayes predicts.",
                self.nb_threshold
            ));
        }
        if self.n_splits == 0 {
            no.refuse(format!(
                "{k_name}: n_splits must be at least 1, but it is 0. Set n_splits to the \
                 number of candidate thresholds per feature."
            ));
        }
        if !(self.min_branch_fraction.is_finite()
            && self.min_branch_fraction >= 0.0
            && self.min_branch_fraction < 0.5)
        {
            no.refuse(format!(
                "{k_name}: min_branch_fraction must be finite, at least 0 and below 0.5, but it \
                 is {}. Set min_branch_fraction to the minimum share of weight each child must \
                 receive.",
                self.min_branch_fraction
            ));
        }
        if !(self.max_share_to_split.is_finite()
            && self.max_share_to_split > 0.0
            && self.max_share_to_split <= 1.0)
        {
            no.refuse(format!(
                "{k_name}: max_share_to_split must be finite, above 0 and at most 1, but it is \
                 {}. Set max_share_to_split to the majority-class share above which a leaf stops \
                 splitting.",
                self.max_share_to_split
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
        if self.n_features >= 1 && self.n_classes >= 2 && self.max_state_bytes != Some(0) {
            let need = self.min_state_bytes();
            let cap = self.cap();
            if need > cap {
                no.refuse(format!(
                    "{k_name}: one active leaf with {} features and {} classes needs {need} \
                     bytes, past {cap_w}. {raise_w} or use fewer features or classes.",
                    self.n_features,
                    self.n_classes,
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
struct HatClfBranch {
    feature: u32,
    threshold: f64,
    depth: u16,
    left: NodeRef,
    right: NodeRef,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    alternate: Option<NodeRef>,
    drift_detector: Adwin,
    err_n: u64,
    err_sum: f64,
}

impl HatClfBranch {
    #[inline]
    fn err_mean(&self) -> f64 {
        if self.err_n > 0 {
            (self.err_sum / (self.err_n as f64)).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    #[inline]
    fn reset_error(&mut self) {
        self.err_n = 0;
        self.err_sum = 0.0;
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct HatClfLeaf {
    counts: Vec<f64>,
    last_split_attempt: f64,
    mc_correct: f64,
    nb_correct: f64,
    depth: u16,
    active: bool,
    capped: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    obs: Option<Vec<GaussianObs>>,
    /// Per-class sum of squared weights seen by `obs` (Kish's `W2`; `len == n_classes`
    /// while `obs` lives, empty otherwise).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    w2: Vec<f64>,
    drift_detector: Adwin,
    err_n: u64,
    err_sum: f64,
    #[serde(
        default,
        skip_serializing_if = "crate::hoeffding_tree_regressor::qo::is_zero"
    )]
    last_split_attempt_w2: f64,
}

impl HatClfLeaf {
    fn new(depth: u16, counts: Vec<f64>, drift_detector: Adwin, merit_preprune: bool) -> Self {
        let last = if merit_preprune {
            0.0
        } else {
            sum_slice(&counts)
        };
        Self {
            counts,
            last_split_attempt: last,
            mc_correct: 0.0,
            nb_correct: 0.0,
            depth,
            active: true,
            capped: false,
            obs: None,
            w2: Vec::new(),
            drift_detector,
            err_n: 0,
            err_sum: 0.0,
            last_split_attempt_w2: 0.0,
        }
    }

    #[inline]
    fn drop_obs(&mut self) {
        self.obs = None;
        self.w2.clear();
    }

    #[inline]
    fn w2_of(&self, c: usize, o_n: f64, merit_preprune: bool) -> f64 {
        if merit_preprune {
            self.w2.get(c).copied().unwrap_or(o_n)
        } else {
            o_n
        }
    }

    #[inline]
    fn obs_w_w2(&self, nc: usize) -> (f64, f64) {
        match self.obs.as_deref() {
            Some(obs) if obs.len() >= nc && self.w2.len() == nc => {
                let w: f64 = obs[..nc].iter().map(|o| o.n).sum();
                let w2 = sum_slice(&self.w2);
                (w, w2)
            }
            _ => (0.0, 0.0),
        }
    }

    #[inline]
    fn obs_kish_n(&self, nc: usize) -> f64 {
        let (w, w2) = self.obs_w_w2(nc);
        kish_n(w, w2)
    }

    #[inline]
    fn total(&self) -> f64 {
        sum_slice(&self.counts)
    }

    #[inline]
    fn max_count(&self) -> f64 {
        let mut mx = 0.0;
        for &c in &self.counts {
            if c > mx {
                mx = c;
            }
        }
        mx
    }

    #[inline]
    fn promise(&self) -> f64 {
        (self.total() - self.max_count()).max(0.0)
    }

    #[inline]
    fn err_mean(&self) -> f64 {
        if self.err_n > 0 {
            (self.err_sum / (self.err_n as f64)).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    #[inline]
    fn reset_error(&mut self) {
        self.err_n = 0;
        self.err_sum = 0.0;
    }

    /// Inverse-squared-error vote weight (monotone decreasing in error,
    /// avoiding zero-error inversion).
    #[inline]
    fn vote_weight(&self) -> f64 {
        if self.err_n == 0 {
            1.0
        } else {
            let e = self.err_mean().clamp(1e-2, 1.0);
            1.0 / (e * e)
        }
    }
}

struct SplitCand {
    merit: f64,
    feature: usize,
    threshold: f64,
    left: Vec<f64>,
    right: Vec<f64>,
}

/// Hoeffding Adaptive Tree online classifier (Bifet and Gavaldà 2009).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HatClassifier {
    cfg: HatClassifierCfg,
    root: NodeRef,
    branches: Vec<HatClfBranch>,
    leaves: Vec<HatClfLeaf>,
    w_sum: f64,
    labeled_weight: f64,
    rows_learned: u64,
    bootstrap_seq: u64,
    n_alternate_trees: u64,
    n_switch_alternate_trees: u64,
    n_pruned_alternate_trees: u64,
}

impl HatClassifier {
    pub fn new(cfg: HatClassifierCfg) -> Result<Self, String> {
        cfg.validate()?;
        let root_leaf = HatClfLeaf::new(
            0,
            vec![0.0; cfg.n_classes],
            cfg.new_adwin(),
            cfg.merit_preprune,
        );
        Ok(Self {
            cfg,
            root: NodeRef::Leaf(0),
            branches: Vec::new(),
            leaves: vec![root_leaf],
            w_sum: 0.0,
            labeled_weight: 0.0,
            rows_learned: 0,
            bootstrap_seq: 0,
            n_alternate_trees: 0,
            n_switch_alternate_trees: 0,
            n_pruned_alternate_trees: 0,
        })
    }

    pub fn cfg(&self) -> &HatClassifierCfg {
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
            == HatClassifierCfg {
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

    #[inline]
    pub fn n_leaves(&self) -> usize {
        self.leaves.len()
    }

    #[inline]
    pub fn n_branches(&self) -> usize {
        self.branches.len()
    }

    #[inline]
    pub fn n_active_leaves(&self) -> usize {
        self.leaves.iter().filter(|l| l.active).count()
    }

    #[inline]
    pub fn n_alternate_trees(&self) -> u64 {
        self.n_alternate_trees
    }

    /// `emit_n_replaced`'s extra: the subtrees replaced by their alternates before the row, from the
    /// state as the row finds it (pre-target).
    fn counts_extra(&self) -> Option<Extra> {
        self.cfg.emit_n_replaced.then(|| Extra::Counts {
            counts: vec![self.n_switch_alternate_trees as f64],
        })
    }

    #[inline]
    pub fn n_switch_alternate_trees(&self) -> u64 {
        self.n_switch_alternate_trees
    }

    #[inline]
    pub fn n_pruned_alternate_trees(&self) -> u64 {
        self.n_pruned_alternate_trees
    }

    /// Number of currently active alternate subtrees attached to live branches.
    pub fn n_live_alternate_trees(&self) -> usize {
        self.branches
            .iter()
            .filter(|b| b.alternate.is_some())
            .count()
    }

    pub fn state_bytes(&self) -> u64 {
        let obs_b = hat_clf_obs_reserve(self.cfg.n_features, self.cfg.n_classes);
        let held = self.leaves.iter().filter(|l| l.obs.is_some()).count() as u64;
        hat_clf_struct_bytes(
            self.cfg.n_classes,
            self.leaves.len(),
            self.branches.len(),
            self.cfg.adwin_max_width,
        )
        .saturating_add(held.saturating_mul(obs_b))
    }

    pub fn reserved_bytes(&self) -> u64 {
        let obs_b = hat_clf_obs_reserve(self.cfg.n_features, self.cfg.n_classes);
        let active = self.leaves.iter().filter(|l| l.active).count() as u64;
        hat_clf_struct_bytes(
            self.cfg.n_classes,
            self.leaves.len(),
            self.branches.len(),
            self.cfg.adwin_max_width,
        )
        .saturating_add(active.saturating_mul(obs_b))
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
                "hat_classifier",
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
        self.enforce_cap();
        Ok(())
    }

    pub fn sound(&self) -> bool {
        if self.cfg.validate().is_err() {
            return false;
        }
        let adwin_cfg = self.cfg.adwin_cfg();
        if !(self.w_sum.is_finite()
            && self.w_sum >= 0.0
            && self.labeled_weight.is_finite()
            && self.labeled_weight >= 0.0)
        {
            return false;
        }
        let n_leaves = self.leaves.len();
        let n_branches = self.branches.len();
        if n_leaves == 0 {
            return false;
        }
        let k = self.cfg.n_features;
        let nc = self.cfg.n_classes;
        let max_d = self.cfg.effective_max_depth();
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
                        || !b.drift_detector.fits(&adwin_cfg)
                        || !(b.err_sum.is_finite()
                            && b.err_sum >= 0.0
                            && b.err_sum <= b.err_n as f64)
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
                    let lf = &self.leaves[i];
                    if lf.depth as usize != depth {
                        return false;
                    }
                }
            }
        }
        if !seen_branch.iter().all(|&s| s) || !seen_leaf.iter().all(|&s| s) {
            return false;
        }
        for lf in &self.leaves {
            if lf.counts.len() != nc
                || !lf.counts.iter().all(|c| c.is_finite() && *c >= 0.0)
                || !(lf.last_split_attempt.is_finite() && lf.last_split_attempt >= 0.0)
                || !(lf.last_split_attempt_w2.is_finite() && lf.last_split_attempt_w2 >= 0.0)
                || !(lf.mc_correct.is_finite() && lf.mc_correct >= 0.0)
                || !(lf.nb_correct.is_finite() && lf.nb_correct >= 0.0)
                || (lf.active && lf.capped)
                || !lf.drift_detector.sound()
                || !lf.drift_detector.fits(&adwin_cfg)
                || !(lf.err_sum.is_finite() && lf.err_sum >= 0.0 && lf.err_sum <= lf.err_n as f64)
            {
                return false;
            }
            if !lf.active && lf.obs.is_some() {
                return false;
            }
            if let Some(obs) = &lf.obs
                && (obs.len() != k * nc
                    || !obs.iter().all(GaussianObs::is_valid)
                    || lf.w2.len() != nc
                    || !(0..nc).all(|c| {
                        let (w, w2) = (obs[c].n, lf.w2[c]);
                        w2.is_finite() && if w > 0.0 { w2 > 0.0 } else { w2 == 0.0 }
                    }))
            {
                return false;
            }
            if lf.obs.is_none() && !lf.w2.is_empty() {
                return false;
            }
        }
        self.reserved_bytes() <= self.cfg.cap()
    }

    pub fn validate_restored(self) -> Result<Self, StateError> {
        crate::model::check_cfg("hat_classifier", self.cfg.validate())?;
        if !self.sound() {
            return Err(crate::model::damaged(
                "hat_classifier",
                "its tree state has the wrong shape",
            ));
        }
        Ok(self)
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
    fn node_err(&self, node: NodeRef) -> (u64, f64) {
        match node {
            NodeRef::Branch(bi) => {
                let b = &self.branches[bi as usize];
                (b.err_n, b.err_mean())
            }
            NodeRef::Leaf(li) => {
                let l = &self.leaves[li as usize];
                (l.err_n, l.err_mean())
            }
        }
    }

    /// Walk strictly down the main path (`left`/`right`) from `start` to a leaf,
    /// ignoring alternate subtrees.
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

    /// Flat recursive collection of all leaves reached by `x` along the main
    /// path and all live alternate subtrees encountered along the path.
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

    #[inline]
    fn reaches_nb_threshold(&self, leaf: &HatClfLeaf) -> bool {
        if self.cfg.merit_preprune {
            leaf.obs_kish_n(self.cfg.n_classes) >= self.cfg.nb_threshold
        } else {
            leaf.total() >= self.cfg.nb_threshold
        }
    }

    #[inline]
    fn use_nb(&self, leaf: &HatClfLeaf) -> bool {
        if !leaf.active || leaf.obs.is_none() || !self.reaches_nb_threshold(leaf) {
            return false;
        }
        match self.cfg.leaf_prediction {
            LeafPrediction::MajorityClass => false,
            LeafPrediction::NaiveBayes => true,
            LeafPrediction::NaiveBayesAdaptive => leaf.nb_correct >= leaf.mc_correct,
        }
    }

    #[inline]
    fn nb_scores_feature(
        leaf: &HatClfLeaf,
        obs: &[GaussianObs],
        nc: usize,
        f: usize,
        merit_preprune: bool,
    ) -> bool {
        (0..nc).all(|cc| {
            leaf.counts[cc] <= 0.0 || {
                let o = &obs[f * nc + cc];
                o.var_w2(leaf.w2_of(cc, o.n, merit_preprune)) > 0.0
            }
        })
    }

    fn nb_log_score(&self, leaf: &HatClfLeaf, x: &[f64], c: usize, tot: f64) -> f64 {
        let (nc, k) = (self.cfg.n_classes, self.cfg.n_features);
        let preprune = self.cfg.merit_preprune;
        let mut v = libm::log(leaf.counts[c] / tot);
        if let Some(obs) = leaf.obs.as_deref() {
            for (f, &xf) in x.iter().enumerate().take(k) {
                let o = &obs[f * nc + c];
                let w2 = leaf.w2_of(c, o.n, preprune);
                if preprune {
                    if Self::nb_scores_feature(leaf, obs, nc, f, true) {
                        v += o.log_pdf_w2(xf, w2);
                    }
                } else if o.var_w2(w2) > 0.0 {
                    v += o.log_pdf_w2(xf, w2);
                }
            }
        }
        v
    }

    #[cold]
    #[inline(never)]
    fn nb_log_score_finite_terms(&self, leaf: &HatClfLeaf, x: &[f64], c: usize, tot: f64) -> f64 {
        let (nc, k) = (self.cfg.n_classes, self.cfg.n_features);
        let mut v = libm::log(leaf.counts[c] / tot);
        if let Some(obs) = leaf.obs.as_deref() {
            for (f, &xf) in x.iter().enumerate().take(k) {
                if Self::nb_scores_feature(leaf, obs, nc, f, true)
                    && (0..nc).any(|cc| {
                        leaf.counts[cc] > 0.0 && {
                            let oc = &obs[f * nc + cc];
                            oc.log_pdf_w2(xf, leaf.w2_of(cc, oc.n, true)).is_finite()
                        }
                    })
                {
                    let o = &obs[f * nc + c];
                    v += o.log_pdf_w2(xf, leaf.w2_of(c, o.n, true));
                }
            }
        }
        v
    }

    fn nb_class(&self, leaf: &HatClfLeaf, x: &[f64]) -> Option<usize> {
        let nc = self.cfg.n_classes;
        let tot = leaf.total();
        if tot <= 0.0 || leaf.obs.is_none() || !self.reaches_nb_threshold(leaf) {
            return None;
        }
        let mut best: Option<usize> = None;
        let mut best_v = f64::NEG_INFINITY;
        for c in 0..nc {
            if leaf.counts[c] <= 0.0 {
                continue;
            }
            let v = self.nb_log_score(leaf, x, c, tot);
            if v > best_v {
                best_v = v;
                best = Some(c);
            }
        }
        if best.is_none() && self.cfg.merit_preprune {
            for c in 0..nc {
                if leaf.counts[c] <= 0.0 {
                    continue;
                }
                let v = self.nb_log_score_finite_terms(leaf, x, c, tot);
                if v > best_v {
                    best_v = v;
                    best = Some(c);
                }
            }
        }
        best
    }

    fn leaf_proba_into(&self, leaf: &HatClfLeaf, x: &[f64], probs: &mut [f64]) -> Option<usize> {
        let nc = self.cfg.n_classes;
        let tot = leaf.total();
        if tot <= 0.0 {
            return None;
        }
        if self.use_nb(leaf) {
            let mut best = 0usize;
            let mut mx = f64::NEG_INFINITY;
            for (c, slot) in probs.iter_mut().enumerate().take(nc) {
                if leaf.counts[c] <= 0.0 {
                    *slot = f64::NEG_INFINITY;
                    continue;
                }
                let v = self.nb_log_score(leaf, x, c, tot);
                *slot = v;
                if v > mx {
                    mx = v;
                    best = c;
                }
            }
            if !mx.is_finite() && self.cfg.merit_preprune {
                best = 0;
                mx = f64::NEG_INFINITY;
                for (c, slot) in probs.iter_mut().enumerate().take(nc) {
                    if leaf.counts[c] <= 0.0 {
                        *slot = f64::NEG_INFINITY;
                        continue;
                    }
                    let v = self.nb_log_score_finite_terms(leaf, x, c, tot);
                    *slot = v;
                    if v > mx {
                        mx = v;
                        best = c;
                    }
                }
            }
            if mx.is_finite() {
                let mut norm = 0.0;
                for &v in probs.iter().take(nc) {
                    if v.is_finite() {
                        norm += libm::exp(v - mx);
                    }
                }
                if norm.is_finite() && norm > 0.0 {
                    for slot in probs.iter_mut().take(nc) {
                        *slot = if slot.is_finite() {
                            libm::exp(*slot - mx) / norm
                        } else {
                            0.0
                        };
                    }
                    return Some(best);
                }
            }
        }
        let mut best = 0usize;
        for c in 1..nc {
            if leaf.counts[c] > leaf.counts[best] {
                best = c;
            }
        }
        for (c, slot) in probs.iter_mut().enumerate().take(nc) {
            *slot = leaf.counts[c] / tot;
        }
        Some(best)
    }

    #[allow(clippy::needless_range_loop)]
    fn score_into(&self, x: &[f64], out: &mut Step) {
        let nc = self.cfg.n_classes;
        out.n_eff = self.w_sum;
        out.extra = self.counts_extra();
        out.withheld = Reason::None;
        out.target_n_eff.clear();
        out.target_n_eff.push(self.labeled_weight);
        out.pred.clear();

        if self.labeled_weight < self.cfg.min_weight || self.labeled_weight <= 0.0 {
            out.pred.resize(1 + nc, f64::NAN);
            out.withhold(if self.w_sum > 0.0 {
                Reason::NotIdentified
            } else {
                Reason::WarmRows
            });
            out.share_weights();
            return;
        }

        let mut reached = Vec::with_capacity(4);
        self.collect_leaves(self.root, x, &mut reached);
        let mut probs = vec![0.0; nc];
        let mut votes = vec![0.0; nc];
        let mut weight_sum = 0.0;

        for li in reached {
            let leaf = &self.leaves[li];
            if self.leaf_proba_into(leaf, x, &mut probs).is_some() {
                let w = leaf.vote_weight();
                weight_sum += w;
                for c in 0..nc {
                    votes[c] += w * probs[c];
                }
            }
        }

        if weight_sum <= 0.0 {
            out.pred.resize(1 + nc, f64::NAN);
            out.withhold(Reason::NotIdentified);
            out.share_weights();
            return;
        }

        out.pred.resize(1 + nc, 0.0);
        let mut best = 0usize;
        for c in 1..nc {
            if votes[c] > votes[best] {
                best = c;
            }
        }
        out.pred[0] = best as f64;
        for c in 0..nc {
            out.pred[1 + c] = votes[c] / weight_sum;
        }
        out.share_weights();
    }

    fn write_refused(&self, out: &mut Step) {
        out.pred.clear();
        out.pred.resize(1 + self.cfg.n_classes, f64::NAN);
        out.n_eff = self.w_sum;
        out.extra = self.counts_extra();
        out.withheld = Reason::None;
        out.target_n_eff.clear();
        out.target_n_eff.push(self.labeled_weight);
        out.share_weights();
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

    fn may_grow_split(&self) -> bool {
        hat_clf_struct_bytes(
            self.cfg.n_classes,
            self.leaves.len() + 1,
            self.branches.len() + 1,
            self.cfg.adwin_max_width,
        ) <= self.cfg.cap()
    }

    fn may_spawn_alternate(&self) -> bool {
        hat_clf_struct_bytes(
            self.cfg.n_classes,
            self.leaves.len() + 1,
            self.branches.len(),
            self.cfg.adwin_max_width,
        ) <= self.cfg.cap()
    }

    fn enforce_cap(&mut self) {
        let cap = self.cfg.cap();
        let sb = hat_clf_struct_bytes(
            self.cfg.n_classes,
            self.leaves.len(),
            self.branches.len(),
            self.cfg.adwin_max_width,
        );
        let reserve = hat_clf_obs_reserve(self.cfg.n_features, self.cfg.n_classes);
        let budget = cap.saturating_sub(sb);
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
                lf.drop_obs();
            }
        }
        for &i in &elig[cutoff..] {
            let lf = &mut self.leaves[i];
            if lf.capped {
                lf.active = true;
                lf.capped = false;
                lf.drop_obs();
                lf.last_split_attempt = if self.cfg.merit_preprune {
                    0.0
                } else {
                    lf.total()
                };
                lf.last_split_attempt_w2 = 0.0;
            }
        }
    }

    /// Reclaim all branches and leaves unreachable from `self.root` after an
    /// alternate-subtree swap or prune so the arena stays dense and bounded.
    fn compact(&mut self) {
        let mut old_branches = std::mem::take(&mut self.branches);
        let mut old_leaves = std::mem::take(&mut self.leaves);
        let mut branch_map: Vec<Option<u32>> = vec![None; old_branches.len()];
        let mut leaf_map: Vec<Option<u32>> = vec![None; old_leaves.len()];

        // First pass: assign dense indices in deterministic DFS order.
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

        let mut opt_branches: Vec<Option<HatClfBranch>> =
            old_branches.drain(..).map(Some).collect();
        let mut opt_leaves: Vec<Option<HatClfLeaf>> = old_leaves.drain(..).map(Some).collect();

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

    fn best_candidate_of(&self, leaf: &HatClfLeaf, f: usize, parent: &[f64]) -> Option<SplitCand> {
        let obs_all = leaf.obs.as_deref()?;
        let nc = self.cfg.n_classes;
        let obs = &obs_all[f * nc..(f + 1) * nc];
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for o in obs {
            if o.n > 0.0 {
                if o.min < lo {
                    lo = o.min;
                }
                if o.max > hi {
                    hi = o.max;
                }
            }
        }
        if !lo.is_finite() || !hi.is_finite() || hi <= lo {
            return None;
        }
        let denom = (self.cfg.n_splits + 1) as f64;
        let bin_size = (hi - lo) / denom;
        let mut best: Option<SplitCand> = None;
        let mut left = vec![0.0; nc];
        let mut right = vec![0.0; nc];
        for i in 1..=self.cfg.n_splits {
            let t = if bin_size.is_finite() {
                lo + bin_size * (i as f64)
            } else {
                let r = (i as f64) / denom;
                lo * (1.0 - r) + hi * r
            };
            if !t.is_finite() {
                continue;
            }
            left.fill(0.0);
            right.fill(0.0);
            for (ci, o) in obs.iter().enumerate() {
                let wt = o.n;
                if wt == 0.0 {
                    continue;
                }
                if t < o.min {
                    right[ci] = wt;
                } else if t >= o.max {
                    left[ci] = wt;
                } else {
                    let lw_c = o.cdf_w2(t, leaf.w2_of(ci, wt, self.cfg.merit_preprune)) * wt;
                    left[ci] = lw_c;
                    right[ci] = wt - lw_c;
                }
            }
            let lw = sum_slice(&left);
            let rw = sum_slice(&right);
            let tot = lw + rw;
            if tot <= 0.0
                || lw / tot <= self.cfg.min_branch_fraction
                || rw / tot <= self.cfg.min_branch_fraction
            {
                continue;
            }
            let merit = split_merit(parent, &left, &right, lw, rw, self.cfg.split_criterion);
            if merit.is_finite() && best.as_ref().is_none_or(|b| merit > b.merit) {
                best = Some(SplitCand {
                    merit,
                    feature: f,
                    threshold: t,
                    left: left.clone(),
                    right: right.clone(),
                });
            }
        }
        best
    }

    fn try_split(&mut self, li: usize, parent: ParentLink) {
        let leaf = &self.leaves[li];
        let tot = leaf.total();
        if tot <= 0.0 || (leaf.depth as usize) >= self.cfg.effective_max_depth() {
            return;
        }
        let obs_classes = leaf.counts.iter().filter(|&&c| c > 0.0).count();
        if obs_classes < 2 {
            return;
        }
        // A share past `max_share_to_split` skips this attempt and keeps the
        // leaf eligible, as the Hoeffding tree's does: a share at one attempt
        // says nothing of the rows to come. Deactivated for good, and tested
        // before purity, every pure leaf died at its first attempt, so a
        // region the boundary later reached could never split.
        if leaf.max_count() / tot > self.cfg.max_share_to_split {
            return;
        }
        let Some(obs_all) = leaf.obs.as_deref() else {
            return;
        };
        let nc = self.cfg.n_classes;
        let k = self.cfg.n_features;
        let mut parent_counts = vec![0.0; nc];
        for (c, slot) in parent_counts.iter_mut().enumerate().take(nc) {
            *slot = obs_all[c].n;
        }
        let obs_tot = sum_slice(&parent_counts);
        if obs_tot <= 0.0 {
            return;
        }
        let n_obs = if self.cfg.merit_preprune {
            kish_n(obs_tot, sum_slice(&leaf.w2))
        } else {
            tot
        };
        if n_obs <= 0.0 {
            return;
        }
        let mut scored: Vec<SplitCand> = Vec::with_capacity(k);
        for f in 0..k {
            if let Some(cand) = self.best_candidate_of(leaf, f, &parent_counts) {
                scored.push(cand);
            }
        }
        if scored.is_empty() {
            return;
        }
        scored.sort_by(|a, b| a.merit.total_cmp(&b.merit));
        let range = match self.cfg.split_criterion {
            SplitCriterion::InfoGain | SplitCriterion::Hellinger => {
                libm::log2(obs_classes.max(2) as f64)
            }
            SplitCriterion::Gini => 1.0,
        };
        let eps = (range * range * libm::log(1.0 / self.cfg.delta) / (2.0 * n_obs)).sqrt();
        let best_m = scored[scored.len() - 1].merit;
        let second = (scored.len() >= 2).then(|| scored[scored.len() - 2].merit);
        let should = match second {
            Some(s) if !self.cfg.merit_preprune || s > 0.0 => {
                (best_m - s) > eps || eps < self.cfg.tau
            }
            _ if self.cfg.merit_preprune => best_m > eps,
            _ => true,
        };
        if !should || !self.may_grow_split() {
            return;
        }
        let best = scored.pop().expect("non-empty scored candidates");
        let cur_depth = self.leaves[li].depth;
        let next_depth = cur_depth.saturating_add(1);
        let new_l = HatClfLeaf::new(
            next_depth,
            best.left,
            self.cfg.new_adwin(),
            self.cfg.merit_preprune,
        );
        let new_r = HatClfLeaf::new(
            next_depth,
            best.right,
            self.cfg.new_adwin(),
            self.cfg.merit_preprune,
        );
        let right_idx = self.leaves.len();
        self.leaves[li] = new_l;
        self.leaves.push(new_r);
        let bid = self.branches.len() as u32;
        self.branches.push(HatClfBranch {
            feature: best.feature as u32,
            threshold: best.threshold,
            depth: cur_depth,
            left: NodeRef::Leaf(li as u32),
            right: NodeRef::Leaf(right_idx as u32),
            alternate: None,
            drift_detector: self.cfg.new_adwin(),
            err_n: 0,
            err_sum: 0.0,
        });
        self.set_parent_link(parent, NodeRef::Branch(bid));
        self.enforce_cap();
    }

    fn learn_node(
        &mut self,
        node: NodeRef,
        parent: ParentLink,
        x: &[f64],
        c: usize,
        weight: f64,
        needs_compact: &mut bool,
    ) {
        match node {
            NodeRef::Leaf(li_u32) => {
                let li = li_u32 as usize;
                let nc = self.cfg.n_classes;
                let k = self.cfg.n_features;
                let mut probs = vec![0.0; nc];
                let pred_cls = self.leaf_proba_into(&self.leaves[li], x, &mut probs);
                if pred_cls.is_some() {
                    let detec_in = if pred_cls == Some(c) { 0.0 } else { 1.0 };
                    let lf = &mut self.leaves[li];
                    // The direction of a change: ADWIN's estimate before the
                    // row against the newer part's mean the cut kept.
                    let old_err = lf.drift_detector.estimation();
                    let (changed, new_err) = lf.drift_detector.update_estimated(detec_in);
                    lf.err_n += 1;
                    lf.err_sum += detec_in;
                    if changed && new_err < old_err {
                        lf.reset_error();
                    }
                }

                // MOA / Bifet & Gavalda (2009) Poisson(1) leaf bootstrap:
                // resampling count `k` is a frequency while row weight `weight`
                // is an importance (`repeated_weights`: `(k * w, k * w^2)`).
                let (w_eff, w2_eff) = if self.cfg.bootstrap_sampling {
                    let seq = self.bootstrap_seq;
                    self.bootstrap_seq = seq.saturating_add(1);
                    let k_draw = self
                        .cfg
                        .draw_stream()
                        .reader(LANE_HAT_BOOTSTRAP, seq, 0)
                        .next_poisson(1.0);
                    repeated_weights(weight, k_draw.max(1))
                } else {
                    let w2 = weight * weight;
                    (weight, if w2.is_finite() { w2 } else { f64::MAX })
                };

                if self.leaves[li].active
                    && self.cfg.leaf_prediction == LeafPrediction::NaiveBayesAdaptive
                {
                    let tot = self.leaves[li].total();
                    let mut maj = 0usize;
                    for cand in 1..nc {
                        if self.leaves[li].counts[cand] > self.leaves[li].counts[maj] {
                            maj = cand;
                        }
                    }
                    let nb_pred = self.nb_class(&self.leaves[li], x);
                    let lf = &mut self.leaves[li];
                    if tot == 0.0 || maj == c {
                        lf.mc_correct += w_eff;
                    }
                    if nb_pred == Some(c) {
                        lf.nb_correct += w_eff;
                    }
                }

                let lf = &mut self.leaves[li];
                lf.counts[c] += w_eff;
                if !lf.active {
                    return;
                }
                if (lf.depth as usize) >= self.cfg.effective_max_depth() {
                    lf.active = false;
                    lf.drop_obs();
                    return;
                }
                if lf.obs.is_none() {
                    lf.obs = Some(vec![GaussianObs::default(); k * nc]);
                    lf.w2 = vec![0.0; nc];
                }
                let obs = lf.obs.as_mut().expect("allocated above");
                for (f, &xf) in x.iter().enumerate().take(k) {
                    obs[f * nc + c].update(xf, w_eff);
                }
                let nw2 = lf.w2[c] + w2_eff;
                lf.w2[c] = if nw2.is_finite() { nw2 } else { f64::MAX };
                if self.cfg.merit_preprune {
                    let (w_obs, w2_obs) = lf.obs_w_w2(nc);
                    if w_obs < lf.last_split_attempt {
                        lf.last_split_attempt = w_obs;
                    }
                    if w2_obs < lf.last_split_attempt_w2 {
                        lf.last_split_attempt_w2 = w2_obs;
                    }
                    let n_inc = incremental_kish_n(
                        w_obs,
                        w2_obs,
                        lf.last_split_attempt,
                        lf.last_split_attempt_w2,
                    );
                    if n_inc >= self.cfg.grace_period * KISH_SCHEDULE_SLACK {
                        lf.last_split_attempt = w_obs;
                        lf.last_split_attempt_w2 = w2_obs;
                        self.try_split(li, parent);
                    }
                } else {
                    let tot = lf.total();
                    if tot - lf.last_split_attempt >= self.cfg.grace_period {
                        lf.last_split_attempt = tot;
                        self.try_split(li, parent);
                    }
                }
            }
            NodeRef::Branch(bi_u32) => {
                let bi = bi_u32 as usize;
                let main_li = self.main_leaf_of(node, x);
                let mut probs = vec![0.0; self.cfg.n_classes];
                let pred_cls = self.leaf_proba_into(&self.leaves[main_li], x, &mut probs);
                let detec_in = if pred_cls == Some(c) { 0.0 } else { 1.0 };

                // The direction of a change: ADWIN's estimate before the row
                // against the newer part's mean the cut kept (river, MOA).
                let old_err = self.branches[bi].drift_detector.estimation();
                let (mut error_change, new_err) =
                    self.branches[bi].drift_detector.update_estimated(detec_in);
                self.branches[bi].err_n += 1;
                self.branches[bi].err_sum += detec_in;

                // Error decreased: reset tracker and skip spawning an alternate.
                if error_change && new_err < old_err {
                    self.branches[bi].reset_error();
                    error_change = false;
                }

                if error_change {
                    self.branches[bi].reset_error();
                    if self.branches[bi].alternate.is_none() && self.may_spawn_alternate() {
                        let depth = self.branches[bi].depth;
                        let alt_leaf = HatClfLeaf::new(
                            depth,
                            vec![0.0; self.cfg.n_classes],
                            self.cfg.new_adwin(),
                            self.cfg.merit_preprune,
                        );
                        let alt_idx = self.leaves.len() as u32;
                        self.leaves.push(alt_leaf);
                        self.branches[bi].alternate = Some(NodeRef::Leaf(alt_idx));
                        self.n_alternate_trees += 1;
                        self.enforce_cap();
                    }
                } else if let Some(alt_ref) = self.branches[bi].alternate {
                    let (alt_n, alt_err) = self.node_err(alt_ref);
                    let cur_n = self.branches[bi].err_n;
                    if alt_n > self.cfg.drift_window_threshold
                        && cur_n > self.cfg.drift_window_threshold
                    {
                        let cur_err = self.branches[bi].err_mean();
                        let n_alt = alt_n as f64;
                        let n_cur = cur_n as f64;
                        let p_pool = (cur_err * n_cur + alt_err * n_alt) / (n_cur + n_alt);
                        let n_recip = 1.0 / n_alt + 1.0 / n_cur;
                        let bound = (2.0
                            * (p_pool * (1.0 - p_pool)).max(0.0)
                            * libm::log(2.0 / self.cfg.switch_significance)
                            * n_recip)
                            .sqrt();
                        if cur_err - alt_err > bound {
                            // Swap alternate subtree into this branch's slot and
                            // stop descending the replaced main subtree.
                            self.branches[bi].alternate = None;
                            self.set_parent_link(parent, alt_ref);
                            self.n_switch_alternate_trees += 1;
                            *needs_compact = true;
                            return;
                        } else if alt_err - cur_err > bound {
                            // Prune inferior alternate subtree.
                            self.branches[bi].alternate = None;
                            self.n_pruned_alternate_trees += 1;
                            *needs_compact = true;
                        }
                    }
                }

                // Train alternate subtree (attaching splits cleanly to Alternate(bi))
                // and then train the chosen main child.
                if let Some(alt_ref) = self.branches[bi].alternate {
                    self.learn_node(
                        alt_ref,
                        ParentLink::Alternate(bi),
                        x,
                        c,
                        weight,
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
                self.learn_node(child, child_link, x, c, weight, needs_compact);
            }
        }
    }

    pub fn predict_into(&self, x: &[f64], d_clock: f64, out: &mut Step) {
        if x.len() != self.cfg.n_features || !all_usable(x) || !usable(d_clock) || d_clock < 0.0 {
            self.write_refused(out);
            return;
        }
        self.score_into(x, out);
    }

    /// Out-of-sample prediction, then the row's update: its weight, its
    /// leaf statistics, every detector on its path and the alternates.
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
        self.rows_learned += 1;

        let gp = ceil_rows(self.cfg.grace_period);
        if self.rows_learned.is_multiple_of(gp) && self.leaves.iter().any(|l| l.capped) {
            let active = self.leaves.iter().filter(|l| l.active).count().max(1) as u64;
            if self
                .rows_learned
                .is_multiple_of(gp.saturating_mul(active).max(1))
            {
                self.enforce_cap();
            }
        }

        let mut needs_compact = false;
        let root = self.root;
        self.learn_node(root, ParentLink::Root, x, c, weight, &mut needs_compact);
        if needs_compact {
            self.compact();
            self.enforce_cap();
        }
    }
}

impl OnlineModel for HatClassifier {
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

    /// The run's cap: the tree gives up what it can (observers, then live
    /// alternates) to fit under a smaller one ([`HatClassifier::try_set_state_cap`]).
    /// A cap its structure cannot fit under is set as it stands, and
    /// [`Self::held_state`] then has the load refused in the cap's words.
    fn set_state_cap(&mut self, cap: Option<u64>) {
        if self.try_set_state_cap(cap).is_err() {
            self.cfg.max_state_bytes = cap;
        }
    }

    /// The bytes the tree holds to its cap (its structure, every node's
    /// detector and a reserve for each active leaf's observers), and the
    /// cap: past it only after a load under a smaller cap, which is refused.
    fn held_state(&self) -> Option<(u64, u64)> {
        Some((self.reserved_bytes(), self.cfg.cap()))
    }

    /// The tree's packed bytes as its cap holds them.
    fn grown_bytes(&self) -> Option<u64> {
        Some(self.reserved_bytes())
    }

    fn state(&self) -> State {
        State::new(ModelState::HatClassifier(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::HatClassifier(m) => (**m).clone().validate_restored(),
            other => Err(StateError::WrongModel {
                expected: "hat_classifier",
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

#[inline]
fn sum_slice(xs: &[f64]) -> f64 {
    let mut s = 0.0;
    for &v in xs {
        s += v;
    }
    s
}

#[cfg(test)]
mod split_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::INPUT_BOUND;

    /// A leaf whose majority share is past `max_share_to_split` (pure, or one
    /// row of another class in 400) skips its attempts and stays active, so
    /// it splits once the other class arrives in part of its region, as
    /// `hoeffding_tree_classifier`'s and `arf_classifier`'s do. The tree once
    /// deactivated it for good at its first attempt, a pure leaf included.
    #[test]
    fn a_leaf_past_the_share_stays_eligible_and_splits_later() {
        for rare in [false, true] {
            let mut m = HatClassifier::new(HatClassifierCfg {
                n_features: 1,
                grace_period: 20.0,
                delta: 0.01,
                ..Default::default()
            })
            .unwrap();
            let mut s = 0x005e_ed0f_7a11_u64;
            let mut next_x = || {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
            };
            for i in 0..400 {
                let x = [next_x()];
                let c = f64::from(u8::from(rare && i == 7));
                m.step(&x, &[Some(c)], 1.0, 1.0);
            }
            assert!(m.branches.is_empty(), "rare={rare}: split a near-pure leaf");
            assert!(
                m.leaves[0].active && m.leaves[0].obs.is_some(),
                "rare={rare}: a leaf past the share was deactivated"
            );
            for _ in 0..400 {
                let x = [next_x()];
                let c = f64::from(u8::from(x[0] > 0.5));
                m.step(&x, &[Some(c)], 1.0, 1.0);
            }
            assert!(
                !m.branches.is_empty(),
                "rare={rare}: the leaf never split once the other class came"
            );
        }
    }

    #[test]
    fn predict_matches_step_and_zero_weight_is_bit_identical() {
        let cfg = HatClassifierCfg {
            n_features: 4,
            n_classes: 3,
            grace_period: 40.0,
            delta: 0.01,
            drift_window_threshold: 100,
            seed: 42,
            ..Default::default()
        };
        let mut a = HatClassifier::new(cfg.clone()).unwrap();
        let mut b = HatClassifier::new(cfg).unwrap();
        let mut s = 0x1234_5678_9abc_def0_u64;
        let mut next_u = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for i in 0..400 {
            let x = [
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
            ];
            let cls = if x[0] < -0.3 {
                0.0
            } else if x[0] < 0.3 {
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
    fn repeated_drift_cycles_swap_alternates_and_compact_bounded_memory() {
        let mut cfg = HatClassifierCfg {
            n_features: 4,
            n_classes: 2,
            grace_period: 30.0,
            delta: 0.01,
            drift_window_threshold: 120,
            adwin_delta: 0.01,
            seed: 11,
            ..Default::default()
        };
        let cap = 64 * 1024;
        cfg.max_state_bytes = Some(cap);
        let mut m = HatClassifier::new(cfg).unwrap();
        let mut s = 0xfeed_face_cafe_babe_u64;
        let mut next_u = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for cycle in 0..4usize {
            let flip = !cycle.is_multiple_of(2);
            for _ in 0..700 {
                let x = [
                    next_u() * 2.0 - 1.0,
                    next_u() * 2.0 - 1.0,
                    next_u() * 2.0 - 1.0,
                    next_u() * 2.0 - 1.0,
                ];
                let y = usize::from((x[0] > 0.0) ^ flip) as f64;
                m.step(&x, &[Some(y)], 1.0, 1.0);
                assert!(m.state_bytes() <= m.reserved_bytes());
                assert!(m.reserved_bytes() <= cap);
                assert!(m.sound());
            }
        }
        assert!(
            m.n_alternate_trees() > 0,
            "expected alternate subtrees spawned on concept flips"
        );
        assert!(
            m.n_switch_alternate_trees() > 0,
            "expected statistical alternate subtree swap-in after drift (was broken in river)"
        );

        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let mut restored = rmp_serde::from_slice::<HatClassifier>(&bytes)
            .unwrap()
            .validate_restored()
            .unwrap();
        assert_eq!(m, restored);

        let before = restored.clone();
        let r = restored.step(&[INPUT_BOUND * 2.0, 0.0, 0.0, 0.0], &[Some(1.0)], 1.0, 1.0);
        assert!(r.pred.iter().all(|v| v.is_nan()));
        assert_eq!(restored, before);
    }
    /// A one-split concept whose label noise rises from 10% to 30% at row
    /// 3,000: the root branch's error rises from about 0.1 to 0.3, a
    /// moderate rise ADWIN finds. The direction of the change is ADWIN's
    /// estimate before the row against the newer part's mean after the cut,
    /// as river and MOA read it; a running mean read one row later says
    /// "fell" whenever that row was predicted right, about 70% of the time,
    /// and no alternate is grown.
    #[test]
    fn moderate_error_rise_spawns_an_alternate_at_the_branch() {
        let mut missed = Vec::new();
        for seed in 0..20u64 {
            let mut m = HatClassifier::new(HatClassifierCfg {
                n_features: 2,
                n_classes: 2,
                grace_period: 50.0,
                delta: 0.01,
                seed,
                ..Default::default()
            })
            .unwrap();
            let mut s = 0x2545_f491_4f6c_dd1d_u64 ^ seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let mut next_u = || {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 11) as f64) / ((1u64 << 53) as f64)
            };
            let mut spawned = false;
            for i in 0..6000 {
                let x = [next_u() * 2.0 - 1.0, next_u() * 2.0 - 1.0];
                let noise = if i < 3000 { 0.1 } else { 0.3 };
                let y = (x[0] > 0.0) ^ (next_u() < noise);
                m.step(&x, &[Some(f64::from(u8::from(y)))], 1.0, 1.0);
                if i == 2999 {
                    assert!(
                        matches!(m.root, NodeRef::Branch(_)),
                        "seed {seed}: the root has not split before the rise"
                    );
                    assert_eq!(m.n_live_alternate_trees(), 0, "seed {seed}");
                }
                if i >= 3000
                    && let NodeRef::Branch(b) = m.root
                    && m.branches[b as usize].alternate.is_some()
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
        let cfg = HatClassifierCfg {
            n_features: 2,
            grace_period: 50.0,
            delta: 0.01,
            seed: 3,
            ..Default::default()
        };
        let mut m = HatClassifier::new(cfg.clone()).unwrap();
        let mut s = 0x0dd5_eed5_u64;
        let mut next_u = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for _ in 0..800 {
            let x = [next_u() * 2.0 - 1.0, next_u() * 2.0 - 1.0];
            let y = (x[0] > 0.0) ^ (next_u() < 0.1);
            m.step(&x, &[Some(f64::from(u8::from(y)))], 1.0, 1.0);
        }
        assert!(!m.branches.is_empty());
        let (d, w) = (cfg.adwin_delta, cfg.adwin_max_width);
        for (what, other) in [
            ("max_width", hat_adwin_cfg(d, 2 * w, AdwinRange::Fixed(1.0))),
            ("delta", hat_adwin_cfg(0.01, w, AdwinRange::Fixed(1.0))),
            ("range", hat_adwin_cfg(d, w, AdwinRange::Window)),
        ] {
            for at_branch in [false, true] {
                let mut bad = m.clone();
                if at_branch {
                    bad.branches[0].drift_detector = Adwin::new(other);
                } else {
                    bad.leaves[0].drift_detector = Adwin::new(other);
                }
                let bytes = rmp_serde::to_vec_named(&bad).unwrap();
                let back = rmp_serde::from_slice::<HatClassifier>(&bytes).unwrap();
                assert!(
                    back.validate_restored().is_err(),
                    "{what} (branch {at_branch}): a detector of other settings loaded"
                );
            }
        }
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let back = rmp_serde::from_slice::<HatClassifier>(&bytes).unwrap();
        assert_eq!(back.validate_restored().unwrap(), m);
    }

    /// While an alternate subtree grows beside a branch, the branch it hangs
    /// on keeps its own test: a split inside the alternate attaches to the
    /// alternate, and the main branch's feature, threshold and children are
    /// the ones it had (river overwrote the main branch on the alternate
    /// leaf's first split). Checked on every row an alternate lives, until a
    /// swap or prune compacts the tree, and the alternate must have split.
    #[test]
    fn an_alternate_that_splits_leaves_its_main_branch_intact() {
        let mut m = HatClassifier::new(HatClassifierCfg {
            n_features: 3,
            n_classes: 2,
            grace_period: 30.0,
            delta: 0.01,
            drift_window_threshold: 400,
            adwin_delta: 0.02,
            seed: 19,
            ..Default::default()
        })
        .unwrap();
        let mut s = 0x9001_u64;
        let mut next_u = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        // Per branch with a live alternate: its test and its children when
        // the alternate was first seen.
        let mut held: std::collections::BTreeMap<usize, (u32, u64, NodeRef, NodeRef)> =
            std::collections::BTreeMap::new();
        let mut alt_splits = 0usize;
        let mut resolved = (0u64, 0u64);
        for i in 0..2400 {
            let x = [
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
            ];
            // The concept turns at row 500 (x[1] takes over from x[0]).
            let y = if i < 500 { x[0] > 0.0 } else { x[1] > 0.0 };
            m.step(&x, &[Some(f64::from(u8::from(y)))], 1.0, 1.0);
            let now = (m.n_switch_alternate_trees, m.n_pruned_alternate_trees);
            if now != resolved {
                // A swap or prune compacts the arrays: start again.
                held.clear();
                resolved = now;
            }
            for (bi, b) in m.branches.iter().enumerate() {
                let Some(alt) = b.alternate else {
                    held.remove(&bi);
                    continue;
                };
                if matches!(alt, NodeRef::Branch(_)) {
                    alt_splits += 1;
                }
                let main = (b.feature, b.threshold.to_bits(), b.left, b.right);
                let before = *held.entry(bi).or_insert(main);
                // A child leaf of the main branch may split in turn (it is
                // then a branch of the main subtree); the branch's own test
                // never changes, and neither child is the alternate's.
                assert_eq!(
                    (before.0, before.1),
                    (main.0, main.1),
                    "row {i}: branch {bi}"
                );
                assert!(main.2 != alt && main.3 != alt, "row {i}: branch {bi}");
                for (was, is) in [(before.2, main.2), (before.3, main.3)] {
                    if was != is {
                        let NodeRef::Leaf(l) = was else {
                            panic!("row {i}: branch {bi}'s child {was:?} became {is:?}");
                        };
                        // Its own split: a branch one level down. A split of
                        // the alternate's leaf sits at the branch's own depth.
                        let NodeRef::Branch(nb) = is else {
                            panic!("row {i}: branch {bi}'s leaf {l} replaced by {is:?}");
                        };
                        assert_eq!(
                            m.branches[nb as usize].depth,
                            b.depth + 1,
                            "row {i}: branch {bi}'s leaf {l} replaced by another split"
                        );
                    }
                }
                held.insert(bi, main);
            }
        }
        assert!(m.n_alternate_trees() > 0, "the turn grew no alternate");
        assert!(alt_splits > 0, "no alternate split while it lived");
    }
}

#[cfg(test)]
mod mutant_tests;
