//! `ArfClassifier`: Adaptive Random Forest classifier (Gomes et al. 2017) with
//! Philox Poisson online bagging, per-leaf random feature subspaces, per-tree
//! ADWIN warning and drift detectors with background replacement trees, and an
//! exact per-group packed byte cap.
//!
//! Each ensemble member maintains an active subspace Hoeffding tree, optional
//! ADWIN warning and drift detectors on out-of-sample 0/1 error
//! (`AdwinRange::Fixed(1.0)`), an online accuracy tracker for weighted voting,
//! and an optional background replacement tree spawned on warning and promoted
//! on drift. Active leaves observe only their `m = max_features.resolve(k)`
//! sampled features (`40 * m * C` observer bytes instead of `40 * k * C`).
//!
//! **Portability and contracts.** All transcendentals (`exp`, `log`, `log2`,
//! plus `erf` inside `GaussianObs`) call pure-Rust `libm` so discrete split
//! decisions, subspace draws, Poisson weights, drift flags, probabilities, and
//! saved states are bit-identical across macOS, Linux, and Windows. A
//! zero-weight row predicts out-of-sample and leaves every tree, detector, and
//! Philox counter untouched.

use serde::{Deserialize, Serialize};

use crate::arf::{
    ArfMaxFeatures, DEFAULT_ARF_ADWIN_MAX_WIDTH, arf_adwin_bytes, arf_adwin_cfg, validate_detectors,
};
use crate::clock_span::{DEFAULT_STATE_BYTES, check_max_state_bytes};
use crate::drift::{Adwin, AdwinRange};
use crate::hoeffding_tree_classifier::observer::{GAUSSIAN_OBS_BYTES, GaussianObs, split_merit};
use crate::hoeffding_tree_classifier::{LeafPrediction, SplitCriterion, repeated_weights};
use crate::hoeffding_tree_regressor::ceil_rows;
use crate::hoeffding_tree_regressor::qo::{KISH_SCHEDULE_SLACK, incremental_kish_n, kish_n};
use crate::model::{
    Extra, ModelState, OnlineModel, Reason, State, StateError, Step, all_usable, check_min_weight,
    check_schema, usable,
};
use crate::philox::{DrawStream, LANE_ARF_POISSON, LANE_ARF_SUBSPACE};
use crate::tree_columns::{BranchCols, GaussCols, Lists, all_of_len, flatten, link, unlink};

/// Packed forest-level header bytes (`w_sum`, `labeled_weight`, `rows_learned`,
/// plus settings metadata).
const ARF_CLF_FOREST_HEADER_BYTES: u64 = 64;
/// Packed per-member fixed bytes (`correct_weight`, `total_weight`,
/// `n_warnings`, `n_drifts`, `subspace_seq`, flags).
const ARF_CLF_MEMBER_FIXED_BYTES: u64 = 48;
/// Packed per-tree fixed header bytes (`labeled_weight`, `rows_learned`, `root`).
const ARF_CLF_TREE_HEADER_BYTES: u64 = 24;
/// Packed branch bytes (`feature: u32`, `threshold: f64`, `left: i32`, `right: i32`).
const ARF_CLF_BRANCH_BYTES: u64 = 20;
/// Packed fixed leaf bytes (`last`, `last_w2`, `mc`, `nb` = 32, `depth: u16` = 2, `flags: u8` = 1).
const ARF_CLF_LEAF_FIXED_BYTES: u64 = 35;
/// Packed bytes of one class's squared-weight sum at an active leaf.
const ARF_CLF_W2_BYTES: u64 = 8;
/// Default effective depth ceiling when `max_depth` is `None`.
const DEFAULT_MAX_DEPTH: usize = u16::MAX as usize;

/// Configuration for [`ArfClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArfClassifierCfg {
    /// Number of numeric features (`>= 1`).
    pub n_features: usize,
    /// Number of classes (`>= 2`; must be `2` for [`SplitCriterion::Hellinger`]).
    pub n_classes: usize,
    /// Number of trees in the forest (`>= 1`; default `10`).
    pub n_models: usize,
    /// Features randomly sampled per leaf (default [`ArfMaxFeatures::Sqrt`]).
    pub max_features: ArfMaxFeatures,
    /// Poisson bagging rate `lambda_value > 0` (default `6.0`, Leveraging Bagging).
    pub lambda_value: f64,
    /// Weight each tree's soft vote by its online accuracy (default `true`).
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
    /// Emit `n_replaced` (`Int64`): the trees replaced on a drift before
    /// the row (default `false`).
    #[serde(default)]
    pub emit_n_replaced: bool,
}

impl Default for ArfClassifierCfg {
    fn default() -> Self {
        Self {
            emit_n_replaced: false,
            n_features: 1,
            n_classes: 2,
            n_models: 10,
            max_features: ArfMaxFeatures::Sqrt,
            lambda_value: 6.0,
            weighted_vote: true,
            adwin_delta: Some(0.001),
            warning_delta: Some(0.01),
            adwin_max_width: DEFAULT_ARF_ADWIN_MAX_WIDTH,
            grace_period: 50.0,
            delta: 0.01,
            tau: 0.05,
            split_criterion: SplitCriterion::InfoGain,
            leaf_prediction: LeafPrediction::NaiveBayesAdaptive,
            nb_threshold: 0.0,
            n_splits: 10,
            min_branch_fraction: 0.01,
            max_share_to_split: 0.99,
            merit_preprune: true,
            max_depth: None,
            min_weight: 0.0,
            max_state_bytes: None,
            seed: 0,
            group_hash: 0,
            slot: 0,
        }
    }
}

/// Packed structural bytes of one ARF classifier tree (excluding active
/// observers, including each leaf's `m` sampled subspace indices).
pub fn arf_clf_struct_bytes(
    n_classes: usize,
    subspace_len: usize,
    n_leaves: usize,
    n_branches: usize,
) -> u64 {
    let c = n_classes as u64;
    let m = subspace_len as u64;
    let l = n_leaves as u64;
    let b = n_branches as u64;
    let leaf_bytes = ARF_CLF_LEAF_FIXED_BYTES
        .saturating_add(8u64.saturating_mul(c))
        .saturating_add(4u64.saturating_mul(m));
    ARF_CLF_TREE_HEADER_BYTES
        .saturating_add(ARF_CLF_BRANCH_BYTES.saturating_mul(b))
        .saturating_add(leaf_bytes.saturating_mul(l))
}

/// Packed observer reserve for one active ARF classifier leaf (`40 * m * C + 8 * C`).
pub fn arf_clf_obs_reserve(subspace_len: usize, n_classes: usize) -> u64 {
    GAUSSIAN_OBS_BYTES
        .saturating_mul(subspace_len as u64)
        .saturating_mul(n_classes as u64)
        .saturating_add(ARF_CLF_W2_BYTES.saturating_mul(n_classes as u64))
}

impl ArfClassifierCfg {
    /// Active per-group cap in bytes (`DEFAULT_STATE_BYTES` when unset).
    pub fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(DEFAULT_STATE_BYTES)
    }

    /// Resolved number of features observed per leaf (`1..=n_features`).
    #[inline]
    pub fn subspace_len(&self) -> usize {
        self.max_features.resolve(self.n_features)
    }

    /// Fixed non-tree bytes for the forest header, member metadata, and
    /// worst-case ADWIN detector reserves.
    pub fn fixed_overhead_bytes(&self) -> u64 {
        let det_each = arf_adwin_bytes(self.adwin_max_width, false);
        let det_per_member = (u64::from(self.adwin_delta.is_some())
            + u64::from(self.warning_delta.is_some()))
        .saturating_mul(det_each);
        let per_member = ARF_CLF_MEMBER_FIXED_BYTES.saturating_add(det_per_member);
        ARF_CLF_FOREST_HEADER_BYTES.saturating_add(per_member.saturating_mul(self.n_models as u64))
    }

    /// Minimum bytes needed for one active root leaf in a single member tree.
    pub fn min_tree_bytes(&self) -> u64 {
        let m = self.subspace_len();
        arf_clf_struct_bytes(self.n_classes, m, 1, 0)
            .saturating_add(arf_clf_obs_reserve(m, self.n_classes))
    }

    /// Minimum bytes needed for all `n_models` members (one active root leaf
    /// plus configured ADWIN detectors per member).
    pub fn min_state_bytes(&self) -> u64 {
        self.fixed_overhead_bytes()
            .saturating_add(self.min_tree_bytes().saturating_mul(self.n_models as u64))
    }

    /// Byte budget available to each ensemble member's tree(s) (active plus
    /// optional background tree).
    #[inline]
    fn per_member_budget(&self) -> u64 {
        if self.n_models == 0 {
            return 0;
        }
        self.cap().saturating_sub(self.fixed_overhead_bytes()) / (self.n_models as u64)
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
        let k_name = "arf_classifier";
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
        if self.n_models == 0 {
            no.refuse(format!(
                "{k_name}: n_models must be at least 1, but it is 0. Set n_models to the number \
                 of trees in the forest."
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
        no.take(check_min_weight(k_name, self.min_weight));
        no.take(check_max_state_bytes(k_name, self.max_state_bytes));
        if self.n_features >= 1
            && self.n_classes >= 2
            && self.n_models >= 1
            && self.max_state_bytes != Some(0)
        {
            let need = self.min_state_bytes();
            let cap = self.cap();
            if need > cap {
                no.refuse(format!(
                    "{k_name}: {} trees with {} features and {} classes need {need} bytes, past \
                     {cap_w}. {raise_w} or use fewer trees.",
                    self.n_models,
                    self.n_features,
                    self.n_classes,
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
struct ArfClfBranch {
    feature: u32,
    threshold: f64,
    left: NodeRef,
    right: NodeRef,
}

#[derive(Debug, Clone, PartialEq)]
struct ArfClfLeaf {
    counts: Vec<f64>,
    last_split_attempt: f64,
    mc_correct: f64,
    nb_correct: f64,
    depth: u16,
    active: bool,
    capped: bool,
    /// Sorted distinct feature indices in `0..k` sampled for this leaf.
    subspace: Vec<u32>,
    /// Row-major `(subspace_len x n_classes)` Gaussian observers while active.
    obs: Option<Vec<GaussianObs>>,
    /// Per-class sum of squared weights seen by `obs` (Kish's `W2`; `len == n_classes`
    /// while `obs` lives, empty otherwise).
    w2: Vec<f64>,
    last_split_attempt_w2: f64,
}

impl ArfClfLeaf {
    fn new(depth: u16, counts: Vec<f64>, subspace: Vec<u32>, merit_preprune: bool) -> Self {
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
            subspace,
            obs: None,
            w2: Vec::new(),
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
}

struct SplitCand {
    merit: f64,
    feature: usize,
    threshold: f64,
    left: Vec<f64>,
    right: Vec<f64>,
}

/// One subspace Hoeffding tree inside [`ArfClassifier`], saved as columns
/// (`crate::tree_columns`): a field's values for every node at once.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(try_from = "ClfTreeCols")]
struct ArfClfTree {
    root: NodeRef,
    branches: Vec<ArfClfBranch>,
    leaves: Vec<ArfClfLeaf>,
    labeled_weight: f64,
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

/// [`ArfClfTree`]'s saved form.
#[derive(Serialize, Deserialize)]
struct ClfTreeCols {
    root: i64,
    branches: BranchCols,
    leaves: ClfLeafCols,
    labeled_weight: f64,
    rows_learned: u64,
}

/// [`ArfClfLeaf`]'s fields, a column each; `counts`, `subspace` and `w2`
/// end to end behind their lengths.
#[derive(Default, Serialize, Deserialize)]
struct ClfLeafCols {
    counts_len: Vec<u32>,
    counts: Vec<f64>,
    last_split_attempt: Vec<f64>,
    mc_correct: Vec<f64>,
    nb_correct: Vec<f64>,
    depth: Vec<u16>,
    active: Vec<bool>,
    capped: Vec<bool>,
    subspace_len: Vec<u32>,
    subspace: Vec<u32>,
    obs: GaussCols,
    w2_len: Vec<u32>,
    w2: Vec<f64>,
    last_split_attempt_w2: Vec<f64>,
}

impl Serialize for ArfClfTree {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut branches = BranchCols::default();
        for b in &self.branches {
            branches.push(b.feature, b.threshold, link_of(b.left), link_of(b.right));
        }
        let mut l = ClfLeafCols::default();
        let leaves = &self.leaves;
        flatten(
            leaves.iter().map(|x| x.counts.as_slice()),
            &mut l.counts_len,
            &mut l.counts,
        );
        flatten(
            leaves.iter().map(|x| x.subspace.as_slice()),
            &mut l.subspace_len,
            &mut l.subspace,
        );
        flatten(
            leaves.iter().map(|x| x.w2.as_slice()),
            &mut l.w2_len,
            &mut l.w2,
        );
        for x in leaves {
            l.last_split_attempt.push(x.last_split_attempt);
            l.mc_correct.push(x.mc_correct);
            l.nb_correct.push(x.nb_correct);
            l.depth.push(x.depth);
            l.active.push(x.active);
            l.capped.push(x.capped);
            l.obs.push(x.obs.as_deref());
            l.last_split_attempt_w2.push(x.last_split_attempt_w2);
        }
        ClfTreeCols {
            root: link_of(self.root),
            branches,
            leaves: l,
            labeled_weight: self.labeled_weight,
            rows_learned: self.rows_learned,
        }
        .serialize(s)
    }
}

impl TryFrom<ClfTreeCols> for ArfClfTree {
    type Error = String;

    fn try_from(c: ClfTreeCols) -> Result<Self, String> {
        let b = &c.branches;
        let branches = (0..b.len()?)
            .map(|i| {
                Ok(ArfClfBranch {
                    feature: b.feature[i],
                    threshold: b.threshold[i],
                    left: node_of(b.left[i])?,
                    right: node_of(b.right[i])?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let l = &c.leaves;
        let n = l.counts_len.len();
        if !all_of_len(
            n,
            &[
                l.last_split_attempt.len(),
                l.mc_correct.len(),
                l.nb_correct.len(),
                l.depth.len(),
                l.active.len(),
                l.capped.len(),
                l.subspace_len.len(),
                l.obs.per.len(),
                l.w2_len.len(),
                l.last_split_attempt_w2.len(),
            ],
        ) {
            return Err(
                "leaves: the columns differ in length. Load an undamaged copy of the file.".into(),
            );
        }
        let mut counts = Lists::new(&l.counts_len, &l.counts, "leaf counts")?;
        let mut subspace = Lists::new(&l.subspace_len, &l.subspace, "leaf subspaces")?;
        let mut w2 = Lists::new(&l.w2_len, &l.w2, "leaf squared weights")?;
        let mut obs = l.obs.read()?.into_iter();
        let leaves = (0..n)
            .map(|i| {
                Ok(ArfClfLeaf {
                    counts: counts.take(l.counts_len[i])?.to_vec(),
                    last_split_attempt: l.last_split_attempt[i],
                    mc_correct: l.mc_correct[i],
                    nb_correct: l.nb_correct[i],
                    depth: l.depth[i],
                    active: l.active[i],
                    capped: l.capped[i],
                    subspace: subspace.take(l.subspace_len[i])?.to_vec(),
                    obs: obs.next().flatten(),
                    w2: w2.take(l.w2_len[i])?.to_vec(),
                    last_split_attempt_w2: l.last_split_attempt_w2[i],
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self {
            root: node_of(c.root)?,
            branches,
            leaves,
            labeled_weight: c.labeled_weight,
            rows_learned: c.rows_learned,
        })
    }
}

impl ArfClfTree {
    fn new(cfg: &ArfClassifierCfg, stream: DrawStream, tree_idx: usize, seq: &mut u64) -> Self {
        let subspace = draw_subspace(cfg, stream, tree_idx, seq);
        Self {
            root: NodeRef::Leaf(0),
            branches: Vec::new(),
            leaves: vec![ArfClfLeaf::new(
                0,
                vec![0.0; cfg.n_classes],
                subspace,
                cfg.merit_preprune,
            )],
            labeled_weight: 0.0,
            rows_learned: 0,
        }
    }

    #[inline]
    fn struct_bytes(&self, cfg: &ArfClassifierCfg) -> u64 {
        arf_clf_struct_bytes(
            cfg.n_classes,
            cfg.subspace_len(),
            self.leaves.len(),
            self.branches.len(),
        )
    }

    fn state_bytes(&self, cfg: &ArfClassifierCfg) -> u64 {
        let obs_b = arf_clf_obs_reserve(cfg.subspace_len(), cfg.n_classes);
        let held = self.leaves.iter().filter(|l| l.obs.is_some()).count() as u64;
        self.struct_bytes(cfg)
            .saturating_add(held.saturating_mul(obs_b))
    }

    fn reserved_bytes(&self, cfg: &ArfClassifierCfg) -> u64 {
        let obs_b = arf_clf_obs_reserve(cfg.subspace_len(), cfg.n_classes);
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

    #[inline]
    fn reaches_nb_threshold(cfg: &ArfClassifierCfg, leaf: &ArfClfLeaf) -> bool {
        if cfg.merit_preprune {
            leaf.obs_kish_n(cfg.n_classes) >= cfg.nb_threshold
        } else {
            leaf.total() >= cfg.nb_threshold
        }
    }

    #[inline]
    fn use_nb(cfg: &ArfClassifierCfg, leaf: &ArfClfLeaf) -> bool {
        if !leaf.active || leaf.obs.is_none() || !Self::reaches_nb_threshold(cfg, leaf) {
            return false;
        }
        match cfg.leaf_prediction {
            LeafPrediction::MajorityClass => false,
            LeafPrediction::NaiveBayes => true,
            LeafPrediction::NaiveBayesAdaptive => leaf.nb_correct >= leaf.mc_correct,
        }
    }

    #[inline]
    fn nb_scores_sub_feature(
        leaf: &ArfClfLeaf,
        obs: &[GaussianObs],
        nc: usize,
        si: usize,
        merit_preprune: bool,
    ) -> bool {
        (0..nc).all(|cc| {
            leaf.counts[cc] <= 0.0 || {
                let o = &obs[si * nc + cc];
                o.var_w2(leaf.w2_of(cc, o.n, merit_preprune)) > 0.0
            }
        })
    }

    fn nb_log_score(
        cfg: &ArfClassifierCfg,
        leaf: &ArfClfLeaf,
        x: &[f64],
        c: usize,
        tot: f64,
    ) -> f64 {
        let nc = cfg.n_classes;
        let preprune = cfg.merit_preprune;
        let mut v = libm::log(leaf.counts[c] / tot);
        if let Some(obs) = leaf.obs.as_deref() {
            for (si, &f_u32) in leaf.subspace.iter().enumerate() {
                let f = f_u32 as usize;
                let xf = x[f];
                let o = &obs[si * nc + c];
                let w2 = leaf.w2_of(c, o.n, preprune);
                if preprune {
                    if Self::nb_scores_sub_feature(leaf, obs, nc, si, true) {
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
    fn nb_log_score_finite_terms(
        cfg: &ArfClassifierCfg,
        leaf: &ArfClfLeaf,
        x: &[f64],
        c: usize,
        tot: f64,
    ) -> f64 {
        let nc = cfg.n_classes;
        let mut v = libm::log(leaf.counts[c] / tot);
        if let Some(obs) = leaf.obs.as_deref() {
            for (si, &f_u32) in leaf.subspace.iter().enumerate() {
                let f = f_u32 as usize;
                if Self::nb_scores_sub_feature(leaf, obs, nc, si, true) {
                    let xf = x[f];
                    if (0..nc).any(|cc| {
                        leaf.counts[cc] > 0.0 && {
                            let oc = &obs[si * nc + cc];
                            oc.log_pdf_w2(xf, leaf.w2_of(cc, oc.n, true)).is_finite()
                        }
                    }) {
                        let o = &obs[si * nc + c];
                        v += o.log_pdf_w2(xf, leaf.w2_of(c, o.n, true));
                    }
                }
            }
        }
        v
    }

    fn nb_class(cfg: &ArfClassifierCfg, leaf: &ArfClfLeaf, x: &[f64]) -> Option<usize> {
        let nc = cfg.n_classes;
        let tot = leaf.total();
        if tot <= 0.0 || leaf.obs.is_none() || !Self::reaches_nb_threshold(cfg, leaf) {
            return None;
        }
        let mut best: Option<usize> = None;
        let mut best_v = f64::NEG_INFINITY;
        for c in 0..nc {
            if leaf.counts[c] <= 0.0 {
                continue;
            }
            let v = Self::nb_log_score(cfg, leaf, x, c, tot);
            if v > best_v {
                best_v = v;
                best = Some(c);
            }
        }
        if best.is_none() && cfg.merit_preprune {
            for c in 0..nc {
                if leaf.counts[c] <= 0.0 {
                    continue;
                }
                let v = Self::nb_log_score_finite_terms(cfg, leaf, x, c, tot);
                if v > best_v {
                    best_v = v;
                    best = Some(c);
                }
            }
        }
        best
    }

    /// Write class probabilities into `probs` (length `n_classes`) and return
    /// `Some(best_class)` if the tree has learned positive weight at the
    /// reached leaf, else `None`.
    fn predict_proba_into(
        &self,
        cfg: &ArfClassifierCfg,
        x: &[f64],
        probs: &mut [f64],
    ) -> Option<usize> {
        let nc = cfg.n_classes;
        if self.labeled_weight <= 0.0 {
            return None;
        }
        let leaf = &self.leaves[self.leaf_of(x)];
        let tot = leaf.total();
        if tot <= 0.0 {
            return None;
        }
        if Self::use_nb(cfg, leaf) {
            let mut best = 0usize;
            let mut mx = f64::NEG_INFINITY;
            for (c, slot) in probs.iter_mut().enumerate().take(nc) {
                if leaf.counts[c] <= 0.0 {
                    *slot = f64::NEG_INFINITY;
                    continue;
                }
                let v = Self::nb_log_score(cfg, leaf, x, c, tot);
                *slot = v;
                if v > mx {
                    mx = v;
                    best = c;
                }
            }
            if !mx.is_finite() && cfg.merit_preprune {
                best = 0;
                mx = f64::NEG_INFINITY;
                for (c, slot) in probs.iter_mut().enumerate().take(nc) {
                    if leaf.counts[c] <= 0.0 {
                        *slot = f64::NEG_INFINITY;
                        continue;
                    }
                    let v = Self::nb_log_score_finite_terms(cfg, leaf, x, c, tot);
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

    fn enforce_cap(&mut self, cfg: &ArfClassifierCfg, tree_cap: u64) {
        let sb = self.struct_bytes(cfg);
        let reserve = arf_clf_obs_reserve(cfg.subspace_len(), cfg.n_classes);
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
                lf.drop_obs();
            }
        }
        for &i in &elig[cutoff..] {
            let lf = &mut self.leaves[i];
            if lf.capped {
                lf.active = true;
                lf.capped = false;
                lf.drop_obs();
                lf.last_split_attempt = if cfg.merit_preprune { 0.0 } else { lf.total() };
                lf.last_split_attempt_w2 = 0.0;
            }
        }
    }

    fn may_grow(&self, cfg: &ArfClassifierCfg, tree_cap: u64) -> bool {
        arf_clf_struct_bytes(
            cfg.n_classes,
            cfg.subspace_len(),
            self.leaves.len() + 1,
            self.branches.len() + 1,
        ) <= tree_cap
    }

    fn best_candidate_of(
        &self,
        cfg: &ArfClassifierCfg,
        leaf: &ArfClfLeaf,
        si: usize,
        parent: &[f64],
    ) -> Option<SplitCand> {
        let obs_all = leaf.obs.as_deref()?;
        let nc = cfg.n_classes;
        let obs = &obs_all[si * nc..(si + 1) * nc];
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
        let denom = (cfg.n_splits + 1) as f64;
        let bin_size = (hi - lo) / denom;
        let mut best: Option<SplitCand> = None;
        let mut left = vec![0.0; nc];
        let mut right = vec![0.0; nc];
        for i in 1..=cfg.n_splits {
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
                    let lw_c = o.cdf_w2(t, leaf.w2_of(ci, wt, cfg.merit_preprune)) * wt;
                    left[ci] = lw_c;
                    right[ci] = wt - lw_c;
                }
            }
            let lw = sum_slice(&left);
            let rw = sum_slice(&right);
            let tot = lw + rw;
            if tot <= 0.0
                || lw / tot <= cfg.min_branch_fraction
                || rw / tot <= cfg.min_branch_fraction
            {
                continue;
            }
            let merit = split_merit(parent, &left, &right, lw, rw, cfg.split_criterion);
            if merit.is_finite() && best.as_ref().is_none_or(|b| merit > b.merit) {
                best = Some(SplitCand {
                    merit,
                    feature: leaf.subspace[si] as usize,
                    threshold: t,
                    left: left.clone(),
                    right: right.clone(),
                });
            }
        }
        best
    }

    #[allow(clippy::too_many_arguments)]
    fn try_split(
        &mut self,
        li: usize,
        parent: Option<usize>,
        went_right: bool,
        tree_cap: u64,
        cfg: &ArfClassifierCfg,
        stream: DrawStream,
        tree_idx: usize,
        seq: &mut u64,
    ) {
        let leaf = &self.leaves[li];
        let tot = leaf.total();
        if tot <= 0.0 || (leaf.depth as usize) >= cfg.effective_max_depth() {
            return;
        }
        let obs_classes = leaf.counts.iter().filter(|&&c| c > 0.0).count();
        if obs_classes < 2 {
            return;
        }
        // A share past `max_share_to_split` skips this attempt and keeps the
        // leaf eligible, as the single Hoeffding tree's does: a share at one
        // attempt says nothing of the rows to come. Deactivated for good, and
        // tested before purity, every pure leaf died at its first attempt, so
        // a region the boundary later reached could never split (tail error
        // 0.059 against river's 0.048 on the flip grid).
        if leaf.max_count() / tot > cfg.max_share_to_split {
            return;
        }
        let Some(obs_all) = leaf.obs.as_deref() else {
            return;
        };
        let nc = cfg.n_classes;
        let m = leaf.subspace.len();
        let mut parent_counts = vec![0.0; nc];
        for (c, slot) in parent_counts.iter_mut().enumerate().take(nc) {
            *slot = obs_all[c].n;
        }
        let obs_tot = sum_slice(&parent_counts);
        if obs_tot <= 0.0 {
            return;
        }
        let n_obs = if cfg.merit_preprune {
            kish_n(obs_tot, sum_slice(&leaf.w2))
        } else {
            tot
        };
        if n_obs <= 0.0 {
            return;
        }
        let mut scored: Vec<SplitCand> = Vec::with_capacity(m);
        for si in 0..m {
            if let Some(cand) = self.best_candidate_of(cfg, leaf, si, &parent_counts) {
                scored.push(cand);
            }
        }
        if scored.is_empty() {
            return;
        }
        scored.sort_by(|a, b| a.merit.total_cmp(&b.merit));
        let range = match cfg.split_criterion {
            SplitCriterion::InfoGain | SplitCriterion::Hellinger => {
                libm::log2(obs_classes.max(2) as f64)
            }
            SplitCriterion::Gini => 1.0,
        };
        let eps = (range * range * libm::log(1.0 / cfg.delta) / (2.0 * n_obs)).sqrt();
        let best_m = scored[scored.len() - 1].merit;
        let second = (scored.len() >= 2).then(|| scored[scored.len() - 2].merit);
        let should = match second {
            Some(s) if !cfg.merit_preprune || s > 0.0 => (best_m - s) > eps || eps < cfg.tau,
            _ if cfg.merit_preprune => best_m > eps,
            _ => true,
        };
        if !should || !self.may_grow(cfg, tree_cap) {
            return;
        }
        let best = scored.pop().expect("non-empty scored candidates");
        let next_depth = self.leaves[li].depth.saturating_add(1);
        let sub_l = draw_subspace(cfg, stream, tree_idx, seq);
        let sub_r = draw_subspace(cfg, stream, tree_idx, seq);
        let new_l = ArfClfLeaf::new(next_depth, best.left, sub_l, cfg.merit_preprune);
        let new_r = ArfClfLeaf::new(next_depth, best.right, sub_r, cfg.merit_preprune);
        let right_idx = self.leaves.len();
        self.leaves[li] = new_l;
        self.leaves.push(new_r);
        let bid = self.branches.len() as u32;
        self.branches.push(ArfClfBranch {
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
    }

    #[allow(clippy::too_many_arguments)]
    fn learn(
        &mut self,
        x: &[f64],
        c: usize,
        w_eff: f64,
        w2_eff: f64,
        tree_cap: u64,
        cfg: &ArfClassifierCfg,
        stream: DrawStream,
        tree_idx: usize,
        seq: &mut u64,
    ) {
        self.labeled_weight += w_eff;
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
        let nc = cfg.n_classes;
        if self.leaves[li].active && cfg.leaf_prediction == LeafPrediction::NaiveBayesAdaptive {
            let tot = self.leaves[li].total();
            let mut maj = 0usize;
            for cand in 1..nc {
                if self.leaves[li].counts[cand] > self.leaves[li].counts[maj] {
                    maj = cand;
                }
            }
            let nb_pred = Self::nb_class(cfg, &self.leaves[li], x);
            let leaf = &mut self.leaves[li];
            if tot == 0.0 || maj == c {
                leaf.mc_correct += w_eff;
            }
            if nb_pred == Some(c) {
                leaf.nb_correct += w_eff;
            }
        }
        let leaf = &mut self.leaves[li];
        leaf.counts[c] += w_eff;
        if !leaf.active {
            return;
        }
        let m = leaf.subspace.len();
        if leaf.obs.is_none() {
            leaf.obs = Some(vec![GaussianObs::default(); m * nc]);
            leaf.w2 = vec![0.0; nc];
        }
        let obs = leaf.obs.as_mut().expect("allocated above");
        for (si, &f_u32) in leaf.subspace.iter().enumerate() {
            obs[si * nc + c].update(x[f_u32 as usize], w_eff);
        }
        let nw2 = leaf.w2[c] + w2_eff;
        leaf.w2[c] = if nw2.is_finite() { nw2 } else { f64::MAX };
        if cfg.merit_preprune {
            let (w_obs, w2_obs) = leaf.obs_w_w2(nc);
            if w_obs < leaf.last_split_attempt {
                leaf.last_split_attempt = w_obs;
            }
            if w2_obs < leaf.last_split_attempt_w2 {
                leaf.last_split_attempt_w2 = w2_obs;
            }
            let n_inc = incremental_kish_n(
                w_obs,
                w2_obs,
                leaf.last_split_attempt,
                leaf.last_split_attempt_w2,
            );
            if n_inc >= cfg.grace_period * KISH_SCHEDULE_SLACK {
                leaf.last_split_attempt = w_obs;
                leaf.last_split_attempt_w2 = w2_obs;
                self.try_split(li, parent, went_right, tree_cap, cfg, stream, tree_idx, seq);
            }
        } else {
            let tot = leaf.total();
            if tot - leaf.last_split_attempt >= cfg.grace_period {
                leaf.last_split_attempt = tot;
                self.try_split(li, parent, went_right, tree_cap, cfg, stream, tree_idx, seq);
            }
        }
    }

    fn has_shape(&self, cfg: &ArfClassifierCfg) -> bool {
        if !(self.labeled_weight.is_finite() && self.labeled_weight >= 0.0) {
            return false;
        }
        let n_leaves = self.leaves.len();
        let n_branches = self.branches.len();
        if n_leaves == 0 || n_branches + 1 != n_leaves {
            return false;
        }
        let k = cfg.n_features;
        let nc = cfg.n_classes;
        let m = cfg.subspace_len();
        let max_d = cfg.effective_max_depth();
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
            if lf.counts.len() != nc
                || !lf.counts.iter().all(|c| c.is_finite() && *c >= 0.0)
                || !(lf.last_split_attempt.is_finite() && lf.last_split_attempt >= 0.0)
                || !(lf.last_split_attempt_w2.is_finite() && lf.last_split_attempt_w2 >= 0.0)
                || !(lf.mc_correct.is_finite() && lf.mc_correct >= 0.0)
                || !(lf.nb_correct.is_finite() && lf.nb_correct >= 0.0)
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
            if !lf.active && lf.obs.is_some() {
                return false;
            }
            if let Some(obs) = &lf.obs
                && (obs.len() != m * nc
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
        true
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct ArfClfMember {
    tree: ArfClfTree,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    background: Option<ArfClfTree>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    warning_detector: Option<Adwin>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    drift_detector: Option<Adwin>,
    correct_weight: f64,
    total_weight: f64,
    n_warnings: u64,
    n_drifts: u64,
    subspace_seq: u64,
}

impl ArfClfMember {
    fn new(cfg: &ArfClassifierCfg, stream: DrawStream, tree_idx: usize) -> Self {
        let mut seq = 0u64;
        let tree = ArfClfTree::new(cfg, stream, tree_idx, &mut seq);
        let warning_detector = cfg.warning_delta.map(|d| {
            Adwin::new(arf_adwin_cfg(
                d,
                cfg.adwin_max_width,
                AdwinRange::Fixed(1.0),
            ))
        });
        let drift_detector = cfg.adwin_delta.map(|d| {
            Adwin::new(arf_adwin_cfg(
                d,
                cfg.adwin_max_width,
                AdwinRange::Fixed(1.0),
            ))
        });
        Self {
            tree,
            background: None,
            warning_detector,
            drift_detector,
            correct_weight: 0.0,
            total_weight: 0.0,
            n_warnings: 0,
            n_drifts: 0,
            subspace_seq: seq,
        }
    }

    #[inline]
    fn accuracy(&self) -> f64 {
        if self.total_weight > 0.0 {
            (self.correct_weight / self.total_weight).clamp(0.0, 1.0)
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
    fn caps_beside(&self, cfg: &ArfClassifierCfg, member_budget: u64) -> (u64, u64) {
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
    fn split_caps(&self, cfg: &ArfClassifierCfg, member_budget: u64) -> (u64, u64) {
        if self.background.is_none() {
            return (member_budget, 0);
        }
        self.caps_beside(cfg, member_budget)
    }

    fn enforce_budget(&mut self, cfg: &ArfClassifierCfg, member_budget: u64) {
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
        cfg: &ArfClassifierCfg,
        member_budget: u64,
        stream: DrawStream,
        tree_idx: usize,
    ) {
        let min_bg = cfg.min_tree_bytes();
        let active_struct = self.tree.struct_bytes(cfg);
        if active_struct.saturating_add(min_bg) > member_budget {
            return;
        }
        let (active_cap, _) = self.caps_beside(cfg, member_budget);
        self.tree.enforce_cap(cfg, active_cap);
        self.background = Some(ArfClfTree::new(
            cfg,
            stream,
            tree_idx,
            &mut self.subspace_seq,
        ));
    }

    fn promote_or_reset(
        &mut self,
        cfg: &ArfClassifierCfg,
        member_budget: u64,
        stream: DrawStream,
        tree_idx: usize,
    ) {
        self.tree = match self.background.take() {
            Some(bg) => bg,
            None => ArfClfTree::new(cfg, stream, tree_idx, &mut self.subspace_seq),
        };
        self.tree.enforce_cap(cfg, member_budget);
        if let Some(wd) = &mut self.warning_detector {
            wd.reset();
        }
        if let Some(dd) = &mut self.drift_detector {
            dd.reset();
        }
        self.correct_weight = 0.0;
        self.total_weight = 0.0;
    }

    fn state_bytes(&self, cfg: &ArfClassifierCfg) -> u64 {
        let bg_b = self.background.as_ref().map_or(0, |bg| bg.state_bytes(cfg));
        self.tree.state_bytes(cfg).saturating_add(bg_b)
    }

    fn reserved_bytes(&self, cfg: &ArfClassifierCfg) -> u64 {
        let bg_b = self
            .background
            .as_ref()
            .map_or(0, |bg| bg.reserved_bytes(cfg));
        self.tree.reserved_bytes(cfg).saturating_add(bg_b)
    }

    fn sound(&self, cfg: &ArfClassifierCfg) -> bool {
        if !(self.correct_weight.is_finite()
            && self.correct_weight >= 0.0
            && self.total_weight.is_finite()
            && self.total_weight >= 0.0
            && self.correct_weight <= self.total_weight)
        {
            return false;
        }
        if self.warning_detector.is_some() != cfg.warning_delta.is_some()
            || self.drift_detector.is_some() != cfg.adwin_delta.is_some()
        {
            return false;
        }
        if let (Some(wd), Some(d)) = (&self.warning_detector, cfg.warning_delta)
            && !(wd.sound()
                && wd.fits(&arf_adwin_cfg(
                    d,
                    cfg.adwin_max_width,
                    AdwinRange::Fixed(1.0),
                )))
        {
            return false;
        }
        if let (Some(dd), Some(d)) = (&self.drift_detector, cfg.adwin_delta)
            && !(dd.sound()
                && dd.fits(&arf_adwin_cfg(
                    d,
                    cfg.adwin_max_width,
                    AdwinRange::Fixed(1.0),
                )))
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

/// Adaptive Random Forest online classifier (Gomes et al. 2017).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArfClassifier {
    cfg: ArfClassifierCfg,
    w_sum: f64,
    labeled_weight: f64,
    rows_learned: u64,
    members: Vec<ArfClfMember>,
}

impl ArfClassifier {
    pub fn new(cfg: ArfClassifierCfg) -> Result<Self, String> {
        cfg.validate()?;
        let stream = cfg.draw_stream();
        let members = (0..cfg.n_models)
            .map(|mi| ArfClfMember::new(&cfg, stream, mi))
            .collect();
        Ok(Self {
            cfg,
            w_sum: 0.0,
            labeled_weight: 0.0,
            rows_learned: 0,
            members,
        })
    }

    pub fn cfg(&self) -> &ArfClassifierCfg {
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
    pub fn n_models(&self) -> usize {
        self.members.len()
    }

    #[inline]
    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    pub fn n_warnings_detected(&self) -> u64 {
        self.members.iter().map(|m| m.n_warnings).sum()
    }

    /// `emit_n_replaced`'s extra: the trees replaced on a drift before the row, from the
    /// state as the row finds it (pre-target).
    fn counts_extra(&self) -> Option<Extra> {
        self.cfg.emit_n_replaced.then(|| Extra::Counts {
            counts: vec![self.n_drifts_detected() as f64],
        })
    }

    pub fn n_drifts_detected(&self) -> u64 {
        self.members.iter().map(|m| m.n_drifts).sum()
    }

    pub fn n_warnings_for(&self, member: usize) -> Option<u64> {
        self.members.get(member).map(|m| m.n_warnings)
    }

    pub fn n_drifts_for(&self, member: usize) -> Option<u64> {
        self.members.get(member).map(|m| m.n_drifts)
    }

    pub fn n_background_trees(&self) -> usize {
        self.members
            .iter()
            .filter(|m| m.background.is_some())
            .count()
    }

    pub fn total_leaves(&self) -> usize {
        self.members.iter().map(|m| m.tree.leaves.len()).sum()
    }

    pub fn total_branches(&self) -> usize {
        self.members.iter().map(|m| m.tree.branches.len()).sum()
    }

    /// Current packed state bytes across all trees, observers, and detector
    /// reserves.
    pub fn state_bytes(&self) -> u64 {
        let trees: u64 = self
            .members
            .iter()
            .fold(0u64, |acc, m| acc.saturating_add(m.state_bytes(&self.cfg)));
        self.cfg.fixed_overhead_bytes().saturating_add(trees)
    }

    /// Worst-case packed bytes with every active leaf's observer allocated and
    /// every ADWIN detector at `adwin_max_width` (`<= cfg.cap()`).
    pub fn reserved_bytes(&self) -> u64 {
        let trees: u64 = self.members.iter().fold(0u64, |acc, m| {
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
                "arf_classifier",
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

    /// Update the per-group packed state cap and immediately re-enforce member
    /// budgets.
    fn apply_state_cap(&mut self, cap: Option<u64>) -> Result<(), String> {
        self.cfg.max_state_bytes = cap;
        let budget = self.cfg.per_member_budget();
        for member in &mut self.members {
            member.enforce_budget(&self.cfg, budget);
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
        if self.members.len() != self.cfg.n_models {
            return false;
        }
        if !self.members.iter().all(|m| m.sound(&self.cfg)) {
            return false;
        }
        self.reserved_bytes() <= self.cfg.cap()
    }

    /// Validate configuration and structural soundness of a deserialized state.
    pub fn validate_restored(self) -> Result<Self, StateError> {
        crate::model::check_cfg("arf_classifier", self.cfg.validate())?;
        if !self.sound() {
            return Err(crate::model::damaged(
                "arf_classifier",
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

    /// Out-of-sample ensemble score into `out`. When `member_classes` is
    /// `Some`, also fills each active member's individual predicted class for
    /// out-of-sample accuracy and drift tracking.
    #[allow(clippy::needless_range_loop)]
    fn score_into(
        &self,
        x: &[f64],
        out: &mut Step,
        mut member_classes: Option<&mut Vec<Option<usize>>>,
    ) {
        let nc = self.cfg.n_classes;
        out.n_eff = self.w_sum;
        out.extra = self.counts_extra();
        out.withheld = Reason::None;
        out.target_n_eff.clear();
        out.target_n_eff.push(self.labeled_weight);
        out.pred.clear();

        if let Some(mc) = member_classes.as_deref_mut() {
            mc.clear();
            mc.resize(self.members.len(), None);
        }

        let floor_ready = self.labeled_weight >= self.cfg.min_weight && self.labeled_weight > 0.0;
        let mut probs = vec![0.0; nc];
        let mut weighted_votes = vec![0.0; nc];
        let mut uniform_votes = vec![0.0; nc];
        let mut weighted_sum = 0.0;
        let mut ready_count = 0usize;

        for (mi, member) in self.members.iter().enumerate() {
            let pred_cls = member.tree.predict_proba_into(&self.cfg, x, &mut probs);
            if let Some(mc) = member_classes.as_deref_mut() {
                mc[mi] = pred_cls;
            }
            if pred_cls.is_some() {
                ready_count += 1;
                let w = if self.cfg.weighted_vote {
                    member.accuracy()
                } else {
                    1.0
                };
                weighted_sum += w;
                for c in 0..nc {
                    weighted_votes[c] += w * probs[c];
                    uniform_votes[c] += probs[c];
                }
            }
        }

        if !floor_ready || ready_count == 0 {
            out.pred.resize(1 + nc, f64::NAN);
            out.withhold(if self.w_sum > 0.0 {
                Reason::NotIdentified
            } else {
                Reason::WarmRows
            });
            out.share_weights();
            return;
        }

        let (votes, norm) = if weighted_sum > 0.0 {
            (&weighted_votes, weighted_sum)
        } else {
            (&uniform_votes, ready_count as f64)
        };
        out.pred.resize(1 + nc, 0.0);
        let mut best = 0usize;
        for c in 1..nc {
            if votes[c] > votes[best] {
                best = c;
            }
        }
        out.pred[0] = best as f64;
        for c in 0..nc {
            out.pred[1 + c] = votes[c] / norm;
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

    /// Out-of-sample prediction without mutating any state or Philox counter.
    pub fn predict_into(&self, x: &[f64], d_clock: f64, out: &mut Step) {
        if x.len() != self.cfg.n_features || !all_usable(x) || !usable(d_clock) || d_clock < 0.0 {
            self.write_refused(out);
            return;
        }
        self.score_into(x, out, None);
    }

    /// Out-of-sample prediction followed by prequential drift/warning checks
    /// and Philox Poisson(`lambda_value`) bagged tree updates.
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
        let mut member_classes = Vec::with_capacity(self.members.len());
        self.score_into(x, out, Some(&mut member_classes));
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
        let member_budget = self.cfg.per_member_budget();

        for (mi, member) in self.members.iter_mut().enumerate() {
            if let Some(y_hat) = member_classes[mi] {
                let is_correct = y_hat == c;
                member.total_weight += weight;
                if is_correct {
                    member.correct_weight += weight;
                }
                let err = if is_correct { 0.0 } else { 1.0 };
                let warned = member
                    .warning_detector
                    .as_mut()
                    .is_some_and(|wd| crate::arf::error_rose(wd, err));
                if warned {
                    member.n_warnings += 1;
                    member.try_spawn_background(&self.cfg, member_budget, stream, mi);
                }
                let drifted = member
                    .drift_detector
                    .as_mut()
                    .is_some_and(|dd| crate::arf::error_rose(dd, err));
                if drifted {
                    member.n_drifts += 1;
                    member.promote_or_reset(&self.cfg, member_budget, stream, mi);
                }
            }

            let k_draw = stream
                .reader(LANE_ARF_POISSON, row_n, (mi as u64) << 32)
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
                c,
                w_eff,
                w2_eff,
                active_cap,
                &self.cfg,
                stream,
                mi,
                &mut member.subspace_seq,
            );
            if let Some(bg) = &mut member.background {
                bg.learn(
                    x,
                    c,
                    w_eff,
                    w2_eff,
                    bg_cap,
                    &self.cfg,
                    stream,
                    mi,
                    &mut member.subspace_seq,
                );
            }
        }
    }
}

impl OnlineModel for ArfClassifier {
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

    /// The run's cap: the forest gives up what it can (observers, then live
    /// alternates) to fit under a smaller one ([`ArfClassifier::try_set_state_cap`]).
    /// A cap its structure cannot fit under is set as it stands, and
    /// [`Self::held_state`] then has the load refused in the cap's words.
    fn set_state_cap(&mut self, cap: Option<u64>) {
        if self.try_set_state_cap(cap).is_err() {
            self.cfg.max_state_bytes = cap;
        }
    }

    /// The bytes the forest holds to its cap (every tree's structure,
    /// its detectors, any background tree and a reserve for each active
    /// leaf's observers), and the cap: past it only after a load under a
    /// smaller cap, which is refused.
    fn held_state(&self) -> Option<(u64, u64)> {
        Some((self.reserved_bytes(), self.cfg.cap()))
    }

    /// The forest's packed bytes as its cap holds them.
    fn grown_bytes(&self) -> Option<u64> {
        Some(self.reserved_bytes())
    }

    fn state(&self) -> State {
        State::new(ModelState::ArfClassifier(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::ArfClassifier(m) => (**m).clone().validate_restored(),
            other => Err(StateError::WrongModel {
                expected: "arf_classifier",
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

fn draw_subspace(
    cfg: &ArfClassifierCfg,
    stream: DrawStream,
    tree_idx: usize,
    seq: &mut u64,
) -> Vec<u32> {
    let k = cfg.n_features;
    let m = cfg.subspace_len();
    let n = *seq;
    *seq = seq.saturating_add(1);
    if m >= k {
        return (0..k as u32).collect();
    }
    let mut reader = stream.reader(LANE_ARF_SUBSPACE, n, (tree_idx as u64) << 32);
    reader.sample_without_replacement(k, m)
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
mod tests {
    use super::*;
    use crate::model::INPUT_BOUND;

    #[test]
    fn predict_matches_step_and_zero_weight_is_bit_identical() {
        let cfg = ArfClassifierCfg {
            n_features: 4,
            n_classes: 3,
            n_models: 5,
            grace_period: 25.0,
            seed: 42,
            ..Default::default()
        };
        let mut a = ArfClassifier::new(cfg.clone()).unwrap();
        let mut b = ArfClassifier::new(cfg).unwrap();
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut next_u = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for i in 0..300 {
            let x = [
                next_u() * 4.0 - 2.0,
                next_u() * 4.0 - 2.0,
                next_u() * 4.0 - 2.0,
                next_u() * 4.0 - 2.0,
            ];
            let cls = if x[0] + x[1] < -0.5 {
                0.0
            } else if x[0] + x[1] < 0.8 {
                1.0
            } else {
                2.0
            };
            let pred_a = a.predict(&x, 1.0);
            let step_a = a.step(&x, &[Some(cls)], 1.0, 1.0);
            assert_eq!(pred_a.n_eff.to_bits(), step_a.n_eff.to_bits());
            for (p, q) in pred_a.pred.iter().zip(&step_a.pred) {
                assert_eq!(p.to_bits(), q.to_bits(), "row {i}: predict != step");
            }
            // Interleave zero-weight rows on `b`; state and outputs must stay bit-identical.
            if i % 3 == 0 {
                let z = b.step(&x, &[Some(cls)], 1.0, 0.0);
                assert_eq!(z.n_eff.to_bits(), pred_a.n_eff.to_bits());
            }
            let step_b = b.step(&x, &[Some(cls)], 1.0, 1.0);
            for (p, q) in step_a.pred.iter().zip(&step_b.pred) {
                assert_eq!(p.to_bits(), q.to_bits(), "row {i}: zero-weight drift");
            }
            assert!(a.state_bytes() <= a.reserved_bytes());
            assert!(a.reserved_bytes() <= a.cfg().cap());
        }
        assert_eq!(a, b);
    }

    #[test]
    fn roundtrip_corruption_and_extreme_inputs() {
        let cfg = ArfClassifierCfg {
            n_features: 4,
            n_classes: 2,
            n_models: 4,
            grace_period: 20.0,
            seed: 7,
            ..Default::default()
        };
        let mut m = ArfClassifier::new(cfg).unwrap();
        for i in 0..120 {
            let x = [
                (i % 7) as f64 - 3.0,
                ((i * 3) % 5) as f64,
                0.1 * i as f64,
                -1.0,
            ];
            let y = if x[0] > 0.0 { 1.0 } else { 0.0 };
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let mut restored = rmp_serde::from_slice::<ArfClassifier>(&bytes)
            .unwrap()
            .validate_restored()
            .unwrap();
        assert_eq!(m, restored);
        assert!(restored.sound());
        let x_next = [1.5, 2.0, 0.5, -1.0];
        assert_eq!(
            m.step(&x_next, &[Some(1.0)], 1.0, 1.0),
            restored.step(&x_next, &[Some(1.0)], 1.0, 1.0)
        );

        // Corrupt state: out-of-range subspace index must fail sound().
        let mut bad = restored.clone();
        bad.members[0].tree.leaves[0].subspace[0] = 99;
        assert!(!bad.sound());
        let bad_bytes = rmp_serde::to_vec_named(&bad).unwrap();
        assert!(
            rmp_serde::from_slice::<ArfClassifier>(&bad_bytes)
                .unwrap()
                .validate_restored()
                .is_err()
        );

        // Non-finite / beyond-INPUT_BOUND rows are refused without corrupting state.
        let before = restored.clone();
        let r1 = restored.step(&[f64::NAN, 0.0, 0.0, 0.0], &[Some(1.0)], 1.0, 1.0);
        assert!(r1.pred.iter().all(|v| v.is_nan()));
        let r2 = restored.step(&[INPUT_BOUND * 2.0, 0.0, 0.0, 0.0], &[Some(1.0)], 1.0, 1.0);
        assert!(r2.pred.iter().all(|v| v.is_nan()));
        assert_eq!(restored, before);
    }

    /// A leaf whose majority share is past `max_share_to_split` (pure, or one
    /// row of another class in 400) skips its attempts and stays active, so
    /// it splits once the other class arrives in part of its region. The
    /// tree once deactivated it for good at its first attempt, a pure leaf
    /// included, and the forest's tail error after a change was 0.059
    /// against river's 0.048 on `tests/test_arf_classifier.py`'s flip grid.
    #[test]
    fn a_leaf_past_the_share_stays_eligible_and_splits_later() {
        let cfg = ArfClassifierCfg {
            n_features: 1,
            n_models: 1,
            max_features: ArfMaxFeatures::All,
            grace_period: 20.0,
            ..Default::default()
        };
        let stream = cfg.draw_stream();
        let cap = cfg.per_member_budget();
        for rare in [false, true] {
            let mut seq = 0u64;
            let mut tree = ArfClfTree::new(&cfg, stream, 0, &mut seq);
            let mut s = 0x005e_ed0f_7a11_u64;
            let mut next_x = || {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
            };
            for i in 0..400 {
                let x = [next_x()];
                let c = usize::from(rare && i == 7);
                tree.learn(&x, c, 1.0, 1.0, cap, &cfg, stream, 0, &mut seq);
            }
            assert!(
                tree.branches.is_empty(),
                "rare={rare}: split a near-pure leaf"
            );
            assert!(
                tree.leaves[0].active && tree.leaves[0].obs.is_some(),
                "rare={rare}: a leaf past the share was deactivated"
            );
            for _ in 0..400 {
                let x = [next_x()];
                tree.learn(
                    &x,
                    usize::from(x[0] > 0.5),
                    1.0,
                    1.0,
                    cap,
                    &cfg,
                    stream,
                    0,
                    &mut seq,
                );
            }
            assert!(
                !tree.branches.is_empty(),
                "rare={rare}: the leaf never split once the other class came"
            );
        }
    }

    #[test]
    fn tight_memory_cap_holds_during_growth_and_drift() {
        let mut cfg = ArfClassifierCfg {
            n_features: 6,
            n_classes: 2,
            n_models: 4,
            grace_period: 15.0,
            seed: 99,
            ..Default::default()
        };
        let cap = cfg.min_state_bytes() + 4096;
        cfg.max_state_bytes = Some(cap);
        let mut m = ArfClassifier::new(cfg).unwrap();
        let mut s = 0xfeed_face_cafe_babe_u64;
        let mut next_u = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for i in 0..1200 {
            let x = [
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
            ];
            let flip = i >= 600;
            let y = if (x[0] + x[1] > 0.0) ^ flip { 1.0 } else { 0.0 };
            m.step(&x, &[Some(y)], 1.0, 1.0);
            assert!(m.state_bytes() <= m.reserved_bytes());
            assert!(
                m.reserved_bytes() <= cap,
                "row {i}: reserved {} > cap {cap}",
                m.reserved_bytes()
            );
            assert!(m.sound());
        }
        assert!(
            m.n_drifts_detected() > 0,
            "expected ADWIN drift after concept flip"
        );
    }

    /// A restored detector is held to the config's settings, not only to
    /// its own: one whose `max_width` is past the config's holds more than
    /// the byte count reserves for it, and one with another `delta` or range
    /// flags at another rate. Each is sound on its own, so a load took it.
    #[test]
    fn a_restored_detector_with_other_settings_is_refused() {
        let cfg = ArfClassifierCfg {
            n_features: 2,
            n_models: 3,
            grace_period: 50.0,
            ..Default::default()
        };
        let mut m = ArfClassifier::new(cfg.clone()).unwrap();
        let mut s = 0x0dd5_eed5_u64;
        let mut next_u = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for _ in 0..400 {
            let x = [next_u() * 2.0 - 1.0, next_u() * 2.0 - 1.0];
            let y = (x[0] > 0.0) ^ (next_u() < 0.1);
            m.step(&x, &[Some(f64::from(u8::from(y)))], 1.0, 1.0);
        }
        let (dd, wd, w) = (
            cfg.adwin_delta.unwrap(),
            cfg.warning_delta.unwrap(),
            cfg.adwin_max_width,
        );
        for (what, other) in [
            (
                "max_width",
                arf_adwin_cfg(dd, 2 * w, AdwinRange::Fixed(1.0)),
            ),
            ("delta", arf_adwin_cfg(wd, w, AdwinRange::Fixed(1.0))),
            ("range", arf_adwin_cfg(dd, w, AdwinRange::Window)),
        ] {
            let mut bad = m.clone();
            bad.members[0].drift_detector = Some(Adwin::new(other));
            let bytes = rmp_serde::to_vec_named(&bad).unwrap();
            let back = rmp_serde::from_slice::<ArfClassifier>(&bytes).unwrap();
            assert!(
                back.validate_restored().is_err(),
                "{what}: a detector of other settings loaded"
            );
        }
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let back = rmp_serde::from_slice::<ArfClassifier>(&bytes).unwrap();
        assert_eq!(back.validate_restored().unwrap(), m);
    }
}

#[cfg(test)]
#[path = "classifier/mutant_tests.rs"]
mod mutant_tests;
