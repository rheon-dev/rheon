//! `HoeffdingTreeClassifier`: online decision tree classifier (VFDT, Domingos
//! and Hulten 2000) with per-feature Gaussian observers and an exact per-group
//! byte cap.
//!
//! Each leaf maintains class weights `n_c` and, while active, a Gaussian
//! observer `(W, mean, S, min, max)` per `(feature, class)` pair and each
//! class's squared-weight sum `W2_c = sum w^2` (one per class: a row of
//! class `c` updates every feature's class-`c` observer at one weight).
//! Under `merit_preprune` an observer's variance is the reliability-weights
//! form `S / (W - W2_c / W)`; without it, river's `S / (W - 1)`. Every
//! `grace_period` of Kish effective sample size (`W^2 / W2` of observed rows
//! under `merit_preprune`; learned weight without it) the leaf scores `n_splits`
//! equally spaced thresholds over pooled `mean ± 3 sd` clipped to each
//! feature's observed `[min, max]` under `merit_preprune` (strictly between
//! observed min and max without it) using the Gaussian CDF to partition each
//! class's weight left and right, skips candidates leaving either branch at or
//! below `min_branch_fraction`, and evaluates `split_criterion` (`info_gain`,
//! `gini` or `hellinger`). The leaf splits on the best feature when:
//!
//! ```text
//! beats_null  &&  (G(best) - G(second) > eps  ||  eps < tau)
//! eps = sqrt(R^2 * ln(1 / delta) / (2 * n)),   n = W^2 / W2
//! R   = log2(max(observed_classes, 2))   (info_gain)
//!       1 - 1 / max(observed_classes, 2) (gini under merit_preprune; 1 without it)
//!       sqrt(2)                          (hellinger under merit_preprune; 1 without it)
//! ```
//!
//! with `W = sum_c W_c` and `W2 = sum_c W2_c` the observed rows' weight and
//! squared weight: Kish's effective sample size. Hoeffding's inequality for
//! a weighted mean of bounded terms, `sum a_i Z_i / sum a_i`, has exponent
//! `2 eps^2 (sum a_i)^2 / (R^2 sum a_i^2)`, which is `2 n eps^2 / R^2` at
//! exactly that `n`; so multiplying every weight by a constant moves no
//! bound, and at unit weights `n` is the row count to the bit. Without
//! `merit_preprune` the bound reads river's frequency weights, `n = sum_c n_c`,
//! and `beats_null` is omitted (river parity).
//!
//! With `merit_preprune = true`, the null split ("do not split") competes on
//! every attempt (even once `eps < tau`), so ties on pure noise never split.
//! Under `split_test = ClassMeans` (default), `beats_null` passes when either
//! the one-way ANOVA F-test across observed class means (`F(m - 1, d2)` with
//! per-class Kish effective sizes `n_c = W_c^2 / W2_c`, Bonferroni-adjusted
//! to `delta / n_features`) rejects equality of class means or `G(best) > eps`
//! (Hoeffding fallback for spread-only splits). Under `split_test = Hoeffding`,
//! `beats_null` is `G(best) > eps` alone. A leaf whose majority share exceeds
//! `max_share_to_split` skips the attempt and retries after its next grace
//! period.
//!
//! **Leaf prediction (`leaf_prediction`).**
//! - `majority`: class proportions `n_c / sum n`.
//! - `naive_bayes`: Gaussian naive Bayes `ln(n_c / n) + sum_f ln pdf_c(x_f)` normalized
//!   by softmax once the leaf reaches `nb_threshold` (Kish effective sample size
//!   `W^2 / W2` of observed rows under `merit_preprune`; leaf weight without it).
//! - `adaptive` (default): under `merit_preprune`, the mixture of the two
//!   with the lean that minimises their prequential Brier score. With `s`
//!   the leaf's shares, `b` naive Bayes' probabilities and `e_y` the row's
//!   class as a one-hot vector, each read before the row is learned:
//!
//!   ```text
//!   p = s + a (b - s)        a = clamp(A / B, 0, 1), 0 where B = 0
//!   A = sum w <b - s, e_y - s>      B = sum w |b - s|^2
//!   ```
//!
//!   the least-squares lean through the origin of `e_y - s` on `b - s`
//!   over the leaf's rows so far; the class is the argmax of `p`. A leaf
//!   with no evidence predicts its shares, and the lean grows with the
//!   evidence. Being the leader on a quadratic loss, its prequential Brier
//!   score is no worse than the better of the shares' and naive Bayes', at
//!   most by `4 w_max (1 + ln(B_T / B_1))` (`B_1` the first row's term).
//!   Without the pre-prune, river's rule: `naive_bayes` while its correct
//!   weight is at least `majority`'s. Inactive leaves always predict
//!   `majority`.
//!
//! **The hurdle (zero-inflated) naive Bayes factor.** Under `merit_preprune`
//! with a naive Bayes leaf prediction, a feature on which a leaf has seen
//! both an exact zero and a nonzero value is scored as a hurdle: whether the
//! value is zero, then, if it is not, its value among the class's nonzero
//! values. With `n` the class's observed weight, `d = W2_c / n` its mean
//! row weight, `(n+, mean+, S+)` the weighted Welford statistics of its
//! nonzero values, and `vbar = S / (N - W2 / W)` the variance of every
//! class's nonzero values pooled by Chan's merge:
//!
//! ```text
//! p        = (n+ + m q d) / (n + m d)                          m = 2, q = 1/2
//! x  = 0:    ln(1 - p)
//! x != 0:    ln p + ln N(x; mean+, (S+ + nu0 d vbar) / (n+ - d + nu0 d))   nu0 = 5
//! ```
//!
//! At unit weights `p` is Laplace's `(n+ + 1) / (n + 2)` and the variance is
//! the class's own with `nu0` rows of `vbar` added. Opting into
//! [`NbPrior::TwoPart`] (`nb_prior = "two_part"`, `nb_prior_odds`, default
//! `1.0`) replaces Laplace's Bernoulli rate with a spike-and-slab prior mixing
//! the leaf's pooled nonzero rate `q_hat = (N+ + d_leaf) / (W + 2 d_leaf)`
//! (`H_0`) against the class's own `Beta(1, 1)` rate (`H_1`) by exact marginal
//! likelihood ratio (using effective counts `n+ / d` and `(n - n+) / d`),
//! keeping sparse noise columns near-invariant without adding leaf state. A
//! class with no nonzero
//! value reads the pooled mean; where `vbar` is 0 (the leaf's nonzero values
//! are one constant, as a 0/1 indicator's, or one row) the Gaussian factor,
//! the same for every class, is dropped. The plain Gaussian reads a sparse
//! feature's spread as its zeros' and scores a nonzero value by a variance
//! of order its firing rate, so a rare class wins tens of nats on noise.
//! The statistics are allocated at the feature's first row that mixes the
//! two kinds of value, `24 C + 4` bytes, derived from the observers there (a
//! class's full statistics where every row was nonzero, none where every
//! row was zero); the cap is checked at that event. They are the nonzero
//! rows' alone, each value clipped to the span ([`split::clip_span_sd`]) of
//! the nonzero values before it pooled over the classes, which before the
//! first zero is the clip the observers take. So at unit weights they are
//! what statistics kept from the leaf's first row would hold, to the bit,
//! in whatever row the first zero came; at unequal weights the span reads
//! the nonzero rows' `W2` at each class's mean row weight `d`, no sum of
//! their own squares being kept. A stream with no exact zero never
//! allocates them and its naive Bayes is the plain Gaussian, to the bit.
//!
//! **Per-group memory cap (`max_state_bytes`).** Default 256 KB, at most
//! the run's `max_total_bytes`. Packed state bytes are
//! `40 + 8C + 20B + (8C + 27)L + (40 k C + 8C) A + (24 C + 4) M`
//! (`L` leaves, `B = L - 1` branches, `A` active leaves with
//! observers, `M` mixed features summed over them, `k` features, `C`
//! classes). Splits stop once `struct_bytes(L + 1, B + 1)` would pass the
//! cap; after every split, at a feature's first mixed row where the leaf's
//! growth passes the cap, and, while any leaf is capped, every
//! `ceil(grace_period) * max(1, active_leaves)` learned rows, eligible
//! leaves are ranked by promise (`sum n_c - max n_c`) and the most
//! promising stay active while their observers (`40 k C + 8C` each, reserved
//! at full size, and the mixed features' statistics they hold) fit in
//! `cap - struct_bytes`, so packed bytes never pass the cap. Cap-deactivated leaves keep
//! updating their class counts and predicting `mc`, and reactivate with fresh
//! observers if their promise ranks back in.
//!
//! **Portability and contracts.** All transcendentals (`erf`, `log`, `log2`,
//! `exp`) call the pure-Rust `libm` crate, so trees, split thresholds,
//! probabilities and saved states are bit-identical across macOS, Linux and
//! Windows. Under `merit_preprune`, `grace_period`, `nb_threshold`, the
//! Hoeffding bound, and the observer variances read weights as importances
//! (Kish's `n = W^2 / W2` and reliability-weights variance `S / (W - W2_c / W)`),
//! so multiplying every weight by a constant moves no split or probability;
//! `min_branch_fraction` is a weight share; without `merit_preprune` all read
//! river's frequency weights. A zero-weight row predicts out-of-sample
//! and touches no state, observer or counter. No decay and no rolling window.

use serde::{Deserialize, Serialize};

use crate::clock_span::{DEFAULT_STATE_BYTES, check_max_state_bytes};
use crate::model::{
    ModelState, OnlineModel, State, StateError, Step, check_min_weight, check_schema,
};
use crate::tree_drift::{AltRace, AlternateCfg, DriftCounts, ErrorRise};

mod drift;
mod nb_prior;
pub(crate) mod observer;
pub(crate) mod split;
use nb_prior::TwoPartPool;
pub use nb_prior::{DEFAULT_NB_PRIOR_ODDS, NbPrior};
use observer::{
    GAUSSIAN_OBS_BYTES, GaussianObs, HALF_LOG_TAU, NZ_OBS_BYTES, NzObs, log_pdf_at, split_merit,
};
pub use split::SplitTest;

/// Packed header bytes (fixed fields excluding per-class metadata).
const CLF_HEADER_BYTES: u64 = 40;
/// Packed branch bytes (`feature: u32`, `threshold: f64`, `left: i32`, `right: i32`).
const CLF_BRANCH_BYTES: u64 = 20;
/// Packed fixed leaf bytes (`last`, `last_w2`, `mc`, `nb` = 32, `depth: u16` = 2, `flags: u8` = 1).
const CLF_LEAF_FIXED_BYTES: u64 = 35;
/// Packed bytes of one class's squared-weight sum at an active leaf.
const CLF_W2_BYTES: u64 = 8;
/// Packed bytes of a mixed feature's index in a leaf's list of them (`u32`).
const CLF_MIXED_INDEX_BYTES: u64 = 4;
/// The hurdle's Beta prior on a class's nonzero rate: strength `m`, in rows
/// of the class's mean weight...
const HURDLE_M: f64 = 2.0;
/// ...centred at 1/2 (Laplace's rule: `(n_nz + 1) / (n + 2)` at unit weights,
/// scikit-learn's `BernoulliNB(alpha=1)`).
const HURDLE_Q: f64 = 0.5;
/// The nonzero variance's shrinkage toward the leaf's pooled nonzero
/// variance, in rows of the class's mean weight.
const HURDLE_NU0: f64 = 5.0;
/// Default effective depth ceiling when `max_depth` is `None`.
const DEFAULT_MAX_DEPTH: usize = u16::MAX as usize;

// How often [`HoeffdingTreeClassifier::nb_scored`] took its direct pass over
// the observers, and how often that pass had to divide to judge a variance:
// both ways give the same mask, so only a count tells them apart.
#[cfg(test)]
thread_local! {
    static NB_SCORED_DIRECT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static NB_SCORED_DIVIDED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Split criterion for [`HoeffdingTreeClassifier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SplitCriterion {
    /// Information gain (entropy reduction in bits).
    #[default]
    InfoGain,
    /// Gini impurity reduction.
    Gini,
    /// Hellinger distance (binary classification only).
    Hellinger,
}

impl SplitCriterion {
    pub fn name(self) -> &'static str {
        match self {
            SplitCriterion::InfoGain => "info_gain",
            SplitCriterion::Gini => "gini",
            SplitCriterion::Hellinger => "hellinger",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "info_gain" => Ok(SplitCriterion::InfoGain),
            "gini" => Ok(SplitCriterion::Gini),
            "hellinger" => Ok(SplitCriterion::Hellinger),
            other => Err(format!(
                "split_criterion must be \"info_gain\", \"gini\" or \"hellinger\", but it is \
                 {other:?}. Use one of those words."
            )),
        }
    }
}

/// Leaf prediction strategy for [`HoeffdingTreeClassifier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeafPrediction {
    /// Majority class proportions (`n_c / sum n`).
    #[serde(rename = "majority")]
    MajorityClass,
    /// Gaussian naive Bayes over the leaf's feature observers (once weight >= `nb_threshold`).
    #[serde(rename = "naive_bayes")]
    NaiveBayes,
    /// Naive Bayes Adaptive: under `merit_preprune`, the majority shares and
    /// `naive_bayes` mixed by the lean that minimises their prequential
    /// Brier score; without it, whichever has the higher prequential
    /// correct weight (river's rule).
    #[default]
    #[serde(rename = "adaptive")]
    NaiveBayesAdaptive,
}

impl LeafPrediction {
    pub fn name(self) -> &'static str {
        match self {
            LeafPrediction::MajorityClass => "majority",
            LeafPrediction::NaiveBayes => "naive_bayes",
            LeafPrediction::NaiveBayesAdaptive => "adaptive",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "majority" => Ok(LeafPrediction::MajorityClass),
            "naive_bayes" => Ok(LeafPrediction::NaiveBayes),
            "adaptive" => Ok(LeafPrediction::NaiveBayesAdaptive),
            other => Err(format!(
                "leaf_prediction must be \"majority\", \"naive_bayes\" or \"adaptive\", but it \
                 is {other:?}. Use one of those words."
            )),
        }
    }
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_default_nb_prior(p: &NbPrior) -> bool {
    *p == NbPrior::Laplace
}

/// Configuration for [`HoeffdingTreeClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HoeffdingTreeClassifierCfg {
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
    /// Criterion scoring candidate splits (default `InfoGain`).
    pub split_criterion: SplitCriterion,
    /// Leaf predictor (default `NaiveBayesAdaptive`).
    pub leaf_prediction: LeafPrediction,
    /// Minimum leaf weight before `nb` activates (`>= 0`, finite; default `0.0`).
    pub nb_threshold: f64,
    /// Candidate thresholds evaluated per feature (`>= 1`; default `10`).
    pub n_splits: usize,
    /// Minimum weight fraction on each side of a candidate split in `[0, 0.5)` (default `0.01`).
    pub min_branch_fraction: f64,
    /// Deactivate a leaf once its majority class share exceeds this in `(0, 1]` (default `0.99`).
    pub max_share_to_split: f64,
    /// Include the null split (merit `0.0`) as a pre-pruning competitor (default `true`).
    pub merit_preprune: bool,
    /// Optional tree depth cap (`None` = unbounded up to `u16::MAX`).
    pub max_depth: Option<usize>,
    /// Minimum accumulated labeled weight before predicting (`>= 0`; default `0.0`).
    pub min_weight: f64,
    /// Per-group packed state cap in bytes (`None` = 256 KB; at most the run's max_total_bytes).
    pub max_state_bytes: Option<u64>,
    /// Bernoulli prior for mixed (zero-inflated) features in the hurdle naive
    /// Bayes leaf (`Laplace` default, or `TwoPart` spike-and-slab).
    #[serde(default, skip_serializing_if = "is_default_nb_prior")]
    pub nb_prior: NbPrior,
    /// Prior odds `P(H_0) / P(H_1)` of the pooled-rate spike against the
    /// class-specific `Beta(1, 1)` slab under [`NbPrior::TwoPart`] (`None` =
    /// `1.0`, finite and above `0.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nb_prior_odds: Option<f64>,
    /// Null-split test under `merit_preprune = true` (`ClassMeans` default, or
    /// `Hoeffding`). Ignored when `merit_preprune = false`.
    #[serde(default)]
    pub split_test: SplitTest,
    /// Drift adaptation by capped alternate subtrees (`None`, the default,
    /// grows none): see [`AlternateCfg`] and the module documentation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alternates: Option<AlternateCfg>,
    /// Emit `n_replaced` (`Int64`): the subtrees replaced by their alternates
    /// before the row (`false` default; refused when `alternates` is `None`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub emit_n_replaced: bool,
}

impl Default for HoeffdingTreeClassifierCfg {
    fn default() -> Self {
        Self {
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
            min_weight: 0.0,
            max_state_bytes: None,
            nb_prior: NbPrior::Laplace,
            nb_prior_odds: None,
            split_test: SplitTest::ClassMeans,
            alternates: None,
            emit_n_replaced: false,
        }
    }
}

/// Packed bytes of one leaf beside its observers.
#[inline]
fn clf_leaf_bytes(n_classes: usize) -> u64 {
    CLF_LEAF_FIXED_BYTES.saturating_add(8u64.saturating_mul(n_classes as u64))
}

/// Packed structural bytes of a classifier tree (excluding active observers).
pub fn clf_struct_bytes(n_classes: usize, n_leaves: usize, n_branches: usize) -> u64 {
    let c = n_classes as u64;
    let l = n_leaves as u64;
    let b = n_branches as u64;
    let leaf_bytes = CLF_LEAF_FIXED_BYTES.saturating_add(8u64.saturating_mul(c));
    CLF_HEADER_BYTES
        .saturating_add(8u64.saturating_mul(c))
        .saturating_add(CLF_BRANCH_BYTES.saturating_mul(b))
        .saturating_add(leaf_bytes.saturating_mul(l))
}

/// Packed observer reserve for one active classifier leaf (`40 * k * C +
/// 8 * C`): its Gaussian observers and each class's squared-weight sum.
pub fn clf_obs_reserve(n_features: usize, n_classes: usize) -> u64 {
    GAUSSIAN_OBS_BYTES
        .saturating_mul(n_features as u64)
        .saturating_mul(n_classes as u64)
        .saturating_add(CLF_W2_BYTES.saturating_mul(n_classes as u64))
}

/// Packed bytes one mixed feature adds to an active leaf under the hurdle:
/// its classes' nonzero statistics (`24 C`) and its index (`4`).
pub fn hurdle_feature_bytes(n_classes: usize) -> u64 {
    NZ_OBS_BYTES
        .saturating_mul(n_classes as u64)
        .saturating_add(CLF_MIXED_INDEX_BYTES)
}

impl HoeffdingTreeClassifierCfg {
    /// Whether naive Bayes is the hurdle on a feature that mixes zeros and
    /// nonzeros: under `merit_preprune` with a naive Bayes leaf prediction.
    #[inline]
    fn hurdle(&self) -> bool {
        self.merit_preprune && self.leaf_prediction != LeafPrediction::MajorityClass
    }

    /// Active per-group cap in bytes (`DEFAULT_STATE_BYTES` when unset).
    pub fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(DEFAULT_STATE_BYTES)
    }

    /// Minimum bytes needed for a single active root leaf with observers
    /// (and, under `alternates`, its watch and the drift counters).
    pub fn min_state_bytes(&self) -> u64 {
        let base = clf_struct_bytes(self.n_classes, 1, 0)
            .saturating_add(clf_obs_reserve(self.n_features, self.n_classes));
        if self.alternates.is_some() {
            base.saturating_add(crate::tree_drift::COUNTER_BYTES + crate::tree_drift::WATCH_BYTES)
        } else {
            base
        }
    }

    /// Packed bytes an alternate subtree's first leaf takes: the leaf, its
    /// observers' reserve and the alternate's own fields.
    pub fn alt_leaf_bytes(&self) -> u64 {
        clf_leaf_bytes(self.n_classes)
            .saturating_add(clf_obs_reserve(self.n_features, self.n_classes))
            .saturating_add(crate::tree_drift::ALT_BYTES)
            .saturating_add(crate::tree_drift::WATCH_BYTES)
    }

    /// Effective prior odds `P(H_0) / P(H_1)` under [`NbPrior::TwoPart`]
    /// ([`DEFAULT_NB_PRIOR_ODDS`] when unset).
    #[inline]
    pub fn effective_nb_prior_odds(&self) -> f64 {
        self.nb_prior_odds.unwrap_or(DEFAULT_NB_PRIOR_ODDS)
    }

    fn effective_max_depth(&self) -> usize {
        self.max_depth.unwrap_or(DEFAULT_MAX_DEPTH)
    }

    pub fn validate(&self) -> Result<(), String> {
        let k_name = "hoeffding_tree_classifier";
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
        match self.nb_prior {
            NbPrior::Laplace => {
                if self.nb_prior_odds.is_some() {
                    no.refuse(format!(
                        "{k_name}: nb_prior_odds applies only when nb_prior is \"two_part\", not \
                         \"laplace\". Set nb_prior=\"two_part\", or leave nb_prior_odds out."
                    ));
                }
            }
            NbPrior::TwoPart => {
                if !self.merit_preprune {
                    no.refuse(format!(
                        "{k_name}: nb_prior = \"two_part\" applies only with merit_preprune = \
                         true, since the hurdle naive Bayes leaf is inactive without it. Set \
                         merit_preprune = true, or leave nb_prior at \"laplace\"."
                    ));
                }
                if self.leaf_prediction == LeafPrediction::MajorityClass {
                    no.refuse(format!(
                        "{k_name}: nb_prior = \"two_part\" applies only when leaf_prediction is \
                         \"adaptive\" or \"naive_bayes\", not \"majority\". Choose a naive Bayes \
                         leaf prediction, or leave nb_prior at \"laplace\"."
                    ));
                }
                if let Some(odds) = self.nb_prior_odds
                    && !(odds.is_finite() && odds > 0.0)
                {
                    no.refuse(format!(
                        "{k_name}: nb_prior_odds must be finite and above 0, but it is {odds}. \
                         Set nb_prior_odds to the positive prior odds of the pooled rate, such as \
                         1.0."
                    ));
                }
            }
        }
        no.take(check_min_weight(k_name, self.min_weight));
        no.take(check_max_state_bytes(k_name, self.max_state_bytes));
        if let Some(alt) = &self.alternates {
            alt.check(k_name, &mut no);
            if self.n_features >= 1 && self.n_classes >= 2 && self.max_state_bytes != Some(0) {
                let need = self.alt_leaf_bytes();
                let budget = alt.budget(self.cap());
                if alt.share > 0.0 && alt.share < 1.0 && need > budget {
                    no.refuse(format!(
                        "{k_name}: an alternate subtree's first leaf with {} features and {} \
                         classes needs {need} bytes, but alternate_share = {} of {} leaves {budget} \
                         bytes. Raise alternate_share or max_state_bytes, or use fewer features \
                         or classes.",
                        self.n_features,
                        self.n_classes,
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
        if self.n_features >= 1 && self.n_classes >= 2 && self.max_state_bytes != Some(0) {
            let need = self.min_state_bytes();
            let cap = self.cap();
            if need > cap {
                no.refuse(format!(
                    "{k_name}: one active leaf with {} features and {} classes needs {need} \
                     bytes, past {cap_w0}. {raise_w} or use fewer features or classes.",
                    self.n_features,
                    self.n_classes,
                    cap_w0 = crate::cap_words::cap_paren(cap),
                    raise_w = crate::cap_words::raise_at_least(need)
                ));
            }
        }
        no.finish()
    }
}

/// Reference to either an internal branch or a leaf in a tree's arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum NodeRef {
    Branch(u32),
    Leaf(u32),
}

/// Internal split node in [`HoeffdingTreeClassifier`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct ClfBranch {
    feature: u32,
    threshold: f64,
    left: NodeRef,
    right: NodeRef,
}

/// A node's watch under `alternates`: its error flag, and its alternate
/// subtree while one grows.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
struct ClfWatch {
    rise: ErrorRise,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    alt: Option<ClfAlt>,
}

/// An alternate subtree: its root and its race against the subtree it
/// shadows.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct ClfAlt {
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

/// Leaf node in [`HoeffdingTreeClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct ClfLeaf {
    /// Class weight distribution (`len == n_classes`).
    counts: Vec<f64>,
    /// Per-feature, per-class Gaussian observers (`len == n_features * n_classes`),
    /// allocated lazily on the leaf's first learned row while `active`.
    obs: Option<Vec<GaussianObs>>,
    /// Depth of this leaf from the root (`0` at root).
    depth: u16,
    /// Total leaf weight at the last split attempt.
    last_split_attempt: f64,
    /// Cumulative weight where majority-class predicted correctly (`adaptive`
    /// without `merit_preprune`, river's rule; 0 and unwritten under it).
    #[serde(default, skip_serializing_if = "is_zero")]
    mc_correct: f64,
    /// Cumulative weight where naive Bayes predicted correctly (`adaptive`
    /// without `merit_preprune`; 0 and unwritten under it).
    #[serde(default, skip_serializing_if = "is_zero")]
    nb_correct: f64,
    /// Whether this leaf is currently updating observers and eligible to split.
    active: bool,
    /// Whether this leaf was deactivated by the memory cap (and may reactivate).
    capped: bool,
    /// Per-class sum of the squared weights the observers saw (Kish's `W2`;
    /// `len == n_classes` while `obs` lives, empty and unwritten otherwise).
    /// One per class serves every feature: a row of class `c` updates every
    /// feature's class-`c` observer at the same weight. A state saved before
    /// it (schema 72) loads with `w2 = W`, exact at unit weights. Last, so a
    /// leaf without it is the old form in either encoding.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    w2: Vec<f64>,
    /// The adaptive leaf's lean, numerator: `A = sum w <b - s, e_y - s>`
    /// over the rows it predicted, `s` its shares and `b` naive Bayes'
    /// probabilities as read before the row (`adaptive` under
    /// `merit_preprune`; 0 and unwritten otherwise). Of either sign.
    #[serde(default, skip_serializing_if = "is_zero")]
    mix_cov: f64,
    /// Its denominator: `B = sum w |b - s|^2`, at least 0.
    #[serde(default, skip_serializing_if = "is_zero")]
    mix_var: f64,
    /// The features this leaf's observers have seen both an exact zero and a
    /// nonzero value on, ascending (the hurdle naive Bayes leaf, under
    /// `merit_preprune` with a naive Bayes leaf prediction). Empty while
    /// `obs` is `None`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    mixed: Vec<u32>,
    /// Per mixed feature (in `mixed`'s order) and class, the statistics of
    /// the class's nonzero values, each clipped to the span of those before
    /// it (`len == mixed.len() * n_classes`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    nz: Vec<NzObs>,
    /// A leaf whose observers learned before the hurdle was kept (schema 72)
    /// and whose rows may have mixed zeros and nonzeros on a feature that the
    /// observers cannot tell: its naive Bayes stays the plain Gaussian until
    /// its observers start again (a split, a cap).
    #[serde(default, skip_serializing_if = "is_false")]
    plain_nb: bool,
    /// Observed squared-weight sum `W2` at the last split attempt under
    /// `merit_preprune` (paired with `last_split_attempt` = `W_at` for
    /// incremental Kish scheduling `(W - W_at)^2 / (W2 - W2_at) >= grace_period`).
    #[serde(default, skip_serializing_if = "is_zero")]
    last_split_attempt_w2: f64,
}

#[inline]
#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_zero(v: &f64) -> bool {
    *v == 0.0 && v.is_sign_positive()
}

#[inline]
#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_false(b: &bool) -> bool {
    !*b
}

impl ClfLeaf {
    fn new(depth: u16, counts: Vec<f64>, merit_preprune: bool) -> Self {
        let last = if merit_preprune {
            0.0
        } else {
            sum_slice(&counts)
        };
        Self {
            counts,
            obs: None,
            depth,
            last_split_attempt: last,
            mc_correct: 0.0,
            nb_correct: 0.0,
            active: true,
            capped: false,
            w2: Vec::new(),
            mix_cov: 0.0,
            mix_var: 0.0,
            mixed: Vec::new(),
            nz: Vec::new(),
            plain_nb: false,
            last_split_attempt_w2: 0.0,
        }
    }

    /// Observed `(W, W2)` totals of the rows seen by this leaf's active
    /// observers (`(0.0, 0.0)` while observers are absent or empty).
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

    /// Kish effective sample size `W^2 / W2` of the rows seen by this leaf's
    /// active observers (`0.0` while observers are absent or empty).
    #[inline]
    fn obs_kish_n(&self, nc: usize) -> f64 {
        let (w, w2) = self.obs_w_w2(nc);
        crate::hoeffding_tree_regressor::qo::kish_n(w, w2)
    }

    /// Packed bytes of the leaf's nonzero statistics: `24 C + 4` a mixed
    /// feature.
    #[inline]
    fn hurdle_bytes(&self, nc: usize) -> u64 {
        hurdle_feature_bytes(nc).saturating_mul(self.mixed.len() as u64)
    }

    #[inline]
    fn total(&self) -> f64 {
        sum_slice(&self.counts)
    }

    /// The squared-weight sum that observer `o` of class `c` is read with:
    /// the class's `W2` under the pre-prune (weights as importances), or the
    /// observer's own weight under river's rule (weights as counts), which
    /// makes [`GaussianObs::var_w2`] river's `s / (n - 1)` to the bit.
    #[inline]
    fn w2_of(&self, kish: bool, c: usize, o: &GaussianObs) -> f64 {
        if kish { self.w2[c] } else { o.n }
    }

    /// Drop the observers, their squared weights and their nonzero
    /// statistics together.
    #[inline]
    fn drop_obs(&mut self) {
        self.obs = None;
        self.w2 = Vec::new();
        self.mixed = Vec::new();
        self.nz = Vec::new();
        self.plain_nb = false;
    }

    /// Promise metric: weight the majority class gets wrong (`total - max(counts)`).
    #[inline]
    fn promise(&self) -> f64 {
        let mut tot = 0.0;
        let mut mx = 0.0;
        for &c in &self.counts {
            tot += c;
            if c > mx {
                mx = c;
            }
        }
        tot - mx
    }
}

/// The weight and squared-weight sum of `k` rows at weight `weight`: `(k w,
/// k w^2)`, or one row's `(w, w^2)` where `k w` is not finite.
#[inline]
pub(crate) fn repeated_weights(weight: f64, k: u64) -> (f64, f64) {
    let kf = k as f64;
    let w = weight * kf;
    if w.is_finite() {
        let w2 = kf * (weight * weight);
        (w, if w2.is_finite() { w2 } else { f64::MAX })
    } else {
        (weight, weight * weight)
    }
}

/// What every class's hurdle factor on one mixed feature shares
/// ([`HoeffdingTreeClassifier::hurdle_term`]): the leaf's mean row weight,
/// for a nonzero value the pooled nonzero mean and variance (`vbar`,
/// 0 where the Gaussian factor is dropped), and under [`NbPrior::TwoPart`]
/// the leaf's pooled firing-rate quantities.
struct HurdlePool {
    d_leaf: f64,
    pm: f64,
    vbar: f64,
    two_part: Option<TwoPartPool>,
}

impl HurdlePool {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn of(
        cfg: &HoeffdingTreeClassifierCfg,
        leaf: &ClfLeaf,
        obs: &[GaussianObs],
        nc: usize,
        j: usize,
        f: usize,
        xf: f64,
    ) -> Self {
        switches::pool();
        let col = &obs[f * nc..(f + 1) * nc];
        let (mut w, mut w2) = (0.0, 0.0);
        for (o, &w2c) in col.iter().zip(&leaf.w2[..nc]) {
            w += o.n;
            w2 += w2c;
        }
        let d_leaf = if w > 0.0 { w2 / w } else { 1.0 };
        let use_two_part = cfg.nb_prior == NbPrior::TwoPart;
        if xf == 0.0 {
            let two_part = use_two_part.then(|| {
                let mut w_nz = 0.0;
                for z in &leaf.nz[j * nc..(j + 1) * nc] {
                    w_nz += z.n;
                }
                TwoPartPool::new(w, w_nz, d_leaf, cfg.effective_nb_prior_odds())
            });
            return Self {
                d_leaf,
                pm: 0.0,
                vbar: 0.0,
                two_part,
            };
        }
        let (pn, pm, ps) = pooled(&leaf.nz[j * nc..(j + 1) * nc]);
        let two_part =
            use_two_part.then(|| TwoPartPool::new(w, pn, d_leaf, cfg.effective_nb_prior_odds()));
        let pden = pn - d_leaf;
        let vbar = if pden > 0.0 && ps > 0.0 {
            ps / pden
        } else {
            0.0
        };
        let vbar = if vbar.is_finite() { vbar } else { 0.0 };
        Self {
            d_leaf,
            pm,
            vbar,
            two_part,
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn term(
        &self,
        leaf: &ClfLeaf,
        obs: &[GaussianObs],
        nc: usize,
        j: usize,
        f: usize,
        c: usize,
        xf: f64,
    ) -> f64 {
        let o = &obs[f * nc + c];
        let d = if o.n > 0.0 {
            leaf.w2[c] / o.n
        } else {
            self.d_leaf
        };
        let z = leaf.nz[j * nc + c];
        let p = if let Some(tp) = self.two_part {
            let (p_nz, p_zero) = tp.predictive(o.n, z.n, d);
            if xf == 0.0 {
                return libm::log(p_zero);
            }
            p_nz
        } else {
            let den = o.n + HURDLE_M * d;
            if xf == 0.0 {
                return libm::log((o.n - z.n + HURDLE_M * (1.0 - HURDLE_Q) * d) / den);
            }
            (z.n + HURDLE_M * HURDLE_Q * d) / den
        };
        if self.vbar <= 0.0 {
            return libm::log(p);
        }
        let mean = if z.n > 0.0 { z.mean } else { self.pm };
        let var = (z.s + HURDLE_NU0 * d * self.vbar) / (z.n - d + HURDLE_NU0 * d);
        // `ln p + ln N(x; mean, var)` in one logarithm, `ln p - ln sqrt(var)
        // = -ln(var / p^2) / 2`, where the quotient is finite and positive.
        let t = var / (p * p);
        if var > 0.0 && t > 0.0 && t.is_finite() {
            let dx = xf - mean;
            let q = dx * dx / (-2.0 * var);
            return if q.is_finite() {
                q - HALF_LOG_TAU - 0.5 * libm::log(t)
            } else {
                f64::NEG_INFINITY
            };
        }
        libm::log(p) + switches::log_pdf_at(xf, mean, var)
    }
}

/// Whether every value a feature's class observers have seen is an exact zero;
/// `None` before a row. Read from every class: an observer holds clipped
/// values, so one class's nonzero values can all sit at 0. All classes' cannot,
/// for a value is clipped only where the values before it have spread.
#[cold]
#[inline(never)]
fn all_zero(col: &[GaussianObs]) -> Option<bool> {
    let mut seen = None;
    for o in col {
        if o.n > 0.0 {
            if o.min != 0.0 || o.max != 0.0 {
                return Some(false);
            }
            seen = Some(true);
        }
    }
    seen
}

/// Chan's merge of the classes' nonzero statistics: their pooled weight,
/// mean and sum of squared deviations.
fn pooled(nz: &[NzObs]) -> (f64, f64, f64) {
    let (mut n, mut mean, mut s) = (0.0, 0.0, 0.0);
    for o in nz {
        if o.n <= 0.0 {
            continue;
        }
        if n == 0.0 {
            (n, mean, s) = (o.n, o.mean, o.s);
            continue;
        }
        let tot = n + o.n;
        let dlt = o.mean - mean;
        s = s + o.s + dlt * dlt * (n * (o.n / tot));
        mean += dlt * (o.n / tot);
        n = tot;
    }
    (n, mean, s)
}

#[inline]
fn sum_slice(xs: &[f64]) -> f64 {
    let mut s = 0.0;
    for &x in xs {
        s += x;
    }
    s
}

struct SplitCand {
    merit: f64,
    feature: usize,
    threshold: f64,
    left: Vec<f64>,
    right: Vec<f64>,
}

/// Online Hoeffding tree classifier (see module documentation).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HoeffdingTreeClassifier {
    pub(crate) cfg: HoeffdingTreeClassifierCfg,
    leaves: Vec<ClfLeaf>,
    branches: Vec<ClfBranch>,
    root: NodeRef,
    /// Accumulated positive weight over all accepted rows (labeled or not): `n_eff`.
    w_sum: f64,
    /// Accumulated positive weight over rows with a valid class label.
    labeled_weight: f64,
    /// Count of labeled positive-weight rows learned (drives deterministic cap rechecks).
    rows_learned: u64,
    /// The next row's squared-weight sum where it stands for `k` rows of one
    /// weight `w` (an ensemble's resampling count: `k w^2` beside its weight
    /// `k w`), taken by that row's step; `None` for one row, `w^2`. Never
    /// saved: it lives only between [`Self::step_repeated_into`] and the
    /// step it makes.
    #[serde(skip)]
    pending_w2: Option<f64>,
    /// Legacy `2.1.0` split rules (unclipped cut grid, no causal observer
    /// clipping, Gini range `1.0`, tie-arm bypass without null-split
    /// enforcement, and `Hoeffding` null test), activated only when restoring a
    /// schema `<= 73` state under `merit_preprune = true` (STC-01). Always
    /// `false` on fresh schema-74 trees and omitted from serialization when
    /// `false`.
    #[serde(default, skip_serializing_if = "is_false")]
    legacy_v210_split_rules: bool,
    /// Under `alternates`, each branch's watch (`len == branches.len()`):
    /// its error flag and, on a branch of the main tree, its alternate.
    /// Empty and unwritten without `alternates`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    watches: Vec<ClfWatch>,
    /// Under `alternates`, each leaf's watch (`len == leaves.len()`): its
    /// error flag and, on a leaf of the main tree, its alternate. A leaf
    /// that splits hands its watch to its branch. Empty and unwritten
    /// without `alternates`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    leaf_watches: Vec<ClfWatch>,
    /// Under `alternates`, the alternates grown, swapped in and pruned.
    #[serde(default, skip_serializing_if = "DriftCounts::is_zero")]
    drift_counts: DriftCounts,
}

impl HoeffdingTreeClassifier {
    pub fn new(cfg: HoeffdingTreeClassifierCfg) -> Result<Self, String> {
        cfg.validate()?;
        let root_leaf = ClfLeaf::new(0, vec![0.0; cfg.n_classes], cfg.merit_preprune);
        let cfg_alt = cfg.alternates.is_some();
        Ok(Self {
            cfg,
            leaves: vec![root_leaf],
            branches: Vec::new(),
            root: NodeRef::Leaf(0),
            w_sum: 0.0,
            labeled_weight: 0.0,
            rows_learned: 0,
            pending_w2: None,
            legacy_v210_split_rules: false,
            watches: Vec::new(),
            leaf_watches: if cfg_alt {
                vec![ClfWatch::default()]
            } else {
                Vec::new()
            },
            drift_counts: DriftCounts::default(),
        })
    }

    /// Whether this tree runs the legacy `2.1.0` split rules (restored from a
    /// schema `<= 73` state under `merit_preprune = true`).
    pub fn is_legacy_v210_split_rules(&self) -> bool {
        self.legacy_v210_split_rules
    }

    pub fn cfg(&self) -> &HoeffdingTreeClassifierCfg {
        &self.cfg
    }

    /// Accumulated weight before the next row (`n_eff`, hard rule 8).
    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    /// Accumulated weight of labeled rows.
    pub fn labeled_weight(&self) -> f64 {
        self.labeled_weight
    }

    /// Total nodes (`leaves + branches`).
    pub fn n_nodes(&self) -> usize {
        self.leaves.len() + self.branches.len()
    }

    /// Number of leaves in the tree.
    pub fn n_leaves(&self) -> usize {
        self.leaves.len()
    }

    /// Number of currently active leaves.
    pub fn n_active_leaves(&self) -> usize {
        self.leaves.iter().filter(|l| l.active).count()
    }

    /// Exact packed state bytes currently used by the tree.
    pub fn state_bytes(&self) -> u64 {
        let with_obs = self.leaves.iter().filter(|l| l.obs.is_some()).count() as u64;
        self.struct_bytes_with(0, 0, 0)
            + with_obs * clf_obs_reserve(self.cfg.n_features, self.cfg.n_classes)
            + self.hurdle_bytes()
    }

    /// Packed bytes of every leaf's nonzero statistics.
    fn hurdle_bytes(&self) -> u64 {
        let nc = self.cfg.n_classes;
        self.leaves
            .iter()
            .fold(0u64, |a, l| a.saturating_add(l.hurdle_bytes(nc)))
    }

    /// Worst-case packed bytes reserved for all currently active leaves.
    pub fn reserved_bytes(&self) -> u64 {
        let active = self.n_active_leaves() as u64;
        self.struct_bytes_with(0, 0, 0)
            + active * clf_obs_reserve(self.cfg.n_features, self.cfg.n_classes)
            + self.hurdle_bytes()
    }

    /// One step for `k` copies of a row at weight `weight` (an ensemble's
    /// resampling count): its weight `k w`, a frequency weight, and its
    /// squared-weight sum `k w^2`, so Kish's `n` counts the `k` rows, where
    /// one row at weight `k w` would count one.
    pub(crate) fn step_repeated_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        k: u64,
        out: &mut Step,
    ) {
        let (w, w2) = repeated_weights(weight, k);
        self.pending_w2 = Some(w2);
        OnlineModel::step_into(self, x, y, d_clock, w, out);
        self.pending_w2 = None;
    }

    pub(crate) fn shrink_to_cap(&mut self, cap: Option<u64>) {
        self.cfg.max_state_bytes = cap;
        self.fit_alternates_to_cap();
        self.enforce_cap();
    }

    pub(crate) fn is_sound(&self) -> bool {
        self.cfg.validate().is_ok() && self.has_shape()
    }

    /// Output names matching `ew_class`: `class`, then `p_<name>` per class.
    pub fn labels(classes: &[String]) -> Vec<String> {
        let mut out = Vec::with_capacity(1 + classes.len());
        out.push("class".to_string());
        out.extend(classes.iter().map(|c| format!("p_{c}")));
        out
    }

    #[inline]
    fn parse_label(&self, y: &[Option<f64>]) -> Option<usize> {
        let v = y.first().copied().flatten()?;
        if v.is_finite() && v >= 0.0 && v.fract() == 0.0 && v < self.cfg.n_classes as f64 {
            Some(v as usize)
        } else {
            None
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

    /// Whether `leaf` has gathered at least `nb_threshold` evidence: Kish
    /// effective sample size of its observed rows under `merit_preprune`, or
    /// total leaf weight without it.
    #[inline]
    fn reaches_nb_threshold(&self, leaf: &ClfLeaf) -> bool {
        if self.cfg.merit_preprune {
            leaf.obs_kish_n(self.cfg.n_classes) >= self.cfg.nb_threshold
        } else {
            leaf.total() >= self.cfg.nb_threshold
        }
    }

    /// The weight `a` in `[0, 1]` the leaf's read gives naive Bayes against
    /// its majority shares, `s + a (b - s)`: 0 or 1 except for the adaptive
    /// leaf under the pre-prune.
    #[inline]
    fn nb_lean(&self, leaf: &ClfLeaf) -> f64 {
        if !leaf.active {
            return 0.0;
        }
        let on = |b: bool| if b { 1.0 } else { 0.0 };
        match self.cfg.leaf_prediction {
            LeafPrediction::MajorityClass => 0.0,
            LeafPrediction::NaiveBayes => on(self.reaches_nb_threshold(leaf)),
            // Under the pre-prune the lean that minimises the leaf's
            // prequential Brier score, clamped to [0, 1]; a leaf with no
            // evidence (`B == 0`) predicts its shares (hard rule 9: the
            // ratio is guarded, and a NaN leans nowhere).
            LeafPrediction::NaiveBayesAdaptive if self.cfg.merit_preprune => {
                let r = if leaf.mix_var > 0.0 {
                    leaf.mix_cov / leaf.mix_var
                } else {
                    0.0
                };
                if r > 0.0 { r.min(1.0) } else { 0.0 }
            }
            LeafPrediction::NaiveBayesAdaptive => on(leaf.nb_correct >= leaf.mc_correct),
        }
    }

    /// Argmax class under Gaussian naive Bayes without allocating.
    fn nb_class(&self, leaf: &ClfLeaf, x: &[f64]) -> Option<usize> {
        let tot = leaf.total();
        if tot <= 0.0 {
            return None;
        }
        let nc = self.cfg.n_classes;
        let scored = Self::nb_scored(&self.cfg, leaf);
        let mut best: Option<usize> = None;
        let mut best_v = f64::NEG_INFINITY;
        for c in 0..nc {
            if leaf.counts[c] <= 0.0 {
                continue;
            }
            let v = Self::nb_log_score(&self.cfg, leaf, x, c, tot, scored);
            if v > best_v {
                best_v = v;
                best = Some(c);
            }
        }
        if best.is_none() && self.cfg.merit_preprune {
            return self.nb_class_finite_terms(leaf, x, tot, scored);
        }
        best
    }

    /// Cold fallback for [`Self::nb_class`] when every class's log score
    /// overflowed to `-inf`: omits any feature whose density overflows to
    /// `-inf` for every class with weight (preserving shared terms across
    /// classes).
    #[cold]
    #[inline(never)]
    fn nb_class_finite_terms(
        &self,
        leaf: &ClfLeaf,
        x: &[f64],
        tot: f64,
        scored: Option<u64>,
    ) -> Option<usize> {
        switches::slow_read();
        let nc = self.cfg.n_classes;
        let mut best: Option<usize> = None;
        let mut best_v = f64::NEG_INFINITY;
        for c in 0..nc {
            if leaf.counts[c] <= 0.0 {
                continue;
            }
            let v = Self::nb_log_score_finite_terms(&self.cfg, leaf, x, c, tot, scored);
            if v > best_v {
                best_v = v;
                best = Some(c);
            }
        }
        best
    }

    /// Class `c`'s naive Bayes log score: its log prior and, for each feature
    /// on which every class with weight has a positive variance, its log
    /// density. A feature some class cannot score is left out of every
    /// class's sum, so the sums are over the same terms (review 584 M20-10:
    /// a class of one row scored at its prior alone against the others' sums
    /// of log densities, and won on enough features); a density that
    /// overflows to `-inf` counts as `-inf` (when every class overflows on a
    /// feature, the cold fallback omits that feature from every class's sum).
    ///
    /// `scored` is [`Self::nb_scored`]'s mask for the leaf, read once for
    /// every class's score: which features every class with weight can
    /// score depends on the leaf alone.
    fn nb_log_score(
        cfg: &HoeffdingTreeClassifierCfg,
        leaf: &ClfLeaf,
        x: &[f64],
        c: usize,
        tot: f64,
        scored: Option<u64>,
    ) -> f64 {
        let (nc, k) = (cfg.n_classes, cfg.n_features);
        let mut v = libm::log(leaf.counts[c] / tot);
        if let Some(obs) = leaf.obs.as_deref() {
            if !leaf.mixed.is_empty() {
                return v + Self::nb_hurdle_sum(cfg, leaf, obs, nc, x, c, scored, false);
            }
            if cfg.merit_preprune {
                let d_c = obs[c].var_denom(leaf.w2[c]);
                for (f, &xf) in x.iter().enumerate().take(k) {
                    let takes = match scored {
                        Some(mask) => (mask >> f) & 1 == 1,
                        None => Self::nb_scores_feature(leaf, obs, nc, f),
                    };
                    if takes {
                        v += obs[f * nc + c].log_pdf_at_denom(xf, d_c);
                    }
                }
            } else {
                for (f, &xf) in x.iter().enumerate().take(k) {
                    // river's rule, kept for parity with it: a density that
                    // is not finite is left out of this class's sum alone.
                    let lp = obs[f * nc + c].log_pdf(xf);
                    if lp.is_finite() {
                        v += lp;
                    }
                }
            }
        }
        v
    }

    /// Cold counterpart to [`Self::nb_log_score`] under `merit_preprune`:
    /// leaves out any feature whose log density overflows to `-inf` for every
    /// seen class on `x`, keeping every included feature shared across all
    /// seen classes.
    #[cold]
    #[inline(never)]
    fn nb_log_score_finite_terms(
        cfg: &HoeffdingTreeClassifierCfg,
        leaf: &ClfLeaf,
        x: &[f64],
        c: usize,
        tot: f64,
        scored: Option<u64>,
    ) -> f64 {
        let (nc, k) = (cfg.n_classes, cfg.n_features);
        let mut v = libm::log(leaf.counts[c] / tot);
        if let Some(obs) = leaf.obs.as_deref() {
            if !leaf.mixed.is_empty() {
                return v + Self::nb_hurdle_sum(cfg, leaf, obs, nc, x, c, scored, true);
            }
            for (f, &xf) in x.iter().enumerate().take(k) {
                let takes = match scored {
                    Some(mask) => (mask >> f) & 1 == 1,
                    None => Self::nb_scores_feature(leaf, obs, nc, f),
                };
                if takes
                    && (0..nc).any(|cc| {
                        leaf.counts[cc] > 0.0
                            && obs[f * nc + cc].log_pdf_w2(xf, leaf.w2[cc]).is_finite()
                    })
                {
                    v += obs[f * nc + c].log_pdf_w2(xf, leaf.w2[c]);
                }
            }
        }
        v
    }

    /// Class `c`'s sum of log factors over the features of a leaf with mixed
    /// features (the hurdle): a mixed feature's [`Self::hurdle_term`], every
    /// other feature's Gaussian density as [`Self::nb_log_score`] takes it.
    /// With `finite`, a feature whose factor is `-inf` for every class with
    /// weight is left out, as [`Self::nb_log_score_finite_terms`] does.
    #[allow(clippy::too_many_arguments)]
    fn nb_hurdle_sum(
        cfg: &HoeffdingTreeClassifierCfg,
        leaf: &ClfLeaf,
        obs: &[GaussianObs],
        nc: usize,
        x: &[f64],
        c: usize,
        scored: Option<u64>,
        finite: bool,
    ) -> f64 {
        let k = obs.len() / nc;
        let mut v = 0.0;
        let mut j = 0usize;
        for (f, &xf) in x.iter().enumerate().take(k) {
            if j < leaf.mixed.len() && leaf.mixed[j] as usize == f {
                if !finite
                    || (0..nc).any(|cc| {
                        leaf.counts[cc] > 0.0
                            && Self::hurdle_term(cfg, leaf, obs, nc, j, f, cc, xf).is_finite()
                    })
                {
                    v += Self::hurdle_term(cfg, leaf, obs, nc, j, f, c, xf);
                }
                j += 1;
                continue;
            }
            let takes = match scored {
                Some(mask) => (mask >> f) & 1 == 1,
                None => Self::nb_scores_feature(leaf, obs, nc, f),
            };
            if takes
                && (!finite
                    || (0..nc).any(|cc| {
                        leaf.counts[cc] > 0.0
                            && obs[f * nc + cc].log_pdf_w2(xf, leaf.w2[cc]).is_finite()
                    }))
            {
                v += obs[f * nc + c].log_pdf_w2(xf, leaf.w2[c]);
            }
        }
        v
    }

    /// Class `c`'s log factor for mixed feature `f` (slot `j` of the leaf's
    /// `mixed`) at `x`: the hurdle. With `n` the class's observed weight,
    /// `d = W2_c / n` its mean row weight (the leaf's `W2 / W` while it has
    /// none), and `(n+, mean+, S+)` the statistics of its nonzero values,
    ///
    /// ```text
    /// p      = (n+ + m q d) / (n + m d)                      m = 2, q = 1/2
    /// x = 0:   ln(1 - p)
    /// x != 0:  ln p + ln N(x; mean+, (S+ + nu0 d vbar) / (n+ - d + nu0 d))   nu0 = 5
    /// ```
    ///
    /// with `vbar = S / (N - W2 / W)` the variance of every class's nonzero
    /// values pooled (Chan's merge, `S` and `N` their pooled sum of squares
    /// and weight) and `mean+` the pooled mean for a class with none. Under
    /// [`NbPrior::TwoPart`], `p` and `1 - p` instead mix the leaf's pooled
    /// nonzero rate `q_hat` against the `Beta(1, 1)` rate by exact marginal
    /// likelihood ratio weighted by `nb_prior_odds`. Where `vbar` is 0 (the
    /// leaf's nonzero values are one constant, a 0/1 indicator, or one row)
    /// the Gaussian factor is the same for every class and is dropped.
    #[allow(clippy::too_many_arguments)]
    fn hurdle_term(
        cfg: &HoeffdingTreeClassifierCfg,
        leaf: &ClfLeaf,
        obs: &[GaussianObs],
        nc: usize,
        j: usize,
        f: usize,
        c: usize,
        xf: f64,
    ) -> f64 {
        HurdlePool::of(cfg, leaf, obs, nc, j, f, xf).term(leaf, obs, nc, j, f, c, xf)
    }

    /// Every class's naive Bayes log score at a leaf with mixed features,
    /// into `out[c]` (`-inf` for a class without weight): the sums of
    /// [`Self::nb_log_score`] (the same terms, added in the same order), the
    /// features taken in the outer loop so a mixed feature's pooled
    /// statistics are read once a row, not once a class.
    fn nb_hurdle_all(
        cfg: &HoeffdingTreeClassifierCfg,
        leaf: &ClfLeaf,
        obs: &[GaussianObs],
        x: &[f64],
        scored: Option<u64>,
        out: &mut [f64],
    ) {
        let (nc, k) = (cfg.n_classes, cfg.n_features);
        out[..nc].fill(0.0);
        let mut j = 0usize;
        for (f, &xf) in x.iter().enumerate().take(k) {
            if j < leaf.mixed.len() && leaf.mixed[j] as usize == f {
                let pool = HurdlePool::of(cfg, leaf, obs, nc, j, f, xf);
                for (c, (o, &n)) in out.iter_mut().zip(&leaf.counts[..nc]).enumerate() {
                    if n > 0.0 {
                        *o += pool.term(leaf, obs, nc, j, f, c, xf);
                    }
                }
                j += 1;
                continue;
            }
            let takes = match scored {
                Some(mask) => (mask >> f) & 1 == 1,
                None => Self::nb_scores_feature(leaf, obs, nc, f),
            };
            if takes {
                for c in 0..nc {
                    if leaf.counts[c] > 0.0 {
                        out[c] += obs[f * nc + c].log_pdf_w2(xf, leaf.w2[c]);
                    }
                }
            }
        }
        let tot = leaf.total();
        for (o, &n) in out.iter_mut().zip(&leaf.counts[..nc]) {
            *o = if n > 0.0 {
                libm::log(n / tot) + *o
            } else {
                f64::NEG_INFINITY
            };
        }
    }

    /// Write majority-class `[class, p_0, ..., p_{C-1}]` from `leaf.counts`.
    #[inline]
    fn write_majority_into(leaf: &ClfLeaf, nc: usize, tot: f64, out: &mut Step) {
        let mut best = 0usize;
        for c in 1..nc {
            if leaf.counts[c] > leaf.counts[best] {
                best = c;
            }
        }
        out.pred[0] = best as f64;
        for c in 0..nc {
            out.pred[1 + c] = leaf.counts[c] / tot;
        }
    }

    /// Cold fallback for [`Self::score_into`] when every class's naive Bayes
    /// log score overflowed to `-inf`: retries without all-`-inf` features,
    /// and falls back to the leaf's majority shares (returning `None` for the
    /// naive Bayes class) if cross-feature `-inf` still leaves no finite score.
    #[cold]
    #[inline(never)]
    fn score_nb_overflow_fallback(
        &self,
        leaf: &ClfLeaf,
        x: &[f64],
        tot: f64,
        scored: Option<u64>,
        out: &mut Step,
    ) -> Option<usize> {
        switches::slow_read();
        let nc = self.cfg.n_classes;
        if self.cfg.merit_preprune {
            let mut best = 0usize;
            let mut mx = f64::NEG_INFINITY;
            for c in 0..nc {
                if leaf.counts[c] <= 0.0 {
                    out.pred[1 + c] = f64::NEG_INFINITY;
                    continue;
                }
                let v = Self::nb_log_score_finite_terms(&self.cfg, leaf, x, c, tot, scored);
                out.pred[1 + c] = v;
                if v > mx {
                    mx = v;
                    best = c;
                }
            }
            if mx.is_finite() {
                let mut norm = 0.0;
                for c in 0..nc {
                    let v = out.pred[1 + c];
                    if v.is_finite() {
                        norm += libm::exp(v - mx);
                    }
                }
                if norm.is_finite() && norm > 0.0 {
                    out.pred[0] = best as f64;
                    for c in 0..nc {
                        let v = out.pred[1 + c];
                        out.pred[1 + c] = if v.is_finite() {
                            libm::exp(v - mx) / norm
                        } else {
                            0.0
                        };
                    }
                    return Some(best);
                }
            }
        }
        Self::write_majority_into(leaf, nc, tot, out);
        None
    }

    /// Whether naive Bayes scores feature `f` in `leaf`: every class with
    /// weight has a positive variance on it ([`Self::nb_log_score`]).
    #[inline]
    fn nb_scores_feature(leaf: &ClfLeaf, obs: &[GaussianObs], nc: usize, f: usize) -> bool {
        (0..nc).all(|cc| leaf.counts[cc] <= 0.0 || obs[f * nc + cc].var_w2(leaf.w2[cc]) > 0.0)
    }

    /// The features naive Bayes scores in `leaf` ([`Self::nb_scores_feature`])
    /// as the bits of a mask, read once a row rather than once for each
    /// class. `None` past 64 features, or without observers or under
    /// river's rule, where [`Self::nb_log_score`] asks feature by feature.
    fn nb_scored(cfg: &HoeffdingTreeClassifierCfg, leaf: &ClfLeaf) -> Option<u64> {
        let (nc, k) = (cfg.n_classes, cfg.n_features);
        let obs = leaf.obs.as_deref()?;
        if !cfg.merit_preprune || k > 64 {
            return None;
        }
        if nc <= 16 && obs.len() >= nc {
            #[cfg(test)]
            NB_SCORED_DIRECT.set(NB_SCORED_DIRECT.get() + 1);
            let mut denoms = [0.0_f64; 16];
            let mut all_seen_pos = true;
            for cc in 0..nc {
                if leaf.counts[cc] > 0.0 {
                    let d = obs[cc].var_denom(leaf.w2[cc]);
                    if d <= 0.0 {
                        all_seen_pos = false;
                        break;
                    }
                    denoms[cc] = d;
                }
            }
            if !all_seen_pos {
                return Some(0);
            }
            let mut mask = 0u64;
            for f in 0..k {
                let row = &obs[f * nc..(f + 1) * nc];
                let ok = (0..nc).all(|cc| {
                    let d = denoms[cc];
                    d == 0.0 || {
                        let s = row[cc].s;
                        if s > 1e-100 && s < 1e100 && d > 1e-100 && d < 1e100 {
                            true
                        } else {
                            #[cfg(test)]
                            NB_SCORED_DIVIDED.set(NB_SCORED_DIVIDED.get() + 1);
                            switches::slow_read();
                            row[cc].var_at_denom(d) > 0.0
                        }
                    }
                });
                if ok {
                    mask |= 1u64 << f;
                }
            }
            return Some(mask);
        }
        Some((0..k).fold(0u64, |mask, f| {
            mask | (u64::from(Self::nb_scores_feature(leaf, obs, nc, f)) << f)
        }))
    }

    /// Write `[class, p_0, ..., p_{C-1}]` into `out` without allocating.
    ///
    /// Returns the naive Bayes class it read, where it read the leaf's
    /// naive Bayes scores: [`Self::nb_class`] of the same leaf and row,
    /// which the step that learns the row then need not score again. With
    /// the row's class `y` (the step's read, the adaptive leaf under the
    /// pre-prune), it also returns the row's terms of the leaf's lean sums
    /// ([`Self::lean_terms`]) where it read naive Bayes, so the step need
    /// not keep its probabilities behind the mixture.
    fn score_into(
        &self,
        x: &[f64],
        out: &mut Step,
        y: Option<usize>,
    ) -> (Option<Option<usize>>, Option<(f64, f64)>) {
        self.score_path_into(x, out, y, None)
    }

    /// `emit_n_replaced`'s extra: the subtrees replaced by their alternates
    /// before the row, from the state as the row finds it (pre-target).
    #[inline]
    fn counts_extra(&self) -> Option<crate::Extra> {
        self.cfg.emit_n_replaced.then(|| crate::Extra::Counts {
            counts: vec![self.drift_counts.swapped as f64],
        })
    }

    /// [`Self::score_into`], and under `alternates` the read along the path
    /// that follows each race's leader, its parts in `pr` where given (a
    /// step's, `y` then the row's class rather than the lean's).
    fn score_path_into(
        &self,
        x: &[f64],
        out: &mut Step,
        y: Option<usize>,
        pr: Option<&mut drift::PathRead>,
    ) -> (Option<Option<usize>>, Option<(f64, f64)>) {
        let nc = self.cfg.n_classes;
        out.n_eff = self.w_sum;
        out.extra = self.counts_extra();
        out.pred.clear();
        if self.labeled_weight < self.cfg.min_weight || self.labeled_weight <= 0.0 {
            out.pred.resize(1 + nc, f64::NAN);
            if let Some(pr) = pr {
                pr.clear();
            }
            return (None, None);
        }
        if self.cfg.alternates.is_some() {
            return match pr {
                Some(pr) => self.path_read_into(x, out, y, pr),
                None => {
                    crate::scratch::lend(&drift::PATH, |pr| self.path_read_into(x, out, None, pr))
                }
            };
        }
        self.read_leaf_into(&self.leaves[self.leaf_of(x)], x, out, y)
    }

    /// [`Self::score_into`]'s read of one leaf, past the model's own
    /// `min_weight`: `out.pred` cleared before, of length `1 + C` after.
    fn read_leaf_into(
        &self,
        leaf: &ClfLeaf,
        x: &[f64],
        out: &mut Step,
        y: Option<usize>,
    ) -> (Option<Option<usize>>, Option<(f64, f64)>) {
        let nc = self.cfg.n_classes;
        let tot = leaf.total();
        if tot <= 0.0 {
            out.pred.resize(1 + nc, f64::NAN);
            return (None, None);
        }
        out.pred.resize(1 + nc, 0.0);
        let a = self.nb_lean(leaf);
        if a <= 0.0 {
            Self::write_majority_into(leaf, nc, tot, out);
            return (None, None);
        }
        let nb = self.write_nb_into(leaf, x, tot, out);
        let terms = y.map(|y| Self::lean_terms(leaf, tot, &out.pred[1..1 + nc], y));
        if a < 1.0 {
            // `s + a (b - s)`, its class the argmax (the first of a tie).
            let mut best = 0usize;
            for c in 0..nc {
                let s = leaf.counts[c] / tot;
                let p = s + a * (out.pred[1 + c] - s);
                out.pred[1 + c] = p;
                if p > out.pred[1 + best] {
                    best = c;
                }
            }
            out.pred[0] = best as f64;
        }
        (Some(nb), terms)
    }

    /// The read of `x` as [`OnlineModel::predict`] writes it, and, for the
    /// adaptive leaf under `merit_preprune`, the two forecasts its leaf
    /// mixes: `pair[..C]` the leaf's shares `s`, `pair[C..2C]` naive Bayes'
    /// probabilities `b` (`b = s` at an inactive leaf, which predicts its
    /// shares), both as read before the row. Returns whether it wrote them:
    /// `false` under another leaf or river's rule, and where the read is
    /// withheld. An ensemble pools each forecast over its members and leans
    /// between the two pools ([`crate::EnsembleMember::member_predict_pair_into`]).
    pub(crate) fn predict_pair_into(
        &self,
        x: &[f64],
        d_clock: f64,
        out: &mut Step,
        pair: &mut [f64],
    ) -> bool {
        let nc = self.cfg.n_classes;
        if !(self.cfg.leaf_prediction == LeafPrediction::NaiveBayesAdaptive
            && self.cfg.alternates.is_none()
            && self.cfg.merit_preprune
            && pair.len() == 2 * nc
            && crate::model::all_usable(x))
        {
            OnlineModel::predict_with_into(self, x, &[], d_clock, out);
            return false;
        }
        out.withheld = crate::Reason::None;
        out.target_n_eff.clear();
        out.n_eff = self.w_sum;
        out.extra = None;
        out.pred.clear();
        if self.labeled_weight < self.cfg.min_weight || self.labeled_weight <= 0.0 {
            out.pred.resize(1 + nc, f64::NAN);
            return false;
        }
        let leaf = &self.leaves[self.leaf_of(x)];
        let tot = leaf.total();
        if tot <= 0.0 {
            out.pred.resize(1 + nc, f64::NAN);
            return false;
        }
        out.pred.resize(1 + nc, 0.0);
        for (p, &n) in pair[..nc].iter_mut().zip(&leaf.counts) {
            *p = n / tot;
        }
        let a = self.nb_lean(leaf);
        if leaf.active {
            let _ = self.write_nb_into(leaf, x, tot, out);
            pair[nc..].copy_from_slice(&out.pred[1..1 + nc]);
        } else {
            pair.copy_within(..nc, nc);
        }
        // The member's own read, as `score_into` writes it: its shares, naive
        // Bayes, or `s + a (b - s)` with its argmax (the first of a tie).
        if a <= 0.0 {
            Self::write_majority_into(leaf, nc, tot, out);
        } else if a < 1.0 {
            let mut best = 0usize;
            for c in 0..nc {
                let s = pair[c];
                let p = s + a * (pair[nc + c] - s);
                out.pred[1 + c] = p;
                if p > out.pred[1 + best] {
                    best = c;
                }
            }
            out.pred[0] = best as f64;
        }
        true
    }

    /// A row's terms of a leaf's lean sums: `<b - s, e_y - s>` and
    /// `|b - s|^2`, `s` the leaf's shares and `b` naive Bayes'
    /// probabilities, both read before the row.
    #[inline]
    fn lean_terms(leaf: &ClfLeaf, tot: f64, b: &[f64], y: usize) -> (f64, f64) {
        let (mut cov, mut var) = (0.0, 0.0);
        for (c, &bc) in b.iter().enumerate() {
            let s = leaf.counts[c] / tot;
            let d = bc - s;
            let r = if c == y { 1.0 - s } else { -s };
            cov += d * r;
            var += d * d;
        }
        (cov, var)
    }

    /// Write naive Bayes' `[class, p_0, ..., p_{C-1}]` for `leaf` (of total
    /// weight `tot > 0`) into `out.pred` (of length `1 + C`), returning its
    /// class, or `None` where it fell back to the leaf's majority shares.
    fn write_nb_into(&self, leaf: &ClfLeaf, x: &[f64], tot: f64, out: &mut Step) -> Option<usize> {
        let nc = self.cfg.n_classes;
        {
            let scored = Self::nb_scored(&self.cfg, leaf);
            // Under `merit_preprune`, when no feature contributes a likelihood
            // term (absent observers, or no mixed features and no feature with
            // positive variance across all seen classes), naive Bayes equals
            // the class shares `counts[c] / tot`. Writing shares directly
            // avoids `exp(log(p))` roundoff feeding `±1e-16` noise into the
            // adaptive Brier lean `mix_cov / mix_var`.
            if self.cfg.merit_preprune && leaf.mixed.is_empty() {
                let any_scored = match (leaf.obs.as_deref(), scored) {
                    (None, _) => false,
                    (Some(_), Some(mask)) => mask != 0,
                    (Some(obs), None) => {
                        (0..self.cfg.n_features).any(|f| Self::nb_scores_feature(leaf, obs, nc, f))
                    }
                };
                if !any_scored {
                    Self::write_majority_into(leaf, nc, tot, out);
                    return Some(out.pred[0] as usize);
                }
            }
            let mut best = 0usize;
            let mut mx = f64::NEG_INFINITY;
            match leaf.obs.as_deref() {
                Some(obs) if !leaf.mixed.is_empty() => {
                    Self::nb_hurdle_all(&self.cfg, leaf, obs, x, scored, &mut out.pred[1..]);
                    for c in 0..nc {
                        let v = out.pred[1 + c];
                        if v > mx {
                            mx = v;
                            best = c;
                        }
                    }
                }
                _ => {
                    for c in 0..nc {
                        if leaf.counts[c] <= 0.0 {
                            out.pred[1 + c] = f64::NEG_INFINITY;
                            continue;
                        }
                        let v = Self::nb_log_score(&self.cfg, leaf, x, c, tot, scored);
                        out.pred[1 + c] = v;
                        if v > mx {
                            mx = v;
                            best = c;
                        }
                    }
                }
            }
            if !mx.is_finite() {
                return self.score_nb_overflow_fallback(leaf, x, tot, scored, out);
            }
            let mut norm = 0.0;
            for c in 0..nc {
                let v = out.pred[1 + c];
                if v.is_finite() {
                    let e = libm::exp(v - mx);
                    out.pred[1 + c] = e;
                    norm += e;
                } else {
                    out.pred[1 + c] = 0.0;
                }
            }
            if !(norm.is_finite() && norm > 0.0) {
                Self::write_majority_into(leaf, nc, tot, out);
                return None;
            }
            out.pred[0] = best as f64;
            for c in 0..nc {
                out.pred[1 + c] /= norm;
            }
            Some(best)
        }
    }

    /// Add the row to leaf `li`'s lean sums (`adaptive` under
    /// `merit_preprune`), its shares `s` and naive Bayes' `b` each read
    /// before the row is learned: `A += w <b - s, e_y - s>`,
    /// `B += w |b - s|^2`. The terms are the read's where it read naive
    /// Bayes (`read_terms`); else naive Bayes' probabilities are written
    /// into `out.pred` and the read put back (the majority shares, or the
    /// withheld nulls). A row whose terms would carry a sum past `f64`'s
    /// range adds nothing, so the sums stay finite.
    fn score_mix(
        &mut self,
        li: usize,
        x: &[f64],
        y: usize,
        weight: f64,
        read_terms: Option<(f64, f64)>,
        out: &mut Step,
    ) {
        let nc = self.cfg.n_classes;
        let leaf = &self.leaves[li];
        let tot = leaf.total();
        if tot <= 0.0 {
            return;
        }
        let (cov, var) = if let Some(t) = read_terms {
            t
        } else {
            let class = out.pred[0];
            let _ = self.write_nb_into(leaf, x, tot, out);
            let t = Self::lean_terms(leaf, tot, &out.pred[1..1 + nc], y);
            if class.is_nan() {
                out.pred.fill(f64::NAN);
            } else {
                Self::write_majority_into(leaf, nc, tot, out);
                // The read's own: under `alternates` a tie of shares is read
                // within its rounding.
                out.pred[0] = class;
            }
            t
        };
        let leaf = &mut self.leaves[li];
        let (a, b) = (leaf.mix_cov + weight * cov, leaf.mix_var + weight * var);
        if a.is_finite() && b.is_finite() {
            leaf.mix_cov = a;
            leaf.mix_var = b;
        }
    }

    /// Whether `xf`, a row of class `c`, is the first row at the leaf to mix
    /// an exact zero with a nonzero value on feature `f`; not where the leaf
    /// has no row yet. [`all_zero`]'s question, asked by what `xf` leaves of
    /// it. After a zero: whether any class has seen another value, for which
    /// every class is read, and an empty one holds zeros, so the bits but the
    /// sign's in one word. After a nonzero value: whether none has though
    /// there were rows, which `c`'s own observer nearly always answers.
    #[inline]
    fn first_mix(obs: &[GaussianObs], nc: usize, f: usize, c: usize, xf: f64) -> bool {
        if xf == 0.0 {
            let seen = |o: &GaussianObs| o.min.to_bits() | o.max.to_bits();
            let col = &obs[f * nc..(f + 1) * nc];
            col.iter().fold(0, |any, o| any | seen(o)) << 1 != 0
        } else {
            let o = &obs[f * nc + c];
            o.min == 0.0 && o.max == 0.0 && all_zero(&obs[f * nc..(f + 1) * nc]) == Some(true)
        }
    }

    /// Fold the nonzero value `xf` of a row of class `c` at `weight` into a
    /// feature's nonzero statistics `nz`, held to the span of those before it
    /// where the observers clip (`clipped`; `col` its observers, `w2` the
    /// classes' `W2`).
    #[inline(never)]
    fn hold_nonzero(
        nz: &mut [NzObs],
        (col, w2): (&[GaussianObs], &[f64]),
        (xf, c, weight): (f64, usize, f64),
        clipped: bool,
    ) {
        let kept = if clipped {
            split::clip_to_nonzero_span(nz, col, w2, xf)
        } else {
            xf
        };
        nz[c].update(kept, weight);
    }

    /// Start feature `f`'s nonzero statistics at slot `j` of the leaf's
    /// mixed features, from what its observers hold before the first mixed
    /// row: a class's full statistics where the feature's rows were all
    /// nonzero, none where they were all zero. Every nonzero row before it is
    /// in them as [`split::clip_to_nonzero_span`] holds each one after it.
    #[cold]
    #[inline(never)]
    fn mix(
        obs: &[GaussianObs],
        mixed: &mut Vec<u32>,
        nz: &mut Vec<NzObs>,
        nc: usize,
        j: usize,
        f: usize,
    ) {
        let col = &obs[f * nc..(f + 1) * nc];
        let zero_so_far = all_zero(col) == Some(true);
        mixed.insert(j, f as u32);
        let at = j * nc;
        nz.splice(
            at..at,
            col.iter().map(|o| {
                if zero_so_far {
                    NzObs::default()
                } else {
                    NzObs::of_full(o)
                }
            }),
        );
    }

    /// Feature `f`'s best cut by the criterion, its parent's class weights
    /// `parent` (the observers'); `None` where no cut can be scored.
    fn best_candidate_of(&self, leaf: &ClfLeaf, f: usize, parent: &[f64]) -> Option<SplitCand> {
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
        let kish = self.cfg.merit_preprune;
        let (cut_lo, cut_hi) =
            split::cut_bounds(obs, &leaf.w2, lo, hi, kish && !self.legacy_v210_split_rules);
        let denom = (self.cfg.n_splits + 1) as f64;
        let bin_size = (cut_hi - cut_lo) / denom;
        let mut best: Option<SplitCand> = None;
        let mut left = vec![0.0; nc];
        let mut right = vec![0.0; nc];
        for i in 1..=self.cfg.n_splits {
            let t = if bin_size.is_finite() {
                cut_lo + bin_size * (i as f64)
            } else {
                let r = (i as f64) / denom;
                cut_lo * (1.0 - r) + cut_hi * r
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
                    let lw_c = o.cdf_w2(t, leaf.w2_of(kish, ci, o)) * wt;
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

    fn may_grow(&self) -> bool {
        let grown = self.struct_bytes_with(1, 1, 0);
        if self.cfg.alternates.is_some() {
            grown.saturating_add(self.alt_bytes().1) <= self.cfg.cap()
        } else {
            grown <= self.cfg.cap()
        }
    }

    /// `ceil(grace_period)` as a row count, at least 1: the factor every
    /// recheck interval is a multiple of.
    fn recheck_grace(cfg: &HoeffdingTreeClassifierCfg) -> u64 {
        crate::hoeffding_tree_regressor::ceil_rows(cfg.grace_period)
    }

    fn recheck_interval(&self) -> u64 {
        let gp = Self::recheck_grace(&self.cfg);
        let active = self.leaves.iter().filter(|l| l.active).count().max(1) as u64;
        gp.saturating_mul(active).max(1)
    }

    fn enforce_cap(&mut self) {
        let cap = self.cfg.cap();
        let sb = self.struct_bytes_with(0, 0, 0);
        let reserve = clf_obs_reserve(self.cfg.n_features, self.cfg.n_classes);
        // Under `alternates` the alternates' leaves hold their observers
        // within their own share, and the main tree's leaves compete for
        // what is left.
        let (in_alt, alt_obs) = if self.cfg.alternates.is_some() {
            (self.alt_leaf_mask(), self.alt_bytes().1)
        } else {
            (Vec::new(), 0)
        };
        let budget = cap.saturating_sub(sb).saturating_sub(alt_obs);
        let nc = self.cfg.n_classes;
        let mut elig: Vec<usize> = self
            .leaves
            .iter()
            .enumerate()
            .filter_map(|(i, l)| {
                ((l.active || l.capped) && !in_alt.get(i).copied().unwrap_or(false)).then_some(i)
            })
            .collect();
        // Stable sort by promise ascending; ties preserve leaf index order.
        elig.sort_by(|&a, &b| {
            self.leaves[a]
                .promise()
                .total_cmp(&self.leaves[b].promise())
        });
        // The most promising leaves stay active while their observers fit:
        // each costs its reserve and, if active, the nonzero statistics it
        // holds (a reactivated leaf starts with none). At equal costs this
        // keeps the `budget / reserve` most promising.
        let mut used = 0u64;
        let mut cutoff = elig.len();
        for (pos, &i) in elig.iter().enumerate().rev() {
            let lf = &self.leaves[i];
            let cost = reserve.saturating_add(if lf.active { lf.hurdle_bytes(nc) } else { 0 });
            let next = used.saturating_add(cost);
            if next > budget {
                break;
            }
            used = next;
            cutoff = pos;
        }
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
                // A reactivated leaf has no evidence yet: it gathers a grace
                // period before it is tested (review 584 M20-1: tested on
                // its first row, with observers of one row, it was killed).
                lf.last_split_attempt = if self.cfg.merit_preprune {
                    0.0
                } else {
                    lf.total()
                };
                lf.last_split_attempt_w2 = 0.0;
            }
        }
    }

    fn attempt_split(&mut self, li: usize, link: Link, in_alt: bool) -> bool {
        let nc = self.cfg.n_classes;
        let tot = self.leaves[li].total();
        if tot <= 0.0 {
            return false;
        }
        let mut maj = 0.0;
        let mut seen = 0usize;
        for &v in &self.leaves[li].counts {
            if v > maj {
                maj = v;
            }
            if v > 0.0 {
                seen += 1;
            }
        }
        if seen < 2 {
            return false;
        }
        // A share past `max_share_to_split` skips this attempt and keeps the
        // leaf eligible, as river's does in effect: a share at one attempt
        // says nothing of the rows to come, and a rare class is where it is
        // high and a split is needed (review 584 M20-3: deactivated for
        // good, a root of a 0.5% class died with probability 0.73).
        if maj / tot > self.cfg.max_share_to_split {
            return false;
        }
        // The merits are of the rows the observers saw: the parent's class
        // weights and the bound's `n` from them too, not from the weight a
        // child inherited or a reactivated leaf held (review 584 M20-7).
        // `merit_preprune = false` is river's rule, kept for parity with
        // it: the leaf's whole weight, and Hellinger's range at 1.
        let river = !self.cfg.merit_preprune;
        let observed: Vec<f64> = match self.leaves[li].obs.as_deref() {
            Some(_) if river => self.leaves[li].counts.clone(),
            Some(obs) => (0..nc).map(|c| obs[c].n).collect(),
            None => return false,
        };
        // Under the pre-prune the bound's `n` is Kish's `W^2 / W2` of the
        // observed rows (PLAN 606): Hoeffding's bound for a weighted mean of
        // bounded terms has exponent `2 n eps^2 / R^2` at exactly that `n`,
        // so the scale of the weights is no evidence. Formed as `W (W / W2)`,
        // it is `W` to the bit at unit weights.
        let n_obs = if river {
            tot
        } else {
            let w = sum_slice(&observed);
            crate::hoeffding_tree_regressor::qo::kish_n(w, sum_slice(&self.leaves[li].w2))
        };
        let classes = observed.iter().filter(|&&v| v > 0.0).count();
        if n_obs <= 0.0 || classes < 2 {
            return false;
        }
        // Only features that could be scored: one whose observers hold one
        // value, or whose every cut fails `min_branch_fraction`, says nothing
        // either way, and when none could be scored the attempt is skipped
        // (review 584 M20-2: read as "the null split won", the leaf died).
        let mut scored: Vec<SplitCand> = Vec::with_capacity(self.cfg.n_features);
        for f in 0..self.cfg.n_features {
            if let Some(c) = self.best_candidate_of(&self.leaves[li], f, &observed) {
                scored.push(c);
            }
        }
        if scored.is_empty() {
            return false;
        }
        scored.sort_by(|a, b| a.merit.total_cmp(&b.merit));
        let legacy = self.legacy_v210_split_rules;
        let range = split::split_range(self.cfg.split_criterion, classes, river, legacy);
        let eps = ((range * range * libm::log(1.0 / self.cfg.delta)) / (2.0 * n_obs)).sqrt();
        let best_cand = &scored[scored.len() - 1];
        let best_m = best_cand.merit;
        let second_cand = (scored.len() >= 2).then(|| &scored[scored.len() - 2]);
        let second = second_cand.map(|c| c.merit);
        // Under `merit_preprune`, the null split competes on every attempt
        // (review 2026-12-11, TREE-01, TREE-04, SPL-03): even when `eps < tau`
        // breaks a tie between the top two features, the winner must still beat
        // the null split (`anova_passes || best_m > eps` under `ClassMeans`, or
        // `best_m > eps` under `Hoeffding`), and ranks only against a runner-up
        // that itself beats the null. Restored schema <= 73 states keep all
        // four `2.1.0` split rules together (`legacy_v210_split_rules`).
        let check_anova = |cand: &SplitCand| -> bool {
            let obs_all = self.leaves[li].obs.as_deref().expect("active observers");
            let f = cand.feature;
            split::anova_passes(
                &obs_all[f * nc..(f + 1) * nc],
                &self.leaves[li].w2,
                self.cfg.delta,
                self.cfg.n_features,
            )
        };
        let best_anova_ok = self.cfg.merit_preprune
            && !legacy
            && self.cfg.split_test == SplitTest::ClassMeans
            && best_m > 0.0
            && best_m <= eps
            && check_anova(best_cand);
        let best_beats_null = best_m > eps || (best_m > 0.0 && best_anova_ok);
        let second_anova_ok = if self.cfg.merit_preprune
            && !legacy
            && best_beats_null
            && self.cfg.split_test == SplitTest::ClassMeans
            && let Some(sc) = second_cand
            && sc.merit > 0.0
            && sc.merit <= eps
            && (best_m - sc.merit) <= eps
            && eps >= self.cfg.tau
        {
            check_anova(sc)
        } else {
            false
        };
        let should = split::should_split(
            best_m,
            second,
            eps,
            self.cfg.tau,
            self.cfg.merit_preprune,
            legacy,
            best_anova_ok,
            second_anova_ok,
        );
        if !should {
            return false;
        }
        let best = scored.pop().expect("one scored");
        if !(if in_alt {
            self.may_grow_alt()
        } else {
            self.may_grow()
        }) {
            return false;
        }
        let next_depth = self.leaves[li].depth.saturating_add(1);
        let new_l = ClfLeaf::new(next_depth, best.left, self.cfg.merit_preprune);
        let new_r = ClfLeaf::new(next_depth, best.right, self.cfg.merit_preprune);
        let right_idx = self.leaves.len();
        self.leaves[li] = new_l;
        self.leaves.push(new_r);
        let bid = self.branches.len() as u32;
        self.branches.push(ClfBranch {
            feature: best.feature as u32,
            threshold: best.threshold,
            left: NodeRef::Leaf(li as u32),
            right: NodeRef::Leaf(right_idx as u32),
        });
        if self.cfg.alternates.is_some() {
            // The leaf's watch, and its alternate, go to its branch; its two
            // children start their own.
            let w = std::mem::take(&mut self.leaf_watches[li]);
            self.watches.push(w);
            self.leaf_watches.push(ClfWatch::default());
        }
        self.set_link(link, NodeRef::Branch(bid));
        self.enforce_cap();
        true
    }

    /// Learn the row of class `c` at leaf `li`, which hangs at `link`
    /// (inside an alternate subtree where `in_alt`): the adaptive leaf's
    /// lean sums, its class weights and observers, and a split attempt
    /// once its grace period has passed. `read_nb` and `read_terms` are the
    /// read's of this leaf where it scored it.
    #[allow(clippy::too_many_arguments)]
    fn learn_leaf(
        &mut self,
        li: usize,
        link: Link,
        in_alt: bool,
        x: &[f64],
        c: usize,
        weight: f64,
        w2_row: f64,
        read_nb: Option<Option<usize>>,
        read_terms: Option<(f64, f64)>,
        out: &mut Step,
    ) {
        let nc = self.cfg.n_classes;
        let k = self.cfg.n_features;
        if self.leaves[li].active
            && self.cfg.leaf_prediction == LeafPrediction::NaiveBayesAdaptive
            && self.cfg.merit_preprune
        {
            self.score_mix(li, x, c, weight, read_terms, out);
        } else if self.leaves[li].active
            && self.cfg.leaf_prediction == LeafPrediction::NaiveBayesAdaptive
        {
            let tot = self.leaves[li].total();
            let mut maj = 0usize;
            for cand in 1..nc {
                if self.leaves[li].counts[cand] > self.leaves[li].counts[maj] {
                    maj = cand;
                }
            }
            // The read before the row scored this leaf for this row, where
            // it read naive Bayes at all: the same scores, so the same class.
            let nb_pred = match read_nb {
                Some(nb) => nb,
                None => self.nb_class(&self.leaves[li], x),
            };
            let leaf = &mut self.leaves[li];
            if tot == 0.0 || maj == c {
                leaf.mc_correct += weight;
            }
            if nb_pred == Some(c) {
                leaf.nb_correct += weight;
            }
        }
        let hurdle = self.cfg.hurdle();
        let mut grew = false;
        let leaf = &mut self.leaves[li];
        leaf.counts[c] += weight;
        if leaf.active {
            if leaf.obs.is_none() {
                leaf.obs = Some(vec![GaussianObs::default(); k * nc]);
                leaf.w2 = vec![0.0; nc];
            }
            let ClfLeaf {
                obs,
                mixed,
                nz,
                plain_nb,
                w2,
                ..
            } = leaf;
            let obs = obs.as_mut().expect("allocated above");
            let w2_tot = if self.cfg.merit_preprune {
                sum_slice(w2)
            } else {
                0.0
            };
            let clip_plan =
                if self.cfg.merit_preprune && !self.legacy_v210_split_rules && w2_tot > 0.0 {
                    let w_tot: f64 = obs[..nc].iter().map(|o| o.n).sum();
                    let n_eff = crate::hoeffding_tree_regressor::qo::kish_n(w_tot, w2_tot);
                    split::clip_span_sd(n_eff).and_then(|span_sd| {
                        split::PooledClipPlan::prepare(&obs[..nc], w2_tot, span_sd)
                    })
                } else {
                    None
                };
            if hurdle && !*plain_nb {
                let clipped = !self.legacy_v210_split_rules;
                let mut j = 0usize;
                // The next mixed feature, `mixed[j]`, or none.
                let at = |mixed: &[u32], j: usize| mixed.get(j).map_or(usize::MAX, |&f| f as usize);
                let mut next = at(mixed, 0);
                for (f, &xf) in x[..k].iter().enumerate() {
                    if f == next {
                        if xf != 0.0 {
                            Self::hold_nonzero(
                                &mut nz[j * nc..(j + 1) * nc],
                                (&obs[f * nc..(f + 1) * nc], w2),
                                (xf, c, weight),
                                clipped,
                            );
                        }
                        j += 1;
                        next = at(mixed, j);
                    } else if Self::first_mix(obs, nc, f, c, xf) {
                        Self::mix(obs, mixed, nz, nc, j, f);
                        if xf != 0.0 {
                            Self::hold_nonzero(
                                &mut nz[j * nc..(j + 1) * nc],
                                (&obs[f * nc..(f + 1) * nc], w2),
                                (xf, c, weight),
                                clipped,
                            );
                        }
                        j += 1;
                        grew = true;
                    }
                    let xf_obs = if let Some(ref plan) = clip_plan {
                        plan.clip(&obs[f * nc..(f + 1) * nc], xf)
                    } else {
                        xf
                    };
                    obs[f * nc + c].update(xf_obs, weight);
                }
            } else if let Some(ref plan) = clip_plan {
                for (f, &xf) in x.iter().enumerate().take(k) {
                    let xf_obs = plan.clip(&obs[f * nc..(f + 1) * nc], xf);
                    obs[f * nc + c].update(xf_obs, weight);
                }
            } else {
                for (f, &xf) in x.iter().enumerate().take(k) {
                    obs[f * nc + c].update(xf, weight);
                }
            }
            let nw2 = w2[c] + w2_row;
            w2[c] = if nw2.is_finite() { nw2 } else { f64::MAX };
        }
        // A feature's first mixed row grew the leaf by its nonzero
        // statistics: the cap is checked at that event, so the packed bytes
        // never pass it.
        if grew && in_alt {
            self.hold_alt_leaf(li);
        }
        if grew && self.reserved_bytes() > self.cfg.cap() {
            self.enforce_cap();
        }
        let max_d = self.cfg.effective_max_depth();
        if self.leaves[li].active && (self.leaves[li].depth as usize) < max_d {
            if self.cfg.merit_preprune {
                let (w_obs, w2_obs) = self.leaves[li].obs_w_w2(nc);
                if w_obs < self.leaves[li].last_split_attempt {
                    self.leaves[li].last_split_attempt = w_obs;
                }
                if w2_obs < self.leaves[li].last_split_attempt_w2 {
                    self.leaves[li].last_split_attempt_w2 = w2_obs;
                }
                let n_inc = crate::hoeffding_tree_regressor::qo::incremental_kish_n(
                    w_obs,
                    w2_obs,
                    self.leaves[li].last_split_attempt,
                    self.leaves[li].last_split_attempt_w2,
                );
                if n_inc
                    >= self.cfg.grace_period
                        * crate::hoeffding_tree_regressor::qo::KISH_SCHEDULE_SLACK
                    && !self.attempt_split(li, link, in_alt)
                {
                    self.leaves[li].last_split_attempt = w_obs;
                    self.leaves[li].last_split_attempt_w2 = w2_obs;
                }
            } else if (self.leaves[li].total() - self.leaves[li].last_split_attempt)
                >= self.cfg.grace_period
                && !self.attempt_split(li, link, in_alt)
            {
                self.leaves[li].last_split_attempt = self.leaves[li].total();
            }
        }
    }

    /// The adaptive leaf's sums and the nonzero statistics of a leaf: the
    /// lean's sums under `merit_preprune` (finite, the denominator at least
    /// 0) and the correct weights without it (finite and at least 0), the
    /// other pair 0; mixed features
    /// ascending and in range, held only by a leaf with observers under the
    /// hurdle, each class's nonzero weight at most its observer's.
    fn leaf_hurdle_has_shape(&self, lf: &ClfLeaf) -> bool {
        let (k, nc) = (self.cfg.n_features, self.cfg.n_classes);
        let ok = |v: f64| v.is_finite() && v >= 0.0;
        let sums = if self.cfg.merit_preprune {
            lf.mc_correct == 0.0 && lf.nb_correct == 0.0 && lf.mix_cov.is_finite() && ok(lf.mix_var)
        } else {
            lf.mix_cov == 0.0 && lf.mix_var == 0.0
        };
        if !sums {
            return false;
        }
        if lf.plain_nb && (lf.obs.is_none() || !self.cfg.hurdle()) {
            return false;
        }
        if lf.mixed.is_empty() {
            return lf.nz.is_empty();
        }
        let Some(obs) = lf.obs.as_deref() else {
            return false;
        };
        if !self.cfg.hurdle()
            || lf.plain_nb
            || lf.nz.len() != lf.mixed.len() * nc
            || !lf.mixed.windows(2).all(|p| p[0] < p[1])
            || lf.mixed[lf.mixed.len() - 1] as usize >= k
        {
            return false;
        }
        lf.mixed.iter().enumerate().all(|(j, &f)| {
            (0..nc).all(|c| {
                let z = &lf.nz[j * nc + c];
                z.is_valid() && z.n <= obs[f as usize * nc + c].n
            })
        })
    }

    /// `STATE-3` structural invariant verification for restored states.
    fn has_shape(&self) -> bool {
        if !(self.w_sum.is_finite()
            && self.w_sum >= 0.0
            && self.labeled_weight.is_finite()
            && self.labeled_weight >= 0.0)
        {
            return false;
        }
        let n_leaves = self.leaves.len();
        let n_branches = self.branches.len();
        // Under `alternates` every node has a watch and every alternate
        // subtree has one leaf more than it has branches; without, neither.
        let n_alts = if self.cfg.alternates.is_some() {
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
        let k = self.cfg.n_features;
        let nc = self.cfg.n_classes;
        let max_d = self.cfg.effective_max_depth();
        // Verify tree topology: connected, acyclic, every node visited exactly
        // once, an alternate only on a node of the main tree.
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
        // Validate every leaf's fields and observers.
        for lf in &self.leaves {
            if lf.counts.len() != nc
                || !lf.counts.iter().all(|c| c.is_finite() && *c >= 0.0)
                || !(lf.last_split_attempt.is_finite() && lf.last_split_attempt >= 0.0)
                || !(lf.last_split_attempt_w2.is_finite() && lf.last_split_attempt_w2 >= 0.0)
                || !(lf.mc_correct.is_finite() && lf.mc_correct >= 0.0)
                || !(lf.nb_correct.is_finite() && lf.nb_correct >= 0.0)
                || (lf.active && lf.capped)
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
            if !self.leaf_hurdle_has_shape(lf) {
                return false;
            }
        }
        if let Some(alt) = &self.cfg.alternates
            && self.alt_bytes().0 > alt.budget(self.cfg.cap())
        {
            return false;
        }
        self.reserved_bytes() <= self.cfg.cap()
    }

    /// The step past the refusals: the read before the row, then the
    /// update; `pr` the path's reads under `alternates`.
    fn learn_row(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        weight: f64,
        w2_row: f64,
        out: &mut Step,
        mut pr: Option<&mut drift::PathRead>,
    ) {
        // Out-of-sample prediction before any update (hard rule 2).
        // The adaptive leaf under the pre-prune reads its lean's terms for
        // the row's class with the read (the cap below drops no observer of
        // a leaf it leaves active).
        let lean_y = if self.cfg.leaf_prediction == LeafPrediction::NaiveBayesAdaptive
            && self.cfg.merit_preprune
        {
            self.parse_label(y)
        } else {
            None
        };
        let (mut read_nb, mut read_terms) = match pr.as_deref_mut() {
            // Under `alternates`, the path's reads are taken for the row's
            // class: the watches and races learn from each node's.
            Some(pr) => self.score_path_into(x, out, self.parse_label(y), Some(pr)),
            None => self.score_into(x, out, lean_y),
        };
        if let Some((nb, terms)) = pr.as_ref().and_then(|p| p.main) {
            // The read followed an alternate: the main leaf's own reads,
            // which its sums learn from, were taken aside.
            read_nb = nb;
            read_terms = terms;
        }
        // Zero-weight (or subnormal) rows learn nothing and touch no counter (hard rule 9).
        if weight < f64::MIN_POSITIVE {
            return;
        }
        self.w_sum += weight;
        let Some(c) = self.parse_label(y) else {
            return;
        };
        self.labeled_weight += weight;
        self.rows_learned += 1;
        // The interval is `grace * active` (saturating), so a row count it
        // divides is a multiple of `grace`: that cheap test first, and the
        // leaves read only on those rows, not on every one.
        if self
            .rows_learned
            .is_multiple_of(Self::recheck_grace(&self.cfg))
            && self.leaves.iter().any(|l| l.capped)
            && self.rows_learned.is_multiple_of(self.recheck_interval())
        {
            self.enforce_cap();
            // The cap may have changed the leaf the read scored.
            read_nb = None;
        }
        let (li, link) = if let Some(pr) = pr {
            let (li, link, moved) = self.drift_walk(x, c, weight, w2_row, pr, out);
            if moved {
                // An alternate took the place of the subtree the read
                // scored: this row's leaf is the alternate's.
                read_nb = None;
                read_terms = self.terms_of(li, x, c);
            }
            (li, link)
        } else {
            let mut node = self.root;
            let mut link = Link::Root;
            while let NodeRef::Branch(bi) = node {
                let b = self.branches[bi as usize];
                if x[b.feature as usize] <= b.threshold {
                    node = b.left;
                    link = Link::Left(bi as usize);
                } else {
                    node = b.right;
                    link = Link::Right(bi as usize);
                }
            }
            match node {
                NodeRef::Leaf(i) => (i as usize, link),
                NodeRef::Branch(_) => unreachable!(),
            }
        };
        self.learn_leaf(
            li, link, false, x, c, weight, w2_row, read_nb, read_terms, out,
        );
    }
}

impl OnlineModel for HoeffdingTreeClassifier {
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
            crate::scratch::lend(&drift::PATH, |pr| {
                self.learn_row(x, y, weight, w2_row, out, Some(pr));
            });
        } else {
            self.learn_row(x, y, weight, w2_row, out, None);
        }
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let mut out = Step::default();
        let _ = self.score_into(x, &mut out, None);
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

    /// A summary that stops growing at its cap, so a load under a larger
    /// cap lets it grow on, and nothing is refused (review 584, P5-1).
    fn set_state_cap(&mut self, cap: Option<u64>) {
        self.cfg.max_state_bytes = cap;
    }

    /// The tree's packed bytes as its cap holds them: its structure and a
    /// reserve for each active leaf's observers.
    fn grown_bytes(&self) -> Option<u64> {
        Some(self.reserved_bytes())
    }

    fn state(&self) -> State {
        State::new(ModelState::HoeffdingTreeClassifier(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::HoeffdingTreeClassifier(m) => {
                let mut m = (**m).clone();
                crate::model::check_cfg("hoeffding_tree_classifier", m.cfg.validate())?;
                // Schema 72's loader (PLAN 606): a leaf's observers kept no
                // squared weights, and load with `w2 = W` for each class,
                // each row's weight taken as one count, which is exact for a
                // stream of unit weights.
                let nc = m.cfg.n_classes;
                if s.schema_version < 73 {
                    let (preprune, hurdle) = (m.cfg.merit_preprune, m.cfg.hurdle());
                    for lf in &mut m.leaves {
                        if let Some(obs) = &lf.obs
                            && lf.w2.is_empty()
                            && obs.len() >= nc
                        {
                            lf.w2 = obs[..nc].iter().map(|o| o.n).collect();
                        }
                        // PLAN 608 (rule 5's fifty-ninth exception): under
                        // the pre-prune the adaptive leaf leans by sums of
                        // Brier evidence, which a kept leaf has none of: its
                        // correct weights are not read again, and its sums
                        // start at 0, so it predicts its shares (`a = 0`)
                        // until the evidence after the load leans it.
                        if preprune {
                            lf.mc_correct = 0.0;
                            lf.nb_correct = 0.0;
                        }
                        // A kept leaf's observers did not record where a
                        // feature's rows mixed zeros and nonzeros. Where each
                        // feature's rows were all zero or all of one sign,
                        // they did not; where a class's values span 0, or
                        // one class's are all zero and another's not, they
                        // may have, and the leaf keeps the plain Gaussian.
                        if hurdle && let Some(obs) = &lf.obs {
                            lf.plain_nb = obs.chunks(nc).any(|col| {
                                let (mut zero, mut nonzero) = (false, false);
                                for o in col.iter().filter(|o| o.n > 0.0) {
                                    if o.min == 0.0 && o.max == 0.0 {
                                        zero = true;
                                    } else if o.min > 0.0 || o.max < 0.0 {
                                        nonzero = true;
                                    } else {
                                        return true;
                                    }
                                }
                                zero && nonzero
                            });
                        }
                    }
                }
                // Schema 73's loader (PLAN 695 & review 2026-12-11 TREE-04,
                // STC-01): under `merit_preprune`, `last_split_attempt` moves
                // from total leaf weight onto the observed rows' scale, and all
                // four `2.1.0` split rules pin together (`Hoeffding` null test,
                // tie-arm bypass, Gini range `1.0`, unclipped cut grid and
                // unclipped observers).
                if s.schema_version < 74 && m.cfg.merit_preprune {
                    m.cfg.split_test = SplitTest::Hoeffding;
                    m.legacy_v210_split_rules = true;
                    for lf in &mut m.leaves {
                        let (w_at, w2_at) = match lf.obs.as_deref() {
                            Some(obs) if obs.len() >= nc => {
                                let w_obs: f64 = obs[..nc].iter().map(|o| o.n).sum();
                                let w2_obs = sum_slice(&lf.w2);
                                let inherited = (lf.total() - w_obs).max(0.0);
                                let w_at = (lf.last_split_attempt - inherited).clamp(0.0, w_obs);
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
                if !m.has_shape() {
                    return Err(crate::model::damaged(
                        "hoeffding_tree_classifier",
                        "its tree has the wrong shape",
                    ));
                }
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "hoeffding_tree_classifier",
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
#[path = "hoeffding_tree_classifier/mutant_tests.rs"]
mod mutant_tests;

#[cfg(test)]
mod switches {
    thread_local! {
        pub(super) static TAKEN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        pub(super) static SLOW: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }
    thread_local! {
        pub(super) static POOLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }
    thread_local! {
        pub(super) static COLD_CLIPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }
    thread_local! {
        pub(super) static NZ_CLAMPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }
    /// A nonzero value that left [`super::split::clip_to_nonzero_span`]'s
    /// short cut for the exact clamp.
    pub(super) fn nz_clamp() {
        NZ_CLAMPS.with(|n| n.set(n.get() + 1));
    }
    /// A row's clip plan that left its short form for the exact clamp.
    pub(super) fn cold_clip() {
        COLD_CLIPS.with(|n| n.set(n.get() + 1));
    }
    /// A mixed feature's statistics of every class, pooled.
    pub(super) fn pool() {
        POOLS.with(|n| n.set(n.get() + 1));
    }
    /// A read that left its short form: no class had a finite score, or a
    /// variance had to be formed to know it is above 0, or a class without
    /// rows sent `first_mix` to another's.
    pub(super) fn slow_read() {
        SLOW.with(|n| n.set(n.get() + 1));
    }
    /// [`super::log_pdf_at`] for a hurdle factor read by two logarithms,
    /// counted under test: an ordinary row takes the one-logarithm form.
    pub(super) fn log_pdf_at(x: f64, mean: f64, v: f64) -> f64 {
        TAKEN.with(|n| n.set(n.get() + 1));
        super::log_pdf_at(x, mean, v)
    }
}
#[cfg(not(test))]
mod switches {
    pub(super) use super::log_pdf_at;
    #[inline(always)]
    pub(super) fn slow_read() {}
    #[inline(always)]
    pub(super) fn pool() {}
    #[inline(always)]
    pub(super) fn cold_clip() {}
    #[inline(always)]
    pub(super) fn nz_clamp() {}
}

#[cfg(test)]
#[path = "hoeffding_tree_classifier/survivors_tests.rs"]
mod survivors_tests;

#[cfg(test)]
#[path = "hoeffding_tree_classifier/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "hoeffding_tree_classifier/clip_tests.rs"]
mod clip_tests;

#[cfg(test)]
#[path = "hoeffding_tree_classifier/em_tests.rs"]
mod em_tests;

#[cfg(test)]
#[path = "hoeffding_tree_classifier/feature_column_tests.rs"]
mod feature_column_tests;

#[cfg(test)]
#[path = "hoeffding_tree_classifier/kish_leftovers_tests.rs"]
mod kish_leftovers_tests;

#[cfg(test)]
#[path = "hoeffding_tree_classifier/drift_tests.rs"]
mod drift_tests;

#[cfg(test)]
#[path = "hoeffding_tree_classifier/nb_prior_tests.rs"]
mod nb_prior_tests;

#[cfg(test)]
#[path = "hoeffding_tree_classifier/split_tests.rs"]
mod split_tests;
