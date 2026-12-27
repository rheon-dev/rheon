//! `AmRules`: Adaptive Model Rules online regressor (Almeida, Ferreira and Gama
//! 2013; Duarte, Gama and Bifet 2016) with conjunctive numeric rules,
//! [`crate::LeafLinear`] (`mean` / `model` / `adaptive` Perceptron or online
//! Ridge) consequents, bounded quantization observers (`QoObserver`),
//! Cantelli-inequality per-rule anomaly filtering, scale-free per-rule ADWIN
//! drift pruning, ordered or unordered rule evaluation, and strict per-group
//! packed byte caps.
//!
//! ## Rule learning, anomaly filtering, and drift pruning
//!
//! Each target maintains an ordered or unordered list of conjunctive rules plus
//! a default rule covering unmatched regions:
//! 1. **Anomaly filter:** once a rule has accumulated Kish effective sample
//!    size `> m_min`, each feature with positive reliability-weights variance
//!    `v_j = S_j / (W_j - W2_j / W_j)` and `(x_j - mu_j)^2 > v_j` (beyond
//!    one standard deviation) contributes `ln p_j`, where `p_j = 2 v_j / (v_j +
//!    (x_j - mu_j)^2)` is Cantelli's one-sided bound on that deviation's
//!    probability; the score is the mean over those features, 0 when there
//!    are none. Rows scoring below `anomaly_threshold` (extreme outliers,
//!    whose `p_j` would underflow to 0, included) are skipped during
//!    training, and stay out of the target's fallback mean. river scores
//!    the log-odds `ln(p_j / (1 - p_j))` instead, which goes to `+inf` as a
//!    feature nears one sd and so can mask an outlier in another feature;
//!    the default threshold is river's `-0.75` on the log-odds read as `ln
//!    p`, `-ln(1 + e^0.75)`, so one feature alone is judged as river judges
//!    it.
//! 2. **Drift pruning:** each non-default rule feeds its out-of-sample
//!    absolute error `|y - y_hat|` to a bounded scale-free ADWIN detector
//!    (`AdwinRange::Window`); a rule whose detector cuts to a higher mean
//!    error is deleted and its packed byte budget is reclaimed immediately.
//!    A cut to a lower error is the rule's model converging: the detector
//!    restarts and the rule stays. river acts on a cut either way, so a
//!    linear rule on many features, whose error falls for thousands of rows,
//!    is deleted while it learns.
//! 3. **Hoeffding rule expansion:** every `n_min` of Kish effective sample
//!    size `n = W^2 / W2`, each active rule scores its per-feature bounded
//!    quantization observers by the reliability-weighted variance-ratio
//!    criterion `VR = 1 - (W_L/W)(v_L/v) - (W_R/W)(v_R/v)` (range `R = 1`),
//!    with each side gated by Kish `n >= min_samples_split`. When `best_vr > 0`
//!    and either `best_vr - second_vr > eps` or `eps < tau` with
//!    `eps = sqrt(ln(1 / delta) / (2 n))`, the rule appends (or tightens) the
//!    lower-weighted-variance literal `x_f <= t` or `x_f > t`. When the
//!    default rule expands, it spawns a new rule carrying its consequent and
//!    resets the default rule.
//!
//! **Portability and contracts.** Hoeffding expansion bounds and Cantelli
//! anomaly scores call pure-Rust `libm::log` because both decide discrete
//! outcomes (rule expansions and anomaly skips), keeping rule sets,
//! predictions, and saved states bit-identical across macOS, Linux, and
//! Windows. A zero-weight row predicts out-of-sample and leaves all rules,
//! detectors, and consequents untouched.

use serde::{Deserialize, Serialize};

mod columns;

use crate::clock_span::{DEFAULT_STATE_BYTES, check_max_state_bytes};
use crate::drift::{Adwin, AdwinCfg, AdwinRange};
use crate::hoeffding_tree_regressor::qo::{
    KISH_SCHEDULE_SLACK, QO_ADAPTIVE_HEADER_BYTES, QO_HEADER_BYTES, QO_SLOT_BYTES, QoObserver,
    QoSplitCandidate, TargetVar, incremental_kish_n, kish_n, reliability_var,
};
use crate::leaf_linear::{LeafLinear, LeafLinearCfg, RegLeafPrediction};
use crate::model::{
    Extra, ModelState, OnlineModel, Reason, State, StateError, Step, all_usable, check_min_weight,
    check_schema, usable,
};

/// Default ADWIN `max_width` inside each AMRules rule drift detector.
pub const DEFAULT_AMRULES_ADWIN_MAX_WIDTH: u64 = 2048;

/// Default ADWIN `max_buckets` inside each AMRules rule drift detector.
pub const DEFAULT_AMRULES_ADWIN_MAX_BUCKETS: usize = 5;

/// The default `anomaly_threshold`, `-ln(1 + e^0.75)`: river's `-0.75` on
/// the log-odds `ln(p / (1 - p))` as a bound on `ln p` (`p < 1 / (1 +
/// e^0.75)` exactly where `ln(p / (1 - p)) < -0.75`).
pub const DEFAULT_AMRULES_ANOMALY_THRESHOLD: f64 = -1.136_871_006_114_899_9;

/// Minimum ADWIN `max_width` accepted by [`AmRulesCfg`].
pub const MIN_AMRULES_ADWIN_MAX_WIDTH: u64 = 32;

/// Packed model-level header bytes (`w_sum`, settings).
const AMRULES_HEADER_BYTES: u64 = 64;
/// Packed per-target fixed metadata (`labeled_weight`, `fallback_mean`,
/// `fallback_weight`, `n_drifts`, `n_anomalies`).
const AMRULES_TARGET_HEADER_BYTES: u64 = 40;
/// Packed fixed bytes per rule (`total_weight`, `total_w2`, `last_expansion_at`,
/// `last_expansion_w2`, `TargetVar` 24 B, flags).
const AMRULES_RULE_FIXED_BYTES: u64 = 64;
/// Packed bytes per conjunctive literal (`feature: u32`, `threshold: f64`,
/// `upper_bound: bool`).
const AMRULES_LITERAL_BYTES: u64 = 16;
/// Packed bytes per feature anomaly moment (`TargetVar`: 24 B + `feat_w2`: 8 B).
const AMRULES_FEAT_STATS_BYTES: u64 = 32;
/// The `ln p` a feature scores where `(x - mean)^2` overflows or `p`
/// underflows to 0.
const EXTREME_ANOMALY_LOG: f64 = -700.0;

/// One numeric conjunctive literal (`x[feature] <= threshold` when
/// `upper_bound` is `true`, or `x[feature] > threshold` when `false`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RuleLiteral {
    pub feature: u32,
    pub threshold: f64,
    pub upper_bound: bool,
}

impl RuleLiteral {
    #[inline]
    pub fn matches(&self, x: &[f64]) -> bool {
        let v = x[self.feature as usize];
        if self.upper_bound {
            v <= self.threshold
        } else {
            v > self.threshold
        }
    }
}

/// Configuration for [`AmRules`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AmRulesCfg {
    /// Number of numeric features (`>= 1`).
    pub n_features: usize,
    /// Number of regression targets (`>= 1`; default `1`).
    pub n_targets: usize,
    /// Weight a rule gathers between expansion attempts (`> 0`, finite; default
    /// `200.0`).
    pub n_min: f64,
    /// Hoeffding bound error probability in `(0, 1)` (default `1e-7`).
    pub delta: f64,
    /// Tie-breaking threshold `tau >= 0`, finite (default `0.05`).
    pub tau: f64,
    /// Rule consequent prediction mode (default [`RegLeafPrediction::Adaptive`]).
    pub pred_type: RegLeafPrediction,
    /// Online linear consequent model configuration (default [`LeafLinearCfg::default`]).
    pub pred_model: LeafLinearCfg,
    /// Minimum weight on each side of a candidate literal split (`>= 1.0`,
    /// finite; default `5.0`).
    pub min_samples_split: f64,
    /// Bounded quantization observer bin radius (`None` = adaptive per-feature
    /// `(8 / max_slots) * sd_f`; `Some(r)` with finite `r > 0` fixes an
    /// absolute bin width).
    #[serde(default)]
    pub radius: Option<f64>,
    /// Hard slot cap per feature quantization observer (`>= 2`; default `32`).
    pub max_slots: usize,
    /// Per-rule ADWIN drift confidence in `(0, 1)`, or `None` to disable drift
    /// pruning (default `Some(0.002)`).
    pub adwin_delta: Option<f64>,
    /// Maximum window width of each rule's ADWIN detector (default `2048`).
    pub adwin_max_width: u64,
    /// Threshold on the Cantelli anomaly score (the mean of `ln p` over the
    /// features beyond one sd) below which an instance is skipped as an
    /// anomaly during training (not NaN; `-inf` skips none, as `None` does,
    /// and `+inf` every row a rule past `m_min` covers), or `None` to disable
    /// anomaly filtering
    /// (default `Some(-ln(1 + e^0.75))`, about `-1.137`: river's `-0.75` on
    /// its log-odds `ln(p / (1 - p))` read as `ln p`, so that one feature
    /// alone is skipped beyond the same 2.29 sd as in river; `-0.75` as `ln
    /// p` would skip beyond 1.8 sd).
    pub anomaly_threshold: Option<f64>,
    /// Minimum rule weight before anomaly filtering activates (`>= 0`, finite;
    /// default `30.0`).
    pub m_min: f64,
    /// Ordered (`true`, first matching rule) vs unordered (`false`, average of
    /// all matching rules; default `true`).
    pub ordered_rule_set: bool,
    /// Optional explicit cap on non-default rules per target (`>= 1` when set).
    pub max_rules: Option<usize>,
    /// Minimum accumulated labeled weight per target before predicting (`>= 0`;
    /// default `0.0`).
    pub min_weight: f64,
    /// Per-group packed state cap in bytes (`None` = 256 KiB; at most the run's max_total_bytes).
    pub max_state_bytes: Option<u64>,
    /// Emit `n_dropped` (`Int64`): the rules dropped on a drift before the
    /// row, the default rule among them (default `false`).
    #[serde(default)]
    pub emit_n_dropped: bool,
}

impl Default for AmRulesCfg {
    fn default() -> Self {
        Self {
            emit_n_dropped: false,
            n_features: 1,
            n_targets: 1,
            n_min: 200.0,
            delta: 1e-7,
            tau: 0.05,
            pred_type: RegLeafPrediction::Adaptive,
            pred_model: LeafLinearCfg::default(),
            min_samples_split: 5.0,
            radius: None,
            max_slots: 32,
            adwin_delta: Some(0.002),
            adwin_max_width: DEFAULT_AMRULES_ADWIN_MAX_WIDTH,
            anomaly_threshold: Some(DEFAULT_AMRULES_ANOMALY_THRESHOLD),
            m_min: 30.0,
            ordered_rule_set: true,
            max_rules: None,
            min_weight: 0.0,
            max_state_bytes: None,
        }
    }
}

/// Packed worst-case byte reserve for one rule's feature quantization observers
/// under a fixed `radius`.
pub fn amrules_splitter_reserve(n_features: usize, max_slots: usize) -> u64 {
    let per_feat = QO_HEADER_BYTES.saturating_add(QO_SLOT_BYTES.saturating_mul(max_slots as u64));
    per_feat.saturating_mul(n_features as u64)
}

/// Packed worst-case byte reserve for one rule's feature quantization observers
/// under adaptive `radius` (`radius = None`).
pub fn amrules_splitter_reserve_adaptive(n_features: usize, max_slots: usize) -> u64 {
    let per_feat = QO_HEADER_BYTES
        .saturating_add(QO_ADAPTIVE_HEADER_BYTES)
        .saturating_add(QO_SLOT_BYTES.saturating_mul(max_slots as u64));
    per_feat.saturating_mul(n_features as u64)
}

/// Packed base byte size of one AMRules rule excluding its expansion splitters.
pub fn amrules_rule_base_bytes(
    n_features: usize,
    n_literals: usize,
    pred_type: RegLeafPrediction,
    pred_model: &LeafLinearCfg,
    drift_adwin_bytes: u64,
) -> u64 {
    let model_b = if pred_type.uses_linear() {
        pred_model.most_leaf_bytes(n_features)
    } else {
        0
    };
    AMRULES_RULE_FIXED_BYTES
        .saturating_add(AMRULES_LITERAL_BYTES.saturating_mul(n_literals as u64))
        .saturating_add(AMRULES_FEAT_STATS_BYTES.saturating_mul(n_features as u64))
        .saturating_add(model_b)
        .saturating_add(drift_adwin_bytes)
}

/// Feed one absolute error to a rule's detector and say whether the error
/// rose: a cut whose newer part has a higher mean error than the window had
/// before the row. A cut the other way is the rule's model converging, as a
/// linear model on many features does for thousands of rows; the detector
/// restarts and the rule stays (the one-sided test of Almeida, Ferreira and
/// Gama's Page-Hinkley, read off ADWIN's two-sided cut).
fn error_rose(dd: &mut Adwin, abs_err: f64) -> bool {
    let before = dd.estimation();
    let (changed, after) = dd.update_estimated(abs_err);
    changed && after > before
}

impl AmRulesCfg {
    /// Whether rule quantization observers adapt their per-feature radius (`radius.is_none()`).
    #[inline]
    pub fn uses_adaptive_radius(&self) -> bool {
        self.radius.is_none()
    }

    /// Packed worst-case byte reserve for one rule's feature quantization observers.
    #[inline]
    pub fn splitter_reserve(&self) -> u64 {
        if self.uses_adaptive_radius() {
            amrules_splitter_reserve_adaptive(self.n_features, self.max_slots)
        } else {
            amrules_splitter_reserve(self.n_features, self.max_slots)
        }
    }

    /// Active per-group cap in bytes (`DEFAULT_STATE_BYTES` when unset).
    #[inline]
    pub fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(DEFAULT_STATE_BYTES)
    }

    #[inline]
    fn rule_adwin_bytes(&self) -> u64 {
        if self.adwin_delta.is_some() {
            Adwin::state_bytes_with(
                self.adwin_max_width,
                DEFAULT_AMRULES_ADWIN_MAX_BUCKETS,
                true,
            )
        } else {
            0
        }
    }

    #[inline]
    fn new_adwin(&self) -> Option<Adwin> {
        self.adwin_delta.map(|delta| {
            Adwin::new(AdwinCfg {
                delta,
                clock: 32,
                max_buckets: DEFAULT_AMRULES_ADWIN_MAX_BUCKETS,
                min_window_length: 5,
                grace_period: 10,
                max_width: self.adwin_max_width,
                restart: true,
                range: AdwinRange::Window,
            })
        })
    }

    /// Minimum bytes needed for one active default rule per target.
    pub fn min_state_bytes(&self) -> u64 {
        let default_rule_b = amrules_rule_base_bytes(
            self.n_features,
            0,
            self.pred_type,
            &self.pred_model,
            self.rule_adwin_bytes(),
        )
        .saturating_add(self.splitter_reserve());
        let per_target = AMRULES_TARGET_HEADER_BYTES.saturating_add(default_rule_b);
        AMRULES_HEADER_BYTES.saturating_add(per_target.saturating_mul(self.n_targets as u64))
    }

    #[inline]
    fn per_target_budget(&self) -> u64 {
        if self.n_targets == 0 {
            return 0;
        }
        self.cap().saturating_sub(AMRULES_HEADER_BYTES) / (self.n_targets as u64)
    }

    pub fn validate(&self) -> Result<(), String> {
        let k_name = "amrules";
        let mut no = crate::Refusals::new();
        if self.n_features == 0 {
            no.refuse(format!(
                "{k_name}: the model needs at least one feature, but it has none. Name at least \
                 one column in features."
            ));
        }
        if self.n_targets == 0 {
            no.refuse(format!(
                "{k_name}: the model needs at least one target, but it has none. Name at least \
                 one column in targets."
            ));
        }
        if !(self.n_min.is_finite() && self.n_min > 0.0) {
            no.refuse(format!(
                "{k_name}: n_min must be finite and above 0, but it is {}. Set n_min to the \
                 positive weight gathered between rule expansion attempts.",
                self.n_min
            ));
        }
        if !(self.delta.is_finite() && self.delta > 0.0 && self.delta < 1.0) {
            no.refuse(format!(
                "{k_name}: delta must be finite, above 0 and below 1, but it is {}. Set delta to \
                 the Hoeffding bound error probability, such as 1e-7.",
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
        no.take(self.pred_model.validate(k_name));
        if !(self.min_samples_split.is_finite() && self.min_samples_split >= 1.0) {
            no.refuse(format!(
                "{k_name}: min_samples_split must be finite and at least 1, but it is {}. Set \
                 min_samples_split to the minimum weight per side of a rule split.",
                self.min_samples_split
            ));
        }
        if let Some(r) = self.radius
            && !(r.is_finite() && r > 0.0)
        {
            no.refuse(format!(
                "{k_name}: radius must be finite and above 0, but it is {r}. Set radius to a \
                 positive quantization bin width such as 0.25, or leave it out to size each \
                 feature's buckets automatically."
            ));
        }
        if self.max_slots < 2 {
            no.refuse(format!(
                "{k_name}: max_slots must be at least 2, but it is {}. Raise max_slots to at \
                 least 2.",
                self.max_slots
            ));
        }
        if let Some(d) = self.adwin_delta {
            if !(d.is_finite() && d > 0.0 && d < 1.0) {
                no.refuse(format!(
                    "{k_name}: adwin_delta must be finite, above 0 and below 1, but it is {d}. Set \
                     adwin_delta to a confidence such as 0.002 or leave it out."
                ));
            }
            if self.adwin_max_width < MIN_AMRULES_ADWIN_MAX_WIDTH {
                no.refuse(format!(
                    "{k_name}: adwin_max_width must be at least {MIN_AMRULES_ADWIN_MAX_WIDTH}, \
                     but it is {}. Raise adwin_max_width to at least \
                     {MIN_AMRULES_ADWIN_MAX_WIDTH}.",
                    self.adwin_max_width
                ));
            }
        }
        // An infinite threshold is a limit: below -inf no row is skipped,
        // below +inf every row a rule past `m_min` covers.
        if let Some(th) = self.anomaly_threshold
            && th.is_nan()
        {
            no.refuse(format!(
                "{k_name}: anomaly_threshold must be a number, but it is NaN. Set \
                 anomaly_threshold to a number, or leave it out for the default."
            ));
        }
        if !(self.m_min.is_finite() && self.m_min >= 0.0) {
            no.refuse(format!(
                "{k_name}: m_min must be finite and at least 0, but it is {}. Set m_min to the \
                 weight a rule gathers before filtering anomalies.",
                self.m_min
            ));
        }
        if let Some(mr) = self.max_rules
            && mr == 0
        {
            no.refuse(format!(
                "{k_name}: max_rules must be at least 1 when set, but it is 0. Raise max_rules \
                 or leave it out."
            ));
        }
        no.take(check_min_weight(k_name, self.min_weight));
        no.take(check_max_state_bytes(k_name, self.max_state_bytes));
        if self.n_features > 0 && self.n_targets > 0 && self.max_slots >= 2 {
            let min_b = self.min_state_bytes();
            let cap = self.cap();
            if min_b > cap {
                no.refuse(format!(
                    "{k_name}: one active default rule a target needs {min_b} bytes, past \
                     {cap_w}. {raise_w} or reduce max_slots.",
                    cap_w = crate::cap_words::cap_paren(cap),
                    raise_w = crate::cap_words::raise_at_least(min_b)
                ));
            }
        }
        no.finish()
    }
}

/// A rule, saved with its target's other rules as columns (`columns.rs`).
#[derive(Debug, Clone, PartialEq)]
struct AmRule {
    literals: Vec<RuleLiteral>,
    total_weight: f64,
    total_w2: f64,
    last_expansion_at: f64,
    target_stats: TargetVar,
    feat_stats: Vec<TargetVar>,
    feat_w2: Vec<f64>,
    linear: Option<LeafLinear>,
    drift_detector: Option<Adwin>,
    splitters: Vec<QoObserver>,
    active_splitter: bool,
    last_expansion_w2: f64,
}

struct ExpansionChoice {
    literal: RuleLiteral,
    chosen: TargetVar,
    complement: TargetVar,
    chosen_radii: Vec<f64>,
    complement_radii: Vec<f64>,
}

impl AmRule {
    fn new_splitters(cfg: &AmRulesCfg, seeded_radii: Option<&[f64]>) -> Vec<QoObserver> {
        if !cfg.uses_adaptive_radius() {
            return vec![QoObserver::default(); cfg.n_features];
        }
        if let Some(radii) = seeded_radii
            && radii.len() == cfg.n_features
        {
            return radii
                .iter()
                .map(|&r| QoObserver::new_adaptive_seeded(r))
                .collect();
        }
        vec![QoObserver::new_adaptive_provisional(); cfg.n_features]
    }

    fn new(cfg: &AmRulesCfg, with_drift: bool, active_splitter: bool) -> Self {
        Self::new_with_radii(cfg, with_drift, active_splitter, None)
    }

    fn new_with_radii(
        cfg: &AmRulesCfg,
        with_drift: bool,
        active_splitter: bool,
        seeded_radii: Option<&[f64]>,
    ) -> Self {
        let linear = cfg
            .pred_type
            .uses_linear()
            .then(|| LeafLinear::new(cfg.n_features, &cfg.pred_model));
        let splitters = if active_splitter {
            Self::new_splitters(cfg, seeded_radii)
        } else {
            Vec::new()
        };
        Self {
            literals: Vec::new(),
            total_weight: 0.0,
            total_w2: 0.0,
            last_expansion_at: 0.0,
            target_stats: TargetVar::default(),
            feat_stats: vec![TargetVar::default(); cfg.n_features],
            feat_w2: vec![0.0; cfg.n_features],
            linear,
            drift_detector: if with_drift { cfg.new_adwin() } else { None },
            splitters,
            active_splitter,
            last_expansion_w2: 0.0,
        }
    }

    #[inline]
    fn covers(&self, x: &[f64]) -> bool {
        self.literals.iter().all(|lit| lit.matches(x))
    }

    fn predict(&self, x: &[f64], cfg: &AmRulesCfg) -> Option<f64> {
        if self.target_stats.n <= 0.0 {
            return None;
        }
        let mean = self.target_stats.mean;
        let pred = match &self.linear {
            Some(lin) => lin.predict_leaf(x, mean, cfg.pred_type),
            None => mean,
        };
        pred.is_finite().then_some(pred)
    }

    /// Cantelli anomaly score (Duarte et al. 2016) over the features with
    /// accumulated weight strictly above `min_feat_weight` (`0.0` for public
    /// inspection; `cfg.m_min` during training) and positive spread: the
    /// mean of `ln p_j`, `p_j = 2 v_j / (v_j + d_j²)`, over the features
    /// beyond one standard deviation (`p_j < 1`), as river's `score_one`
    /// divides by them; `0.0` when no feature is. Within one sd a feature
    /// says nothing, so counting it in the divisor would make
    /// `anomaly_threshold` mean a different distance at every feature count.
    /// `ln p_j` rather than river's `ln(p_j / (1 - p_j))`: non-positive and
    /// monotone in `|d_j| / sd`, without the `+inf` pole as `p_j -> 1-` by
    /// which a feature just past one sd masks a severe outlier in another.
    fn anomaly_score_with_min(&self, x: &[f64], min_feat_weight: f64) -> f64 {
        let mut score = 0.0;
        let mut beyond = 0usize;
        for ((fs, &fw2), &xj) in self.feat_stats.iter().zip(&self.feat_w2).zip(x) {
            // Strictly above the floor, a tie read within the slack the
            // split schedule's is (`qo::holds_rows`).
            if kish_n(fs.n, fw2) * KISH_SCHEDULE_SLACK <= min_feat_weight {
                continue;
            }
            let var = reliability_var(fs, fw2);
            if !(var > 0.0 && var.is_finite()) {
                continue;
            }
            let d = xj - fs.mean;
            let d2 = d * d;
            if !d2.is_finite() {
                score += EXTREME_ANOMALY_LOG;
                beyond += 1;
                continue;
            }
            let denom = var + d2;
            let proba = if denom.is_finite() {
                (2.0 * var) / denom
            } else {
                0.0
            };
            if proba < 1.0 {
                beyond += 1;
                score += if proba <= f64::MIN_POSITIVE {
                    EXTREME_ANOMALY_LOG
                } else {
                    libm::log(proba)
                };
            }
        }
        if beyond > 0 {
            score / (beyond as f64)
        } else {
            0.0
        }
    }

    #[inline]
    fn anomaly_score(&self, x: &[f64]) -> f64 {
        self.anomaly_score_with_min(x, 0.0)
    }

    fn learn(&mut self, x: &[f64], y: f64, w: f64, cfg: &AmRulesCfg) {
        let w2_row = {
            let p = w * w;
            if p.is_finite() { p } else { f64::MAX }
        };
        let nw = self.total_weight + w;
        if nw.is_finite() {
            self.total_weight = nw;
        }
        let nw2 = self.total_w2 + w2_row;
        self.total_w2 = if nw2.is_finite() { nw2 } else { f64::MAX };
        let pre_mean = self.target_stats.mean;
        let has_mean = self.target_stats.n > 0.0;
        if let Some(lin) = &mut self.linear {
            lin.update_w2(
                x,
                y,
                w,
                w2_row,
                pre_mean,
                has_mean,
                cfg.pred_type,
                &cfg.pred_model,
            );
        }
        self.target_stats.update(y, w);
        for ((fs, fw2), &xj) in self.feat_stats.iter_mut().zip(&mut self.feat_w2).zip(x) {
            fs.update(xj, w);
            let next = *fw2 + w2_row;
            *fw2 = if next.is_finite() { next } else { f64::MAX };
        }
        if self.active_splitter {
            if let Some(radius) = cfg.radius {
                for (obs, &xj) in self.splitters.iter_mut().zip(x) {
                    obs.update_w2(xj, y, w, w2_row, radius, cfg.max_slots);
                }
            } else {
                for (obs, &xj) in self.splitters.iter_mut().zip(x) {
                    obs.update_adaptive(xj, y, w, w2_row, cfg.max_slots);
                }
            }
        }
    }

    /// Attempt to find a statistically significant Hoeffding variance-ratio
    /// literal. Returns `Some(ExpansionChoice)` if the rule should expand.
    fn find_expansion_literal(&mut self, cfg: &AmRulesCfg) -> Option<ExpansionChoice> {
        if !self.active_splitter {
            return None;
        }
        if self.total_weight < self.last_expansion_at {
            self.last_expansion_at = self.total_weight;
        }
        if self.total_w2 < self.last_expansion_w2 {
            self.last_expansion_w2 = self.total_w2;
        }
        let n_inc = incremental_kish_n(
            self.total_weight,
            self.total_w2,
            self.last_expansion_at,
            self.last_expansion_w2,
        );
        if n_inc < cfg.n_min * KISH_SCHEDULE_SLACK {
            return None;
        }
        self.last_expansion_at = self.total_weight;
        self.last_expansion_w2 = self.total_w2;
        if !(self.total_weight.is_finite() && self.total_weight > 0.0) {
            return None;
        }

        let adaptive = cfg.uses_adaptive_radius();
        if adaptive {
            for obs in &mut self.splitters {
                obs.freeze_if_provisional(cfg.max_slots);
            }
        }

        let mut best: Option<(usize, f64, QoSplitCandidate)> = None;
        let mut second_vr = 0.0_f64;

        for (fi, obs) in self.splitters.iter().enumerate() {
            if adaptive && obs.is_provisional() {
                continue;
            }
            let Some(cand) = obs.best_split(cfg.min_samples_split, true) else {
                continue;
            };
            let pre = cand.left.add(cand.right);
            let pre_w2 = cand.left_w2 + cand.right_w2;
            let pre_var = reliability_var(&pre, pre_w2);
            if !(pre_var > 0.0 && pre_var.is_finite()) {
                continue;
            }
            let vr = (cand.merit / pre_var).min(1.0);
            if !vr.is_finite() {
                continue;
            }
            match best {
                None => best = Some((fi, vr, cand)),
                Some((_, b_vr, _)) if vr > b_vr => {
                    second_vr = b_vr.max(0.0);
                    best = Some((fi, vr, cand));
                }
                Some(_) => {
                    if vr > second_vr {
                        second_vr = vr;
                    }
                }
            }
        }

        let (feat, best_vr, best_cand) = best?;
        let QoSplitCandidate {
            threshold: thr,
            left,
            left_w2,
            right,
            right_w2,
            split_pos,
            ..
        } = best_cand;
        if best_vr <= 0.0 {
            return None;
        }
        // Hoeffding bound for variance ratio (range R = 1.0) at Kish effective
        // sample size of the observed rows.
        let n_obs = kish_n(left.n + right.n, left_w2 + right_w2);
        let eps = (libm::log(1.0 / cfg.delta) / (2.0 * n_obs)).sqrt();
        if !(eps.is_finite() && (best_vr - second_vr > eps || eps < cfg.tau)) {
            return None;
        }

        // Select the child branch with smaller weighted variance (Duarte et al. 2016).
        let tot = left.n + right.n;
        let vr0 = (left.n / tot) * reliability_var(&left, left_w2);
        let vr1 = (right.n / tot) * reliability_var(&right, right_w2);
        let upper_bound = vr0 <= vr1;
        let (chosen, complement) = if upper_bound {
            (left, right)
        } else {
            (right, left)
        };
        let (chosen_radii, complement_radii) = if adaptive {
            let mut cr = vec![0.0; cfg.n_features];
            let mut pr = vec![0.0; cfg.n_features];
            for (fi, obs) in self.splitters.iter().enumerate() {
                if fi == feat {
                    let (rl, rr) = obs.child_radii_split(split_pos, cfg.max_slots);
                    if upper_bound {
                        cr[fi] = rl;
                        pr[fi] = rr;
                    } else {
                        cr[fi] = rr;
                        pr[fi] = rl;
                    }
                } else {
                    let rc = obs.child_radius(cfg.max_slots);
                    cr[fi] = rc;
                    pr[fi] = rc;
                }
            }
            (cr, pr)
        } else {
            (Vec::new(), Vec::new())
        };
        Some(ExpansionChoice {
            literal: RuleLiteral {
                feature: feat as u32,
                threshold: thr,
                upper_bound,
            },
            chosen,
            complement,
            chosen_radii,
            complement_radii,
        })
    }

    /// Try to tighten or append `lit`; returns `true` iff the literal list
    /// strictly changed.
    fn apply_literal(&mut self, lit: RuleLiteral) -> bool {
        for existing in &mut self.literals {
            if existing.feature == lit.feature && existing.upper_bound == lit.upper_bound {
                if existing.upper_bound && lit.threshold < existing.threshold {
                    existing.threshold = lit.threshold;
                    return true;
                }
                if !existing.upper_bound && lit.threshold > existing.threshold {
                    existing.threshold = lit.threshold;
                    return true;
                }
                return false;
            }
        }
        self.literals.push(lit);
        true
    }

    /// Reset expansion statistics after appending/tightening a literal on
    /// `split_feature`, resetting only `feat_stats[split_feature]` so anomaly
    /// detection on untouched features stays continuous without a blind spot.
    fn reset_after_expansion(
        &mut self,
        cfg: &AmRulesCfg,
        keep_active: bool,
        split_feature: usize,
        seeded_radii: Option<&[f64]>,
    ) {
        self.total_weight = 0.0;
        self.total_w2 = 0.0;
        self.last_expansion_at = 0.0;
        self.last_expansion_w2 = 0.0;
        if let Some(fs) = self.feat_stats.get_mut(split_feature) {
            *fs = TargetVar::default();
        }
        if let Some(fw2) = self.feat_w2.get_mut(split_feature) {
            *fw2 = 0.0;
        }
        if let Some(lin) = &mut self.linear {
            *lin = lin.inherit();
        }
        if let Some(dd) = &mut self.drift_detector {
            dd.reset();
        }
        self.active_splitter = keep_active;
        if keep_active {
            self.splitters = Self::new_splitters(cfg, seeded_radii);
        } else {
            self.splitters.clear();
            self.splitters.shrink_to_fit();
        }
    }

    fn deactivate_splitter(&mut self) {
        self.active_splitter = false;
        self.splitters.clear();
        self.splitters.shrink_to_fit();
    }

    fn base_bytes(&self, cfg: &AmRulesCfg) -> u64 {
        let det_b = if self.drift_detector.is_some() {
            cfg.rule_adwin_bytes()
        } else {
            0
        };
        amrules_rule_base_bytes(
            cfg.n_features,
            self.literals.len(),
            cfg.pred_type,
            &cfg.pred_model,
            det_b,
        )
    }

    fn state_bytes(&self, cfg: &AmRulesCfg) -> u64 {
        let adaptive = cfg.uses_adaptive_radius();
        let sp = self
            .splitters
            .iter()
            .fold(0u64, |acc, o| acc.saturating_add(o.bytes_for(adaptive)));
        self.base_bytes(cfg).saturating_add(sp)
    }

    fn reserved_bytes(&self, cfg: &AmRulesCfg) -> u64 {
        let sp = if self.active_splitter {
            cfg.splitter_reserve()
        } else {
            0
        };
        self.base_bytes(cfg).saturating_add(sp)
    }

    fn sound(&self, cfg: &AmRulesCfg, is_default: bool) -> bool {
        if !(self.total_weight.is_finite()
            && self.total_weight >= 0.0
            && self.total_w2.is_finite()
            && if self.total_weight > 0.0 {
                self.total_w2 > 0.0
            } else {
                self.total_w2 == 0.0
            }
            && self.last_expansion_at.is_finite()
            && self.last_expansion_at >= 0.0
            && self.last_expansion_w2.is_finite()
            && self.last_expansion_w2 >= 0.0
            && self.target_stats.is_valid())
        {
            return false;
        }
        if is_default && !self.literals.is_empty() {
            return false;
        }
        if !is_default && self.literals.is_empty() {
            return false;
        }
        if self.feat_stats.len() != cfg.n_features
            || self.feat_w2.len() != cfg.n_features
            || !self.feat_stats.iter().zip(&self.feat_w2).all(|(fs, &fw2)| {
                fs.is_valid() && fw2.is_finite() && if fs.n > 0.0 { fw2 > 0.0 } else { fw2 == 0.0 }
            })
        {
            return false;
        }
        for lit in &self.literals {
            if (lit.feature as usize) >= cfg.n_features || !lit.threshold.is_finite() {
                return false;
            }
        }
        if self.linear.is_some() != cfg.pred_type.uses_linear() {
            return false;
        }
        if let Some(lin) = &self.linear
            && !lin.sound(cfg.n_features, &cfg.pred_model)
        {
            return false;
        }
        let want_drift = cfg.adwin_delta.is_some();
        if self.drift_detector.is_some() != want_drift {
            return false;
        }
        if let Some(dd) = &self.drift_detector
            && !dd.sound()
        {
            return false;
        }
        let adaptive = cfg.uses_adaptive_radius();
        if self.active_splitter {
            if self.splitters.len() != cfg.n_features
                || !self
                    .splitters
                    .iter()
                    .all(|o| o.is_valid_mode(cfg.max_slots, adaptive))
            {
                return false;
            }
        } else if !self.splitters.is_empty() {
            return false;
        }
        true
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct AmRulesTarget {
    labeled_weight: f64,
    fallback_mean: f64,
    /// The weight `fallback_mean` is the mean of: the labelled rows no rule
    /// skipped as an anomaly.
    #[serde(default)]
    fallback_weight: f64,
    n_drifts: u64,
    n_anomalies: u64,
    #[serde(with = "columns::rules")]
    rules: Vec<AmRule>,
    #[serde(with = "columns::one_rule")]
    default_rule: AmRule,
}

impl AmRulesTarget {
    fn new(cfg: &AmRulesCfg) -> Self {
        Self {
            labeled_weight: 0.0,
            fallback_mean: 0.0,
            fallback_weight: 0.0,
            n_drifts: 0,
            n_anomalies: 0,
            rules: Vec::new(),
            default_rule: AmRule::new(cfg, true, true),
        }
    }

    fn predict(&self, x: &[f64], cfg: &AmRulesCfg) -> Option<f64> {
        let mut sum = 0.0;
        let mut hits = 0usize;
        for rule in &self.rules {
            if rule.covers(x) {
                if let Some(p) = rule.predict(x, cfg) {
                    sum += p;
                    hits += 1;
                }
                if cfg.ordered_rule_set {
                    break;
                }
            }
        }
        if hits > 0 {
            Some(sum / (hits as f64))
        } else {
            self.default_rule
                .predict(x, cfg)
                .or_else(|| (self.labeled_weight > 0.0).then_some(self.fallback_mean))
        }
    }

    fn anomaly_score(&self, x: &[f64], cfg: &AmRulesCfg) -> (f64, f64, f64) {
        if self.rules.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let mut scores = Vec::new();
        for rule in &self.rules {
            if rule.covers(x) {
                scores.push(rule.anomaly_score(x));
                if cfg.ordered_rule_set {
                    break;
                }
            }
        }
        if scores.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let m = scores.len() as f64;
        let mean = scores.iter().sum::<f64>() / m;
        let var = if scores.len() > 1 {
            scores.iter().map(|&s| (s - mean) * (s - mean)).sum::<f64>() / (m - 1.0)
        } else {
            0.0
        };
        let support = m / (self.rules.len() as f64);
        (mean, var.sqrt(), support)
    }

    fn state_bytes(&self, cfg: &AmRulesCfg) -> u64 {
        let rules_b = self
            .rules
            .iter()
            .fold(0u64, |acc, r| acc.saturating_add(r.state_bytes(cfg)));
        AMRULES_TARGET_HEADER_BYTES
            .saturating_add(self.default_rule.state_bytes(cfg))
            .saturating_add(rules_b)
    }

    fn reserved_bytes(&self, cfg: &AmRulesCfg) -> u64 {
        let rules_b = self
            .rules
            .iter()
            .fold(0u64, |acc, r| acc.saturating_add(r.reserved_bytes(cfg)));
        AMRULES_TARGET_HEADER_BYTES
            .saturating_add(self.default_rule.reserved_bytes(cfg))
            .saturating_add(rules_b)
    }

    /// Reclaim budget by deactivating expansion splitters on established rules
    /// (most literals / lowest target variance first), and if still over budget
    /// (e.g. after `set_state_cap` shrink), pruning established rules.
    fn enforce_cap(&mut self, cfg: &AmRulesCfg, budget: u64) {
        while self.reserved_bytes(cfg) > budget {
            let victim = self
                .rules
                .iter()
                .enumerate()
                .filter(|(_, r)| r.active_splitter)
                .max_by(|(ia, a), (ib, b)| {
                    a.literals
                        .len()
                        .cmp(&b.literals.len())
                        .then_with(|| b.target_stats.s.total_cmp(&a.target_stats.s))
                        .then_with(|| ia.cmp(ib))
                })
                .map(|(i, _)| i);
            match victim {
                Some(idx) => self.rules[idx].deactivate_splitter(),
                None => break,
            }
        }
        while self.reserved_bytes(cfg) > budget && !self.rules.is_empty() {
            self.rules.pop();
        }
    }

    /// Make room for `extra_bytes` (e.g. spawning a new rule or adding a
    /// literal) by deactivating splitters on established rules; returns `true`
    /// iff `reserved_bytes + extra_bytes <= budget` afterward.
    fn make_room(&mut self, cfg: &AmRulesCfg, budget: u64, extra_bytes: u64) -> bool {
        while self.reserved_bytes(cfg).saturating_add(extra_bytes) > budget {
            let victim = self
                .rules
                .iter()
                .enumerate()
                .filter(|(_, r)| r.active_splitter)
                .max_by(|(ia, a), (ib, b)| {
                    a.literals
                        .len()
                        .cmp(&b.literals.len())
                        .then_with(|| b.target_stats.s.total_cmp(&a.target_stats.s))
                        .then_with(|| ia.cmp(ib))
                })
                .map(|(i, _)| i);
            match victim {
                Some(idx) => self.rules[idx].deactivate_splitter(),
                None => return false,
            }
        }
        true
    }

    fn learn(&mut self, x: &[f64], y: f64, w: f64, cfg: &AmRulesCfg, budget: u64) {
        let nw = self.labeled_weight + w;
        if nw.is_finite() && nw > 0.0 {
            self.labeled_weight = nw;
        }

        let mut any_covered = false;
        let mut any_learned = false;
        let mut to_delete = Vec::new();

        for idx in 0..self.rules.len() {
            if !self.rules[idx].covers(x) {
                continue;
            }
            if let Some(thresh) = cfg.anomaly_threshold
                && self.rules[idx].anomaly_score_with_min(x, cfg.m_min) < thresh
            {
                self.n_anomalies += 1;
                any_covered = true;
                if cfg.ordered_rule_set {
                    break;
                }
                continue;
            }

            if let Some(y_pred) = self.rules[idx].predict(x, cfg)
                && let Some(dd) = &mut self.rules[idx].drift_detector
            {
                let abs_err = (y - y_pred).abs();
                if abs_err.is_finite() && error_rose(dd, abs_err) {
                    to_delete.push(idx);
                    self.n_drifts += 1;
                    continue;
                }
            }

            any_covered = true;
            any_learned = true;
            self.rules[idx].learn(x, y, w, cfg);

            if let Some(exp) = self.rules[idx].find_expansion_literal(cfg) {
                let lit = exp.literal;
                let is_new_lit = !self.rules[idx]
                    .literals
                    .iter()
                    .any(|e| e.feature == lit.feature && e.upper_bound == lit.upper_bound);
                let extra = if is_new_lit { AMRULES_LITERAL_BYTES } else { 0 };
                let fits = extra == 0
                    || self.reserved_bytes(cfg).saturating_add(extra) <= budget
                    || self.make_room(cfg, budget, extra);
                if fits && self.rules[idx].apply_literal(lit) {
                    let keep_active = self.rules[idx].active_splitter;
                    self.rules[idx].target_stats = exp.chosen;
                    let seeded =
                        (!exp.chosen_radii.is_empty()).then_some(exp.chosen_radii.as_slice());
                    self.rules[idx].reset_after_expansion(
                        cfg,
                        keep_active,
                        lit.feature as usize,
                        seeded,
                    );
                }
            }

            if cfg.ordered_rule_set {
                break;
            }
        }

        if !to_delete.is_empty() {
            for &idx in to_delete.iter().rev() {
                self.rules.remove(idx);
            }
        }

        // The fallback is the mean of the rows learned: a row every covering
        // rule skipped as an anomaly stays out of it, as out of the rules.
        if any_learned || !any_covered {
            let prev = self.fallback_weight;
            let fw = prev + w;
            if fw.is_finite() && fw > 0.0 {
                if prev == 0.0 {
                    self.fallback_mean = y;
                } else {
                    let upd = self.fallback_mean + (w / fw) * (y - self.fallback_mean);
                    if upd.is_finite() {
                        self.fallback_mean = upd;
                    }
                }
                self.fallback_weight = fw;
            }
        }

        if !any_covered {
            if let Some(y_pred) = self.default_rule.predict(x, cfg)
                && let Some(dd) = &mut self.default_rule.drift_detector
            {
                let abs_err = (y - y_pred).abs();
                if abs_err.is_finite() && error_rose(dd, abs_err) {
                    self.n_drifts += 1;
                    self.default_rule = AmRule::new(cfg, true, true);
                }
            }
            self.default_rule.learn(x, y, w, cfg);
            let under_rule_cap = cfg.max_rules.is_none_or(|mr| self.rules.len() < mr);
            if under_rule_cap && let Some(exp) = self.default_rule.find_expansion_literal(cfg) {
                let lit = exp.literal;
                let new_rule_base = amrules_rule_base_bytes(
                    cfg.n_features,
                    1,
                    cfg.pred_type,
                    &cfg.pred_model,
                    cfg.rule_adwin_bytes(),
                );
                if self.make_room(cfg, budget, new_rule_base) {
                    let sp_res = cfg.splitter_reserve();
                    let give_splitter = self
                        .reserved_bytes(cfg)
                        .saturating_add(new_rule_base)
                        .saturating_add(sp_res)
                        <= budget;
                    let comp_seed = (!exp.complement_radii.is_empty())
                        .then_some(exp.complement_radii.as_slice());
                    let chosen_seed =
                        (!exp.chosen_radii.is_empty()).then_some(exp.chosen_radii.as_slice());
                    let mut spawned = std::mem::replace(
                        &mut self.default_rule,
                        AmRule::new_with_radii(cfg, true, true, comp_seed),
                    );
                    if exp.complement.mean.is_finite() {
                        self.fallback_mean = exp.complement.mean;
                    }
                    spawned.literals.push(lit);
                    spawned.target_stats = exp.chosen;
                    spawned.drift_detector = cfg.new_adwin();
                    spawned.reset_after_expansion(
                        cfg,
                        give_splitter,
                        lit.feature as usize,
                        chosen_seed,
                    );
                    self.rules.push(spawned);
                }
            }
        }

        self.enforce_cap(cfg, budget);
    }

    fn sound(&self, cfg: &AmRulesCfg) -> bool {
        if !(self.labeled_weight.is_finite()
            && self.labeled_weight >= 0.0
            && self.fallback_weight.is_finite()
            && self.fallback_weight >= 0.0
            && self.fallback_mean.is_finite())
        {
            return false;
        }
        if let Some(mr) = cfg.max_rules
            && self.rules.len() > mr
        {
            return false;
        }
        self.default_rule.sound(cfg, true) && self.rules.iter().all(|r| r.sound(cfg, false))
    }
}

/// Adaptive Model Rules online regressor (Almeida et al. 2013; Duarte et al.
/// 2016).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AmRules {
    cfg: AmRulesCfg,
    w_sum: f64,
    targets: Vec<AmRulesTarget>,
}

impl AmRules {
    pub fn new(cfg: AmRulesCfg) -> Result<Self, String> {
        cfg.validate()?;
        let targets = (0..cfg.n_targets)
            .map(|_| AmRulesTarget::new(&cfg))
            .collect();
        Ok(Self {
            cfg,
            w_sum: 0.0,
            targets,
        })
    }

    pub fn cfg(&self) -> &AmRulesCfg {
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
    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    pub fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        for t in &self.targets {
            out.push(t.labeled_weight);
        }
        true
    }

    /// Number of learned non-default rules across all targets.
    pub fn total_rules(&self) -> usize {
        self.targets.iter().map(|t| t.rules.len()).sum()
    }

    /// Number of learned non-default rules for `target`.
    pub fn n_rules(&self, target: usize) -> Option<usize> {
        self.targets.get(target).map(|t| t.rules.len())
    }

    /// Learned antecedent literals for every non-default rule of `target`.
    pub fn rule_literals(&self, target: usize) -> Option<Vec<&[RuleLiteral]>> {
        self.targets
            .get(target)
            .map(|t| t.rules.iter().map(|r| r.literals.as_slice()).collect())
    }

    /// Total concept drifts (pruned rules) detected across all targets.
    /// `emit_n_dropped`'s extra: each target's rules dropped on a drift, the default rule among them before the row, from the
    /// state as the row finds it (pre-target).
    fn counts_extra(&self) -> Option<Extra> {
        self.cfg.emit_n_dropped.then(|| Extra::Counts {
            counts: self.targets.iter().map(|t| t.n_drifts as f64).collect(),
        })
    }

    pub fn n_drifts_detected(&self) -> u64 {
        self.targets.iter().map(|t| t.n_drifts).sum()
    }

    /// Total anomalous observations skipped from rule updates across all targets.
    pub fn n_anomalies_skipped(&self) -> u64 {
        self.targets.iter().map(|t| t.n_anomalies).sum()
    }

    /// Aggregated Cantelli anomaly score `(mean, std, support)` for `target` on
    /// input `x` (support `0.0` when only the default rule covers `x`).
    pub fn anomaly_score(&self, target: usize, x: &[f64]) -> Option<(f64, f64, f64)> {
        if x.len() != self.cfg.n_features || !all_usable(x) {
            return None;
        }
        self.targets
            .get(target)
            .map(|t| t.anomaly_score(x, &self.cfg))
    }

    /// Current packed state bytes across all targets, rules, consequents,
    /// drift detectors, and active quantization slots.
    pub fn state_bytes(&self) -> u64 {
        let tb = self
            .targets
            .iter()
            .fold(0u64, |acc, t| acc.saturating_add(t.state_bytes(&self.cfg)));
        AMRULES_HEADER_BYTES.saturating_add(tb)
    }

    /// Worst-case packed bytes with every active rule's splitters filled to
    /// `max_slots` and every ADWIN at `adwin_max_width` (`<= cfg.cap()`).
    pub fn reserved_bytes(&self) -> u64 {
        let tb = self.targets.iter().fold(0u64, |acc, t| {
            acc.saturating_add(t.reserved_bytes(&self.cfg))
        });
        AMRULES_HEADER_BYTES.saturating_add(tb)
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
                "amrules",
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
    /// splitters or prune established rules to hold `reserved_bytes <= cap`.
    fn apply_state_cap(&mut self, cap: Option<u64>) -> Result<(), String> {
        self.cfg.max_state_bytes = cap;
        let budget = self.cfg.per_target_budget();
        for target in &mut self.targets {
            target.enforce_cap(&self.cfg, budget);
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
        crate::model::check_cfg("amrules", self.cfg.validate())?;
        if !self.sound() {
            return Err(crate::model::damaged(
                "amrules",
                "its rule set state has the wrong shape",
            ));
        }
        Ok(self)
    }

    fn score_into(&self, x: &[f64], out: &mut Step) {
        out.n_eff = self.w_sum;
        out.extra = self.counts_extra();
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
            match target.predict(x, &self.cfg) {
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
        out.extra = self.counts_extra();
        out.withheld = Reason::None;
        out.target_n_eff.clear();
        for t in &self.targets {
            out.target_n_eff.push(t.labeled_weight);
        }
        out.share_weights();
    }

    /// Out-of-sample prediction without mutating state.
    pub fn predict_into(&self, x: &[f64], d_clock: f64, out: &mut Step) {
        if x.len() != self.cfg.n_features || !all_usable(x) || !usable(d_clock) || d_clock < 0.0 {
            self.write_refused(out);
            return;
        }
        self.score_into(x, out);
    }

    /// Out-of-sample prediction followed by anomaly-filtered, drift-pruned
    /// rule learning and Hoeffding rule expansion.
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

        let budget = self.cfg.per_target_budget();
        for (ti, target) in self.targets.iter_mut().enumerate() {
            let Some(yv) = y[ti] else {
                continue;
            };
            if !usable(yv) {
                continue;
            }
            target.learn(x, yv, weight, &self.cfg, budget);
        }
    }
}

impl OnlineModel for AmRules {
    /// The nulls the read names ([`crate::OnlineModel::name_nulls`]): before
    /// any row is learned, its warm-up; after, a target no labeled row has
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
        AmRules::predict_into(self, x, d_clock, &mut out);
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
        AmRules::target_n_eff_into(self, out)
    }

    /// The run's cap: the rules give up their bins, then rules, to fit
    /// under a smaller one ([`AmRules::try_set_state_cap`]). A cap their
    /// structure cannot fit under is set as it stands, and
    /// [`Self::held_state`] then has the load refused in the cap's words.
    fn set_state_cap(&mut self, cap: Option<u64>) {
        if self.try_set_state_cap(cap).is_err() {
            self.cfg.max_state_bytes = cap;
        }
    }

    /// The bytes the rules hold to their cap (their structure and a reserve
    /// for each expanding rule's bins), and the cap: past it only after a
    /// load under a smaller cap, which is refused.
    fn held_state(&self) -> Option<(u64, u64)> {
        Some((self.reserved_bytes(), self.cfg.cap()))
    }

    /// The rules' packed bytes as their cap holds them.
    fn grown_bytes(&self) -> Option<u64> {
        Some(self.reserved_bytes())
    }

    fn state(&self) -> State {
        State::new(ModelState::AmRules(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::AmRules(m) => (**m).clone().validate_restored(),
            other => Err(StateError::WrongModel {
                expected: "amrules",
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
mod cut_tests;
#[cfg(test)]
mod model_tests;
#[cfg(test)]
mod rule_tests;
#[cfg(test)]
mod target_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::INPUT_BOUND;

    /// A detector cut drops a rule only on a rise in its error: the same
    /// step down, then up, cuts both times, and only the rise counts.
    #[test]
    fn only_a_rise_in_the_error_drops_a_rule() {
        let cfg = AmRulesCfg {
            n_features: 1,
            ..Default::default()
        };
        let mut dd = cfg.new_adwin().expect("a detector at the default delta");
        let (mut falls, mut rises) = (0, 0);
        for i in 0..400 {
            let e = if i < 200 { 1.0 } else { 0.1 };
            let before = dd.estimation();
            let (changed, after) = dd.clone().update_estimated(e);
            falls += usize::from(changed && after < before);
            assert!(
                !error_rose(&mut dd, e),
                "a fall dropped the rule at row {i}"
            );
        }
        assert!(
            falls > 0,
            "the fall was never cut, so the test shows nothing"
        );
        for _ in 0..400 {
            rises += usize::from(error_rose(&mut dd, 1.0));
        }
        assert!(rises > 0, "the rise was never cut");
    }

    #[test]
    fn predict_matches_step_and_zero_weight_is_bit_identical() {
        let cfg = AmRulesCfg {
            n_features: 3,
            n_targets: 2,
            n_min: 40.0,
            delta: 0.01,
            ..Default::default()
        };
        let mut a = AmRules::new(cfg.clone()).unwrap();
        let mut b = AmRules::new(cfg).unwrap();
        let mut s = 0x2026_0620_u64;
        let mut next_u = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for i in 0..350 {
            let x = [
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
            ];
            let y0 = Some(if x[0] > 0.0 {
                2.0 * x[1] + 1.0
            } else {
                -2.0 * x[1] - 1.0
            });
            let y1 = if i % 4 == 0 { None } else { Some(x[0] - x[2]) };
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
    fn cantelli_anomaly_score_handles_normal_moderate_and_extreme_outliers() {
        let cfg = AmRulesCfg {
            n_features: 2,
            n_targets: 1,
            n_min: 30.0,
            delta: 0.01,
            m_min: 20.0,
            anomaly_threshold: Some(-0.75),
            ..Default::default()
        };
        let mut rule = AmRule::new(&cfg, true, false);
        // Feed 100 observations around 0 with unit spread.
        for i in 0..100 {
            let v = if i % 2 == 0 { 1.0 } else { -1.0 };
            rule.learn(&[v, v], v, 1.0, &cfg);
        }
        // Within 1 sd -> normal (0.0).
        assert_eq!(rule.anomaly_score(&[0.5, -0.5]), 0.0);
        // 3 sd outlier: var ~ 1.01, d^2 = 9, proba = 2*v/(v + 9) ~ 0.2018 -> ln ~ -1.60 < -0.75.
        let s3 = rule.anomaly_score(&[3.0, 0.0]);
        assert!(s3 < -0.75, "3-sigma outlier score {s3} should be < -0.75");
        // A near-1-sd normal feature must NOT cancel/mask a severe outlier in another feature
        // (regression against MOA/river's positive pole in log(p/(1-p)) as p -> 1-).
        let s_masked = rule.anomaly_score(&[1.006, 30.0]);
        assert!(
            s_masked < -2.5,
            "near-1-sd normal feature must not mask a 30-sd outlier (got {s_masked})"
        );
        // Extreme 1e100 outlier must NOT be skipped (unlike river's `0 < proba < 1` bug).
        let s_ext = rule.anomaly_score(&[1e100, 0.0]);
        assert!(
            s_ext < -100.0,
            "extreme outlier score {s_ext} must flag strongly anomalous"
        );
    }

    #[test]
    fn roundtrip_corruption_fractional_weights_and_extreme_inputs() {
        let cfg = AmRulesCfg {
            n_features: 3,
            n_targets: 1,
            n_min: 30.0,
            delta: 0.01,
            ..Default::default()
        };
        let mut m = AmRules::new(cfg).unwrap();
        let mut s = 0x4444_u64;
        let mut next_u = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        // Fractional weights (< 1.0) must still update the linear consequent (unlike river int(w)).
        for _ in 0..400 {
            let x = [
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
            ];
            let y = if x[0] > 0.0 {
                2.0 * x[1] + 2.0
            } else {
                -2.0 * x[1] - 2.0
            };
            m.step(&x, &[Some(y)], 1.0, 0.25);
        }
        assert!(m.total_rules() > 0);
        assert!(m.sound());

        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let mut restored = rmp_serde::from_slice::<AmRules>(&bytes)
            .unwrap()
            .validate_restored()
            .unwrap();
        assert_eq!(m, restored);
        assert_eq!(
            m.step(&[0.5, 0.5, 0.0], &[Some(3.0)], 1.0, 1.0),
            restored.step(&[0.5, 0.5, 0.0], &[Some(3.0)], 1.0, 1.0)
        );

        let mut bad = restored.clone();
        bad.targets[0].default_rule.literals.push(RuleLiteral {
            feature: 0,
            threshold: 0.0,
            upper_bound: true,
        });
        assert!(!bad.sound());
        let bad_bytes = rmp_serde::to_vec_named(&bad).unwrap();
        assert!(
            rmp_serde::from_slice::<AmRules>(&bad_bytes)
                .unwrap()
                .validate_restored()
                .is_err()
        );

        let before = restored.clone();
        let r1 = restored.step(&[f64::NAN, 0.0, 0.0], &[Some(1.0)], 1.0, 1.0);
        assert!(r1.pred[0].is_nan());
        let r2 = restored.step(&[INPUT_BOUND * 2.0, 0.0, 0.0], &[Some(1.0)], 1.0, 1.0);
        assert!(r2.pred[0].is_nan());
        assert_eq!(restored, before);
    }

    #[test]
    fn tight_memory_cap_holds_under_rule_expansion_and_drift() {
        let base = AmRulesCfg {
            n_features: 4,
            n_targets: 2,
            n_min: 20.0,
            delta: 0.05,
            max_slots: 16,
            pred_type: RegLeafPrediction::Adaptive,
            pred_model: LeafLinearCfg {
                kind: crate::leaf_linear::LeafLinearKind::Ridge,
                ridge: 1e-2,
                ..Default::default()
            },
            adwin_delta: Some(0.01),
            anomaly_threshold: Some(-0.75),
            ..Default::default()
        };
        let min_b = base.min_state_bytes();
        let mut too_small = base.clone();
        too_small.max_state_bytes = Some(min_b.saturating_sub(1));
        assert!(AmRules::new(too_small).is_err());

        let tight_cap = min_b + 16_384;
        let mut cfg = base;
        cfg.max_state_bytes = Some(tight_cap);
        let mut m = AmRules::new(cfg).unwrap();

        let mut s = 0x5370_A321_u64;
        let mut next_u = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for i in 0..1_000 {
            let x = [
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
            ];
            let sign = if i < 500 { 1.0 } else { -1.0 };
            let y0 = sign
                * if x[0] > 0.0 {
                    2.5 * x[1] + 2.0
                } else {
                    -2.5 * x[1] - 2.0
                };
            let y1 = sign
                * if x[2] > 0.0 {
                    1.5 * x[3] + 1.5
                } else {
                    -1.5 * x[3] - 1.5
                };
            m.step(&x, &[Some(y0), Some(y1)], 1.0, 1.0);
            assert!(m.state_bytes() <= m.reserved_bytes());
            assert!(m.reserved_bytes() <= tight_cap);
        }
        assert!(m.total_rules() > 0);
        assert!(m.sound());

        m.try_set_state_cap(Some(min_b)).unwrap();
        assert!(m.state_bytes() <= m.reserved_bytes());
        assert!(m.reserved_bytes() <= min_b);
        assert!(m.sound());
    }
    /// Standard normals from a seeded LCG (Box-Muller).
    fn normals(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed;
        let mut u = move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
        };
        move || {
            let (a, b) = (u(), u());
            (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
        }
    }

    /// One feature 3 sd out and the rest half an sd out scores `ln(2/(1 +
    /// 9))` at any `k`: the mean of `ln p` runs over the features beyond one
    /// sd, as river's `score_one` divides by them, so `anomaly_threshold`
    /// means the same at every feature count. Counting the features within
    /// one sd in the divisor scored it `ln(0.2) / k`, which is above -0.75
    /// from `k = 3` on, so the row was learned.
    #[test]
    fn anomaly_score_is_the_mean_over_features_beyond_one_sd_at_any_k() {
        for k in [1usize, 2, 4, 8, 16] {
            let cfg = AmRulesCfg {
                n_features: k,
                ..Default::default()
            };
            let mut rule = AmRule::new(&cfg, true, false);
            let mut z = normals(0x5eed ^ k as u64);
            for _ in 0..500 {
                let x: Vec<f64> = (0..k).map(|j| 2.0 + (1.0 + j as f64) * z()).collect();
                let y = x[0] + z();
                rule.learn(&x, y, 1.0, &cfg);
            }
            let x: Vec<f64> = rule
                .feat_stats
                .iter()
                .enumerate()
                .map(|(j, fs)| fs.mean + if j == 0 { 3.0 } else { 0.5 } * fs.var().sqrt())
                .collect();
            let got = rule.anomaly_score_with_min(&x, cfg.m_min);
            let want = libm::log(0.2);
            assert!(
                (got - want).abs() < 1e-12,
                "k = {k}: score {got}, want ln(0.2) = {want}"
            );
            assert!(got < cfg.anomaly_threshold.unwrap(), "k = {k}");
        }
    }

    /// A feature is judged from the row past `m_min` rows on, whatever the
    /// rows weigh: at `m_min` rows of one weight, which Kish counts as that
    /// many only up to its rounding, it is not.
    #[test]
    fn a_feature_is_judged_past_m_min_rows_at_any_weight() {
        let cfg = AmRulesCfg {
            n_features: 1,
            ..Default::default()
        };
        for c in [1.0, 3.0, 0.1, 1e-3, 123.456, 0.7, 1.0 / 3.0] {
            let mut rule = AmRule::new(&cfg, true, false);
            for i in 0..=30 {
                let judged = rule.anomaly_score_with_min(&[1e6], cfg.m_min) != 0.0;
                assert_eq!(judged, i > 30, "{i} rows of {c}");
                rule.learn(&[f64::from(i % 5)], 1.0, c, &cfg);
            }
            assert!(rule.anomaly_score_with_min(&[1e6], cfg.m_min) < 0.0, "{c}");
        }
    }

    /// Rows a rule skips as anomalies leave the target's fallback mean as
    /// it would be without them: the same stream with its anomalies left
    /// out gives the same mean, to the bit.
    #[test]
    fn anomalous_rows_stay_out_of_the_fallback_mean() {
        let cfg = AmRulesCfg {
            n_features: 2,
            n_min: 50.0,
            delta: 0.01,
            ..Default::default()
        };
        let mut with = AmRules::new(cfg.clone()).unwrap();
        let mut without = AmRules::new(cfg).unwrap();
        let mut z = normals(0x0a11_0a11);
        let mut injected = 0u64;
        for i in 0..3000 {
            let x = [z(), z()];
            let y = if x[0] > 0.0 { 3.0 + x[1] } else { -3.0 - x[1] } + 0.2 * z();
            // Far out on feature 1, where the first rule covering it has
            // learned enough to judge (ordered rules: that rule decides).
            let xs = [x[0], 40.0];
            let judged = with.targets[0]
                .rules
                .iter()
                .find(|r| r.covers(&xs))
                .is_some_and(|r| r.feat_stats[1].n > with.cfg.m_min);
            if i % 20 == 0 && judged {
                with.step(&xs, &[Some(500.0)], 1.0, 1.0);
                injected += 1;
            } else {
                with.step(&x, &[Some(y)], 1.0, 1.0);
                without.step(&x, &[Some(y)], 1.0, 1.0);
            }
        }
        assert!(injected >= 40, "only {injected} rows were judged by a rule");
        assert_eq!(
            with.n_anomalies_skipped() - without.n_anomalies_skipped(),
            injected,
            "a spike was learned"
        );
        assert_eq!(
            with.targets[0].fallback_mean.to_bits(),
            without.targets[0].fallback_mean.to_bits(),
            "fallback {} with the skipped rows, {} without",
            with.targets[0].fallback_mean,
            without.targets[0].fallback_mean,
        );
    }
}
