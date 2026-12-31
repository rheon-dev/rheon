//! Online bagging wrappers for classification and regression: Oza–Russell
//! online bagging (Oza and Russell 2001; Oza 2005), ADWIN bagging (Bifet et al.
//! 2009), and Leveraging Bagging (Bifet et al. 2010).

use serde::{Deserialize, Serialize};

use crate::clock::Decay;
use crate::clock_span::DEFAULT_STATE_BYTES;
use crate::drift::Adwin;
use crate::ensemble::{
    BaggingMethod, DEFAULT_ENSEMBLE_ADWIN_MAX_BUCKETS, DEFAULT_ENSEMBLE_ADWIN_MAX_WIDTH,
    DEFAULT_ENSEMBLE_N_MODELS, ENSEMBLE_BAG_MEMBER_META_BYTES, ENSEMBLE_HEADER_BYTES,
    ENSEMBLE_POOL_CALIBRATOR_BYTES, ENSEMBLE_POOL_LEAN_BYTES, EnsembleAggregation, EnsembleMember,
    LeveragingRule, MemberRow, PoolCalibrator, PoolLean, Pooled, carry_d_clock,
    ensemble_adwin_bytes, finish_pool, members_of, members_refusal, new_clf_adwin, new_reg_adwin,
    parse_class_label, read_member, replacement_of, reserved_by, step_member_k, streams_sound,
    validate_clf_template, validate_ensemble_decay, validate_shared_ensemble_cfg, worst_adwin_idx,
};
use crate::model::{Reason, Step, all_usable, usable};
use crate::philox::{DrawStream, LANE_ENSEMBLE_DRAW, LaneReader};

/// Configuration for [`OnlineBaggingClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnlineBaggingClassifierCfg {
    /// Number of discrete classes (`>= 2`; default `2`).
    pub n_classes: usize,
    /// Number of bagged base learners (`1..=256`; default `10`).
    pub n_models: usize,
    /// Online bagging variant (default `BaggingMethod::Oza`).
    pub method: BaggingMethod,
    /// Poisson resampling mean `lambda_value` (`> 0`, finite; default `1.0` for
    /// Oza/ADWIN bagging; `6.0` is standard for `Leveraging(Bag)`).
    pub lambda_value: f64,
    /// ADWIN confidence `delta` in `(0, 1)` used when `method` is `Adwin` or
    /// `Leveraging(_)` (default `0.002`).
    pub adwin_delta: f64,
    /// Bounded ADWIN window width per member (`>= 32`; default `2048`).
    pub adwin_max_width: u64,
    /// ADWIN bucket cap per exponential-histogram level (`>= 2`; default `5`).
    pub adwin_max_buckets: usize,
    /// Deterministic Philox RNG seed (default `0`).
    pub seed: u64,
    /// Deterministic Philox group identifier (default `0`).
    pub group_id: u64,
    /// Deterministic Philox bank-slot identifier (default `0`).
    pub slot_id: u64,
    /// Minimum labelled weight a target (the class label, or each regression
    /// target) has accumulated before its prediction is emitted (default
    /// `0.0`); a row without the target's label adds nothing to it.
    pub min_weight: f64,
    /// Per-group packed state byte cap (`None` uses the crate default of 256 KiB).
    pub max_state_bytes: Option<u64>,
    /// Whether the pooled class probabilities are calibrated before they
    /// are emitted ([`PoolCalibrator`]; default `true`). Off, the wrapper
    /// emits the members' pool as it is. The class is the pool's either way.
    pub calibration: bool,
    /// The decay the wrapper's own sums age by, which is the spec's and
    /// the members' own: `n_eff` is the stream's weight on the base's
    /// recursion `W <- factor(d) W + w`, with no resampling count in it
    /// (default none).
    pub decay: Decay,
    /// Report the members replaced on a drift before each row, the count as
    /// the state stood when the row was read (default `false`).
    pub emit_n_replaced: bool,
}

impl Default for OnlineBaggingClassifierCfg {
    fn default() -> Self {
        Self {
            n_classes: 2,
            n_models: DEFAULT_ENSEMBLE_N_MODELS,
            method: BaggingMethod::Oza,
            lambda_value: 1.0,
            adwin_delta: 0.002,
            adwin_max_width: DEFAULT_ENSEMBLE_ADWIN_MAX_WIDTH,
            adwin_max_buckets: DEFAULT_ENSEMBLE_ADWIN_MAX_BUCKETS,
            seed: 0,
            group_id: 0,
            slot_id: 0,
            min_weight: 0.0,
            max_state_bytes: None,
            calibration: true,
            decay: Decay::Halflife(f64::INFINITY),
            emit_n_replaced: false,
        }
    }
}

impl OnlineBaggingClassifierCfg {
    /// Each member's share of a cap of `cap` bytes, beside the wrapper's own
    /// and a template that holds `template_bytes`
    /// ([`EnsembleMember::member_state_bytes`]).
    pub fn member_share(&self, cap: u64, template_bytes: u64) -> u64 {
        let n_m = self.n_models.max(1) as u64;
        let adwin_b = self.member_adwin_bytes();
        let overhead = ENSEMBLE_HEADER_BYTES
            .saturating_add(ENSEMBLE_POOL_LEAN_BYTES)
            .saturating_add(ENSEMBLE_POOL_CALIBRATOR_BYTES)
            .saturating_add(template_bytes)
            .saturating_add(
                n_m.saturating_mul(ENSEMBLE_BAG_MEMBER_META_BYTES.saturating_add(adwin_b)),
            );
        cap.saturating_sub(overhead) / n_m
    }

    /// Convenience preset for ADWIN bagging (Bifet et al. 2009).
    pub fn adwin(n_classes: usize) -> Self {
        Self {
            n_classes,
            method: BaggingMethod::Adwin,
            ..Default::default()
        }
    }

    /// Convenience preset for Leveraging Bagging (Bifet et al. 2010; default
    /// `lambda_value = 6.0`).
    pub fn leveraging(n_classes: usize, rule: LeveragingRule) -> Self {
        Self {
            n_classes,
            method: BaggingMethod::Leveraging(rule),
            lambda_value: 6.0,
            ..Default::default()
        }
    }

    /// Effective packed state cap in bytes.
    #[inline]
    pub fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(DEFAULT_STATE_BYTES)
    }

    /// Per-member ADWIN byte footprint (`0` for `BaggingMethod::Oza`).
    #[inline]
    pub fn member_adwin_bytes(&self) -> u64 {
        if self.method.uses_adwin() {
            ensemble_adwin_bytes(self.adwin_max_width, self.adwin_max_buckets, false)
        } else {
            0
        }
    }

    /// Validate all configuration parameters.
    pub fn validate(&self) -> Result<(), String> {
        const OWNER: &str = "online_bagging_classifier";
        let mut no = crate::Refusals::new();
        if self.n_classes < 2 {
            no.refuse(format!(
                "{OWNER}: n_classes must be at least 2, but it is {}. Set n_classes to 2 or more.",
                self.n_classes
            ));
        }
        if !(self.lambda_value.is_finite()
            && self.lambda_value > 0.0
            && self.lambda_value <= 10_000.0)
        {
            no.refuse(format!(
                "{OWNER}: lambda_value must be finite, above 0 and at most 10000, but it is {}. Set \
                 lambda_value to a positive rate such as 1.0 or 6.0.",
                self.lambda_value
            ));
        }
        if !(self.adwin_delta.is_finite() && self.adwin_delta > 0.0 && self.adwin_delta < 1.0) {
            no.refuse(format!(
                "{OWNER}: adwin_delta must be finite, above 0 and below 1, but it is {}. Set \
                 adwin_delta to a confidence level such as 0.002.",
                self.adwin_delta
            ));
        }
        validate_shared_ensemble_cfg(
            OWNER,
            self.n_models,
            self.adwin_max_width,
            self.adwin_max_buckets,
            self.min_weight,
            self.max_state_bytes,
            &mut no,
        );
        validate_ensemble_decay(OWNER, self.decay, &mut no);
        no.finish()
    }
}

/// Online bagging classifier over any [`EnsembleMember`] base learner.
///
/// Emits the members' probabilities pooled (their mean); where the
/// members are adaptive Hoeffding trees under `merit_preprune`, it pools
/// their class shares and their naive Bayes apart and emits one lean
/// between the two pools, fitted on the stream's rows ([`PoolLean`]).
///
/// A mean of calibrated forecasts is under-confident by their
/// disagreement, so the pool is calibrated before it is emitted
/// ([`PoolCalibrator`]; the [module docs](crate::ensemble) say why), unless
/// `cfg.calibration` is off.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnlineBaggingClassifier<M> {
    cfg: OnlineBaggingClassifierCfg,
    template: M,
    members: Vec<M>,
    pending_d_clock: Vec<f64>,
    detectors: Vec<Adwin>,
    w_sum: f64,
    labeled_weight: f64,
    /// `Σw²` of the labelled rows, aged as the weight, by the square of the
    /// decay: kept while the default `min_weight` floor reads Kish's size
    /// ([`OnlineModel::min_weight_kish`](crate::OnlineModel::min_weight_kish)),
    /// and empty, and not written, while it reads the weight.
    #[serde(default, skip_serializing_if = "crate::sqsum::squares_off")]
    kish: crate::sqsum::Squares,
    draw_row: u64,
    n_drifts: u64,
    /// The lean between the members' pooled class shares and pooled naive
    /// Bayes, where the members read both ([`PoolLean`]).
    pool_lean: PoolLean,
    /// The calibration of the emitted pool ([`PoolCalibrator`]), learned
    /// only where `cfg.calibration` is on.
    pool_calibrator: PoolCalibrator,
    /// A late row's age, held for the next step
    /// ([`OnlineModel::hold_row_age`](crate::OnlineModel::hold_row_age)).
    #[serde(skip)]
    row_age: crate::own_size::RowAge,
}

impl<M: EnsembleMember> OnlineBaggingClassifier<M> {
    /// Build a new online bagging classifier by cloning `template` `n_models`
    /// times and partitioning `max_state_bytes` across all members.
    pub fn new(cfg: OnlineBaggingClassifierCfg, mut template: M) -> Result<Self, String> {
        const OWNER: &str = "online_bagging_classifier";
        cfg.validate()?;
        validate_clf_template(OWNER, &template, cfg.n_classes)?;

        let n_m = cfg.n_models as u64;
        let adwin_b = cfg.member_adwin_bytes();
        let meta_per_member = ENSEMBLE_BAG_MEMBER_META_BYTES.saturating_add(adwin_b);
        let template_b = template.member_state_bytes();
        let init_member_res = template
            .member_reserved_bytes()
            .max(template.member_refit_bytes());
        let overhead = ENSEMBLE_HEADER_BYTES
            .saturating_add(ENSEMBLE_POOL_LEAN_BYTES)
            .saturating_add(ENSEMBLE_POOL_CALIBRATOR_BYTES)
            .saturating_add(template_b)
            .saturating_add(n_m.saturating_mul(meta_per_member));
        let min_needed = overhead.saturating_add(n_m.saturating_mul(init_member_res));
        let cap = cfg.cap();
        if cap < min_needed {
            return Err(members_refusal(
                OWNER,
                &template,
                cfg.n_models,
                min_needed,
                cap,
                cap.saturating_sub(overhead) / n_m,
            ));
        }

        let member_cap = (cap.saturating_sub(overhead)) / n_m;
        template.member_set_state_cap(Some(member_cap))?;
        template.member_set_stream(0);
        let members = members_of(&template, cfg.n_models);
        let detectors = if cfg.method.uses_adwin() {
            (0..cfg.n_models)
                .map(|_| new_clf_adwin(cfg.adwin_delta, cfg.adwin_max_width, cfg.adwin_max_buckets))
                .collect()
        } else {
            Vec::new()
        };

        Ok(Self {
            pending_d_clock: vec![0.0; cfg.n_models],
            row_age: Default::default(),
            cfg,
            template,
            members,
            detectors,
            w_sum: 0.0,
            labeled_weight: 0.0,
            kish: Default::default(),
            draw_row: 0,
            n_drifts: 0,
            pool_lean: PoolLean::default(),
            pool_calibrator: PoolCalibrator::default(),
        })
    }

    /// The lean `a` in `[0, 1]` the next row's pooled forecasts are mixed
    /// by, `s_bar + a (b_bar - s_bar)` ([`PoolLean`]): 0 until the stream
    /// has given evidence for naive Bayes, and unused where the members do
    /// not read two forecasts.
    #[inline]
    pub fn pool_lean(&self) -> f64 {
        self.pool_lean.lean()
    }

    /// The posterior means of the calibration's temperature `b` and
    /// ceiling `g` ([`PoolCalibrator`]), the map being
    /// `q_k = (1 - g) p_k^b / sum_c p_c^b + g / K` on the pool `p`. They
    /// move only while `cfg.calibration` is on.
    pub fn pool_calibration(&self) -> (f64, f64) {
        self.pool_calibrator.means()
    }

    /// The calibration of the emitted pool.
    #[inline]
    pub fn pool_calibrator(&self) -> &PoolCalibrator {
        &self.pool_calibrator
    }

    /// The members' two forecasts of `x`, each pooled as the wrapper pools
    /// their reads (`shares` the pooled class shares, `nb` the pooled
    /// naive Bayes), as read before the row; `false` (both left empty)
    /// where the members do not read two forecasts or no member reads.
    pub fn pooled_forecasts_into(
        &self,
        x: &[f64],
        d_clock: f64,
        shares: &mut Vec<f64>,
        nb: &mut Vec<f64>,
    ) -> bool {
        let mut out = Step::default();
        let (mut pools, mut tempered) = (Vec::new(), Vec::new());
        let ok = self
            .score_into(x, d_clock, &mut out, None, &mut pools, &mut tempered)
            .pairs;
        shares.clear();
        nb.clear();
        if ok {
            let nc = self.cfg.n_classes;
            shares.extend_from_slice(&pools[..nc]);
            nb.extend_from_slice(&pools[nc..]);
        }
        ok
    }

    /// Ensemble configuration.
    #[inline]
    pub fn cfg(&self) -> &OnlineBaggingClassifierCfg {
        &self.cfg
    }

    /// Feature count of the wrapped base learner.
    #[inline]
    pub fn n_features(&self) -> usize {
        self.template.member_n_features()
    }

    /// Number of discrete classes.
    #[inline]
    pub fn n_classes(&self) -> usize {
        self.cfg.n_classes
    }

    /// Target count (`1`, the class label).
    #[inline]
    pub fn n_targets(&self) -> usize {
        1
    }

    /// Output count (`1 + n_classes`: predicted class followed by class probabilities).
    #[inline]
    pub fn n_outputs(&self) -> usize {
        1 + self.cfg.n_classes
    }

    /// Number of ensemble members.
    #[inline]
    pub fn n_models(&self) -> usize {
        self.members.len()
    }

    /// Accumulated total observation weight.
    #[inline]
    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    /// Write labeled weight into `out` (length 1).
    pub fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        out.push(self.labeled_weight);
        true
    }

    /// Whether the `min_weight` floor reads Kish's size of the labelled rows
    /// ([`OnlineModel::min_weight_kish`](crate::OnlineModel::min_weight_kish)).
    #[inline]
    pub(crate) fn min_weight_kish(&self) -> bool {
        self.kish.is_on()
    }

    /// Have the floor read Kish's size, or the weight. Taken up with weight
    /// already learned and no squares kept for it (a state saved while the
    /// floor read the weight), the floor goes on from that weight read as a
    /// count of rows ([`crate::sqsum::Squares::as_counts`]), as every other
    /// model's does.
    pub(crate) fn set_min_weight_kish(&mut self, on: bool) {
        self.kish.set_on(on, &[self.labeled_weight]);
    }

    /// Kish's size of the labelled rows, where the floor reads it.
    pub(crate) fn target_kish_into(&self, out: &mut Vec<f64>) -> bool {
        self.kish.counts_into(&[self.labeled_weight], out)
    }

    /// Total concept-drift member replacements performed so far.
    #[inline]
    pub fn n_drifts_detected(&self) -> u64 {
        self.n_drifts
    }

    /// Borrow all active ensemble members.
    #[inline]
    pub fn members(&self) -> &[M] {
        &self.members
    }

    /// Current packed state bytes across header, template, metadata, ADWINs,
    /// and all ensemble members.
    pub fn state_bytes(&self) -> u64 {
        let adwin_b = self.cfg.member_adwin_bytes();
        let meta = (self.members.len() as u64)
            .saturating_mul(ENSEMBLE_BAG_MEMBER_META_BYTES.saturating_add(adwin_b));
        let members_b = self
            .members
            .iter()
            .fold(0u64, |acc, m| acc.saturating_add(m.member_state_bytes()));
        ENSEMBLE_HEADER_BYTES
            .saturating_add(ENSEMBLE_POOL_LEAN_BYTES)
            .saturating_add(ENSEMBLE_POOL_CALIBRATOR_BYTES)
            .saturating_add(self.template.member_state_bytes())
            .saturating_add(meta)
            .saturating_add(members_b)
    }

    /// Worst-case packed bytes reserved across the wrapper and every member
    /// (`<= cfg.cap()`).
    pub fn reserved_bytes(&self) -> u64 {
        let adwin_b = self.cfg.member_adwin_bytes();
        let meta = (self.members.len() as u64)
            .saturating_mul(ENSEMBLE_BAG_MEMBER_META_BYTES.saturating_add(adwin_b));
        let members_b = reserved_by(&self.template, &self.members, self.cfg.method.uses_adwin());
        ENSEMBLE_HEADER_BYTES
            .saturating_add(ENSEMBLE_POOL_LEAN_BYTES)
            .saturating_add(ENSEMBLE_POOL_CALIBRATOR_BYTES)
            .saturating_add(self.template.member_state_bytes())
            .saturating_add(meta)
            .saturating_add(members_b)
    }

    /// Per-member byte budget under `self.cfg.cap()`.
    pub(crate) fn member_cap_for(&self, cap: u64) -> u64 {
        self.cfg
            .member_share(cap, self.template.member_state_bytes())
    }

    /// Set the per-group packed state cap, giving up what the state can
    /// (observers, splitters, rules, subtrees) to hold it.
    ///
    /// # Errors
    ///
    /// A cap below what the state's structure needs ([`Self::min_cap_now`]):
    /// the state and its cap are left as they were.
    pub fn set_state_cap(&mut self, cap: Option<u64>) -> Result<(), String> {
        // The cap the members were grown under holds them as they stand, so
        // a load under it goes on to the bit: a member given its cap again
        // would rank its leaves anew and could wake one the run left asleep.
        if cap == self.cfg.max_state_bytes && self.sound() {
            return Ok(());
        }
        let mut next = self.clone();
        if next.apply_state_cap(cap).is_ok() && next.sound() {
            *self = next;
            Ok(())
        } else {
            Err(crate::cap_shrink::cap_refusal(
                "online_bagging_classifier",
                cap.unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES),
                self.min_cap_now(),
            ))
        }
    }

    /// The smallest cap [`Self::set_state_cap`] takes now: what the state's
    /// structure needs once it has given up every part it can.
    pub fn min_cap_now(&self) -> u64 {
        crate::cap_shrink::least_cap(self.reserved_bytes(), |c| {
            let mut next = self.clone();
            next.apply_state_cap(Some(c)).is_ok() && next.sound()
        })
    }

    /// Update the per-group packed state cap and propagate the partitioned
    /// per-member cap immediately to the template and all live members.
    fn apply_state_cap(&mut self, cap: Option<u64>) -> Result<(), String> {
        self.cfg.max_state_bytes = cap;
        let m_cap = self.member_cap_for(self.cfg.cap());
        self.template.member_set_state_cap(Some(m_cap))?;
        for member in &mut self.members {
            member.member_set_state_cap(Some(m_cap))?;
        }
        Ok(())
    }

    /// The members, live, and the copy a replacement starts from.
    pub(crate) fn members_mut(&mut self) -> (&mut M, &mut [M]) {
        (&mut self.template, &mut self.members)
    }

    /// The copy a replacement starts from.
    pub(crate) fn template(&self) -> &M {
        &self.template
    }

    /// Structural and numeric integrity check for restored states.
    pub fn sound(&self) -> bool {
        if self.cfg.validate().is_err() {
            return false;
        }
        if validate_clf_template(
            "online_bagging_classifier",
            &self.template,
            self.cfg.n_classes,
        )
        .is_err()
        {
            return false;
        }
        if !(self.pool_lean.sound()
            && self.pool_calibrator.sound()
            && self.w_sum.is_finite()
            && self.w_sum >= 0.0
            && self.labeled_weight.is_finite()
            && self.labeled_weight >= 0.0
            && self.kish.fits(1))
        {
            return false;
        }
        if self.members.len() != self.cfg.n_models
            || self.pending_d_clock.len() != self.cfg.n_models
        {
            return false;
        }
        if !self
            .pending_d_clock
            .iter()
            .all(|d| d.is_finite() && *d >= 0.0)
        {
            return false;
        }
        let expected_det = if self.cfg.method.uses_adwin() {
            self.cfg.n_models
        } else {
            0
        };
        if self.detectors.len() != expected_det || !self.detectors.iter().all(Adwin::sound) {
            return false;
        }
        if !self.template.member_sound() || !self.members.iter().all(EnsembleMember::member_sound) {
            return false;
        }
        if !streams_sound(&self.template, &self.members, self.n_drifts) {
            return false;
        }
        self.reserved_bytes() <= self.cfg.cap()
    }

    /// Validate a deserialized wrapper before use.
    pub fn validate_restored(self) -> Result<Self, String> {
        if self.sound() {
            Ok(self)
        } else {
            Err(
                "online_bagging_classifier: it is damaged, since its saved ensemble state has \
                 invalid structure or exceeds its memory cap. Load an undamaged copy of the state \
                 file, or rebuild it from its input."
                    .into(),
            )
        }
    }

    /// The pooled read of `x` into `out`. Where every member that reads
    /// also reads two forecasts, `pools` holds their pools (the class
    /// shares then naive Bayes, `2 C` numbers), and the pool is the lean
    /// between them ([`PoolLean`]). `out` holds the pool's class and its
    /// calibrated forecast ([`PoolCalibrator`]), or the pool itself where
    /// `cfg.calibration` is off, and `tempered` the calibration's tempered
    /// pools. What it returns says which of the two the row's learning
    /// has, whatever `min_weight` withholds, so the lean and the
    /// calibration learn from every labelled row.
    fn score_into(
        &self,
        x: &[f64],
        d_clock: f64,
        out: &mut Step,
        mut oos_preds: Option<&mut Vec<Option<usize>>>,
        pools: &mut Vec<f64>,
        tempered: &mut Vec<f64>,
    ) -> Pooled {
        let nc = self.cfg.n_classes;
        out.pred.clear();
        out.extra = None;
        out.n_eff = self.w_sum;
        out.withheld = Reason::None;
        // The weight the class's members learned from: what `min_weight`
        // gates on, as each model gates a target on its own weight.
        out.target_n_eff.clear();
        out.target_n_eff.push(self.labeled_weight);
        out.share_weights();
        pools.clear();
        tempered.clear();

        if let Some(ref mut v) = oos_preds {
            v.clear();
            v.resize(self.members.len(), None);
        }

        if x.len() != self.n_features()
            || !all_usable(x)
            || !(d_clock.is_finite() && d_clock >= 0.0)
        {
            out.pred.resize(1 + nc, f64::NAN);
            return Pooled::default();
        }

        let mut prob_sum = vec![0.0; nc];
        let mut member_probs = vec![0.0; nc];
        let mut pair = vec![0.0; 2 * nc];
        pools.resize(2 * nc, 0.0);
        let mut all_pairs = true;
        let mut member_step = Step::default();
        let mut valid_members = 0usize;

        for (i, member) in self.members.iter().enumerate() {
            let eff_d = self.pending_d_clock[i] + d_clock;
            let eff_d = if eff_d.is_finite() { eff_d } else { d_clock };
            let read = read_member(
                member,
                x,
                eff_d,
                nc,
                &mut member_step,
                &mut member_probs,
                &mut pair,
                &mut all_pairs,
            );
            if let Some(cls) = read {
                if let Some(ref mut v) = oos_preds {
                    v[i] = Some(cls);
                }
                for c in 0..nc {
                    prob_sum[c] += member_probs[c];
                }
                for (p, q) in pools.iter_mut().zip(&pair) {
                    *p += q;
                }
                valid_members += 1;
            }
        }

        if valid_members == 0 {
            // No member reads yet: the ensemble's own wait.
            pools.clear();
            out.pred.resize(1 + nc, f64::NAN);
            out.withhold(Reason::WarmRows);
            return Pooled::default();
        }
        let denom = valid_members as f64;
        if all_pairs {
            for p in pools.iter_mut() {
                *p /= denom;
            }
        } else {
            pools.clear();
        }
        out.pred.push(0.0);
        if all_pairs {
            self.pool_lean.mix_onto(pools, &mut out.pred);
        } else {
            out.pred.extend(prob_sum.iter().map(|v| v / denom));
        }
        let calibrated = finish_pool(
            self.cfg.calibration.then_some(&self.pool_calibrator),
            !self.kish.meets(0, self.labeled_weight, self.cfg.min_weight),
            out,
            tempered,
        );
        Pooled {
            pairs: all_pairs,
            calibrated,
        }
    }

    /// Out-of-sample prediction into `out` without mutating state.
    pub fn predict_into(&self, x: &[f64], d_clock: f64, out: &mut Step) {
        let (mut pools, mut tempered) = (Vec::new(), Vec::new());
        self.score_into(x, d_clock, out, None, &mut pools, &mut tempered);
    }

    /// Out-of-sample prediction without mutating state.
    pub fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        let mut out = Step::default();
        self.predict_into(x, d_clock, &mut out);
        out
    }

    /// Draw bootstrap repetition count `k` for member `i`.
    #[inline]
    fn draw_k(
        &self,
        reader: &mut LaneReader,
        member_idx: usize,
        oos_pred: Option<usize>,
        y_class: usize,
    ) -> usize {
        match self.cfg.method {
            BaggingMethod::Oza | BaggingMethod::Adwin => {
                reader.next_poisson(self.cfg.lambda_value) as usize
            }
            BaggingMethod::Leveraging(LeveragingRule::Bag) => {
                reader.next_poisson(self.cfg.lambda_value) as usize
            }
            BaggingMethod::Leveraging(LeveragingRule::Me) => {
                if oos_pred != Some(y_class) {
                    1
                } else {
                    let err = self.detectors[member_idx].estimation();
                    if !(err.is_finite() && err > 0.0) {
                        0
                    } else if err >= 0.5 {
                        1
                    } else {
                        usize::from(reader.next_u01() < (err / (1.0 - err)))
                    }
                }
            }
            BaggingMethod::Leveraging(LeveragingRule::Half) => usize::from(reader.next_u01() < 0.5),
            BaggingMethod::Leveraging(LeveragingRule::Wt) => {
                1usize.saturating_add(reader.next_poisson(1.0) as usize)
            }
            BaggingMethod::Leveraging(LeveragingRule::Subag) => {
                usize::from(reader.next_poisson(1.0) > 0)
            }
        }
    }

    /// Prequential step: writes the exact out-of-sample prediction into `out`,
    /// then updates ADWIN detectors (on out-of-sample error), resamples each
    /// member via Philox `LANE_ENSEMBLE_DRAW`, and resets the worst member on
    /// error-increase drift.
    #[allow(clippy::needless_range_loop)]
    pub fn step_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        let late = self.row_age.take_both();
        let need_oos = self.cfg.method.uses_adwin();
        let mut oos_preds = Vec::new();
        let (mut pools, mut tempered) = (Vec::new(), Vec::new());
        let pooled = if need_oos {
            self.score_into(
                x,
                d_clock,
                out,
                Some(&mut oos_preds),
                &mut pools,
                &mut tempered,
            )
        } else {
            self.score_into(x, d_clock, out, None, &mut pools, &mut tempered)
        };

        if !(d_clock.is_finite() && d_clock >= 0.0) {
            return;
        }
        // The wrapper's own sums age on the stream's clock on every row, as
        // its base's do, a row of weight 0 and a row with no label included:
        // `W <- f W + w`, the base's own recursion to the bit.
        let f = self.cfg.decay.factor(d_clock);
        self.labeled_weight *= f;
        if self.kish.is_on() {
            self.kish.decay(0, f);
        }
        self.pool_lean.age(f);
        self.pool_calibrator.age(f);
        // A row no member learns from -- a weight of 0, or a value refused --
        // ages the members by its clock step all the same, at their next
        // update, and touches no counter.
        if x.len() != self.n_features()
            || !all_usable(x)
            || !(usable(weight) && weight >= f64::MIN_POSITIVE)
        {
            self.w_sum *= f;
            carry_d_clock(&mut self.pending_d_clock, d_clock);
            return;
        }
        self.w_sum = f * self.w_sum + weight;
        let Some(c) = parse_class_label(y, self.cfg.n_classes) else {
            carry_d_clock(&mut self.pending_d_clock, d_clock);
            return;
        };
        self.labeled_weight += weight;
        if self.kish.is_on() {
            self.kish.add_to(0, 1.0, weight);
        }
        // The pool's lean learns the row at its own weight, from the pools
        // read before any member learns it.
        if pooled.pairs {
            self.pool_lean.learn(&pools, c, weight);
        }
        // The calibration learns the row at its own weight, from the
        // tempered pools of the forecast it read, before any member learns.
        if pooled.calibrated {
            let age = late.map(|(age, _)| age);
            self.pool_calibrator
                .learn_late(&tempered, self.cfg.n_classes, c, weight, age);
        }

        let stream = DrawStream::new(self.cfg.seed, self.cfg.group_id, self.cfg.slot_id);
        let mut reader = stream.reader(LANE_ENSEMBLE_DRAW, self.draw_row, 0);
        self.draw_row = self.draw_row.wrapping_add(1);

        let mut change_detected = false;
        let mut scratch = Step::default();
        let y_one = [Some(c as f64)];

        for i in 0..self.members.len() {
            let oos = if need_oos { oos_preds[i] } else { None };
            // Compute resampling weight `k` before updating ADWIN so `me`
            // reads the pre-row error rate cleanly.
            let k = self.draw_k(&mut reader, i, oos, c);

            // Feed out-of-sample 0/1 error (NOT accuracy) into ADWIN before
            // learning this row (Bifet et al. 2009 / 2010).
            if need_oos && let Some(pred_c) = oos {
                let err = if pred_c == c { 0.0 } else { 1.0 };
                let prev_est = self.detectors[i].estimation();
                if self.detectors[i].update(err) && self.detectors[i].estimation() > prev_est {
                    change_detected = true;
                }
            }

            step_member_k(
                &mut self.members[i],
                &mut self.pending_d_clock[i],
                k,
                MemberRow {
                    x,
                    y: &y_one,
                    d_clock,
                    weight,
                    late,
                    places: None,
                },
                &mut scratch,
            );
        }

        if change_detected {
            let worst = worst_adwin_idx(&self.detectors);
            self.members[worst] = replacement_of(&self.template, self.members.len(), self.n_drifts);
            self.detectors[worst].reset();
            self.pending_d_clock[worst] = 0.0;
            self.n_drifts = self.n_drifts.saturating_add(1);
        }
    }

    /// A late row's age, for the next step
    /// ([`OnlineModel::hold_row_age`](crate::OnlineModel::hold_row_age)): its
    /// members learn the row at it, and the calibration counts it by it.
    #[inline]
    pub(crate) fn hold_row_age(&mut self, age: f64, clock: f64) {
        self.row_age.hold(age, clock);
    }

    /// Drop a held age: the row it was for is refused.
    #[inline]
    pub(crate) fn drop_row_age(&mut self) {
        self.row_age.take();
    }

    /// `min_weight` set to `floor`, returning the one it held: the floor
    /// the bank reads a row it scores and does not step against.
    pub(crate) fn replace_min_weight(&mut self, floor: f64) -> f64 {
        std::mem::replace(&mut self.cfg.min_weight, floor)
    }

    /// The cap set as given, with no member made to fit under it: the load
    /// is then refused in the cap's words where the members do not fit.
    pub(crate) fn replace_cap(&mut self, cap: Option<u64>) {
        self.cfg.max_state_bytes = cap;
    }

    /// The wrapper with its template and members passed through `f`, which
    /// may refuse them: the load of a saved wrapper runs each through its
    /// own kind's checks.
    pub(crate) fn try_replace_bases<E>(
        mut self,
        f: impl FnOnce(M, Vec<M>) -> Result<(M, Vec<M>), E>,
    ) -> Result<Self, E> {
        let (template, members) = f(self.template, self.members)?;
        self.template = template;
        self.members = members;
        Ok(self)
    }

    /// Prequential step returning the out-of-sample [`Step`].
    pub fn step(&mut self, x: &[f64], y: &[Option<f64>], d_clock: f64, weight: f64) -> Step {
        let mut out = Step::default();
        self.step_into(x, y, d_clock, weight, &mut out);
        out
    }
}

/// Configuration for [`OnlineBaggingRegressor`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnlineBaggingRegressorCfg {
    /// Number of regression targets (`>= 1`; default `1`).
    pub n_targets: usize,
    /// Number of bagged base learners (`1..=256`; default `10`).
    pub n_models: usize,
    /// Online bagging variant (default `BaggingMethod::Oza`; `Leveraging(Me)`
    /// is classification-only and refused).
    pub method: BaggingMethod,
    /// Poisson resampling mean `lambda_value` (`> 0`, finite; default `1.0`).
    pub lambda_value: f64,
    /// Prediction aggregation rule across ensemble members (default `Mean`).
    pub aggregation: EnsembleAggregation,
    /// ADWIN confidence `delta` in `(0, 1)` used when `method` is `Adwin` or
    /// `Leveraging(_)` (default `0.002`).
    pub adwin_delta: f64,
    /// Bounded ADWIN window width per member (`>= 32`; default `2048`).
    pub adwin_max_width: u64,
    /// ADWIN bucket cap per exponential-histogram level (`>= 2`; default `5`).
    pub adwin_max_buckets: usize,
    /// Deterministic Philox RNG seed (default `0`).
    pub seed: u64,
    /// Deterministic Philox group identifier (default `0`).
    pub group_id: u64,
    /// Deterministic Philox bank-slot identifier (default `0`).
    pub slot_id: u64,
    /// Minimum labelled weight a target (the class label, or each regression
    /// target) has accumulated before its prediction is emitted (default
    /// `0.0`); a row without the target's label adds nothing to it.
    pub min_weight: f64,
    /// Per-group packed state byte cap (`None` uses the crate default of 256 KiB).
    pub max_state_bytes: Option<u64>,
    /// The decay the wrapper's own sums age by, which is the spec's and
    /// the members' own: `n_eff` is the stream's weight on the base's
    /// recursion `W <- factor(d) W + w`, with no resampling count in it
    /// (default none).
    pub decay: Decay,
    /// Report the members replaced on a drift before each row, the count as
    /// the state stood when the row was read (default `false`).
    pub emit_n_replaced: bool,
}

impl Default for OnlineBaggingRegressorCfg {
    fn default() -> Self {
        Self {
            n_targets: 1,
            n_models: DEFAULT_ENSEMBLE_N_MODELS,
            method: BaggingMethod::Oza,
            lambda_value: 1.0,
            aggregation: EnsembleAggregation::Mean,
            adwin_delta: 0.002,
            adwin_max_width: DEFAULT_ENSEMBLE_ADWIN_MAX_WIDTH,
            adwin_max_buckets: DEFAULT_ENSEMBLE_ADWIN_MAX_BUCKETS,
            seed: 0,
            group_id: 0,
            slot_id: 0,
            min_weight: 0.0,
            max_state_bytes: None,
            decay: Decay::Halflife(f64::INFINITY),
            emit_n_replaced: false,
        }
    }
}

impl OnlineBaggingRegressorCfg {
    /// Each member's share of a cap of `cap` bytes, beside the wrapper's own
    /// and a template that holds `template_bytes`
    /// ([`EnsembleMember::member_state_bytes`]).
    pub fn member_share(&self, cap: u64, template_bytes: u64) -> u64 {
        let n_m = self.n_models.max(1) as u64;
        let adwin_b = self.member_adwin_bytes();
        let overhead = ENSEMBLE_HEADER_BYTES
            .saturating_add(template_bytes)
            .saturating_add(
                n_m.saturating_mul(ENSEMBLE_BAG_MEMBER_META_BYTES.saturating_add(adwin_b)),
            );
        cap.saturating_sub(overhead) / n_m
    }

    /// Convenience preset for ADWIN bagging regression.
    pub fn adwin(n_targets: usize) -> Self {
        Self {
            n_targets,
            method: BaggingMethod::Adwin,
            ..Default::default()
        }
    }

    /// Convenience preset for Leveraging Bagging regression (`lambda_value = 6.0`).
    pub fn leveraging(n_targets: usize, rule: LeveragingRule) -> Self {
        Self {
            n_targets,
            method: BaggingMethod::Leveraging(rule),
            lambda_value: 6.0,
            ..Default::default()
        }
    }

    /// Effective packed state cap in bytes.
    #[inline]
    pub fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(DEFAULT_STATE_BYTES)
    }

    /// Per-member continuous ADWIN byte footprint (`0` for `BaggingMethod::Oza`).
    #[inline]
    pub fn member_adwin_bytes(&self) -> u64 {
        if self.method.uses_adwin() {
            ensemble_adwin_bytes(self.adwin_max_width, self.adwin_max_buckets, true)
        } else {
            0
        }
    }

    /// Validate all configuration parameters.
    pub fn validate(&self) -> Result<(), String> {
        const OWNER: &str = "online_bagging_regressor";
        let mut no = crate::Refusals::new();
        if self.n_targets == 0 {
            no.refuse(format!(
                "{OWNER}: n_targets must be at least 1, but it is 0. Set n_targets to 1 or more."
            ));
        }
        if matches!(self.method, BaggingMethod::Leveraging(LeveragingRule::Me)) {
            no.refuse(format!(
                "{OWNER}: method leveraging me is only valid for classification, not for \
                 regression. Use oza, adwin, leveraging bag, leveraging half, leveraging wt or \
                 leveraging subag."
            ));
        }
        if !(self.lambda_value.is_finite()
            && self.lambda_value > 0.0
            && self.lambda_value <= 10_000.0)
        {
            no.refuse(format!(
                "{OWNER}: lambda_value must be finite, above 0 and at most 10000, but it is {}. Set \
                 lambda_value to a positive rate such as 1.0 or 6.0.",
                self.lambda_value
            ));
        }
        if !(self.adwin_delta.is_finite() && self.adwin_delta > 0.0 && self.adwin_delta < 1.0) {
            no.refuse(format!(
                "{OWNER}: adwin_delta must be finite, above 0 and below 1, but it is {}. Set \
                 adwin_delta to a confidence level such as 0.002.",
                self.adwin_delta
            ));
        }
        validate_shared_ensemble_cfg(
            OWNER,
            self.n_models,
            self.adwin_max_width,
            self.adwin_max_buckets,
            self.min_weight,
            self.max_state_bytes,
            &mut no,
        );
        validate_ensemble_decay(OWNER, self.decay, &mut no);
        no.finish()
    }
}

/// Multi-target online bagging regressor over any [`EnsembleMember`] base
/// learner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnlineBaggingRegressor<M> {
    cfg: OnlineBaggingRegressorCfg,
    template: M,
    members: Vec<M>,
    pending_d_clock: Vec<f64>,
    detectors: Vec<Adwin>,
    w_sum: f64,
    target_weights: Vec<f64>,
    /// Each target's `Σw²` over its labelled rows, aged as its weight, by the
    /// square of the decay: kept while the default `min_weight` floor reads
    /// Kish's size
    /// ([`OnlineModel::min_weight_kish`](crate::OnlineModel::min_weight_kish)),
    /// and empty, and not written, while it reads the weight.
    #[serde(default, skip_serializing_if = "crate::sqsum::squares_off")]
    kish: crate::sqsum::Squares,
    draw_row: u64,
    n_drifts: u64,
    /// A late row's age, held for the next step
    /// ([`OnlineModel::hold_row_age`](crate::OnlineModel::hold_row_age)).
    #[serde(skip)]
    row_age: crate::own_size::RowAge,
    /// Where the next step's row was predicted and is learned
    /// ([`OnlineModel::hold_places`](crate::OnlineModel::hold_places)).
    #[serde(skip)]
    places: crate::own_size::RowPlaces,
}

impl<M: EnsembleMember> OnlineBaggingRegressor<M> {
    /// Build a new online bagging regressor by cloning `template` `n_models`
    /// times and partitioning `max_state_bytes` across all members.
    pub fn new(cfg: OnlineBaggingRegressorCfg, mut template: M) -> Result<Self, String> {
        const OWNER: &str = "online_bagging_regressor";
        cfg.validate()?;
        if template.member_n_features() == 0 {
            return Err(format!(
                "{OWNER}: base model must have at least 1 feature, but it has 0. Pass a base \
                 model configured with n_features of 1 or more."
            ));
        }
        if template.member_n_targets() != cfg.n_targets {
            return Err(format!(
                "{OWNER}: base model must have {} targets, but it has {}. Set the base model's \
                 n_targets to {}.",
                cfg.n_targets,
                template.member_n_targets(),
                cfg.n_targets,
            ));
        }
        // A member's prediction for target `t` is read as its output `t`, so
        // a base with several fits a target (a ridge grid, feature sets),
        // laid out target by target, would be read off the wrong fit.
        if template.member_n_outputs() != cfg.n_targets {
            return Err(format!(
                "{OWNER}: base model must emit one output a target ({}), but it emits {}: it \
                 fits more than one model a target, and the wrapper reads one prediction a \
                 target. Give the base one ridge and at most one feature set.",
                cfg.n_targets,
                template.member_n_outputs(),
            ));
        }

        let n_m = cfg.n_models as u64;
        let adwin_b = cfg.member_adwin_bytes();
        let meta_per_member = ENSEMBLE_BAG_MEMBER_META_BYTES.saturating_add(adwin_b);
        let template_b = template.member_state_bytes();
        let init_member_res = template
            .member_reserved_bytes()
            .max(template.member_refit_bytes());
        let overhead = ENSEMBLE_HEADER_BYTES
            .saturating_add(template_b)
            .saturating_add(n_m.saturating_mul(meta_per_member));
        let min_needed = overhead.saturating_add(n_m.saturating_mul(init_member_res));
        let cap = cfg.cap();
        if cap < min_needed {
            return Err(members_refusal(
                OWNER,
                &template,
                cfg.n_models,
                min_needed,
                cap,
                cap.saturating_sub(overhead) / n_m,
            ));
        }

        let member_cap = (cap.saturating_sub(overhead)) / n_m;
        template.member_set_state_cap(Some(member_cap))?;
        template.member_set_stream(0);
        let members = members_of(&template, cfg.n_models);
        let detectors = if cfg.method.uses_adwin() {
            (0..cfg.n_models)
                .map(|_| new_reg_adwin(cfg.adwin_delta, cfg.adwin_max_width, cfg.adwin_max_buckets))
                .collect()
        } else {
            Vec::new()
        };

        Ok(Self {
            pending_d_clock: vec![0.0; cfg.n_models],
            row_age: Default::default(),
            places: Default::default(),
            target_weights: vec![0.0; cfg.n_targets],
            kish: Default::default(),
            cfg,
            template,
            members,
            detectors,
            w_sum: 0.0,
            draw_row: 0,
            n_drifts: 0,
        })
    }

    /// Ensemble configuration.
    #[inline]
    pub fn cfg(&self) -> &OnlineBaggingRegressorCfg {
        &self.cfg
    }

    /// Feature count of the wrapped base learner.
    #[inline]
    pub fn n_features(&self) -> usize {
        self.template.member_n_features()
    }

    /// Number of regression targets.
    #[inline]
    pub fn n_targets(&self) -> usize {
        self.cfg.n_targets
    }

    /// Number of output predictions (`n_targets`).
    #[inline]
    pub fn n_outputs(&self) -> usize {
        self.cfg.n_targets
    }

    /// Number of ensemble members.
    #[inline]
    pub fn n_models(&self) -> usize {
        self.members.len()
    }

    /// Accumulated total observation weight.
    #[inline]
    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    /// Write per-target labeled weights into `out`.
    pub fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        out.extend_from_slice(&self.target_weights);
        true
    }

    /// Whether the `min_weight` floor reads Kish's size of the labelled rows
    /// ([`OnlineModel::min_weight_kish`](crate::OnlineModel::min_weight_kish)).
    #[inline]
    pub(crate) fn min_weight_kish(&self) -> bool {
        self.kish.is_on()
    }

    /// Have the floor read Kish's size, or the weight. Taken up with weight
    /// already learned and no squares kept for it (a state saved while the
    /// floor read the weight), the floor goes on from that weight read as a
    /// count of rows ([`crate::sqsum::Squares::as_counts`]), as every other
    /// model's does.
    pub(crate) fn set_min_weight_kish(&mut self, on: bool) {
        self.kish.set_on(on, &self.target_weights);
    }

    /// Kish's size of the labelled rows, where the floor reads it.
    pub(crate) fn target_kish_into(&self, out: &mut Vec<f64>) -> bool {
        self.kish.counts_into(&self.target_weights, out)
    }

    /// Total concept-drift member replacements performed so far.
    #[inline]
    pub fn n_drifts_detected(&self) -> u64 {
        self.n_drifts
    }

    /// Borrow all active ensemble members.
    #[inline]
    pub fn members(&self) -> &[M] {
        &self.members
    }

    /// Current packed state bytes across header, template, metadata, ADWINs,
    /// and all ensemble members.
    pub fn state_bytes(&self) -> u64 {
        let adwin_b = self.cfg.member_adwin_bytes();
        let meta = (self.members.len() as u64)
            .saturating_mul(ENSEMBLE_BAG_MEMBER_META_BYTES.saturating_add(adwin_b));
        let members_b = self
            .members
            .iter()
            .fold(0u64, |acc, m| acc.saturating_add(m.member_state_bytes()));
        ENSEMBLE_HEADER_BYTES
            .saturating_add(self.template.member_state_bytes())
            .saturating_add(meta)
            .saturating_add(members_b)
    }

    /// Worst-case packed bytes reserved across the wrapper and every member
    /// (`<= cfg.cap()`).
    pub fn reserved_bytes(&self) -> u64 {
        let adwin_b = self.cfg.member_adwin_bytes();
        let meta = (self.members.len() as u64)
            .saturating_mul(ENSEMBLE_BAG_MEMBER_META_BYTES.saturating_add(adwin_b));
        let members_b = reserved_by(&self.template, &self.members, self.cfg.method.uses_adwin());
        ENSEMBLE_HEADER_BYTES
            .saturating_add(self.template.member_state_bytes())
            .saturating_add(meta)
            .saturating_add(members_b)
    }

    pub(crate) fn member_cap_for(&self, cap: u64) -> u64 {
        self.cfg
            .member_share(cap, self.template.member_state_bytes())
    }

    /// Set the per-group packed state cap, giving up what the state can
    /// (observers, splitters, rules, subtrees) to hold it.
    ///
    /// # Errors
    ///
    /// A cap below what the state's structure needs ([`Self::min_cap_now`]):
    /// the state and its cap are left as they were.
    pub fn set_state_cap(&mut self, cap: Option<u64>) -> Result<(), String> {
        // The cap the members were grown under holds them as they stand, so
        // a load under it goes on to the bit: a member given its cap again
        // would rank its leaves anew and could wake one the run left asleep.
        if cap == self.cfg.max_state_bytes && self.sound() {
            return Ok(());
        }
        let mut next = self.clone();
        if next.apply_state_cap(cap).is_ok() && next.sound() {
            *self = next;
            Ok(())
        } else {
            Err(crate::cap_shrink::cap_refusal(
                "online_bagging_regressor",
                cap.unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES),
                self.min_cap_now(),
            ))
        }
    }

    /// The smallest cap [`Self::set_state_cap`] takes now: what the state's
    /// structure needs once it has given up every part it can.
    pub fn min_cap_now(&self) -> u64 {
        crate::cap_shrink::least_cap(self.reserved_bytes(), |c| {
            let mut next = self.clone();
            next.apply_state_cap(Some(c)).is_ok() && next.sound()
        })
    }

    /// Update the per-group packed state cap and propagate the partitioned
    /// per-member cap immediately to the template and all live members.
    fn apply_state_cap(&mut self, cap: Option<u64>) -> Result<(), String> {
        self.cfg.max_state_bytes = cap;
        let m_cap = self.member_cap_for(self.cfg.cap());
        self.template.member_set_state_cap(Some(m_cap))?;
        for member in &mut self.members {
            member.member_set_state_cap(Some(m_cap))?;
        }
        Ok(())
    }

    /// The members, live, and the copy a replacement starts from.
    pub(crate) fn members_mut(&mut self) -> (&mut M, &mut [M]) {
        (&mut self.template, &mut self.members)
    }

    /// The copy a replacement starts from.
    pub(crate) fn template(&self) -> &M {
        &self.template
    }

    /// Structural and numeric integrity check for restored states.
    pub fn sound(&self) -> bool {
        if self.cfg.validate().is_err() {
            return false;
        }
        if self.template.member_n_features() == 0
            || self.template.member_n_targets() != self.cfg.n_targets
            || self.template.member_n_outputs() != self.cfg.n_targets
        {
            return false;
        }
        if !(self.w_sum.is_finite() && self.w_sum >= 0.0) {
            return false;
        }
        if self.target_weights.len() != self.cfg.n_targets
            || !self.kish.fits(self.cfg.n_targets)
            || !self
                .target_weights
                .iter()
                .all(|w| w.is_finite() && *w >= 0.0)
        {
            return false;
        }
        if self.members.len() != self.cfg.n_models
            || self.pending_d_clock.len() != self.cfg.n_models
        {
            return false;
        }
        if !self
            .pending_d_clock
            .iter()
            .all(|d| d.is_finite() && *d >= 0.0)
        {
            return false;
        }
        let expected_det = if self.cfg.method.uses_adwin() {
            self.cfg.n_models
        } else {
            0
        };
        if self.detectors.len() != expected_det || !self.detectors.iter().all(Adwin::sound) {
            return false;
        }
        if !self.template.member_sound() || !self.members.iter().all(EnsembleMember::member_sound) {
            return false;
        }
        if !streams_sound(&self.template, &self.members, self.n_drifts) {
            return false;
        }
        self.reserved_bytes() <= self.cfg.cap()
    }

    /// Validate a deserialized wrapper before use.
    pub fn validate_restored(self) -> Result<Self, String> {
        if self.sound() {
            Ok(self)
        } else {
            Err(
                "online_bagging_regressor: it is damaged, since its saved ensemble state has \
                 invalid structure or exceeds its memory cap. Load an undamaged copy of the state \
                 file, or rebuild it from its input."
                    .into(),
            )
        }
    }

    fn score_into(
        &self,
        x: &[f64],
        d_clock: f64,
        out: &mut Step,
        mut oos_preds: Option<&mut Vec<f64>>,
    ) {
        let nt = self.cfg.n_targets;
        let nm = self.members.len();
        out.pred.clear();
        out.extra = None;
        out.n_eff = self.w_sum;
        out.withheld = Reason::None;
        // Each target's labelled weight: what its `min_weight` gate reads,
        // as each model gates a target on its own weight.
        out.target_n_eff.clear();
        out.target_n_eff.extend_from_slice(&self.target_weights);
        out.share_weights();

        if let Some(ref mut v) = oos_preds {
            v.clear();
            v.resize(nm * nt, f64::NAN);
        }

        if x.len() != self.n_features()
            || !all_usable(x)
            || !(d_clock.is_finite() && d_clock >= 0.0)
        {
            out.pred.resize(nt, f64::NAN);
            return;
        }

        let mut member_step = Step::default();
        let mut vals_by_target: Vec<Vec<f64>> = (0..nt).map(|_| Vec::with_capacity(nm)).collect();

        for (i, member) in self.members.iter().enumerate() {
            let eff_d = self.pending_d_clock[i] + d_clock;
            let eff_d = if eff_d.is_finite() { eff_d } else { d_clock };
            member.member_predict_into(x, eff_d, &mut member_step);
            for (t, slot) in vals_by_target.iter_mut().enumerate() {
                if let Some(&p) = member_step.pred.get(t)
                    && p.is_finite()
                {
                    if let Some(ref mut v) = oos_preds {
                        v[i * nt + t] = p;
                    }
                    slot.push(p);
                }
            }
        }

        for (t, vals) in vals_by_target.iter_mut().enumerate() {
            if vals.is_empty() {
                // No member reads this target yet: the ensemble's own wait.
                out.pred.push(f64::NAN);
                out.withhold(Reason::WarmRows);
                continue;
            }
            if !self
                .kish
                .meets(t, self.target_weights[t], self.cfg.min_weight)
            {
                out.pred.push(f64::NAN);
                continue;
            }
            let agg = match self.cfg.aggregation {
                EnsembleAggregation::Mean => vals.iter().sum::<f64>() / (vals.len() as f64),
                EnsembleAggregation::Median => {
                    vals.sort_by(f64::total_cmp);
                    let mid = vals.len() / 2;
                    if vals.len().is_multiple_of(2) {
                        0.5 * (vals[mid - 1] + vals[mid])
                    } else {
                        vals[mid]
                    }
                }
            };
            out.pred.push(agg);
        }
    }

    /// Out-of-sample prediction into `out` without mutating state.
    pub fn predict_into(&self, x: &[f64], d_clock: f64, out: &mut Step) {
        self.score_into(x, d_clock, out, None);
    }

    /// Out-of-sample prediction without mutating state.
    pub fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        let mut out = Step::default();
        self.predict_into(x, d_clock, &mut out);
        out
    }

    #[inline]
    fn draw_k(&self, reader: &mut LaneReader) -> usize {
        match self.cfg.method {
            BaggingMethod::Oza
            | BaggingMethod::Adwin
            | BaggingMethod::Leveraging(LeveragingRule::Bag) => {
                reader.next_poisson(self.cfg.lambda_value) as usize
            }
            BaggingMethod::Leveraging(LeveragingRule::Half) => usize::from(reader.next_u01() < 0.5),
            BaggingMethod::Leveraging(LeveragingRule::Wt) => {
                1usize.saturating_add(reader.next_poisson(1.0) as usize)
            }
            BaggingMethod::Leveraging(LeveragingRule::Subag) => {
                usize::from(reader.next_poisson(1.0) > 0)
            }
            BaggingMethod::Leveraging(LeveragingRule::Me) => 1,
        }
    }

    /// Prequential step: writes the exact out-of-sample prediction into `out`,
    /// then updates scale-free ADWIN detectors on out-of-sample MAE, resamples
    /// each member via Philox `LANE_ENSEMBLE_DRAW`, and replaces the worst
    /// member on error-increase drift.
    pub fn step_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        let late = self.row_age.take_both();
        let places = self.places.take();
        let need_oos = self.cfg.method.uses_adwin();
        let mut oos_preds = Vec::new();
        if need_oos {
            self.score_into(x, d_clock, out, Some(&mut oos_preds));
        } else {
            self.score_into(x, d_clock, out, None);
        }

        if y.len() != self.cfg.n_targets || !(d_clock.is_finite() && d_clock >= 0.0) {
            return;
        }
        // The wrapper's own sums age on the stream's clock on every row, as
        // its base's do, a row of weight 0 and a row with no target
        // included: `W <- f W + w`, the base's own recursion to the bit.
        let f = self.template.member_decay_factor(self.cfg.decay, d_clock);
        for tw in &mut self.target_weights {
            *tw *= f;
        }
        self.kish.age(|_| false, f, 0.0);
        // A row no member learns from -- a weight of 0, or a value refused --
        // ages the members by its clock step all the same, at their next
        // update, and touches no counter.
        if x.len() != self.n_features()
            || !all_usable(x)
            || !(usable(weight) && weight >= f64::MIN_POSITIVE)
        {
            self.w_sum *= f;
            carry_d_clock(&mut self.pending_d_clock, d_clock);
            return;
        }
        self.w_sum = f * self.w_sum + weight;
        let nt = self.cfg.n_targets;
        let mut any_obs = false;
        let mut y_clean = Vec::with_capacity(nt);
        for (ti, &yo) in y.iter().enumerate() {
            if let Some(v) = yo
                && usable(v)
            {
                self.target_weights[ti] += weight;
                if self.kish.is_on() {
                    self.kish.add_to(ti, 1.0, weight);
                }
                y_clean.push(Some(v));
                any_obs = true;
            } else {
                y_clean.push(None);
            }
        }

        if !any_obs {
            carry_d_clock(&mut self.pending_d_clock, d_clock);
            return;
        }

        let stream = DrawStream::new(self.cfg.seed, self.cfg.group_id, self.cfg.slot_id);
        let mut reader = stream.reader(LANE_ENSEMBLE_DRAW, self.draw_row, 0);
        self.draw_row = self.draw_row.wrapping_add(1);

        let mut change_detected = false;
        let mut scratch = Step::default();

        for i in 0..self.members.len() {
            let k = self.draw_k(&mut reader);

            if need_oos {
                let mut err_sum = 0.0;
                let mut err_cnt = 0usize;
                for (t, &yo) in y_clean.iter().enumerate() {
                    if let Some(yv) = yo {
                        let p = oos_preds[i * nt + t];
                        if p.is_finite() {
                            let ae = (yv - p).abs();
                            if ae.is_finite() {
                                err_sum += ae;
                                err_cnt += 1;
                            }
                        }
                    }
                }
                if err_cnt > 0 {
                    let mae = err_sum / (err_cnt as f64);
                    let prev_est = self.detectors[i].estimation();
                    if self.detectors[i].update(mae) && self.detectors[i].estimation() > prev_est {
                        change_detected = true;
                    }
                }
            }

            step_member_k(
                &mut self.members[i],
                &mut self.pending_d_clock[i],
                k,
                MemberRow {
                    x,
                    y: &y_clean,
                    d_clock,
                    weight,
                    late,
                    places,
                },
                &mut scratch,
            );
        }

        if change_detected {
            let worst = worst_adwin_idx(&self.detectors);
            self.members[worst] = replacement_of(&self.template, self.members.len(), self.n_drifts);
            self.detectors[worst].reset();
            self.pending_d_clock[worst] = 0.0;
            self.n_drifts = self.n_drifts.saturating_add(1);
        }
    }

    /// A late row's age, for the next step
    /// ([`OnlineModel::hold_row_age`](crate::OnlineModel::hold_row_age)): its
    /// members learn the row at it, and the calibration counts it by it.
    #[inline]
    pub(crate) fn hold_row_age(&mut self, age: f64, clock: f64) {
        self.row_age.hold(age, clock);
    }

    /// Where the next step's row was predicted and is learned
    /// ([`OnlineModel::hold_places`](crate::OnlineModel::hold_places)), for
    /// its members.
    #[inline]
    pub(crate) fn hold_places(&mut self, at: crate::Stamp, learned: crate::Stamp) {
        self.places.hold(at, learned);
    }

    /// Drop what is held for a row: it is refused.
    #[inline]
    pub(crate) fn drop_row_age(&mut self) {
        self.row_age.take();
        self.places.take();
    }

    /// `min_weight` set to `floor`, returning the one it held: the floor
    /// the bank reads a row it scores and does not step against.
    pub(crate) fn replace_min_weight(&mut self, floor: f64) -> f64 {
        std::mem::replace(&mut self.cfg.min_weight, floor)
    }

    /// The cap set as given, with no member made to fit under it: the load
    /// is then refused in the cap's words where the members do not fit.
    pub(crate) fn replace_cap(&mut self, cap: Option<u64>) {
        self.cfg.max_state_bytes = cap;
    }

    /// The wrapper with its template and members passed through `f`, which
    /// may refuse them: the load of a saved wrapper runs each through its
    /// own kind's checks.
    pub(crate) fn try_replace_bases<E>(
        mut self,
        f: impl FnOnce(M, Vec<M>) -> Result<(M, Vec<M>), E>,
    ) -> Result<Self, E> {
        let (template, members) = f(self.template, self.members)?;
        self.template = template;
        self.members = members;
        Ok(self)
    }

    /// Prequential step returning the out-of-sample [`Step`].
    pub fn step(&mut self, x: &[f64], y: &[Option<f64>], d_clock: f64, weight: f64) -> Step {
        let mut out = Step::default();
        self.step_into(x, y, d_clock, weight, &mut out);
        out
    }
}

#[cfg(test)]
mod mutant_q_tests;
#[cfg(test)]
mod mutant_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::INPUT_BOUND;
    use crate::{
        Covariance, Decay, EwClass, EwClassCfg, EwRidge, EwRidgeCfg, HoeffdingTreeClassifier,
        HoeffdingTreeClassifierCfg, HoeffdingTreeRegressor, HoeffdingTreeRegressorCfg, TargetGaps,
    };

    #[test]
    fn bagging_clf_predict_matches_step_and_zero_weight_is_bit_identical() {
        let base = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            n_features: 3,
            n_classes: 2,
            grace_period: 25.0,
            delta: 0.01,
            ..Default::default()
        })
        .unwrap();
        let cfg = OnlineBaggingClassifierCfg {
            n_classes: 2,
            n_models: 5,
            method: BaggingMethod::Adwin,
            seed: 42,
            ..Default::default()
        };
        let mut a = OnlineBaggingClassifier::new(cfg.clone(), base.clone()).unwrap();
        let mut b = OnlineBaggingClassifier::new(cfg, base).unwrap();

        let mut s = 0x618_0001_u64;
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
            let y = if i % 11 == 0 {
                None
            } else {
                Some(if x[0] + x[1] > 0.0 { 1.0 } else { 0.0 })
            };
            let pa = a.predict(&x, 1.0);
            let sa = a.step(&x, &[y], 1.0, 1.0);
            assert_eq!(pa.n_eff.to_bits(), sa.n_eff.to_bits());
            for (p, q) in pa.pred.iter().zip(&sa.pred) {
                assert_eq!(p.to_bits(), q.to_bits(), "row {i}: predict != step");
            }
            if i % 3 == 0 {
                // A clock step of 0: a zero-weight row's step carries into
                // the next row's, which `ensemble_weights.rs` holds.
                let z = b.step(&x, &[y], 0.0, 0.0);
                assert_eq!(z.n_eff.to_bits(), pa.n_eff.to_bits());
            }
            let sb = b.step(&x, &[y], 1.0, 1.0);
            for (p, q) in sa.pred.iter().zip(&sb.pred) {
                assert_eq!(p.to_bits(), q.to_bits(), "row {i}: zero-weight drift");
            }
            assert!(a.state_bytes() <= a.reserved_bytes());
            assert!(a.reserved_bytes() <= a.cfg().cap());
        }
        assert_eq!(a, b);
        assert!(a.sound());

        let bytes = rmp_serde::to_vec_named(&a).unwrap();
        let mut restored =
            rmp_serde::from_slice::<OnlineBaggingClassifier<HoeffdingTreeClassifier>>(&bytes)
                .unwrap()
                .validate_restored()
                .unwrap();
        assert_eq!(a, restored);
        assert_eq!(
            a.step(&[0.5, 0.5, 0.0], &[Some(1.0)], 1.0, 1.0),
            restored.step(&[0.5, 0.5, 0.0], &[Some(1.0)], 1.0, 1.0)
        );

        let before = restored.clone();
        let bad_x = restored.step(&[f64::NAN, 0.0, 0.0], &[Some(1.0)], 0.0, 1.0);
        assert!(bad_x.pred.iter().all(|v| v.is_nan()));
        let huge_x = restored.step(&[INPUT_BOUND * 2.0, 0.0, 0.0], &[Some(1.0)], 0.0, 1.0);
        assert!(huge_x.pred.iter().all(|v| v.is_nan()));
        assert_eq!(restored, before);
    }

    #[test]
    fn bagging_wraps_clock_decayed_ewclass_and_ewridge_with_exact_predict_step_parity() {
        let ew_clf = EwClass::new(EwClassCfg {
            n_features: 2,
            n_classes: 2,
            decay: Decay::Halflife(20.0),
            min_weight: 0.0,
            covariance: Covariance::Diagonal,
            precision_prior: 1e-2,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            shrinkage: None,
        })
        .unwrap();
        let mut bag_clf = OnlineBaggingClassifier::new(
            OnlineBaggingClassifierCfg {
                n_classes: 2,
                n_models: 4,
                method: BaggingMethod::Oza,
                seed: 7,
                ..Default::default()
            },
            ew_clf,
        )
        .unwrap();

        let ew_reg = EwRidge::new(EwRidgeCfg {
            n_features: 2,
            n_targets: 2,
            fit_intercept: true,
            decay: Decay::Halflife(20.0),
            ridge: vec![0.1],
            feature_sets: vec![],
            standardize: false,
            ridge_scale: false,
            coef_prior: None,
            session_shrink: None,
            long_half_life: None,
            min_weight: 0.0,
            solve_every: 0.0,
            solve_share: None,
            max_rows_between_solves: 1,
            gram_block_rows: 0,
            target_gaps: TargetGaps::OwnRows,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            constraints: None,
            evidence: None,
            constraint: None,
            prior_weight: None,
            prior_include_intercept: true,
        })
        .unwrap();
        let mut bag_reg = OnlineBaggingRegressor::new(
            OnlineBaggingRegressorCfg {
                n_targets: 2,
                n_models: 4,
                method: BaggingMethod::Adwin,
                aggregation: EnsembleAggregation::Median,
                seed: 9,
                ..Default::default()
            },
            ew_reg,
        )
        .unwrap();

        for i in 0..80 {
            let x = [(i as f64 * 0.17).sin(), (i as f64 * 0.31).cos()];
            let dc = 1.0 + (i % 3) as f64;
            let yc = if x[0] > 0.0 { 1.0 } else { 0.0 };
            let pc = bag_clf.predict(&x, dc);
            let sc = bag_clf.step(&x, &[Some(yc)], dc, 1.0);
            for (p, q) in pc.pred.iter().zip(&sc.pred) {
                assert_eq!(p.to_bits(), q.to_bits(), "ewclass row {i}");
            }

            let yr = [
                Some(2.0 * x[0] - x[1]),
                if i % 5 == 0 { None } else { Some(x[0] + x[1]) },
            ];
            let pr = bag_reg.predict(&x, dc);
            let sr = bag_reg.step(&x, &yr, dc, 1.0);
            for (p, q) in pr.pred.iter().zip(&sr.pred) {
                assert_eq!(p.to_bits(), q.to_bits(), "ewridge row {i}");
            }
        }
        assert!(bag_clf.sound());
        assert!(bag_reg.sound());

        let ht_reg = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
            n_features: 2,
            n_targets: 1,
            grace_period: 20.0,
            leaf_prediction: crate::RegLeafPrediction::Mean,
            ..Default::default()
        })
        .unwrap();
        let mut bag_ht =
            OnlineBaggingRegressor::new(OnlineBaggingRegressorCfg::adwin(1), ht_reg).unwrap();
        for i in 0..100 {
            let x = [(i as f64 * 0.13).sin(), (i as f64 * 0.29).cos()];
            let y = 3.0 * x[0] - x[1];
            let p = bag_ht.predict(&x, 1.0);
            let s = bag_ht.step(&x, &[Some(y)], 1.0, 1.0);
            assert_eq!(p.pred[0].to_bits(), s.pred[0].to_bits());
        }
        assert!(bag_ht.state_bytes() <= bag_ht.reserved_bytes());
        assert!(bag_ht.reserved_bytes() <= bag_ht.cfg().cap());
    }

    /// The wrapper reads a member's `pred[t]` as target `t`'s, so a base
    /// that emits more than one output a target -- an `ewridge` over a
    /// ridge grid lays its slots out as `target * n_ridges + ridge` -- would
    /// have its target 1 read off target 0's second ridge and scored
    /// against `y[1]`. Such a base is refused, from either side of one
    /// output a target: one ridge is taken, two are not, for one target as
    /// for two, and a state holding one is unsound.
    #[test]
    fn a_base_of_more_than_one_output_a_target_is_refused() {
        let ew = |n_targets: usize, ridge: Vec<f64>| {
            EwRidge::new(EwRidgeCfg {
                n_features: 2,
                n_targets,
                fit_intercept: true,
                decay: Decay::Halflife(20.0),
                ridge,
                feature_sets: vec![],
                standardize: false,
                ridge_scale: false,
                coef_prior: None,
                session_shrink: None,
                long_half_life: None,
                min_weight: 0.0,
                solve_every: 0.0,
                solve_share: None,
                max_rows_between_solves: 1,
                gram_block_rows: 0,
                target_gaps: TargetGaps::OwnRows,
                window: None,
                window_every: None,
                max_rows_between_snapshots: None,
                constraints: None,
                evidence: None,
                constraint: None,
                prior_weight: None,
                prior_include_intercept: true,
            })
            .unwrap()
        };
        let cfg = |n_targets: usize| OnlineBaggingRegressorCfg {
            n_targets,
            n_models: 3,
            seed: 9,
            ..Default::default()
        };
        for nt in [1, 2] {
            let one = OnlineBaggingRegressor::new(cfg(nt), ew(nt, vec![0.1]));
            assert!(one.is_ok(), "{nt} target(s), one ridge: {:?}", one.err());
            let grid = OnlineBaggingRegressor::new(cfg(nt), ew(nt, vec![0.1, 1.0]));
            let e = grid.expect_err("a ridge grid is refused");
            assert!(
                e.contains("one output a target") && e.contains(&format!("emits {}", 2 * nt)),
                "{e}"
            );
        }
        let mut held = OnlineBaggingRegressor::new(cfg(2), ew(2, vec![0.1])).unwrap();
        assert!(held.sound());
        held.template = ew(2, vec![0.1, 1.0]);
        assert!(!held.sound());
    }

    #[test]
    fn tight_memory_cap_holds_for_bagging_trees_and_generic_member() {
        // Generic `OnlineModelMember` reports nonzero fixed state bytes (not 0).
        let ew = EwRidge::new(EwRidgeCfg {
            n_features: 4,
            n_targets: 1,
            fit_intercept: true,
            decay: Decay::Halflife(20.0),
            ridge: vec![1e-2],
            feature_sets: vec![],
            standardize: false,
            ridge_scale: false,
            coef_prior: None,
            session_shrink: None,
            long_half_life: None,
            min_weight: 0.0,
            solve_every: 0.0,
            solve_share: None,
            max_rows_between_solves: 1,
            gram_block_rows: 0,
            target_gaps: TargetGaps::OwnRows,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            constraints: None,
            evidence: None,
            constraint: None,
            prior_weight: None,
            prior_include_intercept: true,
        })
        .unwrap();
        let wrapped = crate::OnlineModelMember(ew.clone());
        assert_eq!(wrapped.member_state_bytes(), ew.member_state_bytes());
        assert!(wrapped.member_state_bytes() >= 64 + 5 * 8);

        // Tight-cap classifier bagging over Hoeffding trees under ADWIN drift.
        let ht_clf = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            n_features: 3,
            n_classes: 2,
            grace_period: 15.0,
            delta: 0.05,
            ..Default::default()
        })
        .unwrap();
        let too_small_clf = OnlineBaggingClassifier::new(
            OnlineBaggingClassifierCfg {
                n_classes: 2,
                n_models: 4,
                method: BaggingMethod::Adwin,
                max_state_bytes: Some(512),
                ..Default::default()
            },
            ht_clf.clone(),
        );
        assert!(too_small_clf.is_err());

        let clf_cap = 32_768;
        let mut bag_clf = OnlineBaggingClassifier::new(
            OnlineBaggingClassifierCfg {
                n_classes: 2,
                n_models: 4,
                method: BaggingMethod::Adwin,
                adwin_delta: 0.02,
                max_state_bytes: Some(clf_cap),
                seed: 537,
                ..Default::default()
            },
            ht_clf,
        )
        .unwrap();

        // Tight-cap regressor bagging over Hoeffding trees under ADWIN drift.
        let ht_reg = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
            n_features: 3,
            n_targets: 1,
            grace_period: 15.0,
            delta: 0.05,
            leaf_prediction: crate::RegLeafPrediction::Mean,
            ..Default::default()
        })
        .unwrap();
        let too_small_reg = OnlineBaggingRegressor::new(
            OnlineBaggingRegressorCfg {
                n_targets: 1,
                n_models: 4,
                method: BaggingMethod::Adwin,
                max_state_bytes: Some(512),
                ..Default::default()
            },
            ht_reg.clone(),
        );
        assert!(too_small_reg.is_err());

        let reg_cap = 40_960;
        let mut bag_reg = OnlineBaggingRegressor::new(
            OnlineBaggingRegressorCfg {
                n_targets: 1,
                n_models: 4,
                method: BaggingMethod::Adwin,
                adwin_delta: 0.02,
                max_state_bytes: Some(reg_cap),
                seed: 537,
                ..Default::default()
            },
            ht_reg,
        )
        .unwrap();

        let mut s = 0x5370_BA66_u64;
        let mut next_u = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for i in 0..600 {
            let x = [
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
            ];
            let flip = if i < 300 { 1.0 } else { -1.0 };
            let yc = if flip * (x[0] + 0.5 * x[1]) > 0.0 {
                1.0
            } else {
                0.0
            };
            let yr = flip * (3.0 * x[0] - 2.0 * x[1] + x[2]);
            bag_clf.step(&x, &[Some(yc)], 1.0, 1.0);
            assert!(bag_clf.state_bytes() <= bag_clf.reserved_bytes());
            assert!(bag_clf.reserved_bytes() <= clf_cap);

            bag_reg.step(&x, &[Some(yr)], 1.0, 1.0);
            assert!(bag_reg.state_bytes() <= bag_reg.reserved_bytes());
            assert!(bag_reg.reserved_bytes() <= reg_cap);
        }
        assert!(bag_clf.sound());
        assert!(bag_reg.sound());

        bag_clf.set_state_cap(Some(24_576)).unwrap();
        assert!(bag_clf.state_bytes() <= bag_clf.reserved_bytes());
        assert!(bag_clf.reserved_bytes() <= 24_576);
        assert!(bag_clf.sound());

        bag_reg.set_state_cap(Some(28_672)).unwrap();
        assert!(bag_reg.state_bytes() <= bag_reg.reserved_bytes());
        assert!(bag_reg.reserved_bytes() <= 28_672);
        assert!(bag_reg.sound());
    }
    /// The four fixed-state members at k = 100, each trained on 300 rows of
    /// a realistic linear stream so its matrices are filled: an EW ridge
    /// (plain, and with evidence, whose first solve adds a k² posterior), an
    /// RLS, a lasso path and a QDA classifier, whose states each hold a k²
    /// Gram, factor or covariance per target or class.
    #[allow(clippy::type_complexity)]
    fn wide_fixed_members(k: usize) -> Vec<(&'static str, Box<dyn Fn() -> (u64, u64, u64)>)> {
        use crate::{Lasso, LassoCfg, Rls, RlsCfg};
        let rows = move |seed: u64, n: usize| {
            let mut s = seed;
            let mut u = move || {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
            };
            (0..n)
                .map(|_| {
                    let x: Vec<f64> = (0..k).map(|_| u()).collect();
                    let y = x
                        .iter()
                        .enumerate()
                        .map(|(j, v)| v / (1.0 + j as f64))
                        .sum::<f64>()
                        + 0.1 * u();
                    (x, y)
                })
                .collect::<Vec<_>>()
        };
        fn bytes<M: EnsembleMember + serde::Serialize>(fresh: u64, m: &M) -> (u64, u64, u64) {
            let file = rmp_serde::to_vec(m).unwrap().len() as u64;
            (fresh, m.member_state_bytes(), file)
        }
        let ewridge = move |evidence: bool| {
            let mut m = EwRidge::new(EwRidgeCfg {
                n_features: k,
                n_targets: 1,
                fit_intercept: true,
                decay: Decay::Halflife(200.0),
                ridge: vec![if evidence { 0.0 } else { 1e-2 }],
                feature_sets: vec![],
                standardize: false,
                ridge_scale: false,
                coef_prior: None,
                session_shrink: None,
                long_half_life: None,
                min_weight: 0.0,
                solve_every: 0.0,
                solve_share: None,
                max_rows_between_solves: 1,
                gram_block_rows: 0,
                target_gaps: TargetGaps::OwnRows,
                window: None,
                window_every: None,
                max_rows_between_snapshots: None,
                constraints: None,
                evidence: evidence.then(crate::EvidenceCfg::default),
                constraint: None,
                prior_weight: None,
                prior_include_intercept: true,
            })
            .unwrap();
            let fresh = m.member_state_bytes();
            let mut out = Step::default();
            // One solve fills an evidence fit; its k² posterior solves are slow
            // in a debug build.
            for (x, y) in rows(1, if evidence { 20 } else { 300 }) {
                m.member_step_into(&x, &[Some(y)], 1.0, 1.0, &mut out);
            }
            bytes(fresh, &m)
        };
        let rls = move || {
            let mut m = Rls::new(RlsCfg {
                n_features: k,
                n_targets: 1,
                fit_intercept: true,
                decay: Decay::Halflife(200.0),
                delta: 0.5,
                coef_prior: None,
                min_weight: 0.0,
                constraints: None,
            })
            .unwrap();
            let fresh = m.member_state_bytes();
            let mut out = Step::default();
            for (x, y) in rows(2, 300) {
                m.member_step_into(&x, &[Some(y)], 1.0, 1.0, &mut out);
            }
            bytes(fresh, &m)
        };
        let lasso = move || {
            let mut m = Lasso::new(LassoCfg {
                min_weight_holds_learning: false,
                n_features: k,
                n_targets: 1,
                fit_intercept: true,
                decay: Decay::Halflife(200.0),
                lasso_path: vec![0.2, 0.02, 0.0],
                l1_ratio: 1.0,
                select_half_life: None,
                min_weight: 0.0,
                target_min_weight: Vec::new(),
                solve_every: 0.0,
                max_rows_between_solves: 1,
                solve_share: None,
                window: None,
                window_every: None,
                max_rows_between_snapshots: None,
                max_iter: 200,
                tol: 1e-12,
                target_gaps: TargetGaps::OwnRows,
                positive: false,
            })
            .unwrap();
            let fresh = m.member_state_bytes();
            let mut out = Step::default();
            for (x, y) in rows(3, 300) {
                m.member_step_into(&x, &[Some(y)], 1.0, 1.0, &mut out);
            }
            bytes(fresh, &m)
        };
        let ewclass = move || {
            let mut m = EwClass::new(EwClassCfg {
                n_features: k,
                n_classes: 2,
                decay: Decay::Halflife(200.0),
                min_weight: 0.0,
                covariance: Covariance::Full,
                precision_prior: 1e-2,
                window: None,
                window_every: None,
                max_rows_between_snapshots: None,
                shrinkage: None,
            })
            .unwrap();
            let fresh = m.member_state_bytes();
            let mut out = Step::default();
            for (x, y) in rows(4, 300) {
                let c = f64::from(u8::from(y > 0.0));
                m.member_step_into(&x, &[Some(c)], 1.0, 1.0, &mut out);
            }
            bytes(fresh, &m)
        };
        vec![
            ("ewridge", Box::new(move || ewridge(false))),
            ("ewridge evidence", Box::new(move || ewridge(true))),
            ("rls", Box::new(rls)),
            ("lasso", Box::new(lasso)),
            ("ewclass", Box::new(ewclass)),
        ]
    }

    /// A fixed-state member is counted at its state's bytes as the compact
    /// encoding writes them (what a bank counts a group at), its k² parts
    /// included, so `max_state_bytes` bounds an ensemble of them. Counting
    /// `k + 1` numbers a target gave 872 bytes for a ridge whose file holds
    /// 100 KB at k = 100.
    #[test]
    fn fixed_state_members_count_their_k_squared_parts_at_k_100() {
        let k = 100usize;
        for (name, run) in wide_fixed_members(k) {
            let (fresh, counted, file) = run();
            assert!(
                counted >= file,
                "{name}: counted {counted} bytes, its state's file holds {file}"
            );
            // What an ensemble's cap is checked against when it is built.
            assert!(
                fresh >= file,
                "{name}: counted {fresh} bytes fresh, its state's file holds {file} after 300 rows"
            );
            assert!(
                file >= 8 * (k * k) as u64,
                "{name}: the state holds {file} bytes, below one k x k matrix"
            );
        }
        // Ten such ridges hold about a megabyte: the default cap of 256 KiB
        // refuses the ensemble rather than holding it past its cap.
        let ridge = EwRidge::new(EwRidgeCfg {
            n_features: k,
            n_targets: 1,
            fit_intercept: true,
            decay: Decay::Halflife(200.0),
            ridge: vec![1e-2],
            feature_sets: vec![],
            standardize: false,
            ridge_scale: false,
            coef_prior: None,
            session_shrink: None,
            long_half_life: None,
            min_weight: 0.0,
            solve_every: 0.0,
            solve_share: None,
            max_rows_between_solves: 1,
            gram_block_rows: 0,
            target_gaps: TargetGaps::OwnRows,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            constraints: None,
            evidence: None,
            constraint: None,
            prior_weight: None,
            prior_include_intercept: true,
        })
        .unwrap();
        let refused =
            OnlineBaggingRegressor::new(OnlineBaggingRegressorCfg::default(), ridge.clone())
                .expect_err("ten k = 100 ridges were held under 256 KiB");
        assert!(refused.contains("max_state_bytes"), "{refused}");
        let bag = OnlineBaggingRegressor::new(
            OnlineBaggingRegressorCfg {
                max_state_bytes: Some(4 << 20),
                ..Default::default()
            },
            ridge,
        )
        .unwrap();
        assert!(bag.state_bytes() >= 10 * 8 * (k * k) as u64);
        assert!(bag.reserved_bytes() <= 4 << 20);
    }
}
