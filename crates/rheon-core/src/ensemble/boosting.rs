//! Online boosting wrappers for classification: Oza–Russell online AdaBoost
//! (Oza and Russell 2001; Oza 2005), ADWIN Boosting (Bifet et al. 2009), and
//! BOLE error-ordered boosting (Barros et al. 2016).
//!
//! Calls `libm::log` for cross-platform bit-identical vote weights on discrete
//! class outcomes (`ln((1 - eps) / eps) + ln(C - 1)`), giving identical discrete
//! argmax predictions and probability weights across platforms.

use serde::{Deserialize, Serialize};

use crate::clock::Decay;
use crate::clock_span::DEFAULT_STATE_BYTES;
use crate::drift::Adwin;
use crate::ensemble::{
    BoostingMethod, DEFAULT_ENSEMBLE_ADWIN_MAX_BUCKETS, DEFAULT_ENSEMBLE_ADWIN_MAX_WIDTH,
    DEFAULT_ENSEMBLE_N_MODELS, ENSEMBLE_BOOST_MEMBER_META_BYTES, ENSEMBLE_HEADER_BYTES,
    ENSEMBLE_POOL_CALIBRATOR_BYTES, ENSEMBLE_POOL_LEAN_BYTES, EnsembleMember, MAX_POISSON_LAMBDA,
    MIN_BOOST_LAMBDA, MemberRow, PoolCalibrator, PoolLean, Pooled, carry_d_clock,
    ensemble_adwin_bytes, extract_clf_probs, finish_pool, members_of, members_refusal,
    new_clf_adwin, parse_class_label, read_member, replacement_of, reserved_by, step_member_k,
    streams_sound, validate_clf_template, validate_ensemble_decay, validate_shared_ensemble_cfg,
    worst_adwin_idx,
};
use crate::model::{Reason, Step, all_usable, usable};
use crate::philox::{DrawStream, LANE_ENSEMBLE_DRAW};

/// Clamp floor for empirical error `eps` in `ln((1 - eps) / eps)` so a member
/// with zero observed errors receives a finite high vote weight rather than
/// infinity.
const MIN_VOTE_EPS: f64 = 1e-12;

/// Configuration for [`OnlineBoostingClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnlineBoostingClassifierCfg {
    /// Number of discrete classes (`>= 2`; default `2`).
    pub n_classes: usize,
    /// Number of boosted base learners (`1..=256`; default `10`).
    pub n_models: usize,
    /// Online boosting variant (default `BoostingMethod::Oza`).
    pub method: BoostingMethod,
    /// Maximum weighted error rate permitted for a member to vote
    /// (`0 < error_bound <= 1 - 1 / n_classes`; default `0.5`). Members with
    /// weighted error at or above `error_bound` receive vote weight `0.0`.
    pub error_bound: f64,
    /// Optional ADWIN confidence `delta` in `(0, 1)` (default `Some(0.002)`;
    /// required for `BoostingMethod::Adwin`, optional for `BoostingMethod::Bole`,
    /// unused for `BoostingMethod::Oza`).
    pub adwin_delta: Option<f64>,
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

impl Default for OnlineBoostingClassifierCfg {
    fn default() -> Self {
        Self {
            n_classes: 2,
            n_models: DEFAULT_ENSEMBLE_N_MODELS,
            method: BoostingMethod::Oza,
            error_bound: 0.5,
            adwin_delta: Some(0.002),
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

impl OnlineBoostingClassifierCfg {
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
                n_m.saturating_mul(ENSEMBLE_BOOST_MEMBER_META_BYTES.saturating_add(adwin_b)),
            );
        cap.saturating_sub(overhead) / n_m
    }

    /// Convenience preset for ADWIN Boosting (Bifet et al. 2009).
    pub fn adwin(n_classes: usize) -> Self {
        Self {
            n_classes,
            method: BoostingMethod::Adwin,
            adwin_delta: Some(0.002),
            ..Default::default()
        }
    }

    /// Convenience preset for BOLE (Barros et al. 2016).
    pub fn bole(n_classes: usize) -> Self {
        Self {
            n_classes,
            method: BoostingMethod::Bole,
            adwin_delta: None,
            ..Default::default()
        }
    }

    /// Whether this configuration allocates per-member ADWIN drift detectors.
    #[inline]
    pub fn uses_adwin(&self) -> bool {
        match self.method {
            BoostingMethod::Oza => false,
            BoostingMethod::Adwin => true,
            BoostingMethod::Bole => self.adwin_delta.is_some(),
        }
    }

    /// Effective packed state cap in bytes.
    #[inline]
    pub fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(DEFAULT_STATE_BYTES)
    }

    /// Per-member ADWIN byte footprint (`0` when drift detection is disabled).
    #[inline]
    pub fn member_adwin_bytes(&self) -> u64 {
        if self.uses_adwin() {
            ensemble_adwin_bytes(self.adwin_max_width, self.adwin_max_buckets, false)
        } else {
            0
        }
    }

    /// Validate all configuration parameters.
    pub fn validate(&self) -> Result<(), String> {
        const OWNER: &str = "online_boosting_classifier";
        let mut no = crate::Refusals::new();
        if self.n_classes < 2 {
            no.refuse(format!(
                "{OWNER}: n_classes must be at least 2, but it is {}. Set n_classes to 2 or more.",
                self.n_classes
            ));
        }
        let max_eb = if self.n_classes >= 2 {
            1.0 - 1.0 / (self.n_classes as f64)
        } else {
            0.5
        };
        if !(self.error_bound.is_finite()
            && self.error_bound > 0.0
            && self.error_bound <= max_eb + 1e-12)
        {
            no.refuse(format!(
                "{OWNER}: error_bound must be finite, above 0 and at most {max_eb:.2}, but it is \
                 {}. Set error_bound to 0.5 or lower.",
                self.error_bound
            ));
        }
        match self.adwin_delta {
            Some(d) if !(d.is_finite() && d > 0.0 && d < 1.0) => {
                no.refuse(format!(
                    "{OWNER}: adwin_delta must be finite, above 0 and below 1, but it is {d}. Set \
                     adwin_delta to a confidence level such as 0.002."
                ));
            }
            None if matches!(self.method, BoostingMethod::Adwin) => {
                no.refuse(format!(
                    "{OWNER}: adwin_delta must be set when method is adwin. Set adwin_delta to a \
                     confidence level such as 0.002."
                ));
            }
            _ => {}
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

/// Online boosting classifier over any [`EnsembleMember`] base learner.
///
/// Emits the members' probabilities pooled (weighted by their votes); where the
/// members are adaptive Hoeffding trees under `merit_preprune`, it pools
/// their class shares and their naive Bayes apart and emits one lean
/// between the two pools, fitted on the stream's rows ([`PoolLean`]).
///
/// The pool is a vote share, not a calibrated forecast, so it is
/// calibrated before it is emitted ([`PoolCalibrator`]; the
/// [module docs](crate::ensemble) say why), unless `cfg.calibration` is off.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnlineBoostingClassifier<M> {
    cfg: OnlineBoostingClassifierCfg,
    template: M,
    members: Vec<M>,
    pending_d_clock: Vec<f64>,
    correct_weight: Vec<f64>,
    wrong_weight: Vec<f64>,
    order_position: Vec<usize>,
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

impl<M: EnsembleMember> OnlineBoostingClassifier<M> {
    /// Build a new online boosting classifier by cloning `template` `n_models`
    /// times and partitioning `max_state_bytes` across all members.
    pub fn new(cfg: OnlineBoostingClassifierCfg, mut template: M) -> Result<Self, String> {
        const OWNER: &str = "online_boosting_classifier";
        cfg.validate()?;
        validate_clf_template(OWNER, &template, cfg.n_classes)?;

        let n_m = cfg.n_models as u64;
        let adwin_b = cfg.member_adwin_bytes();
        let meta_per_member = ENSEMBLE_BOOST_MEMBER_META_BYTES.saturating_add(adwin_b);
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
        let detectors = if cfg.uses_adwin() {
            let delta = cfg.adwin_delta.unwrap_or(0.002);
            (0..cfg.n_models)
                .map(|_| new_clf_adwin(delta, cfg.adwin_max_width, cfg.adwin_max_buckets))
                .collect()
        } else {
            Vec::new()
        };

        Ok(Self {
            pending_d_clock: vec![0.0; cfg.n_models],
            row_age: Default::default(),
            correct_weight: vec![0.0; cfg.n_models],
            wrong_weight: vec![0.0; cfg.n_models],
            order_position: (0..cfg.n_models).collect(),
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
    /// their reads (by vote weight, or uniformly where no member has a
    /// vote): `shares` the pooled class shares, `nb` the pooled naive
    /// Bayes, as read before the row; `false` (both left empty) where the
    /// members do not read two forecasts or no member reads.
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
    pub fn cfg(&self) -> &OnlineBoostingClassifierCfg {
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

    /// Per-member accumulated correct weights (`lambda_sc`).
    #[inline]
    pub fn correct_weights(&self) -> &[f64] {
        &self.correct_weight
    }

    /// Per-member accumulated wrong weights (`lambda_sw`).
    #[inline]
    pub fn wrong_weights(&self) -> &[f64] {
        &self.wrong_weight
    }

    /// Current vote weight of member `idx` (`0.0` when untrained or when
    /// empirical weighted error `eps >= error_bound`).
    pub fn member_vote_weight(&self, idx: usize) -> f64 {
        let Some(&cw) = self.correct_weight.get(idx) else {
            return 0.0;
        };
        let ww = self.wrong_weight[idx];
        let tot = cw + ww;
        if !(tot > 0.0 && tot.is_finite()) {
            return 0.0;
        }
        let eps = ww / tot;
        if !eps.is_finite() || eps >= self.cfg.error_bound {
            return 0.0;
        }
        let eps_c = eps.max(MIN_VOTE_EPS);
        let mut w = libm::log((1.0 - eps_c) / eps_c);
        if self.cfg.n_classes > 2 {
            w += libm::log((self.cfg.n_classes - 1) as f64);
        }
        if w.is_finite() && w > 0.0 { w } else { 0.0 }
    }

    /// Current packed state bytes across header, template, metadata, ADWINs,
    /// and all ensemble members.
    pub fn state_bytes(&self) -> u64 {
        let adwin_b = self.cfg.member_adwin_bytes();
        let meta = (self.members.len() as u64)
            .saturating_mul(ENSEMBLE_BOOST_MEMBER_META_BYTES.saturating_add(adwin_b));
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
            .saturating_mul(ENSEMBLE_BOOST_MEMBER_META_BYTES.saturating_add(adwin_b));
        let members_b = reserved_by(&self.template, &self.members, self.cfg.uses_adwin());
        ENSEMBLE_HEADER_BYTES
            .saturating_add(ENSEMBLE_POOL_LEAN_BYTES)
            .saturating_add(ENSEMBLE_POOL_CALIBRATOR_BYTES)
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
                "online_boosting_classifier",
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
            "online_boosting_classifier",
            &self.template,
            self.cfg.n_classes,
        )
        .is_err()
        {
            return false;
        }
        let nm = self.cfg.n_models;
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
        if self.members.len() != nm
            || self.pending_d_clock.len() != nm
            || self.correct_weight.len() != nm
            || self.wrong_weight.len() != nm
            || self.order_position.len() != nm
        {
            return false;
        }
        if !self
            .pending_d_clock
            .iter()
            .all(|d| d.is_finite() && *d >= 0.0)
            || !self
                .correct_weight
                .iter()
                .all(|w| w.is_finite() && *w >= 0.0)
            || !self.wrong_weight.iter().all(|w| w.is_finite() && *w >= 0.0)
        {
            return false;
        }
        let mut seen = vec![false; nm];
        for &pos in &self.order_position {
            if pos >= nm || seen[pos] {
                return false;
            }
            seen[pos] = true;
        }
        let expected_det = if self.cfg.uses_adwin() { nm } else { 0 };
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
                "online_boosting_classifier: it is damaged, since its saved ensemble state has \
                 invalid structure or exceeds its memory cap. Load an undamaged copy of the state \
                 file, or rebuild it from its input."
                    .into(),
            )
        }
    }

    /// The pooled read of `x` into `out`. Where every member that reads
    /// also reads two forecasts, `pools` holds their pools (the class
    /// shares then naive Bayes, `2 C` numbers, weighted as the reads are),
    /// and the pool is the lean between them ([`PoolLean`]). `out` holds
    /// the pool's class and its calibrated forecast ([`PoolCalibrator`]),
    /// or the pool itself where `cfg.calibration` is off, and `tempered`
    /// the calibration's tempered pools. What it returns says which of the
    /// two the row's learning has, whatever `min_weight` withholds, so the
    /// lean and the calibration learn from every labelled row.
    ///
    /// The calibration is of a single source, the emitted pool. The
    /// wrapper forms another at no cost, the vote-weighted pool of the
    /// members' own reads (`weighted_sum / total_w`), which a mixture over
    /// two sources could weigh against it.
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

        let mut weighted_sum = vec![0.0; nc];
        let mut uniform_sum = vec![0.0; nc];
        let mut member_probs = vec![0.0; nc];
        let mut pair = vec![0.0; 2 * nc];
        let mut weighted_pools = vec![0.0; 2 * nc];
        pools.resize(2 * nc, 0.0);
        let mut all_pairs = true;
        let mut member_step = Step::default();
        let mut total_w = 0.0;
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
                let mw = self.member_vote_weight(i);
                if mw > 0.0 {
                    for c in 0..nc {
                        weighted_sum[c] += mw * member_probs[c];
                    }
                    for (p, q) in weighted_pools.iter_mut().zip(&pair) {
                        *p += mw * q;
                    }
                    total_w += mw;
                }
                for c in 0..nc {
                    uniform_sum[c] += member_probs[c];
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

        let weighted = total_w > 0.0 && total_w.is_finite();
        let (src, denom) = if weighted {
            (&weighted_sum, total_w)
        } else {
            (&uniform_sum, valid_members as f64)
        };
        if all_pairs {
            if weighted {
                pools.copy_from_slice(&weighted_pools);
            }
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
            out.pred.extend(src.iter().map(|v| v / denom));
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

    /// Sort `order_position` descending by `correct_weight / (correct_weight + wrong_weight)`
    /// (Barros et al. 2016, stable insertion sort preserving prior relative order on ties).
    fn sort_bole_order(&mut self) {
        let nm = self.order_position.len();
        let mut rates = vec![0.0; nm];
        for (i, &pos) in self.order_position.iter().enumerate() {
            let tot = self.correct_weight[pos] + self.wrong_weight[pos];
            rates[i] = if tot > 0.0 && tot.is_finite() {
                self.correct_weight[pos] / tot
            } else {
                0.0
            };
        }
        for i in 1..nm {
            let key_pos = self.order_position[i];
            let key_rate = rates[i];
            let mut j = i;
            while j > 0 && rates[j - 1] < key_rate {
                self.order_position[j] = self.order_position[j - 1];
                rates[j] = rates[j - 1];
                j -= 1;
            }
            self.order_position[j] = key_pos;
            rates[j] = key_rate;
        }
    }

    /// Prequential step: writes exact out-of-sample prediction into `out`,
    /// updates optional per-member ADWIN detectors on out-of-sample 0/1 error,
    /// performs sequential `Poisson(lambda)` boosting updates, and replaces the
    /// highest-error member (resetting its boosting weights) on error-increase
    /// drift.
    pub fn step_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        let late = self.row_age.take_both();
        let need_oos = self.cfg.uses_adwin();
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
        // A row no member learns from -- a weight of 0, or a value refused --
        // ages the members by its clock step all the same, at their next
        // update, and touches no counter.
        // The wrapper's own sums age on the stream's clock on every row, as
        // its base's do, a row of weight 0 and a row with no label included:
        // `W <- f W + w`, the base's own recursion to the bit; and each
        // member's correct and wrong weights by the same factor before the
        // row adds to them, so a member's error rate is read on the horizon
        // its fit is.
        let f = self.cfg.decay.factor(d_clock);
        self.labeled_weight *= f;
        if self.kish.is_on() {
            self.kish.decay(0, f);
        }
        self.pool_lean.age(f);
        self.pool_calibrator.age(f);
        if f != 1.0 {
            for v in self
                .correct_weight
                .iter_mut()
                .chain(self.wrong_weight.iter_mut())
            {
                *v *= f;
            }
        }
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

        // Feed out-of-sample 0/1 error into ADWIN before updating members.
        let mut change_detected = false;
        if need_oos {
            for (i, &oos) in oos_preds.iter().enumerate() {
                if let Some(pred_c) = oos {
                    let err = if pred_c == c { 0.0 } else { 1.0 };
                    let prev_est = self.detectors[i].estimation();
                    if self.detectors[i].update(err) && self.detectors[i].estimation() > prev_est {
                        change_detected = true;
                    }
                }
            }
        }

        let is_bole = matches!(self.cfg.method, BoostingMethod::Bole);
        if is_bole {
            self.sort_bole_order();
        }

        let stream = DrawStream::new(self.cfg.seed, self.cfg.group_id, self.cfg.slot_id);
        let mut reader = stream.reader(LANE_ENSEMBLE_DRAW, self.draw_row, 0);
        self.draw_row = self.draw_row.wrapping_add(1);

        let nm = self.members.len();
        let nc = self.cfg.n_classes;
        let mut lambda = 1.0_f64;
        let mut bole_correct = false;
        let mut bole_max_idx = 0usize;
        let mut bole_min_idx = nm.saturating_sub(1);
        let mut scratch = Step::default();
        let mut member_probs = vec![0.0; nc];
        let y_one = [Some(c as f64)];

        for step_idx in 0..nm {
            let pos = if is_bole {
                if bole_correct {
                    let p = self.order_position[bole_max_idx];
                    bole_max_idx += 1;
                    p
                } else {
                    let p = self.order_position[bole_min_idx];
                    bole_min_idx = bole_min_idx.saturating_sub(1);
                    p
                }
            } else {
                step_idx
            };

            let k =
                reader.next_poisson(lambda.clamp(MIN_BOOST_LAMBDA, MAX_POISSON_LAMBDA)) as usize;
            step_member_k(
                &mut self.members[pos],
                &mut self.pending_d_clock[pos],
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

            self.members[pos].member_predict_into(x, self.pending_d_clock[pos], &mut scratch);
            let pred_after = extract_clf_probs(&scratch, nc, &mut member_probs);
            let correct = pred_after == Some(c);

            let inc = lambda * weight;
            if correct {
                let ncw = self.correct_weight[pos] + inc;
                if ncw.is_finite() {
                    self.correct_weight[pos] = ncw;
                }
                let tot = self.correct_weight[pos] + self.wrong_weight[pos];
                if self.correct_weight[pos] > 0.0 && tot.is_finite() {
                    lambda *= tot / (2.0 * self.correct_weight[pos]);
                }
            } else {
                let nww = self.wrong_weight[pos] + inc;
                if nww.is_finite() {
                    self.wrong_weight[pos] = nww;
                }
                let tot = self.correct_weight[pos] + self.wrong_weight[pos];
                if self.wrong_weight[pos] > 0.0 && tot.is_finite() {
                    lambda *= tot / (2.0 * self.wrong_weight[pos]);
                }
            }
            lambda = if lambda.is_finite() {
                lambda.clamp(MIN_BOOST_LAMBDA, MAX_POISSON_LAMBDA)
            } else {
                MAX_POISSON_LAMBDA
            };
            bole_correct = correct;
        }

        if change_detected {
            let worst = worst_adwin_idx(&self.detectors);
            self.members[worst] = replacement_of(&self.template, self.members.len(), self.n_drifts);
            self.detectors[worst].reset();
            self.correct_weight[worst] = 0.0;
            self.wrong_weight[worst] = 0.0;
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

#[cfg(test)]
mod mutant_q_tests;
#[cfg(test)]
mod survivor_tests;
#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::INPUT_BOUND;
    use crate::{
        Covariance, Decay, EwClass, EwClassCfg, Ftrl, FtrlCfg, FtrlLoss, HoeffdingTreeClassifier,
        HoeffdingTreeClassifierCfg,
    };

    #[test]
    fn boosting_predict_matches_step_zero_weight_and_roundtrip() {
        let base = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            n_features: 3,
            n_classes: 2,
            grace_period: 25.0,
            delta: 0.01,
            ..Default::default()
        })
        .unwrap();
        let cfg = OnlineBoostingClassifierCfg {
            n_classes: 2,
            n_models: 5,
            method: BoostingMethod::Adwin,
            seed: 99,
            ..Default::default()
        };
        let mut a = OnlineBoostingClassifier::new(cfg.clone(), base.clone()).unwrap();
        let mut b = OnlineBoostingClassifier::new(cfg, base).unwrap();

        let mut s = 0x618_B005_u64;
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
            let y = if i % 9 == 0 {
                None
            } else {
                Some(if x[0] * x[1] > 0.0 { 1.0 } else { 0.0 })
            };
            let pa = a.predict(&x, 1.0);
            let sa = a.step(&x, &[y], 1.0, 1.0);
            assert_eq!(pa.n_eff.to_bits(), sa.n_eff.to_bits());
            for (p, q) in pa.pred.iter().zip(&sa.pred) {
                assert_eq!(p.to_bits(), q.to_bits(), "row {i}: predict != step");
            }
            if i % 4 == 0 {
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
            rmp_serde::from_slice::<OnlineBoostingClassifier<HoeffdingTreeClassifier>>(&bytes)
                .unwrap()
                .validate_restored()
                .unwrap();
        assert_eq!(a, restored);
        assert_eq!(
            a.step(&[0.5, 0.5, 0.0], &[Some(1.0)], 1.0, 1.0),
            restored.step(&[0.5, 0.5, 0.0], &[Some(1.0)], 1.0, 1.0)
        );

        let before = restored.clone();
        let bad = restored.step(&[f64::NAN, 0.0, 0.0], &[Some(1.0)], 0.0, 1.0);
        assert!(bad.pred.iter().all(|v| v.is_nan()));
        let huge = restored.step(&[INPUT_BOUND * 2.0, 0.0, 0.0], &[Some(1.0)], 0.0, 1.0);
        assert!(huge.pred.iter().all(|v| v.is_nan()));
        assert_eq!(restored, before);
    }

    #[test]
    fn vote_weight_zeroes_worse_than_random_and_wraps_binary_ftrl_and_ewclass() {
        let ew = EwClass::new(EwClassCfg {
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
        let mut m = OnlineBoostingClassifier::new(
            OnlineBoostingClassifierCfg {
                n_classes: 2,
                n_models: 3,
                method: BoostingMethod::Oza,
                ..Default::default()
            },
            ew,
        )
        .unwrap();
        // Member 0: eps = 0.25 -> ln(3)
        m.correct_weight[0] = 3.0;
        m.wrong_weight[0] = 1.0;
        assert!((m.member_vote_weight(0) - 3.0_f64.ln()).abs() < 1e-13);
        // Member 1: eps = 0.5 -> 0.0 (fixes river bug #4!)
        m.correct_weight[1] = 2.0;
        m.wrong_weight[1] = 2.0;
        assert_eq!(m.member_vote_weight(1), 0.0);
        // Member 2: eps = 0.75 (worse than random) -> 0.0 (NOT 1.0!)
        m.correct_weight[2] = 1.0;
        m.wrong_weight[2] = 3.0;
        assert_eq!(m.member_vote_weight(2), 0.0);

        // Also wrap 1-output binary logistic Ftrl directly.
        let ftrl = Ftrl::new(FtrlCfg {
            n_features: 2,
            n_targets: 1,
            fit_intercept: true,
            decay: Decay::Halflife(30.0),
            alpha: 0.2,
            beta: 1.0,
            l1: 0.0,
            l2: 1e-3,
            min_weight: 0.0,
            strict_binary: false,
            loss: FtrlLoss::Logistic,
            standardize: false,
            max_step: None,
        })
        .unwrap();
        let mut boosted_ftrl = OnlineBoostingClassifier::new(
            OnlineBoostingClassifierCfg {
                n_classes: 2,
                n_models: 4,
                method: BoostingMethod::Bole,
                seed: 12,
                ..Default::default()
            },
            ftrl,
        )
        .unwrap();
        for i in 0..80 {
            let x = [(i as f64 * 0.2).sin(), (i as f64 * 0.35).cos()];
            let y = if x[0] > 0.0 { 1.0 } else { 0.0 };
            let p = boosted_ftrl.predict(&x, 1.0);
            let s = boosted_ftrl.step(&x, &[Some(y)], 1.0, 1.0);
            for (a, b) in p.pred.iter().zip(&s.pred) {
                assert_eq!(a.to_bits(), b.to_bits(), "ftrl row {i}");
            }
        }
        assert!(boosted_ftrl.sound());
    }

    #[test]
    fn tight_memory_cap_holds_for_boosting_trees() {
        let base = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            n_features: 3,
            n_classes: 2,
            grace_period: 15.0,
            delta: 0.05,
            ..Default::default()
        })
        .unwrap();
        let too_small = OnlineBoostingClassifier::new(
            OnlineBoostingClassifierCfg {
                n_classes: 2,
                n_models: 4,
                method: BoostingMethod::Bole,
                max_state_bytes: Some(512),
                ..Default::default()
            },
            base.clone(),
        );
        assert!(too_small.is_err());

        let cap = 32_768;
        let mut m = OnlineBoostingClassifier::new(
            OnlineBoostingClassifierCfg {
                n_classes: 2,
                n_models: 4,
                method: BoostingMethod::Bole,
                adwin_delta: Some(0.02),
                max_state_bytes: Some(cap),
                seed: 537,
                ..Default::default()
            },
            base,
        )
        .unwrap();

        let mut s = 0x5370_B005_u64;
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
            let y = if flip * (x[0] * x[1] + 0.4 * x[2]) > 0.0 {
                1.0
            } else {
                0.0
            };
            m.step(&x, &[Some(y)], 1.0, 1.0);
            assert!(m.state_bytes() <= m.reserved_bytes());
            assert!(m.reserved_bytes() <= cap);
        }
        assert!(m.sound());

        m.set_state_cap(Some(24_576)).unwrap();
        assert!(m.state_bytes() <= m.reserved_bytes());
        assert!(m.reserved_bytes() <= 24_576);
        assert!(m.sound());
    }
}
