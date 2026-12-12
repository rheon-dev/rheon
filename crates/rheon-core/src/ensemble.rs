//! Online bagging and boosting ensemble wrappers over arbitrary `rheon-core`
//! learners.
//!
//! Implements Oza–Russell online bagging and AdaBoost (Oza and Russell 2001;
//! Oza 2005), ADWIN bagging and ADWIN boosting (Bifet et al. 2009), Leveraging
//! Bagging with all five resampling rules (Bifet et al. 2010), and BOLE
//! error-ordered online boosting (Barros et al. 2016) using counter-based
//! Philox RNG draws (`LANE_ENSEMBLE_DRAW = 8`) and strictly bounded packed
//! memory accounting.

use serde::{Deserialize, Serialize};

use crate::drift::{Adwin, AdwinCfg, AdwinRange};
use crate::model::{OnlineModel, Step};
use crate::{
    AmRules, AmfClassifier, AmfRegressor, ArfClassifier, ArfRegressor, EwClass, EwRidge, Expectile,
    Ftrl, Glm, HatClassifier, HatRegressor, HoeffdingTreeClassifier, HoeffdingTreeRegressor,
    Isotonic, Krls, Lasso, Pa, Rls, Robust, Sgd, SgtClassifier, SgtRegressor,
};

pub mod bagging;
pub mod boosting;

pub use bagging::{
    OnlineBaggingClassifier, OnlineBaggingClassifierCfg, OnlineBaggingRegressor,
    OnlineBaggingRegressorCfg,
};
pub use boosting::{OnlineBoostingClassifier, OnlineBoostingClassifierCfg};

/// Default ensemble size (number of base learners).
pub const DEFAULT_ENSEMBLE_N_MODELS: usize = 10;

/// Default bounded ADWIN window width per ensemble member.
pub const DEFAULT_ENSEMBLE_ADWIN_MAX_WIDTH: u64 = 2048;

/// Minimum bounded ADWIN window width accepted by ensemble wrappers.
pub const MIN_ENSEMBLE_ADWIN_MAX_WIDTH: u64 = 32;

/// Default ADWIN exponential-histogram bucket cap per level.
pub const DEFAULT_ENSEMBLE_ADWIN_MAX_BUCKETS: usize = 5;

/// Fixed packed header bytes for an ensemble wrapper (config, counters, and
/// Philox draw state).
pub const ENSEMBLE_HEADER_BYTES: u64 = 64;

/// Fixed per-member metadata bytes for bagging (`pending_d_clock: f64`).
pub const ENSEMBLE_BAG_MEMBER_META_BYTES: u64 = 8;

/// Fixed per-member metadata bytes for boosting (`pending_d_clock`,
/// `correct_weight`, `wrong_weight`, and `order_pos`).
pub const ENSEMBLE_BOOST_MEMBER_META_BYTES: u64 = 32;

/// Upper bound on Poisson rate `lambda` in online boosting to guard against
/// pathological draw counts after long runs of misclassifications.
pub(crate) const MAX_POISSON_LAMBDA: f64 = 10_000.0;

/// Lower bound on boosting `lambda` to prevent underflow to zero.
pub(crate) const MIN_BOOST_LAMBDA: f64 = 1e-9;

/// Resampling rule for Leveraging Bagging (Bifet et al. 2010).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeveragingRule {
    /// Standard Leveraging Bagging: `k ~ Poisson(lambda)` (default `lambda = 6.0`).
    #[default]
    Bag,
    /// Misclassification-error resampling: `k = 1` on misclassification, else
    /// `Bernoulli(err / (1 - err))` using the member's ADWIN error estimate.
    Me,
    /// Half-subsampling: `k ~ Bernoulli(0.5)`.
    Half,
    /// Without-taking-out resampling: `k = 1 + Poisson(1)`.
    Wt,
    /// Subagging: `k = 1` iff `Poisson(1) > 0`, else `0`.
    Subag,
}

/// Online bagging variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BaggingMethod {
    /// Oza–Russell online bagging (`k ~ Poisson(lambda)`, no drift detector).
    #[default]
    Oza,
    /// ADWIN bagging (Bifet et al. 2009): monitors out-of-sample error per
    /// member and resets the highest-error member on error-increase drift.
    Adwin,
    /// Leveraging Bagging (Bifet et al. 2010) with the chosen resampling rule
    /// and per-member out-of-sample ADWIN drift replacement.
    Leveraging(LeveragingRule),
}

impl BaggingMethod {
    /// Whether this bagging mode maintains per-member ADWIN drift detectors.
    #[inline]
    pub const fn uses_adwin(self) -> bool {
        !matches!(self, Self::Oza)
    }
}

/// Online boosting variant for classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoostingMethod {
    /// Oza–Russell online AdaBoost (Oza 2005).
    #[default]
    Oza,
    /// ADWIN Boosting (Bifet et al. 2009): sequential `Poisson(lambda)` updates
    /// with per-member out-of-sample ADWIN error monitoring and replacement of
    /// the highest-error member (resetting its boosting weights).
    Adwin,
    /// BOLE (Barros et al. 2016): boosts members ordered dynamically by
    /// accuracy rate, pairing misclassifications with the weakest remaining
    /// member and correct classifications with the strongest remaining member.
    Bole,
}

/// Prediction aggregation mode for regression ensembles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnsembleAggregation {
    /// Arithmetic mean of member predictions.
    #[default]
    Mean,
    /// Median of member predictions.
    Median,
}

/// Contract implemented by base learners wrapped in [`OnlineBaggingClassifier`],
/// [`OnlineBaggingRegressor`], and [`OnlineBoostingClassifier`].
///
/// Implemented directly for `rheon-core` tree, rule, linear, kernel, and
/// classification models, and generically for any [`OnlineModel`] via
/// [`OnlineModelMember`].
pub trait EnsembleMember: Clone {
    /// Feature dimensionality expected by this learner.
    fn member_n_features(&self) -> usize;

    /// Target count expected by this learner (`0` or `1` for classifiers).
    fn member_n_targets(&self) -> usize;

    /// Number of prediction slots written to [`Step::pred`].
    fn member_n_outputs(&self) -> usize;

    /// Out-of-sample prediction into `out` without mutating state.
    fn member_predict_into(&self, x: &[f64], d_clock: f64, out: &mut Step);

    /// Prequential step (out-of-sample read followed by learning update).
    fn member_step_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    );

    /// Learn `row` with multiplicity `k >= 1`: as `k` copies of it at
    /// weight `weight`, which the default takes as one step at weight
    /// `k·weight` (a frequency weight). A member that counts rows (an
    /// effective sample size) may override it to count `k` of them.
    fn member_step_repeated_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        k: u64,
        out: &mut Step,
    ) {
        let w = weight * (k as f64);
        let w = if w.is_finite() { w } else { weight };
        self.member_step_into(x, y, d_clock, w, out);
    }

    /// Propagate a per-member packed state byte cap (`None` restores default).
    ///
    /// # Errors
    ///
    /// A cap the member's grown structure cannot fit under: the member is
    /// left as it was.
    fn member_set_state_cap(&mut self, cap: Option<u64>) -> Result<(), String>;

    /// Current packed state bytes used by this member.
    fn member_state_bytes(&self) -> u64;

    /// Worst-case packed state bytes reserved by this member.
    fn member_reserved_bytes(&self) -> u64 {
        self.member_state_bytes()
    }

    /// Structural and numeric integrity check for restored states.
    fn member_sound(&self) -> bool {
        true
    }
}

/// Zero-overhead adapter exposing any [`OnlineModel`] + [`Clone`] as an
/// [`EnsembleMember`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnlineModelMember<M>(pub M);

impl<M: OnlineModel + Clone + Serialize> EnsembleMember for OnlineModelMember<M> {
    #[inline]
    fn member_n_features(&self) -> usize {
        self.0.n_features()
    }

    #[inline]
    fn member_n_targets(&self) -> usize {
        self.0.n_targets()
    }

    #[inline]
    fn member_n_outputs(&self) -> usize {
        self.0.n_outputs()
    }

    #[inline]
    fn member_predict_into(&self, x: &[f64], d_clock: f64, out: &mut Step) {
        self.0.predict_with_into(x, &[], d_clock, out);
    }

    #[inline]
    fn member_step_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        self.0.step_into(x, y, d_clock, weight, out);
    }

    #[inline]
    fn member_set_state_cap(&mut self, cap: Option<u64>) -> Result<(), String> {
        self.0.set_state_cap(cap);
        Ok(())
    }

    #[inline]
    fn member_state_bytes(&self) -> u64 {
        online_model_bytes(&self.0)
    }
}

/// The bytes an `OnlineModel` member holds. A model whose cap holds its
/// state counts it as its cap does (`held_state`); one whose settings fix its
/// state (`EwRidge`, `Rls`, `Lasso`, `EwClass`: a `k x k` Gram, factor or
/// covariance a target or class) is counted at its state as the compact
/// encoding writes it at most (what a bank counts a group at), plus the
/// coefficients a first solve adds (`k + 1` numbers an output, and a
/// header, and what else the model says its first solve adds,
/// [`OnlineModel::unsolved_fit_bytes`]), so a fresh template is counted at
/// no less than it holds once it has learned. The count walks the state where the ensemble is built or its
/// cap is set or checked, not on a row.
#[inline]
fn online_model_bytes<M: OnlineModel + Serialize>(m: &M) -> u64 {
    if let Some((held, _)) = m.held_state() {
        return held.saturating_add(m.window_bytes());
    }
    let k = m.n_features() as u64;
    let out = m.n_outputs().max(1) as u64;
    let solve = 64u64.saturating_add(out.saturating_mul(k.saturating_add(1)).saturating_mul(8));
    crate::encoded_len::encoded_len_bound(m)
        .saturating_add(solve)
        .saturating_add(m.unsolved_fit_bytes())
        .saturating_add(m.window_bytes())
}

macro_rules! impl_online_model_member {
    ($($ty:ty),* $(,)?) => {
        $(
            impl EnsembleMember for $ty {
                #[inline]
                fn member_n_features(&self) -> usize {
                    OnlineModel::n_features(self)
                }

                #[inline]
                fn member_n_targets(&self) -> usize {
                    OnlineModel::n_targets(self)
                }

                #[inline]
                fn member_n_outputs(&self) -> usize {
                    OnlineModel::n_outputs(self)
                }

                #[inline]
                fn member_predict_into(&self, x: &[f64], d_clock: f64, out: &mut Step) {
                    OnlineModel::predict_with_into(self, x, &[], d_clock, out);
                }

                #[inline]
                fn member_step_into(
                    &mut self,
                    x: &[f64],
                    y: &[Option<f64>],
                    d_clock: f64,
                    weight: f64,
                    out: &mut Step,
                ) {
                    OnlineModel::step_into(self, x, y, d_clock, weight, out);
                }

                #[inline]
                fn member_set_state_cap(&mut self, cap: Option<u64>) -> Result<(), String> {
                    OnlineModel::set_state_cap(self, cap);
                    Ok(())
                }

                #[inline]
                fn member_state_bytes(&self) -> u64 {
                    online_model_bytes(self)
                }
            }
        )*
    };
}

impl_online_model_member!(
    EwClass, Sgd, Pa, Ftrl, EwRidge, Rls, Lasso, Glm, Robust, Expectile, Krls, Isotonic
);

impl EnsembleMember for HoeffdingTreeClassifier {
    #[inline]
    fn member_n_features(&self) -> usize {
        OnlineModel::n_features(self)
    }

    #[inline]
    fn member_n_targets(&self) -> usize {
        OnlineModel::n_targets(self)
    }

    #[inline]
    fn member_n_outputs(&self) -> usize {
        OnlineModel::n_outputs(self)
    }

    #[inline]
    fn member_predict_into(&self, x: &[f64], d_clock: f64, out: &mut Step) {
        OnlineModel::predict_with_into(self, x, &[], d_clock, out);
    }

    #[inline]
    fn member_step_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        OnlineModel::step_into(self, x, y, d_clock, weight, out);
    }

    /// `k` rows at weight `weight`: weight `k w` and squared-weight sum
    /// `k w^2`, so the tree's Kish `n` counts the `k` rows (a resampling
    /// count is a frequency), where one row at `k w` would count one.
    #[inline]
    fn member_step_repeated_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        k: u64,
        out: &mut Step,
    ) {
        self.step_repeated_into(x, y, d_clock, weight, k, out);
    }

    #[inline]
    fn member_set_state_cap(&mut self, cap: Option<u64>) -> Result<(), String> {
        let mut next = self.clone();
        next.shrink_to_cap(cap);
        let held = cap.unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES);
        if next.reserved_bytes() <= held {
            *self = next;
            Ok(())
        } else {
            Err(crate::cap_shrink::cap_refusal(
                "hoeffding_tree",
                held,
                next.reserved_bytes(),
            ))
        }
    }

    #[inline]
    fn member_state_bytes(&self) -> u64 {
        self.state_bytes()
    }

    #[inline]
    fn member_reserved_bytes(&self) -> u64 {
        self.reserved_bytes()
    }

    #[inline]
    fn member_sound(&self) -> bool {
        self.is_sound()
    }
}

impl EnsembleMember for HoeffdingTreeRegressor {
    #[inline]
    fn member_n_features(&self) -> usize {
        OnlineModel::n_features(self)
    }

    #[inline]
    fn member_n_targets(&self) -> usize {
        OnlineModel::n_targets(self)
    }

    #[inline]
    fn member_n_outputs(&self) -> usize {
        OnlineModel::n_outputs(self)
    }

    #[inline]
    fn member_predict_into(&self, x: &[f64], d_clock: f64, out: &mut Step) {
        OnlineModel::predict_with_into(self, x, &[], d_clock, out);
    }

    #[inline]
    fn member_step_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        OnlineModel::step_into(self, x, y, d_clock, weight, out);
    }

    /// `k` rows at weight `weight`: weight `k w` and squared-weight sum
    /// `k w^2`, so the tree's Kish `n` counts the `k` rows (a resampling
    /// count is a frequency), where one row at `k w` would count one.
    #[inline]
    fn member_step_repeated_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        k: u64,
        out: &mut Step,
    ) {
        self.step_repeated_into(x, y, d_clock, weight, k, out);
    }

    #[inline]
    fn member_set_state_cap(&mut self, cap: Option<u64>) -> Result<(), String> {
        let mut next = self.clone();
        next.shrink_to_cap(cap);
        let held = cap.unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES);
        if next.reserved_bytes() <= held {
            *self = next;
            Ok(())
        } else {
            Err(crate::cap_shrink::cap_refusal(
                "hoeffding_tree",
                held,
                next.reserved_bytes(),
            ))
        }
    }

    #[inline]
    fn member_state_bytes(&self) -> u64 {
        self.state_bytes()
    }

    #[inline]
    fn member_reserved_bytes(&self) -> u64 {
        self.reserved_bytes()
    }

    #[inline]
    fn member_sound(&self) -> bool {
        self.is_sound()
    }
}

macro_rules! impl_direct_member {
    ($($ty:ty),* $(,)?) => {
        impl_direct_member!(@cap set_state_cap; $($ty),*);
    };
    (@cap $cap:ident; $($ty:ty),* $(,)?) => {
        $(
            impl EnsembleMember for $ty {
                #[inline]
                fn member_n_features(&self) -> usize {
                    self.n_features()
                }

                #[inline]
                fn member_n_targets(&self) -> usize {
                    self.n_targets()
                }

                #[inline]
                fn member_n_outputs(&self) -> usize {
                    self.n_outputs()
                }

                #[inline]
                fn member_predict_into(&self, x: &[f64], d_clock: f64, out: &mut Step) {
                    self.predict_into(x, d_clock, out);
                }

                #[inline]
                fn member_step_into(
                    &mut self,
                    x: &[f64],
                    y: &[Option<f64>],
                    d_clock: f64,
                    weight: f64,
                    out: &mut Step,
                ) {
                    self.step_into(x, y, d_clock, weight, out);
                }

                #[inline]
                fn member_set_state_cap(&mut self, cap: Option<u64>) -> Result<(), String> {
                    self.$cap(cap)
                }

                #[inline]
                fn member_state_bytes(&self) -> u64 {
                    self.state_bytes()
                }

                #[inline]
                fn member_reserved_bytes(&self) -> u64 {
                    self.reserved_bytes()
                }

                #[inline]
                fn member_sound(&self) -> bool {
                    self.sound()
                }
            }
        )*
    };
}

impl_direct_member!(
    ArfClassifier,
    ArfRegressor,
    HatClassifier,
    HatRegressor,
    SgtClassifier,
    SgtRegressor,
    AmRules,
);

// The forests are wired models: their trait's `set_state_cap` takes no
// refusal, so a member's cap goes through the one that does.
impl_direct_member!(@cap try_set_state_cap; AmfClassifier, AmfRegressor);

/// Construct a bounded ADWIN detector for binary classification error (`[0, 1]`).
/// Uses `restart: false` so `Adwin::update` trims only the stale pre-drift tail
/// and preserves the post-drift window estimation for increasing-error checks
/// and worst-member selection (Bifet et al. 2009 / 2010).
#[inline]
pub(crate) fn new_clf_adwin(delta: f64, max_width: u64, max_buckets: usize) -> Adwin {
    Adwin::new(AdwinCfg {
        delta,
        clock: 32,
        max_buckets,
        min_window_length: 5,
        grace_period: 10,
        max_width,
        range: AdwinRange::Fixed(1.0),
        restart: false,
    })
}

/// Construct a bounded scale-free ADWIN detector for continuous regression error.
#[inline]
pub(crate) fn new_reg_adwin(delta: f64, max_width: u64, max_buckets: usize) -> Adwin {
    Adwin::new(AdwinCfg {
        delta,
        clock: 32,
        max_buckets,
        min_window_length: 5,
        grace_period: 10,
        max_width,
        range: AdwinRange::Window,
        restart: false,
    })
}

/// Packed worst-case bytes of one ensemble member's ADWIN detector.
#[inline]
pub(crate) fn ensemble_adwin_bytes(max_width: u64, max_buckets: usize, continuous: bool) -> u64 {
    Adwin::state_bytes_with(max_width, max_buckets, continuous)
}

/// Parse an exact integer class label in `0..n_classes` from `y[0]`.
#[inline]
pub(crate) fn parse_class_label(y: &[Option<f64>], n_classes: usize) -> Option<usize> {
    let v = y.first().copied().flatten()?;
    if v.is_finite() && v >= 0.0 && v.fract() == 0.0 && v < n_classes as f64 {
        Some(v as usize)
    } else {
        None
    }
}

/// Extract normalized class probabilities from a base learner's [`Step`] into
/// `probs` (`len == n_classes`), returning its argmax class if valid.
///
/// Supports both multi-class `[class, p_0, ..., p_{C-1}]` (`pred.len() >= 1 + C`)
/// and 1-output binary probability learners (`C == 2 && pred.len() == 1`, such
/// as logistic `Sgd` or `Ftrl`).
#[allow(clippy::needless_range_loop)]
pub(crate) fn extract_clf_probs(step: &Step, n_classes: usize, probs: &mut [f64]) -> Option<usize> {
    debug_assert_eq!(probs.len(), n_classes);
    if step.pred.len() > n_classes {
        let mut sum = 0.0;
        for c in 0..n_classes {
            let p = step.pred[1 + c];
            if !(p.is_finite() && p >= 0.0) {
                return None;
            }
            probs[c] = p;
            sum += p;
        }
        if !(sum > 0.0 && sum.is_finite()) {
            return None;
        }
        let mut best_c = 0usize;
        let mut best_p = -1.0;
        for (c, slot) in probs.iter_mut().enumerate() {
            *slot /= sum;
            if *slot > best_p {
                best_p = *slot;
                best_c = c;
            }
        }
        return Some(best_c);
    }
    if n_classes == 2 && step.pred.len() == 1 {
        let p1 = step.pred[0];
        if !p1.is_finite() {
            return None;
        }
        let p1 = p1.clamp(0.0, 1.0);
        let p0 = 1.0 - p1;
        probs[0] = p0;
        probs[1] = p1;
        return Some(usize::from(p1 > p0));
    }
    None
}

/// Validate shared ensemble parameters (`n_models`, `adwin_max_width`,
/// `adwin_max_buckets`, `min_weight`, `max_state_bytes`).
pub(crate) fn validate_shared_ensemble_cfg(
    owner: &str,
    n_models: usize,
    adwin_max_width: u64,
    adwin_max_buckets: usize,
    min_weight: f64,
    max_state_bytes: Option<u64>,
    no: &mut crate::Refusals,
) {
    // No most: every member's bytes are held to `max_state_bytes` when the
    // wrapper is built (`min_needed`), so the cap bounds the count, and
    // raising it raises the members a group may hold (a fixed 256 was the
    // most until every memory bound became the user's, PLAN 700).
    if n_models == 0 {
        no.refuse(format!(
            "{owner}: n_models must be at least 1, but it is {n_models}. Set n_models to a \
             positive count such as {DEFAULT_ENSEMBLE_N_MODELS}."
        ));
    }
    if adwin_max_width < MIN_ENSEMBLE_ADWIN_MAX_WIDTH {
        no.refuse(format!(
            "{owner}: adwin_max_width must be at least {MIN_ENSEMBLE_ADWIN_MAX_WIDTH}, but it is \
             {adwin_max_width}. Set adwin_max_width to {DEFAULT_ENSEMBLE_ADWIN_MAX_WIDTH} or more."
        ));
    }
    if adwin_max_buckets < 2 {
        no.refuse(format!(
            "{owner}: adwin_max_buckets must be at least 2, but it is {adwin_max_buckets}. Set \
             adwin_max_buckets to {DEFAULT_ENSEMBLE_ADWIN_MAX_BUCKETS} or more."
        ));
    }
    if !(min_weight.is_finite() && min_weight >= 0.0) {
        no.refuse(format!(
            "{owner}: min_weight must be finite and at least 0, but it is {min_weight}. Set \
             min_weight to 0 or a positive weight."
        ));
    }
    no.take(crate::check_max_state_bytes(owner, max_state_bytes));
}

/// Validate a classifier template against `n_classes`.
pub(crate) fn validate_clf_template<M: EnsembleMember>(
    owner: &str,
    template: &M,
    n_classes: usize,
) -> Result<(), String> {
    if template.member_n_features() == 0 {
        return Err(format!(
            "{owner}: base model must have at least 1 feature, but it has 0. Pass a base model \
             configured with n_features of 1 or more."
        ));
    }
    let out = template.member_n_outputs();
    let ok = out == 1 + n_classes || (n_classes == 2 && out == 1);
    if !ok {
        return Err(format!(
            "{owner}: base model must emit {} outputs for {n_classes} classes, but it emits {out}. \
             Set the base model's class count to n_classes.",
            1 + n_classes
        ));
    }
    Ok(())
}

/// Compute `argmax` of ADWIN error estimations with deterministic lowest-index
/// tie break.
#[inline]
pub(crate) fn worst_adwin_idx(detectors: &[Adwin]) -> usize {
    let mut best_idx = 0usize;
    let mut best_est = f64::NEG_INFINITY;
    for (i, det) in detectors.iter().enumerate() {
        let est = det.estimation();
        if est.is_finite() && est > best_est {
            best_est = est;
            best_idx = i;
        }
    }
    best_idx
}

/// Carry a row's clock step into every member's pending step: a row no
/// member learns from (no label, a weight of 0, a value refused) still ages
/// the members by its step, at their next update, as a model stepped at
/// weight 0 is aged by `d_clock`.
#[inline]
pub(crate) fn carry_d_clock(pending: &mut [f64], d_clock: f64) {
    for pd in pending {
        let nd = *pd + d_clock;
        if nd.is_finite() {
            *pd = nd;
        }
    }
}

/// Single observation passed to [`step_member_k`].
#[derive(Clone, Copy)]
pub(crate) struct MemberRow<'a> {
    pub x: &'a [f64],
    pub y: &'a [Option<f64>],
    pub d_clock: f64,
    pub weight: f64,
}

/// Step `member` on `row` with multiplicity `k` (its resampling count):
/// one step at weight `k·w` ([`EnsembleMember::member_step_repeated_into`]),
/// passing `pending_d_clock + row.d_clock` so a clock-decayed learner
/// advances by the true elapsed clock once. A row costs one member step
/// whatever `k` is, where `k` repeated steps cost `k` (a boosting rate
/// reaches thousands when a long-correct member is first wrong). When `k ==
/// 0`, accumulates `row.d_clock` into `pending_d_clock`.
#[inline]
pub(crate) fn step_member_k<M: EnsembleMember>(
    member: &mut M,
    pending_d_clock: &mut f64,
    k: usize,
    row: MemberRow<'_>,
    scratch: &mut Step,
) {
    let total_d = *pending_d_clock + row.d_clock;
    if k == 0 {
        if total_d.is_finite() {
            *pending_d_clock = total_d;
        }
        return;
    }
    let first_d = if total_d.is_finite() {
        total_d
    } else {
        row.d_clock
    };
    *pending_d_clock = 0.0;
    member.member_step_repeated_into(row.x, row.y, first_d, row.weight, k as u64, scratch);
}

#[cfg(test)]
mod n_models_tests {
    use super::validate_shared_ensemble_cfg;

    fn check(n: usize) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        validate_shared_ensemble_cfg("bag", n, 2048, 5, 0.0, None, &mut no);
        no.finish()
    }

    /// `n_models` has a least and no most of its own: 256 and 257 (the
    /// most it once was) are both taken here, the members' bytes being
    /// held to `max_state_bytes` where the wrapper is built (PLAN 700).
    #[test]
    fn n_models_is_bounded_by_the_cap_alone() {
        assert!(check(0).unwrap_err().contains("at least 1"));
        assert_eq!(check(1), Ok(()));
        assert_eq!(check(256), Ok(()));
        assert_eq!(check(257), Ok(()));
    }
}
