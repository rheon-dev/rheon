//! Online bagging and boosting ensemble wrappers over arbitrary `rheon-core`
//! learners.
//!
//! Implements Oza–Russell online bagging and AdaBoost (Oza and Russell 2001;
//! Oza 2005), ADWIN bagging and ADWIN boosting (Bifet et al. 2009), Leveraging
//! Bagging with all five resampling rules (Bifet et al. 2010), and BOLE
//! error-ordered online boosting (Barros et al. 2016) using counter-based
//! Philox RNG draws (`LANE_ENSEMBLE_DRAW = 8`) and strictly bounded packed
//! memory accounting.
//!
//! **A classifier ensemble's probabilities.** A classification wrapper
//! emits `[class, p_0, ..., p_{C-1}]`: the members' probabilities pooled, by
//! their mean in a bag and by their vote weights `ln((1 - eps) / eps)` in
//! boosting, the class the pool's argmax. Where every member reads two
//! forecasts and mixes them by a weight it fits on its own rows (the
//! Hoeffding tree's adaptive leaf under `merit_preprune`: its class shares
//! and naive Bayes), the wrapper pools each of the two forecasts instead and
//! emits one lean between the two pools, fitted on the stream's rows at
//! their own weights, each row read before it is learned ([`PoolLean`]:
//! two numbers of state). The lean belongs to the pool because the pool is
//! what the stream scores: a mean of forecasts gains by the members'
//! disagreement and is under-confident when the members are calibrated, so
//! each member's lean toward its shares, right for that member alone,
//! removes part of what the mean removes anyway, while naive Bayes'
//! over-confidence in one tree is what the mean corrects; and a member's
//! lean is fitted on rows its resampling repeats, so its regret grows with
//! the largest count. The pool's lean is a leader on a quadratic loss: its
//! Brier score over the stream is no worse than the better pool's, by at
//! most `4 w_max (1 + ln(B_T / B_1))`, `w_max` the stream's largest row
//! weight. Each member still reads with its own lean where the wrapper
//! reads a member alone (a drift detector's error, boosting's rate).
//!
//! **The pool is calibrated before it is emitted.** A pool keeps the order
//! of the classes and not their scale. A boosting chain's pool is a vote
//! share: boosting's sum lives on the log-odds scale and dividing by the
//! summed votes discards that scale, each later member is fitted to rows the
//! earlier ones missed and so reads near uniform on the scored stream, and
//! on a stationary stream (ten trees, 1,500 scored rows of a two-class
//! stream with 5% of labels flipped) its mean confidence sat 14 to 16 points
//! below its accuracy on every one of 50 streams. A bag is a mean of
//! calibrated forecasts and under-confident by their disagreement. So both
//! classifiers map the pool `p` (after the lean) through a calibration
//! fitted on the stream's own rows, each read before it is learned
//! ([`PoolCalibrator`]): a Bayes mixture over 105 maps `q_k = (1 - g)
//! p_k^b / sum_c p_c^b + g / K` (temperature `b`, ceiling `g`), whose log
//! loss is never more than `ln 105 + ln T` above the best of the maps over
//! `T` rows, the identity among them. On those 50 streams it took the
//! boosted pools' log loss from 0.556 to 0.574 down to 0.499 to 0.506 with
//! no stream's confidence more than 3 standard errors from its accuracy,
//! leveraging bagging's from 0.443 to 0.440, and cost Oza's bagging, whose
//! pool was near calibrated, 0.001. The class is decided on the pool before
//! the map, which keeps the order, so the class never moves; the
//! configuration's `calibration: false` emits the pool as it is.
//!
//! **Resampling counts are rows of evidence.** A member that counts rows
//! (the Hoeffding trees' Kish count) takes a resampling count `k` as `k`
//! rows, so a bag's `lambda` scales how fast a member reaches its split
//! bound, grace period and tie threshold. Under leveraging bagging's
//! `lambda = 6` a member's Hoeffding bound `sqrt(R^2 ln(1 / delta) / (2 n))`
//! falls about six times as fast in stream rows, so a split `delta` acts as
//! `delta^(1/6)` would on a single tree (`1e-4` as about `0.2`) and a grace
//! period of 50 passes in about 8 stream rows. The members grow deeper
//! than a lone tree at the same settings; that is the method as published
//! (Bifet et al. 2010), and much of its gain over a single tree.
//!
//! **One byte cap for the whole ensemble.** `max_state_bytes` caps the
//! wrapper with its members, which split what is left after the wrapper's
//! own bytes: ten members under the default 256 KiB hold about 25 KiB each,
//! so members grown deep (a loose `delta`, leveraging's counts) meet it
//! sooner than a single tree under the same cap.

use serde::{Deserialize, Serialize};

use crate::drift::{Adwin, AdwinCfg, AdwinRange};
use crate::model::{OnlineModel, Step};
use crate::{
    AmRules, AmfClassifier, AmfRegressor, ArfClassifier, ArfRegressor, Decay, EwClass, EwRidge,
    Expectile, Ftrl, Glm, HatClassifier, HatRegressor, HoeffdingTreeClassifier,
    HoeffdingTreeRegressor, Isotonic, Krls, Lasso, Pa, Rls, Robust, Sgd, SgtClassifier,
    SgtRegressor,
};

pub mod bagging;
mod base;
pub mod boosting;
mod krls_member;
mod pool_calibrator;
#[cfg(test)]
pub(crate) mod probe;
mod refit_member;
mod wired;

pub use bagging::{
    OnlineBaggingClassifier, OnlineBaggingClassifierCfg, OnlineBaggingRegressor,
    OnlineBaggingRegressorCfg,
};
pub use base::EnsembleBase;
pub use boosting::{OnlineBoostingClassifier, OnlineBoostingClassifierCfg};
pub(crate) use krls_member::atoms_in;
pub use pool_calibrator::{
    CALIBRATION_CEILINGS, CALIBRATION_TEMPERATURES, ENSEMBLE_POOL_CALIBRATOR_BYTES, PoolCalibrator,
};
pub(crate) use refit_member::refit_room;
pub use wired::{BaggingClassifierModel, BaggingRegressorModel, BoostingClassifierModel, Wired};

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

    /// [`Self::member_predict_into`], and, for a learner whose read mixes
    /// two forecasts by a weight it fits on its own rows (the Hoeffding
    /// tree's adaptive leaf: its class shares and naive Bayes), those two
    /// forecasts' class probabilities into `pair` (`len == 2 C`: the first
    /// forecast, then the second). Returns whether it wrote them. A
    /// classification wrapper pools each forecast over its members and fits
    /// one weight between the two pools on the stream's rows, since the
    /// pool, not a member, is the forecast the stream scores. The default
    /// has no pair.
    fn member_predict_pair_into(
        &self,
        x: &[f64],
        d_clock: f64,
        out: &mut Step,
        pair: &mut [f64],
    ) -> bool {
        let _ = pair;
        self.member_predict_into(x, d_clock, out);
        false
    }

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

    /// What this learner's own weights decay by over `d_clock` under its
    /// spec's `decay`, which is the wrapper's: a wrapper ages its sums by it,
    /// so its `n_eff` is the base's own to the bit. The platform's power (the
    /// default), or the one the learner takes in its place.
    fn member_decay_factor(&self, decay: Decay, d_clock: f64) -> f64 {
        decay.factor(d_clock)
    }

    /// The next step's row is learned late, at a decay `age` it has already
    /// taken over `clock` clock units ([`OnlineModel::hold_row_age`]).
    /// Nothing for a learner that keeps no sum the age matters to (the
    /// default).
    fn member_hold_row_age(&mut self, age: f64, clock: f64) {
        let _ = (age, clock);
    }

    /// Where the next step's row was predicted and where it is learned
    /// ([`OnlineModel::hold_places`]). Nothing for a learner that does not
    /// judge how far its rows are apart (the default).
    fn member_hold_places(&mut self, at: crate::Stamp, learned: crate::Stamp) {
        let _ = (at, learned);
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

    /// For a learner that refits its first rows from a buffer, the most
    /// bytes a fresh copy of it holds before and after that refit; 0 for
    /// any other (the default). A wrapper counts at it each member whose
    /// first rows still size it ([`Self::member_refit_waits`]), and, where a
    /// drift may replace any member by a fresh copy, every one.
    fn member_refit_bytes(&self) -> u64 {
        0
    }

    /// Whether this learner may still come to hold
    /// [`Self::member_refit_bytes`]: its refit of its first rows waits for
    /// them, or, with no refit, its residual sketch grows from its first row.
    fn member_refit_waits(&self) -> bool {
        false
    }

    /// For a learner whose state the rows size without a bound of its own
    /// (an isotonic fit's distinct `x`), the most a row adds to it; `None`
    /// for any other (the default).
    fn member_row_bytes(&self) -> Option<u64> {
        None
    }

    /// The bytes a row would have taken such a learner to, past its cap:
    /// it learns no row after that one.
    fn member_over_cap(&self) -> Option<u64> {
        None
    }

    /// Whether such a learner passed half of its cap at the last row it
    /// learned, said once ([`OnlineModel::take_state_warning`]).
    fn member_take_warning(&mut self) -> bool {
        false
    }

    /// Mark that warning said.
    fn member_mark_warned(&mut self) {}

    /// Whether that warning was said.
    fn member_warned(&self) -> bool {
        false
    }

    /// For a learner whose size a setting bounds, how to change that setting
    /// so it holds at most `share` bytes, as a clause of a refusal; `None`
    /// where no value would, and for any other learner (the default).
    fn member_lower(&self, share: u64) -> Option<String> {
        let _ = share;
        None
    }

    /// Structural and numeric integrity check for restored states.
    fn member_sound(&self) -> bool {
        true
    }

    /// The child stream this learner's own random draws are read from
    /// ([`DrawStream::child`](crate::philox::DrawStream::child)), `None`
    /// for a learner that draws none (the default).
    fn member_stream(&self) -> Option<u64> {
        None
    }

    /// Read this learner's own random draws from child stream `stream`: a
    /// wrapper gives each member one that no other member of it, live or
    /// replaced, has drawn from. Nothing for a learner that draws none (the
    /// default), whose saved form then stays as it was.
    fn member_set_stream(&mut self, stream: u64) {
        let _ = stream;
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
    fn member_hold_row_age(&mut self, age: f64, clock: f64) {
        self.0.hold_row_age(age, clock);
    }

    #[inline]
    fn member_hold_places(&mut self, at: crate::Stamp, learned: crate::Stamp) {
        self.0.hold_places(at, learned);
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
    ($($ty:ty $({ $($own:tt)* })?),* $(,)?) => {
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
                fn member_hold_row_age(&mut self, age: f64, clock: f64) {
                    OnlineModel::hold_row_age(self, age, clock);
                }

                #[inline]
                fn member_hold_places(&mut self, at: crate::Stamp, learned: crate::Stamp) {
                    OnlineModel::hold_places(self, at, learned);
                }

                #[inline]
                fn member_state_bytes(&self) -> u64 {
                    online_model_bytes(self)
                }

                impl_online_model_member!(@own $({ $($own)* })?);
            }
        )*
    };
    // A model whose cap is a setting of the run.
    (@own) => {
        #[inline]
        fn member_set_state_cap(&mut self, cap: Option<u64>) -> Result<(), String> {
            OnlineModel::set_state_cap(self, cap);
            Ok(())
        }
    };
    (@own { refit }) => {
        // The room of the refit's buffer is a setting, so a cap below what
        // it needs is refused, and one above leaves it.
        fn member_set_state_cap(&mut self, cap: Option<u64>) -> Result<(), String> {
            let held = cap.unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES);
            let needs = self.member_refit_bytes();
            if needs <= held {
                return Ok(());
            }
            let kind = self.state().model.kind();
            Err(crate::cap_shrink::cap_refusal(kind, held, needs))
        }

        fn member_refit_bytes(&self) -> u64 {
            refit_member::refit_bytes(self)
        }

        #[inline]
        fn member_refit_waits(&self) -> bool {
            refit_member::may_grow(self)
        }
    };
    (@own { atoms }) => {
        // The dictionary's count is a setting, so a cap below what it needs
        // is refused, and one above leaves it.
        fn member_set_state_cap(&mut self, cap: Option<u64>) -> Result<(), String> {
            let held = cap.unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES);
            let needs = self.member_reserved_bytes();
            if needs > held {
                return Err(crate::cap_shrink::cap_refusal("krls", held, needs));
            }
            OnlineModel::set_state_cap(self, cap);
            Ok(())
        }

        fn member_reserved_bytes(&self) -> u64 {
            // A window of the clock is sized by its rows, not its settings.
            if self.cfg().window_clock.is_some() {
                return self.member_state_bytes();
            }
            krls_member::full_bytes(self.cfg())
        }

        fn member_lower(&self, share: u64) -> Option<String> {
            krls_member::lower_atoms(self, share)
        }
    };
    (@own { data_sized }) => {
        /// `isotonic` decays by one power on every platform
        /// ([`Decay::portable_factor`]).
        #[inline]
        fn member_decay_factor(&self, decay: Decay, d_clock: f64) -> f64 {
            decay.portable_factor(d_clock)
        }

        #[inline]
        fn member_set_state_cap(&mut self, cap: Option<u64>) -> Result<(), String> {
            OnlineModel::set_state_cap(self, cap);
            Ok(())
        }

        #[inline]
        fn member_row_bytes(&self) -> Option<u64> {
            OnlineModel::state_row_bytes(self)
        }

        #[inline]
        fn member_over_cap(&self) -> Option<u64> {
            OnlineModel::state_over_cap(self).map(|(bytes, _)| bytes)
        }

        #[inline]
        fn member_take_warning(&mut self) -> bool {
            OnlineModel::take_state_warning(self).is_some()
        }

        #[inline]
        fn member_mark_warned(&mut self) {
            OnlineModel::mark_state_warned(self);
        }

        #[inline]
        fn member_warned(&self) -> bool {
            OnlineModel::state_warned(self)
        }
    };
}

impl_online_model_member!(
    EwClass,
    Sgd { refit },
    Pa,
    Ftrl,
    EwRidge,
    Rls,
    Lasso,
    Glm { refit },
    Robust { refit },
    Expectile { refit },
    Krls { atoms },
    Isotonic { data_sized },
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

    /// The adaptive leaf under `merit_preprune`: its shares and naive Bayes.
    #[inline]
    fn member_predict_pair_into(
        &self,
        x: &[f64],
        d_clock: f64,
        out: &mut Step,
        pair: &mut [f64],
    ) -> bool {
        self.predict_pair_into(x, d_clock, out, pair)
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
    (@cap $cap:ident; $($ty:ty { $($own:tt)* }),* $(,)?) => {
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

                $($own)*
            }
        )*
    };
}

// The trees and forests are wired models: their trait's `set_state_cap` takes no
// refusal, so a member's cap goes through the one that does.
impl_direct_member!(
    @cap try_set_state_cap;
    AmfClassifier {},
    AmfRegressor {},
    HatClassifier {
        // A tree without its bootstrap draws nothing and keeps stream 0.
        #[inline]
        fn member_stream(&self) -> Option<u64> {
            self.draw_stream_id()
        }

        fn member_set_stream(&mut self, stream: u64) {
            self.set_draw_stream(stream);
        }
    },
    HatRegressor {
        // A tree without its bootstrap draws nothing and keeps stream 0.
        #[inline]
        fn member_stream(&self) -> Option<u64> {
            self.draw_stream_id()
        }

        fn member_set_stream(&mut self, stream: u64) {
            self.set_draw_stream(stream);
        }
    },
    SgtClassifier {},
    SgtRegressor {},
    AmRules {},
    ArfClassifier {},
    ArfRegressor {},
);

/// Packed bytes of a classification wrapper's [`PoolLean`] (two `f64`s).
pub const ENSEMBLE_POOL_LEAN_BYTES: u64 = 16;

/// A classification wrapper's lean between its members' two pooled
/// forecasts.
///
/// Where every member reads two forecasts and mixes them by a weight it
/// fits on its own rows (the Hoeffding tree's adaptive leaf: its class
/// shares `s_m` and naive Bayes `b_m`), the wrapper pools each forecast over
/// the members as it pools their reads (`s_bar`, `b_bar`: the mean in a bag,
/// the vote-weighted mean in boosting) and emits
///
/// ```text
/// p = s_bar + a (b_bar - s_bar)      a = clamp(A / B, 0, 1), 0 where B = 0
/// A = sum w <b_bar - s_bar, e_y - s_bar>      B = sum w |b_bar - s_bar|^2
/// ```
///
/// over the stream's labelled rows of weight `w > 0` so far, each term
/// decayed by the base's factor as the wrapper's weights are, each forecast
/// read before its row is learned (`e_y` the row's class as a one-hot
/// vector): the least-squares lean through the origin of `e_y - s_bar` on
/// `b_bar - s_bar`. It is the leader on a quadratic loss, so the emitted
/// forecast's Brier score over the stream is no worse than the better of
/// the two pools', at most by `4 w_max (1 + ln(B_T / B_1))` (`w_max` the
/// largest row weight, `B_1` the first row's term of `B`).
///
/// Why at the pool and not in each member: a member's own lean is fitted to
/// its own score, on rows its resampling repeats (a Poisson count of `k`
/// enters its sums as weight `k w`, so the member's regret grows with the
/// largest count), while the stream scores the pool. An average of
/// forecasts gains by the members' disagreement, and an average of
/// calibrated forecasts is under-confident; a member's lean toward its
/// shares, right for the member alone, removes part of what the average was
/// going to remove anyway, and naive Bayes' over-confidence, a fault in one
/// tree, is what the average corrects. Fitted at the pool, the lean is read
/// from the forecast that is scored, at the stream's own row weights, and
/// a resampling count never enters it. Each member still keeps and uses
/// its own lean for its own read, which steers what the wrapper reads from
/// a member alone (a drift detector's error, boosting's rate).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct PoolLean {
    /// `A`, of either sign.
    cov: f64,
    /// `B`, at least 0.
    var: f64,
}

impl PoolLean {
    /// The lean `a` in `[0, 1]` the next row is read with.
    #[inline]
    pub fn lean(&self) -> f64 {
        let r = if self.var > 0.0 {
            self.cov / self.var
        } else {
            0.0
        };
        if r > 0.0 { r.min(1.0) } else { 0.0 }
    }

    /// Whether the sums are finite and `B >= 0`.
    #[inline]
    pub(crate) fn sound(&self) -> bool {
        self.cov.is_finite() && self.var.is_finite() && self.var >= 0.0
    }

    /// Append the mixed pool `p = s + a (b - s)` to `out` (`C` numbers);
    /// `pools` holds `s` then `b`.
    pub(crate) fn mix_onto(&self, pools: &[f64], out: &mut Vec<f64>) {
        let nc = pools.len() / 2;
        let (s, b) = pools.split_at(nc);
        let a = self.lean();
        out.extend((0..nc).map(|c| s[c] + a * (b[c] - s[c])));
    }

    /// Age the sums by the base's decay factor `f` for a step of the
    /// stream's clock: the lean is a discounted leader, its evidence the
    /// rows the members' fits are read from. Only a base that reads two
    /// forecasts feeds it, and those decay nothing today, so `f = 1` and
    /// every bit stays as it was.
    #[inline]
    pub(crate) fn age(&mut self, f: f64) {
        if f != 1.0 {
            self.cov *= f;
            self.var *= f;
        }
    }

    /// Add a row of class `y` and weight `w` to the sums, its pools (`s`
    /// then `b`) read before it. A row whose terms would carry a sum past
    /// `f64`'s range adds nothing, so the sums stay finite.
    pub(crate) fn learn(&mut self, pools: &[f64], y: usize, w: f64) {
        let nc = pools.len() / 2;
        let (s, b) = pools.split_at(nc);
        let (mut cov, mut var) = (0.0, 0.0);
        for c in 0..nc {
            let d = b[c] - s[c];
            let r = if c == y { 1.0 - s[c] } else { -s[c] };
            cov += d * r;
            var += d * d;
        }
        let (a, v) = (self.cov + w * cov, self.var + w * var);
        if a.is_finite() && v.is_finite() {
            self.cov = a;
            self.var = v;
        }
    }
}

/// What a classification wrapper's pooled read left for the row's
/// learning.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Pooled {
    /// The pools of the members' two forecasts (the lean's input).
    pub(crate) pairs: bool,
    /// The calibration's tempered pools.
    pub(crate) calibrated: bool,
}

/// Finish a classification wrapper's read whose pool `p` is in
/// `out.pred[1..]` (`out.pred[0]` a placeholder): the class is `p`'s argmax
/// (the first of a tie), decided before any calibration, and the
/// probabilities are `p` itself or, where `calibrator` is given, its
/// calibrated forecast ([`PoolCalibrator`]), whose tempered pools are left
/// in `tempered` for the row's learning. `withhold` (the wrapper's
/// `min_weight`) writes NaN in place of the read and still leaves the
/// tempered pools, so the calibration learns from every labelled row the
/// pool reads. Returns whether `tempered` holds them.
pub(crate) fn finish_pool(
    calibrator: Option<&PoolCalibrator>,
    withhold: bool,
    out: &mut Step,
    tempered: &mut Vec<f64>,
) -> bool {
    let calibrated = match calibrator {
        Some(_) => PoolCalibrator::tempered_into(&out.pred[1..], tempered),
        None => {
            tempered.clear();
            false
        }
    };
    if withhold {
        out.pred.fill(f64::NAN);
        return calibrated;
    }
    let p = &out.pred[1..];
    let mut best = 0usize;
    for (c, &v) in p.iter().enumerate() {
        if v > p[best] {
            best = c;
        }
    }
    out.pred[0] = best as f64;
    if let (true, Some(cal)) = (calibrated, calibrator) {
        cal.read_into(tempered, &mut out.pred[1..]);
    }
    calibrated
}

/// Read `member`'s probabilities, and its pair where it has one, adding
/// the pair to `pair_sum` at weight `mw` (and, where `uniform_sum` is
/// given, at weight 1). Returns the member's class, `None` where its read
/// is withheld; clears `*all_pairs` where a member that reads has no pair.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn read_member<M: EnsembleMember>(
    member: &M,
    x: &[f64],
    d_clock: f64,
    nc: usize,
    step: &mut Step,
    probs: &mut [f64],
    pair: &mut [f64],
    all_pairs: &mut bool,
) -> Option<usize> {
    let has = member.member_predict_pair_into(x, d_clock, step, pair);
    let cls = extract_clf_probs(step, nc, probs)?;
    if !(has && pair.iter().all(|p| p.is_finite() && *p >= 0.0)) {
        *all_pairs = false;
    }
    Some(cls)
}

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
/// `adwin_max_buckets`, `min_weight`, `max_state_bytes`); the decay is
/// [`validate_ensemble_decay`]'s.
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

/// Validate a wrapper's decay, its base's (one horizon).
pub(crate) fn validate_ensemble_decay(owner: &str, decay: crate::Decay, no: &mut crate::Refusals) {
    if let Err(e) = decay.check() {
        no.refuse(format!("{owner}: {e}"));
    }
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

/// The refusal of a cap (`cap` bytes) below the `needed` bytes a wrapper of
/// `n` members starts with; `share` is what the cap leaves each of them.
pub(crate) fn members_refusal<M: EnsembleMember>(
    owner: &str,
    template: &M,
    n: usize,
    needed: u64,
    cap: u64,
    share: u64,
) -> String {
    let lower = template
        .member_lower(share)
        .map_or(String::from(" or"), |how| format!(", {how}, or"));
    format!(
        "{owner}: {n} members need {needed} bytes, past {cap_w}. {raise_w}{lower} reduce \
         n_models.",
        cap_w = crate::cap_words::cap_paren(cap),
        raise_w = crate::cap_words::raise_at_least(needed),
    )
}

/// The bytes `members` reserve beside the wrapper's own: each its
/// [`EnsembleMember::member_reserved_bytes`], and, over a base that refits
/// its first rows, no less than a fresh copy's refit needs
/// ([`EnsembleMember::member_refit_bytes`]) while its own waits, or at all
/// times where a drift may put a fresh copy in its place.
pub(crate) fn reserved_by<M: EnsembleMember>(template: &M, members: &[M], replaced: bool) -> u64 {
    let refit = template.member_refit_bytes();
    members.iter().fold(0u64, |acc, m| {
        let own = m.member_reserved_bytes();
        let needs = if refit > 0 && (replaced || m.member_refit_waits()) {
            own.max(refit)
        } else {
            own
        };
        acc.saturating_add(needs)
    })
}

/// A wrapper's state over a base the rows size ([`Wired`]'s `held_state`):
/// a member stops at its own share of the cap, so what is held to the cap
/// is every member at the size of the largest.
pub(crate) fn held_at_shares<M: EnsembleMember>(members: &[M], cap: u64, share: u64) -> u64 {
    let worst = members
        .iter()
        .map(EnsembleMember::member_reserved_bytes)
        .max()
        .unwrap_or(0);
    at_share(members.len(), cap, share, worst)
}

/// The bytes a wrapper of `n` members under `cap` stands at, by its shares,
/// with a member at `bytes`: past the cap exactly where the member is past
/// its share.
pub(crate) fn at_share(n: usize, cap: u64, share: u64, bytes: u64) -> u64 {
    let n = n as u64;
    cap.saturating_sub(n.saturating_mul(share))
        .saturating_add(n.saturating_mul(bytes))
}

/// `n_models` copies of `template`, each drawing from a child stream of its
/// own where the base draws: member `i` from stream `i + 1`, the template
/// keeping the base's own stream 0, which nothing in a wrapper draws from.
pub(crate) fn members_of<M: EnsembleMember>(template: &M, n_models: usize) -> Vec<M> {
    (0..n_models)
        .map(|i| member_on_stream(template, i as u64 + 1))
        .collect()
}

/// The fresh copy of `template` that replaces a member on a drift, after
/// `n_before` replacements since the wrapper began. Its stream follows every
/// one handed out before (`n_models` at the start, one a replacement), so it
/// draws neither with a live member nor again what the member it replaces
/// drew.
pub(crate) fn replacement_of<M: EnsembleMember>(template: &M, n_models: usize, n_before: u64) -> M {
    member_on_stream(
        template,
        (n_models as u64).saturating_add(n_before).saturating_add(1),
    )
}

fn member_on_stream<M: EnsembleMember>(template: &M, stream: u64) -> M {
    let mut m = template.clone();
    m.member_set_stream(stream);
    m
}

/// Whether the members' draw streams are ones [`members_of`] and
/// [`replacement_of`] hand out: each its own, from 1 to the count handed
/// out. True where the base draws none.
pub(crate) fn streams_sound<M: EnsembleMember>(template: &M, members: &[M], n_drifts: u64) -> bool {
    if template.member_stream().is_none() {
        return true;
    }
    let most = (members.len() as u64).saturating_add(n_drifts);
    let mut seen: Vec<u64> = members.iter().filter_map(M::member_stream).collect();
    seen.sort_unstable();
    template.member_stream() == Some(0)
        && seen.len() == members.len()
        && seen.iter().all(|s| (1..=most).contains(s))
        && seen.windows(2).all(|w| w[0] < w[1])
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
    /// The decay a row learned late has already taken, in `weight`, and its
    /// age in clock units ([`EnsembleMember::member_hold_row_age`]).
    pub late: Option<(f64, f64)>,
    /// Where the row was predicted and is learned
    /// ([`EnsembleMember::member_hold_places`]).
    pub places: Option<(crate::Stamp, crate::Stamp)>,
}

/// Step `member` on `row` with multiplicity `k` (its resampling count):
/// one step at weight `k·w` ([`EnsembleMember::member_step_repeated_into`]),
/// passing `pending_d_clock + row.d_clock` so a clock-decayed learner
/// advances by the true elapsed clock once. A row costs one member step
/// whatever `k` is, where `k` repeated steps cost `k` (a boosting rate
/// reaches thousands when a long-correct member is first wrong). When `k ==
/// 0`, accumulates `row.d_clock` into `pending_d_clock`. A late row's age is
/// from the newest row the wrapper learned, which the pending clock brings
/// the member to before it learns the row.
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
    if let Some((age, clock)) = row.late {
        member.member_hold_row_age(age, clock);
    }
    if let Some((at, learned)) = row.places {
        member.member_hold_places(at, learned);
    }
    member.member_step_repeated_into(row.x, row.y, first_d, row.weight, k as u64, scratch);
}

#[cfg(test)]
mod member_default_tests;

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

#[cfg(test)]
#[path = "ensemble/mutant_q_tests.rs"]
pub(crate) mod mutant_q_tests;

#[cfg(test)]
#[path = "ensemble/mutant_tests.rs"]
mod mutant_tests;

#[cfg(test)]
mod kish_floor_tests;

#[cfg(test)]
mod late_tests;

#[cfg(test)]
#[path = "ensemble/reserve_tests.rs"]
mod reserve_tests;
