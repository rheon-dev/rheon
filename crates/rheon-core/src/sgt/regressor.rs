//! `SgtRegressor`: Stochastic Gradient Tree online regressor (Gouk, Pfahringer
//! and Frank 2019) supporting multi-target streaming squared-error minimization
//! via second-order Newton leaf updates, bounded dynamic quantization
//! observers, exact Chan-Pébay gradient/Hessian statistics, one-sided
//! `F_{1, n - 1}` tests, and strict per-group packed byte caps.
//!
//! A constant factor on the weights changes nothing, a factor or a shift of a
//! target carries to its predictions, and neither changes a split
//! ([`crate::sgt`], "Units").
//!
//! Each target maintains an independent [`crate::sgt::SgtTree`] sharing
//! `max_state_bytes / n_targets`, so missing targets on individual rows leave
//! unaffected trees untouched.
//!
//! **Portability and contracts.** Split-test survival probabilities call
//! [`crate::special::f_sf`] (backed by pure-Rust `libm`), so tree structure,
//! predictions, and saved states are bit-identical across macOS, Linux, and
//! Windows. A zero-weight row predicts out-of-sample and leaves all state
//! untouched.

use serde::{Deserialize, Serialize};

use crate::clock_span::DEFAULT_STATE_BYTES;
use crate::model::{
    ModelState, OnlineModel, Reason, State, StateError, Step, all_usable, check_schema, usable,
};
use crate::sgt::{
    DEFAULT_MAX_DEPTH, SgtLoss, SgtTree, SgtTreeParams, sgt_obs_reserve, sgt_tree_struct_bytes,
    validate_sgt_common,
};

/// Packed model-level header bytes (`w_sum`, settings).
const SGT_REG_HEADER_BYTES: u64 = 48;
/// Packed per-target fixed metadata (`labeled_weight: f64`).
const SGT_REG_TARGET_FIXED_BYTES: u64 = 8;

/// Configuration for [`SgtRegressor`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SgtRegressorCfg {
    /// Number of numeric features (`>= 1`).
    pub n_features: usize,
    /// Number of regression targets (`>= 1`; default `1`).
    pub n_targets: usize,
    /// Significance level of the one-sided `F_{1, n - 1}` test of a leaf's step,
    /// and of a split over the cuts scored, in `(0, 1)` (default `1e-7`).
    pub delta: f64,
    /// Rows at a leaf between split/update attempts, counted by Kish's
    /// `n = W^2 / W2` (`> 0`, finite; default `200.0`).
    pub grace_period: f64,
    /// Starting prediction of each root leaf, finite and in the target's unit;
    /// `None` (default) has the root predict its rows' weighted mean until it
    /// splits.
    #[serde(default)]
    pub init_pred: Option<f64>,
    /// Optional maximum tree depth (`None` = unbounded up to `u16::MAX`).
    pub max_depth: Option<usize>,
    /// L2 step regularization `lambda_value >= 0` in `-g_bar / (h_bar + lambda_value)`
    /// (default `0.1`).
    pub lambda_value: f64,
    /// Split penalty `gamma >= 0`: a split must lower a row's loss by more than
    /// `2 * gamma / n` of the leaf's gradient variance (default `1.0`).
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
    /// Minimum accumulated labeled weight per target before predicting (`>= 0`;
    /// default `0.0`).
    pub min_weight: f64,
    /// Per-group packed state cap in bytes (`None` = 256 KiB; at most the run's max_total_bytes).
    pub max_state_bytes: Option<u64>,
}

impl Default for SgtRegressorCfg {
    fn default() -> Self {
        Self {
            n_features: 1,
            n_targets: 1,
            delta: 1e-7,
            grace_period: 200.0,
            init_pred: None,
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

impl SgtRegressorCfg {
    /// Active per-group cap in bytes (`DEFAULT_STATE_BYTES` when unset).
    #[inline]
    pub fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(DEFAULT_STATE_BYTES)
    }

    fn fixed_overhead_bytes(&self) -> u64 {
        SGT_REG_HEADER_BYTES
            .saturating_add(SGT_REG_TARGET_FIXED_BYTES.saturating_mul(self.n_targets as u64))
    }

    /// Minimum bytes needed for one active root leaf per target.
    pub fn min_state_bytes(&self) -> u64 {
        let per_tree = sgt_tree_struct_bytes(self.n_features, 1, 0, false)
            .saturating_add(sgt_obs_reserve(self.n_features, self.max_bins, false));
        self.fixed_overhead_bytes()
            .saturating_add(per_tree.saturating_mul(self.n_targets as u64))
    }

    #[inline]
    fn per_tree_budget(&self) -> u64 {
        self.cap().saturating_sub(self.fixed_overhead_bytes()) / (self.n_targets as u64)
    }

    #[inline]
    fn tree_params(&self) -> SgtTreeParams {
        SgtTreeParams {
            n_features: self.n_features,
            delta: self.delta,
            grace_period: self.grace_period,
            init_pred: self.init_pred,
            loss: SgtLoss::Squared,
            max_depth: self.max_depth.unwrap_or(DEFAULT_MAX_DEPTH),
            lambda_value: self.lambda_value,
            gamma: self.gamma,
            radius: self.radius,
            std_prop: self.std_prop,
            max_bins: self.max_bins,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let k_name = "sgt_regressor";
        let mut no = crate::Refusals::new();
        if self.n_targets == 0 {
            no.refuse(format!(
                "{k_name}: the model needs at least one target, but it has none. Name at least \
                 one column in targets."
            ));
        }
        let min_b = if self.n_features > 0 && self.n_targets > 0 && self.max_bins >= 2 {
            self.min_state_bytes()
        } else {
            0
        };
        validate_sgt_common(
            k_name,
            self.n_features,
            self.delta,
            self.grace_period,
            self.init_pred,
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct SgtRegTarget {
    labeled_weight: f64,
    tree: SgtTree,
}

/// Stochastic Gradient Tree online regressor (Gouk, Pfahringer and Frank 2019).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SgtRegressor {
    cfg: SgtRegressorCfg,
    w_sum: f64,
    targets: Vec<SgtRegTarget>,
}

impl SgtRegressor {
    pub fn new(cfg: SgtRegressorCfg) -> Result<Self, String> {
        cfg.validate()?;
        let p = cfg.tree_params();
        let targets = (0..cfg.n_targets)
            .map(|_| SgtRegTarget {
                labeled_weight: 0.0,
                tree: SgtTree::new(p),
            })
            .collect();
        Ok(Self {
            cfg,
            w_sum: 0.0,
            targets,
        })
    }

    pub fn cfg(&self) -> &SgtRegressorCfg {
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

    pub fn total_leaves(&self) -> usize {
        self.targets.iter().map(|t| t.tree.n_leaves()).sum()
    }

    pub fn total_branches(&self) -> usize {
        self.targets.iter().map(|t| t.tree.n_branches()).sum()
    }

    pub fn n_splits(&self) -> u64 {
        self.targets.iter().map(|t| t.tree.n_splits()).sum()
    }

    pub fn n_node_updates(&self) -> u64 {
        self.targets.iter().map(|t| t.tree.n_node_updates()).sum()
    }

    pub fn active_leaves(&self) -> usize {
        self.targets.iter().map(|t| t.tree.active_leaves()).sum()
    }

    /// Current packed state bytes across all target trees and active QO bins.
    pub fn state_bytes(&self) -> u64 {
        let tb = self.targets.iter().fold(0u64, |acc, t| {
            acc.saturating_add(t.tree.state_bytes(self.cfg.tree_params()))
        });
        self.cfg.fixed_overhead_bytes().saturating_add(tb)
    }

    /// Worst-case packed bytes with every active leaf's QO bins filled to
    /// `max_bins` (`<= cfg.cap()`).
    pub fn reserved_bytes(&self) -> u64 {
        let tb = self.targets.iter().fold(0u64, |acc, t| {
            acc.saturating_add(t.tree.reserved_bytes(self.cfg.tree_params()))
        });
        self.cfg.fixed_overhead_bytes().saturating_add(tb)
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
                "sgt_regressor",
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
        for target in &mut self.targets {
            target.tree.enforce_cap(p, budget);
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
        let p = self.cfg.tree_params();
        if !self
            .targets
            .iter()
            .all(|t| t.labeled_weight.is_finite() && t.labeled_weight >= 0.0 && t.tree.has_shape(p))
        {
            return false;
        }
        self.reserved_bytes() <= self.cfg.cap()
    }

    /// Validate configuration and structural soundness of a deserialized state.
    pub fn validate_restored(self) -> Result<Self, StateError> {
        crate::model::check_cfg("sgt_regressor", self.cfg.validate())?;
        if !self.sound() {
            return Err(crate::model::damaged(
                "sgt_regressor",
                "its tree state has the wrong shape",
            ));
        }
        Ok(self)
    }

    fn score_into(&self, x: &[f64], out: &mut Step) {
        out.n_eff = self.w_sum;
        out.extra = None;
        out.withheld = Reason::None;
        out.target_n_eff.clear();
        out.pred.clear();
        out.pred.reserve(self.targets.len());

        let p = self.cfg.tree_params();
        let mut any_unseen = false;
        for target in &self.targets {
            out.target_n_eff.push(target.labeled_weight);
            if target.labeled_weight <= 0.0 {
                any_unseen = true;
                out.pred.push(f64::NAN);
            } else if target.labeled_weight < self.cfg.min_weight {
                out.pred.push(f64::NAN);
            } else {
                out.pred.push(target.tree.predict_raw(x, p));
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
        out.extra = None;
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

    /// Out-of-sample prediction followed by squared-error gradient/Hessian
    /// updates (`g = y_hat - y, h = 1`) for every finite target present on this
    /// row.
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

        let budget = self.cfg.per_tree_budget();
        let p = self.cfg.tree_params();
        for (ti, target) in self.targets.iter_mut().enumerate() {
            let Some(yv) = y[ti] else {
                continue;
            };
            if !usable(yv) {
                continue;
            }
            target.labeled_weight += weight;
            target.tree.update_squared(x, yv, weight, p, budget);
        }
    }
}

impl OnlineModel for SgtRegressor {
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
        SgtRegressor::predict_into(self, x, d_clock, &mut out);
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
        SgtRegressor::target_n_eff_into(self, out)
    }

    /// The run's cap: the trees give up their leaves' bins to fit under a
    /// smaller one ([`SgtRegressor::try_set_state_cap`]). A cap their structure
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
        State::new(ModelState::SgtRegressor(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::SgtRegressor(m) => (**m).clone().validate_restored(),
            other => Err(StateError::WrongModel {
                expected: "sgt_regressor",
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
mod tests {
    use super::*;
    use crate::model::INPUT_BOUND;

    #[test]
    fn predict_matches_step_and_zero_weight_is_bit_identical() {
        let cfg = SgtRegressorCfg {
            n_features: 3,
            n_targets: 2,
            grace_period: 30.0,
            delta: 0.01,
            gamma: 0.5,
            ..Default::default()
        };
        let mut a = SgtRegressor::new(cfg.clone()).unwrap();
        let mut b = SgtRegressor::new(cfg).unwrap();
        let mut s = 0xabcd_ef01_u64;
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
            let y0 = Some(if x[0] > 0.0 { 2.0 } else { -2.0 });
            let y1 = if i % 4 == 0 {
                None
            } else {
                Some(if x[1] > 0.0 { 1.0 } else { -1.0 })
            };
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
    fn constant_feature_and_noiseless_target_converge_without_stall() {
        // Fixes river StaticQuantizer ZeroDivisionError on constant features and
        // zero-variance F-test stall on noiseless constant targets.
        let cfg = SgtRegressorCfg {
            n_features: 2,
            n_targets: 1,
            grace_period: 20.0,
            delta: 0.01,
            lambda_value: 0.1,
            gamma: 1.0,
            ..Default::default()
        };
        // Left out, `init_pred` has the root predict its rows' mean, which has
        // no step to take; set, the leaf steps to the target.
        for (init_pred, steps) in [(None, 0), (Some(0.0), 4)] {
            let mut m = SgtRegressor::new(SgtRegressorCfg {
                init_pred,
                ..cfg.clone()
            })
            .unwrap();
            for _ in 0..80 {
                m.step(&[3.0, 3.0], &[Some(5.0)], 1.0, 1.0);
            }
            let pred = m.predict(&[3.0, 3.0], 1.0).pred[0];
            assert!(
                (pred - 5.0).abs() < 1e-3,
                "expected convergence to 5.0 on noiseless constant target, got {pred}"
            );
            assert_eq!(m.n_node_updates(), steps);
            assert_eq!(m.n_splits(), 0);
        }
    }

    #[test]
    fn roundtrip_corruption_and_extreme_inputs() {
        let cfg = SgtRegressorCfg {
            n_features: 3,
            n_targets: 1,
            grace_period: 25.0,
            delta: 0.01,
            gamma: 0.5,
            ..Default::default()
        };
        let mut m = SgtRegressor::new(cfg).unwrap();
        let mut s = 0x2222_u64;
        let mut next_u = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for _ in 0..200 {
            let x = [next_u() * 2.0 - 1.0, next_u() * 2.0 - 1.0, 0.0];
            let y = if x[0] > 0.0 { 3.0 } else { -3.0 };
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        assert!(m.n_splits() > 0);
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let mut restored = rmp_serde::from_slice::<SgtRegressor>(&bytes)
            .unwrap()
            .validate_restored()
            .unwrap();
        assert_eq!(m, restored);
        assert!(restored.sound());
        assert_eq!(
            m.step(&[0.5, -0.5, 0.0], &[Some(3.0)], 1.0, 1.0),
            restored.step(&[0.5, -0.5, 0.0], &[Some(3.0)], 1.0, 1.0)
        );

        let mut bad = restored.clone();
        bad.targets[0].labeled_weight = f64::NAN;
        assert!(!bad.sound());
        let bad_bytes = rmp_serde::to_vec_named(&bad).unwrap();
        assert!(
            rmp_serde::from_slice::<SgtRegressor>(&bad_bytes)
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
    fn tight_memory_cap_holds_under_growth_and_shrink() {
        let base = SgtRegressorCfg {
            n_features: 4,
            n_targets: 2,
            grace_period: 15.0,
            delta: 0.05,
            gamma: 0.05,
            max_bins: 16,
            ..Default::default()
        };
        let min_b = base.min_state_bytes();
        let mut too_small = base.clone();
        too_small.max_state_bytes = Some(min_b.saturating_sub(1));
        assert!(SgtRegressor::new(too_small).is_err());

        let tight_cap = min_b + 8_192;
        let mut cfg = base;
        cfg.max_state_bytes = Some(tight_cap);
        let mut m = SgtRegressor::new(cfg).unwrap();

        let mut s = 0x5370_BEEF_u64;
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
            let y0 = if x[0] > 0.0 { 3.0 } else { -3.0 } + if x[1] > 0.0 { 1.5 } else { -1.5 };
            let y1 = if x[2] > 0.0 { 2.0 } else { -2.0 } + if x[3] > 0.0 { 1.0 } else { -1.0 };
            m.step(&x, &[Some(y0), Some(y1)], 1.0, 1.0);
            assert!(m.state_bytes() <= m.reserved_bytes());
            assert!(m.reserved_bytes() <= tight_cap);
        }
        assert!(m.n_splits() > 0);
        assert!(m.sound());

        m.try_set_state_cap(Some(min_b)).unwrap();
        assert!(m.state_bytes() <= m.reserved_bytes());
        assert!(m.reserved_bytes() <= min_b);
        assert!(m.sound());
    }
}

#[cfg(test)]
#[path = "regressor_dk_tests.rs"]
mod dk_tests;
#[cfg(test)]
mod wrapper_tests;
