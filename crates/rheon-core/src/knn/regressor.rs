//! `KnnRegressor`: each target's estimate from its `k` nearest neighbors
//! in the window ([`super`]'s equations).

use serde::{Deserialize, Serialize};

use super::rbf::RbfCfg;
use super::window::{KnnWindow, Scratch, View};
use super::{KnnCfg, KnnMetric, KnnWeights};
use crate::model::{ModelState, OnlineModel, Reason, State, StateError, Step, check_schema};

const KIND: &str = "knn_regressor";

/// How the neighbors' targets make the estimate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KnnAggregation {
    /// Their weighted mean.
    Mean,
    /// The radial basis interpolant through them, read at the row.
    Rbf(RbfCfg),
}

/// The settings of a [`KnnRegressor`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnnRegressorCfg {
    pub knn: KnnCfg,
    /// One estimate per target column.
    pub n_targets: usize,
    pub aggregation: KnnAggregation,
}

impl Default for KnnRegressorCfg {
    fn default() -> Self {
        Self {
            knn: KnnCfg::default(),
            n_targets: 1,
            aggregation: KnnAggregation::Mean,
        }
    }
}

impl KnnRegressorCfg {
    pub fn validate(&self) -> Result<(), String> {
        if self.n_targets == 0 {
            return Err(format!(
                "{KIND}: it needs at least one target, a column it estimates from the \
                 neighbors' values. Name the column in targets."
            ));
        }
        self.knn.validate(KIND, self.n_targets)?;
        if let KnnAggregation::Rbf(rbf) = &self.aggregation {
            if self.knn.weights == KnnWeights::Distance {
                return Err(format!(
                    "{KIND}: weights = \"distance\" weighs a mean, and aggregation = \"rbf\" \
                     interpolates through the neighbors instead. Leave weights out under \
                     aggregation = \"rbf\"."
                ));
            }
            if self.knn.metric != KnnMetric::Euclidean {
                return Err(format!(
                    "{KIND}: aggregation = \"rbf\" is radial, in Euclidean distance, so its \
                     neighbors are the Euclidean nearest. Leave metric out under aggregation \
                     = \"rbf\"."
                ));
            }
            rbf.validate(self.knn.n_features, self.knn.n_neighbors, self.knn.cap())?;
        }
        Ok(())
    }
}

/// k nearest neighbors regression over a window (the module's equations).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnnRegressor {
    pub(super) cfg: KnnRegressorCfg,
    win: KnnWindow,
}

impl KnnRegressor {
    pub fn new(cfg: KnnRegressorCfg) -> Result<Self, String> {
        cfg.validate()?;
        Ok(Self {
            win: KnnWindow::new(cfg.n_targets),
            cfg,
        })
    }

    pub fn cfg(&self) -> &KnnRegressorCfg {
        &self.cfg
    }

    /// The window's weight (the window at the handed stamp, where rows have
    /// left it by then): `n_eff`.
    pub fn n_eff(&self) -> f64 {
        self.win.weights_handed(&self.cfg.knn, &mut Vec::new())
    }

    /// Target `j`'s weight over the window's rows it is present on.
    pub fn target_weight(&self, j: usize) -> f64 {
        self.win.target_weight(j)
    }

    /// The rows the window holds now.
    pub fn window_len(&self) -> usize {
        self.win.len()
    }

    /// The stamp of the last row a clock window was handed.
    pub fn last_stamp(&self) -> Option<crate::Stamp> {
        self.win.last_stamp()
    }

    /// The bytes the state holds now.
    pub fn bytes(&self) -> u64 {
        self.win.bytes(&self.cfg.knn)
    }

    /// Each target's estimate at `x` from the window `v`, gated on `floor`.
    fn read(
        cfg: &KnnRegressorCfg,
        win: &KnnWindow,
        v: View,
        x: &[f64],
        floor: f64,
        s: &mut Scratch,
        out: &mut Step,
    ) {
        let knn = &cfg.knn;
        out.pred.clear();
        out.n_eff = v.w_sum;
        out.extra = None;
        let searched = win.len() > v.from;
        if searched {
            win.search(knn, x, v.from, s);
        }
        for j in 0..cfg.n_targets {
            if out.target_n_eff[j] < floor {
                out.pred.push(f64::NAN);
                continue;
            }
            if !searched || !win.select(knn, j, v.from, s) {
                out.pred.push(f64::NAN);
                out.withhold(Reason::WarmRows);
                continue;
            }
            if !win.neighbor_weights(knn, s) {
                out.pred.push(f64::NAN);
                out.withhold(Reason::NotIdentified);
                continue;
            }
            let k = knn.n_neighbors;
            let est = match &cfg.aggregation {
                KnnAggregation::Mean => {
                    let (mut num, mut den) = (0.0, 0.0);
                    for (&a, &(_, i)) in s.a.iter().zip(&s.cand[..k]) {
                        num += a * win.y(i as usize, j);
                        den += a;
                    }
                    Some(num / den)
                }
                KnnAggregation::Rbf(rbf) => Self::rbf(knn, rbf, win, x, j, s),
            };
            match est {
                Some(e) => out.pred.push(e),
                None => {
                    out.pred.push(f64::NAN);
                    out.withhold(Reason::NotIdentified);
                }
            }
        }
    }

    /// Target `j`'s neighbor-only RBF read at `x`.
    fn rbf(
        knn: &KnnCfg,
        rbf: &RbfCfg,
        win: &KnnWindow,
        x: &[f64],
        j: usize,
        s: &mut Scratch,
    ) -> Option<f64> {
        let (p, k) = (knn.n_features, knn.n_neighbors);
        let Scratch {
            s: sc,
            inv,
            cand,
            a,
            rbf: w,
            ..
        } = s;
        let scaled = |v: f64, d: usize| {
            if inv[d].is_finite() {
                v * inv[d]
            } else {
                v / sc[d]
            }
        };
        w.z.clear();
        w.y.clear();
        for &(_, i) in &cand[..k] {
            for (d, v) in win.row(knn, i as usize).enumerate() {
                w.z.push(scaled(v, d));
            }
            w.y.push(win.y(i as usize, j));
        }
        w.zq.clear();
        w.zq.extend(x.iter().take(p).enumerate().map(|(d, &v)| scaled(v, d)));
        // The smoothing of each neighbor over its weight relative to their
        // mean: a weighted ridge, unmoved by the weights' scale.
        let mean = a.iter().sum::<f64>() / k as f64;
        w.lambda.clear();
        w.lambda.extend(a.iter().map(|a| rbf.smoothing * mean / a));
        rbf.powers(p, &mut w.powers);
        w.interpolate(rbf, p)
    }

    /// [`OnlineModel::predict`] for a row whose place on the clock the
    /// caller knows, `stamp`, as [`OnlineModel::stamp_next`] hands a step's.
    pub fn predict_at(&self, x: &[f64], d_clock: f64, stamp: crate::Stamp) -> Step {
        self.predict_with_floor_at(x, d_clock, stamp, self.cfg.knn.min_weight)
    }

    /// [`OnlineModel::predict_with_floor`] at `stamp`.
    pub fn predict_with_floor_at(
        &self,
        x: &[f64],
        d_clock: f64,
        stamp: crate::Stamp,
        floor: f64,
    ) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let mut out = Step::default();
        self.read_ahead(stamp, x, floor, &mut out);
        out
    }

    fn read_ahead(&self, key: crate::Stamp, x: &[f64], floor: f64, out: &mut Step) {
        super::window::with_scratch(|s| {
            let mut tw = std::mem::take(&mut out.target_n_eff);
            let v = self.win.cut_at(&self.cfg.knn, key, &mut tw, s);
            out.target_n_eff = tw;
            Self::read(&self.cfg, &self.win, v, x, floor, s, out);
        });
    }
}

impl OnlineModel for KnnRegressor {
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
        let t = self.cfg.n_targets;
        let mut ys = [f64::NAN; 8];
        let mut heap;
        let ys: &mut [f64] = if t <= 8 {
            &mut ys[..t]
        } else {
            heap = vec![f64::NAN; t];
            &mut heap
        };
        for (v, yj) in ys.iter_mut().zip(y) {
            *v = yj.unwrap_or(f64::NAN);
        }
        let cfg = &self.cfg;
        let floor = cfg.knn.min_weight;
        self.win
            .step(&cfg.knn, x, ys, d_clock, weight, out, |win, v, s, out| {
                Self::read(cfg, win, v, x, floor, s, out)
            });
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let mut out = Step::default();
        self.read_ahead(self.win.peek(d_clock), x, self.cfg.knn.min_weight, &mut out);
        out
    }

    fn predict_with_floor(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        floor: f64,
    ) -> Step {
        let floor = std::mem::replace(&mut self.cfg.knn.min_weight, floor);
        let out = OnlineModel::predict_with(self, x, y, d_clock);
        self.cfg.knn.min_weight = floor;
        out
    }

    fn stamp_next(&mut self, stamp: crate::Stamp) {
        self.win.stamp_next(&self.cfg.knn, stamp);
    }

    fn take_state_warning(&mut self) -> Option<(u64, u64)> {
        self.win.take_warning().map(|b| (b, self.cfg.knn.cap()))
    }

    fn state_over_cap(&self) -> Option<(u64, u64)> {
        self.win.over().map(|b| (b, self.cfg.knn.cap()))
    }

    fn state_warned(&self) -> bool {
        self.win.warned()
    }

    fn mark_state_warned(&mut self) {
        self.win.mark_warned();
    }

    fn set_state_cap(&mut self, cap: Option<u64>) {
        self.cfg.knn.max_state_bytes = cap;
    }

    fn held_state(&self) -> Option<(u64, u64)> {
        let knn = &self.cfg.knn;
        knn.window_rows
            .is_none()
            .then(|| (self.win.bytes(knn), knn.cap()))
    }

    fn state_row_bytes(&self) -> Option<u64> {
        let knn = &self.cfg.knn;
        knn.window_rows
            .is_none()
            .then(|| knn.row_bytes(self.cfg.n_targets))
    }

    fn state_clock_span(&self) -> Option<crate::ClockSpanBound> {
        let knn = &self.cfg.knn;
        knn.window_clock.map(|span| crate::ClockSpanBound {
            span,
            span_ns: None,
            inclusive: knn.closed == crate::WindowClosed::Both,
            clears_on_gap: false,
        })
    }

    /// Every path of a row writes the weights its read gated on.
    #[inline]
    fn row_writes_weights(&self) -> bool {
        true
    }

    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        self.win.weights_handed(&self.cfg.knn, out);
        true
    }

    fn state(&self) -> State {
        State::new(ModelState::KnnRegressor(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::KnnRegressor(m) => {
                let mut m = (**m).clone();
                crate::model::check_cfg(KIND, m.cfg.validate())?;
                if !m.win.restore_shape(&m.cfg.knn, m.cfg.n_targets) {
                    return Err(crate::model::damaged(KIND, "its rows have the wrong shape"));
                }
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: KIND,
                found: other.kind(),
            }),
        }
    }

    fn n_targets(&self) -> usize {
        self.cfg.n_targets
    }

    fn n_features(&self) -> usize {
        self.cfg.knn.n_features
    }
}

#[cfg(test)]
#[path = "regressor_mutant_tests.rs"]
mod mutant_tests;
