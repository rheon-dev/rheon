//! `KnnClassifier`: the class shares of the `k` nearest labeled neighbors
//! in the window ([`super`]'s equations). Its outputs are the class, then
//! each class's share, as the other classifiers write them.

use serde::{Deserialize, Serialize};

use super::KnnCfg;
use super::window::{KnnWindow, Scratch, View};
use crate::model::{ModelState, OnlineModel, Reason, State, StateError, Step, check_schema};

const KIND: &str = "knn_classifier";

/// The settings of a [`KnnClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnnClassifierCfg {
    pub knn: KnnCfg,
    /// The classes the label takes, as indices `0..n_classes` (`>= 2`).
    pub n_classes: usize,
}

impl Default for KnnClassifierCfg {
    fn default() -> Self {
        Self {
            knn: KnnCfg::default(),
            n_classes: 2,
        }
    }
}

impl KnnClassifierCfg {
    pub fn validate(&self) -> Result<(), String> {
        if self.n_classes < 2 {
            return Err(format!(
                "{KIND}: it needs at least 2 classes, but it has {}. List every class the \
                 label column holds.",
                self.n_classes
            ));
        }
        self.knn.validate(KIND, 1)
    }
}

/// k nearest neighbors classification over a window (the module's
/// equations).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnnClassifier {
    pub(super) cfg: KnnClassifierCfg,
    win: KnnWindow,
}

impl KnnClassifier {
    pub fn new(cfg: KnnClassifierCfg) -> Result<Self, String> {
        cfg.validate()?;
        Ok(Self {
            win: KnnWindow::new(1),
            cfg,
        })
    }

    pub fn cfg(&self) -> &KnnClassifierCfg {
        &self.cfg
    }

    /// The window's weight at the handed stamp: `n_eff`.
    pub fn n_eff(&self) -> f64 {
        self.win.weights_handed(&self.cfg.knn, &mut Vec::new())
    }

    /// The weight of the window's labeled rows.
    pub fn labeled_weight(&self) -> f64 {
        self.win.target_weight(0)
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

    /// The row's label as a class index, `None` where absent or no class.
    fn label(&self, y: &[Option<f64>]) -> Option<usize> {
        let v = y.first().copied().flatten()?;
        if v.is_nan() || v < 0.0 || v.fract() != 0.0 || v >= self.cfg.n_classes as f64 {
            return None;
        }
        Some(v as usize)
    }

    /// The class and each class's share at `x` from the window `v`, gated
    /// on `floor`.
    fn read(
        cfg: &KnnClassifierCfg,
        win: &KnnWindow,
        v: View,
        x: &[f64],
        floor: f64,
        s: &mut Scratch,
        out: &mut Step,
    ) {
        let (knn, nc) = (&cfg.knn, cfg.n_classes);
        out.pred.clear();
        out.pred.resize(1 + nc, f64::NAN);
        out.n_eff = v.w_sum;
        out.extra = None;
        if out.target_n_eff[0] < floor {
            return;
        }
        if win.len() <= v.from || {
            win.search(knn, x, v.from, s);
            !win.select(knn, 0, v.from, s)
        } {
            out.withhold(Reason::WarmRows);
            return;
        }
        if !win.neighbor_weights(knn, s) {
            out.withhold(Reason::NotIdentified);
            return;
        }
        for p in &mut out.pred[1..] {
            *p = 0.0;
        }
        let mut sum = 0.0;
        for (&a, &(_, i)) in s.a.iter().zip(&s.cand[..knn.n_neighbors]) {
            out.pred[1 + win.y(i as usize, 0) as usize] += a;
            sum += a;
        }
        let mut best = 0;
        for c in 0..nc {
            out.pred[1 + c] /= sum;
            if out.pred[1 + c] > out.pred[1 + best] {
                best = c;
            }
        }
        out.pred[0] = best as f64;
    }

    /// [`OnlineModel::predict`] for a row whose place on the clock the
    /// caller knows, `stamp`.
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

impl OnlineModel for KnnClassifier {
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
        let label = [self.label(y).map_or(f64::NAN, |c| c as f64)];
        let cfg = &self.cfg;
        let floor = cfg.knn.min_weight;
        self.win.step(
            &cfg.knn,
            x,
            &label,
            d_clock,
            weight,
            out,
            |win, v, s, out| Self::read(cfg, win, v, x, floor, s, out),
        );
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
        knn.window_rows.is_none().then(|| knn.row_bytes(1))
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

    #[inline]
    fn row_writes_weights(&self) -> bool {
        true
    }

    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        self.win.weights_handed(&self.cfg.knn, out);
        true
    }

    fn state(&self) -> State {
        State::new(ModelState::KnnClassifier(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::KnnClassifier(m) => {
                let mut m = (**m).clone();
                crate::model::check_cfg(KIND, m.cfg.validate())?;
                let nc = m.cfg.n_classes as f64;
                if !m.win.restore_shape(&m.cfg.knn, 1)
                    || !m
                        .win
                        .ys()
                        .all(|v| v.is_nan() || (v >= 0.0 && v.fract() == 0.0 && v < nc))
                {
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
        1
    }

    fn n_features(&self) -> usize {
        self.cfg.knn.n_features
    }

    fn n_outputs(&self) -> usize {
        1 + self.cfg.n_classes
    }
}

#[cfg(test)]
#[path = "classifier_mutant_tests.rs"]
mod mutant_tests;
