//! A learner that records what a wrapper hands it and answers what a test
//! set it to, so a wrapper's own arithmetic is read from the outside.

use std::cell::RefCell;

use super::EnsembleMember;
use crate::Step;

/// One update a wrapper gave a member.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Call {
    pub d_clock: f64,
    pub weight: f64,
    pub k: u64,
    pub y: Vec<Option<f64>>,
}

#[derive(Debug, Clone)]
pub(crate) struct Probe {
    pub n_features: usize,
    pub n_targets: usize,
    pub n_outputs: usize,
    /// What `member_predict_into` writes.
    pub pred: Vec<f64>,
    /// The two forecasts of a classifier (`2 C` numbers), if it has any.
    pub pair: Option<Vec<f64>>,
    /// Every update, oldest first.
    pub calls: Vec<Call>,
    /// The clock step of every prediction asked of it.
    pub predicted: RefCell<Vec<f64>>,
    /// The bytes it holds and reserves.
    pub bytes: u64,
    /// A cap below this is refused.
    pub least: u64,
    /// The last cap taken.
    pub cap: Option<u64>,
    pub sound: bool,
}

/// Equal but for the predictions asked of it, which leave no state.
impl PartialEq for Probe {
    fn eq(&self, o: &Self) -> bool {
        (self.n_features, self.n_targets, self.n_outputs)
            == (o.n_features, o.n_targets, o.n_outputs)
            && (&self.pred, &self.pair, &self.calls) == (&o.pred, &o.pair, &o.calls)
            && (self.bytes, self.least, self.cap, self.sound) == (o.bytes, o.least, o.cap, o.sound)
    }
}

impl Probe {
    /// A classifier of `n_classes`, reading `probs` as its probabilities.
    pub fn classifier(n_classes: usize, probs: &[f64]) -> Self {
        let mut pred = vec![0.0];
        pred.extend_from_slice(probs);
        Self {
            n_features: 2,
            n_targets: 1,
            n_outputs: 1 + n_classes,
            pred,
            pair: None,
            calls: Vec::new(),
            predicted: RefCell::new(Vec::new()),
            bytes: 100,
            least: 0,
            cap: None,
            sound: true,
        }
    }

    /// A regressor of `pred.len()` targets reading `pred`.
    pub fn regressor(pred: &[f64]) -> Self {
        let mut p = Self::classifier(2, &[0.5, 0.5]);
        p.n_targets = pred.len();
        p.n_outputs = pred.len();
        p.pred = pred.to_vec();
        p
    }
}

impl EnsembleMember for Probe {
    fn member_n_features(&self) -> usize {
        self.n_features
    }
    fn member_n_targets(&self) -> usize {
        self.n_targets
    }
    fn member_n_outputs(&self) -> usize {
        self.n_outputs
    }
    fn member_predict_into(&self, _x: &[f64], d_clock: f64, out: &mut Step) {
        // A field of the probe, not a thread-local scratch, so not one of
        // `crate::scratch`'s borrows.
        self.predicted.try_borrow_mut().unwrap().push(d_clock);
        out.pred.clear();
        out.pred.extend_from_slice(&self.pred);
    }
    fn member_predict_pair_into(
        &self,
        x: &[f64],
        d_clock: f64,
        out: &mut Step,
        pair: &mut [f64],
    ) -> bool {
        self.member_predict_into(x, d_clock, out);
        match &self.pair {
            Some(p) => {
                pair.copy_from_slice(p);
                true
            }
            None => false,
        }
    }
    fn member_step_into(
        &mut self,
        _x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        _out: &mut Step,
    ) {
        self.calls.push(Call {
            d_clock,
            weight,
            k: 1,
            y: y.to_vec(),
        });
    }
    fn member_step_repeated_into(
        &mut self,
        _x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        k: u64,
        _out: &mut Step,
    ) {
        self.calls.push(Call {
            d_clock,
            weight,
            k,
            y: y.to_vec(),
        });
    }
    fn member_set_state_cap(&mut self, cap: Option<u64>) -> Result<(), String> {
        // The refusal carries the refused cap, which is all a test reads.
        if let Some(c) = cap.filter(|&c| c < self.least) {
            return Err(c.to_string());
        }
        self.cap = cap;
        Ok(())
    }
    fn member_state_bytes(&self) -> u64 {
        self.bytes
    }
    fn member_sound(&self) -> bool {
        self.sound
    }
}
