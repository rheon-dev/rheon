//! What `OnlineModel` gives a model that implements only what it must: each
//! default as its documentation states it, and what the provided methods wrap
//! round the model's own.

use super::*;
use crate::{CutKey, EwCov, Stamp};

/// A model of one target that keeps a weight per target and names what it was
/// asked to do.
#[derive(Debug, Clone, Default)]
struct Plain {
    /// The weights the target's vectors are filled with.
    target: Vec<f64>,
    kish: Vec<f64>,
    waits: Reason,
    row_reason: Reason,
    nan: bool,
    stamps: std::cell::RefCell<Vec<(Stamp, bool)>>,
}

impl OnlineModel for Plain {
    fn step_row_into(&mut self, x: &[f64], _: &[Option<f64>], d: f64, _: f64, out: &mut Step) {
        let read = self.predict(x, d);
        out.pred = read.pred;
        out.n_eff = read.n_eff;
        out.withheld = self.row_reason;
    }
    fn predict(&self, x: &[f64], d: f64) -> Step {
        let p = if self.nan {
            f64::NAN
        } else {
            x.iter().sum::<f64>() + d
        };
        Step {
            pred: vec![p],
            n_eff: 3.0,
            ..Default::default()
        }
    }
    fn state(&self) -> State {
        State::new(ModelState::EwCov(Box::new(EwCov::new(1))))
    }
    fn restore(_: &State) -> Result<Self, StateError> {
        Err(StateError::Invalid("a test model keeps no state".into()))
    }
    fn n_targets(&self) -> usize {
        1
    }
    fn n_features(&self) -> usize {
        1
    }
    fn own_reason(&self) -> Reason {
        self.waits
    }
    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        out.extend_from_slice(&self.target);
        !self.target.is_empty()
    }
    fn target_kish_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        out.extend_from_slice(&self.kish);
        !self.kish.is_empty()
    }
    fn stamp_next(&mut self, stamp: Stamp) {
        self.stamps.get_mut().push((stamp, false));
    }
    fn stamp_next_on_rows(&mut self, stamp: Stamp) {
        self.stamps.get_mut().push((stamp, true));
    }
    fn read_copy_at(&self, _: Stamp) -> Option<Self> {
        self.nan.then(|| self.clone())
    }
    fn read_key_at(&self, _: Stamp) -> Option<CutKey> {
        self.nan.then_some(CutKey::UNMOVED)
    }
}

/// A model that says nothing of itself, for the defaults it does not override.
struct Bare;

impl OnlineModel for Bare {
    fn step_row_into(&mut self, _: &[f64], _: &[Option<f64>], _: f64, _: f64, out: &mut Step) {
        out.pred = vec![1.0];
    }
    fn predict(&self, _: &[f64], _: f64) -> Step {
        Step {
            pred: vec![2.0],
            ..Default::default()
        }
    }
    fn state(&self) -> State {
        State::new(ModelState::EwCov(Box::new(EwCov::new(1))))
    }
    fn restore(_: &State) -> Result<Self, StateError> {
        Err(StateError::Invalid("a test model keeps no state".into()))
    }
    fn n_targets(&self) -> usize {
        1
    }
    fn n_features(&self) -> usize {
        0
    }
}

#[test]
fn a_step_is_the_models_row_with_the_reasons_and_weights_round_it() {
    let mut m = Plain {
        target: vec![5.0, 3.0],
        ..Default::default()
    };
    let step = m.step(&[1.0, 2.0], &[Some(0.0)], 0.5, 1.0);
    assert_eq!(step.pred, [3.5]);
    assert_eq!(step.n_eff, 3.0);
    assert_eq!(step.target_n_eff, [5.0, 3.0]);
    assert_eq!(step.withheld, Reason::None);
    // Where every target's weight is the shared one, the step carries none.
    m.target = vec![3.0, 3.0];
    assert!(m.step(&[1.0], &[None], 0.0, 1.0).target_n_eff.is_empty());
    // The model's wait stands over the row's own reason; without one, the
    // row's reason stands.
    m.row_reason = Reason::IllConditioned;
    assert_eq!(
        m.step(&[1.0], &[None], 0.0, 1.0).withheld,
        Reason::IllConditioned
    );
    m.waits = Reason::WarmRows;
    assert_eq!(m.step(&[1.0], &[None], 0.0, 1.0).withheld, Reason::WarmRows);
}

/// The step hands the weight vectors back to the thread, so a row reuses the
/// buffers of the row before and makes none anew.
#[test]
fn the_weight_vectors_are_kept_across_steps() {
    let mut m = Plain {
        target: vec![3.0, 3.0],
        kish: vec![3.0, 3.0],
        ..Default::default()
    };
    let kept = |cell: &'static std::thread::LocalKey<std::cell::Cell<Vec<f64>>>| {
        let v = cell.take();
        let at = (v.as_ptr(), v.capacity());
        cell.set(v);
        at
    };
    m.step(&[1.0], &[None], 0.0, 1.0);
    let first = (kept(&STEP_WEIGHTS), kept(&STEP_KISH));
    assert!(first.0.1 >= 2 && first.1.1 >= 2, "{first:?}");
    for _ in 0..3 {
        m.step(&[1.0], &[None], 0.0, 1.0);
        assert_eq!((kept(&STEP_WEIGHTS), kept(&STEP_KISH)), first);
    }
}

#[test]
fn a_read_without_the_step_reports_why_it_withholds() {
    let mut m = Plain {
        target: vec![5.0],
        kish: vec![4.0],
        ..Default::default()
    };
    let read = m.predict_reported(&[1.0], &[None], 1.0);
    assert_eq!(read.pred, [2.0]);
    assert_eq!(read.withheld, Reason::None);
    assert_eq!(read.target_n_eff, [5.0]);
    assert_eq!(read.target_kish, [4.0]);
    m.waits = Reason::WarmRows;
    let read = m.predict_reported(&[1.0], &[None], 1.0);
    assert_eq!((read.pred, read.withheld), (vec![2.0], Reason::WarmRows));
    // A read that gives its own reason keeps it while the model waits for
    // none.
    let mut s = Step {
        withheld: Reason::IllConditioned,
        ..Default::default()
    };
    m.waits = Reason::None;
    m.report_read(&mut s);
    assert_eq!(s.withheld, Reason::IllConditioned);
}

#[test]
fn a_shared_weight_is_named_once_and_a_reason_first_named_stands() {
    let mut s = Step {
        n_eff: 2.0,
        target_n_eff: vec![2.0, 1.0],
        ..Default::default()
    };
    s.share_weights();
    assert_eq!(s.target_n_eff, [2.0, 1.0]);
    assert_eq!((s.target_weight(0), s.target_weight(1)), (2.0, 1.0));
    assert_eq!(s.target_weight(2), 2.0);
    s.target_n_eff = vec![2.0, 2.0];
    s.share_weights();
    assert!(s.target_n_eff.is_empty());

    s.pred = vec![1.0];
    s.withhold_nan(Reason::IllConditioned);
    assert_eq!(s.withheld, Reason::None, "no slot is null");
    s.pred = vec![1.0, f64::NAN];
    s.withhold_nan(Reason::IllConditioned);
    assert_eq!(s.withheld, Reason::IllConditioned);
    s.withhold_nan(Reason::WarmRows);
    s.withhold(Reason::WarmRows);
    assert_eq!(s.withheld, Reason::IllConditioned, "the first stands");
    s.withheld = Reason::None;
    s.withhold(Reason::WarmRows);
    assert_eq!(s.withheld, Reason::WarmRows);
}

#[test]
fn a_cached_read_is_reused_only_at_the_same_cut() {
    let stamp = Stamp::Ns(7);
    let m = Plain {
        nan: true,
        ..Default::default()
    };
    assert!(m.read_key_holds(stamp, &CutKey::UNMOVED));
    assert!(!m.read_key_holds(stamp, &CutKey::UNMOVED.with_lam(0.5)));
    assert!(m.read_copy_reusing(stamp, m.clone()).is_some());
    let none = Plain::default();
    assert!(!none.read_key_holds(stamp, &CutKey::UNMOVED));
    assert!(none.read_copy_reusing(stamp, none.clone()).is_none());
}

#[test]
fn a_stamp_given_with_a_read_is_given_as_without_it() {
    let stamp = Stamp::Ns(7);
    let mut m = Plain::default();
    let read = m.clone();
    m.stamp_next_taking(stamp, false, read.clone());
    m.stamp_next_taking(stamp, true, read);
    assert_eq!(m.stamps.into_inner(), [(stamp, false), (stamp, true)]);
}

/// A model that overrides none of them says nothing of windows, state, caps,
/// Kish sizes, inflation or supports, and its settled reads are its reads.
#[test]
fn a_model_that_overrides_nothing_reports_nothing() {
    let mut m = Bare;
    let mut out = Step::default();
    m.predict_settled_into(&[], &[], 0.0, &mut out);
    assert_eq!(out.pred, [2.0]);
    assert_eq!(m.predict_settled_with_floor(&[], &[], 0.0, 1.0).pred, [2.0]);
    let mut at = Step::default();
    m.predict_at_into(&[], &[], 0.0, None, &mut at);
    assert_eq!(at.pred, [2.0]);
    let mut v = Vec::new();
    assert!(!m.window_emptied());
    assert!(!m.state_warned());
    assert_eq!(m.held_state(), None);
    assert_eq!(m.unsolved_fit_bytes(), 0);
    assert_eq!(m.state_row_bytes(), None);
    assert!(m.state_clock_span().is_none());
    assert_eq!(m.window_bytes(), 0);
    assert!(!m.min_weight_kish());
    assert!(!m.target_kish_into(&mut v));
    assert!(!m.spread_inflation_into(&mut v));
    assert!(!m.row_gram_leverage_into(&[], 0.0, false, &mut v, &mut Vec::new(), &mut Vec::new()));
    assert!(!m.bread_penalty_into(0, 1.0, &mut v));
    assert!(m.support_kish().is_none());
    assert!(!m.smoothed_into(&mut crate::Smoothed::default()));
    let _ = &mut m;
}
