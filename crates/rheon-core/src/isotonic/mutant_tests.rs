//! Costs and edges of `Isotonic` that no output shows (the survivors of a
//! mutation sweep, 2026-12-24).

use super::*;
use crate::Stamp;
use crate::model::{OnlineModel, Step};

/// A row's weights are the read's own, so a step makes no trimmed copy of
/// the model to read them from the state before the row, even where the
/// handed stamp has left rows behind.
#[test]
fn a_step_past_the_window_makes_no_trimmed_copy() {
    let c = IsotonicCfg {
        n_targets: 1,
        increasing: true,
        y_min: None,
        y_max: None,
        out_of_bounds: OutOfBounds::Clip,
        min_weight: 0.0,
        window_rows: None,
        window_clock: Some(5.0),
        closed: WindowClosed::Right,
        decay: Decay::Halflife(f64::INFINITY),
        max_state_bytes: None,
    };
    let mut m = Isotonic::new(c).unwrap();
    let mut out = Step::default();
    for t in 0..4 {
        m.stamp_next(Stamp::from(f64::from(t)));
        m.step_into(&[f64::from(t)], &[Some(f64::from(t))], 1.0, 1.0, &mut out);
    }
    let count = || TRIMMED_COPIES.with(std::cell::Cell::get);
    let before = count();
    m.stamp_next(Stamp::from(100.0));
    m.step_into(&[4.0], &[Some(4.0)], 97.0, 1.0, &mut out);
    assert_eq!(out.n_eff, 0.0, "every earlier row had left");
    assert_eq!(count(), before, "a step read the model through a copy");
}
