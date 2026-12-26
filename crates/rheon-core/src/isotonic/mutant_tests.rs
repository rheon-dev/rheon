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

/// Decayed isotonic weights must come from `Decay::portable_factor` (`libm`)
/// so PAV block merges (`<=`) and rebase thresholds cannot diverge across OSes.
#[test]
fn decayed_isotonic_matches_portable_factor_weights() {
    for decay in [Decay::Halflife(3.7), Decay::Lam(0.73)] {
        let c = IsotonicCfg {
            n_targets: 1,
            increasing: true,
            y_min: None,
            y_max: None,
            out_of_bounds: OutOfBounds::Clip,
            min_weight: 0.0,
            window_rows: None,
            window_clock: None,
            closed: WindowClosed::Right,
            decay,
            max_state_bytes: None,
        };
        let mut m = Isotonic::new(c).unwrap();
        let mut w_expected = 0.0_f64;
        let xs = [0.2, 0.5, 0.4, 0.9, 0.3, 0.7, 0.6];
        let ys = [1.0, 0.4, 0.8, 1.5, 0.9, 1.1, 0.7];
        for i in 0..xs.len() {
            let dt = if i == 0 { 0.0 } else { 1.3 };
            let step = m.step(&[xs[i]], &[Some(ys[i])], dt, 1.0);
            assert_eq!(step.n_eff.to_bits(), w_expected.to_bits(), "row {i}");
            w_expected = w_expected * decay.portable_factor(dt) + 1.0;
        }
        // Trigger a rebase past `REBASE_AT` (`2^128`) via a large clock step.
        let big = 600.0;
        m.step(&[0.8], &[Some(1.2)], big, 1.0);
        w_expected = w_expected * decay.portable_factor(big) + 1.0;
        assert_eq!(m.n_eff().to_bits(), w_expected.to_bits());
    }
}
