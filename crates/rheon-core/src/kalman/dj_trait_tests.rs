//! What a caller reads of a `Kalman` through `OnlineModel` beside its rows:
//! its own wait, the Kish sizes its weights are held to, and the span
//! smoother's closed values, warning mark and bound (mutation testing of
//! the trait's forwarding).

use super::*;
use crate::{OnlineModel, Reason, Stamp};

fn cfg() -> KalmanCfg {
    KalmanCfg {
        n_features: 1,
        n_targets: 2,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        half_life: vec![30.0],
        q: None,
        obs_var: None,
        p0: 1.0,
        share_p: false,
        min_weight: 2.0,
        revert_half_life: vec![f64::INFINITY],
        standardize: true,
        min_weight_holds_learning: false,
        noise_units: true,
        horizons: vec![],
        obs: Default::default(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: false,
    }
}

fn feed(m: &mut Kalman, rows: std::ops::Range<usize>) {
    for i in rows {
        let x = (i as f64 * 1.7).sin();
        let y0 = 1.0 + x + 0.1 * (i as f64 * 0.9).cos();
        let d = if i == 0 { 0.0 } else { 1.0 };
        m.step(&[x], &[Some(y0), Some(-x)], d, 1.0);
    }
}

/// The filter waits, and says so, exactly while a target with weight has no
/// sized prior: on its first rows, and not once they are in.
#[test]
fn own_reason_is_the_wait_for_a_prior() {
    // With `p0` absolute, a prior is sized from the first rows' noise.
    let mut m = Kalman::new(KalmanCfg {
        noise_units: false,
        ..cfg()
    })
    .unwrap();
    assert_eq!(m.own_reason(), Reason::None, "no target has weight");
    let mut waited = 0;
    for i in 0..12 {
        feed(&mut m, i..i + 1);
        if m.sizing() {
            assert_eq!(m.own_reason(), Reason::WarmRows, "row {i}");
            waited += 1;
        } else {
            assert_eq!(m.own_reason(), Reason::None, "row {i}");
        }
    }
    assert!(waited > 0 && waited < 12, "{waited}");
}

/// Off until it is set on, with no sizes to read; on, a size a target, a
/// count of the rows held, so at least their decayed weight and at most their
/// number; and off again.
#[test]
fn kish_sizes_are_read_exactly_while_they_are_on() {
    let mut m = Kalman::new(cfg()).unwrap();
    feed(&mut m, 0..6);
    let mut sizes = vec![7.0];
    assert!(!m.min_weight_kish());
    assert!(!m.target_kish_into(&mut sizes));
    assert!(sizes.is_empty());
    m.set_min_weight_kish(true);
    assert!(m.min_weight_kish());
    feed(&mut m, 6..12);
    let mut weights = vec![];
    assert!(m.target_n_eff_into(&mut weights));
    assert!(m.target_kish_into(&mut sizes));
    assert_eq!(sizes.len(), 2);
    for (n, w) in sizes.iter().zip(&weights) {
        assert!(*n >= *w && *n <= 12.0, "{sizes:?} {weights:?}");
    }
    m.set_min_weight_kish(false);
    assert!(!m.min_weight_kish());
    assert!(!m.target_kish_into(&mut sizes));
}

/// Without a span smoother there is no bound, no closed value and nothing to
/// mark; with one, the bound is its span, a close reads the open rows, and a
/// mark stays.
#[test]
fn the_span_smoother_is_reached_through_the_trait() {
    let mut plain = Kalman::new(cfg()).unwrap();
    feed(&mut plain, 0..6);
    let mut closed = vec![];
    let mut out = Smoothed::default();
    assert!(OnlineModel::state_clock_span(&plain).is_none());
    assert!(!OnlineModel::take_span_smoothed(&mut plain, &mut closed));
    assert!(!plain.smoothed_into(&mut out));
    plain.mark_state_warned();
    assert!(!plain.state_warned());

    let mut m = Kalman::new(cfg())
        .unwrap()
        .with_span_smoother(50.0, false)
        .unwrap();
    let bound = OnlineModel::state_clock_span(&m).expect("a span");
    assert_eq!(
        (
            bound.span,
            bound.span_ns,
            bound.inclusive,
            bound.clears_on_gap
        ),
        (50.0, None, false, false)
    );
    feed(&mut m, 0..6);
    assert!(m.smoothed_into(&mut out));
    assert_eq!(Some(&out), m.smoothed());
    assert!(OnlineModel::take_span_smoothed(&mut m, &mut closed));
    assert!(closed.is_empty(), "no span has passed");
    // A close well past the span reads every open observation.
    OnlineModel::smooth_close(&mut m, Stamp::from(1000.0), 0.0);
    assert!(OnlineModel::take_span_smoothed(&mut m, &mut closed));
    assert!(!closed.is_empty());

    assert!(!m.state_warned());
    m.mark_state_warned();
    assert!(m.state_warned());
}
