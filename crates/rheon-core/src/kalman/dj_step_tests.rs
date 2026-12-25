//! Rules of the linear step that a row's weight, a target's units and a gap
//! each state: the history's weight after a long gap, the noise estimate's
//! units, a given noise read at a row's weight, and the instants a mean
//! weight is taken over (mutation testing of `step_as`).

use super::*;
use crate::OnlineModel;

fn cfg() -> KalmanCfg {
    KalmanCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(10.0),
        half_life: vec![10.0],
        q: None,
        obs_var: None,
        p0: 1.0,
        share_p: false,
        min_weight: 0.0,
        revert_half_life: vec![f64::INFINITY],
        standardize: true,
        min_weight_holds_learning: false,
        noise_units: false,
        horizons: vec![],
        obs: Default::default(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: false,
    }
}

fn x_at(i: usize) -> [f64; 2] {
    let t = i as f64;
    [(1.3 * t).sin(), 2.0 + (0.7 * t).cos()]
}

fn y_at(i: usize) -> f64 {
    let x = x_at(i);
    1.0 + 0.8 * x[0] - 0.3 * x[1] + 0.2 * (2.9 * i as f64).sin()
}

/// After more than a half-life the history keeps the new row's weight, but no
/// more than it had: a history of weight 1 against a row of weight 100 keeps
/// 1, so the mean is `(1·x_old + 100·x_new) / 101`.
#[test]
fn a_gap_leaves_the_history_no_heavier_than_it_was() {
    let mut m = Kalman::new(cfg()).unwrap();
    m.step(&[0.0, 0.0], &[Some(0.0)], 0.0, 1.0);
    m.step(&[1.0, -2.0], &[Some(1.0)], 100.0, 100.0);
    let (mean, lo, _) = m.stats.parts();
    for (slot, x_new) in [(1, 1.0), (2, -2.0)] {
        let want = 100.0 * x_new / 101.0;
        assert!(
            (mean[slot] + lo[slot] - want).abs() < 1e-12,
            "slot {slot}: {} vs {want}",
            mean[slot]
        );
    }
}

/// With `p0` in units of the noise and the noise estimated, a target scaled
/// by 10 gives a prediction scaled by 10, row by row.
#[test]
fn the_prediction_scales_with_the_target() {
    let mut a = Kalman::new(cfg()).unwrap();
    let mut b = Kalman::new(cfg()).unwrap();
    let mut read = 0;
    for i in 0..60 {
        let d = if i == 0 { 0.0 } else { 1.0 };
        let pa = a.step(&x_at(i), &[Some(y_at(i))], d, 1.0).pred[0];
        let pb = b.step(&x_at(i), &[Some(10.0 * y_at(i))], d, 1.0).pred[0];
        assert_eq!(pa.is_nan(), pb.is_nan(), "row {i}");
        if pa.is_finite() {
            assert!(
                (pb - 10.0 * pa).abs() <= 1e-9 * pb.abs().max(1.0),
                "row {i}: {pb} vs {}",
                10.0 * pa
            );
            read += 1;
        }
    }
    assert!(read > 40, "{read}");
}

/// Under `calibrated_noise` a row of weight `w` carries the noise `r / w`, so
/// rows of weight 4 under `obs_var = r` are rows of weight 1 under `r / 4`,
/// the prior's size with them.
#[test]
fn a_given_noise_is_read_at_the_rows_weight() {
    let with = |r: f64| {
        Kalman::new(KalmanCfg {
            obs_var: Some(r),
            calibrated_noise: true,
            ..cfg()
        })
        .unwrap()
    };
    let (mut heavy, mut light) = (with(2.0), with(0.5));
    let mut read = 0;
    for i in 0..40 {
        let d = if i == 0 { 0.0 } else { 1.0 };
        let y = [Some(y_at(i))];
        let a = heavy.step(&x_at(i), &y, d, 4.0).pred[0];
        let b = light.step(&x_at(i), &y, d, 1.0).pred[0];
        assert_eq!(a.is_nan(), b.is_nan(), "row {i}: {a} vs {b}");
        if a.is_finite() {
            assert!(
                (a - b).abs() <= 1e-9 * a.abs().max(1.0),
                "row {i}: {a} vs {b}"
            );
            read += 1;
        }
    }
    assert!(read > 30, "{read}");
}

/// Under `share_p` a target first observed at an instant another has already
/// been observed at counts that instant for itself: the mean weight of the
/// clock instants is each target's rows of one instant summed.
#[test]
fn a_target_counts_the_instant_it_is_first_observed_at() {
    let mut m = Kalman::new(KalmanCfg {
        n_targets: 2,
        share_p: true,
        noise_units: true,
        calibrated_noise: true,
        decay: Decay::Halflife(f64::INFINITY),
        ..cfg()
    })
    .unwrap();
    m.step(&x_at(0), &[Some(1.0), None], 0.0, 4.0);
    m.step(&x_at(1), &[Some(2.0), Some(3.0)], 0.0, 4.0);
    // Target 0: 8 over one instant; target 1: 4 over one.
    assert_eq!(m.weight_scale(0), Some(6.0));
}

/// Under `calibrated_noise` each innovation is divided by its own variance in
/// units of the noise, so the estimate is in the target's units squared: a
/// target scaled by 10, its given noise by 100, gives 100 times the estimate.
#[test]
fn the_calibrated_estimate_is_in_the_targets_units_squared() {
    let with = |r: f64| {
        Kalman::new(KalmanCfg {
            obs_var: Some(r),
            calibrated_noise: true,
            ..cfg()
        })
        .unwrap()
    };
    let (mut a, mut b) = (with(2.0), with(200.0));
    for i in 0..30 {
        let d = if i == 0 { 0.0 } else { 1.0 };
        a.step(&x_at(i), &[Some(y_at(i))], d, 1.0);
        b.step(&x_at(i), &[Some(10.0 * y_at(i))], d, 1.0);
    }
    assert!(a.sig2[0] > 0.0);
    assert!(
        (b.sig2[0] - 100.0 * a.sig2[0]).abs() <= 1e-9 * b.sig2[0],
        "{} vs {}",
        b.sig2[0],
        100.0 * a.sig2[0]
    );
}
