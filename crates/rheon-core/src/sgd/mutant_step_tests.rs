//! The standardized step in the caller's units (mutation testing of
//! `Sgd::step_mapped`): its ridge term, the row's weight in it, and the row
//! it refuses. Each takes one step from the same state with one setting
//! changed, so that only what the setting enters may differ.

use super::*;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

const LR: f64 = 0.01;

/// A standardized model past its scaler's warm-up, so that its coefficients
/// are in the caller's units, with no ridge.
fn warmed(schedule: LearningRate, target_spread: bool) -> Sgd {
    let mut m = Sgd::new(SgdCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        loss: SgdLoss::Squared,
        learning_rate: LR,
        schedule,
        l2: 0.0,
        min_weight: 0.0,
        clip_gradient: 1e300,
        constraint: None,
        standardize: true,
        strict_binary: false,
        huber_scale: crate::HuberScale::Rms,
        huber_scale_decay: None,
        refit_rows: 0,
        min_weight_holds_learning: false,
        target_spread,
        mad_anchor: false,
        refit_clock: None,
        max_state_bytes: None,
        average: false,
        invariant: false,
        l1: 0.0,
        start_outlier_threshold: crate::SGD_START_OUTLIER_THRESHOLD,
        eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
    })
    .unwrap();
    let mut s = 21u64;
    for _ in 0..200 {
        let x = [3.0 + 2.0 * lcg(&mut s), -1.0 + 0.25 * lcg(&mut s)];
        let y = 1.0 + 0.7 * x[0] - 2.0 * x[1] + 0.1 * lcg(&mut s);
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    assert!(m.warmup.switched());
    m
}

const ROW: [f64; 2] = [4.0, -0.875];
const Y: f64 = 9.0;

/// The model one step on, under `l2`, with the row's `weight`.
fn after(m: &Sgd, l2: f64, target_spread: bool, weight: f64) -> Sgd {
    let mut m = m.clone();
    m.cfg.l2 = l2;
    m.cfg.target_spread = target_spread;
    m.step(&ROW, &[Some(Y)], 1.0, weight);
    m
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-10 * a.abs().max(b.abs()).max(1e-3)
}

/// At a shared rate the ridge takes `lr · l2 · b_i` off each slope, in the
/// caller's units whatever the features' scales: the step on `b_i` is
/// `Δβ_i / s_i` and the penalty's gradient is `l2 · s_i · b_i`.
#[test]
fn the_ridge_shrinks_each_slope_by_the_rate_times_the_penalty() {
    for target_spread in [false, true] {
        for weight in [1.0, 2.5] {
            let m = warmed(LearningRate::Constant, target_spread);
            let free = after(&m, 0.0, target_spread, weight);
            let held = after(&m, 0.5, target_spread, weight);
            for i in 1..3 {
                let got = held.beta[0][i] - free.beta[0][i];
                let want = -LR * 0.5 * m.beta[0][i];
                assert!(
                    close(got, want),
                    "target_spread {target_spread} weight {weight} slope {i}: {got} against {want}"
                );
            }
        }
    }
}

/// The row's weight multiplies the step under `target_spread` as it does
/// without it, at weight 1 and off it.
#[test]
fn a_row_weighs_the_same_with_and_without_the_targets_spread() {
    for weight in [1.0, 0.25, 3.0] {
        let m = warmed(LearningRate::Constant, true);
        let with = after(&m, 0.0, true, weight);
        let without = after(&m, 0.0, false, weight);
        for i in 1..3 {
            assert!(
                close(with.beta[0][i], without.beta[0][i]),
                "weight {weight} slope {i}: {} against {}",
                with.beta[0][i],
                without.beta[0][i]
            );
        }
    }
}

/// Under AdaGrad the sum gains the gradient squared, `g = d·z + l2·s_i·b_i`:
/// the ridge's part is the penalty times the scale times the slope.
#[test]
fn adagrads_gradient_carries_the_ridge_on_the_standardized_slope() {
    for target_spread in [false, true] {
        let m = warmed(LearningRate::AdaGrad, target_spread);
        // At one row's weight of the stream, the scales the step was taken on
        // are the scaler's after it.
        let free = after(&m, 0.0, target_spread, 1.0);
        let held = after(&m, 0.5, target_spread, 1.0);
        let scales = scales_of(free.scaler.as_ref().unwrap(), 1);
        for (i, &scale) in scales.iter().enumerate().skip(1) {
            // The free step's gradient, its sign the step's opposite.
            let step = free.beta[0][i] - m.beta[0][i];
            let g0 = -step.signum() * (free.g2[0][i] - m.g2[0][i]).sqrt();
            let want = g0 + 0.5 * scale * m.beta[0][i];
            let got = (held.g2[0][i] - m.g2[0][i]).sqrt();
            assert!(
                (got - want.abs()).abs() <= 1e-9 * want.abs(),
                "target_spread {target_spread} slope {i}: {got} against {want}"
            );
        }
    }
}

/// A step that would carry a slope past the largest double is refused, and
/// one that stays inside it is taken, however large the slope and the step.
#[test]
fn a_step_is_refused_exactly_when_a_slope_would_leave_the_doubles() {
    let extreme = |slope: f64, rate: f64| {
        let mut m = warmed(LearningRate::AdaGrad, false);
        m.cfg.learning_rate = rate;
        m.g2[0].iter_mut().for_each(|g| *g = 0.0);
        // The second feature has a spread below 1, so `s · b` is finite for
        // every finite slope `b`. At 0, away from its mean of -1, its slope
        // moves no prediction while its standardized value moves the slope
        // up. The first feature is at its mean.
        let sc = m.scaler.as_ref().unwrap();
        assert!(sc.mean(2) < -0.5 && scales_of(sc, 1)[2] < 1.0);
        let at_mean = sc.mean(1);
        m.beta[0] = vec![0.0, 0.0, slope];
        m.step(&[at_mean, 0.0], &[Some(1.0)], 1.0, 1.0);
        m
    };
    // A large slope and a large step, both well inside the doubles.
    let taken = extreme(1e200, 1e200);
    assert_ne!(taken.beta[0][2], 1e200);
    assert!(taken.beta[0].iter().all(|b| b.is_finite()));
    // A slope at the edge of the doubles, stepped away from 0: the sum
    // overflows where the difference would not, and the step is refused.
    let refused = extreme(f64::MAX, 1e299);
    assert_eq!(refused.beta[0][2], f64::MAX, "{:?}", refused.beta[0]);
    assert!(refused.beta[0].iter().all(|b| b.is_finite()));
}

/// The same under AdaGrad, whose sum takes the gradient squared.
#[test]
fn a_row_weighs_the_same_in_adagrads_sums() {
    for weight in [1.0, 0.25, 3.0] {
        let m = warmed(LearningRate::AdaGrad, true);
        let with = after(&m, 0.0, true, weight);
        let without = after(&m, 0.0, false, weight);
        for i in 1..3 {
            let gained = |a: &Sgd| a.g2[0][i] - m.g2[0][i];
            assert!(gained(&with) > 0.0);
            assert!(
                (gained(&with) - gained(&without)).abs() <= 1e-9 * gained(&without),
                "weight {weight} slope {i}: {} against {}",
                gained(&with),
                gained(&without)
            );
        }
    }
}
