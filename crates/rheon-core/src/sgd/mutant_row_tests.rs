//! One row's step (mutation testing of `step_row_into`): the rate's cap
//! beside the level's step, AdaGrad's direct step and its intercept's check,
//! and the rows Kish's count reads.

use super::*;

fn base() -> SgdCfg {
    SgdCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        loss: SgdLoss::Squared,
        learning_rate: 0.05,
        schedule: LearningRate::Constant,
        l2: 0.0,
        min_weight: 0.0,
        clip_gradient: 1e12,
        constraint: None,
        standardize: false,
        strict_binary: false,
        huber_scale: crate::HuberScale::Rms,
        huber_scale_decay: None,
        refit_rows: 0,
        min_weight_holds_learning: false,
        target_spread: false,
        mad_anchor: false,
        refit_clock: None,
        max_state_bytes: None,
        average: false,
        invariant: false,
        l1: 0.0,
        start_outlier_threshold: crate::SGD_START_OUTLIER_THRESHOLD,
        eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
    }
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs())
}

// The weights' unit `u` is their running mean, `Σw / rows`, over rows that all
// carry the target; `w / u` is what a step reads.

/// While the level's running mean still takes the intercept, the slopes'
/// rate is capped at what the level's gain `g = w/W` leaves of 1:
/// `min(lr, (1 - g) / (w|x|²/u + l2))`, and each slope moves by `-rate ·
/// (d x_i w/u + l2 b_i)`.
#[test]
fn beside_the_level_the_rate_is_capped_by_what_the_level_leaves() {
    let lr = 100.0;
    let l2 = 0.5;
    let mut m = Sgd::new(SgdCfg {
        target_spread: true,
        learning_rate: lr,
        l2,
        ..base()
    })
    .unwrap();
    let mut total = 0.0;
    let rows = [
        ([0.5, -1.0], 1.0, 1.0),
        ([2.0, 0.5], 4.0, 3.0),
        ([-1.5, 2.0], -2.0, 0.5),
        ([3.0, -0.5], 6.0, 2.0),
        ([1.0, 1.5], 0.5, 1.5),
    ];
    for (i, (x, y, w)) in rows.into_iter().enumerate() {
        total += w;
        let before = m.beta[0].clone();
        m.step(&x, &[Some(y)], 1.0, w);
        // The first row is the intercept's alone, and the target has no
        // spread to clip in before the second.
        if i < 2 {
            continue;
        }
        let p = before[0] + before[1] * x[0] + before[2] * x[1];
        let (d, step_w) = (p - y, w * (i + 1) as f64 / total);
        let along = step_w * (x[0] * x[0] + x[1] * x[1]) + l2;
        let gain = w / total;
        let rate = lr.min((1.0 - gain) / along);
        assert!(rate < lr, "row {i}: the cap binds");
        for j in 0..2 {
            let want = -rate * (d * x[j] * step_w + l2 * before[1 + j]);
            let got = m.beta[0][1 + j] - before[1 + j];
            assert!(close(got, want), "row {i} slope {j}: {got} against {want}");
        }
    }
}

/// AdaGrad takes `g_i = d x_i w/u + l2 b_i` for each slope, adds `g_i²` to
/// its sum `G_i`, and steps by `-lr g_i / (√G_i + eps)`.
#[test]
fn adagrads_direct_step_sums_the_gradient_it_takes() {
    for l2 in [0.0, 0.3] {
        let mut m = Sgd::new(SgdCfg {
            target_spread: true,
            schedule: LearningRate::AdaGrad,
            learning_rate: 0.2,
            l2,
            ..base()
        })
        .unwrap();
        let mut total = 0.0;
        for i in 0..30u32 {
            let t = f64::from(i);
            let x = [(t * 0.7).sin() * 2.0 + 0.3, (t * 1.3).cos() - 0.2];
            let y = 1.0 + x[0] - x[1] + (t * 2.9).sin();
            let w = [1.0, 3.0, 0.5][i as usize % 3];
            total += w;
            let (before, sums) = (m.beta[0].clone(), m.g2[0].clone());
            m.step(&x, &[Some(y)], 1.0, w);
            if i < 2 {
                continue;
            }
            let p = before[0] + before[1] * x[0] + before[2] * x[1];
            let (d, step_w) = (p - y, w * f64::from(i + 1) / total);
            for j in 0..2 {
                let g = d * x[j] * step_w + l2 * before[1 + j];
                let gained = m.g2[0][1 + j] - sums[1 + j];
                assert!(
                    (gained - g * g).abs() <= 1e-9 * m.g2[0][1 + j],
                    "l2 {l2} row {i} slope {j}: {gained} against {}",
                    g * g
                );
                let got = m.beta[0][1 + j] - before[1 + j];
                let want = -0.2 * g / m.g2[0][1 + j].sqrt();
                assert!(
                    (got - want).abs() <= 1e-6 * want.abs(),
                    "l2 {l2} row {i} slope {j}: {got} against {want}"
                );
            }
        }
    }
}

/// Under AdaGrad the intercept's gradient joins its sum only where the sum
/// with its square in it is a double: a row past that is refused whole.
#[test]
fn adagrad_refuses_a_row_whose_intercepts_sum_would_leave_the_doubles() {
    let stepped = |sum: f64, g: f64| {
        let mut m = Sgd::new(SgdCfg {
            schedule: LearningRate::AdaGrad,
            clip_gradient: f64::INFINITY,
            ..base()
        })
        .unwrap();
        // With features of 0 the slopes' gradients are 0, and the
        // intercept's is the residual itself, `b0 - y`.
        m.g2[0][0] = sum;
        m.beta[0][0] = -g;
        m.step(&[0.0, 0.0], &[Some(0.0)], 1.0, 1.0);
        (m.beta[0][0], m.g2[0][0])
    };
    // Sum and square well inside the doubles: taken.
    let (b, s) = stepped(1e200, 1e100);
    assert!(s > 1e200 && b.is_finite(), "{b} {s}");
    // The square overflows: refused.
    assert_eq!(stepped(0.0, 1e200), (-1e200, 0.0));
    // The square is finite and the sum overflows: refused.
    assert_eq!(stepped(1.5e308, 1.2e154), (-1.2e154, 1.5e308));
}

/// Kish's count reads the rows that teach the target: under Poisson a
/// negative count teaches nothing, and counts nothing.
#[test]
fn kishs_count_reads_only_the_rows_that_teach() {
    let mut m = Sgd::new(SgdCfg {
        loss: SgdLoss::Poisson,
        ..base()
    })
    .unwrap();
    m.set_min_weight_kish(true);
    let (mut w, mut q) = (0.0, 0.0);
    for (y, weight) in [(1.0, 1.0), (-1.0, 5.0), (2.0, 3.0), (0.0, 2.0), (-4.0, 1.0)] {
        m.step(&[0.1, 0.2], &[Some(y)], 1.0, weight);
        if y >= 0.0 {
            w += weight;
            q += weight * weight;
        }
    }
    let mut out = Vec::new();
    assert!(m.target_kish_into(&mut out));
    assert!((out[0] - w * w / q).abs() < 1e-12, "{out:?}");
}

/// A rate is kept where its gain only meets the budget, at nothing to move
/// too: a weight that gives the level's mean the whole step leaves the slopes
/// a budget of 0, and features of 0 a gain of 0.
#[test]
fn a_rate_with_no_budget_and_no_gain_is_kept() {
    let mut m = Sgd::new(SgdCfg {
        target_spread: true,
        ..base()
    })
    .unwrap();
    m.step(&[0.0, 0.0], &[Some(1.0)], 1.0, 1.0);
    // `w / W = 1e17 / (1e17 + 1)` is 1 in doubles, so the level leaves 0.
    m.step(&[0.0, 0.0], &[Some(2.0)], 1.0, 1e17);
    assert_eq!(m.beta[0], [2.0, 0.0, 0.0]);
}
