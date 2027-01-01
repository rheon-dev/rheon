//! The averaging, `schedule="optimal"` and invariant paths of the step, and
//! the span refit's byte cap (mutation testing of `step_variant_target`,
//! `predict_avg_target`, `update_avg`, `optimal_lr_for` and
//! `admit_span_refit`).

use super::*;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

fn base(fit_intercept: bool) -> SgdCfg {
    SgdCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept,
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

/// Features, a target (none on every seventh row) and a weight.
fn rows(n: usize, weighted: bool) -> Vec<([f64; 2], Option<f64>, f64)> {
    let mut s = 17u64;
    (0..n)
        .map(|i| {
            let x = [lcg(&mut s), 2.0 + lcg(&mut s)];
            let y = (i % 7 != 3).then(|| 1.0 + 2.0 * x[0] - 0.5 * x[1] + 0.2 * lcg(&mut s));
            let w = if weighted {
                [0.5, 1.0, 2.0][i % 3]
            } else {
                1.0
            };
            (x, y, w)
        })
        .collect()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * (1.0 + b.abs())
}

/// Under `average` the prediction is read from the decay-weighted mean of the
/// iterates of the model without it: `A_t = Σ λ^{t-s} w_s β_s / Σ λ^{t-s}
/// w_s` over the rows that taught the target.
#[test]
fn the_average_predicts_from_the_decayed_mean_of_the_iterates() {
    for fit_intercept in [true, false] {
        let c = SgdCfg {
            decay: Decay::Lam(0.97),
            ..base(fit_intercept)
        };
        let mut live = Sgd::new(c.clone()).unwrap();
        let mut avg = Sgd::new(SgdCfg { average: true, ..c }).unwrap();
        let (mut num, mut den) = (vec![0.0; live.beta[0].len()], 0.0);
        for (i, (x, y, w)) in rows(120, true).into_iter().enumerate() {
            let got = avg.step(&x, &[y], 1.0, w).pred[0];
            let mean: Vec<f64> = if den > 0.0 {
                num.iter().map(|v| v / den).collect()
            } else {
                vec![0.0; num.len()]
            };
            if den > 0.0 {
                let want = if fit_intercept {
                    mean[0] + mean[1] * x[0] + mean[2] * x[1]
                } else {
                    mean[0] * x[0] + mean[1] * x[1]
                };
                assert!(
                    close(got, want),
                    "intercept {fit_intercept} row {i}: {got} {want}"
                );
            }
            live.step(&x, &[y], 1.0, w);
            den *= 0.97;
            num.iter_mut().for_each(|v| *v *= 0.97);
            if y.is_some() {
                den += w;
                for (n, b) in num.iter_mut().zip(&live.beta[0]) {
                    *n += w * b;
                }
            }
        }
        let coef = avg.coefficients()[0].clone();
        for (c, n) in coef.iter().zip(&num) {
            assert!(close(*c, n / den), "{coef:?}");
        }
    }
}

/// `schedule="optimal"` is Bottou's rate at `alpha = l1 + l2`, `eta(t) = 1 /
/// (alpha (t0 + t))` with `t0 = 1 / (alpha · typw)` and `typw = alpha^{-1/4}`,
/// `t` the target's own count of learned rows.
#[test]
fn the_optimal_schedule_takes_bottous_rate_on_each_learned_row() {
    let alpha: f64 = 1.5;
    let t0 = 1.0 / (alpha * alpha.powf(-0.25));
    for fit_intercept in [true, false] {
        let mut m = Sgd::new(SgdCfg {
            schedule: LearningRate::Optimal,
            l2: alpha,
            ..base(fit_intercept)
        })
        .unwrap();
        let off = usize::from(fit_intercept);
        let mut beta = vec![0.0; 2 + off];
        let mut t = 0u32;
        for (i, (x, y, _)) in rows(150, false).into_iter().enumerate() {
            // Small features, so that the early rates do not diverge.
            let x = x.map(|v| v / 4.0);
            let z: Vec<f64> = std::iter::repeat_n(1.0, off).chain(x).collect();
            let p: f64 = z.iter().zip(&beta).map(|(a, b)| a * b).sum();
            let got = m.step(&x, &[y], 1.0, 1.0).pred[0];
            assert!(
                close(got, p),
                "intercept {fit_intercept} row {i}: {got} {p}"
            );
            if let Some(y) = y {
                let eta = 1.0 / (alpha * (t0 + f64::from(t)));
                let d = p - y;
                for (j, (b, z)) in beta.iter_mut().zip(&z).enumerate() {
                    let ridge = if j < off { 0.0 } else { alpha * *b };
                    *b -= eta * (d * z + ridge);
                }
                t += 1;
            }
        }
    }
}

/// The invariant step contracts the row's residual by exactly `exp(-lr ‖x̃‖²)`
/// at weight 1, `x̃` the row with its 1 where there is an intercept.
#[test]
fn the_invariant_step_contracts_the_residual_by_the_rows_own_factor() {
    for fit_intercept in [true, false] {
        let mut m = Sgd::new(SgdCfg {
            invariant: true,
            learning_rate: 0.3,
            ..base(fit_intercept)
        })
        .unwrap();
        for (i, (x, y, _)) in rows(40, false).into_iter().enumerate() {
            let Some(y) = y else { continue };
            let before = m.predict(&x, 1.0).pred[0];
            m.step(&x, &[Some(y)], 1.0, 1.0);
            let after = m.predict(&x, 1.0).pred[0];
            let zz = x[0] * x[0] + x[1] * x[1] + if fit_intercept { 1.0 } else { 0.0 };
            let want = y + (before - y) * (-0.3 * zz).exp();
            assert!(
                close(after, want),
                "intercept {fit_intercept} row {i}: {after} {want}"
            );
        }
    }
}

fn spanned() -> Sgd {
    Sgd::new(SgdCfg {
        loss: SgdLoss::Huber { delta: 1.345 },
        refit_clock: Some(1e12),
        ..base(true)
    })
    .unwrap()
}

fn fed(m: &mut Sgd, i: i128, y: Option<f64>, w: f64) {
    m.stamp_next(crate::Stamp::Ns(i * 1_000_000_000));
    m.step(&[0.5, -0.25], &[y], 1.0, w);
}

/// The cap is asked for the bytes a learnable row adds: one that cannot hold
/// the first row refuses it, and a full one lets a row that teaches nothing
/// through -- of weight 0, or with a target that is not a number -- and
/// refuses the next that would.
#[test]
fn a_full_span_cap_refuses_only_a_row_that_would_be_learned() {
    let mut m = spanned();
    m.set_cap_for_test(1);
    fed(&mut m, 0, Some(1.0), 1.0);
    assert!(m.state_over_cap().is_some());

    for (y, w) in [
        (Some(1.0), 0.0),
        (Some(f64::NAN), 1.0),
        (Some(f64::INFINITY), 1.0),
    ] {
        let mut m = spanned();
        for i in 0..3 {
            fed(&mut m, i, Some(1.0), 1.0);
        }
        let held: u64 = m.refit.iter().map(RefitBuf::held_bytes).sum();
        // Room for the 32 bytes a run of ageing rows takes, and not for the
        // 48 of a learned row.
        m.set_cap_for_test(held + 32);
        fed(&mut m, 3, y, w);
        assert_eq!(m.state_over_cap(), None, "y {y:?} w {w}");
        fed(&mut m, 4, Some(1.0), 1.0);
        assert!(m.state_over_cap().is_some(), "y {y:?} w {w}");
    }
}
