//! The shared rate's cap (review 584, M6-1): a step whose gain on its own
//! row's residual, `q = lr·(w·c·|z̃|² + l2)`, would pass 1 takes the rate
//! `1 / (w·c·|z̃|² + l2)` instead, so no step overshoots its own row; a row
//! whose gain is within it keeps the rate, to the bit.

use super::*;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

/// Irwin-Hall: twelve uniforms on `[-1, 1]` have variance 4, so halved, a
/// near-normal draw of variance 1 with no libm on the path.
fn normal(s: &mut u64) -> f64 {
    (0..12).map(|_| lcg(s)).sum::<f64>() * 0.5
}

fn cfg(n_features: usize, hl: f64, lr: f64) -> SgdCfg {
    SgdCfg {
        n_features,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(hl),
        loss: SgdLoss::Squared,
        learning_rate: lr,
        schedule: LearningRate::Constant,
        l2: 0.0,
        min_weight: 0.0,
        clip_gradient: 1e3,
        constraint: None,
        standardize: true,
        strict_binary: false,
        huber_scale: crate::HuberScale::Rms,
        huber_scale_decay: None,
        refit_rows: 0,
        target_spread: true,
        mad_anchor: false,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        average: false,
        invariant: false,
        l1: 0.0,
        start_outlier_threshold: crate::SGD_START_OUTLIER_THRESHOLD,
        eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
    }
}

/// The rate is the cap's only where the gain passes the budget, and the
/// rate itself, to the bit, everywhere else, the tie included.
#[test]
fn the_cap_binds_only_past_its_budget() {
    assert_eq!(step_cap(0.01, 50.0, 1.0).to_bits(), 0.01f64.to_bits());
    assert_eq!(step_cap(0.01, 100.0, 1.0).to_bits(), 0.01f64.to_bits());
    assert_eq!(step_cap(0.01, 200.0, 1.0), 1.0 / 200.0);
    assert_eq!(step_cap(0.01, 200.0, 0.5), 0.5 / 200.0);
    assert_eq!(step_cap(0.01, 0.0, 1.0), 0.01);
}

/// M6-1's stream: a feature with no spread for 3,000 rows, long after the
/// warm-up, then one like the other's; `y = x1 + x2 + 0.1ε`, a constant
/// rate of 0.01. On the build before the cap its first active row read
/// `z₂ = sqrt(λW)`, 20.8 at a half-life of 300, 35.5 at 1,000 and 54.8
/// without decay, a gain of 4.3 to 30 on that row and above 2 on the rows
/// after: the slope after it 4.1, 11.9 and 28.4 (truth 1), at most 7.0,
/// 123 and 395, and the first 50 rows' squared error 1.8, 566 and 7,462
/// (the target's variance is 2), none of it withheld. Capped, the slope
/// stays within 1.25 of the truth and that error under 0.2 (0.13 at a
/// half-life of 20, where the slope is still being learned); at a
/// half-life of 20 no row's gain passes 1 and nothing moves.
#[test]
fn a_feature_whose_spread_starts_late_does_not_throw_the_fit() {
    for hl in [20.0, 300.0, 1000.0, f64::INFINITY] {
        let mut m = Sgd::new(cfg(2, hl, 0.01)).unwrap();
        let mut s = 11u64;
        let (mut worst, mut err) = (0.0f64, 0.0);
        for t in 0..4000 {
            let x1 = normal(&mut s);
            let x2 = if t < 3000 { 0.0 } else { normal(&mut s) };
            let y = x1 + x2 + 0.1 * normal(&mut s);
            let p = m.step(&[x1, x2], &[Some(y)], 1.0, 1.0).pred[0];
            if t >= 3000 {
                worst = worst.max(m.coefficients()[0][2].abs());
                if t < 3050 {
                    err += (p - x1 - x2).powi(2) / 50.0;
                }
            }
        }
        assert!(worst < 1.25, "half-life {hl}: slope {worst}");
        assert!(err < 0.2, "half-life {hl}: error {err}");
    }
}

/// A constant rate past the stability bound a shared step has without the
/// cap -- `2 (p + 1) / (p² + 4p + 1)`, 0.261 at five standardized features
/// -- diverged until the clip held it (the last 1,000 of 20,000 rows'
/// error 3.6e4 times the target's variance at 0.5). Capped, each step is at
/// most normalized LMS's, which converges at any rate: at 0.5 and at 5 the
/// last 1,000 rows' error is within a few noise variances.
#[test]
fn a_rate_past_the_bound_converges_under_the_cap() {
    for lr in [0.5, 5.0] {
        let mut m = Sgd::new(cfg(5, f64::INFINITY, lr)).unwrap();
        let mut s = 5u64;
        let mut err = 0.0;
        for t in 0..20_000 {
            let x: Vec<f64> = (0..5).map(|_| normal(&mut s)).collect();
            let f = 1.0 + x[0] - 0.5 * x[1] + 0.25 * x[2] + 2.0 * x[3] - x[4];
            let y = f + 0.1 * normal(&mut s);
            let p = m.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            assert!(p.is_finite(), "rate {lr}, row {t}");
            if t >= 19_000 {
                err += (p - f).powi(2) / 1000.0;
            }
        }
        // The noise variance is 0.01, the target's about 7.3.
        assert!(err < 0.05, "rate {lr}: error {err}");
    }
}
