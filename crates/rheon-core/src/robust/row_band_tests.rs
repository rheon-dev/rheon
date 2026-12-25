//! How a target's rows are counted, and when a row of an older state is a
//! Newton row.

use super::*;
use crate::OnlineModel;

fn cfg(half_life: f64) -> RobustCfg {
    RobustCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(half_life),
        loss: RobustLoss::Quantile { tau: 0.8 },
        ridge: 1e-3,
        standardize: false,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        quantile_eps: 0.2,
        huber_scale: HuberScale::Mad,
        huber_scale_decay: None,
        feature_sets: Vec::new(),
        ridge_scale: false,
        emit_scale: false,
        refit_rows: 0,
        mad_anchor: true,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        norm: crate::HuberNorm::Huber,
    }
}

/// `n` rows of `y = 1 + 2x₀ − x₁` plus noise at weights over a factor of nine,
/// and those weights.
fn learned(half_life: f64, n: usize) -> (Robust, Vec<f64>) {
    let mut m = Robust::new(cfg(half_life)).unwrap();
    let mut s = 7u64;
    let mut u = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut weights = Vec::new();
    for _ in 0..n {
        let x = [2.0 * u() - 1.0, 3.0 * u()];
        let y = 1.0 + 2.0 * x[0] - x[1] - u().ln();
        let w = 0.25 + 2.0 * u();
        m.step(&x, &[Some(y)], 1.0, w);
        weights.push(w);
    }
    (m, weights)
}

/// The rows' decayed count `Σ λᵃ`, no more than `(Σ λᵃω)² / Σ λᵃω²`, and
/// Kish's size `(Σ v)² / Σ v²` at `v = λᵃω`, once one more step of factor `l`
/// ages every row: `l` scales the count and leaves Kish's size.
#[test]
fn a_targets_rows_are_counted_two_ways_at_their_decay() {
    let (half_life, n) = (25.0, 80);
    let (m, weights) = learned(half_life, n);
    let lam = 0.5f64.powf(1.0 / half_life);
    for l in [1.0, 0.7] {
        let at = |i: usize| l * lam.powi((n - 1 - i) as i32);
        let sum = |f: &dyn Fn(f64, f64) -> f64| {
            weights
                .iter()
                .enumerate()
                .map(|(i, &w)| f(at(i), w))
                .sum::<f64>()
        };
        let present = sum(&|d, w| d * w);
        let rows = sum(&|d, _| d);
        let counted = (present * present / sum(&|d, w| d * w * w)).min(rows);
        let kish = present * present / sum(&|d, w| (d * w) * (d * w));
        let got = m.counts(0, l);
        for (got, want) in [(got.0, counted), (got.1, kish)] {
            assert!(
                (got - want).abs() <= 1e-12 * want,
                "{l}: {got} against {want}"
            );
        }
        assert!(counted < rows && counted != kish);
    }
}

/// A state saved before the warm-up was judged by the fit's variance keeps its
/// count of rows: a row is a Newton row once the decayed count reaches three a
/// coefficient, nine here, and not below.
#[test]
fn an_older_states_warm_up_ends_at_three_rows_a_coefficient() {
    let (mut m, _) = learned(1e6, 200);
    m.warm_by_variance = false;
    for (nobs, lam, warm) in [
        (18.0, 0.5, true),
        (17.8, 0.5, false),
        (9.0, 1.0, true),
        (8.9, 1.0, false),
        (100.0, 1.0, true),
        (2.0, 1.0, false),
    ] {
        m.nobs[0] = nobs;
        assert_eq!(m.row_band(0, lam).is_some(), warm, "{nobs} at {lam}");
    }
}

/// Two models are equal whatever a step's working list holds.
#[test]
fn a_steps_servings_are_no_part_of_a_models_equality() {
    assert_eq!(
        Servings(vec![Serving::Level(1.0), Serving::Withheld]),
        Servings::default()
    );
}
