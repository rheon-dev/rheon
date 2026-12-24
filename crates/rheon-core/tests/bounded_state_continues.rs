//! A bounded or fixed-sum `ewridge` state saved by release 2.2.0's solver,
//! continued by this one. The solver holds each condition to the rounding of
//! its own coefficient where it once held them all to one, so a fit that was
//! right moves by rounding: here within the bound the CHANGELOG states, on
//! states that reach the change.

use rheon_core::{Constraint, Decay, EwRidge, EwRidgeCfg, OnlineModel, TargetGaps};

const K: usize = 4;

fn cfg(constraint: Constraint, standardize: bool) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: K,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(40.0),
        ridge: vec![1e-3],
        feature_sets: vec![],
        standardize,
        ridge_scale: false,
        coef_prior: None,
        session_shrink: None,
        long_half_life: None,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        gram_block_rows: 0,
        target_gaps: TargetGaps::OwnRows,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        constraint: Some(constraint),
        prior_weight: None,
        prior_include_intercept: true,
    }
}

fn draw(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

/// The slopes after 60 rows, a save and a load, and 20 rows more, the
/// target `size` times its features.
fn continued(sum: Option<f64>, hi: f64, standardize: bool, size: f64) -> Vec<f64> {
    let con = Constraint {
        lo: vec![0.0; K],
        hi: vec![hi; K],
        sum,
    };
    let mut m = EwRidge::new(cfg(con, standardize)).unwrap();
    let mut seed = 2024u64;
    for t in 0..80 {
        let x: Vec<f64> = (0..K).map(|_| draw(&mut seed)).collect();
        let y = size * (0.4 * x[0] + 0.38 * x[1] + 0.3 * x[2] - 0.2 * x[3])
            + 0.1 * size * draw(&mut seed);
        m.step(&x, &[Some(y)], t as f64, 1.0);
        if t == 59 {
            let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
            let state = rheon_testkit::decode_state(&bytes).unwrap();
            m = EwRidge::restore(&state).unwrap();
        }
    }
    m.coefficients().unwrap()[0][1..].to_vec()
}

type Case = (Option<f64>, f64, bool, f64, [f64; K]);

/// The slopes release 2.2.0's solver (the same file to 4ea9419c) continues
/// to. It left the rounding of the target's size in the sum, so the two part
/// by that: 64 epsilons times the target's size over the features' own.
#[test]
fn a_saved_bounded_state_continues_within_the_stated_bound() {
    let inf = f64::INFINITY;
    let cases: [Case; 8] = [
        (
            Some(1.0),
            inf,
            false,
            1.0,
            [
                0.4128407113540273,
                0.2140906268988752,
                0.37306866174709746,
                0.0,
            ],
        ),
        (
            Some(1.0),
            inf,
            true,
            1.0,
            [
                0.4138863942238604,
                0.21248863161261333,
                0.3736249741635263,
                0.0,
            ],
        ),
        (
            Some(1.0),
            0.45,
            false,
            1.0,
            [
                0.4128407113540273,
                0.2140906268988752,
                0.37306866174709746,
                0.0,
            ],
        ),
        (
            None,
            0.35,
            false,
            1.0,
            [0.35, 0.20480038808457957, 0.34747248282423504, 0.0],
        ),
        (
            Some(1.0),
            inf,
            false,
            1e2,
            [0.0, 0.0, 1.000000000000004, 0.0],
        ),
        (
            Some(1.0),
            inf,
            true,
            1e4,
            [0.0, 0.0, 1.0000000000000169, 0.0],
        ),
        (
            Some(1.0),
            0.45,
            false,
            1e4,
            [0.0, 0.45, 0.45, 0.09999999999953198],
        ),
        (
            Some(1.0),
            0.45,
            true,
            1e6,
            [0.0, 0.45, 0.45, 0.09999999995252466],
        ),
    ];
    let mut apart = 0;
    for (sum, hi, standardize, size, before) in cases {
        let got = continued(sum, hi, standardize, size);
        let bound = 64.0 * f64::EPSILON * size;
        for (g, b) in got.iter().zip(before) {
            assert!((g - b).abs() <= bound, "size {size:e}: {got:?} {before:?}");
        }
        if let Some(sum) = sum {
            let total: f64 = got.iter().sum();
            // The solver's own bound on the sum, of terms that add to 2.
            let rounding = 8.0 * (K + 2) as f64 * f64::EPSILON;
            assert!((total - sum).abs() <= rounding, "size {size:e}: {total:e}");
        }
        apart += usize::from(got != before);
    }
    // The states reach the change: some do move.
    assert!(apart >= 3, "{apart}");
}
