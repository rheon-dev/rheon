//! A bounded solve with a prior takes an earlier fit as its start only where
//! the matrix's smallest curvature, its diagonal scaled to 1, is above
//! `sqrt(4e-11)` (`qp.rs`, "Where a solve starts"). Below it the fit before
//! moves no bit of the answer, on a matrix whose ridge and prior are each
//! enormous and both lost beside the columns' sums of squares.

use super::*;
use crate::Constraint;

struct Draw(u64);

impl Draw {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }
}

fn model(ridge: f64, tau: f64) -> EwRidge {
    EwRidge::new(EwRidgeCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Lam(1.0),
        ridge: vec![ridge],
        standardize: false,
        ridge_scale: false,
        min_weight: 0.0,
        constraint: Some(Constraint {
            lo: vec![-1e9; 2],
            hi: vec![1e9; 2],
            sum: None,
        }),
        prior_weight: Some(tau),
        feature_sets: vec![],
        session_shrink: None,
        long_half_life: None,
        coef_prior: None,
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
        prior_include_intercept: true,
    })
    .unwrap()
}

/// `m` after 200 rows of features `x(draws)`, and the coefficients it solves
/// to from no earlier fit and from others, which are the same to the bit:
/// far ones, and ones along the direction `flat` the rows say nothing of.
fn starts_change_nothing(
    mut m: EwRidge,
    x: impl Fn(&mut Draw) -> Vec<f64>,
    scale: f64,
    flat: &[f64],
) {
    let k = m.cfg.n_features;
    let prior = vec![0.0; k + 1];
    let mut r = Draw(0x9E37_79B9_7F4A_7C15);
    for i in 0..200 {
        m.set_dynamic_prior(Some(vec![prior.clone()])).unwrap();
        let row = x(&mut r);
        let y = row[0] / scale + 0.1 * r.unit();
        let d = if i == 0 { 0.0 } else { 1.0 };
        m.step(&row, &[Some(y)], d, 1.0);
    }
    m.set_dynamic_prior(Some(vec![prior])).unwrap();
    let from = |start: Option<Vec<f64>>| {
        let mut m = m.clone();
        m.beta = start.map(|b| crate::model::Fit(vec![b]));
        m.solve();
        m.coefficients().unwrap()[0]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    };
    let cold = from(None);
    for far in [1.0, -7.0, 123.0] {
        let start = (0..=k)
            .map(|i| far * (if i % 2 == 0 { 1.0 } else { -1.0 }) / scale)
            .collect();
        assert_eq!(from(Some(start)), cold, "from {far}");
    }
    let answer: Vec<f64> = cold.iter().map(|&v| f64::from_bits(v)).collect();
    let size = answer[1..].iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    for step in [1e-7, 1e-6, 1e-5, 1e-4, 1e-3] {
        let start = answer
            .iter()
            .zip(flat)
            .map(|(a, f)| a + step * size * f)
            .collect();
        assert_eq!(from(Some(start)), cold, "{step} off the answer");
    }
}

/// Equal columns so large that a ridge and a prior of `1e12` rows each are
/// lost in their sums of squares: the matrix is singular to the last bit, and
/// the two weights' product is far past what their sum is. The split stays
/// the penalties' centre's, whatever an earlier fit said.
#[test]
fn weights_lost_beside_the_columns_leave_the_split_the_centres() {
    let m = model(1e12 / 200.0, 1e12);
    starts_change_nothing(
        m,
        |r| {
            let a = 4e13 * r.unit();
            vec![a, a]
        },
        4e13,
        &[0.0, 1.0, -1.0],
    );
}
