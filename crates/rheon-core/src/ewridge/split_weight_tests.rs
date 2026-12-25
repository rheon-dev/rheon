//! Between two equal columns the penalties decide the split: each pulls the
//! difference of the two coefficients to its own, weighted as the objective
//! weights it. A ridge of `r` toward `coef_prior` and a prior of `t` toward
//! `prior_from` leave it at `(r Δc0 + t Δbp) / (r + t)`, where `r` is `ridge`
//! times the target's weight (times the column's variance under
//! `ridge_relative`, or its raw second moment through the origin), or on the
//! sum scale `ridge` times the decays' product, and `t` is `prior_weight`.
//! Both are made far too small for the solve to find the split, so the start
//! it is given holds it.

use super::*;
use crate::Constraint;

const HALF_LIFE: f64 = 20.0;
const ROWS: usize = 60;
const RIDGE: f64 = 1e-16;

/// `[intercept, first slope, second slope]`, the intercept dropped without
/// one: what `coef_prior` and the dynamic prior pull to.
const C0: [f64; 3] = [0.0, -0.1, 0.0];
const BP: [f64; 3] = [0.0, -0.3, 0.2];

fn model(
    (sum, intercept, standardize): (bool, bool, bool),
    relative: bool,
    tau: f64,
    rows: &[(f64, f64)],
) -> EwRidge {
    let skip = usize::from(!intercept);
    let mut m = EwRidge::new(EwRidgeCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: intercept,
        decay: Decay::Halflife(HALF_LIFE),
        ridge: vec![RIDGE],
        standardize,
        ridge_scale: sum,
        min_weight: 0.0,
        constraint: Some(Constraint {
            lo: vec![f64::NEG_INFINITY, -20.0],
            hi: vec![0.4, 20.0],
            sum: None,
        }),
        prior_weight: Some(tau),
        feature_sets: vec![],
        session_shrink: None,
        long_half_life: None,
        coef_prior: Some(vec![C0[skip..].to_vec()]),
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
    .unwrap();
    m.set_ridge_relative(relative).unwrap();
    for (i, &(a, y)) in rows.iter().enumerate() {
        m.set_dynamic_prior(Some(vec![BP[skip..].to_vec()]))
            .unwrap();
        let d = if i == 0 { 0.0 } else { 1.0 };
        m.step(&[a, a], &[Some(y)], d, 1.0);
    }
    m.set_dynamic_prior(Some(vec![BP[skip..].to_vec()]))
        .unwrap();
    m
}

fn rows() -> Vec<(f64, f64)> {
    (0..ROWS)
        .map(|i| {
            let a = (i as f64 * 0.7).sin() * 0.5;
            (a, 0.7 * a + 0.05 * (i as f64 * 1.9).cos())
        })
        .collect()
}

/// The weight of the ridge as the objective weights it, from the rows: the
/// last has weight 1, each before it `0.5^(1/h)` of the one after.
fn ridge_weight(sum: bool, intercept: bool, relative: bool, rows: &[(f64, f64)]) -> f64 {
    let lam = 0.5_f64.powf(1.0 / HALF_LIFE);
    let weight = |i: usize| lam.powi((rows.len() - 1 - i) as i32);
    let w: f64 = (0..rows.len()).map(weight).sum();
    if sum {
        return RIDGE * lam.powi(rows.len() as i32 - 1);
    }
    if !relative {
        return RIDGE * w;
    }
    let mean = (0..rows.len()).map(|i| weight(i) * rows[i].0).sum::<f64>() / w;
    let centre = if intercept { mean } else { 0.0 };
    let second = (0..rows.len())
        .map(|i| weight(i) * (rows[i].0 - centre).powi(2))
        .sum::<f64>()
        / w;
    RIDGE * w * second
}

#[test]
fn the_split_between_equal_columns_weighs_the_ridge_against_the_prior() {
    let rows = rows();
    for (sum, intercept, standardize, relative) in [
        (false, true, false, false),
        (false, true, false, true),
        (false, true, true, false),
        (false, false, false, false),
        (false, false, false, true),
        (false, false, true, false),
        (true, true, false, false),
        (true, false, false, false),
    ] {
        let skip = usize::from(!intercept);
        let dc = C0[1] - C0[2];
        let db = BP[1] - BP[2];
        let r = ridge_weight(sum, intercept, relative, &rows);
        for share in [0.25, 0.5, 0.75] {
            // The prior as strong as `share` of the two says.
            let t = r * share / (1.0 - share);
            let mut m = model((sum, intercept, standardize), relative, t, &rows);
            m.solve();
            let b = m.coefficients().unwrap()[0].clone();
            let got = b[1 - skip] - b[2 - skip];
            let want = dc + share * (db - dc);
            assert!(
                (got - want).abs() < 1e-4,
                "sum {sum} intercept {intercept} standardize {standardize} \
                 relative {relative} share {share}: {got} against {want}"
            );
        }
    }
}
