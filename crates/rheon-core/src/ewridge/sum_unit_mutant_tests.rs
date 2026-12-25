//! The unit of a pseudo-row on the sum scale: each target's rows' mean
//! weight, what a shard merge reads and sets, against the rows.

use super::*;
use crate::oracle;

const RHO: f64 = 2.0;

fn cfg() -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: 1,
        n_targets: 2,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        ridge: vec![RHO],
        feature_sets: vec![],
        standardize: false,
        ridge_scale: true,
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
        constraint: None,
        prior_weight: None,
        prior_include_intercept: true,
    }
}

/// `(x, y1, weight)`; the second target is absent on every third row.
fn rows() -> Vec<(f64, f64, f64)> {
    (0..12)
        .map(|i| {
            let x = (i % 5) as f64 - 2.0;
            (
                x,
                1.0 + 0.5 * x + (i % 3) as f64 * 0.25,
                2.0 + (i % 4) as f64,
            )
        })
        .collect()
}

fn has_second(i: usize) -> bool {
    i % 3 != 2
}

fn model() -> EwRidge {
    let mut m = EwRidge::new(cfg()).unwrap();
    for (i, &(x, y, w)) in rows().iter().enumerate() {
        m.step(&[x], &[Some(y), has_second(i).then_some(-y)], 1.0, w);
    }
    m
}

/// `(W, m)` of the rows `keep` takes: their weight and mean weight.
fn size_of(keep: impl Fn(usize) -> bool) -> (f64, f64) {
    let w: Vec<f64> = rows()
        .iter()
        .enumerate()
        .filter(|(i, _)| keep(*i))
        .map(|(_, r)| r.2)
        .collect();
    let total: f64 = w.iter().sum();
    (total, total / w.len() as f64)
}

fn close(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-12 * want.abs().max(1.0),
        "{what}: {got} vs {want}"
    );
}

/// The intercept and slope of target `t` under the ridge on the sum scale at
/// the unit `m`: `(W M + ρ m I) β = W r`, intercept penalized too.
fn fit(t: usize, m: f64) -> Vec<f64> {
    let keep = |i: usize| t == 0 || has_second(i);
    let data = rows();
    let held = || data.iter().enumerate().filter(move |(i, _)| keep(*i));
    let z = |r: &(f64, f64, f64)| [1.0, r.0];
    let y = |r: &(f64, f64, f64)| if t == 0 { r.1 } else { -r.1 };
    let a: Vec<f64> = (0..4)
        .map(|ij| {
            let (i, j) = (ij / 2, ij % 2);
            held().map(|(_, r)| r.2 * z(r)[i] * z(r)[j]).sum::<f64>()
                + if i == j { RHO * m } else { 0.0 }
        })
        .collect();
    let b: Vec<f64> = (0..2)
        .map(|i| held().map(|(_, r)| r.2 * z(r)[i] * y(r)).sum::<f64>())
        .collect();
    oracle::solve(&a, &b)
}

/// Each target's unit is its rows' mean weight; a merge reads each target's
/// weight and unit, and the fit takes the ridge at that unit.
#[test]
fn each_targets_unit_is_the_mean_weight_of_its_rows() {
    let m = model();
    let sizes = [size_of(|_| true), size_of(has_second)];
    let parts = m.sum_unit_parts();
    assert_eq!(parts.len(), 2);
    for (t, &(w, unit)) in sizes.iter().enumerate() {
        close(m.sum_unit(t), unit, "unit");
        close(m.sum_unit_of(&[t]), unit, "unit of");
        close(parts[t].0, w, "weight");
        close(parts[t].1, unit, "part's unit");
        for (got, want) in m.coefficients().unwrap()[t].iter().zip(fit(t, unit)) {
            close(*got, want, "coefficient");
        }
    }
    assert_eq!(m.sum_unit_of(&[]), 1.0);
    let mut unweighted = EwRidge::new(cfg()).unwrap();
    for &(x, y, _) in &rows() {
        unweighted.step(&[x], &[Some(y), Some(y)], 1.0, 1.0);
    }
    assert!(unweighted.own_size.is_none());
    assert_eq!(unweighted.sum_unit(0), 1.0);
}

/// Setting the units solves at them, and units of 1 are not kept.
#[test]
fn setting_the_units_solves_at_them() {
    let mut m = model();
    m.set_sum_units(vec![0.5, 4.0]);
    for (t, unit) in [0.5, 4.0].into_iter().enumerate() {
        assert_eq!(m.sum_unit(t), unit);
        for (got, want) in m.coefficients().unwrap()[t].iter().zip(fit(t, unit)) {
            close(*got, want, "coefficient at the set unit");
        }
    }
    m.set_sum_units(vec![1.0, 1.0]);
    assert!(m.own_size.is_none());
}
