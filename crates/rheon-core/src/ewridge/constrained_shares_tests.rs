//! The readiness numbers of a fit under linear equalities, `edf` and each
//! slope's data share, against their definition.
//!
//! The fit minimizes `βᵀ(G + Λ)β/2 − bᵀβ` subject to `Cβ = d`, `G` the
//! data's Gram and `Λ` the diagonal penalty. Its sensitivity to `b` is `M`,
//! the top-left block of the inverse of `[G + Λ, Cᵀ; C, 0]`, so the fit of the
//! data moves by `M G`: a slope's data share is `(M G)_ii`, and `edf` is
//! `tr(M G)` plus 1 for an intercept that was eliminated by centring. `M` is
//! computed here by LU on the bordered system (`oracle`), and never from the
//! model's factor or its projection.

use super::{EwRidge, EwRidgeCfg};
use crate::{Decay, LinearConstraints, OnlineModel, TargetGaps, oracle};

const K: usize = 3;
const RIDGE: f64 = 2.0;
const PRIOR_WEIGHT: f64 = 5.0;
const ROWS: usize = 30;

/// `x_1 + x_2 = 0.5`.
fn equality() -> LinearConstraints {
    LinearConstraints {
        matrix: vec![vec![1.0, 1.0, 0.0]],
        rhs: vec![0.5],
    }
}

/// Rows of spread `0.4`, `0.9` and `1.3` about `0.2`, `-0.1` and `0.3`, with
/// a target linear in them: the slopes and `Λ` are then of comparable size
/// to the Gram, so each penalty term moves `edf` by far more than rounding.
fn rows() -> Vec<(Vec<f64>, f64)> {
    (0..ROWS)
        .map(|i| {
            let t = i as f64;
            let x = vec![
                0.2 + 0.4 * (1.7 * t).sin(),
                -0.1 + 0.9 * (2.3 * t + 0.4).cos(),
                0.3 + 1.3 * (0.9 * t + 1.1).sin(),
            ];
            let y = 1.0 + 0.8 * x[0] - 0.3 * x[1] + 0.5 * x[2] + 0.1 * (5.0 * t).cos();
            (x, y)
        })
        .collect()
}

fn cfg() -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: K,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        ridge: vec![RIDGE],
        feature_sets: vec![],
        standardize: false,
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
        constraints: Some(equality()),
        evidence: None,
        constraint: None,
        prior_weight: None,
        prior_include_intercept: true,
    }
}

fn fitted(cfg: EwRidgeCfg, dynamic: Option<Vec<f64>>) -> EwRidge {
    let mut m = EwRidge::new(cfg).unwrap();
    if let Some(prior) = dynamic {
        m.set_dynamic_prior(Some(vec![prior])).unwrap();
    }
    for (x, y) in rows() {
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    m
}

/// `M`, row-major `n x n`, of `[a, cᵀ; c, 0]`, for one equality `c`.
fn sensitivity(a: &[f64], c: &[f64]) -> Vec<f64> {
    let n = c.len();
    let size = n + 1;
    let mut kkt = vec![0.0; size * size];
    for i in 0..n {
        kkt[i * size..i * size + n].copy_from_slice(&a[i * n..(i + 1) * n]);
        kkt[n * size + i] = c[i];
        kkt[i * size + n] = c[i];
    }
    let mut m = vec![0.0; n * n];
    for j in 0..n {
        let mut e = vec![0.0; size];
        e[j] = 1.0;
        let column = oracle::solve(&kkt, &e);
        for i in 0..n {
            m[i * n + j] = column[i];
        }
    }
    m
}

/// `(M G)_ii` for every `i`.
fn shares(a: &[f64], g: &[f64], c: &[f64]) -> Vec<f64> {
    let n = c.len();
    let m = sensitivity(a, c);
    (0..n)
        .map(|i| (0..n).map(|j| m[i * n + j] * g[j * n + i]).sum())
        .collect()
}

/// The coefficients of the bordered system `[a, cᵀ; c, 0] [β; λ] = [b; d]`,
/// which pins that the system built here is the model's.
fn solution(a: &[f64], b: &[f64], c: &[f64], d: f64) -> Vec<f64> {
    let n = c.len();
    let size = n + 1;
    let mut kkt = vec![0.0; size * size];
    for i in 0..n {
        kkt[i * size..i * size + n].copy_from_slice(&a[i * n..(i + 1) * n]);
        kkt[n * size + i] = c[i];
        kkt[i * size + n] = c[i];
    }
    let mut rhs = b.to_vec();
    rhs.push(d);
    oracle::solve(&kkt, &rhs)[..n].to_vec()
}

fn close(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-9 * want.abs().max(1.0),
        "{what}: {got} vs {want}"
    );
}

/// A penalty of `RIDGE` on the slopes of a centred fit: the intercept is
/// eliminated and counts 1 toward `edf`, and the slopes count `tr(M G)`.
#[test]
fn edf_and_shares_under_an_equality_are_the_traces_of_the_sensitivity() {
    let m = fitted(cfg(), None);
    let data = rows();
    let w = data.len() as f64;
    let mut mean = [0.0; K];
    let mut y_mean = 0.0;
    for (x, y) in &data {
        for i in 0..K {
            mean[i] += x[i] / w;
        }
        y_mean += y / w;
    }
    let mut g = vec![0.0; K * K];
    let mut b = vec![0.0; K];
    for (x, y) in &data {
        for i in 0..K {
            b[i] += (x[i] - mean[i]) * (y - y_mean) / w;
            for j in 0..K {
                g[i * K + j] += (x[i] - mean[i]) * (x[j] - mean[j]) / w;
            }
        }
    }
    let mut a = g.clone();
    for i in 0..K {
        a[i * K + i] += RIDGE;
    }
    let c = &equality().matrix[0];
    let beta = &m.coefficients().unwrap()[0];
    for (i, want) in solution(&a, &b, c, 0.5).iter().enumerate() {
        close(beta[i + 1], *want, "premise: the fit is of this system");
    }
    let share = shares(&a, &g, c);
    for (i, want) in share.iter().enumerate() {
        close(m.ready.support_at(0)[i + 1], *want, "share");
    }
    close(m.ready.edf_at(0), 1.0 + share.iter().sum::<f64>(), "edf");
}

/// A sum-scale penalty with a dynamic prior that leaves the intercept out:
/// the intercept is a column of the system, penalized at `ρ` alone, while each
/// slope takes `ρ + τ`. `edf` is `tr(M G)` over every column, and nothing is
/// added for the intercept.
#[test]
fn edf_charges_an_intercept_the_penalty_it_takes_and_the_slopes_theirs() {
    let mut c = cfg();
    c.ridge_scale = true;
    c.prior_weight = Some(PRIOR_WEIGHT);
    c.prior_include_intercept = false;
    let prior = vec![0.1, 1.2, -0.4, 0.7];
    let m = fitted(c, Some(prior.clone()));
    let n = K + 1;
    let data = rows();
    let mut g = vec![0.0; n * n];
    let mut b = vec![0.0; n];
    for (x, y) in &data {
        let z = [1.0, x[0], x[1], x[2]];
        for i in 0..n {
            b[i] += z[i] * y;
            for j in 0..n {
                g[i * n + j] += z[i] * z[j];
            }
        }
    }
    // The rows' weights are 1, so a sum-scale penalty is `ρ` rows.
    let mut a = g.clone();
    a[0] += RIDGE;
    for i in 1..n {
        a[i * n + i] += RIDGE + PRIOR_WEIGHT;
        b[i] += PRIOR_WEIGHT * prior[i];
    }
    let mut c_full = vec![0.0; n];
    c_full[1..].copy_from_slice(&equality().matrix[0]);
    let beta = &m.coefficients().unwrap()[0];
    for (i, want) in solution(&a, &b, &c_full, 0.5).iter().enumerate() {
        close(beta[i], *want, "premise: the fit is of this system");
    }
    let share = shares(&a, &g, &c_full);
    for (i, want) in share.iter().enumerate().skip(1) {
        close(m.ready.support_at(0)[i], *want, "share");
    }
    close(m.ready.edf_at(0), share.iter().sum::<f64>(), "edf");
}
