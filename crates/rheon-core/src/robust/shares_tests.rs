//! What a fit's coefficients owe the rows ([`super::shares`]) and the penalty
//! its robust errors are read with, under the refined solve (PLAN 1089).

use super::row_curvature_tests::{Draws, Row, cfg, close, model, raw_sums};
use super::*;
use crate::{OnlineModel, oracle};

/// Rows whose second feature is the first but for a hundredth of its size at
/// most, so that the ridge holds part of what tells them apart.
fn near_repeat(apart: f64) -> Vec<Row> {
    let mut d = Draws(8);
    (0..300)
        .map(|_| {
            let x = d.normal();
            let second = x + apart * d.normal();
            ([x, second], 1.0 + x + d.normal(), 1.0)
        })
        .collect()
}

/// `1 − λ²(A⁻²)_jj` under the curvature's scales and `1 − λ(A⁻¹)_jj` without
/// them, `A` the scaled system solved by faer's LU from the raw sums; and the
/// share is what the coefficient keeps of the rows' own solution.
#[test]
fn the_shares_are_the_solves_own() {
    for apart in [1e-1, 1e-2, 1e-3] {
        for (intercept, curvature) in [(true, true), (false, true), (true, false)] {
            let mut m = model(cfg(RobustLoss::Huber { delta: 1.345 }, intercept, 100.0));
            if !curvature {
                m.set_ridge_relative(true).unwrap();
            }
            for (x, y, w) in near_repeat(apart) {
                m.step(&x, &[Some(y)], 1.0, w);
            }
            let (a, _, _) = raw_sums(&m);
            let (k, c, ridge) = (m.cfg.k_total(), usize::from(intercept), m.cfg.ridge);
            let mean = |i: usize| if c == 1 { a[i] } else { 0.0 };
            let s: Vec<f64> = (0..2)
                .map(|i| {
                    (if c == 1 {
                        m.spread[0].var(i)
                    } else {
                        m.spread[0].raw(i)
                    })
                    .sqrt()
                })
                .collect();
            let mut sys = vec![0.0; 4];
            for (i, j) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let cov = a[(i + c) * k + j + c] - mean(i + c) * mean(j + c);
                sys[i * 2 + j] = cov / (s[i] * s[j]) + if i == j { ridge } else { 0.0 };
            }
            let shares = m.support_coef().unwrap();
            for j in 0..2 {
                let mut e = [0.0; 2];
                e[j] = 1.0;
                let inv = oracle::solve(&sys, &e);
                let held = if curvature {
                    ridge * ridge * inv.iter().map(|v| v * v).sum::<f64>()
                } else {
                    ridge * inv[j]
                };
                let at = format!("{apart} {intercept} {curvature} {j}");
                close(1.0 - shares[0][j + c], held, 1e-6_f64.max(1e-12 / held), at);
            }
            assert_eq!(m.bread_penalty_refined(), curvature);
            let back = Robust::restore(&m.state()).unwrap();
            assert_eq!(Fit(back.support_coef().unwrap()), Fit(shares));
        }
    }
}
