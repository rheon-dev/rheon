//! Bounded fits under a dynamic prior, against what they must be: bounds
//! that never bind change nothing, a binding bound is met, a column of zeros
//! is fit by the prior alone, and linear constraints project the prior.

use super::sweep_af_support_tests::*;
use super::*;
use crate::{Constraint, LinearConstraints};

fn bounds(k: usize, lo: f64, hi: f64) -> Constraint {
    Constraint {
        lo: vec![lo; k],
        hi: vec![hi; k],
        sum: None,
    }
}

fn prior_cfg(intercept: bool, standardize: bool, sum: bool, include: bool) -> EwRidgeCfg {
    let mut c = cfg(2, 2);
    c.fit_intercept = intercept;
    c.standardize = standardize;
    c.ridge_scale = sum;
    c.ridge = vec![0.6];
    c.prior_weight = Some(3.0);
    c.prior_include_intercept = include;
    let n = 2 + usize::from(intercept);
    c.coef_prior = Some(vec![vec![0.3; n], vec![-0.2; n]]);
    c
}

/// Features of spread far from 1, so a scaled bound is not the unscaled one.
fn spread_rows() -> Vec<Row> {
    let mut data = rows(40, 2, 2, 91);
    for (i, r) in data.iter_mut().enumerate() {
        r.x[0] = 4.0 * r.x[0] + 1.0;
        r.x[1] = 0.25 * r.x[1] - 2.0;
        r.w = 1.0 + (i % 2) as f64;
        if i < 9 {
            r.y[1] = None;
        }
    }
    data
}

#[test]
fn bounds_that_never_bind_leave_a_prior_fit_as_it_is() {
    for intercept in [true, false] {
        for standardize in [false, true] {
            for (sum, include) in [(false, true), (false, false), (true, true), (true, false)] {
                if (sum && standardize) || (!intercept && !include) {
                    continue;
                }
                let mut c = prior_cfg(intercept, standardize, sum, include);
                let n = 2 * (2 + usize::from(intercept));
                let prior: Vec<f64> = (0..n).map(|i| 0.5 + 0.25 * i as f64).collect();
                let mut free = EwRidge::new(c.clone()).unwrap();
                c.constraint = Some(bounds(2, -1e6, 1e6));
                let mut held = EwRidge::new(c).unwrap();
                free.set_dynamic_prior_flat(Some(&prior));
                held.set_dynamic_prior_flat(Some(&prior));
                for (at, r) in spread_rows().iter().enumerate() {
                    feed(&mut free, std::slice::from_ref(r));
                    feed(&mut held, std::slice::from_ref(r));
                    let (Some(a), Some(b)) = (free.coefficients(), held.coefficients()) else {
                        continue;
                    };
                    for (slot, (a, b)) in a.iter().zip(b).enumerate() {
                        for (i, (a, b)) in a.iter().zip(b).enumerate() {
                            let what = format!(
                                "intercept {intercept} std {standardize} sum {sum} include \
                                 {include} row {at} slot {slot} col {i}"
                            );
                            assert_eq!(a.is_nan(), b.is_nan(), "{what}");
                            if a.is_finite() {
                                assert_close(*b, *a, 1e-7, &what);
                            }
                        }
                    }
                }
                assert_eq!(held.solve_failures, 0);
            }
        }
    }
}

/// A bound below the free slopes is where they end up, in the features' own
/// units, however the solve scales them.
#[test]
fn a_binding_bound_is_met_in_the_features_units() {
    for intercept in [true, false] {
        for standardize in [false, true] {
            let mut c = prior_cfg(intercept, standardize, false, true);
            c.constraint = Some(bounds(2, -0.01, 0.01));
            let mut m = EwRidge::new(c).unwrap();
            let n = 2 * (2 + usize::from(intercept));
            m.set_dynamic_prior_flat(Some(&vec![5.0; n]));
            let off = usize::from(intercept);
            for (at, r) in spread_rows().iter().enumerate() {
                feed(&mut m, std::slice::from_ref(r));
                let Some(beta) = m.coefficients() else {
                    continue;
                };
                for b in beta {
                    for &v in &b[off..] {
                        assert!(
                            v.is_finite() && v.abs() <= 0.01 + 1e-12,
                            "{intercept} {standardize} {at} {v}"
                        );
                    }
                }
            }
            // A prior and data both above the bound pin the slope to it.
            let b = &m.coefficients().unwrap()[0];
            assert!(
                b[off..].iter().any(|v| (v - 0.01).abs() < 1e-12),
                "{intercept} {standardize} {b:?}"
            );
            assert_eq!(m.solve_failures, 0);
        }
    }
}

#[test]
fn a_column_of_zeros_is_fit_by_the_prior() {
    for standardize in [true, false] {
        let mut c = cfg(2, 1);
        c.fit_intercept = false;
        c.standardize = standardize;
        c.ridge = vec![0.0];
        c.prior_weight = Some(3.0);
        c.constraint = Some(bounds(2, -9.0, 9.0));
        let mut m = EwRidge::new(c).unwrap();
        m.set_dynamic_prior_flat(Some(&[0.5, 4.0]));
        for i in 0..12 {
            let x = f64::from(i % 3) - 0.5;
            m.step(&[x, 0.0], &[Some(2.0 * x)], 1.0, 1.0);
        }
        let b = &m.coefficients().unwrap()[0];
        assert_close(b[1], 4.0, 1e-12, &format!("{standardize}"));
    }
}

/// Before any row the fit is the prior, projected onto the constraints.
#[test]
fn a_cold_fit_is_the_prior_projected_onto_its_constraints() {
    for intercept in [true, false] {
        let mut c = cfg(3, 1);
        c.fit_intercept = intercept;
        c.prior_weight = Some(2.0);
        c.constraints = Some(LinearConstraints {
            matrix: vec![vec![1.0, 1.0, 1.0], vec![1.0, -1.0, 0.0]],
            rhs: vec![3.0, 1.0],
        });
        let m = EwRidge::new(c).unwrap();
        let off = usize::from(intercept);
        let mut bp = vec![7.0; off];
        bp.extend([4.0, 1.0, 1.0]);
        let mut out = vec![f64::NAN; 3 + off];
        assert!(m.cold_start_beta(&bp, &mut out));
        // `b - R'(RR')^-1 (Rb - r)`: the rows of `R` are orthogonal.
        let want = [4.0 - 1.0 - 1.0, 1.0 - 1.0 + 1.0, 1.0 - 1.0];
        for (i, w) in want.iter().enumerate() {
            assert_close(out[off + i], *w, 1e-12, &format!("{intercept} {i}"));
        }
        if intercept {
            assert_eq!(out[0], 7.0);
        }
    }
}

/// A prior far past either bound pins every slope there, and a sum over the
/// slopes is met, in the features' own units.
#[test]
fn a_prior_past_a_bound_pins_the_slopes_to_it() {
    for intercept in [true, false] {
        for standardize in [false, true] {
            for (lo, hi, sum, pull) in [
                (-0.01, 0.01, None, 5.0),
                (-0.01, 0.01, None, -5.0),
                (-2.0, 2.0, Some(0.5), 5.0),
                (-2.0, 2.0, Some(-1.0), -5.0),
            ] {
                let what = format!("{intercept} {standardize} {sum:?} {pull}");
                let mut c = prior_cfg(intercept, standardize, false, true);
                c.prior_weight = Some(1e5);
                let mut held = bounds(2, lo, hi);
                held.sum = sum;
                c.constraint = Some(held);
                let mut m = EwRidge::new(c).unwrap();
                let n = 2 * (2 + usize::from(intercept));
                m.set_dynamic_prior_flat(Some(&vec![pull; n]));
                let off = usize::from(intercept);
                for r in &spread_rows() {
                    m.step(&r.x, &r.y, 1.0, r.w);
                    let Some(beta) = m.coefficients() else {
                        continue;
                    };
                    let b = &beta[0][off..];
                    if b.iter().any(|v| v.is_nan()) {
                        continue;
                    }
                    for &v in b {
                        assert!(v >= lo - 1e-9 && v <= hi + 1e-9, "{what} {v}");
                    }
                    if let Some(s) = sum {
                        assert_close(b[0] + b[1], s, 1e-9, &what);
                    }
                }
                let b = &m.coefficients().unwrap()[0][off..];
                assert!(b.iter().all(|v| v.is_finite()), "{what} {b:?}");
                if sum.is_none() {
                    let edge = if pull > 0.0 { hi } else { lo };
                    for &v in b {
                        assert_close(v, edge, 1e-9, &what);
                    }
                }
                assert_eq!(m.solve_failures, 0, "{what}");
            }
        }
    }
}

/// A target whose prior arrives after its first solve, with no fit to start
/// from, is solved as the unbounded model solves it.
#[test]
fn a_prior_that_arrives_late_is_solved_from_it() {
    for (intercept, sum, standardize) in [
        (true, true, false),
        (false, true, false),
        (true, false, false),
        (true, false, true),
        (false, false, false),
        (false, false, true),
    ] {
        let what = format!("{intercept} {sum} {standardize}");
        let mut c = prior_cfg(intercept, standardize, sum, true);
        let mut free = EwRidge::new(c.clone()).unwrap();
        c.constraint = Some(bounds(2, -1e6, 1e6));
        let mut held = EwRidge::new(c).unwrap();
        let k = 2 + usize::from(intercept);
        let mut prior = vec![0.5; k];
        prior.extend(vec![f64::NAN; k]);
        free.set_dynamic_prior_flat(Some(&prior));
        held.set_dynamic_prior_flat(Some(&prior));
        for (at, r) in spread_rows().iter().enumerate() {
            if at == 9 {
                free.set_dynamic_prior_flat(Some(&vec![0.5; 2 * k]));
                held.set_dynamic_prior_flat(Some(&vec![0.5; 2 * k]));
            }
            free.step(&r.x, &r.y, 1.0, r.w);
            held.step(&r.x, &r.y, 1.0, r.w);
            let (Some(a), Some(b)) = (free.coefficients(), held.coefficients()) else {
                continue;
            };
            for (a, b) in a.iter().flatten().zip(b.iter().flatten()) {
                assert_eq!(a.is_nan(), b.is_nan(), "{what} row {at}");
                if a.is_finite() {
                    assert_close(*b, *a, 1e-7, &format!("{what} row {at}"));
                }
            }
        }
        assert!(
            held.coefficients().unwrap()[1]
                .iter()
                .all(|v| v.is_finite()),
            "{what}"
        );
    }
}

/// A slot whose solve failed has no fit, and the next solve starts from the
/// prior and succeeds.
#[test]
fn a_solve_after_a_failed_one_has_a_fit_again() {
    for (intercept, standardize) in [(false, false), (true, false), (false, true), (true, true)] {
        let what = format!("{intercept} {standardize}");
        let mut c = prior_cfg(intercept, standardize, false, true);
        c.constraint = Some(bounds(2, -1e6, 1e6));
        let mut m = EwRidge::new(c).unwrap();
        let n = 2 * (2 + usize::from(intercept));
        // `tau` times it is past the doubles.
        m.set_dynamic_prior_flat(Some(&vec![1e308; n]));
        let data = rows(12, 2, 2, 92);
        for r in data.iter().take(6) {
            m.step(&r.x, &r.y, 1.0, r.w);
        }
        assert!(m.solve_failures > 0, "{what}");
        m.set_dynamic_prior_flat(Some(&vec![0.5; n]));
        for r in data.iter().skip(6) {
            m.step(&r.x, &r.y, 1.0, r.w);
        }
        for slot in m.coefficients().unwrap() {
            assert!(slot.iter().all(|v| v.is_finite()), "{what} {slot:?}");
        }
    }
}
