//! Bounded fits against their definitions: bounds that never bind fit what
//! the unbounded model does, and a solve that cannot be had is counted.

use super::sweep_af_support_tests::*;
use super::*;
use crate::Constraint;

fn wide(k: usize) -> Constraint {
    Constraint {
        lo: vec![-1e6; k],
        hi: vec![1e6; k],
        sum: None,
    }
}

#[derive(Clone, Copy, Debug)]
enum Case {
    Centred,
    Standardized,
    Origin,
    Sum,
    SumOrigin,
    Pairwise,
}

/// Bounds that bind nowhere leave the fit the unbounded one, on every path,
/// for each target and each ridge.
#[test]
fn bounds_that_never_bind_leave_the_fit_as_it_is() {
    use Case::*;
    let mut data = rows(60, 3, 2, 81);
    for (i, r) in data.iter_mut().enumerate() {
        r.w = 1.0 + (i % 3) as f64;
    }
    for case in [Centred, Standardized, Origin, Sum, SumOrigin, Pairwise] {
        let mut data = data.clone();
        if matches!(case, Pairwise) {
            // Gaps that go with the features, so the target's means are not
            // every row's.
            for r in &mut data {
                if r.x[0] > 3.0 {
                    r.y[1] = None;
                }
            }
        }
        let mut c = cfg(3, 2);
        c.fit_intercept = !matches!(case, Origin | SumOrigin);
        c.standardize = matches!(case, Standardized);
        c.ridge_scale = matches!(case, Sum | SumOrigin);
        c.ridge = if c.ridge_scale {
            vec![0.7]
        } else {
            vec![0.1, 0.9]
        };
        if c.ridge_scale {
            let n = 3 + usize::from(c.fit_intercept);
            c.coef_prior = Some(vec![vec![0.5; n], vec![-0.25; n]]);
        }
        if matches!(case, Pairwise) {
            c.target_gaps = TargetGaps::Pairwise;
        }
        let nc = c.ridge.len();
        let mut free = EwRidge::new(c.clone()).unwrap();
        c.constraint = Some(wide(3));
        let mut held = EwRidge::new(c).unwrap();
        feed(&mut free, &data);
        feed(&mut held, &data);
        let (a, b) = (free.coefficients().unwrap(), held.coefficients().unwrap());
        assert_eq!(a.len(), 2 * nc);
        for (slot, (a, b)) in a.iter().zip(b).enumerate() {
            for (i, (a, b)) in a.iter().zip(b).enumerate() {
                assert_eq!(a.is_nan(), b.is_nan(), "{case:?} slot {slot} col {i}");
                if a.is_finite() {
                    assert_close(*b, *a, 1e-8, &format!("{case:?} slot {slot} col {i}"));
                }
            }
        }
        assert!(a.iter().flatten().all(|v| v.is_finite()), "{case:?}");
        assert_eq!(held.solve_failures, 0, "{case:?}");
    }
}

/// Two equal columns at `ridge = 0` leave a singular system: each solve of
/// it under bounds counts one failure more than without them, with and
/// without an intercept.
#[test]
fn a_singular_bounded_system_is_counted_at_every_solve() {
    for intercept in [true, false] {
        let mut c = cfg(2, 1);
        c.fit_intercept = intercept;
        c.ridge = vec![0.0];
        let mut free = EwRidge::new(c.clone()).unwrap();
        c.constraint = Some(wide(2));
        let mut held = EwRidge::new(c).unwrap();
        for i in 0..8 {
            let x = f64::from(i % 3) - 0.75;
            let y = [Some(x + 0.25 * f64::from(i % 2))];
            free.step(&[x, x], &y, 1.0, 1.0);
            held.step(&[x, x], &y, 1.0, 1.0);
        }
        for again in 0..2 {
            let (f, h) = (free.solve_failures, held.solve_failures);
            free.solve_fit();
            held.solve_fit();
            // The bounded solve counts its own failure over the unbounded's.
            assert_eq!(
                held.solve_failures - h,
                free.solve_failures - f + 1,
                "{intercept} {again}"
            );
        }
    }
}

/// Under the sum-scaled ridge a target that joins late is solved from a
/// start that is not its missing fit, and fits what the unbounded model
/// does.
#[test]
fn a_late_target_is_solved_from_a_finite_start() {
    for gaps in [TargetGaps::OwnRows, TargetGaps::Pairwise] {
        let mut data = rows(30, 2, 2, 82);
        for r in data.iter_mut().take(10) {
            r.y[1] = None;
        }
        let mut c = cfg(2, 2);
        c.ridge_scale = true;
        c.ridge = vec![0.4];
        c.target_gaps = gaps;
        let mut free = EwRidge::new(c.clone()).unwrap();
        c.constraint = Some(wide(2));
        let mut held = EwRidge::new(c).unwrap();
        for (at, r) in data.iter().enumerate() {
            feed(&mut free, std::slice::from_ref(r));
            feed(&mut held, std::slice::from_ref(r));
            let (Some(a), Some(b)) = (free.coefficients(), held.coefficients()) else {
                continue;
            };
            for (a, b) in a.iter().zip(b) {
                for (a, b) in a.iter().zip(b) {
                    assert_eq!(a.is_nan(), b.is_nan(), "{gaps:?} row {at}");
                    if a.is_finite() {
                        assert_close(*b, *a, 1e-8, &format!("{gaps:?} row {at}"));
                    }
                }
            }
        }
        assert!(held.coefficients().unwrap()[1][1].is_finite());
    }
}

/// A pull towards a prior past the doubles has no finite answer: each bounded
/// solve of each target counts one failure over the unbounded solve's.
#[test]
fn a_bounded_solve_past_the_doubles_is_counted() {
    for (intercept, standardize, sum) in [
        (true, false, false),
        (true, true, false),
        (false, false, false),
        (false, true, false),
        (true, false, true),
        (false, false, true),
    ] {
        for prior in [false, true] {
            let what = format!("{intercept} {standardize} {sum} {prior}");
            let mut c = cfg(2, 2);
            c.fit_intercept = intercept;
            c.standardize = standardize;
            c.ridge_scale = sum;
            c.ridge = vec![1e200];
            c.prior_weight = prior.then_some(2.0);
            let n = 2 + usize::from(intercept);
            c.coef_prior = Some(vec![vec![1e200; n]; 2]);
            let mut free = EwRidge::new(c.clone()).unwrap();
            c.constraint = Some(wide(2));
            let mut held = EwRidge::new(c).unwrap();
            if prior {
                free.set_dynamic_prior_flat(Some(&vec![0.5; 2 * n]));
                held.set_dynamic_prior_flat(Some(&vec![0.5; 2 * n]));
            }
            let data = rows(8, 2, 2, 83);
            feed(&mut free, &data);
            feed(&mut held, &data);
            for _ in 0..2 {
                let (f, h) = (free.solve_failures, held.solve_failures);
                free.solve_fit();
                held.solve_fit();
                assert_eq!(
                    held.solve_failures - h,
                    free.solve_failures - f + 2,
                    "{what}"
                );
            }
        }
    }
}

/// A bounded solve that fails after one that did not leaves that fit in
/// place: under the sum scale a row heavy enough puts the ridge past the
/// doubles.
#[test]
fn a_failed_bounded_solve_keeps_the_earlier_fit() {
    for intercept in [true, false] {
        for prior in [false, true] {
            let mut c = cfg(2, 2);
            c.fit_intercept = intercept;
            c.ridge_scale = true;
            c.ridge = vec![1e300];
            c.prior_weight = prior.then_some(2.0);
            c.constraint = Some(wide(2));
            let mut m = EwRidge::new(c).unwrap();
            if prior {
                let n = 2 * (2 + usize::from(intercept));
                m.set_dynamic_prior_flat(Some(&vec![0.5; n]));
            }
            feed(&mut m, &rows(8, 2, 2, 84));
            m.step(&[0.5, -0.5], &[Some(1.0), Some(2.0)], 1.0, 1e100);
            let before = m.coefficients().unwrap().to_vec();
            assert!(before.iter().flatten().all(|v| v.is_finite()));
            let failures = m.solve_failures;
            m.solve_fit();
            assert!(m.solve_failures > failures, "{intercept} {prior}");
            let after = m.coefficients().unwrap().to_vec();
            assert_eq!(after, before, "{intercept} {prior}");
        }
    }
}
