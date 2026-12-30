//! A system the pivot floor refuses is solved raised, or its fit withheld
//! (`singular`'s module docs), checked against the same model on the
//! independent columns alone and against an LU (`oracle`).

use super::tests::cfg_of;
use super::*;
use crate::{Reason, oracle};

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

type Row = (Vec<f64>, f64);

fn cfg(k: usize) -> ExpectileCfg {
    ExpectileCfg {
        ridge: 0.0,
        min_weight: 0.0,
        decay: Decay::Halflife(20.0),
        ..cfg_of(k, 0.8)
    }
}

/// `x0`, `x0 + gap(i) z` and a third column, the target `slope(i) x0 + load z
/// + x2 / 2` and noise.
fn rows(
    n: usize,
    gap: impl Fn(usize) -> f64,
    slope: impl Fn(usize) -> f64,
    load: f64,
    seed: u64,
) -> Vec<Row> {
    let mut s = seed;
    (0..n)
        .map(|i| {
            let [a, z, c, e] = std::array::from_fn(|_| lcg(&mut s));
            (
                vec![a, a + gap(i) * z, c],
                slope(i) * a + load * z + 0.5 * c + 0.2 * e,
            )
        })
        .collect()
}

fn fed(c: &ExpectileCfg, rows: &[Row]) -> (Expectile, Vec<Step>) {
    let mut m = Expectile::new(c.clone()).unwrap();
    let steps = rows
        .iter()
        .map(|(x, y)| m.step(x, &[Some(*y)], 1.0, 1.0))
        .collect();
    (m, steps)
}

/// Without the copy.
fn alone(rows: &[Row]) -> Vec<Row> {
    rows.iter().map(|(x, y)| (vec![x[0], x[2]], *y)).collect()
}

fn windowed(mut c: ExpectileCfg, n: usize) -> ExpectileCfg {
    c.window_rows = Some(n);
    c.decay = Decay::Halflife(f64::INFINITY);
    c
}

/// A pair that becomes one column goes on being fitted: the fit follows the
/// target as the one column's does, where it kept the last fit made while
/// they were two.
#[test]
fn a_pair_that_becomes_a_copy_goes_on_being_fitted() {
    let slope = |i: usize| if i < 900 { 1.0 } else { 3.0 };
    for intercept in [true, false] {
        {
            let rows = rows(1200, |i| f64::from(i < 200), slope, 0.0, 3);
            let mut c = cfg(3);
            c.fit_intercept = intercept;
            let (m, steps) = fed(&c, &rows);
            let mut c2 = cfg(2);
            c2.fit_intercept = intercept;
            let (_, one) = fed(&c2, &alone(&rows));
            for (i, (a, b)) in steps.iter().zip(&one).enumerate().skip(1100) {
                let gap = (a.pred[0] - b.pred[0]).abs();
                assert!(gap < 1e-4, "{intercept}, row {i}: {gap}");
            }
            assert!(m.solve_failures > 0);
        }
    }
}

/// A pair that is one column from the first row has a fit, by the one pass,
/// a refit of the first rows, or a window, and it is the one column's.
#[test]
fn a_copied_pair_is_fitted_from_the_start() {
    let rows = rows(400, |_| 0.0, |_| 1.0, 0.0, 4);
    for intercept in [true, false] {
        for form in 0..3 {
            let of = |k: usize| {
                let mut c = cfg(k);
                c.fit_intercept = intercept;
                match form {
                    1 => c.refit_rows = 60,
                    2 => c = windowed(c, 50),
                    _ => {}
                }
                c
            };
            let what = format!("{intercept}, form {form}");
            let (m, steps) = fed(&of(3), &rows);
            let (n, one) = fed(&of(2), &alone(&rows));
            for (i, (a, b)) in steps.iter().zip(&one).enumerate().skip(300) {
                let gap = (a.pred[0] - b.pred[0]).abs();
                assert!(gap < 1e-4, "{what}, row {i}: {gap}");
            }
            let off = usize::from(intercept);
            let (a, b) = (&m.coefficients()[0][off..], &n.coefficients()[0][off..]);
            assert!((a[0] + a[1] - b[0]).abs() < 1e-4, "{what}: {a:?} {b:?}");
            assert!((a[0] - a[1]).abs() < 1e-3, "{what}: split {a:?}");
            assert_eq!(
                m.refit.iter().any(|r| r.failed),
                n.refit.iter().any(|r| r.failed)
            );
        }
    }
}

/// A near pair the floor refuses and the condition does not is solved as
/// given: the least-squares coefficients to the digits its condition leaves.
#[test]
fn a_near_pair_inside_the_condition_is_solved_as_given() {
    let rows = rows(600, |_| 5e-7, |_| 1.0, 0.6, 5);
    let mut c = cfg(3);
    c.expectile = 0.5;
    let (m, steps) = fed(&c, &rows);
    assert!(steps[100..].iter().all(|s| s.pred[0].is_finite()));
    let g = &m.gram[0];
    let a: Vec<f64> = (0..9)
        .map(|e| g[at((e / 3).max(e % 3) + 1, (e / 3).min(e % 3) + 1)])
        .collect();
    let want = oracle::solve(&a, &m.cross[0][1..]);
    let got = &m.coefficients()[0][1..];
    // `0.6 / 5e-7`, resolved to about its condition times the rounding.
    assert!((want[1] / 1.2e6 - 1.0).abs() < 0.2, "{want:?}");
    assert!((got[1] / want[1] - 1.0).abs() < 1e-2, "{got:?} {want:?}");
    let miss: f64 = (rows[400..].iter().zip(&steps[400..]))
        .map(|((_, y), s)| (y - s.pred[0]).powi(2))
        .sum::<f64>()
        / 200.0;
    assert!(miss.sqrt() < 0.2, "{miss}");
}

/// Past the condition the difference a target needs is dropped, and the fit
/// is withheld by name, over the one pass and over a window; the one pass
/// goes on weighing its rows by it.
#[test]
fn a_needed_difference_past_the_condition_is_withheld_by_name() {
    let rows = rows(400, |_| 8e-8, |_| 1.0, 0.6, 6);
    for window in [None, Some(60)] {
        let c = window.map_or_else(|| cfg(3), |n| windowed(cfg(3), n));
        let (m, steps) = fed(&c, &rows);
        for (i, s) in steps.iter().enumerate().skip(100) {
            assert!(s.pred[0].is_nan(), "{window:?}, row {i}");
            assert_eq!(s.withheld, Reason::IllConditioned, "{window:?}, row {i}");
        }
        assert!(m.coefficients()[0].iter().all(|b| b.is_nan()));
        let read = m.predict(&rows[0].0, 1.0);
        assert_eq!(read.withheld, Reason::IllConditioned);
        if window.is_none() {
            // The upper expectile's side weights, not least squares': the
            // rows above the fit weigh 0.8, those below 0.2, and `Σ a r = 0`.
            let b = &m.beta[0];
            let (mut up, mut down) = (0.0, 0.0);
            for (x, y) in &rows[200..] {
                let r = y - dot_aug(b, x, true);
                *(if r > 0.0 { &mut up } else { &mut down }) += r.abs();
            }
            let ratio = down / up;
            assert!((2.5..6.0).contains(&ratio), "{ratio}");
        }
    }
}

/// The one pass has no noise to measure a loss by: it serves no raised fit
/// along a near dependence, though the target needs nothing there, and a
/// window, which has its rows', does.
#[test]
fn the_one_pass_serves_no_raised_fit_along_a_near_dependence() {
    let rows = rows(400, |_| 1e-9, |_| 1.0, 0.0, 12);
    let (_, steps) = fed(&cfg(3), &rows);
    for s in &steps[100..] {
        assert!(s.pred[0].is_nan() && s.withheld == Reason::IllConditioned);
    }
    let (_, steps) = fed(&windowed(cfg(3), 60), &rows);
    assert!(steps[100..].iter().all(|s| s.pred[0].is_finite()));
}

/// A stream of 30 features, two of them `1e-6` apart and the target needing
/// what is between: past the condition at that width, though not the floor.
#[test]
fn a_wide_system_past_the_condition_is_judged_above_the_floor() {
    let mut s = 11;
    let rows: Vec<Row> = (0..300)
        .map(|_| {
            let mut x: Vec<f64> = (0..30).map(|_| lcg(&mut s)).collect();
            let z = x[1];
            x[1] = x[0] + 1.2e-6 * z;
            let y = x[0] + 0.6 * z + 0.2 * lcg(&mut s);
            (x, y)
        })
        .collect();
    for intercept in [true, false] {
        for window in [None, Some(120)] {
            let mut c = cfg(30);
            c.fit_intercept = intercept;
            c.decay = Decay::Halflife(100.0);
            let c = window.map_or_else(|| c.clone(), |n| windowed(c.clone(), n));
            let (m, steps) = fed(&c, &rows);
            for s in &steps[200..] {
                let what = format!("{intercept} {window:?}");
                assert!(s.pred[0].is_nan(), "{what}");
                assert_eq!(s.withheld, Reason::IllConditioned, "{what}");
            }
            assert!(m.solve_failures > 0);
        }
    }
}

/// The two ways a system is found inside the condition agree with the
/// largest column of its inverse, by an LU, and the limit is the last bit's:
/// two unit columns `c` apart have `‖H⁻¹‖₁ = 1/(1 − c)`.
#[test]
fn a_system_holds_a_digit_up_to_the_limit() {
    let limit = crate::solve::digit_limit(2);
    let holds = |c: f64, scale: f64| {
        let a = [1.0, c * scale, scale * scale];
        let l = [1.0, c * scale, ((1.0 - c * c) * scale * scale).sqrt()];
        singular::holds_a_digit(&a, &l, 2)
    };
    for scale in [1.0, 1e-9, 1e9] {
        assert!(holds(0.0, scale) && holds(0.999, scale) && holds(1.0 - 2.0 / limit, scale));
        assert!(!holds(1.0 - 0.5 / limit, scale));
    }
    // Correlated enough that the determinant says nothing, and well inside.
    let k = 40;
    let mut a = vec![0.0; k * (k + 1) / 2];
    for i in 0..k {
        for j in 0..=i {
            a[at(i, j)] = if i == j { 1.0 } else { 0.9 };
        }
    }
    let mut l = Vec::new();
    assert!(chol_factor_floor::<true>(&a, k, &mut l));
    let det: f64 = (0..k).map(|i| l[at(i, i)].powi(2)).product();
    assert!(det * crate::solve::digit_limit(k) < 1.0);
    assert!(singular::holds_a_digit(&a, &l, k));
}

/// At a level near 0 a refit's pass weighs next to nothing but the rows under
/// the fit before, here fewer than the coefficients, though the features are
/// independent. Such a system is never raised nor its fit withheld for a
/// condition: it is solved as it is, past the limit too, or the pass fails.
/// With a copied feature the same passes are solved raised and judged.
#[test]
fn a_system_starved_by_its_sides_alone_is_not_dependent() {
    let (mut refused, mut past, mut judged) = (0, 0, 0);
    for (k, icpt) in [(3usize, true), (3, false), (31, true), (31, false)] {
        let p = k + usize::from(icpt);
        for copied in [false, true] {
            for e in 0..=32 {
                let tau = 10f64.powf(-16.0 + 0.25 * f64::from(e));
                let mut s = 17;
                let mut fit = Fit {
                    icpt,
                    ..Fit::default()
                };
                // The fit before is 0, and two rows are under it.
                for i in 0..4 * k {
                    let mut x: Vec<f64> = (0..k).map(|_| lcg(&mut s)).collect();
                    if copied {
                        x[1] = x[0];
                    }
                    let size = 1.0 + x[0] + 0.1 * lcg(&mut s).abs();
                    fit.y.push(if i < 2 { -size } else { size });
                    fit.z.extend(icpt.then_some(1.0));
                    fit.z.extend(x);
                    fit.v.push(1.0);
                }
                fit.set_penalty(p);
                let (before, mut out) = (vec![0.0; p], Vec::new());
                // As a refit does first, which finds a copy.
                assert!(fit.wls(None, p, tau, &mut out));
                let done = fit.wls(Some(&before), p, tau, &mut out);
                let what = format!("{k} {icpt} {copied} {tau:e}");
                if copied {
                    judged += usize::from(done || fit.ill);
                    continue;
                }
                assert!(!fit.ill, "{what}");
                let (mut l, mut x) = (Vec::new(), Vec::new());
                let solved = chol_solve(&fit.g, &fit.c, p, &mut l, &mut x);
                if !icpt {
                    assert_eq!(done, solved, "{what}");
                    assert!(!done || out == x, "{what}");
                }
                assert!(done || !solved, "{what}");
                refused += usize::from(!done);
                past += usize::from(solved && !singular::holds_a_digit(&fit.g, &l, p));
            }
        }
    }
    assert!(
        refused > 20 && past > 0 && judged > 20,
        "{refused} {past} {judged}"
    );
}

/// The refit whose pass fails so keeps the best fit it had, which loses no
/// more than the least-squares one it starts from.
#[test]
fn a_refit_starved_by_its_sides_keeps_its_best_fit() {
    let rows = rows(300, |_| 1.0, |_| 1.0, 0.6, 13);
    let tau = 1e-15;
    for intercept in [true, false] {
        let mut c = windowed(cfg(3), 40);
        c.fit_intercept = intercept;
        c.expectile = 0.5;
        let (squares, _) = fed(&c, &rows);
        c.expectile = tau;
        let (m, steps) = fed(&c, &rows);
        for (i, s) in steps.iter().enumerate().skip(60) {
            assert!(s.pred[0].is_finite(), "{intercept}, row {i}");
            assert_eq!(s.withheld, Reason::None, "{intercept}, row {i}");
        }
        let loss = |m: &Expectile| -> f64 {
            let b = &m.coefficients()[0];
            let of = |(x, y): &Row| {
                let r = y - dot_aug(b, x, intercept);
                side_weight(r, tau) * r * r
            };
            rows[260..].iter().map(of).sum()
        };
        assert!(loss(&m) < loss(&squares), "{intercept}");
    }
}

/// After a gap that leaves nothing but the last rows, the fit before stands
/// until the rows say more of the newest than it does.
#[test]
fn a_history_of_the_last_rows_replaces_no_fit() {
    let rows = rows(300, |_| 0.0, |_| 1.0, 0.0, 7);
    let (mut m, _) = fed(&cfg(3), &rows[..200]);
    let before = m.beta.clone();
    assert!(m.fitted[0]);
    // A gap of 100 half-lives, then rows with another slope.
    let (x, y) = &rows[200];
    m.step(x, &[Some(*y)], 2000.0, 1.0);
    assert_eq!(m.beta, before, "a row alone replaced the fit");
    let (x, y) = &rows[201];
    m.step(x, &[Some(*y)], 1.0, 1.0);
    assert_eq!(m.beta, before, "two rows replaced the fit");
    for (x, y) in &rows[202..260] {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    assert_ne!(m.beta, before);
    let b = &m.beta[0];
    assert!((b[1] + b[2] - 1.0).abs() < 0.2, "{b:?}");
}

/// A state saved while a fit is raised or withheld goes on to the bit, and a
/// row of weight 0 moves nothing.
#[test]
fn a_raised_and_a_withheld_fit_survive_a_save_and_a_row_of_no_weight() {
    for (gap, load) in [(0.0, 0.0), (8e-8, 0.6), (8e-8, 0.02)] {
        let rows = rows(260, |_| gap, |_| 1.0, load, 8);
        for form in 0..3 {
            let mut c = cfg(3);
            match form {
                1 => c = windowed(c, 40),
                2 => c.max_rows_between_solves = Some(7),
                _ => {}
            }
            let (whole, want) = fed(&c, &rows);
            let mut m = Expectile::new(c.clone()).unwrap();
            for (i, ((x, y), want)) in rows.iter().zip(&want).enumerate() {
                if i % 13 == 6 {
                    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
                    m = Expectile::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
                }
                let mut step = 1.0;
                if i % 9 == 4 {
                    m.step(x, &[Some(1e3)], 1.0, 0.0);
                    step = 0.0;
                }
                let got = m.step(x, &[Some(*y)], step, 1.0);
                let what = format!("{gap:e}, form {form}, row {i}");
                assert_eq!(got.pred[0].to_bits(), want.pred[0].to_bits(), "{what}");
                assert_eq!(got.withheld, want.withheld, "{what}");
            }
            assert_eq!(m.beta[0][0].to_bits(), whole.beta[0][0].to_bits());
            assert_eq!(m.solve_failures, whole.solve_failures);
        }
    }
}

/// An emptied window has no fit and no condition to name.
#[test]
fn a_window_left_with_too_few_rows_names_no_condition() {
    let rows = rows(200, |_| 8e-8, |_| 1.0, 0.6, 6);
    let c = windowed(cfg(3), 40);
    let (mut m, _) = fed(&c, &rows);
    assert!(m.withheld_fit(0));
    for (x, _) in &rows[..39] {
        m.step(x, &[None], 1.0, 1.0);
    }
    let read = m.predict(&rows[0].0, 1.0);
    assert!(read.pred[0].is_nan());
    assert_eq!(read.withheld, Reason::None);
}
