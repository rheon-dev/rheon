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

/// A raised system `A x = b` judged by the module docs' definition, through
/// an LU: `rise ν / (0.01 p rss)`, above 1 where the fit is withheld. `z` are
/// the columns solved for, centred beside an intercept as `y` is, `c` the
/// rows' weights and `p` the coefficients fitted.
fn loss_by_definition(z: &[Vec<f64>], y: &[f64], c: &[f64], p: f64) -> f64 {
    let k = z[0].len();
    let rows = || z.iter().zip(y).zip(c);
    let sum = |of: &dyn Fn(&[f64], f64) -> f64| {
        oracle::sum(rows().map(|((z, y), c)| c * of(z, *y))) // `Σ c f(z, y)`
    };
    let mut a: Vec<f64> = (0..k * k)
        .map(|e| sum(&|z, _| z[e / k] * z[e % k]))
        .collect();
    let b: Vec<f64> = (0..k).map(|i| sum(&|z, y| z[i] * y)).collect();
    // The first raise, which a pair `8e-8` apart is brought inside by.
    let r: Vec<f64> = (0..k).map(|i| 1e-12 * a[i * k + i]).collect();
    (0..k).for_each(|i| a[i * k + i] += r[i]);
    let x = oracle::solve(&a, &b);
    let left: Vec<f64> = r.iter().zip(&x).map(|(r, x)| r * x).collect();
    let d = oracle::solve(&a, &left);
    let rise = oracle::sum((0..k).map(|i| r[i] * d[i] * (x[i] + d[i])));
    let explained = oracle::sum((0..k).map(|i| (b[i] + left[i]) * x[i]));
    let rss = (sum(&|_, y| y * y) - explained).max(0.0);
    let kish = c.iter().sum::<f64>().powi(2) / c.iter().map(|c| c * c).sum::<f64>();
    rise * (kish - p) / (0.01 * p * rss)
}

/// A refit's pass withholds a raised fit where its loss passes a tenth of a
/// standard error of the rows as their sides weigh them, and no sooner,
/// through the origin and beside an intercept, whatever the target's level.
#[test]
fn a_raised_pass_is_withheld_at_the_loss_of_its_own_weights() {
    let (tau, n) = (0.8, 60);
    for (icpt, level) in [(false, 0.0), (true, 0.0), (true, 2f64.powi(30))] {
        let (mut served, mut withheld) = (0, 0);
        for e in 0..240 {
            // The target's part between the pair, from far under the noise.
            let load = 1e-3 * 10f64.powf(f64::from(e) / 80.0);
            let mut s = 23;
            let mut fit = Fit {
                icpt,
                ..Fit::default()
            };
            let mut z = Vec::new();
            for _ in 0..n {
                let [a, b, c, noise, w] = std::array::from_fn(|_| lcg(&mut s));
                let y = 0.4 + a + load * b + 0.5 * c + 0.2 * noise;
                // To a multiple of `2⁻²⁰`, so that the level moves no bit.
                fit.y.push((y * 1_048_576.0).round() / 1_048_576.0);
                z.push(vec![a, a + 8e-8 * b, c]);
                fit.z.extend(icpt.then_some(1.0));
                fit.z.extend(z.last().unwrap());
                fit.v.push(1.0 + 0.8 * w);
            }
            // The fit whose sides the pass weighs the rows by.
            let slopes = [0.7, 0.1, -0.3];
            let c: Vec<f64> = (0..n)
                .map(|i| {
                    let at = f64::from(u8::from(icpt)) * 0.25;
                    let r =
                        fit.y[i] - at - z[i].iter().zip(slopes).map(|(z, b)| z * b).sum::<f64>();
                    fit.v[i] * if r > 0.0 { tau } else { 1.0 - tau }
                })
                .collect();
            let mut y = fit.y.clone();
            if icpt {
                let mean = |of: &dyn Fn(usize) -> f64| {
                    oracle::sum((0..n).map(|i| c[i] * of(i))) / c.iter().sum::<f64>()
                };
                let (ybar, m) = (mean(&|i| y[i]), [0, 1, 2].map(|q| mean(&|i| z[i][q])));
                y.iter_mut().for_each(|y| *y -= ybar);
                (z.iter_mut()).for_each(|z| z.iter_mut().zip(m).for_each(|(z, m)| *z -= m));
            }
            let p = 3 + usize::from(icpt);
            let loss = loss_by_definition(&z, &y, &c, p as f64);
            fit.y.iter_mut().for_each(|y| *y += level);
            fit.set_penalty(p);
            let mut before: Vec<f64> = icpt.then_some(level + 0.25).into_iter().collect();
            before.extend(slopes);
            let mut out = Vec::new();
            fit.wls(None, p, tau, &mut out);
            assert_eq!(fit.dependent, Some(true));
            let done = fit.wls(Some(&before), p, tau, &mut out);
            assert_eq!(done, !fit.ill);
            // The raised system's own error, at a condition of about 1e12.
            if (loss - 1.0).abs() > 0.01 {
                assert_eq!(fit.ill, loss > 1.0, "{icpt}, {level:e}, {load:e}: {loss}");
                *(if fit.ill { &mut withheld } else { &mut served }) += 1;
            }
        }
        assert!(served > 40 && withheld > 40, "{icpt}: {served} {withheld}");
    }
}

/// Features far from 0 beside an intercept fail the raw system alone: the
/// rows about their means are not dependent, and a pass its sides starve is
/// not raised there either.
#[test]
fn features_far_from_0_are_not_dependent() {
    let (n, k, p) = (12, 3, 4);
    let mut s = 29;
    let mut fit = Fit {
        icpt: true,
        ..Fit::default()
    };
    for i in 0..n {
        let x: Vec<f64> = (0..k).map(|_| lcg(&mut s)).collect();
        fit.y.push(if i < 2 {
            -1.0 - x[0].abs()
        } else {
            1.0 + x[0].abs()
        });
        fit.z.push(1.0);
        fit.z.extend(x.iter().map(|x| 8_388_608.0 + x));
        fit.v.push(1.0);
    }
    fit.set_penalty(p);
    let mut out = Vec::new();
    assert!(fit.wls(None, p, 1e-15, &mut out));
    let (mut l, mut x) = (Vec::new(), Vec::new());
    assert!(!chol_solve(&fit.g, &fit.c, p, &mut l, &mut x), "raw");
    assert_eq!(fit.dependent, Some(false));
    let _ = fit.wls(Some(&[0.0; 4]), p, 1e-15, &mut out);
    assert_eq!(fit.dependent, Some(false));
    assert!(!fit.ill);
}

/// A pass has no fit where its system has no solution in doubles, whether
/// the rows are dependent or not: only one that the sides' weights starve
/// goes on as solved.
#[test]
fn a_pass_past_the_range_of_a_double_has_no_fit() {
    let mut out = vec![7.0; 2];
    let mut fit = Fit {
        z: vec![1.0, 1.0, 2.0, 2.0],
        y: vec![1.0, 2.0],
        v: vec![1.0; 2],
        g: vec![f64::INFINITY; 3],
        c: vec![1.0; 2],
        dependent: Some(true),
        ..Fit::default()
    };
    assert!(!fit.past_limit(Some(&[0.0; 2]), 2, 0.8, &mut out));
    // A slope of 1e300 at a level of 1e10: the intercept overflows.
    let mut fit = Fit {
        icpt: true,
        pen: vec![0.0; 2],
        z: vec![1.0, 1e10 - 1.0, 1.0, 1e10, 1.0, 1e10 + 1.0],
        y: vec![-1e300, 0.0, 1e300],
        v: vec![1.0; 3],
        dependent: Some(false),
        ..Fit::default()
    };
    assert!(!fit.past_limit(None, 2, 0.5, &mut out));
    assert_eq!(fit.dependent, Some(false));
    assert_eq!(out, [7.0; 2]);
}

/// A one-pass system with no solution leaves the fit before, and counts as a
/// failure where there was one to leave.
#[test]
fn a_solve_without_a_solution_is_counted_where_a_fit_stood() {
    for intercept in [true, false] {
        let mut c = cfg(2);
        c.fit_intercept = intercept;
        let (mut m, _) = fed(&c, &alone(&rows(50, |_| 1.0, |_| 1.0, 0.0, 14)));
        let before = m.beta.clone();
        m.gram[0].fill(f64::INFINITY);
        m.solve_failures = 5;
        m.solve(0);
        assert_eq!((m.solve_failures, m.fitted[0]), (6, true));
        m.fitted[0] = false;
        m.solve(0);
        assert_eq!((m.solve_failures, m.fitted[0]), (6, false));
        assert_eq!(m.beta, before);
    }
}

/// A raised solve replaces the fit up to a leverage of one half of the newest
/// row, the row's own hat value in the weighted fit of the independent
/// columns, by an LU. A row without the target has the largest weight it
/// could have entered at.
#[test]
fn a_raised_solve_replaces_a_fit_up_to_a_leverage_of_one_half() {
    let mut s = 31;
    let drawn: Vec<Row> = (0..24)
        .map(|_| {
            let [a, c, e] = std::array::from_fn(|_| lcg(&mut s));
            let (a, c) = (1.5 + a, c - 2.0);
            (vec![a, a, c], 0.3 + a + 0.5 * c + 0.4 * e)
        })
        .collect();
    let (last, first) = drawn.split_last().unwrap();
    for (tau, intercept, carried) in [0.8, 0.3].into_iter().flat_map(|t| {
        [(true, true), (true, false), (false, true), (false, false)].map(|(i, c)| (t, i, c))
    }) {
        let mut c = cfg(3);
        c.fit_intercept = intercept;
        c.expectile = tau;
        c.decay = Decay::Halflife(f64::INFINITY);
        if !carried {
            (c.solve_every, c.max_rows_between_solves) = (Some(f64::INFINITY), Some(2));
        }
        let mut m = Expectile::new(c).unwrap();
        let mut held: Vec<(Vec<f64>, f64)> = Vec::new();
        let z = |x: &[f64]| -> Vec<f64> {
            let one = intercept.then_some(1.0);
            one.into_iter().chain([x[0], x[2]]).collect()
        };
        let side = |m: &Expectile, x: &[f64], y: f64| {
            if m.fitted[0] {
                side_weight(y - dot_aug(&m.beta[0], x, intercept), tau)
            } else {
                0.5
            }
        };
        for (x, y) in first {
            held.push((z(x), side(&m, x, *y)));
            m.step(x, &[Some(*y)], 1.0, 1.0);
        }
        assert!(m.fitted[0]);
        let (x, y) = last;
        let (mut replaced, mut stood) = (0, 0);
        for e in 0..200 {
            let w = 10f64.powf(-1.0 + f64::from(e) / 50.0);
            let mut m = m.clone();
            let a = if carried {
                side(&m, x, *y)
            } else {
                tau.max(1.0 - tau)
            };
            let mut rows = held.clone();
            if carried {
                rows.push((z(x), w * a));
            }
            let q = z(x).len();
            let g: Vec<f64> = (0..q * q)
                .map(|e| oracle::sum(rows.iter().map(|(z, c)| c * z[e / q] * z[e % q])))
                .collect();
            let of = oracle::solve(&g, &z(x));
            let hat = w * a * oracle::sum(z(x).iter().zip(&of).map(|(z, o)| z * o));
            let before = m.beta.clone();
            if !carried {
                let sc = m.schedule.as_ref().unwrap();
                assert!(sc.stale[0], "the sums hold a row the fit does not");
            }
            m.step(x, &[carried.then_some(*y)], 1.0, w);
            if !carried {
                assert!(!m.schedule.as_ref().unwrap().stale[0], "solved");
            }
            if (hat - 0.5).abs() > 1e-6 {
                let what = format!("{tau} {intercept} {carried} {w}: {hat}");
                assert_eq!(m.beta != before, hat < 0.5, "{what}");
                *(if hat < 0.5 { &mut replaced } else { &mut stood }) += 1;
            }
        }
        let what = format!("{tau} {intercept} {carried}");
        assert!(replaced > 20 && stood > 20, "{what}: {replaced} {stood}");
    }
}

/// At a leverage of exactly one half the other rows say as much of the newest
/// as it does, and the fit is made: two rows of a feature that is 0
/// throughout are fitted by their mean.
#[test]
fn a_leverage_of_exactly_one_half_makes_the_fit() {
    let mut c = cfg(1);
    c.decay = Decay::Halflife(f64::INFINITY);
    let mut m = Expectile::new(c).unwrap();
    m.step(&[0.0], &[Some(1.0)], 1.0, 1.0);
    assert!(!m.fitted[0]);
    m.step(&[0.0], &[Some(3.0)], 1.0, 1.0);
    assert!(m.fitted[0]);
    assert_eq!(m.beta[0], [2.0, 0.0]);
}
