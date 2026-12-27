//! Where a regressor's zero is does not matter: moving a feature's origin, or
//! the target's under lags, moves the intercepts and nothing else, since the
//! ridge pulls each regime's level at that regime's own mean.

use super::ae_tests::ridge_rows;
use super::tests::{cfg, sc, two_regimes};
use super::*;
use crate::{Decay, OnlineModel};

/// One row: the features and the target.
type Row = (Vec<f64>, f64);

/// The model over the rows, each step's outputs, and the solve failures.
fn run(c: &crate::hmm::HmmCfg, rows: &[Row]) -> (Hmm, Vec<Vec<f64>>) {
    let mut m = Hmm::new(c.clone()).unwrap();
    let out = rows
        .iter()
        .map(|(x, y)| m.step(x, &[Some(*y)], 1.0, 1.0).pred)
        .collect();
    (m, out)
}

/// The largest difference over the outputs, `shift` off the mean (the last
/// one), each relative to 1 and its size at no shift.
fn apart(got: &[Vec<f64>], want: &[Vec<f64>], shift: f64) -> f64 {
    let mut worst = 0.0_f64;
    for (g, w) in got.iter().zip(want) {
        let last = w.len() - 1;
        for (i, (g, w)) in g.iter().zip(w).enumerate() {
            assert_eq!(g.is_nan(), w.is_nan());
            if !w.is_nan() {
                let g = if i == last { g - shift } else { *g };
                worst = worst.max((g - w).abs() / (1.0 + w.abs()));
            }
        }
    }
    worst
}

/// The settings a stream is run under, `coefs` at no shift where given.
fn settings(sc: SwitchingCfg, d: usize, ridge: f64) -> crate::hmm::HmmCfg {
    let mut c = cfg(2, d, sc, true);
    c.decay = Decay::Halflife(300.0);
    c.warm_rows = 200;
    c.precision_prior = ridge;
    c
}

/// A feature's shift `c` is read to the rounding of its square against its
/// spread, `ε c²` a row; the factor holds the rows' and the solve's.
fn rounding(c: f64) -> f64 {
    1e-9 + 200.0 * f64::EPSILON * c * c
}

#[test]
fn moving_a_features_origin_moves_only_the_intercepts() {
    let rows = two_regimes(900, 21, 0.97);
    let at = |c: f64| -> Vec<Row> { rows.iter().map(|r| (vec![r.0 + c], r.1)).collect() };
    for switching in [[true, true], [true, false], [false, false]] {
        for sv in [true, false] {
            if !sv && !switching[0] {
                continue;
            }
            for ridge in [1e-3, 1.0] {
                for given in [false, true] {
                    let build = |c: f64| {
                        let mut s = sc(true, 0, switching.to_vec(), sv);
                        if given {
                            let slopes = if switching[1] {
                                [0.5, -0.5]
                            } else {
                                [0.2, 0.2]
                            };
                            let levels = if switching[0] {
                                [-1.0, 2.0]
                            } else {
                                [0.5, 0.5]
                            };
                            s.coefs = Some(vec![
                                levels[0] - c * slopes[0],
                                slopes[0],
                                levels[1] - c * slopes[1],
                                slopes[1],
                            ]);
                            s.variances = Some(if sv { vec![0.5, 2.0] } else { vec![1.0; 2] });
                        }
                        settings(s, 1, ridge)
                    };
                    let what = format!("{switching:?} {sv} {ridge} {given}");
                    let (m0, want) = run(&build(0.0), &at(0.0));
                    let fit0 = m0.sw().unwrap();
                    for c in [1e3, -5e4, 5e4] {
                        let (m, got) = run(&build(c), &at(c));
                        assert_eq!(m.solve_failures, m0.solve_failures, "{what} {c}");
                        // From given parameters the first rows' spread is
                        // held by the ridge alone.
                        let first = if given { 200 } else { 0 };
                        let off = apart(&got[first..], &want[first..], 0.0);
                        assert!(off < rounding(c), "{what} {c}: {off:e}");
                        let off = apart(&got[..first], &want[..first], 0.0);
                        assert!(off < rounding(c) / ridge.min(1.0), "{what} {c}: {off:e}");
                        let fit = m.sw().unwrap();
                        for l in 0..2 {
                            let (a, b) = (&fit.coef[l * 2..], &fit0.coef[l * 2..]);
                            assert!((a[1] - b[1]).abs() < rounding(c), "{what} {c}: {a:?} {b:?}");
                            let level = a[0] + a[1] * c;
                            assert!((level - b[0]).abs() < rounding(c), "{what} {c}: {level}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn moving_the_targets_origin_under_a_lag_moves_only_the_intercepts() {
    let rows = two_regimes(900, 22, 0.97);
    // `y` with a lag of its own, so the lag's coefficients are not 0.
    let mut y = 0.0;
    let made: Vec<(f64, f64)> = rows
        .iter()
        .map(|r| {
            y = r.1 + if r.2 == 0 { 0.6 } else { 0.2 } * y;
            (r.0, y)
        })
        .collect();
    for ridge in [1e-3, 1.0] {
        let c = settings(sc(true, 1, vec![true; 3], true), 1, ridge);
        let at = |s: f64| -> Vec<Row> { made.iter().map(|r| (vec![r.0], r.1 + s)).collect() };
        let (m0, want) = run(&c, &at(0.0));
        for s in [1e3, 5e4] {
            let (m, got) = run(&c, &at(s));
            let off = apart(&got, &want, s);
            assert!(off < rounding(s), "{ridge} {s}: {off:e}");
            let (a, b) = (&m.sw().unwrap().coef, &m0.sw().unwrap().coef);
            for i in [1, 2, 4, 5] {
                assert!(
                    (a[i] - b[i]).abs() < rounding(s),
                    "{ridge} {s}: {a:?} {b:?}"
                );
            }
        }
    }
}

/// Under a shared intercept the regimes' lines cross at the switching
/// feature's 0, which is then the model's own origin; a feature whose slope
/// is shared has none, and may move.
#[test]
fn a_shared_intercept_absorbs_a_shared_slopes_origin() {
    let rows = two_regimes(900, 23, 0.97);
    let c = settings(sc(true, 0, vec![false, true, false], true), 2, 0.1);
    let at = |s: f64| -> Vec<Row> {
        rows.iter()
            .enumerate()
            .map(|(i, r)| {
                let z = ((i * 7) % 13) as f64 / 4.0 - 1.5;
                (vec![r.0 + 2.0, z + s], r.1 + 0.7 * z)
            })
            .collect()
    };
    let (m0, want) = run(&c, &at(0.0));
    for s in [1e3, 5e4] {
        let (m, got) = run(&c, &at(s));
        let off = apart(&got, &want, 0.0);
        assert!(off < rounding(s), "{s}: {off:e}");
        let (a, b) = (&m.sw().unwrap().coef, &m0.sw().unwrap().coef);
        assert_eq!(a[0], a[3], "one intercept");
        assert_eq!(a[2], a[5], "one slope");
        for i in [1, 2, 4] {
            assert!((a[i] - b[i]).abs() < rounding(s), "{s}: {a:?} {b:?}");
        }
    }
}

/// The M-step of one regime over `rows`, about the prior's line `centre`.
fn fit_one(rows: &[(Vec<f64>, f64, f64)], centre: &[f64], ridge: f64) -> Vec<f64> {
    let m = centre.len();
    let c = sc(true, 0, vec![true; m], true);
    let y0 = rows[0].1;
    let mut stats = vec![0.0; SwitchingCfg::stat_len(m)];
    for (z, y, w) in rows {
        add_stat(&mut stats, z, y - y0, *w);
    }
    let ms = MStep {
        cfg: &c,
        k: 1,
        m,
        ridge,
        p0: 1.0,
        centre,
        psi: &[1.0],
        var_in: &[1.0],
        y0,
    };
    let (mut coef, mut var) = (Vec::new(), Vec::new());
    assert!(ms.solve(&stats, 1.0, &mut coef, &mut var, &mut Solve::default()));
    coef
}

/// A feature is read until its spread is at the rounding of its square, and
/// then keeps the prior's slope; the level at the rows is the target's on
/// both sides. The pivot is `n d²` against a floor of `16ε n c²`.
#[test]
fn a_feature_whose_spread_is_lost_keeps_the_priors_slope() {
    let rows = |c: f64| -> Vec<(Vec<f64>, f64, f64)> {
        (0..4)
            .map(|i| {
                // Every sum is exact until the squares' pass 2^53.
                let d = if i % 2 == 0 { 1.0 } else { -1.0 };
                (vec![1.0, c + d], 3.0 + 2.0 * d, 1.0)
            })
            .collect()
    };
    for (c, slope) in [
        (2f64.powi(10), 2.0),
        (2f64.powi(20), 2.0),
        // The floor `16ε c²` is 1/4 of `d²`, then `d²`.
        (2f64.powi(23), 2.0),
        (2f64.powi(24), 0.5),
        (2f64.powi(40), 0.5),
    ] {
        let coef = fit_one(&rows(c), &[3.0 - 0.5 * c, 0.5], 1e-20);
        assert!((coef[1] - slope).abs() < 1e-6, "{c}: {coef:?}");
        let level = coef[0] + coef[1] * c;
        assert!(
            (level - 3.0).abs() < 1e-6 + 4.0 * f64::EPSILON * c,
            "{c}: {level}"
        );
    }
}

/// A row whose weight leaves every other at its rounding leaves equations of
/// rank 1, their second pivot a rounding of either sign: the level is the
/// row's, and the slope, which one row says nothing of, stays the prior's.
#[test]
fn a_row_that_outweighs_the_rest_moves_the_level_alone() {
    for x in [3.0, 5.0, 7.0, 11.0, 13.0, 17.0, 19.0, 23.0] {
        let mut rows: Vec<_> = (0..8)
            .map(|i| (vec![1.0, (i % 3) as f64 - 1.0], (i % 4) as f64 - 1.5, 1.0))
            .collect();
        rows.push((vec![1.0, x / 3.0], 1.0, 1e100));
        let coef = fit_one(&rows, &[0.3, 0.25], 1.0);
        assert!((coef[1] - 0.25).abs() < 1e-14, "{x}: {coef:?}");
        assert!(
            (coef[0] + coef[1] * x / 3.0 - 1.0).abs() < 1e-14,
            "{x}: {coef:?}"
        );
    }
}

/// A constant feature far from 0, in values and weights that round, is served
/// and moves nothing: the raw sums' spread is rounding alone, of either sign.
#[test]
fn a_constant_feature_far_from_0_is_served() {
    let rows = two_regimes(700, 24, 0.97);
    for value in [1e3 / 3.0, 1e6 / 3.0, 1e9 / 3.0] {
        let mut c = settings(sc(true, 0, vec![true; 3], true), 2, 1e-3);
        c.decay = Decay::Halflife(37.0);
        let one = settings(sc(true, 0, vec![true; 2], true), 1, 1e-3);
        let mut one = one;
        one.decay = Decay::Halflife(37.0);
        let (mut m, mut alone) = (Hmm::new(c).unwrap(), Hmm::new(one).unwrap());
        for (i, r) in rows.iter().enumerate() {
            let w = 1.0 + (i % 7) as f64 / 3.0;
            let got = m.step(&[r.0, value], &[Some(r.1)], 1.0, w).pred;
            let want = alone.step(&[r.0], &[Some(r.1)], 1.0, w).pred;
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(g.is_nan(), w.is_nan(), "{value} row {i}");
                assert!(
                    w.is_nan() || (g - w).abs() < 1e-5 * (1.0 + w.abs()),
                    "{value} {i}: {g} {w}"
                );
            }
        }
        assert_eq!(m.solve_failures, alone.solve_failures, "{value}");
    }
}

/// A regime no row has reached keeps the prior's line and variance, whatever
/// is shared, and so do all of them before the first row.
#[test]
fn a_regime_with_no_rows_is_the_priors() {
    let dl = SwitchingCfg::stat_len(2);
    let psi = [1.0, 3.0];
    let solve = |switching: [bool; 2], centre: &[f64], stats: &[f64]| {
        let c = sc(true, 0, switching.to_vec(), true);
        let ms = MStep {
            cfg: &c,
            k: 2,
            m: 2,
            ridge: 0.1,
            p0: 1.0,
            centre,
            psi: &psi,
            var_in: &psi,
            y0: 0.0,
        };
        let (mut coef, mut var) = (Vec::new(), Vec::new());
        assert!(ms.solve(stats, 1.0, &mut coef, &mut var, &mut Solve::default()));
        (coef, var)
    };
    let mut one = vec![0.0; 2 * dl];
    for i in 0..20 {
        let x = (i % 5) as f64 + 100.0;
        add_stat(&mut one[..dl], &[1.0, x], 0.5 * x, 1.0);
    }
    for (switching, centre) in [
        ([true, true], [5.0, 0.5, -7.0, 0.5]),
        ([true, false], [5.0, 0.5, -7.0, 0.5]),
        ([false, true], [5.0, 0.5, 5.0, 0.25]),
        ([false, false], [5.0, 0.5, 5.0, 0.5]),
    ] {
        let none = solve(switching, &centre, &vec![0.0; 2 * dl]);
        assert_eq!(none, (centre.to_vec(), psi.to_vec()), "{switching:?}");
        // The rows of the first regime fit `y = x / 2`, the prior's slope.
        if switching[0] {
            let (coef, var) = solve(switching, &centre, &one);
            assert!((coef[2] + 7.0).abs() < 1e-12, "{coef:?}");
            assert!((coef[3] - 0.5).abs() < 1e-12, "{coef:?}");
            assert_eq!(var[1], 3.0);
        }
    }
}

/// Given the responsibilities the step maximizes the expected penalised
/// log-likelihood,
///
/// ```text
/// −½ Σₗ [(nₗ + p₀) ln σₗ² + (RSSₗ + Pₗ + p₀ψₗ)/σₗ²],
/// ```
///
/// the ridge `Pₗ` its rows' residual sum ([`ridge_rows`]): no move of a
/// coefficient or a variance raises it, and from any parameters it rises.
#[test]
fn the_m_step_maximizes_the_expected_penalised_likelihood() {
    let (k, m, ridge, p0) = (2, 3, 0.8, 1.5);
    let made = two_regimes(120, 25, 0.9);
    let rows: Vec<Vec<(Vec<f64>, f64, f64)>> = (0..k)
        .map(|l| {
            made.iter()
                .enumerate()
                .map(|(i, r)| {
                    // Shared out by a chance, as the E-step shares a row.
                    let g = 0.1 + 0.8 * f64::from(u8::from(r.2 == l));
                    let x2 = ((i * 5) % 9) as f64 / 3.0 + 40.0;
                    (vec![1.0, r.0 + 30.0 * l as f64, x2], r.1, g)
                })
                .collect()
        })
        .collect();
    let centre = [1.0, 0.3, -0.2, 1.0, 0.3, -0.2];
    let psi = [0.7, 0.7];
    for switching in [
        [true; 3],
        [true, true, false],
        [false, true, true],
        [false; 3],
    ] {
        for sv in [true, false] {
            let c = sc(true, 0, switching.to_vec(), sv);
            let objective = |coef: &[f64], var: &[f64]| -> f64 {
                let mut q = 0.0;
                for l in 0..k {
                    let beta = &coef[l * m..(l + 1) * m];
                    let prior = ridge_rows(&rows[l], &centre[l * m..(l + 1) * m], ridge, 0.0, true);
                    let rss: f64 = rows[l]
                        .iter()
                        .chain(&prior)
                        .map(|(z, y, w)| {
                            let fit: f64 = z.iter().zip(beta).map(|(z, b)| z * b).sum();
                            w * (y - fit).powi(2)
                        })
                        .sum();
                    let n: f64 = rows[l].iter().map(|r| r.2).sum();
                    // One pooled variance has one prior.
                    let share = if sv { p0 } else { p0 / k as f64 };
                    q -= 0.5 * ((n + share) * var[l].ln() + (rss + share * psi[l]) / var[l]);
                }
                q
            };
            let stats: Vec<f64> = rows
                .iter()
                .flat_map(|r| {
                    let mut s = vec![0.0; SwitchingCfg::stat_len(m)];
                    r.iter().for_each(|(z, y, w)| add_stat(&mut s, z, *y, *w));
                    s
                })
                .collect();
            let what = format!("{switching:?} {sv}");
            // Repeated at its own variances, the conditional step climbs to
            // the joint maximum.
            let (mut coef, mut var) = (centre.to_vec(), vec![1.0; k]);
            let mut last = objective(&coef, &var);
            for _ in 0..200 {
                let ms = MStep {
                    cfg: &c,
                    k,
                    m,
                    ridge,
                    p0,
                    centre: &centre,
                    psi: &psi,
                    var_in: &var,
                    y0: 0.0,
                };
                let (mut c2, mut v2) = (Vec::new(), Vec::new());
                assert!(ms.solve(&stats, 1.0, &mut c2, &mut v2, &mut Solve::default()));
                let now = objective(&c2, &v2);
                assert!(now >= last - 1e-10 * last.abs(), "{what}: {last} to {now}");
                (coef, var, last) = (c2, v2, now);
            }
            for l in 0..k {
                for j in 0..=m {
                    for h in [1e-4, -1e-4] {
                        let (mut b, mut v) = (coef.clone(), var.clone());
                        // What is shared moves in every regime.
                        for o in 0..k {
                            let own = if j == m { sv } else { switching[j] };
                            if o == l || !own {
                                if j == m {
                                    v[o] *= 1.0 + h;
                                } else {
                                    b[o * m + j] += h;
                                }
                            }
                        }
                        let moved = objective(&b, &v);
                        assert!(moved < last, "{what} {l} {j} {h}: {moved} {last}");
                    }
                }
            }
        }
    }
}

/// Two regimes of one feature, `y = 1 + 2x` or `−1 − 2x`: the one-step error
/// at `precision_prior = 1e-3` is the same wherever the feature's zero is.
#[test]
fn the_one_step_error_does_not_depend_on_a_features_origin() {
    let made = two_regimes(3000, 26, 0.98);
    let error = |c: f64| {
        let mut set = settings(sc(true, 0, vec![true; 2], true), 1, 1e-3);
        set.decay = Decay::Halflife(1000.0);
        let rows: Vec<Row> = made
            .iter()
            .map(|r| {
                // The rows' own noise, less `two_regimes`' line.
                let line = [-2.0 + r.0, 3.0 - 0.5 * r.0][r.2];
                let y = [1.0 + 2.0 * r.0, -1.0 - 2.0 * r.0][r.2] + 0.3 * (r.1 - line);
                (vec![r.0 + c], y)
            })
            .collect();
        let (_, out) = run(&set, &rows);
        let tail = 1500;
        let sum: f64 = (tail..rows.len())
            .map(|t| (out[t].last().unwrap() - rows[t].1).powi(2))
            .sum();
        (sum / (rows.len() - tail) as f64).sqrt()
    };
    let at_0 = error(0.0);
    // Half of the regimes' gap would be 2.2 or so: the regimes are told apart.
    assert!(at_0 < 1.0, "{at_0}");
    for c in [300.0, 1e3, 5e3, 5e4] {
        let e = error(c);
        assert!((e - at_0).abs() < rounding(c), "{c}: {e} {at_0}");
    }
}
