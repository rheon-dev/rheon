//! Where a regressor's zero is does not matter: moving a feature's origin, or
//! the target's under lags, moves the intercepts and nothing else, since the
//! ridge pulls each regime's level at that regime's own mean.

use super::ae_tests::{ridge_rows, spreads};
use super::tests::{NO_ORIGIN, cfg, sc, two_regimes};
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
pub(super) fn settings(sc: SwitchingCfg, d: usize, ridge: f64) -> crate::hmm::HmmCfg {
    let mut c = cfg(2, d, sc, true);
    c.decay = Decay::Halflife(300.0);
    c.warm_rows = 200;
    c.precision_prior = ridge;
    c
}

/// A feature's shift `c` is read to the rounding of its square against its
/// spread, `ε c²` a row; the factor holds the rows' and the solve's.
fn rounding(c: f64) -> f64 {
    1e-9 + 1000.0 * f64::EPSILON * c * c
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
        folds: &[rows.len() as f64],
        cfg: &c,
        k: 1,
        m,
        ridge,
        p0: 1.0,
        centre,
        psi: &[1.0],
        var_in: &[1.0],
        y0,
        origin: &NO_ORIGIN,
    };
    let (mut coef, mut var) = (Vec::new(), Vec::new());
    assert!(ms.solve(&stats, &mut coef, &mut var, &mut Solve::default()));
    coef
}

/// A feature is read until its spread is at the rounding of its square, and
/// then keeps the prior's slope; the level at the rows is the target's on
/// both sides. The pivot is `n d²` against a floor of `(16 + 4n)ε n c²`.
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
        // Four rows' floor, `32ε c²`, is half of `d²`, then `2d²`.
        (2f64.powi(23), 2.0),
        (2f64.powi(23) * 1.5, 0.5),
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

/// A feature that is a multiple of the one before it leaves a pivot of
/// rounding: it keeps the prior's slope and the other has the whole of the
/// fit. One that is a multiple but for a thousandth of its spread is fitted.
#[test]
fn a_multiple_of_another_feature_keeps_the_priors_slope() {
    // The rounding's sign is any: the pivot is above 0 at some of these.
    for by in [3.0, 7.0, 11.0, 13.0, 19.0, 23.0] {
        for (own, slope) in [(0.0, 0.0), (1e-3, 4.0)] {
            let rows: Vec<(Vec<f64>, f64, f64)> = (0..60)
                .map(|i| {
                    let x = ((i * 7) % 11) as f64 / 3.0 + 100.0;
                    let z = x / by + own * (((i * 5) % 13) as f64 / 6.0 - 1.0);
                    (vec![1.0, x, z], 1.0 + 2.0 * x + slope * z, 1.0)
                })
                .collect();
            let coef = fit_one(&rows, &[0.0; 3], 1e-20);
            for (g, w) in coef[1..].iter().zip([2.0, slope]) {
                assert!((g - w).abs() < 1e-4, "{by} {own}: {coef:?}");
            }
        }
    }
}

/// The rows' roundings add up in the raw sums, so what they leave of a
/// constant feature's spread grows with the rows: it is no spread, and the
/// slope is the prior's to the bit, not the quotient of two roundings, which
/// the first row where the feature moves would be predicted by.
#[test]
fn a_constant_feature_keeps_the_priors_slope() {
    let made = two_regimes(6_000, 26, 0.97);
    let scale = 2f64.powi(30);
    for half_life in [30.0, 300.0, 3_000.0] {
        for value in [0.0525, 1e3 / 3.0, 1e6 / 3.0, 1e9 / 3.0] {
            for (uneven, unit) in [(0.0, 1.0), (1.0, 1.0 / scale), (1.0, scale)] {
                let what = format!("{half_life} {value} {uneven} {unit}");
                let mut c = settings(sc(true, 0, vec![true; 3], true), 2, 1e-3);
                c.decay = Decay::Halflife(half_life);
                let mut m = Hmm::new(c).unwrap();
                for (i, r) in made.iter().enumerate() {
                    let w = unit * (1.0 + uneven * (i % 7) as f64 / 3.0);
                    let y = r.1 + 1e-3 * i as f64;
                    m.step(&[r.0, value], &[Some(y)], 1.0, w);
                    let sw = m.sw().unwrap();
                    if m.seeded {
                        assert_eq!([sw.coef[2], sw.coef[5]], [0.0; 2], "{what} row {i}");
                        assert_eq!([sw.centre[2], sw.centre[5]], [0.0; 2], "{what}");
                    }
                }
                // The feature beside it is fitted: 1 and -0.5.
                let sw = m.sw().unwrap();
                let (a, b) = (sw.coef[1].max(sw.coef[4]), sw.coef[1].min(sw.coef[4]));
                assert!(
                    (a - 1.0).abs() < 0.3 && (b + 0.5).abs() < 0.3,
                    "{what}: {a} {b}"
                );
            }
        }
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

/// The M-step of two regimes of an intercept and `slopes` features.
fn fit_two(
    switching: &[bool],
    sv: bool,
    ridge: f64,
    centre: &[f64],
    psi: &[f64],
    stats: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let c = sc(true, 0, switching.to_vec(), sv);
    // Rows of weight 1.
    let dl = SwitchingCfg::stat_len(switching.len());
    let folds = [stats[dl - 1], stats[2 * dl - 1]];
    let ms = MStep {
        folds: &folds,
        cfg: &c,
        k: 2,
        m: switching.len(),
        ridge,
        p0: 1.0,
        centre,
        psi,
        var_in: psi,
        y0: 0.0,
        origin: &NO_ORIGIN,
    };
    let (mut coef, mut var) = (Vec::new(), Vec::new());
    assert!(ms.solve(stats, &mut coef, &mut var, &mut Solve::default()));
    (coef, var)
}

/// A regime no row has reached keeps what the prior gives it, and moves
/// nothing the other shares with it: the other's fit is the one it has alone.
/// Before the first row all of them are the prior's.
#[test]
fn a_regime_with_no_rows_is_the_priors() {
    let dl = SwitchingCfg::stat_len(2);
    let psi = [1.0, 3.0];
    let ridge = 0.1;
    let rows: Vec<(Vec<f64>, f64, f64)> = (0..20)
        .map(|i| {
            let x = (i % 5) as f64 + 100.0;
            (vec![1.0, x], 0.8 * x + ((i * 3) % 4) as f64 / 8.0, 1.0)
        })
        .collect();
    let mut one = vec![0.0; 2 * dl];
    for (z, y, w) in &rows {
        add_stat(&mut one[..dl], z, *y, *w);
    }
    for (switching, centre) in [
        ([true, true], [5.0, 0.5, -7.0, 0.25]),
        ([true, false], [5.0, 0.5, -7.0, 0.5]),
        ([false, true], [5.0, 0.5, 5.0, 0.25]),
        ([false, false], [5.0, 0.5, 5.0, 0.5]),
    ] {
        let none = fit_two(&switching, true, ridge, &centre, &psi, &vec![0.0; 2 * dl]);
        assert_eq!(none, (centre.to_vec(), psi.to_vec()), "{switching:?}");
        let (coef, var) = fit_two(&switching, true, ridge, &centre, &psi, &one);
        assert_eq!(var[1], 3.0, "{switching:?}");
        // The first regime's own least squares: its rows, the ridge at their
        // mean, and the second regime's ridge on a slope they share.
        let mut fit = rows.clone();
        let spread = spreads(std::slice::from_ref(&rows), true);
        fit.extend(ridge_rows(&rows, &spread, &centre[..2], ridge, 0.0, true));
        if !switching[1] {
            // Weighed by its own variance, 3 for the first regime's 1.
            fit.push((vec![0.0, 1.0], centre[1], ridge * spread[1] / 3.0));
        }
        let (mut a, mut h) = ([0.0; 4], [0.0; 2]);
        for (z, y, w) in &fit {
            for i in 0..2 {
                for j in 0..2 {
                    a[i * 2 + j] += w * z[i] * z[j];
                }
                h[i] += w * z[i] * y;
            }
        }
        let want = crate::oracle::solve(&a, &h);
        assert!(
            (coef[1] - want[1]).abs() < 1e-9,
            "{switching:?}: {coef:?} {want:?}"
        );
        assert!(
            (coef[0] - want[0]).abs() < 1e-7,
            "{switching:?}: {coef:?} {want:?}"
        );
        for j in 0..2 {
            let first = if switching[j] { centre[2 + j] } else { coef[j] };
            assert!(
                (coef[2 + j] - first).abs() < 1e-12,
                "{switching:?}: {coef:?}"
            );
        }
    }
}

/// Under a shared intercept, a regime of no weight has no level to pull, and
/// one of a weight too small for its sums to hold digits is read as it is: a
/// shared slope is the same on both sides, wherever its feature's zero is.
#[test]
fn a_regime_of_vanishing_weight_does_not_pull_a_shared_intercept() {
    let m = 3;
    let dl = SwitchingCfg::stat_len(m);
    let psi = [1.0, 1.0];
    let slope = |switches: bool, c: f64, weight: f64| {
        let mut stats = vec![0.0; 2 * dl];
        for i in 0..300 {
            let x0 = ((i * 7) % 11) as f64 / 4.0 + 50.0;
            let x1 = ((i * 5) % 13) as f64 / 4.0 - 1.5;
            let e = ((i * 3) % 7) as f64 / 8.0 - 0.375;
            add_stat(
                &mut stats[..dl],
                &[1.0, x0, x1 + c],
                5.0 + x0 + 0.8 * x1 + e,
                1.0,
            );
        }
        add_stat(&mut stats[dl..], &[1.0, 50.3, 0.3 + c], 155.3, weight);
        let b0 = 5.0 - 0.2 * c;
        let other = if switches { 3.0 } else { 1.0 };
        let centre = [b0, 1.0, 0.2, b0, other, 0.2];
        fit_two(
            &[false, switches, false],
            false,
            1e-2,
            &centre,
            &psi,
            &stats,
        )
        .0[2]
    };
    let at_0 = slope(true, 0.0, 0.0);
    assert!((at_0 - 0.8).abs() < 0.02, "{at_0}");
    for c in [0.0, 30.0, 1e3, 1e4] {
        for weight in [
            0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE.next_down(),
            f64::MIN_POSITIVE,
            1e-290,
        ] {
            let s = slope(true, c, weight);
            // With a weight to read a mean from, the regime's `ridge` rows at
            // that mean count, 0.01 rows beside 300.
            assert!((s - at_0).abs() < 2e-3, "{c} {weight:e}: {s} {at_0}");
        }
    }
    // The least weight with a level is the least normal double: where all is
    // shared, the regime's `ridge` rows show in the one line.
    let none = slope(false, 0.0, 0.0);
    let some = slope(false, 0.0, 1e-290);
    assert!((some - none).abs() > 1e-7, "{none} {some}");
    for (weight, want) in [
        (f64::from_bits(1), none),
        (f64::MIN_POSITIVE.next_down(), none),
        (f64::MIN_POSITIVE, some),
    ] {
        let s = slope(false, 0.0, weight);
        assert!((s - want).abs() < 1e-11, "{weight:e}: {s} {want}");
    }
}

/// Given the responsibilities and the variances `v` in force, the step raises
///
/// ```text
/// Q(β, σ²; v) = −½ Σₗ [(nₗ + p₀) ln σₗ² + (RSSₗ + p₀ψₗ)/σₗ²] − ½ Σₗ Pₗ/vₗ,
/// ```
///
/// the ridge `Pₗ` its rows' residual sum ([`ridge_rows`]): the coefficients
/// are its maximum at `σ² = v`, the variances its maximum at the
/// coefficients, and where the steps end no move of either raises it. The
/// step's own gain is the rise.
#[test]
fn the_m_step_raises_the_expected_penalised_likelihood() {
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
    let sum = |rows: &[(Vec<f64>, f64, f64)], beta: &[f64]| -> f64 {
        rows.iter()
            .map(|(z, y, w)| {
                let fit: f64 = z.iter().zip(beta).map(|(z, b)| z * b).sum();
                w * (y - fit).powi(2)
            })
            .sum()
    };
    let spread = spreads(&rows, true);
    let prior: Vec<_> = (0..k)
        .map(|l| {
            ridge_rows(
                &rows[l],
                &spread,
                &centre[l * m..(l + 1) * m],
                ridge,
                0.0,
                true,
            )
        })
        .collect();
    let stats: Vec<f64> = rows
        .iter()
        .flat_map(|r| {
            let mut s = vec![0.0; SwitchingCfg::stat_len(m)];
            r.iter().for_each(|(z, y, w)| add_stat(&mut s, z, *y, *w));
            s
        })
        .collect();
    for switching in [
        [true; 3],
        [true, true, false],
        [false, true, true],
        [false; 3],
    ] {
        for sv in [true, false] {
            let c = sc(true, 0, switching.to_vec(), sv);
            let q = |coef: &[f64], var: &[f64], v: &[f64]| -> f64 {
                (0..k)
                    .map(|l| {
                        let beta = &coef[l * m..(l + 1) * m];
                        let n: f64 = rows[l].iter().map(|r| r.2).sum();
                        // One pooled variance has one prior.
                        let share = if sv { p0 } else { p0 / k as f64 };
                        let fit = sum(&rows[l], beta) + share * psi[l];
                        -0.5 * ((n + share) * var[l].ln() + fit / var[l])
                            - 0.5 * sum(&prior[l], beta) / v[l]
                    })
                    .sum()
            };
            let what = format!("{switching:?} {sv}");
            let (mut coef, mut var) = (centre.to_vec(), vec![1.0; k]);
            let mut last = f64::NAN;
            for _ in 0..200 {
                let ms = MStep {
                    folds: &[rows[0].len() as f64; 2],
                    cfg: &c,
                    k,
                    m,
                    ridge,
                    p0,
                    centre: &centre,
                    psi: &psi,
                    var_in: &var,
                    y0: 0.0,
                    origin: &NO_ORIGIN,
                };
                let (mut c2, mut v2) = (Vec::new(), Vec::new());
                let mut s = Solve::default();
                assert!(ms.solve(&stats, &mut c2, &mut v2, &mut s));
                let gain = ms.gain(&s, (&coef, &var), (&c2, &v2));
                let (was, half, now) =
                    (q(&coef, &var, &var), q(&c2, &var, &var), q(&c2, &v2, &var));
                let tol = 1e-10 * was.abs();
                assert!(half >= was - tol, "{what}: {was} to {half}");
                assert!(now >= half - tol, "{what}: {half} to {now}");
                assert!(
                    (gain - (now - was)).abs() <= tol,
                    "{what}: {gain} {was} {now}"
                );
                last = gain;
                (coef, var) = (c2, v2);
            }
            assert!(last.abs() <= 1e-20, "{what}: {last}");
            let top = q(&coef, &var, &var);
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
                        let moved = q(&b, &v, &var);
                        assert!(moved < top, "{what} {l} {j} {h}: {moved} {top}");
                    }
                }
            }
        }
    }
}

/// The variance is the spread about the regime's fit, however far the levels
/// have moved from the start's line: here 100 standard deviations, with a
/// ridge of 0.01 rows against one of 1e-9.
#[test]
fn a_drifting_level_does_not_raise_the_variance() {
    let made = two_regimes(10_000, 27, 0.97);
    let rows: Vec<Row> = made
        .iter()
        .enumerate()
        .map(|(t, r)| {
            let e = r.1 - [-2.0 + r.0, 3.0 - 0.5 * r.0][r.2];
            let e = 0.1 * e / [0.5, 1.0][r.2];
            let y = 3.0 * r.2 as f64 + 1e-3 * t as f64 + 0.5 * r.0 + e;
            (vec![r.0], y)
        })
        .collect();
    let fit = |ridge: f64| {
        let mut c = settings(sc(true, 0, vec![true; 2], true), 1, ridge);
        c.decay = Decay::Halflife(30.0);
        let (m, out) = run(&c, &rows);
        let sw = m.sw().unwrap();
        let tail = &out[9_000..];
        // The row's log-likelihood is the output before the mean.
        let ll = tail.iter().map(|p| p[p.len() - 2]).sum::<f64>() / tail.len() as f64;
        (sw.var.clone(), ll)
    };
    let ((v0, ll0), (v, ll)) = (fit(1e-9), fit(1e-2));
    for (a, b) in v.iter().zip(&v0) {
        assert!((a / b - 1.0).abs() < 0.05, "{v:?} {v0:?}");
    }
    assert!((ll - ll0).abs() < 0.02, "{ll} {ll0}");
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

/// A feature times `a` has its slopes over `a`, and a target times `b` its
/// coefficients times `b` (a lag's stay): the predictions and the regimes'
/// chances are the same, through the start and the online steps, at a ridge
/// that counts. Powers of 2 move no bit of a feature's.
#[test]
fn rescaling_a_feature_or_the_target_rescales_the_coefficients() {
    let made = two_regimes(900, 28, 0.97);
    for (intercept, switching) in [
        (true, [true; 3]),
        (true, [true, false, true]),
        (true, [false, true, false]),
        (false, [true; 3]),
    ] {
        for sv in [true, false] {
            for ridge in [1e-3, 5.0] {
                let mut flags = switching.to_vec();
                if !intercept {
                    flags.remove(0);
                }
                let c = settings(sc(intercept, 1, flags, sv), 1, ridge);
                let fit = |a: f64, b: f64| {
                    let rows: Vec<Row> = made.iter().map(|r| (vec![r.0 * a], r.1 * b)).collect();
                    let (m, mut out) = run(&c, &rows);
                    for p in &mut out {
                        let last = p.len() - 1;
                        p[last] /= b;
                        p[last - 1] += b.ln();
                    }
                    let first = usize::from(intercept);
                    let mut coef = m.sw().unwrap().coef.clone();
                    for l in coef.chunks_exact_mut(first + 2) {
                        l[..=first].iter_mut().for_each(|v| *v /= b);
                        l[first] *= a;
                    }
                    (
                        out,
                        coef,
                        m.sw()
                            .unwrap()
                            .var
                            .iter()
                            .map(|v| v / (b * b))
                            .collect::<Vec<_>>(),
                    )
                };
                let (want, coef, var) = fit(1.0, 1.0);
                let exact = fit(2f64.powi(13), 1.0);
                assert_eq!(
                    (&exact.1, &exact.2),
                    (&coef, &var),
                    "{switching:?} {sv} {ridge}"
                );
                for (a, b) in [
                    (1e-4, 1.0),
                    (1e4, 1.0),
                    (1.0, 1e-4),
                    (1.0, 1e4),
                    (1e4, 1e-4),
                ] {
                    let what = format!("{intercept} {switching:?} {sv} {ridge}: {a} {b}");
                    let (out, c2, v2) = fit(a, b);
                    let bound = if b == 1.0 { RESCALED } else { RESCALED_TARGET };
                    let off = apart(&out, &want, 0.0);

                    assert!(off < bound, "{what}: {off:e}");
                    for (g, w) in c2.iter().zip(&coef).chain(v2.iter().zip(&var)) {
                        assert!((g - w).abs() < bound * (1.0 + w.abs()), "{what}: {g} {w}");
                    }
                }
            }
        }
    }
}

/// How far a rescaling by a factor that is no power of 2 moves an output or a
/// rescaled coefficient, of 1 and its size: a feature's by the products' last
/// bits.
const RESCALED: f64 = 1e-8;

/// A target's also moves the log-likelihood by `n ln b`, and with it the
/// rounding the start's passes end at, `10³ε` of the likelihood: a fit with
/// that still to come is `√(2·10³ε·2,000)`, 3e-5, of a standard error out, and
/// one is about a tenth here. Measured: 8.7e-6.
const RESCALED_TARGET: f64 = 2e-5;

/// The ridge is `r` rows for a slope as for the level: over `n` rows each is
/// `n/(n + r)` of the way from the prior's to the least squares', whatever
/// the feature's size and however the rows have decayed.
#[test]
fn a_slope_is_pulled_by_its_share_of_the_rows() {
    for scale in [1e-6, 1.0, 1e6] {
        for decayed in [1.0, 0.01, 1e-6] {
            for ridge in [1e-3, 1.0, 100.0] {
                let rows: Vec<(Vec<f64>, f64, f64)> = (0..50)
                    .map(|i| {
                        let x = ((i * 7) % 11) as f64 - 5.0;
                        (vec![1.0, x * scale], 4.0 + 3.0 * x, decayed)
                    })
                    .collect();
                let n = 50.0 * decayed;
                let mean = rows.iter().map(|r| r.0[1] / scale).sum::<f64>() / 50.0;
                let coef = fit_one(&rows, &[1.0, 2.0 / scale], ridge);
                let share = n / (n + ridge);
                let slope = 2.0 + share;
                assert!(
                    (coef[1] * scale - slope).abs() < 1e-9,
                    "{scale} {decayed} {ridge}: {coef:?} {slope}"
                );
                let (prior, line) = (1.0 + 2.0 * mean, 4.0 + 3.0 * mean);
                let level = prior + share * (line - prior);
                assert!(
                    (coef[0] + coef[1] * scale * mean - level).abs() < 1e-9,
                    "{scale} {decayed} {ridge}: {coef:?} {level}"
                );
            }
        }
    }
}

/// The slopes' measure is the spread within the regimes: two regimes far
/// apart in a feature are each pulled by their share of the rows, as they are
/// side by side, and a regime of few rows by the measure of the other's.
#[test]
fn regimes_apart_in_a_feature_are_pulled_no_harder() {
    let (dl, ridge) = (SwitchingCfg::stat_len(2), 5.0);
    for apart in [0.0, 3.0, 50.0] {
        for few in [40, 4] {
            let mut stats = vec![0.0; 2 * dl];
            let (mut sums, mut n) = ([0.0; 2], 0.0);
            for (l, rows) in [40, few].into_iter().enumerate() {
                // -1, 1, -1, ... about the regime's mean, twice as wide in one.
                for i in 0..rows {
                    let d = (1.0 + l as f64) * if i % 2 == 0 { -1.0 } else { 1.0 };
                    let z = [1.0, apart * l as f64 + d];
                    let y = [3.0, -2.0][l] * d;
                    add_stat(&mut stats[l * dl..(l + 1) * dl], &z, y, 1.0);
                    sums[l] += d * d;
                    n += 1.0;
                }
            }
            let v = (sums[0] + sums[1]) / n;
            let (coef, _) = fit_two(&[true; 2], true, ridge, &[0.0; 4], &[1.0; 2], &stats);
            for (l, slope) in [3.0, -2.0].into_iter().enumerate() {
                let want = slope * sums[l] / (sums[l] + ridge * v);
                let got = coef[2 * l + 1];
                assert!(
                    (got - want).abs() < 1e-10,
                    "{apart} {few} {l}: {got} {want}"
                );
            }
        }
    }
}

/// A feature that is one number in each regime has no spread, and under an
/// intercept the regimes share only their levels to read slopes from: a shared
/// slope is the levels' line, and of two that switch the second keeps the
/// prior's, with both levels fitted.
#[test]
fn a_feature_that_tells_the_regimes_apart_is_read_from_the_levels() {
    let dl = SwitchingCfg::stat_len(2);
    let (at, y) = ([1.0, 3.0], [2.0, 8.0]);
    let mut stats = vec![0.0; 2 * dl];
    for l in 0..2 {
        for i in 0..30 {
            let e = if i % 2 == 0 { 0.5 } else { -0.5 };
            add_stat(
                &mut stats[l * dl..(l + 1) * dl],
                &[1.0, at[l]],
                y[l] + e,
                1.0,
            );
        }
    }
    for (switches, centre) in [(false, [0.0, 0.5, 0.0, 0.5]), (true, [0.0, 0.5, 0.0, 0.25])] {
        let (coef, var) = fit_two(&[false, switches], true, 1e-9, &centre, &[1.0; 2], &stats);
        for l in 0..2 {
            let level = coef[2 * l] + coef[2 * l + 1] * at[l];
            assert!((level - y[l]).abs() < 1e-8, "{switches} {l}: {coef:?}");
            assert!(
                (var[l] - (30.0 * 0.25 + 1.0) / 31.0).abs() < 1e-8,
                "{var:?}"
            );
        }
        let last = if switches { 0.25 } else { 3.0 };
        assert!((coef[3] - last).abs() < 1e-8, "{switches}: {coef:?}");
    }
    // An intercept of each regime's own has the levels: the slopes stay.
    let centre = [0.0, 0.5, 0.0, 0.25];
    let (coef, _) = fit_two(&[true; 2], true, 1e-9, &centre, &[1.0; 2], &stats);
    assert_eq!([coef[1], coef[3]], [0.5, 0.25]);
}
