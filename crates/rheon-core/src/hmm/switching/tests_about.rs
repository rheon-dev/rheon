//! The statistics' origins: a feature far from 0 is read as one near it, to
//! the rounding of its own values, and the fit is reported about the user's 0.

use super::tests::{sc, two_regimes};
use super::tests_origin::settings;
use super::*;
use crate::{Decay, OnlineModel};

/// The rule: a shift is taken up where the intercept switches, or the slope
/// does not; the intercept's own column never moves.
#[test]
fn the_origin_is_where_the_intercept_takes_a_shift_up() {
    let z = [1.0, 5.0, 7.0, 9.0];
    for (intercept, switching, want) in [
        (true, [true, true, false, true], [0.0, 5.0, 7.0, 9.0]),
        (true, [false, true, false, true], [0.0, 0.0, 7.0, 0.0]),
        (true, [false; 4], [0.0, 5.0, 7.0, 9.0]),
        (false, [true, true, false, true], [0.0; 4]),
        (false, [false; 4], [0.0; 4]),
    ] {
        let c = sc(intercept, 1, switching.to_vec(), true);
        assert_eq!(c.origin(&z), want, "{intercept} {switching:?}");
    }
}

/// The middle is one of the values: a constant's to the bit, and no wild one.
#[test]
fn the_middle_is_one_of_the_values() {
    assert_eq!(middle([1.0 / 3.0; 7].into_iter()), 1.0 / 3.0);
    assert_eq!(middle([1e300, 2.0, 1.0, 3.0, -1e300].into_iter()), 2.0);
    assert_eq!(middle([4.0].into_iter()), 4.0);
}

/// One step from sums about an origin is the step from sums about 0, in the
/// user's coordinates: two regimes, a feature and a target near 0, a prior's
/// line away from both, at a ridge that counts, in every form with an origin.
#[test]
fn a_step_about_an_origin_is_the_step_about_0() {
    let rows = two_regimes(80, 31, 0.9);
    let (m, dl) = (3, SwitchingCfg::stat_len(3));
    for switching in [
        [true, true, true],
        [true, false, true],
        [true, false, false],
        [false, true, false],
        [false, false, false],
    ] {
        for sv in [true, false] {
            let c = sc(true, 0, switching.to_vec(), sv);
            let origin = c.origin(&[1.0, 1.7, -2.3]);
            assert!(origin.iter().any(|o| *o != 0.0));
            let of = |l: usize, j: usize| if switching[j] { l as f64 } else { 0.0 };
            let centre: Vec<f64> = (0..2)
                .flat_map(|l| [0.4 + of(l, 0), 0.8 - of(l, 1), -0.6 + of(l, 2)])
                .collect();
            let fit = |origin: &[f64]| {
                let mut stats = vec![0.0; 2 * dl];
                for (i, r) in rows.iter().enumerate() {
                    let z = [1.0, r.0, (i % 5) as f64 / 2.0 - 1.0];
                    let mut dz = Vec::new();
                    about_origin(&z, origin, &mut dz);
                    let w = 1.0 + (i % 3) as f64;
                    add_stat(&mut stats[r.2 * dl..][..dl], &dz, r.1 - 0.3, w);
                }
                let step = MStep {
                    cfg: &c,
                    k: 2,
                    m,
                    folds: &[80.0; 2],
                    ridge: 5.0,
                    p0: 1.0,
                    centre: &centre,
                    psi: &[1.0, 2.0],
                    var_in: &[0.5, 1.5],
                    y0: 0.3,
                    origin,
                };
                let (mut coef, mut var) = (Vec::new(), Vec::new());
                assert!(step.solve(&stats, &mut coef, &mut var, &mut Solve::default()));
                coef.extend(var);
                coef
            };
            let (got, want) = (fit(&origin), fit(&[0.0; 3]));
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    (g - w).abs() < 1e-12,
                    "{switching:?} {sv}: {got:?} {want:?}"
                );
            }
        }
    }
}

/// A row of features and its target.
type Row = (Vec<f64>, f64);

/// The model after the rows and its predictions.
fn run(c: &crate::hmm::HmmCfg, rows: &[Row]) -> (Hmm, Vec<f64>) {
    let mut m = Hmm::new(c.clone()).unwrap();
    let out = rows
        .iter()
        .map(|(x, y)| *m.step(x, &[Some(*y)], 1.0, 1.0).pred.last().unwrap())
        .collect();
    (m, out)
}

/// A feature moved by up to `2^40` spreads, past where sums about 0 keep no
/// digit of it, is predicted by as at 0, but for the rounding of its values
/// and of the line at 0. The shifts are powers of 2, and a lag's target has one.
#[test]
fn a_feature_far_from_0_is_read_as_one_near_it() {
    let made = two_regimes(1_500, 32, 0.97);
    for switching in [[true; 3], [true, false, true], [false; 3]] {
        for given in [false, true] {
            let at = |c: f64| -> (Hmm, Vec<f64>) {
                let mut s = sc(true, 1, switching.to_vec(), true);
                if given {
                    // Slopes 0.5 and 0 beside each regime's level.
                    let level = |l: f64| if switching[0] { l } else { 0.0 } - 0.5 * c;
                    s.coefs = Some(vec![level(-2.0), 0.5, 0.0, level(3.0), 0.5, 0.0]);
                    s.variances = Some(vec![1.0; 2]);
                }
                // The feature's values keep the digits they have at the shift.
                let grid = 2f64.powi(-10);
                let rows: Vec<Row> = made
                    .iter()
                    .map(|r| (vec![(r.0 / grid).round() * grid + c], r.1))
                    .collect();
                run(&settings(s, 1, 1e-3), &rows)
            };
            let (m0, want) = at(0.0);
            for power in [20, 30, 40] {
                let c = 2f64.powi(power);
                let (m, got) = at(c);
                let what = format!("{switching:?} {given} 2^{power}");
                // A start is read to over a thousandth of a standard error at
                // `2^40`, which counts as one that did not reach its maximum.
                let far = u64::from(power == 40 && !given);
                assert_eq!(m.solve_failures, m0.solve_failures + far, "{what}");
                // The line at 0 is `c` slopes from the rows.
                let tol = 1e-8 + 100.0 * f64::EPSILON * c;
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert!(g.is_nan() == w.is_nan(), "{what} {i}");
                    assert!(w.is_nan() || (g - w).abs() < tol, "{what} {i}: {g} {w}");
                }
                let (a, b) = (&m.sw().unwrap().coef, &m0.sw().unwrap().coef);
                for i in [1, 2, 4, 5] {
                    assert!((a[i] - b[i]).abs() < tol, "{what}: {a:?} {b:?}");
                }
                for l in [0, 3] {
                    let level = a[l] + c * a[l + 1];
                    assert!((level - b[l]).abs() < tol, "{what}: {a:?} {b:?}");
                }
            }
        }
    }
}

/// A target far from 0 moves its lags with it.
#[test]
fn a_lag_far_from_0_is_read_as_one_near_it() {
    let made = two_regimes(1_500, 33, 0.97);
    let grid = 2f64.powi(-10);
    let at = |c: f64| {
        let rows: Vec<Row> = made
            .iter()
            .map(|r| (vec![r.0], (r.1 / grid).round() * grid + c))
            .collect();
        run(&settings(sc(true, 2, vec![true; 4], true), 1, 1e-3), &rows)
    };
    let (_, want) = at(0.0);
    for power in [20, 30, 40] {
        let c = 2f64.powi(power);
        let (_, got) = at(c);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(g.is_nan() == w.is_nan(), "2^{power} {i}");
            let off = (g - c - w).abs();
            assert!(
                w.is_nan() || off < 1e-8 + 100.0 * f64::EPSILON * c,
                "2^{power} {i}: {off}"
            );
        }
    }
}

/// An epoch clock in seconds as a feature: the target's trend in time is
/// fitted, where the clock is 4 million spreads from 0.
#[test]
fn a_trend_on_an_epoch_clock_is_fitted() {
    let rows: Vec<Row> = two_regimes(3_000, 34, 0.97)
        .iter()
        .enumerate()
        .map(|(i, r)| (vec![1.7e9 + i as f64], r.1 - r.0 + 0.004 * i as f64))
        .collect();
    let c = settings(sc(true, 0, vec![true, false], true), 1, 1e-3);
    let (m, _) = run(&c, &rows);
    let slope = m.sw().unwrap().coef[1];
    assert!((slope - 0.004).abs() < 0.001, "{slope}");
}

/// A constant is about itself, so its sums are exactly 0, whatever its value
/// and wherever the origin came from: the start, or the first learned row.
#[test]
fn a_constants_sums_are_0() {
    for given in [false, true] {
        for value in [1.0 / 3.0, 1e9 / 3.0, -1e-9 / 3.0] {
            let mut s = sc(true, 0, vec![true; 3], true);
            if given {
                s.coefs = Some(vec![-2.0, 1.0, 0.0, 3.0, -0.5, 0.0]);
                s.variances = Some(vec![1.0; 2]);
            }
            let mut c = settings(s, 2, 1e-3);
            c.decay = Decay::Halflife(37.0);
            let mut m = Hmm::new(c).unwrap();
            for (i, r) in two_regimes(700, 35, 0.97).iter().enumerate() {
                m.step(&[r.0, value], &[Some(r.1)], 1.0, 1.0 + (i % 7) as f64 / 3.0);
            }
            let sw = m.sw().unwrap();
            assert_eq!(sw.origin[2], value);
            for block in sw.rho_e.chunks_exact(SwitchingCfg::stat_len(3)) {
                // The packed triangle's third row, and its place in `z ỹ`.
                assert_eq!(
                    [block[3], block[4], block[5], block[8]],
                    [0.0; 4],
                    "{given} {value}"
                );
            }
        }
    }
}

/// One wild value in the start is not the origin, and the feature is fitted
/// once the row has left the sums.
#[test]
fn a_wild_first_row_is_not_the_origin() {
    let mut rows: Vec<Row> = two_regimes(1_500, 36, 0.97)
        .iter()
        .map(|r| (vec![r.0], r.1))
        .collect();
    rows[0].0[0] = 1e12;
    let mut c = settings(sc(true, 0, vec![true; 2], true), 1, 1e-3);
    c.decay = Decay::Halflife(20.0);
    let (m, _) = run(&c, &rows);
    let sw = m.sw().unwrap();
    assert!(sw.origin[1].abs() < 1.0, "{:?}", sw.origin);
    let (a, b) = (sw.coef[1].max(sw.coef[3]), sw.coef[1].min(sw.coef[3]));
    assert!((a - 1.0).abs() < 0.5 && (b + 0.5).abs() < 0.5, "{a} {b}");
}

/// The origins are saved, and the state restored goes on to the bit.
#[test]
fn the_origins_are_saved() {
    let c = settings(sc(true, 1, vec![true; 3], true), 1, 1e-3);
    let rows: Vec<Row> = two_regimes(500, 37, 0.97)
        .iter()
        .map(|r| (vec![r.0 + 1e9], r.1 + 1e6))
        .collect();
    let (mut a, _) = run(&c, &rows[..300]);
    let sw = a.sw().unwrap();
    assert!((sw.origin[1] - 1e9).abs() < 1.0 && (sw.origin[2] - 1e6).abs() < 6.0);
    let mut b = Hmm::restore(&a.state()).unwrap();
    for (x, y) in &rows[300..] {
        let (p, q) = (
            a.step(x, &[Some(*y)], 1.0, 1.0),
            b.step(x, &[Some(*y)], 1.0, 1.0),
        );
        assert_eq!(p.pred, q.pred);
    }
    assert_eq!(a.sw(), b.sw());
}
