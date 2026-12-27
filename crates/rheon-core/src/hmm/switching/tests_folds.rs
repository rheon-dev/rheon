//! The rounding a regime's sums carry, after a decay with no rows: a decay
//! scales the sums and their rounding alike, so the count the floor reads is
//! of the rows summed, not of the weight left.
//!
//! The sums are about the first learned row where the parameters are given,
//! so a feature constant since then rounds nothing. The features here changed
//! once: a first row at 0 weighs next to nothing ([`first_at_0`]), and the
//! sums are the later rows', about 0.

use super::tests::{sc, two_regimes};
use super::tests_origin::settings;
use super::*;
use crate::{Decay, OnlineModel};

/// Two regimes of `d` features from given parameters: levels `-2 - at` and
/// `3 + 0.5 at`, slopes 1 and -0.5 less `off` on the first feature, 0 on the
/// rest.
fn model_at(half_life: f64, d: usize, ridge: f64, at: f64, off: f64) -> Hmm {
    let mut s = sc(true, 0, vec![true; d + 1], true);
    let mut coefs = vec![0.0; 2 * (d + 1)];
    let (a, b) = (1.0 - off, -0.5 + off);
    (coefs[0], coefs[1]) = (-2.0 - a * at, a);
    (coefs[d + 1], coefs[d + 2]) = (3.0 - b * at, b);
    s.coefs = Some(coefs);
    s.variances = Some(vec![1.0; 2]);
    let mut c = settings(s, d, ridge);
    c.decay = Decay::Halflife(half_life);
    Hmm::new(c).unwrap()
}

fn model(half_life: f64, d: usize, ridge: f64) -> Hmm {
    model_at(half_life, d, ridge, 0.0, 0.0)
}

/// A row of features at 0 that weighs next to nothing, whose place the sums'
/// origin is.
fn first_at_0(m: &mut Hmm, d: usize) {
    m.step(&vec![0.0; d], &[Some(0.0)], 1.0, 1e-30);
    assert_eq!(m.sw().unwrap().origin, vec![0.0; d + 1]);
}

/// The coefficient of feature `j` (counting from 0) in each regime.
fn slopes(m: &Hmm, j: usize) -> [f64; 2] {
    let (sw, terms) = (m.sw().unwrap(), m.n_regressors().unwrap());
    [sw.coef[1 + j], sw.coef[terms + 1 + j]]
}

/// A constant feature keeps the prior's slope, 0, to the bit over a gap of
/// any length, after a step of the clock and after a run of null targets
/// alike, and the first row where it moves is predicted as without it.
#[test]
fn a_constant_feature_keeps_the_priors_slope_over_a_gap() {
    let rows = two_regimes(3_060, 41, 0.97);
    for half_life in [30.0, 300.0, 3_000.0] {
        for value in [0.1, 1.0 / 3.0, 1e6 / 3.0] {
            for gap in [0.0, 2.0, 6.0, 8.0, 12.0, 16.0] {
                for nulls in [false, true] {
                    // A run of 48,000 null rows is the gap at 3,000.
                    if nulls && half_life > 300.0 {
                        continue;
                    }
                    let what = format!("{half_life} {value} {gap} {nulls}");
                    let mut m = model(half_life, 2, 1e-3);
                    let mut alone = model(half_life, 1, 1e-3);
                    first_at_0(&mut m, 2);
                    first_at_0(&mut alone, 1);
                    for (i, r) in rows.iter().enumerate() {
                        let mut step = 1.0;
                        if i == 3_000 {
                            let span = gap * half_life;
                            if nulls {
                                for _ in 0..span as usize {
                                    m.step(&[r.0, value], &[None], 1.0, 1.0);
                                    alone.step(&[r.0], &[None], 1.0, 1.0);
                                }
                            } else {
                                step += span;
                            }
                            let got = m.predict_with(&[r.0, 2.0 * value], &[Some(r.1)], step);
                            let want = alone.predict_with(&[r.0], &[Some(r.1)], step);
                            for (g, w) in got.pred.iter().zip(&want.pred) {
                                assert!((g - w).abs() < 1e-9, "{what}: {g} {w}");
                            }
                        }
                        m.step(&[r.0, value], &[Some(r.1)], step, 1.0);
                        alone.step(&[r.0], &[Some(r.1)], step, 1.0);
                        if m.seeded {
                            assert_eq!(slopes(&m, 1), [0.0; 2], "{what} row {i}");
                        }
                    }
                }
            }
        }
    }
}

/// A regime its rows leave for many half-lives keeps the constant's slope at
/// the prior's, while it empties and when they come back.
#[test]
fn a_constant_feature_keeps_the_priors_slope_in_a_regime_that_empties() {
    let rows = two_regimes(2_400, 42, 0.97);
    for value in [0.1, 1.0 / 3.0, 1e6 / 3.0] {
        let mut m = model(100.0, 2, 1e-3);
        first_at_0(&mut m, 2);
        for (i, r) in rows.iter().enumerate() {
            // The first regime alone from 800 to 2,000, 12 half-lives.
            let y = if (800..2_000).contains(&i) {
                -2.0 + r.0
            } else {
                r.1
            };
            m.step(&[r.0, value], &[Some(y)], 1.0, 1.0);
            if m.seeded {
                assert_eq!(slopes(&m, 1), [0.0; 2], "{value} row {i}");
            }
        }
    }
}

/// The count is a stream's, by longhand: a learned row takes the old count at
/// its share of the regime's weight and adds itself; a null target's row, whose
/// decay rounds the sums, adds itself. A step of the clock adds nothing of its
/// own, a row of weight 0 leaves the count to the bit, and it is saved.
#[test]
fn the_count_is_of_the_rows_that_round_the_sums() {
    let mut started = settings(sc(true, 0, vec![true; 2], true), 1, 1e-3);
    started.decay = Decay::Halflife(50.0);
    counted(Hmm::new(started).unwrap());
    counted(model(50.0, 1, 1e-3));
}

fn counted(mut m: Hmm) {
    let rows = two_regimes(700, 43, 0.97);
    let dl = SwitchingCfg::stat_len(2);
    let mut want = [0.0; 2];
    for (i, r) in rows.iter().enumerate() {
        let kind = if i > 250 { i % 23 } else { 1 };
        let (y, w, step) = match kind {
            0 => (Some(r.1), 0.0, 40.0),
            7 => (None, 2.0, 60.0),
            13 => (Some(r.1), 2.0, 300.0),
            _ => (Some(r.1), 1.0 + (i % 3) as f64, 1.0),
        };
        let seeded = m.seeded;
        let share = |m: &Hmm, l: usize| -> f64 {
            let rho = &m.sw().unwrap().rho_e;
            (0..2).map(|k| m.p[k] * rho[(2 * k + l + 1) * dl - 1]).sum()
        };
        let held = [share(&m, 0), share(&m, 1)].map(|v| v * 0.5_f64.powf(step / 50.0));
        m.step(&[r.0], &[y], step, w);
        if seeded && y.is_some() && w > 0.0 {
            for l in 0..2 {
                // Filtered chances after the row are its shares.
                want[l] = want[l] * held[l] / (held[l] + w * m.p[l]) + 1.0;
            }
        } else if seeded && w > 0.0 {
            want = want.map(|c| c + 1.0);
        } else if m.seeded && !seeded {
            want = [200.0; 2];
        }
        let got = &m.sw().unwrap().folds;
        for l in 0..2 {
            assert!(
                (got[l] - want[l]).abs() < 1e-9 * (1.0 + want[l]),
                "{i}: {got:?} {want:?}"
            );
        }
        if i % 50 == 49 {
            m = Hmm::restore(&m.state()).unwrap();
        }
    }
}

/// A row of weight 0 counts in nothing: without a step of the clock it leaves
/// the whole state as it was.
#[test]
fn a_zero_weight_row_leaves_the_count_and_the_sums() {
    let mut m = model(50.0, 1, 1e-3);
    for r in two_regimes(400, 44, 0.97) {
        m.step(&[r.0], &[Some(r.1)], 1.0, 1.0);
    }
    let before = m.sw().unwrap().clone();
    m.step(&[1e6], &[Some(9.0)], 0.0, 0.0);
    assert_eq!(*m.sw().unwrap(), before);
}

/// After a gap a feature at 1e5 of its spreads is fitted, and once the rows
/// have replaced the old sums the cut is the steady one, `1/√((16 + 4N)ε)`
/// spreads from 0: half of it is fitted, twice it is held.
#[test]
fn a_feature_far_from_0_is_fitted_after_a_gap() {
    let rows = two_regimes(4_000, 45, 0.97);
    let half_life: f64 = 300.0;
    let n = half_life / std::f64::consts::LN_2;
    let cut = 1.0 / ((16.0 + 4.0 * n) * f64::EPSILON).sqrt();
    for (at, fitted) in [(1e5, true), (0.5 * cut, true), (2.0 * cut, false)] {
        for gap in [0.0, 8.0] {
            // The prior's slopes are 0.3 off the rows'.
            let mut m = model_at(half_life, 1, 1e-3, at, 0.3);
            first_at_0(&mut m, 1);
            for (i, r) in rows.iter().enumerate() {
                let step = if i == 1_000 {
                    1.0 + gap * half_life
                } else {
                    1.0
                };
                m.step(&[r.0 + at], &[Some(r.1)], step, 1.0);
                if at == 1e5 && i == 1_040 {
                    let s = slopes(&m, 0);
                    assert!(s[0] != 0.7 && s[1] != -0.2, "{gap}: {s:?}");
                }
            }
            let s = slopes(&m, 0);
            if fitted {
                // The regimes may have changed places.
                let (a, b) = (s[0].max(s[1]), s[0].min(s[1]));
                assert!(
                    (a - 1.0).abs() < 0.15 && (b + 0.5).abs() < 0.15,
                    "{at} {gap}: {s:?}"
                );
            } else {
                assert_eq!(s, [0.7, -0.2], "{at} {gap}");
            }
        }
    }
}

/// A run of null targets rounds the sums at every row's decay, and at a short
/// half-life the roundings add up: with one lag, whose rows are then not read,
/// and with none, a constant feature's spread stays under the floor for a
/// hundred half-lives, where no weight is left to speak of.
#[test]
fn a_run_of_null_targets_keeps_a_constants_spread_under_the_floor() {
    for order in [0, 1] {
        for half_life in [1.0, 3.0, 30.0] {
            for value in [0.1, 1.0 / 3.0, 0.7, 1e6 / 3.0, 97.31, 3.3e-5] {
                let terms = 2 + order;
                let mut s = sc(true, order, vec![true; terms], true);
                s.coefs = Some(
                    [
                        vec![-2.0],
                        vec![0.0; terms - 1],
                        vec![3.0],
                        vec![0.0; terms - 1],
                    ]
                    .concat(),
                );
                s.variances = Some(vec![1.0; 2]);
                let mut c = settings(s, 1, 1e-9);
                c.decay = Decay::Halflife(half_life);
                let mut m = Hmm::new(c).unwrap();
                for (i, r) in two_regimes(600, 50, 0.9).iter().enumerate() {
                    // The first row read, after its lag, is at 0.
                    let (x, w) = if i <= order {
                        (0.0, 1e-30)
                    } else {
                        (value, 1.0)
                    };
                    m.step(&[x], &[Some(r.1)], 1.0, w);
                }
                assert_eq!(m.sw().unwrap().origin[1], 0.0);
                // The features come before the lags.
                let (dl, at) = (SwitchingCfg::stat_len(terms), 1);
                for i in 0..(100.0 * half_life) as usize {
                    m.step(&[value], &[None], 1.0, 1.0);
                    let sw = m.sw().unwrap();
                    for l in 0..2 {
                        let read = |of: &dyn Fn(&[f64]) -> f64| -> f64 {
                            let part = |k: usize| &sw.rho_e[(2 * k + l) * dl..][..dl];
                            m.p[0] * of(part(0)) + m.p[1] * of(part(1))
                        };
                        let n = read(&|g| g[dl - 1]);
                        let z = read(&|g| packed(g, at, 0));
                        let zz = read(&|g| packed(g, at, at));
                        let share = (zz - z / n * z) / zz;
                        assert!(
                            share < pivot_floor(sw.folds[l]),
                            "order {order}, {half_life}, {value}, null row {i}: {share:e}"
                        );
                    }
                }
            }
        }
    }
}

/// A target whose lag is absent is not read and teaches nothing, but its row
/// decays the sums, and counts.
#[test]
fn a_row_whose_lag_is_absent_counts() {
    let mut c = settings(sc(true, 1, vec![true; 3], true), 1, 1e-3);
    c.decay = Decay::Halflife(50.0);
    let mut m = Hmm::new(c).unwrap();
    for r in two_regimes(400, 46, 0.9) {
        m.step(&[r.0], &[Some(r.1)], 1.0, 1.0);
    }
    let counts = |m: &Hmm| m.sw().unwrap().folds.clone();
    let before = counts(&m);
    m.step(&[0.5], &[None], 1.0, 1.0);
    m.step(&[0.5], &[Some(1.0)], 1.0, 1.0);
    let after = counts(&m);
    assert_eq!(after, before.iter().map(|c| c + 2.0).collect::<Vec<_>>());
}

/// A regime no weight has reached carries no rounding; one of no new weight
/// adds a row's; and the old rows come through at their share.
#[test]
fn the_count_of_a_regime_with_no_weight_is_0() {
    assert_eq!(folds_after(7.0, 0.0, 0.0), 0.0);
    assert_eq!(folds_after(7.0, 3.0, 0.0), 8.0);
    assert_eq!(folds_after(7.0, 0.0, 2.0), 1.0);
    assert_eq!(folds_after(8.0, 3.0, 1.0), 7.0);
}

/// A pivot is held to the rounding of its own regime's sums. Two regimes of
/// two features each, the features of one `2^-30` of the other's, so that the
/// larger one's floor is over the smaller one's whole sum: each regime's
/// slopes are those that made its targets, whichever of the two is first.
#[test]
fn a_regimes_pivots_are_held_to_its_own_sums() {
    let (m, dl) = (2, SwitchingCfg::stat_len(2));
    let c = sc(false, 0, vec![true; 2], true);
    let small = 2f64.powi(-30);
    for scale in [[1.0, small], [small, 1.0]] {
        let slopes = [[2.0, -1.0], [0.5, 3.0]];
        let mut stats = vec![0.0; 2 * dl];
        for i in 0..40 {
            for l in 0..2 {
                let z = [(i % 7) as f64 - 2.5, (i % 5) as f64 - 1.5].map(|v| v * scale[l]);
                let y = (slopes[l][0] * z[0] + slopes[l][1] * z[1]) / scale[l];
                add_stat(&mut stats[l * dl..][..dl], &z, y, 1.0);
            }
        }
        let step = MStep {
            cfg: &c,
            k: 2,
            m,
            folds: &[40.0; 2],
            ridge: 0.0,
            p0: 1.0,
            centre: &[0.0; 4],
            psi: &[1.0; 2],
            var_in: &[1.0; 2],
            y0: 0.0,
            origin: &[0.0; 2],
        };
        let (mut coef, mut var) = (Vec::new(), Vec::new());
        assert!(step.solve(&stats, &mut coef, &mut var, &mut Solve::default()));
        for l in 0..2 {
            for j in 0..2 {
                let got = coef[l * m + j] * scale[l];
                assert!((got - slopes[l][j]).abs() < 1e-12, "{scale:?}: {coef:?}");
            }
        }
    }
}

/// A constant feature is held to the floor before a ridge is on it: its slope
/// is the prior's to the bit under a ridge that would lift the rounding its
/// sums leave past the floor, and the feature that moves has a slope of its
/// own.
#[test]
fn a_ridge_does_not_make_a_slope_of_a_constants_rounding() {
    let (m, dl) = (3, SwitchingCfg::stat_len(3));
    let c = sc(true, 0, vec![true; 3], true);
    let centre = [0.0, 0.25, 0.5];
    let mut lifted = 0;
    for constant in [0.1, 0.3, 0.7, 1.1, 1.3, 2.3, 3.7, 5.9] {
        let mut stats = vec![0.0; dl];
        let (mut raw, mut sum, mut n) = (0.0, 0.0, 0.0);
        for i in 0..40 {
            let (x, w) = ((i % 7) as f64 - 2.5, 1.0 + 0.1 * (i % 3) as f64);
            let y = 2.0 * x + (i % 5) as f64 / 3.0;
            add_stat(&mut stats, &[1.0, constant, x], y, w);
            raw += w * constant * constant;
            sum += w * constant;
            n += w;
        }
        let ridge = 1e6;
        let left: f64 = raw - sum / n * sum;
        lifted += usize::from(left * (1.0 + ridge / n) > pivot_floor(40.0) * raw);
        let step = MStep {
            cfg: &c,
            k: 1,
            m,
            folds: &[40.0],
            ridge,
            p0: 1.0,
            centre: &centre,
            psi: &[1.0],
            var_in: &[1.0],
            y0: 0.0,
            origin: &[0.0; 3],
        };
        let (mut coef, mut var) = (Vec::new(), Vec::new());
        assert!(step.solve(&stats, &mut coef, &mut var, &mut Solve::default()));
        assert_eq!(coef[1], centre[1], "{constant}: {coef:?}");
        assert!(coef[2] > centre[2], "{constant}: {coef:?}");
    }
    assert!(lifted > 0, "no constant's sums leave a rounding to lift");
}
