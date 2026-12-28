//! When the start's passes end: where the likelihood still to come is within
//! its rounding, or a pass's gain within the arithmetic's, and not where the
//! rows' own likelihood stops rising, which it does early under a decay or a
//! prior. And which of the starts that end otherwise count as failures.

use super::ae_tests::{Stop, seeded_by_hand};
use super::tests::{NO_ORIGIN, sc, two_regimes};
use super::tests_origin::settings;
use super::*;
use crate::hmm::HmmCfg;
use crate::{Decay, OnlineModel};

#[test]
fn the_passes_end_at_the_likelihood_still_to_come() {
    // Nothing moved, past the rounding: the end, at a first pass too.
    assert!(settled(0.0, None, 1e-10, 0.0));
    assert!(settled(1e-3, None, 1e-10, 1e-3));
    assert!(!settled(1.001e-3, None, 1e-10, 1e-3));
    // A first pass shows no rate, however little it gained.
    assert!(!settled(1e-30, None, 1e-10, 0.0));
    // Nor does a gain that does not shrink.
    assert!(!settled(1e-30, Some(1e-30), 1e-10, 0.0));
    assert!(!settled(1e-30, Some(1e-31), 1e-10, 0.0));
    // At a quarter of the last gain each step is half the one before: the
    // likelihood still to come is twice this gain.
    let tol = 1e-10;
    for (g, end) in [(0.4999 * tol, true), (0.5001 * tol, false)] {
        assert_eq!(settled(g, Some(4.0 * g), tol, 0.0), end, "{g}");
    }
}

/// A start is at its maximum within a thousandth of a standard error, `½z²` of
/// likelihood: by the rounding or a fall where it ended there, and by what is
/// still to come elsewhere.
#[test]
fn a_start_is_sound_within_a_thousandth_of_a_standard_error() {
    let cut = 0.5 * 1e-3 * 1e-3;
    let (under, over) = (0.999 * cut, 1.001 * cut);
    for before in [None, Some(1.0)] {
        assert!(sound(0.0, before, 1e-10, under));
        assert!(!sound(0.0, before, 1e-10, over));
        assert!(sound(-under, before, 1e-10, 1e-20));
        assert!(!sound(-over, before, 1e-10, 1e-20));
    }
    // Twice the gain is still to come.
    for (g, ok) in [(0.5 * under, true), (0.5 * over, false)] {
        assert_eq!(sound(g, Some(4.0 * g), 1e-10, 0.0), ok, "{g}");
        // Not where no rate shows it.
        assert!(!sound(g, None, 1e-10, 0.0));
        assert!(!sound(g, Some(g), 1e-10, 0.0));
    }
    // What the likelihood itself is not read to is not still to come.
    assert!(sound(1e-6, Some(4e-6), 2.001e-6, 0.0));
    assert!(!sound(1e-6, Some(4e-6), 1.999e-6, 0.0));
}

/// `Σ (counts + prior) ln Π` at the new chances less at the old.
#[test]
fn the_chances_gain_is_the_rise_in_their_likelihood() {
    let old: [f64; 9] = [0.5, 0.3, 0.2, 0.1, 0.9, 0.0, 0.25, 0.25, 0.5];
    // One count is 0 where the chance was not, one row has none at all.
    let counts = [4.0, 0.0, 6.0, 30.0, 10.0, 0.0, 0.0, 0.0, 0.0];
    let size: Vec<f64> = counts.chunks(3).map(|r| r.iter().sum()).collect();
    let new: Vec<f64> = (0..9)
        .map(|i| {
            if size[i / 3] > 0.0 {
                counts[i] / size[i / 3]
            } else {
                1.0 / 3.0
            }
        })
        .collect();
    let want: f64 = (0..9)
        .filter(|&i| counts[i] > 0.0)
        .map(|i| counts[i] * (new[i].ln() - old[i].ln()))
        .sum();
    let got = chances_gain(&old, &new, &size);
    assert!(
        want > 1.0 && (got - want).abs() < 1e-13 * want,
        "{got} {want}"
    );
    assert_eq!(chances_gain(&new, &new, &size), 0.0);
}

/// The model's step takes the prior's counts in, `transition_prior` of the
/// weights' own size each.
#[test]
fn the_chances_step_counts_the_prior() {
    let mut c = settings(sc(true, 0, vec![true; 2], true), 1, 1e-2);
    c.transition_prior = 3.0;
    let mut m = Hmm::new(c).unwrap();
    m.sw_mut().unwrap().own_size = 2.0;
    let q = |chances: &[f64]| -> f64 {
        let counts = [20.0 + 6.0, 5.0 + 6.0, 1.0 + 6.0, 40.0 + 6.0];
        counts
            .iter()
            .zip(chances)
            .map(|(n, p)| n * f64::ln(*p))
            .sum()
    };
    let old = m.transition();
    let gain = m.sw_chances(&[20.0, 5.0, 1.0, 40.0]);
    let want = q(&m.transition()) - q(&old);
    assert!(
        want > 1.0 && (gain - want).abs() < 1e-12 * want,
        "{gain} {want}"
    );
}

/// A regime with no rows has no level to pull, so a shared intercept's move
/// there gains nothing: the gain is the rows' regime's, and the ridge on the
/// empty one's slope.
#[test]
fn a_regime_with_no_rows_gains_by_its_slopes_alone() {
    let (ridge, p0, m) = (0.5, 2.0, 2);
    let c = sc(true, 0, vec![false, true], true);
    let dl = SwitchingCfg::stat_len(m);
    let mut stats = vec![0.0; 2 * dl];
    let rows: Vec<(f64, f64)> = (0..12)
        .map(|i| (((i * 5) % 7) as f64, ((i * 3) % 4) as f64 + 3.0))
        .collect();
    for (x, y) in &rows {
        add_stat(&mut stats[..dl], &[1.0, *x], *y, 1.0);
    }
    let (from, var) = ([-1.0, 0.7, -1.0, 0.9], [2.0, 0.5]);
    let ms = MStep {
        cfg: &c,
        k: 2,
        m,
        folds: &[12.0, 0.0],
        ridge,
        p0,
        centre: &[0.0, 0.2, 0.0, 0.2],
        psi: &[1.0, 3.0],
        var_in: &var,
        y0: 0.0,
        origin: &NO_ORIGIN[..m],
    };
    let (mut b, mut v, mut s) = (Vec::new(), Vec::new(), Solve::default());
    assert!(ms.solve(&stats, &mut b, &mut v, &mut s));
    let mean = rows.iter().map(|r| r.0).sum::<f64>() / 12.0;
    let spread = rows.iter().map(|r| (r.0 - mean).powi(2)).sum::<f64>() / 12.0;
    let q = |b: &[f64], v: &[f64]| -> f64 {
        let rss: f64 = rows.iter().map(|r| (r.1 - b[0] - b[1] * r.0).powi(2)).sum();
        let level = b[0] + mean * (b[1] - 0.2);
        let slope = |b: f64| ridge * spread * (b - 0.2).powi(2);
        -0.5 * ((12.0 + p0) * v[0].ln() + (rss + p0) / v[0])
            - 0.5 * (p0 * v[1].ln() + 3.0 * p0 / v[1])
            - 0.5 * ((ridge * level * level + slope(b[1])) / var[0] + slope(b[3]) / var[1])
    };
    let want = q(&b, &v) - q(&from, &var);
    let gain = ms.gain(&s, (&from, &var), (&b, &v));
    assert!((b[0] - from[0]).abs() > 0.5, "{b:?}");
    assert!(
        want > 1.0 && (gain - want).abs() < 1e-12 * want,
        "{gain} {want}"
    );
}

/// The rounding's gain is its formula over the rows: a regime with no weight
/// has none.
#[test]
fn the_rounding_is_read_from_the_rows() {
    let (ridge, p0) = (0.5, 2.0);
    let rows: Vec<(f64, f64, f64)> = (0..12)
        .map(|i| {
            (
                ((i * 5) % 7) as f64,
                ((i * 3) % 4) as f64 - 1.0,
                1.0 + (i % 3) as f64,
            )
        })
        .collect();
    let (n, sum) = (
        rows.iter().map(|r| r.2).sum::<f64>(),
        |f: &dyn Fn(&(f64, f64, f64)) -> f64| rows.iter().map(|r| r.2 * f(r)).sum::<f64>(),
    );
    let yy = sum(&|r| r.1 * r.1);
    for intercept in [true, false] {
        let m = 1 + usize::from(intercept);
        let dl = SwitchingCfg::stat_len(m);
        let c = sc(intercept, 0, vec![true; m], true);
        let mut stats = vec![0.0; 2 * dl];
        for (x, y, w) in &rows {
            let z = if intercept { vec![1.0, *x] } else { vec![*x] };
            add_stat(&mut stats[..dl], &z, *y, *w);
        }
        // The rows' `x` is about 10 where there is an intercept.
        let origin = if intercept { [0.0, 10.0] } else { [0.0; 2] };
        let ms = MStep {
            cfg: &c,
            k: 2,
            m,
            folds: &[12.0, 7.0],
            ridge,
            p0,
            centre: &NO_ORIGIN[..2 * m],
            psi: &[1.0; 2],
            var_in: &[1.0; 2],
            y0: 0.0,
            origin: &origin[..m],
        };
        let mut s = Solve::default();
        assert!(ms.solve(&stats, &mut Vec::new(), &mut Vec::new(), &mut s));
        let coef = if intercept {
            vec![-3.0, -0.5, 9.0, 9.0]
        } else {
            vec![-0.5, 9.0]
        };
        let var = [0.25, 4.0];
        let mean = if intercept { sum(&|r| r.0) / n } else { 0.0 };
        let about = sum(&|r| (r.0 - mean).powi(2));
        let first = if intercept { 3.0 } else { 0.0 };
        let line = first + 0.5 * ((origin[m - 1] + mean).abs() + (about / n).sqrt());
        // One regime of weight, so the pooled variance is its own.
        let slope = sum(&|r| r.0 * r.0) / (about + ridge * about / n);
        let want = 0.5
            * f64::EPSILON.powi(2)
            * ((n + ridge) / var[0] * line * line
                + 12.0 * (yy / var[0] * slope + (yy / var[0]).powi(2) / (n + p0)));
        let got = ms.rounding(&s, &coef, &var);
        assert!(
            (got - want).abs() < 1e-12 * want,
            "{intercept}: {got} {want}"
        );
    }
}

/// Each regime's rounding is of its own rows, parameters and folds: the
/// formula written out for two regimes of rows, each with two features. A
/// feature that is one value in every row has no slope to round, only its part
/// of the line.
#[test]
fn the_rounding_is_each_regimes_own() {
    for constant in [false, true] {
        rounding_by_regime(constant);
    }
}

fn rounding_by_regime(constant: bool) {
    let (ridge, p0, m) = (0.5, 2.0, 3);
    let dl = SwitchingCfg::stat_len(m);
    let row = |l: usize, i: usize| {
        let second = if constant { 3 } else { (i * 4) % 9 };
        let x = [((i * 5) % 7) as f64 + l as f64, second as f64 * 0.5];
        let y = ((i * 3) % 4) as f64 - 1.0 - 2.0 * l as f64;
        (x, y, 1.0 + (i % 3) as f64)
    };
    let rows = [
        (0..12).map(|i| row(0, i)).collect::<Vec<_>>(),
        (0..20).map(|i| row(1, i)).collect(),
    ];
    let mut stats = vec![0.0; 2 * dl];
    for (l, rows) in rows.iter().enumerate() {
        for (x, y, w) in rows {
            add_stat(&mut stats[l * dl..][..dl], &[1.0, x[0], x[1]], *y, *w);
        }
    }
    let origin = [0.0, 10.0, -4.0];
    let (folds, var) = ([12.0, 7.0], [0.25, 4.0]);
    let coef = [-3.0, -0.5, 1.5, 40.0, 2.0, -0.25];
    let c = sc(true, 0, vec![true; m], true);
    let ms = MStep {
        cfg: &c,
        k: 2,
        m,
        folds: &folds,
        ridge,
        p0,
        centre: &[0.0; 6],
        psi: &[1.0; 2],
        var_in: &[1.0; 2],
        y0: 0.0,
        origin: &origin,
    };
    let mut s = Solve::default();
    assert!(ms.solve(&stats, &mut Vec::new(), &mut Vec::new(), &mut s));
    // Each regime's weight, and each feature's mean and centred sum there.
    let n = [0, 1].map(|l| rows[l].iter().map(|r| r.2).sum::<f64>());
    let of = [0, 1].map(|l| {
        [0, 1].map(|j| {
            let mean = rows[l].iter().map(|r| r.2 * r.0[j]).sum::<f64>() / n[l];
            let about = rows[l].iter().map(|r| r.2 * (r.0[j] - mean).powi(2));
            (mean, about.sum::<f64>())
        })
    });
    let term = |l: usize| {
        let yy = rows[l].iter().map(|r| r.2 * r.1 * r.1).sum::<f64>() / var[l];
        let (mut line, mut slopes) = (f64::abs(coef[l * m]), 0.0);
        for j in 0..2 {
            let (mean, about) = of[l][j];
            let spread = (of[0][j].1 + of[1][j].1) / (n[0] + n[1]);
            line += f64::abs(coef[l * m + 1 + j])
                * ((origin[1 + j] + mean).abs() + (about / n[l]).sqrt());
            if j == 0 || !constant {
                slopes += (about + n[l] * mean * mean) / (about + ridge * spread);
            }
        }
        (n[l] + ridge) / var[l] * line * line + folds[l] * (yy * slopes + yy * yy / (n[l] + p0))
    };
    let want = 0.5 * f64::EPSILON.powi(2) * (term(0) + term(1));
    let got = ms.rounding(&s, &coef, &var);
    // Neither regime's part is lost in the other's.
    assert!(term(0).min(term(1)) > 1e-3 * (term(0) + term(1)));
    assert!(
        (got - want).abs() < 1e-12 * want,
        "{constant}: {got} {want}"
    );
}

/// A row of the held ones: the feature, the target, the exogenous value and
/// the weight at the last row.
type HeldBy = (f64, f64, f64, f64);

/// The rows of a start at a half-life, a third level among them at three
/// regimes.
fn rows(c: &HmmCfg, half_life: f64, seed: u64) -> Vec<HeldBy> {
    let n = c.warm_rows;
    two_regimes(n, seed, 0.97)
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let third = c.k == 3 && (i / 20) % 3 == 0;
            let age = (n - 1 - i) as f64;
            (
                r.0,
                r.1 + if third { 9.0 } else { 0.0 },
                ((i * 3) % 5) as f64 / 4.0 - 0.5,
                0.5f64.powf(age / half_life),
            )
        })
        .collect()
}

/// The model once it has started from the rows, each of the weight.
fn started(c: &HmmCfg, rows: &[HeldBy], weight: f64) -> Hmm {
    let mut m = Hmm::new(c.clone()).unwrap();
    for r in rows {
        let mut ys = vec![Some(r.1)];
        ys.extend(c.tvtp.is_some().then_some(Some(r.2)));
        m.step(&[r.0], &ys, 1.0, weight);
    }
    assert!(m.seeded);
    m
}

fn largest(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

/// Starts whose likelihood falls on the way: ending there left the
/// coefficients 6e-4 to 2.6 from the point the passes close on. By the gain
/// they are within 1e-5 of it, and one more pass moves none by more.
#[test]
fn a_fall_of_the_likelihood_does_not_end_the_passes() {
    // Regimes, warm rows, ridge, prior rows, flags, own variances, chances
    // from the exogenous value, transition prior, seed.
    type Case = (usize, usize, f64, f64, [bool; 2], bool, bool, f64, u64);
    let cases: [Case; 6] = [
        // The decay alone, the priors at nothing.
        (2, 200, 1e-9, 1e-9, [true, true], true, false, 1e-9, 5),
        (2, 200, 1e-2, 1.0, [true, false], true, false, 1.0, 10),
        (2, 200, 1e-2, 1.0, [false, true], true, true, 1.0, 18),
        (2, 24, 2.0, 3.0, [true, true], true, false, 1.0, 9),
        (3, 200, 1e-2, 1.0, [true, true], false, false, 1.0, 19),
        (3, 24, 2.0, 3.0, [true, true], true, true, 1.0, 14),
    ];
    for (k, warm, ridge, p0, flags, sv, exog, tau, seed) in cases {
        let mut c = settings(sc(true, 0, flags.to_vec(), sv), 1, ridge);
        (c.k, c.warm_rows, c.prior_rows, c.transition_prior) = (k, warm, Some(p0), tau);
        c.decay = Decay::Halflife(300.0);
        if exog {
            let stay = |i: usize| if i.is_multiple_of(k + 1) { 2.0 } else { 0.0 };
            c.tvtp = Some((
                (0..k * k).map(stay).collect(),
                (0..k * k).map(|i| (i % 3) as f64 - 1.0).collect(),
            ));
        }
        let what = format!("{k} {warm} {flags:?} {sv} {exog}");
        let rows = rows(&c, 300.0, seed);
        let (end, ..) = seeded_by_hand(&c, &rows, 1.0, Stop::FixedPoint);
        let (early, ..) = seeded_by_hand(&c, &rows, 1.0, Stop::Likelihood);
        assert!(largest(&early, &end) > 1e-4, "{what}");
        let m = started(&c, &rows, 1.0);
        assert_eq!(m.solve_failures, 0, "{what}");
        let off = largest(&m.sw().unwrap().coef, &end);
        assert!(off < 1e-5, "{what}: {off:e}");
    }
}

/// Without a decay and with priors at nothing the passes are the plain EM,
/// whose likelihood does rise at each: the two ends are the same fit.
#[test]
fn where_the_likelihood_rises_the_start_is_its_maximum() {
    let mut c = settings(sc(true, 0, vec![true; 2], true), 1, 1e-9);
    (c.prior_rows, c.transition_prior) = (Some(1e-9), 1e-9);
    c.decay = Decay::Halflife(f64::INFINITY);
    for seed in 1..=20 {
        let rows = rows(&c, f64::INFINITY, seed);
        let (want, ..) = seeded_by_hand(&c, &rows, 1.0, Stop::Likelihood);
        let off = largest(&started(&c, &rows, 1.0).sw().unwrap().coef, &want);
        assert!(off < 1e-7, "{seed}: {off:e}");
    }
}

/// Three regimes that share an intercept, whose passes close slowly.
fn shares_an_intercept(warm: usize) -> HmmCfg {
    let mut c = settings(sc(true, 0, vec![false, true], true), 1, 1e-2);
    (c.k, c.warm_rows, c.decay) = (3, warm, Decay::Halflife(300.0));
    c
}
/// A gain within the likelihood's rounding is not a fit at its fixed point
/// where the passes close slowly: ending at it leaves a coefficient more than
/// ten times further out than ending at what is still to come.
#[test]
fn a_slow_start_goes_on_past_a_small_gain() {
    let c = shares_an_intercept(400);
    let rows = rows(&c, 300.0, 13);
    let (end, ..) = seeded_by_hand(&c, &rows, 1.0, Stop::FixedPoint);
    let (early, ..) = seeded_by_hand(&c, &rows, 1.0, Stop::Gain);
    let (_, _, passes) = seeded_by_hand(&c, &rows, 1.0, Stop::Settled);
    assert!((300..SEED_ITERATIONS).contains(&passes), "{passes}");
    assert!(largest(&early, &end) > 5e-4);
    let m = started(&c, &rows, 1.0);
    assert_eq!(m.solve_failures, 0);
    let off = largest(&m.sw().unwrap().coef, &end);
    assert!(off < 2e-4, "{off:e}");
}

/// A start at the cap is served, and counts one failure where it is short of
/// its fixed point and none where it is at it for every use.
#[test]
fn a_start_at_the_cap_fails_only_where_it_is_short() {
    for (warm, seed, failures) in [(200, 20, 0), (400, 20, 1)] {
        let c = shares_an_intercept(warm);
        let rows = rows(&c, 300.0, seed);
        let (end, ..) = seeded_by_hand(&c, &rows, 1.0, Stop::FixedPoint);
        let (last, _, passes) = seeded_by_hand(&c, &rows, 1.0, Stop::Settled);
        assert_eq!(passes, SEED_ITERATIONS);
        let mut m = started(&c, &rows, 1.0);
        let coef = m.sw().unwrap().coef.clone();
        // The hand's last pass, over the same rows, to their rounding.
        assert!(largest(&coef, &last) < 1e-8, "{warm} {seed}");
        assert_eq!(m.solve_failures, failures, "{warm} {seed}");
        let off = largest(&coef, &end);
        assert_eq!(off > 2e-3, failures == 1, "{warm} {seed}: {off:e}");
        // It goes on from there, and counts nothing more.
        let out = m.predict(&[0.5], 1.0);
        assert!(out.pred.last().unwrap().is_finite(), "{out:?}");
        for r in &rows[..50] {
            m.step(&[r.0], &[Some(r.1)], 1.0, 1.0);
        }
        assert_eq!(m.solve_failures, failures, "{warm} {seed}");
    }
}

/// 200 rows of two regimes 1.5 apart, on a line of slope 1 in a feature `at`
/// of its spreads from 0.
fn far(at: f64, seed: u64) -> Vec<HeldBy> {
    two_regimes(200, seed, 0.97)
        .iter()
        .map(|r| {
            let line = if r.2 == 0 {
                -2.0 + r.0
            } else {
                3.0 - 0.5 * r.0
            };
            let e = (r.1 - line) / if r.2 == 0 { 0.5 } else { 1.0 };
            (r.0 + at, 1.5 * r.2 as f64 + e + r.0 + at, 0.0, 1.0)
        })
        .collect()
}

/// A line whose terms are `10¹¹` of its standard deviations is read to
/// `10⁻⁵` of one, so every pass moves it by that: its gain never comes within
/// the likelihood's rounding, and the passes end at the line's, the same one
/// whatever the weights' scale. That is a failure where the rounding is past
/// a thousandth of a standard error, and only there.
#[test]
fn a_start_far_from_0_ends_at_its_rounding() {
    for (intercept, at, failures) in [
        (true, 0.0, 0),
        (true, 1e10, 0),
        (true, 1e13, 1),
        (false, 1e3, 0),
        (false, 1e7, 1),
    ] {
        let m = 1 + usize::from(intercept);
        let mut c = settings(sc(intercept, 0, vec![true; m], true), 1, 1e-2);
        c.warm_rows = 200;
        for seed in 1..=10 {
            let what = format!("{intercept} {at:e} {seed}");
            let rows = far(at, seed);
            let fit = started(&c, &rows, 1.0);
            assert_eq!(fit.solve_failures, failures, "{what}");
            let coef = &fit.sw().unwrap().coef;
            for weight in [2f64.powi(-20), 2f64.powi(20)] {
                let scaled = started(&c, &rows, weight);
                assert_eq!(&scaled.sw().unwrap().coef, coef, "{what} {weight:e}");
                assert_eq!(scaled.solve_failures, failures, "{what} {weight:e}");
            }
            if !intercept || failures > 0 {
                continue;
            }
            // The same rows with the feature about 0, the same doubles apart:
            // within a thousandth of a standard error of each slope's and each
            // log-variance's, at their least, over every row.
            let near: Vec<HeldBy> = rows.iter().map(|r| (r.0 - at, r.1, r.2, r.3)).collect();
            let near = started(&c, &near, 1.0);
            let (a, b) = (fit.sw().unwrap(), near.sw().unwrap());
            let mean = rows.iter().map(|r| r.0 - at).sum::<f64>() / 200.0;
            let sxx: f64 = rows.iter().map(|r| (r.0 - at - mean).powi(2)).sum();
            for l in 0..2 {
                let slope = (a.coef[l * 2 + 1] - b.coef[l * 2 + 1]).abs();
                assert!(slope < 1e-3 * (b.var[l] / sxx).sqrt(), "{what}: {slope:e}");
                let var = (a.var[l] / b.var[l]).ln().abs();
                assert!(var < 1e-3 * (2.0f64 / 200.0).sqrt(), "{what}: {var:e}");
            }
        }
    }
}

/// The rounding's gain is the size of the gains that passes past their end do
/// show: the largest of 50 is under it (0.25 to 0.54 of it, measured), and over
/// a thousandth.
#[test]
fn passes_past_the_end_gain_what_the_rounding_says() {
    let c = settings(sc(true, 0, vec![true; 2], true), 1, 1e-2);
    for seed in 1..=10 {
        let rows = far(1e10, seed);
        let m = started(&c, &rows, 1.0);
        let sw = m.sw().unwrap();
        let y0 = rows[0].1;
        let origin = [0.0, middle(rows.iter().map(|r| r.0))];
        let z: Vec<[f64; 2]> = rows.iter().map(|r| [1.0, r.0]).collect();
        let lam = 0.5f64.powf(1.0 / 300.0);
        let held: Vec<HeldRow<'_>> = z
            .iter()
            .zip(&rows)
            .enumerate()
            .map(|(i, (z, r))| HeldRow {
                z,
                y: r.1,
                exog: None,
                w: lam.powi(199 - i as i32),
            })
            .collect();
        // From the served fit, the prior's centre too, so near its end.
        let (centre, psi) = (sw.coef.clone(), sw.var.clone());
        let (mut coef, mut var) = (centre.clone(), psi.clone());
        let mut chain = Hmm::new(c.clone()).unwrap();
        let mut stats = vec![0.0; 2 * SwitchingCfg::stat_len(2)];
        let mut trans = vec![0.0; 4];
        let mut s = Solve::default();
        let mut past = Vec::new();
        for _ in 0..SEED_ITERATIONS {
            chain
                .sw_forward_backward(&held, &coef, &var, (y0, &origin), &mut stats, &mut trans)
                .unwrap();
            let chances = chain.sw_chances(&trans);
            let ms = MStep {
                cfg: c.switching().unwrap(),
                k: 2,
                m: 2,
                folds: &[200.0; 2],
                ridge: 1e-2,
                p0: 1.0,
                centre: &centre,
                psi: &psi,
                var_in: &var,
                y0,
                origin: &origin,
            };
            let (mut c2, mut v2) = (Vec::new(), Vec::new());
            assert!(ms.solve(&stats, &mut c2, &mut v2, &mut s));
            let gain = chances + ms.gain(&s, (&coef, &var), (&c2, &v2));
            let share = gain / ms.rounding(&s, &c2, &v2);
            (coef, var) = (c2, v2);
            if share <= 1.0 || !past.is_empty() {
                past.push(share);
            }
            // The first is the last of the way there.
            if past.len() == 51 {
                break;
            }
        }
        assert_eq!(past.len(), 51, "{seed}");
        let most = past[1..].iter().copied().fold(0.0, f64::max);
        assert!(most < 1.0 && most > 1e-3, "{seed}: {most:e}");
    }
}
