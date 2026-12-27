//! When the start's passes end: at a gain, and a gain still to come, within
//! the rounding of the likelihood, and not where the rows' own likelihood
//! stops rising, which it does early under a decay or a prior.

use super::ae_tests::{Stop, seeded_by_hand};
use super::tests::{NO_ORIGIN, sc, two_regimes};
use super::tests_origin::settings;
use super::*;
use crate::hmm::HmmCfg;
use crate::{Decay, OnlineModel};

#[test]
fn the_passes_end_at_the_gain_still_to_come() {
    // Nothing moved, past the rounding: the end, at a first pass too.
    assert!(settled(0.0, None, 1e-10, 0.0));
    assert!(settled(1e-3, None, 1e-10, 1e-3));
    assert!(!settled(1.001e-3, None, 1e-10, 1e-3));
    // A first pass shows no rate, however little it gained.
    assert!(!settled(1e-30, None, 1e-10, 0.0));
    // Nor does a gain that does not shrink.
    assert!(!settled(1e-30, Some(1e-30), 1e-10, 0.0));
    assert!(!settled(1e-30, Some(1e-31), 1e-10, 0.0));
    // At a quarter of the last gain each step is half the one before, and the
    // steps to come sum to twice this one: four times its gain.
    let tol = 1e-10;
    for (g, end) in [(0.2499 * tol, true), (0.2501 * tol, false)] {
        assert_eq!(settled(g, Some(4.0 * g), tol, 0.0), end, "{g}");
    }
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

/// A line whose terms are `10¹¹` of its standard deviations is read to
/// `10⁻⁵` of one, so every pass moves it by that: its gain never comes within
/// the likelihood's rounding, and the passes end at the line's, the same one
/// whatever the weights' scale.
#[test]
fn a_start_far_from_0_ends_at_its_rounding() {
    let runs = |intercept: bool, at: f64| -> u64 {
        let mut c = settings(
            sc(intercept, 0, vec![true; 1 + usize::from(intercept)], true),
            1,
            1e-2,
        );
        c.warm_rows = 200;
        (1..=10)
            .map(|seed| {
                let rows: Vec<HeldBy> = two_regimes(200, seed, 0.97)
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
                    .collect();
                let m = started(&c, &rows, 1.0);
                for weight in [2f64.powi(-20), 2f64.powi(20)] {
                    let scaled = started(&c, &rows, weight);
                    let coef = |m: &Hmm| m.sw().unwrap().coef.clone();
                    assert_eq!(coef(&scaled), coef(&m), "{intercept} {at:e} {weight:e}");
                }
                m.solve_failures
            })
            .sum()
    };
    for (intercept, at) in [
        (true, 0.0),
        (true, 1e11),
        (true, 1e12),
        (false, 1e5),
        (false, 1e7),
    ] {
        assert_eq!(runs(intercept, at), 0, "{intercept} {at:e}");
    }
}
