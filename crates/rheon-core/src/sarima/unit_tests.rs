//! What a regressor's coefficient is held to `max_se` in (PLAN 1133): its
//! regressor's deviation where a constant stands beside it, its root mean
//! square where none does, and there the level the regressors carry between
//! them too. Each is read against the information written out by hand and
//! inverted by faer's LU, on both sides of the bound, in the start's gate
//! and in the running one.

use super::super::est_tests::{estimated, normal, opened, run as rows, some};
use super::super::{Sarima, SarimaCfg};
use super::*;
use crate::{Decay, oracle};

fn shape(k: usize, p: usize) -> Shape {
    Shape {
        k,
        p,
        q: 0,
        sp: 0,
        sq: 0,
        s: 0,
        stationary: true,
        invertible: true,
    }
}

/// The rows of a case: its regressors, row by row.
type Rows = Vec<Vec<f64>>;

/// A target of `phi` about the regressors' sum, and its buffer at weights
/// that differ.
fn buffer(x: &Rows, phi: f64, seed: u64) -> (Buffer, Vec<f64>) {
    let (mut s, mut u) = (seed, 0.0);
    let (mut buf, mut w) = (Buffer::default(), Vec::new());
    for (t, row) in x.iter().enumerate() {
        u = phi * u + normal(&mut s);
        let y: f64 = 0.5 * row.iter().sum::<f64>() + u;
        let wt = [1.0, 0.5, 2.0][t % 3];
        buf.push(y, wt, Some(row), row.len());
        w.push(wt);
    }
    (buf, w)
}

/// What a coefficient is read in.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Unit {
    Deviation,
    Rms,
    /// Always 0: not read.
    Dead,
}
use Unit::{Dead, Deviation, Rms};

/// The largest standard error, in innovations, of an accepted start: each
/// coefficient's in the unit said, the polynomial's as it is, and the
/// level's at the regressors' means where `level`; and which was largest.
/// From the information's inverse and moments taken in two passes.
fn largest(a: &Accepted, x: &Rows, w: &[f64], units: &[Unit], level: bool) -> (f64, usize) {
    let (n, k) = (a.par.len(), units.len());
    let sw = oracle::sum(w.iter().copied());
    let kish = sw * sw / oracle::sum(w.iter().map(|w| w * w));
    let cov = oracle::inverse(&a.rp);
    let mean: Vec<f64> = (0..k)
        .map(|i| oracle::dot(x.iter().zip(w).map(|(r, w)| (r[i], *w))) / sw)
        .collect();
    let about = |i: usize, c: f64| {
        let d = x.iter().zip(w).map(|(r, w)| (r[i] - c, r[i] - c, *w));
        (oracle::dot3(d) / sw).sqrt()
    };
    let mut all: Vec<f64> = (0..n)
        .map(|i| {
            let unit = match units.get(i) {
                None => a.sigma2.sqrt(),
                Some(Deviation) => about(i, mean[i]),
                Some(Rms) => about(i, 0.0),
                Some(Dead) => 0.0,
            };
            unit * (cov[i * n + i] / kish).sqrt()
        })
        .collect();
    if level {
        let mut m = mean.clone();
        m.resize(n, 0.0);
        all.push((oracle::quad_form(&a.rp, &m) / kish).sqrt());
    }
    let at = (0..all.len()).max_by(|&i, &j| all[i].total_cmp(&all[j]));
    (all[at.unwrap()], at.unwrap())
}

struct Case {
    what: &'static str,
    /// The autoregression, where there is one.
    phi: Option<f64>,
    units: &'static [Unit],
    level: bool,
    /// The place of the standard error that decides: a coefficient's, or
    /// one past the last for the level's.
    decides: usize,
    x: Rows,
}

/// `n` rows of `row(t, noise)`.
fn made(n: usize, seed: u64, row: impl Fn(usize, &mut dyn FnMut() -> f64) -> Vec<f64>) -> Rows {
    let mut s = seed;
    (0..n).map(|t| row(t, &mut || normal(&mut s))).collect()
}

fn cases() -> Vec<Case> {
    let case = |what, phi, units, level, decides, x| Case {
        what,
        phi,
        units,
        level,
        decides,
        x,
    };
    vec![
        case(
            "a mean and a spread of half of it, alone",
            Some(0.6),
            &[Rms],
            true,
            0,
            made(200, 1, |_, e| vec![1.0 + 0.5 * e()]),
        ),
        case(
            "a spread of one part in 1e7, alone",
            Some(0.6),
            &[Rms],
            true,
            0,
            made(200, 2, |_, e| vec![0.1 * (1.0 + 1e-7 * e())]),
        ),
        case(
            "a constant alone",
            Some(0.6),
            &[Rms],
            false,
            0,
            made(200, 3, |_, _| vec![0.3]),
        ),
        case(
            "beside a constant",
            None,
            &[Deviation, Rms],
            false,
            1,
            made(200, 4, |_, e| vec![0.2 + e(), 2.0]),
        ),
        case(
            "beside a constant too small to decide",
            Some(-0.9),
            &[Rms, Deviation],
            false,
            1,
            // Alternating, as the noise does, about a mean of 0.3.
            made(200, 5, |t, _| {
                vec![2.0, 0.3 + if t % 2 == 0 { 1.0 } else { -1.0 }]
            }),
        ),
        case(
            "beside a regressor that is always 0, which is no constant",
            Some(0.6),
            &[Dead, Rms],
            true,
            1,
            made(200, 6, |_, e| vec![0.0, 1.0 + 0.5 * e()]),
        ),
        case(
            "two indicators that sum to 1",
            Some(0.6),
            &[Rms, Rms],
            true,
            3,
            made(200, 7, |_, e| {
                let on = f64::from(u8::from(e() > 0.0));
                vec![on, 1.0 - on]
            }),
        ),
        case(
            "seven indicators that sum to 1",
            Some(0.6),
            &[Rms; 7],
            true,
            8,
            made(280, 8, |t, _| {
                (0..7).map(|i| f64::from(u8::from(t % 7 == i))).collect()
            }),
        ),
        case(
            "three means and spreads",
            Some(0.6),
            &[Rms; 3],
            true,
            4,
            made(200, 9, |_, e| {
                vec![1.0 + 0.5 * e(), -2.0 + e(), 0.1 + 0.05 * e()]
            }),
        ),
    ]
}

/// The start passes at the largest of the standard errors the rule reads and
/// not just under it, and the run it becomes under a decay passes at the
/// same.
#[test]
fn both_gates_read_each_regressor_in_its_unit() {
    let mut work = Work::default();
    for c in cases() {
        let what = c.what;
        let (k, p) = (c.units.len(), usize::from(c.phi.is_some()));
        let shape = shape(k, p);
        let (buf, w) = buffer(&c.x, c.phi.unwrap_or(0.0), 11);
        let Ok(a) = fit(&shape, &buf, 1e9, 1) else {
            panic!("{what}: no start at a loose bound");
        };
        let (se, at) = largest(&a, &c.x, &w, c.units, c.level);
        assert_eq!(at, c.decides, "{what}: {se}");
        let start = |bound: f64| fit(&shape, &buf, bound, 1).map(|_| ());
        assert_eq!(start(se * (1.0 + 1e-6)), Ok(()), "{what}");
        assert_eq!(
            start(se * (1.0 - 1e-6)),
            Err(SarimaWait::NotIdentified),
            "{what}"
        );
        let run = Run::of(a, 1.0, true);
        assert_eq!(run.gate(&shape, se * (1.0 + 1e-6), &mut work), None);
        assert_eq!(
            run.gate(&shape, se * (1.0 - 1e-6), &mut work),
            Some(SarimaWait::NotIdentified),
            "{what}"
        );
    }
}

/// A regressor whose mean is 0 has one unit, its deviation and its root mean
/// square being the same, and carries no level: alone or two together, the
/// start passes where its standard error in the deviation does.
#[test]
fn a_regressor_of_mean_0_is_read_in_its_deviation() {
    for k in [1, 2] {
        // Each value, then its negative, at one weight: a mean of exactly 0.
        let (mut s, mut last) = (4, vec![0.0; k]);
        let x: Rows = (0..200)
            .map(|t| {
                for v in &mut last {
                    *v = if t % 2 == 0 { normal(&mut s) } else { -*v };
                }
                last.clone()
            })
            .collect();
        let (mut buf, mut u) = (Buffer::default(), 0.0);
        for row in &x {
            u = 0.6 * u + normal(&mut s);
            buf.push(row[0] + u, 1.0, Some(row), k);
        }
        let shape = shape(k, 1);
        let (sd, rms, _, _, moments) = spreads(&shape, &buf);
        assert_eq!(sd, rms);
        assert!((0..k).all(|i| moments[2 * i] == 0.0));
        let a = fit(&shape, &buf, 1e9, 1).unwrap_or_else(|why| panic!("{why:?}"));
        let (se, _) = largest(&a, &x, &[1.0; 200], &vec![Deviation; k], false);
        let start = |bound: f64| fit(&shape, &buf, bound, 1).map(|_| ());
        assert_eq!(start(se * (1.0 + 1e-9)), Ok(()), "{k}");
        assert_eq!(start(se * (1.0 - 1e-9)), Err(SarimaWait::NotIdentified));
    }
}

/// Powers of two in the target's units and the regressors' move no verdict
/// and no estimate, at a bound to either side of the largest standard error.
#[test]
fn the_gate_does_not_depend_on_the_units() {
    let x = made(200, 12, |_, e| vec![1.0 + 0.5 * e(), -2.0 + e()]);
    let at = |cy: f64, cx: [f64; 2], bound: f64| {
        let (mut s, mut u, mut buf) = (5, 0.0, Buffer::default());
        for r in &x {
            u = 0.6 * u + normal(&mut s);
            let row = [cx[0] * r[0], cx[1] * r[1]];
            buf.push(cy * (r[0] + r[1] + u), 1.0, Some(&row), 2);
        }
        fit(&shape(2, 1), &buf, bound, 1)
    };
    let Ok(a) = at(1.0, [1.0, 1.0], 1e9) else {
        panic!("no start at a loose bound");
    };
    let (se, _) = largest(&a, &x, &[1.0; 200], &[Rms, Rms], true);
    for (cy, cx) in [
        (1.0, [1.0, 1.0]),
        (2f64.powi(40), [1.0, 1.0]),
        (1.0, [2f64.powi(30), 2f64.powi(-30)]),
        (2f64.powi(-20), [2f64.powi(-50), 1.0]),
    ] {
        let up = at(cy, cx, se * (1.0 + 1e-5));
        let up = up.unwrap_or_else(|why| panic!("{cy} {cx:?}: {why:?}"));
        assert!((up.par[2] - a.par[2]).abs() < 1e-7);
        let under = at(cy, cx, se * (1.0 - 1e-5)).map(|_| ()).err();
        assert_eq!(under, Some(SarimaWait::NotIdentified), "{cy} {cx:?}");
    }
}

/// An AR(1) of 0.8 about 0.5, `n` values.
fn level_series(n: usize) -> Vec<f64> {
    let (mut rng, mut u) = (7, 0.0);
    (0..n + 200)
        .map(|_| {
            u = 0.8 * u + normal(&mut rng);
            0.5 + u
        })
        .skip(200)
        .collect()
}

/// Its running sum: a series that drifts by 0.5 a row.
fn drifting(n: usize) -> Vec<f64> {
    let mut sum = 0.0;
    level_series(n)
        .iter()
        .map(|v| {
            sum += v;
            sum
        })
        .collect()
}

fn model(order: [usize; 3], k: usize, decay: Decay) -> Sarima {
    Sarima::new(SarimaCfg {
        decay,
        ..estimated(order, [0, 0, 0, 0], k)
    })
    .unwrap()
}

/// Where a start opens on the rows `x`, no decay.
fn opens(order: [usize; 3], ys: &[f64], x: &Rows) -> Option<usize> {
    let mut m = model(order, x[0].len(), Decay::Halflife(f64::INFINITY));
    opened(&rows(&mut m, &some(ys), &x.concat(), &vec![1.0; ys.len()]))
}

/// A feature that carries the level opens where the constant does as its
/// spread goes to nothing: from one part in 10 down there is no cliff.
#[test]
fn a_feature_that_carries_the_level_waits_as_a_constant_does() {
    let ys = level_series(4_000);
    let at = |by: f64| {
        let x = made(ys.len(), 3, |_, e| vec![0.1 * (1.0 + by * e())]);
        opens([1, 0, 0], &ys, &x)
    };
    let one = at(0.0).expect("opens");
    assert!(one > 2_000, "{one}");
    for by in [1e-9, 1e-7, 1e-5, 1e-3] {
        assert_eq!(at(by), Some(one), "a spread of {by}");
    }
    let some_spread = at(0.5).expect("opens");
    assert!(some_spread < one / 4, "{some_spread}");
}

/// A trend's step under `d = 1` carries a drift, however large the trend's
/// values and so its step's rounding; a constant beside it differences to 0
/// and is none.
#[test]
fn a_trends_step_waits_whatever_its_rounding() {
    let ys = drifting(4_000);
    let trend = |by: f64, from: f64| -> Rows {
        (0..ys.len())
            .map(|t| vec![by * (from + t as f64)])
            .collect()
    };
    let one = opens([1, 1, 0], &ys, &trend(1.0, 0.0)).expect("opens");
    assert!(one > 2_000, "{one}");
    for (by, from) in [(0.1, 5e4), (0.1, 1e8), (0.1, 1e9), (1.0 / 86_400.0, 1.7e9)] {
        assert_eq!(opens([1, 1, 0], &ys, &trend(by, from)), Some(one), "{from}");
    }
    let beside = |by: f64, from: f64| -> Rows {
        let x = trend(by, from);
        x.iter().map(|r| vec![1.0, r[0]]).collect()
    };
    let one = opens([1, 1, 0], &ys, &beside(1.0, 0.0)).expect("opens");
    assert!(one > 2_000, "{one}");
    assert_eq!(opens([1, 1, 0], &ys, &beside(0.1, 1e9)), Some(one));
}

/// Which rows a decayed model serves, a gap of `gap` rows before row `at`.
fn served(order: [usize; 3], ys: &[f64], x: &Rows, at: usize, gap: f64) -> Vec<bool> {
    let mut m = model(order, x[0].len(), Decay::Halflife(1_500.0));
    let mut out = crate::Step::default();
    ys.iter()
        .zip(x)
        .enumerate()
        .map(|(i, (y, x))| {
            let d = if i == at { gap } else { 1.0 };
            crate::OnlineModel::step_into(&mut m, x, &[Some(*y)], d, 1.0, &mut out);
            out.pred[0].is_finite()
        })
        .collect()
}

/// Under a decay a trend's step is read at its size on every row, whatever
/// its rounding does: after a gap the rows withheld are those of `t`.
#[test]
fn a_decayed_run_holds_a_trends_step_on_every_row() {
    let ys = drifting(9_000);
    let at = |by: f64, from: f64| {
        let x: Rows = (0..ys.len())
            .map(|t| vec![by * (from + t as f64)])
            .collect();
        served([1, 1, 0], &ys, &x, 6_000, 15_000.0)
    };
    let one = at(1.0, 0.0);
    let withheld = one[6_001..].iter().filter(|s| !**s).count();
    assert!(one[5_999] && withheld > 1_000, "{withheld}");
    for from in [5e4, 1e9] {
        assert!(at(0.1, from) == one, "from {from}");
    }
}

/// A trend's step beside a feature that drifts: the step is the constant on
/// every row, so the feature's unit does not turn with the step's rounding.
#[test]
fn a_decayed_run_reads_a_feature_beside_a_trends_step_in_its_deviation() {
    let ys = drifting(9_000);
    let at = |by: f64, from: f64| {
        let (mut s, mut sum) = (6, 0.0);
        let x: Rows = (0..ys.len())
            .map(|t| {
                sum += 3.0 + normal(&mut s);
                vec![by * (from + t as f64), sum]
            })
            .collect();
        served([1, 1, 0], &ys, &x, 6_000, 15_000.0)
    };
    let one = at(1.0, 0.0);
    assert!(one[5_999] && one[6_001..].iter().filter(|s| !**s).count() > 1_000);
    assert!(at(0.1, 5e4) == one);
}

/// A regressor that varied and then holds, no constant beside it, carries
/// the level from there on, and the running gate holds it: after a gap the
/// level is not known, and the rows withheld are one run, near a constant's.
#[test]
fn a_regressor_that_stopped_moving_is_held_as_a_level() {
    let ys = level_series(9_000);
    let x = made(ys.len(), 9, |t, e| {
        vec![if t < 3_000 { 0.3 + e() } else { 0.3 }]
    });
    let held = served([1, 0, 0], &ys, &x, 6_000, 15_000.0);
    let constant = served([1, 0, 0], &ys, &vec![vec![0.3]; ys.len()], 6_000, 15_000.0);
    assert!(held[5_999]);
    // The rows from before it stopped still tell a little of the level.
    let turns = |s: &[bool]| s.windows(2).filter(|w| w[0] != w[1]).count();
    let withheld = |s: &[bool]| s.iter().filter(|s| !**s).count() as f64;
    let (h, c) = (&held[6_001..], &constant[6_001..]);
    assert_eq!((turns(h), turns(c)), (1, 1));
    assert!(withheld(c) > 2_000.0 && withheld(h) > 0.75 * withheld(c));
}

/// The deviation beside a constant, the root mean square with none, for the
/// constant itself, and for a second regressor of no spread.
#[test]
fn a_size_is_what_a_regressor_adds() {
    assert_eq!(size(1, 0.5, 2.0, Some(0)), 0.5);
    assert_eq!(size(0, 0.5, 2.0, Some(0)), 2.0);
    assert_eq!(size(0, 0.5, 2.0, None), 2.0);
    assert_eq!(size(1, 0.0, 2.0, Some(0)), 2.0);
}

fn carrier(parts: &[(f64, f64)], kish: f64) -> Option<usize> {
    level_carrier(parts.iter().copied(), kish)
}

/// The regressor that carries the level as a constant is the one of the
/// least spread for its size, where a running mean's rounding could have
/// left that spread: `kish + 1` units in the last place of its square.
#[test]
fn the_running_gate_knows_a_constant_by_its_rounding() {
    let edge = |kish: f64| (kish + 1.0) * f64::EPSILON;
    for kish in [5.0, 100.0, 4_328.0] {
        let e = edge(kish);
        assert_eq!(carrier(&[(4.0 * e, 4.0)], kish), Some(0));
        assert_eq!(carrier(&[(4.0 * e.next_up(), 4.0)], kish), None);
        // The least spread for its size, not the least.
        let two = [(1e3 * e, 1e4), (e, 1.0)];
        assert_eq!(carrier(&two, kish), Some(0));
        assert_eq!(carrier(&[two[1], two[0]], kish), Some(1));
    }
    // A regressor that is always 0 is none, and of two the first.
    assert_eq!(carrier(&[(0.0, 0.0)], 9.0), None);
    assert_eq!(carrier(&[(0.0, 0.0), (0.0, 1.0)], 9.0), Some(1));
    assert_eq!(carrier(&[(0.0, 1.0), (0.0, 1.0)], 9.0), Some(0));
    assert_eq!(carrier(&[(1.0, 2.0)], 9.0), None);
    assert_eq!(carrier(&[], 9.0), None);
}

/// A trend's step beside a feature with a mean: the running mean's rounding
/// leaves the step a spread, and it is a constant all the same on every row,
/// at every half-life, so the feature's unit does not change with it.
#[test]
fn a_running_mean_keeps_a_constant_one() {
    for h in [20.0, 1_500.0, 100_000.0] {
        let f = 0.5f64.powf(1.0 / h);
        for from in [5e4, 1e8] {
            let step = |t: usize| 0.1 * (from + (t + 1) as f64) - 0.1 * (from + t as f64);
            let (mut v, mut v2, mut xm) = (1.0, 1.0, [step(0), step(0) * step(0)]);
            for t in 1..30_000 {
                (v, v2) = (f * v + 1.0, f * f * v2 + 1.0);
                let (a, x) = (1.0 / v, step(t));
                xm[0] += a * (x - xm[0]);
                xm[1] += a * (x * x - xm[1]);
                let about = (xm[1] - xm[0] * xm[0]).max(0.0);
                assert!(carrier(&[(about, xm[1])], v * v / v2).is_some());
            }
        }
    }
}
