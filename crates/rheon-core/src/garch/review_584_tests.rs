//! The pre-release review's findings on the GARCH family (PLAN 584, M3): one
//! test or more a finding, named by its ID. Each was written before its fix
//! and failed on the build before it where the finding is a BUG or a TEST.

use super::series::Series;
use super::*;

fn one(vol: GarchVol, dist: GarchDist) -> GarchCfg {
    GarchCfg {
        n_targets: 1,
        vol,
        dist,
        truncation: None,
        variance_targeting: false,
        warm_rows: 4,
        warm_span: None,
        horizons: Vec::new(),
        max_forecast_work: None,
        min_weight: 0.0,
        max_state_bytes: None,
        n_inputs: 0,
        adaptive_start: false,
    }
}

/// The rows a try would fit, in the order it fits them: the ring rotated to
/// its oldest row, as [`Series::start`] does.
fn in_order(s: &Series) -> (Vec<f64>, Vec<f64>) {
    let mut b = s.buffer.clone();
    b.rotate_left(s.head);
    let q = s.xbuf.len() / s.buffer.len().max(1);
    let mut x = s.xbuf.clone();
    x.rotate_left(s.head * q);
    (b.iter().map(|r| r[0]).collect(), x)
}

/// M3-4: a waiting start's ring that resumes growing (`grows` turns true
/// again once another target's buffer is freed) appends its rows in order.
/// Pushed with the ring's head off 0, row 7 landed between the ring's
/// newest rows and its oldest, and the next try fitted 3, 4, 7, 5, 6.
#[test]
fn m3_4_a_ring_that_grows_again_keeps_its_rows_in_order() {
    let c = GarchCfg {
        n_inputs: 1,
        ..one(GarchVol::Garch, GarchDist::Normal)
    };
    let mut s = Series::new(&c);
    let row = |t: usize| (t as f64, [10.0 * t as f64]);
    for t in 1..=4 {
        let (e, x) = row(t);
        let due = s.buffer_row(&c, e, &x, 1.0, None, true);
        assert_eq!(due, t == 4);
    }
    // a try that did not start: the buffer kept, the next try at 4 more
    s.tried = 4;
    s.since = 0;
    s.refits = 1;
    // at its share of the cap: a ring, the oldest leaving
    for t in 5..=6 {
        let (e, x) = row(t);
        s.buffer_row(&c, e, &x, 1.0, None, false);
    }
    assert_ne!(s.head, 0, "the ring's head moved");
    // the cap holds a row more again
    let (e, x) = row(7);
    s.buffer_row(&c, e, &x, 1.0, None, true);
    let (rows, xs) = in_order(&s);
    assert_eq!(rows, vec![3.0, 4.0, 5.0, 6.0, 7.0]);
    assert_eq!(xs, vec![30.0, 40.0, 50.0, 60.0, 70.0]);
    assert_eq!(s.w_sum, 5.0);
}

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(s: &mut u64) -> f64 {
    let (u, v) = (lcg(s), lcg(s));
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// An EGARCH(1,1,1) series of `n` rows at `(α, γ, β)`, its log-variance's
/// mean `ln level` (`ω = (1 − β) ln level`), after 500 discarded rows.
fn egarch_series(agb: [f64; 3], level: f64, n: usize, seed: u64) -> Vec<f64> {
    let [a, g, b] = agb;
    let w = (1.0 - b) * level.ln();
    let mut s = seed;
    let (mut ls, mut z) = (level.ln(), 0.0f64);
    let mut out = Vec::with_capacity(n);
    for t in 0..n + 500 {
        ls = w + a * (z.abs() - super::filter::ABS_Z) + g * z + b * ls;
        z = normal(&mut s);
        if t >= 500 {
            out.push(ls.exp().sqrt() * z);
        }
    }
    out
}

fn run1(m: &mut Garch, ys: &[f64]) -> Vec<f64> {
    ys.iter()
        .map(|y| m.step(&[], &[Some(*y)], 1.0, 1.0).pred[0])
        .collect()
}

/// M3-1: EGARCH's variance through a run of zero returns follows its own
/// recursion, at fixed parameters `(α, γ, β) = (0.10, −0.05, 0.95)`, on
/// every row, whatever the returns' units: 500 rows of the process, 400
/// zero returns, 300 rows of the process, the series read and learned as
/// the model reads it (the parameters held, as a replay holds them). The
/// bound read from the 0.94-weighted mean of `e²` alone fell 6% a row on
/// the zeros and bound after about 250 of them: the variance jumped five
/// orders of magnitude, to a value set by `ln(s/hi)`, a pure number, so
/// not equivariant in the units, and on one-minute returns (`10⁻⁸`) it
/// stayed there after the returns resumed.
#[test]
fn m3_1_egarch_through_a_run_of_zeros_follows_its_recursion_in_any_units() {
    let c = one(GarchVol::Egarch, GarchDist::Normal);
    let (a, g, b) = (0.10, -0.05, 0.95);
    let base = egarch_series([a, g, b], 1.0, 800, 3);
    for level in [1e-8f64, 1e-4, 1.0] {
        let unit = level.sqrt();
        let mut ys: Vec<f64> = base[..500].iter().map(|y| y * unit).collect();
        ys.extend(std::iter::repeat_n(0.0, 400));
        ys.extend(base[500..].iter().map(|y| y * unit));
        let theta = vec![(1.0 - b) * level.ln(), a, g, b];
        let mut s = Series::new(&c);
        s.started = true;
        s.theta = theta.clone();
        s.filter = super::filter::Filter::new(GarchVol::Egarch, 4, 0, level);
        // the process's own recursion, unbounded
        let (mut ls, mut z, mut fresh) = (level.ln(), 0.0f64, true);
        let mut dl = [0.0; 4];
        for (t, &e) in ys.iter().enumerate() {
            if !fresh {
                ls = theta[0] + a * (z.abs() - super::filter::ABS_Z) + g * z + b * ls;
            }
            let want = ls.exp();
            let got = s.read(&c, &[], &mut dl);
            assert!(
                (got / want - 1.0).abs() < 1e-9,
                "{level:e}: row {t}: {got:e} against its recursion's {want:e}"
            );
            s.learn(&c, e, &[], 1.0, got, &dl, true);
            z = e / want.sqrt();
            fresh = false;
        }
    }
}

/// M3-1: the model's reports, learned online through a run of zeros, are
/// the same numbers scaled at three scales of the returns.
#[test]
fn m3_1_egarch_online_through_zeros_is_equivariant_in_the_units() {
    let c = GarchCfg {
        warm_rows: 2000,
        ..one(GarchVol::Egarch, GarchDist::Normal)
    };
    let base = egarch_series([0.10, -0.05, 0.95], 1.0, 2300, 3);
    let mut scaled = Vec::new();
    for level in [1e-8f64, 1e-4, 1.0] {
        let unit = level.sqrt();
        let ys: Vec<f64> = base.iter().map(|y| y * unit).collect();
        let mut m = Garch::new(c.clone()).unwrap();
        let mut out = run1(&mut m, &ys[..2000]);
        assert!(m.started()[0], "{level:e}");
        out.extend(run1(&mut m, &[0.0; 400]));
        out.extend(run1(&mut m, &ys[2000..]));
        scaled.push(out.iter().map(|v| v / level).collect::<Vec<f64>>());
    }
    for (i, o) in scaled.iter().enumerate().skip(1) {
        for (t, (a, b)) in o.iter().zip(&scaled[0]).enumerate() {
            if a.is_nan() && b.is_nan() {
                continue;
            }
            assert!(
                (a / b - 1.0).abs() < 1e-6,
                "scale {i}: row {t}: {a:e} against {b:e}"
            );
        }
    }
}

/// M3-5: EGARCH's set no longer holds the news curve `α |z| + γ z` above 0.
/// A leverage term larger than the magnitude term (a positive return lowers
/// the variance) is Nelson's model and `arch`'s, and its filter contracts:
/// the guard's Lyapunov exponent is below 0 at `(α, γ, β) = (0.10, −0.15,
/// 0.97)`. Held to `α ≥ |γ|`, the fit sat on that face for good, `α + γ =
/// 0`, its variance off the process's after every positive return.
#[test]
fn m3_5_an_egarch_whose_leverage_passes_its_magnitude_is_fitted_off_the_old_face() {
    let c = GarchCfg {
        warm_rows: 6000,
        ..one(GarchVol::Egarch, GarchDist::Normal)
    };
    let ys = egarch_series([0.10, -0.15, 0.97], 1e-4, 6000, 11);
    let mut m = Garch::new(c).unwrap();
    run1(&mut m, &ys);
    assert!(m.started()[0], "{:?}", m.start_report());
    let th = &m.coefficients()[0];
    assert!(th[1] + th[2] < -0.02, "α + γ = {}: {th:?}", th[1] + th[2]);
    assert!(m.invertibility()[0] < 0.0);
}

/// A GJR series (`γ = 0` is a GARCH) of `n` rows after 500 discarded,
/// normal innovations scaled by `scale`.
fn gjr_series(theta: [f64; 4], n: usize, seed: u64, scale: f64) -> Vec<f64> {
    let mut s = seed;
    let (w, a, g, b) = (theta[0], theta[1], theta[2], theta[3]);
    let mut v = w / (1.0 - a - 0.5 * g - b);
    let mut e: f64 = 0.0;
    let mut out = Vec::with_capacity(n);
    for t in 0..n + 500 {
        v = w + (a + if e < 0.0 { g } else { 0.0 }) * e * e + b * v;
        e = v.sqrt() * normal(&mut s);
        if t >= 500 {
            out.push(e * scale);
        }
    }
    out
}

/// M3-10: a start that waits because its fit is not at its optimum says so,
/// `not_converged`, and not that it is warming up: a FIGARCH fitted to a
/// GARCH series is short of its optimum at each try (2,000 rows, then the
/// 2,485 the cap holds). Before the first try it is the warm-up.
#[test]
fn m3_10_a_start_short_of_its_optimum_waits_as_not_converged() {
    let c = GarchCfg {
        truncation: Some(100),
        warm_rows: 2000,
        max_state_bytes: Some(40_000),
        ..one(GarchVol::Figarch, GarchDist::Normal)
    };
    let ys = gjr_series([0.05, 0.08, 0.0, 0.9], 4500, 18, 1.0);
    let mut m = Garch::new(c).unwrap();
    for (t, y) in ys.iter().enumerate() {
        m.step(&[], &[Some(*y)], 1.0, 1.0);
        let tried = t + 1 >= 2000;
        assert_eq!(m.starting(), !tried, "{t}");
        assert_eq!(m.not_converged(), tried, "{t}");
        assert!(!m.no_effect(), "{t}");
    }
    assert_eq!(m.start_report()[0], (2, false));
}
