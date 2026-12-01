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
/// `not_converged`, and not that it is warming up; before its first try it
/// is the warm-up; a try with no fit of finite likelihood is
/// `not_converged` too, and one its rows do not identify `not_identified`.
#[test]
fn m3_10_a_start_short_of_its_optimum_waits_as_not_converged() {
    use super::fit::{backcast, fit, mean_square};
    let c = GarchCfg {
        warm_rows: 500,
        ..one(GarchVol::Garch, GarchDist::Normal)
    };
    let ys = gjr_series([0.05, 0.08, 0.0, 0.9], 500, 18, 1.0);
    let mut m = Garch::new(c.clone()).unwrap();
    run1(&mut m, &ys[..499]);
    assert!(m.starting() && !m.not_converged() && !m.no_effect());
    let s = &mut m.series[0];
    s.buffer_row(&c, ys[499], &[], 1.0, None, true);
    let (bc, v) = (backcast(&s.buffer), mean_square(&s.buffer));
    let real = || {
        fit(
            GarchVol::Garch,
            GarchDist::Normal,
            false,
            0,
            &s.buffer,
            &[],
            bc,
            v,
        )
        .unwrap()
    };
    // short of its optimum
    let mut short = real();
    short.sound = false;
    let mut a = s.clone();
    a.settle(&c, Some(short), bc, v);
    assert!(a.not_converged() && !a.warming() && !a.no_effect());
    // no fit with a finite likelihood
    let mut b = s.clone();
    b.settle(&c, None, bc, v);
    assert!(b.not_converged() && !b.warming() && !b.no_effect());
    // not identified
    let mut weak = real();
    weak.lr = 1.0;
    let mut d = s.clone();
    d.settle(&c, Some(weak), bc, v);
    assert!(d.no_effect() && !d.not_converged() && !d.warming());
    // the model's reading of a target's wait
    m.series[0] = a;
    assert!(m.not_converged() && !m.starting() && !m.no_effect());
}

/// M3-2: a GARCH whose optimum lies on the stationarity face, `α + β = 1 −
/// 10⁻⁴`, is stepped from at its first try: the face is a constraint the
/// set holds at every step, not a hypothesis its rows must reject, so the
/// gate reads the uncertainty along it. Held to `SE(P) ≤ 2 (1 − P)` it
/// needed `SE(P) ≤ 2·10⁻⁴`, about two million rows, and waited for good as
/// `not_identified` (the repo's cached BTC one-minute returns put their
/// optimum there).
#[test]
fn m3_2_a_start_on_the_stationarity_face_is_stepped_from() {
    let mut on_face = 0;
    for seed in 0..6u64 {
        let c = GarchCfg {
            warm_rows: 2000,
            ..one(GarchVol::Garch, GarchDist::Normal)
        };
        let ys = gjr_series([0.01, 0.115, 0.0, 0.884_95], 2010, 70 + seed, 1.0);
        let rows: Vec<[f64; 2]> = ys[..2000].iter().map(|&e| [e, 1.0]).collect();
        let v = super::fit::mean_square(&rows);
        let got = super::fit::fit(
            GarchVol::Garch,
            GarchDist::Normal,
            false,
            0,
            &rows,
            &[],
            super::fit::backcast(&rows),
            v,
        )
        .unwrap();
        let p = got.theta[1] + got.theta[2];
        if (p - (1.0 - 1e-4)).abs() > 1e-9 {
            continue;
        }
        on_face += 1;
        assert!(
            got.sound && got.lr > 13.8,
            "{seed}: {:?} {}",
            got.theta,
            got.lr
        );
        let mut m = Garch::new(c).unwrap();
        let out = run1(&mut m, &ys);
        assert!(m.started()[0], "{seed}: {:?}", m.start_report());
        assert_eq!(m.start_report()[0], (0, true), "{seed}");
        assert!(out[2000].is_finite(), "{seed}");
    }
    assert!(on_face >= 2, "{on_face} of 6 fits on the face");
}

/// M3-2: the covariance the gates read is the whole information's inverse at
/// Kish's count, faer's LU inverse (`crate::oracle`), which shares no
/// arithmetic with the Cholesky solve [`super::fit::fisher_cov`] runs,
/// whatever the units of `ω`.
#[test]
fn m3_2_the_covariance_the_gates_read_is_the_informations_inverse() {
    use super::fit::fisher_cov;
    let h0 = [
        4.0, 1.0, 0.5, //
        1.0, 3.0, 0.2, //
        0.5, 0.2, 2.0,
    ];
    for unit in [1e-8, 1.0, 1e6] {
        let d = [1.0 / unit, 1.0, 1.0];
        let h: Vec<f64> = (0..9).map(|i| h0[i] * d[i / 3] * d[i % 3]).collect();
        let scale = 2.0;
        let got = fisher_cov(&h, 3, scale).unwrap();
        let sh: Vec<f64> = h.iter().map(|v| v * scale).collect();
        let want = crate::oracle::inverse(&sh);
        for i in 0..3 {
            for j in 0..3 {
                let size = (want[i * 3 + i] * want[j * 3 + j]).sqrt();
                assert!(
                    (got[i * 3 + j] - want[i * 3 + j]).abs() <= 1e-13 * size,
                    "{unit:e} ({i}, {j}): {} against {}",
                    got[i * 3 + j],
                    want[i * 3 + j]
                );
            }
        }
    }
    // not positive definite, or a scale that is not a positive number
    assert!(fisher_cov(&[1.0, 2.0, 2.0, 1.0], 2, 1.0).is_none());
    assert!(fisher_cov(&h0, 3, 0.0).is_none());
}

/// M3-2: a GJR whose start's fit sits on `α`'s bound at 0 is localized by
/// the whole information, the spread its `α` has on the side the bound
/// leaves open: read on the face alone (`α` fixed), the gate passed at 256
/// rows, and the online steps from that fit had not recovered at 10,000
/// rows (the oracle's two-seed test of GJR at `(0.03, 0.05, 0.10, 0.87)`,
/// seed 0). An information of that shape: `α`'s own spread past the cut,
/// `γ`'s and `β`'s inside it with `α` held.
#[test]
fn m3_2_a_start_on_a_lower_bound_reads_the_spread_the_bound_leaves_open() {
    use super::fit::{fisher_cov, localized};
    // the information at a fit with α at 0 that a face restriction read as
    // localized: β's and γ's spread small with α fixed, α's own past the cut
    let h = [
        400.0, 0.0, 0.0, 0.0, //
        0.0, 20.0, 5.0, 5.0, //
        0.0, 5.0, 300.0, 0.0, //
        0.0, 5.0, 0.0, 300.0,
    ];
    let cov = fisher_cov(&h, 4, 1.0).unwrap();
    assert!(
        cov[5].sqrt() > super::fit::PARAM_SE_CUT,
        "{}",
        cov[5].sqrt()
    );
    // with α fixed at its bound, γ's and β's spread alone: inside the cut
    assert!((1.0f64 / 300.0).sqrt() < super::fit::PARAM_SE_CUT);
    assert!(!localized(
        GarchVol::Gjr,
        GarchDist::Normal,
        4,
        &[1.0, 0.0, 0.1, 0.87],
        &cov,
        4
    ));
}

/// M3-7: each gate a start reads holds at its cut and fails a hair past it,
/// on both sides: every coordinate [`super::fit::localized`] reads, at its
/// domain's width (EGARCH's `γ` and a skewed t's `λ` 2, a t's tail index
/// `2/ν` through `SE(ν)`); the target's `SE(ln v̄)`; the pivot floor the
/// inputs are read under; and the cut is `1 / (2 Φ⁻¹(0.9995))`, its
/// survival function 0.0005 a side.
#[test]
fn m3_7_each_gate_holds_at_its_cut_and_fails_past_it() {
    use super::fit::{
        CHI2_1_999, PARAM_SE_CUT, PIVOT_FLOOR, collinear, localized, target_localized,
    };
    let cut = PARAM_SE_CUT;
    assert!((libm::erfc(1.0 / (2.0 * cut) / std::f64::consts::SQRT_2) - 0.001).abs() < 1e-15);
    assert!((cut - 1.0 / (2.0 * CHI2_1_999.sqrt())).abs() < 1e-16);
    let (under, over) = (1.0 - 1e-9, 1.0 + 1e-9);
    // (form, coordinates p, the coordinate, its width, ν where it is the shape)
    let cases: [(GarchVol, GarchDist, usize, usize, f64); 11] = [
        (GarchVol::Garch, GarchDist::Normal, 3, 1, 1.0),
        (GarchVol::Garch, GarchDist::Normal, 3, 2, 1.0),
        (GarchVol::Gjr, GarchDist::Normal, 4, 1, 1.0),
        (GarchVol::Gjr, GarchDist::Normal, 4, 2, 1.0),
        (GarchVol::Gjr, GarchDist::Normal, 4, 3, 1.0),
        (GarchVol::Egarch, GarchDist::Normal, 4, 1, 1.0),
        (GarchVol::Egarch, GarchDist::Normal, 4, 2, 2.0),
        (GarchVol::Egarch, GarchDist::Normal, 4, 3, 1.0),
        (GarchVol::Figarch, GarchDist::Normal, 4, 2, 1.0),
        (GarchVol::Garch, GarchDist::T, 4, 3, 0.0),
        (GarchVol::Garch, GarchDist::Skewt, 5, 4, 2.0),
    ];
    let nu = 7.0;
    for (vol, dist, p, i, width) in cases {
        let k = vol.k();
        let mut theta = vec![1.0, 0.1, 0.05, 0.8][..k].to_vec();
        theta.extend(&[nu, -0.2][..p - k]);
        // the coordinate's SE at which the gate is at its cut: ν's is the
        // tail index's cut over 2/ν²
        let at = if width == 0.0 {
            cut * nu * nu / 2.0
        } else {
            cut * width
        };
        let cov = |se: f64| {
            let mut c = vec![0.0; p * p];
            c[i * p + i] = se * se;
            c
        };
        assert!(
            localized(vol, dist, k, &theta, &cov(at * under), p),
            "{vol:?} {dist:?} {i}"
        );
        assert!(
            !localized(vol, dist, k, &theta, &cov(at * over), p),
            "{vol:?} {dist:?} {i}"
        );
    }
    // a coordinate not read (ω, a level) moves nothing
    let mut c = vec![0.0; 9];
    c[0] = 1e6;
    assert!(localized(
        GarchVol::Garch,
        GarchDist::Normal,
        3,
        &[1.0, 0.1, 0.8],
        &c,
        3
    ));
    // not a number fails
    c[4] = f64::NAN;
    assert!(!localized(
        GarchVol::Garch,
        GarchDist::Normal,
        3,
        &[1.0, 0.1, 0.8],
        &c,
        3
    ));
    // the target's relative error
    assert!(target_localized(2.0 * cut * under));
    assert!(!target_localized(2.0 * cut * over));
    assert!(!target_localized(f64::NAN));
    // the pivot rule the inputs are read under: [[1, r], [r, 1]]'s second
    // pivot is 1 − r², at any scale of either parameter
    for scale in [1e-6, 1.0, 1e6] {
        let h = |pivot: f64| {
            let r = (1.0 - pivot).sqrt();
            vec![1.0, r * scale, r * scale, scale * scale]
        };
        assert!(!collinear(&h(2.0 * PIVOT_FLOOR), 2, 2), "{scale}");
        assert!(collinear(&h(0.5 * PIVOT_FLOOR), 2, 2), "{scale}");
    }
}

/// M3-7: a fit without inputs is stepped from only once its shock feedback
/// is told from 0 at the start's level, `SE(fb) ≤ fb / Φ⁻¹(0.999)`, on both
/// sides of that cut: GARCH's `α`, GJR's `α + γ/2` (its covariance with
/// both terms read), and none asked of EGARCH or FIGARCH.
#[test]
fn m3_7_the_feedback_is_told_from_0_at_its_cut() {
    use super::fit::{FEEDBACK_REL_SE_CUT, feedback_told};
    let z = 1.0 / FEEDBACK_REL_SE_CUT;
    assert!((0.5 * libm::erfc(z / std::f64::consts::SQRT_2) - 0.001).abs() < 1e-15);
    let (under, over) = (1.0 - 1e-9, 1.0 + 1e-9);
    let diag = |p: usize, i: usize, v: f64| {
        let mut c = vec![0.0; p * p];
        c[i * p + i] = v;
        c
    };
    let th = [1.0, 0.08, 0.9];
    let at = FEEDBACK_REL_SE_CUT * 0.08;
    assert!(feedback_told(
        GarchVol::Garch,
        &th,
        &diag(3, 1, (at * under).powi(2)),
        3
    ));
    assert!(!feedback_told(
        GarchVol::Garch,
        &th,
        &diag(3, 1, (at * over).powi(2)),
        3
    ));
    assert!(!feedback_told(
        GarchVol::Garch,
        &[1.0, 0.0, 0.9],
        &diag(3, 1, 0.0),
        3
    ));
    // GJR: α + γ/2 = 0.05 + 0.04, its variance var(α) + var(γ)/4 + cov(α, γ)
    let th = [1.0, 0.05, 0.08, 0.85];
    let at = FEEDBACK_REL_SE_CUT * 0.09;
    let cov = |v: f64| {
        let mut c = vec![0.0; 16];
        // var(α) = v/2, var(γ) = v, cov(α, γ) = −v/4: v/2 + v/4 − v/4 = v/2
        c[5] = v / 2.0;
        c[10] = v;
        c[6] = -v / 4.0;
        c[9] = -v / 4.0;
        c
    };
    let v = |se: f64| 2.0 * se * se;
    assert!(feedback_told(GarchVol::Gjr, &th, &cov(v(at * under)), 4));
    assert!(!feedback_told(GarchVol::Gjr, &th, &cov(v(at * over)), 4));
    assert!(feedback_told(
        GarchVol::Egarch,
        &[0.0, 0.0, 0.1, 0.9],
        &diag(4, 1, 1.0),
        4
    ));
}

/// A GARCH(1,1) series with standardized Student-t innovations of 6 degrees
/// of freedom, `(ω, α, β)` at `theta`.
fn t_series(theta: [f64; 3], n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    let (w, a, b) = (theta[0], theta[1], theta[2]);
    let mut v = w / (1.0 - a - b);
    let mut e: f64 = 0.0;
    let mut out = Vec::with_capacity(n);
    for t in 0..n + 500 {
        v = w + a * e * e + b * v;
        let chi: f64 = (0..6)
            .map(|_| {
                let x = normal(&mut s);
                x * x
            })
            .sum();
        let z = normal(&mut s) / (chi / 6.0).sqrt() * (4.0f64 / 6.0).sqrt();
        e = v.sqrt() * z;
        if t >= 500 {
            out.push(e);
        }
    }
    out
}

/// A FIGARCH series of truncation 100 at `(ω, φ, d, β)`, after 3,000
/// discarded rows.
fn figarch_series(theta: [f64; 4], n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    let mut f = super::filter::Filter::new(GarchVol::Figarch, 4, 100, 1.0);
    let mut dl = [0.0; 4];
    let mut out = Vec::with_capacity(n);
    for t in 0..n + 3000 {
        let v = f.predict(GarchVol::Figarch, &theta, &[], &mut dl, 0.0);
        let e = v.sqrt() * normal(&mut s);
        f.push(GarchVol::Figarch, e, v, &dl);
        if t >= 3000 {
            out.push(e);
        }
    }
    out
}

/// The default spec of a form: its first try at [`default_garch_warm_rows`],
/// the default cap, one target.
fn default_of(vol: GarchVol, dist: GarchDist, targeted: bool) -> GarchCfg {
    GarchCfg {
        warm_rows: default_garch_warm_rows(vol, dist, targeted, 0),
        variance_targeting: targeted,
        truncation: (vol == GarchVol::Figarch).then_some(100),
        ..one(vol, dist)
    }
}

/// The row a model of `c` first reports on `ys`, if it does.
fn first_report(c: &GarchCfg, ys: &[f64]) -> Option<usize> {
    let mut m = Garch::new(c.clone()).unwrap();
    run1(&mut m, ys).iter().position(|v| v.is_finite())
}

/// M3-7: the default configuration starts on each form's own process, every
/// form and innovation and variance targeting: by the doubling from its
/// first try, so at a power of two times it, and well inside what the
/// default cap holds (16,372 rows for one target). One GARCH series at
/// persistence 0.98 was all the default was held to.
#[test]
fn m3_7_the_default_start_starts_every_form_on_its_own_process() {
    let n = 8192;
    let cases: Vec<(GarchVol, GarchDist, bool, Vec<f64>)> = vec![
        (
            GarchVol::Garch,
            GarchDist::Normal,
            false,
            gjr_series([0.02, 0.08, 0.0, 0.9], n, 1, 1.0),
        ),
        (
            GarchVol::Gjr,
            GarchDist::Normal,
            false,
            gjr_series([0.02, 0.03, 0.1, 0.9], n, 2, 1.0),
        ),
        (
            GarchVol::Egarch,
            GarchDist::Normal,
            false,
            egarch_series([0.15, -0.08, 0.97], 1.0, n, 3),
        ),
        (
            GarchVol::Figarch,
            GarchDist::Normal,
            false,
            figarch_series([0.03, 0.2, 0.4, 0.5], n, 4),
        ),
        (
            GarchVol::Garch,
            GarchDist::T,
            false,
            t_series([0.02, 0.08, 0.9], n, 5),
        ),
        (
            GarchVol::Gjr,
            GarchDist::T,
            false,
            t_series([0.02, 0.08, 0.9], n, 6),
        ),
        (
            GarchVol::Garch,
            GarchDist::Skewt,
            false,
            t_series([0.02, 0.08, 0.9], n, 7),
        ),
        (
            GarchVol::Garch,
            GarchDist::Normal,
            true,
            gjr_series([0.02, 0.08, 0.0, 0.9], n, 8, 1.0),
        ),
    ];
    for (vol, dist, targeted, ys) in cases {
        let c = default_of(vol, dist, targeted);
        let n0 = c.warm_rows;
        let at = first_report(&c, &ys);
        let Some(at) = at else {
            panic!("{vol:?} {dist:?} {targeted}: no start in {n} rows");
        };
        assert!(
            at % n0 == 0 && (at / n0).is_power_of_two(),
            "{vol:?} {dist:?} {targeted}: {at}"
        );
    }
}

/// M3-3's measurement, run by hand (`cargo test --release -p rheon-core --lib
/// m3_3_measure -- --ignored --nocapture`): the default start's first report
/// by persistence, and the handoff it makes, the mean log score over rows
/// 20,000 to 40,000 against the process's own variance and against a start
/// at 16,000 rows, about what the default cap holds (16,372).
#[test]
#[ignore = "a measurement, printed"]
fn m3_3_measure() {
    let n = 40_000;
    let score = |vs: &[f64], ys: &[f64]| -> f64 {
        let (mut s, mut c) = (0.0, 0.0);
        for t in 20_000..n {
            if vs[t].is_finite() {
                s += -0.5 * (vs[t].ln() + ys[t] * ys[t] / vs[t]);
                c += 1.0;
            }
        }
        s / c
    };
    for alpha in [0.05, 0.10] {
        for p in [0.95, 0.98, 0.99, 0.995, 0.998, 0.999] {
            let mut starts = Vec::new();
            let (mut gap_true, mut gap_late) = (0.0, 0.0);
            for seed in 0..5u64 {
                let theta = [1.0 - p, alpha, 0.0, p - alpha];
                let ys = gjr_series(theta, n, 1000 + seed, 1.0);
                // the process's own variance
                let mut v = 1.0;
                let mut truth = Vec::with_capacity(n);
                let mut prev: f64 = 0.0;
                for (t, &e) in ys.iter().enumerate() {
                    if t > 0 {
                        v = theta[0] + alpha * prev * prev + theta[3] * v;
                    }
                    truth.push(v);
                    prev = e;
                }
                let c = default_of(GarchVol::Garch, GarchDist::Normal, false);
                let mut m = Garch::new(c.clone()).unwrap();
                let out = run1(&mut m, &ys);
                starts.push(out.iter().position(|v| v.is_finite()));
                let late = GarchCfg {
                    warm_rows: 16_000,
                    ..c
                };
                let mut ml = Garch::new(late).unwrap();
                let out_late = run1(&mut ml, &ys);
                let s = score(&out, &ys);
                gap_true += score(&truth, &ys) - s;
                gap_late += score(&out_late, &ys) - s;
            }
            eprintln!(
                "alpha {alpha} P {p}: starts {starts:?}; per row, truth − default {:.2e}, 16000-row start − default {:.2e}",
                gap_true / 5.0,
                gap_late / 5.0
            );
        }
    }
}

/// The largest form's set, GARCH with a skewed t and eight inputs, its
/// shape's ranges beside it as the fit's decrement reads them: 16
/// constraints on 13 coordinates.
fn largest_set() -> super::linalg::HalfSpaces {
    let base = super::fit::set_of(GarchVol::Garch, 8, 1e-6);
    let n = base.n + 2;
    let mut a = Vec::new();
    for row in base.a.chunks(base.n) {
        a.extend_from_slice(row);
        a.extend([0.0, 0.0]);
    }
    let mut b = base.b.clone();
    for (j, (lo, hi)) in [(2.05, 300.0), (-0.99, 0.99)].into_iter().enumerate() {
        for (sign, bound) in [(1.0, lo), (-1.0f64, -hi)] {
            let mut row = vec![0.0; n];
            row[base.n + j] = sign;
            a.extend(row);
            b.push(bound);
        }
    }
    super::linalg::HalfSpaces { a, b, n }
}

/// The exact projection of a point outside `set` in a metric of condition
/// about 10⁶ against faer's solve of the same conditions
/// (`crate::oracle::project_qp`, which solves every set).
fn exact_against_faer(set: &super::linalg::HalfSpaces, points: usize, seed: u64) {
    let n = set.n;
    let mut seed = seed;
    for _ in 0..points {
        let mut x: Vec<f64> = (0..n).map(|_| normal(&mut seed)).collect();
        x[0] = x[0].abs() + 0.1;
        let mut m = vec![0.0; n * n];
        for i in 0..n {
            m[i * n + i] = 1.0 + 1e6 * lcg(&mut seed);
        }
        let got = set.project_exact(&x, &m).unwrap();
        let want = crate::oracle::project_qp(&m, &x, &set.a, &set.b, 1e-12).unwrap();
        for (g, w) in got.iter().zip(&want) {
            assert!(
                (g - w).abs() <= 1e-9 * (1.0 + w.abs()),
                "{got:?} against {want:?}"
            );
        }
    }
}

/// M3-14: the exact projection's cost as its docstring states it, at the
/// largest form: 65,399 sets of at most 13, 36,860 once the shape's ranges'
/// opposed pairs are skipped, 697 of at most three; and, returning the
/// first set that meets the optimality conditions, it returns the
/// minimizer faer's solve gives, on GJR's set with a t.
#[test]
fn m3_14_the_exact_projection_costs_what_it_says_and_finds_the_minimizer() {
    let set = largest_set();
    let (r, n) = (set.b.len(), set.n);
    assert_eq!((r, n), (16, 13));
    let opposed = |i: usize, j: usize| {
        (0..n).all(|c| set.a[i * n + c] == -set.a[j * n + c]) && set.b[i] != -set.b[j]
    };
    let (mut all, mut kept, mut three) = (0, 0, 0);
    for mask in 0u32..(1 << r) {
        let s: Vec<usize> = (0..r).filter(|i| mask >> i & 1 == 1).collect();
        if s.len() > n {
            continue;
        }
        all += 1;
        three += usize::from(s.len() <= 3);
        if !s
            .iter()
            .enumerate()
            .any(|(x, &i)| s[x + 1..].iter().any(|&j| opposed(i, j)))
        {
            kept += 1;
        }
    }
    assert_eq!((all, kept, three), (65_399, 36_860, 697));
    // GJR's set with a t's range beside it
    let base = super::fit::gjr_set(1e-6);
    let n = base.n + 1;
    let mut a = Vec::new();
    for row in base.a.chunks(base.n) {
        a.extend_from_slice(row);
        a.push(0.0);
    }
    let mut b = base.b.clone();
    a.extend([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0]);
    b.extend([2.05, -300.0]);
    exact_against_faer(&super::linalg::HalfSpaces { a, b, n }, 40, 5);
}

/// M3-14 at the largest form, whose oracle solves all 65,399 sets a point.
#[test]
#[ignore = "extended: faer's oracle solves every one of 65,399 sets a point, 25 s a point unoptimized"]
fn m3_14_the_largest_forms_exact_projection_is_the_minimizer() {
    exact_against_faer(&largest_set(), 2, 7);
}

/// M3-11's measurement, run by hand (`cargo test --release -p rheon-core
/// --lib m3_11_measure -- --ignored --nocapture`): the time of one FIGARCH
/// try by its rows and lags.
#[test]
#[ignore = "a measurement, printed"]
fn m3_11_measure() {
    for m in [100usize, 1000] {
        for rows in [2000usize, 4000, 8000, 16_000] {
            let ys = figarch_series([0.03, 0.2, 0.4, 0.5], rows, 9);
            let buf: Vec<[f64; 2]> = ys.iter().map(|&e| [e, 1.0]).collect();
            let (bc, v) = (super::fit::backcast(&buf), super::fit::mean_square(&buf));
            let t0 = std::time::Instant::now();
            let got = super::fit::fit(
                GarchVol::Figarch,
                GarchDist::Normal,
                false,
                m,
                &buf,
                &[],
                bc,
                v,
            );
            let dt = t0.elapsed().as_secs_f64();
            eprintln!(
                "M {m} rows {rows}: {dt:.3} s, sound {:?}",
                got.map(|g| (g.sound, g.se_ok))
            );
        }
    }
}

/// M3-11: a FIGARCH try reads at most `FIGARCH_TRY_WORK / M` rows: the
/// buffer's bound at the 64 MiB ceiling is that, not the four million rows
/// the bytes allow; a `warm_rows` past it is refused; and a first span of
/// the clock that buffered more fits its latest rows alone, the oldest let
/// go with their weight.
#[test]
fn m3_11_a_figarch_try_reads_at_most_its_work_over_its_lags() {
    use super::series::bound;
    let big = GarchCfg {
        truncation: Some(1000),
        max_state_bytes: Some(GARCH_STATE_BYTES_CEILING),
        ..one(GarchVol::Figarch, GarchDist::Normal)
    };
    assert_eq!(bound(&big), FIGARCH_TRY_WORK / 1000);
    assert!(
        bound(&GarchCfg {
            vol: GarchVol::Garch,
            truncation: None,
            ..big.clone()
        }) > 4_000_000
    );
    let over = GarchCfg {
        warm_rows: (FIGARCH_TRY_WORK / 1000) as usize + 1,
        ..big.clone()
    };
    assert!(over.validate().unwrap_err().contains("at most 16777 rows"));
    let at = GarchCfg {
        warm_rows: (FIGARCH_TRY_WORK / 1000) as usize,
        ..big
    };
    at.validate().unwrap();
    // a span's first try past the bound: M = 2¹⁶, so 256 rows
    let m = 1 << 16;
    let c = GarchCfg {
        truncation: Some(m),
        warm_rows: 1,
        warm_span: Some(300.0),
        max_state_bytes: Some(1 << 21),
        ..one(GarchVol::Figarch, GarchDist::Normal)
    };
    let ys = figarch_series([0.03, 0.2, 0.4, 0.5], 400, 12);
    let mut g = Garch::new(c).unwrap();
    for (t, y) in ys.iter().enumerate() {
        g.stamp_next(crate::Stamp::from(t as f64));
        g.step(&[], &[Some(*y)], 1.0, 1.0);
        let s = &g.series[0];
        if s.refits + u32::from(s.started) > 0 {
            assert_eq!(t, 300, "the span closes at its first row past it");
            assert!(!s.started, "301 rows identify no FIGARCH here");
            assert_eq!((s.buffer.len(), s.dropped, s.w_sum), (256, 45, 256.0));
            break;
        }
    }
}
