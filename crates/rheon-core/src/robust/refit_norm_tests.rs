//! The refit of a target's first rows under a redescending norm: the Huber fit
//! of those rows, then the norm's fixed point from it, each checked against an
//! iteratively reweighted least squares written here; rows a norm rejects
//! altogether leave the last fit; a refit no pass solves counts one failure;
//! and an unsettled try's buffer is read as the residuals it left.

use super::half_fit_tests::{irls, least_squares, leverage_data, median};
use super::refit_tests::{adaptive, one};
use super::*;
use crate::OnlineModel;

fn cfg(delta: f64, rows: u32) -> RobustCfg {
    let mut cfg = adaptive(RobustLoss::Huber { delta }).cfg().clone();
    cfg.norm = crate::HuberNorm::Tukey;
    cfg.refit_rows = rows;
    cfg
}

fn tukey(delta: f64) -> impl Fn(f64) -> f64 {
    move |u| {
        let v = u / delta;
        if v < 1.0 {
            (1.0 - v * v) * (1.0 - v * v)
        } else {
            0.0
        }
    }
}

fn huber(u: f64) -> f64 {
    if u <= 1.345 { 1.0 } else { 1.345 / u }
}

/// The model after every row of `data`, the refit over all of them on the last.
fn refit_of(cfg: RobustCfg, data: &[(f64, f64)]) -> Robust {
    let mut m = Robust::new(cfg).expect("a valid configuration");
    for &(x, y) in data {
        m.step(&[x], &[Some(y)], 1.0, 1.0);
    }
    assert!(m.refit_status()[0].done, "the refit ran");
    m
}

/// Skewed noise with no row far out: every row keeps a weight under the
/// default cut.
fn skewed() -> Vec<(f64, f64)> {
    (0..120_u32)
        .map(|i| {
            let x = (f64::from(i) * 0.37).sin();
            let u = (f64::from(i) * 0.618_034).fract();
            (x, 1.0 + 2.0 * x + 2.0 * u * u * u - 0.5)
        })
        .collect()
}

fn assert_fit(m: &Robust, want: (f64, f64), tol: f64, what: &str) {
    let b = &m.coefficients().expect("a fit")[0];
    assert!(
        (b[0] - want.0).abs() < tol && (b[1] - want.1).abs() < tol,
        "{what}: {b:?} against {want:?}"
    );
}

#[test]
fn a_redescending_refit_is_the_norms_fixed_point_from_the_huber_fit() {
    for (what, delta, data) in [
        ("leverage", 1.5, leverage_data()),
        ("skewed", 4.685, skewed()),
    ] {
        let rows = u32::try_from(data.len()).unwrap();
        let warm = irls(&data, least_squares(&data), huber);
        let want = irls(&data, warm, tukey(delta));
        assert!(
            (want.0 - warm.0).abs() + (want.1 - warm.1).abs() > 1e-3,
            "{what}: the stages part"
        );
        assert_fit(&refit_of(cfg(delta, rows), &data), want, 1e-4, what);
    }
}

/// A cut that rejects every row leaves the Huber fit that warmed it, and the
/// weights of that fit in the sums.
#[test]
fn a_norm_that_rejects_every_row_keeps_the_warm_fit_and_its_sums() {
    let data = skewed();
    let rows = u32::try_from(data.len()).unwrap();
    let warm = irls(&data, least_squares(&data), huber);
    let m = refit_of(cfg(1e-6, rows), &data);
    assert_fit(&m, warm, 1e-4, "rejected");
    // The Huber weights at that fit, about its median absolute residual.
    let r: Vec<f64> = data.iter().map(|&(x, y)| y - warm.0 - warm.1 * x).collect();
    let s = median(r.iter().map(|r| r.abs()).collect()) / 0.674_489_750_196_081_7;
    let want: f64 = r.iter().map(|r| huber(r.abs() / s)).sum();
    assert!((m.wj[0] - want).abs() < 1e-2, "{} for {want}", m.wj[0]);
}

/// A system no jitter factorizes, here a ridge that is not a number, leaves the
/// refit's passes nothing to solve: the refit is given up, and counted once.
#[test]
fn a_refit_no_pass_solves_counts_one_failure() {
    let mut m = Robust::new(cfg(4.685, 100)).unwrap();
    for (x, y) in skewed().into_iter().take(30) {
        m.step(&[x], &[Some(y)], 1.0, 1.0);
    }
    assert!(!m.refit_status()[0].done);
    // The room is now the rows held: the refit is the last, not a try.
    m.cfg.refit_rows = 30;
    m.cfg.ridge = f64::NAN;
    let before = m.solve_failures;
    m.refit_target(0);
    assert!(m.refit_status()[0].failed, "{:?}", m.refit_status()[0]);
    assert_eq!(m.solve_failures, before + 1);
}

/// Under a span of the clock, a refit whose residual scale sits at the rounding
/// of its fitted values is not identified, and the buffer stays for a later try;
/// with noise it closes.
#[test]
fn a_span_refit_keeps_its_rows_while_the_fit_is_exact() {
    let mut c = adaptive(RobustLoss::Huber { delta: 1.345 }).cfg().clone();
    c.refit_rows = 0;
    c.refit_clock = Some(30.0);
    // Without the ridge the exact line is fit to rounding.
    c.ridge = 0.0;
    for (noise, done) in [(0.0, false), (0.5, true)] {
        let mut m = Robust::new(c.clone()).unwrap();
        for i in 0..40_u32 {
            let x = (f64::from(i) * 0.37).sin();
            let e = noise * (f64::from(i) * 2.71).sin();
            m.step(&[x], &[Some(1000.0 + 2.0 * x + e)], 1.0, 1.0);
        }
        let status = m.refit_status()[0];
        assert_eq!(status.done, done, "noise {noise}: {status:?}");
    }
}

/// A try that does not settle its fit hands the buffer back with the residuals
/// of the fit, and the scale is read from them.
#[test]
fn an_unsettled_try_leaves_the_scale_of_its_residuals() {
    let mut m = adaptive(RobustLoss::Huber { delta: 1.345 });
    for (x, y) in one(40, 0.0, 3) {
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    assert!(!m.refit_status()[0].done, "tried at 16 and 32, not settled");
    let s = m.residual_scale(0).expect("a scale");
    assert!(s < 2.0, "the noise is of size 1: {s}");
}

/// A span's refit on rows that are fit to rounding, or are all 0, is not
/// identified and keeps them; one whose noise is past the rounding closes.
#[test]
fn a_span_refit_tells_rounding_from_noise() {
    let mut c = adaptive(RobustLoss::Huber { delta: 1.345 }).cfg().clone();
    c.refit_rows = 0;
    c.refit_clock = Some(30.0);
    c.ridge = 0.0;
    for (level, noise, done) in [
        (1000.0, 1e-12, false),
        (0.0, 0.0, false),
        (1000.0, 1e-6, true),
    ] {
        let mut m = Robust::new(c.clone()).unwrap();
        for i in 0..40_u32 {
            let x = (f64::from(i) * 0.37).sin();
            let e = noise * (f64::from(i) * 2.71).sin();
            let slope = if level > 0.0 { 2.0 * x } else { 0.0 };
            m.step(&[x], &[Some(level + slope + e)], 1.0, 1.0);
        }
        let status = m.refit_status()[0];
        assert_eq!(status.done, done, "{level} noise {noise}: {status:?}");
    }
}

/// Past its span, a refit that did not identify its fit tries again at twice
/// its rows and no sooner.
#[test]
fn a_span_refit_tries_again_at_twice_its_rows() {
    let mut c = adaptive(RobustLoss::Huber { delta: 1.345 }).cfg().clone();
    c.refit_rows = 0;
    c.refit_clock = Some(9.0);
    c.ridge = 0.0;
    let mut m = Robust::new(c).unwrap();
    let mut done_at = None;
    for i in 0..60_u32 {
        let x = (f64::from(i) * 0.37).sin();
        let e = if i < 10 {
            0.0
        } else {
            (f64::from(i) * 2.71).sin()
        };
        m.step(&[x], &[Some(1000.0 + 2.0 * x + e)], 1.0, 1.0);
        if m.refit_status()[0].done && done_at.is_none() {
            done_at = Some(i);
        }
    }
    // Ten rows close the span and fit exactly; the next try is at 20 rows.
    assert_eq!(done_at, Some(19));
}

/// An unsettled try leaves the scale of its residuals, not of anything else
/// the rows hold.
#[test]
fn an_unsettled_try_on_quiet_rows_leaves_a_small_scale() {
    let mut m = adaptive(RobustLoss::Huber { delta: 1.345 });
    for (x, y) in one(40, 0.0, 3) {
        // The same stream with its noise a thousandth as large.
        let y = 1000.0 + 2.0 * x[0] + 1e-3 * (y - 1000.0 - 2.0 * x[0]);
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    assert!(!m.refit_status()[0].done, "tried at 16 and 32, not settled");
    let s = m.residual_scale(0).expect("a scale");
    assert!(s < 0.01, "the noise is of size 0.001: {s}");
}
