//! What a fit resolves a residual to, and the scale where there is none to
//! read ([`super::row_curvature`], 6 to 8; PLAN 1089). The systems are solved
//! by faer's LU from the model's raw sums.

use super::quantile_band::need_rows;
use super::row_curvature_tests::{Draws, Row, cfg, close, model, own, raw_sums};
use super::*;
use crate::stats::LevelSketch;
use crate::{OnlineModel, oracle};

const INF: f64 = f64::INFINITY;

/// `n` rows that lie on `3 + 2x₀ − x₁` but for `1 − share` of them, which
/// stand off it by an exponential, one in ten of those below.
fn on_a_line(seed: u64, n: usize, share: f64) -> Vec<Row> {
    let mut d = Draws(seed);
    (0..n)
        .map(|_| {
            let x = [d.normal(), 0.3 + d.normal()];
            let off = -d.uniform().ln() * if d.uniform() < 0.1 { -1.0 } else { 1.0 };
            let off = if d.uniform() < share { 0.0 } else { off };
            (x, 3.0 + 2.0 * x[0] - x[1] + off, 1.0)
        })
        .collect()
}

/// The same with the second feature the first but for `apart` of its size, so
/// that what the ridge holds back grows with the rows' curvature there gone.
fn near_repeat(seed: u64, n: usize, share: f64, apart: f64) -> Vec<Row> {
    let mut d = Draws(seed);
    (on_a_line(seed, n, share).into_iter())
        .map(|(x, y, w)| {
            let second = x[0] + apart * d.normal();
            ([x[0], second], y + x[1] - 2.0 * second, w)
        })
        .collect()
}

/// The size a residual has from the solve alone, off its definition, with the
/// most the lazy reading takes it for and the share `q` a refinement leaves.
fn by_definition(m: &Robust) -> (f64, f64, f64) {
    let (a, b, _) = raw_sums(m);
    let (k, c, ridge) = (m.cfg.k_total(), k_of(m), m.cfg.ridge);
    let at = |i: usize, j: usize| a[i * k + j];
    let centre = |i: usize| if c == 1 { at(0, i) } else { 0.0 };
    let n = k - c;
    let s: Vec<f64> = (0..n)
        .map(|i| {
            let d = &m.spread[0];
            (if c == 1 { d.var(i) } else { d.raw(i) }).sqrt()
        })
        .collect();
    let (mut sys, mut rhs) = (vec![0.0; n * n], vec![0.0; n]);
    for i in 0..n {
        for j in 0..n {
            sys[i * n + j] = (at(i + c, j + c) - centre(i + c) * centre(j + c)) / (s[i] * s[j]);
        }
        sys[i * n + i] += ridge;
        rhs[i] = (b[i + c] - centre(i + c) * if c == 1 { b[0] } else { 0.0 }) / s[i];
    }
    let again = |v: &[f64]| {
        let v: Vec<f64> = v.iter().map(|v| ridge * v).collect();
        oracle::solve(&sys, &v)
    };
    let d = again(&oracle::solve(&sys, &rhs));
    let sum = |v: &[f64]| v.iter().map(|v| v.abs()).sum::<f64>();
    let (held, d1) = (sum(&again(&d)), sum(&d));
    let (kf, u) = (n as f64, oracle::U);
    let beta = &m.beta.as_ref().unwrap()[0];
    let terms = m.ybar[0].abs()
        + (0..n)
            .map(|i| beta[i + c].abs() * (s[i] + 2.0 * m.cov[0].mean(i + c).abs()))
            .sum::<f64>();
    let rounding = u * ((3.0 * kf + 1.0) * d1 / ridge + (2.0 * kf + 2.0) * terms);
    let norm = d.iter().map(|d| d * d).sum::<f64>().sqrt();
    (held + rounding, kf.sqrt() * norm + rounding, held / d1)
}

fn k_of(m: &Robust) -> usize {
    usize::from(m.cfg.fit_intercept)
}

/// The size is the definition's wherever the scale is not far above it, and 0
/// elsewhere, and where the ridge has a part in the fit.
#[test]
fn the_resolution_is_the_solves_own_error() {
    let (mut read, mut far, mut bound) = (0, 0, 0);
    for intercept in [true, false] {
        for loss in [
            RobustLoss::Quantile { tau: 0.5 },
            RobustLoss::Quantile { tau: 0.98 },
            RobustLoss::Huber { delta: 1.345 },
        ] {
            for stream in [
                on_a_line(3, 1_000, 0.8),
                on_a_line(4, 300, 0.0),
                near_repeat(5, 1_000, 0.8, 0.01),
            ] {
                let mut m = model(cfg(loss, intercept, 100.0));
                for (i, (x, y, w)) in stream.into_iter().enumerate() {
                    let (before, old) = (m.scale_read(0), m.beta.clone());
                    m.step(&x, &[Some(y)], 1.0, w);
                    if i < 20 || m.beta == old {
                        // Not solved on this row.
                        continue;
                    }
                    let (want, most, q) = by_definition(&m);
                    let got = m.resolution[0];
                    let after = m.scale_read(0);
                    let mad = |s: Option<f64>| s.map_or(0.0, |s| s * NORMAL_Q3);
                    let (small, large) = (
                        mad(before).min(mad(after)) <= most * 1.01,
                        mad(before).max(mad(after)) > most * 0.99,
                    );
                    if got > 0.0 {
                        assert!(small && q * q <= m.cfg.ridge * 1.01, "row {i}: {q}");
                        close(got, want, 1e-6, format!("{loss:?} {intercept} row {i}"));
                        read += 1;
                    } else if q * q > m.cfg.ridge * 0.99 && !large {
                        bound += 1;
                    } else {
                        assert!(large, "row {i}: {before:?} {after:?} {most} {q}");
                        far += 1;
                    }
                }
            }
        }
    }
    assert!(
        read > 100 && far > 100 && bound > 20,
        "{read} {far} {bound}"
    );
}

/// A residual is 0 at the resolution and its own past it, whatever its sign,
/// and a target with none read keeps every one.
#[test]
fn a_residual_within_the_resolution_is_none() {
    let mut m = model(cfg(RobustLoss::Quantile { tau: 0.5 }, true, INF));
    assert_eq!((m.resolved(0, 1e-300), m.least_residual(0)), (1e-300, 0.0));
    m.resolution = vec![0.25];
    let past = 0.25_f64.next_up();
    for sign in [1.0, -1.0] {
        assert_eq!(m.resolved(0, sign * 0.25), 0.0);
        assert_eq!(m.resolved(0, sign * past), sign * past);
    }
    assert_eq!(m.least_residual(0), 0.25);
}

/// A scale past the resolution is as it is read. Within it, or where there is
/// none, `quantile`'s is next to nothing at its level and reaches the level
/// elsewhere, and `huber` has none.
#[test]
fn a_scale_within_the_resolution_is_the_levels() {
    for (scale, per) in [(HuberScale::Mad, NORMAL_Q3), (HuberScale::Rms, 1.0)] {
        let mut m = model(RobustCfg {
            huber_scale: scale,
            ..cfg(RobustLoss::Huber { delta: 1.345 }, true, INF)
        });
        let none = || -> Option<(f64, Option<f64>)> { panic!("read past the resolution") };
        assert_eq!(m.scale_past_resolution(0, Some(1e-9), none), Some(1e-9));
        assert_eq!(m.scale_past_resolution(0, None, none), None);
        m.resolution = vec![0.25];
        let (at, past) = (0.25 / per * (1.0 - 1e-12), 0.25 / per * (1.0 + 1e-12));
        assert_eq!(m.scale_past_resolution(0, Some(past), none), Some(past));
        for s in [Some(at), None] {
            assert_eq!(m.scale_past_resolution(0, s, || None), None);
            let least = Some(f64::EPSILON * 0.25);
            for off in [0.0, 0.25, -0.25] {
                let got = m.scale_past_resolution(0, s, || Some((off, Some(7.0))));
                assert_eq!(got, least);
            }
            for off in [0.25_f64.next_up(), -0.3] {
                let got = m.scale_past_resolution(0, s, || Some((off, Some(7.0))));
                assert_eq!(got, Some(7.0));
            }
        }
        assert!(m.scale_to_level(0).is_none());
    }
}

/// The band reaches the level where it holds too few rows, the level is past
/// it and the miss is within the residuals' own size, and is left alone where
/// any of the three is not so.
#[test]
fn a_band_without_rows_reaches_the_level() {
    let (mut moved, mut full, mut held, mut off_all) = (0, 0, 0, 0);
    for (seed, tau, share, jump, half_life) in [
        (1, 0.05, 0.85, 0.0, 60.0),
        (2, 0.05, 0.7, 0.0, 60.0),
        (3, 0.9, 0.0, 50.0, 15.0),
        (4, 0.98, 0.0, 1e6, 60.0),
    ] {
        let mut m = model(cfg(RobustLoss::Quantile { tau }, true, half_life));
        for (i, (x, y, w)) in on_a_line(seed, 3_000, share).into_iter().enumerate() {
            let y = y + jump * (i / 500) as f64;
            m.step(&x, &[Some(y)], 1.0, w);
            let kish = m.counts(0, 1.0).1;
            let (Some(s), Some(band)) = (m.scale_read(0), m.drawn(0, tau, kish)) else {
                continue;
            };
            let (level, h) = (m.level(0), s * band.width);
            let rows = m.wband[0] * kish / m.wobs[0];
            let few = rows < need_rows(3, true);
            let got = m.scale_of_starved(0, Some(s)).unwrap();
            if few && level.abs() > h && level * level < m.sig2[0] {
                let reach = got * band.width;
                assert!(reach > level.abs() && reach < 1.05 * level.abs(), "row {i}");
                assert!(reach >= level.abs() * (1.0 + LevelSketch::TWO_BUCKETS) * (1.0 - 1e-12));
                moved += 1;
            } else {
                assert_eq!(got, s, "row {i}");
                full += usize::from(!few && level.abs() > h);
                held += usize::from(few && level.abs() <= h);
                off_all += usize::from(few && level * level >= m.sig2[0]);
            }
        }
        let mut old = model(m.cfg.clone());
        old.set_ridge_by_curvature(false).unwrap();
        assert_eq!(old.scale_of_starved(0, Some(1.0)), Some(1.0));
    }
    assert!(
        moved > 20 && full > 20 && held > 20 && off_all > 5,
        "{moved} {full} {held} {off_all}"
    );
}

/// `ρ_τ(r)`.
fn loss(r: f64, tau: f64) -> f64 {
    r * if r > 0.0 { tau } else { tau - 1.0 }
}

/// The excess of the predictions' loss over the true level's, past the first
/// third, of a target on a line on `share` of its rows.
fn excess(seed: u64, share: f64, tau: f64, half_life: f64) -> f64 {
    let over = 0.9 * (1.0 - share);
    let level = if tau <= 1.0 - over {
        0.0
    } else {
        -((1.0 - tau) / over).ln()
    };
    let mut m = model(cfg(RobustLoss::Quantile { tau }, true, half_life));
    let (mut got, mut best) = (0.0, 0.0);
    for (i, (x, y, w)) in on_a_line(seed, 6_000, share).into_iter().enumerate() {
        let pred = m.step(&x, &[Some(y)], 1.0, w).pred;
        if i >= 2_000 {
            got += loss(y - pred[0], tau);
            best += loss(y - (3.0 + 2.0 * x[0] - x[1] + level), tau);
        }
    }
    got / best - 1.0
}

/// A tail level of a target that repeats a line is served off it: each stream
/// loses at most a tenth more than the true level does.
#[test]
fn a_tail_level_is_served_off_a_repeated_line() {
    for seed in 0..12 {
        for half_life in [INF, 1_000.0] {
            let got = excess(seed, 0.95, 0.99, half_life);
            assert!(got < 0.10, "seed {seed}, half-life {half_life}: {got}");
        }
    }
}

/// A level inside the repeated line's own share of the rows stays on the line
/// while the rows are forgotten: no far row takes the fit.
#[test]
fn a_level_on_a_repeated_line_keeps_it() {
    for seed in 0..12 {
        let got = excess(seed, 0.85, 0.05, 100.0);
        assert!(got < 0.05, "seed {seed}: {got}");
    }
}

/// A target with noise of its own, however small beside its size, keeps its
/// scale and its fit: at 1e-10 of the target the error is no more than at
/// noise of its own size, in units of the noise.
#[test]
fn a_small_noise_is_a_scale() {
    for tau in [0.5, 0.9] {
        let error = |size: f64| {
            let (mut d, mut m) = (
                Draws(5),
                model(cfg(RobustLoss::Quantile { tau }, true, INF)),
            );
            let mut sum = 0.0;
            for i in 0..2_000 {
                let x = [d.normal(), d.normal()];
                let line = 1.0 + 0.5 * x[0];
                if i >= 1_000 {
                    let level = if tau == 0.5 { 0.0 } else { 1.2816 };
                    sum += ((own(&m, &x) + m.level(0) - line) / size - level).abs();
                }
                m.step(&x, &[Some(line + size * d.normal())], 1.0, 1.0);
            }
            sum / 1_000.0
        };
        let (one, small) = (error(1.0), error(1e-10));
        assert!(one < 0.1 && small < 1.1 * one, "{tau}: {one} {small}");
    }
}

/// The size is saved with the flag, and one that is no size is damage.
#[test]
fn a_damaged_resolution_is_refused() {
    let mut m = model(cfg(RobustLoss::Quantile { tau: 0.9 }, true, 100.0));
    for (x, y, w) in on_a_line(1, 200, 0.9) {
        m.step(&x, &[Some(y)], 1.0, w);
    }
    m.resolution[0] = 1e-13;
    let back = Robust::restore(&m.state()).unwrap();
    assert!(back == m && back.resolution == m.resolution);
    for wrong in [vec![-1.0], vec![f64::NAN], vec![INF], vec![0.0, 0.0]] {
        m.resolution = wrong;
        let refused = Robust::restore(&m.state()).unwrap_err().to_string();
        assert!(refused.contains("resolve a residual"), "{refused}");
    }
    m.resolution = Vec::new();
    assert!(Robust::restore(&m.state()).is_ok());
}
