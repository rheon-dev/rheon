//! `tobit`'s sums about references near the data: a fit is the same fit
//! wherever its rows lie, by a twin of the same rows near 0, by decayed least
//! squares through `crate::oracle`'s LU where no row is censored, and on both
//! sides of each test that moves a reference.
#![allow(clippy::needless_range_loop)]

use super::tests::{cfg, normal, stream};
use super::*;
use crate::OnlineModel;
use crate::oracle;

/// A limit no row reaches.
const NEVER: f64 = -1e12;

/// Rounded to `2^-12`, so that a whole level far from 0 moves a value exactly.
fn grid(v: f64) -> f64 {
    (v * 4096.0).round() / 4096.0
}

/// [`stream`]'s rows on the grid.
fn rows(k: usize, n: usize, seed: u64) -> Vec<(Vec<f64>, f64)> {
    stream(k, n, seed, None, None)
        .into_iter()
        .map(|(x, y)| (x.into_iter().map(grid).collect(), grid(y)))
        .collect()
}

fn fitted(m: &Tobit) -> Vec<f64> {
    m.coefficients()[0].clone()
}

/// `|got − want|` within `tol` of `1 + |want|`.
fn near(got: f64, want: f64, tol: f64, what: &str) {
    assert!(
        (got - want).abs() <= tol * (1.0 + want.abs()),
        "{what}: {got} against {want}"
    );
}

/// The decayed least squares of `rows` with every weight 1, the last row's age
/// 0, about `at` for the target: `(b₀, b, σ)` with `b₀` less `at`, and `σ² =
/// Σv e²/Σv` as the likelihood has it.
fn least_squares(rows: &[(Vec<f64>, f64)], decay: f64, at: f64, icpt: bool) -> Vec<f64> {
    let off = usize::from(icpt);
    let q = rows[0].0.len() + off;
    let z = |x: &[f64], i: usize| if icpt && i == 0 { 1.0 } else { x[i - off] };
    let (mut a, mut b) = (vec![0.0; q * q], vec![0.0; q]);
    let weighted = || {
        let n = rows.len();
        rows.iter()
            .enumerate()
            .map(move |(i, r)| (decay.powi((n - 1 - i) as i32), r))
    };
    for (v, (x, y)) in weighted() {
        for i in 0..q {
            for j in 0..q {
                a[i * q + j] += v * z(x, i) * z(x, j);
            }
            b[i] += v * z(x, i) * (y - at);
        }
    }
    let mut out = oracle::solve(&a, &b);
    let (mut rss, mut w) = (0.0, 0.0);
    for (v, (x, y)) in weighted() {
        let e = (y - at) - (0..q).map(|i| z(x, i) * out[i]).sum::<f64>();
        rss += v * e * e;
        w += v;
    }
    out.push((rss / w).sqrt());
    out
}

/// A stream far from 0, its limit moved with it, has the fit of the same rows
/// near 0: the slopes and the noise the same, the line through the same
/// points. Of exact, censored and bracketed rows, with a decay and without.
/// About 0 the start refused these levels for as long as they ran.
#[test]
fn a_fit_is_the_same_wherever_its_rows_lie() {
    for decay in [Decay::Lam(1.0), Decay::Halflife(300.0)] {
        for (seen, limit, brackets) in [
            ("exact", None, false),
            ("censored", Some(0.0), false),
            ("bracketed", Some(0.0), true),
        ] {
            let data = rows(2, 3000, 21);
            let run = |far: f64, off: f64| {
                let mut m = Tobit::new(TobitCfg {
                    decay,
                    brackets: if brackets { vec![true] } else { Vec::new() },
                    ..cfg(2, Some(limit.map_or(NEVER, |l: f64| l + far)), None)
                })
                .unwrap();
                for (x, y) in &data {
                    let y = limit.map_or(*y, |l| y.max(l));
                    let x = [x[0] + off, x[1]];
                    if brackets {
                        let lo = y.floor();
                        m.step(&x, &[None, Some(lo + far), Some(lo + 0.5 + far)], 1.0, 1.0);
                    } else {
                        m.step(&x, &[Some(y + far)], 1.0, 1.0);
                    }
                }
                m
            };
            let twin = run(0.0, 0.0);
            assert!(twin.about.is_empty(), "near 0 no reference is held");
            let want = fitted(&twin);
            for (far, off) in [
                (65_536.0, 0.0),
                (-1e6, 0.0),
                (1e9, 0.0),
                (0.0, 65_536.0),
                (0.0, 1e9),
                (1e8, -1e8),
            ] {
                let what = format!("{decay:?} {seen} {far:e} {off:e}");
                let m = run(far, off);
                assert_eq!(m.refit_status(), twin.refit_status(), "{what}");
                assert_eq!(m.solve_failures, 0, "{what}");
                let r = held(&m.about, 0).expect("references");
                assert_eq!(r.t != 0.0, far != 0.0, "{what}");
                assert_eq!(r.level(0) != 0.0, off != 0.0, "{what}");
                assert_eq!(r.level(1), 0.0, "{what}");
                let got = fitted(&m);
                for i in 1..4 {
                    near(got[i], want[i], 1e-9, &what);
                }
                // Read through the prediction, which goes by the references;
                // the intercept alone is of numbers `far` long.
                for x in [-1.0, 2.0] {
                    let (mu, _) = m.latent(0, &[x + off, 0.5], 0.0);
                    let (w, _) = twin.latent(0, &[x, 0.5], 0.0);
                    near(mu - far, w, 1e-9 + 4.0 * f64::EPSILON * far.abs(), &what);
                }
                let by_coef = got[0] + got[1] * off - far;
                let slack = 1e-9 + 8.0 * f64::EPSILON * (far.abs() + off.abs());
                near(by_coef, want[0], slack, &what);
            }
        }
    }
}

/// A target 12 of its spreads from 0 holds no reference and writes none; one
/// 24 away holds its level. The same of a feature.
#[test]
fn a_level_moves_past_sixteen_spreads() {
    let data = rows(1, 600, 3);
    let sd = |v: Vec<f64>| {
        let m = v.iter().sum::<f64>() / v.len() as f64;
        (v.iter().map(|u| (u - m).powi(2)).sum::<f64>() / v.len() as f64).sqrt()
    };
    let (sx, sy) = (
        sd(data.iter().map(|r| r.0[0]).collect()),
        sd(data.iter().map(|r| r.1).collect()),
    );
    for sign in [-1.0, 1.0] {
        for (spreads, moves) in [(12.0, false), (24.0, true)] {
            for feature in [false, true] {
                let (off, far) = if feature {
                    (sign * spreads * sx, 0.0)
                } else {
                    (0.0, sign * spreads * sy - 1.0)
                };
                let mut m = Tobit::new(cfg(1, Some(NEVER), None)).unwrap();
                for (x, y) in &data {
                    m.step(&[x[0] + off], &[Some(y + far)], 1.0, 1.0);
                }
                assert!(m.refit_status()[0].done);
                let r = held(&m.about, 0);
                assert_eq!(r.is_some(), moves, "{sign} {spreads} {feature}");
                if let Some(r) = r {
                    assert_eq!((r.level(0) != 0.0, r.t != 0.0), (feature, !feature));
                    assert!(r.line.is_empty());
                }
                let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
                let written = bytes.windows(6).any(|w| w == b"\xa5about");
                assert_eq!(written, moves);
            }
        }
    }
}

/// A target that runs along its features by 12 of its residual deviations
/// holds no line; by 24, one, near the fit's own slopes. Beside the line the
/// fit is the one of the target less that line.
#[test]
fn a_line_moves_past_sixteen_spreads() {
    for (slope, moves) in [(12.0, false), (24.0, true), (4_096.0, true)] {
        for icpt in [true, false] {
            let c = TobitCfg {
                fit_intercept: icpt,
                ..cfg(1, Some(NEVER), None)
            };
            let mut m = Tobit::new(c.clone()).unwrap();
            let mut twin = Tobit::new(c).unwrap();
            let mut s = 5;
            for _ in 0..4000 {
                let (x, e) = (grid(normal(&mut s)), grid(normal(&mut s)));
                m.step(&[x], &[Some(slope * x + e)], 1.0, 1.0);
                twin.step(&[x], &[Some(e)], 1.0, 1.0);
            }
            let what = format!("{slope} {icpt}");
            assert!(m.start[0].done && twin.about.is_empty(), "{what}");
            let line = held(&m.about, 0).map(|r| r.line.clone());
            assert_eq!(line.is_some(), moves, "{what}");
            if let Some(b) = line {
                near(b[0], slope, 0.05, &what);
            }
            let (got, want) = (fitted(&m), fitted(&twin));
            let at = usize::from(icpt);
            if icpt {
                near(got[0], want[0], 1e-6, &what);
            }
            near(got[at] - slope, want[at], 1e-6, &what);
            near(got[at + 1], want[at + 1], 1e-6, &what);
        }
    }
}

/// The move of the line leaves `θ`'s row its pivot alone, and moves no fit.
#[test]
fn a_moved_line_leaves_theta_its_pivot() {
    let mut m = Tobit::new(cfg(3, Some(NEVER), None)).unwrap();
    for (x, y) in rows(3, 2000, 8) {
        let y = y + 6.0 * x[0] - 5.0 * x[2];
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    assert!(m.start[0].done && m.about.is_empty());
    let (before, gram) = (fitted(&m), m.gram[0].clone());
    m.work.fac_ok[0] = fit::factor(&gram, 5, &mut m.work.fac[0]);
    let pivot = m.work.fac[0][fit::at(4, 4)].powi(2);
    assert!(m.move_line(0));
    let g = &m.gram[0];
    let diag = g[fit::at(4, 4)];
    near(diag / pivot, 1.0, 1e-10, "θ's diagonal is its pivot");
    for i in 0..4 {
        let scale = (g[fit::at(i, i)] * diag).sqrt();
        assert!(g[fit::at(4, i)].abs() < 1e-10 * scale, "{i}");
    }
    for (a, b) in fitted(&m).iter().zip(&before) {
        near(*a, *b, 1e-12, "the fit");
    }
    // There is nothing left to move it by but roundings.
    assert!(!m.off_its_line(0));
}

/// Under a half-life, a target's level that jumps, climbs or swings, and a
/// feature's with it, leave the decayed least squares of the rows. About 0
/// what was left of a sum after a jump was its roundings.
#[test]
fn a_moving_level_leaves_the_decayed_least_squares() {
    for (what, level) in [
        (
            "jump",
            (|i| if i < 2000 { 0.0 } else { 1e6 }) as fn(usize) -> f64,
        ),
        ("ramp", |i| 64.0 * i as f64),
        ("swing", |i| if (i / 500) % 2 == 0 { 3e4 } else { -3e4 }),
        ("back", |i| if i < 2000 { 1e7 } else { 0.0 }),
    ] {
        for both in [false, true] {
            for half_life in [20.0, 100.0] {
                let mut c = cfg(2, Some(NEVER), None);
                c.decay = Decay::Halflife(half_life);
                let mut m = Tobit::new(c).unwrap();
                let mut all = Vec::new();
                for (i, (mut x, y)) in rows(2, 6000, 31).into_iter().enumerate() {
                    let l = level(i);
                    if both {
                        x[1] += 0.5 * l;
                    }
                    m.step(&x, &[Some(y + l)], 1.0, 1.0);
                    all.push((x, y + l));
                }
                let end = level(5999);
                let mut centred = all.clone();
                for (x, _) in &mut centred {
                    x[1] -= if both { 0.5 * end } else { 0.0 };
                }
                let want = least_squares(&centred, 0.5_f64.powf(1.0 / half_life), end, true);
                let what = format!("{what} {both} {half_life}");
                let got = fitted(&m);
                assert_eq!(m.solve_failures, 0, "{what}");
                for i in 1..4 {
                    near(got[i], want[i], 1e-7, &what);
                }
                let x1 = if both { 0.5 * end } else { 0.0 };
                let (mu, _) = m.latent(0, &[0.0, x1], 0.0);
                near(mu - end, want[0], 1e-7, &what);
            }
        }
    }
}

/// A target far from 0 with no intercept, whose feature is a level of its own,
/// is held about the line through it.
#[test]
fn without_an_intercept_the_line_holds_the_level() {
    const HALF_LIFE: f64 = 80.0;
    let mut c = cfg(1, Some(NEVER), None);
    c.fit_intercept = false;
    c.decay = Decay::Halflife(HALF_LIFE);
    let mut m = Tobit::new(c).unwrap();
    let (mut s, mut all) = (77, Vec::new());
    for i in 0..5000 {
        let x = 1.0 + 0.25 * f64::from(i % 3);
        let level = if i < 1000 { 0.0 } else { 100_000.0 };
        let e = grid(normal(&mut s));
        m.step(&[x], &[Some(level * x + e)], 1.0, 1.0);
        all.push((vec![x], e));
    }
    let r = held(&m.about, 0).expect("a line");
    assert!(r.x.is_empty() && r.t == 0.0 && r.line.len() == 1);
    let got = fitted(&m);
    // The rows before the jump are 50 half-lives old and 10^5 deviations off
    // the line.
    let want = least_squares(
        &all.iter()
            .enumerate()
            .map(|(i, (x, e))| {
                let miss = if i < 1000 { 100_000.0 * x[0] } else { 0.0 };
                (x.clone(), e - miss)
            })
            .collect::<Vec<_>>(),
        0.5_f64.powf(1.0 / HALF_LIFE),
        0.0,
        false,
    );
    near(got[0] - 100_000.0, want[0], 1e-8, "slope");
    near(got[1], want[1], 1e-8, "σ");
    assert_eq!(m.solve_failures, 0);
}

/// A feature that stops varying under a half-life has no slope left to tell:
/// the steps count that they could not solve, or the noise gate shuts on a
/// row that departs from it, and no number leaves the doubles. Its return is
/// fitted again.
#[test]
fn a_feature_gone_constant_is_withheld_and_comes_back() {
    let mut c = cfg(1, Some(NEVER), None);
    c.decay = Decay::Halflife(20.0);
    let mut m = Tobit::new(c).unwrap();
    let mut s = 9;
    let mut learn = |m: &mut Tobit, x: f64| {
        let y = 1e5 + 0.5 * (x - 5e4) + grid(normal(&mut s));
        m.step(&[x], &[Some(y)], 1.0, 1.0);
    };
    let gate = |m: &Tobit, x: f64| {
        let mut out = Vec::new();
        m.error_inflation_gate_into(&[x], 1.0, &mut out, 2f64.sqrt());
        out[0]
    };
    for i in 0..400 {
        learn(&mut m, 5e4 + f64::from(i % 5));
    }
    assert!(gate(&m, 5e4 + 2.0) < 2f64.sqrt());
    for i in 0..4000 {
        learn(&mut m, 5e4 + 2.0);
        assert!(m.coefficients()[0].iter().all(|v| v.is_finite()), "row {i}");
    }
    // A row off the constant: nothing says where it lies.
    let open = gate(&m, 5e4 + 40.0) < 2f64.sqrt();
    assert!(!open, "{}", gate(&m, 5e4 + 40.0));
    for i in 0..400 {
        learn(&mut m, 5e4 + f64::from(i % 5));
    }
    let failed = m.solve_failures;
    let mut tail = 0.0;
    for i in 0..400 {
        learn(&mut m, 5e4 + f64::from(i % 5));
        tail += fitted(&m)[1] / 400.0;
    }
    assert_eq!(m.solve_failures, failed, "solved again");
    near(tail, 0.5, 0.2, "the slope after the return");
}

/// A gap of sixty half-lives leaves the sums `2^-60` of themselves, and the
/// next rows a new fit: with its level moved to them the steps go on solving,
/// and rows later the fit is the least squares of the rows since.
#[test]
fn a_long_gap_leaves_the_rows_since_it() {
    for level in [0.0, 1e6] {
        let mut c = cfg(1, Some(NEVER), None);
        c.decay = Decay::Halflife(50.0);
        let mut m = Tobit::new(c).unwrap();
        for (x, y) in rows(1, 1500, 4) {
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        assert!(m.refit_status()[0].done || m.start[0].frozen > 0 || m.started(0));
        let since: Vec<_> = rows(1, 400, 14)
            .into_iter()
            .map(|(x, y)| (x, y + level))
            .collect();
        for (i, (x, y)) in since.iter().enumerate() {
            let d = if i == 0 { 3000.0 } else { 1.0 };
            m.step(x, &[Some(*y)], d, 1.0);
        }
        let want = least_squares(&since, 0.5_f64.powf(1.0 / 50.0), level, true);
        let got = fitted(&m);
        near(got[0] - level, want[0], 1e-6, "intercept");
        near(got[1], want[1], 1e-6, "slope");
        near(got[2], want[2], 1e-6, "σ");
    }
}

/// Saved and loaded between any two rows, across the start, the slide, the
/// commit and each move, a stream goes on to the bit, and a row of weight 0
/// moves no reference.
#[test]
fn a_state_with_references_continues_to_the_bit() {
    let c = cfg(2, Some(5e4), None);
    let room = c.fixed_bytes().unwrap() + 8 * 5 * 40;
    let mut m = Tobit::new(TobitCfg {
        max_state_bytes: Some(room),
        decay: Decay::Halflife(150.0),
        ..c
    })
    .unwrap();
    let mut other = m.clone();
    let (mut frozen, mut lines, mut moves) = (false, false, 0);
    for (i, (x, y)) in rows(2, 3000, 6).into_iter().enumerate() {
        let level = if i < 1500 { 5e4 } else { 9e4 };
        let x = [x[0] * 64.0, x[1] + level];
        let y = (y + level + 40.0 * x[0]).max(5e4);
        let was = m.about.clone();
        let a = m.step(&x, &[Some(y)], 1.0, 1.0);
        moves += usize::from(m.about != was);
        let held_now = m.about.clone();
        m.step(&x, &[Some(-1e9)], 1.0, 0.0);
        assert_eq!(m.about, held_now, "a row of weight 0, at {i}");
        other.step(&x, &[Some(y)], 1.0, 1.0);
        other.step(&x, &[Some(-1e9)], 1.0, 0.0);
        frozen |= m.start[0].frozen > 0 && held(&m.about, 0).is_some();
        lines |= held(&m.about, 0).is_some_and(|r| !r.line.is_empty());
        if i % 7 == 0 || m.about != was {
            let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
            m = Tobit::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
            assert_eq!(rmp_serde::to_vec_named(&m.state()).unwrap(), bytes);
        }
        assert_eq!(m, other, "row {i}");
        assert!(a.pred.len() == 1);
    }
    assert!(frozen && lines && moves > 1, "{frozen} {lines} {moves}");
}

/// Each target holds its own references, and they are counted in the state's
/// bytes: 8 a number, up to `2k + 1` of them.
#[test]
fn each_target_holds_its_own_references() {
    let mut m = Tobit::new(TobitCfg {
        n_targets: 2,
        ..cfg(2, Some(NEVER), None)
    })
    .unwrap();
    for (x, y) in rows(2, 3000, 12) {
        let x = [x[0] + 1e5, x[1]];
        m.step(&x, &[Some(y), Some(1e6 + y + 100.0 * x[1])], 1.0, 1.0);
    }
    let (a, b) = (&m.about[0], &m.about[1]);
    assert_eq!((a.x.len(), a.t, a.line.len()), (2, 0.0, 0));
    assert_eq!((b.x.len(), b.t != 0.0, b.line.len()), (2, true, 2));
    let with = m.state_bytes();
    m.about.clear();
    assert_eq!(with - m.state_bytes(), 8 * (2 + 5));
}

/// A state's references are of its settings' shape, finite, and beside a fit.
#[test]
fn a_reference_no_stream_writes_is_refused() {
    let mut m = Tobit::new(cfg(2, Some(NEVER), None)).unwrap();
    for (x, y) in rows(2, 800, 2) {
        m.step(&x, &[Some(y + 1e6 + 100.0 * x[0])], 1.0, 1.0);
    }
    let taken = |m: &Tobit| Tobit::restore(&m.state()).is_ok();
    assert!(taken(&m) && !m.about[0].line.is_empty());
    let damages: [fn(&mut Tobit); 7] = [
        |m| m.about.push(Reference::default()),
        |m| m.about[0].x = vec![1.0],
        |m| m.about[0].x = vec![1.0, f64::NAN],
        |m| m.about[0].t = f64::INFINITY,
        |m| m.about[0].line.push(0.0),
        |m| m.about[0].line[1] = f64::NAN,
        |m| m.cfg.fit_intercept = false,
    ];
    for (i, damage) in damages.iter().enumerate() {
        let mut bad = m.clone();
        damage(&mut bad);
        assert!(!taken(&bad), "damage {i}");
    }
    let mut unfitted = Tobit::new(cfg(2, Some(NEVER), None)).unwrap();
    unfitted.about = vec![Reference {
        t: 1.0,
        ..Reference::default()
    }];
    assert!(!taken(&unfitted));
}

/// A state of a schema before the references holds its sums about 0. Loaded,
/// it reports what it reported, moves at its next learned row, and is from
/// there the fit of the stream that held references all along.
#[test]
fn a_state_saved_about_zero_moves_at_its_next_row() {
    let c = TobitCfg {
        decay: Decay::Halflife(100.0),
        ..cfg(1, Some(3000.0), None)
    };
    let data: Vec<_> = rows(1, 4000, 19)
        .into_iter()
        .map(|(x, y)| (x, (y + 3000.0).max(3000.0)))
        .collect();
    let mut m = Tobit::new(c).unwrap();
    for (x, y) in &data[..2000] {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    // The state as a release before would have it: the sums carried back.
    let mut old = m.clone();
    let r = old.about[0].clone();
    let back = Move {
        x: r.x.iter().map(|v| -v).collect(),
        t: -r.t,
        line: Vec::new(),
    };
    let back = Move {
        x: if back.x.is_empty() { vec![0.0] } else { back.x },
        line: vec![0.0],
        ..back
    };
    assert!(r.line.is_empty() && old.carry(0, back));
    assert!(old.about.is_empty());
    let mut state = old.state();
    state.schema_version = REFERENCES - 1;
    let mut loaded = Tobit::restore(&state).unwrap();
    assert_eq!(loaded.coefficients(), old.coefficients());
    near(fitted(&loaded)[2], fitted(&m)[2], 1e-6, "σ as saved");
    for (i, (x, y)) in data[2000..].iter().enumerate() {
        m.step(x, &[Some(*y)], 1.0, 1.0);
        loaded.step(x, &[Some(*y)], 1.0, 1.0);
        assert!(held(&loaded.about, 0).is_some(), "row {i}");
    }
    for (a, b) in fitted(&loaded).iter().zip(&fitted(&m)) {
        near(*a, *b, 1e-9, "after 20 half-lives");
    }
}

/// A start that slides at its room far from 0 stays within
/// `max_state_bytes` on every row, its references taken off its rows' room: a
/// level a feature and one of its own, and a line as well, which from 3
/// features up take more than a row of the buffer. The cap leaves no byte
/// over a whole count of rows. The target runs along its first feature, whose
/// slope drifts, so the replay goes on failing.
#[test]
fn a_start_with_references_stays_within_its_cap() {
    for k in [1, 3, 8] {
        for (swing, numbers) in [(0.0, k + 1), (1000.0, 2 * k + 1)] {
            let what = format!("{k} features, a swing of {swing}");
            let mut c = cfg(k, Some(NEVER), None);
            let row = 8 * c.design().width() as u64;
            c.max_state_bytes = Some(c.fixed_bytes().unwrap() + 48 * row);
            let mut m = Tobit::new(c).unwrap();
            assert_eq!(m.cfg.room_rows(), 48);
            let (mut most, mut fullest) = (0, 0);
            for (i, (x, y)) in rows(k, 600, 51).into_iter().enumerate() {
                let drift = 0.002 * (i * i) as f64 * x[0];
                let far: Vec<f64> = x.iter().map(|v| v + 1e6).collect();
                m.step(&far, &[Some(y + drift + swing * x[0] + 1e6)], 1.0, 1.0);
                let (state, cap) = (m.state_bytes(), m.cfg.cap());
                assert!(state <= cap, "{what}, row {i}: {state} bytes over {cap}");
                if m.start[0].frozen > 0 && !m.start[0].done {
                    most = most.max(m.about[0].numbers());
                    fullest = fullest.max(state);
                }
            }
            assert_eq!(most, numbers, "{what}");
            // The rows held at rest are one short of the room.
            assert!(fullest + 2 * row > m.cfg.cap(), "{what}: {fullest} bytes");
        }
    }
}

/// The room a target's references leave its rows: their numbers in rows of
/// the buffer, rounded up, and all of it where the target holds none.
#[test]
fn a_room_gives_up_the_rows_its_references_take() {
    for (k, levels, line) in [(1, 1, 1), (2, 1, 1), (3, 1, 2), (8, 1, 2)] {
        let mut m = Tobit::new(TobitCfg {
            n_targets: 2,
            ..cfg(k, Some(NEVER), None)
        })
        .unwrap();
        let whole = m.cfg.room_rows();
        assert_eq!(m.room_of(0), whole);
        let mut r = Reference {
            x: vec![1e6; k],
            t: 1e6,
            line: vec![],
        };
        m.hold(0, r.clone());
        assert_eq!(m.room_of(0), whole - levels, "{k} features, levels");
        r.line = vec![1.0; k];
        m.hold(0, r);
        assert_eq!(m.room_of(0), whole - line, "{k} features, a line");
        assert_eq!(m.room_of(1), whole, "a target that holds none");
    }
}
