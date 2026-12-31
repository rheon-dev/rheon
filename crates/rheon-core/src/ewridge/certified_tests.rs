//! A target whose raised fit the held sums show to miss least squares is
//! withheld, for that target alone, and no exact dependence ever is
//! (`certified`'s module docs). The quantities are checked against an LU and
//! an eigendecomposition of the system as given (`oracle`).

use super::certified::{Certificate, StepAt, Subtracted, Wide};
use super::judged_ladder_tests::{Rows, cfg, fed, fit, judge, rows};
use super::sweep_af_support_tests::{assert_close, lcg};
use super::*;
use crate::{CoefVariance, LinearConstraints, OnlineModel, State, oracle};

/// `n` rows of two columns and a third `gap · z` from the first, the target
/// `a − b/2 + load · z` with `noise` around it.
pub(super) fn near(n: usize, gap: f64, load: f64, noise: f64, seed: u64) -> Rows {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let [a, b, z, e] = std::array::from_fn(|_| lcg(&mut s));
            let y = a - 0.5 * b + load * z + noise * e;
            (vec![a, b, a + gap * z], y)
        })
        .collect()
}

/// The centred mean-form system of `rows`, its right-hand side and the
/// target's variance, from the rows.
fn system(rows: &Rows) -> (Vec<f64>, Vec<f64>, f64) {
    let (n, k) = (rows.len() as f64, rows[0].0.len());
    let col = |j: usize| rows.iter().map(|r| r.0[j]).collect::<Vec<_>>();
    let y: Vec<f64> = rows.iter().map(|r| r.1).collect();
    let at = |i: usize, j: usize| oracle::centred_comoment(&col(i), &col(j)) / n;
    let a = (0..k * k).map(|e| at(e / k, e % k)).collect();
    let b = (0..k)
        .map(|i| oracle::centred_comoment(&col(i), &y) / n)
        .collect();
    (a, b, oracle::centred_comoment(&y, &y) / n)
}

/// The raised solution of a system the condition test refuses, the rung, and
/// its certificate.
fn certified(a: &[f64], b: &[f64], k: usize) -> (Vec<f64>, f64, Certificate) {
    let judged = judge(a, k);
    let f = judged.factor.expect("solved at a rung");
    assert!(judged.raise > 0.0, "solved as given");
    let sol = f.solve(b, k, 1);
    let mut out = Vec::new();
    Certificate::of_into(&f, (a, b, &sol), (k, 1), judged.raise, &mut out);
    (sol, judged.raise, out.remove(0))
}

/// `RSS(β) − s_yy` on the system as given.
fn lack(a: &[f64], b: &[f64], beta: &[f64]) -> f64 {
    let cross = oracle::dot(beta.iter().copied().zip(b.iter().copied()));
    let square =
        oracle::dot3((0..a.len()).map(|e| (a[e], beta[e / beta.len()], beta[e % beta.len()])));
    square - 2.0 * cross
}

/// The rise is the drop in the residual sum of squares of the refinement
/// step, by an LU of the raised system, and never past the drop to the
/// least-squares fit, by the eigenvectors of the system as given.
#[test]
fn the_rise_is_a_drop_the_least_squares_fit_makes_too() {
    for (gap, load) in [(1e-7, 0.6), (1e-7, 0.05), (1.2e-7, 0.6), (1.2e-7, -2.0)] {
        for seed in [1, 2, 3] {
            let what = format!("{gap:e} {load} {seed}");
            let (a, b, _) = system(&near(300, gap, load, 0.3, seed));
            let (beta, eps, c) = certified(&a, &b, 3);
            let r: Vec<f64> = (0..3).map(|i| eps * a[i * 4]).collect();
            let mut raised = a.clone();
            for i in 0..3 {
                raised[i * 4] += r[i];
            }
            let rb: Vec<f64> = r.iter().zip(&beta).map(|(r, b)| r * b).collect();
            let d = oracle::solve(&raised, &rb);
            let next: Vec<f64> = beta.iter().zip(&d).map(|(b, d)| b + d).collect();
            let drop = lack(&a, &b, &beta) - lack(&a, &b, &next);
            assert_close(c.rise, drop, 1e-2 * drop, &format!("{what} step"));
            assert_close(-c.explained, lack(&a, &b, &beta), 1e-5 * drop, &what);

            let (values, vectors) = oracle::sym_eigen(&a);
            let best: f64 = values
                .iter()
                .zip(&vectors)
                .map(|(l, v)| {
                    let g = oracle::dot(v.iter().copied().zip(b.iter().copied()));
                    g * g / l
                })
                .sum();
            let least = lack(&a, &b, &beta) + best;
            assert!(c.rise > 0.0 && c.rise < least, "{what}: {c:?} {least:e}");
            // The raise `r` keeps `λ / (λ + r)` of a direction's coefficient,
            // and the step the same share of what is left.
            let kept = values.iter().copied().fold(f64::INFINITY, f64::min) / r[0];
            let want = 1.0 - (1.0 + kept).powi(-2);
            assert_close(c.rise / least, want, 0.05 * want, &format!("{what} share"));
        }
    }
}

/// The verdict on `rows` as a solve in the mean form reads them: whether the
/// certificate shows a loss, and what it is made of.
fn verdict(rows: &Rows) -> (bool, Certificate, f64) {
    let k = rows[0].0.len();
    let (a, b, square) = system(rows);
    let (_, _, c) = certified(&a, &b, k);
    let n = rows.len() as f64;
    let loss = c.shows_a_loss(c.of_square(square), n, (k + 1) as f64, None);
    (loss, c, square)
}

/// A power of two on any column or on the target moves neither the verdict
/// nor the rise's share of the residual sum of squares, by a bit.
#[test]
fn the_verdict_has_no_units() {
    for (load, want) in [(0.6, true), (0.0, false)] {
        let plain = near(300, 1e-7, load, 0.3, 4);
        let (loss, c, square) = verdict(&plain);
        assert_eq!(loss, want, "{load}");
        for (x, y) in [
            ([1024.0, 1.0, 1.0], 1.0),
            ([1.0, 0.5f64.powi(40), 1.0], 1.0),
            ([1.0, 1.0, 2.0f64.powi(60)], 0.5f64.powi(30)),
            ([0.125, 2.0f64.powi(300), 8.0], 2.0f64.powi(200)),
        ] {
            let scaled: Rows = plain
                .iter()
                .map(|(r, t)| (r.iter().zip(&x).map(|(v, s)| v * s).collect(), t * y))
                .collect();
            let (l, d, sq) = verdict(&scaled);
            assert_eq!(l, want, "{load} {x:?} {y}");
            let (was, is) = (c.rise / (square - c.explained), d.rise / (sq - d.explained));
            assert_eq!(was.to_bits(), is.to_bits(), "{load} {x:?} {y}");
        }
    }
}

/// Each clause of the verdict on both of its sides, on numbers of its own.
#[test]
fn each_clause_of_the_verdict_has_two_sides() {
    // n = 104 and p = 4: a loss of 0.01 · 4 / 100 of the residual sum of
    // squares, 1 of a square of 5, is at the line.
    let line = 0.01 * 4.0 / 100.0;
    let step = |left: f64| StepAt {
        left,
        next: 0.5,
        scale: 2.0,
    };
    let c = |rise: f64| Certificate {
        rise,
        explained: 4.0,
        step: vec![step(2.0)],
    };
    let loss = |c: &Certificate, square: f64, n: f64, p: f64| {
        c.shows_a_loss(c.of_square(square), n, p, None)
    };
    assert!(loss(&c(1.001 * line), 5.0, 104.0, 4.0));
    assert!(!loss(&c(0.999 * line), 5.0, 104.0, 4.0));
    // The same share at more rows is more standard errors, at more unknowns
    // fewer, and of a larger residual fewer.
    assert!(loss(&c(0.999 * line), 5.0, 105.0, 4.0));
    assert!(!loss(&c(1.001 * line), 5.0, 105.0, 5.0));
    assert!(!loss(&c(1.001 * line), 5.1, 104.0, 4.0));
    // No degree of freedom, no standard error.
    let large = c(1e6);
    assert!(loss(&large, 5.0, 4.0 + 1e-3, 4.0));
    assert!(!loss(&large, 5.0, 4.0, 4.0));
    assert!(!loss(&large, 5.0, 3.0, 4.0));
    assert!(!loss(&large, 5.0, f64::NAN, 4.0));
    // Nor for a rise under 0, which times a count under 0 would read as a
    // loss. (The rise is a square, and no solve was seen to round it under.)
    assert!(!loss(&c(-1.0), 5.0, 3.0, 4.0));
    // The step's residual over its column's scale, 2, against the rounding of
    // the sums: `√(2n + 5) u` of the root of the target's square, 2, and the
    // two columns' reach, 1 each.
    let bound = 213f64.sqrt() * 2f64.powi(-53) * 4.0;
    let at = |left: f64| Certificate {
        step: vec![step(0.0), step(2.0 * left)],
        ..c(1e6)
    };
    assert!(loss(&at(1.001 * bound), 4.0, 104.0, 4.0));
    assert!(!loss(&at(0.999 * bound), 4.0, 104.0, 4.0));
    // The sums a window's were subtracted from: more rows, a wider target and
    // a wider column each make more rounding of it, and a column's in every
    // equation, as do means far from 0 once the window's have moved from
    // them, over the window's own rows. It is never less than the window's.
    let wide = |scale: f64, mean: f64, moved: f64| Wide { scale, mean, moved };
    let level = |scale: f64| wide(scale, 1e9, 0.0);
    let still = [level(2.0), level(2.0)];
    let judged = |n: f64, target: Wide, columns: &[Wide], left: f64| {
        let from = Subtracted { n, target, columns };
        at(left).shows_a_loss(at(left).of_square(4.0), 104.0, 4.0, Some(from))
    };
    for (what, n, target, columns, times) in [
        ("its own", 104.0, level(2.0), still, 1.0),
        ("under its own", 104.0, level(1.0), [level(1.0); 2], 1.0),
        ("four times the rows", 423.5, level(2.0), still, 2.0),
        ("a wider target", 104.0, level(6.0), still, 2.0),
        (
            "a wider column",
            104.0,
            level(2.0),
            [level(10.0), level(2.0)],
            10.0,
        ),
        (
            "the other",
            104.0,
            level(2.0),
            [level(2.0), level(4.0)],
            2.5,
        ),
        // Column 0 at a mean of 3 and moved by 5, over its scale of 2: 5 of
        // the means' 1.5 and 3 of the moves' 2.5, 15 beside the 8 of the sums.
        (
            "a column moved",
            104.0,
            wide(2.0, 0.0, 0.0),
            [wide(2.0, 3.0, 5.0), wide(2.0, 0.0, 0.0)],
            (8.0 + 15.0) / 8.0,
        ),
        // The target alone moved, column 1 at a mean of 6: 6 of the moves' 4.
        (
            "the target moved",
            104.0,
            wide(2.0, 0.0, 4.0),
            [wide(2.0, 0.0, 0.0), wide(2.0, 6.0, 0.0)],
            (8.0 + 24.0) / 8.0,
        ),
    ] {
        assert!(judged(n, target, &columns, 1.001 * times * bound), "{what}");
        assert!(
            !judged(n, target, &columns, 0.999 * times * bound),
            "{what}"
        );
    }
    // More rows behind the window do not make more rounding of its means.
    let moved = [wide(0.0, 3.0, 5.0), wide(0.0, 0.0, 0.0)];
    for n in [104.0, 1e6] {
        let target = wide(0.0, 0.0, 0.0);
        assert!(judged(n, target, &moved, 1.001 * 15.0 / 8.0 * bound), "{n}");
        assert!(
            !judged(n, target, &moved, 0.999 * 15.0 / 8.0 * bound),
            "{n}"
        );
    }
    // A residual sum of squares that rounds under 0 is 0, and any loss past
    // the rounding is above it.
    assert!(loss(&c(1e-30), 3.0, 104.0, 4.0));
    assert!(!loss(&c(0.0), 3.0, 104.0, 4.0));
}

/// The forms a design is solved in, each with a name; the window holds `held`
/// rows.
fn forms(k: usize, held: f64) -> Vec<(&'static str, EwRidgeCfg)> {
    let mut window = cfg(k);
    window.window = Some(held);
    let mut decayed = cfg(k);
    decayed.decay = Decay::Halflife(50.0);
    let mut blocked = cfg(k);
    blocked.gram_block_rows = 8;
    blocked.solve_every = 4.0;
    blocked.max_rows_between_solves = 4;
    let mut summed = cfg(k);
    summed.ridge_scale = true;
    let mut standardized = cfg(k);
    standardized.standardize = true;
    let mut origin = cfg(k);
    origin.fit_intercept = false;
    let mut scaled = origin.clone();
    scaled.standardize = true;
    let mut pairwise = cfg(k);
    pairwise.target_gaps = TargetGaps::Pairwise;
    vec![
        ("live", cfg(k)),
        ("window", window),
        ("decayed", decayed),
        ("blocked", blocked),
        ("sum", summed),
        ("standardized", standardized),
        ("origin", origin),
        ("origin standardized", scaled),
        ("pairwise", pairwise),
    ]
}

/// A target with no noise on a dependent design has a residual sum of squares
/// of rounding alone; so has one with a billionth. Neither is withheld on any
/// row, in any form of the solve, and each prediction is the target.
#[test]
fn a_noise_free_target_on_a_dependent_design_is_served() {
    type Make = fn(&[f64]) -> Vec<f64>;
    let designs: [(&str, Make); 3] = [
        ("copy", |d| vec![d[0], 4.0 * d[1], d[0]]),
        ("line", |d| vec![d[0], 4.0 * d[1], 100.0 * d[0] + 3.0]),
        ("sum", |d| vec![d[0], d[1], d[0] + d[1]]),
    ];
    for noise in [0.0, 1e-9] {
        for (design, make) in designs {
            let mut s = 5;
            let data: Rows = (0..400)
                .map(|_| {
                    let d: [f64; 3] = std::array::from_fn(|_| lcg(&mut s));
                    (make(&d), d[0] - 0.5 * d[1] + noise * d[2])
                })
                .collect();
            for (form, c) in forms(3, 40.0) {
                if design == "line" && !c.fit_intercept {
                    continue;
                }
                let what = format!("{noise:e} {design} {form}");
                let mut m = EwRidge::new(c).unwrap();
                for (i, (x, y)) in data.iter().enumerate() {
                    m.step(x, &[Some(*y)], f64::from(u8::from(i > 0)), 1.0);
                    assert!(!m.ill_conditioned(), "{what} row {i}");
                    if i > 10 {
                        assert_close(m.predict(x, 0.0).pred[0], *y, 1e-8, &format!("{what} {i}"));
                    }
                }
                assert!(m.solve_failures > 0, "{what}: solved as given");
            }
        }
    }
}

/// A sum of two columns, or a line in one, whose level moved: the sums its
/// window is subtracted from are wider in it than in the other, whose equation
/// holds their rounding too, and just after the move their means' rounding is
/// the larger.
#[test]
fn a_dependence_after_one_columns_level_moved_is_served() {
    for seed in 1..=8 {
        let mut s = seed;
        for level in [30.0, 1e3, 1e5, 1e7] {
            for (design, make) in [
                ("sum", (|a, b| a + b) as fn(f64, f64) -> f64),
                ("line", |a, _| 3.0 * a - 7.0),
            ] {
                let mut c = cfg(3);
                c.window = Some(40.0);
                let mut m = EwRidge::new(c).unwrap();
                for i in 0..800 {
                    let (a, b) = (lcg(&mut s), lcg(&mut s));
                    let moved = if i < 500 { a + level } else { a };
                    m.step(
                        &[moved, b, make(moved, b)],
                        &[Some(1.0 + a - 0.5 * b)],
                        f64::from(u8::from(i > 0)),
                        1.0,
                    );
                    assert!(!m.ill_conditioned(), "{seed} {design} {level} row {i}");
                }
                assert!(m.solve_failures > 0, "{seed} {design} {level}");
            }
        }
    }
}

/// A pair the sums resolve and a target that loads on its difference: the
/// fit of the pair as one is withheld in each form of the solve, where a
/// target that does not is served as least squares on the pooled column.
#[test]
fn a_resolved_loss_is_withheld_in_every_form_of_the_solve() {
    for (form, c) in forms(3, 300.0) {
        for (load, want) in [(0.6, true), (0.0, false)] {
            let data = near(400, 1e-7, load, 0.3, 6);
            // The blocked Gram's last solve is on row 397, 1 past a multiple
            // of its four.
            let (m, added) = fit(c.clone(), &data[..397].to_vec());
            assert_eq!(m.ill_conditioned(), want, "{form} {load}");
            assert_eq!(added, 1 + u64::from(want), "{form} {load}");
            let coef = &m.coefficients().unwrap()[0];
            let support = &m.support_coef().unwrap()[0];
            assert!(
                coef.iter().all(|v| v.is_nan() == want),
                "{form} {load}: {coef:?}"
            );
            assert_eq!(support[support.len() - 1].is_nan(), want, "{form} {load}");
            let Some(CoefVariance::PerNoise(v)) = m.coef_variance() else {
                panic!("{form}: no variances");
            };
            assert!(
                v[0].iter().all(|v| v.is_nan() == want),
                "{form} {load}: {v:?}"
            );
            assert_eq!(m.predict(&data[0].0, 1.0).pred[0].is_nan(), want);
        }
    }
}

/// Kish's size against the unknowns: at as many rows as unknowns there is no
/// standard error and the fit is served; from the next row the same design is
/// judged. Through the origin, so that two unknowns are all there are.
#[test]
fn a_fit_with_no_degree_of_freedom_is_not_judged() {
    let mut c = cfg(2);
    c.fit_intercept = false;
    let data: Rows = near(12, 1e-7, 40.0, 1e-3, 7)
        .into_iter()
        .map(|(x, y)| (vec![x[0], x[2]], y))
        .collect();
    let mut m = EwRidge::new(c).unwrap();
    let (mut served, mut withheld) = (Vec::new(), Vec::new());
    for (i, (x, y)) in data.iter().enumerate() {
        super::certified::LAST_JUDGED.set((0.0, 0.0, 0.0));
        m.step(x, &[Some(*y)], f64::from(u8::from(i > 0)), 1.0);
        let (_, size, unknowns) = super::certified::LAST_JUDGED.get();
        if size == 0.0 {
            continue;
        }
        assert_eq!((size, unknowns), ((i + 1) as f64, 2.0));
        if m.ill_conditioned() {
            withheld.push(i + 1);
        } else {
            served.push(i + 1);
        }
    }
    assert!(served.iter().any(|&n| n <= 2), "{served:?}");
    assert!(
        withheld.iter().all(|&n| n > 2) && withheld.contains(&12),
        "{withheld:?}"
    );
}

/// `m` fed rows of two targets, the second absent where `gone` says.
fn two(c: EwRidgeCfg, rows: &Rows, other: &Rows, gone: impl Fn(usize) -> bool) -> EwRidge {
    let mut m = EwRidge::new(EwRidgeCfg { n_targets: 2, ..c }).unwrap();
    m.set_keep_factor(true);
    for (i, ((x, y), (_, o))) in rows.iter().zip(other).enumerate() {
        let o = (!gone(i)).then_some(*o);
        m.step(x, &[Some(*y), o], f64::from(u8::from(i > 0)), 1.0);
    }
    m
}

/// Two targets of one system, one of which loads on the pair's difference:
/// that one alone is withheld and names its system, the other is served what
/// it is served alone, and the solve is counted once more.
#[test]
fn a_target_is_withheld_alone() {
    let (loads, not) = (near(300, 1e-7, 0.6, 0.3, 8), near(300, 1e-7, 0.0, 0.3, 8));
    let (alone, _) = fit(cfg(3), &not);
    let (lost, _) = fit(cfg(3), &loads);
    let mut m = two(cfg(3), &not, &loads, |_| false);
    assert_eq!(m.solve_failures, lost.solve_failures);
    assert!(m.solve_failures > alone.solve_failures);
    let before = m.solve_failures;
    m.solve();
    assert_eq!(m.solve_failures - before, 2);

    assert_eq!([m.slot_ill(0), m.slot_ill(1)], [false, true]);
    assert!(m.ill_conditioned());
    assert_eq!(m.ready.system_of, [0, 0]);
    let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let first = |m: &EwRidge| {
        let (coef, support) = (m.coefficients().unwrap(), m.support_coef().unwrap());
        (bits(&coef[0]), bits(&support[0]))
    };
    assert_eq!(first(&m), first(&alone));
    assert!(m.coefficients().unwrap()[1].iter().all(|v| v.is_nan()));
    assert!(m.support_coef().unwrap()[1].iter().all(|v| v.is_nan()));
    let x = &not[0].0;
    let (got, want) = (m.predict(x, 1.0).pred, alone.predict(x, 1.0).pred);
    assert_eq!(got[0].to_bits(), want[0].to_bits());
    assert!(got[1].is_nan());
    let read = |m: &EwRidge| {
        let mut out = Vec::new();
        assert!(m.row_error_inflation_into(x, 1.0, &mut out));
        out
    };
    let (got, want) = (read(&m), read(&alone));
    assert_eq!(got[0].to_bits(), want[0].to_bits());
    assert!(got[1].is_nan());
    let Some(CoefVariance::PerNoise(v)) = m.coef_variance() else {
        panic!("no variances");
    };
    assert!(v[0].iter().all(|v| v.is_finite()) && v[1].iter().all(|v| v.is_nan()));

    // And again where no reader asks for the system.
    m.set_keep_factor(false);
    m.solve();
    assert_eq!([m.slot_ill(0), m.slot_ill(1)], [false, true]);
}

/// Of a grid of ridges, the one that leaves the system singular withholds the
/// target that loads on the pair, at that ridge alone: that target's fit at
/// the other ridge, and both fits of the target that does not, are what they
/// are without it.
#[test]
fn a_target_is_withheld_at_its_own_ridge() {
    let (loads, not) = (near(300, 1e-7, 0.6, 0.3, 8), near(300, 1e-7, 0.0, 0.3, 8));
    let ridges = |ridge: &[f64]| EwRidgeCfg {
        ridge: ridge.to_vec(),
        ..cfg(3)
    };
    let of = |ridge: f64, rows: &Rows| {
        let (m, _) = fit(ridges(&[ridge]), rows);
        assert_eq!(
            m.ill_conditioned(),
            ridge == 0.0 && std::ptr::eq(rows, &loads)
        );
        (m.coefficients().unwrap()[0].clone(), m.ready.edf_at(0))
    };
    for grid in [[1.0, 0.0], [0.0, 1.0]] {
        let m = two(ridges(&grid), &not, &loads, |_| false);
        let slots = [&not, &loads].map(|rows| grid.map(|ridge| of(ridge, rows)));
        for (slot, (coef, edf)) in slots.iter().flatten().enumerate() {
            let what = format!("{grid:?} slot {slot}");
            let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(m.slot_ill(slot), coef[0].is_nan(), "{what}");
            assert_eq!(bits(&m.coefficients().unwrap()[slot]), bits(coef), "{what}");
            assert_eq!(m.ready.edf_at(slot).to_bits(), edf.to_bits(), "{what}");
        }
    }
}

/// A saved model holds what was withheld, and reads and goes on as the one
/// that was saved.
#[test]
fn a_loaded_withheld_solve_reads_what_the_saved_one_did() {
    let (loads, not) = (near(120, 1e-7, 0.6, 0.3, 9), near(120, 1e-7, 0.0, 0.3, 9));
    for (form, c) in forms(3, 90.0) {
        let mut m = two(c, &not[..97].to_vec(), &loads[..97].to_vec(), |_| false);
        assert_eq!([m.slot_ill(0), m.slot_ill(1)], [false, true], "{form}");
        let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
        let state: State = rmp_serde::from_slice(&bytes).unwrap();
        let mut loaded = EwRidge::restore(&state).unwrap();
        loaded.set_keep_factor(true);
        assert_eq!([loaded.slot_ill(0), loaded.slot_ill(1)], [false, true]);
        let read = |m: &EwRidge| {
            let mut out = Vec::new();
            assert!(m.row_error_inflation_into(&[0.3, -1.0, 0.3], 1.0, &mut out));
            let Some(CoefVariance::PerNoise(v)) = m.coef_variance() else {
                panic!("no variances");
            };
            out.extend(v.into_iter().flatten());
            out.extend(m.support_coef().unwrap().iter().flatten());
            out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        };
        assert_eq!(read(&m), read(&loaded), "{form}");
        assert_eq!(
            bytes,
            rmp_serde::to_vec_named(&loaded.state()).unwrap(),
            "{form}"
        );
        for ((x, y), (_, o)) in not[97..].iter().zip(&loads[97..]) {
            let y = [Some(*y), Some(*o)];
            let (a, b) = (m.step(x, &y, 1.0, 1.0), loaded.step(x, &y, 1.0, 1.0));
            let bits = |s: Step| s.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(a), bits(b), "{form}");
        }
        assert_eq!(m.solve_failures, loaded.solve_failures, "{form}");
    }
}

/// Under `pairwise` a target absent on some rows is fitted from a Gram of
/// rows it was not on. Those equations are no least-squares problem's, so
/// there is no loss to read from them; on the rows' own Gram there is.
#[test]
fn a_target_the_gram_has_other_rows_than_is_not_judged() {
    let (loads, not) = (near(300, 1e-7, 0.6, 0.3, 10), near(300, 1e-7, 0.0, 0.3, 10));
    for (gaps, want) in [(TargetGaps::OwnRows, true), (TargetGaps::Pairwise, false)] {
        let mut c = cfg(3);
        c.target_gaps = gaps;
        let m = two(c, &not, &loads, |i| i % 7 == 3);
        assert_eq!([m.slot_ill(0), m.slot_ill(1)], [false, want], "{gaps:?}");
    }
}

/// An equality is met by a projection of the solve it is judged on, so what
/// is withheld without one is withheld under it.
#[test]
fn an_equality_is_judged_before_its_projection() {
    for (load, want) in [(0.6, true), (0.0, false)] {
        for (intercept, standardize) in [(true, false), (true, true), (false, false), (false, true)]
        {
            let mut c = cfg(3);
            c.fit_intercept = intercept;
            c.standardize = standardize;
            c.constraints = Some(LinearConstraints {
                matrix: vec![vec![0.0, 1.0, 0.0]],
                rhs: vec![0.25],
            });
            let (m, _) = fit(c, &near(300, 1e-7, load, 0.3, 11));
            assert_eq!(
                m.ill_conditioned(),
                want,
                "{load} {intercept} {standardize}"
            );
        }
    }
}

/// Under bounds the program solves for its own fit, and the unbounded one
/// withheld leaves it none of the readiness its gates read.
#[test]
fn a_bounded_fit_stands_where_the_unbounded_one_is_withheld() {
    let mut c = cfg(3);
    c.constraint = Some(crate::Constraint {
        lo: vec![-1.0; 3],
        hi: vec![1.0; 3],
        sum: None,
    });
    let (m, added) = fit(c, &near(300, 1e-7, 0.6, 0.3, 12));
    assert!(added >= 2, "{added}");
    assert!(m.coefficients().unwrap()[0].iter().all(|v| v.is_finite()));
    assert!(!m.ill_conditioned());
    assert!(m.ready.edf_at(0).is_nan());
}

/// A penalty pulls toward its own centres, and what it costs there is in the
/// residual a loss is measured against: a ridge toward `coef_prior`, a
/// parent's prior, and both, in each form of the solve, against the objective
/// summed over the rows at the coefficients served. The centres are far off
/// and the penalties small, so that each is seen in the sum and none makes
/// the system one solved as given. The forms about the means are held to it for
/// a target at a level of its parent's own size too, which its values hold to
/// 1e-7; in the others such a level's square is in the sums.
#[test]
fn a_penalised_fits_residual_is_its_objective() {
    let about_0 = rows(200, 2, 13, |d| vec![d[0] + 0.5, 4.0 * d[1], d[0] + 0.5]);
    residual_is_the_objective(&about_0, false, 1e-9);
    let up = |(x, y): &(Vec<f64>, f64)| (x.clone(), y + 1e9);
    residual_is_the_objective(&about_0.iter().map(up).collect(), true, 1e-6);
}

/// [`a_penalised_fits_residual_is_its_objective`] on `data`, in every form
/// or in those about the means alone.
fn residual_is_the_objective(data: &Rows, centred: bool, within: f64) {
    let n = data.len() as f64;
    let centres = [3e8, -2e8, 5e7, -2e8];
    let parent = [1.5e9, 2.5e9, -1e8, 2.5e9];
    let (ridge, tau) = (1e-17, 1e-17);
    for (intercept, standardize, sum, relative) in [
        (true, false, false, false),
        (true, true, false, false),
        (true, false, false, true),
        (false, false, false, false),
        (false, true, false, false),
        (false, false, false, true),
        (true, false, true, false),
        (false, false, true, false),
    ] {
        if centred && (!intercept || sum) {
            continue;
        }
        for (own, given, pooled, keep) in [
            (true, false, false, true),
            (true, false, false, false),
            (false, true, false, true),
            (false, true, true, true),
            (true, true, false, false),
            (true, true, true, true),
        ] {
            let what = format!(
                "{intercept} {standardize} {sum} {relative} own {own} parent {given} {pooled}"
            );
            let skip = usize::from(!intercept);
            let mut c = cfg(3);
            c.fit_intercept = intercept;
            c.standardize = standardize;
            c.ridge_scale = sum;
            c.ridge = vec![ridge];
            c.coef_prior = own.then(|| vec![centres[skip..].to_vec()]);
            c.prior_weight = given.then_some(tau);
            c.prior_include_intercept = pooled || !given || !intercept;
            let mut m = EwRidge::new(c).unwrap();
            m.set_ridge_relative(relative).unwrap();
            m.set_keep_factor(keep);
            if given {
                m.set_dynamic_prior_flat(Some(&parent[skip..]));
            }
            assert!(fed(&mut m, data) > 0, "{what}: solved as given");
            assert!(!m.ill_conditioned(), "{what}");
            let (residual, size, unknowns) = super::certified::LAST_JUDGED.get();
            assert_eq!((size, unknowns), (n, (4 - skip) as f64), "{what}");

            let mut beta = m.coefficients().unwrap()[0].clone();
            if !intercept {
                beta.insert(0, 0.0);
            }
            // The rows' squares: their mean, or with a weight of their own
            // beside a penalty, their sum.
            let scale = if sum || given { n } else { 1.0 };
            let spread = |j: usize| {
                let mean = if intercept {
                    oracle::sum(data.iter().map(|r| r.0[j])) / n
                } else {
                    0.0
                };
                oracle::dot(data.iter().map(|r| (r.0[j] - mean, r.0[j] - mean))) / n
            };
            let off: Vec<f64> = data
                .iter()
                .map(|(x, y)| y - beta[0] - oracle::dot(x.iter().copied().zip(beta[1..].to_vec())))
                .collect();
            let mut want = scale / n * oracle::dot(off.iter().map(|v| (*v, *v)));
            for i in 0..4 {
                let unit = if i > 0 && (standardize || (relative && !given)) {
                    spread(i - 1)
                } else {
                    1.0
                };
                let of_ridge = if i > 0 && relative {
                    spread(i - 1)
                } else {
                    unit
                };
                // An intercept is penalised only in the sum-scaled system.
                if own && (i > 0 || (sum && intercept)) {
                    let rho = ridge * if sum { 1.0 } else { scale };
                    want += rho * of_ridge * (beta[i] - centres[i]).powi(2);
                }
                // A pooled intercept of a standardized fit is no part of the
                // slopes' system.
                if given && (i > 0 || (pooled && intercept && !standardize)) {
                    want += tau * unit * (beta[i] - parent[i]).powi(2);
                }
                if !own && (i > 0 || (sum && intercept)) {
                    let rho = ridge * if sum { 1.0 } else { scale };
                    want += rho * of_ridge * beta[i].powi(2);
                }
            }
            assert_close(residual, want, within * want, &what);
        }
    }
}
