//! The row a feature's bound passes over ([`super`]'s *A feature's bound*):
//! where it binds, what it is told by, what it leaves, and what an unbounded
//! one would: one latent far too long, and pairs that fit noise at the
//! latents' own rate from then on.

use super::tests::*;
use super::*;

/// Three features on `(-√3, √3)`, a line in them and no pair: the noiseless
/// line and the target, the noise's standard deviation 1.
fn line(n: usize, seed: u64) -> (Data, Vec<f64>) {
    let mut s = seed;
    let unit = 3f64.sqrt();
    (0..n)
        .map(|_| {
            let x: Vec<f64> = (0..3).map(|_| unit * lcg(&mut s)).collect();
            let mean = 1.0 + 2.0 * x[0] - x[1] + 0.5 * x[2];
            ((x, mean + unit * lcg(&mut s)), mean)
        })
        .unzip()
}

fn at(half_life: f64) -> FmCfg {
    FmCfg {
        decay: Decay::Halflife(half_life),
        ..cfg(3, 3)
    }
}

/// Whether the two machines are one function of the features, read at rows
/// neither has seen: a centre that moved changes no prediction.
fn same_fit(a: &Fm, b: &Fm) -> bool {
    line(8, 77).0.iter().all(|(x, _)| {
        let (p, q) = (a.predict(x, 1.0).pred[0], b.predict(x, 1.0).pred[0]);
        (p - q).abs() <= 1e-10 * (1.0 + q.abs())
    })
}

/// Feature `i`'s mean and variance.
fn moments(m: &Fm, i: usize) -> (f64, f64) {
    let c = |v: &[f64]| v.get(i).copied().unwrap_or(0.0);
    (c(&m.scaler.center) + c(&m.scaler.offset), m.scaler.var[i])
}

/// `rows · mad² / var`, how well feature `i`'s scale is known.
fn bears(m: &Fm, i: usize) -> f64 {
    let s = &m.scaler;
    s.sum * s.sum / s.sum_sq * s.mad[i] * s.mad[i] / s.var[i]
}

/// The decayed mean and variance of `values`, the last one's weight `last`
/// and every other's 1, from their sums; about 0 without an intercept.
fn batch(values: &[f64], half_life: f64, last: f64, centred: bool) -> (f64, f64) {
    let n = values.len();
    let w = |i: usize| {
        0.5f64.powf((n - 1 - i) as f64 / half_life) * if i + 1 == n { last } else { 1.0 }
    };
    let sum = |f: &dyn Fn(f64) -> f64| (0..n).map(|i| w(i) * f(values[i])).sum::<f64>();
    let all = sum(&|_| 1.0);
    let mean = if centred { sum(&|v| v) / all } else { 0.0 };
    (mean, sum(&|v| (v - mean) * (v - mean)) / all)
}

/// `ν (x − m)² = s²`, a part in 1e9 to each side, for each feature, side,
/// weight and form: a row inside it teaches the fit; one outside leaves the
/// fit where it was, is still predicted as given, and enters the feature's
/// moments at the bound, the moments taken here from the sums over the rows.
#[test]
fn a_row_past_a_features_bound_teaches_the_moments_alone() {
    // 50 half-lives, past which the first rows' own rule leaves no digit.
    let (data, _) = line(3000, 11);
    let half_life = 60.0;
    for (fit_intercept, loss) in [
        (true, FmLoss::Squared),
        (false, FmLoss::Squared),
        (true, FmLoss::Logistic),
    ] {
        let c = FmCfg {
            fit_intercept,
            loss,
            ..at(half_life)
        };
        let (_, m) = run(&c, &data, |_| 1.0);
        let held = 0.5f64.powf(1.0 / half_life) * m.scaler.weight;
        for i in 0..3 {
            let mut seen: Vec<f64> = data.iter().map(|d| d.0[i]).collect();
            let (mean, var) = batch(&seen, half_life, 1.0, fit_intercept);
            for (weight, sign) in [(1.0, 1.0), (1.0, -1.0), (0.3, 1.0), (4.0, 1.0)] {
                // A heavy row is far at one row's weight, and enters where
                // it doubles the variance at its own.
                let reach = |w: f64| sign * (var * (held + w) / w).sqrt();
                let (far, placed) = (reach(f64::min(weight, 1.0)), reach(weight));
                let step = |by: f64| {
                    let mut x = data[0].0.clone();
                    x[i] = mean + by * far;
                    let mut now = m.clone();
                    let served = now.step(&x, &[Some(0.7)], 1.0, weight).pred[0];
                    assert_eq!(served.to_bits(), m.predict(&x, 1.0).pred[0].to_bits());
                    now
                };
                let what = format!("feature {i}, weight {weight}, side {sign}");
                assert!(!same_fit(&step(1.0 - 1e-9), &m), "{what}: inside");
                for past in [1.0 + 1e-9, 3.0, 1e6, 1e50] {
                    let now = step(past);
                    assert!(same_fit(&now, &m), "{what}: {past} past");
                    seen.push(mean + placed);
                    let want = batch(&seen, half_life, weight, fit_intercept);
                    seen.pop();
                    let got = moments(&now, i);
                    close(got.0, want.0, 1e-11, &format!("{what}: mean"));
                    close(got.1, want.1, 1e-11, &format!("{what}: variance"));
                    assert!(got.1 <= 2.0 * var * (1.0 + 1e-12), "{what}: {}", got.1);
                    // How well the scale is known is no more the far value's
                    // to say than the fit is.
                    let kept = f64::min(bears(&m, i), now.scaler.sum.powi(2) / now.scaler.sum_sq);
                    close(bears(&now, i), kept, 1e-11, &format!("{what}: bears"));
                    assert_eq!(now.rows_passed_over(), m.rows_passed_over() + 1);
                }
            }
        }
    }
}

/// The same value is taken whole while the feature's scale is not known and
/// passed over once it is, by the test that makes it known, on the rows'
/// decayed count.
#[test]
fn a_feature_is_bounded_once_its_scale_is_known() {
    let (data, _) = line(900, 11);
    let (_, m) = run(&at(60.0), &data, |_| 1.0);
    let step = |rows: f64| {
        let mut m = m.clone();
        m.scaler.sum_sq = m.scaler.sum * m.scaler.sum / rows;
        let mut x = data[0].0.clone();
        x[1] = 1e5;
        m.step(&x, &[Some(1.0)], 1.0, 1.0);
        m
    };
    let (no, yes) = edge(1.0, 1e3, |rows| same_fit(&step(rows), &m));
    let bar = m.scaler.var[1] / (0.3 * 0.3);
    for rows in [no, yes] {
        close(rows * m.scaler.mad[1] * m.scaler.mad[1], bar, 1e-12, "bar");
    }
    assert!(moments(&step(no), 1).1 > 1e6 && moments(&step(yes), 1).1 < 3.0);
}

/// One wild value leaves the fit where it was: over rows 3,000 to 5,000 past
/// it the error against the noiseless line is the untouched stream's, and
/// near that of the decayed least squares line, solved by faer over the
/// sound rows (within half again under decay, and three times without, where
/// a gradient step's own path from its start is part of the error); at every memory, whichever feature it is in, however far out,
/// in the plain machine and the field-aware one. Taken whole, 1e6 left one
/// latent 1e2 to 1e3 spreads long, which divides its partners' steps into
/// the rate of a pair fully grown: at a half-life of 30 the error stayed 2.5
/// times the clean one's, its square 6 times.
#[test]
fn one_wild_value_leaves_the_fit_where_it_was() {
    let n = 6000;
    for half_life in [30.0, 100.0, 1000.0, f64::INFINITY] {
        for seed in 0..4 {
            let (data, mean) = line(n, 100 + seed);
            let err = |p: &[f64]| {
                (4000..n).map(|i| (p[i] - mean[i]).powi(2)).sum::<f64>() / (n - 4000) as f64
            };
            let lines = |i: usize| {
                let (mut a, mut b) = ([0.0; 16], [0.0; 4]);
                for (j, (x, y)) in data[..i].iter().enumerate() {
                    let w = 0.5f64.powf((i - 1 - j) as f64 / half_life);
                    let z = [1.0, x[0], x[1], x[2]];
                    for r in 0..4 {
                        b[r] += w * z[r] * y;
                        (0..4).for_each(|c| a[4 * r + c] += w * z[r] * z[c]);
                    }
                }
                let b = crate::oracle::solve(&a, &b);
                // Its mean square off the truth over the features' own law.
                [1.0, 2.0, -1.0, 0.5]
                    .iter()
                    .zip(&b)
                    .map(|(t, b)| (t - b).powi(2))
                    .sum::<f64>()
            };
            let exact = (4000..n).step_by(100).map(lines).sum::<f64>() / 20.0;
            for fields in [None, Some(vec![0, 1, 1])] {
                let c = FmCfg {
                    fields,
                    seed,
                    ..at(half_life)
                };
                let clean = err(&run(&c, &data, |_| 1.0).0);
                for (i, by) in [(0, 1e2), (0, 1e3), (1, 1e6), (0, 1e6), (2, -1e9)] {
                    let mut hit = data.clone();
                    hit[1000].0[i] += by;
                    let got = err(&run(&c, &hit, |_| 1.0).0);
                    let what = format!("{half_life}, {seed}, {:?}: {by} in {i}", c.fields);
                    assert!(got < 1.1 * clean + 1e-4, "{what}: {got} vs {clean}");
                    let most = if half_life.is_finite() { 1.5 } else { 3.0 };
                    assert!(got < most * exact + 1e-3, "{what}: {got} vs {exact}");
                }
            }
        }
    }
}

/// The value's square against `2^(r−1) s²`, `s` from before the run, on the
/// `r`-th row running past the bound: past it the row is held back and moves
/// nothing of the feature; within it the run is the feature's new level, and
/// the row teaches. An ordinary row ends the run, and a gap past which the
/// history weighs less than one row; a row of weight 0 does not.
#[test]
fn a_run_past_the_bound_is_a_new_level_once_it_has_doubled_that_far() {
    let (data, _) = line(900, 11);
    let (_, m) = run(&at(60.0), &data, |_| 1.0);
    let s2 = m.scaler.var[0];
    let far = |m: &Fm, square: f64, sign: f64| {
        let held = 0.5f64.powf(1.0 / 60.0) * m.scaler.weight;
        moments(m, 0).0 + sign * (square * (held + 1.0)).sqrt()
    };
    let step = |m: &Fm, x0: f64, w: f64| {
        let mut m = m.clone();
        m.step(&[x0, 0.3, -0.2], &[Some(1.0)], 1.0, w);
        m
    };
    let mut now = step(&m, far(&m, 1e12, 1.0), 1.0);
    let first = moments(&now, 0);
    for r in 2..30 {
        let bar = s2 * 2f64.powi(r - 1);
        // Either side of the mean.
        for sign in [1.0, -1.0] {
            let inside = step(&now, far(&now, bar * (1.0 - 1e-9), sign), 1.0);
            assert!(!same_fit(&inside, &now), "row {r}: inside");
            assert!(moments(&inside, 0).1 > 0.4 * bar, "row {r}: learned whole");
            assert!(!inside.scaler.runs());
        }
        let after = step(&now, far(&now, bar * (1.0 + 1e-9), 1.0), 1.0);
        assert!(same_fit(&after, &m), "row {r}: past");
        assert_eq!(moments(&after, 0), first, "row {r}: the moments");
        assert_eq!(after.rows_passed_over(), r as u64);
        let paused = step(&after, far(&after, 1e12, 1.0), 0.0);
        assert_eq!(paused.scaler.run, after.scaler.run, "a row of weight 0");
        let ended = step(&after, first.0, 1.0);
        assert!(!same_fit(&ended, &after) && !ended.scaler.runs());
        let gap = |weight: f64| {
            let mut m = after.clone();
            let lam = weight * m.scaler.weight / m.scaler.rows / m.scaler.weight;
            m.step(&[1e30, 0.3, -0.2], &[Some(1.0)], -60.0 * lam.log2(), 1.0);
            m.scaler.run[0] / after.scaler.run[0]
        };
        assert_eq!(gap(1.0 + 1e-9), 2.0, "row {r}: the run goes on");
        close(
            gap(1.0 - 1e-9),
            0.5f64.powi(r - 1) * first.1 / s2,
            1e-9,
            "it begins",
        );
        // The next run begins from the first bar again.
        let again = step(&ended, far(&ended, 1e12, 1.0), 1.0);
        close(again.scaler.run[0], 2.0 * ended.scaler.var[0], 1e-14, "bar");
        now = after;
    }
}

/// A run of wild rows shorter than that leaves the fit where it was, as one
/// does: of 2, 5 and 20 rows 1e6 spreads off, at even weights, at lognormal
/// ones and with one row in five at 20 times the rest. Moments the held rows
/// themselves moved let the 13th in at a half-life of 30, and the second at
/// the last weights. A run of 45 is learned.
#[test]
fn a_run_of_wild_rows_leaves_the_fit_where_it_was() {
    let n = 5000;
    let mut s = 21;
    let odd: Vec<(f64, f64)> = (0..n)
        .map(|_| {
            let z = (0..12).map(|_| lcg(&mut s)).sum::<f64>() / 2.0;
            (z.exp(), if lcg(&mut s) < -0.6 { 20.0 } else { 1.0 })
        })
        .collect();
    let even = |_: usize| 1.0;
    let lognormal = |i: usize| odd[i].0;
    let heavy = |i: usize| odd[i].1;
    let weights: [&dyn Fn(usize) -> f64; 3] = [&even, &lognormal, &heavy];
    for (form, w) in weights.into_iter().enumerate() {
        for half_life in [30.0, 100.0, f64::INFINITY] {
            for seed in 0..3 {
                let (data, mean) = line(n, 100 + seed);
                let c = FmCfg {
                    seed,
                    ..at(half_life)
                };
                let go = |rows: usize| {
                    let mut data = data.clone();
                    for d in &mut data[1000..1000 + rows] {
                        d.0[0] += 1e6;
                    }
                    let (p, m) = run(&c, &data, w);
                    let off = (3000..n).map(|i| (p[i] - mean[i]).powi(2)).sum::<f64>();
                    (off / (n - 3000) as f64, m.rows_passed_over())
                };
                let (clean, none) = go(0);
                assert_eq!(none, 0, "weights {form}: ordinary rows");
                for rows in [2, 5, 20] {
                    let (got, passed) = go(rows);
                    let what = format!("weights {form}, {half_life}, {seed}, {rows} rows");
                    assert_eq!(passed, rows as u64, "{what}");
                    assert!(got < 1.2 * clean + 1e-4, "{what}: {got} vs {clean}");
                }
                assert!(go(45).1 < 45, "a run that long is the new level");
            }
        }
    }
}

/// A target that starts again does so in the features' own units.
#[test]
fn a_new_start_is_the_same_in_any_units() {
    let (mut data, _) = line(6000, 4);
    data.iter_mut().take(1000).for_each(|(_, y)| *y *= 1e20);
    let end = |unit: f64| {
        let scaled: Data = data
            .iter()
            .map(|(x, y)| (x.iter().map(|v| v * unit).collect(), *y))
            .collect();
        run(&at(30.0), &scaled, |_| 1.0).0[5500..].to_vec()
    };
    let want = end(1.0);
    for unit in [2f64.powi(20), 2f64.powi(-20)] {
        for (a, b) in end(unit).iter().zip(&want) {
            close(*a, *b, 1e-9, "a prediction");
        }
    }
}

/// How far out it lies changes nothing after it, to the last digits, in
/// every form, among gaps, uneven weights, null targets and a late row; and
/// the passed row still counts in the weights and the target's own moments.
#[test]
fn a_wild_values_distance_is_no_part_of_the_fit() {
    let (data, _) = line(3000, 5);
    for (form, c) in [
        at(100.0),
        FmCfg {
            fields: Some(vec![0, 1, 2]),
            l2: 0.01,
            l2_latent: 0.01,
            ..at(100.0)
        },
        FmCfg {
            fit_intercept: false,
            ..at(100.0)
        },
        FmCfg {
            loss: FmLoss::Logistic,
            ..at(100.0)
        },
    ]
    .into_iter()
    .enumerate()
    {
        let c = FmCfg { n_targets: 2, ..c };
        for late in [false, true] {
            let go = |by: f64| {
                let mut m = Fm::new(c.clone()).unwrap();
                let mut s = 9;
                let mut out = Vec::new();
                for (i, (x, y)) in data.iter().enumerate() {
                    let hit = i == 1500;
                    let mut x = x.clone();
                    x[1] += by * f64::from(hit);
                    let y = [(i % 5 != 1).then_some(*y), Some(f64::from(*y > 1.0))];
                    let w = 1.0 + 0.6 * lcg(&mut s);
                    let gap = if i % 700 == 699 { 300.0 } else { 1.0 };
                    let age = if late && hit { 0.5 } else { 1.0 };
                    if age < 1.0 {
                        m.hold_row_age(age, 100.0);
                    }
                    let was = m.clone();
                    let got = m.step(&x, &y, gap, w * age);
                    if hit {
                        let aged = 0.5f64.powf(1.0 / 100.0) * was.w_sum;
                        close(m.w_sum, aged + w * age, 1e-12, "its weight");
                        close(m.w_target[1], m.w_sum, 1e-12, "the target's");
                        if let (Some(a), Some(b)) = (was.target.first(), m.target.first()) {
                            assert!(a.level < b.level && a.mean != b.mean);
                        }
                        assert!(same_fit(&was, &m), "form {form}, late {late}");
                    } else {
                        out.extend(got.pred);
                    }
                }
                out
            };
            let near = go(1e3);
            for by in [1e5, -1e9] {
                // The side it lies on moves the mean, and nothing else does.
                let by = if by < 0.0 { 1e9 } else { by };
                for (i, (a, b)) in go(by).iter().zip(&near).enumerate() {
                    close(*a, *b, 1e-9, &format!("form {form}, late {late}: {i}"));
                }
            }
        }
    }
}

/// Weight is not distance: a sound row of any weight teaches, a wild one of
/// little weight does not, and a wild row of weight 0, the first of a stream
/// among them, changes nothing but the time.
#[test]
fn a_wild_rows_weight_is_not_its_distance() {
    let (data, _) = line(900, 11);
    let (_, m) = run(&at(60.0), &data, |_| 1.0);
    let step = |m: &Fm, x0: f64, d: f64, w: f64| {
        let mut m = m.clone();
        m.step(&[x0, 0.3, -0.2], &[Some(1.0)], d, w);
        m
    };
    assert!(!same_fit(&step(&m, 1.5, 1.0, 1e6), &m));
    assert!(same_fit(&step(&m, 1e9, 1.0, 1e-3), &m));
    let after = step(&m, 1e9, 7.0, 0.0);
    assert_eq!(after.beta, m.beta);
    assert_eq!(after.latent, m.latent);
    assert_eq!(after.scaler.var, m.scaler.var);
    let (split, whole) = (step(&after, 0.4, 1.0, 1.0), step(&m, 0.4, 8.0, 1.0));
    for (a, b) in split.beta[0].iter().zip(&whole.beta[0]) {
        close(*a, *b, 1e-12, "the row after");
    }
    let fresh = Fm::new(at(60.0)).unwrap();
    assert_eq!(step(&fresh, 1e9, 1.0, 0.0), fresh);
}

/// A target first seen on a row the bound passes over still takes its level
/// from it, as from any first row; the other target's fit does not move.
#[test]
fn a_target_first_seen_on_a_wild_row_starts_at_its_level() {
    let (data, _) = line(900, 11);
    let mut m = Fm::new(FmCfg {
        n_targets: 2,
        ..at(60.0)
    })
    .unwrap();
    for (x, y) in &data {
        m.step(x, &[Some(*y), None], 1.0, 1.0);
    }
    let was = m.clone();
    m.step(&[0.1, 1e7, 0.2], &[Some(1.0), Some(40.0)], 1.0, 1.0);
    assert!(same_fit(&was, &m));
    let p = m.predict(&[0.1, 0.0, 0.2], 1.0).pred[1];
    close(p, 40.0, 1e-12, "the level");
}

/// A feature's jump for good is followed: held back until the run has doubled
/// to it, the feature is then learned again, down to its error before.
#[test]
fn a_jump_for_good_is_followed() {
    let (mut data, mean) = line(6000, 5);
    data.iter_mut().skip(2000).for_each(|(x, _)| x[0] += 100.0);
    let mut m = Fm::new(at(30.0)).unwrap();
    let mut p = Vec::new();
    for (x, y) in &data {
        p.push(m.step(x, &[Some(*y)], 1.0, 1.0).pred[0]);
    }
    // `100² = 2^k · 45`, 45 the reach squared of a memory of 44 rows, is
    // `k` of 7.8: held to `2^(r−1)`, the first 8 rows are past it.
    let passed = m.rows_passed_over();
    assert!((7..=9).contains(&passed), "{passed} rows passed over");
    let err = |r: std::ops::Range<usize>| {
        let n = r.len() as f64;
        r.map(|i| (p[i] - mean[i]).powi(2)).sum::<f64>() / n
    };
    let (before, after) = (err(1000..2000), err(5000..6000));
    assert!(after < 1.5 * before, "{after} vs {before}");
}

/// No category is starved: one of a single value is learned at every spacing
/// of its rows, and one whose values vary, the largest of them past the
/// bound at spacings near the memory, is too.
#[test]
fn a_rare_category_is_still_learned() {
    for spread in [0.0, 0.5] {
        for every in [5, 20, 50, 70, 100, 200, 800] {
            if spread > 0.0 && every > 100 {
                continue;
            }
            let mut s = 3;
            let n = 60 * every.max(50);
            let mut m = Fm::new(FmCfg {
                decay: Decay::Halflife(100.0),
                ..cfg(2, 2)
            })
            .unwrap();
            let (mut off, mut size, mut count) = (0.0, 0.0, 0.0);
            for i in 0..n {
                let on = i % every == every / 2;
                let v = if on {
                    1.0 + spread * 2.0 * lcg(&mut s)
                } else {
                    0.0
                };
                let x = [v, lcg(&mut s)];
                let mean = 5.0 * v + x[1];
                let p = m.step(&x, &[Some(mean + 0.3 * lcg(&mut s))], 1.0, 1.0).pred[0];
                if on && i > n / 2 {
                    (off, size) = (off + (p - mean).abs(), size + (5.0 * v).abs());
                    count += 1.0;
                }
            }
            let (off, size) = (off / count, size / count);
            assert!(off < 0.1 * size, "{spread}, every {every}: {off} of {size}");
        }
    }
}

/// Saved and loaded before every row about a wild one, the machine goes on
/// to the bit.
#[test]
fn a_state_saved_about_a_wild_row_goes_on_to_the_bit() {
    let (mut data, _) = line(260, 8);
    data[200].0[2] = -1e6;
    for fields in [None, Some(vec![1, 0, 1])] {
        let c = FmCfg { fields, ..at(40.0) };
        let (want, end) = run(&c, &data, |_| 1.0);
        for cut in 190..215 {
            let (_, m) = run(&c, &data[..cut], |_| 1.0);
            let mut m = Fm::restore(&m.state()).unwrap();
            for (i, (x, y)) in data.iter().enumerate().skip(cut) {
                let p = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
                assert_eq!(p.to_bits(), want[i].to_bits(), "cut {cut}, row {i}");
            }
            assert_eq!(m, end);
        }
    }
}

/// A target starts again on a light row where the features' variances with
/// the row in them at its own weight say so: `σ_0 ΣT √ε = s_y`, longhand from
/// the moments the row leaves, found by moving one latent's length a bit at a
/// time through the step. At weights from one row's down to 1e-100, the row
/// at `d² = s² / 2ν` of its own share `ν`, inside its feature's bound. At one
/// row's weight in them, a value `1/√w` spreads out read the latents `1/√w`
/// times too long. In the field-aware form too, whose blocks each feature sums
/// but the one no pair reads, and with a feature whose scale is not known,
/// whose variance in its latents' units is 1.
#[test]
fn a_light_row_enters_the_digits_test_at_its_own_weight() {
    let (data, _) = line(900, 11);
    // Each block's length, the features' in turn; the blocks no pair reads.
    let plain: &[f64] = &[1.0, 0.3, 0.2];
    let by_field: &[f64] = &[1e9, 1.0, 0.3, 0.1, 0.2, 0.05];
    for (fields, fit_intercept, unknown) in [
        (None, true, None),
        (None, false, None),
        (Some(vec![0, 1, 1]), true, None),
        (Some(vec![0, 1, 1]), false, None),
        (None, true, Some(2)),
        (Some(vec![0, 1, 1]), true, Some(2)),
    ] {
        let lengths = if fields.is_some() { by_field } else { plain };
        let c = FmCfg {
            fields: fields.clone(),
            fit_intercept,
            ..at(60.0)
        };
        let (_, mut m) = run(&c, &data, |_| 1.0);
        for (v, &by) in m.latent[0].as_chunks_mut::<3>().0.iter_mut().zip(lengths) {
            *v = [by, 0.0, 0.0];
        }
        if let Some(i) = unknown {
            m.scaler.known[i] = 0.0;
        }
        let blocks = lengths.len() / 3;
        let held = 0.5f64.powf(1.0 / 60.0) * m.scaler.weight;
        let (mean, var) = moments(&m, 1);
        for w in [1.0, 1.0 - 1e-9, 0.5, 1e-3, 1e-6, 1e-12, 1e-100] {
            let mut x = data[0].0.clone();
            x[1] = mean + (0.5 * var * (held + w) / w).sqrt();
            // The target at its mean: a residual of the row's own, and no
            // more, in the spread.
            let y = m.target[0].mean;
            for (block, far) in [(blocks - 1, false), (blocks, true)] {
                let step = |v: f64| {
                    let mut m = m.clone();
                    m.latent[0][3 * block] = v;
                    m.step(&x, &[Some(y)], 1.0, w);
                    m
                };
                let (no, yes) = edge(lengths[block], 1e12, |v| step(v).target[0].pair == 0.0);
                let after = step(no);
                assert_eq!(after.rows_passed_over(), 0, "inside the bound");
                let span: f64 = (0..lengths.len())
                    .filter(|&b| !(fields.is_some() && b == 0))
                    .map(|b| {
                        let (v, i) = (if b == block { yes } else { lengths[b] }, b / blocks);
                        let s2 = if unknown == Some(i) {
                            1.0
                        } else {
                            after.scaler.var[i]
                        };
                        v * v * s2
                    })
                    .sum();
                let digits = after.target[0].var.sqrt() / f64::EPSILON.sqrt();
                // An ordinary feature's variance is the same at either weight
                // but for the row's share; the far one's is not.
                let within = if far { 1e-9 } else { 1.0 / held };
                let what = format!("{fields:?}, {fit_intercept}, {unknown:?}, {w:e}, {block}");
                close(m.target[0].pair * span / digits, 1.0, within, &what);
            }
        }
    }
}

/// The share a light row has in that test is of the memory of the target it
/// is judged for, not of the features': a target back after 20 half-lives
/// away has next to none left, so a row of weight `w` has the share
/// `ν = min(u/(H + u), w/(λW + w))` of it, `W` the target's own weight. The
/// edge `σ_0 Σ |v_i|² s_i² √ε = s_y`, longhand, `s_i²` with the row in it at
/// `ν`; a value at `d² = s²/2ν` adds half of `s²` there.
#[test]
fn a_light_row_enters_the_digits_test_at_its_share_of_a_returning_target() {
    let (data, _) = line(2100, 11);
    let c = FmCfg {
        n_targets: 2,
        ..at(60.0)
    };
    let mut m = Fm::new(c).unwrap();
    for (i, (x, y)) in data.iter().enumerate() {
        m.step(x, &[Some(*y), (i < 900).then_some(-y)], 1.0, 1.0);
    }
    let lengths = [1.0, 0.3, 0.2];
    for (v, by) in m.latent[1].as_chunks_mut::<3>().0.iter_mut().zip(lengths) {
        *v = [by, 0.0, 0.0];
    }
    let lam = 0.5f64.powf(1.0 / 60.0);
    let (features, own) = (lam * m.scaler.weight, lam * m.w_target[1]);
    assert!(own < 1e-3 && features > 50.0, "{own} {features}");
    let (mean, var) = moments(&m, 1);
    for w in [1e-3, 1e-6, 1e-8, 1e-12] {
        let share = f64::min(1.0 / (features + 1.0), w / (own + w));
        let mut x = data[0].0.clone();
        x[1] = mean + (0.5 * var / share).sqrt();
        let y = m.target[1].mean;
        let step = |v: f64| {
            let mut m = m.clone();
            m.latent[1][3] = v;
            m.step(&x, &[None, Some(y)], 1.0, w);
            m
        };
        let (no, yes) = edge(lengths[1], 1e12, |v| step(v).target[1].pair == 0.0);
        let after = step(no);
        assert_eq!(after.rows_passed_over(), 0, "inside the bound");
        let span: f64 = (0..3)
            .map(|i| {
                let ((m, s2), v) = (moments(&m, i), if i == 1 { yes } else { lengths[i] });
                v * v * (1.0 - share) * (s2 + share * (x[i] - m).powi(2))
            })
            .sum();
        let t = &after.target[1];
        let spread = t.var.sqrt();
        let digits = if t.known() {
            spread
        } else {
            spread.max(t.pair)
        };
        let edge = m.target[1].pair * span * f64::EPSILON.sqrt();
        close(edge / digits, 1.0, 1e-9, &format!("{w:e}"));
    }
}

/// Where a light row is far, longhand: `ν (x − m)² = s²` with
/// `ν = min(u/(H + u), w/(h + w))`, `H` the features' history, never under
/// one row's weight `u`, and `h` the least of it and of the history of each
/// target the row carries. On a stream without a gap, after one, and with a
/// target absent for a while, one that has had no row, and one that is
/// lighter but that the row does not carry. Past it every target keeps its
/// fit, and the moments take the value as it is where it would not double the
/// variance at the row's own weight.
#[test]
fn a_light_row_is_far_at_the_share_its_step_takes() {
    let (data, _) = line(900, 11);
    let c = FmCfg {
        n_targets: 2,
        ..at(60.0)
    };
    let mut m = Fm::new(c).unwrap();
    for (i, (x, y)) in data.iter().enumerate() {
        m.step(x, &[Some(*y), Some(-y)], f64::from(u8::from(i > 0)), 1.0);
    }
    // The target's, which no floor held up on the first rows.
    let (features, whole) = (m.scaler.weight, m.w_target[0]);
    let (mean, var) = moments(&m, 1);
    for (gap, second, carried) in [
        (1.0, whole, true),
        (1.0, 1.0, true),
        (1.0, 1e-9, true),
        (1.0, 0.0, true),
        (1.0, 1e-9, false),
        (600.0, whole, true),
        (2400.0, whole, true),
        (2400.0, whole, false),
        (6e5, whole, true),
    ] {
        let mut m = m.clone();
        m.w_target[1] = second;
        let lam = 0.5f64.powf(gap / 60.0);
        for w in [4.0, 1.0, 0.5, 1e-3, 1e-6, 1e-12, 1e-100] {
            let step = |by: f64| {
                let mut m = m.clone();
                let mut x = data[0].0.clone();
                x[1] = mean + by * var.sqrt();
                m.step(&x, &[Some(1.0), carried.then_some(1.0)], gap, w);
                m
            };
            let over = |by: f64| step(by).rows_passed_over() > 0;
            let what = format!("{gap}, {second:e}, {carried}, {w:e}");
            let (no, yes) = edge(0.5, 1e60, over);
            let held = f64::max(lam * features, 1.0);
            let least = held.min(lam * if carried { whole.min(second) } else { whole });
            let share = f64::min(1.0 / (held + 1.0), w / (least + w));
            close(share * yes * yes, 1.0, 1e-9, &what);
            let (inside, past) = (step(no), step(yes));
            let kept = |now: &Fm, j: usize| now.latent[j] == m.latent[j];
            // A scale that too few rows bear on after the gap goes out of use,
            // and the coefficients into the values' own units.
            let units = (0..3).all(|i| past.scaler.is_known(i) == m.scaler.is_known(i));
            assert!(!units || kept(&past, 0) && kept(&past, 1), "{what}: past");
            assert!(units || gap > 1.0, "{what}: units");
            assert!(!kept(&inside, 0) || w < 1e-3, "{what}: inside");
            // The moments, at the row's own share of them.
            let own = w / (held + w);
            for by in [yes, 1e3 * yes] {
                let square = f64::min(by * by, 1.0 / own);
                let got = moments(&step(by), 1).1;
                let want = var * (1.0 - own) * (1.0 + own * square);
                close(
                    got / want,
                    1.0,
                    1e-9,
                    &format!("{what}: {by:e}, the variance"),
                );
            }
        }
    }
}

/// What a row teaches goes to nothing with its weight, however far out it
/// is: at each weight from one row's down to 1e-100 the error of the 300 rows
/// after a wild one is the stream's without it, in each form of the machine,
/// with a pair in the truth and long latents for it. And from `w d² < 1` down,
/// the fit goes to that of the same row at an ordinary value. At weights of
/// 1e-12 and less a row inside its feature's bound started the target again:
/// an error 20 to 50 times the clean one's.
#[test]
fn a_wild_row_teaches_nothing_as_its_weight_goes_to_nothing() {
    let (line, mean) = line(1100, 1);
    let pair = |x: &[f64]| x[0] * x[1];
    let data: Data = line.iter().map(|(x, y)| (x.clone(), y + pair(x))).collect();
    let truth: Vec<f64> = line
        .iter()
        .zip(&mean)
        .map(|(d, m)| m + pair(&d.0))
        .collect();
    let rms = |p: &[f64], q: &[f64]| {
        let all = (801..1100).map(|i| (p[i] - q[i]).powi(2)).sum::<f64>();
        (all / 299.0).sqrt()
    };
    for (fields, fit_intercept) in [(None, true), (Some(vec![0, 1, 1]), true), (None, false)] {
        let c = FmCfg {
            fields,
            fit_intercept,
            ..at(200.0)
        };
        let after = |by: f64, w: f64| {
            let mut data = data.clone();
            data[800].0[0] += by;
            run(&c, &data, |i| if i == 800 { w } else { 1.0 }).0
        };
        let clean = rms(&after(0.0, 0.0), &truth);
        for w in [
            1.0, 1e-3, 1e-6, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-14, 1e-20, 1e-50, 1e-100,
        ] {
            let plain = after(0.0, w);
            for by in [1e3, -1e6, 1e9, 1e30, 1e49] {
                let what = format!("{:?}, {fit_intercept}: {by:e} at {w:e}", c.fields);
                let got = after(by, w);
                let (err, moved) = (rms(&got, &truth), rms(&got, &plain));
                assert!(err < 1.2 * clean, "{what}: {err} against {clean}");
                let worth = w * by * by;
                assert!(moved < 1e-3 * worth + 1e-9, "{what}: moved by {moved}");
            }
        }
    }
}

/// A target's mean and spread are of its own rows and their times: a stretch
/// without it leaves them as it does where rows that carry another target come
/// between, to the rounding of one decay a row for one decay in all. Back
/// after 15 half-lives, one that rows had come between kept 0.3% of its
/// variance.
#[test]
fn a_targets_spread_does_not_depend_on_the_rows_without_it() {
    let (data, _) = line(1700, 11);
    let c = FmCfg {
        n_targets: 2,
        ..at(40.0)
    };
    let mut m = Fm::new(c).unwrap();
    for (x, y) in &data[..600] {
        m.step(x, &[Some(*y), Some(-y)], 1.0, 1.0);
    }
    for absent in [80, 200, 600, 1000] {
        let (mut gap, mut between) = (m.clone(), m.clone());
        for (x, y) in &data[600..600 + absent] {
            between.step(x, &[Some(*y), None], 1.0, 1.0);
        }
        let mut clock = 1.0 + absent as f64;
        for (x, y) in &data[1690..1692] {
            gap.step(x, &[Some(*y), Some(-y)], clock, 1.0);
            between.step(x, &[Some(*y), Some(-y)], 1.0, 1.0);
            clock = 1.0;
            let (a, b) = (&gap.target[1], &between.target[1]);
            for (a, b) in [(a.mean, b.mean), (a.var, b.var), (a.mad, b.mad)] {
                close(b, a, absent as f64 * f64::EPSILON, &format!("{absent}"));
            }
        }
    }
}

/// A gap, a row of next to no weight at an ordinary value, and a row: the
/// target's variance is `old (s² + new d²)` with `old = u/(u + 1)`, `u` the
/// rows' mean weight with the row in it. It kept 1e-10 of `s²`, the light
/// row's weight and what the gap left being all the history there was.
#[test]
fn the_row_after_a_gap_and_a_light_row_keeps_the_targets_spread() {
    let (data, _) = line(900, 11);
    let (_, before) = run(&at(60.0), &data, |_| 1.0);
    let decay = |clock: f64| 0.5f64.powf(clock / 60.0);
    for light in [1e-12, 1e-100] {
        let mut m = before.clone();
        m.step(&data[0].0, &[Some(data[0].1)], 40.0 * 60.0, light);
        let (mean, var) = (m.target[0].mean, m.target[0].var);
        let left = decay(40.0 * 60.0) * before.w_target[0];
        let (weight, rows) = (left + light, left + 1.0);
        let unit = (decay(1.0) * weight + 1.0) / (decay(1.0) * rows + 1.0);
        let d = 0.5 * var.sqrt();
        m.step(&data[1].0, &[Some(mean + d)], 1.0, 1.0);
        let (old, new) = (unit / (unit + 1.0), 1.0 / (unit + 1.0));
        let want = old * (var + new * d * d);
        close(m.target[0].var / want, 1.0, 1e-12, &format!("{light:e}"));
    }
}

/// The first rows are weighed as they are: a history lighter than one row of
/// the stream has all the weight there has been, and no floor.
#[test]
fn a_history_lighter_than_one_row_is_weighed_as_it_is() {
    let decay = 0.5f64.powf(1.0 / 60.0);
    for (first, second) in [(1e-6, 1.0), (1.0, 1e-6)] {
        let mut m = Fm::new(at(60.0)).unwrap();
        m.step(&[0.1, 0.2, 0.3], &[Some(2.0)], 0.0, first);
        m.step(&[0.3, -0.2, 0.1], &[Some(5.0)], 1.0, second);
        // The history counts for all it weighed where that is under the
        // rows' mean weight, a half here.
        let held = f64::max(decay * first, f64::min(first, 0.5));
        let new = second / (held + second);
        let (mean, var) = (m.target[0].mean, m.target[0].var);
        close((mean - 2.0) / (3.0 * new), 1.0, 1e-9, "the mean");
        close(var / (9.0 * new * (1.0 - new)), 1.0, 1e-9, "the variance");
    }
}

/// The rows of [`after_light_rows`], and where its light ones begin.
const GAP_ROWS: usize = 1600;
const GAP_AT: usize = 1300;

/// A line with two pairs in two targets, both of the same row, the second
/// absent from row 200 to `back`; the rows from [`GAP_AT`] on are `run` light
/// ones, `(w, by)` far, and a gap of `gap` half-lives comes before row `after`.
/// Each target's root mean square error over the rows after them, and the
/// model.
fn after_light_rows(
    c: &FmCfg,
    (after, gap): (usize, f64),
    back: usize,
    run: usize,
    (w, by): (f64, f64),
) -> ([f64; 2], Fm) {
    let half_life = 40.0;
    let c = FmCfg {
        n_targets: 2,
        decay: Decay::Halflife(half_life),
        ..c.clone()
    };
    let (mut s, unit) = (5, 3f64.sqrt());
    let mut m = Fm::new(c.clone()).unwrap();
    let mut sums = [0.0; 2];
    for i in 0..GAP_ROWS {
        let mut x: Vec<f64> = (0..3).map(|_| unit * lcg(&mut s)).collect();
        let mean = 1.0 + 2.0 * x[0] - x[1] + 0.7 * x[0] * x[1] - 0.4 * x[1] * x[2];
        let noise = lcg(&mut s);
        let (y, truth) = match c.loss {
            FmLoss::Squared => (mean + 0.5 * unit * noise, mean),
            FmLoss::Logistic => {
                let p = sigmoid(mean);
                (f64::from(2.0 * p > 1.0 + noise), p)
            }
        };
        let light = (GAP_AT..GAP_AT + run).contains(&i);
        if light {
            x[0] += by;
        }
        let present = (i < 200 || i >= back).then_some(y);
        let gap = if i == after { gap * half_life } else { 0.0 };
        let clock = if i == 0 { 0.0 } else { 1.0 + gap };
        let p = m.step(&x, &[Some(y), present], clock, if light { w } else { 1.0 });
        if i >= GAP_AT + run {
            for (sum, p) in sums.iter_mut().zip(&p.pred) {
                *sum += (p - truth).powi(2) / (GAP_ROWS - GAP_AT - run) as f64;
            }
        }
    }
    (sums.map(f64::sqrt), m)
}

/// The three forms the light rows after a gap are held in.
fn forms() -> [FmCfg; 3] {
    let c = at(40.0);
    [
        c.clone(),
        FmCfg {
            fields: Some(vec![0, 1, 1]),
            ..c.clone()
        },
        FmCfg {
            loss: FmLoss::Logistic,
            ..c
        },
    ]
}

/// Weights, and spreads off, of a far value on a light row.
const LIGHT: [(f64, f64); 5] = [
    (1e-12, 1e6),
    (1e-12, -1e3),
    (1e-6, 1e3),
    (1e-3, 30.0),
    (1e-100, 1e49),
];

/// A wild light row first after a gap of 10 to 60 half-lives, alone or in a
/// run, on the first rows a target has after an absence, or later: the error
/// after it is that of the same row at an ordinary value. (That one's presence
/// is in the fit: it is the first row of the new memory, and one of the rows
/// their mean weight is of, for up to 1.4 times the error of the stream where
/// it weighs nothing.) A step is a
/// share of the target's memory, which decays to nothing, and the bound read
/// the row against the features' history, which keeps one row's weight: a row
/// of weight 1e-6 at 1e3 spreads was inside the bound and its step whole, for
/// an error up to 1e4 times the clean one's. A `gap_cap` of 10 half-lives
/// hands the model the first of these gaps for any longer one.
#[test]
fn a_wild_light_row_after_a_gap_leaves_the_fit_where_it_was() {
    let mut wrong = Vec::new();
    for c in forms() {
        let mut cases = Vec::new();
        for gap in [10.0, 20.0, 30.0, 40.0, 60.0] {
            // The first rows after it, and rows some way into the new memory.
            cases.extend([
                (GAP_AT, gap, 0, 1),
                (GAP_AT, gap, 0, 3),
                (GAP_AT - 9, gap, 0, 1),
            ]);
        }
        // No gap, and the second target back on the light row or just before.
        cases.extend([
            (0, 0.0, GAP_AT, 1),
            (0, 0.0, GAP_AT, 3),
            (0, 0.0, GAP_AT - 4, 1),
        ]);
        for (after, gap, back, run) in cases {
            let go = |row| after_light_rows(&c, (after, gap), back, run, row).0;
            let without = go((0.0, 0.0));
            for row in LIGHT {
                let (got, plain) = (go(row), go((row.0, 0.0)));
                for j in 0..2 {
                    if !(got[j] < 1.25 * plain[j] && got[j] < 2.0 * without[j]) {
                        let form = (&c.fields, c.loss);
                        wrong.push(format!(
                            "{form:?}: {row:?}, {run} after {gap} half-lives at {after}, back at \
                             {back}, target {j}: {} against {} and {}",
                            got[j], plain[j], without[j]
                        ));
                    }
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// Where no bound holds, the lost-digits test reads a light row's far value
/// at one row's weight, as any row's: 3 to 13 rows after a gap a feature's
/// scale is still in use and too few rows bear on it for a bound, so a target
/// that is back on a wild light row there takes a step of it that is not
/// small, and starts again. Read at the row's own weight, a millionth of a
/// millionth, or at the share its step takes, the test let the long latents
/// stand, for errors of 1e6 to 1e8. The target the row says next to nothing
/// to keeps its fit.
#[test]
fn a_wild_light_row_that_no_bound_holds_starts_the_returning_target_again() {
    let (mut wrong, mut unheld) = (Vec::new(), 0);
    for c in &forms()[..2] {
        for gap in [4.0, 5.0, 7.0, 10.0, 20.0, 40.0] {
            for after in [3, 6, 10, 11, 13] {
                let go = |row| after_light_rows(c, (GAP_AT - after, gap), GAP_AT, 1, row);
                let (clean, plain, got) = (go((0.0, 0.0)), go((1e-12, 0.0)), go((1e-12, 1e6)));
                let what = format!(
                    "{:?}, {after} rows after {gap}: {:?} {:?} {:?}",
                    c.fields, clean.0, plain.0, got.0
                );
                unheld += u32::from(got.1.rows_passed_over() == plain.1.rows_passed_over());
                if !(got.0[1] < 4.0 * clean.0[1].max(plain.0[1]) && got.0[0] < 1.5 * plain.0[0]) {
                    wrong.push(what);
                }
            }
        }
    }
    assert!(unheld > 20, "no bound: {unheld}");
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
