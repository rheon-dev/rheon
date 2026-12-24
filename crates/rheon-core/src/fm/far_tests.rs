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
                // A heavy row is held at one row's weight.
                let share = f64::min(weight, 1.0);
                let far = sign * (var * (held + share) / share).sqrt();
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
                    seen.push(mean + far);
                    let want = batch(&seen, half_life, weight, fit_intercept);
                    seen.pop();
                    let got = moments(&now, i);
                    close(got.0, want.0, 1e-11, &format!("{what}: mean"));
                    close(got.1, want.1, 1e-11, &format!("{what}: variance"));
                    assert!(got.1 <= 2.0 * var * weight.max(1.0), "{what}: {}", got.1);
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

/// A feature's jump for good is followed: its variance at most doubles a row
/// while the bound holds, and within the rows that takes, the fit learns
/// again, down to its error before.
#[test]
fn a_jump_for_good_is_followed() {
    let (mut data, mean) = line(6000, 5);
    data.iter_mut().skip(2000).for_each(|(x, _)| x[0] += 100.0);
    let mut m = Fm::new(at(30.0)).unwrap();
    let (mut p, mut passed) = (Vec::new(), 0);
    for (i, (x, y)) in data.iter().enumerate() {
        let was = m.clone();
        p.push(m.step(x, &[Some(*y)], 1.0, 1.0).pred[0]);
        if (2000..2100).contains(&i) && same_fit(&was, &m) {
            passed += 1;
            let (a, b) = (was.scaler.var[0], m.scaler.var[0]);
            assert!(b <= 2.0 * a * (1.0 + 1e-12), "row {i}: {a} to {b}");
        }
    }
    // `100² = 2^k · 87`, 87 the reach squared of a memory of 43 rows, is 7.
    assert!((3..=10).contains(&passed), "{passed} rows passed over");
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
