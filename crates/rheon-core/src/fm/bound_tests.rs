//! The bound on a squared target's deviation ([`super`]'s *The target's
//! bound*): where it binds, what it is told by, and what an outlier leaves
//! behind in each form of the machine.

use super::tests::*;
use super::*;

/// The standard deviation of the targets.
fn spread(data: &Data) -> f64 {
    let n = data.len() as f64;
    let mean = data.iter().map(|d| d.1).sum::<f64>() / n;
    (data.iter().map(|d| (d.1 - mean).powi(2)).sum::<f64>() / n).sqrt()
}

fn at(half_life: f64) -> FmCfg {
    FmCfg {
        decay: Decay::Halflife(half_life),
        ..cfg(4, 3)
    }
}

/// `m` with next to no row counted towards its targets' spreads: never
/// bounded.
fn whole(m: &Fm) -> Fm {
    let mut m = m.clone();
    for t in &mut m.target {
        t.crowd = 1e300;
    }
    m
}

/// Target 0's coefficients and moments, but for what says its spread is
/// known.
fn left(m: &Fm) -> Vec<f64> {
    let t = &m.target[0];
    let mut v = [&m.beta[0][..], &m.latent[0]].concat();
    v.extend([t.mean, t.var, t.pair, t.level]);
    v
}

/// `N mad² / s²`, how well target 0's spread is known.
fn bears(m: &Fm) -> f64 {
    let t = &m.target[0];
    t.mad * t.mad / t.crowd / t.var
}

fn same(a: &Fm, b: &Fm, tol: f64, what: &str) {
    for (i, (a, b)) in left(a).iter().zip(left(b)).enumerate() {
        close(*a, b, tol, &format!("{what}: number {i}"));
    }
}

/// `ν (y − m)² = s²`, a part in 1e9 to each side: a row inside keeps its
/// bits, and one outside is the row at the bound, which doubles the variance
/// at the row's own weight and leaves how well it is known as it was.
#[test]
fn a_row_is_bounded_where_it_would_double_the_variance() {
    let data = planted(4, 400, 11);
    for fit_intercept in [true, false] {
        for weight in [1.0, 0.3, 4.0] {
            let c = FmCfg {
                fit_intercept,
                ..at(40.0)
            };
            let (_, m) = run(&c, &data[..399], |_| 1.0);
            let (t, lam) = (&m.target[0], 0.5f64.powf(1.0 / 40.0));
            let h = lam * m.w_target[0];
            let reach = |w: f64| (t.var * (h + w) / w).sqrt();
            let (far, placed) = (reach(f64::min(weight, 1.0)), reach(weight));
            let x = &data[399].0;
            let step = |m: &Fm, y: f64| {
                let mut m = m.clone();
                m.step(x, &[Some(y)], 1.0, weight);
                m
            };
            for sign in [1.0, -1.0] {
                let near = t.mean + sign * far * (1.0 - 5e-10);
                let bits = |m: &Fm| left(m).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&step(&m, near)), bits(&step(&whole(&m), near)));
                for past in [1.0 + 5e-10, 3.0, 1e6] {
                    let got = step(&m, t.mean + sign * far * past);
                    let edge = step(&whole(&m), t.mean + sign * placed);
                    same(&got, &edge, 1e-12, "past the bound");
                    let share = h / (h + weight);
                    close(got.target[0].var, 2.0 * share * t.var, 1e-12, "variance");
                    let rows = 1.0 / got.target[0].crowd;
                    close(bears(&got), bears(&m).min(rows), 1e-12, "known as it was");
                }
            }
        }
    }
}

/// The same outlier is whole while the spread is not known and bounded once
/// it is, the row count that tells them apart found through the step itself;
/// the count is decayed, where `σ_0`'s is not.
#[test]
fn an_outlier_is_bounded_once_the_spread_is_known() {
    let data = planted(4, 400, 11);
    let (_, m) = run(&at(40.0), &data[..399], |_| 1.0);
    let t = m.target[0].clone();
    let y = t.mean + 1e5 * t.var.sqrt();
    let step = |rows: f64| {
        let mut m = m.clone();
        m.target[0].crowd = 1.0 / rows;
        m.step(&data[399].0, &[Some(y)], 1.0, 1.0);
        m
    };
    let (no, yes) = edge(0.1, 1.0 / t.crowd, |rows| {
        step(rows).target[0].var < 3.0 * t.var
    });
    let bar = t.var / (0.3 * 0.3);
    for rows in [no, yes] {
        close(rows * t.mad * t.mad, bar, 1e-12, "the bar");
    }
    let mut free = whole(&m);
    free.step(&data[399].0, &[Some(y)], 1.0, 1.0);
    same(&step(no), &free, 0.0, "not known");

    // The count is Kish's of the decayed weights, longhand.
    let c = at(9.0);
    let mut m = Fm::new(c).unwrap();
    let mut s = 3;
    let mut rows: Vec<f64> = Vec::new();
    for (x, y) in &data {
        let w = 1.0 + 0.7 * lcg(&mut s);
        m.step(x, &[Some(*y)], 1.0, w);
        rows.iter_mut().for_each(|r| *r *= 0.5f64.powf(1.0 / 9.0));
        rows.push(w);
        let (one, two) = rows.iter().fold((0.0, 0.0), |a, r| (a.0 + r, a.1 + r * r));
        close(1.0 / m.target[0].crowd, one * one / two, 1e-12, "Kish's");
    }
}

/// How far out an outlier lies changes nothing after it, and what it leaves
/// is small.
#[test]
fn an_outliers_distance_is_no_part_of_the_fit() {
    let data = planted(4, 6000, 5);
    let sd = spread(&data);
    for half_life in [20.0, 100.0, 1000.0, f64::INFINITY] {
        let after = |by: f64| {
            let mut data = data.clone();
            data[3000].1 += by * sd;
            run(&at(half_life), &data, |_| 1.0).0
        };
        let (plain, near) = (after(0.0), after(1e3));
        for by in [1e4, 1e6] {
            for (i, (a, b)) in after(by).iter().zip(&near).enumerate().skip(3001) {
                close(*a, *b, 1e-9, &format!("{half_life}, {by} sd: row {i}"));
            }
        }
        let err = |p: &[f64]| mse(p, &data, 3200..6000);
        let (got, want) = (err(&near), err(&plain));
        assert!(got < 1.5 * want, "{half_life}: {got} vs {want}");
    }
}

/// A target that has not moved has no spread to be far out by.
#[test]
fn a_jump_from_a_constant_is_taken_whole() {
    let mut data = planted(4, 200, 5);
    data.iter_mut().for_each(|d| d.1 = 4.0);
    let (_, m) = run(&at(f64::INFINITY), &data[..199], |_| 1.0);
    let mut now = m.clone();
    now.step(&data[199].0, &[Some(1004.0)], 1.0, 1.0);
    close(now.target[0].mean, 4.0 + 1000.0 / 200.0, 1e-12, "mean");
    let var = 1e6 * (1.0 / 200.0) * (199.0 / 200.0);
    close(now.target[0].var, var, 1e-12, "variance");
}

/// A spread counts as known from `√ε` of the level on, and under that is the
/// level's rounding: at a level on each side of `s_y / √ε` the same outlier
/// is bounded and whole, on the side of 0 alike, and at 0 it is bounded.
#[test]
fn an_outlier_is_whole_where_the_spread_is_the_levels_rounding() {
    let data = planted(4, 400, 11);
    let (_, m) = run(&at(40.0), &data[..399], |_| 1.0);
    let sd = m.target[0].var.sqrt();
    let bounded = |level: f64| {
        let mut m = m.clone();
        (m.target[0].mean, m.beta[0][0]) = (level, level);
        m.step(&data[399].0, &[Some(level + 1e5 * sd)], 1.0, 1.0);
        m.target[0].var < 3.0 * sd * sd
    };
    let edge = sd / f64::EPSILON.sqrt();
    for sign in [1.0, -1.0] {
        assert!(bounded(sign * edge * (1.0 - 1e-9)), "{sign}: known");
        assert!(!bounded(sign * edge * (1.0 + 1e-9)), "{sign}: rounding");
    }
    assert!(bounded(0.0), "at 0");
}

/// The rows after a still spell teach at once, at a level as at 0: the
/// decayed mean stops some ulps off a level, and a bound that took the
/// distance for a known spread passed over the next 70 to 90 rows.
#[test]
fn the_rows_after_a_still_target_teach() {
    let after = |half_life: f64, level: f64, seed: u64| {
        let still = 130 * half_life as usize;
        let mut data = planted(4, 1000 + still, seed);
        for (i, d) in data.iter_mut().enumerate() {
            let on = (300..300 + still).contains(&i);
            d.1 = level + if on { 0.0 } else { d.1 };
        }
        let (p, m) = run(&at(half_life), &data, |_| 1.0);
        let from = 330 + still;
        (mse(&p, &data, from..from + 70), m.rows_passed_over())
    };
    for half_life in [30.0, 100.0] {
        for seed in 0..3 {
            let (want, none) = after(half_life, 0.0, seed);
            assert_eq!(none, 0, "at 0");
            for level in [1.0, -37.5, 1e3] {
                let (got, passed) = after(half_life, level, seed);
                let what = format!("{half_life}, {level}, {seed}");
                assert_eq!(passed, 0, "{what}: passed over");
                assert!(got < 1.2 * want, "{what}: {got} vs {want} at 0");
            }
        }
    }
}

/// The value's square against `2^(r−1) s²`, `s` from before the run, on the
/// target's `r`-th row running past the bound: past it the target learns
/// nothing, neither its moments nor its coefficients, and within it the row
/// is taken whole. The features learn from the row either way, a null target
/// and a row of weight 0 leave the run as it is, and an ordinary row ends it,
/// as a gap past which the history weighs less than one row does.
#[test]
fn a_run_of_far_targets_is_a_new_level_once_it_has_doubled_that_far() {
    let data = planted(4, 400, 11);
    let (_, m) = run(&at(40.0), &data[..399], |_| 1.0);
    let (s2, lam) = (m.target[0].var, 0.5f64.powf(1.0 / 40.0));
    let x = &data[399].0;
    let far = |m: &Fm, square: f64, sign: f64| {
        m.target[0].mean + sign * (square * (lam * m.w_target[0] + 1.0)).sqrt()
    };
    let step = |m: &Fm, y: Option<f64>, w: f64| {
        let mut m = m.clone();
        m.step(x, &[y], 1.0, w);
        m
    };
    let learned = |m: &Fm| (left(m)[..left(m).len() - 1].to_vec(), m.target[0].mad);
    let mut now = step(&m, Some(far(&m, 1e12, 1.0)), 1.0);
    let (first, first_var) = (learned(&now), now.target[0].var);
    assert_eq!(
        now.rows_passed_over(),
        0,
        "the first is learned at the bound"
    );
    for r in 2..30 {
        let bar = s2 * 2f64.powi(r - 1);
        for sign in [1.0, -1.0] {
            let inside = step(&now, Some(far(&now, bar * (1.0 - 1e-9), sign)), 1.0);
            assert!(inside.target[0].var > 0.4 * bar, "row {r}: taken whole");
            assert_eq!(inside.target[0].run, 0.0);
        }
        let after = step(&now, Some(far(&now, bar * (1.0 + 1e-9), 1.0)), 1.0);
        // A centre that moves with the features' means moves the weights.
        if after.scaler.center == now.scaler.center {
            assert_eq!(learned(&after), learned(&now), "row {r}");
        }
        assert_eq!(
            (after.target[0].mean, after.target[0].mad),
            (first.0[first.0.len() - 3], first.1)
        );
        assert_eq!(after.rows_passed_over(), r as u64 - 1);
        assert!(after.scaler.weight > now.scaler.weight);
        for (y, w) in [(None, 1.0), (Some(1e9), 0.0)] {
            assert_eq!(step(&after, y, w).target, after.target, "row {r}: {w}");
        }
        assert_eq!(
            step(&after, Some(after.target[0].mean), 1.0).target[0].run,
            0.0
        );
        let gap = |weight: f64| {
            let mut m = after.clone();
            let clock = -40.0 * (weight / m.w_target[0]).log2();
            m.step(x, &[Some(1e30)], clock, 1.0);
            m.target[0].run / after.target[0].run
        };
        assert_eq!(gap(1.0 + 1e-9), 2.0, "row {r}: the run goes on");
        close(gap(1.0 - 1e-9), first_var / bar, 1e-9, "it begins again");
        now = after;
    }
}

/// A run of wild targets shorter than that leaves the fit where one does: of
/// 2, 5 and 20 rows 1e6 off, at even weights and at uneven ones, one row in
/// five at 20 times the rest. Learned at the bound one by one, the 13th was
/// taken whole at a half-life of 30, and the second at the uneven weights.
#[test]
fn a_run_of_wild_targets_leaves_what_one_does() {
    let n = 5000;
    let mut s = 21;
    let heavy: Vec<f64> = (0..n)
        .map(|_| if lcg(&mut s) < -0.6 { 20.0 } else { 1.0 })
        .collect();
    let weights: [&dyn Fn(usize) -> f64; 2] = [&|_| 1.0, &|i| heavy[i]];
    for (form, w) in weights.into_iter().enumerate() {
        for half_life in [30.0, 100.0, f64::INFINITY] {
            for seed in 0..3 {
                let data = planted(4, n, 100 + seed);
                let go = |rows: usize| {
                    let mut data = data.clone();
                    data[1000..1000 + rows].iter_mut().for_each(|d| d.1 += 1e6);
                    let (p, m) = run(&at(half_life), &data, w);
                    let near = (1000 + rows..1100 + rows)
                        .map(|i| (p[i] - data[i].1).abs())
                        .fold(0.0, f64::max);
                    (mse(&p, &data, 3000..n), near, m.rows_passed_over())
                };
                let (one, ..) = go(1);
                for rows in [2, 5, 20] {
                    let (got, near, passed) = go(rows);
                    let what = format!("weights {form}, {half_life}, {seed}, {rows} rows");
                    assert_eq!(passed, rows as u64 - 1, "{what}");
                    assert!(got < 1.2 * one + 1e-3, "{what}: {got} vs {one}");
                    assert!(near < 1e3, "{what}: {near} in the 100 rows after");
                }
                assert!(go(45).2 < 44, "a run that long is the new level");
            }
        }
    }
}

/// A change of level is followed: held back until the run has doubled to it,
/// it is then taken whole, and the fit settles to the error it has on the
/// stream that never moved: on 5 streams of 7 at 100 spreads and on 4 at 1e4.
/// The rest are left long latents, as they were with every far row learned
/// at the bound.
#[test]
fn a_change_of_level_is_followed() {
    // `L² = 2^k · 30`, 30 the reach squared of a memory of 29 rows, and the
    // run's first row is learned at the bound: `k` of 8.4 and 21.7.
    for (by, rows, streams) in [(1e2, 7..=10, 5), (1e4, 20..=23, 4)] {
        let mut worse = Vec::new();
        for seed in 0..7 {
            let still = planted(4, 4000, 5 + seed);
            let mut data = still.clone();
            let sd = spread(&data);
            data.iter_mut().skip(2000).for_each(|d| d.1 += by * sd);
            let mut m = Fm::new(at(20.0)).unwrap();
            let mut p = Vec::new();
            for (i, (x, y)) in data.iter().enumerate() {
                p.push(m.step(x, &[Some(*y)], 1.0, 1.0).pred[0]);
                if i == 2050 {
                    let off = (m.target[0].mean - y).abs();
                    assert!(off < 0.5 * by * sd, "half way within 50 rows: {off}");
                }
            }
            let passed = m.rows_passed_over();
            assert!(rows.contains(&passed), "{by}: {passed} held back");
            let want = mse(&run(&at(20.0), &still, |_| 1.0).0, &still, 3000..4000);
            worse.push(mse(&p, &data, 3000..4000) / want);
        }
        worse.sort_by(f64::total_cmp);
        assert!(worse[streams - 1] < 1.5, "{by}: {worse:?}");
    }
}

/// A rare event is no outlier: a target of 100 on about one row in 200 keeps
/// its mean at a memory of a few events, where a count that never forgot
/// would call each of them one.
#[test]
fn a_rare_events_mean_is_kept() {
    let n = 40_000;
    let mut s = 17;
    let data: Data = planted(4, n, 5)
        .into_iter()
        .map(|(x, _)| {
            let chance = 0.005 * (1.0 + x[0]);
            let hit = (lcg(&mut s) + 1.0) / 2.0 < chance;
            (x, 100.0 * f64::from(hit))
        })
        .collect();
    let p = run(&at(100.0), &data, |_| 1.0).0;
    let rows = 1000..n;
    let k = rows.len() as f64;
    let (got, want) = (
        p[rows.clone()].iter().sum::<f64>() / k,
        data[rows].iter().map(|d| d.1).sum::<f64>() / k,
    );
    let error = (100.0 * want / k).sqrt();
    assert!((got - want).abs() < error, "{got} vs {want} by {error}");
}

/// Weight is not distance: a sound row of any weight is whole, an outlier of
/// little weight is bounded, and a row that teaches the target nothing moves
/// neither its moments nor their count.
#[test]
fn a_rows_weight_is_not_its_distance() {
    let data = planted(4, 400, 11);
    let (_, m) = run(&at(40.0), &data[..399], |_| 1.0);
    let t = m.target[0].clone();
    let step = |m: &Fm, y: Option<f64>, d: f64, w: f64| {
        let mut m = m.clone();
        m.step(&data[399].0, &[y], d, w);
        m
    };
    let y = |sds: f64| Some(t.mean + sds * t.var.sqrt());
    let (got, free) = (
        step(&m, y(2.0), 1.0, 1e6),
        step(&whole(&m), y(2.0), 1.0, 1e6),
    );
    same(&got, &free, 0.0, "a heavy row");
    let light = step(&m, y(1e6), 1.0, 1e-3).target[0].var;
    assert!(light <= 2.0 * t.var, "{light}");
    let count = |m: &Fm| 1.0 / m.target[0].crowd;
    for (y, w) in [(None, 1.0), (y(1e6), 0.0)] {
        let after = step(&m, y, 7.0, w);
        let now = &after.target[0];
        assert_eq!(*now, t);
        // The time that passed is theirs all the same.
        let (a, b) = (
            step(&after, Some(0.0), 1.0, 1.0),
            step(&m, Some(0.0), 8.0, 1.0),
        );
        close(count(&a), count(&b), 1e-12, "the count after");
    }
}

/// An outlier in each form of the machine leaves the later rows as they
/// were: field-aware, penalized, without an intercept, at uneven weights, on
/// a stream of gaps and null targets, on a late row; and another target's
/// machine to the bit.
#[test]
fn an_outlier_passes_in_every_form() {
    let base = at(200.0);
    let forms = [
        base.clone(),
        FmCfg {
            fields: Some(vec![0, 1, 1, 2]),
            ..base.clone()
        },
        FmCfg {
            fields: Some(vec![0, 0, 1, 1]),
            l2: 0.01,
            l2_latent: 0.01,
            ..base.clone()
        },
        FmCfg {
            l2: 0.01,
            l2_latent: 0.01,
            ..base.clone()
        },
        FmCfg {
            fit_intercept: false,
            ..base.clone()
        },
    ];
    let mut data = planted(4, 6000, 5);
    let sd = spread(&data);
    data.iter_mut().for_each(|d| d.1 -= 0.5);
    for (form, c) in forms.into_iter().enumerate() {
        let c = FmCfg { n_targets: 2, ..c };
        for late in [false, true] {
            let go = |by: f64| {
                let mut m = Fm::new(c.clone()).unwrap();
                let mut s = 9;
                let mut p = [Vec::new(), Vec::new()];
                for (i, (x, y)) in data.iter().enumerate() {
                    let out = i == 3000;
                    let first = (i % 5 != 1).then_some(y + by * sd * f64::from(out));
                    let w = 1.0 + 0.6 * lcg(&mut s);
                    let gap = if i % 700 == 699 { 300.0 } else { 1.0 };
                    let age = if late && out { 0.5 } else { 1.0 };
                    if age < 1.0 {
                        m.hold_row_age(age, 200.0);
                    }
                    let got = m.step(x, &[first, Some(-y)], gap, w * age).pred;
                    p[0].push(got[0]);
                    p[1].push(got[1]);
                }
                p
            };
            let (plain, hit) = (go(0.0), go(1e6));
            assert_eq!(plain[1], hit[1], "form {form}: the other target");
            let (want, got) = (
                mse(&plain[0], &data, 3200..6000),
                mse(&hit[0], &data, 3200..6000),
            );
            assert!(
                got < 1.5 * want,
                "form {form}, late {late}: {got} vs {want}"
            );
        }
    }
}
