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

/// Target 0's coefficients and moments, but for the count.
fn left(m: &Fm) -> Vec<f64> {
    let t = &m.target[0];
    let mut v = [&m.beta[0][..], &m.latent[0]].concat();
    v.extend([t.mean, t.var, t.mad, t.pair, t.level]);
    v
}

fn same(a: &Fm, b: &Fm, tol: f64, what: &str) {
    for (i, (a, b)) in left(a).iter().zip(left(b)).enumerate() {
        close(*a, b, tol, &format!("{what}: number {i}"));
    }
}

/// `ν (y − m)² = s²`, a part in 1e9 to each side: a row inside keeps its
/// bits, and one outside is the row at the bound, which doubles the variance.
#[test]
fn a_row_is_bounded_where_it_would_double_the_variance() {
    let data = planted(4, 400, 11);
    for fit_intercept in [true, false] {
        for weight in [1.0, 0.3] {
            let c = FmCfg {
                fit_intercept,
                ..at(40.0)
            };
            let (_, m) = run(&c, &data[..399], |_| 1.0);
            let (t, lam) = (&m.target[0], 0.5f64.powf(1.0 / 40.0));
            let h = lam * m.w_target[0];
            let far = (t.var * (h + weight) / weight).sqrt();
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
                    let edge = step(&whole(&m), t.mean + sign * far);
                    same(&got, &edge, 1e-12, "past the bound");
                    let share = h / (h + weight);
                    close(got.target[0].var, 2.0 * share * t.var, 1e-12, "variance");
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

/// A change of level is followed: the variance at most doubles a row while
/// the spread is known, and after a few such rows, most of it from those
/// alone, it no longer is, and the next is taken whole.
#[test]
fn a_change_of_level_is_followed() {
    let mut data = planted(4, 4000, 5);
    let sd = spread(&data);
    data.iter_mut().skip(2000).for_each(|d| d.1 += 1e4 * sd);
    let mut m = Fm::new(at(20.0)).unwrap();
    let (mut var, mut p) = (0.0, Vec::new());
    let (mut bounded, mut free) = (0, 0);
    for (i, (x, y)) in data.iter().enumerate() {
        let t = &m.target[0];
        let known = t.mad * t.mad / t.crowd * 0.09 >= t.var;
        p.push(m.step(x, &[Some(*y)], 1.0, 1.0).pred[0]);
        let now = m.target[0].var;
        if i >= 2000 && known {
            assert!(now <= 2.0 * var * (1.0 + 1e-12), "row {i}: {var} to {now}");
            bounded += usize::from(now > 1.8 * var);
        } else if i >= 2000 {
            free += usize::from(now > 1.8 * var);
        }
        var = now;
        if i == 2040 {
            let off = (m.target[0].mean - y).abs();
            assert!(off < 0.5e4 * sd, "half way within 40 rows: {off}");
        }
    }
    assert!(bounded > 4 && free > 0, "{bounded} bounded, {free} not");
    let (before, after) = (mse(&p, &data, 1000..2000), mse(&p, &data, 3000..4000));
    assert!(after < 1.5 * before, "{after} vs {before}");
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
