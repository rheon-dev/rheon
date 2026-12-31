//! `ew_cov`'s window against its definition: the weighted mean and
//! co-moments of the rows inside it, summed afresh in two passes. The rows
//! inside are listed here by the edge's rule, so a read that held another
//! row, or a digit of a row that left, shows.

use super::*;
use crate::{OnlineModel, SplitMix64, Stamp, WindowClosed};

/// `n` rows of `k` features, by one of the streams a subtraction was wrong
/// on, with the rows' stamps and weights.
struct Stream {
    x: Vec<Vec<f64>>,
    t: Vec<f64>,
    w: Vec<f64>,
}

const KINDS: [&str; 7] = ["plain", "far", "wild", "index", "growing", "level", "held"];

fn stream(kind: &str, n: usize, k: usize, uneven: bool, seed: u64) -> Stream {
    let mut g = SplitMix64::new(seed);
    let mut norm = || (0..12).map(|_| g.uniform()).sum::<f64>() - 6.0;
    let mut t = 0.0;
    let (mut xs, mut ts, mut ws) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let r = i as f64;
        let mut x: Vec<f64> = (0..k).map(|_| norm()).collect();
        match kind {
            "far" if i % 97 == 40 => x[0] = 1e9,
            "wild" if i % 53 == 20 => {
                for (j, v) in x.iter_mut().enumerate() {
                    *v = 10f64.powi((8 + 9 * j as i32).min(90));
                }
            }
            "index" => x[0] = 1e7 + r,
            "growing" => x[0] *= (0.05 * r).exp(),
            "level" => x[0] += 1e8,
            "held" => {
                // One value for longer than the window, then another; and a
                // column at 0 throughout.
                x[0] = if (i / 150) % 2 == 0 { 0.1 } else { 1e6 + 0.3 };
                x[1] = 0.0;
            }
            _ => {}
        }
        if uneven {
            t += [0.25, 1.0, 1.0, 3.0][i % 4];
            if i % 211 == 200 {
                t += 70.0;
            }
        } else {
            t += 1.0;
        }
        xs.push(x);
        ts.push(t);
        ws.push(if uneven && i % 5 == 0 { 0.3 } else { 1.0 });
    }
    Stream {
        x: xs,
        t: ts,
        w: ws,
    }
}

fn cfg(k: usize, window: f64, half_life: f64, rows: Option<usize>) -> EwCovCfg {
    EwCovCfg {
        bias: false,
        n_features: k,
        decay: crate::Decay::Halflife(half_life),
        stats: vec![EwCovStat::Mean, EwCovStat::Var, EwCovStat::PartialCorr],
        min_weight: 0.0,
        precision_prior: Some(1e-3),
        mahal_quantiles: Vec::new(),
        pca: 0,
        pca_every: 0.0,
        max_rows_between_pca: u32::MAX,
        lags: Vec::new(),
        window: Some(window),
        window_every: None,
        max_rows_between_snapshots: rows,
        shrinkage: None,
    }
}

/// The definition over `rows`, each at `weight` as of the last of them.
struct Direct {
    w: f64,
    q: f64,
    m: Vec<f64>,
    c: Vec<Vec<f64>>,
    first: f64,
}

fn direct(rows: &[(&[f64], f64)], k: usize) -> Direct {
    let sum = |v: &mut dyn Iterator<Item = f64>| {
        let (mut hi, mut lo) = (0.0, 0.0);
        v.for_each(|x| crate::comp::add(&mut hi, &mut lo, x));
        hi + lo
    };
    let w = sum(&mut rows.iter().map(|r| r.1));
    // About the last row, so a level costs the mean no digit.
    let at: Vec<f64> = rows.last().map_or(vec![0.0; k], |r| r.0.to_vec());
    let off: Vec<f64> = (0..k)
        .map(|j| sum(&mut rows.iter().map(|r| r.1 * (r.0[j] - at[j]))) / w)
        .collect();
    let c = (0..k)
        .map(|i| {
            (0..k)
                .map(|j| {
                    sum(&mut rows
                        .iter()
                        .map(|r| r.1 * ((r.0[i] - at[i]) - off[i]) * ((r.0[j] - at[j]) - off[j])))
                        / w
                })
                .collect()
        })
        .collect();
    Direct {
        w,
        q: sum(&mut rows.iter().map(|r| r.1 * r.1)),
        m: (0..k).map(|j| at[j] + off[j]).collect(),
        c,
        first: rows.first().map_or(0.0, |r| r.1),
    }
}

/// Step `s` through a model of `cfg`, and hold every read to the definition
/// over the rows of the blocks inside: the worst error of a covariance, in
/// units of its columns' spreads.
fn worst(s: &Stream, cfg: &EwCovCfg, closed: WindowClosed, check_from: usize) -> f64 {
    let k = cfg.n_features;
    let window = cfg.window.unwrap();
    let every = cfg.max_rows_between_snapshots.unwrap_or(1);
    let mut model = EwCovModel::new(cfg.clone()).unwrap();
    model.set_window_closed(closed);
    // The blocks' first rows, and whether a read emptied the window since.
    let mut blocks: Vec<usize> = Vec::new();
    let (mut since, mut worst, mut last) = (usize::MAX, 0.0f64, 0.0);
    let mut held_from = 0;
    for i in 0..s.x.len() {
        let now = Stamp::from(s.t[i]);
        model.stamp_next(now);
        let left = |b: &usize| closed.has_left(now, Stamp::from(s.t[*b]), window);
        blocks.retain(|b| !left(b));
        let from = blocks.first().copied().unwrap_or(i);
        held_from = held_from.max(from);
        if i >= check_from {
            let rows: Vec<(&[f64], f64)> = (from..i)
                .map(|r| {
                    let mut age = 0.0;
                    for a in r + 1..i {
                        age += s.t[a] - s.t[a - 1];
                    }
                    let f = if cfg.decay.decays() {
                        cfg.decay.factor(age)
                    } else {
                        1.0
                    };
                    (&s.x[r][..], s.w[r] * f)
                })
                .collect();
            let view = model.windowed_cov();
            if rows.is_empty() {
                assert_eq!(view.n_eff(), 0.0, "row {i}");
                assert_eq!(model.n_eff(), 0.0);
            } else {
                let d = direct(&rows, k);
                let near = |a: f64, b: f64, tol: f64, what: &str| {
                    assert!((a - b).abs() <= tol * b.abs(), "row {i}, {what}: {a} {b}");
                };
                assert_eq!(view.rows_learned(), rows.len() as u64, "row {i} {cfg:?}");
                near(view.n_eff(), d.w, 1e-12, "weight");
                assert_eq!(view.n_eff().to_bits(), model.n_eff().to_bits());
                near(view.n_kish().unwrap(), d.w * d.w / d.q, 1e-12, "kish");
                assert_eq!(view.n_kish(), Some(model.window_kish()));
                assert_eq!(view.rows_learned(), rows.len() as u64);
                assert_eq!(model.rows_read(), rows.len() as u64);
                near(view.precision_scale(), d.first / d.w, 1e-12, "prior");
                for a in 0..k {
                    let sd = d.c[a][a].sqrt();
                    let held = rows.iter().all(|r| r.0[a] == rows[0].0[a]);
                    if held {
                        assert_eq!(view.mean(a), rows[0].0[a], "row {i}, column {a}");
                        for b in 0..k {
                            assert_eq!(view.cov(a, b), 0.0, "row {i}, ({a}, {b})");
                        }
                        continue;
                    }
                    let ulp = 4.0 * f64::EPSILON * d.m[a].abs();
                    assert!(
                        (view.mean(a) - d.m[a]).abs() <= 1e-13 * sd + ulp,
                        "row {i}, mean {a}"
                    );
                    for b in 0..=a {
                        let sb = d.c[b][b].sqrt();
                        if sb > 0.0 {
                            worst = worst.max((view.cov(a, b) - d.c[a][b]).abs() / (sd * sb));
                        }
                    }
                }
            }
        }
        since = usize::saturating_add(since, 1);
        if since >= every || blocks.is_empty() {
            blocks.push(i);
            since = 0;
        }
        model.step(&s.x[i], &[], s.t[i] - last, s.w[i]);
        last = s.t[i];
    }
    worst
}

/// Every stream, clock, cadence, half-life and edge.
#[test]
fn a_window_is_the_moments_of_its_rows() {
    for kind in KINDS {
        for (uneven, half_life, rows, closed) in [
            (false, f64::INFINITY, None, WindowClosed::Right),
            (true, f64::INFINITY, None, WindowClosed::Both),
            (true, 20.0, None, WindowClosed::Right),
            (false, 20.0, Some(7), WindowClosed::Both),
            (true, f64::INFINITY, Some(7), WindowClosed::Right),
            (true, 20.0, Some(7), WindowClosed::Right),
        ] {
            for k in [2, 4, 13] {
                let s = stream(kind, 600, k, uneven, 7);
                let e = worst(&s, &cfg(k, 60.0, half_life, rows), closed, 0);
                // A level of 1e8 spreads leaves each deviation 1e-8 of a
                // spread, its own doubles' rounding.
                let tol = if matches!(kind, "level" | "index") {
                    1e-7
                } else {
                    1e-13
                };
                assert!(e < tol, "{kind} {uneven} {half_life} {rows:?} k={k}: {e:e}");
            }
        }
    }
}

/// A long history leaves nothing: the error of the window at the end of two
/// million rows of a row index is that of its first.
#[test]
#[ignore = "extended: two million rows"]
fn a_long_history_costs_a_window_no_digit() {
    let n = 2_000_000;
    let s = stream("index", n, 2, false, 3);
    for rows in [None, Some(20)] {
        let e = worst(
            &s,
            &cfg(2, 200.0, f64::INFINITY, rows),
            WindowClosed::Right,
            n - 300,
        );
        assert!(e < 1e-10, "{rows:?}: {e:e}");
    }
}

/// A window nothing has left reads as no window does, to the bit.
#[test]
fn a_window_nothing_has_left_is_the_whole_history() {
    let s = stream("plain", 100, 5, true, 9);
    for rows in [None, Some(200)] {
        let mut windowed = EwCovModel::new(cfg(5, 1e6, 20.0, rows)).unwrap();
        let mut plain = EwCovModel::new(EwCovCfg {
            window: None,
            max_rows_between_snapshots: None,
            ..cfg(5, 1e6, 20.0, None)
        })
        .unwrap();
        for i in 0..100 {
            let d = if i == 0 { 0.0 } else { s.t[i] - s.t[i - 1] };
            let a = windowed.step(&s.x[i], &[], d, s.w[i]);
            let b = plain.step(&s.x[i], &[], d, s.w[i]);
            assert_eq!(format!("{a:?}"), format!("{b:?}"), "row {i}");
        }
    }
}

/// A state saved at any row goes on to the bit, and saves its own bytes.
#[test]
fn a_window_saved_at_every_row_goes_on_to_the_bit() {
    for rows in [None, Some(7)] {
        let s = stream("far", 260, 3, true, 5);
        let mut live = EwCovModel::new(cfg(3, 60.0, 20.0, rows)).unwrap();
        for i in 0..s.x.len() {
            let mut back = EwCovModel::restore(&live.state()).unwrap();
            assert_eq!(back.state(), live.state());
            let d = if i == 0 { 0.0 } else { s.t[i] - s.t[i - 1] };
            let peek = live.predict(&s.x[i], d);
            let a = live.step(&s.x[i], &[], d, s.w[i]);
            let b = back.step(&s.x[i], &[], d, s.w[i]);
            assert_eq!(format!("{:?}", a.pred), format!("{:?}", b.pred));
            assert_eq!(
                format!("{:?}", a.pred),
                format!("{:?}", peek.pred),
                "row {i}"
            );
            assert_eq!(live.state(), back.state(), "row {i}");
        }
    }
}

/// The kernel's lanes and its sides fixed when compiled are the plain loop,
/// within a rounding, at every side about each change of path.
#[test]
fn the_pooling_kernel_is_its_formula_at_every_side() {
    let mut g = SplitMix64::new(1);
    for k in 1..=40 {
        let tri = row_at(k);
        let mut v = |n: usize| (0..n).map(|_| g.uniform() - 0.5).collect::<Vec<f64>>();
        let (c1, c2, d) = (v(tri), v(tri), v(k));
        let (a, b) = (0.3, 0.7);
        let mut out = vec![f64::NAN; tri];
        pool_rows(&mut out, &c1, &c2, &d, a, b);
        for i in 0..k {
            for j in 0..=i {
                let at = row_at(i) + j;
                let want = a * c1[at] + b * c2[at] + a * b * d[i] * d[j];
                assert!((out[at] - want).abs() <= 1e-15, "k={k} ({i}, {j})");
            }
        }
    }
}

/// Rows learned in an order of their own, up to eight rows after their time,
/// are the window's rows at their own ages, and the precision prior is read
/// at the weight of the first of them by time, whichever was learned first.
#[test]
fn a_late_row_may_be_the_windows_first() {
    let (k, window) = (3, 20.0);
    for half_life in [f64::INFINITY, 9.0] {
        let c = cfg(k, window, half_life, None);
        let decay = c.decay;
        let s = stream("plain", 420, k, true, 5);
        let mut order: Vec<usize> = (0..s.x.len()).collect();
        order.sort_by_key(|&i| i + [3, 0, 0, 8, 1][i % 5]);
        let mut m = EwCovModel::new(c).unwrap();
        let (mut newest, mut inside, mut firsts) = (f64::NAN, Vec::<usize>::new(), 0);
        for (n, &i) in order.iter().enumerate() {
            let (t, w) = (s.t[i], 0.5 + (i % 3) as f64);
            m.stamp_next(Stamp::from(t));
            if t < newest {
                m.step(&s.x[i], &[], 0.0, w * decay.factor(newest - t));
            } else {
                m.step(&s.x[i], &[], if n == 0 { 0.0 } else { t - newest }, w);
                newest = t;
            }
            inside.retain(|&r| newest - s.t[r] < window);
            firsts += usize::from(!inside.is_empty() && inside.iter().all(|&r| r > i));
            inside.push(i);
            inside.sort_unstable();
            let weight = |r: usize| (0.5 + (r % 3) as f64) * decay.factor(newest - s.t[r]);
            let rows: Vec<(&[f64], f64)> =
                (inside.iter().map(|&r| (&s.x[r][..], weight(r)))).collect();
            let (d, view) = (direct(&rows, k), m.windowed_cov());
            assert_eq!(view.rows_learned(), rows.len() as u64, "row {n}");
            for (got, want) in [
                (view.n_eff(), d.w),
                (view.precision_scale(), d.first / d.w),
                (view.mean(0) + 10.0, d.m[0] + 10.0),
                (view.cov(2, 1) + 10.0, d.c[2][1] + 10.0),
            ] {
                assert!((got - want).abs() <= 1e-12 * want, "row {n}: {got} {want}");
            }
        }
        assert!(firsts > 0, "{firsts}");
    }
}
