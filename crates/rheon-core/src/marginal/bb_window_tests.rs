//! A late row under a window, the Kish size of a target over rows it misses,
//! and the window's cut through `OnlineModel`.

use super::*;
use crate::{OnlineModel, Stamp};

fn cfg(window: Option<f64>, h: f64) -> MarginalCfg {
    MarginalCfg {
        n_features: 2,
        n_targets: 1,
        decay: Decay::Halflife(h),
        min_weight: vec![0.0],
        lags: Vec::new(),
        serial_rule: None,
        cross_lags: None,
        bins: None,
        feature_moments: FeatureMomentLayout::PerTarget,
        window,
        window_every: None,
        max_rows_between_snapshots: None,
    }
}

fn model(window: Option<f64>, h: f64) -> Marginal {
    Marginal::new(cfg(window, h)).unwrap()
}

/// Row `i`: two features and a target of them.
fn row(i: usize) -> ([f64; 2], f64) {
    let mut g = crate::SplitMix64::new(101 + i as u64);
    let x = [g.uniform() - 0.3, g.uniform() * 3.0];
    (x, x[0] + 0.5 * x[1] + g.uniform())
}

fn feed(m: &mut Marginal, i: usize, stamp: f64, d: f64) {
    let (x, y) = row(i);
    m.stamp_next(Stamp::from(stamp));
    m.step(&x, &[Some(y)], d, 1.0);
}

fn same_pairs(a: &Marginal, b: &Marginal, what: &str) {
    for j in 0..2 {
        let (p, q) = (a.pair(0, j), b.pair(0, j));
        for (u, v) in [
            (p.n_eff, q.n_eff),
            (p.mean_x, q.mean_x),
            (p.var_x, q.var_x),
            (p.mean_y, q.mean_y),
            (p.var_y, q.var_y),
            (p.cov, q.cov),
        ] {
            assert!(
                v.is_finite() && (u - v).abs() <= 1e-9 * v.abs().max(1.0),
                "{what} feature {j}: {u} against {v}"
            );
        }
    }
}

/// A row learned late, older than the window at the read, is out of the
/// window: the pairs are those of the stream without it. Its weight is taken
/// into every snapshot younger than it, under a decay at its weight in that
/// snapshot's frame.
#[test]
fn a_late_row_older_than_the_window_is_cut_with_the_rows_of_its_age() {
    for h in [10.0, f64::INFINITY] {
        let (mut with, mut without) = (model(Some(30.0), h), model(Some(30.0), h));
        for i in 0..40 {
            let d = if i == 0 { 0.0 } else { 1.0 };
            feed(&mut with, i, i as f64, d);
            feed(&mut without, i, i as f64, d);
        }
        // Row 50's values, of clock 5: 34 units old at the read.
        feed(&mut with, 50, 5.0, 0.0);
        // Read at the newest row's clock again, the window cut there.
        with.settle_step(0.0);
        without.settle_step(0.0);
        same_pairs(&with, &without, &format!("halflife {h}"));
    }
}

/// A target's Kish size is `W² / Q` over the rows it was given, each weighted
/// by its age: a row it misses, and one of weight 0, age every row alike and
/// add none.
#[test]
fn a_targets_kish_size_is_over_the_rows_it_was_given() {
    let h = 7.0;
    let mut m = model(None, h);
    let (mut clock, mut held) = (0.0, Vec::new());
    let mut into = vec![9.0];
    assert!(!m.min_weight_kish());
    assert!(!m.target_kish_into(&mut into));
    assert!(into.is_empty(), "no floor, nothing written");
    m.set_min_weight_kish(true);
    assert!(m.min_weight_kish());
    for i in 0..30 {
        let (x, y) = row(i);
        let d = if i == 0 { 0.0 } else { 1.0 + (i % 3) as f64 };
        clock += d;
        let present = i % 4 != 2;
        let w = if i % 5 == 3 {
            0.0
        } else {
            1.0 + (i % 2) as f64
        };
        m.step(&x, &[present.then_some(y)], d, w);
        if present && w > 0.0 {
            held.push((clock, w));
        }
        if held.is_empty() {
            continue;
        }
        let aged = held.iter().map(|&(t, w)| w * (-(clock - t) / h).exp2());
        let (sum, sq) = (aged.clone().sum::<f64>(), aged.map(|a| a * a).sum::<f64>());
        assert!(m.target_kish_into(&mut into));
        assert_eq!(into.len(), 1);
        let want = sum * sum / sq;
        assert!(
            (into[0] - want).abs() <= 1e-9 * want,
            "row {i}: {} {want}",
            into[0]
        );
    }
}

/// A read that teaches nothing cuts the window in a copy, and a step cuts it
/// in the model: rows a clock unit apart, then a read and a step a hundred
/// units on.
#[test]
fn a_window_is_cut_where_it_is_read() {
    let mut m = model(Some(5.0), 20.0);
    for i in 0..8 {
        feed(&mut m, i, i as f64, if i == 0 { 0.0 } else { 1.0 });
    }
    let held = m.n_eff();
    assert!(held > 0.0);
    let near = m.next_stamp(0.0).unwrap();
    let (one, far) = (m.next_stamp(1.0).unwrap(), m.next_stamp(100.0).unwrap());
    assert!(!m.window_emptied());
    assert!(m.read_key_at(near).is_none() && m.read_copy_at(near).is_none());
    let key = m.read_key_at(far).expect("a cut");
    assert!(m.read_key_holds(far, &key));
    assert!(!m.read_key_holds(near, &key));
    let short = m.read_key_at(one).expect("a cut");
    assert!(m.read_key_holds(one, &short));
    assert!(!m.read_key_holds(far, &short), "a longer cut");
    let copy = m.read_copy_at(far).expect("a cut");
    assert!(copy.window_emptied() && copy.n_eff() == 0.0);
    assert!(m.n_eff() == held && !m.window_emptied());
    let mut out = Step::default();
    m.predict_settled_into(&[], &[], 0.0, &mut out);
    assert_eq!(out.n_eff, held);
    let mut settled = m.clone();
    settled.settle(far);
    assert!(settled.window_emptied() && settled.n_eff() == 0.0);
    let mut stepped = m.clone();
    stepped.settle_step(100.0);
    assert!(stepped.window_emptied() && stepped.n_eff() == 0.0);
    // A step held to the model as it stands reads it uncut.
    let (x, y) = row(20);
    let mut kept = m.clone();
    kept.hold_settle();
    assert_eq!(kept.step(&x, &[Some(y)], 100.0, 1.0).n_eff, held);
    assert_eq!(m.step(&x, &[Some(y)], 100.0, 1.0).n_eff, 0.0);
}

/// Stepped with its pair work sharded, a window that empties across a gap is
/// the one stepped whole.
#[test]
fn a_sharded_window_that_empties_is_the_one_stepped_whole() {
    let (mut whole, mut split) = (model(Some(5.0), 20.0), model(Some(5.0), 20.0));
    let shards = Shards {
        count: 2,
        run: &run_in_order,
    };
    for i in 0..30 {
        let (x, y) = row(i);
        let d = match i {
            0 => 0.0,
            12 | 13 => 50.0,
            _ => 1.0,
        };
        let a = OnlineModel::step(&mut whole, &x, &[Some(y)], d, 1.0);
        let b = split.step_sharded(&x, &[Some(y)], d, 1.0, &shards);
        assert_eq!(a.n_eff.to_bits(), b.n_eff.to_bits(), "row {i}");
    }
    split.flush(&shards);
    assert_eq!(
        whole.pair(0, 1).cov.to_bits(),
        split.pair(0, 1).cov.to_bits()
    );
    assert_eq!(
        rmp_serde::to_vec_named(&whole.state()).unwrap(),
        rmp_serde::to_vec_named(&split.state()).unwrap()
    );
}

/// The weight a read reports is that of the rows inside the window at the
/// read's clock, each aged to the newest learned row and none to the read
/// (the weight before the row, hard rule 8).
#[test]
fn a_read_reports_the_weight_inside_the_window_at_its_clock() {
    let (width, h) = (10.0, 6.0);
    let mut m = model(Some(width), h);
    let mut rows = Vec::new();
    for i in 0..30 {
        feed(&mut m, i, i as f64, if i == 0 { 0.0 } else { 1.0 });
        rows.push((i as f64, 1.0));
        for d in [0.0, 2.5, 7.5, 12.5] {
            let at = i as f64 + d;
            let want: f64 = rows
                .iter()
                .filter(|&&(t, _): &&(f64, f64)| at - t < width)
                .map(|&(t, w)| w * (-(i as f64 - t) / h).exp2())
                .sum();
            let got = m.predict(&[], d).n_eff;
            assert!(
                (got - want).abs() <= 1e-9 * want.max(1.0),
                "row {i} {d}: {got} {want}"
            );
        }
    }
}

/// Rows held for a sharded flush are learned before a window that empties
/// copies the pairs: the model is the one stepped whole.
#[test]
fn rows_held_for_a_flush_are_learned_before_the_window_empties() {
    let (mut whole, mut split) = (model(Some(5.0), 20.0), model(Some(5.0), 20.0));
    let shards = Shards {
        count: 2,
        run: &run_in_order,
    };
    for i in 0..6 {
        let (x, y) = row(i);
        let d = if i == 0 { 0.0 } else { 1.0 };
        OnlineModel::step(&mut whole, &x, &[Some(y)], d, 1.0);
        split.step_sharded(&x, &[Some(y)], d, 1.0, &shards);
    }
    assert!(split.held_rows() > 0);
    whole.settle_step(100.0);
    split.settle_step(100.0);
    assert_eq!(split.held_rows(), 0, "learned at the cut");
    for i in 6..9 {
        let (x, y) = row(i);
        let d = if i == 6 { 100.0 } else { 1.0 };
        OnlineModel::step(&mut whole, &x, &[Some(y)], d, 1.0);
        split.step_sharded(&x, &[Some(y)], d, 1.0, &shards);
    }
    split.flush(&shards);
    assert_eq!(
        rmp_serde::to_vec_named(&whole.state()).unwrap(),
        rmp_serde::to_vec_named(&split.state()).unwrap()
    );
}

/// Without a decay a window keeps each target's squared weights to their
/// last bits, and a row the target misses, or one of weight 0, leaves them
/// as they were: the Kish size is that of the rows with the target inside
/// the window.
#[test]
fn a_missed_or_weightless_row_leaves_the_windows_kish_size() {
    let width = 10.0;
    let mut m = model(Some(width), f64::INFINITY);
    let mut held: Vec<(f64, f64)> = Vec::new();
    for i in 0..40 {
        let (x, y) = row(i);
        let present = i % 4 != 2;
        // The first row is far heavier than the rest, so their squares are
        // carried in the low part of the sum it dominates.
        let w = match i {
            0 => 1e9,
            i if i % 5 == 3 => 0.0,
            i => 1.0 + (i % 2) as f64,
        };
        m.stamp_next(Stamp::from(i as f64));
        m.step(
            &x,
            &[present.then_some(y)],
            if i == 0 { 0.0 } else { 1.0 },
            w,
        );
        if present && w > 0.0 {
            held.push((i as f64, w));
        }
        let inside: Vec<f64> = held
            .iter()
            .filter(|&&(t, _)| i as f64 - t < width)
            .map(|&(_, w)| w)
            .collect();
        if inside.is_empty() {
            continue;
        }
        let (sum, sq) = (
            inside.iter().sum::<f64>(),
            inside.iter().map(|w| w * w).sum::<f64>(),
        );
        let want = sum * sum / sq;
        let got = m.target_kish(0);
        assert!((got - want).abs() <= 1e-9 * want, "row {i}: {got} {want}");
    }
}

/// The same with the pair work sharded and the ring kept every few rows.
#[test]
fn a_sharded_window_of_coarse_snapshots_that_empties_is_the_one_stepped_whole() {
    let mut c = cfg(Some(5.0), 20.0);
    c.max_rows_between_snapshots = Some(3);
    let (mut whole, mut split) = (Marginal::new(c.clone()).unwrap(), Marginal::new(c).unwrap());
    let shards = Shards {
        count: 2,
        run: &run_in_order,
    };
    for i in 0..30 {
        let (x, y) = row(i);
        let d = match i {
            0 => 0.0,
            12 | 13 | 20 => 50.0,
            _ => 1.0,
        };
        let a = OnlineModel::step(&mut whole, &x, &[Some(y)], d, 1.0);
        let b = split.step_sharded(&x, &[Some(y)], d, 1.0, &shards);
        assert_eq!(a.n_eff.to_bits(), b.n_eff.to_bits(), "row {i}");
    }
    split.flush(&shards);
    assert_eq!(
        rmp_serde::to_vec_named(&whole.state()).unwrap(),
        rmp_serde::to_vec_named(&split.state()).unwrap()
    );
}

/// The bytes the ring holds: a snapshot's for each row, and none without a
/// window.
#[test]
fn the_windows_bytes_are_its_snapshots() {
    let mut m = model(Some(1000.0), 20.0);
    feed(&mut m, 0, 0.0, 0.0);
    let one = m.window_bytes();
    assert!(one > 1);
    for i in 1..6 {
        feed(&mut m, i, i as f64, 1.0);
    }
    assert_eq!(m.window_bytes(), 6 * one);
    assert_eq!(model(None, 20.0).window_bytes(), 0);
}

/// A saved undecayed window keeps each target's squared weights' low parts,
/// its own and its snapshots', and loads; one whose low parts are of another
/// length, not finite, or beside none, is refused.
#[test]
fn a_saved_windows_low_parts_are_checked_each_alone() {
    let saved = || {
        let mut m = model(Some(100.0), f64::INFINITY);
        for i in 0..8 {
            feed(&mut m, i, i as f64, if i == 0 { 0.0 } else { 1.0 });
        }
        m
    };
    let m = saved();
    assert!(!m.qt_lo.is_empty());
    let refused = |m: &Marginal| Marginal::restore(&m.state()).is_err();
    assert!(!refused(&m), "a whole state loads");
    type Edit<'a> = (&'a str, &'a dyn Fn(&mut Marginal));
    let broken: [Edit; 2] = [
        ("another length", &|m| m.qt_lo.push(0.0)),
        ("not finite", &|m| m.qt_lo[0] = f64::NAN),
    ];
    for (what, edit) in broken {
        let mut m = saved();
        edit(&mut m);
        assert!(refused(&m), "{what}");
    }
}

/// Without a span of the clock a saved state holds no first stamp, no
/// refusal and no warning: any one of them is damage.
#[test]
fn a_saved_state_without_a_span_keeps_no_span_record() {
    let mut c = cfg(None, 20.0);
    c.bins = Some(Box::new(crate::BinCfg {
        n_bins: 4,
        edges: None,
        rule: crate::BinRule::Quantile,
        warm_rows: 100,
        stat: crate::BinStat::Mean,
        refit_rows: 0,
        mad_anchor: true,
        budget_mib: None,
        warm_clock: None,
        refit_clock: None,
    }));
    let saved = || {
        let mut m = Marginal::new(c.clone()).unwrap();
        for i in 0..5 {
            let (x, y) = row(i);
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        m
    };
    let refused = |m: &Marginal| Marginal::restore(&m.state()).is_err();
    assert!(!refused(&saved()));
    type Edit<'a> = (&'a str, &'a dyn Fn(&mut Binned));
    let broken: [Edit; 3] = [
        ("a first stamp", &|b| b.first = Some(Stamp::from(1.0))),
        ("a refusal", &|b| b.over = Some(1)),
        ("a warning", &|b| b.warned = true),
    ];
    for (what, edit) in broken {
        let mut m = saved();
        edit(m.bins.as_mut().unwrap());
        assert!(refused(&m), "{what}");
    }
}

/// Under a thinning budget, rows that left the window across a gap are gone
/// before the ring is thinned: the sharded window is the whole one.
#[test]
fn a_sharded_window_under_a_budget_is_the_one_stepped_whole() {
    let shards = Shards {
        count: 2,
        run: &run_in_order,
    };
    // A budget of `k` snapshots' bytes, against gaps that leave some or all
    // of the window behind.
    let one = {
        let mut m = model(Some(10.0), 20.0);
        feed(&mut m, 0, 0.0, 0.0);
        m.window_bytes() as f64 / (1024.0 * 1024.0)
    };
    for k in 3..13 {
        for gap in [3.0, 5.0, 7.0, 9.0] {
            let (mut whole, mut split) = (model(Some(10.0), 20.0), model(Some(10.0), 20.0));
            for m in [&mut whole, &mut split] {
                m.set_window_budget(Some(crate::WindowBudget::Thin(one * f64::from(k))));
            }
            for i in 0..60 {
                let (x, y) = row(i);
                let d = match i {
                    0 => 0.0,
                    i if i % 13 == 0 => gap,
                    _ => 1.0,
                };
                let a = OnlineModel::step(&mut whole, &x, &[Some(y)], d, 1.0);
                let b = split.step_sharded(&x, &[Some(y)], d, 1.0, &shards);
                assert_eq!(a.n_eff.to_bits(), b.n_eff.to_bits(), "{k} {gap} row {i}");
            }
            split.flush(&shards);
            assert_eq!(
                rmp_serde::to_vec_named(&whole.state()).unwrap(),
                rmp_serde::to_vec_named(&split.state()).unwrap(),
                "{k} {gap}"
            );
        }
    }
}
