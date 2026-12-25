//! The held deviations of a Huber refit that waits (their trees, their
//! shape, their weights and their median), what the scales hold of a row,
//! the refit's sums, a cell no weight reaches, and the budget's refusal.

use super::*;

/// Two targets, three rows: decays, and one deviation the sketch did not
/// take.
fn hold() -> HeldDevs {
    let mut h = HeldDevs::new(2);
    for (w, lam, e) in [
        (1.0, 1.0, [3.0, 0.5]),
        (2.0, 0.5, [NOT_TAKEN, 1.5]),
        (4.0, 0.25, [5.0, 2.5]),
    ] {
        h.w.push(w);
        h.lam.push(lam);
        h.e.extend(e);
        h.median.decay(lam);
        for (t, e) in e.into_iter().enumerate() {
            h.median.insert(t, e, w);
        }
    }
    h
}

fn read_back(h: &HeldDevs) -> HeldDevs {
    HeldDevs::from(HeldDevsFile {
        w: h.w.clone(),
        lam: h.lam.clone(),
        e: h.e.clone(),
        pending: h.pending,
    })
}

#[test]
fn a_hold_read_back_has_the_trees_of_the_rows() {
    let live = hold();
    let read = read_back(&live);
    for t in 0..2 {
        assert!(live.scale(t).is_some());
        assert_eq!(read.scale(t), live.scale(t), "target {t}");
    }
    // A hold its check refuses has no tree, and an empty one reads.
    let mut bad = hold();
    bad.w[1] = -1.0;
    assert_eq!(read_back(&bad).scale(0), None);
    assert!(read_back(&HeldDevs::new(2)).w.is_empty());
}

#[test]
fn a_hold_no_stream_writes_has_the_wrong_shape() {
    assert!(hold().has_shape(2));
    let damaged = |edit: fn(&mut HeldDevs)| {
        let mut h = hold();
        edit(&mut h);
        !h.has_shape(2)
    };
    assert!(damaged(|h| h.lam.push(1.0)));
    assert!(damaged(|h| h.e.push(1.0)));
    assert!(damaged(|h| h.w[0] = 0.0));
    assert!(damaged(|h| h.w[0] = f64::INFINITY));
    assert!(damaged(|h| h.lam[0] = 1.5));
    assert!(damaged(|h| h.pending = 1.5));
    assert!(damaged(|h| h.e[0] = -2.0));
    assert!(damaged(|h| h.e[0] = f64::INFINITY));
}

#[test]
fn a_held_row_weighs_its_weight_decayed_to_the_last() {
    let h = hold();
    assert_eq!(h.weights(0, 2), [0.125, 0.0, 4.0]);
    assert_eq!(h.weights(1, 2), [0.125, 0.5, 4.0]);
    assert_eq!(h.devs(0, 2), [3.0, NOT_TAKEN, 5.0]);
    assert_eq!(h.devs(1, 2), [0.5, 1.5, 2.5]);
}

/// A median deviation of 0 is no scale.
#[test]
fn a_hold_of_zero_deviations_has_no_scale() {
    let mut h = HeldDevs::new(1);
    for e in [0.0, 0.0, 1.0] {
        h.median.insert(0, e, 1.0);
    }
    assert_eq!(h.scale(0), None);
    h.median.insert(0, 4.0, 5.0);
    assert_eq!(h.scale(0), Some(4.0 / crate::robust::NORMAL_Q3));
}

/// While the deviations are held, each row's goes in its own target's slot.
#[test]
fn a_held_row_takes_each_targets_deviation() {
    let mut s = BinScales::new(1.345, false, 2);
    s.held = Some(Box::new(HeldDevs::new(2)));
    s.begin_row(1.0);
    for (t, y) in [(0, 10.0), (1, 20.0)] {
        s.learn(t, y, 1.0, 1.0, Judge::NONE);
    }
    s.begin_row(1.0);
    for (t, y) in [(0, 13.0), (1, 27.0)] {
        let j = s.judge(t);
        s.learn(t, y, 1.0, 1.0, j);
    }
    let h = s.held.as_deref().unwrap();
    assert_eq!(h.e, [NOT_TAKEN, NOT_TAKEN, 3.0, 7.0]);
    // A row of weight 0, and a deviation past the doubles, are not taken.
    for (y, w) in [(1.0, 0.0), (f64::MAX, 1.0)] {
        s.m[0] = -f64::MAX;
        s.begin_row(w);
        let j = s.judge(0);
        s.learn(0, y, w, w, j);
        let h = s.held.as_deref().unwrap();
        assert_eq!(h.e[h.e.len() - 2], NOT_TAKEN, "y {y} w {w}");
    }
}

/// A bin whose weight inside the cut underflows to nothing takes no step:
/// its location holds.
#[test]
fn a_cell_no_weight_reaches_holds_its_location() {
    let (mut w, mut om, mut mean, mut m2, mut lo) = ([0.0], [0.0], [0.0], [0.0], [0.0]);
    let j = Judge {
        cut: 1e-300,
        m: 0.0,
        m_lo: 0.0,
        has: true,
    };
    for _ in 0..2 {
        update_cells_huber(
            1.0,
            1e300,
            j,
            &[0],
            HuberCells {
                w: &mut w,
                om: &mut om,
                mean: &mut mean,
                m2: &mut m2,
                mean_lo: &mut lo,
            },
        );
    }
    assert_eq!((w, om, mean, m2), ([2.0], [0.0], [1e-300], [0.0]));
}

/// The refit's weight inside the cut, per target and per bin, and its second
/// moments, are those of the held rows at their weights decayed to now in
/// the cells' units.
#[test]
fn a_refit_sums_the_held_rows_at_their_decayed_weights() {
    let delta = 1.345;
    let stat = BinStat::Huber { delta };
    let mut b = MarginalBins::new_with(1, 1, vec![vec![0.0]], stat).unwrap();
    let rows: Vec<HeldRow> = [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        .iter()
        .enumerate()
        .map(|(i, &x)| HeldRow {
            x: vec![x],
            y: vec![Some(if i == 6 { 100.0 } else { 2.0 * x + 0.3 * x * x })],
            lam: if i == 0 { 1.0 } else { 0.5 },
            w: 1.0 + i as f64,
        })
        .collect();
    for r in &rows {
        b.update_row(&r.x, &r.y, r.w);
    }
    b.scale = 0.25;
    b.refit(&rows);
    let n = rows.len();
    let units: Vec<f64> = (0..n)
        .map(|i| rows[i].w * 0.5f64.powi((n - 1 - i) as i32) / 0.25)
        .collect();
    let sc = b.scales.as_deref().unwrap();
    let cut = delta * crate::robust::mad_scale(&sc.mad[0]).unwrap();
    let weigh = |e: f64| if e.abs() > cut { cut / e.abs() } else { 1.0 };
    let y = |i: usize| rows[i].y[0].unwrap();
    let near = |a: f64, w: f64| assert!((a - w).abs() <= 1e-12 * w.abs(), "{a} {w}");
    near(
        sc.w[0],
        (0..n).map(|i| units[i] * weigh(y(i) - sc.m[0])).sum(),
    );
    for bin in 0..2 {
        let at: Vec<usize> = (0..n)
            .filter(|&i| usize::from(rows[i].x[0] >= 0.0) == bin)
            .collect();
        let loc = b.mean[bin];
        near(
            b.om[bin],
            at.iter().map(|&i| units[i] * weigh(y(i) - loc)).sum(),
        );
        near(
            b.m2[bin],
            at.iter()
                .map(|&i| units[i] * (y(i) - loc).abs().min(cut).powi(2))
                .sum(),
        );
    }
}

/// A budget that is no bound is refused for that alone.
#[test]
fn a_budget_of_nothing_is_refused_once() {
    let e = BinCfg {
        n_bins: 4,
        edges: Some(vec![vec![0.0]]),
        rule: BinRule::Quantile,
        warm_rows: 0,
        stat: BinStat::Mean,
        refit_rows: 0,
        mad_anchor: false,
        budget_mib: Some(0.0),
        warm_clock: None,
        refit_clock: None,
    }
    .validate(1, 1)
    .unwrap_err();
    assert!(e.contains("bin_budget must be above 0"), "{e}");
    assert!(!e.contains("over the bin_budget"), "{e}");
}
