//! The window's equality and the rebasing of its kept weights under a decay.

use super::*;
use crate::model::OnlineModel;
use crate::{Decay, KnnRegressor, KnnRegressorCfg};

fn ring(x: &[f64], y: &[f64], w: &[f64], stamp: &[f64]) -> Ring {
    Ring {
        x: x.iter().copied().collect(),
        y: y.iter().copied().collect(),
        w: w.iter().copied().collect(),
        stamp: stamp.iter().map(|&t| Stamp::from(t)).collect(),
    }
}

/// Two windows are equal where every row is the same to the bit, an absent
/// target (NaN) equal to itself.
#[test]
fn rings_are_equal_only_where_every_row_is_the_same() {
    let base = ring(&[1.0, 2.0], &[f64::NAN], &[0.5], &[3.0]);
    assert!(base == base.clone());
    let others = [
        ring(&[1.0, 2.5], &[f64::NAN], &[0.5], &[3.0]),
        ring(&[1.0, 2.0], &[4.0], &[0.5], &[3.0]),
        ring(&[1.0, 2.0], &[f64::NAN], &[0.25], &[3.0]),
        ring(&[1.0, 2.0], &[f64::NAN], &[0.5], &[4.0]),
        ring(&[1.0], &[f64::NAN], &[0.5], &[3.0]),
        ring(&[1.0, 2.0], &[f64::NAN, 1.0], &[0.5], &[3.0]),
        ring(&[1.0, 2.0], &[f64::NAN], &[], &[3.0]),
    ];
    for (i, o) in others.iter().enumerate() {
        assert!(base != *o, "{i}");
        assert!(*o != base, "{i}");
    }
    assert!(ring(&[0.0], &[], &[], &[]) != ring(&[-0.0], &[], &[], &[]));
}

/// Under a decay whose weights grow past `2^128` against the origin, the
/// window moves its origin and the weights stay the definition's: each row
/// `0.5^age` of its own.
#[test]
fn weights_stay_the_definitions_through_a_move_of_the_origin() {
    let mut m = KnnRegressor::new(KnnRegressorCfg {
        knn: crate::KnnCfg {
            n_features: 1,
            n_neighbors: 3,
            scale: Some(vec![1.0]),
            window_rows: Some(40),
            decay: Decay::Halflife(1.0),
            ..crate::KnnCfg::default()
        },
        n_targets: 1,
        aggregation: crate::KnnAggregation::Mean,
    })
    .unwrap();
    let mut rows: Vec<(f64, f64)> = Vec::new();
    for i in 0..400u32 {
        let x = f64::from(i % 7);
        let y = f64::from(i * 3 % 11);
        let got = m.step(&[x], &[Some(y)], 1.0, 1.0);
        let win = &rows[rows.len().saturating_sub(40)..];
        let n = rows.len();
        // Row `j` of `n` is `n - j` steps old before this row's own decay.
        let om: Vec<f64> = (n - win.len()..n)
            .map(|j| 0.5f64.powi((n - j - 1) as i32))
            .collect();
        let want_n: f64 = om.iter().sum();
        assert!((got.n_eff - want_n).abs() < 1e-12, "row {i}: {}", got.n_eff);
        if win.len() >= 3 {
            let mut order: Vec<usize> = (0..win.len()).collect();
            order.sort_by(|&a, &b| (win[a].0 - x).abs().total_cmp(&(win[b].0 - x).abs()));
            let (num, den) = order[..3]
                .iter()
                .fold((0.0, 0.0), |(n, d), &j| (n + om[j] * win[j].1, d + om[j]));
            let want = num / den;
            assert!(
                (got.pred[0] - want).abs() < 1e-9,
                "row {i}: {} {want}",
                got.pred[0]
            );
        }
        rows.push((x, y));
    }
}

fn two_targets(window_rows: usize, decay: Decay) -> KnnRegressor {
    KnnRegressor::new(KnnRegressorCfg {
        knn: crate::KnnCfg {
            n_features: 1,
            n_neighbors: 1,
            window_rows: Some(window_rows),
            decay,
            ..crate::KnnCfg::default()
        },
        n_targets: 2,
        aggregation: crate::KnnAggregation::Mean,
    })
    .unwrap()
}

/// Each target's weight is that of the window's rows it is present on, each
/// at its own weight decayed to now, as rows come and go.
#[test]
fn each_targets_weight_follows_its_rows_in_and_out() {
    for decay in [Decay::Halflife(f64::INFINITY), Decay::Halflife(2.0)] {
        let mut m = two_targets(3, decay);
        let mut rows: Vec<(bool, bool, f64)> = Vec::new();
        for i in 0..40u32 {
            let (a, b) = (i % 3 != 0, i % 5 > 2);
            let w = 1.0 + f64::from(i % 4);
            m.step(
                &[f64::from(i)],
                &[a.then_some(1.0), b.then_some(2.0)],
                1.0,
                w,
            );
            rows.push((a, b, w));
            let n = rows.len();
            let win = n.saturating_sub(3)..n;
            for j in 0..2 {
                let want: f64 = win
                    .clone()
                    .filter(|&r| if j == 0 { rows[r].0 } else { rows[r].1 })
                    .map(|r| rows[r].2 * decay.factor((n - 1 - r) as f64))
                    .sum();
                let got = m.target_weight(j);
                assert!(
                    (got - want).abs() < 1e-12,
                    "row {i}, target {j}: {got} {want}"
                );
                if want == 0.0 {
                    assert_eq!(got, 0.0);
                }
            }
        }
    }
}

/// A clock window drops the rows that have left as a row is learned, so the
/// state holds no more than the window reads.
#[test]
fn a_clock_window_lets_go_of_the_rows_that_have_left() {
    let cfg = KnnRegressorCfg {
        knn: crate::KnnCfg {
            n_features: 1,
            n_neighbors: 1,
            window_rows: None,
            window_clock: Some(3.0),
            ..crate::KnnCfg::default()
        },
        n_targets: 1,
        aggregation: crate::KnnAggregation::Mean,
    };
    let mut m = KnnRegressor::new(cfg.clone()).unwrap();
    for i in 0..20u32 {
        m.step(&[f64::from(i)], &[Some(0.0)], 1.0, 1.0);
        // Rows younger than 3 clock units: this one and the two before.
        assert_eq!(m.window_len(), (i as usize + 1).min(3), "row {i}");
        assert_eq!(
            m.bytes(),
            cfg.knn.fixed_bytes(1) + m.window_len() as u64 * cfg.knn.row_bytes(1)
        );
    }
}

/// The kept weights are scaled against an origin, moved only once they would
/// pass `2^128`: at a half-life of 1 and unit steps, first at the 129th row.
#[test]
fn the_origin_moves_only_once_a_kept_weight_passes_two_to_the_128th() {
    let cfg = crate::KnnCfg {
        n_features: 1,
        window_rows: Some(8),
        decay: Decay::Halflife(1.0),
        ..crate::KnnCfg::default()
    };
    let mut w = KnnWindow::new(1);
    for i in 1..=300u32 {
        let mut out = Step::default();
        w.step(&cfg, &[0.0], &[1.0], 1.0, 1.0, &mut out, |_, _, _, _| {});
        let want = match i {
            0..=128 => 0.0,
            129..=257 => 129.0,
            _ => 258.0,
        };
        assert_eq!(w.clock.origin, want, "row {i}");
    }
}

/// A read ahead of a clock window takes out each row that has left, each
/// target's weight by the rows it was present on.
#[test]
fn a_read_ahead_takes_each_departed_row_from_each_targets_weight() {
    let mut m = KnnRegressor::new(KnnRegressorCfg {
        knn: crate::KnnCfg {
            n_features: 1,
            n_neighbors: 1,
            window_rows: None,
            window_clock: Some(10.0),
            ..crate::KnnCfg::default()
        },
        n_targets: 2,
        aggregation: crate::KnnAggregation::Mean,
    })
    .unwrap();
    // Weights 1, 2, 4, ... so each row's share of a sum can be told apart.
    let present = [
        (true, false),
        (false, true),
        (true, true),
        (true, false),
        (false, true),
        (true, true),
    ];
    for (i, &(a, b)) in present.iter().enumerate() {
        m.stamp_next(Stamp::from((i + 1) as f64));
        m.step(
            &[i as f64],
            &[a.then_some(0.0), b.then_some(0.0)],
            1.0,
            f64::from(1u32 << i),
        );
    }
    // At 13, rows of times 1 to 3 are 10 or more old.
    m.stamp_next(Stamp::from(13.0));
    let mut got = Vec::new();
    m.target_n_eff_into(&mut got);
    assert_eq!(got, vec![8.0 + 32.0, 16.0 + 32.0]);
    assert_eq!(m.n_eff(), 8.0 + 16.0 + 32.0);
}

/// The scale of each feature over the rows from `from` on that count, at
/// their weights: the population standard deviation, 1 where every such row
/// holds one value or the spread is not above 0.
fn scales_by_definition(x: &[Vec<f64>], w: &[f64]) -> Vec<f64> {
    let rows: Vec<(&Vec<f64>, f64)> = x
        .iter()
        .zip(w)
        .filter(|(_, w)| **w >= f64::MIN_POSITIVE)
        .map(|(x, &w)| (x, w))
        .collect();
    let top = rows.iter().map(|r| r.1).fold(0.0, f64::max);
    let sw: f64 = rows.iter().map(|r| r.1 / top).sum();
    (0..x[0].len())
        .map(|j| {
            if rows.iter().all(|r| r.0[j] == rows[0].0[j]) {
                return 1.0;
            }
            let m = rows.iter().map(|r| r.1 / top * r.0[j]).sum::<f64>() / sw;
            let v = rows
                .iter()
                .map(|r| r.1 / top * (r.0[j] - m).powi(2))
                .sum::<f64>()
                / sw;
            if v > 0.0 { v.sqrt() } else { 1.0 }
        })
        .collect()
}

fn scales_of(x: &[Vec<f64>], w: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let p = x[0].len();
    let cfg = crate::KnnCfg {
        n_features: p,
        window_rows: Some(x.len()),
        ..crate::KnnCfg::default()
    };
    let mut win = KnnWindow::new(1);
    win.ring = ring(&x.concat(), &vec![0.0; x.len()], w, &[]);
    win.ring.x.make_contiguous();
    win.ring.w.make_contiguous();
    with_scratch(|s| {
        win.scale(&cfg, 0, s);
        (s.s.clone(), s.inv.clone())
    })
}

/// Ten features, past the eight summed side by side, with a first row of
/// weight 0 (which counts in no sum), a constant column, a column whose
/// differences square to nothing, and weights of any size.
#[test]
fn the_window_scale_is_each_features_weighted_spread() {
    for unit in [1.0, 1e200, 1e-200] {
        let mut x: Vec<Vec<f64>> = (0..7u32)
            .map(|i| {
                (0..10u32)
                    .map(|j| match j {
                        3 => 0.1,
                        7 => f64::from(1 + i % 2) * 1e-200,
                        _ => f64::from((i * 5 + j * 3) % 11) / 7.0,
                    })
                    .collect()
            })
            .collect();
        let mut w: Vec<f64> = (0..7).map(|i| unit * (0.1 + 0.1 * f64::from(i))).collect();
        w[0] = 0.0;
        // The dead first row differs where the live rows agree.
        x[0][3] = 5.0;
        let want = scales_by_definition(&x, &w);
        let (got, inv) = scales_of(&x, &w);
        assert_eq!(got[3], 1.0, "a constant column");
        assert_eq!(got[7], 1.0, "a spread that squares to 0");
        for (j, (g, e)) in got.iter().zip(&want).enumerate() {
            assert!((g / e - 1.0).abs() < 1e-12, "{unit:e} feature {j}: {g} {e}");
            assert_eq!(inv[j], 1.0 / g);
        }
    }
}

/// A read ahead or a trim that empties a window leaves its weight at 0
/// exactly, not at what subtracting the rows' weights leaves.
#[test]
fn an_emptied_window_weighs_exactly_nothing() {
    let cfg = KnnRegressorCfg {
        knn: crate::KnnCfg {
            n_features: 1,
            n_neighbors: 1,
            window_rows: None,
            window_clock: Some(5.0),
            ..crate::KnnCfg::default()
        },
        n_targets: 1,
        aggregation: crate::KnnAggregation::Mean,
    };
    let mut m = KnnRegressor::new(cfg).unwrap();
    for (i, w) in [0.1, 0.2, 0.3].into_iter().enumerate() {
        m.stamp_next(Stamp::from((i + 1) as f64));
        m.step(&[0.0], &[Some(1.0)], 1.0, w);
    }
    let ahead = m.predict_at(&[0.0], 1.0, Stamp::from(100.0));
    assert_eq!(ahead.n_eff, 0.0);
    m.stamp_next(Stamp::from(100.0));
    let learned = m.step(&[0.0], &[Some(1.0)], 1.0, 0.5);
    assert_eq!(learned.n_eff, 0.0, "the rows left before the read");
}

/// The smallest normal weight is a row.
#[test]
fn the_smallest_normal_weight_is_a_row() {
    let mut m = two_targets(4, Decay::Halflife(f64::INFINITY));
    m.step(&[0.0], &[Some(1.0), None], 1.0, f64::MIN_POSITIVE / 2.0);
    assert_eq!(m.window_len(), 0);
    m.step(&[0.0], &[Some(1.0), None], 1.0, f64::MIN_POSITIVE);
    assert_eq!(m.window_len(), 1);
}

/// A clock window at its cap takes a row where the rows that leave at its
/// stamp make room for it.
#[test]
fn a_full_clock_window_takes_a_row_that_a_departing_one_makes_room_for() {
    let mut cfg = KnnRegressorCfg {
        knn: crate::KnnCfg {
            n_features: 1,
            n_neighbors: 1,
            window_rows: None,
            window_clock: Some(3.0),
            ..crate::KnnCfg::default()
        },
        n_targets: 1,
        aggregation: crate::KnnAggregation::Mean,
    };
    let (fixed, row) = (cfg.knn.fixed_bytes(1), cfg.knn.row_bytes(1));
    cfg.knn.max_state_bytes = Some(fixed + 3 * row);
    let mut m = KnnRegressor::new(cfg).unwrap();
    for i in 1..=20u32 {
        m.stamp_next(Stamp::from(f64::from(i)));
        m.step(&[0.0], &[Some(1.0)], 1.0, 1.0);
        assert_eq!(m.state_over_cap(), None, "row {i}");
        assert_eq!(m.window_len(), i.min(3) as usize, "row {i}");
    }
}

/// A row whose kept weight has fallen to 0 is no neighbor; the smallest
/// normal weight is.
#[test]
fn a_row_of_no_weight_is_no_neighbor() {
    let cfg = crate::KnnCfg {
        n_features: 1,
        n_neighbors: 1,
        scale: Some(vec![1.0]),
        window_rows: Some(4),
        ..crate::KnnCfg::default()
    };
    let mut win = KnnWindow::new(1);
    win.ring = ring(
        &[0.0, 1.0, 2.0],
        &[0.0, 0.0, 0.0],
        &[0.0, f64::MIN_POSITIVE, 1.0],
        &[],
    );
    win.ring.x.make_contiguous();
    with_scratch(|s| {
        win.search(&cfg, &[0.0], 0, s);
        assert!(s.dist[0].is_nan());
        assert_eq!(&s.dist[1..], &[1.0, 4.0]);
    });
}

/// Neighbors' weights are taken relative to the largest, so weights of any
/// size estimate the same mean.
#[test]
fn weights_of_any_size_estimate_the_same_mean() {
    for unit in [1.0, 1e99, 1e-300] {
        let mut m = KnnRegressor::new(KnnRegressorCfg {
            knn: crate::KnnCfg {
                n_features: 1,
                n_neighbors: 2,
                window_rows: Some(4),
                ..crate::KnnCfg::default()
            },
            n_targets: 1,
            aggregation: crate::KnnAggregation::Mean,
        })
        .unwrap();
        m.step(&[0.0], &[Some(1.0)], 1.0, unit);
        m.step(&[0.0], &[Some(4.0)], 1.0, 2.0 * unit);
        let p = m.predict(&[0.0], 1.0);
        assert!((p.pred[0] - 3.0).abs() < 1e-14, "{unit:e}: {:?}", p.pred);
    }
}

/// A neighbor at distance 0 whose weight is nothing beside the others' leaves
/// no weight to divide by: the target is not identified, rather than 0 / 0.
#[test]
fn a_nearest_row_of_no_weight_beside_the_others_is_not_identified() {
    let mut m = KnnRegressor::new(KnnRegressorCfg {
        knn: crate::KnnCfg {
            n_features: 1,
            n_neighbors: 2,
            scale: Some(vec![1.0]),
            weights: crate::KnnWeights::Distance,
            window_rows: Some(4),
            ..crate::KnnCfg::default()
        },
        n_targets: 1,
        aggregation: crate::KnnAggregation::Mean,
    })
    .unwrap();
    m.step(&[0.0], &[Some(1.0)], 1.0, 1e-300);
    m.step(&[5.0], &[Some(4.0)], 1.0, 1e100);
    let p = m.predict(&[0.0], 1.0);
    assert!(p.pred[0].is_nan());
    assert_eq!(p.withheld, crate::model::Reason::NotIdentified);
}

/// A restored window's weights are finite and at least 0.
#[test]
fn a_restored_weight_that_is_negative_or_infinite_is_refused() {
    let cfg = crate::KnnCfg {
        n_features: 1,
        window_rows: Some(4),
        ..crate::KnnCfg::default()
    };
    let base = || {
        let mut win = KnnWindow::new(1);
        win.ring = ring(&[1.0], &[2.0], &[0.5], &[]);
        win.w_sum = 0.5;
        win.target_w = vec![0.5];
        win
    };
    assert!(base().restore_shape(&cfg, 1));
    for bad in [-1.0, f64::INFINITY, f64::NAN] {
        let mut w = base();
        w.w_sum = bad;
        assert!(!w.restore_shape(&cfg, 1), "w_sum {bad}");
        let mut w = base();
        w.target_w[0] = bad;
        assert!(!w.restore_shape(&cfg, 1), "target_w {bad}");
        let mut w = base();
        w.ring.w[0] = bad;
        assert!(!w.restore_shape(&cfg, 1), "ring w {bad}");
    }
}

/// A row-counted k-NN window stamped with feature times keeps the `window_rows`
/// newest-stamped rows: a late older row drops without evicting a newer row in
/// a full window, inserts in feature-stamp order when not full or newer than
/// the oldest, preserves feature-stamp tie-breaking, and round-trips its
/// stamps through save/restore.
#[test]
fn stamped_window_rows_orders_evicts_and_tiebreaks_by_feature_stamp() {
    let make_reg = |window_rows: usize, n_neighbors: usize| {
        KnnRegressor::new(KnnRegressorCfg {
            knn: crate::KnnCfg {
                n_features: 1,
                n_neighbors,
                scale: Some(vec![1.0]),
                window_rows: Some(window_rows),
                ..crate::KnnCfg::default()
            },
            n_targets: 1,
            aggregation: crate::KnnAggregation::Mean,
        })
        .unwrap()
    };

    // Bug 2a reproduction: window_rows = 1. Row A (t=5, y=10), Row C (t=14, y=30),
    // then late-maturing Row B (t=6, y=20) must NOT evict Row C.
    let mut m1 = make_reg(1, 1);
    m1.stamp_next(Stamp::from(5.0));
    m1.step(&[0.0], &[Some(10.0)], 0.0, 1.0);
    m1.stamp_next(Stamp::from(14.0));
    m1.step(&[0.0], &[Some(30.0)], 9.0, 1.0);
    m1.stamp_next(Stamp::from(6.0));
    m1.step(&[0.0], &[Some(20.0)], 0.0, 1.0);
    let p = m1.predict(&[0.0], 1.0);
    assert_eq!(p.pred[0], 30.0);
    assert!((p.n_eff - 1.0).abs() < 1e-12);
    // Round-trip save/restore preserves stamped row window.
    let restored = KnnRegressor::restore(&m1.state()).unwrap();
    assert_eq!(restored.predict(&[0.0], 1.0).pred[0], 30.0);

    // Non-full window (cap = 2) admits an older row at position 0, and once full
    // a newer-than-oldest middle row inserts in stamp order and evicts the oldest.
    // Tie-breaking at equal distance prefers the newest feature stamp (highest index).
    let mut m2 = make_reg(2, 1);
    m2.stamp_next(Stamp::from(10.0));
    m2.step(&[0.0], &[Some(100.0)], 0.0, 1.0);
    // Not full yet (len=1 < cap=2): older t=4 is inserted at index 0.
    m2.stamp_next(Stamp::from(4.0));
    m2.step(&[0.0], &[Some(40.0)], 0.0, 1.0);
    // Equal distance: earlier feature stamp t=4 (y=40, index 0) comes before t=10 (y=100, index 1).
    assert_eq!(m2.predict(&[0.0], 1.0).pred[0], 40.0);
    // Middle stamp t=7 inserts between 4 and 10, evicting oldest t=4 (leaving [7, 10]).
    m2.stamp_next(Stamp::from(7.0));
    m2.step(&[2.0], &[Some(70.0)], 0.0, 1.0);
    // Query at x=2 finds t=7 (y=70); older t=3 arrives to full window -> dropped.
    assert_eq!(m2.predict(&[2.0], 1.0).pred[0], 70.0);
    m2.stamp_next(Stamp::from(3.0));
    m2.step(&[2.0], &[Some(999.0)], 0.0, 1.0);
    assert_eq!(m2.predict(&[2.0], 1.0).pred[0], 70.0);
    assert_eq!(m2.predict(&[0.0], 1.0).pred[0], 100.0);

    // Same for KnnClassifier with window_rows = 1.
    let mut clf = crate::KnnClassifier::new(crate::KnnClassifierCfg {
        knn: crate::KnnCfg {
            n_features: 1,
            n_neighbors: 1,
            scale: Some(vec![1.0]),
            window_rows: Some(1),
            ..crate::KnnCfg::default()
        },
        n_classes: 3,
    })
    .unwrap();
    clf.stamp_next(Stamp::from(5.0));
    clf.step(&[0.0], &[Some(0.0)], 0.0, 1.0);
    clf.stamp_next(Stamp::from(14.0));
    clf.step(&[0.0], &[Some(2.0)], 9.0, 1.0);
    clf.stamp_next(Stamp::from(6.0));
    clf.step(&[0.0], &[Some(1.0)], 0.0, 1.0);
    let pc = clf.predict(&[0.0], 1.0);
    assert_eq!(pc.pred, vec![2.0, 0.0, 0.0, 1.0]);

    // Unstamped `window_rows` leaves `ring.stamp` empty across steps.
    let cfg = crate::KnnCfg {
        n_features: 1,
        n_neighbors: 1,
        scale: Some(vec![1.0]),
        window_rows: Some(3),
        ..crate::KnnCfg::default()
    };
    let mut unstamped = KnnWindow::new(1);
    let mut out = crate::Step::default();
    unstamped.step(&cfg, &[0.0], &[1.0], 1.0, 1.0, &mut out, |_, _, _, _| {});
    unstamped.step(&cfg, &[1.0], &[2.0], 1.0, 1.0, &mut out, |_, _, _, _| {});
    assert!(unstamped.ring.stamp.is_empty());
    assert_eq!(unstamped.ring.w.len(), 2);
}

/// Under a clock window, an out-of-order late stamp must not move `last_stamp`
/// backwards, so a subsequent `predict(d_clock)` advances from the frontier
/// and expires the late row rather than resurrecting it (regressor & classifier).
#[test]
fn clock_window_late_stamp_preserves_last_stamp_and_predict_expiry() {
    let mut reg = KnnRegressor::new(KnnRegressorCfg {
        knn: crate::KnnCfg {
            n_features: 1,
            n_neighbors: 1,
            scale: Some(vec![1.0]),
            window_rows: None,
            window_clock: Some(10.0),
            closed: crate::WindowClosed::Right,
            ..crate::KnnCfg::default()
        },
        n_targets: 1,
        aggregation: crate::KnnAggregation::Mean,
    })
    .unwrap();
    reg.stamp_next(Stamp::from(14.0));
    reg.step(&[10.0], &[Some(30.0)], 0.0, 1.0);
    assert_eq!(reg.last_stamp(), Some(Stamp::from(14.0)));
    reg.stamp_next(Stamp::from(6.0));
    reg.step(&[0.0], &[Some(20.0)], 0.0, 1.0);
    // Frontier must stay at 14.0, NOT regress to 6.0.
    assert_eq!(reg.last_stamp(), Some(Stamp::from(14.0)));
    // At t = 14 + 2 = 16, window is (6, 16]: row at t=6 has expired, only t=14 (y=30) remains.
    let pr = reg.predict(&[0.0], 2.0);
    assert_eq!(pr.pred[0], 30.0);
    assert!((pr.n_eff - 1.0).abs() < 1e-12);

    let mut clf = crate::KnnClassifier::new(crate::KnnClassifierCfg {
        knn: crate::KnnCfg {
            n_features: 1,
            n_neighbors: 1,
            scale: Some(vec![1.0]),
            window_rows: None,
            window_clock: Some(10.0),
            closed: crate::WindowClosed::Right,
            ..crate::KnnCfg::default()
        },
        n_classes: 2,
    })
    .unwrap();
    clf.stamp_next(Stamp::from(14.0));
    clf.step(&[10.0], &[Some(1.0)], 0.0, 1.0);
    clf.stamp_next(Stamp::from(6.0));
    clf.step(&[0.0], &[Some(0.0)], 0.0, 1.0);
    assert_eq!(clf.last_stamp(), Some(Stamp::from(14.0)));
    let pc = clf.predict(&[0.0], 2.0);
    assert_eq!(pc.pred, vec![1.0, 0.0, 1.0]);
    assert!((pc.n_eff - 1.0).abs() < 1e-12);
}

/// `restore_shape` accepts stamped or unstamped `window_rows`, refuses
/// mismatched stamp lengths under both `window_rows` and `window_clock`, and
/// checks `y.len() == n * t` with non-square `(n, t)`.
#[test]
fn restore_shape_validates_stamp_and_target_lengths() {
    let row_cfg = crate::KnnCfg {
        n_features: 1,
        window_rows: Some(4),
        ..crate::KnnCfg::default()
    };
    let clk_cfg = crate::KnnCfg {
        n_features: 1,
        window_rows: None,
        window_clock: Some(10.0),
        ..crate::KnnCfg::default()
    };
    let make = |n_y: usize, stamps: &[f64]| {
        let mut win = KnnWindow::new(2);
        // n = 3 rows, t = 2 targets (3*2 = 6 != 3+2 = 5 != 3/2 = 1).
        win.ring = ring(&[1.0, 2.0, 3.0], &vec![0.5; n_y], &[1.0, 1.0, 1.0], stamps);
        win.w_sum = 3.0;
        win.target_w = vec![3.0, 3.0];
        win
    };
    // Stamped and unstamped window_rows both valid.
    assert!(make(6, &[]).restore_shape(&row_cfg, 2));
    assert!(make(6, &[1.0, 2.0, 3.0]).restore_shape(&row_cfg, 2));
    // Partial stamp vec is refused under window_rows.
    assert!(!make(6, &[1.0]).restore_shape(&row_cfg, 2));
    // Clock window requires full stamp vec; empty or partial is refused.
    assert!(make(6, &[1.0, 2.0, 3.0]).restore_shape(&clk_cfg, 2));
    assert!(!make(6, &[]).restore_shape(&clk_cfg, 2));
    assert!(!make(6, &[1.0]).restore_shape(&clk_cfg, 2));
    // Wrong y length (n + t = 5, n / t = 1) is refused.
    assert!(!make(5, &[1.0, 2.0, 3.0]).restore_shape(&row_cfg, 2));
    assert!(!make(1, &[1.0, 2.0, 3.0]).restore_shape(&row_cfg, 2));
}
