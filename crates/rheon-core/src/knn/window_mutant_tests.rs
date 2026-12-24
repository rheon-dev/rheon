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
