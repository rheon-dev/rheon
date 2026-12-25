//! What a clock window holds when rows are learned late and there is more than
//! one target: each target's fit is the isotonic regression of its own rows in
//! the window, worked out from them by the min-max formula.

use super::*;
use crate::model::OnlineModel;
use crate::{Stamp, State};

const SPAN: f64 = 12.0;

fn cfg() -> IsotonicCfg {
    IsotonicCfg {
        n_targets: 2,
        increasing: true,
        y_min: None,
        y_max: None,
        out_of_bounds: OutOfBounds::Clip,
        min_weight: 0.0,
        window_rows: None,
        window_clock: Some(SPAN),
        closed: WindowClosed::Right,
        decay: Decay::Halflife(f64::INFINITY),
        max_state_bytes: None,
    }
}

/// The increasing isotonic regression of `rows` (`x`, `y`, weight) read at
/// `x`. At the `k`-th distinct `x` it is the largest, over `i <= k`, of the
/// smallest, over `l >= k`, of the weighted mean of the rows from the `i`-th
/// distinct `x` to the `l`-th; linear between, the end values past the ends.
fn by_definition(rows: &[(f64, f64, f64)], x: f64) -> f64 {
    let mut xs: Vec<f64> = rows.iter().map(|r| r.0).collect();
    xs.sort_by(f64::total_cmp);
    xs.dedup();
    if xs.is_empty() {
        return f64::NAN;
    }
    let mean = |i: usize, l: usize| {
        let (s, w) = rows
            .iter()
            .filter(|r| r.0 >= xs[i] && r.0 <= xs[l])
            .fold((0.0, 0.0), |(s, w), r| (s + r.1 * r.2, w + r.2));
        s / w
    };
    let fit: Vec<f64> = (0..xs.len())
        .map(|k| {
            (0..=k)
                .map(|i| {
                    (k..xs.len())
                        .map(|l| mean(i, l))
                        .fold(f64::INFINITY, f64::min)
                })
                .fold(f64::NEG_INFINITY, f64::max)
        })
        .collect();
    let at = xs.partition_point(|&p| p < x);
    if at == 0 {
        return fit[0];
    }
    if at == xs.len() {
        return fit[at - 1];
    }
    let (x0, x1) = (xs[at - 1], xs[at]);
    fit[at - 1] + (fit[at] - fit[at - 1]) * (x - x0) / (x1 - x0)
}

/// A row: its `x`, its two targets and its weight. Few values of each, so rows
/// tie, and the second target is absent from every fourth row.
fn row(i: usize) -> (f64, [Option<f64>; 2], f64) {
    let x = (i * 7 % 3) as f64;
    let first = Some((i * 5 % 3) as f64 + x);
    let second = (i % 4 != 1).then_some((i / 2 % 2) as f64 + x);
    (x, [first, second], 1.0 + (i % 5) as f64)
}

/// The state as 2.2.0 wrote its schema.
fn of_2_2_0(m: &Isotonic) -> State {
    State {
        schema_version: 75,
        ..m.state()
    }
}

/// The state a model saves, as bytes: an absent target is a NaN in the ring,
/// which `==` calls unequal to itself.
fn bytes(m: &Isotonic) -> Vec<u8> {
    rmp_serde::to_vec(m).unwrap()
}

/// A target's two neighbouring rows that are equal in `x` and `y` and not in
/// weight.
fn tied(t: &Target) -> Option<usize> {
    (1..t.x.len()).find(|&j| (t.x[j - 1], t.v[j - 1]) == (t.x[j], t.v[j]) && t.w[j - 1] != t.w[j])
}

#[test]
fn two_targets_learned_late_each_hold_their_own_rows() {
    let mut m = Isotonic::new(cfg()).unwrap();
    // `(stamp, row)`, in stamp order: every fifth row comes four late.
    let mut window: Vec<(f64, usize)> = vec![];
    let mut mended = [0, 0];
    for i in 0..300 {
        let late = i % 5 == 0 && i > 5;
        let t = if late { i as f64 - 4.5 } else { i as f64 };
        let (x, y, w) = row(i);
        m.stamp_next(Stamp::from(t));
        let step = m.step(&[x], &y, if late { 0.0 } else { 1.0 }, w);
        if !late {
            window.retain(|h| t - h.0 < SPAN);
            for j in 0..2 {
                let held: Vec<(f64, f64, f64)> = window
                    .iter()
                    .filter_map(|&(_, i)| {
                        let (x, y, w) = row(i);
                        y[j].map(|y| (x, y, w))
                    })
                    .collect();
                let want = by_definition(&held, x);
                let got = step.pred[j];
                assert!(
                    (got - want).abs() <= 1e-12 || (got.is_nan() && want.is_nan()),
                    "row {i} target {j}: {got} against {want}"
                );
            }
        }
        let at = window.partition_point(|h| h.0 <= t);
        window.insert(at, (t, i));
        let back = Isotonic::restore(&m.state()).unwrap();
        assert_eq!(bytes(&back), bytes(&m), "row {i}");
        // 2.2.0's file had equal rows' weights out of the ring's order: each
        // target takes its own from the ring.
        for (j, seen) in mended.iter_mut().enumerate() {
            if let Some(k) = tied(&m.targets[j]) {
                let mut old = m.clone();
                old.targets[j].w.swap(k - 1, k);
                let back = Isotonic::restore(&of_2_2_0(&old)).unwrap();
                assert_eq!(bytes(&back), bytes(&m), "row {i}");
                *seen += 1;
            }
        }
    }
    assert!(mended[0] > 20 && mended[1] > 20, "{mended:?}");
}

/// A 2.2.0 state whose ring is short, in its weights or in its targets, is
/// refused.
#[test]
fn a_ring_of_the_wrong_length_is_refused() {
    let mut m = Isotonic::new(cfg()).unwrap();
    for i in 0..5 {
        let (x, y, w) = row(i);
        m.stamp_next(Stamp::from(i as f64));
        m.step(&[x], &y, 1.0, w);
    }
    assert!(Isotonic::restore(&of_2_2_0(&m)).is_ok());
    let mut short = m.clone();
    short.ring.as_mut().unwrap().w.pop_back();
    assert!(Isotonic::restore(&of_2_2_0(&short)).is_err());
    let mut short = m.clone();
    short.ring.as_mut().unwrap().y.pop_back();
    assert!(Isotonic::restore(&of_2_2_0(&short)).is_err());
}
