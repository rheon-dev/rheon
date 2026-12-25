//! A windowed lasso's next snapshot is what its ring then counts for it, and
//! the most one can reach is what it takes once every target has its own Gram.

use super::*;
use crate::gaps::TargetGaps;
use crate::*;

const M: usize = 3;

fn lasso(h: f64, gaps: TargetGaps, window: Option<f64>) -> Lasso {
    let mut m = Lasso::new(LassoCfg {
        min_weight_holds_learning: false,
        n_features: 2,
        n_targets: M,
        fit_intercept: true,
        decay: Decay::Halflife(h),
        lasso_path: vec![0.1, 0.0],
        l1_ratio: 1.0,
        select_half_life: None,
        min_weight: 0.0,
        target_min_weight: Vec::new(),
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        window,
        window_every: None,
        max_rows_between_snapshots: None,
        max_iter: 100,
        tol: 1e-10,
        target_gaps: gaps,
        positive: false,
    })
    .unwrap();
    m.set_window_budget(Some(WindowBudget::Refuse(0.01)));
    m
}

/// Rows with every target, or one null at `gap`.
fn row(m: &mut Lasso, i: usize, gap: Option<usize>) {
    let t = i as f64;
    let y: Vec<Option<f64>> = (0..M)
        .map(|j| (gap != Some(j)).then_some(t + j as f64))
        .collect();
    m.step(&[t.sin(), t.cos()], &y, 1.0, 1.0);
}

const PARTS: WindowGrowth = WindowGrowth {
    parts: true,
    weighs: false,
};

#[test]
fn the_next_snapshot_is_what_the_ring_counts() {
    for h in [30.0, f64::INFINITY] {
        let mut m = lasso(h, TargetGaps::OwnRows, Some(1000.0));
        for i in 0..6 {
            let said = m.next_bytes();
            let before = m.window_bytes();
            row(&mut m, i, None);
            assert_eq!(m.window_bytes() - before, said as u64, "{h} row {i}");
        }
    }
}

/// With one Gram, the most a snapshot can reach is the size once every
/// target's null row has parted it: asked beforehand, and read afterwards.
#[test]
fn the_most_a_snapshot_reaches_is_that_of_a_gram_a_target() {
    for h in [30.0, f64::INFINITY] {
        let mut m = lasso(h, TargetGaps::OwnRows, Some(1000.0));
        for i in 0..3 {
            row(&mut m, i, None);
        }
        let one = m.next_bytes();
        let most = m.window_could_outgrow(1 << 40, PARTS).unwrap();
        for i in 0..M {
            row(&mut m, 3 + i, Some(i));
        }
        assert_eq!(most, m.next_bytes(), "{h}");
        assert!(most > one, "{h}");
    }
}

/// Nothing grows without a window, with no row that parts targets, under
/// pairwise gaps, or where the ring fits every snapshot at its largest.
#[test]
fn nothing_outgrows_where_no_gram_can_part() {
    let none = WindowGrowth {
        parts: false,
        weighs: false,
    };
    let mut plain = lasso(30.0, TargetGaps::OwnRows, None);
    let mut kept = lasso(30.0, TargetGaps::OwnRows, Some(1000.0));
    let mut pairs = lasso(30.0, TargetGaps::Pairwise, Some(1000.0));
    for i in 0..3 {
        row(&mut plain, i, None);
        row(&mut kept, i, None);
        row(&mut pairs, i, None);
    }
    assert_eq!(plain.window_could_outgrow(1 << 40, PARTS), None);
    assert_eq!(kept.window_could_outgrow(1 << 40, none), None);
    assert_eq!(pairs.window_could_outgrow(1 << 40, PARTS), None);
    assert_eq!(kept.window_could_outgrow(1, PARTS), None);
}
