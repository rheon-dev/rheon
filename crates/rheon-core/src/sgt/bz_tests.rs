//! The splits, the leaves, the attempts and the state's checks, each held to the
//! module docs' definitions, computed here from the rows.

use super::*;

/// One row at a leaf: the feature, the gradient, the Hessian and the weight.
#[derive(Debug, Clone, Copy)]
struct Row {
    x: f64,
    g: f64,
    h: f64,
    w: f64,
}

fn row(x: f64, g: f64) -> Row {
    Row {
        x,
        g,
        h: 1.0,
        w: 1.0,
    }
}

/// The moments of rows by their definitions, as plain sums.
fn moments(rows: &[Row]) -> GradHessStats {
    let w: f64 = rows.iter().map(|r| r.w).sum();
    let w2: f64 = rows.iter().map(|r| r.w * r.w).sum();
    let mean = |f: fn(&Row) -> f64| rows.iter().map(|r| r.w * f(r)).sum::<f64>() / w;
    let mean2 = |f: fn(&Row) -> f64| rows.iter().map(|r| r.w * r.w * f(r)).sum::<f64>() / w2;
    let (g2, h2) = (mean2(|r| r.g), mean2(|r| r.h));
    let dev = |f: &dyn Fn(&Row) -> f64| rows.iter().map(|r| r.w * r.w * f(r)).sum::<f64>() / w2;
    GradHessStats {
        n: w,
        w2,
        g_mean: mean(|r| r.g),
        h_mean: mean(|r| r.h),
        g_mean2: g2,
        h_mean2: h2,
        g_var2: dev(&|r| (r.g - g2).powi(2)),
        h_var2: dev(&|r| (r.h - h2).powi(2)),
        gh_cov2: dev(&|r| (r.g - g2) * (r.h - h2)),
    }
}

/// Every moment equal to `1e-12` of the larger of its value and 1.
#[track_caller]
fn close(a: GradHessStats, b: GradHessStats) {
    for (x, y) in [
        (a.n, b.n),
        (a.w2, b.w2),
        (a.g_mean, b.g_mean),
        (a.h_mean, b.h_mean),
        (a.g_mean2, b.g_mean2),
        (a.h_mean2, b.h_mean2),
        (a.g_var2, b.g_var2),
        (a.h_var2, b.h_var2),
        (a.gh_cov2, b.gh_cov2),
    ] {
        assert!((x - y).abs() <= 1e-12 * y.abs().max(1.0), "{a:?}\n{b:?}");
    }
}

#[track_caller]
fn near(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "{a} != {b}");
}

fn params(loss: SgtLoss) -> SgtTreeParams {
    SgtTreeParams {
        n_features: 1,
        delta: 1e-7,
        grace_period: 1e9,
        init_pred: Some(0.0),
        loss,
        max_depth: DEFAULT_MAX_DEPTH,
        lambda_value: 0.1,
        gamma: 1.0,
        radius: Some(1.0),
        std_prop: 0.25,
        max_bins: 8,
    }
}

fn observer<M: BinStats>(radius: f64, rows: &[Row]) -> SgtQoObserver<M> {
    let mut o = SgtQoObserver::new(radius);
    for r in rows {
        o.update(r.x, r.g, r.h, r.w, 32);
    }
    o
}

// --- the radius of a child ---------------------------------------------------

#[test]
fn a_fixed_childs_radius_is_std_prop_reliability_deviations_of_the_feature() {
    let xs = [(1.0, 2.0), (2.5, 1.0), (4.0, 0.5), (8.0, 1.5), (3.0, 1.0)];
    let rows: Vec<Row> = xs.iter().map(|&(x, w)| Row { w, ..row(x, 0.0) }).collect();
    let o: SgtQoObserver<GradStats> = observer(0.5, &rows);
    let w: f64 = xs.iter().map(|p| p.1).sum();
    let w2: f64 = xs.iter().map(|p| p.1 * p.1).sum();
    let mean = xs.iter().map(|p| p.0 * p.1).sum::<f64>() / w;
    let var = xs.iter().map(|p| p.1 * (p.0 - mean).powi(2)).sum::<f64>() / (w - w2 / w);
    near(o.child_radius_fixed(0.7, w2), 0.7 * var.sqrt());
    // No share of the spread keeps the radius held.
    assert_eq!(o.child_radius_fixed(0.0, w2), 0.5);
    // A constant feature, and a spread too small to bin by, keep it too.
    let constant: SgtQoObserver<GradStats> = observer(0.5, &[row(2.0, 0.0), row(2.0, 0.0)]);
    assert_eq!(constant.child_radius_fixed(0.7, 2.0), 0.5);
    let tiny: SgtQoObserver<GradStats> = observer(0.5, &[row(0.0, 0.0), row(1e-13, 0.0)]);
    assert_eq!(tiny.child_radius_fixed(0.7, 2.0), 0.5);
}

// --- the best cut of a feature -----------------------------------------------

/// The mean loss change of cutting `rows` at `t` from the leaf's step `v0`,
/// and each side's step, by the definitions; gradients already in the leaf's
/// units, every side at `lambda`.
fn cut(rows: &[Row], t: f64, lambda: f64, v0: f64) -> (f64, [(GradHessStats, f64); 2]) {
    let (l, r): (Vec<Row>, Vec<Row>) = rows.iter().partition(|r| r.x <= t);
    let w: f64 = rows.iter().map(|r| r.w).sum();
    let mut loss = 0.0;
    let sides = [l, r].map(|s| {
        let m = moments(&s);
        let v = -m.g_mean / (m.h_mean + lambda);
        loss += m.n / w * ((v - v0) * m.g_mean + 0.5 * (v * v - v0 * v0) * m.h_mean);
        (m, v)
    });
    (loss, sides)
}

/// Four bins (x in 0.5, 1.5, 2.5, 3.5), whose best cut is the middle one.
fn four_bins(shift: f64) -> Vec<Row> {
    (0..40)
        .map(|i| {
            let t = f64::from(i);
            let bin = i % 4;
            let level = [-1.0, -0.9, 1.0, 0.8][bin as usize];
            Row {
                x: f64::from(bin) + 0.5,
                g: shift + level + 0.2 * (1.3 * t).sin(),
                h: 0.3 + 0.2 * (0.7 * t).cos().powi(2),
                w: 0.5 + (2.1 * t).sin().powi(2),
            }
        })
        .collect()
}

#[test]
fn the_best_cut_is_the_least_loss_change_of_the_sides_from_their_rows() {
    let rows = four_bins(0.3);
    let lambda = 0.4;
    let read = LeafRead {
        shift: 0.0,
        unit: 1.0,
    };
    let v0 = -moments(&rows).g_mean / (moments(&rows).h_mean + lambda);
    let cuts: Vec<f64> = [1.0, 2.0, 3.0]
        .iter()
        .map(|&t| cut(&rows, t, lambda, v0).0)
        .collect();
    assert!(cuts[1] < cuts[0] && cuts[1] < cuts[2], "{cuts:?}");
    let o: SgtQoObserver<GradHessStats> = observer(1.0, &rows);
    let (best, scored) = o.best_split(0.0, lambda, read, v0);
    let best = best.unwrap();
    assert_eq!(scored, 3);
    assert_eq!(best.threshold, 2.0);
    assert_eq!(best.split_pos, 2);
    near(best.loss_change, cuts[1]);
    let (_, sides) = cut(&rows, 2.0, lambda, v0);
    close(best.left.0, sides[0].0);
    close(best.right.0, sides[1].0);
    near(best.left.1, sides[0].1);
    near(best.right.1, sides[1].1);
}

#[test]
fn a_bin_of_one_hessian_reads_it_from_the_leaf_in_the_leafs_units() {
    let rows: Vec<Row> = four_bins(0.3)
        .iter()
        .map(|r| Row { h: 0.21, ..*r })
        .collect();
    let o: SgtQoObserver<GradStats> = observer(1.0, &rows);
    let read = LeafRead {
        shift: 0.1,
        unit: 2.0,
    };
    let in_units: Vec<Row> = rows
        .iter()
        .map(|r| Row {
            g: (r.g - read.shift) * read.unit,
            ..*r
        })
        .collect();
    let v0 = -moments(&in_units).g_mean / (0.21 + 0.4);
    let (best, scored) = o.best_split(0.21, 0.4, read, v0);
    let best = best.unwrap();
    let (loss, sides) = cut(&in_units, 2.0, 0.4, v0);
    assert_eq!((scored, best.threshold), (3, 2.0));
    near(best.loss_change, loss);
    near(best.left.1, sides[0].1);
    near(best.right.1, sides[1].1);
}

#[test]
fn a_cut_needs_two_bins() {
    let read = LeafRead {
        shift: 0.0,
        unit: 1.0,
    };
    for (xs, want) in [(&[][..], 0), (&[0.5], 0), (&[0.5, 1.5], 1)] {
        let rows: Vec<Row> = xs.iter().map(|&x| row(x, x)).collect();
        let o: SgtQoObserver<GradStats> = observer(1.0, &rows);
        let (best, scored) = o.best_split(1.0, 0.1, read, -0.5);
        assert_eq!(scored, want, "{xs:?}");
        assert_eq!(best.is_some(), want == 1, "{xs:?}");
    }
}

#[test]
fn a_later_cut_must_beat_an_earlier_one_by_more_than_rounding() {
    let read = LeafRead {
        shift: 0.0,
        unit: 1.0,
    };
    // The cuts at 1 and at 2 are mirror images, so their loss changes are one
    // number, up to the order of the sums.
    let rows: Vec<Row> = [(0.5, 1.0), (1.5, -1.0), (2.5, 1.0)]
        .iter()
        .map(|&(x, g)| row(x, g))
        .collect();
    let o: SgtQoObserver<GradStats> = observer(1.0, &rows);
    let v0 = -(1.0 / 3.0) / 1.1;
    let (best, _) = o.best_split(1.0, 0.1, read, v0);
    assert_eq!(best.unwrap().split_pos, 1);
    // Gradients that are all zero change no loss, to the bit, at every cut.
    let rows: Vec<Row> = [0.5, 1.5, 2.5].iter().map(|&x| row(x, 0.0)).collect();
    let o: SgtQoObserver<GradStats> = observer(1.0, &rows);
    let (best, scored) = o.best_split(1.0, 0.1, read, 0.0);
    let best = best.unwrap();
    assert_eq!((scored, best.loss_change, best.split_pos), (2, 0.0, 1));
}

#[test]
fn the_bins_total_is_that_of_every_row() {
    let rows = four_bins(0.3);
    let o: SgtQoObserver<GradHessStats> = observer(1.0, &rows);
    close(o.total(0.0), moments(&rows));
    let one_h: Vec<Row> = rows.iter().map(|r| Row { h: 0.21, ..*r }).collect();
    let o: SgtQoObserver<GradStats> = observer(1.0, &one_h);
    close(o.total(0.21), moments(&one_h));
}

#[test]
fn an_observer_is_charged_a_header_and_each_of_its_bins() {
    let rows = [row(0.5, 0.0), row(1.5, 0.0), row(2.5, 0.0), row(2.7, 0.0)];
    let small: SgtQoObserver<GradStats> = observer(1.0, &rows);
    assert_eq!(small.bytes(), 34 + 3 * 56);
    let full: SgtQoObserver<GradHessStats> = observer(1.0, &rows);
    assert_eq!(full.bytes(), 34 + 3 * 88);
    assert_eq!(SgtQoObserver::<GradStats>::new(1.0).bytes(), 34);
}

// --- what a restored observer must be ----------------------------------------

#[test]
fn a_restored_observer_has_finite_means_sound_moments_and_positive_weights() {
    let rows = [row(0.5, 1.0), row(1.5, -1.0), row(2.5, 1.0)];
    // Fixed radius, adaptive frozen, and adaptive exact points.
    let fixed: SgtQoObserver<GradStats> = observer(1.0, &rows);
    let mut frozen: SgtQoObserver<GradStats> = observer(0.0, &rows);
    frozen.freeze_if_provisional(8, 0.25);
    let exact: SgtQoObserver<GradStats> = observer(0.0, &rows);
    assert!(!frozen.provisional && exact.provisional && exact.radius == 0.0);
    for (o, adaptive) in [(&fixed, false), (&frozen, true), (&exact, true)] {
        assert!(o.is_valid_mode(8, adaptive));
        let mut bad = o.clone();
        bad.slots[0].x_mean = f64::NAN;
        assert!(!bad.is_valid_mode(8, adaptive), "x_mean");
        let mut bad = o.clone();
        bad.slots[0].gh.g_var2 = -1.0;
        assert!(!bad.is_valid_mode(8, adaptive), "moments");
        let mut bad = o.clone();
        bad.slots[0].gh = GradStats::default();
        assert!(!bad.is_valid_mode(8, adaptive), "weight");
        // More bins than the cap.
        assert!(!o.is_valid_mode(2, adaptive));
    }
}

// --- the loss ----------------------------------------------------------------

#[test]
fn only_softmax_rows_differ_in_their_hessian() {
    assert!(!SgtLoss::Squared.hessians());
    assert!(!SgtLoss::Logistic.hessians());
    assert!(SgtLoss::Softmax.hessians());
    for f in [0.7_f64, -2.0, 0.0] {
        assert_eq!(SgtLoss::Squared.leaf_hessian(f), 1.0);
        assert_eq!(SgtLoss::Softmax.leaf_hessian(f), 1.0);
        // p (1 - p) of p = 1 / (1 + e^-f) is e^f / (1 + e^f)^2.
        near(
            SgtLoss::Logistic.leaf_hessian(f),
            f.exp() / (1.0 + f.exp()).powi(2),
        );
    }
}

// --- a leaf ------------------------------------------------------------------

/// A leaf with one observer fed `rows`, its own statistics those of `rows`
/// and of nothing since.
fn leaf_of(prediction: f64, loss: SgtLoss, rows: &[Row]) -> SgtLeaf {
    let mut leaf = SgtLeaf::new(prediction, 0, vec![1.0], true, loss);
    on_bins!(&mut leaf.observers, o => for r in rows {
        o[0].update(r.x, r.g, r.h, r.w, 32);
    }, ());
    leaf.stats = moments(rows);
    leaf
}

#[test]
fn a_leafs_rows_are_those_before_and_since_the_last_attempt() {
    let rows = four_bins(0.3);
    let (a, b) = rows.split_at(17);
    let mut leaf = SgtLeaf::new(0.0, 0, vec![1.0], true, SgtLoss::Softmax);
    leaf.stats = moments(a);
    leaf.since = moments(b);
    close(leaf.own(), moments(&rows));
    // With bins that hold no row, a cut is read from the leaf's own rows.
    close(leaf.held(SgtLoss::Softmax), moments(&rows));
    let mut inactive = SgtLeaf::new(0.0, 0, vec![1.0], false, SgtLoss::Softmax);
    inactive.stats = moments(a);
    inactive.since = moments(b);
    close(inactive.held(SgtLoss::Softmax), moments(&rows));
}

#[test]
fn a_leaf_reads_a_cut_from_the_bins_rows_at_its_own_hessian() {
    let rows = four_bins(0.3);
    for loss in [SgtLoss::Squared, SgtLoss::Logistic, SgtLoss::Softmax] {
        let mut leaf = leaf_of(0.7, loss, &rows);
        // The leaf's own statistics have been spent on a step.
        leaf.stats = moments(&rows[..3]);
        let h = loss.leaf_hessian(0.7);
        let want: Vec<Row> = rows
            .iter()
            .map(|r| if loss.hessians() { *r } else { Row { h, ..*r } })
            .collect();
        close(leaf.held(loss), moments(&want));
    }
}

#[test]
fn a_restart_empties_the_bins_at_radii_from_the_rows_held() {
    let rows = four_bins(0.3);
    // Fixed radius: a quarter of the feature's reliability deviation.
    let p = SgtTreeParams {
        std_prop: 0.25,
        ..params(SgtLoss::Squared)
    };
    let mut leaf = leaf_of(0.0, SgtLoss::Squared, &rows);
    leaf.restart(p);
    let w: f64 = rows.iter().map(|r| r.w).sum();
    let w2: f64 = rows.iter().map(|r| r.w * r.w).sum();
    let mean = rows.iter().map(|r| r.w * r.x).sum::<f64>() / w;
    let var = rows.iter().map(|r| r.w * (r.x - mean).powi(2)).sum::<f64>() / (w - w2 / w);
    near(leaf.radii[0], 0.25 * var.sqrt());
    // With empty bins, a cut is read from the leaf's own rows again.
    assert_eq!(leaf.held(p.loss), leaf.own());
    let empty = on_bins!(&leaf.observers, o => o[0].slots.len(), 99);
    assert_eq!(empty, 0);
    // Adaptive: the bins are cut anew, from the feature's own spread.
    let adaptive = SgtTreeParams { radius: None, ..p };
    let mut leaf = leaf_of(0.0, SgtLoss::Squared, &rows);
    leaf.restart(adaptive);
    assert!(leaf.radii[0] > 0.0 && leaf.radii[0] != 1.0);
    let left = on_bins!(&leaf.observers, o => o[0].slots.len(), 99);
    assert_eq!(left, 0);
    // An inactive leaf has no bins to start again.
    let mut inactive = SgtLeaf::new(0.0, 0, vec![1.0], false, SgtLoss::Squared);
    inactive.restart(p);
    assert_eq!(inactive.observers, Bins::None);
    assert_eq!(inactive.radii, [1.0]);
}

#[test]
fn a_step_moves_every_held_gradient_by_the_change_of_the_score() {
    let rows = four_bins(0.3);
    let (from, to) = (0.4, -0.8);
    let sig = |f: f64| 1.0 / (1.0 + (-f).exp());
    for loss in [SgtLoss::Squared, SgtLoss::Logistic, SgtLoss::Softmax] {
        let p = SgtTreeParams {
            loss,
            ..params(loss)
        };
        let mut leaf = leaf_of(from, loss, &rows);
        let was = leaf.held(loss);
        let half = moments(&rows);
        leaf.step_to(to, half, half, p);
        assert_eq!(leaf.prediction, to);
        assert_eq!(leaf.stats, GradHessStats::default());
        assert_eq!(leaf.since, GradHessStats::default());
        let moved = match loss {
            SgtLoss::Squared => to - from,
            SgtLoss::Logistic => sig(to) - sig(from),
            SgtLoss::Softmax => (to - from) * was.h_mean,
        };
        near(leaf.held(loss).g_mean, was.g_mean + moved);
    }
}

#[test]
fn a_deactivated_leaf_keeps_no_bins() {
    let mut leaf = leaf_of(0.0, SgtLoss::Squared, &four_bins(0.0));
    leaf.deactivate();
    assert!(!leaf.active);
    assert_eq!(leaf.observers, Bins::None);
    assert_eq!(leaf.obs_bytes(), 0);
}

#[test]
fn a_leafs_promise_is_the_scatter_of_the_gradients_its_bins_hold() {
    let rows = four_bins(0.3);
    let leaf = leaf_of(0.0, SgtLoss::Softmax, &rows);
    let m = moments(&rows);
    // n times the mean squared deviation under the squared weights.
    near(leaf.promise(SgtLoss::Softmax), m.n * m.g_var2);
    assert!(m.n * m.g_var2 > 2.0);
    assert_eq!(leaf.obs_bytes(), 34 + 4 * 88);
}

// --- a tree ------------------------------------------------------------------

#[test]
fn a_root_follows_its_rows_mean_only_without_init_pred_or_branches() {
    for (init, branches, want) in [
        (None, 0, true),
        (Some(0.0), 0, false),
        (None, 1, false),
        (Some(0.0), 1, false),
    ] {
        let p = SgtTreeParams {
            init_pred: init,
            ..params(SgtLoss::Squared)
        };
        let mut t = SgtTree::new(p);
        for _ in 0..branches {
            t.branches.push(SgtBranch {
                feature: 0,
                threshold: 0.0,
                left: -1,
                right: -2,
            });
        }
        assert_eq!(t.follows_mean(p), want, "{init:?} {branches}");
    }
}

#[test]
fn a_mean_following_root_predicts_the_weighted_mean_of_its_targets() {
    let p = SgtTreeParams {
        init_pred: None,
        ..params(SgtLoss::Squared)
    };
    let mut t = SgtTree::new(p);
    t.leaves[0].prediction = 5.0;
    assert_eq!(t.predict_raw(&[0.0], p), 5.0);
    // Three rows before the last attempt and two since, of unlike means.
    let before = [row(0.0, 1.0), row(0.0, 2.0), row(0.0, 0.5)];
    let since = [row(0.0, -3.0), row(0.0, -2.0)];
    t.leaves[0].stats = moments(&before);
    t.leaves[0].since = moments(&since);
    let all: Vec<Row> = before.iter().chain(&since).copied().collect();
    near(t.predict_raw(&[0.0], p), 5.0 - moments(&all).g_mean);
    // A leaf of a tree with `init_pred` predicts its own value.
    let p = params(SgtLoss::Squared);
    t.leaves[0].prediction = 2.5;
    assert_eq!(t.predict_raw(&[0.0], p), 2.5);
}

#[test]
fn a_root_without_init_pred_holds_its_mean_from_the_first_target() {
    let p = SgtTreeParams {
        init_pred: None,
        ..params(SgtLoss::Squared)
    };
    let mut t = SgtTree::new(p);
    t.update_squared(&[0.5], 5.0, 1.0, p, u64::MAX);
    assert_eq!(t.leaves[0].prediction, 5.0);
    assert_eq!(t.leaves[0].since.g_mean, 0.0);
    t.update_squared(&[0.5], 7.0, 1.0, p, u64::MAX);
    assert_eq!(t.leaves[0].prediction, 5.0);
    near(t.leaves[0].since.g_mean, -1.0);
    assert_eq!(t.leaves[0].since.n, 2.0);
    assert_eq!(t.predict_raw(&[0.5], p), 6.0);
    // The first target is read once: rows spent on an attempt still count.
    t.leaves[0].stats = t.leaves[0].since;
    t.update_squared(&[0.5], 11.0, 1.0, p, u64::MAX);
    assert_eq!(t.leaves[0].prediction, 5.0);
}

#[test]
fn a_row_of_squared_error_has_gradient_prediction_less_target() {
    let p = SgtTreeParams {
        init_pred: Some(2.0),
        ..params(SgtLoss::Squared)
    };
    let mut t = SgtTree::new(p);
    t.update_squared(&[0.5], 5.0, 1.0, p, u64::MAX);
    assert_eq!(t.leaves[0].prediction, 2.0);
    near(t.leaves[0].since.g_mean, -3.0);
    assert_eq!(t.leaves[0].since.h_mean, 1.0);
}

#[test]
fn a_row_of_derivatives_is_held_as_given() {
    let p = params(SgtLoss::Softmax);
    let mut t = SgtTree::new(p);
    t.update_with_grad_hess(&[0.5], 0.3, 0.2, 2.0, p, u64::MAX);
    let s = t.leaves[0].since;
    assert_eq!((s.n, s.g_mean, s.h_mean), (2.0, 0.3, 0.2));
}

#[test]
fn a_leaf_attempts_once_its_rows_since_the_last_reach_grace_period() {
    let p = SgtTreeParams {
        grace_period: 5.0,
        ..params(SgtLoss::Squared)
    };
    let mut t = SgtTree::new(p);
    for i in 0..4 {
        t.update_squared(
            &[0.5],
            if i % 2 == 0 { 1.0 } else { -1.0 },
            1.0,
            p,
            u64::MAX,
        );
    }
    assert_eq!((t.leaves[0].stats.n, t.leaves[0].since.n), (0.0, 4.0));
    t.update_squared(&[0.5], 1.0, 1.0, p, u64::MAX);
    assert_eq!((t.leaves[0].stats.n, t.leaves[0].since.n), (5.0, 0.0));
}

// --- an attempt --------------------------------------------------------------

/// Three bins (x in 0.5, 1.5, 2.5) whose gradients, `prediction - y` from a
/// score of 0, are level by bin plus a ripple.
fn three_bins(levels: [f64; 3], ripple: f64, n: usize) -> Vec<Row> {
    (0..n)
        .map(|i| {
            let t = i as f64;
            row(
                (i % 3) as f64 + 0.5,
                levels[i % 3] + ripple * (1.3 * t).sin(),
            )
        })
        .collect()
}

/// A tree that has taken `rows` as derivatives and made one attempt, at the
/// last of them.
fn attempted(p: SgtTreeParams, rows: &[Row], budget: u64) -> (SgtTree, SgtTreeParams) {
    let p = SgtTreeParams {
        grace_period: rows.len() as f64,
        ..p
    };
    let mut t = SgtTree::new(p);
    for r in rows {
        t.update_with_grad_hess(&[r.x], r.g, r.h, r.w, p, budget);
    }
    (t, p)
}

/// The leaf's variance of the gradient, as the module docs give it.
fn g_var(rows: &[Row]) -> f64 {
    let m = moments(rows);
    let n = m.n * m.n / m.w2;
    rows.iter()
        .map(|r| r.w * r.w * (r.g - m.g_mean).powi(2))
        .sum::<f64>()
        / (m.w2 * (1.0 - 1.0 / n))
}

/// The best cut of three bins, its loss change in the units of the leaf's
/// gradient spread, and the two p values it must pass, by the module docs.
struct Split {
    threshold: f64,
    loss: f64,
    p_slope: f64,
    p_law: f64,
    n: f64,
}

fn best_of(rows: &[Row], shift: f64, lambda: f64) -> Split {
    let sd = g_var(rows).sqrt();
    let units: Vec<Row> = rows
        .iter()
        .map(|r| Row {
            g: (r.g - shift) / sd,
            ..*r
        })
        .collect();
    let m = moments(&units);
    let n = m.n * m.n / m.w2;
    let v0 = -m.g_mean / (m.h_mean + lambda);
    let (threshold, (loss, sides)) = [1.0, 2.0]
        .into_iter()
        .map(|t| (t, cut(&units, t, lambda, v0)))
        .min_by(|a, b| a.1.0.total_cmp(&b.1.0))
        .unwrap();
    // The slope of a row's loss along the change from v0.
    let (mut num, mut a2) = (0.0, 0.0);
    let (mut d, mut r_dev) = (Vec::new(), 0.0);
    for (side, (s, v)) in sides.iter().enumerate() {
        let a = v - v0;
        let mine: Vec<&Row> = units
            .iter()
            .filter(|r| (r.x <= threshold) == (side == 0))
            .collect();
        let mean_r = mine.iter().map(|r| r.w * (r.g + v0 * r.h)).sum::<f64>() / s.n;
        for r in &mine {
            d.push((r.w, a * (r.g + v0 * r.h)));
            r_dev += (r.w * (r.g + v0 * r.h - mean_r)).powi(2);
        }
        a2 += s.w2 * a * a;
        num += 1.0;
    }
    let mean_d = d.iter().map(|(w, x)| w * x).sum::<f64>() / m.n;
    let var_d = d
        .iter()
        .map(|(w, x)| (w * (x - mean_d)).powi(2))
        .sum::<f64>()
        / (m.n * m.n * (1.0 - 1.0 / n));
    let s2 = r_dev / (m.w2 * (1.0 - num / n));
    let f_slope = mean_d * mean_d / var_d;
    let f_law = mean_d * mean_d / (s2 * a2 / (m.n * m.n));
    Split {
        threshold,
        loss,
        p_slope: f_sf(f_slope, 1.0, n - 1.0),
        p_law: f_sf(f_law, 1.0, n - 2.0),
        n,
    }
}

/// Every number a split is chosen and made by, at `lambda` 0.5.
fn lambda_half(loss: SgtLoss) -> SgtTreeParams {
    SgtTreeParams {
        lambda_value: 0.5,
        gamma: 0.0,
        delta: 0.5,
        ..params(loss)
    }
}

#[test]
fn a_split_gives_each_side_the_newton_step_of_its_rows() {
    let mut rows = three_bins([-1.0, -0.8, 1.2], 0.3, 60);
    for r in &mut rows {
        r.g += 0.4;
    }
    // Both kinds of radius, a score of `init_pred` and a followed mean.
    for (init, radius) in [
        (Some(0.7), Some(1.0)),
        (Some(0.7), None),
        (None, Some(1.0)),
        (None, None),
    ] {
        let p = SgtTreeParams {
            init_pred: init,
            radius,
            ..lambda_half(SgtLoss::Squared)
        };
        let (t, p) = attempted(p, &rows, u64::MAX);
        assert_eq!(
            (t.n_splits, t.n_node_updates),
            (1, 0),
            "{init:?} {radius:?}"
        );
        assert_eq!((t.n_branches(), t.n_leaves()), (1, 2));
        let follows = init.is_none();
        let shift = if follows { moments(&rows).g_mean } else { 0.0 };
        let want = best_of(&rows, shift, 0.5);
        if radius.is_some() {
            near(t.branches[0].threshold, want.threshold);
        }
        // A followed mean starts from its own mean, `-shift` from the first
        // target; `init_pred` from itself.
        let from = if follows { -shift } else { 0.7 };
        for (leaf, side) in [(0, 0), (1, 1)] {
            let side_mean = {
                let (l, r): (Vec<Row>, Vec<Row>) =
                    rows.iter().partition(|r| r.x <= t.branches[0].threshold);
                moments(if side == 0 { &l } else { &r }).g_mean
            };
            let step = -(side_mean - shift) / (1.0 + p.lambda_value);
            near(t.leaves[leaf].prediction, from + step);
        }
    }
}

#[test]
fn a_split_must_beat_its_cost_in_the_gradients_own_units() {
    let rows = three_bins([1.0, 1.2, 2.6], 0.5, 60);
    let want = best_of(&rows, 0.0, 0.5);
    assert!(want.loss < 0.0);
    // At `gamma = -loss n / 2` the cost cancels the gain.
    let edge = -want.loss * want.n / 2.0;
    for (gamma, splits) in [(edge * (1.0 - 1e-6), 1), (edge * (1.0 + 1e-6), 0)] {
        let p = SgtTreeParams {
            gamma,
            ..lambda_half(SgtLoss::Squared)
        };
        let (t, _) = attempted(p, &rows, u64::MAX);
        assert_eq!(t.n_splits, splits, "{gamma} {edge}");
    }
}

#[test]
fn a_split_holds_each_of_its_tests_to_delta_over_the_cuts_scored() {
    let rows = three_bins([0.0, 0.1, 0.9], 1.0, 36);
    let want = best_of(&rows, 0.0, 0.5);
    let p = want.p_slope.max(want.p_law);
    let cuts = 2.0;
    assert!(p * cuts < 0.5 && p > 1e-8, "{p}");
    for (delta, splits) in [(p * cuts * 1.001, 1), (p * cuts * 0.999, 0)] {
        let p = SgtTreeParams {
            delta,
            ..lambda_half(SgtLoss::Squared)
        };
        let (t, _) = attempted(p, &rows, u64::MAX);
        assert_eq!(t.n_splits, splits, "{delta}");
    }
}

/// Rows at one value of `x`, so there is no cut, whose gradients lie about 1.
fn one_bin(mean: f64, ripple: f64, n: usize) -> Vec<Row> {
    (0..n)
        .map(|i| row(0.5, mean + ripple * (1.3 * i as f64).sin()))
        .collect()
}

#[test]
fn a_leafs_own_step_is_the_newton_step_of_its_rows() {
    let rows = one_bin(3.0, 0.2, 20);
    let p = SgtTreeParams {
        init_pred: Some(0.7),
        lambda_value: 0.5,
        delta: 0.01,
        ..params(SgtLoss::Squared)
    };
    let (t, _) = attempted(p, &rows, u64::MAX);
    assert_eq!((t.n_splits, t.n_node_updates), (0, 1));
    near(t.leaves[0].prediction, 0.7 - moments(&rows).g_mean / 1.5);
}

#[test]
fn a_leaf_steps_only_where_the_t_test_of_its_gradient_passes() {
    // Unit weights: F = mean^2 / (var / n) on (1, n - 1).
    let rows = one_bin(0.6, 1.0, 9);
    let m = moments(&rows);
    let n = rows.len() as f64;
    let f = m.g_mean * m.g_mean / (g_var(&rows) / n);
    let p_value = f_sf(f, 1.0, n - 1.0);
    assert!(p_value > 1e-4 && p_value < 0.9, "{p_value}");
    for (delta, steps) in [(p_value * 1.001, 1), (p_value * 0.999, 0)] {
        let p = SgtTreeParams {
            delta,
            ..params(SgtLoss::Squared)
        };
        let (t, _) = attempted(p, &rows, u64::MAX);
        assert_eq!(t.n_node_updates, steps, "{delta}");
    }
}

#[test]
fn a_gradient_of_mean_zero_moves_nothing() {
    // The step is 0, which lowers no loss, though its test would pass.
    let rows = [row(0.5, 1.0), row(0.5, -1.0)];
    let (t, _) = attempted(params(SgtLoss::Squared), &rows, u64::MAX);
    assert_eq!(t.n_node_updates, 0);
    assert_eq!(t.leaves[0].stats.n, 2.0);
}

#[test]
fn equal_gradients_step_the_leaf_in_their_own_size() {
    let rows: Vec<Row> = (0..20).map(|i| row(f64::from(i % 4), 3.0)).collect();
    let (t, _) = attempted(params(SgtLoss::Squared), &rows, u64::MAX);
    assert_eq!((t.n_splits, t.n_node_updates), (0, 1));
    near(t.leaves[0].prediction, -3.0 / 1.1);
}

#[test]
fn a_spread_of_no_more_than_32_ulps_of_the_score_and_gradient_cuts_nothing() {
    // Gradients 1 +- 48 ulps of 1 by side, of a score of 1: under 64 ulps of
    // |score| + |mean|, which is the noise of one value rounded two ways.
    let e = f64::EPSILON;
    let rows: Vec<Row> = (0..40)
        .map(|i| {
            let side = f64::from(i % 2);
            row(0.5 + side, 1.0 + (96.0 * side - 48.0) * e)
        })
        .collect();
    let p = SgtTreeParams {
        init_pred: Some(1.0),
        lambda_value: 0.0,
        gamma: 0.0,
        delta: 0.5,
        ..params(SgtLoss::Squared)
    };
    let (t, _) = attempted(p, &rows, u64::MAX);
    assert_eq!((t.n_splits, t.n_node_updates), (0, 1));
}

#[test]
fn a_gradient_with_no_spread_leaves_a_provisional_leaf_as_it_was() {
    // A leaf of one gradient value has no unit to read its rows in, so an
    // attempt returns before it sizes the bins. Both a followed mean, which
    // is read about its own mean, and a zero gradient, which has no size.
    for (init, g) in [(None, 3.0), (Some(0.0), 0.0)] {
        let p = SgtTreeParams {
            init_pred: init,
            radius: None,
            ..params(SgtLoss::Squared)
        };
        let rows: Vec<Row> = (0..20).map(|i| row(f64::from(i % 4), g)).collect();
        let (t, _) = attempted(p, &rows, u64::MAX);
        let provisional = on_bins!(&t.leaves[0].observers, o => o[0].provisional, false);
        assert!(provisional, "{init:?} {g}");
    }
}

/// Rows with a clear cut between `x` of 1.5 and 2.5.
fn clear_rows() -> Vec<Row> {
    three_bins([-1.0, -0.8, 1.2], 0.3, 60)
}

#[test]
fn a_leaf_at_max_depth_is_not_split() {
    let p = SgtTreeParams {
        max_depth: 0,
        ..lambda_half(SgtLoss::Squared)
    };
    let (t, _) = attempted(p, &clear_rows(), u64::MAX);
    assert_eq!((t.n_splits, t.n_node_updates), (0, 1));
}

#[test]
fn a_split_needs_the_bytes_of_one_more_leaf_and_branch() {
    let p = lambda_half(SgtLoss::Squared);
    let need = sgt_tree_struct_bytes(1, 2, 1);
    for (budget, splits) in [(need, 1), (need - 1, 0)] {
        let (t, _) = attempted(p, &clear_rows(), budget);
        assert_eq!(t.n_splits, splits, "{budget} {need}");
    }
}

#[test]
fn a_split_under_an_adaptive_radius_reads_bins_frozen_from_the_rows() {
    let p = SgtTreeParams {
        radius: None,
        ..lambda_half(SgtLoss::Squared)
    };
    let (t, _) = attempted(p, &clear_rows(), u64::MAX);
    assert_eq!(t.n_splits, 1);
    assert!((1.5..2.5).contains(&t.branches[0].threshold));
}

// --- the cap ------------------------------------------------------------------

/// A root branch over two active leaves, or a chain, built from the rows each
/// leaf's bins hold.
fn tree_of(p: SgtTreeParams, leaves: Vec<SgtLeaf>) -> SgtTree {
    let mut t = SgtTree::new(p);
    let n = leaves.len();
    t.leaves = leaves;
    for i in 0..n - 1 {
        t.branches.push(SgtBranch {
            feature: 0,
            threshold: i as f64,
            left: -((i as i32) + 1),
            right: if i + 2 == n {
                -(n as i32)
            } else {
                (i + 1) as i32
            },
        });
    }
    t.root = if n > 1 { 0 } else { -1 };
    t
}

fn leaf_at(depth: u16, scale: f64) -> SgtLeaf {
    let rows: Vec<Row> = (0..10)
        .map(|i| row(0.5, scale * (1.3 * f64::from(i)).sin()))
        .collect();
    let mut leaf = leaf_of(0.0, SgtLoss::Squared, &rows);
    leaf.depth = depth;
    leaf
}

#[test]
fn a_tree_reserves_its_structure_and_each_active_leafs_bins() {
    let p = params(SgtLoss::Squared);
    let mut t = tree_of(p, vec![leaf_at(1, 1.0), leaf_at(2, 1.0), leaf_at(2, 1.0)]);
    let structure = sgt_tree_struct_bytes(1, 3, 2);
    let bins = sgt_obs_reserve(1, p.max_bins, false);
    assert_eq!(t.reserved_bytes(p), structure + 3 * bins);
    t.leaves[1].deactivate();
    assert_eq!(t.reserved_bytes(p), structure + 2 * bins);
}

#[test]
fn a_cap_keeps_the_leaves_of_most_promise_and_drops_the_rest() {
    let p = params(SgtLoss::Squared);
    let mut t = tree_of(p, vec![leaf_at(1, 2.0), leaf_at(2, 1.0), leaf_at(2, 3.0)]);
    let structure = sgt_tree_struct_bytes(1, 3, 2);
    let bins = sgt_obs_reserve(1, p.max_bins, false);
    t.enforce_cap(p, structure + 3 * bins);
    assert_eq!(t.active_leaves(), 3);
    t.enforce_cap(p, structure + 2 * bins);
    let active: Vec<bool> = t.leaves.iter().map(|l| l.active).collect();
    assert_eq!(active, [true, false, true]);
    assert_eq!(t.leaves[1].observers, Bins::None);
}

// --- the restored state -------------------------------------------------------

fn sound_tree(loss: SgtLoss) -> (SgtTree, SgtTreeParams) {
    let p = SgtTreeParams {
        n_features: 1,
        ..params(loss)
    };
    let rows = [row(0.5, 1.0), row(1.5, -1.0)];
    let leaves = (0..3)
        .map(|i| {
            let mut l = leaf_of(0.0, loss, &rows);
            l.depth = [1, 2, 2][i];
            l
        })
        .collect();
    (tree_of(p, leaves), p)
}

#[test]
fn a_restored_tree_is_checked_link_by_link_and_leaf_by_leaf() {
    for loss in [SgtLoss::Squared, SgtLoss::Softmax] {
        let (good, p) = sound_tree(loss);
        assert!(good.has_shape(p));
        let bad = |change: &dyn Fn(&mut SgtTree)| {
            let mut t = good.clone();
            change(&mut t);
            !t.has_shape(p)
        };
        // The links: each node reached once, each in range.
        assert!(bad(&|t| t.root = 7), "branch out of range");
        assert!(bad(&|t| t.branches[1].left = -9), "leaf out of range");
        assert!(bad(&|t| t.branches[1].left = 0), "branch reached twice");
        assert!(bad(&|t| t.branches[1].left = -1), "leaf reached twice");
        assert!(bad(&|t| t.leaves.push(t.leaves[0].clone())), "counts");
        assert!(bad(&|t| t.branches[0].feature = 1), "feature");
        assert!(bad(&|t| t.branches[0].threshold = f64::NAN), "threshold");
        // Each leaf.
        assert!(bad(&|t| t.leaves[2].depth = 1), "depth");
        assert!(bad(&|t| t.leaves[2].prediction = f64::INFINITY), "value");
        assert!(bad(&|t| t.leaves[2].since.g_var2 = -1.0), "since");
        assert!(bad(&|t| t.leaves[2].stats.g_var2 = -1.0), "stats");
        assert!(bad(&|t| t.leaves[2].radii.push(1.0)), "radii");
        assert!(bad(&|t| t.leaves[2].radii[0] = 0.0), "radius");
        // Active leaves have bins, inactive ones none.
        assert!(
            bad(&|t| t.leaves[2].active = false),
            "bins of an inactive leaf"
        );
        assert!(
            bad(&|t| t.leaves[2].observers = Bins::None),
            "no bins of an active leaf"
        );
        // The bins: of the loss's kind, one a feature, each sound.
        let other = if loss.hessians() {
            SgtLoss::Squared
        } else {
            SgtLoss::Softmax
        };
        assert!(
            bad(&|t| t.leaves[2].observers = Bins::new(&[1.0], other)),
            "bins of the wrong kind"
        );
        assert!(
            bad(&|t| t.leaves[2].observers = Bins::new(&[1.0, 1.0], loss)),
            "two observers"
        );
        assert!(
            bad(&|t| on_bins!(&mut t.leaves[2].observers,
                o => o[0].slots[0].x_mean = f64::NAN, ())),
            "an unsound observer"
        );
        // An inactive leaf without bins is sound.
        let mut t = good.clone();
        t.leaves[2].deactivate();
        assert!(t.has_shape(p));
        let deep = SgtTreeParams { max_depth: 1, ..p };
        assert!(!good.has_shape(deep), "past max_depth");
    }
}

// --- the configuration ----------------------------------------------------------

#[allow(clippy::type_complexity)]
fn validate(
    n_features: usize,
    delta: f64,
    grace: f64,
    init: Option<f64>,
    min_state: u64,
) -> Result<(), String> {
    let mut no = crate::Refusals::new();
    validate_sgt_common(
        "sgt_regressor",
        n_features,
        delta,
        grace,
        init,
        None,
        0.1,
        1.0,
        None,
        0.25,
        32,
        0.0,
        None,
        min_state,
        1000,
        &mut no,
    );
    no.finish()
}

#[test]
fn a_configuration_of_finite_values_passes_and_each_bad_one_is_named() {
    assert_eq!(validate(1, 0.1, 200.0, Some(0.0), 1000), Ok(()));
    assert_eq!(validate(1, 0.1, 200.0, None, 1000), Ok(()));
    for (bad, name) in [
        (validate(0, 0.1, 200.0, None, 1000), "feature"),
        (validate(1, 1.0, 200.0, None, 1000), "delta"),
        (validate(1, 0.1, 0.0, None, 1000), "grace_period"),
        (validate(1, 0.1, 200.0, Some(f64::NAN), 1000), "init_pred"),
        (validate(1, 0.1, 200.0, None, 1001), "bytes"),
    ] {
        assert!(bad.unwrap_err().contains(name), "{name}");
    }
}
