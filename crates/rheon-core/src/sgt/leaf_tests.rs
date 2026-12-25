//! Behaviour of a leaf and of an attempt that the other test files of `sgt`
//! leave open, held to the module docs' definitions, computed from the rows.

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
        // Rows whose own Hessian serves a step either way.
        up: mean(|r| r.h),
        down: mean(|r| r.h),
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

/// Four bins of rows of uneven weight, each with its own Hessian.
fn four_bins() -> Vec<Row> {
    (0..40)
        .map(|i| {
            let t = f64::from(i);
            let bin = i % 4;
            let level = [-1.0, -0.9, 1.0, 0.8][bin as usize];
            Row {
                x: f64::from(bin) + 0.5,
                g: 0.3 + level + 0.2 * (1.3 * t).sin(),
                h: 0.3 + 0.2 * (0.7 * t).cos().powi(2),
                w: 0.5 + (2.1 * t).sin().powi(2),
            }
        })
        .collect()
}

/// A tree that has taken `rows` as derivatives and made one attempt, at the
/// last of them.
fn attempted(p: SgtTreeParams, rows: &[Row]) -> SgtTree {
    let p = SgtTreeParams {
        grace_period: rows.len() as f64,
        ..p
    };
    let mut t = SgtTree::new(p);
    for r in rows {
        t.update_with_grad_hess(&[r.x], r.g, r.h.into(), r.w, p, u64::MAX);
    }
    t
}

#[test]
fn a_leafs_own_rows_are_those_before_and_since_the_last_attempt() {
    let rows = four_bins();
    let (a, b) = rows.split_at(17);
    let mut leaf = SgtLeaf::new(0.0, 0, vec![1.0], true, SgtLoss::Softmax);
    leaf.stats = moments(a);
    leaf.since = moments(b);
    let (own, all) = (leaf.own(), moments(&rows));
    near(own.n, all.n);
    near(own.g_mean, all.g_mean);
    near(own.g_var2, all.g_var2);
}

#[test]
fn a_step_moves_every_held_gradient_by_the_change_of_the_score() {
    let rows = four_bins();
    let (from, to) = (0.4, -0.8);
    let sig = |f: f64| 1.0 / (1.0 + (-f).exp());
    for loss in [SgtLoss::Squared, SgtLoss::Logistic, SgtLoss::Softmax] {
        let mut leaf = SgtLeaf::new(from, 0, vec![1.0], true, loss);
        on_bins!(&mut leaf.observers, o => for r in &rows {
            o[0].update(r.x, r.g, r.h.into(), r.w, 32);
        }, ());
        let was = leaf.held(loss);
        // The newest rows are of the earlier ones' law, so the bins stay.
        let half = moments(&rows);
        leaf.step_to(to, half, half, params(loss));
        let moved = match loss {
            SgtLoss::Squared => to - from,
            SgtLoss::Logistic => sig(to) - sig(from),
            // A row's gradient moves by its own Hessian times the step.
            SgtLoss::Softmax => (to - from) * was.h_mean,
        };
        near(leaf.held(loss).g_mean, was.g_mean + moved);
    }
}

#[test]
fn a_followed_mean_is_read_from_the_first_target_only() {
    let p = SgtTreeParams {
        init_pred: None,
        ..params(SgtLoss::Squared)
    };
    let mut t = SgtTree::new(p);
    t.update_squared(&[0.5], 5.0, 1.0, p, u64::MAX);
    t.update_squared(&[0.5], 7.0, 1.0, p, u64::MAX);
    // As many rows spent on an attempt as have come since it.
    t.leaves[0].stats = t.leaves[0].since;
    t.update_squared(&[0.5], 11.0, 1.0, p, u64::MAX);
    assert_eq!(t.leaves[0].prediction, 5.0);
}

#[test]
fn a_spread_of_no_more_than_32_ulps_of_the_score_and_gradient_cuts_nothing() {
    // Gradients 1 +- 48 ulps of 1 by side, of a score of 1: under 64 ulps of
    // |score| + |mean|, the noise of one value rounded two ways.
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
    let t = attempted(p, &rows);
    assert_eq!((t.n_splits, t.n_node_updates), (0, 1));
}

#[test]
fn a_gradient_with_no_spread_leaves_a_provisional_leaf_as_it_was() {
    // Gradients of one value give no unit to read the rows in, so an attempt
    // returns before it sizes the bins: a followed mean, which is read about
    // its own mean, and a zero gradient, which has no size of its own.
    for (init, g) in [(None, 3.0), (Some(0.0), 0.0)] {
        let p = SgtTreeParams {
            init_pred: init,
            radius: None,
            ..params(SgtLoss::Squared)
        };
        let rows: Vec<Row> = (0..20).map(|i| row(f64::from(i % 4), g)).collect();
        let t = attempted(p, &rows);
        let provisional = on_bins!(&t.leaves[0].observers, o => o[0].provisional, false);
        assert!(provisional, "{init:?} {g}");
    }
}

#[test]
fn a_gradient_of_mean_zero_moves_nothing() {
    // The step is 0, which lowers no loss, though its test would pass.
    let rows = [row(0.5, 1.0), row(0.5, -1.0)];
    let t = attempted(params(SgtLoss::Squared), &rows);
    assert_eq!(t.n_node_updates, 0);
    assert_eq!(t.leaves[0].stats.n, 2.0);
}

#[test]
fn a_followed_mean_hands_each_side_of_an_adaptive_split_its_own_step() {
    let rows: Vec<Row> = (0..60)
        .map(|i| {
            let level = [-0.6, -0.4, 1.6][i % 3];
            row((i % 3) as f64 + 0.5, level + 0.3 * (1.3 * i as f64).sin())
        })
        .collect();
    let p = SgtTreeParams {
        init_pred: None,
        radius: None,
        lambda_value: 0.5,
        gamma: 0.0,
        delta: 0.5,
        ..params(SgtLoss::Squared)
    };
    let t = attempted(p, &rows);
    assert_eq!(t.n_splits, 1);
    // A followed mean starts from the leaf's own, `-shift`, and each side
    // steps from there by the Newton step of its rows about it.
    let shift = moments(&rows).g_mean;
    let (left, right): (Vec<Row>, Vec<Row>) =
        rows.iter().partition(|r| r.x <= t.branches[0].threshold);
    for (leaf, side) in [(0, left), (1, right)] {
        let step = -(moments(&side).g_mean - shift) / 1.5;
        near(t.leaves[leaf].prediction, -shift + step);
    }
}

#[test]
fn a_split_that_only_breaks_even_is_not_made() {
    // Every number is exact: four rows of gradient 1/2 in one bin and four of
    // -1/2 in the other, of a Hessian of 1/4 at a logit of 0. Each side steps
    // by 2 and loses 1/2 less, and the cost `2 gamma / n` of 8 rows at
    // `gamma = 2` is 1/2. A split needs `loss + cost < 0`.
    let rows: Vec<Row> = (0..8)
        .map(|i| {
            let side = f64::from(u8::from(i >= 4));
            row(0.5 + side, 0.5 - side)
        })
        .collect();
    for (gamma, splits) in [(2.0, 0), (1.999, 1)] {
        let p = SgtTreeParams {
            lambda_value: 0.0,
            gamma,
            delta: 0.5,
            ..params(SgtLoss::Logistic)
        };
        let t = attempted(p, &rows);
        assert_eq!(t.n_splits, splits, "{gamma}");
    }
}

#[test]
fn a_cut_of_no_gain_never_displaces_an_earlier_one() {
    // A later cut must win by more than a tie: gradients that are all zero
    // change no loss at any cut, to the bit.
    let mut o: SgtQoObserver<GradStats> = SgtQoObserver::new(1.0);
    for x in [0.5, 1.5, 2.5] {
        o.update(x, 0.0, 1.0.into(), 1.0, 32);
    }
    let read = LeafRead {
        shift: 0.0,
        unit: 1.0,
    };
    let (best, scored) = o.best_split(1.0.into(), 0.1, read, 0.0);
    let best = best.unwrap();
    assert_eq!((scored, best.loss_change, best.split_pos), (2, 0.0, 1));
}
