//! What a tree does at an attempt, held to the split worked out from the rows:
//! the loss a cut saves against its price, the two tests at `delta` over the
//! cuts, the steps, the caps, and what a restored tree must be.

use super::*;

/// `(features, target, weight)`.
type Row = (Vec<f64>, f64, f64);

fn params(n_features: usize) -> SgtTreeParams {
    SgtTreeParams {
        n_features,
        delta: 0.5,
        grace_period: 40.0,
        init_pred: Some(0.0),
        loss: SgtLoss::Squared,
        max_depth: DEFAULT_MAX_DEPTH,
        lambda_value: 0.0,
        gamma: 0.0,
        radius: Some(1.0),
        std_prop: 0.25,
        max_bins: 16,
    }
}

fn grow(rows: &[Row], p: SgtTreeParams) -> SgtTree {
    let mut t = SgtTree::new(p);
    for (x, y, w) in rows {
        t.update_squared(x, *y, *w, p, u64::MAX);
    }
    t
}

/// `n` rows of one feature alternating 0.5 and 1.5, the target stepping by
/// `gap` between them, with a little noise.
fn two_levels(n: usize, gap: f64, weights: bool) -> Vec<Row> {
    (0..n)
        .map(|i| {
            let x = if i % 2 == 0 { 0.5 } else { 1.5 };
            let y = 3.0 + if i % 2 == 0 { -gap } else { gap } + 0.7 * (1.3 * i as f64).sin();
            let w = if weights { 1.0 + (i % 3) as f64 } else { 1.0 };
            (vec![x], y, w)
        })
        .collect()
}

/// Kish's size of `rows`.
fn kish(rows: &[&Row]) -> f64 {
    let w: f64 = rows.iter().map(|r| r.2).sum();
    let w2: f64 = rows.iter().map(|r| r.2 * r.2).sum();
    w * w / w2
}

/// The split of the first feature at `at`, from the definitions: the mean
/// loss change in units of the gradient's spread, the larger of the two tests'
/// p values, the two children's values, and Kish's size.
struct Split {
    loss: f64,
    p: f64,
    /// The p value of the rows' own scatter, and that of the sides as one law.
    p_own: f64,
    p_one: f64,
    n: f64,
    left: f64,
    right: f64,
}

fn split_of(rows: &[Row], p: SgtTreeParams, at: f64) -> Split {
    let all: Vec<&Row> = rows.iter().collect();
    // Under squared error `g = pred - y`; a root that follows its mean holds
    // its value at the first target.
    let pred = p.init_pred.unwrap_or(rows[0].1);
    let w: f64 = all.iter().map(|r| r.2).sum();
    let w2: f64 = all.iter().map(|r| r.2 * r.2).sum();
    let n = w * w / w2;
    let gbar = all.iter().map(|r| r.2 * (pred - r.1)).sum::<f64>() / w;
    let var = all
        .iter()
        .map(|r| (r.2 * (pred - r.1 - gbar)).powi(2))
        .sum::<f64>()
        / w2
        / (1.0 - 1.0 / n);
    let sd = var.sqrt();
    let shift = if p.init_pred.is_none() { gbar } else { 0.0 };
    let g = |r: &Row| (pred - r.1 - shift) / sd;
    let step = |side: &[&Row]| {
        let ws: f64 = side.iter().map(|r| r.2).sum();
        let m = side.iter().map(|r| r.2 * g(r)).sum::<f64>() / ws;
        -m / (1.0 + p.lambda_value)
    };
    let v0 = step(&all);
    let (l, r): (Vec<&Row>, Vec<&Row>) = rows.iter().partition(|r| r.0[0] <= at);
    let (vl, vr) = (step(&l), step(&r));
    let change = |side: &[&Row], v: f64| {
        side.iter()
            .map(|r| r.2 * ((v - v0) * g(r) + (v * v - v0 * v0) / 2.0))
            .sum::<f64>()
    };
    let loss = (change(&l, vl) + change(&r, vr)) / w;
    // The slope along each side's change, at its start.
    let d: Vec<(f64, f64)> = [(&l, vl), (&r, vr)]
        .into_iter()
        .flat_map(|(side, v)| side.iter().map(move |r| ((v - v0) * (g(r) + v0), r.2)))
        .collect();
    let mean = d.iter().map(|d| d.1 * d.0).sum::<f64>() / w;
    let own =
        d.iter().map(|d| (d.1 * (d.0 - mean)).powi(2)).sum::<f64>() / (w * w * (1.0 - 1.0 / n));
    let f_own = mean * mean / own;
    // The sides as one law.
    let (mut s2, mut charge) = (0.0, 0.0);
    for (side, v) in [(&l, vl), (&r, vr)] {
        let ws: f64 = side.iter().map(|r| r.2).sum();
        let mr = side.iter().map(|r| r.2 * (g(r) + v0)).sum::<f64>() / ws;
        s2 += side
            .iter()
            .map(|r| (r.2 * (g(r) + v0 - mr)).powi(2))
            .sum::<f64>();
        let sw2: f64 = side.iter().map(|r| r.2 * r.2).sum();
        charge += sw2 * (v - v0) * (v - v0);
    }
    let pooled = s2 / w2 / (1.0 - 2.0 / n);
    let f_one = mean * mean / (pooled * charge / (w * w));
    let p_own = f_sf(f_own, 1.0, n - 1.0);
    let p_one = f_sf(f_one, 1.0, n - 2.0);
    let parent = pred - shift;
    Split {
        loss,
        p: p_own.max(p_one),
        p_own,
        p_one,
        n,
        left: parent + vl * sd,
        right: parent + vr * sd,
    }
}

fn near(got: f64, want: f64) {
    assert!(
        (got - want).abs() <= 1e-9 * want.abs().max(1.0),
        "{got} {want}"
    );
}

#[test]
fn a_leaf_splits_between_its_two_levels_into_their_means() {
    for init in [Some(0.0), None] {
        for weights in [false, true] {
            for lambda in [0.0, 0.5] {
                let mut p = params(1);
                p.init_pred = init;
                p.lambda_value = lambda;
                let rows = two_levels(if weights { 48 } else { 40 }, 1.0, weights);
                let all: Vec<&Row> = rows.iter().collect();
                p.grace_period = kish(&all);
                let want = split_of(&rows, p, 1.0);
                let t = grow(&rows, p);
                assert_eq!((t.n_splits, t.branches.len()), (1, 1), "{init:?} {weights}");
                assert_eq!((t.branches[0].feature, t.branches[0].threshold), (0, 1.0));
                assert_eq!(
                    (t.root, t.branches[0].left, t.branches[0].right),
                    (0, -1, -2)
                );
                near(t.predict_raw(&[0.5], p), want.left);
                near(t.predict_raw(&[1.5], p), want.right);
                // Both children are one deeper and hold nothing yet.
                for leaf in &t.leaves {
                    assert_eq!((leaf.depth, leaf.active), (1, true));
                    assert_eq!((leaf.stats.n, leaf.since.n), (0.0, 0.0));
                }
            }
        }
    }
}

/// A split must save more than `2 gamma / n` of loss.
#[test]
fn a_split_pays_two_gamma_over_kishs_rows() {
    for weights in [false, true] {
        let rows = two_levels(48, 0.45, weights);
        let all: Vec<&Row> = rows.iter().collect();
        let mut p = params(1);
        p.grace_period = kish(&all);
        p.delta = 0.999;
        let want = split_of(&rows, p, 1.0);
        let gamma = -want.loss * want.n / 2.0;
        assert!(gamma > 0.0 && want.p < 0.999);
        p.gamma = gamma * (1.0 - 1e-6);
        assert_eq!(grow(&rows, p).n_splits, 1, "{weights}");
        p.gamma = gamma * (1.0 + 1e-6);
        assert_eq!(grow(&rows, p).n_splits, 0, "{weights}");
    }
}

/// Each test is at `delta` over the number of cuts scored: two features, each
/// of two bins, is two cuts.
#[test]
fn a_split_passes_both_tests_at_delta_over_the_cuts() {
    for weights in [false, true] {
        for gap in [0.2, 0.5] {
            let mut rows = two_levels(48, gap, weights);
            let all: Vec<&Row> = rows.iter().collect();
            let mut p = params(1);
            p.grace_period = kish(&all);
            let want = split_of(&rows, p, 1.0);
            // A second feature that says nothing about the target.
            for (i, r) in rows.iter_mut().enumerate() {
                r.0.push(if i % 4 < 2 { 0.5 } else { 1.5 });
            }
            p.n_features = 2;
            for (cuts, delta, splits) in [
                (2.0, want.p * 2.0 * (1.0 + 1e-6), 1),
                (2.0, want.p * 2.0 * (1.0 - 1e-6), 0),
            ] {
                p.delta = delta;
                assert!(delta < 1.0, "{delta} {cuts}");
                let t = grow(&rows, p);
                assert_eq!(t.n_splits, splits, "{gap} {weights} {delta}");
                if splits == 1 {
                    assert_eq!(t.branches[0].feature, 0);
                }
            }
        }
    }
}

/// Where the fewer rows are the noisier, the test on each row's own scatter is
/// the one that binds: pooled with the many, their noise looks small.
#[test]
fn a_split_waits_for_the_test_on_its_own_scatter() {
    let mut rows: Vec<Row> = (0..48)
        .map(|i| {
            let t = 1.3 * f64::from(i);
            if i % 6 == 0 {
                (vec![0.5], 1.6 + 2.0 * t.sin(), 1.0)
            } else {
                (vec![1.5], 0.1 * t.sin(), 1.0)
            }
        })
        .collect();
    let mut p = params(1);
    p.grace_period = 48.0;
    let want = split_of(&rows, p, 1.0);
    assert!(
        want.p_own > 1e3 * want.p_one,
        "{} {}",
        want.p_own,
        want.p_one
    );
    // A second feature that says nothing about the target: two cuts.
    for (i, r) in rows.iter_mut().enumerate() {
        r.0.push(if i % 4 < 2 { 0.5 } else { 1.5 });
    }
    p.n_features = 2;
    for (factor, splits) in [(1.0 + 1e-6, 1), (1.0 - 1e-6, 0)] {
        p.delta = 2.0 * want.p_own * factor;
        let t = grow(&rows, p);
        assert_eq!(t.n_splits, splits, "{}", p.delta);
        if splits == 1 {
            assert_eq!(t.branches[0].feature, 0);
        }
    }
}

/// Of two features that cut the rows alike, the first is taken.
#[test]
fn a_split_of_two_features_that_tie_takes_the_first() {
    let mut rows = two_levels(48, 1.0, true);
    for r in &mut rows {
        r.0.push(r.0[0]);
    }
    let mut p = params(2);
    p.grace_period = kish(&rows.iter().collect::<Vec<_>>());
    let t = grow(&rows, p);
    assert_eq!((t.n_splits, t.branches[0].feature), (1, 0));
    // The better one wherever it sits: the level is now noisy, the side of 3
    // the target falls on is not.
    let mut rows = two_levels(48, 0.5, true);
    for r in &mut rows {
        r.0 = vec![r.0[0], 0.5 + f64::from(u8::from(r.1 > 3.0))];
    }
    let t = grow(&rows, p);
    assert_eq!((t.n_splits, t.branches[0].feature), (1, 1));
    for r in &mut rows {
        r.0.swap(0, 1);
    }
    let t = grow(&rows, p);
    assert_eq!((t.n_splits, t.branches[0].feature), (1, 0));
}

/// Each child of a first split splits again, and the parent's links move from
/// its leaves to their branches.
#[test]
fn a_childs_split_hangs_from_its_parent() {
    // Four levels of one feature: split at 2, then each half again.
    let rows: Vec<Row> = (0..2000)
        .map(|i| {
            let x = f64::from(i % 4) + 0.5;
            let y = [-9.0, -7.0, 7.0, 9.0][(i % 4) as usize] + 0.3 * (1.7 * f64::from(i)).sin();
            (vec![x], y, 1.0)
        })
        .collect();
    let mut p = params(1);
    p.delta = 1e-4;
    p.grace_period = 200.0;
    let t = grow(&rows, p);
    assert_eq!((t.n_splits, t.branches.len(), t.leaves.len()), (3, 3, 4));
    assert_eq!(t.branches[0].threshold, 2.0);
    assert!(t.branches[0].left > 0 && t.branches[0].right > 0);
    assert!(t.has_shape(p));
    for (i, want) in [-9.0, -7.0, 7.0, 9.0].into_iter().enumerate() {
        near_within(t.predict_raw(&[i as f64 + 0.5], p), want, 0.1);
    }
    for leaf in &t.leaves {
        assert_eq!(leaf.depth, 2);
    }
}

fn near_within(got: f64, want: f64, tol: f64) {
    assert!((got - want).abs() <= tol, "{got} {want}");
}

#[test]
fn a_leaf_that_cannot_split_steps_to_its_shrunk_mean() {
    // A constant feature has no cut. The step is `-mean g / (1 + lambda)`.
    let rows: Vec<Row> = (0..40)
        .map(|i| (vec![1.0], 5.0 + 0.3 * f64::from(i).sin(), 1.0))
        .collect();
    let mean = rows.iter().map(|r| r.1).sum::<f64>() / 40.0;
    for lambda in [0.0, 0.25, 3.0] {
        let mut p = params(1);
        p.lambda_value = lambda;
        let t = grow(&rows, p);
        near(t.predict_raw(&[1.0], p), mean / (1.0 + lambda));
        assert_eq!((t.n_node_updates, t.n_splits), (1, 0));
        // It starts its own statistics again and keeps its bins.
        assert_eq!(t.leaves[0].own(), GradHessStats::default());
        assert_eq!(t.leaves[0].held(p.loss).n, 40.0);
    }
    // A mean the rows' noise does not tell from 0 takes no step.
    let flat: Vec<Row> = (0..40)
        .map(|i| (vec![1.0], if i % 2 == 0 { 1.0 } else { -1.0 }, 1.0))
        .collect();
    let t = grow(&flat, params(1));
    assert_eq!(
        (t.n_node_updates, t.predict_raw(&[1.0], params(1))),
        (0, 0.0)
    );
}

/// A step is one test at `delta`, on 1 and `n - 1` degrees of freedom.
#[test]
fn a_step_passes_the_test_at_delta() {
    let rows: Vec<Row> = (0..40)
        .map(|i| {
            (
                vec![1.0],
                0.2 + 0.9 * f64::from(i).sin(),
                1.0 + f64::from(i % 3),
            )
        })
        .collect();
    let w: f64 = rows.iter().map(|r| r.2).sum();
    let w2: f64 = rows.iter().map(|r| r.2 * r.2).sum();
    let n = w * w / w2;
    let mean = rows.iter().map(|r| r.2 * r.1).sum::<f64>() / w;
    let var = rows
        .iter()
        .map(|r| (r.2 * (r.1 - mean)).powi(2))
        .sum::<f64>()
        / (w * w * (1.0 - 1.0 / n));
    let p_value = f_sf(mean * mean / var, 1.0, n - 1.0);
    let mut p = params(1);
    p.grace_period = n;
    for (delta, steps) in [(p_value * (1.0 + 1e-6), 1), (p_value * (1.0 - 1e-6), 0)] {
        p.delta = delta;
        assert_eq!(grow(&rows, p).n_node_updates, steps, "{delta}");
    }
}

/// Grace is Kish's count of the rows since the last attempt.
#[test]
fn an_attempt_comes_at_kishs_grace_period() {
    let rows: Vec<Row> = (0..30)
        .map(|i| (vec![1.0], 5.0 + 0.1 * f64::from(i).sin(), 1.0))
        .collect();
    let mut p = params(1);
    p.grace_period = 20.0;
    assert_eq!(grow(&rows[..19], p).n_node_updates, 0);
    assert_eq!(grow(&rows[..20], p).n_node_updates, 1);
    assert_eq!(grow(&rows[..20], p).leaves[0].since.n, 0.0);
    // Uneven weights count as fewer rows.
    let heavy: Vec<Row> = rows
        .iter()
        .enumerate()
        .map(|(i, r)| (r.0.clone(), r.1, if i == 0 { 30.0 } else { 1.0 }))
        .collect();
    assert_eq!(grow(&heavy[..25], p).n_node_updates, 0);
}

/// A logistic leaf's Newton step, `-mean g / (mean h + lambda)`.
#[test]
fn a_logistic_leaf_steps_by_its_hessians() {
    let mut p = params(1);
    p.loss = SgtLoss::Logistic;
    p.lambda_value = 0.3;
    p.grace_period = 30.0;
    let mut t = SgtTree::new(p);
    let rows: Vec<(f64, f64)> = (0..30)
        .map(|i| (-0.5 + 0.1 * f64::from(i).sin(), 0.25))
        .collect();
    for &(g, h) in &rows {
        t.update_with_grad_hess(&[1.0], g, h.into(), 1.0, p, u64::MAX);
    }
    let g = rows.iter().map(|r| r.0).sum::<f64>() / 30.0;
    near(t.predict_raw(&[1.0], p), -g / (0.25 + 0.3));
    assert_eq!(t.n_node_updates, 1);
}

#[test]
fn a_root_without_a_start_predicts_its_weighted_mean() {
    let rows = two_levels(20, 1.0, true);
    let mut p = params(1);
    p.init_pred = None;
    p.grace_period = 1e9;
    let w: f64 = rows.iter().map(|r| r.2).sum();
    let mean = rows.iter().map(|r| r.2 * r.1).sum::<f64>() / w;
    assert_eq!(grow(&[], p).predict_raw(&[0.5], p), 0.0);
    let t = grow(&rows, p);
    near(t.predict_raw(&[0.5], p), mean);
    // The mean is held as a distance from the first target.
    assert_eq!(t.leaves[0].prediction, rows[0].1);
    // Half the rows folded into `stats` at an attempt read the same.
    let mut t = grow(&rows[..10], p);
    let leaf = &mut t.leaves[0];
    leaf.stats = std::mem::take(&mut leaf.since);
    for (x, y, w) in &rows[10..] {
        t.update_squared(x, *y, *w, p, u64::MAX);
    }
    near(t.predict_raw(&[0.5], p), mean);
    // A target past the range of the difference is passed over.
    let mut far = grow(&rows, p);
    let held = far.leaves[0].since;
    far.update_squared(&[0.5], f64::INFINITY, 1.0, p, u64::MAX);
    assert_eq!(far.leaves[0].since, held);
    // A tree given a start stays at it until it steps.
    assert!(!grow(&[], params(1)).follows_mean(params(1)));
    assert!(grow(&[], p).follows_mean(p));
}

/// A leaf of no spread at all takes no cut, and reads its mean in its own
/// size.
#[test]
fn a_constant_gradient_splits_nothing_and_steps_to_it() {
    let rows: Vec<Row> = (0..40)
        .map(|i| (vec![f64::from(i % 2) + 0.5], 4.0, 1.0))
        .collect();
    let t = grow(&rows, params(1));
    assert_eq!((t.n_splits, t.n_node_updates), (0, 1));
    near(t.predict_raw(&[0.5], params(1)), 4.0);
    // A spread of less than 32 units in the last place of the score is its
    // rounding; one above it is not.
    for (ulps, splits) in [(16.0, 0), (64.0, 1)] {
        let rows: Vec<Row> = (0..40)
            .map(|i| {
                let y = 1.0 + f64::from(i % 2) * ulps * f64::EPSILON;
                (vec![f64::from(i % 2) + 0.5], y, 1.0)
            })
            .collect();
        let mut p = params(1);
        p.init_pred = Some(1.0);
        assert_eq!(grow(&rows, p).n_splits, splits, "{ulps}");
    }
}

#[test]
fn an_attempt_of_one_effective_row_does_nothing() {
    let mut p = params(1);
    p.grace_period = 1.0;
    let t = grow(&two_levels(1, 1.0, false), p);
    assert_eq!((t.n_splits, t.n_node_updates), (0, 0));
}

/// The split is refused past `max_depth`, or where the structure with one
/// more split would not fit the budget.
#[test]
fn a_split_needs_depth_and_room() {
    let rows = two_levels(40, 1.0, false);
    let p = params(1);
    for (depth, splits) in [(0, 0), (1, 1)] {
        let mut p = p;
        p.max_depth = depth;
        assert_eq!(grow(&rows, p).n_splits, splits, "{depth}");
    }
    let need = sgt_tree_struct_bytes(1, 2, 1, false);
    for (budget, splits) in [(need, 1), (need - 1, 0)] {
        let mut t = SgtTree::new(p);
        for (x, y, w) in &rows {
            t.update_squared(x, *y, *w, p, budget);
        }
        assert_eq!(t.n_splits, splits, "{budget}");
        if splits == 1 {
            // With no room for their bins the children are inactive.
            assert_eq!(t.active_leaves(), 0);
        }
    }
    // Room for the structure and one child's bins: the children are born
    // active and the cap drops all but one.
    let reserve = sgt_obs_reserve(1, p.max_bins, false);
    for (budget, active) in [
        (need + reserve - 1, 0),
        (need + reserve, 1),
        (need + 2 * reserve, 2),
    ] {
        let mut t = SgtTree::new(p);
        for (x, y, w) in &rows {
            t.update_squared(x, *y, *w, p, budget);
        }
        assert_eq!(t.active_leaves(), active, "{budget}");
        assert_eq!(t.reserved_bytes(p), need + active as u64 * reserve);
    }
}

#[test]
fn the_cap_drops_the_leaves_of_least_promise() {
    let mut p = params(1);
    p.max_bins = 8;
    let rows = two_levels(40, 1.0, false);
    let mut t = grow(&rows, p);
    assert_eq!(t.active_leaves(), 2);
    // The leaf whose rows vary more holds the more promise.
    for (x, y, w) in [
        (1.5, 9.0, 1.0),
        (1.5, -9.0, 1.0),
        (0.5, 1.0, 1.0),
        (0.5, 1.2, 1.0),
    ] {
        t.update_squared(&[x], y, w, p, u64::MAX);
    }
    let promises: Vec<f64> = t.leaves.iter().map(|l| l.promise(p.loss)).collect();
    assert!(promises[1] > promises[0], "{promises:?}");
    let reserve = sgt_obs_reserve(1, p.max_bins, false);
    let structure = sgt_tree_struct_bytes(1, 2, 1, false);
    t.enforce_cap(p, structure + reserve);
    let active: Vec<bool> = t.leaves.iter().map(|l| l.active).collect();
    assert_eq!(active, [false, true]);
    assert_eq!(t.leaves[0].observers, Bins::None);
    // No room for any: all go. A budget of the structure alone does too.
    let mut t2 = t.clone();
    t2.enforce_cap(p, structure);
    assert_eq!(t2.active_leaves(), 0);
    let mut t2 = t.clone();
    t2.enforce_cap(p, 0);
    assert_eq!(t2.active_leaves(), 0);
    // Room enough leaves them.
    t2 = grow(&rows, p);
    t2.enforce_cap(p, structure + 2 * reserve);
    assert_eq!(t2.active_leaves(), 2);
    // Of equals, the first goes.
    let mut t2 = grow(&rows, p);
    for l in &mut t2.leaves {
        l.since = GradHessStats::default();
    }
    t2.enforce_cap(p, structure + reserve);
    assert_eq!(
        t2.leaves.iter().map(|l| l.active).collect::<Vec<_>>(),
        [false, true]
    );
}

#[test]
fn a_leaf_counts_its_observers_and_is_promised_by_its_scatter() {
    let p = params(2);
    let rows: Vec<Row> = (0..10)
        .map(|i| {
            (
                vec![f64::from(i % 3) + 0.5, 0.5],
                f64::from(i % 5),
                1.0 + f64::from(i % 2),
            )
        })
        .collect();
    let t = grow(&rows, p);
    let leaf = &t.leaves[0];
    assert_eq!(leaf.obs_bytes(), 34 * 2 + 56 * (3 + 1));
    assert_eq!(
        t.state_bytes(p),
        sgt_tree_struct_bytes(2, 1, 0, false) + 68 + 224
    );
    let held = leaf.held(p.loss);
    near(leaf.promise(p.loss), held.n * held.g_var2);
    assert!(leaf.promise(p.loss) > 0.0);
    near(held.n, rows.iter().map(|r| r.2).sum());
    // Without bins, what the leaf holds is its own.
    let mut off = leaf.clone();
    off.deactivate();
    assert_eq!(off.held(p.loss), off.own());
    assert_eq!((off.obs_bytes(), off.active), (0, false));
    let mut own = leaf.own();
    own = own.merge(GradHessStats::default());
    assert_eq!(own, leaf.own());
}

#[test]
fn a_step_moves_the_bins_with_the_score() {
    let p = params(1);
    let rows = two_levels(10, 1.0, false);
    let mut t = grow(&rows, p);
    let leaf = &mut t.leaves[0];
    let before = leaf.held(p.loss);
    leaf.stats = GradHessStats::default();
    leaf.since = GradHessStats::default();
    leaf.step_to(0.5, GradHessStats::default(), GradHessStats::default(), p);
    assert_eq!(leaf.prediction, 0.5);
    near(leaf.held(p.loss).g_mean, before.g_mean + 0.5);
    near(leaf.held(p.loss).g_var2, before.g_var2);
}

/// Restarting a leaf sizes its bins from the bins it had.
#[test]
fn a_restart_sizes_the_bins_from_those_held() {
    let rows: Vec<Row> = (0..30)
        .map(|i| (vec![(f64::from(i) * 0.83).sin() * 5.0], 0.0, 1.0))
        .collect();
    // Fixed radius: `std_prop` deviations of the feature.
    let mut p = params(1);
    p.std_prop = 0.5;
    let mut t = grow(&rows, p);
    let w2 = t.leaves[0].held(p.loss).w2;
    let xs: Vec<f64> = rows.iter().map(|r| r.0[0]).collect();
    let mean = xs.iter().sum::<f64>() / 30.0;
    let sd = (xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (30.0 - w2 / 30.0)).sqrt();
    t.leaves[0].restart(p);
    near(t.leaves[0].radii[0], 0.5 * sd);
    assert_eq!(t.leaves[0].held(p.loss), t.leaves[0].own());
    // Adaptive: `c` spreads of the bins, `c = std_prop`.
    let mut p = params(1);
    p.radius = None;
    p.std_prop = 0.5;
    p.grace_period = 25.0;
    let mut t = grow(&rows, p);
    let Bins::Grad(o) = &t.leaves[0].observers else {
        panic!("squared error holds gradients alone")
    };
    let want = SgtQoObserver::child_radius_from_slice(&o[0].slots, 0.5);
    assert!(want > 0.0);
    t.leaves[0].restart(p);
    assert_eq!(t.leaves[0].radii[0], want);
    // An inactive leaf keeps its widths.
    let mut off = t.leaves[0].clone();
    off.deactivate();
    off.restart(p);
    assert_eq!(off.radii[0], want);
    // One bin has no spread: the width stays.
    let one: Vec<Row> = (0..5).map(|_| (vec![2.0], 0.0, 1.0)).collect();
    let mut t = grow(&one, params(1));
    let mut p = params(1);
    p.radius = None;
    t.leaves[0].observers = Bins::new(&[0.25], p.loss);
    t.leaves[0].radii = vec![0.25];
    on_bins!(&mut t.leaves[0].observers, o => o[0].update(2.0, 1.0, 1.0.into(), 1.0, 8), ());
    t.leaves[0].restart(p);
    assert_eq!(t.leaves[0].radii[0], 0.25);
}

#[test]
fn an_adaptive_tree_freezes_and_splits_its_exact_values() {
    let mut p = params(1);
    p.radius = None;
    p.grace_period = 40.0;
    let t = grow(&two_levels(40, 1.0, false), p);
    assert_eq!(t.n_splits, 1);
    // Two values of equal count are half their gap apart at the quantiles, so
    // the width is `0.25 * 0.5`, and the cut the upper edge of 0.5's bin.
    near(t.branches[0].threshold, 0.625);
    // Each child's grid is read from the bins on its side: one value each, so
    // none, and the children start exact.
    assert_eq!(t.leaves[0].radii, [0.0]);
    assert_eq!(t.leaves[1].radii, [0.0]);
    let mut p = params(2);
    p.radius = None;
    p.grace_period = 80.0;
    let rows: Vec<Row> = (0..80)
        .map(|i| {
            let x = f64::from(i % 8);
            let y = if x > 3.5 { 1.0 } else { -1.0 } + 0.01 * f64::from(i).sin();
            (vec![x, f64::from(i % 5)], y, 1.0)
        })
        .collect();
    let t = grow(&rows, p);
    assert_eq!((t.n_splits, t.branches[0].feature), (1, 0));
    // Ten rows of each of 0..8: the quantiles at Phi(-1) and Phi(1) of the 80
    // lie between the ranks of 0 and 1 and of 6 and 7, so the width is a
    // quarter of half their gap, and the cut the upper edge of 3's bin.
    let phi = 0.158_655_253_931_457_07_f64;
    let (lo, hi) = ((80.0 * phi - 5.0) / 10.0, (80.0 * (1.0 - phi) - 5.0) / 10.0);
    let width = 0.25 * (hi - lo) / 2.0;
    near(
        t.branches[0].threshold,
        width * ((3.0 / width).floor() + 1.0),
    );
    // The parent's width is under the values' gap of 1, so its bins are one a
    // value: four of ten rows each side. Their quantiles at Phi(-1) and
    // Phi(1) of the 40 rows lie between the ranks of the first two and of the
    // last two, and the child's width is `c = std_prop` of half the gap.
    assert!(width < 1.0);
    let (lo, hi) = (
        (40.0 * phi - 5.0) / 10.0,
        2.0 + (40.0 * (1.0 - phi) - 25.0) / 10.0,
    );
    let child = 0.25 * (hi - lo) / 2.0;
    for leaf in &t.leaves {
        near(leaf.radii[0], child);
        assert!(leaf.radii[1] > 0.0);
    }
}

#[test]
fn a_fixed_radius_childs_width_is_std_prop_deviations() {
    let rows = two_levels(40, 1.0, false);
    let t = grow(&rows, params(1));
    let xs: Vec<f64> = rows.iter().map(|r| r.0[0]).collect();
    let mean = xs.iter().sum::<f64>() / 40.0;
    let sd = (xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 39.0).sqrt();
    for leaf in &t.leaves {
        near(leaf.radii[0], 0.25 * sd);
    }
}

#[test]
fn each_loss_holds_its_own_hessians() {
    assert!(SgtLoss::Softmax.hessians());
    assert!(!SgtLoss::Squared.hessians() && !SgtLoss::Logistic.hessians());
    for f in [0.0, 0.7, -2.0] {
        assert_eq!(SgtLoss::Squared.leaf_hessian(f), 1.0);
        let p = 1.0 / (1.0 + libm::exp(-f));
        near(SgtLoss::Logistic.leaf_hessian(f), p * (1.0 - p));
    }
    for (loss, hess) in [
        (SgtLoss::Squared, false),
        (SgtLoss::Logistic, false),
        (SgtLoss::Softmax, true),
    ] {
        let got = matches!(Bins::new(&[1.0, 1.0], loss), Bins::GradHess(_));
        assert_eq!(got, hess);
        let observers = SgtLeaf::new(0.0, 0, vec![1.0], true, loss).observers;
        assert_eq!(matches!(observers, Bins::GradHess(_)), hess);
    }
    assert_eq!(
        SgtLeaf::new(0.0, 0, vec![1.0], false, SgtLoss::Squared).observers,
        Bins::None
    );
}

#[test]
fn the_reserve_is_every_bin_full() {
    for (features, bins) in [(1, 2), (3, 64)] {
        let (f, b) = (features as u64, bins as u64);
        assert_eq!(
            sgt_obs_reserve(features, bins, false),
            f * (34 + b * (16 + 40))
        );
        assert_eq!(
            sgt_obs_reserve(features, bins, true),
            f * (34 + b * (16 + 88))
        );
    }
    for (hessians, leaf) in [(false, 155), (true, 187)] {
        assert_eq!(
            sgt_tree_struct_bytes(3, 4, 3, hessians),
            32 + 20 * 3 + (leaf + 8 * 3) * 4
        );
    }
    let mut p = params(1);
    let t = grow(&two_levels(40, 1.0, false), p);
    p.max_bins = 4;
    let want = sgt_tree_struct_bytes(1, 2, 1, false) + 2 * sgt_obs_reserve(1, 4, false);
    assert_eq!(t.reserved_bytes(p), want);
}

/// A tree of one split, sound under `p`.
fn sound() -> (SgtTree, SgtTreeParams) {
    let p = params(1);
    let t = grow(&two_levels(40, 1.0, false), p);
    assert!(t.has_shape(p));
    (t, p)
}

#[test]
fn a_restored_tree_needs_one_leaf_more_than_its_branches() {
    let (t, p) = sound();
    let mut bad = t.clone();
    bad.leaves.push(bad.leaves[0].clone());
    assert!(!bad.has_shape(p));
    let mut bad = t.clone();
    bad.leaves.pop();
    assert!(!bad.has_shape(p));
    let mut bad = t.clone();
    bad.leaves.clear();
    bad.branches.clear();
    bad.root = -1;
    assert!(!bad.has_shape(p));
}

#[test]
fn a_restored_tree_links_every_node_once() {
    let (t, p) = sound();
    for (left, right) in [(-1, -1), (-3, -2), (0, -2), (1, -2)] {
        let mut bad = t.clone();
        bad.branches[0].left = left;
        bad.branches[0].right = right;
        assert!(!bad.has_shape(p), "{left} {right}");
    }
    for root in [-1, 1] {
        let mut bad = t.clone();
        bad.root = root;
        assert!(!bad.has_shape(p), "{root}");
    }
    let mut bad = t.clone();
    bad.branches[0].feature = 1;
    assert!(!bad.has_shape(p));
    for threshold in [f64::NAN, f64::INFINITY] {
        let mut bad = t.clone();
        bad.branches[0].threshold = threshold;
        assert!(!bad.has_shape(p), "{threshold}");
    }
    let mut shallow = p;
    shallow.max_depth = 1;
    assert!(t.has_shape(shallow));
    shallow.max_depth = 0;
    assert!(!t.has_shape(shallow));
}

#[test]
fn a_restored_leaf_is_sound_in_every_part() {
    let (t, p) = sound();
    let broken = |f: &dyn Fn(&mut SgtLeaf)| {
        let mut bad = t.clone();
        f(&mut bad.leaves[1]);
        !bad.has_shape(p)
    };
    assert!(broken(&|l| l.depth = 2));
    assert!(broken(&|l| l.prediction = f64::NAN));
    assert!(broken(&|l| l.prediction = f64::INFINITY));
    assert!(broken(&|l| l.since.n = -1.0));
    assert!(broken(&|l| l.stats.n = -1.0));
    assert!(broken(&|l| l.radii.push(1.0)));
    for r in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(broken(&|l| l.radii[0] = r), "{r}");
    }
    // Active with no bins, or inactive with them.
    assert!(broken(&|l| l.observers = Bins::None));
    assert!(broken(&|l| l.active = false));
    assert!(!broken(&|l| l.deactivate()));
    // Bins of the wrong kind, count or soundness.
    assert!(broken(
        &|l| l.observers = Bins::new(&[1.0], SgtLoss::Softmax)
    ));
    assert!(broken(&|l| l.observers = Bins::new(&[1.0, 1.0], p.loss)));
    assert!(broken(&|l| l.observers = Bins::new(&[0.0], p.loss)));
}

#[test]
fn a_restored_softmax_leaf_holds_hessians() {
    let mut p = params(1);
    p.loss = SgtLoss::Softmax;
    let t = SgtTree::new(p);
    assert!(t.has_shape(p));
    let mut bad = t.clone();
    bad.leaves[0].observers = Bins::new(&[1.0], SgtLoss::Squared);
    assert!(!bad.has_shape(p));
    let mut bad = t.clone();
    bad.leaves[0].observers = Bins::new(&[1.0, 1.0], SgtLoss::Softmax);
    assert!(!bad.has_shape(p));
    let mut bad = t.clone();
    bad.leaves[0].observers = Bins::new(&[0.0], SgtLoss::Softmax);
    assert!(!bad.has_shape(p));
    let mut q = params(1);
    q.radius = None;
    assert!(SgtTree::new(q).has_shape(q));
    let mut bad = SgtTree::new(q);
    bad.leaves[0].radii[0] = -1.0;
    assert!(!bad.has_shape(q));
}

/// The settings the shared check reads, at a set of values it takes.
struct Settings {
    n_features: usize,
    delta: f64,
    grace: f64,
    init: Option<f64>,
    depth: Option<usize>,
    lambda: f64,
    gamma: f64,
    radius: Option<f64>,
    std_prop: f64,
    bins: usize,
    min_weight: f64,
    min_bytes: u64,
}

/// What the check says of the settings `change` leaves, under a cap of 100.
fn refused(change: impl Fn(&mut Settings)) -> Option<String> {
    let mut s = Settings {
        n_features: 2,
        delta: 0.1,
        grace: 10.0,
        init: None,
        depth: None,
        lambda: 0.0,
        gamma: 0.0,
        radius: None,
        std_prop: 0.0,
        bins: 2,
        min_weight: 0.0,
        min_bytes: 100,
    };
    change(&mut s);
    let mut no = crate::Refusals::new();
    validate_sgt_common(
        "sgt_regressor",
        s.n_features,
        s.delta,
        s.grace,
        s.init,
        s.depth,
        s.lambda,
        s.gamma,
        s.radius,
        s.std_prop,
        s.bins,
        s.min_weight,
        None,
        s.min_bytes,
        100,
        &mut no,
    );
    no.finish().err()
}

#[test]
fn each_setting_is_refused_outside_its_range_and_taken_at_its_edge() {
    let ok = |change: &dyn Fn(&mut Settings)| assert_eq!(refused(change), None);
    let no = |change: &dyn Fn(&mut Settings), what: &str| {
        let msg = refused(change).unwrap_or_else(|| panic!("{what} taken"));
        assert!(msg.contains(what), "{msg}");
    };
    ok(&|_| {});
    no(&|s| s.n_features = 0, "at least one feature");
    for d in [0.0, 1.0, -0.5, f64::NAN, f64::INFINITY] {
        no(&|s| s.delta = d, "delta");
    }
    for g in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        no(&|s| s.grace = g, "grace_period");
    }
    no(&|s| s.init = Some(f64::INFINITY), "init_pred");
    ok(&|s| s.init = Some(3.0));
    ok(&|s| s.depth = Some(DEFAULT_MAX_DEPTH));
    no(&|s| s.depth = Some(DEFAULT_MAX_DEPTH + 1), "max_depth");
    for l in [-1.0, f64::INFINITY] {
        no(&|s| s.lambda = l, "lambda_value");
    }
    ok(&|s| s.lambda = 2.0);
    for g in [-1.0, f64::NAN] {
        no(&|s| s.gamma = g, "gamma");
    }
    ok(&|s| s.gamma = 2.0);
    for r in [0.0, -1.0, f64::INFINITY] {
        no(&|s| s.radius = Some(r), "radius");
    }
    ok(&|s| s.radius = Some(0.5));
    for v in [-0.1, f64::NAN] {
        no(&|s| s.std_prop = v, "std_prop");
    }
    no(&|s| s.bins = 1, "max_bins");
    ok(&|s| s.bins = 2);
    no(&|s| s.min_weight = -1.0, "min_weight");
    // The least state past the cap, only where the shape is one to size.
    no(&|s| s.min_bytes = 101, "bytes");
    ok(&|s| s.min_bytes = 100);
    for bad in [
        refused(|s| (s.min_bytes, s.n_features) = (101, 0)),
        refused(|s| (s.min_bytes, s.bins) = (101, 1)),
    ] {
        let msg = bad.unwrap();
        assert!(!msg.contains("bytes"), "{msg}");
    }
}
