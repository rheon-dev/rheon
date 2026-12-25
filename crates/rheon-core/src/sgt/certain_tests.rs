//! The Hessian a row brings to a step where its leaf is certain.

use super::classifier::margin;
use super::*;

/// `ln(1 + e^z)`.
fn softplus(z: f64) -> f64 {
    z.max(0.0) + (-z.abs()).exp().ln_1p()
}

fn hessian(m: f64) -> f64 {
    let e = (-m.abs()).exp();
    e / ((1.0 + e) * (1.0 + e))
}

fn bound(m: f64) -> f64 {
    (0.5 * m).tanh() / (2.0 * m)
}

/// The greatest need of the bound is at 3.28 for a tree a class and at 4.46
/// for one tree.
const MARGINS: [f64; 15] = [
    1e-3, 1.0, 1.4, 1.9, 2.1, 2.2, 3.28, 3.6, 4.46, 5.0, 20.0, 36.0, 40.0, 800.0, 1e12,
];

/// The quadratic of curvature `c(m)` lies over the log-loss everywhere and
/// touches it at `m` and `-m`.
#[test]
fn the_bound_lies_over_the_log_loss_and_touches_it_twice() {
    for m in MARGINS.iter().flat_map(|&m| [m, -m]) {
        let quadratic = |z: f64| {
            let v = z - m;
            softplus(m) + v / (1.0 + (-m).exp()) + 0.5 * bound(m) * v * v
        };
        for z in (-400..=400).map(|i| f64::from(i) * 0.1 * m.abs().max(0.1)) {
            let room = 1e-12 * (1.0 + quadratic(z).abs().max(z.abs()));
            assert!(quadratic(z) >= softplus(z) - room, "m={m} z={z}");
        }
        assert!(
            (quadratic(-m) - softplus(-m)).abs() <= 1e-12 * (1.0 + m.abs()),
            "m={m}"
        );
    }
}

/// With one tree the row keeps its own Hessian while the sum with
/// `lambda_value` is at least half the bound, and else brings the bound.
#[test]
fn a_row_keeps_its_hessian_while_its_step_cannot_raise_the_loss() {
    let (mut kept, mut raised) = (0, 0);
    for m in MARGINS.iter().flat_map(|&m| [m, -m]) {
        let (h, c) = (hessian(m), bound(m));
        for lambda in [0.0, 1e-9, 0.01, 0.04, 0.0434, 0.05, 0.1, 1.0] {
            let got = step_hessian(h, || m, lambda);
            let at = format!("m={m} lambda={lambda}: {got}");
            if h + lambda >= 0.5 * c {
                assert_eq!(got, h, "{at}");
                kept += 1;
            } else {
                assert!((got - c).abs() <= 1e-15 * c, "{at}");
                raised += 1;
            }
        }
    }
    assert!(kept > 100 && raised > 40, "{kept} {raised}");
}

/// With a tree a class a row asks for the bound of a step towards a margin of
/// 0 and for no more than its own Hessian of one away from it.
#[test]
fn a_class_asks_for_the_bound_towards_an_even_margin() {
    for m in MARGINS {
        let (h, c) = (hessian(m), bound(m));
        for lambda in [0.0, 0.05, 0.1, 0.1099, 0.11, 1.0] {
            let toward = if lambda < 0.11 { c } else { h };
            for (m, up, down) in [(m, h, toward), (-m, toward, h)] {
                let row = RowHessian::of_class(sigmoid(m), || m, lambda);
                for (got, want) in [(row.own, h), (row.up, up), (row.down, down)] {
                    // `1 - p` of a certain class has the digits left under 1.
                    let room = 1e-15 * want + 2.3e-16;
                    assert!((got - want).abs() <= room, "m={m} {lambda}: {row:?}");
                }
            }
        }
    }
    let even = RowHessian::of_class(0.5, || 0.0, 0.0);
    assert_eq!((even.own, even.up, even.down), (0.25, 0.25, 0.25));
}

/// Both sides of the turn. With one tree it is at 2.17732 at a `lambda_value`
/// of 0, where Newton's method on the log-loss maps a margin to its negative,
/// and at the greatest need at 0.04347. With a tree a class the bound is
/// needed at any margin but 0 at a `lambda_value` of 0, since `h < c`, and at
/// the default 0.1 from 2.52 to 4.30.
#[test]
fn the_turn_is_where_the_step_could_raise_the_loss() {
    let one = |m: f64, lambda: f64| step_hessian(hessian(m), || m, lambda) == hessian(m);
    assert!(one(2.177, 0.0) && !one(2.178, 0.0));
    assert!(!one(4.46, 0.0434) && one(4.46, 0.0435));
    assert!(MARGINS.iter().all(|&m| one(m, 0.1)));
    // A leaf of rows certain of the class and wrong on it: a step down.
    let leaf = |m: f64, lambda: f64, g: f64| {
        let mut s = GradHessStats::default();
        s.take(g, RowHessian::of_class(sigmoid(m), || m, lambda), 1.0);
        let h = s.curvature(g < 0.0, lambda);
        assert!((s.delta_pred(lambda) + g / (h + lambda)).abs() < 1e-15 / (h + lambda));
        let more = 2.0 * bound(m) - s.h_mean;
        assert!(
            h == s.h_mean || (h - more).abs() < 1e-15,
            "{m} {lambda} {h}"
        );
        h == s.h_mean
    };
    assert!(!leaf(0.1, 0.0, 0.5) && !leaf(2.0, 0.0, 0.5));
    assert!(!leaf(3.28, 0.1064, 0.5) && leaf(3.28, 0.1065, 0.5));
    assert!(leaf(2.51, 0.1, 0.5) && !leaf(2.53, 0.1, 0.5));
    assert!(!leaf(4.29, 0.1, 0.5) && leaf(4.31, 0.1, 0.5));
    // A step away from an even margin never needs it.
    assert!(
        MARGINS
            .iter()
            .all(|&m| leaf(m, 0.0, -0.5) && leaf(-m, 0.0, 0.5))
    );
    assert!(!leaf(-3.0, 0.0, -0.5));
}

/// A cut's loss change is read at the curvature of the side's own direction,
/// with no `lambda_value` to hold it.
#[test]
fn a_loss_change_is_read_at_the_curvature_of_its_step() {
    let mut s = GradHessStats::default();
    s.take(0.6, RowHessian::of_class(sigmoid(3.0), || 3.0, 0.1), 1.0);
    let (h, more) = (s.h_mean, 2.0 * bound(3.0) - s.h_mean);
    assert!(more > 2.0 * h);
    for (v, u, k) in [(-1.5, 0.3, more), (1.5, 0.3, h), (-1.5, -0.2, more)] {
        let want = (v - u) * 0.6 + 0.5 * (v * v - u * u) * k;
        assert!((s.loss_change(v, u) - want).abs() < 1e-14, "{v} {u}");
    }
}

/// From the `lambda_value` no margin needs the bound at, none is asked for;
/// under it one is.
#[test]
fn a_large_lambda_value_needs_no_margin() {
    let needed = |share: f64| {
        (1..400_000)
            .map(|i| f64::from(i) * 1e-4)
            .map(|m| share * bound(m) - hessian(m))
            .fold(0.0, f64::max)
    };
    let (one, all) = (needed(0.5), needed(1.0));
    assert!((one - 0.043_473).abs() < 1e-5 && one < 0.05, "{one}");
    assert!((all - 0.106_43).abs() < 1e-5 && all < 0.11, "{all}");
    let asked = |class: bool, lambda: f64| {
        let mut asked = false;
        let margin = || {
            asked = true;
            4.46
        };
        if class {
            RowHessian::of_class(sigmoid(4.46), margin, lambda);
        } else {
            step_hessian(hessian(4.46), margin, lambda);
        }
        asked
    };
    for (class, from) in [(false, 0.05), (true, 0.11)] {
        assert!(asked(class, from - 1e-3) && !asked(class, from) && !asked(class, from + 1e-3));
    }
}

/// Leaves of rows of one score and any share of each class: the step by the
/// rows' mean Hessian never raises their mean log-loss, and lowers it where
/// the slope is not 0. By the Hessian alone it raises some without end.
#[test]
fn a_leafs_step_never_raises_its_rows_loss() {
    let mut worse_alone = 0;
    for f in MARGINS.iter().flat_map(|&m| [m, -m]) {
        for share in [0.0, 0.01, 0.3, 0.5, 0.9, 1.0] {
            let loss = |z: f64| softplus(z) - share * z;
            let p = sigmoid(f);
            let g = p - share;
            let v = -g / step_hessian(p * (1.0 - p), || f, 0.0);
            assert!(v.is_finite());
            let change = loss(f + v) - loss(f);
            let room = 1e-15 * loss(f).abs().max(1.0);
            assert!(change <= room, "f={f} share={share} v={v}: {change}");
            assert!(
                change < 0.0 || g.abs() < 1e-3 || change.abs() <= room,
                "f={f} {share}"
            );
            let alone = -g / hessian(f);
            worse_alone += u32::from(loss(f + alone) > loss(f) + 1.0);
        }
    }
    assert!(worse_alone > 10, "{worse_alone}");
}

fn uniform(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*s >> 11) as f64 / (1u64 << 53) as f64
}

/// The mean log-loss of rows of the scores `z` in the shares `y`.
fn softmax_loss(z: &[f64], y: &[f64]) -> f64 {
    let top = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = z.iter().map(|v| (v - top).exp()).sum();
    top + sum.ln() - z.iter().zip(y).map(|(a, b)| a * b).sum::<f64>()
}

/// Rows of one score a tree: their scores, their classes' shares, their weight.
type Rows = (Vec<f64>, Vec<f64>, f64);

/// Each class's tree's step for a leaf of `rows`, from the leaf's own sums.
fn softmax_step(rows: &[Rows], lambda: f64) -> Vec<f64> {
    (0..rows[0].0.len())
        .map(|c| {
            let mut leaf = GradHessStats::default();
            for (z, y, w) in rows {
                let top = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sum: f64 = z.iter().map(|v| (v - top).exp()).sum();
                let p = (z[c] - top).exp() / sum;
                let row = RowHessian::of_class(p, || margin(z, c, p), lambda);
                leaf.take(p - y[c], row, *w);
            }
            leaf.delta_pred(lambda)
        })
        .collect()
}

fn rows_loss(rows: &[Rows], by: &[f64]) -> f64 {
    let at = |z: &[f64]| z.iter().zip(by).map(|(z, v)| z + v).collect::<Vec<_>>();
    rows.iter()
        .map(|(z, y, w)| w * softmax_loss(&at(z), y))
        .sum()
}

/// All of a softmax leaf's trees stepping at once never raise its rows' mean
/// log-loss: rows of one score and of several, up to hundreds apart, in any
/// mix of labels, at no `lambda_value` and at some, under what the bound is
/// needed to and over.
#[test]
fn a_softmax_leafs_steps_together_never_raise_its_loss() {
    let mut s = 11u64;
    for classes in [3, 5, 10] {
        for spread in [1.0, 5.0, 40.0, 300.0] {
            for i in 0..500 {
                let mut rows: Vec<Rows> = Vec::new();
                for _ in 0..[1, 2, 5][i % 3] {
                    let z = (0..classes)
                        .map(|_| spread * (2.0 * uniform(&mut s) - 1.0))
                        .collect();
                    let mut y: Vec<f64> = (0..classes).map(|_| uniform(&mut s).powi(6)).collect();
                    let total: f64 = y.iter().sum();
                    y.iter_mut().for_each(|v| *v /= total);
                    rows.push((z, y, 0.1 + uniform(&mut s)));
                }
                let most = rows_loss(&rows, &vec![0.0; classes]) + 1e-12 * (1.0 + spread);
                for lambda in [0.0, 0.01, 0.04, 0.1, 0.11, 0.5] {
                    let v = softmax_step(&rows, lambda);
                    assert!(rows_loss(&rows, &v) <= most, "{lambda} {rows:?} {v:?}");
                }
            }
        }
    }
}

/// Rows of two scores, some moved away from an even margin by the step and
/// some towards it. Counting the first by half their Hessian, as a bound of
/// one tree's step would, kept the leaf's own Hessian here, and the two trees'
/// steps took the mean loss from 1.449 to 1.555.
#[test]
fn rows_a_step_moves_away_from_an_even_margin_count_in_full() {
    let rows = [
        (vec![1.8, 0.0], vec![0.0, 1.0], 0.6),
        (vec![0.0, 0.0], vec![1.0, 0.0], 0.4),
    ];
    let (h, away) = (hessian(1.8), 0.6 * hessian(1.8));
    let v = softmax_step(&rows, 0.0);
    let was = rows_loss(&rows, &[0.0, 0.0]);
    assert!((was - 1.4487).abs() < 1e-3, "{was}");
    assert!(rows_loss(&rows, &v) < was - 0.1, "{v:?}");
    // By the leaf's own Hessian it rises.
    let g = 0.6 * sigmoid(1.8) - 0.2;
    let own = -g / (0.6 * h + 0.1);
    assert!(rows_loss(&rows, &[own, -own]) > was + 0.1 && away < 0.1);
}

/// Leaves of two classes mixed, from scores that a step by their own Hessians
/// threw from one class to the other: they come to the shares, and no step on
/// the way raises the loss.
#[test]
fn a_softmax_leaf_of_two_classes_comes_to_their_shares() {
    for from in [
        [40.0, 0.0, 0.0],
        [8.0, 0.0, 0.0],
        [2.6, 0.0, -30.0],
        [0.0, 0.0, 40.0],
    ] {
        for y in [[0.5, 0.5, 0.0], [0.3, 0.7, 0.0]] {
            let entropy: f64 = -(y[0] * f64::ln(y[0]) + y[1] * f64::ln(y[1]));
            for lambda in [0.0, 0.01, 0.04, 0.05, 0.1] {
                let (mut z, mut last) = (from.to_vec(), softmax_loss(&from, &y));
                for _ in 0..200 {
                    let v = softmax_step(&[(z.clone(), y.to_vec(), 1.0)], lambda);
                    z.iter_mut().zip(v).for_each(|(z, v)| *z += v);
                    let loss = softmax_loss(&z, &y);
                    assert!(
                        loss <= last + 1e-12,
                        "{from:?} {y:?} {lambda}: {last} to {loss}"
                    );
                    last = loss;
                }
                assert!(
                    last < entropy + 0.01,
                    "{from:?} {y:?} {lambda}: {last} {z:?}"
                );
            }
        }
    }
}

/// A margin's sigmoid is the class's softmax probability, from the
/// probability and from the scores alike, and where that has rounded to 1 or
/// 0 the margin still has its digits.
#[test]
fn a_margin_is_the_score_against_the_other_classes() {
    let z = [1.0f64, -0.5, 2.0, 2.0];
    let sum: f64 = z.iter().map(|z| z.exp()).sum();
    for c in 0..4 {
        let p = z[c].exp() / sum;
        // At a probability of 1 it reads the scores.
        let (near, far) = (margin(&z, c, p), margin(&z, c, 1.0));
        assert!((near - far).abs() < 1e-14, "{c}: {near} {far}");
        assert!((sigmoid(near) - p).abs() < 1e-15);
    }
    let certain = [900.0, 0.0, 0.0];
    assert!((margin(&certain, 0, 1.0) - (900.0 - 2f64.ln())).abs() < 1e-12);
    assert!((margin(&certain, 1, 0.0) + 900.0).abs() < 1e-12);
    // Either side of 0.9 and of 1e-300.
    for m in [2.19, 2.2, -690.0, -691.0] {
        let z = [m, 0.0];
        assert!(
            (margin(&z, 0, sigmoid(m)) - m).abs() < 1e-13 * m.abs(),
            "{m}"
        );
    }
}

/// A saved tree leaves out what the rows ask of a step where that is their
/// Hessian, and a tree that needs it gets it back to the bit. A file with one
/// of the two columns, or with too few numbers in them, is refused.
#[test]
fn a_saved_tree_holds_the_bounds_only_where_a_row_asks_for_one() {
    let tree = |lambda: f64| {
        let p = SgtTreeParams {
            n_features: 1,
            delta: 1e-7,
            grace_period: 200.0,
            init_pred: Some(3.0),
            loss: SgtLoss::Softmax,
            max_depth: DEFAULT_MAX_DEPTH,
            lambda_value: lambda,
            gamma: 1.0,
            radius: None,
            std_prop: 0.25,
            max_bins: 8,
        };
        let mut t = SgtTree::new(p);
        for i in 0..50 {
            let row = RowHessian::of_class(sigmoid(3.0), || 3.0, lambda);
            t.update_with_grad_hess(&[f64::from(i % 5)], 0.5, row, 1.0, p, u64::MAX);
        }
        t
    };
    for (lambda, held) in [(0.1, true), (0.11, false)] {
        let t = tree(lambda);
        let json = serde_json::to_value(&t).unwrap();
        for part in ["since", "slot_gh"] {
            assert_eq!(json[part].get("up").is_some(), held, "{lambda} {part}");
            assert_eq!(json[part].get("down").is_some(), held, "{lambda} {part}");
        }
        // No row before the last attempt: nothing to say.
        assert!(json["stats"].get("up").is_none());
        assert_eq!(serde_json::from_value::<SgtTree>(json).unwrap(), t);
    }
    for part in ["since", "slot_gh"] {
        for cut in [
            |c: &mut serde_json::Value| drop(c.as_object_mut().unwrap().remove("up")),
            |c: &mut serde_json::Value| drop(c["down"].as_array_mut().unwrap().pop()),
        ] {
            let mut json = serde_json::to_value(tree(0.1)).unwrap();
            cut(&mut json[part]);
            let e = serde_json::from_value::<SgtTree>(json).unwrap_err();
            assert!(
                e.to_string().contains("the columns differ in length"),
                "{e}"
            );
        }
    }
}
