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

fn together(trees: RowTrees) -> f64 {
    match trees {
        RowTrees::One => 1.0,
        RowTrees::OneAClass => 2.0,
    }
}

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

/// The row keeps its own Hessian while the sum with `lambda_value` is at
/// least half the bound along its trees' steps, and else brings the bound.
#[test]
fn a_row_keeps_its_hessian_while_its_step_cannot_raise_the_loss() {
    for trees in [RowTrees::One, RowTrees::OneAClass] {
        let (mut kept, mut raised) = (0, 0);
        for m in MARGINS.iter().flat_map(|&m| [m, -m]) {
            let (h, b) = (hessian(m), together(trees) * bound(m));
            for lambda in [0.0, 1e-9, 0.01, 0.04, 0.0434, 0.05, 0.1, 0.106, 0.11, 1.0] {
                let got = step_hessian(h, || m, lambda, trees);
                let at = format!("m={m} lambda={lambda} {trees:?}: {got}");
                if h + lambda >= 0.5 * b {
                    assert_eq!(got, h, "{at}");
                    kept += 1;
                } else {
                    assert!((got - b).abs() <= 1e-15 * b, "{at}");
                    raised += 1;
                }
            }
        }
        assert!(kept > 100 && raised > 40, "{trees:?} {kept} {raised}");
    }
}

/// Both sides of the turn. At a `lambda_value` of 0 it is where `h = b / 2`:
/// 2.17732 for one tree, where Newton's method on the log-loss maps a margin
/// to its negative, and for a tree a class nowhere but at 0, since `h < c`.
/// At the greatest need, a `lambda_value` to either side of it. At the default
/// 0.1 a tree a class needs the bound from 2.52 to 4.30.
#[test]
fn the_turn_is_where_the_step_could_raise_the_loss() {
    let own = |m: f64, lambda: f64, trees: RowTrees| {
        step_hessian(hessian(m), || m, lambda, trees) == hessian(m)
    };
    let (one, all) = (RowTrees::One, RowTrees::OneAClass);
    assert!(own(2.177, 0.0, one) && !own(2.178, 0.0, one));
    assert!(!own(0.1, 0.0, all) && !own(2.0, 0.0, all));
    assert!(!own(4.46, 0.0434, one) && own(4.46, 0.0435, one));
    assert!(!own(3.28, 0.1064, all) && own(3.28, 0.1065, all));
    assert!(own(2.51, 0.1, all) && !own(2.53, 0.1, all));
    assert!(!own(4.29, 0.1, all) && own(4.31, 0.1, all));
    assert!(MARGINS.iter().all(|&m| own(m, 0.1, one)));
}

/// From [`RowTrees::lambda_bounds`] up no margin needs the bound, so none is
/// asked for; under it one is.
#[test]
fn a_large_lambda_value_needs_no_margin() {
    for (trees, greatest) in [(RowTrees::One, 0.043_473), (RowTrees::OneAClass, 0.106_43)] {
        let need = (1..400_000)
            .map(|i| f64::from(i) * 1e-4)
            .map(|m| 0.5 * together(trees) * bound(m) - hessian(m))
            .fold(0.0, f64::max);
        assert!((need - greatest).abs() < 1e-5, "{need}");
        assert!(need < trees.lambda_bounds());
        let asked = |lambda: f64| {
            let mut asked = false;
            let margin = || {
                asked = true;
                4.46
            };
            step_hessian(hessian(4.46), margin, lambda, trees);
            asked
        };
        let from = trees.lambda_bounds();
        assert!(asked(from - 1e-3) && !asked(from) && !asked(from + 1e-3));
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
            let v = -g / step_hessian(p * (1.0 - p), || f, 0.0, RowTrees::One);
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

/// Where a leaf of rows in the shares `y` steps to, every class's tree by the
/// rule at `lambda`.
fn softmax_step(z: &[f64], y: &[f64], lambda: f64) -> Vec<f64> {
    let top = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = z.iter().map(|v| (v - top).exp()).sum();
    (0..z.len())
        .map(|c| {
            let p = (z[c] - top).exp() / sum;
            let at = || margin(z, c, p);
            let h = step_hessian(p * (1.0 - p), at, lambda, RowTrees::OneAClass);
            z[c] - (p - y[c]) / (h + lambda)
        })
        .collect()
}

/// All of a softmax leaf's trees stepping at once, over scores up to hundreds
/// apart and any mix of labels, never raise its rows' mean log-loss: at no
/// `lambda_value` and at some, under what the bound is needed to and over.
#[test]
fn a_softmax_leafs_steps_together_never_raise_its_loss() {
    let mut s = 11u64;
    for classes in [3, 5, 10] {
        for spread in [1.0, 5.0, 40.0, 300.0] {
            for _ in 0..500 {
                let z: Vec<f64> = (0..classes)
                    .map(|_| spread * (2.0 * uniform(&mut s) - 1.0))
                    .collect();
                let mut y: Vec<f64> = (0..classes).map(|_| uniform(&mut s).powi(6)).collect();
                let total: f64 = y.iter().sum();
                y.iter_mut().for_each(|v| *v /= total);
                let most = softmax_loss(&z, &y) + 1e-12 * (1.0 + spread);
                for lambda in [0.0, 0.01, 0.04, 0.1, 0.11, 0.5] {
                    let to = softmax_step(&z, &y, lambda);
                    assert!(softmax_loss(&to, &y) <= most, "{lambda} {z:?} {y:?} {to:?}");
                }
            }
        }
    }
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
                    z = softmax_step(&z, &y, lambda);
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
