//! The Hessian a row brings to a step where its leaf is certain.

use super::classifier::margins;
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

const MARGINS: [f64; 13] = [
    1e-3, 1.0, 1.9, 2.1, 2.2, 3.4, 3.6, 5.0, 20.0, 36.0, 40.0, 800.0, 1e12,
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

/// The row keeps its own Hessian while the sum with `lambda_value` is at
/// least half the bound, and else brings what makes the sum the bound, or
/// twice it for trees that step together.
#[test]
fn a_row_keeps_its_hessian_while_its_step_cannot_raise_the_loss() {
    let (mut kept, mut raised) = (0, 0);
    for m in MARGINS.iter().flat_map(|&m| [m, -m]) {
        let (h, c) = (hessian(m), bound(m));
        for lambda in [0.0, 1e-9, 0.01, 0.04, 0.0433, 0.05, 0.1, 1.0] {
            for trees in [1.0, 2.0] {
                let got = step_hessian(h, || m, lambda, trees);
                let at = format!("m={m} lambda={lambda} trees={trees}: {got}");
                if h + lambda >= 0.5 * c {
                    assert_eq!(got, h, "{at}");
                    kept += 1;
                } else {
                    assert!((got + lambda - trees * c).abs() <= 1e-15 * c, "{at}");
                    assert!(got > 0.0, "{at}");
                    raised += 1;
                }
            }
        }
    }
    assert!(kept > 100 && raised > 40, "{kept} {raised}");
    // The two sides of the turn at a `lambda_value` of 0, 2.17734.
    for (m, own) in [(2.177, true), (2.178, false)] {
        let got = step_hessian(hessian(m), || m, 0.0, 1.0);
        assert_eq!(got == hessian(m), own, "{m}: {got}");
    }
}

/// From [`LAMBDA_BOUNDS`] up no margin needs the bound, so none is asked for;
/// a little under the greatest need it is.
#[test]
fn a_lambda_value_of_a_twentieth_needs_no_bound() {
    let need = (1..400_000)
        .map(|i| f64::from(i) * 1e-4)
        .map(|m| 0.5 * bound(m) - hessian(m))
        .fold(0.0, f64::max);
    assert!((need - 0.0434).abs() < 1e-4, "{need}");
    assert!(need < LAMBDA_BOUNDS);
    let asked = |lambda: f64| {
        let mut asked = false;
        let margin = || {
            asked = true;
            3.6
        };
        step_hessian(hessian(3.6), margin, lambda, 1.0);
        asked
    };
    assert!(asked(0.049) && !asked(LAMBDA_BOUNDS) && !asked(0.1));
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
            let v = -g / step_hessian(p * (1.0 - p), || f, 0.0, 1.0);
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

/// A softmax row's log-loss, over scores up to hundreds apart and any mix of
/// labels: no tree's step raises it alone, and by twice the bound all the
/// trees' steps together do not either.
#[test]
fn a_softmax_rows_steps_never_raise_its_loss() {
    let mut s = 11u64;
    let mut u = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    for classes in [2, 3, 5, 10] {
        for spread in [1.0, 5.0, 40.0, 300.0] {
            for _ in 0..500 {
                let z: Vec<f64> = (0..classes).map(|_| spread * (2.0 * u() - 1.0)).collect();
                let mut y: Vec<f64> = (0..classes).map(|_| u().powi(6)).collect();
                let total: f64 = y.iter().sum();
                y.iter_mut().for_each(|v| *v /= total);
                let loss = |z: &[f64]| {
                    let top = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let sum: f64 = z.iter().map(|v| (v - top).exp()).sum();
                    top + sum.ln() - z.iter().zip(&y).map(|(a, b)| a * b).sum::<f64>()
                };
                let (at, before) = (margins(&z), loss(&z));
                let most = before + 1e-12 * (1.0 + before);
                let mut together = z.clone();
                for c in 0..classes {
                    let p = sigmoid(at[c]);
                    let g = p - y[c];
                    let mut alone = z.clone();
                    alone[c] -= g / step_hessian(p * (1.0 - p), || at[c], 0.0, 2.0);
                    assert!(loss(&alone) <= most, "{z:?} {y:?} {alone:?}");
                    together[c] -= g / (2.0 * bound(at[c]));
                }
                assert!(loss(&together) <= most, "{z:?} {y:?} {together:?}");
            }
        }
    }
}

/// A margin's sigmoid is the class's softmax probability, and where that has
/// rounded to 1 the margin still has its digits.
#[test]
fn a_margin_is_the_score_against_the_other_classes() {
    let m = margins(&[1.0, -0.5, 2.0, 2.0]);
    let sum: f64 = [1.0f64, -0.5, 2.0, 2.0].iter().map(|z| z.exp()).sum();
    for (m, z) in m.iter().zip([1.0f64, -0.5, 2.0, 2.0]) {
        assert!((sigmoid(*m) - z.exp() / sum).abs() < 1e-15);
    }
    let m = margins(&[900.0, 0.0, 0.0]);
    assert!((m[0] - (900.0 - 2f64.ln())).abs() < 1e-12, "{m:?}");
    assert!((m[1] + 900.0).abs() < 1e-12 && m[2] == m[1], "{m:?}");
    assert_eq!(margins(&[3.0, -4.0]), [7.0, -7.0]);
}
