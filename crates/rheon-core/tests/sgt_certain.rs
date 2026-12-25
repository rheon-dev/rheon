//! `sgt_classifier` where it is certain of a class, at a `lambda_value` of 0
//! and near it: the Hessian `p (1 - p)` is then 0 or next to it, and the leaf
//! must still leave the class once the rows are of another.

use rheon_core::{OnlineModel, SgtClassifier, SgtClassifierCfg};

fn model(n_classes: usize, lambda_value: f64, init_pred: f64) -> SgtClassifier {
    SgtClassifier::new(SgtClassifierCfg {
        n_classes,
        lambda_value,
        init_pred,
        ..Default::default()
    })
    .unwrap()
}

/// The probabilities given for the row, which is then learned: numbers from
/// the second row on.
fn step(m: &mut SgtClassifier, x: f64, class: usize) -> Vec<f64> {
    let out = m.step(&[x], &[Some(class as f64)], 1.0, 1.0).pred;
    assert!(
        out.iter().all(|v| v.is_finite() || m.n_eff() < 2.0),
        "{out:?}"
    );
    out[1..].to_vec()
}

fn uniform(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*s >> 11) as f64 / (1u64 << 53) as f64
}

const LAMBDAS: [f64; 4] = [0.0, 1e-6, 0.01, 0.1];

/// 10,000 rows of one class, then of the next, twice round: 1,000 rows after
/// each change the class is the new one, by far, at every `lambda_value`. (A
/// leaf looks every 200 rows.)
#[test]
fn a_leaf_certain_of_a_class_leaves_it_for_another() {
    for classes in [2, 3, 6] {
        for lambda in LAMBDAS {
            let mut m = model(classes, lambda, 0.0);
            for block in 0..2 * classes {
                let class = block % classes;
                let mut p = Vec::new();
                for i in 0..10_000 {
                    p = step(&mut m, f64::from(i % 7), class);
                    if i == 1_000 {
                        assert!(p[class] > 0.9, "C={classes} lambda={lambda} {block}: {p:?}");
                    }
                }
                assert!(
                    p[class] > 0.99,
                    "C={classes} lambda={lambda} {block}: {p:?}"
                );
            }
        }
    }
}

/// A start at a certain score: 40 rounds `p` to 1, -40 leaves it 4e-18, and
/// 800 is past the exponential's range. Rows of the other class, and rows of
/// which 3 in 10 are, bring the leaf to their share.
#[test]
fn a_certain_start_comes_to_the_rows_share() {
    for init in [40.0, -40.0, 800.0, -800.0, 5.0] {
        for (lambda, share) in [(0.0, 0.0), (0.0, 1.0), (0.0, 0.3), (1e-6, 0.3), (0.0, 0.7)] {
            let mut m = model(2, lambda, init);
            let mut s = 5;
            let (mut p, mut ones, mut n) = (Vec::new(), 0.0, 0.0);
            for i in 0..20_000 {
                let one = uniform(&mut s) < share;
                p = step(&mut m, 0.0, usize::from(one));
                if i >= 10_000 {
                    ones += f64::from(u8::from(one));
                    n += 1.0;
                }
            }
            let at = format!("init={init} lambda={lambda} share={share}: {p:?}");
            assert!((p[1] - ones / n).abs() < 0.06, "{at}");
        }
    }
}

/// The same for a cut: a leaf certain of one class whose rows come to be of
/// the class their feature tells is split there, and both sides are right.
#[test]
fn a_certain_leaf_is_split_where_the_feature_tells_the_class() {
    for classes in [2, 3] {
        for lambda in LAMBDAS {
            let mut m = model(classes, lambda, 0.0);
            for i in 0..10_000 {
                step(&mut m, f64::from(i % 7) - 3.0, 1);
            }
            assert_eq!(m.n_splits(), 0);
            for i in 0..4_000 {
                let x = f64::from(i % 7) - 3.0;
                step(&mut m, x, usize::from(x < 0.0));
            }
            assert!(m.n_splits() > 0, "C={classes} lambda={lambda}");
            for x in [-3.0, -1.0, 1.0, 3.0] {
                let p = m.predict(&[x], 1.0).pred;
                let at = format!("C={classes} lambda={lambda} x={x}: {p:?}");
                assert!(p[1 + usize::from(x < 0.0)] > 0.9, "{at}");
            }
        }
    }
}

/// Three classes, whose trees step together: a leaf certain of one, whose
/// rows come to be a mix of two, comes to the rows' shares in the first ten
/// attempts, and from the thirtieth is within 0.01 nats of their entropy. By the condition of one tree's step it swung
/// between the two classes, for thousands of rows at a `lambda_value` of 0.04
/// and 0.1 and without end at 0.05, losing 3 to 10 nats a row.
#[test]
fn a_certain_softmax_leaf_settles_on_a_mix_of_two_classes() {
    for lambda in [0.0, 1e-6, 0.01, 0.04, 0.05, 0.1, 0.11] {
        for certain in 0..3 {
            for share in [0.5, 0.3, 0.7] {
                let mut m = model(3, lambda, 0.0);
                for _ in 0..10_000 {
                    step(&mut m, 0.0, certain);
                }
                let mut s = 9;
                for block in 0..6 {
                    let (mut loss, mut ones) = (0.0, 0.0);
                    for _ in 0..2_000 {
                        let class = usize::from(uniform(&mut s) < share);
                        loss -= step(&mut m, 0.0, class)[class].ln() / 2e3;
                        ones += class as f64 / 2e3;
                    }
                    let entropy = -ones * ones.ln() - (1.0 - ones) * (1.0 - ones).ln();
                    let at = format!("lambda={lambda} certain={certain} share={share}");
                    let room = if block < 3 { 0.05 } else { 0.01 };
                    assert!(
                        block == 0 || loss < entropy + room,
                        "{at} block {block}: loss {loss} entropy {entropy}"
                    );
                }
            }
        }
    }
}
