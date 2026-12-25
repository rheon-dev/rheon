//! A row learned late reaches the gradient's weight.

use super::*;
use crate::OnlineModel;

/// Squared loss on two features as they come: no intercept and no scaler, so
/// that a row's gradient is `w (p - y) x`.
fn cfg() -> FtrlCfg {
    FtrlCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: false,
        decay: Decay::Halflife(20.0),
        alpha: 0.1,
        beta: 1.0,
        l1: 0.0,
        l2: 1.0,
        min_weight: 0.0,
        strict_binary: false,
        loss: FtrlLoss::Squared,
        standardize: false,
        max_step: None,
    }
}

const ROWS: [([f64; 2], f64); 5] = [
    ([0.5, -0.5], 1.0),
    ([1.0, 0.25], 2.0),
    ([-0.75, 0.5], -1.0),
    ([0.25, 1.0], 0.5),
    ([1.0, -1.0], 1.5),
];

/// A late row's weight is its own times the decay `a` it has taken, and its
/// own weight here is the stream's, 1: it is counted at `a`, so the rows'
/// mean weight stays 1 and the row's gradient is `a (p - y) x`. That is the
/// gradient of the row `(√a x, √a y)` at weight 1, so the two streams make
/// one fit. Read as a light row instead, it would lower the mean weight and
/// its gradient would be divided by it.
#[test]
fn a_late_row_is_counted_at_its_age_and_not_as_a_light_row() {
    let (mut late, mut scaled) = (Ftrl::new(cfg()).unwrap(), Ftrl::new(cfg()).unwrap());
    for m in [&mut late, &mut scaled] {
        for (x, y) in ROWS {
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
    }
    let age: f64 = 0.25;
    let (x, y) = ([1.0, 0.5], 3.0);
    late.hold_row_age(age, 40.0);
    late.step(&x, &[Some(y)], 1.0, age);
    let root = age.sqrt();
    scaled.step(&[root * x[0], root * x[1]], &[Some(root * y)], 1.0, 1.0);
    for (x, y) in ROWS {
        let (a, b) = (
            late.step(&x, &[Some(y)], 1.0, 1.0).pred[0],
            scaled.step(&x, &[Some(y)], 1.0, 1.0).pred[0],
        );
        assert!((a - b).abs() <= 1e-13 * b.abs().max(1.0), "{a} vs {b}");
    }
}
