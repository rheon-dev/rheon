//! A row learned late, behind rows already learned: its weight is its own
//! times `age`, the decay it has taken, and it counts as `age` of a row.

use super::*;
use crate::OnlineModel;

/// The share of the projection a row takes is its weight over the rows' mean
/// weight (at most 1), the mean `Σλ^a w / Σλ^a` of their own weights: after
/// ten rows of weight 1, a row of its own weight 2 learned at age 1/4 (a
/// weight of 1/2) takes `1/2 / ((10 + 2/4) / (10 + 1/4))`, where the row read
/// as one in its place would be a light one.
#[test]
fn a_late_row_counts_as_its_age_of_a_row_in_the_mean_weight() {
    let mut m = Pa::new(PaCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(2.5),
        mode: PaMode::Pa,
        c: 1.0,
        eps: 0.0,
        min_weight: 0.0,
        constraint: None,
        standardize: false,
        average: false,
        eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
    })
    .unwrap();
    for i in 0..10 {
        let x = [f64::from(i).sin(), f64::from(i).cos()];
        m.step(&x, &[Some(x[0] - 2.0 * x[1] + 0.5)], 0.0, 1.0);
    }
    let (x, y) = ([0.7, -0.3], [Some(9.0)]);
    let before = m.coefficients()[0].clone();
    // A row far heavier than the rest takes the whole projection.
    let mut full = m.clone();
    full.step(&x, &y, 0.0, 100.0);
    m.hold_row_age(0.25, 5.0);
    m.step(&x, &y, 0.0, 0.5);
    let share = 0.5 / (10.5 / 10.25);
    for ((b, f), got) in before
        .iter()
        .zip(&full.coefficients()[0])
        .zip(&m.coefficients()[0])
    {
        assert!((f - b).abs() > 0.1, "the row moves the fit: {b} {f}");
        let want = b + share * (f - b);
        assert!((got - want).abs() < 1e-12, "{got} {want}");
    }
}
