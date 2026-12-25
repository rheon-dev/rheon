//! The gate's two floors: the rows a read needs, and the weight a class is
//! held to at least.

use super::super::mutant_tests::gated;
use super::super::tests::rows;
use super::*;

/// A read short of `min_weight` serves nothing, whatever the fit.
#[test]
fn a_read_short_of_min_weight_serves_nothing() {
    let mut m = gated(2, 3, 80.0, 300, 2.0);
    let x = [0.3, -0.4];
    assert!(m.predict(&x, 0.0).pred.iter().any(|p| !p.is_nan()));
    m.cfg.min_weight = 1e12;
    assert!(m.predict(&x, 0.0).pred.iter().all(|p| p.is_nan()));
}

/// A class no row has taken is held to the prior's rows over the classes: the
/// gate turns where the dense algebra's sums say, with that share.
#[test]
fn an_empty_class_weighs_the_priors_rows_over_the_classes() {
    let beta = vec![vec![0.0; 3], vec![0.5, 1.0, -0.5]];
    let mut m = Multinomial::new(MultinomialCfg {
        n_features: 2,
        n_classes: 3,
        ridge: 3.0,
        ..MultinomialCfg::default()
    })
    .unwrap();
    for (x, y) in rows(31, 300, &beta) {
        m.step(&x, &[Some(y as f64)], 1.0, 1.0);
    }
    assert_eq!(m.class_w[2], 0.0);
    for x in [[0.0, 0.5], [1.5, -0.5], [-1.0, 1.5]] {
        let (row, share) = expected(&m, &x);
        turns_at(&m, ClassSeGate::Probability, &x, row);
        turns_at(&m, ClassSeGate::LogOdds, &x, row.max(share));
    }
}
