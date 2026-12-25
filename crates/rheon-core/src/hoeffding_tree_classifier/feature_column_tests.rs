//! A leaf's features learn apart: what one feature holds is its own column's,
//! whichever place the feature has in the row, and the first row to mix an exact
//! zero with a nonzero value is told from every class's observers.

use super::observer::GaussianObs;
use super::*;

fn cfg(k: usize, nc: usize) -> HoeffdingTreeClassifierCfg {
    HoeffdingTreeClassifierCfg {
        n_features: k,
        n_classes: nc,
        leaf_prediction: LeafPrediction::NaiveBayes,
        grace_period: 1e12,
        ..Default::default()
    }
}

/// Rows of `k` features learned by a fresh tree that never splits.
fn learned(k: usize, nc: usize, rows: &[(Vec<f64>, usize, f64)]) -> HoeffdingTreeClassifier {
    let mut m = HoeffdingTreeClassifier::new(cfg(k, nc)).unwrap();
    for (x, c, w) in rows {
        m.step(x, &[Some(*c as f64)], 1.0, *w);
    }
    assert_eq!(m.leaves.len(), 1);
    m
}

/// A feature mixed in the third place of three holds the nonzero statistics it
/// holds alone, at weights that differ between the classes and with zeros in the
/// column, so no class's weight is that of its nonzero rows. Read from another
/// place's observers, the span that holds its outliers is another.
#[test]
fn a_later_features_nonzero_values_are_held_by_its_own_observers() {
    let column: Vec<(f64, usize, f64)> = (0..40)
        .map(|i| {
            let c = i % 2;
            let w = if c == 0 { 1.0 } else { 5.0 };
            let x = if i % 5 == 4 {
                0.0
            } else if i % 9 == 8 {
                40.0 - 80.0 * c as f64
            } else {
                1.0 + 2.0 * c as f64 + 0.3 * ((i * 7) % 11) as f64
            };
            (x, c, w)
        })
        .collect();
    // The first two features are never zero, so never mixed.
    let three: Vec<(Vec<f64>, usize, f64)> = column
        .iter()
        .enumerate()
        .map(|(i, &(x, c, w))| (vec![1.0 + i as f64, 2.0 + c as f64, x], c, w))
        .collect();
    let one: Vec<(Vec<f64>, usize, f64)> =
        column.iter().map(|&(x, c, w)| (vec![x], c, w)).collect();
    let (a, b) = (learned(3, 2, &three), learned(1, 2, &one));
    assert_eq!(a.leaves[0].mixed, vec![2]);
    assert_eq!(b.leaves[0].mixed, vec![0]);
    for (p, q) in a.leaves[0].nz.iter().zip(&b.leaves[0].nz) {
        assert_eq!(
            (p.n.to_bits(), p.mean.to_bits(), p.s.to_bits()),
            (q.n.to_bits(), q.mean.to_bits(), q.s.to_bits()),
        );
    }
}

/// An exact zero after nonzero values mixes the feature, even where the classes'
/// observers hold the same values, bit for bit.
#[test]
fn equal_values_in_two_classes_are_still_seen() {
    let rows = [
        (vec![1.0], 0, 1.0),
        (vec![1.0], 1, 1.0),
        (vec![0.0], 0, 1.0),
    ];
    assert_eq!(learned(1, 2, &rows).leaves[0].mixed, vec![0]);
}

/// A zero of either sign is an exact zero: a column of `-0.0` and `0.0` mixes
/// nothing, and a nonzero value after it does.
#[test]
fn a_negative_zero_is_a_zero() {
    let mut o = GaussianObs::default();
    o.update(-0.0, 1.0);
    o.update(-0.0, 1.0);
    let obs = [o, GaussianObs::default()];
    assert!(!HoeffdingTreeClassifier::first_mix(&obs, 2, 0, 0, 0.0));
    assert!(HoeffdingTreeClassifier::first_mix(&obs, 2, 0, 0, 3.0));
    let rows = [
        (vec![-0.0], 0, 1.0),
        (vec![0.0], 0, 1.0),
        (vec![-0.0], 1, 1.0),
    ];
    assert!(learned(1, 2, &rows).leaves[0].mixed.is_empty());
}
