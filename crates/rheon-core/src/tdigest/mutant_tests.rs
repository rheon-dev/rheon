//! `TDigest`'s tests for what a changed operator could slip past, read
//! against the module's equations and the field docs.

use super::*;

/// The total weight is the weight of the rows seen, before the first merge
/// and after it.
#[test]
fn the_weight_is_the_weight_of_the_rows_seen() {
    let mut d = TDigest::new(20.0).unwrap();
    assert_eq!(d.weight(), 0.0);
    let mut total = 0.0;
    for i in 0..1_000 {
        let w = 1.0 + f64::from(i % 4);
        d.update(f64::from(i * 37 % 101), w);
        total += w;
        assert_eq!(d.weight(), total, "row {i}");
    }
    assert!(!d.centroids().is_empty());
}

/// Until the first merge the rows are held as themselves, ascending by
/// value; from the first merge on there are no exact points to give.
#[test]
fn the_exact_points_are_the_rows_until_the_first_merge() {
    let mut d = TDigest::new(20.0).unwrap();
    assert_eq!(d.exact_points(), Some(&[][..]));
    d.update(3.0, 2.0);
    d.update(-1.0, 1.0);
    d.update(2.0, 4.0);
    assert_eq!(
        d.exact_points(),
        Some(&[(-1.0, 1.0), (2.0, 4.0), (3.0, 2.0)][..])
    );
    // The buffer of `8 delta` rows is full on the 160th: the first merge.
    for i in 3..159 {
        d.update(f64::from(i), 1.0);
    }
    assert!(d.exact_points().is_some());
    d.update(0.5, 1.0);
    assert_eq!(d.exact_points(), None);
    d.update(0.25, 1.0);
    assert_eq!(d.exact_points(), None);
}
