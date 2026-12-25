//! The STL ring's tests for what a changed operator could slip past.

use super::*;
use crate::stl::StlCfg;

#[test]
fn a_ring_is_empty_until_a_row_is_pushed() {
    let mut r = StlRing::new(3);
    assert!(r.is_empty());
    r.push(1.0, 0.0);
    assert!(!r.is_empty());
}

/// `read`, which a zero-weight row takes, gives the components of the full
/// ring without changing it, and nothing while the ring is filling.
#[test]
fn a_read_decomposes_the_full_ring_and_leaves_it() {
    let s = Stl::new(&StlCfg::new(4, 7)).unwrap();
    let op = StlOperator::new(
        Decomposition::Stl(s.clone()),
        Some(24),
        Some(5),
        Closed::Right,
    )
    .unwrap();
    let y: Vec<f64> = (0..30)
        .map(|i| [1.5, -0.5, 2.0, -3.0][i % 4] + 0.05 * i as f64)
        .collect();
    let mut ring = op.ring();
    for (t, &v) in y.iter().enumerate() {
        assert_eq!(op.read(&ring).is_some(), t >= 24, "row {t}");
        op.step(&mut ring, Some(v), t as f64);
    }
    let before = ring.clone();
    let got = op.read(&ring).unwrap();
    assert_eq!(ring, before);
    let fit = s.fit(&y[6..]);
    assert_eq!(
        (got.seasonal[0], got.trend, got.resid),
        (fit.seasonal[18], fit.trend[18], fit.resid[18])
    );
}
