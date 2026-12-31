//! What a read costs, held where its value cannot show it: the window is
//! walked to from whichever of the point and the end of the values passes
//! less weight, and both walks come to the same number.

use super::*;

/// The buckets and points a read offers its window.
fn offered(q: &LevelSketch, c: f64, tau: f64) -> usize {
    let before = TAKEN.with(Cell::get);
    let off = q.off(c, tau, 0.01, |_| 1.0);
    assert_ne!(off, 0.0, "the premise: a window was walked");
    TAKEN.with(Cell::get) - before
}

/// The middle of the `k`th bucket, at the anchor 1.
fn middle(k: i32) -> f64 {
    0.5 * (edge(k) + edge(k + 1))
}

/// 192 buckets of weight 1 above 0, six octaves of them.
fn flat() -> LevelSketch {
    let mut q = LevelSketch::new(1.0, 1.0);
    for k in 0..192 {
        q.add(middle(k), 1.0);
    }
    assert_eq!((q.pos.buckets.len(), q.total()), (192, 192.0));
    q
}

/// A window at a tail read from 0, with all the weight past the point, is
/// walked to from the end of the values: three buckets hold the outermost
/// hundredth and the half a row either side, where 190 lie between 0 and it.
#[test]
fn a_tail_is_walked_to_from_the_end_of_the_values() {
    let n = offered(&flat(), 0.0, 0.99);
    assert!(n <= 8, "{n} offered");
}

/// A window a few buckets from the point is walked to from the point: the
/// share under the 100th bucket is a little over 0.52, the median 4 buckets
/// below it, where 96 lie between the end of the values and the median.
#[test]
fn a_window_near_the_point_is_walked_to_from_the_point() {
    let n = offered(&flat(), middle(100), 0.5);
    assert!(n <= 10, "{n} offered");
}

/// Of the 192 buckets, those beyond the window are passed 8 at a time, from
/// whichever side it is walked to: of the 48 past the 0.75 quantile 40, and of
/// the 96 between a point under them all and the median 88.
#[test]
fn the_buckets_beyond_the_window_are_passed_in_runs() {
    let q = flat();
    let (tail, median) = (offered(&q, 0.0, 0.75), offered(&q, 0.0, 0.5));
    assert!(tail <= 11, "{tail} offered");
    assert!(median <= 11, "{median} offered");
}
