//! The quantile and tail reads, of a whole and of a collapsed sketch, against
//! the definition applied to the rows' representatives.

use super::*;

fn map() -> Mapping {
    Mapping::new(0.02).unwrap()
}

/// The reads by definition over `buckets` `(value, weight, collapsed)` in
/// value order: the quantile is the first bucket whose cumulative weight
/// reaches `p W`; the tail mean takes `p W` from below, or `(1-p) W` from
/// above from 0.5 up, the last bucket in part. A read that touches a collapsed
/// bucket is NaN.
fn expected(buckets: &[(f64, f64, bool)], p: f64) -> (f64, f64) {
    let total: f64 = buckets.iter().map(|b| b.1).sum();
    let mut cum = 0.0;
    let mut q = f64::NAN;
    for &(v, w, collapsed) in buckets {
        cum += w;
        if cum >= p * total {
            q = if collapsed { f64::NAN } else { v };
            break;
        }
    }
    let lower = p < 0.5;
    let m = if lower { p * total } else { (1.0 - p) * total };
    let mut order: Vec<_> = buckets.to_vec();
    if !lower {
        order.reverse();
    }
    let (mut left, mut sum, mut touched) = (m, 0.0, false);
    for (v, w, collapsed) in order {
        let take = w.min(left);
        if take > 0.0 {
            sum += take * v;
            touched |= collapsed;
            left -= take;
        }
    }
    (q, if touched { f64::NAN } else { sum / m })
}

fn assert_reads(d: &DdSketch, buckets: &[(f64, f64, bool)]) {
    let levels = [0.03, 0.2, 0.3, 0.45, 0.5, 0.55, 0.7, 0.9, 0.97];
    for (&p, read) in levels.iter().zip(d.reads(&levels)) {
        let (q, es) = read.unwrap();
        let (eq, ees) = expected(buckets, p);
        assert!(q.to_bits() == eq.to_bits(), "{p}: {q} {eq}");
        assert_eq!(es.is_nan(), ees.is_nan(), "{p}: {es} {ees}");
        if !ees.is_nan() {
            assert!((es - ees).abs() <= 1e-12 * ees.abs(), "{p}: {es} {ees}");
        }
    }
}

/// Skewed rows of both signs: the median reads the upper tail, by convention,
/// and every level reads the definition.
#[test]
fn a_whole_sketch_reads_the_definition_at_every_level() {
    let m = map();
    let rows = [
        (-6.0, 1.0),
        (-1.0, 2.0),
        (0.0, 1.0),
        (2.0, 3.0),
        (5.0, 1.0),
        (40.0, 1.0),
        (90.0, 1.0),
    ];
    let mut d = DdSketch::default();
    let mut buckets = Vec::new();
    for (x, w) in rows {
        d.add(&m, Slot::of(&m, x), w, false);
        buckets.push((m.value_of(x), w, false));
    }
    assert_reads(&d, &buckets);
    let upper = d.reads(&[0.5])[0].unwrap().1;
    assert!(upper > d.reads(&[0.5])[0].unwrap().0);
}

/// Each bound in turn, and all four: the reads are the definition's, NaN where
/// they touch a collapsed bucket, on both sides of the median.
#[test]
fn a_collapsed_sketch_reads_the_definition_outside_its_bounds() {
    let m = map();
    let neg = [20.0, 9.0, 4.0, 2.0];
    let pos = [1.0, 3.0, 8.0, 30.0];
    for bounds in [
        [true, false, false, false],
        [false, true, false, false],
        [false, false, true, false],
        [false, false, false, true],
        [true, true, true, true],
    ] {
        let mut d = DdSketch::default();
        let mut buckets = Vec::new();
        for (i, x) in neg.into_iter().enumerate() {
            let w = 1.0 + i as f64;
            d.add(&m, Slot::of(&m, -x), w, false);
            buckets.push((m.value_of(-x), w, false));
        }
        d.add(&m, Slot::Zero, 2.0, false);
        buckets.push((0.0, 2.0, false));
        for (i, x) in pos.into_iter().enumerate() {
            let w = 4.0 - i as f64;
            d.add(&m, Slot::of(&m, x), w, false);
            buckets.push((m.value_of(x), w, false));
        }
        // In the list, the negative store is entries 0..4 from its largest
        // magnitude, the positive one entries 5..9.
        let merge = |b: &mut Vec<(f64, f64, bool)>, gone: usize, into: usize| {
            b[into].1 += b[gone].1;
            b[into].2 = true;
            b.remove(gone);
        };
        if bounds[3] {
            assert!(d.pos.collapse_highest());
            let n = buckets.len();
            merge(&mut buckets, n - 1, n - 2);
        }
        if bounds[2] {
            assert!(d.pos.collapse_lowest());
            let z = buckets.len() - if bounds[3] { 3 } else { 4 };
            merge(&mut buckets, z, z + 1);
        }
        if bounds[1] {
            // The smallest magnitudes of the negative store: the two nearest 0.
            assert!(d.neg.collapse_lowest());
            merge(&mut buckets, 3, 2);
        }
        if bounds[0] {
            assert!(d.neg.collapse_highest());
            merge(&mut buckets, 0, 1);
        }
        assert!(d.collapsed());
        assert_reads(&d, &buckets);
    }
}

/// A walk that runs out before its mass (rounding in the total) reads the
/// last bucket and the mean of all it took.
#[test]
fn a_walk_past_the_end_reads_the_last_bucket_and_the_whole_mean() {
    let whole = [(1.0, 1.0), (3.0, 3.0)];
    assert_eq!(
        DdSketch::walk_whole(whole.into_iter(), 5.0),
        (3.0, 10.0 / 4.0)
    );
    let marked = [(1.0, 1.0, true), (3.0, 3.0, false)];
    assert_eq!(
        DdSketch::walk(marked.into_iter(), 5.0),
        (3.0, 10.0 / 4.0, false, true)
    );
}
