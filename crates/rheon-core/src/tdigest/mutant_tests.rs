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

/// A digest holding these centroids and buffered rows, between `lo` and `hi`.
fn held(centroids: Vec<(f64, f64)>, buffer: Vec<(f64, f64)>, lo: f64, hi: f64) -> TDigest {
    TDigest {
        centroids,
        buffer,
        lo,
        hi,
        ..TDigest::new(10.0).unwrap()
    }
}

/// One change to a restored digest.
type Edit = fn(&mut TDigest);

/// Each thing `update` and `new` guarantee is required of a restored state on
/// its own, and each bound is met exactly: the extremes themselves, `delta +
/// 1` centroids, one row short of a full buffer.
#[test]
fn a_restored_shape_is_held_to_each_guarantee_alone() {
    let unit = |n: u32| (0..n).map(|i| (f64::from(i), 1.0)).collect::<Vec<_>>();
    // Equal means are in order; the extremes are values.
    let ok = held(
        vec![(0.0, 1.0), (1.0, 2.0), (1.0, 1.0), (3.0, 1.0)],
        vec![(0.0, 1.0), (0.0, 2.0), (3.0, 1.0)],
        0.0,
        3.0,
    );
    assert!(ok.has_shape());
    assert!(held(unit(11), vec![], 0.0, 10.0).has_shape(), "delta + 1");
    assert!(!held(unit(12), vec![], 0.0, 11.0).has_shape(), "delta + 2");
    assert!(held(vec![], unit(79), 0.0, 78.0).has_shape(), "one short");
    assert!(!held(vec![], unit(80), 0.0, 79.0).has_shape(), "full");
    let bad: [(&str, Edit); 12] = [
        ("sine", |d| d.sin_b = f64::from_bits(d.sin_b.to_bits() + 1)),
        ("cosine", |d| {
            d.cos_b = f64::from_bits(d.cos_b.to_bits() + 1)
        }),
        ("compression", |d| d.compression = 9.0),
        ("centroids unordered", |d| d.centroids.swap(0, 3)),
        ("buffer unordered", |d| d.buffer.swap(0, 2)),
        ("centroid below lo", |d| d.centroids[0].0 = -1.0),
        ("centroid above hi", |d| d.centroids[3].0 = 4.0),
        ("row below lo", |d| d.buffer[0].0 = -1.0),
        ("row above hi", |d| d.buffer[2].0 = 4.0),
        ("weight 0", |d| d.centroids[1].1 = 0.0),
        ("weight below 0", |d| d.buffer[1].1 = -1.0),
        ("weight infinite", |d| d.buffer[1].1 = f64::INFINITY),
    ];
    for (what, edit) in bad {
        let mut d = ok.clone();
        edit(&mut d);
        assert!(!d.has_shape(), "{what}");
    }
}

/// Halving keeps a digest that still holds anything, centroids only or rows
/// only; it is as new only once both are gone.
#[test]
fn halving_keeps_what_still_weighs_in_either_store() {
    let mut merged = held(vec![(1.0, 4.0), (2.0, 4.0)], vec![], 1.0, 2.0);
    merged.halve_weights(2);
    assert_eq!(merged.centroids(), [(1.0, 1.0), (2.0, 1.0)]);
    assert_eq!((merged.lo, merged.hi), (1.0, 2.0));
    let mut rows = held(vec![], vec![(5.0, 4.0)], 5.0, 5.0);
    rows.halve_weights(1);
    assert_eq!(rows.read_points(), [(5.0, 2.0)]);
    assert_eq!((rows.lo, rows.hi), (5.0, 5.0));
    // Past the smallest double nothing is left, and it is as new.
    rows.halve_weights(2_000);
    assert_eq!(rows, TDigest::new(10.0).unwrap());
}

fn fed(rows: std::ops::Range<u32>) -> TDigest {
    let mut d = TDigest::new(20.0).unwrap();
    for i in rows {
        d.update(f64::from(i * 37 % 1009), 1.0);
    }
    d
}

/// Two digests that have not merged and together hold fewer than `8 delta`
/// rows stay exact: the same state as the rows fed to one. At `8 delta` they
/// merge, as `update` does on its `8 delta`th row.
#[test]
fn merging_unmerged_digests_keeps_the_rows_until_a_full_buffer() {
    for (a, b) in [(0, 5), (7, 3), (80, 79), (1, 158)] {
        let mut left = fed(0..a);
        left.merge_from(&fed(a..a + b)).unwrap();
        assert_eq!(left, fed(0..a + b), "{a} + {b}");
    }
    let mut left = fed(0..80);
    left.merge_from(&fed(80..160)).unwrap();
    assert_eq!(left.exact_points(), None);
    assert!(left.has_shape());
    assert_eq!(left.weight(), 160.0);
}

/// Merging takes every row of the other digest, whether it is in the other's
/// centroids, in its buffer, or both, into either kind of digest.
#[test]
fn merging_takes_every_row_of_both_digests() {
    for (a, b) in [(500, 30), (30, 500), (500, 700), (170, 0), (0, 170)] {
        let mut left = fed(0..a);
        left.merge_from(&fed(a..a + b)).unwrap();
        assert!(left.has_shape(), "{a} + {b}");
        assert_eq!(left.weight(), f64::from(a + b), "{a} + {b}");
        let all = fed(0..a + b);
        assert_eq!((left.lo, left.hi), (all.lo, all.hi), "{a} + {b}");
        let (got, want) = (left.quantile(0.5).unwrap(), all.quantile(0.5).unwrap());
        assert!((got - want).abs() < 60.0, "{a} + {b}: {got} {want}");
    }
}

/// Digests at different compressions are refused; an empty one changes
/// nothing.
#[test]
fn merging_is_between_digests_of_one_compression() {
    let mut d = fed(0..10);
    let e = d.merge_from(&TDigest::new(30.0).unwrap()).unwrap_err();
    assert!(e.contains("different compressions"), "{e}");
    d.merge_from(&TDigest::new(20.0).unwrap()).unwrap();
    assert_eq!(d, fed(0..10));
}

/// A digest's bytes are its fields and what it has allocated: none before a
/// row, the first eight rows' room after one, never more than the most it
/// may hold.
#[test]
fn the_bytes_are_the_fields_and_the_allocations() {
    let mut d = TDigest::new(20.0).unwrap();
    let fields = std::mem::size_of::<TDigest>();
    assert_eq!(d.bytes(), fields);
    d.update(1.0, 1.0);
    assert_eq!(d.bytes(), fields + 8 * 16);
    for i in 0..2_000 {
        d.update(f64::from(i % 31), 1.0);
        assert!(d.bytes() as u64 <= TDigest::max_bytes(20.0));
    }
    let held = d.centroids.capacity() + d.buffer.capacity();
    assert!(d.bytes() >= fields + 16 * held);
}

/// The buffer grows by doubling, from eight rows, and never past the `8
/// delta` it merges at.
#[test]
fn the_buffer_grows_by_doubling_to_its_cap() {
    let mut d = TDigest::new(20.0).unwrap();
    let mut held = Vec::new();
    for i in 0..159 {
        d.update(f64::from(i), 1.0);
        held.push(d.buffer.capacity());
    }
    let at = |rows: usize| held[rows - 1];
    assert_eq!([at(1), at(8), at(9), at(17), at(33)], [8, 8, 16, 32, 64]);
    assert_eq!([at(65), at(129), at(159)], [128, 160, 160]);
}

/// Centroids `(10, 2)`, `(20, 4)`, `(40, 2)` between 5 and 50: `N = 8`, their
/// centres at ranks 1, 4 and 7.
fn three() -> TDigest {
    held(
        vec![(10.0, 2.0), (20.0, 4.0), (40.0, 2.0)],
        vec![],
        5.0,
        50.0,
    )
}

fn close(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-12 * want.abs(),
        "{what}: {got} {want}"
    );
}

/// The plain read: a line from the smallest row to the first centre, from
/// centre to centre, and from the last to the largest row.
#[test]
fn a_quantile_is_read_on_the_lines_between_centres() {
    let d = three();
    for (t, want) in [
        (0.0, 5.0),
        (0.5, 7.5),
        (1.0, 10.0),
        (2.5, 15.0),
        (4.0, 20.0),
        (5.5, 30.0),
        (7.0, 40.0),
        (7.5, 45.0),
        (8.0, 50.0),
    ] {
        close(d.quantile(t / 8.0).unwrap(), want, &format!("rank {t}"));
    }
}

/// The flat-ended read: the end centroids' outer halves read their means, and
/// a line between neighbours runs only within half the lighter one's weight
/// of the boundary between them (ranks 2 and 6), or from a centre where that
/// reaches past it.
#[test]
fn a_flat_ended_quantile_is_read_on_the_bounded_lines() {
    let d = three();
    for (t, want) in [
        (0.0, 10.0),
        (1.0, 10.0),
        (2.0, 15.0),
        (3.0, 20.0),
        (4.5, 20.0),
        (5.0, 20.0),
        (6.0, 30.0),
        (6.5, 35.0),
        (7.0, 40.0),
        (8.0, 40.0),
    ] {
        let mut got = None;
        d.each_quantile_and_tail_flat_ends(&[t / 8.0], |i, r| {
            assert_eq!(i, 0);
            got = r;
        });
        close(got.unwrap().0, want, &format!("rank {t}"));
    }
}

/// The tail mean is the lower tail's below a level of a half and the upper
/// one's from a half on, by the partial-mass rule: whole centroids at their
/// means, the one the tail ends in at the weight still needed and no further
/// in than the quantile.
#[test]
fn a_tail_mean_is_the_partial_mass_of_its_side() {
    let d = three();
    let levels = [0.25, 0.375, 0.5, 0.625, 0.75];
    let got = d.quantiles_and_tails(&levels);
    let q = |t: f64| d.quantile(t / 8.0).unwrap();
    let want = [
        10.0,
        // The boundary's share is at the quantile: at rank 3, 2/3 of the way
        // from 10 to 20; at rank 5, 1/3 of the way from 20 to 40.
        (2.0 * 10.0 + (10.0 + 20.0 / 3.0)) / 3.0,
        (2.0 * 40.0 + 2.0 * 20.0) / 4.0,
        (2.0 * 40.0 + (20.0 + 20.0 / 3.0)) / 3.0,
        40.0,
    ];
    for ((p, r), want) in levels.iter().zip(got).zip(want) {
        let (quantile, tail) = r.unwrap();
        close(quantile, q(p * 8.0), "quantile");
        close(tail, want, &format!("tail at {p}"));
    }
}

/// A centroid whose weight the total cannot hold is read past by the
/// flat-ended read, and only by it.
#[test]
fn a_flat_ended_read_passes_over_a_weightless_centroid() {
    let d = held(
        vec![(10.0, 1.0), (11.0, 1e-30), (30.0, 1.0)],
        vec![],
        10.0,
        30.0,
    );
    let flat = |d: &TDigest| {
        let mut got = None;
        d.each_quantile_and_tail_flat_ends(&[0.5], |_, r| got = r);
        got.unwrap()
    };
    let without = held(vec![(10.0, 1.0), (30.0, 1.0)], vec![], 10.0, 30.0);
    assert_eq!(flat(&d), flat(&without));
    close(flat(&d).0, 20.0, "median");
    assert!(d.quantile(0.5).unwrap() < 12.0);
}

/// One centroid reads its mean at every level, both ways; none reads nothing.
#[test]
fn one_centroid_reads_its_mean_and_none_reads_nothing() {
    let one = held(vec![(7.0, 3.0)], vec![], 1.0, 9.0);
    let none = TDigest::new(10.0).unwrap();
    for p in [0.01, 0.2, 0.5, 0.9, 0.99] {
        assert_eq!(one.quantile(p), Some(7.0));
        let mut got = None;
        one.each_quantile_and_tail_flat_ends(&[p], |_, r| got = r);
        let (q, tail) = got.unwrap();
        assert_eq!(q, 7.0);
        close(tail, 7.0, "tail");
        none.each_quantile_and_tail_flat_ends(&[p], |_, r| got = r);
        assert_eq!(got, None);
        assert_eq!(none.quantiles_and_tails(&[p]), [None]);
        assert_eq!(none.quantile(p), None);
    }
}

/// A merged digest's reads walk the centroids with the buffered rows merged
/// in, and leave the state as it was.
#[test]
fn a_read_folds_the_buffer_into_a_copy() {
    let mut d = fed(0..200);
    let before = d.clone();
    let settled = d.settled();
    assert_eq!(d.read_points(), settled);
    assert!(settled != d.centroids());
    assert_eq!(settled.iter().map(|c| c.1).sum::<f64>(), 200.0);
    let levels = [0.1, 0.5, 0.9];
    let points = held(settled, vec![], d.lo, d.hi);
    assert_eq!(d.quantiles(&levels), points.quantiles(&levels));
    assert_eq!(
        d.quantiles_and_tails(&levels),
        points.quantiles_and_tails(&levels)
    );
    assert_eq!(d, before);
    d.reset();
    assert_eq!(d, TDigest::new(20.0).unwrap());
}

/// The weight the total cannot hold is judged by `total + w == total`: at a
/// total of exactly 2 a weight of `2^-52` rounds away when added, though not
/// when taken off.
#[test]
fn a_weight_is_weightless_when_adding_it_leaves_the_total() {
    let tiny = (-52.0f64).exp2();
    assert!(2.0 + tiny == 2.0 && 2.0 - tiny != 2.0);
    let d = held(
        vec![(10.0, 1.0), (11.0, tiny), (30.0, 1.0)],
        vec![],
        10.0,
        30.0,
    );
    let mut got = None;
    d.each_quantile_and_tail_flat_ends(&[0.5], |_, r| got = r);
    close(got.unwrap().0, 20.0, "median");
}

/// The level a compression resolves from is half the mass its outer centroid
/// may hold, `sin^2(pi / delta) / 2`.
#[test]
fn the_resolved_level_is_half_the_outer_centroids_mass() {
    for delta in [10.0, 100.0, 250.0] {
        let want = (std::f64::consts::PI / delta).sin().powi(2) / 2.0;
        let got = TDigest::resolved_from(delta);
        assert!((got - want).abs() <= 1e-10 * want, "{delta}: {got} {want}");
    }
}

/// At a centroid's centre of rank the read is its mean, to the bit, however
/// far off the neighbouring knot is: a line that ends there is not the one
/// read (`lo + (c - lo)` is 0 for `lo = -1e17`, `c = 1`).
#[test]
fn a_read_at_a_centre_is_that_centroids_mean() {
    // Centres at ranks 1 and 3 of 4.
    let ends = held(vec![(1.0, 2.0), (2.0, 2.0)], vec![], -1e17, 1e17);
    assert_eq!(ends.quantile(0.25), Some(1.0), "first");
    assert_eq!(ends.quantile(0.75), Some(2.0), "last");
    // The middle centre of three centroids of weight 1: rank 1.5 of 3.
    let middle = held(
        vec![(-1e17, 1.0), (1.0, 1.0), (2.0, 1.0)],
        vec![],
        -2e17,
        9.0,
    );
    assert_eq!(middle.quantile(0.5), Some(1.0));
}

/// The end pieces run over half the end centroid's weight: with weights of 4,
/// halfway along each is rank 1 from its end.
#[test]
fn the_end_lines_run_over_half_the_end_weights() {
    let d = held(vec![(10.0, 4.0), (30.0, 4.0)], vec![], 0.0, 40.0);
    close(d.quantile(1.0 / 8.0).unwrap(), 5.0, "lower end");
    close(d.quantile(7.0 / 8.0).unwrap(), 35.0, "upper end");
}
