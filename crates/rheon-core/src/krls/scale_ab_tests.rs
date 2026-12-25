//! The warm-up sketch: what it takes, when it compresses, and the `k_1` merge
//! limit it compresses to.

use super::*;

fn holds(d: &MiniDigest) -> (usize, f64, f64, f64) {
    (d.centroids.len(), d.w_sum, d.lo, d.hi)
}

#[test]
fn a_sketch_takes_a_finite_value_of_a_positive_finite_weight() {
    let mut d = MiniDigest::new();
    assert!(d.is_empty());
    d.push(5.0, 2.0);
    assert!(!d.is_empty());
    for (x, w) in [
        (f64::NAN, 1.0),
        (f64::INFINITY, 1.0),
        (1.0, 0.0),
        (1.0, -1.0),
        (1.0, f64::INFINITY),
        (1.0, f64::NAN),
    ] {
        d.push(x, w);
        assert_eq!(holds(&d), (1, 2.0, 5.0, 5.0), "({x}, {w})");
    }
    // The least and greatest values follow.
    d.push(1.0, 1.0);
    d.push(9.0, 1.0);
    d.push(3.0, 1.0);
    assert_eq!(holds(&d), (4, 5.0, 1.0, 9.0));
    // A weight that would carry the total past a double is not taken.
    let mut d = MiniDigest::new();
    d.push(1.0, f64::MAX);
    d.push(2.0, f64::MAX);
    assert_eq!(holds(&d), (1, f64::MAX, 1.0, 1.0));
    // A sketch with no weight, or no centroid, holds nothing.
    let none = MiniDigest {
        centroids: vec![(1.0, 0.0)],
        ..MiniDigest::new()
    };
    let bare = MiniDigest {
        w_sum: 1.0,
        ..MiniDigest::new()
    };
    assert!(none.is_empty() && bare.is_empty());
}

#[test]
fn an_open_sketch_compresses_at_its_buffer_size() {
    let mut d = MiniDigest::new();
    for i in 1..26 {
        d.push(f64::from(i), 1.0);
        assert_eq!(d.centroids.len(), i as usize, "after {i}");
    }
    d.push(26.0, 1.0);
    assert!(d.centroids.len() <= MAX_BLOCK_CENTROIDS);
}

/// The `k_1` merge: with `k(q) = delta / (2 pi) asin(2q - 1)` at `delta = 12`,
/// a centroid absorbs the next, in order of value, while the `k` of its far
/// edge stays within 1 of the `k` of its near edge.
fn k1_merge(mut points: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    points.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n: f64 = points.iter().map(|p| p.1).sum();
    let k = |q: f64| 12.0 / (2.0 * std::f64::consts::PI) * (2.0 * q - 1.0).clamp(-1.0, 1.0).asin();
    let mut out: Vec<(f64, f64)> = Vec::new();
    let mut before = 0.0;
    for (c, w) in points {
        if let Some(last) = out.last_mut() {
            let joined = last.1 + w;
            if k((before + joined) / n) - k(before / n) <= 1.0 {
                last.0 += (c - last.0) * (w / joined);
                last.1 = joined;
                continue;
            }
            before += last.1;
        }
        out.push((c, w));
    }
    out
}

#[test]
fn a_compressed_sketch_is_the_k1_merge_of_its_values() {
    let mut s = 0x5eed_u64;
    let mut u = || {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        ((s >> 11) as f64) / ((1u64 << 53) as f64)
    };
    for n in [14, 15, 26, 40, 200] {
        for _ in 0..50 {
            // Weights in 64ths, whose sums are exact in either order.
            let points: Vec<(f64, f64)> = (0..n)
                .map(|_| (u() * 10.0, (u() * 64.0).floor() / 64.0 + 0.125))
                .collect();
            let want = k1_merge(points.clone());
            let mut d = MiniDigest {
                w_sum: points.iter().map(|p| p.1).sum(),
                centroids: points,
                lo: 0.0,
                hi: 10.0,
            };
            d.compress();
            assert_eq!(d.centroids.len(), want.len(), "{n} points");
            for (got, want) in d.centroids.iter().zip(&want) {
                assert!(
                    (got.0 - want.0).abs() < 1e-9 && (got.1 - want.1).abs() < 1e-9,
                    "{n} points: {got:?} against {want:?}"
                );
            }
        }
    }
}

/// The two Hermite shares of the variance of `ln IQR` are the whole of the
/// i.i.d. Gaussian's, `0.25 / (C_IQR phi(z_{0.75}))^2`.
#[test]
fn the_variance_shares_add_to_the_gaussian_variance() {
    let z = 0.674_489_750_196_081_7_f64;
    let phi = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let want = 0.25 / (C_IQR * phi).powi(2);
    assert!(
        (HERMITE_PERSIST + HERMITE_WHITE - want).abs() < 1e-4,
        "{want}"
    );
    const { assert!(HERMITE_WHITE > 0.0 && HERMITE_PERSIST > 0.0) };
}

/// The quantile of centroids in order: linear between the points at each
/// centroid's middle cumulative weight, from `lo` at 0 to `hi` at the total.
fn interpolated(c: &[(f64, f64)], lo: f64, hi: f64, p: f64) -> f64 {
    let total: f64 = c.iter().map(|x| x.1).sum();
    let mut knots = vec![(0.0, lo)];
    let mut before = 0.0;
    for &(at, w) in c {
        knots.push((before + 0.5 * w, at));
        before += w;
    }
    knots.push((total, hi));
    let target = p * total;
    let j = knots
        .partition_point(|k| k.0 < target)
        .clamp(1, knots.len() - 1);
    let ((a, x), (b, y)) = (knots[j - 1], knots[j]);
    x + (target - a) / (b - a) * (y - x)
}

/// Sorted centroids of weights in 64ths, with a span past them.
fn centroids(n: usize, u: &mut dyn FnMut() -> f64) -> (Vec<(f64, f64)>, f64, f64, f64) {
    let mut at = 0.0;
    let c: Vec<(f64, f64)> = (0..n)
        .map(|_| {
            at += 0.25 + u();
            (at, (u() * 64.0).floor() / 64.0 + 0.125)
        })
        .collect();
    let total = c.iter().map(|x| x.1).sum();
    (c, total, -1.0 - u(), at + 0.5 + u())
}

fn stream() -> impl FnMut() -> f64 {
    let mut s = 0xfeed_u64;
    move || {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        ((s >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

#[test]
fn a_quantile_is_interpolated_between_the_centroids() {
    let mut u = stream();
    for n in [2, 3, 7, 13, 30] {
        for _ in 0..40 {
            let (c, total, lo, hi) = centroids(n, &mut u);
            for p in [0.001, 0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98, 0.999, u()] {
                let got = MiniDigest::quantile_of_sorted(&c, total, lo, hi, p);
                let want = interpolated(&c, lo, hi, p);
                assert!(
                    (got - want).abs() < 1e-9,
                    "{n} at {p}: {got} against {want}"
                );
            }
            assert_eq!(MiniDigest::quantile_of_sorted(&c, total, lo, hi, 0.0), lo);
            assert_eq!(MiniDigest::quantile_of_sorted(&c, total, lo, hi, 1.0), hi);
        }
    }
    // A single centroid is every quantile of its sketch, and so is the one
    // value of a sketch with no span.
    let one = [(3.0, 2.0)];
    let two = [(3.0, 1.0), (3.0, 1.0)];
    assert_eq!(
        MiniDigest::quantile_of_sorted(&one, 2.0, 1.0, 9.0, 0.9),
        3.0
    );
    assert_eq!(
        MiniDigest::quantile_of_sorted(&two, 2.0, 3.0, 3.0, 0.9),
        3.0
    );
}

/// The interquartile range of the difference of two independent draws: the
/// quartiles of every pair's difference, weighted by the product of its
/// shares, over the centroids held to `k_1` at most.
#[test]
fn the_pairwise_iqr_is_the_quartiles_of_every_difference() {
    let want = |c: &[(f64, f64)], total: f64, span: f64| {
        let mut pairs = Vec::new();
        for &(a, wa) in c {
            for &(b, wb) in c {
                pairs.push((a - b, (wa / total) * (wb / total)));
            }
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        interpolated(&pairs, -span, span, 0.75) - interpolated(&pairs, -span, span, 0.25)
    };
    let mut u = stream();
    for n in [2, 3, 9, 13, 14, 25] {
        for _ in 0..20 {
            let (c, total, lo, hi) = centroids(n, &mut u);
            let got = MiniDigest::pairwise_diff_iqr(&c, total, lo, hi).unwrap();
            let held = if n > MAX_BLOCK_CENTROIDS {
                k1_merge(c.clone())
            } else {
                c.clone()
            };
            let want = want(&held, total, hi - lo);
            assert!((got - want).abs() < 1e-9, "{n}: {got} against {want}");
        }
    }
    let two = [(1.0, 1.0), (2.0, 1.0)];
    assert!(MiniDigest::pairwise_diff_iqr(&two, 2.0, 1.0, 2.0).is_some());
    for (c, total, lo, hi) in [
        (&two[..1], 1.0, 1.0, 2.0),
        (&two[..], 0.0, 1.0, 2.0),
        (&two[..], -2.0, 1.0, 2.0),
        (&two[..], f64::INFINITY, 1.0, 2.0),
        (&two[..], 2.0, 2.0, 2.0),
        (&two[..], 2.0, f64::NEG_INFINITY, 2.0),
        (&two[..], 2.0, 1.0, f64::INFINITY),
    ] {
        assert_eq!(
            MiniDigest::pairwise_diff_iqr(c, total, lo, hi),
            None,
            "{total} {lo} {hi}"
        );
    }
}

#[test]
fn the_pairwise_iqr_weighs_each_pair_by_its_share() {
    let c = [(0.0, 1.0), (1.0, 2.0), (4.0, 0.5)];
    let at = |scale: f64| {
        let c: Vec<(f64, f64)> = c.iter().map(|&(x, w)| (x, w * scale)).collect();
        let total = c.iter().map(|x| x.1).sum();
        MiniDigest::pairwise_diff_iqr(&c, total, -1.0, 5.0).unwrap()
    };
    // A share is a weight over the total, whatever the unit of weight.
    let one = at(1.0);
    for scale in [1e200, 1e-200] {
        assert!((at(scale) - one).abs() < 1e-9, "{scale}: {}", at(scale));
    }
    // A pair whose weight underflows is no pair.
    let with = [(0.0, 1.0), (1.0, 1.0), (9.0, 1e-200)];
    let without = &with[..2];
    assert_eq!(
        MiniDigest::pairwise_diff_iqr(&with, 2.0, -1.0, 10.0),
        MiniDigest::pairwise_diff_iqr(without, 2.0, -1.0, 10.0),
    );
}

/// Centroids that coincide leave the difference's spread to its support,
/// `-(hi - lo)` to `hi - lo`; where every pair is alike there is none.
#[test]
fn the_pairwise_iqr_of_coinciding_centroids_is_read_from_the_span() {
    // Half the pairs' weight on the first: the lower quartile is read
    // between the support's end and it. The difference of two draws of one
    // value is 0, so this spread is how tied pairs are interpolated, not a
    // property of the distribution.
    let c = [(5.0, 100.0), (5.0, 1.0)];
    let p = |w: f64| w / 101.0;
    let pairs = [
        (0.0, p(100.0) * p(100.0)),
        (0.0, p(100.0) * p(1.0)),
        (0.0, p(1.0) * p(100.0)),
        (0.0, p(1.0) * p(1.0)),
    ];
    let want = interpolated(&pairs, -4.0, 4.0, 0.75) - interpolated(&pairs, -4.0, 4.0, 0.25);
    let got = MiniDigest::pairwise_diff_iqr(&c, 101.0, 3.0, 7.0).unwrap();
    assert!(
        want > 0.0 && (got - want).abs() < 1e-9,
        "{got} against {want}"
    );
    let even = [(5.0, 1.0), (5.0, 1.0)];
    assert_eq!(MiniDigest::pairwise_diff_iqr(&even, 2.0, 3.0, 7.0), None);
}

#[test]
fn a_sketchs_iqr_is_its_quartiles_and_0_where_empty_or_one_value() {
    let mut u = stream();
    let mut buf = Vec::new();
    for n in [2, 5, 12] {
        for _ in 0..20 {
            let (c, total, lo, hi) = centroids(n, &mut u);
            let d = MiniDigest {
                centroids: c.clone(),
                w_sum: total,
                lo,
                hi,
            };
            let want = interpolated(&c, lo, hi, 0.75) - interpolated(&c, lo, hi, 0.25);
            let got = d.iqr_with_scratch(&mut buf).unwrap();
            assert!((got - want).abs() < 1e-9, "{n}: {got} against {want}");
        }
    }
    assert_eq!(MiniDigest::new().iqr_with_scratch(&mut buf), Some(0.0));
    let none = MiniDigest {
        centroids: vec![(1.0, 1.0), (2.0, 1.0)],
        lo: 0.0,
        hi: 5.0,
        w_sum: 0.0,
    };
    assert_eq!(none.iqr_with_scratch(&mut buf), Some(0.0));
}

/// A sketch of one value in each place.
fn sketch(values: &[f64]) -> MiniDigest {
    let mut d = MiniDigest::new();
    for &v in values {
        d.push(v, 1.0);
    }
    d
}

#[test]
fn a_sketch_is_refused_where_it_could_not_have_been_written() {
    let d = sketch(&[1.0, 2.0, 3.0]);
    assert!(d.has_shape(3));
    assert!(!d.has_shape(2), "more centroids than are held");
    let damaged = |edit: &dyn Fn(&mut MiniDigest)| {
        let mut b = d.clone();
        edit(&mut b);
        !b.has_shape(3)
    };
    for bad in [f64::NAN, f64::INFINITY, -1.0] {
        assert!(damaged(&|d| d.w_sum = bad), "w_sum {bad}");
        assert!(damaged(&|d| d.centroids[0].1 = bad), "weight {bad}");
    }
    assert!(damaged(&|d| d.centroids[0].1 = 0.0));
    for bad in [f64::NAN, f64::INFINITY] {
        assert!(damaged(&|d| d.lo = bad), "lo {bad}");
        assert!(damaged(&|d| d.hi = bad), "hi {bad}");
        assert!(damaged(&|d| d.centroids[1].0 = bad), "value {bad}");
    }
    assert!(damaged(&|d| d.lo = 4.0), "a least value past the greatest");
    // An empty sketch's bounds are both 0 and mean nothing.
    assert!(!damaged(&|d| {
        d.w_sum = 0.0;
        d.centroids.clear();
        d.lo = 4.0;
    }));
}

#[test]
fn a_sketch_counts_48_bytes_and_16_a_centroid() {
    assert_eq!(MiniDigest::new().bytes(), 48);
    assert_eq!(sketch(&[1.0, 2.0, 3.0]).bytes(), 48 + 3 * 16);
}

#[test]
fn blocks_are_gathered_with_their_weight_and_bounds() {
    let mut buf = Vec::new();
    let blocks = [sketch(&[3.0, 1.0]), MiniDigest::new(), sketch(&[-2.0, 2.0])];
    assert_eq!(
        collect_blocks(blocks.iter(), &mut buf),
        Some((4.0, -2.0, 3.0))
    );
    assert_eq!(buf, [(-2.0, 1.0), (1.0, 1.0), (2.0, 1.0), (3.0, 1.0)]);
    assert_eq!(collect_blocks([MiniDigest::new()].iter(), &mut buf), None);
    // A weight past a double, or a bound that is not finite, is no summary.
    let heavy = |w| MiniDigest {
        w_sum: w,
        ..sketch(&[1.0])
    };
    let two = [heavy(f64::MAX), heavy(f64::MAX)];
    assert_eq!(collect_blocks(two.iter(), &mut buf), None);
    for (lo, hi) in [(f64::NEG_INFINITY, 1.0), (1.0, f64::INFINITY)] {
        let one = [MiniDigest {
            lo,
            hi,
            ..sketch(&[1.0])
        }];
        assert_eq!(collect_blocks(one.iter(), &mut buf), None, "{lo} {hi}");
    }
}

#[test]
fn a_feature_records_its_differences_and_halves_its_blocks_in_pairs() {
    let mut f = FeatureWarmup::new();
    f.push(1.0, 2.0);
    f.push(5.0, 3.0);
    assert_eq!(f.diffs.centroids, [(4.0, 2.0)]);
    let mut f = FeatureWarmup::new();
    for v in 0..6 {
        f.push(f64::from(v), 1.0);
        f.close_block();
    }
    f.halve_blocks();
    let held: Vec<(f64, f64)> = f.blocks.iter().map(|b| (b.lo, b.hi)).collect();
    assert_eq!(held, [(0.0, 1.0), (2.0, 3.0), (4.0, 5.0)]);
}

#[test]
fn a_warming_feature_is_refused_where_it_could_not_have_been_written() {
    let mut f = FeatureWarmup::new();
    for v in 0..4 {
        f.push(f64::from(v), 1.0);
        f.close_block();
    }
    f.push(1.0, 1.0);
    f.push(2.0, 1.0);
    assert!(f.has_shape(4));
    assert!(!f.has_shape(3), "a block too few");
    let damaged = |edit: &dyn Fn(&mut FeatureWarmup)| {
        let mut b = f.clone();
        edit(&mut b);
        !b.has_shape(4)
    };
    let many = |n: i32| {
        let mut d = MiniDigest::new();
        for i in 0..n {
            d.centroids.push((f64::from(i), 1.0));
        }
        d.w_sum = f64::from(n);
        d.hi = f64::from(n - 1);
        d
    };
    // A closed block holds at most one past `delta + 1`, an open one the
    // buffer.
    assert!(!damaged(&|f| f.blocks[0] = many(14)));
    assert!(damaged(&|f| f.blocks[0] = many(15)));
    assert!(!damaged(&|f| f.cur = many(26)));
    assert!(damaged(&|f| f.cur = many(27)));
    assert!(damaged(&|f| f.diffs = many(27)));
    for (x, w) in [
        (f64::NAN, 1.0),
        (f64::INFINITY, 1.0),
        (1.0, f64::INFINITY),
        (1.0, 0.0),
        (1.0, -1.0),
    ] {
        assert!(damaged(&|f| f.prev = Some((x, w))), "({x}, {w})");
    }
    assert!(!damaged(&|f| f.prev = None));
}

/// Quartiles further apart than a double holds are no range.
#[test]
fn a_range_past_a_double_is_no_iqr() {
    let d = MiniDigest {
        centroids: vec![(-1e308, 1.0), (1e308, 1.0)],
        w_sum: 2.0,
        lo: -1e308,
        hi: 1e308,
    };
    assert_eq!(d.iqr_with_scratch(&mut Vec::new()), None);
}

/// A feature that holds nothing counts its header and two empty sketches.
/// The bound is the count of a feature whose every block and buffer is full.
#[test]
fn a_warming_feature_counts_its_sketches_and_is_bounded_by_a_full_one() {
    assert_eq!(FeatureWarmup::new().bytes(), 64 + 48 + 48);
    assert_eq!(ScaleWarmup::new(2).current_bytes(), 64 + 2 * 160);

    let full = |n: usize| MiniDigest {
        centroids: (0..n).map(|i| (i as f64, 1.0)).collect(),
        w_sum: n as f64,
        lo: 0.0,
        hi: n as f64 - 1.0,
    };
    let f = FeatureWarmup {
        blocks: (0..MAX_BLOCKS).map(|_| full(MAX_BLOCK_CENTROIDS)).collect(),
        cur: full(OPEN_COMPRESS_AT),
        diffs: full(OPEN_COMPRESS_AT),
        prev: None,
    };
    assert_eq!(f.bytes(), FeatureWarmup::max_bytes());
    assert_eq!(
        ScaleWarmup::max_bytes(3),
        64 + 3 * FeatureWarmup::max_bytes()
    );
}

/// A row of no weight, of a negative or an infinite one, or one that takes
/// the total weight past a double, changes nothing.
#[test]
fn a_row_the_warm_up_cannot_weigh_changes_nothing() {
    let mut w = ScaleWarmup::new(1);
    assert!(w.update(&[1.0], 2.0));
    let held = w.clone();
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(!w.update(&[5.0], bad), "weight {bad}");
        assert_eq!(w, held, "weight {bad}");
    }
    w.w_sum = f64::MAX;
    let held = w.clone();
    assert!(!w.update(&[5.0], f64::MAX));
    assert_eq!(w, held);
}

/// Two features of the rows `i = 0..n`, at the block length given.
fn warmed(
    n: usize,
    block_len: u64,
    x0: impl Fn(usize) -> f64,
    weight: impl Fn(usize) -> f64,
) -> ScaleWarmup {
    let mut u = stream();
    let mut w = ScaleWarmup::new(2);
    w.block_len = block_len;
    for i in 0..n {
        let x1 = u() - 0.5;
        w.update(&[x0(i), x1], weight(i));
    }
    w
}

/// Eight closed blocks of one length and no open one are the least the test
/// reads.
#[test]
fn the_freeze_test_reads_8_closed_blocks_or_more() {
    let even = |_| 1.0;
    let x = |i: usize| (i % 5) as f64;
    assert!(warmed(16, 2, x, even).try_freeze(1e9).is_some());
    assert!(warmed(14, 2, x, even).try_freeze(1e9).is_none());
    let mut open = warmed(16, 2, x, even);
    open.cur_count = 1;
    assert!(open.try_freeze(1e9).is_none());
}

/// Three blocks that carry nearly all the weight are a Kish size of 3.1
/// blocks, under the 4 the jackknife needs.
#[test]
fn blocks_of_a_kish_size_under_4_are_not_tested() {
    let x = |i: usize| (i % 5) as f64;
    let heavy = |i: usize| if i % 8 < 3 { 10.0 } else { 0.1 };
    assert!(warmed(8, 1, x, |_| 1.0).try_freeze(1e9).is_some());
    assert!(warmed(8, 1, x, heavy).try_freeze(1e9).is_none());
}

/// A feature whose range no double holds passes through, centred at its
/// least value, as a constant one does.
#[test]
fn a_feature_whose_range_is_past_a_double_passes_through() {
    let x = |i: usize| if i.is_multiple_of(2) { -1e308 } else { 1e308 };
    let f = warmed(16, 1, x, |_| 1.0)
        .try_freeze(1e9)
        .expect("x1 freezes");
    assert_eq!(f.inv_sd[0], 0.0);
    assert_eq!(f.center[0], -1e308);
    assert!(f.inv_sd[1] > 0.0);
}

/// Quartiles so close that the reciprocal of their distance overflows give
/// no scale: the feature passes through and the others still freeze.
#[test]
fn quartiles_too_close_to_invert_give_a_feature_no_scale() {
    let x = |i: usize| if i.is_multiple_of(2) { 0.0 } else { 1e-310 };
    let f = warmed(16, 1, x, |_| 1.0)
        .try_freeze(1e9)
        .expect("x1 freezes");
    assert_eq!(f.inv_sd[0], 0.0);
    assert!(f.inv_sd[1] > 0.0);
}

/// Quartiles as far apart as a double nearly holds still scale by their
/// distance over that of a standard Gaussian.
#[test]
fn quartiles_nearly_a_double_apart_are_a_scale() {
    let x = |i: usize| if i.is_multiple_of(2) { -7e307 } else { 7e307 };
    let f = warmed(16, 1, x, |_| 1.0).try_freeze(1e9).expect("freezes");
    let want = C_IQR / 1.4e308;
    assert!((f.inv_sd[0] / want - 1.0).abs() < 1e-12, "{}", f.inv_sd[0]);
}

/// The 16th block is read by the test, then the pairs are merged.
#[test]
fn sixteen_blocks_coarsen_to_8_of_twice_the_length() {
    let mut w = warmed(15, 1, |i| i as f64, |_| 1.0);
    w.maybe_coarsen();
    assert_eq!((w.features[0].blocks.len(), w.block_len), (15, 1));
    w.update(&[15.0, 0.0], 1.0);
    w.maybe_coarsen();
    assert_eq!((w.features[0].blocks.len(), w.block_len), (8, 2));
    assert!(w.has_shape(2));
}

/// Centroids of the blocks given, in order, with their weight and bounds.
fn gathered(blocks: &[&MiniDigest]) -> (Vec<(f64, f64)>, f64, f64, f64) {
    let mut c: Vec<(f64, f64)> = blocks.iter().flat_map(|b| b.centroids.clone()).collect();
    c.sort_by(|a, b| a.0.total_cmp(&b.0));
    let w = blocks.iter().map(|b| b.w_sum).sum();
    let lo = blocks.iter().map(|b| b.lo).fold(f64::INFINITY, f64::min);
    let hi = blocks
        .iter()
        .map(|b| b.hi)
        .fold(f64::NEG_INFINITY, f64::max);
    (c, w, lo, hi)
}

/// `ln` of the interquartile range of those blocks over a standard Gaussian's.
fn ln_scale(blocks: &[&MiniDigest]) -> f64 {
    let (c, _, lo, hi) = gathered(blocks);
    ((interpolated(&c, lo, hi, 0.75) - interpolated(&c, lo, hi, 0.25)) / C_IQR).ln()
}

/// The root mean square error of one feature's `ln s`, term by term: the
/// delete-one-block jackknife of blocks of unequal weight, the long-run
/// variance from the lag-1 correlation the differences show, the variance
/// as the larger of the two, and the bias as the larger of the growth of the
/// scale over its quarters' and half the long-run factor of the mean.
fn rmse_of(w: &ScaleWarmup) -> f64 {
    let f = &w.features[0];
    let blocks: Vec<&MiniDigest> = f.blocks.iter().collect();
    let b = blocks.len();
    let total: f64 = blocks.iter().map(|x| x.w_sum).sum();
    let squares: f64 = blocks.iter().map(|x| x.w_sum * x.w_sum).sum();
    let b_kish = total * total / squares;
    let q = w.q_sum * 4.0_f64.powi(w.q_scale);
    let n_kish = w.w_sum * w.w_sum / q;
    let ln_s = ln_scale(&blocks);

    let pseudo: Vec<(f64, f64)> = (0..b)
        .map(|j| {
            let rest: Vec<&MiniDigest> = (0..b).filter(|&i| i != j).map(|i| blocks[i]).collect();
            let share = blocks[j].w_sum / total;
            (share, (ln_s - ln_scale(&rest)) / share)
        })
        .collect();
    let mean: f64 = pseudo.iter().map(|&(s, p)| s * p).sum();
    let v_jack = pseudo
        .iter()
        .map(|&(s, p)| (s * (p - mean)).powi(2))
        .sum::<f64>()
        * b_kish
        / (b_kish - 1.0);

    let mut scratch = Vec::new();
    let (c, weight, lo, hi) = gathered(&blocks);
    let iqr_dx = f.diffs.iqr_with_scratch(&mut scratch);
    let iqr_pair = MiniDigest::pairwise_diff_iqr(&c, weight, lo, hi);
    let r1 = match (iqr_dx, iqr_pair) {
        (Some(dx), Some(p)) if dx > 0.0 && p > 0.0 => (1.0 - (dx / p).powi(2)).clamp(0.0, 0.9999),
        _ => 0.0,
    };
    let lrv_var = (1.0 + r1 * r1) / (1.0 - r1 * r1);
    let lrv_mean = (1.0 + r1) / (1.0 - r1);
    let v_ar1 = (HERMITE_PERSIST * lrv_var + HERMITE_WHITE) / n_kish;
    let v = v_jack.max(v_ar1);

    let mut quarters = 0.0;
    let mut held = 0.0;
    for i in 0..4 {
        let part = &blocks[i * b / 4..(i + 1) * b / 4];
        let w_part: f64 = part.iter().map(|x| x.w_sum).sum();
        quarters += w_part * ln_scale(part);
        held += w_part;
    }
    let growth = (ln_s - quarters / held).max(0.0);
    let bias = growth.max(0.5 * lrv_mean / n_kish);
    (v + bias * bias).sqrt()
}

/// Independent, heteroscedastic, autocorrelated, widening and steadily
/// rising streams, in blocks of equal and of unequal weight: the scales
/// freeze at a precision just above the error and not just below it.
#[test]
fn the_scales_freeze_where_the_error_of_the_log_scale_meets_the_precision() {
    let mut u = stream();
    for kind in 0..5 {
        // Blocks of one row are short enough that both variances are large.
        let shapes = [
            (16, 8, false),
            (16, 8, true),
            (9, 6, false),
            (11, 5, true),
            (8, 1, false),
            (8, 1, true),
        ];
        for (blocks, block_len, uneven) in shapes {
            for seed in 0..12 {
                let mut w = ScaleWarmup::new(1);
                w.block_len = block_len;
                let mut ar = 0.0;
                for i in 0..blocks * block_len {
                    let z = u() + u() + u() - 1.5;
                    let block = i / block_len;
                    let x = match kind {
                        0 => z,
                        1 => z * if block % 2 == 0 { 1.0 } else { 6.0 },
                        2 => {
                            ar = 0.9 * ar + z;
                            ar
                        }
                        3 => z * (1.0 + i as f64 / 10.0),
                        _ => i as f64,
                    };
                    let weight = if uneven {
                        1.0 + (block % 3) as f64
                    } else {
                        1.0
                    };
                    w.update(&[x], weight);
                }
                let e = rmse_of(&w);
                let at =
                    format!("kind {kind}, {blocks} blocks of {block_len}, {uneven}, seed {seed}");
                assert!(w.try_freeze(e * (1.0 + 1e-9)).is_some(), "{at}: {e}");
                assert!(w.try_freeze(e * (1.0 - 1e-9)).is_none(), "{at}: {e}");
            }
        }
    }
}

/// `n` rows of one feature that is `base` but on every `every`th row, where
/// it is `other`.
fn rare(n: usize, every: usize, base: f64, other: f64) -> ScaleWarmup {
    let mut w = ScaleWarmup::new(1);
    w.block_len = n as u64 / 10;
    for i in 0..n {
        let x = if i % every == every / 2 { other } else { base };
        w.update(&[x], 1.0);
    }
    w
}

/// A feature whose quartiles coincide is scaled by its 5% to 95% distance
/// over a standard Gaussian's, centred at its median. With no bulk feature
/// beside it, the freeze waits for as many rows as independent Gaussian ones
/// would need.
#[test]
fn a_sparse_feature_alone_freezes_at_the_independent_rows_precision() {
    let w = rare(100, 10, 5.0, 9.0);
    let floor = (GAUSS_VAR_LN_IQR / 100.0).sqrt();
    let f = w.try_freeze(floor * (1.0 + 1e-9)).expect("freezes");
    assert_eq!(f.center[0], 5.0);
    assert_eq!(f.drift_var[0], 0.0);
    let want = C_Q90 / 4.0;
    assert!((f.inv_sd[0] / want - 1.0).abs() < 1e-12, "{}", f.inv_sd[0]);
    assert!(w.try_freeze(floor * (1.0 - 1e-9)).is_none());
}

/// Rows rarer than the 5% tails are scaled by the median distance of those
/// off the median from it.
#[test]
fn a_feature_rarer_than_its_tails_is_scaled_by_its_distance_from_the_median() {
    let f = rare(200, 50, 5.0, 105.0).try_freeze(1e9).expect("freezes");
    assert_eq!(f.center[0], 5.0);
    assert!((f.inv_sd[0] - 0.01).abs() < 1e-15, "{}", f.inv_sd[0]);
}

/// Two values nearly a double apart: the 5% to 95% distance is still a scale.
#[test]
fn a_sparse_feature_nearly_a_double_wide_has_a_scale() {
    let f = rare(100, 10, 0.0, 1e308).try_freeze(1e9).expect("freezes");
    let want = C_Q90 / 1e308;
    assert!((f.inv_sd[0] / want - 1.0).abs() < 1e-12, "{}", f.inv_sd[0]);
}

/// A distance too small to invert is no scale.
#[test]
fn a_distance_too_small_to_invert_is_no_scale() {
    let x = |i: usize| if i % 50 == 25 { 1e-310 } else { 0.0 };
    let f = warmed(160, 10, x, |_| 1.0)
        .try_freeze(1e9)
        .expect("x1 freezes");
    assert_eq!(f.inv_sd[0], 0.0);
}

/// Asking whether a row would freeze the scales reads a copy: it says yes
/// only where the row closes a block and the closed blocks meet the
/// precision.
#[test]
fn a_row_would_freeze_only_where_it_closes_a_block_that_meets_the_precision() {
    let x = |i: usize| (i % 5) as f64;
    let w = warmed(15, 1, x, |_| 1.0);
    let held = w.clone();
    assert!(w.would_freeze_after(&[2.0, 0.1], 1.0, 1e9));
    assert!(!w.would_freeze_after(&[2.0, 0.1], 1.0, 1e-9));
    assert!(!w.would_freeze_after(&[2.0, 0.1], 0.0, 1e9));
    assert_eq!(w, held);
    let mut open = warmed(16, 2, x, |_| 1.0);
    assert!(!open.would_freeze_after(&[2.0, 0.1], 1.0, 1e9));
    open.update(&[1.0, 0.2], 1.0);
    assert!(open.would_freeze_after(&[2.0, 0.1], 1.0, 1e9));
}

/// A warm-up is refused on reload where any one of its fields could not have
/// been written.
#[test]
fn a_warm_up_is_refused_where_one_field_could_not_have_been_written() {
    let good = warmed(5, 1, |i| i as f64, |_| 1.0);
    assert!(good.has_shape(2));
    assert!(!good.has_shape(3));
    type Break = (&'static str, fn(&mut ScaleWarmup));
    let breaks: [Break; 9] = [
        ("w_sum", |w| w.w_sum = f64::INFINITY),
        ("w_sum", |w| w.w_sum = -1.0),
        ("q_sum", |w| w.q_sum = f64::INFINITY),
        ("q_sum", |w| w.q_sum = -1.0),
        ("q_scale", |w| w.q_scale = i32::MAX),
        ("block_len", |w| {
            w.block_len = 0;
            w.cur_count = 0;
        }),
        ("cur_count", |w| w.cur_count = w.block_len),
        ("a feature", |w| w.features[1].prev = Some((0.0, -1.0))),
        ("a feature's blocks", |w| {
            w.features[1].blocks.pop();
        }),
    ];
    for (what, spoil) in breaks {
        let mut w = good.clone();
        spoil(&mut w);
        assert!(!w.has_shape(2), "{what}");
    }
    assert!(!warmed(16, 1, |i| i as f64, |_| 1.0).has_shape(2));
}

/// The drift step's cache holds no state: any two compare equal.
#[test]
fn the_drift_step_cache_compares_equal_to_any_other() {
    let held = DriftStepCache {
        last_u_bits: 1,
        last_b: 0.5,
    };
    assert!(held == DriftStepCache::default());
}

/// A frozen state of the given scales, centres, weight unit and half-life,
/// its tracker as at the freeze.
fn frozen(inv_sd: &[f64], center: &[f64], w_unit: f64, h_drift: f64) -> ScaleState {
    let k = inv_sd.len();
    ScaleState::Frozen {
        inv_sd: inv_sd.to_vec(),
        center: center.to_vec(),
        drift_mean: vec![0.0; k],
        drift_var: inv_sd
            .iter()
            .map(|&v| f64::from(u8::from(v > 0.0)))
            .collect(),
        w_unit,
        h_drift,
        drift_warned: false,
        decay_cache: DriftStepCache::default(),
    }
}

fn tracker(s: &ScaleState) -> (Vec<f64>, Vec<f64>) {
    let ScaleState::Frozen {
        drift_mean,
        drift_var,
        ..
    } = s
    else {
        panic!("not frozen")
    };
    (drift_mean.clone(), drift_var.clone())
}

fn set_var(s: &mut ScaleState, var: &[f64]) {
    let ScaleState::Frozen { drift_var, .. } = s else {
        panic!("not frozen")
    };
    drift_var.copy_from_slice(var);
}

/// The tracker is an exponentially weighted mean and variance of the
/// standardized rows, each deviation held within `sqrt(10 F)`, at the decay
/// of its weight in units of the warm-up's mean: it notices once, when a
/// variance leaves `[1/F, F]`.
#[test]
fn the_drift_tracker_is_a_weighted_mean_and_variance_of_the_scaled_rows() {
    let (inv, center) = ([2.0, 0.5, 0.0, 1.0], [1.0, -3.0, 7.0, 0.0]);
    let (w_unit, h, limit) = (2.5, 40.0, 4.0);
    let mut s = frozen(&inv, &center, w_unit, h);
    let (mut mean, mut var) = tracker(&s);
    let mut u = stream();
    let mut noticed = false;
    for i in 0..400 {
        let w = [2.5, 5.0, 2.5, 2.5, 1.0][i % 5];
        let x: Vec<f64> = (0..4)
            .map(|j| {
                let mut z = 2.0 * (u() + u() + u() - 1.5);
                if i == 50 && j == 3 {
                    z = 1000.0;
                }
                if i > 200 && j == 0 {
                    z *= 10.0;
                }
                center[j] + if inv[j] > 0.0 { z / inv[j] } else { z }
            })
            .collect();
        let got = s.observe_post_freeze(&x, w, limit);
        if noticed {
            assert!(got.is_none(), "row {i}");
        } else {
            let b = 1.0 - 0.5_f64.powf(w / w_unit / h);
            let cap = (10.0_f64 * limit).sqrt();
            for j in (0..4).filter(|&j| inv[j] > 0.0) {
                let d = ((x[j] - center[j]) * inv[j] - mean[j]).clamp(-cap, cap);
                mean[j] += b * d;
                var[j] = (1.0 - b) * (var[j] + b * d * d);
            }
        }
        let out = (0..4).any(|j| inv[j] > 0.0 && var[j].max(1.0 / var[j]) > limit);
        assert_eq!(got.is_some(), out && !noticed, "row {i}");
        noticed = noticed || got.is_some();
        let (m, v) = tracker(&s);
        for j in 0..4 {
            assert!((m[j] - mean[j]).abs() < 1e-9, "row {i} mean {j}");
            assert!(
                (v[j] - var[j]).abs() < 1e-9 * var[j].max(1.0),
                "row {i} var {j}"
            );
        }
    }
    assert!(noticed);
}

/// A row too light to move the tracker reads it as it stands.
fn read(var: &[f64], limit: f64) -> Option<(usize, usize, f64)> {
    let inv = vec![1.0; var.len()];
    let center = vec![0.0; var.len()];
    let mut s = frozen(&inv, &center, 1.0, 64.0);
    set_var(&mut s, var);
    let got = s.observe_post_freeze(&center, 1e-20, limit);
    assert_eq!(tracker(&s).1, var);
    got.map(|n| {
        assert_eq!(n.threshold, limit);
        (n.first_feature, n.n_features_drifted, n.max_ratio)
    })
}

/// A variance drifts where its ratio to 1, or 1 to it, is over the factor:
/// the notice names the first such feature, how many there are and the
/// largest ratio.
#[test]
fn a_drift_notice_counts_the_features_out_and_their_largest_ratio() {
    assert_eq!(read(&[1.0, 100.0, 0.01], 4.0), Some((1, 2, 100.0)));
    assert_eq!(read(&[0.01, 1.0, 5.0], 4.0), Some((0, 2, 100.0)));
    assert_eq!(read(&[5.0, 0.2], 4.0), Some((0, 2, 5.0)));
    assert_eq!(read(&[1.0, 0.5, 2.0], 4.0), None);
    // At the factor either way is not past it, and the next double is.
    assert_eq!(read(&[4.0], 4.0), None);
    assert_eq!(read(&[0.25], 4.0), None);
    let under = 0.25_f64.next_down();
    assert_eq!(read(&[under], 4.0), Some((0, 1, 1.0 / under)));
    let over = 4.0_f64.next_up();
    assert_eq!(read(&[over], 4.0), Some((0, 1, over)));
}

/// No tracker moves on a row without a positive finite weight in the unit's
/// terms, under a factor that is no number, or once it has noticed; and a
/// variance that would pass a double is left as it is.
#[test]
fn the_drift_tracker_takes_only_a_row_it_can_weigh() {
    let mut s = frozen(&[1.0], &[0.0], 2.0, 8.0);
    let held = s.clone();
    for w in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(s.observe_post_freeze(&[3.0], w, 4.0).is_none());
        assert_eq!(s, held, "weight {w}");
    }
    for limit in [f64::INFINITY, f64::NAN] {
        assert!(s.observe_post_freeze(&[3.0], 1.0, limit).is_none());
        assert_eq!(s, held, "factor {limit}");
    }
    let mut small = frozen(&[1.0], &[0.0], 1e-300, 8.0);
    let held = small.clone();
    assert!(small.observe_post_freeze(&[3.0], 1e100, 4.0).is_none());
    assert_eq!(small, held);
    assert!(s.observe_post_freeze(&[1e200], 2.0, f64::MAX).is_none());
    let (mean, var) = tracker(&s);
    assert!(mean[0] > 0.0 && var[0] == 1.0);
    let mut s = frozen(&[1.0], &[0.0], 1.0, 1.0);
    assert!(s.observe_post_freeze(&[100.0], 1.0, 4.0).is_some());
    let held = s.clone();
    assert!(s.observe_post_freeze(&[100.0], 1.0, 4.0).is_none());
    assert_eq!(s, held);
}

/// A frozen state counts four doubles a feature and its header, and stays
/// frozen; a warming one counts its sketches and reads as warming until a
/// row closes a block that meets the precision.
#[test]
fn a_scale_state_counts_its_bytes_and_freezes_once() {
    let mut f = frozen(&[1.0; 4], &[0.0; 4], 1.0, 64.0);
    assert!(f.is_frozen());
    assert_eq!(f.current_bytes(), 128 + 32 * 4);
    assert!(f.observe_and_maybe_freeze(&[0.0; 4], 1.0, 1e-9));
    let mut s = ScaleState::Warming(ScaleWarmup::new(2));
    assert!(!s.is_frozen());
    assert_eq!(s.current_bytes(), 64 + 2 * 160);
    let mut u = stream();
    for _ in 0..40 {
        assert!(!s.observe_and_maybe_freeze(&[u(), u()], 1.0, 1e-9));
    }
    assert!(!s.is_frozen());
}

/// A frozen state is refused on reload where any one of its fields could not
/// have been written.
#[test]
fn a_frozen_state_is_refused_where_one_field_could_not_have_been_written() {
    type Spoil = fn(&mut ScaleState);
    fn parts(s: &mut ScaleState) -> (&mut Vec<f64>, &mut Vec<f64>, &mut f64, &mut f64) {
        let ScaleState::Frozen {
            inv_sd,
            drift_var,
            w_unit,
            h_drift,
            ..
        } = s
        else {
            panic!("not frozen")
        };
        (inv_sd, drift_var, w_unit, h_drift)
    }
    let good = frozen(&[1.0, 0.0], &[0.0, 0.0], 1.0, 64.0);
    assert!(good.has_shape(2));
    assert!(!good.has_shape(1));
    let breaks: [(&str, Spoil); 9] = [
        ("a scale below 0", |s| parts(s).0[0] = -1.0),
        ("no scale above 0", |s| parts(s).0[0] = 0.0),
        ("a variance below 0", |s| parts(s).1[0] = -1.0),
        ("an infinite variance", |s| parts(s).1[0] = f64::INFINITY),
        ("a short variance", |s| {
            parts(s).1.pop();
        }),
        ("a unit of 0", |s| *parts(s).2 = 0.0),
        ("an infinite unit", |s| *parts(s).2 = f64::INFINITY),
        ("a half-life under 1", |s| *parts(s).3 = 0.5),
        ("an infinite half-life", |s| *parts(s).3 = f64::INFINITY),
    ];
    for (what, spoil) in breaks {
        let mut s = good.clone();
        spoil(&mut s);
        assert!(!s.has_shape(2), "{what}");
    }
}

/// A quarter whose quartiles come out in the wrong order by rounding, `a +
/// (c - a)` past `c`, has no logarithm, and the scales do not freeze on it:
/// the next comparison would drop a NaN and read no growth of the scale.
#[test]
fn a_quarter_of_a_negative_distance_freezes_nothing() {
    let (a, c) = (-0.482_680_287_875_016_4, 0.671_411_475_369_592_6);
    let mut w = ScaleWarmup::new(1);
    w.block_len = 2;
    for (x, weight) in [(a, 1.0), (c, 2.0), (c, 2.0), (c, 3.0)] {
        w.update(&[x], weight);
    }
    for x in [
        -0.9, 0.3, -0.2, 0.8, 0.1, -0.6, 0.5, -0.4, 0.9, -0.1, 0.4, -0.8,
    ] {
        w.update(&[x], 2.0);
    }
    assert_eq!(w.features[0].blocks.len(), 8);
    let first: Vec<&MiniDigest> = w.features[0].blocks[..2].iter().collect();
    let (points, total, lo, hi) = gathered(&first);
    let quartile = |p| MiniDigest::quantile_of_sorted(&points, total, lo, hi, p);
    assert!(
        quartile(0.75) < quartile(0.25),
        "the rows no longer reach it"
    );
    assert!(w.try_freeze(5.0).is_none());
}

/// Rows too light to move the running total of the weights leave the
/// pairwise distance's merge past the 17 centroids it has room for, and it
/// keeps to its room. The light rows aside, the weights are 1/6, 1/3 and 1/2
/// at 0, 1 and 2: the difference of two draws is at or under -2 with
/// probability 3/36 and at or under -1 with 11/36, so its quartiles are -1
/// and +1 and their distance 2.
#[test]
fn the_pairwise_iqr_of_many_weightless_centroids_stays_in_its_room() {
    let mut sorted = vec![(0.0, 0.1), (1.0, 0.2), (2.0, 0.3)];
    sorted.extend((3..25).map(|x| (f64::from(x), 1e-20)));
    let got = MiniDigest::pairwise_diff_iqr(&sorted, 0.3 + 0.2 + 0.1, 0.0, 24.0);
    let got = got.expect("a distance");
    assert!((got - 2.0).abs() < 1e-9, "{got}");
}

/// The room past the merge's own bound is 4 centroids, and what will not
/// fit is merged into the last. The light rows aside, the weights are 1/6,
/// 1/12, 1/12 and 2/3 at 0 to 3: the difference of two draws is at or under
/// -2 with probability 26/144 and at or under -1 with 37/144, so its lower
/// quartile is -1, the upper +1, and their distance 2.
#[test]
fn the_pairwise_iqr_is_not_moved_by_the_room_past_the_merges_bound() {
    let mut sorted = vec![(0.0, 0.2), (1.0, 0.1), (2.0, 0.1), (3.0, 0.8)];
    sorted.extend((4..27).map(|x| (f64::from(x), 2e-17)));
    // Summed from the heaviest: 1.2, a bit under the sum in sorted order.
    let got = MiniDigest::pairwise_diff_iqr(&sorted, 0.8 + 0.1 + 0.1 + 0.2, 0.0, 26.0);
    let got = got.expect("a distance");
    assert!((got - 2.0).abs() < 1e-9, "{got}");
}
