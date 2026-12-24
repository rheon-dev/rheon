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
    assert!(HERMITE_WHITE > 0.0 && HERMITE_PERSIST > 0.0);
}
