//! The quantization observer's tests for what a changed operator could slip
//! past, read against the doc comments' definitions.

use super::*;

/// `2^k`, `-1074 <= k <= 1023`.
fn two(k: i64) -> f64 {
    crate::sqsum::ldexp(1.0, k)
}

/// The largest power of two at most `v`, by trying them all.
fn floor_by_search(v: f64) -> f64 {
    (-1074..=1023).rev().map(two).find(|&p| p <= v).unwrap()
}

/// Only positive zero is skipped in a saved state.
#[test]
fn only_positive_zero_is_zero() {
    assert!(is_zero(&0.0));
    for v in [-0.0, 1.0, -1.0, f64::MIN_POSITIVE, f64::NAN, f64::INFINITY] {
        assert!(!is_zero(&v), "{v}");
    }
}

/// The powers of two below, above and nearest (in log space, `sqrt 2` going
/// up) a positive number: subnormals, the least normal and the largest double
/// among them, the last two clamped at `2^1023`.
#[test]
fn the_powers_of_two_round_a_number_down_up_and_to_the_nearest() {
    let mut values = vec![f64::MAX, two(1023), 1.5 * two(1022), f64::MIN_POSITIVE];
    for k in [
        -1074, -1073, -1060, -1023, -1022, -4, 0, 1, 10, 969, 1000, 1022,
    ] {
        let p = two(k);
        values.push(p);
        for by in [1.25, 1.4, std::f64::consts::SQRT_2, 1.5, 1.75] {
            values.push(p * by);
        }
    }
    values.extend([f64::from_bits(3), f64::from_bits(5), 3.0, 1000.0]);
    for v in values {
        let floor = floor_by_search(v);
        let ceil = if floor == v {
            v
        } else {
            (2.0 * floor).min(two(1023))
        };
        let nearest = if v / floor >= std::f64::consts::SQRT_2 {
            (2.0 * floor).min(two(1023))
        } else {
            floor
        };
        assert_eq!(pow2_floor(v), floor, "floor {v:e}");
        assert_eq!(pow2_ceil(v), ceil, "ceil {v:e}");
        assert_eq!(pow2_nearest(v), nearest, "nearest {v:e}");
    }
}

/// The floor of an adaptive radius: the power of two at or above
/// `max_abs 2^-61`, so no bucket index passes `2^61`, and the least normal
/// double where that falls to it or past the doubles.
#[test]
fn the_radius_floor_keeps_bucket_indices_in_range() {
    assert_eq!(safe_radius_floor(two(61)), 1.0);
    assert_eq!(safe_radius_floor(3.0 * two(61)), 4.0);
    assert_eq!(safe_radius_floor(two(-900)), two(-961));
    for v in [0.0, two(-1000), f64::INFINITY, f64::NAN] {
        assert_eq!(safe_radius_floor(v), f64::MIN_POSITIVE, "{v:e}");
    }
}

/// `|b - a|`, finite for finite ends: the true distance, or half of it where
/// that passes the doubles.
#[test]
fn a_distance_past_the_doubles_is_read_at_half() {
    assert_eq!(abs_diff_finite(1.0, 4.0), 3.0);
    assert_eq!(abs_diff_finite(4.0, -1.0), 5.0);
    let m = f64::MAX;
    assert_eq!(abs_diff_finite(-m, m), m);
    assert_eq!(abs_diff_finite(-0.75 * m, 0.75 * m), 0.75 * m);
}

/// `n`, `mean` and `s` of rows by their definitions: `W`, `sum w y / W` and
/// `sum w (y - mean)^2`.
fn of(rows: &[(f64, f64)]) -> TargetVar {
    let n: f64 = rows.iter().map(|r| r.1).sum();
    let mean = rows.iter().map(|r| r.0 * r.1).sum::<f64>() / n;
    let s = rows.iter().map(|r| r.1 * (r.0 - mean).powi(2)).sum();
    TargetVar { n, mean, s }
}

/// The running statistics of `rows`, one update each.
fn run(rows: &[(f64, f64)]) -> TargetVar {
    let mut t = TargetVar::default();
    for &(y, w) in rows {
        t.update(y, w);
    }
    t
}

fn close_tv(got: TargetVar, want: TargetVar, what: &str) {
    for (g, w) in [(got.n, want.n), (got.mean, want.mean), (got.s, want.s)] {
        assert!(
            (g - w).abs() <= 1e-12 * w.abs().max(1.0),
            "{what}: {got:?} against {want:?}"
        );
    }
}

const ROWS: [(f64, f64); 6] = [
    (2.0, 1.0),
    (5.0, 0.5),
    (-1.0, 2.0),
    (7.0, 1.5),
    (3.0, 1.0),
    (0.5, 3.0),
];

/// Updates and Chan's combination keep the definition's sums, over any split
/// of the rows, and an empty side changes nothing.
#[test]
fn target_statistics_are_the_weighted_mean_and_squared_deviations() {
    for cut in 0..=ROWS.len() {
        close_tv(run(&ROWS[..cut]).add(run(&ROWS[cut..])), of(&ROWS), "split");
    }
    close_tv(run(&ROWS), of(&ROWS), "updates");
    let empty = TargetVar::default();
    assert_eq!(run(&ROWS).add(empty), run(&ROWS));
    assert_eq!(empty.add(run(&ROWS)), run(&ROWS));
    let v = run(&ROWS);
    assert!((v.var() - v.s / (v.n - 1.0)).abs() < 1e-15);
    for n in [0.5, 1.0] {
        let t = TargetVar {
            n,
            mean: 0.0,
            s: 1.0,
        };
        assert_eq!(t.var(), 0.0, "no variance at weight {n}");
    }
    let t = TargetVar {
        n: 3.0,
        mean: 0.0,
        s: 0.0,
    };
    assert_eq!(t.var(), 0.0);
}

/// Values past the doubles' squares saturate at `f64::MAX` and stay numbers.
#[test]
fn target_statistics_saturate_rather_than_overflow() {
    let m = f64::MAX;
    let t = run(&[(-m, 1.0), (m, 1.0)]);
    assert_eq!((t.n, t.mean, t.s), (2.0, 0.0, m));
    // A first row of a huge value has no spread.
    let t = run(&[(m, 1.0), (m, 1.0)]);
    assert_eq!((t.mean, t.s), (m, 0.0));
    let t = run(&[(1e200, 1.0), (-1e200, 1.0)]);
    assert_eq!((t.mean, t.s), (0.0, m));
    let a = TargetVar {
        n: 1.0,
        mean: m,
        s: m,
    };
    let b = TargetVar {
        n: 1.0,
        mean: -m,
        s: m,
    };
    let c = a.add(b);
    assert_eq!((c.n, c.mean, c.s), (2.0, 0.0, m));
    let c = a.add(a);
    assert_eq!((c.n, c.mean), (2.0, m));
}

/// A state is restored only from finite statistics of non-negative weight
/// and spread.
#[test]
fn target_statistics_are_checked_field_by_field() {
    let ok = TargetVar {
        n: 2.0,
        mean: -3.0,
        s: 1.0,
    };
    assert!(ok.is_valid());
    assert!(TargetVar::default().is_valid());
    for bad in [
        TargetVar { n: -1.0, ..ok },
        TargetVar {
            n: f64::INFINITY,
            ..ok
        },
        TargetVar {
            mean: f64::NAN,
            ..ok
        },
        TargetVar { s: -1.0, ..ok },
        TargetVar {
            s: f64::INFINITY,
            ..ok
        },
    ] {
        assert!(!bad.is_valid(), "{bad:?}");
    }
}

/// Kish's `W^2 / W2`, of all rows and of those since a mark; 0 without
/// positive weight or past the doubles.
#[test]
fn kishs_count_is_the_weight_squared_over_the_squared_weights() {
    assert_eq!(kish_n(3.0, 3.0), 3.0);
    assert_eq!(kish_n(4.0, 8.0), 2.0);
    assert_eq!(incremental_kish_n(10.0, 12.0, 6.0, 8.0), 4.0);
    for (w, w2) in [
        (0.0, 1.0),
        (1.0, 0.0),
        (-1.0, 1.0),
        (1.0, -1.0),
        (1e200, 1e-200),
    ] {
        assert_eq!(kish_n(w, w2), 0.0, "{w:e} {w2:e}");
    }
}

/// The reliability-weights variance `S / (W - W2 / W)`, numpy's
/// `cov(aweights=...)`, and 0 where one row's weight is all of it.
#[test]
fn the_reliability_variance_is_over_the_weight_less_one_row() {
    let rows = [(1.0, 1.0), (4.0, 2.0), (6.0, 0.5)];
    let t = of(&rows);
    let w2: f64 = rows.iter().map(|r| r.1 * r.1).sum();
    assert!((reliability_var(&t, w2) - t.s / (t.n - w2 / t.n)).abs() < 1e-15);
    // Unit weights: the sample variance.
    let t = of(&[(1.0, 1.0), (3.0, 1.0), (8.0, 1.0)]);
    assert!((reliability_var(&t, 3.0) - t.var()).abs() < 1e-15);
    let one = TargetVar {
        n: 2.0,
        mean: 1.0,
        s: 1.0,
    };
    assert_eq!(reliability_var(&one, 4.0), 0.0, "W^2 == W2");
    assert_eq!(reliability_var(&one, 0.0), 0.0, "no squared weight");
    assert_eq!(reliability_var(&TargetVar::default(), 1.0), 0.0);
}

/// The merit of a split, `var(pre) - (W_l / W) var(left) - (W_r / W)
/// var(right)`, 0 where a side holds less than `min_child_weight`, with
/// reliability variances and Kish counts for weights as importances.
#[test]
fn a_splits_merit_is_the_variance_it_takes_away() {
    let (l, r) = (&ROWS[..3], &ROWS[3..]);
    let (pre, left, right) = (of(&ROWS), of(l), of(r));
    let want = pre.var() - (left.n / pre.n) * left.var() - (right.n / pre.n) * right.var();
    let got = variance_reduction(pre, left, right, 0.0);
    assert!((got - want).abs() < 1e-12, "{got} {want}");
    // Each side holds at least the minimum weight, exactly counting.
    let edge = left.n.min(right.n);
    assert_eq!(variance_reduction(pre, left, right, edge), got);
    assert_eq!(variance_reduction(pre, left, right, edge + 1e-9), 0.0);
    let none = TargetVar::default();
    assert_eq!(variance_reduction(none, left, right, 0.0), 0.0);
    let w2 = |rows: &[(f64, f64)]| rows.iter().map(|r| r.1 * r.1).sum::<f64>();
    let (pw, lw, rw) = (w2(&ROWS), w2(l), w2(r));
    let want = reliability_var(&pre, pw)
        - (left.n / pre.n) * reliability_var(&left, lw)
        - (right.n / pre.n) * reliability_var(&right, rw);
    let got = variance_reduction_kish((pre, pw), (left, lw), (right, rw), 0.0);
    assert!((got - want).abs() < 1e-12, "{got} {want}");
    let edge = kish_n(left.n, lw).min(kish_n(right.n, rw));
    let at = |m| variance_reduction_kish((pre, pw), (left, lw), (right, rw), m);
    assert_eq!(at(edge), got);
    assert_eq!(at(edge * (1.0 + 1e-9)), 0.0);
    let got = variance_reduction_kish((none, 1.0), (left, lw), (right, rw), 0.0);
    assert_eq!(got, 0.0);
}

/// A slot keeps the weighted mean of its values, their targets' statistics
/// and squared weights, and two merge into the statistics of both.
#[test]
fn a_slot_keeps_the_weighted_statistics_of_its_rows() {
    let rows = [(1.0, 10.0, 1.0), (2.0, 20.0, 3.0), (4.0, 5.0, 0.5)];
    let mut slot = new_slot(7, rows[0].0, rows[0].1, rows[0].2, 1.0);
    for &(x, y, w) in &rows[1..] {
        slot.update(x, y, w, w * w);
    }
    let w: f64 = rows.iter().map(|r| r.2).sum();
    let x_mean = rows.iter().map(|r| r.0 * r.2).sum::<f64>() / w;
    assert!((slot.x_mean - x_mean).abs() < 1e-15);
    close_tv(slot.y_var, of(&rows.map(|r| (r.1, r.2))), "y");
    assert_eq!(slot.w2, 1.0 + 9.0 + 0.25);
    assert_eq!(slot.idx, 7);
    let a = new_slot(7, 1.0, 10.0, 1.0, 1.0);
    let mut b = new_slot(7, 2.0, 20.0, 3.0, 9.0);
    b.update(4.0, 5.0, 0.5, 0.25);
    let c = a.merge(b);
    assert!((c.x_mean - x_mean).abs() < 1e-15, "{}", c.x_mean);
    close_tv(c.y_var, slot.y_var, "merged");
    assert_eq!((c.w2, c.idx), (slot.w2, 7));
    // Far apart values and huge squared weights stay numbers.
    let m = f64::MAX;
    let mut far = new_slot(0, -m, 0.0, 1.0, m);
    far.update(m, 0.0, 1.0, m);
    assert_eq!((far.x_mean, far.w2), (0.0, m));
    let merged = new_slot(0, m, 0.0, 2.0, m).merge(new_slot(0, m, 0.0, 2.0, m));
    assert_eq!((merged.x_mean, merged.w2), (m, m));
    assert_eq!(new_slot(0, 1.0, 0.0, 1.0, f64::INFINITY).w2, m);
}

/// `(q84 - q16) / 2` of weighted bucket means: each bucket sits at the middle
/// of its weight, a quantile is read on the line between the two around it,
/// and past the last middle at the last value.
#[test]
fn the_weighted_scale_is_half_the_spread_of_the_two_sigma_quantiles() {
    let scale = |xs: &[(f64, f64)]| weighted_quantile_scale(xs, |s| s.0, |s| s.1);
    let q16 = 0.158_655_253_931_457_07;
    // Middles 0.5, 1.5, 2.5, 3.5 of a total of 4.
    let xs = [(0.0, 1.0), (1.0, 1.0), (3.0, 1.0), (7.0, 1.0)];
    let lo_t = q16 * 4.0;
    let lo = 0.0 + (lo_t - 0.5) * 1.0;
    let hi_t = (1.0 - q16) * 4.0;
    let hi = 3.0 + (hi_t - 2.5) * 4.0;
    let want = 0.5 * (hi - lo);
    let got = scale(&xs).unwrap();
    assert!((got - want).abs() < 1e-12, "{got} {want}");
    // Two values: the upper quantile is past the last middle.
    assert_eq!(scale(&[(0.0, 1.0), (1.0, 1.0)]), Some(0.5));
    // Weightless buckets are passed over, whatever their values.
    let padded = [(-9.0, 0.0), (0.0, 1.0), (50.0, f64::NAN), (1.0, 1.0)];
    assert_eq!(scale(&padded), Some(0.5));
    // One bucket, one value, or no weight: no scale.
    assert_eq!(scale(&[(0.0, 1.0)]), None);
    assert_eq!(scale(&[(2.0, 1.0), (2.0, 1.0)]), None);
    assert_eq!(scale(&[(0.0, 0.0), (1.0, 0.0)]), None);
    // Weights past the doubles' sum read as in any other unit.
    let m = f64::MAX;
    let huge = [(0.0, m), (1.0, m), (3.0, m), (7.0, m)];
    let got = scale(&huge).unwrap();
    assert!((got - want).abs() < 1e-12, "{got} {want}");
    // Values past the doubles' distance.
    assert_eq!(scale(&[(-m, 1.0), (m, 1.0)]), Some(m));
}

/// Bucket indices are `floor(x / radius)`, saturating.
#[test]
fn a_bucket_index_is_the_floor_saturating() {
    for (x, r, want) in [
        (0.0, 1.0, 0),
        (2.5, 1.0, 2),
        (-0.5, 1.0, -1),
        (-2.0, 1.0, -2),
        (7.9, 0.5, 15),
        (1e19, 1.0, i64::MAX),
        (-1e19, 1.0, i64::MIN),
        (two(63), 1.0, i64::MAX),
        (-two(63), 1.0, i64::MIN),
        (two(62), 1.0, 1 << 62),
        (two(52) + 2.0, 1.0, (1 << 52) + 2),
        (f64::INFINITY, 1.0, i64::MAX),
        (f64::NEG_INFINITY, 1.0, i64::MIN),
    ] {
        assert_eq!(slot_index(x, r), want, "{x:e} / {r}");
    }
}
