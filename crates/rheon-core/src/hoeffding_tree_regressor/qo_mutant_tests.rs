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
    let padded = [
        (-9.0, 0.0),
        (0.0, 1.0),
        (50.0, f64::NAN),
        (1.0, 1.0),
        (7.0, -0.5),
    ];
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
    // Among them too, an infinite or a negative weight is passed over.
    for bad in [f64::INFINITY, -m] {
        let mut with = huge.to_vec();
        with.push((9.0, bad));
        let got = scale(&with).unwrap();
        assert!((got - want).abs() < 1e-12, "{bad:e}: {got} {want}");
    }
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

/// Each slot as `(idx, x_mean, weight)`.
fn slots(o: &QoObserver) -> Vec<(i64, f64, f64)> {
    o.slots
        .iter()
        .map(|s| (s.idx, s.x_mean, s.y_var.n))
        .collect()
}

fn fed_fixed(xs: &[f64], radius: f64, max_slots: usize) -> QoObserver {
    let mut o = QoObserver::default();
    for &x in xs {
        o.update(x, x, 1.0, radius, max_slots);
    }
    o
}

/// Rows go to the bucket `floor(x / radius)`, kept in order; a full observer
/// gives a new bucket's row to the nearest one by distance, the lower on a
/// tie, at either end the end one.
#[test]
fn rows_go_to_their_buckets_and_a_full_observer_to_the_nearest() {
    let o = fed_fixed(&[5.0, 1.0, 9.0, 1.5, 3.0, 7.0, 5.25], 1.0, 16);
    assert_eq!(
        slots(&o),
        [
            (1, 1.25, 2.0),
            (3, 3.0, 1.0),
            (5, 5.125, 2.0),
            (7, 7.0, 1.0),
            (9, 9.0, 1.0)
        ]
    );
    // Dense buckets around the middle, found without a search.
    let dense = fed_fixed(&[0.0, 1.0, 2.0, 3.0, 4.0, 1.0, 3.0, 0.0, 4.0], 1.0, 8);
    let weights: Vec<f64> = dense.slots.iter().map(|s| s.y_var.n).collect();
    assert_eq!(weights, [2.0, 2.0, 1.0, 2.0, 2.0]);
    let full = |x: f64| {
        let o = fed_fixed(&[0.0, 10.0, 20.0, x], 1.0, 3);
        o.slots.iter().map(|s| s.y_var.n).collect::<Vec<_>>()
    };
    assert_eq!(full(-7.0), [2.0, 1.0, 1.0], "below all");
    assert_eq!(full(4.0), [2.0, 1.0, 1.0], "nearer the lower");
    assert_eq!(full(5.0), [2.0, 1.0, 1.0], "a tie goes down");
    assert_eq!(full(6.0), [1.0, 2.0, 1.0], "nearer the upper");
    assert_eq!(full(27.0), [1.0, 1.0, 2.0], "above all");
    // No slot at all to take the row: dropped, not a panic.
    assert!(fed_fixed(&[1.0], 1.0, 0).slots.is_empty());
}

/// An adaptive observer holds exact points until there are more distinct
/// values than slots, then buckets them on the widest dyadic grid at or
/// under their smallest gap, coarsening until they fit.
#[test]
fn an_adaptive_observer_turns_exact_points_into_a_dyadic_grid() {
    let mut o = QoObserver::new_adaptive_provisional();
    for x in [3.0, 1.0, 2.0, 1.0] {
        assert!(!o.update_adaptive(x, x, 1.0, 1.0, 4));
    }
    assert_eq!(slots(&o), [(0, 1.0, 2.0), (0, 2.0, 1.0), (0, 3.0, 1.0)]);
    assert!(o.is_provisional());
    assert_eq!(o.adaptive.unwrap().radius, 0.0);
    // Four slots, and a fifth value: gaps of 1 give radius 1, then 2.
    assert!(!o.update_adaptive(4.0, 4.0, 1.0, 1.0, 4));
    assert!(o.update_adaptive(5.0, 5.0, 1.0, 1.0, 4));
    assert_eq!(o.adaptive.unwrap().radius, 2.0);
    assert_eq!(slots(&o), [(0, 1.0, 2.0), (1, 2.5, 2.0), (2, 4.5, 2.0)]);
    assert!(o.is_provisional());
    // A value far past the grid's reach coarsens it to keep indices small.
    assert!(!o.update_adaptive(1.0, 1.0, 1.0, 1.0, 4));
    let far = two(70);
    assert!(o.update_adaptive(far, 0.0, 1.0, 1.0, 4));
    let r = o.adaptive.unwrap().radius;
    assert_eq!(r, two(9), "2^70 2^-61");
    assert_eq!(o.slots.last().unwrap().idx, 1 << 61);
    assert_eq!(o.slots.iter().map(|s| s.y_var.n).sum::<f64>(), 8.0);
}

/// Once frozen, or seeded by a parent, an observer keeps its radius.
#[test]
fn a_seeded_observer_keeps_its_radius() {
    let mut o = QoObserver::new_adaptive_seeded(0.5);
    assert!(!o.is_provisional());
    assert!(!o.update_adaptive(1.2, 0.0, 1.0, 1.0, 2));
    assert!(!o.update_adaptive(9.0, 0.0, 1.0, 1.0, 2));
    assert!(!o.update_adaptive(3.0, 0.0, 1.0, 1.0, 2));
    assert_eq!(o.adaptive.unwrap().radius, 0.5);
    assert_eq!(o.slots.len(), 2);
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert_eq!(
            QoObserver::new_adaptive_seeded(bad),
            QoObserver::new_adaptive_provisional(),
            "{bad}"
        );
    }
    assert!(!QoObserver::default().is_provisional());
}

/// Feeds an adaptive observer.
fn fed_adaptive(xs: &[f64], max_slots: usize) -> QoObserver {
    let mut o = QoObserver::new_adaptive_provisional();
    for &x in xs {
        o.update_adaptive(x, x, 1.0, 1.0, max_slots);
    }
    o
}

/// The first split attempt freezes the radius: at `pow2_nearest(8 /
/// max_slots * scale)` for exact points, but no wider than their smallest
/// gap, so levels that fit stay apart; an observer whose feature has not
/// varied stays provisional.
#[test]
fn freezing_sets_the_radius_from_the_scale_and_keeps_levels_apart() {
    let mut o = fed_adaptive(&[2.0, 2.0], 8);
    assert!(!o.freeze_if_provisional(8));
    assert!(o.is_provisional());
    let mut o = fed_adaptive(&[0.0, 1.0, 2.0, 3.0], 8);
    assert!(o.freeze_if_provisional(8));
    let a = o.adaptive.unwrap();
    assert!(!a.provisional);
    assert_eq!(
        a.radius, 1.0,
        "the scale, about 1.37, capped at the gap of 1"
    );
    assert_eq!(o.slots.len(), 4);
    assert!(!o.freeze_if_provisional(8), "already frozen");
    let mut fixed = fed_fixed(&[0.0, 1.0], 1.0, 8);
    assert!(!fixed.freeze_if_provisional(8), "no adaptive state");
}

/// A dyadic grid is coarsened at the freeze up to `pow2_nearest(c * scale)`,
/// never below two buckets.
#[test]
fn freezing_a_grid_coarsens_it_toward_the_scale() {
    let xs: Vec<f64> = (0..40).map(|i| f64::from(i) * 0.5).collect();
    let mut o = fed_adaptive(&xs, 8);
    // Five buckets of 8 rows at radius 4, their means 1.75 and every 4 on:
    // the quantile half range is about 6.83, and 8 / 8 times it is nearest 8.
    assert!(o.is_provisional());
    assert_eq!(o.adaptive.unwrap().radius, 4.0);
    assert!(o.freeze_if_provisional(8));
    assert_eq!(o.adaptive.unwrap().radius, 8.0);
    assert!(!o.is_provisional());
    assert_eq!(o.slots.iter().map(|s| s.idx).collect::<Vec<_>>(), [0, 1, 2]);
}

/// A child takes `8 / max_slots` times the parent buckets' scale, halved
/// until it parts the first from the last, and nothing from one bucket.
#[test]
fn a_child_takes_its_radius_from_its_side_of_the_parent() {
    let o = fed_fixed(&[0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0], 1.0, 16);
    // With `q = Phi(-1)`, the half ranges are `7 - 8 q` for the eight and
    // `2 - 4 q` for either four; times 8 / 16.
    let q = 0.158_655_253_931_457_07;
    let close = |got: f64, want: f64| assert!((got - want).abs() < 1e-12, "{got} {want}");
    close(o.child_radius(16), 3.5 - 4.0 * q);
    let (l, r) = o.child_radii_split(4, 16);
    close(l, 1.0 - 2.0 * q);
    close(r, 1.0 - 2.0 * q);
    assert_eq!(o.child_radii_split(1, 16).0, 0.0);
    // Two clusters far apart: the child's radius parts them.
    let tight = fed_fixed(&[0.0, 100.0], 1.0, 4);
    let got = QoObserver::child_radius_from_slice(&tight.slots, 4);
    assert!(
        got > 0.0 && slot_index(0.0, got) != slot_index(100.0, got),
        "{got}"
    );
}

/// The total weight and squared weights over the buckets, the packed size,
/// and the reseeding of an old state's `w2`.
#[test]
fn an_observer_reports_its_totals_and_size() {
    let mut o = QoObserver::default();
    o.update(1.0, 0.0, 2.0, 1.0, 8);
    o.update(5.0, 0.0, 3.0, 1.0, 8);
    assert_eq!(o.total_w_w2(), (5.0, 13.0));
    assert_eq!(o.bytes_for(false), 2 + 48 * 2);
    assert_eq!(o.bytes_for(true), 2 + 9 + 48 * 2);
    o.seed_w2();
    assert_eq!(o.total_w_w2(), (5.0, 5.0));
}

/// How many rows of weight `w` the guard lets pass before an exact scan.
fn passes(mut g: ObsKishGuard, w: f64) -> u32 {
    let mut n = 0;
    while g.consume_safe(w, w * w) {
        n += 1;
        assert!(n <= 10_000);
    }
    n
}

/// A guard armed from a first scan: `(w_obs, w2_obs)` since `(0, 0)`.
fn armed(w_obs: f64, w2_obs: f64, grace: f64, n_slots: usize) -> ObsKishGuard {
    let mut g = ObsKishGuard::default();
    g.arm(w_obs, w2_obs, 0.0, 0.0, grace, n_slots);
    g
}

/// The guard passes as many unit rows as cannot reach the grace period: the
/// integer part of `grace (1 - 1e-5) - n`, at most 4,096, and none below 1.
#[test]
fn the_guard_passes_the_rows_that_cannot_reach_the_grace_period() {
    assert_eq!(passes(ObsKishGuard::default(), 1.0), 0, "disarmed");
    assert_eq!(passes(armed(10.0, 10.0, 200.0, 4), 1.0), 189);
    assert_eq!(passes(armed(10.0, 10.0, 1e9, 4), 1.0), 4096);
    assert_eq!(passes(armed(10.0, 10.0, 11.0, 4), 1.0), 0);
    let grace = 1.0 / (1.0 - 1.0e-5);
    assert_eq!(grace * (1.0 - 1.0e-5), 1.0);
    assert_eq!(
        passes(armed(0.0, 0.0, grace, 4), 1.0),
        1,
        "exactly 1 passes"
    );
    let mut g = armed(10.0, 10.0, 200.0, 4);
    assert!(!g.consume_safe(2.0, 2.0), "not one row's squared weight");
    g.reset();
    assert_eq!(passes(g, 1.0), 0);
    // Single weights inside [1e-145, 1e140] only, for a first scan.
    let g = armed(10.0, 10.0, 200.0, 4);
    for (w, ok) in [
        (1e-145, true),
        (0.9e-145, false),
        (1e140, true),
        (1.1e140, false),
    ] {
        assert_eq!(passes(g, w) > 0, ok, "{w:e}");
    }
}

/// Sums the guard cannot bound disarm it: non-finite or negative ones, ones
/// out of range, ones that fell below the last mark, and too many slots.
#[test]
fn the_guard_stays_disarmed_on_sums_it_cannot_bound() {
    let ok = |w: f64, w2: f64, at: f64, at2: f64, grace: f64, k: usize| {
        let mut g = armed(10.0, 10.0, 200.0, 4);
        g.arm(w, w2, at, at2, grace, k);
        passes(g, 1.0) > 0
    };
    assert!(ok(100.0, 100.0, 50.0, 50.0, 200.0, 4));
    assert!(ok(100.0, 100.0, 100.0, 100.0, 200.0, 4), "nothing since");
    assert!(ok(100.0, 100.0, 50.0, 50.0, 200.0, 65_536));
    assert!(!ok(100.0, 100.0, 50.0, 50.0, 200.0, 65_537));
    let (nan, inf) = (f64::NAN, f64::INFINITY);
    for (w, w2, at, at2, grace) in [
        (inf, 100.0, 0.0, 0.0, 200.0),
        (100.0, inf, 0.0, 0.0, 200.0),
        (100.0, 100.0, nan, 50.0, 200.0),
        (100.0, 100.0, 50.0, nan, 200.0),
        (100.0, 100.0, 0.0, 0.0, inf),
        (100.0, 100.0, -1.0, 0.0, 200.0),
        (100.0, 100.0, 0.0, -1.0, 200.0),
        (40.0, 100.0, 50.0, 50.0, 200.0),
        (100.0, 40.0, 50.0, 50.0, 200.0),
        (0.9e-140, 1e-279, 0.0, 0.0, 200.0),
        (1e-139, 0.9e-280, 0.0, 0.0, 200.0),
        (1.1e140, 1e279, 0.0, 0.0, 200.0),
        (1e139, 1.1e280, 0.0, 0.0, 200.0),
    ] {
        assert!(!ok(w, w2, at, at2, grace, 4), "{w:e} {w2:e} {at:e} {at2:e}");
    }
    // The ends of the range are inside it.
    assert!(ok(1e-140, 1e-280, 0.0, 0.0, 200.0, 4));
    assert!(ok(1e140, 1e280, 0.0, 0.0, 200.0, 4));
}

/// After a mark the guard passes only rows heavy enough that the increments
/// keep their digits: with 100 of weight since a mark, above `sqrt(1e7 (k +
/// 4096) eps 100)`, about 0.0302, and a mark whose increment is lost in the
/// sums' rounding is not armed.
#[test]
fn the_guard_after_a_mark_holds_to_the_sums_rounding() {
    let after = |w: f64, at: f64| {
        let mut g = ObsKishGuard::default();
        g.arm(w, w, at, at, 1000.0, 4);
        g
    };
    let g = after(100.0, 50.0);
    assert_eq!(passes(g, 0.031), 949);
    assert_eq!(passes(g, 0.029), 0);
    // An increment below `1e7 (k + 4096) eps W`, about 9e-4 here.
    assert!(passes(after(100.0, 100.0 - 1e-3), 1.0) > 0);
    assert_eq!(passes(after(100.0, 100.0 - 8e-4), 1.0), 0);
    let mut g = ObsKishGuard::default();
    g.arm(100.0, 100.0, 50.0, 100.0 - 8e-4, 1000.0, 4);
    assert_eq!(passes(g, 1.0), 0, "the squared weights' increment alone");
}

/// Every cut between neighbouring buckets, scored by the variance it takes
/// away, the midpoint its threshold; the best wins, the first on a tie.
#[test]
fn the_best_split_is_the_best_cut_by_the_definition() {
    let rows: Vec<(f64, f64, f64)> = (0..70)
        .map(|i| {
            let x = f64::from(i);
            let y = if i < 23 { 1.0 } else { 6.0 } + f64::from(i % 3);
            (x, y, 1.0 + f64::from(i % 2))
        })
        .collect();
    for (n_slots, kish) in [(8, false), (8, true), (70, false), (70, true)] {
        let mut o = QoObserver::default();
        for &(x, y, w) in &rows[..n_slots] {
            o.update(x, y, w, 1.0, 128);
        }
        let got = o.best_split(3.0, kish).unwrap();
        let side = |r: &[(f64, f64, f64)]| {
            let t = of(&r.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>());
            (t, r.iter().map(|r| r.2 * r.2).sum::<f64>())
        };
        let merit = |k: usize| {
            let (pre, l, r) = (
                side(&rows[..n_slots]),
                side(&rows[..k]),
                side(&rows[k..n_slots]),
            );
            if kish {
                variance_reduction_kish(pre, l, r, 3.0)
            } else {
                variance_reduction(pre.0, l.0, r.0, 3.0)
            }
        };
        let best = (1..n_slots).fold(1, |b, k| if merit(k) > merit(b) + 1e-12 { k } else { b });
        assert_eq!(got.split_pos, best, "{n_slots} {kish}");
        assert!((got.merit - merit(best)).abs() < 1e-12);
        assert_eq!(got.threshold, best as f64 - 0.5);
        let (l, r) = (side(&rows[..best]), side(&rows[best..n_slots]));
        close_tv(got.left, l.0, "left");
        close_tv(got.right, r.0, "right");
        assert_eq!((got.left_w2, got.right_w2), (l.1, r.1));
    }
    // One bucket has no cut.
    assert!(
        fed_fixed(&[1.0, 1.1], 1.0, 4)
            .best_split(0.0, false)
            .is_none()
    );
    assert!(QoObserver::default().best_split(0.0, false).is_none());
    // With every cut below the minimum weight, the first, at no merit.
    let o = fed_fixed(&[0.0, 1.0, 2.0], 1.0, 4);
    let got = o.best_split(100.0, false).unwrap();
    assert_eq!((got.split_pos, got.merit, got.threshold), (1, 0.0, 0.5));
    let got = o.best_split(100.0, true).unwrap();
    assert_eq!((got.split_pos, got.merit), (1, 0.0));
}

/// A restored observer is one `update` could have built: at most `max_slots`
/// buckets in order, each with finite positive sums, the adaptive state the
/// spec's and its radius a power of two while provisional.
#[test]
fn a_restored_observer_is_held_to_what_updates_build() {
    let fixed = fed_fixed(&[1.0, 2.0, 3.0], 1.0, 8);
    assert!(fixed.is_valid_mode(3, false));
    assert!(!fixed.is_valid_mode(2, false), "too many buckets");
    assert!(!fixed.is_valid_mode(8, true), "no adaptive state");
    let exact = fed_adaptive(&[2.0, 1.0, 3.0], 8);
    assert!(exact.is_valid_mode(8, true));
    assert!(!exact.is_valid_mode(8, false), "adaptive state");
    let grid = fed_adaptive(&[1.0, 2.0, 3.0, 4.0, 5.0], 4);
    assert!(grid.is_valid_mode(4, true));
    let frozen = {
        let mut f = grid.clone();
        f.freeze_if_provisional(4);
        f
    };
    assert!(frozen.is_valid_mode(4, true));
    let spoil = |o: &QoObserver, f: &dyn Fn(&mut QoObserver)| {
        let mut bad = o.clone();
        f(&mut bad);
        assert!(!bad.is_valid_mode(8, o.adaptive.is_some()));
    };
    let edits: [fn(&mut QoObserver); 6] = [
        |o| o.slots[1].x_mean = f64::NAN,
        |o| o.slots[1].y_var.s = -1.0,
        |o| o.slots[1].y_var.n = 0.0,
        |o| o.slots[1].w2 = 0.0,
        |o| o.slots[1].w2 = f64::INFINITY,
        |o| o.slots[1].w2 = -1.0,
    ];
    for f in edits {
        spoil(&fixed, &f);
        spoil(&exact, &f);
    }
    // Buckets out of order: indices where bucketed, means where exact.
    spoil(&fixed, &|o| o.slots[1].idx = o.slots[0].idx);
    spoil(&fixed, &|o| o.slots.swap(0, 2));
    spoil(&exact, &|o| o.slots[1].x_mean = o.slots[0].x_mean);
    spoil(&exact, &|o| o.slots.swap(0, 2));
    spoil(&exact, &|o| o.slots[2].idx = 1);
    let radius = |r: f64| move |o: &mut QoObserver| o.adaptive.as_mut().unwrap().radius = r;
    for r in [3.0, -1.0, f64::INFINITY, f64::NAN] {
        spoil(&grid, &radius(r));
    }
    for r in [0.0, -1.0, f64::INFINITY] {
        spoil(&frozen, &radius(r));
    }
}

/// A variance past the doubles reads as 0, and two sides whose cross term
/// overflows only as `d^2 n_a n_b` still combine to `d^2 n_a n_b / n`.
#[test]
fn a_variance_or_cross_term_past_the_doubles_is_held() {
    let t = TargetVar {
        n: 1.5,
        mean: 0.0,
        s: f64::MAX,
    };
    assert_eq!(t.var(), 0.0);
    let side = |mean| TargetVar {
        n: 1e10,
        mean,
        s: 0.0,
    };
    let got = side(1e145).add(side(0.0));
    let want = 1e290 * 5e9;
    assert!((got.s - want).abs() <= 1e-12 * want, "{:e}", got.s);
}

/// A reliability variance past the doubles reads as 0.
#[test]
fn a_reliability_variance_past_the_doubles_is_zero() {
    let t = TargetVar {
        n: 2.0,
        mean: 0.0,
        s: f64::MAX,
    };
    assert_eq!(reliability_var(&t, 3.5), 0.0);
}

/// The weights are summed as they are, and rescaled only where that sum
/// passes the doubles.
#[test]
fn weights_are_rescaled_only_when_their_sum_overflows() {
    let rescales = |xs: &[(f64, f64)]| {
        let at = switches::RESCALES.with(std::cell::Cell::get);
        weighted_quantile_scale(xs, |s| s.0, |s| s.1);
        switches::RESCALES.with(std::cell::Cell::get) - at
    };
    assert_eq!(rescales(&[(0.0, 1.0), (1.0, 2.0), (3.0, 0.0)]), 0);
    assert_eq!(rescales(&[(0.0, f64::MAX), (1.0, f64::MAX)]), 1);
}

/// Two weightless slots merge at the first's mean, not at `0 / 0`.
#[test]
fn weightless_slots_merge_at_the_first_mean() {
    let c = new_slot(0, 2.0, 0.0, 0.0, 0.0).merge(new_slot(0, 9.0, 0.0, 0.0, 0.0));
    assert_eq!((c.x_mean, c.y_var.n), (2.0, 0.0));
}

/// A quantile between `-MAX` and `MAX`, whose difference overflows, is still
/// read on the line between them: with weights 1 and 3 the lower one is a
/// fraction `t = (4 q16 - 1/2) / 2` of the way up, and the scale `MAX (1 - t)`.
#[test]
fn a_quantile_between_the_ends_of_the_doubles_is_interpolated() {
    let m = f64::MAX;
    let q16 = 0.158_655_253_931_457_07;
    let t = (4.0 * q16 - 0.5) / 2.0;
    let got = weighted_quantile_scale(&[(-m, 1.0), (m, 3.0)], |s| s.0, |s| s.1).unwrap();
    let want = m * (1.0 - t);
    assert!((got - want).abs() <= 1e-12 * want, "{got:e} {want:e}");
}

/// An index inside `+-2^52` takes the fast arm.
#[test]
fn an_ordinary_bucket_index_takes_the_fast_arm() {
    let slow = || switches::SLOW_INDEX.with(std::cell::Cell::get);
    let at = slow();
    for x in [0.0, 2.5, -7.25, two(51), -two(51)] {
        slot_index(x, 1.0);
    }
    assert_eq!(slow(), at);
    slot_index(two(60), 1.0);
    assert_eq!(slow(), at + 1);
}

/// A scale that halves to 0, two values one subnormal apart, is no scale.
#[test]
fn a_scale_that_halves_to_zero_is_none() {
    let xs = [(0.0, 1.0), (f64::from_bits(1), 1.0)];
    assert_eq!(weighted_quantile_scale(&xs, |s| s.0, |s| s.1), None);
}

/// Two neighbouring slots of one bucket become one.
#[test]
fn neighbouring_slots_of_one_bucket_are_merged() {
    let slot = |idx| new_slot(idx, 1.0, 0.0, 1.0, 1.0);
    let mut two_alike = vec![slot(3), slot(3)];
    merge_adjacent_equal_idx(&mut two_alike);
    assert_eq!(two_alike.len(), 1);
    assert_eq!(two_alike[0].y_var.n, 2.0);
    let mut mixed = vec![slot(1), slot(2), slot(2), slot(4)];
    merge_adjacent_equal_idx(&mut mixed);
    assert_eq!(mixed.iter().map(|s| s.idx).collect::<Vec<_>>(), [1, 2, 4]);
}

/// A new adaptive observer is provisional before its first row.
#[test]
fn a_new_adaptive_observer_is_provisional() {
    let o = QoObserver::new_adaptive_provisional();
    assert!(o.is_provisional());
    assert_eq!(o.adaptive.map(|a| a.radius), Some(0.0));
}

/// A probe that lands on another bucket's slot (the indices have a gap) is
/// not taken for the row's own.
#[test]
fn a_gap_in_the_buckets_is_not_mistaken_for_the_rows() {
    let o = fed_fixed(&[0.0, 1.0, 2.0, 3.0, 8.0, 4.0], 1.0, 8);
    assert_eq!(
        o.slots.iter().map(|s| s.idx).collect::<Vec<_>>(),
        [0, 1, 2, 3, 4, 8]
    );
    assert!(o.slots.iter().all(|s| s.y_var.n == 1.0));
}

/// Exact points are promoted to the grid their smallest gap starts, however
/// large the others: the first grid on which they fit, here radius 2.
#[test]
fn promotion_keeps_the_first_grid_the_points_fit() {
    let o = fed_adaptive(&[0.0, 1.0, 2.0, 3.0, 1000.0], 4);
    assert_eq!(o.adaptive.unwrap().radius, 2.0);
    assert_eq!(
        o.slots.iter().map(|s| s.idx).collect::<Vec<_>>(),
        [0, 1, 500]
    );
    // Exactly as many buckets as slots is a fit.
    let o = fed_adaptive(&[0.0, 1.0, 4.0, 8.0, 12.0], 4);
    assert_eq!(o.adaptive.unwrap().radius, 2.0);
    assert_eq!(o.slots.len(), 4);
}

/// Where the radius cannot double any further, the two buckets nearest in
/// index merge, the lower pair on a tie.
#[test]
fn at_the_widest_radius_the_nearest_buckets_merge() {
    let m = f64::MAX;
    let w = |o: &QoObserver| o.slots.iter().map(|s| s.y_var.n).collect::<Vec<_>>();
    let o = fed_adaptive(&[-m, 0.0, m], 2);
    assert_eq!(o.adaptive.unwrap().radius, two(1023));
    assert_eq!(w(&o), [1.0, 2.0], "-2 to 0 is wider than 0 to 1");
    assert_eq!((o.slots[0].x_mean, o.slots[1].x_mean), (-m, m / 2.0));
    let h = two(1023);
    let o = fed_adaptive(&[-h, 0.0, h], 2);
    assert_eq!(w(&o), [2.0, 1.0], "a tie takes the lower pair");
    assert_eq!((o.slots[0].x_mean, o.slots[1].x_mean), (-h / 2.0, h));
}

/// On a dyadic grid every bucket's index is its mean's, at a power-of-two
/// radius, however often it is coarsened; a row that needs no coarsening
/// says so.
#[test]
fn a_coarsened_grid_keeps_every_index_true() {
    let mut o = QoObserver::new_adaptive_provisional();
    let mut xs = vec![10_000.0, 20_000.0, 30_000.0, 40_000.0, 50_000.0];
    xs.extend([60_000.0, -70_000.0, two(76), two(80), 5.0, two(90)]);
    for &x in &xs {
        o.update_adaptive(x, 0.0, 1.0, 1.0, 4);
        let r = o.adaptive.unwrap().radius;
        if r > 0.0 {
            assert_eq!(pow2_floor(r), r, "after {x}");
            for s in &o.slots {
                assert_eq!(s.idx, slot_index(s.x_mean, r), "after {x}: {s:?}");
            }
        }
        assert!(o.slots.len() <= 4);
    }
    assert_eq!(
        o.slots.iter().map(|s| s.y_var.n).sum::<f64>(),
        xs.len() as f64
    );
    // A row whose own floor is the radius there is coarsens nothing.
    let mut o = fed_adaptive(&[0.0, 1.0, 2.0, 3.0, 4.0], 4);
    let r = o.adaptive.unwrap().radius;
    assert!(!o.update_adaptive(r * two(61), 0.0, 1.0, 1.0, 8));
    assert_eq!(o.adaptive.unwrap().radius, r);
}

/// A row for a bucket among consecutive ones is found by the probe from the
/// middle, without a search.
#[test]
fn a_dense_bucket_is_found_without_a_search() {
    let mut o = fed_fixed(&[0.0, 1.0, 2.0, 3.0, 4.0], 1.0, 8);
    let searches = || switches::SEARCHES.with(std::cell::Cell::get);
    let at = searches();
    for x in [0.0, 1.0, 2.0, 3.0, 4.0] {
        o.update(x, 0.0, 1.0, 1.0, 8);
    }
    assert_eq!(searches(), at);
    o.update(7.0, 0.0, 1.0, 1.0, 8);
    assert_eq!(searches(), at + 1);
}

/// A provisional observer already on a grid buckets its rows by index there.
#[test]
fn a_provisional_grid_buckets_by_index() {
    let mut o = QoObserver {
        slots: vec![new_slot(1, 3.0, 0.0, 1.0, 1.0)],
        adaptive: Some(QoAdaptive {
            radius: 2.0,
            provisional: true,
        }),
    };
    o.update_adaptive(2.5, 0.0, 1.0, 1.0, 4);
    assert_eq!(slots(&o), [(1, 2.75, 2.0)]);
}

/// At the widest radius a row for a bucket not held goes to the nearest one.
#[test]
fn at_the_widest_radius_a_new_bucket_goes_to_the_nearest() {
    let m = f64::MAX;
    let mut o = fed_adaptive(&[-m, 0.0, m], 2);
    assert_eq!(o.slots.iter().map(|s| s.idx).collect::<Vec<_>>(), [-2, 0]);
    o.update_adaptive(m, 0.0, 1.0, 1.0, 2);
    let weights: Vec<f64> = o.slots.iter().map(|s| s.y_var.n).collect();
    assert_eq!(weights, [1.0, 3.0]);
}

/// Frozen from exact points the radius is `8 / max_slots` times their scale,
/// capped at the power of two under their smallest gap.
#[test]
fn exact_points_freeze_at_the_scale_capped_by_their_gap() {
    let frozen = |rows: &[(f64, f64)], max_slots: usize| {
        let mut o = QoObserver::new_adaptive_provisional();
        for &(x, w) in rows {
            o.update_adaptive(x, 0.0, w, w * w, max_slots);
        }
        assert!(o.freeze_if_provisional(max_slots));
        o.adaptive.unwrap().radius
    };
    // Scale 32 (the half range of two points), times 8 / 32.
    assert_eq!(frozen(&[(0.0, 1.0), (64.0, 1.0)], 32), 8.0);
    // The same, times 8 / 4, past the gap: the gap's power of two.
    assert_eq!(
        frozen(&[(0.0, 1.0), (1.0, 1.0), (2.0, 1.0), (3.0, 1.0)], 4),
        1.0
    );
    // A scale times 8 / 2 past the doubles: the range over the slots.
    let m = f64::MAX;
    assert_eq!(frozen(&[(-m, 1.0), (m, 1.0)], 2), m / 2.0);
}

/// A grid is coarsened at the freeze only while it keeps two buckets, however
/// wide the scale reaches.
#[test]
fn a_frozen_grid_keeps_two_buckets() {
    let xs: Vec<f64> = (0..40).map(|i| f64::from(i) * 0.5).collect();
    let mut o = fed_adaptive(&xs, 8);
    assert!(o.freeze_if_provisional(1));
    let r = o.adaptive.unwrap().radius;
    for s in &o.slots {
        assert_eq!(s.idx, slot_index(s.x_mean, r), "{s:?}");
    }
    let (first, last) = (o.slots.first().unwrap().idx, o.slots.last().unwrap().idx);
    assert_eq!(o.slots.len(), 2, "{:?}", slots(&o));
    assert_eq!(first >> 1, last >> 1, "one more doubling would leave one");
    // A scale past the doubles coarsens nothing.
    let m = f64::MAX;
    let mut wide = fed_adaptive(&[-m, 0.0, m], 2);
    let before = wide.adaptive.unwrap().radius;
    assert!(!wide.freeze_if_provisional(2));
    assert_eq!(wide.adaptive.unwrap().radius, before);
}

/// A child's radius is halved until it parts the first mean from the last;
/// one that is 0 or past the doubles gives none.
#[test]
fn a_childs_radius_parts_its_ends_or_is_none() {
    let radius = |a: f64, b: f64, max_slots| {
        let o = [new_slot(0, a, 0.0, 1.0, 1.0), new_slot(1, b, 0.0, 1.0, 1.0)];
        QoObserver::child_radius_from_slice(&o, max_slots)
    };
    // Scale 50 times 8 / 2 holds both in one bucket: halved once.
    assert_eq!(radius(0.0, 100.0, 2), 100.0);
    assert_eq!(radius(0.0, f64::from_bits(4), 32), 0.0, "underflows");
    let m = f64::MAX;
    assert_eq!(radius(-m, m, 2), 0.0, "overflows");
}

/// The freeze stops coarsening a grid where the next doubling would merge
/// the first and last buckets, wherever their indices lie.
#[test]
fn a_grid_away_from_zero_keeps_two_buckets_at_the_freeze() {
    let xs: Vec<f64> = (0..40).map(|i| 1000.0 + f64::from(i) * 0.5).collect();
    let mut o = fed_adaptive(&xs, 8);
    assert!(o.slots.first().unwrap().idx > 1);
    o.freeze_if_provisional(1);
    let (first, last) = (o.slots.first().unwrap().idx, o.slots.last().unwrap().idx);
    assert_eq!(o.slots.len(), 2, "{:?}", slots(&o));
    assert_eq!(first >> 1, last >> 1);
}

/// Whether the guard armed from these sums passes a unit row (grace 1000).
fn arms(w: f64, w2: f64, at: f64, at2: f64, k: usize) -> bool {
    let mut g = ObsKishGuard::default();
    g.arm(w, w2, at, at2, 1000.0, k);
    passes(g, 1.0) > 0
}

/// Each sum's increment since the mark is held to its own rounding, about
/// `9.1e-4` at 100: either one below it alone disarms the guard, however
/// few rows the increments count.
#[test]
fn each_increment_is_held_to_its_rounding_alone() {
    assert!(arms(100.0, 100.0, 99.5, 50.0, 4));
    assert!(!arms(100.0, 100.0, 100.0 - 8e-4, 50.0, 4), "the weight's");
    assert!(!arms(100.0, 100.0, 99.5, 100.0 - 8e-4, 4), "the squares'");
    // A mark with either sum at 0 is a mark: light rows are not passed.
    for (at, at2) in [(0.0, 50.0), (50.0, 0.0)] {
        let mut g = ObsKishGuard::default();
        g.arm(100.0, 100.0, at, at2, 1000.0, 4);
        assert_eq!(passes(g, 1e-100), 0, "{at} {at2}");
    }
}

/// An increment of exactly its rounding bound is held to: with no slots the
/// bound at 1 is `1e7 4096 eps = 78125 2^-33`, exact beside 1.
#[test]
fn an_increment_at_its_rounding_bound_arms_the_guard() {
    let bound = 1.0e7 * 4096.0 * f64::EPSILON;
    assert_eq!(1.0 - (1.0 - bound), bound);
    assert!(arms(1.0, 1.0, 1.0 - bound, 0.5, 0), "the weight's");
    assert!(arms(1.0, 1.0, 0.99, 1.0 - bound, 0), "the squares'");
}

/// A midpoint of two buckets past half the doubles is halved before adding.
#[test]
fn a_threshold_between_huge_means_does_not_overflow() {
    let m = f64::MAX;
    let o = fed_fixed(&[0.5 * m, m], 1e300, 8);
    let got = o.best_split(0.0, false).unwrap();
    assert_eq!(got.threshold, 0.75 * m);
}

/// A feature just below 0 whose quotient underflows buckets at 0, not -1
/// (`slot_index`), so a promotion starts and ends where the smallest gap puts
/// it: at radius 4, with indices 0, 1 and 2.
#[test]
fn a_promotion_beside_a_value_just_below_zero_starts_at_the_gap() {
    let o = fed_adaptive(&[-f64::from_bits(1), 2.0, 4.0, 6.0, 8.0], 4);
    assert_eq!(o.adaptive.unwrap().radius, 4.0);
    assert_eq!(o.slots.iter().map(|s| s.idx).collect::<Vec<_>>(), [0, 1, 2]);
    assert_eq!(
        o.slots.iter().map(|s| s.y_var.n).collect::<Vec<_>>(),
        [2.0, 2.0, 1.0]
    );
}

/// Two values one ulp apart whose quotients by a radius that is not a power
/// of two round together: the walk that would part them halves seven times,
/// to the floor, at the freeze and for a child alike.
#[test]
fn the_walk_that_cannot_part_two_values_halves_to_the_floor() {
    let x1 = 1.0 - two(-53);
    let want = (8.0 / 6.0) * two(-61);
    let mut o = fed_adaptive(&[x1, 1.0], 6);
    assert_eq!(QoObserver::child_radius_from_slice(&o.slots, 6), want);
    assert!(o.freeze_if_provisional(6));
    assert_eq!(o.adaptive.unwrap().radius, want);
}

/// A scale so small that `8 / max_slots` times it rounds to 0 sizes no grid:
/// the freeze leaves the grid as it is.
#[test]
fn a_scale_too_small_to_size_a_grid_leaves_it() {
    let u = f64::from_bits(1);
    let mut o = QoObserver {
        slots: vec![
            new_slot(-1, -u, 0.0, 1.0, 1.0),
            new_slot(0, u, 0.0, 1.0, 1.0),
        ],
        adaptive: Some(QoAdaptive {
            radius: 1.0,
            provisional: true,
        }),
    };
    assert_eq!(slots_x_scale(&o.slots), Some(u));
    assert!(!o.freeze_if_provisional(32));
    assert_eq!(
        o.adaptive.map(|a| (a.radius, a.provisional)),
        Some((1.0, false))
    );
    assert_eq!(o.slots.len(), 2);
}

/// Weights that are not powers of two, among them ones whose sums round.
const FACTORS: [f64; 8] = [1.0, 3.0, 0.1, 1e-3, 123.456, 0.7, 1.0 / 3.0, 1e30];

/// `k` rows of one weight are `k` rows by Kish's count whatever the weight:
/// a floor of `k` is met and one of `k + 1` is not, summed a row at a time or
/// as a resampler's copies are. The count as computed is under `k` for some.
#[test]
fn k_rows_of_one_weight_meet_a_floor_of_k_at_any_weight() {
    let mut under = 0;
    for c in FACTORS {
        let (mut w, mut w2) = (0.0, 0.0);
        for k in 1..=200u32 {
            w += c;
            w2 += c * c;
            let n = f64::from(k);
            for (w, w2) in [(w, w2), (n * c, n * (c * c))] {
                assert!(holds_rows(w, w2, n), "{k} rows of {c}");
                assert!(!holds_rows(w, w2, n + 1.0), "{k} rows of {c}");
                under += usize::from(kish_n(w, w2) < n);
            }
        }
    }
    assert!(under > 100, "{under}");
    assert!(!holds_rows(0.0, 0.0, 1.0));
}

/// A cut that leaves exactly the floor on a side is scored, and one that
/// leaves a row fewer is not, at any weight of the rows.
#[test]
fn a_cut_at_the_floor_is_scored_at_any_weight() {
    for c in FACTORS {
        for (left, scored) in [(5, true), (4, false)] {
            let mut ob = QoObserver::default();
            for i in 0..left + 7 {
                let right = i >= left;
                let y = f64::from(u8::from(right)) + 0.01 * f64::from(i % 3);
                ob.update_w2(f64::from(u8::from(right)), y, c, c * c, 0.25, 32);
            }
            let got = ob.best_split(5.0, true).unwrap();
            assert_eq!(got.merit > 0.0, scored, "{left} rows of {c}");
            let side = |t: TargetVar, w2: f64| (t, w2);
            let merit = variance_reduction_kish(
                side(got.left.add(got.right), got.left_w2 + got.right_w2),
                side(got.left, got.left_w2),
                side(got.right, got.right_w2),
                5.0,
            );
            assert_eq!(merit > 0.0, scored, "{left} rows of {c}");
        }
    }
}
