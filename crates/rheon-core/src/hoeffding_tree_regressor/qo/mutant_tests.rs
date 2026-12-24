//! The quantization observer's parts against their definitions.

use super::*;

const MAX_POW: f64 = f64::from_bits(2046u64 << 52);

/// `2^floor(log2 v)`, by `libm`'s exponent (which reads subnormals).
fn floor_by_exponent(v: f64) -> f64 {
    libm::ldexp(1.0, libm::ilogb(v))
}

fn grid() -> Vec<f64> {
    let sq = std::f64::consts::SQRT_2;
    let mut v = vec![
        1.0,
        1.5,
        sq,
        f64::from_bits(sq.to_bits() - 1),
        3.0,
        4.0,
        0.75,
        5.6,
        5.7,
        1e-300,
        1e300,
        f64::MIN_POSITIVE,
        f64::MIN_POSITIVE * 1.5,
        f64::from_bits(1),
        f64::from_bits(3),
        f64::from_bits(5),
        f64::from_bits(6),
        f64::MIN_POSITIVE / 4.0,
        f64::MIN_POSITIVE / 4.0 * 1.5,
        f64::MIN_POSITIVE / 4.0 * sq,
        f64::MIN_POSITIVE / 2.0,
        f64::from_bits(f64::MIN_POSITIVE.to_bits() - 1),
        MAX_POW,
        MAX_POW * 1.5,
        f64::MAX,
    ];
    for e in [-40, -1, 0, 7, 40] {
        let p = libm::ldexp(1.0, e);
        v.extend([p, p * (1.0 + f64::EPSILON), p * (2.0 - f64::EPSILON)]);
    }
    v
}

#[test]
fn powers_of_two_bracket_their_argument() {
    for v in grid() {
        let lo = floor_by_exponent(v);
        let up = if lo >= MAX_POW { lo } else { 2.0 * lo };
        assert_eq!(pow2_floor(v), lo, "floor {v:e}");
        assert_eq!(pow2_ceil(v), if v == lo { lo } else { up }, "ceil {v:e}");
        let near = if v / lo >= std::f64::consts::SQRT_2 {
            up
        } else {
            lo
        };
        assert_eq!(pow2_nearest(v), near, "nearest {v:e}");
    }
}

#[test]
fn only_positive_zero_is_left_out() {
    assert!(is_zero(&0.0));
    for v in [-0.0, 1.0, -1.0, f64::NAN, f64::from_bits(1)] {
        assert!(!is_zero(&v), "{v}");
    }
}

#[test]
fn a_radius_floor_is_the_power_of_two_over_max_abs_on_2_to_61() {
    let two61 = libm::ldexp(1.0, 61);
    assert_eq!(safe_radius_floor(two61), 1.0);
    assert_eq!(safe_radius_floor(1.5 * two61), 2.0);
    assert_eq!(safe_radius_floor(-1.0), f64::MIN_POSITIVE);
    assert_eq!(safe_radius_floor(0.0), f64::MIN_POSITIVE);
    assert_eq!(safe_radius_floor(f64::INFINITY), f64::MIN_POSITIVE);
    assert_eq!(safe_radius_floor(f64::NAN), f64::MIN_POSITIVE);
}

#[test]
fn a_distance_is_finite_wherever_its_half_is() {
    assert_eq!(abs_diff_finite(1.0, 3.0), 2.0);
    assert_eq!(abs_diff_finite(3.0, 1.0), 2.0);
    assert_eq!(abs_diff_finite(-f64::MAX, f64::MAX), f64::MAX);
}

#[test]
fn a_bucket_is_the_floor_of_x_over_the_radius() {
    let two52 = libm::ldexp(1.0, 52);
    let two63 = libm::ldexp(1.0, 63);
    for (x, r, want) in [
        (0.5, 1.0, 0),
        (-0.5, 1.0, -1),
        (-1.0, 1.0, -1),
        (1.0, 1.0, 1),
        (7.0, 2.0, 3),
        (-7.0, 2.0, -4),
        (two52, 1.0, 1 << 52),
        (-two52, 1.0, -(1 << 52)),
        (two63 / 2.0, 1.0, 1 << 62),
        (-two63 / 2.0, 1.0, -(1 << 62)),
        (two63, 1.0, i64::MAX),
        (-two63, 1.0, i64::MIN),
        (1e19, 1.0, i64::MAX),
        (-1e19, 1.0, i64::MIN),
        (1e300, 1e-300, i64::MAX),
        (-1e300, 1e-300, i64::MIN),
    ] {
        assert_eq!(slot_index(x, r), want, "{x:e} / {r:e}");
    }
}

/// `(n, mean, s)` of `(y, w)` rows by their sums.
fn moments(rows: &[(f64, f64)]) -> (f64, f64, f64) {
    let n: f64 = rows.iter().map(|r| r.1).sum();
    let mean = rows.iter().map(|r| r.0 * r.1).sum::<f64>() / n;
    let s = rows.iter().map(|r| r.1 * (r.0 - mean) * (r.0 - mean)).sum();
    (n, mean, s)
}

fn of(rows: &[(f64, f64)]) -> TargetVar {
    let mut t = TargetVar::default();
    for &(y, w) in rows {
        t.update(y, w);
    }
    t
}

fn close(t: TargetVar, want: (f64, f64, f64)) {
    for (got, want) in [(t.n, want.0), (t.mean, want.1), (t.s, want.2)] {
        assert!(
            (got - want).abs() <= 1e-12 * want.abs().max(1.0),
            "{got} {want}"
        );
    }
}

const ROWS: [(f64, f64); 5] = [(1.0, 2.0), (4.0, 1.0), (-2.0, 0.5), (4.0, 3.0), (0.0, 1.0)];

#[test]
fn a_targets_statistics_are_its_weighted_moments() {
    close(of(&ROWS), moments(&ROWS));
    let v = of(&ROWS);
    assert_eq!(v.var(), v.s / (v.n - 1.0));
    assert_eq!(of(&[(1.0, 1.0)]).var(), 0.0);
    assert_eq!(of(&[(1.0, 0.5), (3.0, 0.25)]).var(), 0.0);
    assert_eq!(of(&[(2.0, 2.0)]).var(), 0.0);
}

#[test]
fn a_target_past_the_floats_saturates() {
    let big = of(&[(1e308, 1.0), (-1e308, 1.0)]);
    assert_eq!((big.n, big.mean, big.s), (2.0, 0.0, f64::MAX));
    let full = of(&[(1e154, 1.0), (-1e154, 1.0), (1e154, 1.0)]);
    assert_eq!(full.s, f64::MAX);
}

#[test]
fn two_sets_combine_as_their_union() {
    for cut in 0..=ROWS.len() {
        let got = of(&ROWS[..cut]).add(of(&ROWS[cut..]));
        close(got, moments(&ROWS));
    }
    let empty = TargetVar {
        n: 0.0,
        mean: 7.0,
        s: 7.0,
    };
    let one = of(&[(1.0, 2.0)]);
    assert_eq!(one.add(empty), one);
    assert_eq!(empty.add(one), one);
}

#[test]
fn a_combination_past_the_floats_stays_finite() {
    // d² n m overflows while d² (n m / (n + m)) does not.
    let tv = |n, mean, s| TargetVar { n, mean, s };
    let got = tv(1e6, 1e150, 0.0).add(tv(1e6, 0.0, 0.0));
    assert_eq!((got.n, got.mean), (2e6, 5e149));
    assert!((got.s / 5e305 - 1.0).abs() < 1e-12, "{}", got.s);
    // The weighted sum of the means overflows; their combination does not.
    let got = tv(1e10, 1e300, 0.0).add(tv(1e10, 1e300, 0.0));
    assert_eq!((got.mean, got.s), (1e300, 0.0));
    // The cross term and the sums of squares saturate.
    assert_eq!(tv(1.0, 1e200, 0.0).add(tv(1.0, -1e200, 0.0)).s, f64::MAX);
    assert_eq!(tv(2.0, 0.0, 1e308).add(tv(2.0, 0.0, 1e308)).s, f64::MAX);
}

#[test]
fn a_targets_validity_is_its_finite_non_negative_sums() {
    let ok = TargetVar {
        n: 0.0,
        mean: -1.0,
        s: 0.0,
    };
    assert!(ok.is_valid());
    for bad in [f64::NAN, f64::INFINITY, -1.0] {
        assert!(!TargetVar { n: bad, ..ok }.is_valid());
        assert!(!TargetVar { s: bad, ..ok }.is_valid());
    }
    for bad in [f64::NAN, f64::INFINITY] {
        assert!(!TargetVar { mean: bad, ..ok }.is_valid());
    }
}

#[test]
fn kishs_size_is_the_weight_squared_over_the_squared_weights() {
    assert_eq!(kish_n(6.0, 12.0), 3.0);
    assert_eq!(incremental_kish_n(10.0, 30.0, 4.0, 18.0), 3.0);
    for (w, w2) in [
        (0.0, 1.0),
        (1.0, 0.0),
        (-1.0, 1.0),
        (1.0, -1.0),
        (1e308, 1e-308),
    ] {
        assert_eq!(kish_n(w, w2), 0.0, "{w} {w2}");
    }
}

#[test]
fn a_reliability_variance_is_s_over_w_less_w2_over_w() {
    let tv = |n, s| TargetVar { n, mean: 0.0, s };
    // 12 / (4 - 6 / 4) = 4.8.
    assert_eq!(reliability_var(&tv(4.0, 12.0), 6.0), 12.0 / 2.5);
    assert_eq!(reliability_var(&tv(4.0, 12.0), 4.0), 4.0);
    // Kish's n of 1 or less.
    assert_eq!(reliability_var(&tv(4.0, 12.0), 16.0), 0.0);
    assert_eq!(reliability_var(&tv(4.0, 12.0), 20.0), 0.0);
    assert_eq!(reliability_var(&tv(4.0, 12.0), 0.0), 0.0);
    assert_eq!(reliability_var(&tv(0.0, 12.0), 1.0), 0.0);
    assert_eq!(reliability_var(&tv(-4.0, 12.0), 1.0), 0.0);
    assert_eq!(reliability_var(&tv(4.0, 0.0), 4.0), 0.0);
    assert_eq!(reliability_var(&tv(4.0, f64::INFINITY), 4.0), 0.0);
}

#[test]
fn a_splits_merit_is_the_variance_it_removes() {
    let (l, r): ([(f64, f64); 3], [(f64, f64); 2]) = (
        [(0.0, 1.0), (1.0, 1.0), (0.5, 1.0)],
        [(5.0, 1.0), (7.0, 1.0)],
    );
    let all: Vec<_> = l.iter().chain(&r).copied().collect();
    let (p, l, r) = (of(&all), of(&l), of(&r));
    let want = p.var() - 0.6 * l.var() - 0.4 * r.var();
    assert!(want > 0.0);
    let got = variance_reduction(p, l, r, 2.0);
    assert!((got - want).abs() < 1e-12);
    let kish = variance_reduction_kish((p, 5.0), (l, 3.0), (r, 2.0), 2.0);
    assert!((kish - want).abs() < 1e-12);
    // Each side holds at least `min_child_weight`, inclusive.
    assert_eq!(variance_reduction(p, l, r, 2.5), 0.0);
    assert_eq!(variance_reduction(p, r, l, 2.5), 0.0);
    assert_eq!(
        variance_reduction_kish((p, 5.0), (l, 3.0), (r, 2.0), 2.5),
        0.0
    );
    assert_eq!(
        variance_reduction_kish((p, 5.0), (r, 2.0), (l, 3.0), 2.5),
        0.0
    );
    // Unequal weights: each side's squared weights set its variance and size.
    let kish = variance_reduction_kish((p, 7.0), (l, 4.0), (r, 3.0), 1.0);
    let v = |t: TargetVar, w2: f64| t.s / (t.n - w2 / t.n);
    let want = v(p, 7.0) - 0.6 * v(l, 4.0) - 0.4 * v(r, 3.0);
    assert!((kish - want).abs() < 1e-12);
    // 9 / 4 = 2.25 rows' worth on the left, 4 / 3 on the right.
    assert!(variance_reduction_kish((p, 7.0), (l, 4.0), (r, 3.0), 4.0 / 3.0) != 0.0);
    assert_eq!(
        variance_reduction_kish((p, 7.0), (l, 4.0), (r, 3.0), 1.5),
        0.0
    );
    let none = TargetVar::default();
    assert_eq!(variance_reduction(none, l, r, 0.0), 0.0);
    assert_eq!(
        variance_reduction_kish((none, 0.0), (l, 3.0), (r, 2.0), 0.0),
        0.0
    );
    // A difference past the floats is no merit.
    let tv = |n, s| TargetVar { n, mean: 0.0, s };
    let (one, huge) = (tv(1.0, 0.0), tv(2.0, f64::MAX));
    assert_eq!(variance_reduction(one, huge, huge, 1.0), 0.0);
    let kish = variance_reduction_kish((one, 1.0), (huge, 2.0), (huge, 2.0), 1.0);
    assert_eq!(kish, 0.0);
}

fn slot(x: f64, w: f64) -> QoSlot {
    new_slot(0, x, 0.0, w, w * w)
}

#[test]
fn a_slot_keeps_the_weighted_means_of_its_rows() {
    let rows = [(1.0, 3.0, 2.0), (2.0, -1.0, 1.0), (4.0, 2.0, 5.0)];
    let mut s = new_slot(3, rows[0].0, rows[0].1, rows[0].2, 4.0);
    for &(x, y, w) in &rows[1..] {
        s.update(x, y, w, w * w);
    }
    let xs: Vec<_> = rows.iter().map(|r| (r.0, r.2)).collect();
    let ys: Vec<_> = rows.iter().map(|r| (r.1, r.2)).collect();
    assert!((s.x_mean - moments(&xs).1).abs() < 1e-12);
    close(s.y_var, moments(&ys));
    assert_eq!((s.idx, s.w2), (3, 30.0));
    // Two halves merge as the whole, under the first's index.
    let mut a = new_slot(3, rows[0].0, rows[0].1, rows[0].2, 4.0);
    a.update(rows[1].0, rows[1].1, rows[1].2, 1.0);
    let got = a.merge(new_slot(9, rows[2].0, rows[2].1, rows[2].2, 25.0));
    assert!((got.x_mean - s.x_mean).abs() < 1e-12);
    close(got.y_var, moments(&ys));
    assert_eq!((got.idx, got.w2), (3, 30.0));
}

#[test]
fn a_slot_past_the_floats_stays_finite() {
    let mut s = new_slot(0, 1e308, 0.0, 1.0, f64::INFINITY);
    assert_eq!(s.w2, f64::MAX);
    s.update(-1e308, 0.0, 1.0, f64::MAX);
    assert_eq!((s.x_mean, s.w2), (0.0, f64::MAX));
    let a = slot(1e300, 1e10);
    let got = a.merge(a);
    assert_eq!(got.x_mean, 1e300);
    let got = QoSlot { w2: f64::MAX, ..a }.merge(QoSlot { w2: f64::MAX, ..a });
    assert_eq!(got.w2, f64::MAX);
    // Without weight the mean stays the first's.
    assert_eq!(slot(5.0, 0.0).merge(slot(9.0, 0.0)).x_mean, 5.0);
}

/// The quantile half-range of `(x, w)` buckets: each bucket sits at its
/// cumulative weight's midpoint, linear in between and flat past the ends.
fn half_range(b: &[(f64, f64)]) -> f64 {
    let total: f64 = b.iter().map(|b| b.1).sum();
    let mut acc = 0.0;
    let at: Vec<(f64, f64)> = b
        .iter()
        .map(|&(x, w)| {
            acc += w;
            (acc - 0.5 * w, x)
        })
        .collect();
    let q = |p: f64| {
        let t = p * total;
        match at.iter().position(|&(m, _)| m >= t) {
            None => at[at.len() - 1].1,
            Some(0) => at[0].1,
            Some(i) => {
                let ((m0, x0), (m1, x1)) = (at[i - 1], at[i]);
                x0 + (x1 - x0) * (t - m0) / (m1 - m0)
            }
        }
    };
    (q(QUANTILE_HI) - q(QUANTILE_LO)) / 2.0
}

fn scale(b: &[(f64, f64)]) -> Option<f64> {
    weighted_quantile_scale(b, |b| b.0, |b| b.1)
}

#[test]
fn a_bucket_scale_is_the_weighted_quantile_half_range() {
    let flat: Vec<(f64, f64)> = (0..10).map(|i| (f64::from(i), 1.0)).collect();
    let lead = vec![(0.0, 100.0), (1.0, 1.0), (3.0, 1.0)];
    let tail = vec![(0.0, 1.0), (2.0, 1.0), (3.0, 100.0)];
    let last = vec![(0.0, 1.0), (4.0, 100.0)];
    let mixed = vec![
        (-3.0, 0.5),
        (-1.0, 4.0),
        (0.0, 1.0),
        (2.0, 2.5),
        (9.0, 0.25),
    ];
    for b in [&flat, &lead, &tail, &last, &mixed] {
        let (got, want) = (scale(b), half_range(b));
        if want > 0.0 {
            let got = got.unwrap();
            assert!((got - want).abs() < 1e-12, "{got} {want} {b:?}");
        } else {
            assert_eq!(got, None, "{b:?}");
        }
    }
    let slots: Vec<QoSlot> = mixed.iter().map(|&(x, w)| slot(x, w)).collect();
    assert_eq!(slots_x_scale(&slots), scale(&mixed));
}

#[test]
fn a_bucket_scale_skips_weightless_buckets_and_needs_two_places() {
    assert_eq!(scale(&[]), None);
    assert_eq!(scale(&[(1.0, 1.0)]), None);
    assert_eq!(scale(&[(1.0, 1.0), (1.0, 1.0)]), None);
    assert_eq!(scale(&[(1.0, 0.0), (2.0, 0.0)]), None);
    assert_eq!(scale(&[(1.0, -1.0), (2.0, -1.0)]), None);
    assert_eq!(scale(&[(1.0, f64::NAN), (2.0, f64::INFINITY)]), None);
    let clean = [(0.0, 1.0), (1.0, 1.0), (2.0, 1.0)];
    let noisy = [
        (-5.0, 0.0),
        (0.0, 1.0),
        (0.5, f64::INFINITY),
        (1.0, 1.0),
        (1.5, -2.0),
        (2.0, 1.0),
        (7.0, f64::NAN),
    ];
    assert_eq!(scale(&noisy), scale(&clean));
    // Weights whose sum overflows are read relative to the largest.
    let big = [
        (0.0, 1e308),
        (1.0, 1e308),
        (2.0, 1e308),
        (3.0, 0.0),
        (4.0, -1.0),
    ];
    let unit = [(0.0, 1.0), (1.0, 1.0), (2.0, 1.0)];
    assert!((scale(&big).unwrap() - scale(&unit).unwrap()).abs() < 1e-12);
    // Buckets further apart than the floats reach.
    assert_eq!(scale(&[(-f64::MAX, 1.0), (f64::MAX, 1.0)]), Some(f64::MAX));
    assert_eq!(scale(&[(f64::NAN, 1.0), (1.0, 1.0)]), None);
}
