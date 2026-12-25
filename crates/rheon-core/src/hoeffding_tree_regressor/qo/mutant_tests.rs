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
    type Rows<const N: usize> = [(f64, f64); N];
    let (l, r): (Rows<3>, Rows<2>) = (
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

type Row = (f64, f64, f64);

/// Deterministic `(x, y, w)` rows with repeats and gaps in `x`.
fn stream(n: usize, scale: f64) -> Vec<Row> {
    let mut s = 9u64;
    let mut next = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 40) % 97
    };
    (0..n)
        .map(|_| {
            let x = (next() as f64 - 48.0) * scale;
            let y = next() as f64 / 7.0;
            let w = 0.5 + (next() % 4) as f64 * 0.5;
            (x, y, w)
        })
        .collect()
}

/// The buckets `rows` fill at radius `r`, keyed by `floor(x / r)`.
fn buckets(rows: &[Row], r: f64) -> std::collections::BTreeMap<i64, Vec<Row>> {
    let mut m = std::collections::BTreeMap::new();
    for &row in rows {
        m.entry((row.0 / r).floor() as i64)
            .or_insert_with(Vec::new)
            .push(row);
    }
    m
}

fn holds(slot: &QoSlot, rows: &[Row]) {
    let xs: Vec<_> = rows.iter().map(|r| (r.0, r.2)).collect();
    let ys: Vec<_> = rows.iter().map(|r| (r.1, r.2)).collect();
    let x = moments(&xs).1;
    assert!(
        (slot.x_mean - x).abs() <= 1e-9 * x.abs().max(1.0),
        "{} {x}",
        slot.x_mean
    );
    let (n, mean, s) = moments(&ys);
    assert!((slot.y_var.n - n).abs() < 1e-9);
    assert!((slot.y_var.mean - mean).abs() < 1e-9);
    assert!((slot.y_var.s - s).abs() < 1e-7, "{} {s}", slot.y_var.s);
    let w2: f64 = rows.iter().map(|r| r.2 * r.2).sum();
    assert!((slot.w2 - w2).abs() < 1e-9);
}

fn agrees(o: &QoObserver, want: &std::collections::BTreeMap<i64, Vec<Row>>) {
    let idx: Vec<i64> = o.slots.iter().map(|s| s.idx).collect();
    let keys: Vec<i64> = want.keys().copied().collect();
    assert_eq!(idx, keys);
    for s in &o.slots {
        holds(s, &want[&s.idx]);
    }
}

/// A fixed radius buckets every row by `floor(x / radius)`; once `max_slots`
/// buckets exist, a row of a new one joins the nearest, ties to the lower.
#[test]
fn a_fixed_grid_buckets_rows_and_folds_past_its_cap() {
    for max_slots in [1000, 7, 2, 1] {
        let mut o = QoObserver::default();
        let mut want: std::collections::BTreeMap<i64, Vec<Row>> = Default::default();
        for &(x, y, w) in &stream(300, 1.0) {
            let r = 3.0;
            o.update(x, y, w, r, max_slots);
            let j = (x / r).floor() as i64;
            let at = if want.contains_key(&j) || want.len() < max_slots {
                j
            } else {
                *want.keys().min_by_key(|&&i| (i.abs_diff(j), i)).unwrap()
            };
            want.entry(at).or_default().push((x, y, w));
        }
        agrees(&o, &want);
    }
}

/// Before `max_slots` distinct values have come, each has its own slot, in
/// order; the next moves to the power-of-two grid: the largest power of two
/// no more than the closest gap, doubled until the values fit, and from then
/// on doubled as often as a new row needs.
#[test]
fn an_adaptive_observer_keeps_points_then_the_finest_grid_that_fits() {
    for (scale, max_slots) in [(1.0, 8), (0.37, 5), (11.0, 3), (1.0, 200)] {
        let rows = stream(400, scale);
        let mut o = QoObserver::new_adaptive_provisional();
        let mut radius = 0.0;
        for k in 0..rows.len() {
            let (x, y, w) = rows[k];
            let changed = o.update_adaptive(x, y, w, w * w, max_slots);
            let seen = &rows[..=k];
            let mut distinct: Vec<f64> = seen.iter().map(|r| r.0).collect();
            distinct.sort_by(f64::total_cmp);
            distinct.dedup();
            let before = radius;
            if radius == 0.0 && distinct.len() > max_slots {
                let gap = distinct
                    .windows(2)
                    .map(|p| p[1] - p[0])
                    .fold(f64::INFINITY, f64::min);
                radius = floor_by_exponent(gap);
            }
            if radius == 0.0 {
                assert!(!changed, "row {k}");
                assert_eq!(o.slots.len(), distinct.len());
                for (s, &d) in o.slots.iter().zip(&distinct) {
                    assert_eq!((s.idx, s.x_mean), (0, d));
                    let own: Vec<Row> = seen.iter().copied().filter(|r| r.0 == d).collect();
                    holds(s, &own);
                }
            } else {
                while buckets(seen, radius).len() > max_slots {
                    radius *= 2.0;
                }
                assert_eq!(changed, radius != before, "row {k}");
                agrees(&o, &buckets(seen, radius));
            }
            assert_eq!(o.adaptive.unwrap().radius, radius, "row {k}");
            assert!(o.is_provisional());
        }
    }
}

/// A row beyond `2^61` radii coarsens the grid first, so its index stays an
/// `i64`; a frozen observer keeps its radius.
#[test]
fn an_outlier_coarsens_the_grid_and_a_frozen_radius_stays() {
    let mut o = QoObserver::new_adaptive_provisional();
    for x in [0.0, 1.0, 2.0] {
        o.update_adaptive(x, 0.0, 1.0, 1.0, 2);
    }
    let r = o.adaptive.unwrap().radius;
    assert_eq!(r, 2.0);
    let far = libm::ldexp(1.0, 70);
    assert!(o.update_adaptive(far, 0.0, 1.0, 1.0, 2));
    assert_eq!(o.adaptive.unwrap().radius, libm::ldexp(1.0, 9));
    assert_eq!(
        o.slots.iter().map(|s| s.idx).collect::<Vec<_>>(),
        [0, 1 << 61]
    );
    let mut o = QoObserver::new_adaptive_seeded(2.0);
    assert!(!o.is_provisional());
    assert!(!o.update_adaptive(far, 0.0, 1.0, 1.0, 2));
    assert_eq!(o.adaptive.unwrap().radius, 2.0);
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            QoObserver::new_adaptive_seeded(bad),
            QoObserver::new_adaptive_provisional()
        );
    }
}

fn points(xs: &[f64], max_slots: usize) -> QoObserver {
    let mut o = QoObserver::new_adaptive_provisional();
    for &x in xs {
        o.update_adaptive(x, 0.0, 1.0, 1.0, max_slots);
    }
    o
}

/// The first split attempt fixes the radius: `8 / max_slots` half-ranges, no
/// wider than the power of two under the closest gap of the points.
#[test]
fn a_freeze_takes_the_scale_but_keeps_distinct_points_apart() {
    let xs: Vec<f64> = (0..10).map(f64::from).collect();
    let flat: Vec<(f64, f64)> = xs.iter().map(|&x| (x, 1.0)).collect();
    let scale = half_range(&flat);
    for max_slots in [10, 32, 64] {
        let mut o = points(&xs, max_slots);
        assert!(o.freeze_if_provisional(max_slots));
        let c = 8.0 / max_slots as f64;
        let want = (c * scale).min(1.0);
        assert_eq!(o.adaptive.unwrap().radius, want, "{max_slots}");
        assert!(!o.is_provisional());
        assert_eq!(o.slots.len(), 10);
        for (s, &x) in o.slots.iter().zip(&xs) {
            assert_eq!(s.idx, (x / want).floor() as i64);
        }
        assert!(!o.freeze_if_provisional(max_slots));
    }
}

/// A feature that has not varied stays provisional.
#[test]
fn a_freeze_waits_for_the_feature_to_vary() {
    let mut o = points(&[3.0, 3.0], 8);
    assert!(!o.freeze_if_provisional(8));
    assert!(o.is_provisional());
    assert!(!QoObserver::default().freeze_if_provisional(8));
    let mut fixed = QoObserver::default();
    fixed.update(1.0, 0.0, 1.0, 1.0, 8);
    fixed.update(5.0, 0.0, 1.0, 1.0, 8);
    assert!(!fixed.freeze_if_provisional(8));
    assert_eq!(fixed.adaptive, None);
}

/// On the grid, a freeze doubles the radius toward the power of two nearest
/// `8 / max_slots` half-ranges, while two buckets remain.
#[test]
fn a_freeze_on_the_grid_coarsens_toward_the_scale() {
    let xs: Vec<f64> = (0..40).map(f64::from).collect();
    let mut o = points(&xs, 8);
    let r0 = o.adaptive.unwrap().radius;
    assert_eq!(r0, 8.0);
    let means: Vec<(f64, f64)> = o.slots.iter().map(|s| (s.x_mean, s.y_var.n)).collect();
    let scale = half_range(&means);
    let want = pow2_nearest(scale);
    assert!(want > r0, "{scale}");
    assert!(o.freeze_if_provisional(8));
    assert_eq!(o.adaptive.unwrap().radius, want);
    assert!(!o.is_provisional());
    let rows: Vec<Row> = xs.iter().map(|&x| (x, 0.0, 1.0)).collect();
    assert_eq!(o.slots.len(), buckets(&rows, want).len());
    // Where the target is no coarser than the grid, nothing moves.
    let mut o = points(&xs, 8);
    let slots = o.slots.clone();
    assert!(!o.freeze_if_provisional(64));
    assert_eq!((o.adaptive.unwrap().radius, o.slots), (r0, slots));
}

#[test]
fn a_child_radius_is_the_scale_halved_until_two_buckets_part() {
    let slots = [slot(10.0, 1.0), slot(10.5, 1.0)];
    // Half-range 0.25; `c = 8 / max_slots`.
    for (max_slots, want) in [(32, 0.0625), (8, 0.25), (1, 0.5), (4, 0.5)] {
        assert_eq!(
            QoObserver::child_radius_from_slice(&slots, max_slots),
            want,
            "{max_slots}"
        );
    }
    let flat = [slot(2.0, 1.0), slot(2.0, 1.0)];
    assert_eq!(QoObserver::child_radius_from_slice(&flat, 8), 0.0);
    assert_eq!(QoObserver::child_radius_from_slice(&slots[..1], 8), 0.0);
    let o = QoObserver {
        slots: vec![
            slot(1.0, 2.0),
            slot(2.0, 1.0),
            slot(10.0, 1.0),
            slot(10.5, 3.0),
        ],
        adaptive: None,
    };
    assert_eq!(
        o.child_radius(8),
        QoObserver::child_radius_from_slice(&o.slots, 8)
    );
    let (l, r) = o.child_radii_split(2, 32);
    assert_eq!(l, QoObserver::child_radius_from_slice(&o.slots[..2], 32));
    assert_eq!(r, QoObserver::child_radius_from_slice(&o.slots[2..], 32));
    assert_eq!(o.total_w_w2(), (7.0, 15.0));
}

/// The best cut of `rows` (one per distinct `x`, sorted) by definition: the
/// first of the highest merit over the midpoints.
fn best_by_definition(rows: &[Row], min: f64, kish: bool) -> (f64, f64, usize) {
    let var = |side: &[Row]| {
        let ys: Vec<_> = side.iter().map(|r| (r.1, r.2)).collect();
        let (n, _, s) = moments(&ys);
        let w2: f64 = side.iter().map(|r| r.2 * r.2).sum();
        let d = if kish { n - w2 / n } else { n - 1.0 };
        let size = if kish { n * n / w2 } else { n };
        (n, size, if d > 0.0 { s / d } else { 0.0 })
    };
    let (total, _, pre) = var(rows);
    let mut best = (f64::NEG_INFINITY, 0.0, 0);
    for k in 1..rows.len() {
        let (l, r) = (var(&rows[..k]), var(&rows[k..]));
        let merit = if l.1 >= min && r.1 >= min {
            pre - l.0 / total * l.2 - r.0 / total * r.2
        } else {
            0.0
        };
        if merit > best.0 + 1e-9 {
            best = (merit, (rows[k - 1].0 + rows[k].0) / 2.0, k);
        }
    }
    best
}

fn observer(rows: &[Row]) -> QoObserver {
    let mut o = QoObserver::default();
    for &(x, y, w) in rows {
        o.update(x, y, w, 0.5, 10_000);
    }
    assert_eq!(o.slots.len(), rows.len());
    o
}

#[test]
fn the_best_split_is_the_first_midpoint_of_the_highest_merit() {
    for n in [2, 9, 40, 64, 65, 150] {
        let rows: Vec<Row> = (0..n)
            .map(|i| {
                let y = if i < n / 3 { 1.0 } else { 5.0 } + f64::from(i % 5) * 0.1;
                (f64::from(i), y, 1.0 + f64::from(i % 3))
            })
            .collect();
        let o = observer(&rows);
        for (min, kish) in [(1.0, false), (1.0, true), (4.0, false), (4.0, true)] {
            let (merit, at, k) = best_by_definition(&rows, min, kish);
            let got = o.best_split(min, kish).unwrap();
            assert!((got.merit - merit).abs() < 1e-9, "{n} {min} {kish}");
            assert_eq!((got.threshold, got.split_pos), (at, k), "{n} {min} {kish}");
            let side = |rows: &[Row]| {
                let ys: Vec<_> = rows.iter().map(|r| (r.1, r.2)).collect();
                (moments(&ys), rows.iter().map(|r| r.2 * r.2).sum::<f64>())
            };
            for (tv, w2, part) in [
                (got.left, got.left_w2, &rows[..k]),
                (got.right, got.right_w2, &rows[k..]),
            ] {
                let ((w, mean, s), want_w2) = side(part);
                assert!((tv.n - w).abs() < 1e-9 && (tv.mean - mean).abs() < 1e-9);
                assert!((tv.s - s).abs() < 1e-7 && (w2 - want_w2).abs() < 1e-9);
            }
        }
    }
    assert!(
        observer(&[(1.0, 1.0, 1.0)])
            .best_split(0.0, false)
            .is_none()
    );
    assert!(QoObserver::default().best_split(0.0, false).is_none());
}

/// No side of `min_child_weight` still leaves the first cut, at merit 0, and
/// a midpoint past the floats is formed by halves.
#[test]
fn a_split_no_side_can_hold_has_no_merit() {
    let o = observer(&[(1.0, 1.0, 1.0), (2.0, 9.0, 1.0), (3.0, 1.0, 1.0)]);
    for kish in [false, true] {
        let got = o.best_split(10.0, kish).unwrap();
        assert_eq!((got.merit, got.split_pos), (0.0, 1), "{kish}");
    }
    let far = QoObserver {
        slots: vec![slot(1e308, 1.0), slot(1.5e308, 1.0)],
        adaptive: None,
    };
    assert_eq!(far.best_split(0.0, false).unwrap().threshold, 1.25e308);
}

#[test]
fn an_observer_counts_its_bytes_and_seeds_its_weights() {
    let mut o = observer(&[(1.0, 1.0, 2.0), (2.0, 9.0, 3.0)]);
    assert_eq!(o.bytes_for(false), 2 + 2 * 48);
    assert_eq!(o.bytes_for(true), 2 + 9 + 2 * 48);
    o.seed_w2();
    assert_eq!(o.slots.iter().map(|s| s.w2).collect::<Vec<_>>(), [2.0, 3.0]);
}

/// Restore accepts what the observer can hold and nothing else.
#[test]
fn a_damaged_observer_is_refused() {
    let fixed = observer(&[(1.0, 1.0, 1.0), (2.0, 9.0, 1.0)]);
    assert!(fixed.is_valid_mode(2, false));
    assert!(!fixed.is_valid_mode(1, false));
    assert!(!fixed.is_valid_mode(2, true));
    let exact = points(&[1.0, 2.0], 4);
    assert!(exact.is_valid_mode(4, true));
    assert!(!exact.is_valid_mode(4, false));
    let grid = points(&[1.0, 2.0, 3.0], 2);
    assert!(grid.is_valid_mode(2, true));
    let mode = |radius, provisional| {
        Some(QoAdaptive {
            radius,
            provisional,
        })
    };
    let with = |o: &QoObserver, change: &dyn Fn(&mut QoObserver)| {
        let mut o = o.clone();
        change(&mut o);
        o.is_valid_mode(4, o.adaptive.is_some())
    };
    for bad in [3.0, -2.0, f64::NAN, f64::INFINITY] {
        assert!(!with(&grid, &|o| o.adaptive = mode(bad, true)), "{bad}");
    }
    for bad in [0.0, -2.0, f64::NAN, f64::INFINITY] {
        assert!(!with(&grid, &|o| o.adaptive = mode(bad, false)), "{bad}");
    }
    assert!(with(&grid, &|o| o.adaptive = mode(3.0, false)));
    for bad in [f64::NAN, f64::INFINITY] {
        assert!(!with(&fixed, &|o| o.slots[1].x_mean = bad));
        assert!(!with(&fixed, &|o| o.slots[1].w2 = bad));
    }
    assert!(!with(&fixed, &|o| o.slots[1].y_var.s = -1.0));
    assert!(!with(&fixed, &|o| o.slots[1].y_var.n = 0.0));
    assert!(!with(&fixed, &|o| o.slots[1].w2 = 0.0));
    // Indices rise, strictly, on a grid.
    assert!(!with(&fixed, &|o| o.slots[1].idx = o.slots[0].idx));
    assert!(!with(&fixed, &|o| o.slots.swap(0, 1)));
    // Points have index 0 and rising means.
    assert!(!with(&exact, &|o| o.slots[1].idx = 1));
    assert!(!with(&exact, &|o| o.slots[1].x_mean = o.slots[0].x_mean));
    assert!(!with(&exact, &|o| o.slots.swap(0, 1)));
}

/// The rows the guard lets past before the next scan.
fn steps(mut g: ObsKishGuard) -> u32 {
    let mut n = 0;
    while g.consume_safe(1.0, 1.0) {
        n += 1;
        assert!(n <= 10_000);
    }
    n
}

fn armed(a: [f64; 5], n_slots: usize) -> ObsKishGuard {
    let mut g = ObsKishGuard::default();
    g.arm(a[0], a[1], a[2], a[3], a[4], n_slots);
    g
}

/// The guard skips as many rows as the Kish size gathered since the last
/// attempt is short of the grace period, `1e-5` inside, at most 4096.
#[test]
fn the_guard_skips_the_rows_short_of_the_grace_period() {
    assert_eq!(steps(ObsKishGuard::default()), 0);
    // `(W, W2, W_at, W2_at, grace)`.
    assert_eq!(steps(armed([10.0, 10.0, 0.0, 0.0, 50.0], 3)), 39);
    assert_eq!(steps(armed([30.0, 30.0, 20.0, 20.0, 50.0], 3)), 39);
    assert_eq!(steps(armed([0.0, 0.0, 0.0, 0.0, 50.0], 0)), 49);
    assert_eq!(steps(armed([10.0, 10.0, 0.0, 0.0, 1e9], 3)), 4096);
    assert_eq!(steps(armed([10.0, 10.0, 0.0, 0.0, 4200.0], 3)), 4096);
    assert_eq!(steps(armed([10.0, 10.0, 0.0, 0.0, 4000.0], 3)), 3989);
    assert_eq!(steps(armed([10.0, 10.0, 10.0, 10.0, 50.0], 3)), 49);
    assert_eq!(steps(armed([10.0, 10.0, 0.0, 0.0, 10.5], 3)), 0);
    assert_eq!(steps(armed([10.0, 10.0, 0.0, 0.0, 11.5], 3)), 1);
    assert_eq!(steps(armed([10.0, 10.0, 0.0, 0.0, 50.0], 65_536)), 39);
    assert_eq!(steps(armed([10.0, 10.0, 0.0, 0.0, 50.0], 65_537)), 0);
    // The accumulated weights' safe range.
    assert_eq!(steps(armed([1e140, 1e280, 0.0, 0.0, 50.0], 3)), 48);
    assert_eq!(steps(armed([2e140, 1e280, 0.0, 0.0, 50.0], 3)), 0);
    assert_eq!(steps(armed([1e140, 2e280, 0.0, 0.0, 50.0], 3)), 0);
    assert_eq!(steps(armed([1e-140, 1e-280, 0.0, 0.0, 50.0], 3)), 48);
    assert_eq!(steps(armed([0.5e-140, 1e-280, 0.0, 0.0, 50.0], 3)), 0);
    assert_eq!(steps(armed([1e-140, 0.5e-280, 0.0, 0.0, 50.0], 3)), 0);
    // Sums no rows can have.
    for bad in [
        [10.0, 10.0, -1.0, 0.0, 50.0],
        [10.0, 10.0, 0.0, -1.0, 50.0],
        [10.0, 10.0, 11.0, 0.0, 50.0],
        [10.0, 10.0, 0.0, 11.0, 50.0],
    ] {
        assert_eq!(steps(armed(bad, 3)), 0, "{bad:?}");
    }
    for i in 0..5 {
        for v in [f64::NAN, f64::INFINITY] {
            let mut a = [10.0, 10.0, 0.0, 0.0, 50.0];
            a[i] = v;
            assert_eq!(steps(armed(a, 3)), 0, "{a:?}");
        }
    }
    let mut g = armed([10.0, 10.0, 0.0, 0.0, 50.0], 3);
    g.reset();
    assert_eq!(steps(g), 0);
    // Arming over an armed guard with bad sums disarms it.
    let mut g = armed([10.0, 10.0, 0.0, 0.0, 50.0], 3);
    g.arm(f64::NAN, 10.0, 0.0, 0.0, 50.0, 3);
    assert_eq!(steps(g), 0);
    assert_eq!(
        ObsKishGuard::default(),
        armed([10.0, 10.0, 0.0, 0.0, 50.0], 3)
    );
}

/// One row skips only as `(w, w²)`, within the weights the sums can take; a
/// scan past the first attempt also needs a weight the sums can register.
#[test]
fn the_guard_takes_single_rows_within_its_weights() {
    let takes = |g: ObsKishGuard, w: f64, w2: f64| {
        let mut g = g;
        g.consume_safe(w, w2)
    };
    let g = armed([10.0, 10.0, 0.0, 0.0, 50.0], 3);
    assert!(!takes(g, 2.0, 2.0));
    assert!(takes(g, 2.0, 4.0));
    assert!(takes(g, 1e140, 1e140 * 1e140));
    assert!(!takes(g, 2e140, 2e140 * 2e140));
    assert!(takes(g, 1e-145, 1e-145 * 1e-145));
    assert!(!takes(g, 0.5e-145, 0.5e-145 * 0.5e-145));
    // Past an attempt: `1e7 (slots + 4096) ε` of `W`, or its root in `W2`.
    let eps = 1e7 * (4096.0 + 3.0) * f64::EPSILON;
    for (w, w2) in [(1000.0, 10.0), (10.0, 1000.0)] {
        let lo = (eps * w).max((eps * w2).sqrt());
        let g = armed([w, w2, 5.0, 5.0, 1e9], 3);
        for (row, ok) in [(lo * 1.01, true), (lo * 0.99, false), (1e140, true)] {
            assert_eq!(takes(g, row, row * row), ok, "{w} {w2} {row}");
        }
    }
    // Too little gathered since the attempt to be told apart from rounding.
    for (at, ok) in [(99.9999, false), (99.99, true)] {
        let g = armed([100.0, 100.0, at, 50.0, 1e9], 3);
        assert_eq!(takes(g, 1.0, 1.0), ok, "{at}");
        let g = armed([100.0, 100.0, 50.0, at, 1e9], 3);
        assert_eq!(takes(g, 1.0, 1.0), ok, "{at}");
    }
    // No weight since the attempt is an attempt just made. Weight and no
    // squares is what rounding lost: rows of 1e-8 beside rows of 1.
    let g = armed([100.0, 100.0, 100.0, 50.0, 1e9], 3);
    assert!(takes(g, 1.0, 1.0));
    let g = armed([100.0, 100.0, 50.0, 100.0, 1e9], 3);
    assert!(!takes(g, 1.0, 1.0));
}
