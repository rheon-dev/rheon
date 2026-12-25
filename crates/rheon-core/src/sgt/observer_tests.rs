//! A leaf's bins of one feature, held to the rows they took: which bin each
//! row lands in, the bin widths, the cuts and what a restored bin set must be.

use super::*;

/// `(x, gradient, Hessian, weight)`.
type Row = (f64, f64, f64, f64);

type Obs = SgtQoObserver<GradHessStats>;

fn row(x: f64, g: f64, w: f64) -> Row {
    (x, g, 1.0, w)
}

fn feed<M: BinStats>(o: &mut SgtQoObserver<M>, rows: &[Row], max_bins: usize) {
    for &(x, g, h, w) in rows {
        o.update(x, g, h.into(), w, max_bins);
    }
}

fn observed(radius: f64, rows: &[Row], max_bins: usize) -> Obs {
    let mut o = Obs::new(radius);
    feed(&mut o, rows, max_bins);
    o
}

fn near(got: f64, want: f64) {
    assert!(
        (got - want).abs() <= 1e-11 * want.abs().max(1.0),
        "{got} {want}"
    );
}

/// `floor(x / r)`.
fn bin_of(x: f64, r: f64) -> i64 {
    (x / r).floor() as i64
}

/// What a bin of `rows` holds, from the rows.
fn check_bin(slot: &SgtQoSlot<GradHessStats>, rows: &[Row]) {
    let w: f64 = rows.iter().map(|r| r.3).sum();
    let x = rows.iter().map(|r| r.3 * r.0).sum::<f64>() / w;
    let g = rows.iter().map(|r| r.3 * r.1).sum::<f64>() / w;
    near(slot.gh.n, w);
    near(slot.x_mean, x);
    near(slot.gh.g_mean, g);
}

/// Every bin holds the rows of its `floor(x / radius)`, and no row is left out.
fn check_bins(o: &Obs, rows: &[Row]) {
    let mut ids: Vec<i64> = rows.iter().map(|r| bin_of(r.0, o.radius)).collect();
    ids.sort_unstable();
    ids.dedup();
    let held: Vec<i64> = o.slots.iter().map(|s| s.idx).collect();
    assert_eq!(held, ids, "radius {}", o.radius);
    for slot in &o.slots {
        let of: Vec<Row> = rows
            .iter()
            .copied()
            .filter(|r| bin_of(r.0, o.radius) == slot.idx)
            .collect();
        check_bin(slot, &of);
    }
}

fn distinct_bins(xs: &[f64], r: f64) -> usize {
    let mut ids: Vec<i64> = xs.iter().map(|&x| bin_of(x, r)).collect();
    ids.sort_unstable();
    ids.dedup();
    ids.len()
}

fn slot(idx: i64, x: f64, g: f64, w: f64) -> SgtQoSlot<GradHessStats> {
    sgt_new_slot(idx, x, g, 1.0.into(), w)
}

#[test]
fn a_bin_holds_the_weighted_mean_of_its_values() {
    let rows = [row(1.0, 0.5, 2.0), row(3.0, -1.0, 1.0), row(5.0, 2.0, 3.0)];
    let o = observed(100.0, &rows, 4);
    assert_eq!(o.slots.len(), 1);
    check_bin(&o.slots[0], &rows);
    // Joining two bins weighs their means, keeping the first one's index.
    let a = slot(2, 1.0, 1.0, 2.0);
    let b = slot(9, 4.0, -1.0, 1.0);
    let m = a.merge(b);
    assert_eq!((m.idx, m.gh.n), (2, 3.0));
    near(m.x_mean, 2.0);
    near(m.gh.g_mean, 1.0 / 3.0);
}

#[test]
fn bins_past_the_range_of_their_sum_still_average() {
    let a = slot(0, 1.5e308, 1.0, 2.0);
    let b = slot(0, 1.0e308, 1.0, 2.0);
    near(a.merge(b).x_mean / 1e308, 1.25);
    // No weight to divide by, or too much to add: the first mean stands.
    let empty: SgtQoSlot<GradHessStats> = SgtQoSlot {
        idx: 0,
        x_mean: 7.0,
        gh: GradHessStats::default(),
    };
    assert_eq!(empty.merge(empty).x_mean, 7.0);
    let heavy = SgtQoSlot {
        idx: 0,
        x_mean: 7.0,
        gh: GradHessStats {
            n: 1e308,
            w2: 1.0,
            ..Default::default()
        },
    };
    assert_eq!(heavy.merge(heavy).x_mean, 7.0);
}

#[test]
fn neighbouring_bins_of_one_index_join() {
    let mut s = vec![
        slot(1, 1.0, 1.0, 1.0),
        slot(1, 3.0, 2.0, 1.0),
        slot(2, 5.0, 3.0, 1.0),
        slot(3, 7.0, 4.0, 1.0),
        slot(3, 9.0, 6.0, 1.0),
    ];
    merge_adjacent_sgt_slots(&mut s);
    let got: Vec<_> = s.iter().map(|s| (s.idx, s.x_mean, s.gh.n)).collect();
    assert_eq!(got, [(1, 2.0, 2.0), (2, 5.0, 1.0), (3, 8.0, 2.0)]);
    let mut one = vec![slot(4, 1.0, 1.0, 1.0)];
    merge_adjacent_sgt_slots(&mut one);
    assert_eq!(one.len(), 1);
}

#[test]
fn a_width_of_zero_is_a_bin_per_value_until_the_bins_run_out() {
    for r in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let o = Obs::new(r);
        assert!(o.provisional && o.radius == 0.0, "{r}");
    }
    let o = Obs::new(0.5);
    assert!(!o.provisional && o.radius == 0.5);
    let rows = [
        row(2.0, 1.0, 1.0),
        row(1.0, 2.0, 1.0),
        row(3.0, 3.0, 2.0),
        row(1.0, 4.0, 3.0),
    ];
    let o = observed(0.0, &rows, 3);
    let got: Vec<_> = o.slots.iter().map(|s| (s.x_mean, s.gh.n)).collect();
    assert_eq!(got, [(1.0, 4.0), (2.0, 1.0), (3.0, 2.0)]);
    assert_eq!(o.radius, 0.0);
}

#[test]
fn a_fixed_width_bins_each_row_by_its_value() {
    let rows: Vec<Row> = (0..40)
        .map(|i| {
            let x = (f64::from(i) * 0.37).sin() * 3.0;
            row(x, x.cos(), 1.0 + f64::from(i % 3))
        })
        .collect();
    check_bins(&observed(0.8, &rows, 64), &rows);
    // A negative value rounds down.
    let o = observed(1.0, &[row(-0.5, 1.0, 1.0)], 4);
    assert_eq!(o.slots[0].idx, -1);
}

#[test]
fn a_new_value_past_the_last_bin_joins_the_nearest() {
    // Bins of index 0, 4 and 10.
    let base = [row(0.0, 0.0, 1.0), row(4.0, 0.0, 1.0), row(10.0, 0.0, 1.0)];
    // Index 1 is nearer 0, 3 nearer 4, 2 is a tie and takes the lower; past
    // either end there is one side.
    for (x, joined) in [(1.0, 0), (3.0, 1), (2.0, 0), (-9.0, 0), (20.0, 2), (7.0, 1)] {
        let mut o = observed(1.0, &base, 3);
        o.update(x, 1.0, 1.0.into(), 1.0, 3);
        let got: Vec<f64> = o.slots.iter().map(|s| s.gh.n).collect();
        let mut want = [1.0; 3];
        want[joined] = 2.0;
        assert_eq!(got, want, "x = {x}");
    }
    let mut o = Obs::new(1.0);
    o.merge_nearest(0, 3, 3.0, 1.0, 1.0.into(), 1.0);
    assert!(o.slots.is_empty());
}

/// Past `max_bins` distinct values the width is the largest power of two no
/// wider than the least gap, doubled until the bins fit.
#[test]
fn the_exact_values_move_onto_a_grid_of_powers_of_two() {
    let rows: Vec<Row> = [0.0, 3.0, 5.0, 10.0, 11.5, 14.0, 20.0, 21.0, 30.0]
        .iter()
        .enumerate()
        .map(|(i, &x)| row(x, i as f64, 1.0 + (i % 2) as f64))
        .collect();
    for max_bins in [8, 4, 2] {
        let o = observed(0.0, &rows[..max_bins + 1], max_bins);
        let xs: Vec<f64> = rows[..max_bins + 1].iter().map(|r| r.0).collect();
        let mut gaps = f64::INFINITY;
        for pair in xs.windows(2) {
            gaps = gaps.min(pair[1] - pair[0]);
        }
        // The largest power of two no wider than the least gap, 1.5 or more.
        let mut want = 1.0;
        while want * 2.0 <= gaps {
            want *= 2.0;
        }
        while want > gaps {
            want /= 2.0;
        }
        while distinct_bins(&xs, want) > max_bins {
            want *= 2.0;
        }
        assert_eq!(o.radius, want, "max_bins {max_bins}");
        assert!(o.provisional && o.slots.len() <= max_bins);
        check_bins(&o, &rows[..max_bins + 1]);
    }
    // Later rows widen the grid as far as the bins need, and no further.
    let max_bins = 4;
    let mut o = observed(0.0, &rows[..5], max_bins);
    let first = o.radius;
    for n in 6..=rows.len() {
        o.update(
            rows[n - 1].0,
            rows[n - 1].1,
            1.0.into(),
            rows[n - 1].3,
            max_bins,
        );
        check_bins(&o, &rows[..n]);
        assert!(o.slots.len() <= max_bins);
        let xs: Vec<f64> = rows[..n].iter().map(|r| r.0).collect();
        assert!(
            o.radius == first || distinct_bins(&xs, o.radius / 2.0) > max_bins,
            "{n}: {}",
            o.radius
        );
    }
}

/// A value far past the grid widens it first, so `x / radius` stays exact.
#[test]
fn a_grid_widens_to_hold_a_far_value() {
    let mut o = observed(0.0, &[row(1.0, 1.0, 1.0), row(2.0, 1.0, 1.0)], 3);
    feed(&mut o, &[row(3.0, 1.0, 1.0), row(4.0, 1.0, 1.0)], 3);
    let before = o.radius;
    assert!(before > 0.0 && o.provisional);
    let far = 2f64.powi(70);
    o.update(far, 1.0, 1.0.into(), 1.0, 3);
    // `2^-61` of the value, rounded up to a power of two.
    assert_eq!(o.radius, 2f64.powi(9));
    assert!(o.slots.iter().all(|s| s.idx == bin_of(s.x_mean, o.radius)));
    near(o.slots.iter().map(|s| s.gh.n).sum(), 5.0);
}

/// At the widest grid there is, a value with no bin joins the nearest.
#[test]
fn the_widest_grid_joins_the_nearest_bins() {
    let top = 2f64.powi(1023);
    // Indices -2, 0 and 1: the nearest pair is the last two.
    let rows = [
        row(-1.7e308, 1.0, 1.0),
        row(0.0, 2.0, 1.0),
        row(1.7e308, 3.0, 2.0),
    ];
    let mut o = observed(0.0, &rows, 2);
    assert_eq!(o.radius, top);
    let got: Vec<_> = o.slots.iter().map(|s| (s.idx, s.gh.n)).collect();
    assert_eq!(got, [(-2, 1.0), (0, 3.0)]);
    // A value of index -1 is as near either side and takes the lower.
    o.update(-1.0, 4.0, 1.0.into(), 1.0, 2);
    let got: Vec<_> = o.slots.iter().map(|s| (s.idx, s.gh.n)).collect();
    assert_eq!(got, [(-2, 2.0), (0, 3.0)]);
    assert_eq!(o.radius, top);
    // Indices -1, 0 and 1, two pairs of equal distance: the first joins.
    let rows = [
        row(-1.0, 1.0, 1.0),
        row(0.0, 2.0, 1.0),
        row(1.7e308, 3.0, 1.0),
    ];
    let o = observed(0.0, &rows, 2);
    let got: Vec<_> = o.slots.iter().map(|s| (s.idx, s.gh.n)).collect();
    assert_eq!(got, [(-1, 2.0), (1, 1.0)]);
}

/// `(q84 - q16) / 2` of two values of equal weight is half their gap; the width
/// is `c` of it, halved while the two values share a bin.
#[test]
fn a_grid_of_exact_values_freezes_at_c_quantile_spreads() {
    for (c, width) in [(1.0, 0.5), (0.5, 0.25), (3.0, 1.5), (100.0, 1.5625)] {
        let mut o = observed(0.0, &[row(10.0, 1.0, 1.0), row(11.0, 2.0, 1.0)], 8);
        o.freeze_if_provisional(8, c);
        assert_eq!(o.radius, width, "c = {c}");
        assert!(!o.provisional);
        let got: Vec<i64> = o.slots.iter().map(|s| s.idx).collect();
        assert_eq!(got, [bin_of(10.0, width), bin_of(11.0, width)]);
    }
    // Where the product is no positive number, the range over the bins.
    for c in [f64::INFINITY, 0.0] {
        let mut o = observed(0.0, &[row(0.0, 1.0, 1.0), row(8.0, 2.0, 1.0)], 8);
        o.freeze_if_provisional(8, c);
        assert_eq!(o.radius, 1.0, "{c}");
    }
    // Two values a subnormal apart have no spread to read, and the width is
    // the least there is.
    let tiny = [row(0.0, 1.0, 1.0), row(5e-324, 2.0, 1.0)];
    let mut o = observed(0.0, &tiny, 8);
    o.freeze_if_provisional(8, 1.0);
    assert_eq!(o.radius, f64::MIN_POSITIVE);
    // One value, or a grid already set, is left alone.
    let mut o = observed(0.0, &[row(3.0, 1.0, 1.0)], 8);
    o.freeze_if_provisional(8, 1.0);
    assert!(o.provisional && o.radius == 0.0);
    let mut o = observed(2.0, &[row(1.0, 1.0, 1.0), row(5.0, 1.0, 1.0)], 8);
    o.freeze_if_provisional(8, 1.0);
    assert_eq!(o.radius, 2.0);
}

/// A dyadic grid widens to the power of two nearest `c` spreads, but not so
/// far that the outermost bins meet.
#[test]
fn a_dyadic_grid_widens_to_c_spreads_at_freezing() {
    let xs: Vec<f64> = (0..9).map(|i| f64::from(i) * 4.0 + 1.0).collect();
    let rows: Vec<Row> = xs.iter().map(|&x| row(x, x, 1.0)).collect();
    let grid = observed(0.0, &rows, 8);
    assert!(grid.provisional && grid.radius > 0.0);
    // Quantiles at Phi(-1) and Phi(1) of the mid ranks of the bins' weights.
    let spread = {
        let n = grid.slots.len();
        let w: f64 = grid.slots.iter().map(|s| s.gh.n).sum();
        let mut mids = Vec::new();
        let mut acc = 0.0;
        for s in &grid.slots {
            mids.push((acc + s.gh.n / 2.0, s.x_mean));
            acc += s.gh.n;
        }
        let q = |p: f64| {
            let t = p * w;
            for i in 0..n {
                if mids[i].0 >= t {
                    if i == 0 {
                        return mids[0].1;
                    }
                    let (a, b) = (mids[i - 1], mids[i]);
                    return a.1 + (t - a.0) / (b.0 - a.0) * (b.1 - a.1);
                }
            }
            mids[n - 1].1
        };
        let phi = 0.158_655_253_931_457_07_f64;
        (q(1.0 - phi) - q(phi)) / 2.0
    };
    for c in [1.0, 2.0, 0.01, 1e6] {
        let mut o = grid.clone();
        o.freeze_if_provisional(8, c);
        assert!(!o.provisional);
        let nearest = (c * spread).log2().round() as i32;
        let want = 2f64.powi(nearest).max(grid.radius);
        let xs: Vec<f64> = rows.iter().map(|r| r.0).collect();
        let mut r = grid.radius;
        while r < want && distinct_bins(&[xs[0], xs[8]], r * 2.0) > 1 {
            r *= 2.0;
        }
        assert_eq!(o.radius, r, "c = {c}");
        check_bins(&o, &rows);
    }
    // No spread to read: the grid stays.
    let mut o = observed(0.0, &[row(1.0, 1.0, 1e3), row(2.0, 1.0, 1.0)], 8);
    o.radius = 0.5;
    o.freeze_if_provisional(8, 1.0);
    assert!(!o.provisional && o.radius == 0.5);
}

#[test]
fn a_childs_grid_is_c_spreads_of_the_bins_it_is_cut_from() {
    let two = |x: f64, y: f64, w: f64| vec![slot(0, x, 1.0, w), slot(1, y, 1.0, 1.0)];
    // Spread 0.5: `c * 0.5`, halved while the ends share a bin.
    for (c, want) in [(1.0, 0.5), (0.5, 0.25), (100.0, 1.5625)] {
        let got = Obs::child_radius_from_slice(&two(10.0, 11.0, 1.0), c);
        assert_eq!(got, want, "{c}");
    }
    assert_eq!(
        Obs::child_radius_from_slice(&two(0.0, 5e-324, 1.0), 1.0),
        0.0
    );
    assert_eq!(
        Obs::child_radius_from_slice(&two(10.0, 11.0, 1.0), 0.0),
        0.0
    );
    assert_eq!(
        Obs::child_radius_from_slice(&two(10.0, 11.0, 1.0), f64::INFINITY),
        0.0
    );
    assert_eq!(
        Obs::child_radius_from_slice(&[slot(0, 1.0, 1.0, 1.0)], 1.0),
        0.0
    );
    // A spread too fine for the values is widened to their floor.
    let far = two(2f64.powi(70), 2f64.powi(70) + 2f64.powi(20), 1.0);
    let got = Obs::child_radius_from_slice(&far, 1e-30);
    assert_eq!(got, 2f64.powi(10));
}

/// Under a fixed radius a child's width is `std_prop` standard deviations of
/// the feature, the variance on the rows' reliability weights.
#[test]
fn a_fixed_radius_child_takes_std_prop_deviations() {
    let rows: Vec<Row> = (0..30)
        .map(|i| {
            let x = (f64::from(i) * 0.83).sin() * 5.0 + 1.0;
            row(x, 0.0, 0.5 + f64::from(i % 4))
        })
        .collect();
    let o = observed(1.0, &rows, 64);
    let w: f64 = rows.iter().map(|r| r.3).sum();
    let w2: f64 = rows.iter().map(|r| r.3 * r.3).sum();
    let mean = rows.iter().map(|r| r.3 * r.0).sum::<f64>() / w;
    let ss: f64 = rows.iter().map(|r| r.3 * (r.0 - mean).powi(2)).sum();
    let sd = (ss / (w - w2 / w)).sqrt();
    near(o.child_radius_fixed(0.25, w2), 0.25 * sd);
    assert_eq!(o.child_radius_fixed(0.0, w2), 1.0);
    // Below the least width, or with no spread, the parent's stays.
    assert_eq!(o.child_radius_fixed(1e-14, w2), 1.0);
    assert_eq!(o.child_radius_fixed(f64::INFINITY, w2), 1.0);
    let at_least = MIN_ADAPTED_RADIUS / sd * 1.000001;
    assert!(o.child_radius_fixed(at_least, w2) >= MIN_ADAPTED_RADIUS);
    let flat = observed(1.0, &[row(2.0, 0.0, 1.0), row(2.0, 0.0, 1.0)], 4);
    assert_eq!(flat.child_radius_fixed(0.25, 2.0), 1.0);
}

/// The loss change of the step `v` from `u` over `rows`, from the rows.
fn loss(rows: &[Row], v: f64, u: f64) -> f64 {
    let w: f64 = rows.iter().map(|r| r.3).sum();
    rows.iter()
        .map(|r| r.3 * ((v - u) * r.1 + (v * v - u * u) * r.2 / 2.0))
        .sum::<f64>()
        / w
}

fn newton(rows: &[Row], lambda: f64) -> f64 {
    let w: f64 = rows.iter().map(|r| r.3).sum();
    let g = rows.iter().map(|r| r.3 * r.1).sum::<f64>() / w;
    let h = rows.iter().map(|r| r.3 * r.2).sum::<f64>() / w;
    -g / (h + lambda)
}

#[test]
fn the_best_cut_is_the_least_mean_loss_change_of_its_two_sides() {
    let rows: Vec<Row> = (0..60)
        .map(|i| {
            let x = f64::from(i % 6) + 0.2 + 0.1 * f64::from(i % 2);
            let g = if x > 4.0 { 1.0 } else { -0.5 } + (f64::from(i) * 1.1).sin() * 0.3;
            (x, g, 0.5 + 0.1 * f64::from(i % 3), 1.0 + f64::from(i % 2))
        })
        .collect();
    let o = observed(1.0, &rows, 16);
    let (lambda, read, v0) = (
        0.3,
        LeafRead {
            shift: 0.2,
            unit: 2.0,
        },
        -0.4,
    );
    let rows_read: Vec<Row> = rows
        .iter()
        .map(|r| (r.0, (r.1 - read.shift) * read.unit, r.2, r.3))
        .collect();
    let (best, scored) = o.best_split(1.0.into(), lambda, read, v0);
    let best = best.unwrap();
    assert_eq!(scored, 5);
    let total: f64 = rows.iter().map(|r| r.3).sum();
    let mut want: Option<(f64, f64, usize)> = None;
    for k in 1..6 {
        let t = k as f64;
        let (l, r): (Vec<Row>, Vec<Row>) = rows_read.iter().partition(|r| r.0 <= t);
        let wl: f64 = l.iter().map(|r| r.3).sum();
        let change = wl / total * loss(&l, newton(&l, lambda), v0)
            + (1.0 - wl / total) * loss(&r, newton(&r, lambda), v0);
        if want.is_none_or(|w| change < w.0) {
            want = Some((change, t, k));
        }
    }
    let want = want.unwrap();
    near(best.loss_change, want.0);
    // The cut is at the upper edge of the last bin on the left.
    assert_eq!((best.threshold, best.split_pos), (want.1, want.2));
    let (l, r): (Vec<Row>, Vec<Row>) = rows_read.iter().partition(|r| r.0 <= want.1);
    near(best.left.1, newton(&l, lambda));
    near(best.right.1, newton(&r, lambda));
    near(best.left.0.n, l.iter().map(|r| r.3).sum());
    near(best.right.0.n, r.iter().map(|r| r.3).sum());
    near(
        o.total(1.0.into()).g_mean,
        rows.iter().map(|r| r.3 * r.1).sum::<f64>() / total,
    );
    near(o.total(1.0.into()).n, total);
}

#[test]
fn a_cut_is_the_first_of_those_that_tie() {
    // Cutting off either end alone lowers the loss alike.
    let rows = [row(0.5, -1.0, 1.0), row(1.5, 0.0, 1.0), row(2.5, 1.0, 1.0)];
    let o = observed(1.0, &rows, 4);
    let read = LeafRead {
        shift: 0.0,
        unit: 1.0,
    };
    let (best, scored) = o.best_split(1.0.into(), 0.0, read, 0.0);
    let best = best.unwrap();
    assert_eq!((scored, best.split_pos, best.threshold), (2, 1, 1.0));
    near(best.loss_change, -0.25);
    // Fewer than two bins have no cut.
    let o = observed(1.0, &rows[..1], 4);
    let (none, scored) = o.best_split(1.0.into(), 0.0, read, 0.0);
    assert!(none.is_none() && scored == 0);
}

#[test]
fn a_cut_between_bins_the_edge_does_not_part_is_their_midpoint() {
    let read = LeafRead {
        shift: 0.0,
        unit: 1.0,
    };
    let cut = |o: &Obs| {
        o.best_split(1.0.into(), 0.0, read, 0.0)
            .0
            .unwrap()
            .threshold
    };
    // The upper bin's mean sits on the edge itself.
    let o = observed(1.0, &[row(0.5, -1.0, 1.0), row(1.0, 1.0, 1.0)], 4);
    assert_eq!(cut(&o), 0.75);
    // Joined bins can carry a mean past its index's edge.
    let mut o = observed(1.0, &[row(0.5, -1.0, 1.0), row(9.5, 1.0, 1.0)], 2);
    o.slots[0].x_mean = 3.0;
    assert_eq!(cut(&o), 6.25);
    // A sum past the range is halved first.
    let o = observed(0.0, &[row(1.5e308, -1.0, 1.0), row(1.7e308, 1.0, 1.0)], 4);
    assert_eq!(cut(&o), 1.6e308);
}

#[test]
fn a_bin_set_is_charged_its_header_and_each_bin() {
    let rows = [row(0.5, 1.0, 1.0), row(1.5, 1.0, 1.0), row(2.5, 1.0, 1.0)];
    assert_eq!(observed(1.0, &rows, 8).bytes(), 34 + 3 * (16 + 88));
    let mut grad = SgtQoObserver::<GradStats>::new(1.0);
    feed(&mut grad, &rows, 8);
    assert_eq!(grad.bytes(), 34 + 3 * (16 + 40));
}

/// A grid of `radius` over the values 1.5 and 2.5.
fn frozen(radius: f64) -> Obs {
    observed(radius, &[row(1.5, 1.0, 1.0), row(2.5, -1.0, 1.0)], 4)
}

#[test]
fn a_fixed_grid_is_sound_only_frozen_with_a_positive_width() {
    let good = frozen(1.0);
    assert!(good.is_valid_mode(4, false) && good.is_valid_mode(2, false));
    assert!(!good.is_valid_mode(1, false));
    for r in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let mut o = good.clone();
        o.radius = r;
        assert!(!o.is_valid_mode(4, false), "{r}");
        assert!(!o.is_valid_mode(4, true), "{r}");
    }
    let mut o = good.clone();
    o.provisional = true;
    assert!(!o.is_valid_mode(4, false));
    let mut o = good.clone();
    o.feat_stats.n = -1.0;
    assert!(!o.is_valid_mode(4, false));
}

#[test]
fn a_grid_of_an_adaptive_leaf_is_sound_in_each_of_its_states() {
    // Frozen, any positive width; provisional, none or a power of two.
    assert!(frozen(0.3).is_valid_mode(4, true));
    let exact = observed(0.0, &[row(1.5, 1.0, 1.0), row(2.5, 1.0, 1.0)], 4);
    assert!(exact.is_valid_mode(4, true));
    let mut dyadic = frozen(0.25);
    dyadic.provisional = true;
    assert!(dyadic.is_valid_mode(4, true));
    for r in [0.3, -0.25, f64::INFINITY, f64::NAN] {
        let mut o = dyadic.clone();
        o.radius = r;
        assert!(!o.is_valid_mode(4, true), "{r}");
    }
    let mut o = exact.clone();
    o.slots[0].idx = 1;
    assert!(!o.is_valid_mode(4, true));
    // Exact values ascend, each once.
    let mut o = exact.clone();
    o.slots[1].x_mean = o.slots[0].x_mean;
    assert!(!o.is_valid_mode(4, true));
    o.slots[1].x_mean = 0.5;
    assert!(!o.is_valid_mode(4, true));
}

#[test]
fn every_bin_of_a_sound_set_has_weight_a_finite_mean_and_a_rising_index() {
    let good = frozen(1.0);
    for bad in [f64::INFINITY, f64::NAN] {
        let mut o = good.clone();
        o.slots[1].x_mean = bad;
        assert!(!o.is_valid_mode(4, false), "{bad}");
    }
    let mut o = good.clone();
    o.slots[1].gh = GradHessStats::default();
    assert!(!o.is_valid_mode(4, false));
    let mut o = good.clone();
    o.slots[1].gh.g_var2 = -1.0;
    assert!(!o.is_valid_mode(4, false));
    for idx in [1, 0] {
        let mut o = good.clone();
        o.slots[1].idx = idx;
        assert!(!o.is_valid_mode(4, false), "{idx}");
    }
}
